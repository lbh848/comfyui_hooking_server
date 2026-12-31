"""28201 local controls (with opt-in Tailscale Serve), a separate, allowlisted 28202 illustration gateway,
and a loopback 28203 listener that serves the same allowlist to Tailscale Funnel behind a key."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import re
import secrets

import aiohttp
from aiohttp import web
from aiohttp.http_exceptions import BadHttpMessage

from cloudflared_binary import CloudflaredBinary
from configuration import config_path, read_config, settings_lock, write_config
from external_connection import (
    CONTROL_PREFIX,
    EXTERNAL_PORT,
    EXTERNAL_ROUTES,
    FUNNEL_PORT,
    WORKSHOP_ACCESS_KEY,
    WORKSHOP_PORT,
    allowed_external_path,
    funnel_external_path,
    split_funnel_path,
)

AUTO_START_KEYS = {
    "tailscale/auto-start": "tailscale_auto_start",
    "workshop-tailscale/auto-start": "workshop_tailscale_auto_start",
    "funnel/auto-start": "funnel_auto_start",
}
# aiohttp quotes the raw request line, which holds the Funnel key, when it cannot parse a request.
funnel_logger = logging.getLogger("aiohttp.server.funnel")
funnel_logger.addFilter(lambda record: not (record.exc_info and isinstance(record.exc_info[1], BadHttpMessage)))
FUNNEL_BLOCKED_ERROR = (
    "이전에 발급한 공개 고정 주소의 연결이 Tailscale에 남아 있습니다. 이 주소로 들어오는 요청은 모두 차단하고 있습니다. "
    "「연결 종료」를 누르면 남은 연결을 제거하고, 「주소 발급」을 누르면 다시 사용할 수 있습니다."
)
FUNNEL_STOP_FAILED_NOTE = (
    "연결이 Tailscale에 남아 있을 수 있지만, 이 주소로 들어오는 요청은 모두 차단했습니다. 「연결 종료」를 다시 누르세요."
)


def register_external_connection(app, runtime, schema):
    state = {"port": EXTERNAL_PORT, "status": "stopped", "error": ""}
    funnel_state = {"port": FUNNEL_PORT, "status": "stopped", "error": ""}
    sockets = set()
    funnel_sockets = set()
    funnel_key = ""
    funnel_key_lock = asyncio.Lock()
    connection_lock = asyncio.Lock()
    path = config_path(runtime.root)
    workshop_access = app.get(WORKSHOP_ACCESS_KEY)
    shutting_down = False
    auto_start_task: asyncio.Task | None = None
    stale_cleanup_task: asyncio.Task | None = None
    # Refreshed here after an app update, so the memory-heavy worker need not start for it.
    cloudflared = CloudflaredBinary(runtime.root)
    auto_starting = False
    auto_start_error = ""
    auto_start_enable_url = ""
    workshop_unlocked = False
    workshop_starting = False
    workshop_auto_starting = False
    workshop_auto_start_error = ""
    workshop_auto_start_enable_url = ""
    funnel_auto_starting = False
    funnel_auto_start_error = ""
    funnel_auto_start_enable_url = ""
    # 28203 answers only while an address issued in this session is in use. Tailscale keeps its
    # mapping across a crash, so the mapping alone must never open the listener.
    funnel_issued = False
    funnel_blocks = 0
    funnel_mapped = False
    funnel_cleanup_tried = False
    funnel_cleanup_task: asyncio.Task | None = None

    def set_workshop_tailscale_access(url: str | None) -> None:
        if workshop_access is not None:
            workshop_access.set_tailscale_url(url)

    def auto_start_settings():
        config = read_config(path)
        return {
            "tailscale_auto_start": config.get("tailscale_auto_start") is True,
            "workshop_tailscale_auto_start": config.get("workshop_tailscale_auto_start") is True,
            "funnel_auto_start": config.get("funnel_auto_start") is True,
        }

    def save_connection_setting(key, value):
        with settings_lock(path):
            config = read_config(path)
            config[key] = value
            write_config(path, config)
        return {key: value}

    def read_funnel_key():
        key = read_config(path).get("funnel_key")
        return key if isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9_-]{22}", key) else ""

    def save_funnel_key(replace):
        with settings_lock(path):
            key = "" if replace else read_funnel_key()
            if not key:
                key = secrets.token_urlsafe(16)
                save_connection_setting("funnel_key", key)
            return key

    async def prepare_funnel_key(*, replace=False):
        """Create the key on first issue, or replace it and drop everything opened with the old one."""
        nonlocal funnel_key
        async with funnel_key_lock:
            funnel_key = await asyncio.to_thread(save_funnel_key, replace)
        if replace:
            await close_funnel_sockets(b"Address reissued")

    async def close_funnel_sockets(message):
        closing = asyncio.gather(*(
            socket.close(code=1008, message=message) for socket in list(funnel_sockets)
        ), return_exceptions=True)
        # An unresponsive peer must not hold up removing the Tailscale mapping.
        await asyncio.wait({closing}, timeout=2)

    def block_funnel():
        """Refuse every Funnel request from now on, including for a start that is still running."""
        nonlocal funnel_issued, funnel_blocks
        funnel_issued = False
        funnel_blocks += 1

    async def start_funnel(blocks):
        """Issue the address under connection_lock, unless block_funnel() ran since blocks was read."""
        nonlocal funnel_issued, funnel_mapped
        cancelled = {"error": "연결을 종료하여 주소 발급을 취소했습니다."}, 409
        if blocks != funnel_blocks:
            return cancelled
        result, status = await connection_request("POST", "funnel/start")
        if status < 400 and result.get("status") == "running" and result.get("url"):
            funnel_mapped = True
            if blocks != funnel_blocks:
                return cancelled
            funnel_issued = True
        return result, status

    def funnel_accepts(key):
        return funnel_issued and bool(funnel_key) and secrets.compare_digest(
            key.encode("utf-8", "surrogatepass"), funnel_key.encode("utf-8"),
        )

    def add_funnel_address(result):
        """The worker only knows the public host; the key is added here for the local UI."""
        url = result.get("url")
        result["url"] = f"{url}/k/{funnel_key}/api" if url and funnel_key else None

    async def connection_request(method, connection_path):
        await runtime.start()
        async with runtime.session.request(
            method, runtime.url + CONTROL_PREFIX + "/" + connection_path,
            headers={"X-Internal-Lora": runtime.token}, timeout=aiohttp.ClientTimeout(total=180),
        ) as response:
            result = await response.json()
            if not isinstance(result, dict):
                raise ValueError("외부 연결 응답 형식이 올바르지 않습니다.")
            return result, response.status

    async def cleanup_stale_workshop_tailscale():
        # A previous crashed run can leave port 28201 registered in tailscaled.
        # Keep the workshop local-only and clear that stale mapping once.
        try:
            async with connection_lock:
                if shutting_down or workshop_unlocked or workshop_starting or workshop_auto_starting:
                    return
                await connection_request("POST", "workshop-tailscale/stop")
                print("[EXTERNAL] 이전 세션에 남아 있던 공방 고정 주소 연결을 정리했습니다.")
        except (RuntimeError, OSError, ValueError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
            print(f"[EXTERNAL] 이전 공방 고정 주소 정리 실패: {exc}")

    def schedule_stale_workshop_cleanup():
        nonlocal stale_cleanup_task
        if shutting_down or workshop_unlocked or workshop_starting or workshop_auto_starting:
            return
        if stale_cleanup_task is None or stale_cleanup_task.done():
            stale_cleanup_task = asyncio.create_task(cleanup_stale_workshop_tailscale())

    async def cleanup_stale_funnel():
        # As above, but for 28203. The worker removes only the mapping to our own target.
        nonlocal funnel_mapped
        try:
            async with connection_lock:
                if shutting_down or funnel_issued:
                    return
                _result, status = await connection_request("POST", "funnel/stop")
                if status >= 400:
                    print(f"[EXTERNAL] 남아 있던 공개 고정 주소 정리 실패: HTTP {status}")
                    return
                funnel_mapped = False
                print("[EXTERNAL] 남아 있던 공개 고정 주소 연결을 정리했습니다.")
        except (RuntimeError, OSError, ValueError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
            print(f"[EXTERNAL] 남아 있던 공개 고정 주소 정리 실패: {type(exc).__name__}")

    def schedule_stale_funnel_cleanup():
        # Tried once; after a failure the user decides with 연결 종료 or 주소 발급.
        nonlocal funnel_cleanup_task, funnel_cleanup_tried
        if shutting_down or funnel_auto_starting or funnel_cleanup_tried:
            return
        funnel_cleanup_tried = True
        funnel_cleanup_task = asyncio.create_task(cleanup_stale_funnel())

    async def auto_start():
        nonlocal auto_starting, auto_start_error, auto_start_enable_url
        nonlocal workshop_unlocked, workshop_auto_starting, workshop_auto_start_error, workshop_auto_start_enable_url
        nonlocal funnel_auto_starting, funnel_auto_start_error, funnel_auto_start_enable_url
        # Read before the first await, so 연결 종료 counts while the earlier addresses are being issued.
        blocks = funnel_blocks
        try:
            settings = await asyncio.to_thread(auto_start_settings)
        except (OSError, ValueError) as exc:
            print(f"[EXTERNAL] 고정 주소 자동 발급 설정 읽기 실패: {exc}")
            return

        if settings["tailscale_auto_start"] and state["status"] == "running":
            auto_starting = True
            try:
                async with connection_lock:
                    if shutting_down or state["status"] != "running":
                        return
                    result, status = await connection_request("POST", "tailscale/start")
                    if status >= 400 or result.get("error"):
                        auto_start_enable_url = str(result.get("enable_url") or "")
                        raise RuntimeError(result.get("error") or "고정 주소를 발급하지 못했습니다.")
                auto_start_error = ""
                auto_start_enable_url = ""
                print("[EXTERNAL] 시작 시 고정 주소 자동 발급 완료")
            except (RuntimeError, OSError, ValueError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
                auto_start_error = f"시작 시 고정 주소 자동 발급 실패: {exc}"
                suffix = f" ({auto_start_enable_url})" if auto_start_enable_url else ""
                print(f"[EXTERNAL] {auto_start_error}{suffix}")
            finally:
                auto_starting = False

        if settings["workshop_tailscale_auto_start"] and not shutting_down:
            workshop_auto_starting = True
            try:
                async with connection_lock:
                    if shutting_down:
                        return
                    result, status = await connection_request("POST", "workshop-tailscale/start")
                    if status >= 400 or result.get("error"):
                        workshop_auto_start_enable_url = str(result.get("enable_url") or "")
                        raise RuntimeError(result.get("error") or "공방 고정 주소를 발급하지 못했습니다.")
                    if result.get("status") == "running" and result.get("url"):
                        workshop_unlocked = True
                        set_workshop_tailscale_access(result["url"])
                workshop_auto_start_error = ""
                workshop_auto_start_enable_url = ""
                print("[EXTERNAL] 시작 시 공방 고정 주소 자동 발급 완료")
            except (RuntimeError, OSError, ValueError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
                workshop_unlocked = False
                set_workshop_tailscale_access(None)
                workshop_auto_start_error = f"시작 시 공방 고정 주소 자동 발급 실패: {exc}"
                suffix = f" ({workshop_auto_start_enable_url})" if workshop_auto_start_enable_url else ""
                print(f"[EXTERNAL] {workshop_auto_start_error}{suffix}")
            finally:
                workshop_auto_starting = False

        if settings["funnel_auto_start"] and funnel_state["status"] == "running":
            funnel_auto_starting = True
            try:
                async with connection_lock:
                    if shutting_down or funnel_state["status"] != "running" or blocks != funnel_blocks:
                        return
                    await prepare_funnel_key()
                    result, status = await start_funnel(blocks)
                    if status >= 400 or result.get("error"):
                        funnel_auto_start_enable_url = str(result.get("enable_url") or "")
                        raise RuntimeError(result.get("error") or "공개 고정 주소를 발급하지 못했습니다.")
                funnel_auto_start_error = ""
                funnel_auto_start_enable_url = ""
                print("[EXTERNAL] 시작 시 공개 고정 주소 자동 발급 완료")
            except (RuntimeError, OSError, ValueError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
                funnel_auto_start_error = f"시작 시 공개 고정 주소 자동 발급 실패: {exc}"
                suffix = f" ({funnel_auto_start_enable_url})" if funnel_auto_start_enable_url else ""
                print(f"[EXTERNAL] {funnel_auto_start_error}{suffix}")
            finally:
                funnel_auto_starting = False

    def external_method(request):
        return request.headers.get("Access-Control-Request-Method", "GET") if request.method == "OPTIONS" else request.method

    async def answer_external(request, allowed, listener, handler):
        """Shared by the 28202 and Funnel listeners once each has resolved its own path."""
        if not allowed:
            raise web.HTTPNotFound()
        if listener["status"] != "running":
            return web.json_response({"error": "외부 연결 서버를 종료하고 있습니다."}, status=503)
        if request.method == "OPTIONS":
            response = web.Response(status=204)
        else:
            response = await handler(request)
        return response

    @web.middleware
    async def external_requests(request, handler):
        return await answer_external(
            request, allowed_external_path(request.path, external_method(request)), state, handler,
        )

    async def funnel_requests(request):
        key, path = split_funnel_path(request.path)
        if not funnel_accepts(key):
            raise web.HTTPNotFound()
        path = funnel_external_path(path, external_method(request))
        return await answer_external(
            request, path is not None, funnel_state,
            lambda request: forward_external(request, path, funnel_sockets, lambda: funnel_accepts(key)),
        )

    async def funnel_headers(request, response):
        response.headers["Referrer-Policy"] = "no-referrer"
        # A refused request gets the bare 404, without the CORS headers of the external protocol.
        if funnel_accepts(split_funnel_path(request.path)[0]):
            await external_headers(request, response)

    async def external_headers(request, response):
        # RisuAI uses cross-origin fetches, and Tailscale Serve resolves to
        # private CGNAT addresses subject to browser Private Network Access.
        # No cookies or management credentials cross this gateway, including
        # when callers forge internal headers.
        response.headers.update({
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, HEAD, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Authorization, Accept",
            "Access-Control-Allow-Private-Network": "true",
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        })

    async def gateway(request):
        return await forward_external(request, request.path, sockets)

    async def forward_external(request, path, open_sockets, still_allowed=lambda: True):
        if path != "/ws":
            return await runtime.request(request, external=True, external_path=path)
        try:
            await runtime.start()
            upstream = await runtime.session.ws_connect(
                runtime.url + "/ws", params=request.query,
                headers={"X-Internal-Lora": runtime.token}, heartbeat=30,
            )
        except (RuntimeError, OSError, aiohttp.ClientError, asyncio.TimeoutError):
            return web.json_response({"error": "삽화 서버에 연결할 수 없습니다."}, status=503)
        socket = web.WebSocketResponse(heartbeat=30)
        tasks = []
        try:
            await socket.prepare(request)
            open_sockets.add(socket)
            if not still_allowed():
                # The key was replaced or the address stopped while this socket was opening.
                return socket

            async def relay(source, destination):
                async for message in source:
                    if message.type == aiohttp.WSMsgType.TEXT:
                        await destination.send_str(message.data)
                    elif message.type == aiohttp.WSMsgType.BINARY:
                        await destination.send_bytes(message.data)

            tasks = [asyncio.create_task(relay(upstream, socket)), asyncio.create_task(relay(socket, upstream))]
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            open_sockets.discard(socket)
            await upstream.close()
            await socket.close()
        return socket

    async def controls(request):
        nonlocal auto_start_error, auto_start_enable_url
        nonlocal workshop_unlocked, workshop_starting, workshop_auto_start_error, workshop_auto_start_enable_url
        nonlocal funnel_auto_start_error, funnel_auto_start_enable_url, funnel_mapped, funnel_cleanup_tried
        if request.headers.get("X-Comfy-Settings") != "1":
            raise web.HTTPForbidden()
        if request.headers.get("X-Comfy-Settings-Schema") != schema:
            return web.json_response({"error": "삽화 화면을 새로고침해 주세요."}, status=409)
        connection_path = request.match_info["path"]
        auto_start_key = AUTO_START_KEYS.get(connection_path)
        if auto_start_key is not None:
            try:
                body = await request.json()
                if not isinstance(body, dict) or type(body.get(auto_start_key)) is not bool:
                    raise ValueError("시작 시 자동 발급 설정은 켜기 또는 끄기로 지정하세요.")
            except (ValueError, UnicodeDecodeError) as exc:
                return web.json_response({"error": str(exc)}, status=400)
            try:
                result = await asyncio.to_thread(save_connection_setting, auto_start_key, body[auto_start_key])
                return web.json_response(result, headers={"Cache-Control": "no-store"})
            except (OSError, ValueError):
                return web.json_response({"error": "자동 발급 설정을 저장할 수 없습니다. 다시 시도하세요."}, status=500)
        is_workshop_tailscale = connection_path.startswith("workshop-tailscale/")
        is_funnel = connection_path.startswith("funnel/")
        reissue_key = connection_path == "funnel/reissue-key"
        stop_funnel = connection_path == "funnel/stop"
        blocks = funnel_blocks
        if request.method == "POST" and not connection_path.endswith("/stop"):
            if shutting_down:
                return web.json_response({"error": "외부 연결 서버를 종료하고 있습니다."}, status=503)
            listener = funnel_state if is_funnel else state
            if not is_workshop_tailscale and not reissue_key and listener["status"] != "running":
                return web.json_response({"error": listener["error"] or "외부 연결 서버를 시작할 수 없습니다."}, status=503)
            if is_funnel:
                try:
                    await prepare_funnel_key(replace=reissue_key)
                except (OSError, ValueError):
                    return web.json_response({"error": "공개 고정 주소의 키를 저장할 수 없습니다. 다시 시도하세요."}, status=500)
                if reissue_key:
                    return web.json_response({"reissued": True}, headers={"Cache-Control": "no-store"})
        try:
            if request.method == "GET":
                # Keep status queries responsive while auto_start or a slow start runs.
                check = "?check=1" if request.query.get("check") == "1" else ""
                result, status = await connection_request(request.method, connection_path + check)
                result["gateway"] = dict(state)
                result["workshop"] = {"port": WORKSHOP_PORT}
                result.update(await asyncio.to_thread(auto_start_settings))
                tailscale = result.get("tailscale")
                if isinstance(tailscale, dict):
                    if auto_starting and tailscale.get("status") != "running":
                        tailscale["auto_starting"] = True
                    if auto_start_error and tailscale.get("status") != "running" and not tailscale.get("error"):
                        tailscale["error"] = auto_start_error
                        if auto_start_enable_url:
                            tailscale["enable_url"] = auto_start_enable_url
                workshop_tailscale = result.get("workshop_tailscale")
                if isinstance(workshop_tailscale, dict):
                    ws_status = workshop_tailscale.get("status")
                    if workshop_unlocked:
                        if ws_status == "running" and workshop_tailscale.get("url"):
                            set_workshop_tailscale_access(workshop_tailscale["url"])
                        elif ws_status in {"stopped", "unavailable"}:
                            workshop_unlocked = False
                            set_workshop_tailscale_access(None)
                    else:
                        set_workshop_tailscale_access(None)
                        if ws_status == "running":
                            schedule_stale_workshop_cleanup()
                            workshop_tailscale = {"status": "stopped", "url": None}
                            result["workshop_tailscale"] = workshop_tailscale
                    if workshop_auto_starting and workshop_tailscale.get("status") != "running":
                        workshop_tailscale["auto_starting"] = True
                    if workshop_auto_start_error and workshop_tailscale.get("status") != "running" and not workshop_tailscale.get("error"):
                        workshop_tailscale["error"] = workshop_auto_start_error
                        if workshop_auto_start_enable_url:
                            workshop_tailscale["enable_url"] = workshop_auto_start_enable_url
                funnel = result.get("funnel")
                if isinstance(funnel, dict):
                    if funnel.get("status") == "running" and not funnel_issued:
                        funnel = {"status": "stopped"} if funnel_auto_starting else {
                            "status": "error", "blocked": True, "error": FUNNEL_BLOCKED_ERROR,
                        }
                        result["funnel"] = funnel
                        schedule_stale_funnel_cleanup()
                    add_funnel_address(funnel)
                    if funnel_auto_starting and funnel.get("status") != "running":
                        funnel["auto_starting"] = True
                    if funnel_state["error"] and not funnel.get("error"):
                        funnel["error"] = funnel_state["error"]
                    if funnel_auto_start_error and funnel.get("status") != "running" and not funnel.get("error"):
                        funnel["error"] = funnel_auto_start_error
                        if funnel_auto_start_enable_url:
                            funnel["enable_url"] = funnel_auto_start_enable_url
                return web.json_response(result, status=status, headers={"Cache-Control": "no-store"})
            if connection_path.startswith("tunnel/"):
                # The worker may wait for a cloudflared download first and then checks the
                # one-address rule under its own lock, so this must not hold connection_lock.
                result, status = await connection_request(request.method, connection_path)
                return web.json_response(result, status=status, headers={"Cache-Control": "no-store"})
            if is_workshop_tailscale and connection_path.endswith("/stop"):
                # Revoke remote workshop access immediately so no further remote requests enter.
                workshop_unlocked = False
                set_workshop_tailscale_access(None)
            if stop_funnel:
                # Block first: the address stays closed even if removing the mapping fails.
                block_funnel()
                funnel_cleanup_tried = True
                await close_funnel_sockets(b"Address stopped")
            if is_workshop_tailscale and not connection_path.endswith("/stop"):
                workshop_starting = True
            try:
                async with connection_lock:
                    if shutting_down and not connection_path.endswith("/stop"):
                        return web.json_response({"error": "외부 연결 서버를 종료하고 있습니다."}, status=503)
                    if is_workshop_tailscale and connection_path.endswith("/stop"):
                        # A start that held the lock may have enabled it again.
                        workshop_unlocked = False
                        set_workshop_tailscale_access(None)
                    result, status = await (
                        start_funnel(blocks) if connection_path == "funnel/start"
                        else connection_request(request.method, connection_path)
                    )
                    if connection_path.startswith("tailscale/"):
                        auto_start_error = ""
                        auto_start_enable_url = ""
                    elif is_funnel:
                        funnel_auto_start_error = ""
                        funnel_auto_start_enable_url = ""
                        if stop_funnel and status < 400:
                            funnel_mapped = False
                        elif stop_funnel:
                            result["error"] = f"{result.get('error') or ''} {FUNNEL_STOP_FAILED_NOTE}".strip()
                        add_funnel_address(result)
                    elif is_workshop_tailscale:
                        workshop_auto_start_error = ""
                        workshop_auto_start_enable_url = ""
                        if connection_path.endswith("/stop"):
                            workshop_unlocked = False
                            set_workshop_tailscale_access(None)
                        elif status < 400 and result.get("status") == "running" and result.get("url"):
                            workshop_unlocked = True
                            set_workshop_tailscale_access(result["url"])
                        elif not workshop_unlocked:
                            set_workshop_tailscale_access(None)
                    return web.json_response(result, status=status, headers={"Cache-Control": "no-store"})
            finally:
                if is_workshop_tailscale and not connection_path.endswith("/stop"):
                    workshop_starting = False
        except (RuntimeError, OSError, ValueError, aiohttp.ClientError, asyncio.TimeoutError):
            return web.json_response({
                "error": FUNNEL_STOP_FAILED_NOTE if stop_funnel else "외부 연결 상태를 확인할 수 없습니다. 다시 시도하세요.",
            }, status=503)

    async def stop_connections():
        nonlocal shutting_down, workshop_unlocked, funnel_mapped
        shutting_down = True
        block_funnel()
        state["status"] = "stopped"
        funnel_state["status"] = "stopped"
        workshop_unlocked = False
        set_workshop_tailscale_access(None)
        await close_funnel_sockets(b"Server shutdown")
        for task in (auto_start_task, stale_cleanup_task, funnel_cleanup_task):
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        await cloudflared.close()
        async with connection_lock:
            # Never launch a worker just to stop it.
            if runtime.is_ready():
                for kind in ("funnel", "tunnel", "tailscale", "workshop-tailscale"):
                    try:
                        async with runtime.session.post(
                            runtime.url + CONTROL_PREFIX + f"/{kind}/stop",
                            headers={"X-Internal-Lora": runtime.token},
                            timeout=aiohttp.ClientTimeout(total=35),
                        ) as response:
                            await response.read()
                            # The worker's error text can name the address, so only the status is logged.
                            if response.status >= 400:
                                print(f"[EXTERNAL] 종료 중 {kind} 연결 해제 실패: HTTP {response.status}")
                            elif kind == "funnel":
                                funnel_mapped = False
                    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                        print(f"[EXTERNAL] 종료 중 {kind} 연결 해제 실패: {type(exc).__name__}")
            elif funnel_mapped:
                print("[EXTERNAL] 종료 중 funnel 연결 해제 실패: 작업 서버가 실행 중이 아닙니다.")

    async def lifecycle(_app):
        nonlocal auto_start_task, funnel_key, shutting_down
        public = web.Application(middlewares=[external_requests], client_max_size=200 * 1024 * 1024)
        public.on_response_prepare.append(external_headers)
        for method, path in EXTERNAL_ROUTES:
            public.router.add_route(method, path, gateway)
            if method == "GET":
                public.router.add_route("HEAD", path, gateway)
        public.router.add_route("OPTIONS", "/{path:.*}", gateway)
        runner = web.AppRunner(public, access_log=None, shutdown_timeout=5)
        await runner.setup()
        try:
            # External illustration tunnels forward only to this listener, never 28201.
            await web.TCPSite(runner, "0.0.0.0", EXTERNAL_PORT).start()
            state.update(status="running", error="")
        except OSError:
            state.update(status="error", error=f"외부 연결 포트 {EXTERNAL_PORT}을 사용할 수 없습니다. 이 포트를 사용하는 프로그램을 종료하고 공방을 다시 시작하세요.")
        try:
            funnel_key = await asyncio.to_thread(read_funnel_key)
        except (OSError, ValueError) as exc:
            print(f"[EXTERNAL] 공개 고정 주소 설정 읽기 실패: {type(exc).__name__}")
        keyed = web.Application(client_max_size=200 * 1024 * 1024)
        keyed.on_response_prepare.append(funnel_headers)
        keyed.router.add_route("*", "/{path:.*}", funnel_requests)
        funnel_runner = web.AppRunner(keyed, access_log=None, logger=funnel_logger, shutdown_timeout=5)
        await funnel_runner.setup()
        try:
            await web.TCPSite(funnel_runner, "127.0.0.1", FUNNEL_PORT).start()
            funnel_state.update(status="running", error="")
        except OSError:
            funnel_state.update(status="error", error=f"Funnel 연결 포트 {FUNNEL_PORT}을 사용할 수 없습니다. 이 포트를 사용하는 프로그램을 종료하고 공방을 다시 시작하세요.")
        auto_start_task = asyncio.create_task(auto_start())
        await cloudflared.refresh_after_update()
        try:
            yield
        finally:
            shutting_down = True
            block_funnel()
            for socket in [*sockets, *funnel_sockets]:
                await socket.close(code=1001, message=b"Server shutdown")
            await runner.cleanup()
            await funnel_runner.cleanup()
            state["status"] = "stopped"
            funnel_state["status"] = "stopped"
            # Stop only our 28202, 28201 and 28203 mappings; the original project's 8189 mapping
            # and any other Tailscale services must remain intact.
            await stop_connections()

    async def guide_image(request):
        return web.FileResponse(Path(runtime.root) / "frontend" / "guide" / request.match_info["name"])

    prefix = "/api/illust/external-connection/"
    app.router.add_get(prefix + "{path:status}", controls)
    app.router.add_post(prefix + "{path:(?:tailscale|workshop-tailscale|funnel)/auto-start}", controls)
    app.router.add_post(prefix + "{path:(?:tunnel|tailscale|workshop-tailscale)/(?:start|stop|restart)}", controls)
    app.router.add_post(prefix + "{path:funnel/(?:start|stop|reissue-key)}", controls)
    app.router.add_get("/api/illust/connection-guide/{name:img[12]\\.jpg}", guide_image)
    app.cleanup_ctx.append(lifecycle)
    return stop_connections
