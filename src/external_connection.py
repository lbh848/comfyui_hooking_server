"""External illustration protocol and local connection controls.

Only the routes listed here can cross the public gateway. Management APIs,
credentials, static files and the dashboard are deliberately absent.
"""
from __future__ import annotations

import asyncio
import json
import re
from urllib.parse import urlsplit

from aiohttp import web

from cloudflared_binary import build_cloudflared_ssl_contexts
from tunnel_reachability import TunnelReachability

WORKSHOP_PORT = 28201
WORKSHOP_TARGET = f"http://127.0.0.1:{WORKSHOP_PORT}"
EXTERNAL_PORT = 28202
EXTERNAL_TARGET = f"http://127.0.0.1:{EXTERNAL_PORT}"
# Tailscale Funnel exposes only this keyed loopback listener, never 28202.
FUNNEL_PORT = 28203
FUNNEL_TARGET = f"http://127.0.0.1:{FUNNEL_PORT}"
CONTROL_PREFIX = "/api/external-connection"
_WORKSHOP_SHELL_PATHS = frozenset({
    "/",
    "/setting", "/setting/",
    "/illust", "/illust/",
    "/emotion", "/emotion/",
    "/asset", "/asset/",
    "/bg-asset", "/bg-asset/",
    "/lora", "/lora/",
    "/lab", "/lab/",
})


class WorkshopAccessPolicy:
    """Keep port 28201 local-only unless the user explicitly enables its Tailscale Serve address."""

    def __init__(self, host: str = "127.0.0.1", port: int = WORKSHOP_PORT) -> None:
        self.local_hosts = frozenset({f"{host}:{port}".lower(), f"localhost:{port}".lower()})
        self.local_origins = frozenset({f"http://{item}" for item in self.local_hosts})
        self._tailscale_authority: str | None = None

    @property
    def tailscale_authority(self) -> str | None:
        return self._tailscale_authority

    @property
    def tailscale_url(self) -> str | None:
        return f"https://{self._tailscale_authority}" if self._tailscale_authority else None

    def set_tailscale_url(self, url: str | None) -> None:
        if not isinstance(url, str):
            self._tailscale_authority = None
            return
        parsed = urlsplit(url.strip())
        if parsed.scheme.lower() != "https" or not parsed.hostname or parsed.username or parsed.password:
            self._tailscale_authority = None
            return
        authority = parsed.netloc.strip().lower()
        self._tailscale_authority = authority or None

    def is_allowed_host(self, host: str) -> bool:
        normalized = host.strip().lower()
        if normalized in self.local_hosts:
            return True
        return self._tailscale_authority is not None and normalized == self._tailscale_authority

    def expected_origin_for_host(self, host: str) -> str | None:
        normalized = host.strip().lower()
        if normalized in self.local_hosts:
            return f"http://{normalized}"
        if self._tailscale_authority is not None and normalized == self._tailscale_authority:
            return f"https://{self._tailscale_authority}"
        return None

    def is_allowed_origin(self, origin: str, host: str) -> bool:
        normalized_origin = origin.strip().lower()
        normalized_host = host.strip().lower()
        if normalized_host in self.local_hosts:
            return normalized_origin in self.local_origins
        if self._tailscale_authority is not None and normalized_host == self._tailscale_authority:
            return normalized_origin == f"https://{self._tailscale_authority}"
        return False

    def is_allowed_request_origin(self, request: web.Request) -> bool:
        origin = request.headers.get("Origin")
        if not origin:
            return False
        expected = self.expected_origin_for_host(request.host)
        return expected is not None and origin.strip().lower() == expected

    def allows_cross_site_navigation(self, request: web.Request) -> bool:
        if self._tailscale_authority is None:
            return False
        return (
            request.host.strip().lower() == self._tailscale_authority
            and request.method in {"GET", "HEAD"}
            and request.path in _WORKSHOP_SHELL_PATHS
            and request.headers.get("Sec-Fetch-Mode") == "navigate"
            and request.headers.get("Sec-Fetch-Dest") == "document"
        )


WORKSHOP_ACCESS_KEY = web.AppKey("workshop_access", WorkshopAccessPolicy)
EXTERNAL_ROUTES = (
    ("POST", "/prompt"),
    ("GET", "/history"),
    ("GET", "/history/{prompt_id}"),
    ("GET", "/view"),
    ("GET", "/ws"),
    ("GET", "/queue"),
    ("GET", "/object_info"),
    ("GET", "/object_info/{node_class}"),
    ("GET", "/system_stats"),
    ("GET", "/embeddings"),
    ("GET", "/extensions"),
    ("POST", "/api/lighbd/enqueue"),
    ("GET", "/api/lighbd/session/{sid}"),
    ("GET", "/api/lighbd/image/{pid}"),
    ("POST", "/api/lighbd/reroll"),
    ("GET", "/api/illustration_context/session/{sid}/manifest"),
    ("GET", "/s/{key}"),
    ("GET", "/api/illustration_context/bridge/health"),
    ("GET", "/api/illustration_context/bridge/bots"),
    ("POST", "/api/illustration_context/bridge/bots"),
    ("GET", "/api/illustration_context/bridge/sessions"),
    ("POST", "/api/illustration_context/bridge/client-log"),
    ("GET", "/api/illustration_context/bridge/session/{sid}"),
    ("POST", "/api/illustration_context/bridge/session/{sid}/cancel"),
    ("GET", "/api/illustration_context/bridge/session/{sid}/image/{slot}"),
    ("GET", "/api/illustration_context/bridge/simple-roster"),
    ("POST", "/api/illustration_context/bridge/simple-cut"),
    ("GET", "/api/illustration_context/bridge/llm/poll"),
    ("POST", "/api/illustration_context/bridge/llm/job/{job_id}/event"),
    ("POST", "/ai/generate-image"),
    ("POST", "/nai/ai/generate-image"),
    ("GET", "/user/subscription"),
    ("GET", "/user/data"),
)
_EXTERNAL_PATTERNS = tuple(
    (method, re.compile(re.sub(r"\{[^}]+\}", "[^/]+", path)))
    for method, path in EXTERNAL_ROUTES
)


def allowed_external_path(path: str, method: str) -> bool:
    method = "GET" if method == "HEAD" else method
    return any(method == allowed and pattern.fullmatch(path) for allowed, pattern in _EXTERNAL_PATTERNS)


def split_funnel_path(path: str) -> tuple[str, str]:
    """Split /k/<key>/<rest> into (key, /<rest>); both are empty for any other path."""
    if not path.startswith("/k/"):
        return "", ""
    key, separator, rest = path[3:].partition("/")
    return (key, "/" + rest) if separator else ("", "")


def funnel_external_path(path: str, method: str) -> str | None:
    """Allowlisted path for a Funnel request whose /k/<key> is already removed.

    The issued address ends with /api, so one leading /api is dropped when the
    path is not an external route by itself.
    """
    for candidate in (path, path[4:] if path.startswith("/api/") else ""):
        if candidate and allowed_external_path(candidate, method):
            return candidate
    return None


def allowed_external_control(path: str, method: str) -> bool:
    return (method == "GET" and path == CONTROL_PREFIX + "/status") or (
        method == "POST" and bool(re.fullmatch(
            re.escape(CONTROL_PREFIX)
            + r"/(?:(?:tunnel|tailscale|workshop-tailscale)/(?:start|stop|restart)|funnel/(?:start|stop))", path,
        ))
    )


def register_external_connection_control(server) -> None:
    """Reuse the existing tunnel lifecycle in the shared worker for 28202, optional 28201 Tailscale Serve and Funnel."""
    server._TUNNEL_TARGET = EXTERNAL_TARGET
    server._TAILSCALE_SERVE_HTTPS_PORT = EXTERNAL_PORT
    server._TAILSCALE_SERVE_TARGET = EXTERNAL_TARGET
    lock = asyncio.Lock()
    unavailable_tailscale = {
        "status": "unavailable",
        "url": None,
        "error": "Tailscale을 설치하고 로그인한 뒤 다시 시도하세요.",
    }

    def parse_json_response(kind: str, response: web.Response) -> dict:
        result = json.loads(response.body)
        if not isinstance(result, dict):
            raise ValueError(f"{kind} 상태 응답이 객체가 아닙니다.")
        return result

    async def connection_status(kind):
        if kind in {"tailscale", "workshop_tailscale", "funnel"} and not server._tailscale_bin():
            return dict(unavailable_tailscale)
        if kind == "funnel":
            if hasattr(server, "_tailscale_funnel_status_for"):
                return parse_json_response(kind, await server._tailscale_funnel_status_for(FUNNEL_TARGET))
            return {"status": "stopped", "url": None}
        if kind == "workshop_tailscale":
            if hasattr(server, "_tailscale_serve_status_for"):
                response = await server._tailscale_serve_status_for(WORKSHOP_PORT, WORKSHOP_TARGET)
                return parse_json_response(kind, response)
            return {"status": "stopped", "url": None}
        response = await getattr(server, f"handle_api_{kind}_status")(None)
        return parse_json_response(kind, response)

    async def current_tunnel_url():
        state = await connection_status("tunnel")
        if state.get("status") == "error":
            raise RuntimeError(state.get("error") or "tunnel 연결 상태를 확인할 수 없습니다.")
        return state.get("url") if state.get("status") == "running" else None

    reachability = TunnelReachability(
        current_tunnel_url, ssl_context_factory=lambda: build_cloudflared_ssl_contexts()[0][1],
    )
    server.app.on_shutdown.append(reachability.close)
    preparing: set[asyncio.Task] = set()
    tunnel_stops = 0

    async def cancel_tunnel_issue(_app=None):
        """Drop addresses that are still waiting for cloudflared to be ready."""
        nonlocal tunnel_stops
        tunnel_stops += 1
        for task in preparing:
            task.cancel()

    server.app.on_shutdown.append(cancel_tunnel_issue)

    def with_reachability(tunnel):
        result = reachability.snapshot(tunnel.get("url"))
        return {**tunnel, "reachability": result} if result else tunnel

    async def safe_connection_status(kind):
        # One provider being unreachable (for example Tailscale's daemon still
        # starting) must not hide the other provider's state from the UI.
        try:
            return await connection_status(kind)
        except Exception as exc:
            print(
                f"[EXTERNAL] {kind} 상태 조회 실패: "
                f"error={type(exc).__name__}: {exc}"
            )
            return {"status": "error", "url": None,
                    "error": str(exc) or f"{kind} 연결 상태를 확인할 수 없습니다."}

    async def safe_tailscale_statuses():
        if not server._tailscale_bin():
            return dict(unavailable_tailscale), dict(unavailable_tailscale), dict(unavailable_tailscale)
        if hasattr(server, "_tailscale_serve_status_data") and hasattr(server, "_tailscale_serve_status_for"):
            try:
                data = await server._tailscale_serve_status_data()
            except Exception as exc:
                print(
                    "[EXTERNAL] tailscale 상태 조회 실패: "
                    f"error={type(exc).__name__}: {exc}"
                )
                error_state = {
                    "status": "error",
                    "url": None,
                    "error": str(exc) or "tailscale 연결 상태를 확인할 수 없습니다.",
                }
                return dict(error_state), dict(error_state), dict(error_state)
            try:
                external_response = await server._tailscale_serve_status_for(
                    EXTERNAL_PORT, EXTERNAL_TARGET, data=data,
                )
                external_state = parse_json_response("tailscale", external_response)
            except Exception as exc:
                external_state = {
                    "status": "error",
                    "url": None,
                    "error": str(exc) or "tailscale 연결 상태를 확인할 수 없습니다.",
                }
            try:
                workshop_response = await server._tailscale_serve_status_for(
                    WORKSHOP_PORT, WORKSHOP_TARGET, data=data,
                )
                workshop_state = parse_json_response("workshop_tailscale", workshop_response)
            except Exception as exc:
                workshop_state = {
                    "status": "error",
                    "url": None,
                    "error": str(exc) or "공방 고정 주소 상태를 확인할 수 없습니다.",
                }
            try:
                funnel_response = await server._tailscale_funnel_status_for(FUNNEL_TARGET, data=data)
                funnel_state = parse_json_response("funnel", funnel_response)
            except Exception as exc:
                funnel_state = {
                    "status": "error",
                    "url": None,
                    "error": str(exc) or "공개 고정 주소 상태를 확인할 수 없습니다.",
                }
            return external_state, workshop_state, funnel_state
        return await asyncio.gather(
            safe_connection_status("tailscale"),
            safe_connection_status("workshop_tailscale"),
            safe_connection_status("funnel"),
        )

    async def status(request):
        if request.query.get("check") == "1":
            reachability.check_now()
        # Status reads must not block behind a long-running start/stop lock.
        tunnel, (tailscale, workshop_tailscale, funnel) = await asyncio.gather(
            safe_connection_status("tunnel"),
            safe_tailscale_statuses(),
        )
        return web.json_response({
            "tunnel": with_reachability(tunnel),
            "tailscale": tailscale,
            "workshop_tailscale": workshop_tailscale,
            "funnel": funnel,
        })

    async def other_connection_error(kind):
        """Error response when the other address prevents issuing this one."""
        other = "tailscale" if kind == "tunnel" else "tunnel"
        try:
            state = await connection_status(other)
        except Exception as exc:
            print(
                f"[EXTERNAL] {other} 상태 조회 실패: "
                f"error={type(exc).__name__}: {exc}"
            )
            return web.json_response(
                {"error": f"{other} 연결 상태를 확인할 수 없습니다: {exc}"},
                status=503,
            )
        if state.get("status") == "running":
            return web.json_response({"error": "사용 중인 다른 주소의 연결을 먼저 종료하세요."}, status=409)
        if state.get("status") == "error":
            return web.json_response({"error": state.get("error") or "다른 주소의 연결 상태를 확인할 수 없습니다."}, status=503)
        return None

    async def change(request):
        kind, action = request.match_info["kind"], request.match_info["action"]
        if kind != "tunnel" and action == "stop" and not server._tailscale_bin():
            # Without Tailscale there is no connection to end, so shutdown must not report a failure.
            return web.json_response({"status": "stopped"})
        start_options = {}
        stops = tunnel_stops
        if kind == "tunnel" and action == "stop":
            await cancel_tunnel_issue()
        elif kind == "tunnel":
            # A download can take long: wait before taking the lock and before stopping the current address.
            error = await other_connection_error(kind)
            if error is not None:
                return error
            task = asyncio.create_task(server._ensure_cloudflared())
            preparing.add(task)
            try:
                await asyncio.wait({task})
                if not task.cancelled():
                    start_options["cf_bin"] = task.result()
            except RuntimeError as exc:
                return web.json_response({"error": str(exc)}, status=503)
            finally:
                task.cancel()
                preparing.discard(task)
        async with lock:
            if kind == "tunnel" and action != "stop" and stops != tunnel_stops:
                return web.json_response({"error": "연결을 종료하여 주소 발급을 취소했습니다."}, status=409)
            if kind == "funnel":
                # Independent of the one-address rule: it has its own listener and port.
                if action == "start":
                    return await server._tailscale_serve_start_for(None, FUNNEL_TARGET, subcommand="funnel")
                return await server._tailscale_funnel_stop_for(FUNNEL_TARGET)
            if kind == "workshop-tailscale":
                if action == "restart":
                    response = await server._tailscale_serve_stop_for(WORKSHOP_PORT, WORKSHOP_TARGET)
                    if response.status >= 400:
                        return response
                    action = "start"
                handler = (
                    server._tailscale_serve_start_for
                    if action == "start"
                    else server._tailscale_serve_stop_for
                )
                return await handler(WORKSHOP_PORT, WORKSHOP_TARGET)
            if action != "stop":
                error = await other_connection_error(kind)
                if error is not None:
                    return error
            if action == "restart":
                response = await getattr(server, f"handle_api_{kind}_stop")(request)
                if response.status >= 400:
                    return response
                if kind == "tunnel":
                    reachability.stop()
                action = "start"
            response = await getattr(server, f"handle_api_{kind}_{action}")(request, **start_options)
            if kind != "tunnel" or response.status >= 400:
                return response
            if action == "stop":
                reachability.stop()
                return response
            tunnel = parse_json_response(kind, response)
            if tunnel.get("url"):
                reachability.start(tunnel["url"])
            return web.json_response(with_reachability(tunnel), status=response.status)

    server.app.router.add_get(CONTROL_PREFIX + "/status", status)
    server.app.router.add_post(CONTROL_PREFIX + "/{kind:tunnel|tailscale|workshop-tailscale}/{action:start|stop|restart}", change)
    server.app.router.add_post(CONTROL_PREFIX + "/{kind:funnel}/{action:start|stop}", change)
