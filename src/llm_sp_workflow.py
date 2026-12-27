"""Run the configured local LLM workflow through the local Comfy queue."""
from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import os
import re
import secrets
from contextlib import suppress
from pathlib import Path
import time
import uuid

import aiohttp

from app_paths import SOURCE_DIR, config_root, data_root
from llm_settings import (
    LLM_SP,
    LLM_SP_DEFAULT_REASONING_EFFORT,
    LLM_SP_DEFAULT_THINKING_MODE,
    LLM_SP_DEFAULT_VISION_DEVICE,
    LLM_SP_DEFAULT_WORKFLOW,
    LLM_SP_SLOTS,
    local_workflow_spec,
    normalize_sp_slot_id,
    read_object,
    validate_context_size,
    validate_local_reasoning_effort,
    validate_local_thinking_mode,
    validate_local_vision_device,
    validate_local_workflow,
)


def _format_workflow_error_details(details: object, max_chars: int = 800) -> str:
    text = str(details or "").strip()
    if not text:
        return "Comfy 실행 로그를 확인하세요."
    if len(text) <= max_chars:
        return text
    separator = "\n...\n"
    head_len = min(240, max(0, (max_chars - len(separator)) // 3))
    tail_len = max_chars - len(separator) - head_len
    return f"{text[:head_len].rstrip()}{separator}{text[-tail_len:].lstrip()}"


def _parse_image_url_part(part: dict) -> tuple[str, str, str]:
    image_url = part.get("image_url", {})
    url = image_url.get("url", "") if isinstance(image_url, dict) else image_url
    if not isinstance(url, str) or not url.startswith("data:image/") or ";base64," not in url:
        raise ValueError("LLM_SP에는 Base64 이미지 데이터를 전달하세요.")
    header, encoded = url.split(",", 1)
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("LLM_SP 이미지의 Base64 형식이 올바르지 않습니다.") from None
    if not raw:
        raise ValueError("LLM_SP 이미지가 비어 있습니다.")
    return url, header[5:].split(";")[0], encoded


def extract_image_data_uris(messages: list) -> list[str]:
    """Extract validated base64 data:image URIs from multimodal messages."""
    uris: list[str] = []
    for message in messages or []:
        content = message.get("content", "")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        for part in parts or []:
            if part.get("type") == "image_url":
                url, _media_type, _encoded = _parse_image_url_part(part)
                uris.append(url)
    return uris


def build_request(messages: list) -> dict:
    """Convert the engine's multimodal message format to the node's JSON contract."""
    paragraphs, images, history_ranges = [], [], []
    prompt_length = 0
    for message in messages:
        content = message.get("content", "")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        text, ranges = [], []
        text_length = 0
        for part in parts or []:
            if part.get("type") == "text":
                value = part.get("text", "")
                for start, end, label in getattr(value, "variable_spans", ()):
                    if label in {"과거 대화", "대사 귀속용 과거 대화"}:
                        ranges.append((text_length + start, text_length + end))
                text.append(str(value))
                text_length += len(str(value)) + 1
            elif part.get("type") == "image_url":
                _url, media_type, encoded = _parse_image_url_part(part)
                raw = base64.b64decode(encoded, validate=True)
                images.append({"encoding": "base64", "media_type": media_type,
                               "sha256": hashlib.sha256(raw).hexdigest(), "data": encoded})
            else:
                raise ValueError("LLM_SP는 텍스트와 이미지 입력만 지원합니다.")
        if text:
            joined = "\n".join(text)
            paragraph = joined.strip()
            if paragraph:
                prefix = f"{message.get('role', 'user').upper()}:\n" if len(messages) > 1 else ""
                left = len(joined) - len(joined.lstrip())
                right = left + len(paragraph)
                for start, end in ranges:
                    if max(start, left) < min(end, right):
                        history_ranges.append([prompt_length + len(prefix) + max(start, left) - left,
                                               prompt_length + len(prefix) + min(end, right) - left])
                paragraphs.append(prefix + paragraph)
                prompt_length += len(prefix) + len(paragraph) + 2
    max_images = int(LLM_SP.get("max_images", 10))
    if len(images) > max_images:
        raise ValueError(f"LLM_SP에는 이미지를 최대 {max_images}장까지 추가할 수 있습니다.")
    if not paragraphs:
        raise ValueError("LLM_SP 분석 프롬프트를 입력하세요.")
    schema = "soya.gemma4.vision.v2" if len(images) > 1 else "soya.gemma4.vision.v1"
    payload = {"schema": schema, "prompt": "\n\n".join(paragraphs)}
    if len(images) == 1:
        payload["image"] = images[0]
    elif len(images) > 1:
        payload["images"] = images
    if history_ranges:
        payload["history_ranges"] = history_ranges
    return payload


async def _ensure_comfy_memory_freed_for_cold_start(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    backend: str,
) -> None:
    if backend != "strata":
        return
    from comfy_runtime import (
        ComfyRuntimeApiError,
        post_comfy_free,
        read_comfy_memory_status,
        wait_for_comfy_memory_cleanup,
    )

    try:
        status = await read_comfy_memory_status(session, base_url)
        if status is None or status.get("strata_alive"):
            return
        # ComfyUI would apply /free after that job and stop a Strata server it just
        # started. The Strata node evicts ComfyUI models itself before loading.
        if int(status.get("queue_running") or 0) or int(status.get("queue_pending") or 0):
            return
        ram_before = status.get("available_ram_mib")
        await post_comfy_free(session, base_url)
        _confirmed, current = await wait_for_comfy_memory_cleanup(session, base_url)
    except (ComfyRuntimeApiError, aiohttp.ClientError, TimeoutError):
        return
    if current is None:
        return
    ram_after = current.get("available_ram_mib")

    logging.getLogger(__name__).info(
        "Comfy memory freed before Strata cold start: available_ram_mib %s -> %s",
        f"{ram_before:.1f}" if isinstance(ram_before, (int, float)) else "unknown",
        f"{ram_after:.1f}" if isinstance(ram_after, (int, float)) else "unknown",
    )


async def preencode_vision_images(
    image_urls: list[str],
    *,
    local_workflow: str = LLM_SP_DEFAULT_WORKFLOW,
    project_root: Path = SOURCE_DIR,
) -> dict | None:
    """Best-effort CPU Vision cache warm-up via ComfyUI's Strata bridge route."""
    if not image_urls:
        return None
    try:
        workflow_spec = local_workflow_spec(validate_local_workflow(local_workflow))
        if workflow_spec.get("backend") != "strata":
            return None
        from configuration import config_path, read_config
        from comfy_runtime import DEFAULT_COMFY_PORTS

        config = await asyncio.to_thread(read_config, config_path(project_root))
        port = int(config.get("comfyui_port", DEFAULT_COMFY_PORTS[1]))
        host = os.environ.get("REAL_COMFY_HOST", "127.0.0.1")
        url = f"http://{host}:{port}/soya/local_llm/vision/preencode"
        timeout = aiohttp.ClientTimeout(total=120, connect=3)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, json={"images": list(image_urls[:10])}) as response:
                if response.status != 200:
                    return None
                data = await response.json()
                return data if isinstance(data, dict) else None
    except (aiohttp.ClientError, TimeoutError, OSError, ValueError):
        return None


async def analyze(messages: list, *, slot_id: str = LLM_SP["id"], reasoning_budget: int = 2048,
                  context_size: int = LLM_SP["context_size"],
                  vram_headroom_mib: int = LLM_SP["vram_headroom_mib"],
                  local_workflow: str = LLM_SP_DEFAULT_WORKFLOW,
                  local_thinking_mode: str = LLM_SP_DEFAULT_THINKING_MODE,
                  local_reasoning_effort: str = LLM_SP_DEFAULT_REASONING_EFFORT,
                  local_vision_device: str = LLM_SP_DEFAULT_VISION_DEVICE,
                  project_root: Path = SOURCE_DIR, on_event=None, metadata=None, preload_only: bool = False) -> str:
    started = time.monotonic()
    metadata = metadata if metadata is not None else {}
    slot_id = normalize_sp_slot_id(slot_id)
    profile = LLM_SP_SLOTS[slot_id]
    local_workflow = validate_local_workflow(local_workflow)
    workflow_spec = local_workflow_spec(local_workflow)
    local_thinking_mode = validate_local_thinking_mode(local_thinking_mode)
    local_reasoning_effort = validate_local_reasoning_effort(local_reasoning_effort)
    local_vision_device = validate_local_vision_device(local_vision_device)
    context_size = validate_context_size(context_size)
    if type(reasoning_budget) is not int or reasoning_budget not in LLM_SP["reasoning_budgets"]:
        raise ValueError("Local LLM reasoning budget must be 1024, 2048, or 4096 tokens")
    payload = {} if preload_only else build_request(messages)
    from configuration import config_path, read_config
    config = await asyncio.to_thread(read_config, config_path(project_root))
    workflow_binding = workflow_spec["workflow_binding"]
    workflow_filename = workflow_spec["workflow_filename"]
    workflow_label = workflow_spec["workflow_name"]
    node_type = workflow_spec["node_type"]
    backend = workflow_spec.get("backend", "llamacpp")
    active_path = "/soya/local_llm/generation/active" if backend == "strata" else "/llamacpp/generation/active"
    cancel_path = "/soya/local_llm/generation/cancel" if backend == "strata" else "/llamacpp/generation/cancel"
    configured_path = config.get(workflow_binding)
    workflow_path = Path(configured_path) if configured_path else data_root(project_root) / "comfy/user/default/workflows" / workflow_filename
    if not workflow_path.is_file():
        raise ValueError(f"{workflow_label} 워크플로우를 먼저 설치하세요.")
    workflow = await asyncio.to_thread(read_object, workflow_path)
    # Conversion only needs the graph structure. Its endpoint has a 1 MiB limit,
    # so neither the example image nor this request belongs in that upload.
    targets = [node for node in workflow.get("nodes", []) if node.get("type") == node_type]
    if len(targets) != 1:
        raise ValueError(f"{workflow_label} 워크플로우에 로컬 LLM 분석 노드({node_type})가 하나 있어야 합니다.")
    widgets = targets[0].get("widgets_values")
    if isinstance(widgets, list):
        if len(widgets) > 0:
            widgets[0] = ""
        if len(widgets) > 1:
            widgets[1] = context_size
    named_widgets = targets[0].get("widgets_values_named")
    if isinstance(named_widgets, dict):
        if "prompt_json" in named_widgets:
            named_widgets["prompt_json"] = ""
        if "context_size" in named_widgets:
            named_widgets["context_size"] = context_size
    node_id = str(targets[0]["id"])
    from comfy_runtime import DEFAULT_COMFY_PORTS
    port = int(config.get("comfyui_port", DEFAULT_COMFY_PORTS[1]))
    host = os.environ.get("REAL_COMFY_HOST", "127.0.0.1")
    base_url = f"http://{host}:{port}"
    prompt_id = None
    client_id = str(uuid.uuid4())
    websocket = None
    live_identity = None
    live_started_at_ms = None
    live_terminal = False
    retired_executions = set()
    last_sequence = -1
    emitted = b""
    emitted_reasoning = b""
    completed = False
    timeout = aiohttp.ClientTimeout(total=30, connect=5)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def request(method, path, **kwargs):
            async with session.request(method, base_url + path, **kwargs) as response:
                if response.status != 200:
                    # Node validation responses can echo the image and prompt.
                    if response.status == 413:
                        raise RuntimeError(f"ComfyUI {path} 요청 크기가 서버의 허용 한도를 초과했습니다. (HTTP 413)")
                    raise RuntimeError(f"ComfyUI {path} 요청 실패 (HTTP {response.status}). 워크플로우와 노드 설치를 확인하세요.")
                return await response.json()

        async def emit_text(text):
            if text and on_event is not None:
                metadata.setdefault("ttft", time.monotonic() - started)
                await on_event({"type": "delta", "text": text, "ttft": metadata["ttft"]})

        async def emit_reasoning(text):
            if text and on_event is not None:
                metadata.setdefault("ttft", time.monotonic() - started)
                await on_event({"type": "delta", "reasoning": text, "ttft": metadata["ttft"]})

        def capture_usage(usage):
            if not isinstance(usage, dict):
                return
            # llama.cpp completion_tokens already includes thinking tokens.
            for key in ("completion_tokens", "prompt_tokens", "total_tokens"):
                value = usage.get(key)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    metadata[key] = value

        async def receive_snapshot(snapshot):
            nonlocal live_identity, last_sequence, emitted, emitted_reasoning
            nonlocal live_started_at_ms, live_terminal
            if (not isinstance(snapshot, dict) or snapshot.get("prompt_id") != prompt_id
                    or str(snapshot.get("node_id")) != node_id):
                return
            execution_id = snapshot.get("execution_id")
            sequence = snapshot.get("sequence")
            if not isinstance(execution_id, str) or not isinstance(sequence, int):
                return
            if execution_id in retired_executions:
                return
            started_at_ms = snapshot.get("started_at_ms")
            if live_identity is not None and execution_id != live_identity["execution_id"]:
                # The Gemma node counts input (possibly multiple times while
                # fitting history) before generating. Each count publishes its
                # own execution ID for the same Comfy prompt and node. Follow
                # the next execution until actual output has begun.
                newer = (type(started_at_ms) is int and type(live_started_at_ms) is int
                         and started_at_ms > live_started_at_ms)
                if emitted or emitted_reasoning or not (live_terminal or newer):
                    return
                retired_executions.add(live_identity["execution_id"])
                last_sequence = -1
                live_started_at_ms = None
            if sequence <= last_sequence:
                return
            live_identity = {"execution_id": execution_id, "prompt_id": prompt_id, "node_id": node_id}
            if live_started_at_ms is None:
                live_started_at_ms = started_at_ms
            live_terminal = snapshot.get("terminal") is True
            last_sequence = sequence
            capture_usage(snapshot.get("usage"))
            if snapshot.get("finish_reason"):
                metadata["finish_reason"] = snapshot["finish_reason"]
            for pane_name in ("thinking", "response"):
                pane = snapshot.get(pane_name) or {}
                tail = str(pane.get("text") or "").encode("utf-8")
                total = pane.get("total_bytes", len(tail))
                if not isinstance(total, int):
                    continue
                previous = emitted_reasoning if pane_name == "thinking" else emitted
                offset = total - len(tail)
                # Cumulative UTF-8 tails may overlap. History fills reconnect gaps.
                if 0 <= offset <= len(previous) < total and tail.startswith(previous[offset:]):
                    delta = tail[len(previous) - offset:]
                    if pane_name == "thinking":
                        emitted_reasoning += delta
                        metadata["reasoning_text"] = emitted_reasoning.decode("utf-8")
                        metadata["reasoning_chars"] = len(metadata["reasoning_text"])
                        await emit_reasoning(delta.decode("utf-8"))
                    else:
                        emitted += delta
                        await emit_text(delta.decode("utf-8"))

        try:
            async with asyncio.timeout(1800):
                graph = await request("POST", "/workflow/convert", json=workflow)
                if not isinstance(graph, dict) or graph.get(node_id, {}).get("class_type") != node_type:
                    raise RuntimeError(f"{workflow_label} 워크플로우를 API 형식으로 변환하지 못했습니다.")
                # Attach the JSON/Base64 request only to the execution endpoint.
                # The slot owns workflow, thinking mode, context, reasoning budget, and VRAM headroom.
                graph[node_id]["inputs"]["prompt_json"] = json.dumps(payload, ensure_ascii=False)
                graph[node_id]["inputs"]["context_size"] = context_size
                graph[node_id]["inputs"]["vram_headroom_mib"] = vram_headroom_mib
                if workflow_spec.get("reasoning_control") == "effort":
                    graph[node_id]["inputs"]["reasoning_effort"] = local_reasoning_effort
                    graph[node_id]["inputs"]["thinking_mode"] = "off" if local_reasoning_effort == "off" else "on"
                else:
                    graph[node_id]["inputs"]["thinking_mode"] = local_thinking_mode
                    graph[node_id]["inputs"]["reasoning_budget"] = str(reasoning_budget)
                if workflow_spec.get("supports_vision_device"):
                    graph[node_id]["inputs"]["vision_device"] = local_vision_device
                graph[node_id]["inputs"]["preload_only"] = preload_only
                # API submissions do not run the UI's seed randomization widget.
                seed = secrets.randbelow(2 ** 31)
                graph[node_id]["inputs"]["seed"] = seed
                metadata["seed"] = seed
                logging.getLogger(__name__).info(
                    "Local LLM request: slot=%s workflow=%s thinking=%s effort=%s vision=%s seed=%s",
                    slot_id, local_workflow, local_thinking_mode, local_reasoning_effort, local_vision_device, seed,
                )
                if on_event is not None:
                    websocket = await session.ws_connect(base_url + "/ws", params={"clientId": client_id}, heartbeat=20)
                await _ensure_comfy_memory_freed_for_cold_start(session, base_url, backend=backend)
                # Know the exact job ID even if the submit response is interrupted.
                prompt_id = str(uuid.uuid4())
                submitted = await request("POST", "/prompt", json={"prompt": graph, "client_id": client_id, "prompt_id": prompt_id})
                if submitted.get("prompt_id") != prompt_id:
                    raise RuntimeError(f"ComfyUI가 {workflow_label} 작업 ID를 올바르게 반환하지 않았습니다.")
                next_history = time.monotonic() + 0.5
                next_connect = 0.0
                while True:
                    now = time.monotonic()
                    if on_event is not None and websocket is None and now >= next_connect:
                        next_connect = now + 2
                        try:
                            websocket = await session.ws_connect(base_url + "/ws", params={"clientId": client_id}, heartbeat=20)
                            restored = await request("GET", active_path, params={"client_id": client_id})
                            for snapshot in restored.get("executions", []):
                                await receive_snapshot(snapshot)
                        except (aiohttp.ClientError, RuntimeError, TimeoutError):
                            if websocket is not None:
                                await websocket.close()
                                websocket = None
                    if websocket is not None:
                        try:
                            event = await websocket.receive(timeout=0.5)
                            if event.type == aiohttp.WSMsgType.TEXT:
                                frame = event.json()
                                if frame.get("type") in {"llamacpp.generation", "soya.local_llm.generation"}:
                                    await receive_snapshot(frame.get("data"))
                            elif event.type in {aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR}:
                                await websocket.close()
                                websocket = None
                        except TimeoutError:
                            pass
                        except aiohttp.ClientError:
                            await websocket.close()
                            websocket = None
                    else:
                        await asyncio.sleep(0.5)
                    if time.monotonic() < next_history:
                        continue
                    next_history = time.monotonic() + 1
                    history = await request("GET", f"/history/{prompt_id}")
                    record = history.get(prompt_id)
                    if record:
                        status = record.get("status", {})
                        if status.get("status_str") == "error":
                            completed = True
                            details = next((item[1].get("exception_message", "") for item in status.get("messages", [])
                                            if item[0] == "execution_error"), "")
                            overflow = re.search(
                                r"request input plus requested output exceeds the effective slot context by (\d+) tokens",
                                str(details),
                            )
                            if overflow:
                                raise RuntimeError(
                                    f"로컬 LLM 컨텍스트 한도 초과: 입력과 요청한 응답이 한도를 {int(overflow[1]):,}토큰 초과했습니다. "
                                    f"{profile['label']}의 '컨텍스트'를 늘리거나 입력을 줄이세요."
                                )
                            if (payload.get("schema") == "soya.gemma4.vision.v2"
                                    and "Expected a soya.gemma4.vision.v1 JSON request." in str(details)):
                                raise RuntimeError(
                                    "다중 이미지 분석을 사용하려면 업데이트에서 comfyui-soya-custom-nodes를 최신 버전으로 "
                                    "업데이트한 뒤 Comfy #1을 재시작하세요."
                                )
                            raise RuntimeError(f"{workflow_label} 워크플로우 실행 실패: {_format_workflow_error_details(details)}")
                        node_output = record.get("outputs", {}).get(node_id, {})
                        output = node_output.get("text", [])
                        if status.get("completed"):
                            completed = True
                            details = node_output.get("soya_local_llm") or node_output.get("soya_gemma4") or []
                            if details and isinstance(details[0], dict):
                                details = details[0]
                                capture_usage(details.get("usage"))
                                if isinstance(details.get("context_budget"), dict):
                                    metadata["context_budget"] = details["context_budget"]
                                if details.get("finish_reason"):
                                    metadata["finish_reason"] = details["finish_reason"]
                                reasoning = str(details.get("reasoning_text") or "")
                                metadata.update(reasoning_text=reasoning, reasoning_chars=len(reasoning))
                                full_reasoning = reasoning.encode("utf-8")
                                if full_reasoning.startswith(emitted_reasoning):
                                    await emit_reasoning(full_reasoning[len(emitted_reasoning):].decode("utf-8"))
                            text = output if isinstance(output, str) else "\n".join(output)
                            if not text.strip():
                                raise RuntimeError(f"{workflow_label} 워크플로우의 분석 응답이 비어 있습니다.")
                            full_text = text.encode("utf-8")
                            if full_text.startswith(emitted):
                                await emit_text(full_text[len(emitted):].decode("utf-8"))
                            metadata["elapsed"] = time.monotonic() - started
                            if metadata.get("completion_tokens") is not None:
                                metadata["tps"] = metadata["completion_tokens"] / max(metadata["elapsed"], 0.001)
                            return text
        except aiohttp.ClientConnectorError:
            raise RuntimeError(f"Comfy #1에 연결할 수 없습니다. Comfy 실행 관리에서 Comfy #1을 실행하세요. (포트 {port})") from None
        except TimeoutError:
            raise RuntimeError(f"{workflow_label} 워크플로우 응답 시간이 초과되었습니다. Comfy 실행 로그를 확인하세요.") from None
        finally:
            if prompt_id and not completed:
                if live_identity and websocket is not None and not websocket.closed:
                    try:
                        async with session.post(base_url + cancel_path,
                                                params={"client_id": client_id}, json=live_identity,
                                                timeout=aiohttp.ClientTimeout(total=5)) as response:
                            if response.status not in (200, 202, 404, 409):
                                response.raise_for_status()
                    except (aiohttp.ClientError, TimeoutError):
                        logging.warning("LLM_SP generation cancellation could not be delivered: %s", prompt_id)
                try:
                    # Cancel only our job, including a job still waiting in the queue.
                    async with session.post(base_url + f"/api/jobs/{prompt_id}/cancel",
                                            timeout=aiohttp.ClientTimeout(total=5)) as response:
                        response.raise_for_status()
                except (aiohttp.ClientError, TimeoutError):
                    logging.warning("LLM_SP job cancellation could not be delivered: %s", prompt_id)
            if websocket is not None:
                await websocket.close()


async def stream(messages: list, *, slot_id: str = LLM_SP["id"], reasoning_budget: int = 2048,
                 context_size: int = LLM_SP["context_size"],
                 vram_headroom_mib: int = LLM_SP["vram_headroom_mib"],
                 local_workflow: str = LLM_SP_DEFAULT_WORKFLOW,
                 local_thinking_mode: str = LLM_SP_DEFAULT_THINKING_MODE,
                 local_reasoning_effort: str = LLM_SP_DEFAULT_REASONING_EFFORT,
                 local_vision_device: str = LLM_SP_DEFAULT_VISION_DEVICE,
                 project_root: Path = SOURCE_DIR):
    """Keep HTTP deadlines and cancellation in one task while callers consume deltas."""
    events = asyncio.Queue()

    async def run():
        metadata = {}
        try:
            text = await analyze(messages, slot_id=slot_id, reasoning_budget=reasoning_budget,
                                 context_size=context_size, vram_headroom_mib=vram_headroom_mib,
                                 local_workflow=local_workflow, local_thinking_mode=local_thinking_mode,
                                 local_reasoning_effort=local_reasoning_effort,
                                 local_vision_device=local_vision_device,
                                 project_root=project_root, on_event=events.put, metadata=metadata)
            await events.put({"type": "done", "text": text, **metadata})
        except Exception as exc:
            await events.put({"type": "error", "error": str(exc)})
        finally:
            events.put_nowait(None)

    task = asyncio.create_task(run())
    try:
        yield {"type": "start"}
        while (event := await events.get()) is not None:
            yield event
    finally:
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError):
            await task
