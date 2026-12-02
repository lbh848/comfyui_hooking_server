"""RisuAI plugin LLM relay bridge (long-poll job queue + streaming hub).

Allows Comfy Workshop's ``llm_risu`` slot to execute LLM calls through a
connected RisuAI / PocketRisu browser tab running ``soya comfy manager`` via
``Risuai.runLLMModel()``.

Process model:
- The external gateway (port 28202) forwards Risu plugin bridge routes to the
  shared ``internal_lora_runtime.py`` (``server.py``) worker, which owns the
  in-process ``RisuLlmBridge`` hub.
- When ``llm_service`` runs inside ``settings_server.py`` (e.g. LLM test modal
  or preset import classification on port 28201), ``configure_remote_hub``
  routes ``llm_risu`` calls over loopback HTTP to that same hub so all entry
  points share one live connection.
"""
from __future__ import annotations

import asyncio
import json
import secrets
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable

import aiohttp
from aiohttp import web

from llm_settings import LLM_RISU_DEFAULT_MODE, LLM_RISU_MODEL_MODES, risu_slot_display_model
from llm_token_usage import approx_tokens, output_token_stats


CLIENT_PRESENCE_TTL_SECONDS = 45.0
JOB_CLAIM_TIMEOUT_SECONDS = 15.0
MAX_POLL_WAIT_MS = 30_000
MIN_POLL_WAIT_MS = 1_000
DEFAULT_POLL_WAIT_MS = 25_000

DISCONNECTED_ERROR = (
    "RisuAI 플러그인의 공방 LLM 중계가 연결되어 있지 않습니다. "
    "RisuAI 탭을 열고 「soya comfy 플러그인」 → 「설정」 탭에서 "
    "「공방 LLM 중계」를 켜세요."
)
UNSUPPORTED_RUNTIME_ERROR = (
    "연결된 RisuAI 환경이 Plugin API v3 runLLMModel을 지원하지 않습니다. "
    "최신 RisuAI/PocketRisu 환경에서 다시 시도하세요."
)
CLAIM_TIMEOUT_ERROR = (
    "RisuAI 플러그인이 LLM 중계 작업을 수락하지 못했습니다. "
    "RisuAI 탭이 열려 있고 「공방 LLM 중계」가 켜져 있는지 확인하세요."
)

_OPEN_TAGS = ("<Thoughts>", "<think>")
_CLOSE_TAGS = {"<Thoughts>": "</Thoughts>", "<think>": "</think>"}


def _max_prefix_overlap(text: str, candidates: tuple[str, ...]) -> int:
    """Return length of the longest suffix of ``text`` that is a strict prefix of any candidate."""
    if not text:
        return 0
    max_keep = 0
    for tag in candidates:
        limit = min(len(text), len(tag) - 1)
        for length in range(limit, 0, -1):
            if text.endswith(tag[:length]):
                if length > max_keep:
                    max_keep = length
                break
    return max_keep


class RisuThoughtsSplitter:
    """Incrementally separate Risu ``<Thoughts>...</Thoughts>`` (or ``<think>...</think>``)
    blocks from visible assistant text while streaming.
    """

    def __init__(self) -> None:
        self._in_thoughts = False
        self._close_tag = ""
        self._buf = ""
        self._seen_any_content = False

    def feed(self, chunk: str) -> tuple[str, str]:
        """Consume a raw text chunk and return ``(text_delta, reasoning_delta)``."""
        if not chunk:
            return "", ""
        self._buf += chunk
        text_out: list[str] = []
        reasoning_out: list[str] = []

        while self._buf:
            if not self._in_thoughts:
                # Find earliest opening tag
                best_idx = -1
                best_tag = ""
                for tag in _OPEN_TAGS:
                    idx = self._buf.find(tag)
                    if idx != -1 and (best_idx == -1 or idx < best_idx):
                        best_idx = idx
                        best_tag = tag
                if best_idx != -1:
                    before = self._buf[:best_idx]
                    if before:
                        text_out.append(before)
                        self._seen_any_content = True
                    self._buf = self._buf[best_idx + len(best_tag):]
                    self._in_thoughts = True
                    self._close_tag = _CLOSE_TAGS[best_tag]
                    continue
                keep = _max_prefix_overlap(self._buf, _OPEN_TAGS)
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    text_out.append(self._buf[:emit_len])
                    self._seen_any_content = True
                    self._buf = self._buf[emit_len:]
                break
            else:
                close_idx = self._buf.find(self._close_tag)
                if close_idx != -1:
                    thought_part = self._buf[:close_idx]
                    if thought_part:
                        reasoning_out.append(thought_part)
                    self._buf = self._buf[close_idx + len(self._close_tag):]
                    # Trim a single leading newline immediately after </Thoughts>
                    if self._buf.startswith("\r\n"):
                        self._buf = self._buf[2:]
                    elif self._buf.startswith("\n"):
                        self._buf = self._buf[1:]
                    self._in_thoughts = False
                    self._close_tag = ""
                    continue
                keep = _max_prefix_overlap(self._buf, (self._close_tag,))
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    reasoning_out.append(self._buf[:emit_len])
                    self._buf = self._buf[emit_len:]
                break

        return "".join(text_out), "".join(reasoning_out)

    def finish(self) -> tuple[str, str]:
        """Flush any trailing partial buffer when the stream ends."""
        if not self._buf:
            return "", ""
        remainder = self._buf
        self._buf = ""
        if self._in_thoughts:
            return "", remainder
        return remainder, ""


def split_risu_thoughts(raw_text: str) -> tuple[str, str]:
    """Split a complete Risu response into ``(clean_text, reasoning_text)``."""
    splitter = RisuThoughtsSplitter()
    t1, r1 = splitter.feed(str(raw_text or ""))
    t2, r2 = splitter.finish()
    text = (t1 + t2).strip() if (r1 or r2) else (t1 + t2)
    reasoning = (r1 + r2).strip()
    return text, reasoning


def convert_messages_for_risu(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Comfy Workshop OpenAI-style messages into RisuAI ``OpenAIChat[]``."""
    converted: list[dict[str, Any]] = []
    for raw in messages or []:
        if not isinstance(raw, dict):
            continue
        role = str(raw.get("role") or "user").strip().lower()
        if role == "model":
            role = "assistant"
        elif role not in ("system", "user", "assistant"):
            role = "user"

        content = raw.get("content", "")
        text_parts: list[str] = []
        multimodals: list[dict[str, str]] = []

        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    text_parts.append(part)
                    continue
                if not isinstance(part, dict):
                    continue
                part_type = str(part.get("type") or "").strip().lower()
                if part_type == "text":
                    text_value = part.get("text")
                    if isinstance(text_value, str):
                        text_parts.append(text_value)
                elif part_type == "image_url":
                    image_url = part.get("image_url")
                    url = image_url.get("url", "") if isinstance(image_url, dict) else str(image_url or "")
                    url = url.strip()
                    if url.startswith("data:"):
                        multimodals.append({"type": "image", "base64": url})
                elif part_type == "image" and isinstance(part.get("base64"), str):
                    multimodals.append({"type": "image", "base64": part["base64"].strip()})
        else:
            text_parts.append(str(content))

        # Preserve any pre-attached multimodals
        existing_mm = raw.get("multimodals")
        if isinstance(existing_mm, list):
            for item in existing_mm:
                if isinstance(item, dict) and isinstance(item.get("base64"), str) and item["base64"].strip():
                    multimodals.append({
                        "type": str(item.get("type") or "image"),
                        "base64": item["base64"].strip(),
                    })

        entry: dict[str, Any] = {
            "role": role,
            "content": "\n\n".join(p for p in text_parts if p != "") if len(text_parts) > 1 else (text_parts[0] if text_parts else ""),
        }
        if multimodals:
            entry["multimodals"] = multimodals
        converted.append(entry)
    return converted


@dataclass
class BridgeClientState:
    client_id: str
    last_seen_monotonic: float
    last_seen_wall: float
    active_polls: int = 0
    plugin_version: str = ""
    run_llm_supported: bool = True
    last_model: str = ""


@dataclass
class BridgeJob:
    job_id: str
    messages: list[dict[str, Any]]
    risu_mode: str
    static_model: str
    created_at: float
    event_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    claimed_event: asyncio.Event = field(default_factory=asyncio.Event)
    claimed_by: str = ""
    claimed_at: float = 0.0
    cancelled: bool = False
    finished: bool = False


class RisuLlmBridge:
    """In-process long-poll broker between ``llm_service`` and RisuAI plugin."""

    def __init__(self) -> None:
        self._clients: dict[str, BridgeClientState] = {}
        self._jobs: dict[str, BridgeJob] = {}
        self._pending_job_ids: list[str] = []
        self._cond = asyncio.Condition()
        self._closed = False
        self._completed_count = 0
        self._error_count = 0
        self._last_model = ""
        self._last_error = ""

    def _prune_stale_clients(self, now: float) -> None:
        stale = [
            cid for cid, client in self._clients.items()
            if client.active_polls <= 0 and (now - client.last_seen_monotonic) > CLIENT_PRESENCE_TTL_SECONDS * 2
        ]
        for cid in stale:
            self._clients.pop(cid, None)

    def _active_clients(self, now: float | None = None) -> list[BridgeClientState]:
        now = time.monotonic() if now is None else now
        self._prune_stale_clients(now)
        return [
            client for client in self._clients.values()
            if client.active_polls > 0 or (now - client.last_seen_monotonic) <= CLIENT_PRESENCE_TTL_SECONDS
        ]

    def _touch_client(
        self,
        client_id: str,
        *,
        plugin_version: str = "",
        run_llm_supported: bool | None = None,
        last_model: str = "",
    ) -> BridgeClientState:
        cid = str(client_id or "default").strip()[:120] or "default"
        now_mono = time.monotonic()
        now_wall = time.time()
        client = self._clients.get(cid)
        if client is None:
            client = BridgeClientState(
                client_id=cid,
                last_seen_monotonic=now_mono,
                last_seen_wall=now_wall,
            )
            self._clients[cid] = client
        else:
            client.last_seen_monotonic = now_mono
            client.last_seen_wall = now_wall
        if plugin_version:
            client.plugin_version = str(plugin_version)[:32]
        if run_llm_supported is not None:
            client.run_llm_supported = bool(run_llm_supported)
        if last_model:
            client.last_model = str(last_model)[:256]
        return client

    def status(self) -> dict[str, Any]:
        now_mono = time.monotonic()
        active = self._active_clients(now_mono)
        supported_clients = [c for c in active if c.run_llm_supported]
        latest = max(active, key=lambda c: c.last_seen_monotonic) if active else None
        active_jobs = sum(1 for j in self._jobs.values() if not j.finished and not j.cancelled)
        pending_jobs = len(self._pending_job_ids)
        return {
            "connected": bool(supported_clients),
            "clients": len(active),
            "supported_clients": len(supported_clients),
            "active_polls": sum(c.active_polls for c in active),
            "active_jobs": active_jobs,
            "pending_jobs": pending_jobs,
            "completed_count": self._completed_count,
            "error_count": self._error_count,
            "plugin_version": latest.plugin_version if latest else "",
            "last_seen_ago_sec": round(max(0.0, now_mono - latest.last_seen_monotonic), 1) if latest else None,
            "last_model": self._last_model or (latest.last_model if latest else ""),
            "last_error": self._last_error,
        }

    def _claim_next_pending(self, client_id: str) -> BridgeJob | None:
        while self._pending_job_ids:
            job_id = self._pending_job_ids.pop(0)
            job = self._jobs.get(job_id)
            if job is None or job.cancelled or job.finished:
                continue
            job.claimed_by = client_id
            job.claimed_at = time.monotonic()
            job.claimed_event.set()
            return job
        return None

    async def poll_for_job(
        self,
        client_id: str,
        *,
        wait_ms: int = DEFAULT_POLL_WAIT_MS,
        plugin_version: str = "",
        run_llm_supported: bool = True,
    ) -> dict[str, Any] | None:
        clamped_wait_ms = max(MIN_POLL_WAIT_MS, min(MAX_POLL_WAIT_MS, int(wait_ms or DEFAULT_POLL_WAIT_MS)))
        client = self._touch_client(
            client_id,
            plugin_version=plugin_version,
            run_llm_supported=run_llm_supported,
        )
        if not run_llm_supported or self._closed:
            return None

        deadline = time.monotonic() + (clamped_wait_ms / 1000.0)
        client.active_polls += 1
        try:
            async with self._cond:
                while not self._closed:
                    job = self._claim_next_pending(client.client_id)
                    if job is not None:
                        return {
                            "job_id": job.job_id,
                            "messages": job.messages,
                            "risu_mode": job.risu_mode,
                            "static_model": job.static_model,
                            "created_at": job.created_at,
                        }
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    try:
                        await asyncio.wait_for(self._cond.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        return None
        finally:
            client.active_polls = max(0, client.active_polls - 1)
            self._touch_client(client.client_id)

    async def handle_job_event(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        client_id = str(payload.get("client_id") or "")
        if client_id:
            self._touch_client(
                client_id,
                plugin_version=str(payload.get("plugin_version") or ""),
                last_model=str(payload.get("model") or ""),
            )
        job = self._jobs.get(job_id)
        if job is None or job.cancelled or job.finished:
            return {"ok": True, "cancel": True}

        event_type = str(payload.get("type") or "").strip().lower()
        if event_type not in {"started", "delta", "done", "error", "heartbeat"}:
            return {"ok": False, "error": "invalid_event_type", "cancel": job.cancelled}

        if event_type == "heartbeat":
            await job.event_queue.put({"type": "heartbeat"})
            return {"ok": True, "cancel": job.cancelled}

        if event_type == "started":
            await job.event_queue.put({
                "type": "started",
                "model": str(payload.get("model") or ""),
            })
            return {"ok": True, "cancel": job.cancelled}

        if event_type == "delta":
            await job.event_queue.put({
                "type": "delta",
                "text": str(payload.get("text") or ""),
                "reasoning": str(payload.get("reasoning") or ""),
                "raw": bool(payload.get("raw", True)),
                "model": str(payload.get("model") or ""),
            })
            return {"ok": True, "cancel": job.cancelled}

        if event_type == "done":
            model_name = str(payload.get("model") or "")
            if model_name:
                self._last_model = model_name
            self._completed_count += 1
            self._last_error = ""
            job.finished = True
            await job.event_queue.put({
                "type": "done",
                "text": str(payload.get("text") or ""),
                "reasoning": str(payload.get("reasoning") or ""),
                "raw": bool(payload.get("raw", True)),
                "model": model_name,
            })
            return {"ok": True, "cancel": False}

        # error
        error_msg = str(payload.get("error") or "RisuAI LLM 호출에 실패했습니다.")
        self._error_count += 1
        self._last_error = error_msg[:500]
        job.finished = True
        await job.event_queue.put({
            "type": "error",
            "error": error_msg,
            "model": str(payload.get("model") or ""),
        })
        return {"ok": True, "cancel": False}

    async def shutdown(self) -> None:
        self._closed = True
        async with self._cond:
            for job in list(self._jobs.values()):
                if not job.finished:
                    job.cancelled = True
                    job.finished = True
                    job.claimed_event.set()
                    await job.event_queue.put({"type": "error", "error": "서버 종료로 RisuAI 중계 작업이 중단되었습니다."})
            self._pending_job_ids.clear()
            self._cond.notify_all()

    async def stream_job(
        self,
        messages: list[dict[str, Any]],
        *,
        risu_mode: str = LLM_RISU_DEFAULT_MODE,
        static_model: str = "",
        idle_timeout_seconds: float = 120.0,
    ) -> AsyncIterator[dict[str, Any]]:
        if self._closed:
            yield {"type": "error", "error": "RisuAI 브리지가 종료 중입니다."}
            return

        active_clients = self._active_clients()
        if not active_clients:
            yield {"type": "error", "error": DISCONNECTED_ERROR}
            return
        if not any(c.run_llm_supported for c in active_clients):
            yield {"type": "error", "error": UNSUPPORTED_RUNTIME_ERROR}
            return

        mode = risu_mode if risu_mode in LLM_RISU_MODEL_MODES else LLM_RISU_DEFAULT_MODE
        static_model_clean = str(static_model or "").strip()
        risu_messages = convert_messages_for_risu(messages)
        if not risu_messages:
            yield {"type": "error", "error": "전달할 메시지가 비어 있습니다."}
            return

        job_id = f"rllm_{secrets.token_hex(12)}"
        started_mono = time.monotonic()
        job = BridgeJob(
            job_id=job_id,
            messages=risu_messages,
            risu_mode=mode,
            static_model=static_model_clean,
            created_at=time.time(),
        )
        self._jobs[job_id] = job
        async with self._cond:
            self._pending_job_ids.append(job_id)
            self._cond.notify_all()

        splitter = RisuThoughtsSplitter()
        accumulated_text: list[str] = []
        accumulated_reasoning: list[str] = []
        actual_model = ""
        ttft: float | None = None
        saw_streaming_deltas = False

        try:
            try:
                await asyncio.wait_for(job.claimed_event.wait(), timeout=JOB_CLAIM_TIMEOUT_SECONDS)
            except asyncio.TimeoutError:
                job.cancelled = True
                yield {"type": "error", "error": CLAIM_TIMEOUT_ERROR}
                return

            if job.cancelled and job.finished:
                yield {"type": "error", "error": "RisuAI 중계 작업이 취소되었습니다."}
                return

            while True:
                wait_timeout = float(idle_timeout_seconds) if idle_timeout_seconds and idle_timeout_seconds > 0 else None
                try:
                    event = (
                        await asyncio.wait_for(job.event_queue.get(), timeout=wait_timeout)
                        if wait_timeout is not None
                        else await job.event_queue.get()
                    )
                except asyncio.TimeoutError:
                    job.cancelled = True
                    yield {
                        "type": "error",
                        "error": f"risu_bridge stream 무응답 제한 초과: {idle_timeout_seconds:g}초",
                        "termination_reason": "idle_timeout",
                    }
                    return

                ev_type = event.get("type")
                if event.get("model"):
                    actual_model = str(event["model"])

                if ev_type in {"heartbeat", "started"}:
                    continue

                if ev_type == "delta":
                    saw_streaming_deltas = True
                    raw_text = str(event.get("text") or "")
                    explicit_reasoning = str(event.get("reasoning") or "")
                    if event.get("raw", True) and not explicit_reasoning:
                        text_delta, reasoning_delta = splitter.feed(raw_text)
                    else:
                        text_delta, reasoning_delta = raw_text, explicit_reasoning

                    if text_delta or reasoning_delta:
                        elapsed = time.monotonic() - started_mono
                        if ttft is None:
                            ttft = elapsed
                        if text_delta:
                            accumulated_text.append(text_delta)
                        if reasoning_delta:
                            accumulated_reasoning.append(reasoning_delta)
                        yield {
                            "type": "delta",
                            "text": text_delta,
                            "reasoning": reasoning_delta,
                            "ttft": ttft,
                            "elapsed": elapsed,
                        }
                    continue

                if ev_type == "done":
                    if saw_streaming_deltas:
                        flushed_text, flushed_reasoning = splitter.finish()
                        if flushed_text or flushed_reasoning:
                            elapsed = time.monotonic() - started_mono
                            if ttft is None:
                                ttft = elapsed
                            if flushed_text:
                                accumulated_text.append(flushed_text)
                            if flushed_reasoning:
                                accumulated_reasoning.append(flushed_reasoning)
                            yield {
                                "type": "delta",
                                "text": flushed_text,
                                "reasoning": flushed_reasoning,
                                "ttft": ttft,
                                "elapsed": elapsed,
                            }
                        final_text = "".join(accumulated_text)
                        final_reasoning = "".join(accumulated_reasoning)
                        # Fallback if provider sent text only in the final payload
                        if not final_text and not final_reasoning and event.get("text"):
                            if event.get("raw", True) and not event.get("reasoning"):
                                final_text, final_reasoning = split_risu_thoughts(event["text"])
                            else:
                                final_text = str(event.get("text") or "")
                                final_reasoning = str(event.get("reasoning") or "")
                    else:
                        raw_final = str(event.get("text") or "")
                        explicit_reasoning = str(event.get("reasoning") or "")
                        if event.get("raw", True) and not explicit_reasoning:
                            final_text, final_reasoning = split_risu_thoughts(raw_final)
                        else:
                            final_text = raw_final
                            final_reasoning = explicit_reasoning
                        elapsed = time.monotonic() - started_mono
                        if ttft is None and (final_text or final_reasoning):
                            ttft = elapsed
                        if final_text or final_reasoning:
                            yield {
                                "type": "delta",
                                "text": final_text,
                                "reasoning": final_reasoning,
                                "ttft": ttft,
                                "elapsed": elapsed,
                            }

                    if final_reasoning and final_text:
                        final_text = final_text.strip()
                    elapsed = max(0.001, time.monotonic() - started_mono)
                    stats = output_token_stats(final_text, final_reasoning)
                    prompt_tokens = approx_tokens(messages)
                    completion_tokens = stats["completion_tokens"]
                    yield {
                        "type": "done",
                        "text": final_text,
                        "reasoning_text": final_reasoning,
                        "prompt_tokens": prompt_tokens,
                        "tokens_estimated": True,
                        **stats,
                        "elapsed": elapsed,
                        "ttft": ttft,
                        "tps": completion_tokens / elapsed if elapsed > 0 else 0.0,
                        "model": actual_model or risu_slot_display_model(static_model_clean, mode),
                    }
                    return

                if ev_type == "error":
                    yield {
                        "type": "error",
                        "error": str(event.get("error") or "RisuAI LLM 호출에 실패했습니다."),
                    }
                    return
        finally:
            job.cancelled = True
            job.finished = True
            self._jobs.pop(job_id, None)
            if job_id in self._pending_job_ids:
                try:
                    self._pending_job_ids.remove(job_id)
                except ValueError:
                    pass


_bridges_by_loop: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, RisuLlmBridge] = weakref.WeakKeyDictionary()
_remote_hub_provider: Callable[[], dict[str, Any] | None] | None = None


def get_bridge() -> RisuLlmBridge:
    """Return the active event loop's in-process ``RisuLlmBridge`` hub."""
    loop = asyncio.get_running_loop()
    bridge = _bridges_by_loop.get(loop)
    if bridge is None:
        bridge = RisuLlmBridge()
        _bridges_by_loop[loop] = bridge
    return bridge


def configure_remote_hub(provider: Callable[[], dict[str, Any] | None] | None) -> None:
    """Configure a loopback hub provider (used by ``settings_server.py``)."""
    global _remote_hub_provider
    _remote_hub_provider = provider


async def shutdown_bridge(_app: Any = None) -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    bridge = _bridges_by_loop.get(loop)
    if bridge is not None:
        await bridge.shutdown()


async def get_bridge_status() -> dict[str, Any]:
    """Return bridge connection status (locally or from the configured remote hub)."""
    if _remote_hub_provider is not None:
        hub = _remote_hub_provider()
        if not hub:
            return {
                "connected": False,
                "clients": 0,
                "supported_clients": 0,
                "active_polls": 0,
                "active_jobs": 0,
                "pending_jobs": 0,
                "completed_count": 0,
                "error_count": 0,
                "plugin_version": "",
                "last_seen_ago_sec": None,
                "last_model": "",
                "last_error": "",
            }
        session: aiohttp.ClientSession = hub["session"]
        try:
            async with session.get(
                hub["url"] + "/api/internal/risu_llm_bridge/status",
                headers={"X-Internal-Lora": hub["token"]},
                timeout=aiohttp.ClientTimeout(total=5),
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    if isinstance(data, dict):
                        return data
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            pass
        return {
            "connected": False,
            "clients": 0,
            "supported_clients": 0,
            "active_polls": 0,
            "active_jobs": 0,
            "pending_jobs": 0,
            "completed_count": 0,
            "error_count": 0,
            "plugin_version": "",
            "last_seen_ago_sec": None,
            "last_model": "",
            "last_error": "",
        }
    return get_bridge().status()


async def stream_via_bridge(
    messages: list[dict[str, Any]],
    *,
    risu_mode: str = LLM_RISU_DEFAULT_MODE,
    static_model: str = "",
    idle_timeout_seconds: float = 120.0,
) -> AsyncIterator[dict[str, Any]]:
    """Stream an LLM call through the active Risu bridge (in-process or remote hub)."""
    if _remote_hub_provider is not None:
        hub = _remote_hub_provider()
        if not hub:
            yield {"type": "error", "error": DISCONNECTED_ERROR}
            return
        session: aiohttp.ClientSession = hub["session"]
        payload = {
            "messages": messages,
            "risu_mode": risu_mode,
            "static_model": static_model,
            "idle_timeout_seconds": idle_timeout_seconds,
        }
        try:
            async with session.post(
                hub["url"] + "/api/internal/risu_llm_bridge/dispatch",
                json=payload,
                headers={"X-Internal-Lora": hub["token"]},
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=10),
            ) as response:
                if response.status != 200:
                    try:
                        err_data = await response.json()
                        err_msg = str(err_data.get("error") or f"HTTP {response.status}")
                    except Exception:
                        err_msg = f"Risu 브리지 내부 호출 실패 (HTTP {response.status})"
                    yield {"type": "error", "error": err_msg}
                    return
                buffer = b""
                async for chunk in response.content.iter_any():
                    if not chunk:
                        continue
                    buffer += chunk
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            event = json.loads(line.decode("utf-8"))
                        except (ValueError, UnicodeDecodeError):
                            continue
                        if isinstance(event, dict):
                            yield event
                if buffer.strip():
                    try:
                        event = json.loads(buffer.decode("utf-8"))
                        if isinstance(event, dict):
                            yield event
                    except (ValueError, UnicodeDecodeError):
                        pass
        except asyncio.CancelledError:
            raise
        except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as exc:
            yield {"type": "error", "error": f"Risu 브리지 워커 통신 오류: {exc}"}
        return

    bridge = get_bridge()
    async for event in bridge.stream_job(
        messages,
        risu_mode=risu_mode,
        static_model=static_model,
        idle_timeout_seconds=idle_timeout_seconds,
    ):
        yield event


# ─── aiohttp Route Handlers ─────────────────────────────────

async def handle_bridge_llm_poll(request: web.Request) -> web.Response:
    client_id = str(request.query.get("client_id") or "").strip() or "default"
    plugin_version = str(request.query.get("plugin_version") or "").strip()
    raw_supported = str(request.query.get("run_llm_supported") or "1").strip().lower()
    run_llm_supported = raw_supported not in {"0", "false", "no"}
    try:
        wait_ms = int(request.query.get("wait_ms") or DEFAULT_POLL_WAIT_MS)
    except ValueError:
        wait_ms = DEFAULT_POLL_WAIT_MS
    bridge = get_bridge()
    job = await bridge.poll_for_job(
        client_id,
        wait_ms=wait_ms,
        plugin_version=plugin_version,
        run_llm_supported=run_llm_supported,
    )
    return web.json_response(
        {"ok": True, "job": job, "server_time": time.time()},
        headers={"Cache-Control": "no-store"},
    )


async def handle_bridge_llm_job_event(request: web.Request) -> web.Response:
    job_id = str(request.match_info.get("job_id") or "").strip()
    if not job_id or len(job_id) > 80:
        return web.json_response({"ok": False, "error": "invalid_job_id"}, status=400)
    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError):
        return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
    if not isinstance(payload, dict):
        return web.json_response({"ok": False, "error": "invalid_payload"}, status=400)
    bridge = get_bridge()
    result = await bridge.handle_job_event(job_id, payload)
    status = 200 if result.get("ok") else 400
    return web.json_response(result, status=status, headers={"Cache-Control": "no-store"})


async def handle_internal_bridge_status(_request: web.Request) -> web.Response:
    return web.json_response(get_bridge().status(), headers={"Cache-Control": "no-store"})


async def handle_internal_bridge_dispatch(request: web.Request) -> web.StreamResponse:
    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError):
        return web.json_response({"error": "invalid_json"}, status=400)
    if not isinstance(payload, dict):
        return web.json_response({"error": "invalid_payload"}, status=400)
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return web.json_response({"error": "messages_required"}, status=400)
    risu_mode = str(payload.get("risu_mode") or LLM_RISU_DEFAULT_MODE)
    static_model = str(payload.get("static_model") or "")
    try:
        idle_timeout = float(payload.get("idle_timeout_seconds", 120.0))
    except (TypeError, ValueError):
        idle_timeout = 120.0

    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "application/x-ndjson; charset=utf-8",
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )
    await response.prepare(request)
    bridge = get_bridge()
    stream = bridge.stream_job(
        messages,
        risu_mode=risu_mode,
        static_model=static_model,
        idle_timeout_seconds=idle_timeout,
    )
    try:
        async for event in stream:
            if request.transport is None or request.transport.is_closing():
                break
            line = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
            await response.write(line)
        await response.write_eof()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        await stream.aclose()
    return response


def register_risu_llm_bridge_routes(app: web.Application) -> None:
    """Register both external plugin relay routes and internal hub routes."""
    app.router.add_get("/api/illustration_context/bridge/llm/poll", handle_bridge_llm_poll)
    app.router.add_post("/api/illustration_context/bridge/llm/job/{job_id}/event", handle_bridge_llm_job_event)
    app.router.add_get("/api/internal/risu_llm_bridge/status", handle_internal_bridge_status)
    app.router.add_post("/api/internal/risu_llm_bridge/dispatch", handle_internal_bridge_dispatch)
    if shutdown_bridge not in app.on_cleanup:
        app.on_cleanup.append(shutdown_bridge)
