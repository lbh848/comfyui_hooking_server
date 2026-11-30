"""Assemble and submit illustration mismatch reports from saved backups.

Single source of truth shared by the report preview endpoint and submission
endpoint so what the user reviews matches what is transmitted.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import traceback
from pathlib import Path
from typing import Any, Callable

import aiohttp

from modes import illustration_context_pipeline
from modes.moss_prompt_contract import is_moss_natural_detail

DEFAULT_REPORT_URL = "https://comfyworkshopreport.soyaslave.xyz/api/v1/reports"
# Write-only ingestion token (cannot read, list, modify, or delete reports).
DEFAULT_REPORT_TOKEN = "6oMLEHU5x3mP4s1VYVWu-d8yTGRrGlsceNMsqY71h_w"
REPORT_TIMEOUT_SECONDS = 20
MAX_REPORT_PAYLOAD_BYTES = 3_900_000  # Leave headroom under the server's 4 MiB cap.
MAX_REPORT_REASON_CHARS = 4000

DETAIL_BASE_CALL_NAMES = frozenset({
    "CALL2-DETAIL",
    "DETAIL-ANIMA",
    "DETAIL-MOSS",
    "DETAIL-MANGA",
    "DETAIL-COMPOSITE",
    "CALL2-KEYVIS",
})

DETAIL_PROMPT_KEYS_BY_CALL = {
    "DETAIL-MANGA": ("detail_manga_natural", "detail_manga", "call2_detail"),
    "DETAIL-MOSS": ("detail_moss_natural", "detail_moss"),
    "DETAIL-COMPOSITE": ("composite_detail",),
    "CALL2-DETAIL": ("call2_detail",),
    "DETAIL-ANIMA": ("call2_detail",),
    "CALL2-KEYVIS": ("call2_keyvis_manga", "call2_keyvis"),
}

_CHAT_SOURCE_PRIORITY = (
    "DETAIL-MANGA",
    "DETAIL-MOSS",
    "DETAIL-COMPOSITE",
    "CALL2-DETAIL",
    "DETAIL-ANIMA",
    "CALL2-KEYVIS",
    "CHARACTER-RESOLVE",
    "MANGA-CHARACTER-RESOLVE",
    "OUTFIT",
    "TIME",
    "CALL2-PLAN",
    "PLANNER-MANGA",
    "CALL2-SELECT",
    "CALL3",
)

_CACHED_APP_VERSION: str | None = None


def report_endpoint_url() -> str:
    return (os.environ.get("COMFY_WORKSHOP_REPORT_URL") or DEFAULT_REPORT_URL).strip() or DEFAULT_REPORT_URL


def report_ingest_token() -> str:
    if "COMFY_WORKSHOP_REPORT_TOKEN" in os.environ:
        return os.environ["COMFY_WORKSHOP_REPORT_TOKEN"].strip()
    return DEFAULT_REPORT_TOKEN


def _resolve_app_version() -> str:
    global _CACHED_APP_VERSION
    if _CACHED_APP_VERSION is not None:
        return _CACHED_APP_VERSION
    root = Path(__file__).resolve().parent.parent
    version = "v6"
    try:
        result = subprocess.run(
            ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "--short=10", "HEAD"],
            cwd=root,
            capture_output=True,
            timeout=2,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode == 0:
            short_sha = result.stdout.decode("utf-8", errors="ignore").strip()
            if short_sha and re.fullmatch(r"[0-9a-fA-F]{6,16}", short_sha):
                version = f"v6-{short_sha}"
    except Exception:
        pass
    _CACHED_APP_VERSION = version[:64]
    return _CACHED_APP_VERSION


def _base_call_name(record: dict[str, Any]) -> str:
    raw = str(record.get("call_name") or "").strip()
    if not raw:
        return ""
    return raw.split(" ", 1)[0].upper()


def _is_detail_record(record: dict[str, Any]) -> bool:
    if not isinstance(record, dict):
        return False
    base = _base_call_name(record)
    if base in DETAIL_BASE_CALL_NAMES:
        return True
    if base.startswith("DETAIL-") or base.startswith("CALL2-DETAIL"):
        return True
    return False


def _sanitize_detail_record(record: dict[str, Any]) -> dict[str, Any] | None:
    inp = record.get("input")
    out = record.get("output")
    has_input = isinstance(inp, (str, list, dict)) and len(inp) > 0
    has_output = isinstance(out, (str, list, dict)) and len(out) > 0
    if not (has_input or has_output):
        return None
    cleaned: dict[str, Any] = {
        "history_id": str(record.get("history_id") or ""),
        "ts": str(record.get("ts") or ""),
        "call_name": str(record.get("call_name") or ""),
        "task_key": str(record.get("task_key") or ""),
        "model": str(record.get("model") or ""),
        "service": str(record.get("service") or ""),
        "llm_slot": str(record.get("llm_slot") or ""),
        "phase": str(record.get("phase") or ""),
        "status": str(record.get("status") or ""),
        "finish_reason": str(record.get("finish_reason") or ""),
        "input": inp,
        "output": out if out is not None else "",
    }
    if record.get("error"):
        cleaned["error"] = str(record["error"])
    if record.get("reasoning_text"):
        cleaned["reasoning_text"] = str(record["reasoning_text"])
    for num_key in ("attempt", "total_attempts", "elapsed", "prompt_tokens", "completion_tokens", "reasoning_tokens"):
        val = record.get(num_key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            cleaned[num_key] = val
    return cleaned


def _extract_variable_from_record(record: dict[str, Any], target_labels: tuple[str, ...]) -> str:
    messages = record.get("input")
    variables = record.get("input_variables")
    if not isinstance(messages, list) or not isinstance(variables, list):
        return ""
    for msg_idx, spans in enumerate(variables):
        if msg_idx >= len(messages) or not isinstance(spans, list):
            continue
        msg = messages[msg_idx]
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, str) or not content:
            continue
        for label in target_labels:
            for span in spans:
                if not isinstance(span, dict) or span.get("label") != label:
                    continue
                start = span.get("start")
                end = span.get("end")
                if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(content):
                    piece = content[start:end].strip()
                    if piece and piece != "(none)":
                        return piece
    return ""


def _extract_section_from_text(text: str, heading_pattern: str) -> str:
    match = re.search(
        rf"(?m)^{heading_pattern}\s*\r?\n([\s\S]*?)(?=^# [A-Z][A-Z0-9 _()'/;:-]*$|\Z)",
        text,
    )
    if not match:
        return ""
    section = match.group(1).strip()
    return "" if section == "(none)" else section


def _extract_chat_from_records(
    records: list[dict[str, Any]],
    fallback_chat: str = "",
) -> dict[str, Any] | None:
    def _rank(record: dict[str, Any]) -> int:
        base = _base_call_name(record)
        try:
            return _CHAT_SOURCE_PRIORITY.index(base)
        except ValueError:
            return len(_CHAT_SOURCE_PRIORITY)

    ordered = sorted(records, key=_rank)
    past_context = ""
    current_source = ""
    source_call_name = ""

    # 1. Exact variable spans recorded by prompt assembly.
    for rec in ordered:
        found_past = _extract_variable_from_record(rec, ("과거 대화", "대사 귀속용 과거 대화"))
        found_current = _extract_variable_from_record(rec, ("현재 원문과 구간", "현재 원문"))
        if found_past and not past_context:
            past_context = found_past
            if not source_call_name:
                source_call_name = str(rec.get("call_name") or "")
        if found_current and not current_source:
            current_source = found_current
            if not source_call_name:
                source_call_name = str(rec.get("call_name") or "")
        if past_context and current_source:
            break

    # 2. Fallback: extract known section headings from user message text.
    if not (past_context and current_source):
        for rec in ordered:
            messages = rec.get("input")
            if not isinstance(messages, list):
                continue
            for msg in messages:
                if not isinstance(msg, dict) or msg.get("role") != "user":
                    continue
                content = str(msg.get("content") or "")
                if not content:
                    continue
                if not past_context:
                    past_context = _extract_section_from_text(
                        content,
                        r"# (?:BOUNDED EARLIER CONTEXT[^\r\n]*|PAST CONTEXT[^\r\n]*)",
                    )
                    if past_context and not source_call_name:
                        source_call_name = str(rec.get("call_name") or "")
                if not current_source:
                    current_source = _extract_section_from_text(
                        content,
                        r"# FULL CURRENT SOURCE SEGMENTS[^\r\n]*",
                    )
                    if current_source and not source_call_name:
                        source_call_name = str(rec.get("call_name") or "")
            if past_context and current_source:
                break

    if past_context or current_source:
        return {
            "past_context": past_context,
            "current_source": current_source,
            "source_call_name": source_call_name,
        }

    cleaned_fallback = str(fallback_chat or "").strip()
    if cleaned_fallback:
        return {
            "raw_chat": cleaned_fallback,
            "source_call_name": "backup_chat",
        }
    return None


def _system_text_from_record(record: dict[str, Any]) -> str:
    messages = record.get("input")
    if not isinstance(messages, list):
        return ""
    parts = [
        str(msg.get("content") or "")
        for msg in messages
        if isinstance(msg, dict) and msg.get("role") == "system"
    ]
    return "\n\n".join(parts).replace("\r\n", "\n")


def _prompt_matches_system(prompt_text: str, system_text: str) -> bool:
    if not prompt_text or not system_text:
        return False
    normalized_prompt = prompt_text.replace("\r\n", "\n").strip()
    if not normalized_prompt:
        return False
    if normalized_prompt in system_text:
        return True
    # Templates may have {{...}} / {...} placeholders rendered at runtime; match
    # substantial literal lines (ignoring placeholder lines) against system_text.
    literal_lines = [
        line.strip()
        for line in normalized_prompt.splitlines()
        if len(line.strip()) >= 32 and "{" not in line and "}" not in line
    ]
    if not literal_lines:
        return False
    sample = literal_lines[: min(12, len(literal_lines))]
    hits = sum(1 for line in sample if line in system_text)
    return hits >= max(3, int(len(sample) * 0.7))


def _read_detail_prompt_file(key: str, *, workshop: str | None = None) -> tuple[str, str]:
    filename = str(illustration_context_pipeline.PROMPT_FILES.get(key) or f"{key}.txt")
    normalized = illustration_context_pipeline.normalize_workshop(workshop)
    active_dir = illustration_context_pipeline.prompts_dir_for(normalized)
    builtin_dir = os.path.join(illustration_context_pipeline.BASE_DIR, "prompts", "lighbd")
    for directory in (active_dir, builtin_dir):
        path = os.path.join(directory, filename)
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as fp:
                    return filename, fp.read()
            except OSError as exc:
                print(f"[BACKUP:REPORT] 디테일 프롬프트 읽기 실패: path={path}, error={exc}")
    return filename, ""


def _extract_detail_prompts(
    detail_records: list[dict[str, Any]],
    *,
    workshop: str | None = None,
    toggles: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Resolve the active detail prompt template(s) corresponding to detail_records."""
    merged = illustration_context_pipeline.merged_toggles(toggles)
    natural_toggle = is_moss_natural_detail(merged)
    prompt_cache: dict[str, tuple[str, str]] = {}

    def _get_prompt(key: str) -> tuple[str, str]:
        if key not in prompt_cache:
            prompt_cache[key] = _read_detail_prompt_file(key, workshop=workshop)
        return prompt_cache[key]

    resolved: dict[str, dict[str, Any]] = {}
    for rec in detail_records:
        base = _base_call_name(rec)
        candidates = DETAIL_PROMPT_KEYS_BY_CALL.get(base)
        if not candidates:
            continue
        system_text = _system_text_from_record(rec)
        chosen_key = ""
        matched_system = False

        # Prefer whichever candidate template actually matches the recorded system prompt.
        for key in candidates:
            _filename, content = _get_prompt(key)
            if _prompt_matches_system(content, system_text):
                chosen_key = key
                matched_system = True
                break

        # Fallback when prompt files changed after backup creation.
        if not chosen_key:
            if base == "DETAIL-MANGA":
                chosen_key = "detail_manga_natural" if natural_toggle else "detail_manga"
            elif base == "DETAIL-MOSS":
                chosen_key = "detail_moss_natural" if natural_toggle else "detail_moss"
            else:
                chosen_key = candidates[0]

        filename, content = _get_prompt(chosen_key)
        if content.strip() and chosen_key not in resolved:
            resolved[chosen_key] = {
                "filename": filename,
                "content": content,
                "matched_system_prompt": matched_system,
            }

    moss_prompt_mode = str(merged.get("moss_detail_prompt_mode") or "tags")
    return resolved, moss_prompt_mode


def _infer_report_mode(
    detail_records: list[dict[str, Any]],
    detail_prompts: dict[str, dict[str, Any]],
    info: dict[str, Any],
) -> str:
    bases = {_base_call_name(rec) for rec in detail_records}
    if "DETAIL-MANGA" in bases:
        if any(k.startswith("detail_manga") for k in detail_prompts) or bool(
            (info.get("llm_final_result") or {}).get("manga_page")
        ):
            return "manga_moss"
        return "manga_anima"
    if "DETAIL-MOSS" in bases:
        return "moss"
    if "DETAIL-COMPOSITE" in bases:
        return "composite"
    if "CALL2-DETAIL" in bases or "DETAIL-ANIMA" in bases:
        return "anima"
    if "CALL2-KEYVIS" in bases:
        return "keyvis"
    return "unknown"


def _fit_payload_size(payload: dict[str, Any]) -> bytes:
    """Serialize payload to UTF-8 JSON, trimming only overflow retries if over cap."""
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) <= MAX_REPORT_PAYLOAD_BYTES:
        return encoded

    # 1. Strip reasoning_text from non-final attempts first.
    details = payload.get("details") or []
    for item in details[:-1]:
        item.pop("reasoning_text", None)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) <= MAX_REPORT_PAYLOAD_BYTES:
        payload.setdefault("metadata", {})["trimmed_for_size"] = True
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    # 2. Keep the latest/successful detail calls if excessive retries pushed size over limit.
    while len(details) > 1 and len(encoded) > MAX_REPORT_PAYLOAD_BYTES:
        details.pop(0)
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    payload.setdefault("metadata", {})["trimmed_for_size"] = True
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def build_backup_report(
    name: str,
    *,
    info: dict[str, Any],
    trace_records: list[dict[str, Any]],
    missing_trace_ids: list[str],
    final_positive: str = "",
    final_negative: str = "",
    fallback_chat: str = "",
    report_reason: str = "",
    workshop: str | None = None,
    toggles: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build both the report preview summary and the exact outbound payload."""
    detail_source_records = [rec for rec in trace_records if _is_detail_record(rec)]
    details = [
        cleaned
        for rec in detail_source_records
        if (cleaned := _sanitize_detail_record(rec)) is not None
    ][-64:]

    if not details:
        if missing_trace_ids:
            unavailable = (
                "이 백업의 디테일 LLM 기록이 보관 기간을 지나 삭제되어 제보할 수 없습니다."
            )
        elif not trace_records:
            unavailable = (
                "이 백업에는 디테일 LLM 흐름 기록이 없어 제보할 수 없습니다. "
                "(수동 그리기, 재생성, 또는 기록 도입 전 백업)"
            )
        else:
            unavailable = "이 백업에는 디테일(ANIMA/MOSS/만화) 단계의 입·출력 기록이 없습니다."
        return {
            "name": name,
            "can_report": False,
            "reason_if_unavailable": unavailable,
            "summary": None,
            "payload": None,
            "payload_bytes": 0,
        }

    chat = _extract_chat_from_records(trace_records, fallback_chat=fallback_chat)
    detail_prompts, moss_prompt_mode = _extract_detail_prompts(
        detail_source_records, workshop=workshop, toggles=toggles
    )
    mode = _infer_report_mode(detail_source_records, detail_prompts, info)

    cleaned_reason = str(report_reason or "").strip()[:MAX_REPORT_REASON_CHARS]
    final_result = info.get("llm_final_result")
    final_prompt: dict[str, Any] | None = None
    if final_positive or final_negative or isinstance(final_result, dict):
        final_prompt = {
            "positive": str(final_positive or ""),
            "negative": str(final_negative or ""),
        }
        if isinstance(final_result, dict):
            final_prompt["final_result"] = final_result

    detail_call_names = [str(item.get("call_name") or "") for item in details]
    trace_call_names = [str(rec.get("call_name") or "") for rec in trace_records]
    metadata: dict[str, Any] = {
        "workshop": str(info.get("workshop") or workshop or "illust"),
        "provider": str(info.get("provider") or ""),
        "provider_mode": str(info.get("provider_mode") or ""),
        "prompt_provider": str(info.get("prompt_provider") or ""),
        "moss_detail_prompt_mode": moss_prompt_mode,
        "detail_call_names": detail_call_names,
        "trace_call_names": trace_call_names,
        "missing_trace_count": len(missing_trace_ids),
    }

    payload: dict[str, Any] = {
        "schema_version": 1,
        "source": "comfy-workshop",
        "app_version": _resolve_app_version(),
        "mode": mode,
        "gen_method": str(info.get("gen_method") or "")[:64],
        "backup_name": str(name)[:128],
        "bot_name": str(info.get("bot_name") or "")[:128],
        "created_at": str(info.get("timestamp") or "")[:64],
        "details": details,
        "metadata": metadata,
    }
    if cleaned_reason:
        payload["report_reason"] = cleaned_reason
    if chat is not None:
        payload["chat"] = chat
    if detail_prompts:
        payload["detail_prompts"] = detail_prompts
    if final_prompt is not None:
        payload["final_prompt"] = final_prompt

    serialized = _fit_payload_size(payload)
    past_chars = len(str((chat or {}).get("past_context") or ""))
    current_chars = len(str((chat or {}).get("current_source") or (chat or {}).get("raw_chat") or ""))
    summary = {
        "mode": mode,
        "app_version": payload["app_version"],
        "detail_count": len(payload["details"]),
        "detail_call_names": detail_call_names,
        "detail_prompt_files": [item["filename"] for item in detail_prompts.values()],
        "detail_prompt_matched": all(
            bool(item.get("matched_system_prompt")) for item in detail_prompts.values()
        ) if detail_prompts else False,
        "has_chat": chat is not None,
        "past_context_chars": past_chars,
        "current_source_chars": current_chars,
        "payload_bytes": len(serialized),
        "missing_trace_count": len(missing_trace_ids),
        "trimmed_for_size": bool(metadata.get("trimmed_for_size")),
    }
    return {
        "name": name,
        "can_report": True,
        "reason_if_unavailable": "",
        "summary": summary,
        "payload": payload,
        "payload_bytes": len(serialized),
        "serialized_bytes": serialized,
    }


async def submit_backup_report(serialized_bytes: bytes) -> tuple[int, dict[str, Any]]:
    """POST the assembled report payload to the external write-only report server."""
    url = report_endpoint_url()
    token = report_ingest_token()
    headers = {"Content-Type": "application/json; charset=utf-8"}
    if token:
        headers["X-Report-Token"] = token

    if len(serialized_bytes) > MAX_REPORT_PAYLOAD_BYTES:
        return 413, {"error": "제보 데이터 크기가 전송 한도(4 MB)를 초과해 보낼 수 없습니다."}

    timeout = aiohttp.ClientTimeout(total=REPORT_TIMEOUT_SECONDS)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, data=serialized_bytes, headers=headers) as resp:
                raw_text = await resp.text()
                try:
                    data = json.loads(raw_text) if raw_text else {}
                except ValueError:
                    data = {}

                if resp.status == 201 and data.get("ok"):
                    return 201, {
                        "ok": True,
                        "status": "accepted",
                        "report_id": str(data.get("report_id") or ""),
                    }
                if resp.status == 200 and data.get("ok") and data.get("status") == "duplicate":
                    return 200, {
                        "ok": True,
                        "status": "duplicate",
                    }
                if resp.status == 429:
                    return 429, {
                        "error": "짧은 시간에 너무 많은 제보를 보냈습니다. 잠시 후 다시 시도해 주세요."
                    }
                if resp.status == 413:
                    return 413, {
                        "error": "제보 데이터 크기가 서버 허용 한도를 초과했습니다."
                    }
                if resp.status == 507:
                    return 503, {
                        "error": "제보 서버의 저장 용량이 가득 찼습니다. 잠시 후 다시 시도해 주세요."
                    }
                if resp.status == 403:
                    return 502, {
                        "error": "제보 서버 인증에 실패했습니다. 최신 버전인지 확인해 주세요."
                    }
                error_code = str(data.get("error") or f"HTTP {resp.status}")
                print(
                    f"[BACKUP:REPORT] 제보 서버 거부: status={resp.status}, "
                    f"error={error_code!r}, body={raw_text[:200]!r}"
                )
                return 502, {
                    "error": f"제보 서버가 요청을 처리하지 못했습니다 ({error_code})."
                }
    except (aiohttp.ClientError, TimeoutError, OSError) as exc:
        print(f"[BACKUP:REPORT] 제보 서버 연결 실패: url={url!r}, error={exc}")
        traceback.print_exc()
        return 502, {
            "error": "제보 서버에 연결하지 못했습니다. 인터넷 연결을 확인한 뒤 다시 시도해 주세요."
        }
