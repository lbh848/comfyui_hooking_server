"""Assemble and submit illustration mismatch and flow parsing reports.

Single source of truth shared by the report preview endpoint and submission
endpoint so what the user reviews matches what is transmitted.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import traceback
from pathlib import Path
from typing import Any, Callable

import aiohttp

from modes import illustration_context_pipeline, llm_service
from modes.moss_prompt_contract import is_moss_natural_detail

DEFAULT_REPORT_URL = "https://comfyworkshopreport.soyaslave.xyz/api/v1/reports"
# Write-only ingestion token (cannot read, list, modify, or delete reports).
DEFAULT_REPORT_TOKEN = "6oMLEHU5x3mP4s1VYVWu-d8yTGRrGlsceNMsqY71h_w"
REPORT_TIMEOUT_SECONDS = 20
MAX_REPORT_PAYLOAD_BYTES = 3_900_000  # Leave headroom under the server's 4 MiB cap.
MAX_REPORT_REASON_CHARS = 4000
MAX_DETAILS_RECORDS = 64
FLOW_ACTIVE_STATUSES = frozenset({"waiting", "processing", "cancelling"})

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

STAGE_PROMPT_KEYS_BY_CALL = {
    **DETAIL_PROMPT_KEYS_BY_CALL,
    "MANGA-CHARACTER-RESOLVE": ("manga_select", "character_resolve"),
    "CHARACTER-RESOLVE": ("character_resolve",),
    "CHARACTER-RESOLVE-REPAIR": ("character_resolve",),
    "PROFILE-RESOLVE": ("profile_resolve",),
    "PROFILE-RESOLVE-REPAIR": ("profile_resolve",),
    "OUTFIT": ("call1_enhance",),
    "OUTFIT-REPAIR": ("call1_enhance",),
    "CALL1": ("call1_enhance",),
    "TIME": ("time_place",),
    "NPC": ("npc_generation_moss", "npc_generation"),
    "배경": ("background_card",),
    "CALL2-SELECT": ("call2_select",),
    "CALL2-PLAN": ("call2_plan",),
    "PLANNER-MANGA": ("call2_plan", "manga_select"),
    "CALL2-FALLBACK": ("call2_fallback",),
    "MULTI-CHAR-MASK": ("multi_char_mask",),
    "CALL3": ("call3_manga", "call3_speak", "call3_subtitle"),
    "CALL3-CORRECTION": ("call3_manga", "call3_speak", "call3_subtitle"),
    "EMOTION-RESOLVE": ("emotion_resolve",),
    "EMOTION-ASSET": ("emotion_asset",),
}

STAGE_PROMPT_KEYS_BY_TASK_KEY = {
    "illustration_character_resolve": ("manga_select", "character_resolve"),
    "illustration_profile_resolve": ("profile_resolve",),
    "illustration_call1": ("call1_enhance",),
    "illustration_time_place": ("time_place",),
    "illustration_npc_generation": ("npc_generation_moss", "npc_generation"),
    "illustration_background_generation": ("background_card",),
    "illustration_call2_plan": ("call2_plan", "manga_select"),
    "illustration_call2_keyvis": ("call2_keyvis_manga", "call2_keyvis"),
    "illustration_multi_char_mask": ("multi_char_mask",),
    "illustration_call3": ("call3_manga", "call3_speak", "call3_subtitle"),
    "illustration_emotion_resolve": ("emotion_resolve", "emotion_asset"),
    "illustration_visual_correction": ("visual_correction",),
    "illustration_visual_selection": ("visual_selection",),
}

# Explicit allowlist of non-sensitive structural toggles safe for anonymous reports.
NON_SENSITIVE_TOGGLE_KEYS = (
    "illustration_output_mode",
    "original_asset_enabled",
    "character_profile_prediction_mode",
    "illustration_model_family",
    "moss_detail_prompt_mode",
    "moss_reference",
    "nsfw",
    "outfit_enabled",
    "time_place_enabled",
    "npc_generation_enabled",
    "npc_generation_deferred",
    "call2_plan_enabled",
    "call2_parallel_enabled",
    "call2_detail_parallel_enabled",
    "multi_char_mask_enabled",
    "multi_char_mask_inline_enabled",
    "single_char_mask_enabled",
    "speak_enabled",
    "call3_prompt_mode",
    "overthinking_prevention_enabled",
    "prompt_format",
    "profile_resolve_mode",
    "key_visual",
    "keyvis_in_detail_enabled",
    "scene_mode",
    "manga_scene_mode",
    "manga_disable_bubbles",
    "manga_composition_hint_enabled",
)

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


def _extract_stage_prompts(
    records: list[dict[str, Any]],
    *,
    prompt_keys_by_call: dict[str, tuple[str, ...]],
    prompt_keys_by_task_key: dict[str, tuple[str, ...]] | None = None,
    workshop: str | None = None,
    toggles: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Resolve active prompt template(s) corresponding to recorded LLM calls."""
    merged = illustration_context_pipeline.merged_toggles(toggles)
    natural_toggle = is_moss_natural_detail(merged)
    model_family = str(merged.get("illustration_model_family") or "anima").strip().lower()
    prompt_cache: dict[str, tuple[str, str]] = {}

    def _get_prompt(key: str) -> tuple[str, str]:
        if key not in prompt_cache:
            prompt_cache[key] = _read_detail_prompt_file(key, workshop=workshop)
        return prompt_cache[key]

    resolved: dict[str, dict[str, Any]] = {}
    for rec in records:
        base = _base_call_name(rec)
        task_key = str(rec.get("task_key") or "").strip()
        candidates = prompt_keys_by_call.get(base)
        if not candidates and prompt_keys_by_task_key and task_key:
            candidates = prompt_keys_by_task_key.get(task_key)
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

        # Fallback when prompt files changed after backup/flow creation.
        if not chosen_key:
            if base == "DETAIL-MANGA":
                chosen_key = "detail_manga_natural" if natural_toggle else "detail_manga"
            elif base == "DETAIL-MOSS":
                chosen_key = "detail_moss_natural" if natural_toggle else "detail_moss"
            elif base == "NPC" or task_key == "illustration_npc_generation":
                chosen_key = "npc_generation_moss" if model_family == "moss" else "npc_generation"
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


def _extract_detail_prompts(
    detail_records: list[dict[str, Any]],
    *,
    workshop: str | None = None,
    toggles: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Resolve the active detail prompt template(s) corresponding to detail_records."""
    return _extract_stage_prompts(
        detail_records,
        prompt_keys_by_call=DETAIL_PROMPT_KEYS_BY_CALL,
        workshop=workshop,
        toggles=toggles,
    )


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


def _infer_flow_report_mode(
    source_records: list[dict[str, Any]],
    stage_prompts: dict[str, dict[str, Any]],
    toggles: dict[str, Any] | None,
) -> str:
    """Infer a schema_version=1 mode value even when a flow failed before DETAIL."""
    inferred = _infer_report_mode(source_records, stage_prompts, {})
    if inferred != "unknown":
        return inferred
    bases = {_base_call_name(rec) for rec in source_records}
    merged = illustration_context_pipeline.merged_toggles(toggles)
    output_mode = str(merged.get("illustration_output_mode") or "").strip().lower()
    model_family = str(merged.get("illustration_model_family") or "anima").strip().lower()
    if (
        "MANGA-CHARACTER-RESOLVE" in bases
        or "PLANNER-MANGA" in bases
        or output_mode in {"manga", "manga_both", "manga_simple"}
    ):
        return "manga_moss" if model_family == "moss" else "manga_anima"
    if output_mode in {"composite", "composite_both"}:
        return "composite"
    if model_family == "moss":
        return "moss"
    if model_family == "anima":
        return "anima"
    return "unknown"


_INLINE_MEDIA_DATA_URI_RE = re.compile(
    r"^data:(?:image|audio|video|application/pdf)[^,]*;base64,",
    re.IGNORECASE,
)


def _strip_inline_media(value: Any) -> Any:
    """Strip inline binary image/PDF data URIs so reports never transmit image files."""
    if isinstance(value, str):
        if _INLINE_MEDIA_DATA_URI_RE.match(value):
            prefix = value.split(",", 1)[0]
            return f"[omitted {prefix} ({len(value)} chars)]"
        return value
    if isinstance(value, list):
        return [_strip_inline_media(item) for item in value]
    if isinstance(value, dict):
        if "inline_data" in value and isinstance(value.get("inline_data"), dict):
            inline = value["inline_data"]
            mime = str(inline.get("mime_type") or inline.get("mimeType") or "binary")
            data_len = len(str(inline.get("data") or ""))
            return {
                **{k: _strip_inline_media(v) for k, v in value.items() if k != "inline_data"},
                "inline_data": {"mime_type": mime, "omitted_chars": data_len},
            }
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if key in {"_preview_image", "_preview_mask", "_preview_source"}:
                continue
            cleaned[key] = _strip_inline_media(item)
        return cleaned
    return value


def _format_epoch_iso(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()[:64]
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        try:
            return datetime.datetime.fromtimestamp(float(value)).isoformat(timespec="seconds")
        except (OSError, OverflowError, ValueError):
            pass
    return ""


def _collect_non_sensitive_llm_settings(slots: list[str]) -> list[dict[str, Any]]:
    """Collect an allowlisted, credential-free snapshot of LLM transport settings."""
    ordered_slots: list[str] = []
    for raw_slot in slots:
        slot = str(raw_slot or "").strip()
        if slot and slot not in ordered_slots:
            ordered_slots.append(slot)
    if not ordered_slots:
        ordered_slots.append("llm1")

    collected: list[dict[str, Any]] = []
    for slot in ordered_slots:
        try:
            suffix = llm_service._slot_suffix(slot)
        except Exception:
            suffix = ""
        service = str(llm_service._base_config_get(f"llm_service{suffix}", "") or "openai")
        model = str(llm_service._base_config_get(f"llm_model{suffix}", "") or "")
        gemini_base64 = bool(llm_service._base_config_get(f"llm_gemini_base64{suffix}", False))
        pdf_prompt = bool(llm_service._base_config_get(f"llm_pdf_prompt{suffix}", False))
        pdf_prompt_format = str(
            llm_service._base_config_get(f"llm_pdf_prompt_format{suffix}", "pdf") or "pdf"
        )
        reasoning_preset = str(
            llm_service._base_config_get(f"llm_reasoning_preset{suffix}", "auto") or "auto"
        )
        reasoning_effort = str(
            llm_service._base_config_get(f"llm_reasoning_effort{suffix}", "") or ""
        )
        raw_budget = llm_service._base_config_get(f"llm_reasoning_budget_tokens{suffix}", 0)
        try:
            reasoning_budget_tokens = int(raw_budget or 0)
        except (TypeError, ValueError):
            reasoning_budget_tokens = 0
        stream = bool(llm_service._base_config_get(f"llm_stream{suffix}", True))
        collected.append({
            "slot": slot,
            "service": service,
            "model": model,
            "gemini_base64": gemini_base64,
            "pdf_prompt": pdf_prompt,
            "pdf_prompt_format": pdf_prompt_format,
            "reasoning_preset": reasoning_preset,
            "reasoning_effort": reasoning_effort,
            "reasoning_budget_tokens": reasoning_budget_tokens,
            "stream": stream,
        })
    return collected


def _collect_non_sensitive_toggles(toggles: dict[str, Any] | None) -> dict[str, Any]:
    merged = illustration_context_pipeline.merged_toggles(toggles)
    return {
        key: merged[key]
        for key in NON_SENSITIVE_TOGGLE_KEYS
        if key in merged
    }


def _truncate_text_middle(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    marker = "\n...[truncated for 4MB report limit]...\n"
    if max_chars <= len(marker) + 16:
        return text[:max_chars]
    head = (max_chars - len(marker)) * 2 // 3
    tail = max_chars - len(marker) - head
    return f"{text[:head]}{marker}{text[-tail:]}"


def _encode_report_json(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _fit_payload_size(
    payload: dict[str, Any],
    *,
    priority_history_ids: set[str] | None = None,
    focused_history_ids: set[str] | None = None,
) -> bytes:
    """Serialize payload to UTF-8 JSON, trimming low-priority bulk before failing records."""
    encoded = _encode_report_json(payload)
    if len(encoded) <= MAX_REPORT_PAYLOAD_BYTES:
        return encoded

    details = payload.get("details") or []
    metadata = payload.setdefault("metadata", {})

    if priority_history_ids is None:
        # 1. Strip reasoning_text from non-final attempts first.
        for item in details[:-1]:
            item.pop("reasoning_text", None)
        encoded = _encode_report_json(payload)
        if len(encoded) <= MAX_REPORT_PAYLOAD_BYTES:
            metadata["trimmed_for_size"] = True
            return _encode_report_json(payload)

        # 2. Keep the latest/successful detail calls if excessive retries pushed size over limit.
        while len(details) > 1 and len(encoded) > MAX_REPORT_PAYLOAD_BYTES:
            details.pop(0)
            encoded = _encode_report_json(payload)
        metadata["trimmed_for_size"] = True
        return _encode_report_json(payload)

    focused_ids = focused_history_ids or set()
    diagnostics = metadata.get("node_diagnostics")
    if not isinstance(diagnostics, list):
        diagnostics = []

    def _finish() -> bytes:
        metadata["trimmed_for_size"] = True
        return _encode_report_json(payload)

    # 1. Deduplicate identical repeated input messages across retries of the same node.
    seen_inputs: dict[tuple[str, str], str] = {}
    deduped_any = False
    for item in details:
        hid = str(item.get("history_id") or "")
        inp = item.get("input")
        if inp in (None, "", [], {}):
            continue
        call_key = str(item.get("call_name") or "")
        input_sig = json.dumps(inp, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        cache_key = (call_key, input_sig)
        first_hid = seen_inputs.get(cache_key)
        if first_hid is None:
            seen_inputs[cache_key] = hid
        else:
            item["input"] = {"same_input_as": first_hid}
            deduped_any = True
    if deduped_any:
        encoded = _encode_report_json(payload)
        if len(encoded) <= MAX_REPORT_PAYLOAD_BYTES:
            return _finish()

    # 2. Strip reasoning_text from non-priority items first, then non-focused, then remaining.
    for predicate, keep_last in (
        (lambda rec: str(rec.get("history_id") or "") not in priority_history_ids, False),
        (lambda rec: str(rec.get("history_id") or "") not in focused_ids, False),
        (lambda _rec: True, True),
    ):
        changed = False
        targets = details[:-1] if keep_last else details
        for item in targets:
            if predicate(item) and "reasoning_text" in item:
                item.pop("reasoning_text", None)
                changed = True
        if changed:
            encoded = _encode_report_json(payload)
            if len(encoded) <= MAX_REPORT_PAYLOAD_BYTES:
                return _finish()

    # 3. Trim transport_raw_response from healthy/non-priority diagnostics before touching failures.
    changed = False
    for entry in diagnostics:
        if not isinstance(entry, dict):
            continue
        hid = str(entry.get("history_id") or "")
        if hid not in priority_history_ids and "transport_raw_response" in entry:
            entry.pop("transport_raw_response", None)
            changed = True
    if changed:
        encoded = _encode_report_json(payload)
        if len(encoded) <= MAX_REPORT_PAYLOAD_BYTES:
            return _finish()

    # 4. Drop oldest non-priority details first, then oldest non-focused priority retries.
    def _drop_matching(can_drop: Callable[[dict[str, Any]], bool]) -> bool:
        nonlocal encoded
        while len(details) > 1 and len(encoded) > MAX_REPORT_PAYLOAD_BYTES:
            idx = next((i for i, rec in enumerate(details) if can_drop(rec)), None)
            if idx is None:
                return False
            dropped = details.pop(idx)
            dropped_hid = str(dropped.get("history_id") or "")
            if dropped_hid and diagnostics:
                diagnostics[:] = [
                    d for d in diagnostics
                    if not (isinstance(d, dict) and str(d.get("history_id") or "") == dropped_hid)
                ]
            encoded = _encode_report_json(payload)
        return len(encoded) <= MAX_REPORT_PAYLOAD_BYTES

    if _drop_matching(lambda rec: str(rec.get("history_id") or "") not in priority_history_ids):
        return _finish()
    if focused_ids and _drop_matching(lambda rec: str(rec.get("history_id") or "") not in focused_ids):
        return _finish()
    if _drop_matching(lambda _rec: True):
        return _finish()

    # 5. Last resort: truncate oversized strings inside remaining entries so payload fits 4 MiB.
    for cap in (200_000, 60_000, 20_000):
        if len(encoded) <= MAX_REPORT_PAYLOAD_BYTES:
            break
        for entry in diagnostics:
            if isinstance(entry, dict) and isinstance(entry.get("transport_raw_response"), str):
                entry["transport_raw_response"] = _truncate_text_middle(entry["transport_raw_response"], cap)
        for item in details:
            if isinstance(item.get("output"), str):
                item["output"] = _truncate_text_middle(item["output"], cap)
            if isinstance(item.get("input"), list):
                for msg in item["input"]:
                    if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                        msg["content"] = _truncate_text_middle(msg["content"], cap)
            elif isinstance(item.get("input"), str):
                item["input"] = _truncate_text_middle(item["input"], cap)
        encoded = _encode_report_json(payload)
    return _finish()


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


def _safe_identifier_token(value: str, max_len: int = 64) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(value or "").strip()).strip("_")
    return cleaned[:max_len]


def _extract_flow_bot_name(run: dict[str, Any]) -> str:
    nodes = run.get("nodes") or {}
    for node in nodes.values():
        if not isinstance(node, dict):
            continue
        inp = node.get("input")
        if not isinstance(inp, dict):
            continue
        for container in (inp, inp.get("payload"), inp.get("prompt_data")):
            if isinstance(container, dict):
                candidate = str(container.get("bot_name") or "").strip()
                if candidate:
                    return candidate[:128]
    session_id = str(run.get("session_id") or "").strip()
    if session_id:
        try:
            session = illustration_context_pipeline.get_session(session_id)
            if isinstance(session, dict):
                candidate = str(session.get("bot_name") or "").strip()
                if candidate:
                    return candidate[:128]
        except Exception:
            pass
    return ""


def _sanitize_validation_warnings(raw_warnings: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_warnings, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for warning in raw_warnings:
        if isinstance(warning, dict):
            cleaned.append({
                str(k): _strip_inline_media(v)
                for k, v in warning.items()
                if k != "input"
            })
        elif warning not in (None, ""):
            cleaned.append({"message": str(warning)})
    return cleaned


def _build_node_diagnostic_entry(
    *,
    node_id: str,
    history_id: str,
    call_name: str,
    node_status: str,
    event: dict[str, Any] | None,
    output_value: Any,
    error_text: str = "",
    validation_warnings: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    ev = event if isinstance(event, dict) else {}
    entry: dict[str, Any] = {
        "node_id": node_id,
        "history_id": history_id,
        "call_name": call_name,
        "node_status": node_status,
    }
    has_signal = False
    if error_text:
        entry["error"] = error_text
        has_signal = True
    for key in (
        "finish_reason",
        "finish_message",
        "max_output_tokens",
        "http_status",
        "pdf_tokens_before",
        "pdf_pages_after",
    ):
        val = ev.get(key)
        if val not in (None, ""):
            entry[key] = val
            if key in ("finish_message", "http_status", "pdf_tokens_before", "pdf_pages_after"):
                has_signal = True
    raw_diags = ev.get("response_diagnostics")
    if isinstance(raw_diags, list) and raw_diags:
        entry["response_diagnostics"] = [str(item) for item in raw_diags if str(item).strip()]
        if entry["response_diagnostics"]:
            has_signal = True
    if validation_warnings:
        entry["validation_warnings"] = validation_warnings
        has_signal = True
    transport_raw = ev.get("transport_raw_response")
    if isinstance(transport_raw, str) and transport_raw.strip():
        output_text = output_value if isinstance(output_value, str) else ""
        if transport_raw != output_text:
            entry["transport_raw_response"] = _strip_inline_media(transport_raw)
            has_signal = True
    return entry if has_signal else None


def _select_flow_detail_entries(
    candidates: list[dict[str, Any]],
    *,
    limit: int = MAX_DETAILS_RECORDS,
) -> list[dict[str, Any]]:
    """Keep up to `limit` entries in chronological order, preserving focused/failing records first."""
    if len(candidates) <= limit:
        return list(candidates)
    chosen_indices: set[int] = set()
    for bucket in (
        [i for i, item in enumerate(candidates) if item["is_focused"]],
        [i for i, item in enumerate(candidates) if item["is_priority"] and not item["is_focused"]],
        list(reversed([i for i, item in enumerate(candidates) if not item["is_priority"]])),
    ):
        for idx in bucket:
            if len(chosen_indices) >= limit:
                break
            chosen_indices.add(idx)
        if len(chosen_indices) >= limit:
            break
    return [candidates[idx] for idx in sorted(chosen_indices)]


def build_flow_report(
    run: dict[str, Any] | None,
    *,
    focus_node_id: str = "",
    report_reason: str = "",
    toggles: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build preview summary and schema_version=1 payload for an illustration flow run."""
    if not isinstance(run, dict):
        return {
            "run_id": "",
            "focus_node_id": "",
            "name": "",
            "can_report": False,
            "reason_if_unavailable": "요청한 삽화 흐름을 찾을 수 없습니다.",
            "summary": None,
            "payload": None,
            "payload_bytes": 0,
        }

    run_id = str(run.get("id") or "").strip()
    flow_status = str(run.get("status") or "").strip()
    focus_id = str(focus_node_id or "").strip()
    nodes_map = run.get("nodes") if isinstance(run.get("nodes"), dict) else {}

    def _unavailable(reason: str) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "focus_node_id": focus_id,
            "name": f"flow_{_safe_identifier_token(run_id)}" if run_id else "",
            "can_report": False,
            "reason_if_unavailable": reason,
            "summary": None,
            "payload": None,
            "payload_bytes": 0,
        }

    if flow_status in FLOW_ACTIVE_STATUSES:
        return _unavailable("진행 중인 흐름은 완료되거나 중단된 뒤에 제보할 수 있습니다.")

    focused_node: dict[str, Any] | None = None
    if focus_id:
        candidate = nodes_map.get(focus_id)
        if not isinstance(candidate, dict):
            return _unavailable("선택한 노드를 이 흐름에서 찾을 수 없습니다.")
        focused_node = candidate

    ordered_nodes = sorted(
        (
            (str(nid), node)
            for nid, node in nodes_map.items()
            if isinstance(node, dict)
        ),
        key=lambda pair: (
            float(pair[1].get("created_at") or 0.0),
            float(pair[1].get("started_at") or 0.0),
            pair[0],
        ),
    )

    flow_nodes_overview: list[dict[str, Any]] = []
    problem_nodes: list[dict[str, Any]] = []
    source_records: list[dict[str, Any]] = []
    detail_candidates: list[dict[str, Any]] = []
    diagnostics_by_hid: dict[str, dict[str, Any]] = {}
    used_slots: list[str] = []

    for nid, node in ordered_nodes:
        label = str(node.get("label") or "")
        kind = str(node.get("kind") or "")
        executor_name = str(node.get("executor") or ("llm" if kind == "llm" else "process"))
        task_key = str(node.get("task_key") or "")
        node_status = str(node.get("status") or "")
        node_error = str(node.get("error") or "")
        attempts = [ev for ev in (node.get("attempts") or []) if isinstance(ev, dict)]
        warnings = _sanitize_validation_warnings(node.get("validation_warnings"))
        started = node.get("started_at")
        ended = node.get("ended_at")
        elapsed_sec = (
            round(max(0.0, float(ended) - float(started)), 3)
            if isinstance(started, (int, float)) and isinstance(ended, (int, float))
            else None
        )
        attempt_start_count = sum(1 for ev in attempts if ev.get("type") == "attempt_start")
        failure_events = [ev for ev in attempts if ev.get("type") == "attempt_failure"]
        success_events = [ev for ev in attempts if ev.get("type") == "attempt_success"]
        complete_events = [ev for ev in attempts if ev.get("type") == "execution_complete"]

        flow_nodes_overview.append({
            "id": nid,
            "label": label,
            "kind": kind,
            "executor": executor_name,
            "task_key": task_key,
            "status": node_status,
            "error": node_error,
            "model": str(node.get("model") or ""),
            "service": str(node.get("service") or ""),
            "llm_slot": str(node.get("llm_slot") or ""),
            "attempt_count": attempt_start_count,
            "failure_attempt_count": len(failure_events),
            "validation_warning_count": len(warnings),
            "dependencies": [str(dep) for dep in (node.get("dependencies") or ())],
            "elapsed": elapsed_sec,
        })

        is_llm_node = kind == "llm" or executor_name == "llm"
        if not is_llm_node:
            if node_status in {"failed", "cancelled"} and node_error:
                problem_nodes.append({
                    "node_id": nid,
                    "label": label,
                    "task_key": task_key,
                    "status": node_status,
                    "error": node_error[:300],
                    "attempt_count": attempt_start_count,
                    "failure_count": len(failure_events),
                    "warning_count": len(warnings),
                    "diagnostic_count": 0,
                    "model": str(node.get("model") or ""),
                    "service": str(node.get("service") or ""),
                    "llm_slot": str(node.get("llm_slot") or ""),
                })
            continue

        node_slot = str(node.get("llm_slot") or "").strip()
        if node_slot:
            used_slots.append(node_slot)

        node_input = _strip_inline_media(node.get("input"))
        node_input_variables = node.get("input_variables")
        node_ts = _format_epoch_iso(ended or started or node.get("created_at") or run.get("created_at"))
        is_focused = bool(focus_id and nid == focus_id)
        diagnostic_count = 0

        def _append_record(
            raw_record: dict[str, Any],
            *,
            event: dict[str, Any] | None,
            is_priority: bool,
            is_failure: bool,
            attach_warnings: list[dict[str, Any]] | None = None,
        ) -> None:
            nonlocal diagnostic_count
            source_records.append(raw_record)
            cleaned = _sanitize_detail_record(raw_record)
            if cleaned is None:
                return
            hid = str(cleaned.get("history_id") or "")
            detail_candidates.append({
                "record": cleaned,
                "history_id": hid,
                "node_id": nid,
                "is_priority": is_priority or is_focused,
                "is_focused": is_focused,
                "is_failure": is_failure,
            })
            diag = _build_node_diagnostic_entry(
                node_id=nid,
                history_id=hid,
                call_name=str(cleaned.get("call_name") or label),
                node_status=node_status,
                event=event,
                output_value=cleaned.get("output"),
                error_text=str(cleaned.get("error") or ""),
                validation_warnings=attach_warnings,
            )
            if diag is not None:
                diagnostics_by_hid[hid] = diag
                diagnostic_count += len(diag.get("response_diagnostics") or [])

        last_failure_reason = ""
        for idx, ev in enumerate(failure_events, start=1):
            ev_slot = str(ev.get("llm_slot") or ev.get("slot") or node_slot).strip()
            if ev_slot:
                used_slots.append(ev_slot)
            ev_reason = str(ev.get("reason") or ev.get("error") or ev.get("exception") or "LLM 시도 실패")
            last_failure_reason = ev_reason
            ev_raw = ev.get("raw_response")
            if ev_raw is None:
                ev_raw = ev.get("result")
            if ev_raw is None or (isinstance(ev_raw, str) and not ev_raw.strip()):
                ev_raw = ev_reason
            ev_output = _strip_inline_media(ev_raw)
            hid = str(ev.get("attempt_id") or f"{nid}:fail:{idx}")
            if hid in diagnostics_by_hid:
                hid = f"{hid}:{idx}"
            raw_rec: dict[str, Any] = {
                "history_id": hid,
                "ts": _format_epoch_iso(ev.get("response_ended_at") or ev.get("response_started_at") or ended or started or node.get("created_at")),
                "call_name": str(ev.get("call_name") or label),
                "task_key": str(ev.get("task_key") or task_key),
                "model": str(ev.get("model") or node.get("model") or ""),
                "service": str(ev.get("service") or node.get("service") or ""),
                "llm_slot": ev_slot,
                "phase": str(ev.get("phase") or node.get("phase") or ""),
                "status": "error",
                "finish_reason": str(ev.get("finish_reason") or ""),
                "error": ev_reason,
                "input": node_input,
                "input_variables": node_input_variables,
                "output": ev_output,
                "reasoning_text": ev.get("reasoning_text") or "",
                "attempt": ev.get("attempt"),
                "total_attempts": ev.get("total_attempts"),
                "elapsed": ev.get("elapsed"),
                "prompt_tokens": ev.get("prompt_tokens"),
                "completion_tokens": ev.get("completion_tokens"),
                "reasoning_tokens": ev.get("reasoning_tokens"),
            }
            _append_record(raw_rec, event=ev, is_priority=True, is_failure=True)

        final_ev = success_events[-1] if success_events else (complete_events[-1] if complete_events else None)
        should_emit_final = (
            bool(success_events)
            or not failure_events
            or bool(warnings)
            or (bool(node_error) and node_error != last_failure_reason)
        )
        if should_emit_final:
            ev = final_ev or {}
            ev_slot = str(ev.get("llm_slot") or ev.get("slot") or node_slot).strip()
            if ev_slot:
                used_slots.append(ev_slot)
            final_raw = ev.get("raw_response")
            if final_raw is None or (isinstance(final_raw, str) and not final_raw.strip()):
                final_raw = node.get("output")
            if (final_raw is None or final_raw == "") and node_error:
                final_raw = {"error": node_error}
            final_output = _strip_inline_media(final_raw)
            rec_status = (
                "ok"
                if node_status == "completed"
                else ("cancelled" if node_status == "cancelled" else "error")
            )
            final_hid = str(ev.get("attempt_id") or f"{nid}:final")
            if final_hid in diagnostics_by_hid or any(c["history_id"] == final_hid for c in detail_candidates):
                final_hid = f"{nid}:final"
            ev_diags = ev.get("response_diagnostics")
            has_diag = isinstance(ev_diags, list) and len(ev_diags) > 0
            node_had_issue = (
                node_status in {"failed", "cancelled"}
                or bool(failure_events)
                or bool(warnings)
                or has_diag
            )
            final_rec: dict[str, Any] = {
                "history_id": final_hid,
                "ts": _format_epoch_iso(ev.get("response_ended_at") or ended or started or node.get("created_at")) or node_ts,
                "call_name": str(ev.get("call_name") or label),
                "task_key": str(ev.get("task_key") or task_key),
                "model": str(ev.get("model") or node.get("model") or ""),
                "service": str(ev.get("service") or node.get("service") or ""),
                "llm_slot": ev_slot,
                "phase": str(ev.get("phase") or node.get("phase") or ""),
                "status": rec_status,
                "finish_reason": str(ev.get("finish_reason") or ""),
                "error": node_error,
                "input": node_input,
                "input_variables": node_input_variables,
                "output": final_output,
                "reasoning_text": ev.get("reasoning_text") or "",
                "attempt": ev.get("attempt") or node.get("attempt"),
                "total_attempts": ev.get("total_attempts"),
                "elapsed": ev.get("elapsed") if ev.get("elapsed") is not None else elapsed_sec,
                "prompt_tokens": ev.get("prompt_tokens"),
                "completion_tokens": ev.get("completion_tokens"),
                "reasoning_tokens": ev.get("reasoning_tokens"),
            }
            _append_record(
                final_rec,
                event=final_ev,
                is_priority=node_had_issue,
                is_failure=rec_status != "ok",
                attach_warnings=warnings or None,
            )

        if (
            node_status in {"failed", "cancelled"}
            or failure_events
            or warnings
            or diagnostic_count > 0
        ):
            problem_nodes.append({
                "node_id": nid,
                "label": label,
                "task_key": task_key,
                "status": node_status,
                "error": node_error[:300] or last_failure_reason[:300],
                "attempt_count": attempt_start_count or (len(failure_events) + (1 if success_events else 0)),
                "failure_count": len(failure_events),
                "warning_count": len(warnings),
                "diagnostic_count": diagnostic_count,
                "model": str(node.get("model") or ""),
                "service": str(node.get("service") or ""),
                "llm_slot": node_slot,
            })

    if not detail_candidates:
        return _unavailable(
            "이 흐름에는 제보할 LLM 노드 입·출력 기록이 없습니다. "
            "(재생성 전용 흐름이거나 LLM 호출 전에 중단된 흐름)"
        )

    selected_entries = _select_flow_detail_entries(detail_candidates, limit=MAX_DETAILS_RECORDS)
    details = [entry["record"] for entry in selected_entries]
    priority_hids = {entry["history_id"] for entry in selected_entries if entry["is_priority"]}
    focused_hids = {entry["history_id"] for entry in selected_entries if entry["is_focused"]}
    node_diagnostics = [
        diagnostics_by_hid[entry["history_id"]]
        for entry in selected_entries
        if entry["history_id"] in diagnostics_by_hid
    ]

    workshop = str(run.get("workshop") or "illustration").strip() or "illustration"
    chat = _extract_chat_from_records(source_records)
    stage_prompts, moss_prompt_mode = _extract_stage_prompts(
        source_records,
        prompt_keys_by_call=STAGE_PROMPT_KEYS_BY_CALL,
        prompt_keys_by_task_key=STAGE_PROMPT_KEYS_BY_TASK_KEY,
        workshop=workshop,
        toggles=toggles,
    )
    mode = _infer_flow_report_mode(source_records, stage_prompts, toggles)
    llm_transport_settings = _collect_non_sensitive_llm_settings(used_slots)
    safe_toggles = _collect_non_sensitive_toggles(toggles)
    bot_name = _extract_flow_bot_name(run)
    created_at_iso = _format_epoch_iso(run.get("created_at"))
    cleaned_reason = str(report_reason or "").strip()[:MAX_REPORT_REASON_CHARS]

    run_token = _safe_identifier_token(run_id, max_len=64) or "run"
    if focus_id:
        node_token = _safe_identifier_token(focus_id, max_len=16) or "node"
        report_name = f"flow_{run_token}_{node_token}"[:128]
    else:
        report_name = f"flow_{run_token}"[:128]

    all_trace_call_names = [
        str(rec.get("call_name") or "")
        for rec in source_records
        if str(rec.get("call_name") or "")
    ]
    failed_node_labels = [
        item["label"]
        for item in problem_nodes
        if item.get("status") in {"failed", "cancelled"} or int(item.get("failure_count") or 0) > 0
    ]

    metadata: dict[str, Any] = {
        "report_kind": "illustration_flow",
        "workshop": workshop,
        "flow_run_id": run_id,
        "flow_status": flow_status,
        "flow_label": str(run.get("label") or "")[:200],
        "flow_group_label": str(run.get("group_label") or "")[:64],
        "focus_node_id": focus_id,
        "focus_node_label": str(focused_node.get("label") or "") if focused_node else "",
        "focus_node_status": str(focused_node.get("status") or "") if focused_node else "",
        "moss_detail_prompt_mode": moss_prompt_mode,
        "failed_node_labels": failed_node_labels,
        "problem_nodes": problem_nodes,
        "flow_nodes": flow_nodes_overview,
        "node_diagnostics": node_diagnostics,
        "llm_transport_settings": llm_transport_settings,
        "illustration_toggles": safe_toggles,
        "detail_call_names": [str(item.get("call_name") or "") for item in details],
        "trace_call_names": all_trace_call_names,
        "missing_trace_count": 0,
        "truncated_record_count": max(0, len(detail_candidates) - len(selected_entries)),
    }

    payload: dict[str, Any] = {
        "schema_version": 1,
        "source": "comfy-workshop",
        "app_version": _resolve_app_version(),
        "mode": mode,
        "gen_method": "flow_emotion" if workshop == "emotion" else "flow",
        "backup_name": report_name,
        "bot_name": bot_name,
        "created_at": created_at_iso,
        "details": details,
        "metadata": metadata,
    }
    if cleaned_reason:
        payload["report_reason"] = cleaned_reason
    if chat is not None:
        payload["chat"] = chat
    if stage_prompts:
        payload["detail_prompts"] = stage_prompts

    serialized = _fit_payload_size(
        payload,
        priority_history_ids=priority_hids,
        focused_history_ids=focused_hids,
    )
    final_details = payload.get("details") or []
    detail_call_names = [str(item.get("call_name") or "") for item in final_details]
    if metadata.get("detail_call_names") != detail_call_names:
        metadata["detail_call_names"] = detail_call_names
        serialized = _encode_report_json(payload)

    failed_record_count = sum(1 for item in final_details if str(item.get("status") or "") != "ok")
    past_chars = len(str((chat or {}).get("past_context") or ""))
    current_chars = len(str((chat or {}).get("current_source") or (chat or {}).get("raw_chat") or ""))
    summary = {
        "report_kind": "illustration_flow",
        "mode": mode,
        "workshop": workshop,
        "app_version": payload["app_version"],
        "flow_status": flow_status,
        "flow_label": metadata["flow_label"],
        "flow_group_label": metadata["flow_group_label"],
        "focus_node_id": focus_id,
        "focus_node_label": metadata["focus_node_label"],
        "focus_node_status": metadata["focus_node_status"],
        "detail_count": len(final_details),
        "failed_record_count": failed_record_count,
        "detail_call_names": detail_call_names,
        "detail_prompt_files": [item["filename"] for item in stage_prompts.values()],
        "detail_prompt_matched": all(
            bool(item.get("matched_system_prompt")) for item in stage_prompts.values()
        ) if stage_prompts else False,
        "problem_nodes": problem_nodes,
        "llm_transport_settings": llm_transport_settings,
        "has_chat": chat is not None,
        "past_context_chars": past_chars,
        "current_source_chars": current_chars,
        "payload_bytes": len(serialized),
        "missing_trace_count": 0,
        "trimmed_for_size": bool(metadata.get("trimmed_for_size")) or len(detail_candidates) > len(selected_entries),
    }
    return {
        "run_id": run_id,
        "focus_node_id": focus_id,
        "name": report_name,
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
