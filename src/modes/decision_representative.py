"""Shared System One decision-model helpers for representative image selection."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import datetime
from io import BytesIO
import math
import time
import uuid
from typing import Any

SELECTION_MODE_LEGACY = "legacy"
SELECTION_MODE_DECISION = "decision"
VALID_SELECTION_MODES = {SELECTION_MODE_LEGACY, SELECTION_MODE_DECISION}

DECISION_CHUNK_SIZE = 4
DECISION_MAX_IMAGE_BYTES = 3_500_000
DECISION_SETTINGS_HINT = "LLM API 관리 → LLM 설정 → 판단 모델에서 설정하거나 Legacy 방식을 선택하세요."


def normalize_selection_mode(value: object) -> str:
    if value is None or value == "":
        return SELECTION_MODE_LEGACY
    if not isinstance(value, str):
        raise ValueError("지원하지 않는 자동 대표 설정 방식입니다.")
    cleaned = value.strip().lower()
    if not cleaned:
        return SELECTION_MODE_LEGACY
    if cleaned not in VALID_SELECTION_MODES:
        raise ValueError("지원하지 않는 자동 대표 설정 방식입니다.")
    return cleaned


def decision_transport_info() -> dict[str, Any]:
    from modes import llm_service

    try:
        status = llm_service.decision_slot_status()
        return {
            "configured": bool(status.get("configured")),
            "reason": str(status.get("reason") or ""),
            "slot": str(status.get("slot") or llm_service.LLM_DECISION_SLOT),
            "service": str(status.get("service") or ""),
            "model": str(status.get("model") or ""),
            "alias": str(status.get("alias") or ""),
            "max_concurrency": max(1, int(status.get("max_concurrency") or 1)),
        }
    except Exception as exc:
        return {
            "configured": False,
            "reason": str(exc) or "판단 모델 설정을 확인할 수 없습니다.",
            "slot": "llm_decision",
            "service": "",
            "model": "",
            "alias": "",
            "max_concurrency": 1,
        }


def ensure_decision_configured() -> dict[str, Any]:
    from modes import llm_service

    status = llm_service.decision_slot_status()
    if not status.get("configured"):
        reason = str(status.get("reason") or "판단 모델이 설정되지 않았습니다.").strip()
        raise ValueError(f"{reason} {DECISION_SETTINGS_HINT}")
    return status


def balanced_chunks(items: list[dict], max_size: int) -> list[list[dict]]:
    total = len(items)
    if total <= max_size:
        return [list(items)]
    chunk_count = math.ceil(total / max_size)
    base, remainder = divmod(total, chunk_count)
    chunks: list[list[dict]] = []
    start = 0
    for index in range(chunk_count):
        size = base + (1 if index < remainder else 0)
        chunks.append(items[start : start + size])
        start += size
    return chunks


def panel_position_label(index: int, count: int) -> str:
    if count == 2:
        return "left" if index == 1 else "right"
    if count in (3, 4):
        labels = ("top-left", "top-right", "bottom-left", "bottom-right")
        if 1 <= index <= len(labels):
            return labels[index - 1]
    return f"row {(index - 1) // 2 + 1}, column {(index - 1) % 2 + 1}"


def encode_decision_sheet(
    sheet_bytes: bytes,
    *,
    max_bytes: int = DECISION_MAX_IMAGE_BYTES,
) -> tuple[str, str]:
    if len(sheet_bytes) <= max_bytes:
        return base64.b64encode(sheet_bytes).decode("ascii"), "image/png"

    from PIL import Image

    with Image.open(BytesIO(sheet_bytes)) as opened:
        rgb = opened.convert("RGB")
        try:
            for quality in (88, 75):
                encoded = BytesIO()
                rgb.save(encoded, format="JPEG", quality=quality, optimize=True)
                data = encoded.getvalue()
                if len(data) <= max_bytes or quality == 75:
                    return base64.b64encode(data).decode("ascii"), "image/jpeg"
        finally:
            rgb.close()
    return base64.b64encode(sheet_bytes).decode("ascii"), "image/png"


def format_decision_reason(prob: float, confidence: float, *, rounds: int = 1) -> str:
    metrics: list[str] = []
    if prob > 0:
        metrics.append(f"확률 {prob * 100:.1f}%")
    if confidence > 0:
        metrics.append(f"신뢰도 {confidence * 100:.1f}%")
    detail = f" ({', '.join(metrics)})" if metrics else ""
    round_note = f" · {rounds}라운드 비교" if rounds > 1 else ""
    return f"판단 모델 선택{detail}{round_note}"


def build_comparison_sheet_from_images(
    image_bytes_list: list[bytes],
    *,
    tile_width: int = 384,
    tile_height: int = 512,
    header_height: int = 36,
    max_columns: int = 2,
) -> bytes:
    """Arrange raw image bytes into a labeled comparison grid PNG."""
    if not image_bytes_list:
        raise ValueError("비교할 이미지가 없습니다.")
    with contextlib.suppress(ImportError):
        import pillow_avif  # noqa: F401
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    count = len(image_bytes_list)
    columns = max(1, min(max_columns, count))
    rows = (count + columns - 1) // columns
    sheet = Image.new(
        "RGB",
        (columns * tile_width, rows * (tile_height + header_height)),
        "#e8e8e8",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=22)
    for index, raw_bytes in enumerate(image_bytes_list, start=1):
        left = ((index - 1) % columns) * tile_width
        top = ((index - 1) // columns) * (tile_height + header_height)
        with Image.open(BytesIO(raw_bytes)) as original:
            normalized = ImageOps.exif_transpose(original).convert("RGBA")
            canvas = Image.new("RGBA", normalized.size, "white")
            canvas.alpha_composite(normalized)
            tile = ImageOps.contain(canvas.convert("RGB"), (tile_width - 8, tile_height - 8))
            sheet.paste(
                tile,
                (left + (tile_width - tile.width) // 2, top + header_height + (tile_height - tile.height) // 2),
            )
        draw.text((left + 12, top + 6), f"Candidate {index}", font=font, fill="black")
    encoded = BytesIO()
    sheet.save(encoded, format="PNG")
    return encoded.getvalue()


def _has_valid_choice_answer(answer: Any, valid_ids: list[str]) -> bool:
    if not isinstance(answer, dict):
        return False
    raw_choice = str(answer.get("choice") or "").strip()
    if raw_choice in valid_ids:
        return True
    probs = answer.get("probabilities")
    if isinstance(probs, dict):
        for candidate_id in valid_ids:
            value = probs.get(candidate_id)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return True
    return False


async def select_chunk_with_decision_model(
    *,
    count: int,
    sheet_bytes: bytes,
    state: str,
    instructions: str,
    task_key: str,
    call_name: str,
    metadata: dict | None = None,
    metadata_sink: dict | None = None,
    allow_none: bool = False,
    none_criteria: str = "",
) -> tuple[int, float, float]:
    from modes import illustration_decision_model, lighbd_service, llm_service

    valid_ids = [f"candidate_{index}" for index in range(1, count + 1)]
    criteria = {
        f"candidate_{index}": (
            f"Select the panel labeled 'Candidate {index}' "
            f"({panel_position_label(index, count)}) on the comparison sheet."
        )
        for index in range(1, count + 1)
    }
    if allow_none:
        valid_ids.append("none")
        criteria["none"] = (
            none_criteria.strip()
            or "Select none if no candidate panel satisfies the requirements."
        )
    questions = {
        "best_candidate": {
            "type": "choice",
            "instructions": instructions.strip(),
            "criteria": criteria,
        }
    }

    b64, mime = await asyncio.to_thread(encode_decision_sheet, sheet_bytes)
    slot_status = llm_service.decision_slot_status()
    execution_id = uuid.uuid4().hex
    started = time.monotonic()

    record: dict[str, Any] = {
        **(metadata or {}),
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "prompt_id": f"{task_key}:{call_name}",
        "call_name": call_name,
        "task_key": task_key,
        "model": str(slot_status.get("model") or ""),
        "service": str(slot_status.get("service") or llm_service.LLM_DECISION_SERVICE),
        "llm_slot": str(slot_status.get("slot") or llm_service.LLM_DECISION_SLOT),
        "input": [
            {"role": "system", "content": instructions.strip()},
            {"role": "user", "content": state},
        ],
        "image_count": 1,
        "output": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "elapsed": 0.0,
        "tps": 0.0,
        "ttft": 0.0,
        "history_id": execution_id,
        "execution_id": execution_id,
        "parent_execution_id": "",
        "phase": "primary",
        "attempt": 1,
        "total_attempts": 1,
        "attempt_id": execution_id,
        "status": "error",
        "error": "",
    }

    async def _write_history(payload: dict[str, Any]) -> None:
        try:
            await lighbd_service._log_lighbd_history_async(payload)
        except Exception as log_exc:
            print(f"[DECISION_REP] 이력 기록 실패: {type(log_exc).__name__}: {log_exc}")

    try:
        call_usage: dict[str, Any] = {}
        usage_token = llm_service._usage_sink_ctx.set(call_usage)
        try:
            response = await llm_service.callSystemOne(
                state,
                questions,
                slot=llm_service.LLM_DECISION_SLOT,
                images=[(b64, mime)],
                log_history=True,
                task_key=task_key,
                call_name=call_name,
            )
        finally:
            llm_service._usage_sink_ctx.reset(usage_token)
        elapsed = max(0.0, time.monotonic() - started)
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        raw_in = usage.get("input_tokens", usage.get("prompt_tokens"))
        raw_out = usage.get("output_tokens", usage.get("completion_tokens"))
        prompt_tokens = int(raw_in) if isinstance(raw_in, (int, float)) and not isinstance(raw_in, bool) else 0
        completion_tokens = int(raw_out) if isinstance(raw_out, (int, float)) and not isinstance(raw_out, bool) else 0
        cached_tokens = call_usage.get("cached_tokens")
        cached_tokens_estimated = bool(call_usage.get("cached_tokens_estimated"))
        if cached_tokens is None:
            cached_tokens = llm_service._extract_cached_tokens(usage)
            cached_tokens_estimated = False
        cached_fields: dict[str, Any] = (
            {
                "cached_tokens": int(cached_tokens),
                **({"cached_tokens_estimated": True} if cached_tokens_estimated else {}),
            }
            if cached_tokens is not None
            else {}
        )
        tps = completion_tokens / elapsed if elapsed > 0 and completion_tokens > 0 else 0.0
        model_name = str(response.get("model") or record["model"]).strip()
        formatted = llm_service.format_systemone_result(response)

        if metadata_sink is not None:
            metadata_sink.clear()
            metadata_sink.update({
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "elapsed": elapsed,
                "tps": tps,
                "ttft": elapsed,
                "model": model_name,
                "service": record["service"],
                "llm_slot": record["llm_slot"],
                **cached_fields,
            })

        record.update({
            "model": model_name,
            "output": formatted,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "elapsed": round(elapsed, 3),
            "tps": round(tps, 1),
            "ttft": round(elapsed, 3),
            **cached_fields,
        })

        answers = response.get("answers") if isinstance(response.get("answers"), dict) else {}
        answer = answers.get("best_candidate")
        if not _has_valid_choice_answer(answer, valid_ids):
            error_msg = "판단 모델 응답에 유효한 선택 결과가 없습니다."
            record.update({"status": "error", "error": error_msg})
            await _write_history(record)
            raise ValueError(error_msg)

        record.update({"status": "ok", "error": ""})
        await _write_history(record)

        chosen_id, prob, confidence = illustration_decision_model._parse_choice_answer(
            answer,
            valid_ids=valid_ids,
            fallback_id="none" if allow_none else valid_ids[0],
        )
        if allow_none and chosen_id == "none":
            return 0, prob, confidence
        return int(chosen_id.split("_", 1)[1]), prob, confidence
    except ValueError as exc:
        if record.get("error"):
            raise
        elapsed = max(0.0, time.monotonic() - started)
        record.update({
            "elapsed": round(elapsed, 3),
            "ttft": round(elapsed, 3),
            "status": "error",
            "error": str(exc) or "판단 모델 응답 처리 오류",
        })
        await _write_history(record)
        raise
    except Exception as exc:
        elapsed = max(0.0, time.monotonic() - started)
        record.update({
            "elapsed": round(elapsed, 3),
            "ttft": round(elapsed, 3),
            "status": "error",
            "error": str(exc),
        })
        await _write_history(record)
        raise


def _has_valid_noul_answer(answer: Any) -> bool:
    if not isinstance(answer, dict):
        return False
    raw_prob = answer.get("noul")
    if isinstance(raw_prob, (int, float)) and not isinstance(raw_prob, bool):
        return True
    return "answer" in answer


async def judge_image_with_decision_model(
    *,
    image_bytes: bytes,
    state: str,
    instructions: str,
    true_criteria: str,
    false_criteria: str,
    task_key: str,
    call_name: str,
    threshold: float = 0.5,
    metadata: dict | None = None,
    metadata_sink: dict | None = None,
) -> tuple[bool, float]:
    """Judge a single image using a System One binary (noul) decision question."""
    from modes import illustration_decision_model, lighbd_service, llm_service

    questions = {
        "is_usable": {
            "type": "noul",
            "instructions": instructions.strip(),
            "criteria": {
                "true": true_criteria.strip(),
                "false": false_criteria.strip(),
            },
        }
    }

    b64, mime = await asyncio.to_thread(encode_decision_sheet, image_bytes)
    slot_status = llm_service.decision_slot_status()
    execution_id = uuid.uuid4().hex
    started = time.monotonic()

    record: dict[str, Any] = {
        **(metadata or {}),
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "prompt_id": f"{task_key}:{call_name}",
        "call_name": call_name,
        "task_key": task_key,
        "model": str(slot_status.get("model") or ""),
        "service": str(slot_status.get("service") or llm_service.LLM_DECISION_SERVICE),
        "llm_slot": str(slot_status.get("slot") or llm_service.LLM_DECISION_SLOT),
        "input": [
            {"role": "system", "content": instructions.strip()},
            {"role": "user", "content": state},
        ],
        "image_count": 1,
        "output": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "elapsed": 0.0,
        "tps": 0.0,
        "ttft": 0.0,
        "history_id": execution_id,
        "execution_id": execution_id,
        "parent_execution_id": "",
        "phase": "primary",
        "attempt": 1,
        "total_attempts": 1,
        "attempt_id": execution_id,
        "status": "error",
        "error": "",
    }

    async def _write_history(payload: dict[str, Any]) -> None:
        try:
            await lighbd_service._log_lighbd_history_async(payload)
        except Exception as log_exc:
            print(f"[DECISION_REP] 이력 기록 실패: {type(log_exc).__name__}: {log_exc}")

    try:
        call_usage: dict[str, Any] = {}
        usage_token = llm_service._usage_sink_ctx.set(call_usage)
        try:
            response = await llm_service.callSystemOne(
                state,
                questions,
                slot=llm_service.LLM_DECISION_SLOT,
                images=[(b64, mime)],
                log_history=True,
                task_key=task_key,
                call_name=call_name,
            )
        finally:
            llm_service._usage_sink_ctx.reset(usage_token)
        elapsed = max(0.0, time.monotonic() - started)
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        raw_in = usage.get("input_tokens", usage.get("prompt_tokens"))
        raw_out = usage.get("output_tokens", usage.get("completion_tokens"))
        prompt_tokens = int(raw_in) if isinstance(raw_in, (int, float)) and not isinstance(raw_in, bool) else 0
        completion_tokens = int(raw_out) if isinstance(raw_out, (int, float)) and not isinstance(raw_out, bool) else 0
        cached_tokens = call_usage.get("cached_tokens")
        cached_tokens_estimated = bool(call_usage.get("cached_tokens_estimated"))
        if cached_tokens is None:
            cached_tokens = llm_service._extract_cached_tokens(usage)
            cached_tokens_estimated = False
        cached_fields: dict[str, Any] = (
            {
                "cached_tokens": int(cached_tokens),
                **({"cached_tokens_estimated": True} if cached_tokens_estimated else {}),
            }
            if cached_tokens is not None
            else {}
        )
        tps = completion_tokens / elapsed if elapsed > 0 and completion_tokens > 0 else 0.0
        model_name = str(response.get("model") or record["model"]).strip()
        formatted = llm_service.format_systemone_result(response)

        if metadata_sink is not None:
            metadata_sink.clear()
            metadata_sink.update({
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "elapsed": elapsed,
                "tps": tps,
                "ttft": elapsed,
                "model": model_name,
                "service": record["service"],
                "llm_slot": record["llm_slot"],
                **cached_fields,
            })

        record.update({
            "model": model_name,
            "output": formatted,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "elapsed": round(elapsed, 3),
            "tps": round(tps, 1),
            "ttft": round(elapsed, 3),
            **cached_fields,
        })

        answers = response.get("answers") if isinstance(response.get("answers"), dict) else {}
        answer = answers.get("is_usable")
        if not _has_valid_noul_answer(answer):
            error_msg = "판단 모델 응답에 유효한 판정 결과가 없습니다."
            record.update({"status": "error", "error": error_msg})
            await _write_history(record)
            raise ValueError(error_msg)

        record.update({"status": "ok", "error": ""})
        await _write_history(record)

        return illustration_decision_model._parse_noul_answer(answer, threshold=threshold)
    except ValueError as exc:
        if record.get("error"):
            raise
        elapsed = max(0.0, time.monotonic() - started)
        record.update({
            "elapsed": round(elapsed, 3),
            "ttft": round(elapsed, 3),
            "status": "error",
            "error": str(exc) or "판단 모델 응답 처리 오류",
        })
        await _write_history(record)
        raise
    except Exception as exc:
        elapsed = max(0.0, time.monotonic() - started)
        record.update({
            "elapsed": round(elapsed, 3),
            "ttft": round(elapsed, 3),
            "status": "error",
            "error": str(exc),
        })
        await _write_history(record)
        raise
