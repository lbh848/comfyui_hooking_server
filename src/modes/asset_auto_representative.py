"""Automatic representative image selection for workshop asset and background asset folders."""
from __future__ import annotations

import asyncio
import base64
from io import BytesIO
import math
from pathlib import Path
import re

from llm_settings import LLM_SP_SLOTS
from modes.decision_representative import (
    DECISION_CHUNK_SIZE,
    SELECTION_MODE_DECISION,
    SELECTION_MODE_LEGACY,
    balanced_chunks,
    decision_transport_info,
    ensure_decision_configured,
    format_decision_reason,
    normalize_selection_mode,
    select_chunk_with_decision_model,
)

TASK_KEY = "asset_auto_representative"
ASSET_WORKSPACE = "asset"
BG_ASSET_WORKSPACE = "bg_asset"
_VALID_WORKSPACES = {ASSET_WORKSPACE, BG_ASSET_WORKSPACE}

_PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
_PROMPT_PATHS = {
    ASSET_WORKSPACE: _PROMPTS_DIR / "asset_auto_representative.txt",
    BG_ASSET_WORKSPACE: _PROMPTS_DIR / "bg_asset_auto_representative.txt",
}
_DECISION_PROMPT_PATHS = {
    ASSET_WORKSPACE: _PROMPTS_DIR / "asset_auto_representative_decision.txt",
    BG_ASSET_WORKSPACE: _PROMPTS_DIR / "bg_asset_auto_representative_decision.txt",
}

_MULTI_IMAGE_CHUNK_SIZE = 6
_SHEET_CHUNK_SIZE = 4
_MAX_INDIVIDUAL_DIMENSION = 1024
_NEUTRAL_BG = (230, 230, 230)


def _normalize_workspace(workspace: str) -> str:
    value = str(workspace or "").strip()
    if value not in _VALID_WORKSPACES:
        raise ValueError(f"지원하지 않는 에셋 작업공간입니다: {workspace!r}")
    return value


def _normalize_segment(value: object, label: str, *, required: bool = False) -> str:
    if value is None:
        if required:
            raise ValueError(f"{label}을(를) 선택하세요.")
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{label} 형식을 확인하세요.")
    cleaned = value.strip()
    if required and not cleaned:
        raise ValueError(f"{label}을(를) 선택하세요.")
    return cleaned


def _routing_transport_info() -> dict:
    from modes import llm_service

    try:
        primary, fallback = llm_service._routing_for(TASK_KEY)
    except Exception:
        return {
            "configured": False,
            "primary_slot": "",
            "fallback_slot": "",
            "use_comparison_sheet": False,
            "max_concurrency": 1,
        }
    use_sheet = primary in LLM_SP_SLOTS or (fallback in LLM_SP_SLOTS if fallback else False)
    try:
        max_concurrency = max(1, int(llm_service.routing_primary_max_concurrency(TASK_KEY) or 1))
    except Exception:
        max_concurrency = 1
    return {
        "configured": True,
        "primary_slot": primary,
        "fallback_slot": fallback or "",
        "use_comparison_sheet": use_sheet,
        "max_concurrency": max_concurrency,
    }


def auto_representative_transport_status() -> dict:
    transport = _routing_transport_info()
    decision = decision_transport_info()
    return {
        "success": True,
        "max_concurrency": transport["max_concurrency"],
        "llm_configured": transport["configured"],
        "use_comparison_sheet": transport["use_comparison_sheet"],
        "decision_configured": bool(decision["configured"]),
        "decision_reason": str(decision["reason"] or ""),
        "decision_model": str(decision.get("alias") or decision.get("model") or ""),
        "decision_max_concurrency": max(1, int(decision.get("max_concurrency") or 1)),
    }


def _folder_entry(workspace: str, entity: str, item: dict) -> dict:
    level2 = str(item.get("outfit") or "")
    level3 = str(item.get("expression") or "")
    rep_file = str(item.get("representative") or "")
    has_rep = bool(rep_file and item.get("local_path"))
    image_count = int(item.get("image_count") or 0)
    base = {
        "image_count": image_count,
        "current_representative": rep_file if has_rep else "",
        "has_representative": has_rep,
    }
    if workspace == BG_ASSET_WORKSPACE:
        return {"theme": entity, "place": level2, "atmosphere": level3, **base}
    return {"character": entity, "outfit": level2, "expression": level3, **base}


def plan_auto_representative(
    mode,
    *,
    workspace: str,
    entity: str,
    level2: str = "",
    level3: str = "",
) -> dict:
    """List candidate folders for automatic representative selection within the requested scope."""
    ws = _normalize_workspace(workspace)
    entity_label = "테마" if ws == BG_ASSET_WORKSPACE else "캐릭터"
    level2_label = "장소" if ws == BG_ASSET_WORKSPACE else "복장"
    level3_label = "시간대" if ws == BG_ASSET_WORKSPACE else "표정"

    clean_entity = _normalize_segment(entity, entity_label, required=True)
    clean_level2 = _normalize_segment(level2, level2_label)
    clean_level3 = _normalize_segment(level3, level3_label)
    if clean_level3 and not clean_level2:
        raise ValueError(f"{level3_label}을(를) 지정하려면 {level2_label}도 함께 지정하세요.")

    gallery = mode.list_character_gallery(clean_entity)
    safe_level2 = mode._safe_dirname(clean_level2) if clean_level2 else ""
    safe_level3 = mode._safe_dirname(clean_level3) if clean_level3 else ""

    folders: list[dict] = []
    for item in gallery:
        item_l2 = str(item.get("outfit") or "")
        item_l3 = str(item.get("expression") or "")
        if clean_level2 and item_l2 not in {clean_level2, safe_level2}:
            continue
        if clean_level3 and item_l3 not in {clean_level3, safe_level3}:
            continue
        if int(item.get("image_count") or 0) <= 0:
            continue
        folders.append(_folder_entry(ws, clean_entity, item))

    existing_count = sum(1 for folder in folders if folder["has_representative"])
    missing_count = len(folders) - existing_count

    payload = {
        **auto_representative_transport_status(),
        "workspace": ws,
        "total_folders": len(folders),
        "existing_representative_count": existing_count,
        "missing_representative_count": missing_count,
        "folders": folders,
    }
    if ws == BG_ASSET_WORKSPACE:
        payload.update(theme=clean_entity, place=clean_level2, atmosphere=clean_level3)
    else:
        payload.update(character=clean_entity, outfit=clean_level2, expression=clean_level3)
    return payload


def _load_normalized_rgb(path: Path):
    from PIL import Image, ImageOps

    with Image.open(path) as opened:
        opened.seek(0)
        transposed = ImageOps.exif_transpose(opened)
        try:
            transposed.load()
            if transposed.mode in {"RGBA", "LA"} or (
                transposed.mode == "P" and "transparency" in transposed.info
            ):
                rgba = transposed.convert("RGBA")
                canvas = Image.new("RGBA", rgba.size, (*_NEUTRAL_BG, 255))
                canvas.alpha_composite(rgba)
                rgba.close()
                rgb = canvas.convert("RGB")
                canvas.close()
                return rgb
            return transposed.convert("RGB")
        finally:
            if transposed is not opened:
                transposed.close()


def _prepare_individual_images(candidates: list[dict]) -> tuple[list[dict], list[tuple[str, str, str]]]:
    from PIL import Image, ImageOps

    resampling = getattr(Image, "Resampling", Image).LANCZOS
    valid_candidates: list[dict] = []
    encoded_images: list[tuple[str, str, str]] = []
    for candidate in candidates:
        path = Path(candidate["local_path"])
        try:
            rgb = _load_normalized_rgb(path)
        except Exception as exc:
            print(f"[AUTO_REP] 후보 이미지 읽기 실패로 제외: path={path!r}, error={type(exc).__name__}: {exc}")
            continue
        try:
            if max(rgb.width, rgb.height) > _MAX_INDIVIDUAL_DIMENSION:
                resized = ImageOps.contain(
                    rgb, (_MAX_INDIVIDUAL_DIMENSION, _MAX_INDIVIDUAL_DIMENSION), method=resampling
                )
                rgb.close()
                rgb = resized
            buf = BytesIO()
            rgb.save(buf, format="PNG", optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        finally:
            rgb.close()
        valid_candidates.append(candidate)
        encoded_images.append((b64, "image/png", f"Candidate {len(valid_candidates)}"))
    return valid_candidates, encoded_images


def _build_comparison_sheet(candidates: list[dict], workspace: str) -> tuple[list[dict], bytes]:
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    resampling = getattr(Image, "Resampling", Image).LANCZOS
    loaded: list[tuple[dict, Image.Image]] = []
    for candidate in candidates:
        path = Path(candidate["local_path"])
        try:
            loaded.append((candidate, _load_normalized_rgb(path)))
        except Exception as exc:
            print(f"[AUTO_REP] 비교 시트 후보 읽기 실패로 제외: path={path!r}, error={type(exc).__name__}: {exc}")

    valid_candidates = [item[0] for item in loaded]
    if len(loaded) < 2:
        for _, image in loaded:
            image.close()
        return valid_candidates, b""

    tile_w, tile_h = (760, 480) if workspace == BG_ASSET_WORKSPACE else (560, 760)
    header_h = 40
    columns = min(2, len(loaded))
    rows = math.ceil(len(loaded) / columns)
    sheet = Image.new("RGB", (columns * tile_w, rows * (tile_h + header_h)), _NEUTRAL_BG)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=24)
    try:
        for index, (_, rgb) in enumerate(loaded, start=1):
            left = ((index - 1) % columns) * tile_w
            top = ((index - 1) // columns) * (tile_h + header_h)
            try:
                tile = ImageOps.contain(rgb, (tile_w - 12, tile_h - 12), method=resampling)
                try:
                    paste_x = left + (tile_w - tile.width) // 2
                    paste_y = top + header_h + (tile_h - tile.height) // 2
                    sheet.paste(tile, (paste_x, paste_y))
                finally:
                    tile.close()
            finally:
                rgb.close()
            draw.text((left + 12, top + 6), f"Candidate {index}", font=font, fill=(20, 20, 20))
        out = BytesIO()
        sheet.save(out, format="PNG", optimize=True)
        return valid_candidates, out.getvalue()
    finally:
        sheet.close()


def _parse_candidate_index(value: object, count: int) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 1 <= value <= count else None
    if isinstance(value, str):
        cleaned = value.strip()
        match = re.fullmatch(r"(?:candidate\s*)?(\d+)", cleaned, flags=re.IGNORECASE)
        if match:
            parsed = int(match.group(1))
            return parsed if 1 <= parsed <= count else None
    return None


def _build_user_prompt(
    *,
    workspace: str,
    entity: str,
    level2: str,
    level3: str,
    count: int,
    use_sheet: bool,
) -> str:
    layout = (
        f"The comparison sheet contains {count} numbered candidate panels (Candidate 1 to Candidate {count})."
        if use_sheet
        else f"There are {count} separate labeled candidate images (Candidate 1 to Candidate {count})."
    )
    if workspace == BG_ASSET_WORKSPACE:
        context = f"Background folder labels (reference context only): theme={entity!r}, place={level2!r}, time_or_atmosphere={level3!r}."
    else:
        context = f"Character asset folder labels (reference context only): character={entity!r}, outfit={level2!r}, expression={level3!r}."
    return (
        f"{layout}\n"
        f"{context}\n"
        "Compare all supplied candidates directly, avoid glaring defects, and select exactly one cleanest representative. "
        "Return only the requested JSON object."
    )


async def _select_from_chunk(
    candidates: list[dict],
    *,
    workspace: str,
    entity: str,
    level2: str,
    level3: str,
    use_sheet: bool,
    round_index: int,
    metadata_sink: dict | None = None,
) -> tuple[dict, str]:
    from modes.lighbd_service import call_logged_llm_vision_task
    from modes.llm_prompt_edit import parse_llm_json
    from modes.llm_service import create_llm_execution_context

    if use_sheet:
        valid_candidates, sheet_bytes = await asyncio.to_thread(_build_comparison_sheet, candidates, workspace)
        encoded_images = None
    else:
        valid_candidates, encoded_images = await asyncio.to_thread(_prepare_individual_images, candidates)
        sheet_bytes = b""

    if not valid_candidates:
        raise ValueError("비교할 수 있는 유효한 이미지가 없습니다.")
    if len(valid_candidates) == 1:
        return valid_candidates[0], "읽을 수 있는 후보가 1장이므로 해당 이미지를 선택했습니다."

    system_prompt = _PROMPT_PATHS[workspace].read_text(encoding="utf-8").strip()
    user_prompt = _build_user_prompt(
        workspace=workspace,
        entity=entity,
        level2=level2,
        level3=level3,
        count=len(valid_candidates),
        use_sheet=use_sheet,
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    accepted: dict = {}

    def validate(raw):
        try:
            parsed = parse_llm_json(raw)
            if not isinstance(parsed, dict):
                return False, "Return a JSON object with reason and candidate."
            selected = _parse_candidate_index(parsed.get("candidate"), len(valid_candidates))
            if selected is None:
                return False, f"Return candidate as an integer from 1 to {len(valid_candidates)}."
            reason = parsed.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                return False, "Return a short non-empty reason."
            accepted["candidate"] = valid_candidates[selected - 1]
            accepted["reason"] = reason.strip()
            return True, ""
        except (ValueError, TypeError, AttributeError) as exc:
            return False, f"Invalid selection JSON: {exc}"

    prefix = "배경 자동 대표 설정" if workspace == BG_ASSET_WORKSPACE else "에셋 자동 대표 설정"
    call_name = f"{prefix} · {entity}/{level2}/{level3}"
    context = create_llm_execution_context(
        TASK_KEY,
        call_name=call_name,
        json_mode=True,
        metadata={
            "workspace": workspace,
            "entity": entity,
            "level2": level2,
            "level3": level3,
            "candidate_count": len(valid_candidates),
            "round": round_index,
            "vision_image_count": 1 if use_sheet else len(valid_candidates),
        },
    )

    execution_result = await call_logged_llm_vision_task(
        context,
        messages,
        image_bytes=sheet_bytes if use_sheet else None,
        image_mime="image/png",
        images=None if use_sheet else encoded_images,
        result_validator=validate,
        metadata_sink=metadata_sink,
    )
    raw = execution_result.to_legacy()
    valid, error = validate(raw)
    if not valid or "candidate" not in accepted:
        detail = raw or getattr(execution_result, "reason", "") or error
        raise ValueError(f"대표 이미지 선택 실패: {detail}")
    return accepted["candidate"], accepted["reason"]


def _build_decision_state(
    *,
    workspace: str,
    entity: str,
    level2: str,
    level3: str,
    count: int,
    round_index: int,
) -> str:
    keys = ", ".join(f"candidate_{index}" for index in range(1, count + 1))
    if workspace == BG_ASSET_WORKSPACE:
        context = f"Background folder labels (reference context only): theme={entity!r}, place={level2!r}, time_or_atmosphere={level3!r}."
    else:
        context = f"Character asset folder labels (reference context only): character={entity!r}, outfit={level2!r}, expression={level3!r}."
    lines = [
        f"The attached comparison sheet contains {count} numbered candidate panels (Candidate 1 to Candidate {count}).",
        context,
    ]
    if round_index > 1:
        lines.append(f"Comparison round: {round_index}.")
    lines.append(
        f"Candidate keys correspond directly to the panel labels above each image: {keys}. "
        "Compare all panels directly, avoid glaring defects, and select exactly one cleanest representative."
    )
    return "\n".join(lines)


async def _select_from_chunk_decision(
    candidates: list[dict],
    *,
    workspace: str,
    entity: str,
    level2: str,
    level3: str,
    round_index: int,
    metadata_sink: dict | None = None,
) -> tuple[dict, str]:
    valid_candidates, sheet_bytes = await asyncio.to_thread(_build_comparison_sheet, candidates, workspace)
    if not valid_candidates:
        raise ValueError("비교할 수 있는 유효한 이미지가 없습니다.")
    if len(valid_candidates) == 1:
        return valid_candidates[0], "읽을 수 있는 후보가 1장이므로 해당 이미지를 선택했습니다."

    instructions = _DECISION_PROMPT_PATHS[workspace].read_text(encoding="utf-8").strip()
    state = _build_decision_state(
        workspace=workspace,
        entity=entity,
        level2=level2,
        level3=level3,
        count=len(valid_candidates),
        round_index=round_index,
    )
    prefix = "배경 자동 대표 설정" if workspace == BG_ASSET_WORKSPACE else "에셋 자동 대표 설정"
    call_name = f"{prefix} · {entity}/{level2}/{level3}"
    selected_idx, prob, conf = await select_chunk_with_decision_model(
        count=len(valid_candidates),
        sheet_bytes=sheet_bytes,
        state=state,
        instructions=instructions,
        task_key=TASK_KEY,
        call_name=call_name,
        metadata={
            "workspace": workspace,
            "entity": entity,
            "level2": level2,
            "level3": level3,
            "candidate_count": len(valid_candidates),
            "round": round_index,
            "vision_image_count": 1,
            "selection_mode": SELECTION_MODE_DECISION,
        },
        metadata_sink=metadata_sink,
    )
    return valid_candidates[selected_idx - 1], format_decision_reason(prob, conf, rounds=round_index)


async def select_and_apply_folder_representative(
    mode,
    *,
    workspace: str,
    entity: str,
    level2: str,
    level3: str,
    skip_existing: bool = True,
    selection_mode: str = SELECTION_MODE_LEGACY,
) -> dict:
    """Select the cleanest representative image in one folder and save it immediately."""
    ws = _normalize_workspace(workspace)
    mode_name = normalize_selection_mode(selection_mode)
    entity_label = "테마" if ws == BG_ASSET_WORKSPACE else "캐릭터"
    level2_label = "장소" if ws == BG_ASSET_WORKSPACE else "복장"
    level3_label = "시간대" if ws == BG_ASSET_WORKSPACE else "표정"

    clean_entity = _normalize_segment(entity, entity_label, required=True)
    clean_level2 = _normalize_segment(level2, level2_label, required=True)
    clean_level3 = _normalize_segment(level3, level3_label, required=True)

    listing = await asyncio.to_thread(mode.list_images, clean_entity, clean_level2, clean_level3)
    all_images = list(listing.get("images") or [])
    current_rep = str(listing.get("representative") or "")
    rep_exists = bool(current_rep and any(img.get("filename") == current_rep for img in all_images))

    def _result(status: str, filename: str, reason: str, **extra) -> dict:
        payload = {
            "success": True,
            "workspace": ws,
            "status": status,
            "filename": filename,
            "reason": reason,
            "candidate_count": len(all_images),
            **extra,
        }
        if ws == BG_ASSET_WORKSPACE:
            payload.update(theme=clean_entity, place=clean_level2, atmosphere=clean_level3)
        else:
            payload.update(character=clean_entity, outfit=clean_level2, expression=clean_level3)
        return payload

    if skip_existing and rep_exists:
        return _result("skipped", current_rep, "이미 대표 이미지가 설정되어 건너뛰었습니다.")

    if not all_images:
        return _result("skipped", "", "폴더에 선택할 이미지가 없습니다.")

    # Prefer static images over animated assets when both exist in the same folder.
    static_images = [img for img in all_images if not img.get("is_animated")]
    candidates = static_images if static_images else all_images

    if len(candidates) == 1:
        chosen_name = str(candidates[0]["filename"])
        save = await asyncio.to_thread(
            mode.set_representative,
            clean_entity,
            clean_level2,
            clean_level3,
            chosen_name,
            toggle=False,
        )
        if not save.get("success"):
            raise ValueError(save.get("error") or "대표 이미지 저장에 실패했습니다.")
        return _result(
            "selected",
            chosen_name,
            "후보가 1장이므로 바로 대표 이미지로 설정했습니다.",
            automatic_single=True,
            rounds=0,
            selection_mode=mode_name,
        )

    if mode_name == SELECTION_MODE_DECISION:
        ensure_decision_configured()
        use_sheet = True
        chunk_size = DECISION_CHUNK_SIZE
    else:
        transport = _routing_transport_info()
        if not transport["configured"]:
            raise ValueError(
                "LLM API 관리 → 외부 LLM 분기 → 에셋 관리 → 에셋·배경 자동 대표 설정에서 사용할 비전 LLM을 먼저 설정하세요."
            )
        use_sheet = transport["use_comparison_sheet"]
        chunk_size = _SHEET_CHUNK_SIZE if use_sheet else _MULTI_IMAGE_CHUNK_SIZE

    remaining = list(candidates)
    final_reason = ""
    rounds = 0
    while len(remaining) > 1:
        rounds += 1
        chunks = balanced_chunks(remaining, chunk_size)
        next_round: list[dict] = []
        last_reason = ""
        for chunk in chunks:
            if mode_name == SELECTION_MODE_DECISION:
                winner, reason = await _select_from_chunk_decision(
                    chunk,
                    workspace=ws,
                    entity=clean_entity,
                    level2=clean_level2,
                    level3=clean_level3,
                    round_index=rounds,
                )
            else:
                winner, reason = await _select_from_chunk(
                    chunk,
                    workspace=ws,
                    entity=clean_entity,
                    level2=clean_level2,
                    level3=clean_level3,
                    use_sheet=use_sheet,
                    round_index=rounds,
                )
            next_round.append(winner)
            last_reason = reason
        remaining = next_round
        final_reason = last_reason

    chosen_name = str(remaining[0]["filename"])
    save = await asyncio.to_thread(
        mode.set_representative,
        clean_entity,
        clean_level2,
        clean_level3,
        chosen_name,
        toggle=False,
    )
    if not save.get("success"):
        raise ValueError(save.get("error") or "대표 이미지 저장에 실패했습니다.")
    return _result(
        "selected",
        chosen_name,
        final_reason or "비교 결과 가장 깔끔한 이미지를 대표로 설정했습니다.",
        automatic_single=False,
        rounds=rounds,
        selection_mode=mode_name,
    )


def register_auto_representative_runtime(server, workspace: str, mode, *, prefix: str) -> None:
    """Register plan and select routes for one asset workspace on the shared runtime app."""
    from aiohttp import web

    ws = _normalize_workspace(workspace)
    is_bg = ws == BG_ASSET_WORKSPACE
    base = prefix.rstrip("/")

    def _extract_scope(body: dict) -> tuple[str, str, str]:
        if is_bg:
            entity = body.get("theme", "")
            level2 = body.get("place", "")
            level3 = body.get("atmosphere") if "atmosphere" in body else body.get("time", "")
        else:
            entity = body.get("character", "")
            level2 = body.get("outfit", "")
            level3 = body.get("expression", "")
        return entity, level2, level3

    async def handle_plan(request: web.Request) -> web.Response:
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("자동 대표 설정 요청 형식을 확인하세요.")
            entity, level2, level3 = _extract_scope(body)
            result = await asyncio.to_thread(
                plan_auto_representative,
                mode,
                workspace=ws,
                entity=entity,
                level2=level2,
                level3=level3,
            )
            return web.json_response(result, headers={"Cache-Control": "no-store"})
        except (ValueError, TypeError, OSError) as exc:
            return web.json_response({"success": False, "error": str(exc)}, status=400)

    async def handle_select(request: web.Request) -> web.Response:
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("자동 대표 설정 요청 형식을 확인하세요.")
            entity, level2, level3 = _extract_scope(body)
            skip_existing = bool(body.get("skip_existing", True))
            selection_mode = body.get("selection_mode", SELECTION_MODE_LEGACY)
            result = await select_and_apply_folder_representative(
                mode,
                workspace=ws,
                entity=entity,
                level2=level2,
                level3=level3,
                skip_existing=skip_existing,
                selection_mode=selection_mode,
            )
            return web.json_response(result, headers={"Cache-Control": "no-store"})
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            return web.json_response({"success": False, "error": str(exc)}, status=400)

    async def handle_transport(request: web.Request) -> web.Response:
        del request
        return web.json_response(auto_representative_transport_status(), headers={"Cache-Control": "no-store"})

    server.app.router.add_post(f"{base}/plan", handle_plan)
    server.app.router.add_post(f"{base}/transport", handle_transport)
    server.app.router.add_post(f"{base}/select", handle_select)

