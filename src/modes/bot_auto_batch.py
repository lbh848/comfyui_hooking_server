"""Filename-indexed candidates and routed vision representative selection."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

from modes.visual_profiles import MAX_VISUAL_CARDS, effective_character_cards

TASK_KEY = "bot_auto_batch"
PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "bot_auto_batch.txt"
IMAGE_EXTENSIONS = {".png", ".webp", ".jpg", ".jpeg", ".gif", ".bmp", ".avif"}


def _split_terms(value) -> list[str]:
    values = re.split(r"[|,;\n]", value) if isinstance(value, str) else value
    return list(dict.fromkeys(str(word).strip().casefold() for word in values if str(word).strip()))


def normalize_indices(value) -> list[str]:
    if not isinstance(value, (str, list)):
        raise ValueError("검색 색인을 입력하세요.")
    indices = _split_terms(value)
    if len(indices) > 8 or any(len(word) > 80 for word in indices):
        raise ValueError("검색 색인은 최대 8개, 각 80자 이내로 입력하세요.")
    return indices


def normalize_exclude_indices(value) -> list[str]:
    if value is None or value == "":
        return []
    if not isinstance(value, (str, list)):
        raise ValueError("제외 색인을 확인하세요.")
    excludes = _split_terms(value)
    if len(excludes) > 8 or any(len(word) > 80 for word in excludes):
        raise ValueError("제외 색인은 최대 8개, 각 80자 이내로 입력하세요.")
    return excludes


def image_stem(filename: str) -> str:
    while Path(filename).suffix.lower() in IMAGE_EXTENSIONS:
        filename = str(Path(filename).with_suffix("")).rstrip(".")
    return filename


def is_excluded(filename: str, exclude_indices) -> bool:
    stem = image_stem(filename)
    return any(re.search(re.escape(word), stem, re.IGNORECASE) for word in exclude_indices)


def candidate_identity(filename: str, indices: list[str], exclude_indices=()) -> tuple[str, str] | None:
    # Exclusions remove literal filename matches before any index grouping, so an
    # excluded image is never offered as a candidate or a fallback choice.
    if is_excluded(filename, exclude_indices):
        return None
    stem = image_stem(filename)
    if not indices:
        return re.sub(r"[_\s-]+", "_", stem.strip(" _-.")).casefold(), ""
    # Indices are user-defined literal strings, not inferred filename fields.
    # Prefer the most specific match when supplied indices overlap.
    for word in sorted(indices, key=len, reverse=True):
        match = re.search(re.escape(word), stem, re.IGNORECASE)
        if match:
            remainder = (stem[:match.start()] + stem[match.end():]).strip(" _-.")
            key = re.sub(r"[_\s-]+", "_", remainder).casefold()
            return key, word
    return None


def _compile_terms(terms) -> list[tuple[str, re.Pattern[str]]]:
    return [(word, re.compile(re.escape(word), re.IGNORECASE)) for word in terms]


def _is_excluded_stem(stem: str, exclude_patterns: list[tuple[str, re.Pattern[str]]]) -> bool:
    return any(pattern.search(stem) for _word, pattern in exclude_patterns)


def _candidate_identity_from_stem(
    stem: str,
    index_patterns: list[tuple[str, re.Pattern[str]]],
    exclude_patterns: list[tuple[str, re.Pattern[str]]] = (),
) -> tuple[str, str] | None:
    if _is_excluded_stem(stem, exclude_patterns):
        return None
    if not index_patterns:
        return re.sub(r"[_\s-]+", "_", stem.strip(" _-.")).casefold(), ""
    for word, pattern in index_patterns:
        match = pattern.search(stem)
        if match:
            remainder = (stem[:match.start()] + stem[match.end():]).strip(" _-.")
            key = re.sub(r"[_\s-]+", "_", remainder).casefold()
            return key, word
    return None


def character_candidates(
    bot_name: str,
    character: dict,
    directory: Path,
    indices: list[str],
    exclude_indices=(),
    *,
    _index_patterns: list[tuple[str, re.Pattern[str]]] | None = None,
    _exclude_patterns: list[tuple[str, re.Pattern[str]]] | None = None,
) -> dict:
    groups = {}
    stats = []
    all_candidates = []
    all_stats = []
    index_patterns = (
        _index_patterns
        if _index_patterns is not None
        else _compile_terms(sorted(indices, key=len, reverse=True))
    )
    exclude_patterns = (
        _exclude_patterns
        if _exclude_patterns is not None
        else _compile_terms(exclude_indices)
    )
    directory = directory.resolve()
    quoted_bot = quote(bot_name, safe="")
    quoted_char = quote(character["name"], safe="")
    url_prefix = f"/api/bot_mode/image/{quoted_bot}/{quoted_char}/"
    if directory.is_dir():
        with os.scandir(directory) as scan:
            entries = sorted(scan, key=lambda entry: entry.name.casefold())
        for entry in entries:
            name = entry.name
            if name.startswith("_") or os.path.splitext(name)[1].lower() not in IMAGE_EXTENSIONS:
                continue
            stem = image_stem(name)
            if _is_excluded_stem(stem, exclude_patterns):
                continue
            is_link = entry.is_symlink()
            if is_link:
                path = Path(entry.path)
                if not path.is_file() or path.resolve().parent != directory:
                    continue
                stat = path.stat()
            else:
                if not entry.is_file(follow_symlinks=False):
                    continue
                stat = entry.stat(follow_symlinks=False)
            file_stat = (name, stat.st_size, stat.st_mtime_ns)
            candidate = {
                "filename": name, "emotion": "",
                "url": f"{url_prefix}{quote(name, safe='')}?v={stat.st_mtime_ns}",
            }
            all_candidates.append(candidate)
            all_stats.append(file_stat)
            identity = _candidate_identity_from_stem(stem, index_patterns)
            if identity is None:
                continue
            key, emotion = identity
            stats.append(file_stat)
            group = groups.setdefault(key, {"key": key, "label": key.replace("_", " "), "candidates": []})
            group["candidates"].append({**candidate, "emotion": emotion})
    cards, _ = effective_character_cards(character, None)
    grouped = list(groups.values())
    used = set()
    # Match saved cards using the same explicit search criteria before reusing slots.
    for group in grouped:
        for card in cards:
            if card["id"] in used:
                continue
            rep = next(iter(card.get("rep_images") or []), "")
            identity = _candidate_identity_from_stem(image_stem(rep), index_patterns, exclude_patterns) if rep else None
            rep_key = identity[0] if identity else re.sub(r"[_\s-]+", "_", image_stem(rep).strip(" _-.")).casefold()
            if rep and rep_key == group["key"]:
                group["visual_card_id"] = card["id"]
                used.add(card["id"])
                break
    available = [card for card in cards if card["id"] not in used]
    for group in grouped:
        if "visual_card_id" not in group:
            group["visual_card_id"] = available.pop(0)["id"] if available else ""
    # The primary card cannot be removed. Reuse it if all candidates matched later cards.
    if grouped and cards and cards[0]["id"] not in {group["visual_card_id"] for group in grouped}:
        grouped[0]["visual_card_id"] = cards[0]["id"]
    fallback_first = not grouped and bool(all_candidates)
    if fallback_first:
        # With no matching profile, update only the primary representative.
        # Keep all images available for a manual choice and fingerprint checks.
        grouped = [{"key": "__fallback__", "label": "전체 이미지", "visual_card_id": cards[0]["id"],
                    "candidates": all_candidates, "fallback_first": True}]
        stats = all_stats
    assigned = {group["visual_card_id"] for group in grouped}
    removed = [card["id"] for card in cards if card["id"] not in assigned] if grouped and not fallback_first else []
    fingerprint_character = (
        {key: value for key, value in character.items() if key != "imported_lore"}
        if "imported_lore" in character
        else character
    )
    fingerprint = hashlib.sha256(
        json.dumps([fingerprint_character, indices, list(exclude_indices), stats], sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    return {
        "character": character["name"], "groups": grouped, "fingerprint": fingerprint,
        "current_count": len(cards), "removed_card_ids": removed,
        "new_count": sum(not group["visual_card_id"] for group in grouped),
        "error": f"검색된 프로필 {len(grouped)}개가 최대 {MAX_VISUAL_CARDS}개를 초과합니다. 검색 색인을 좁혀 주세요." if len(grouped) > MAX_VISUAL_CARDS else "",
    }


def preview(data: dict, bot_name: str, directory: Path, indices, characters=None, exclude_indices=None) -> dict:
    indices = normalize_indices(indices)
    exclude_indices = normalize_exclude_indices(exclude_indices)
    bot = next((bot for bot in data["bots"] if bot["name"] == bot_name), None)
    if bot is None:
        raise ValueError("봇을 찾을 수 없습니다.")
    names = characters if characters is not None else [char["name"] for char in bot.get("characters", [])]
    if not isinstance(names, list) or not names or any(not isinstance(name, str) for name in names):
        raise ValueError("캐릭터를 선택하세요.")
    known = {char["name"]: char for char in bot.get("characters", [])}
    if any(name not in known for name in names):
        raise ValueError("캐릭터 목록이 변경되었습니다. 다시 검색하세요.")
    resolved_root = directory.resolve()
    bot_root = resolved_root / bot_name
    index_patterns = _compile_terms(sorted(indices, key=len, reverse=True))
    exclude_patterns = _compile_terms(exclude_indices)
    rows = []
    for name in dict.fromkeys(names):
        path = (bot_root / name).resolve()
        if not path.is_relative_to(resolved_root):
            raise ValueError("캐릭터 이미지 경로가 올바르지 않습니다.")
        rows.append(character_candidates(
            bot_name, known[name], path, indices, exclude_indices,
            _index_patterns=index_patterns, _exclude_patterns=exclude_patterns,
        ))
    return {"indices": indices, "exclude_indices": exclude_indices, "rows": rows, "prompt": PROMPT_PATH.read_text(encoding="utf-8"), "max_cards": MAX_VISUAL_CARDS}


def checked_row(data, directory, body):
    result = preview(data, str(body.get("bot_name") or ""), directory, body.get("indices"), [body.get("character")], body.get("exclude_indices"))
    row = result["rows"][0]
    if row["error"]:
        raise ValueError(row["error"])
    if not row["groups"]:
        raise ValueError("대표로 설정할 이미지가 없습니다.")
    if row["fingerprint"] != body.get("fingerprint"):
        raise ValueError("검색 후 카드 또는 이미지가 변경되었습니다. 후보를 다시 검색하세요.")
    return row


def checked_batch_items(data, directory, body) -> tuple[list[dict], list[dict]]:
    """Validate a multi-character auto_batch_apply payload in one preview pass."""
    entries = body.get("characters")
    if not isinstance(entries, list) or not entries:
        raise ValueError("적용할 캐릭터 목록이 필요합니다.")
    requested_names = []
    valid_entries = []
    errors = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("character"), str) or not entry["character"].strip():
            errors.append({"character": "", "error": "캐릭터 정보가 올바르지 않습니다."})
            continue
        name = entry["character"].strip()
        requested_names.append(name)
        valid_entries.append((name, entry))
    if not requested_names:
        return [], errors
    bot_name = str(body.get("bot_name") or "")
    bot = next((b for b in data.get("bots", []) if b.get("name") == bot_name), None)
    if bot is None:
        raise ValueError("봇을 찾을 수 없습니다.")
    known_names = {str(char.get("name") or "") for char in bot.get("characters", [])}
    existing_names = [name for name in dict.fromkeys(requested_names) if name in known_names]
    rows_by_name = {}
    if existing_names:
        result = preview(data, bot_name, directory, body.get("indices"), existing_names, body.get("exclude_indices"))
        rows_by_name = {row["character"]: row for row in result["rows"]}
    items = []
    for name, entry in valid_entries:
        row = rows_by_name.get(name)
        if row is None:
            errors.append({"character": name, "error": "캐릭터 목록이 변경되었습니다. 다시 검색하세요."})
            continue
        if row["error"]:
            errors.append({"character": name, "error": row["error"]})
            continue
        if not row["groups"]:
            errors.append({"character": name, "error": "대표로 설정할 이미지가 없습니다."})
            continue
        if row["fingerprint"] != entry.get("fingerprint"):
            errors.append({"character": name, "error": "검색 후 카드 또는 이미지가 변경되었습니다. 후보를 다시 검색하세요."})
            continue
        try:
            items.extend(apply_items(row, entry.get("selections")))
        except ValueError as exc:
            errors.append({"character": name, "error": str(exc)})
    return items, errors


def _build_comparison_sheet(candidates: list[dict], directory: Path) -> bytes:
    # The local Gemma workflow accepts one image. A labelled comparison sheet
    # keeps every candidate visible in the same inference, including on fallback.
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    columns = min(4, len(candidates))
    width, height, header = 512, 768, 40
    sheet = Image.new("RGB", (columns * width, ((len(candidates) + columns - 1) // columns) * (height + header)), "#e8e8e8")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=24)
    resolved_dir = directory.resolve()
    for index, candidate in enumerate(candidates, start=1):
        path = directory / candidate["filename"]
        if path.resolve().parent != resolved_dir:
            raise ValueError("후보 이미지 경로가 올바르지 않습니다.")
        left, top = ((index - 1) % columns) * width, ((index - 1) // columns) * (height + header)
        with Image.open(path) as original:
            normalized = ImageOps.exif_transpose(original).convert("RGBA")
            tile = Image.new("RGBA", normalized.size, "white")
            tile.alpha_composite(normalized)
            tile = ImageOps.contain(tile.convert("RGB"), (width - 8, height - 8))
            sheet.paste(tile, (left + (width - tile.width) // 2, top + header + (height - tile.height) // 2))
        draw.text((left + 12, top + 6), f"Candidate {index}", font=font, fill="black")
    encoded = BytesIO()
    sheet.save(encoded, format="PNG")
    return encoded.getvalue()


async def select_candidate(group: dict, directory: Path, *, prompt: str = "", metadata: dict | None = None, metadata_sink: dict | None = None) -> dict:
    candidates = group["candidates"]
    if not candidates:
        raise ValueError("대표 이미지 후보가 없습니다.")
    if group.get("fallback_first"):
        return {"filename": candidates[0]["filename"], "reason": "검색 색인에 맞는 후보가 없어 첫 번째 이미지를 선택했습니다.", "automatic_first": True}
    if len(candidates) > 16:
        raise ValueError("한 프로필의 후보는 최대 16장입니다. 검색 색인을 좁혀 주세요.")
    if len(candidates) == 1:
        return {"filename": candidates[0]["filename"], "reason": "후보가 한 장이므로 해당 이미지를 선택했습니다.", "automatic_single": True}
    from modes.lighbd_service import call_logged_llm_vision_task
    from modes.llm_service import create_llm_execution_context
    from modes.llm_prompt_edit import parse_llm_json

    sheet_bytes = await asyncio.to_thread(_build_comparison_sheet, candidates, directory)
    accepted = {}

    def validate(raw):
        try:
            parsed = parse_llm_json(raw)
            selected = parsed.get("candidate") if isinstance(parsed, dict) else None
            if type(selected) is not int or not 1 <= selected <= len(candidates):
                return False, f"Return candidate as an integer from 1 to {len(candidates)}."
            reason = parsed.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                return False, "Return a short visual reason."
            accepted.update(filename=candidates[selected - 1]["filename"], reason=reason.strip())
            return True, ""
        except (ValueError, TypeError, AttributeError) as exc:
            return False, f"Invalid selection JSON: {exc}"

    messages = [{"role": "system", "content": prompt.strip() or PROMPT_PATH.read_text(encoding="utf-8")},
                {"role": "user", "content": f"The comparison sheet contains {len(candidates)} separate candidate images of the same character appearance and outfit. Compare the numbered panels, then select exactly one representative. Candidate numbers refer to the labels above the panels. Return only the requested JSON."}]
    character = str((metadata or {}).get("character") or "").strip()
    call_name = f"자동 대표 설정 · {character}" if character else "자동 대표 설정"
    context = create_llm_execution_context(TASK_KEY, call_name=call_name, json_mode=True,
                                          metadata={**(metadata or {}), "profile_key": group["key"], "candidate_count": len(candidates), "vision_image_count": 1})
    execution_result = await call_logged_llm_vision_task(
        context, messages, image_bytes=sheet_bytes, result_validator=validate, metadata_sink=metadata_sink,
    )
    raw = execution_result.to_legacy()
    valid, error = validate(raw)
    if not valid:
        raise ValueError(f"대표 이미지 선택 실패: {raw or error}")
    return accepted


def apply_items(row: dict, selections) -> list[dict]:
    if not isinstance(selections, list) or len(selections) != len(row["groups"]):
        raise ValueError("모든 프로필의 대표 이미지 선택이 완료되어야 적용할 수 있습니다.")
    by_key = {item.get("key"): item.get("filename") for item in selections if isinstance(item, dict)}
    if len(by_key) != len(row["groups"]):
        raise ValueError("프로필별 대표 이미지 선택을 확인하세요.")
    items = [{"char_name": row["character"], "visual_card_id": card_id, "remove_profile": True} for card_id in row["removed_card_ids"]]
    for group in row["groups"]:
        filename = by_key.get(group["key"])
        if filename not in {candidate["filename"] for candidate in group["candidates"]}:
            raise ValueError("검색된 후보에 없는 대표 이미지는 적용할 수 없습니다.")
        items.append({"char_name": row["character"], "visual_card_id": group["visual_card_id"], "filename": filename,
                      "create_profile": not bool(group["visual_card_id"]), "profile_label": group["label"][:80]})
    return items
