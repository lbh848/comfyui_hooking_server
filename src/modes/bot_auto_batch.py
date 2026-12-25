"""Profile-first filename candidate grouping and routed vision representative selection."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

from modes.bot_profile_split import (
    best_hint_owner,
    is_constrained_wildcard_hint,
    match_hint_rank,
    normalize_image_hint_key,
    summarize_character_image_groups,
)
from modes.decision_representative import (
    DECISION_CHUNK_SIZE,
    SELECTION_MODE_DECISION,
    SELECTION_MODE_LEGACY,
    balanced_chunks,
    ensure_decision_configured,
    format_decision_reason,
    normalize_selection_mode,
    select_chunk_with_decision_model,
)
from modes.visual_profiles import MAX_VISUAL_CARDS, effective_character_cards

TASK_KEY = "bot_auto_batch"
PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "bot_auto_batch.txt"
DECISION_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "bot_auto_batch_decision.txt"
IMAGE_EXTENSIONS = {".png", ".webp", ".jpg", ".jpeg", ".gif", ".bmp", ".avif"}
MAX_AUTO_BATCH_CANDIDATES = 64
LEGACY_SHEET_CHUNK_SIZE = 16
_GENERIC_PROFILE_TOKENS = {
    "card", "default", "normal", "base", "main", "카드", "기본",
    "1", "2", "3", "4", "5", "6", "7", "8", "9",
}
_TOKEN_SPLIT_RE = re.compile(r"[_\s-]+")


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
    if is_excluded(filename, exclude_indices):
        return None
    stem = image_stem(filename)
    if not indices:
        return re.sub(r"[_\s-]+", "_", stem.strip(" _-.")).casefold(), ""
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


def _hint_match_rank(group_key: str, hint: str) -> int:
    return match_hint_rank(group_key, hint)


def _best_hint_owner(text: str, hint_entries: list[tuple[str, str]]) -> str:
    return best_hint_owner(text, hint_entries)


def _tokenize_text(value: str) -> set[str]:
    return {
        token.casefold()
        for token in _TOKEN_SPLIT_RE.split(re.sub(r"[^\w가-힣\s-]+", " ", str(value or "")))
        if token.strip()
    }


def _assign_folder_groups_deterministic(
    character_name: str,
    cards: list[dict],
    folder_groups: list[dict],
    rep_group_by_file: dict[str, str],
) -> None:
    if not folder_groups:
        return
    if len(cards) == 1:
        primary_id = str(cards[0]["id"])
        for fg in folder_groups:
            fg["assigned_card_id"] = primary_id
            fg["match_source"] = "single"
        return

    hint_entries: list[tuple[str, str]] = []
    rep_key_by_card: dict[str, str] = {}
    for card in cards:
        card_id = str(card["id"])
        for raw_hint in card.get("image_match_hints") or []:
            hint = normalize_image_hint_key(raw_hint)
            if hint:
                hint_entries.append((hint, card_id))
        rep = next(iter(card.get("rep_images") or []), "")
        if rep:
            rep_key_by_card[card_id] = rep_group_by_file.get(rep) or normalize_image_hint_key(image_stem(rep))

    char_tokens = _tokenize_text(character_name)
    token_owners: dict[str, set[str]] = {}
    for card in cards:
        card_id = str(card["id"])
        card_tokens = set()
        for text in [card.get("label") or "", *(card.get("aliases") or [])]:
            card_tokens.update(_tokenize_text(str(text)))
        for token in card_tokens:
            if len(token) < 2 or token in _GENERIC_PROFILE_TOKENS or token in char_tokens:
                continue
            token_owners.setdefault(token, set()).add(card_id)
    unique_tokens_by_card: dict[str, set[str]] = {str(card["id"]): set() for card in cards}
    for token, owners in token_owners.items():
        if len(owners) == 1:
            owner_id = next(iter(owners))
            unique_tokens_by_card[owner_id].add(token)

    primary_id = str(cards[0]["id"])
    for fg in folder_groups:
        key = str(fg.get("key") or "")
        assigned_id = ""
        source = "default"
        if hint_entries:
            assigned_id = _best_hint_owner(key, hint_entries)
            key_best_rank = max((match_hint_rank(key, hint) for hint, _cid in hint_entries), default=0)
            source_prefixes = fg.get("source_prefixes") or set()
            if source_prefixes:
                prefix_owners = {_best_hint_owner(prefix, hint_entries) for prefix in source_prefixes}
                only_owner = next(iter(prefix_owners)) if len(prefix_owners) == 1 else ""
                if not assigned_id and only_owner:
                    assigned_id = only_owner
                elif only_owner and len(source_prefixes) == 1 and key_best_rank <= 2:
                    sole_prefix = next(iter(source_prefixes))
                    prefix_best_rank = max((match_hint_rank(sole_prefix, hint) for hint, _cid in hint_entries), default=0)
                    if prefix_best_rank == 5:
                        assigned_id = only_owner
            if assigned_id:
                source = "hint"
        if not assigned_id:
            rep_matches = [card_id for card_id, rep_key in rep_key_by_card.items() if rep_key and rep_key == key]
            if len(rep_matches) == 1:
                assigned_id = rep_matches[0]
                source = "rep"
        if not assigned_id:
            key_tokens = {token for token in key.split("_") if token}
            matched_cards = {
                card_id
                for card_id, unique_tokens in unique_tokens_by_card.items()
                if unique_tokens and (key_tokens & unique_tokens)
            }
            if len(matched_cards) == 1:
                assigned_id = next(iter(matched_cards))
                source = "rule"
        fg["assigned_card_id"] = assigned_id or primary_id
        fg["match_source"] = source if assigned_id else "default"


def _build_profile_groups_from_assignments(
    cards: list[dict],
    folder_groups: list[dict],
    all_candidates: list[dict],
) -> list[dict]:
    if not all_candidates:
        return []
    groups = []
    single_card = len(cards) == 1
    for card in cards:
        card_id = str(card["id"])
        assigned_fg = [fg for fg in folder_groups if fg.get("assigned_card_id") == card_id]
        indexed_by_name: dict[str, dict] = {}
        matched_by_name: dict[str, dict] = {}
        sources = set()
        for fg in assigned_fg:
            if fg.get("match_source"):
                sources.add(str(fg["match_source"]))
            for candidate in fg.get("indexed_candidates") or []:
                indexed_by_name.setdefault(candidate["filename"], candidate)
            for candidate in fg.get("all_candidates") or []:
                matched_by_name.setdefault(candidate["filename"], candidate)

        indexed_list = sorted(indexed_by_name.values(), key=lambda item: item["filename"].casefold())
        matched_list = sorted(matched_by_name.values(), key=lambda item: item["filename"].casefold())
        if indexed_list:
            candidates = indexed_list
            fallback_first = False
        elif matched_list:
            candidates = matched_list
            fallback_first = True
        elif single_card and all_candidates:
            candidates = list(all_candidates)
            fallback_first = True
        else:
            candidates = []
            fallback_first = False

        if not assigned_fg:
            match_source = "unmatched"
        elif len(sources) == 1:
            match_source = next(iter(sources))
        else:
            for preferred in ("hint", "rep", "rule", "single", "default"):
                if preferred in sources:
                    match_source = preferred
                    break
            else:
                match_source = "default"

        groups.append({
            "key": card_id,
            "visual_card_id": card_id,
            "label": str(card.get("label") or card_id),
            "selection_guide": str(card.get("selection_guide") or "").strip(),
            "aliases": list(card.get("aliases") or []),
            "current_rep": next(iter(card.get("rep_images") or []), ""),
            "matched_folder_keys": [str(fg["key"]) for fg in assigned_fg],
            "image_match_hints": list(card.get("image_match_hints") or []),
            "candidates": candidates,
            "all_matched_candidates": matched_list,
            "fallback_first": fallback_first,
            "unmatched_profile": not bool(assigned_fg),
            "match_source": match_source,
            "too_many_candidates": len(candidates) > MAX_AUTO_BATCH_CANDIDATES,
        })
    return groups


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
    all_candidates: list[dict] = []
    all_stats: list[tuple[str, int, int]] = []
    prefix_map: dict[str, str] = {}

    if directory.is_dir():
        summary = summarize_character_image_groups(
            directory, exclude_patterns=exclude_patterns, max_groups=0, max_samples=0,
        )
        for fg in summary.get("groups") or []:
            key = str(fg.get("key") or "")
            for fname in fg.get("filenames") or []:
                prefix_map[fname] = key

        with os.scandir(directory) as scan:
            entries = sorted(scan, key=lambda entry: entry.name.casefold())
        for entry in entries:
            name = entry.name
            if name.startswith("_") or os.path.splitext(name)[1].lower() not in IMAGE_EXTENSIONS:
                continue
            stem = image_stem(name)
            if _is_excluded_stem(stem, exclude_patterns):
                continue
            if entry.is_symlink():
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
                "filename": name,
                "emotion": "",
                "url": f"{url_prefix}{quote(name, safe='')}?v={stat.st_mtime_ns}",
            }
            all_candidates.append(candidate)
            all_stats.append(file_stat)

    cards, _ = effective_character_cards(character, None)
    constrained_hints: list[tuple[str, str]] = []
    seen_constrained: set[str] = set()
    for card in cards:
        for raw_hint in card.get("image_match_hints") or []:
            if not is_constrained_wildcard_hint(raw_hint):
                continue
            norm_hint = normalize_image_hint_key(raw_hint)
            if norm_hint and norm_hint not in seen_constrained:
                seen_constrained.add(norm_hint)
                constrained_hints.append((norm_hint, norm_hint))

    folder_groups_map: dict[str, dict] = {}
    rep_group_by_file: dict[str, str] = {}
    for candidate in all_candidates:
        name = candidate["filename"]
        stem = image_stem(name)
        identity = _candidate_identity_from_stem(stem, index_patterns) if index_patterns else None
        if identity is not None:
            group_key, emotion = identity
            group_key = group_key or prefix_map.get(name) or normalize_image_hint_key(stem)
        else:
            group_key = prefix_map.get(name) or normalize_image_hint_key(stem)
            emotion = ""
        if constrained_hints:
            matched_hint = best_hint_owner(stem, constrained_hints)
            if matched_hint and match_hint_rank(group_key, matched_hint) < 4:
                group_key = matched_hint
        rep_group_by_file[name] = group_key
        fg = folder_groups_map.setdefault(group_key, {
            "key": group_key,
            "label": group_key.replace("_", " "),
            "count": 0,
            "indexed_count": 0,
            "samples": [],
            "indexed_candidates": [],
            "all_candidates": [],
            "source_prefixes": set(),
            "assigned_card_id": "",
            "match_source": "default",
        })
        source_prefix = prefix_map.get(name) or normalize_image_hint_key(stem)
        if source_prefix:
            fg["source_prefixes"].add(source_prefix)
        fg["count"] += 1
        if len(fg["samples"]) < 4:
            fg["samples"].append(candidate)
        fg["all_candidates"].append(candidate)
        if identity is not None:
            fg["indexed_count"] += 1
            fg["indexed_candidates"].append({**candidate, "emotion": emotion})

    folder_groups = sorted(folder_groups_map.values(), key=lambda item: (-item["count"], item["key"]))
    _assign_folder_groups_deterministic(
        str(character.get("name") or ""), cards, folder_groups, rep_group_by_file,
    )
    groups = _build_profile_groups_from_assignments(cards, folder_groups, all_candidates)
    fingerprint_character = (
        {key: value for key, value in character.items() if key != "imported_lore"}
        if "imported_lore" in character
        else character
    )
    fingerprint = hashlib.sha256(
        json.dumps([fingerprint_character, indices, list(exclude_indices), all_stats], sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    return {
        "character": character["name"],
        "groups": groups,
        "folder_groups": [
            {
                "key": fg["key"],
                "label": fg["label"],
                "count": fg["count"],
                "indexed_count": fg["indexed_count"],
                "samples": fg["samples"],
                "assigned_card_id": fg["assigned_card_id"],
                "match_source": fg["match_source"],
                "indexed_candidates": fg["indexed_candidates"],
                "all_candidates": fg["all_candidates"],
            }
            for fg in folder_groups
        ],
        "all_candidates": all_candidates,
        "fingerprint": fingerprint,
        "current_count": len(cards),
        "new_count": 0,
        "removed_card_ids": [],
        "error": "",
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
    return {
        "indices": indices,
        "exclude_indices": exclude_indices,
        "rows": rows,
        "prompt": PROMPT_PATH.read_text(encoding="utf-8"),
        "decision_prompt": DECISION_PROMPT_PATH.read_text(encoding="utf-8"),
        "max_cards": MAX_VISUAL_CARDS,
        "max_candidates": MAX_AUTO_BATCH_CANDIDATES,
    }


def checked_row(data, directory, body):
    result = preview(data, str(body.get("bot_name") or ""), directory, body.get("indices"), [body.get("character")], body.get("exclude_indices"))
    row = result["rows"][0]
    if row["error"]:
        raise ValueError(row["error"])
    if not row["all_candidates"]:
        raise ValueError("대표로 설정할 이미지가 없습니다.")
    if row["fingerprint"] != body.get("fingerprint"):
        raise ValueError("검색 후 카드 또는 이미지가 변경되었습니다. 후보를 다시 검색하세요.")
    return row


def validate_select_request(data, directory, body) -> tuple[dict, dict, list[dict]]:
    """Validate a profile-first select call against disk and current card fingerprint."""
    row = checked_row(data, directory, body)
    visual_card_id = str(body.get("visual_card_id") or body.get("key") or "").strip()
    group = next((item for item in row["groups"] if item["visual_card_id"] == visual_card_id), None)
    if group is None:
        raise ValueError("선택할 프로필을 찾을 수 없습니다.")

    raw_candidates = body.get("candidates")
    if raw_candidates is None:
        verified = list(group["candidates"])
    else:
        if not isinstance(raw_candidates, list) or not raw_candidates:
            raise ValueError("후보 이미지 목록이 비어 있습니다.")
        by_name = {item["filename"]: item for item in row["all_candidates"]}
        verified = []
        seen = set()
        for fname in raw_candidates:
            name = str(fname or "").strip()
            if name in seen:
                continue
            if name not in by_name:
                raise ValueError(f"캐릭터 폴더에 없는 후보 이미지입니다: {name}")
            seen.add(name)
            verified.append(by_name[name])
    if len(verified) > MAX_AUTO_BATCH_CANDIDATES:
        raise ValueError(f"한 프로필의 후보는 최대 {MAX_AUTO_BATCH_CANDIDATES}장입니다. 검색 색인을 좁혀 주세요.")
    return row, group, verified


def checked_batch_items(data, directory, body) -> tuple[list[dict], list[dict], list[dict]]:
    """Validate a multi-character profile-first auto_batch_apply payload."""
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
        return [], [], errors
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
    hint_updates = []
    for name, entry in valid_entries:
        row = rows_by_name.get(name)
        if row is None:
            errors.append({"character": name, "error": "캐릭터 목록이 변경되었습니다. 다시 검색하세요."})
            continue
        if row["error"]:
            errors.append({"character": name, "error": row["error"]})
            continue
        if not row["all_candidates"]:
            errors.append({"character": name, "error": "대표로 설정할 이미지가 없습니다."})
            continue
        if row["fingerprint"] != entry.get("fingerprint"):
            errors.append({"character": name, "error": "검색 후 카드 또는 이미지가 변경되었습니다. 후보를 다시 검색하세요."})
            continue
        valid_card_ids = {group["visual_card_id"] for group in row["groups"]}
        valid_filenames = {item["filename"] for item in row["all_candidates"]}
        selections = entry.get("selections")
        if not isinstance(selections, list) or not selections:
            errors.append({"character": name, "error": "적용할 프로필 선택 결과가 없습니다."})
            continue
        char_items = []
        char_hints = []
        invalid_reason = ""
        for sel in selections:
            if not isinstance(sel, dict):
                invalid_reason = "프로필별 선택 형식이 올바르지 않습니다."
                break
            card_id = str(sel.get("visual_card_id") or sel.get("key") or "").strip()
            filename = str(sel.get("filename") or "").strip()
            if card_id not in valid_card_ids:
                invalid_reason = f"존재하지 않는 프로필입니다: {card_id}"
                break
            if filename not in valid_filenames:
                invalid_reason = f"캐릭터 폴더의 후보에 없는 이미지입니다: {filename}"
                break
            char_items.append({
                "char_name": name,
                "visual_card_id": card_id,
                "filename": filename,
                "manual_override": sel.get("manual_override") is True,
            })
            if isinstance(sel.get("image_match_hints"), list):
                cleaned_hints = list(dict.fromkeys(
                    normalize_image_hint_key(value)[:120]
                    for value in sel["image_match_hints"]
                    if isinstance(value, str) and normalize_image_hint_key(value)
                ))[:32]
                char_hints.append({
                    "char_name": name,
                    "visual_card_id": card_id,
                    "image_match_hints": cleaned_hints,
                })
        if invalid_reason:
            errors.append({"character": name, "error": invalid_reason})
            continue
        items.extend(char_items)
        hint_updates.extend(char_hints)
    return items, hint_updates, errors


def _build_comparison_sheet(candidates: list[dict], directory: Path, *, max_columns: int = 4) -> bytes:
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    columns = min(max_columns, len(candidates))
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


def _profile_context_lines(metadata: dict | None) -> list[str]:
    info = metadata or {}
    lines = []
    profile_label = str(info.get("profile_label") or "").strip()
    selection_guide = str(info.get("selection_guide") or "").strip()[:300]
    if profile_label:
        lines.append(f"Profile label: {profile_label}")
    if selection_guide:
        lines.append(f"Profile selection context: {selection_guide}")
    return lines


def _build_decision_state(
    count: int,
    *,
    character: str = "",
    round_index: int = 1,
    metadata: dict | None = None,
) -> str:
    keys = ", ".join(f"candidate_{index}" for index in range(1, count + 1))
    lines = [
        f"The attached comparison sheet contains {count} separate numbered candidate panels (Candidate 1 to Candidate {count}) of the same character appearance and outfit.",
    ]
    if character:
        lines.append(f"Character (reference context only): {character!r}.")
    lines.extend(_profile_context_lines(metadata))
    if round_index > 1:
        lines.append(f"Comparison round: {round_index}.")
    lines.append(
        f"Candidate keys correspond directly to the panel labels above each image: {keys}. "
        "Compare all panels directly and select exactly one best representative reference image."
    )
    return "\n".join(lines)


async def select_candidate(
    group: dict,
    directory: Path,
    *,
    prompt: str = "",
    selection_mode: str = SELECTION_MODE_LEGACY,
    metadata: dict | None = None,
    metadata_sink: dict | None = None,
) -> dict:
    mode_name = normalize_selection_mode(selection_mode)
    candidates = group["candidates"]
    if not candidates:
        raise ValueError("대표 이미지 후보가 없습니다.")
    if group.get("fallback_first"):
        return {"filename": candidates[0]["filename"], "reason": "검색 색인에 맞는 후보가 없어 첫 번째 이미지를 선택했습니다.", "automatic_first": True}
    if len(candidates) > MAX_AUTO_BATCH_CANDIDATES:
        raise ValueError(f"한 프로필의 후보는 최대 {MAX_AUTO_BATCH_CANDIDATES}장입니다. 검색 색인을 좁혀 주세요.")
    if len(candidates) == 1:
        return {"filename": candidates[0]["filename"], "reason": "후보가 한 장이므로 해당 이미지를 선택했습니다.", "automatic_single": True}

    character = str((metadata or {}).get("character") or "").strip()
    call_name = f"자동 대표 설정 · {character}" if character else "자동 대표 설정"

    if mode_name == SELECTION_MODE_DECISION:
        ensure_decision_configured()
        instructions = prompt.strip() or DECISION_PROMPT_PATH.read_text(encoding="utf-8").strip()
        remaining = list(candidates)
        rounds = 0
        last_prob = 0.0
        last_conf = 0.0
        while len(remaining) > 1:
            rounds += 1
            chunks = balanced_chunks(remaining, DECISION_CHUNK_SIZE)
            next_round: list[dict] = []
            for chunk in chunks:
                sheet_bytes = await asyncio.to_thread(_build_comparison_sheet, chunk, directory, max_columns=2)
                state = _build_decision_state(len(chunk), character=character, round_index=rounds, metadata=metadata)
                selected_idx, prob, conf = await select_chunk_with_decision_model(
                    count=len(chunk),
                    sheet_bytes=sheet_bytes,
                    state=state,
                    instructions=instructions,
                    task_key=TASK_KEY,
                    call_name=call_name,
                    metadata={
                        **(metadata or {}),
                        "profile_key": group["key"],
                        "candidate_count": len(chunk),
                        "round": rounds,
                        "vision_image_count": 1,
                        "selection_mode": SELECTION_MODE_DECISION,
                    },
                    metadata_sink=metadata_sink,
                )
                next_round.append(chunk[selected_idx - 1])
                last_prob, last_conf = prob, conf
            remaining = next_round
        return {
            "filename": remaining[0]["filename"],
            "reason": format_decision_reason(last_prob, last_conf, rounds=rounds),
            "selection_mode": SELECTION_MODE_DECISION,
        }

    from modes.lighbd_service import call_logged_llm_vision_task
    from modes.llm_service import create_llm_execution_context
    from modes.llm_prompt_edit import parse_llm_json

    system_text = prompt.strip() or PROMPT_PATH.read_text(encoding="utf-8")
    context_lines = _profile_context_lines(metadata)
    context_suffix = ("\n" + "\n".join(context_lines)) if context_lines else ""
    remaining = list(candidates)
    rounds = 0
    last_reason = ""
    while len(remaining) > 1:
        rounds += 1
        chunks = balanced_chunks(remaining, LEGACY_SHEET_CHUNK_SIZE) if len(remaining) > LEGACY_SHEET_CHUNK_SIZE else [remaining]
        next_round = []
        for chunk in chunks:
            sheet_bytes = await asyncio.to_thread(_build_comparison_sheet, chunk, directory)
            accepted: dict = {}

            def validate(raw):
                try:
                    parsed = parse_llm_json(raw)
                    selected = parsed.get("candidate") if isinstance(parsed, dict) else None
                    if type(selected) is not int or not 1 <= selected <= len(chunk):
                        return False, f"Return candidate as an integer from 1 to {len(chunk)}."
                    reason = parsed.get("reason")
                    if not isinstance(reason, str) or not reason.strip():
                        return False, "Return a short visual reason."
                    accepted.update(filename=chunk[selected - 1]["filename"], reason=reason.strip())
                    return True, ""
                except (ValueError, TypeError, AttributeError) as exc:
                    return False, f"Invalid selection JSON: {exc}"

            messages = [
                {"role": "system", "content": system_text},
                {
                    "role": "user",
                    "content": (
                        f"The comparison sheet contains {len(chunk)} separate candidate images of the same character appearance and outfit."
                        f"{context_suffix}\n"
                        "Compare the numbered panels, then select exactly one representative. "
                        "Candidate numbers refer to the labels above the panels. Return only the requested JSON."
                    ),
                },
            ]
            context = create_llm_execution_context(
                TASK_KEY,
                call_name=call_name,
                json_mode=True,
                metadata={
                    **(metadata or {}),
                    "profile_key": group["key"],
                    "candidate_count": len(chunk),
                    "round": rounds,
                    "vision_image_count": 1,
                },
            )
            execution_result = await call_logged_llm_vision_task(
                context, messages, image_bytes=sheet_bytes, result_validator=validate, metadata_sink=metadata_sink,
            )
            raw = execution_result.to_legacy()
            valid, error = validate(raw)
            if not valid:
                raise ValueError(f"대표 이미지 선택 실패: {raw or error}")
            next_round.append(next(item for item in chunk if item["filename"] == accepted["filename"]))
            last_reason = accepted["reason"]
        remaining = next_round
    return {
        "filename": remaining[0]["filename"],
        "reason": last_reason if rounds == 1 else f"{rounds}라운드 비교 완료 · {last_reason}",
    }


def apply_items(row: dict, selections) -> list[dict]:
    """Validate single-character selections strictly against existing cards (no create/remove)."""
    if not isinstance(selections, list) or not selections:
        raise ValueError("적용할 프로필별 대표 이미지 선택이 필요합니다.")
    valid_card_ids = {group["visual_card_id"] for group in row["groups"]}
    valid_filenames = {candidate["filename"] for candidate in row["all_candidates"]}
    items = []
    for item in selections:
        if not isinstance(item, dict):
            raise ValueError("프로필별 대표 이미지 선택을 확인하세요.")
        card_id = str(item.get("visual_card_id") or item.get("key") or "").strip()
        filename = str(item.get("filename") or "").strip()
        if card_id not in valid_card_ids:
            raise ValueError("존재하지 않는 프로필에는 대표 이미지를 적용할 수 없습니다.")
        if filename not in valid_filenames:
            raise ValueError("검색된 후보에 없는 대표 이미지는 적용할 수 없습니다.")
        items.append({
            "char_name": row["character"],
            "visual_card_id": card_id,
            "filename": filename,
            "manual_override": item.get("manual_override") is True,
        })
    return items
