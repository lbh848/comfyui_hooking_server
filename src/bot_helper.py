"""Interactive LLM Helper for Illustration Bot Settings.

Strictly limited to user-editable bot configuration and local tracked chat states:
- Character cards & tags (appearance, default_outfit, face_tags, eye_tags,
  absolute_tags, character_negative, shared_character_negative, gender_tag,
  label, aliases, selection_guide, visual_context, adding profile cards)
- Recent chat-history tracked character states (active visual profile card,
  tracked outfit, tracked hair for next-turn continuation and reroll start)
- Character lorebook linking, unlinking, cleanup, editing, and creation
  (reading uploaded bot/module archives read-only)
- Matching-based rules (per-bot word rules and global POSITIVE rules),
  including full rule-matching diagnostics backed by word_rules and
  IllustPromptBuilder
- On-demand visual inspection of character representative/face images via skill
- Read-only diagnostics on recent bot generation backups and bot instructions

Never reads or modifies source code, arbitrary filesystem paths, or shell state.
"""
from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import threading
import time
import traceback
from typing import Any
from urllib.parse import quote, urlencode
import uuid

from aiohttp import web
from PIL import Image

from app_paths import SOURCE_DIR, data_root
from json_store import write_json_atomic
from llm_settings import LLM_DECISION_SLOTS, SLOT_IDS

BOT_HELPER_TASK_KEY = "bot_helper"
VALID_TAG_MODES = ("auto", "anima", "moss")


def _normalize_tag_mode(raw: Any) -> str:
    val = str(raw or "").strip().lower()
    return val if val in VALID_TAG_MODES else "auto"


MAX_AGENT_STEPS = 12
MAX_HISTORY_TURNS = 40
MAX_CONTEXT_TURNS = 14
MAX_CONTEXT_MESSAGES_HIGH = 24
MAX_CONTEXT_MESSAGES_LOW = 16
MAX_TEST_GENERATIONS_PER_RUN = 3
MAX_SAVED_PREVIEWS_PER_BOT = 40
_ENCODED_IMAGE_CACHE_MAX = 64
MAX_SNAPSHOTS = 20
MAX_UPLOAD_IMAGES = 6
MAX_FOCUS_BACKUPS = 6
MAX_UPLOAD_IMAGE_BYTES = 12 * 1024 * 1024
MAX_UPLOAD_TOTAL_BYTES = 36 * 1024 * 1024
UPLOAD_IMAGE_FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}

WORD_RULE_TYPE_LABELS = {
    "weight_clamp": "가중치 클램프",
    "replace": "치환",
    "remove": "제거",
    "weight": "가중치 조정",
    "insert": "삽입",
    "character_alias": "캐릭터 찾기",
    "char_eye_remove": "캐릭터 눈 제거",
    "char_eye_replace": "캐릭터 눈 치환",
    "char_face_remove": "캐릭터 얼굴 제거",
    "char_face_replace": "캐릭터 얼굴 치환",
}
VALID_WORD_RULE_TYPES = frozenset(WORD_RULE_TYPE_LABELS)

SKILL_LABELS = {
    "list_characters": "캐릭터 목록·상태 조회",
    "search_character_cards": "카드 일괄 탐색",
    "get_character_cards": "캐릭터 카드·태그 조회",
    "inspect_character_images": "대표·얼굴 이미지 열람",
    "list_lore_status": "로어북·아카이브 현황 조회",
    "search_lore": "로어북 검색",
    "get_lore_entries": "로어북 본문 읽기",
    "search_danbooru_tags": "Danbooru 태그 사전 검색",
    "get_matching_rules": "매칭 기반 규칙 조회",
    "diagnose_matching_rules": "매칭 규칙 시뮬레이션·진단",
    "list_recent_generations": "최근 삽화 백업 목록 조회",
    "inspect_backup": "삽화 백업 이미지·프롬프트 열람",
    "get_bot_instructions": "봇 지침 참고 조회",
    "get_tracked_states": "최근 추적 상태 조회",
    "get_moss_natural_tag_guide": "MOSS 자연어 태그 작성 스킬",
    "test_generate_character": "캐릭터 테스트 이미지 생성",
    "inspect_test_preview": "이전 테스트 이미지 열람",
}

CARD_POSITIVE_TAG_FIELDS = (
    "appearance",
    "default_outfit",
    "face_tags",
    "eye_tags",
    "absolute_tags",
)
CARD_NEGATIVE_TAG_FIELDS = (
    "character_negative",
    "shared_character_negative",
)
CARD_TAG_FIELDS = CARD_POSITIVE_TAG_FIELDS + CARD_NEGATIVE_TAG_FIELDS
CARD_PROFILE_TAG_FIELDS = CARD_POSITIVE_TAG_FIELDS + ("character_negative",)
CARD_META_FIELDS = (
    "label",
    "gender_tag",
    "aliases",
    "selection_guide",
    "visual_context",
)
ALL_CARD_SEARCH_FIELDS = CARD_TAG_FIELDS + CARD_META_FIELDS
CARD_FIELD_ALIASES = {
    "outfit": "default_outfit",
    "face": "face_tags",
    "eye": "eye_tags",
    "eyes": "eye_tags",
    "absolute": "absolute_tags",
    "negative": "character_negative",
    "card_negative": "character_negative",
    "shared_negative": "shared_character_negative",
    "guide": "selection_guide",
    "gender": "gender_tag",
    "name": "label",
    "alias": "aliases",
}

TRACKED_SIDE_LABELS = {
    "current": "다음 대화에 적용할 저장 상태",
    "before": "리롤·현재 장면 재생성에 적용할 시작 상태",
}

TRACKED_TARGET_LABELS = {
    "both": "다음 대화·리롤 시작 상태",
    "current": "다음 대화에 적용할 저장 상태",
    "before": "리롤·현재 장면 재생성에 적용할 시작 상태",
}

TRACKED_FIELD_LABELS = {
    "outfit": "복장",
    "hair": "머리",
}

TAG_FIELD_LABELS = {
    "appearance": "외모",
    "default_outfit": "기본 복장",
    "face_tags": "얼굴",
    "eye_tags": "눈",
    "absolute_tags": "절대",
    "character_negative": "부정 (카드 전용)",
    "shared_character_negative": "캐릭터 공통 부정 태그",
}

META_FIELD_LABELS = {
    "label": "카드 이름",
    "gender_tag": "성별 태그",
    "aliases": "작중 별칭",
    "selection_guide": "자연어 선택 기준",
    "visual_context": "대표 이미지 외형 참고",
}

_HELPER_LOCK = threading.RLock()
_ENCODED_IMAGE_CACHE_LOCK = threading.Lock()
_ENCODED_IMAGE_CACHE: OrderedDict[tuple[str, int, int, int, str], tuple[str, str]] = OrderedDict()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _helper_root() -> Path:
    return data_root(SOURCE_DIR) / "bot_helper"


def _bot_hash(bot_name: str) -> str:
    return hashlib.sha256(bot_name.encode("utf-8")).hexdigest()


def _session_path(bot_name: str) -> Path:
    return _helper_root() / f"{_bot_hash(bot_name)}.json"


def _uploads_dir(bot_name: str) -> Path:
    return _helper_root() / "uploads" / _bot_hash(bot_name)


def _previews_dir(bot_name: str) -> Path:
    return _helper_root() / "previews" / _bot_hash(bot_name)


# ─── Tag Normalization & Sync (Mirrors IllustTagEditing.tsx) ──────────────

def _has_matching_outer_parens(text: str) -> bool:
    if len(text) < 2 or not text.startswith("(") or not text.endswith(")"):
        return False
    depth = 0
    escaped = False
    for index, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and index < len(text) - 1:
                return False
            if depth < 0:
                return False
    return depth == 0


def _is_weighted_tag(tag: str) -> bool:
    core = tag.strip()
    if re.fullmatch(r"\(\s*.+?\s*:\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*\)", core) and _has_matching_outer_parens(core):
        return True
    if _has_matching_outer_parens(core):
        return True
    return core.startswith("[") and core.endswith("]") and not core.endswith("\\]")


def _tag_identity_key(tag: str) -> str:
    core = str(tag or "").strip()
    while core:
        weighted = re.fullmatch(r"\(\s*(.+?)\s*:\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*\)", core)
        if weighted and _has_matching_outer_parens(core):
            core = weighted.group(1).strip()
            continue
        if _has_matching_outer_parens(core):
            core = core[1:-1].strip()
            continue
        if core.startswith("[") and core.endswith("]") and not core.endswith("\\]"):
            core = core[1:-1].strip()
            continue
        break
    core = re.sub(r"\\([()])", r"\1", core)
    return re.sub(r"\s+", " ", core.replace("_", " ")).strip().lower()


def _prefer_tag_variant(existing: str, candidate: str) -> str:
    if _is_weighted_tag(candidate) and not _is_weighted_tag(existing):
        return candidate
    if _is_weighted_tag(existing) and not _is_weighted_tag(candidate):
        return existing
    if ("\\(" in candidate or "\\)" in candidate) and not ("\\(" in existing or "\\)" in existing):
        return candidate
    return existing


def _split_top_level_tags(text: str) -> list[str]:
    from modes.word_rules import _split_top_level_tags as split_tags
    return split_tags(str(text or ""))


def _tag_dict_info(tag: str) -> tuple[str, str]:
    try:
        from modes.tag_classifier import _classify_tag
        _group, subcat, desc = _classify_tag(tag)
        if not subcat and not desc:
            key = _tag_identity_key(tag)
            if key and key != str(tag or "").strip().lower():
                _group, subcat, desc = _classify_tag(key)
        return str(subcat or ""), str(desc or "")
    except Exception:
        return "", ""


def _enrich_tag_entry(entry: dict) -> dict:
    tag = str(entry.get("tag") or "").strip()
    sub = str(entry.get("sub") or "").strip()
    desc = str(entry.get("desc") or "").strip()
    if tag and (not desc or not sub):
        lookup_sub, lookup_desc = _tag_dict_info(tag)
        if not sub and lookup_sub:
            sub = lookup_sub
        if not desc and lookup_desc:
            desc = lookup_desc
    out = {"tag": tag}
    if sub:
        out["sub"] = sub
    if desc:
        out["desc"] = desc
    return out


def _normalize_tag_list(value: Any, known: list[dict] | None = None) -> list[dict]:
    known_by_key: dict[str, dict] = {}
    known_by_id: dict[str, dict] = {}
    for item in known or []:
        if not isinstance(item, dict):
            continue
        tag = str(item.get("tag") or "").strip()
        if not tag:
            continue
        known_by_key[tag.lower()] = item
        tid = _tag_identity_key(tag)
        if tid:
            known_by_id[tid] = item

    if value is None:
        raw_items = []
    elif isinstance(value, str):
        raw_items = _split_top_level_tags(value)
    elif isinstance(value, list):
        raw_items = value
    else:
        raw_items = []

    result: list[dict] = []
    index_by_id: dict[str, int] = {}
    for raw in raw_items:
        if isinstance(raw, dict):
            tag = str(raw.get("tag") or "").strip()
            base_item = dict(raw)
        else:
            tag = str(raw or "").strip()
            base_item = {"tag": tag}
        tid = _tag_identity_key(tag)
        if not tag or not tid:
            continue
        matched = known_by_key.get(tag.lower()) or known_by_id.get(tid) or {}
        merged = {
            "tag": tag,
            "sub": str(base_item.get("sub") or matched.get("sub") or "").strip(),
            "desc": str(base_item.get("desc") or matched.get("desc") or "").strip(),
        }
        if tid not in index_by_id:
            index_by_id[tid] = len(result)
            result.append({k: v for k, v in merged.items() if v or k == "tag"})
        else:
            idx = index_by_id[tid]
            prev = result[idx]
            preferred = _prefer_tag_variant(prev["tag"], merged["tag"])
            combined = {
                "tag": preferred,
                "sub": merged["sub"] or prev.get("sub", ""),
                "desc": merged["desc"] or prev.get("desc", ""),
            }
            result[idx] = {k: v for k, v in combined.items() if v or k == "tag"}
    return result


def _is_gender_tag(tag: str, gender: str) -> bool:
    if not str(gender or "").strip():
        return False
    target = _tag_identity_key(tag)
    if target == _tag_identity_key(gender):
        return True
    return any(_tag_identity_key(part) == target for part in _split_top_level_tags(gender))


def _without_gender(entries: list[dict], gender: str) -> list[dict]:
    return [item for item in entries if not _is_gender_tag(item["tag"], gender)]


def _sync_character_appearance(next_fields: dict[str, str], prev_fields: dict[str, str]) -> dict[str, str]:
    """Mirror IllustTagEditing.tsx syncCharacterAppearance."""
    face_fields = ("face_tags", "eye_tags", "absolute_tags")
    if all(next_fields.get(name, "") == prev_fields.get(name, "") for name in face_fields):
        return next_fields
    before_entries = _normalize_tag_list(", ".join(prev_fields.get(name, "") for name in face_fields))
    after_entries = _normalize_tag_list(", ".join(next_fields.get(name, "") for name in face_fields))
    before_by_id = {_tag_identity_key(item["tag"]): item["tag"] for item in before_entries}
    after_by_id = {_tag_identity_key(item["tag"]): item for item in after_entries}

    updated: list[dict] = []
    present_ids: set[str] = set()
    for item in _normalize_tag_list(next_fields.get("appearance", "")):
        tid = _tag_identity_key(item["tag"])
        if not tid:
            continue
        next_face = after_by_id.get(tid)
        prev_face_tag = before_by_id.get(tid)
        if not next_face:
            if prev_face_tag is not None:
                continue
            if tid not in present_ids:
                present_ids.add(tid)
                updated.append(item)
            continue
        changed_in_face = prev_face_tag is None or prev_face_tag.lower() != next_face["tag"].lower()
        chosen = next_face if changed_in_face else item
        if tid not in present_ids:
            present_ids.add(tid)
            updated.append(chosen)

    for item in after_entries:
        tid = _tag_identity_key(item["tag"])
        if not tid or tid in present_ids:
            continue
        if before_by_id.get(tid) is None or before_by_id.get(tid, "").lower() != item["tag"].lower():
            present_ids.add(tid)
            updated.append(item)

    return {**next_fields, "appearance": ", ".join(item["tag"] for item in updated)}


def _apply_tag_delta(
    current_entries: list[dict],
    spec: Any,
    *,
    known: list[dict] | None = None,
    exclude_add_keys: set[str] | None = None,
    exclude_remove_keys: set[str] | None = None,
) -> list[dict]:
    """Apply either {set: [...]} or {add: [...], remove: [...]} or a list/string to a tag list."""
    exclude_add = exclude_add_keys or set()
    exclude_remove = exclude_remove_keys or set()
    if isinstance(spec, dict) and "set" in spec:
        desired = _normalize_tag_list(spec["set"], known)
        current_ids = {_tag_identity_key(item["tag"]) for item in current_entries}
        desired_ids = {_tag_identity_key(item["tag"]) for item in desired}
        out: list[dict] = []
        # Keep items that were going to be removed if excluded from removal.
        for item in current_entries:
            tid = _tag_identity_key(item["tag"])
            if tid in desired_ids or tid in exclude_remove:
                out.append(item)
        out_ids = {_tag_identity_key(item["tag"]) for item in out}
        for item in desired:
            tid = _tag_identity_key(item["tag"])
            if tid not in out_ids:
                if tid not in current_ids and tid in exclude_add:
                    continue
                out.append(item)
                out_ids.add(tid)
        # Preserve desired ordering for tags present in desired when no overrides blocked them.
        if not exclude_add and not exclude_remove:
            return desired
        return _normalize_tag_list(out, known)

    if isinstance(spec, (list, str)):
        return _apply_tag_delta(
            current_entries,
            {"set": spec},
            known=known,
            exclude_add_keys=exclude_add,
            exclude_remove_keys=exclude_remove,
        )

    if not isinstance(spec, dict):
        return list(current_entries)

    remove_list = _normalize_tag_list(spec.get("remove") or [], known)
    remove_ids = {
        _tag_identity_key(item["tag"])
        for item in remove_list
        if _tag_identity_key(item["tag"]) not in exclude_remove
    }
    add_list = _normalize_tag_list(spec.get("add") or [], known)
    add_filtered = [
        item for item in add_list
        if _tag_identity_key(item["tag"]) not in exclude_add
    ]
    kept = [item for item in current_entries if _tag_identity_key(item["tag"]) not in remove_ids]
    return _normalize_tag_list([*kept, *add_filtered], known)


def _diff_tag_entries(before: list[dict], after: list[dict]) -> dict:
    before_map = {_tag_identity_key(item["tag"]): item for item in before if _tag_identity_key(item["tag"])}
    after_map = {_tag_identity_key(item["tag"]): item for item in after if _tag_identity_key(item["tag"])}
    added = [_enrich_tag_entry(item) for tid, item in after_map.items() if tid not in before_map]
    removed = [_enrich_tag_entry(item) for tid, item in before_map.items() if tid not in after_map]
    changed_variant = [
        _enrich_tag_entry(item)
        for tid, item in after_map.items()
        if tid in before_map and before_map[tid]["tag"] != item["tag"]
    ]
    for item in changed_variant:
        added.append(item)
        removed.append(_enrich_tag_entry(before_map[_tag_identity_key(item["tag"])]))
    kept_count = sum(1 for tid in after_map if tid in before_map and before_map[tid]["tag"] == after_map[tid]["tag"])
    return {
        "added": added,
        "removed": removed,
        "kept_count": kept_count,
        "before_count": len(before_map),
        "after_count": len(after_map),
        "before_text": ", ".join(item["tag"] for item in before),
        "after_text": ", ".join(item["tag"] for item in after),
        "changed": bool(added or removed),
    }


# ─── Bot Data & Rule Helpers ─────────────────────────────────────────────

def _bot_mode_module():
    return importlib.import_module("modes.bot_mode")


def _load_bot_context(bot_mode_obj, bot_name: str) -> tuple[dict, dict]:
    bm = _bot_mode_module()
    data = bm._load_bot_data_readonly()
    bot = next((item for item in data.get("bots", []) if item.get("name") == bot_name), None)
    if bot is None:
        raise ValueError(f"봇을 찾을 수 없습니다: {bot_name}")
    return data, bot


def _find_character(bot: dict, char_name: str) -> dict | None:
    needle = str(char_name or "").strip().casefold()
    if not needle:
        return None
    for item in bot.get("characters", []):
        if str(item.get("name") or "").strip().casefold() == needle:
            return item
    return None


def _load_bot_cards_snapshot(bot_name: str) -> dict[str, Any]:
    bm = _bot_mode_module()
    data = bm._load_bot_data_readonly()
    bot = next((item for item in data.get("bots", []) if item.get("name") == bot_name), None)
    if bot is None:
        raise ValueError(f"봇을 찾을 수 없습니다: {bot_name}")
    lb_extra = bm._load_lb_extra(bot_name) or []
    if isinstance(lb_extra, dict) and "edited" in lb_extra:
        lb_extra = lb_extra.get("edited") or []
    extra_by_cf = {
        str(item.get("name") or "").casefold(): item
        for item in lb_extra
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    }
    return {
        "data": data,
        "bot": bot,
        "extra_by_cf": extra_by_cf,
        "card_views": {},
    }


def _get_character_card_view(
    bot_name: str,
    char_name: str,
    *,
    include_lore: bool = False,
    snapshot: dict[str, Any] | None = None,
) -> dict:
    bm = _bot_mode_module()
    if snapshot is not None:
        bot = snapshot["bot"]
        extra_by_cf = snapshot["extra_by_cf"]
    else:
        data = bm._load_bot_data_readonly()
        bot = next((item for item in data.get("bots", []) if item.get("name") == bot_name), None)
        if bot is None:
            raise ValueError(f"봇을 찾을 수 없습니다: {bot_name}")
        lb_extra = bm._load_lb_extra(bot_name) or []
        if isinstance(lb_extra, dict) and "edited" in lb_extra:
            lb_extra = lb_extra.get("edited") or []
        extra_by_cf = {
            str(item.get("name") or "").casefold(): item
            for item in lb_extra
            if isinstance(item, dict) and str(item.get("name") or "").strip()
        }
    root_char = _find_character(bot, char_name)
    if root_char is None:
        raise ValueError(f"캐릭터를 찾을 수 없습니다: {char_name}")
    canonical_cf = str(root_char.get("name") or "").casefold()
    if snapshot is not None and not include_lore and canonical_cf in snapshot["card_views"]:
        return snapshot["card_views"][canonical_cf]
    extra_char = extra_by_cf.get(canonical_cf)
    view = bm._character_card_data(root_char, extra_char, include_lore=include_lore, bot_name=bot_name)
    if snapshot is not None and not include_lore:
        snapshot["card_views"][canonical_cf] = view
    return view


# ─── Bulk Character Card Search Engine ───────────────────────────────────

def _has_non_ascii(text: str) -> bool:
    return any(ord(ch) > 127 for ch in text)


def _coerce_string_list(value: Any, *, split_commas: bool = False) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw = _split_top_level_tags(value) if split_commas else [value]
    elif isinstance(value, (list, tuple, set)):
        raw = []
        for item in value:
            if isinstance(item, str):
                raw.extend(_split_top_level_tags(item) if split_commas else [item])
            elif item is not None:
                raw.append(str(item))
    else:
        raw = [str(value)]
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        cleaned = str(item or "").strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            out.append(cleaned)
    return out


def _resolve_card_fields(raw_fields: Any, *, default_fields: tuple[str, ...], allow_meta: bool = True) -> list[str]:
    allowed = ALL_CARD_SEARCH_FIELDS if allow_meta else CARD_TAG_FIELDS
    allowed_set = set(allowed)
    if raw_fields is None or raw_fields == "":
        return list(default_fields)
    tokens = _coerce_string_list(raw_fields, split_commas=True)
    if not tokens:
        return list(default_fields)
    resolved: list[str] = []
    seen: set[str] = set()

    def _push(field_name: str) -> None:
        if field_name in allowed_set and field_name not in seen:
            seen.add(field_name)
            resolved.append(field_name)

    for tok in tokens:
        low = tok.strip().lower()
        if low == "all":
            for f in allowed:
                _push(f)
        elif low in {"tags", "all_tags"}:
            for f in CARD_TAG_FIELDS:
                _push(f)
        elif low in {"positive", "positive_tags"}:
            for f in CARD_POSITIVE_TAG_FIELDS:
                _push(f)
        elif low in {"negative", "negative_tags"}:
            for f in CARD_NEGATIVE_TAG_FIELDS:
                _push(f)
        elif low == "profile_tags":
            for f in CARD_PROFILE_TAG_FIELDS:
                _push(f)
        elif low == "meta":
            for f in CARD_META_FIELDS:
                _push(f)
        else:
            mapped = CARD_FIELD_ALIASES.get(low, low)
            _push(mapped)
    return resolved or list(default_fields)


def _compile_wildcard_regex(pattern: str) -> re.Pattern[str]:
    normalized = re.sub(r"\s+", " ", pattern.replace("_", " ")).strip()
    parts = normalized.split("*")
    return re.compile("^" + ".*".join(re.escape(part) for part in parts) + "$", re.IGNORECASE)


def _compile_term_matcher(
    term: str,
    *,
    match_mode: str,
    is_tag_filter: bool,
    search_descriptions: Any = "auto",
) -> dict[str, Any]:
    raw = str(term or "").strip()
    raw_lower = raw.casefold()
    tid = _tag_identity_key(raw)
    non_ascii = _has_non_ascii(raw)
    if isinstance(search_descriptions, bool):
        use_desc = search_descriptions
    else:
        use_desc = non_ascii

    mode = str(match_mode or "auto").strip().lower()
    if mode not in {"auto", "tag", "contains", "wildcard", "regex"}:
        mode = "auto"

    effective_mode = mode
    if mode == "auto":
        if "*" in raw:
            effective_mode = "wildcard"
        elif is_tag_filter:
            effective_mode = "tag"
        else:
            effective_mode = "contains"

    compiled_rx: re.Pattern[str] | None = None
    if effective_mode == "regex":
        try:
            compiled_rx = re.compile(raw, re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"정규식 패턴이 올바르지 않습니다 ({raw!r}): {exc}") from exc
    elif effective_mode == "wildcard":
        compiled_rx = _compile_wildcard_regex(raw)

    return {
        "raw": raw,
        "raw_lower": raw_lower,
        "tid": tid,
        "mode": effective_mode,
        "regex": compiled_rx,
        "non_ascii": non_ascii,
        "use_desc": use_desc,
    }


def _tag_entry_matches(
    tag_entry: dict[str, str],
    matcher: dict[str, Any],
    dict_cache: dict[str, tuple[str, str]],
) -> bool:
    raw_tag = str(tag_entry.get("tag") or "").strip()
    if not raw_tag:
        return False
    tid = _tag_identity_key(raw_tag)
    raw_lower = raw_tag.casefold()
    mode = matcher["mode"]

    if mode == "tag":
        if matcher["tid"] and tid == matcher["tid"]:
            return True
        if matcher["use_desc"]:
            desc_hay = _cached_tag_desc_haystack(tag_entry, tid, dict_cache)
            if matcher["raw_lower"] and matcher["raw_lower"] in desc_hay:
                return True
        return False

    if mode == "wildcard":
        rx = matcher["regex"]
        assert rx is not None
        if (tid and rx.fullmatch(tid)) or rx.fullmatch(raw_lower):
            return True
        if matcher["use_desc"]:
            desc_hay = _cached_tag_desc_haystack(tag_entry, tid, dict_cache)
            if desc_hay and rx.search(desc_hay):
                return True
        return False

    if mode == "regex":
        rx = matcher["regex"]
        assert rx is not None
        if rx.search(raw_tag) or (tid and rx.search(tid)):
            return True
        if matcher["use_desc"]:
            desc_hay = _cached_tag_desc_haystack(tag_entry, tid, dict_cache)
            if desc_hay and rx.search(desc_hay):
                return True
        return False

    # contains
    if matcher["tid"] and tid and matcher["tid"] in tid:
        return True
    if matcher["raw_lower"] and matcher["raw_lower"] in raw_lower:
        return True
    if matcher["use_desc"]:
        desc_hay = _cached_tag_desc_haystack(tag_entry, tid, dict_cache)
        if matcher["raw_lower"] and matcher["raw_lower"] in desc_hay:
            return True
    return False


def _cached_tag_desc_haystack(
    tag_entry: dict[str, str],
    tid: str,
    dict_cache: dict[str, tuple[str, str]],
) -> str:
    sub = str(tag_entry.get("sub") or "").strip()
    desc = str(tag_entry.get("desc") or "").strip()
    if not sub or not desc:
        cache_key = tid or str(tag_entry.get("tag") or "").strip().lower()
        if cache_key not in dict_cache:
            dict_cache[cache_key] = _tag_dict_info(cache_key)
        d_sub, d_desc = dict_cache[cache_key]
        if not sub:
            sub = d_sub
        if not desc:
            desc = d_desc
    if not sub and not desc:
        return ""
    return f"{sub} {desc}".casefold()


def _text_matches_matcher(text: str, matcher: dict[str, Any]) -> bool:
    val = str(text or "").strip()
    if not val:
        return False
    mode = matcher["mode"]
    if mode == "regex":
        rx = matcher["regex"]
        assert rx is not None
        return bool(rx.search(val))
    if mode == "wildcard":
        rx = matcher["regex"]
        assert rx is not None
        norm = re.sub(r"\s+", " ", val.replace("_", " ")).strip()
        return bool(rx.fullmatch(norm) or rx.fullmatch(val))
    if mode == "tag":
        return val.casefold() == matcher["raw_lower"]
    return matcher["raw_lower"] in val.casefold()


def _extract_profile_tag_fields(char_obj: dict, profile: dict) -> tuple[dict[str, list[dict]], str]:
    profiles = char_obj.get("profiles") or []
    p0_ro = (profiles[0].get("render_overrides") or {}) if profiles else {}
    ro = profile.get("render_overrides") or {}
    gender_tag = str(ro.get("gender_tag") or p0_ro.get("gender_tag") or "1girl").strip() or "1girl"
    known = [*(profile.get("appearance") or []), *(profile.get("default_outfit") or [])]
    fields = {
        "appearance": _normalize_tag_list(profile.get("appearance") or [], known),
        "default_outfit": _normalize_tag_list(profile.get("default_outfit") or [], known),
        "face_tags": _normalize_tag_list(ro.get("face_tags") or "", known),
        "eye_tags": _normalize_tag_list(ro.get("eye_tags") or "", known),
        "absolute_tags": _normalize_tag_list(ro.get("absolute_tags") or "", known),
        "character_negative": _normalize_tag_list(ro.get("character_negative") or "", known),
        "shared_character_negative": _normalize_tag_list(char_obj.get("shared_character_negative") or "", known),
    }
    return fields, gender_tag


def _search_character_cards(
    bot_name: str,
    args: dict[str, Any],
    *,
    snapshot: dict[str, Any] | None = None,
    unlimited: bool = False,
) -> dict[str, Any]:
    """Scan all character cards in a bot by tags, keywords, descriptions, fields, or missing attributes."""
    bm = _bot_mode_module()
    snap = snapshot if snapshot is not None else _load_bot_cards_snapshot(bot_name)
    bot = snap["bot"]

    query_str = str(args.get("query") or "").strip()
    any_tags = _coerce_string_list(
        args.get("tags") if "tags" in args else (
            args.get("any_tags") if "any_tags" in args else (
                args.get("include_tags") if "include_tags" in args else args.get("tag")
            )
        ),
        split_commas=True,
    )
    all_tags = _coerce_string_list(args.get("all_tags"), split_commas=True)
    exclude_tags = _coerce_string_list(
        args.get("exclude_tags") if "exclude_tags" in args else (
            args.get("not_tags") if "not_tags" in args else args.get("without_tags")
        ),
        split_commas=True,
    )
    missing_fields_raw = _coerce_string_list(
        args.get("missing_fields") if "missing_fields" in args else args.get("missing_field"),
        split_commas=True,
    )
    missing_fields: list[str] = []
    for mf in missing_fields_raw:
        low = mf.lower()
        mapped = CARD_FIELD_ALIASES.get(low, low)
        if mapped in ALL_CARD_SEARCH_FIELDS or mapped in {"rep_images"}:
            if mapped not in missing_fields:
                missing_fields.append(mapped)

    default_fields = ALL_CARD_SEARCH_FIELDS if query_str else CARD_TAG_FIELDS
    selected_fields = _resolve_card_fields(args.get("fields"), default_fields=default_fields, allow_meta=True)
    tag_fields_to_search = [f for f in selected_fields if f in CARD_TAG_FIELDS]
    meta_fields_to_search = [f for f in selected_fields if f in CARD_META_FIELDS]

    match_mode = str(args.get("match_mode") or "auto").strip().lower()
    search_descriptions = args.get("search_descriptions", "auto")
    include_char_name = bool(args.get("include_character_name", False))
    include_card_tags = bool(args.get("include_card_tags", False))

    filter_chars = {c.casefold() for c in _coerce_string_list(args.get("characters") if "characters" in args else args.get("character"))}
    exclude_chars = {c.casefold() for c in _coerce_string_list(args.get("exclude_characters"))}

    raw_gender = str(args.get("gender_tag") or "").strip()
    filter_gender = ""
    if raw_gender:
        norm_g = bm.normalize_bot_gender_tag(raw_gender)
        filter_gender = (norm_g or raw_gender).casefold()

    include_npc = args.get("include_npc", True) is not False
    npc_only = bool(args.get("npc_only", False))
    only_unlocked = bool(args.get("only_unlocked", False))

    query_matcher = (
        _compile_term_matcher(query_str, match_mode=match_mode, is_tag_filter=False, search_descriptions=search_descriptions)
        if query_str else None
    )
    any_matchers = [
        _compile_term_matcher(t, match_mode=match_mode, is_tag_filter=True, search_descriptions=search_descriptions)
        for t in any_tags
    ]
    all_matchers = [
        _compile_term_matcher(t, match_mode=match_mode, is_tag_filter=True, search_descriptions=search_descriptions)
        for t in all_tags
    ]
    exclude_matchers = [
        _compile_term_matcher(t, match_mode=match_mode, is_tag_filter=True, search_descriptions=search_descriptions)
        for t in exclude_tags
    ]

    has_positive_query = bool(query_matcher or any_matchers or all_matchers)
    dict_cache: dict[str, tuple[str, str]] = {}

    total_characters_scanned = 0
    total_cards_scanned = 0
    matched_cards: list[dict[str, Any]] = []
    matched_char_names: set[str] = set()
    field_match_counts: dict[str, int] = {}
    tag_card_freq: dict[str, int] = {}
    tag_display_name: dict[str, str] = {}

    for root_char in bot.get("characters", []):
        cname = str(root_char.get("name") or "").strip()
        if not cname:
            continue
        cname_cf = cname.casefold()
        if filter_chars and cname_cf not in filter_chars:
            continue
        if exclude_chars and cname_cf in exclude_chars:
            continue
        is_npc = root_char.get("npc_generated") is True
        if npc_only and not is_npc:
            continue
        if not include_npc and is_npc:
            continue
        char_locked = bool(root_char.get("lb_extra_batch_locked", False))
        if only_unlocked and char_locked:
            continue

        total_characters_scanned += 1
        view = _get_character_card_view(bot_name, cname, include_lore=False, snapshot=snap)
        char_obj = view.get("character") or {}
        profiles = char_obj.get("profiles") or []

        for p_idx, profile in enumerate(profiles):
            profile_locked = char_locked or bool(profile.get("skip_lb_extra_batch_refine", False))
            if only_unlocked and profile_locked:
                continue
            total_cards_scanned += 1

            field_tags, gender_tag = _extract_profile_tag_fields(char_obj, profile)
            if filter_gender and gender_tag.casefold() != filter_gender:
                continue

            ro = profile.get("render_overrides") or {}
            # 1. Check missing_fields condition
            if missing_fields:
                missing_ok = True
                for mf in missing_fields:
                    if mf == "rep_images":
                        if ro.get("rep_images"):
                            missing_ok = False
                            break
                    elif mf == "appearance":
                        if _without_gender(field_tags["appearance"], gender_tag):
                            missing_ok = False
                            break
                    elif mf in CARD_TAG_FIELDS:
                        if field_tags[mf]:
                            missing_ok = False
                            break
                    elif mf == "aliases":
                        if [a for a in (profile.get("aliases") or []) if str(a).strip()]:
                            missing_ok = False
                            break
                    elif mf == "gender_tag":
                        if gender_tag:
                            missing_ok = False
                            break
                    elif mf in CARD_META_FIELDS:
                        if str(profile.get(mf) or "").strip():
                            missing_ok = False
                            break
                if not missing_ok:
                    continue

            # 2. Check exclude_tags across searched tag fields
            if exclude_matchers:
                excluded = False
                for fname in tag_fields_to_search:
                    for entry in field_tags[fname]:
                        if any(_tag_entry_matches(entry, em, dict_cache) for em in exclude_matchers):
                            excluded = True
                            break
                    if excluded:
                        break
                if excluded:
                    continue

            matched_fields: dict[str, list[str]] = {}
            matched_tags_card: list[str] = []
            matched_tags_seen: set[str] = set()

            def _record_field_hit(fname: str, val: str, *, is_tag: bool = False) -> None:
                bucket = matched_fields.setdefault(fname, [])
                if val not in bucket:
                    bucket.append(val)
                if is_tag:
                    low = val.casefold()
                    if low not in matched_tags_seen:
                        matched_tags_seen.add(low)
                        matched_tags_card.append(val)

            # 3. Check all_tags (every matcher must hit at least one tag in searched tag fields)
            if all_matchers:
                all_ok = True
                for am in all_matchers:
                    hit_this = False
                    for fname in tag_fields_to_search:
                        for entry in field_tags[fname]:
                            if _tag_entry_matches(entry, am, dict_cache):
                                hit_this = True
                                _record_field_hit(fname, entry["tag"], is_tag=True)
                    if not hit_this:
                        all_ok = False
                        break
                if not all_ok:
                    continue

            # 4. Check any_tags (at least one matcher must hit)
            if any_matchers:
                any_ok = False
                for fname in tag_fields_to_search:
                    for entry in field_tags[fname]:
                        if any(_tag_entry_matches(entry, m, dict_cache) for m in any_matchers):
                            any_ok = True
                            _record_field_hit(fname, entry["tag"], is_tag=True)
                if not any_ok:
                    continue

            # 5. Check query across tag fields, meta fields, and optional character name
            if query_matcher is not None:
                query_ok = False
                if include_char_name and _text_matches_matcher(cname, query_matcher):
                    query_ok = True
                    _record_field_hit("character", cname, is_tag=False)
                for fname in tag_fields_to_search:
                    for entry in field_tags[fname]:
                        if _tag_entry_matches(entry, query_matcher, dict_cache):
                            query_ok = True
                            _record_field_hit(fname, entry["tag"], is_tag=True)
                for mname in meta_fields_to_search:
                    if mname == "aliases":
                        for alias in (profile.get("aliases") or []):
                            if _text_matches_matcher(str(alias), query_matcher):
                                query_ok = True
                                _record_field_hit("aliases", str(alias).strip(), is_tag=False)
                    elif mname == "gender_tag":
                        if _text_matches_matcher(gender_tag, query_matcher):
                            query_ok = True
                            _record_field_hit("gender_tag", gender_tag, is_tag=False)
                    else:
                        txt = str(profile.get(mname) or "").strip()
                        if txt and _text_matches_matcher(txt, query_matcher):
                            query_ok = True
                            snippet = txt if len(txt) <= 80 else txt[:77] + "…"
                            _record_field_hit(mname, snippet, is_tag=False)
                if not query_ok:
                    continue

            # Matched! Record stats
            matched_char_names.add(cname)
            for fname in matched_fields:
                field_match_counts[fname] = field_match_counts.get(fname, 0) + 1

            # Aggregate tag frequency across matched cards
            freq_source_tags: set[str] = set()
            if has_positive_query:
                for raw_t in matched_tags_card:
                    tid = _tag_identity_key(raw_t)
                    if tid:
                        freq_source_tags.add(tid)
                        tag_display_name.setdefault(tid, tid)
            else:
                for fname in tag_fields_to_search:
                    for entry in field_tags[fname]:
                        tid = _tag_identity_key(entry["tag"])
                        if tid and not _is_gender_tag(entry["tag"], gender_tag):
                            freq_source_tags.add(tid)
                            tag_display_name.setdefault(tid, tid)
            for tid in freq_source_tags:
                tag_card_freq[tid] = tag_card_freq.get(tid, 0) + 1

            card_entry: dict[str, Any] = {
                "character": cname,
                "profile_index": p_idx + 1,
                "profile_id": str(profile.get("id") or ""),
                "label": str(profile.get("label") or f"카드 {p_idx + 1}"),
                "gender_tag": gender_tag,
                "matched_fields": matched_fields,
                "matched_tags": matched_tags_card,
                "tag_counts": {
                    "appearance": len(_without_gender(field_tags["appearance"], gender_tag)),
                    "default_outfit": len(field_tags["default_outfit"]),
                    "face_tags": len(field_tags["face_tags"]),
                    "eye_tags": len(field_tags["eye_tags"]),
                    "absolute_tags": len(field_tags["absolute_tags"]),
                    "character_negative": len(field_tags["character_negative"]),
                    "shared_character_negative": len(field_tags["shared_character_negative"]),
                },
                "npc_generated": is_npc,
                "locked": profile_locked,
            }
            if include_card_tags:
                card_entry["tags"] = {
                    fname: [item["tag"] for item in field_tags[fname]]
                    for fname in CARD_TAG_FIELDS
                    if field_tags[fname]
                }
            matched_cards.append(card_entry)

    total_matched_cards = len(matched_cards)
    if unlimited:
        offset = 0
        limit = max(total_matched_cards, 1)
        page = matched_cards
    else:
        offset = max(0, int(args.get("offset") or 0))
        default_limit = 25 if include_card_tags else 100
        max_limit = 50 if include_card_tags else 300
        limit = max(1, min(max_limit, int(args.get("limit") or default_limit)))
        page = matched_cards[offset:offset + limit]

    sorted_freq = sorted(tag_card_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:50]
    matched_tag_counts = []
    for tid, count in sorted_freq:
        if tid not in dict_cache:
            dict_cache[tid] = _tag_dict_info(tid)
        sub, desc = dict_cache[tid]
        item: dict[str, Any] = {"tag": tag_display_name.get(tid, tid), "count": count}
        if sub:
            item["sub"] = sub
        if desc:
            item["desc"] = desc
        matched_tag_counts.append(item)

    return {
        "bot_name": bot_name,
        "searched_fields": selected_fields,
        "total_characters_scanned": total_characters_scanned,
        "total_cards_scanned": total_cards_scanned,
        "total_matched_characters": len(matched_char_names),
        "total_matched_cards": total_matched_cards,
        "returned_cards": len(page),
        "offset": offset,
        "limit": limit,
        "has_more": (offset + len(page)) < total_matched_cards,
        "next_offset": offset + len(page),
        "field_match_counts": field_match_counts,
        "matched_tag_counts": matched_tag_counts,
        "matches": page,
    }


def _resolve_profile(profiles: list[dict], profile_ref: Any) -> tuple[int, dict]:
    if not profiles:
        raise ValueError("프로필 카드가 없습니다.")
    if profile_ref is None or profile_ref == "":
        return 0, profiles[0]
    if isinstance(profile_ref, int):
        idx = profile_ref - 1 if profile_ref >= 1 else 0
        if 0 <= idx < len(profiles):
            return idx, profiles[idx]
    ref_str = str(profile_ref).strip()
    for idx, profile in enumerate(profiles):
        if str(profile.get("id") or "").strip() == ref_str:
            return idx, profile
    ref_cf = ref_str.casefold()
    for idx, profile in enumerate(profiles):
        if str(profile.get("label") or "").strip().casefold() == ref_cf:
            return idx, profile
    if ref_str.isdigit():
        idx = int(ref_str) - 1
        if 0 <= idx < len(profiles):
            return idx, profiles[idx]
    raise ValueError(f"프로필 카드를 찾을 수 없습니다: {profile_ref}")


def _read_image_prompt(image_dir: str, filename: str) -> str:
    base = os.path.splitext(filename)[0]
    prompt_path = os.path.join(image_dir, f"{base}_prompt.json")
    if os.path.isfile(prompt_path):
        try:
            with open(prompt_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return str(data.get("prompt") or "")
        except Exception:
            return ""
    return ""


def _character_thumbnail_url(bot_name: str, char_name: str, profile: dict) -> str:
    rep_images = (profile.get("render_overrides") or {}).get("rep_images") or []
    if not rep_images:
        return ""
    fname = str(rep_images[0] or "").strip()
    if not fname:
        return ""
    return f"/api/bot_mode/image/{quote(bot_name, safe='')}/{quote(char_name, safe='')}/{quote(fname, safe='')}"


# ─── Tracked Chat-History State Helpers (Mirrors IllustCharacterTrackedState) ─

def _normalize_tracked_target(raw: Any) -> str:
    val = str(raw or "").strip().lower()
    if not val or val in {"both", "all"}:
        return "both"
    if val in {"current", "characters", "next", "after", "state_after"}:
        return "current"
    if val in {"before", "state_before", "reroll"}:
        return "before"
    raise ValueError(f"지원하지 않는 추적 상태 대상입니다: {raw!r}")


def _find_tracked_character(states: Any, char_name: str) -> tuple[str, dict] | None:
    if not isinstance(states, dict):
        return None
    wanted = str(char_name or "").strip().casefold()
    if not wanted:
        return None
    for key, value in states.items():
        if not isinstance(value, dict):
            continue
        canonical = str(value.get("canonical_name") or key).strip().casefold()
        if canonical == wanted or str(key).strip().casefold() == wanted:
            return str(key), value
    return None


def _parse_tracked_status_tags(tracked: Any) -> dict[str, Any]:
    """Parse tracked call1_status_history / call1_status matching IllustHistory.latestTrackedTags."""
    if not isinstance(tracked, dict):
        return {"outfit": "", "hair": "", "raw": "", "is_json": True}
    raw_hist = tracked.get("call1_status_history")
    if isinstance(raw_hist, list) and raw_hist:
        chain = [item for item in raw_hist if isinstance(item, str) and item.strip()]
    elif isinstance(tracked.get("call1_status"), str) and str(tracked.get("call1_status")).strip():
        chain = [str(tracked.get("call1_status"))]
    else:
        chain = []
    if not chain:
        return {"outfit": "", "hair": "", "raw": "", "is_json": True}
    merged: dict[str, str] | None = {}
    for entry in chain:
        try:
            parsed = json.loads(entry)
        except Exception:
            merged = None
            break
        if (
            not isinstance(parsed, dict)
            or not any(isinstance(parsed.get(field), str) for field in ("outfit", "hair"))
            or any(field not in ("outfit", "hair") or not isinstance(val, str) for field, val in parsed.items())
        ):
            merged = None
            break
        merged.update(parsed)
    if merged is not None:
        return {
            "outfit": str(merged.get("outfit") or "").strip(),
            "hair": str(merged.get("hair") or "").strip(),
            "raw": chain[-1],
            "is_json": True,
        }
    return {"outfit": "", "hair": "", "raw": chain[-1], "is_json": False}


def _format_time_place(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    parts = []
    for key in ("time", "place", "lighting"):
        txt = str(value.get(key) or "").strip()
        if txt and txt.lower() != "unknown":
            parts.append(txt)
    return " · ".join(parts)


def _serialize_tracked_side(
    original: dict | None,
    character_name: str,
    *,
    profile_id: str,
    profile_changed: bool,
    outfit_tags: list[dict],
    hair_tags: list[dict],
    raw_text: str | None = None,
    is_json: bool = True,
) -> dict:
    """Serialize one tracked state side matching IllustCharacterTrackedState.applyEditableSide."""
    base: dict[str, Any] = {"canonical_name": character_name, **(deepcopy(original) if isinstance(original, dict) else {})}
    base["canonical_name"] = str(base.get("canonical_name") or character_name)
    base["active_visual_profile_id"] = profile_id
    if profile_changed:
        base["active_visual_profile_state"] = ""
    if is_json:
        outfit_str = ", ".join(item["tag"] for item in outfit_tags)
        hair_str = ", ".join(item["tag"] for item in hair_tags)
        payload = {k: v for k, v in (("outfit", outfit_str), ("hair", hair_str)) if v}
        if payload:
            serialized = json.dumps(payload, ensure_ascii=False)
            base["call1_status"] = serialized
            base["call1_status_history"] = [serialized]
        else:
            base.pop("call1_status", None)
            base.pop("call1_status_history", None)
    else:
        raw_val = str(raw_text or "").strip()
        if raw_val:
            base["call1_status"] = raw_val
            base["call1_status_history"] = [raw_val]
        else:
            base.pop("call1_status", None)
            base.pop("call1_status_history", None)
    return base


def _resolve_tracked_history(bot_name: str, char_name: str = "", history_id: Any = None) -> dict:
    from modes import illustration_chat_history

    requested_id = str(history_id or "").strip()
    if requested_id:
        record = illustration_chat_history.get_history(requested_id)
        if record is None:
            raise ValueError(f"채팅 히스토리를 찾을 수 없습니다: {requested_id}")
        source = record.get("source") or {}
        rec_bot = str(source.get("bot_name") or "").strip()
        rec_ws = str(source.get("workshop") or "illustration").strip().lower()
        if rec_bot != bot_name or rec_ws != "illustration":
            raise ValueError(f"이 봇의 삽화 채팅 히스토리가 아닙니다: {requested_id}")
        return illustration_chat_history._tracked_history_summary(record)

    histories = illustration_chat_history.list_bot_recent_character_states(
        bot_name,
        workshop="illustration",
        limit=15,
    )
    if not histories:
        raise ValueError("이 봇의 최근 채팅 히스토리가 없어 추적 상태를 수정할 수 없습니다.")
    if char_name:
        for hist in histories:
            if _find_tracked_character(hist.get("characters"), char_name) or _find_tracked_character(hist.get("state_before"), char_name):
                return hist
    return histories[0]


def _compute_tracked_state_change(
    bot_name: str,
    bot: dict,
    op: dict,
    *,
    op_overrides: dict | None = None,
    excluded_meta: set[str] | None = None,
) -> dict[str, Any]:
    """Shared preview & apply calculation for update_tracked_state."""
    target = _normalize_tracked_target(op.get("target"))
    raw_char = str(op.get("character") or "").strip()
    if not raw_char:
        raise ValueError("추적 상태를 수정할 캐릭터 이름(character)이 필요합니다.")

    history = _resolve_tracked_history(bot_name, raw_char, op.get("history_id"))
    history_id = str(history.get("history_id") or "")
    history_title = str(history.get("title") or history_id)

    ch = _find_character(bot, raw_char)
    profiles: list[dict] = []
    thumbnail_url = ""
    if ch is not None:
        canonical = str(ch["name"])
        try:
            view = _get_character_card_view(bot_name, canonical, include_lore=False)
            profiles = list((view.get("character") or {}).get("profiles") or [])
            if profiles:
                thumbnail_url = _character_thumbnail_url(bot_name, canonical, profiles[0])
        except Exception:
            profiles = []
    else:
        matched = (
            _find_tracked_character(history.get("characters"), raw_char)
            or _find_tracked_character(history.get("state_before"), raw_char)
        )
        if matched is None:
            raise ValueError(f"캐릭터를 찾을 수 없습니다: {raw_char}")
        canonical = str(matched[1].get("canonical_name") or matched[0]).strip()

    profile_label_map = {
        str(p.get("id") or ""): str(p.get("label") or p.get("id") or "")
        for p in profiles
        if str(p.get("id") or "")
    }
    known_tags: list[dict] = []
    for p in profiles:
        known_tags.extend(p.get("appearance") or [])
        known_tags.extend(p.get("default_outfit") or [])

    has_profile_spec = "profile_id" in op
    target_profile_id = ""
    if has_profile_spec:
        raw_pid = op.get("profile_id")
        if raw_pid is None or str(raw_pid).strip() == "":
            target_profile_id = ""
        elif profiles:
            _p_idx, matched_profile = _resolve_profile(profiles, raw_pid)
            target_profile_id = str(matched_profile.get("id") or "")
        else:
            target_profile_id = str(raw_pid).strip()

    cur_match = _find_tracked_character(history.get("characters"), canonical)
    bef_match = _find_tracked_character(history.get("state_before"), canonical)
    orig_current = cur_match[1] if cur_match else None
    orig_before = bef_match[1] if bef_match else None

    overrides = op_overrides if isinstance(op_overrides, dict) else {}
    excluded_meta_set = excluded_meta if isinstance(excluded_meta, set) else set()

    def _side_ov_sets(side_key: str, field_name: str) -> tuple[set[str], set[str]]:
        ex_add: set[str] = set()
        ex_rem: set[str] = set()
        for key in (field_name, f"{side_key}_{field_name}"):
            f_ov = overrides.get(key)
            if isinstance(f_ov, dict):
                for t in (f_ov.get("exclude_add") or []):
                    tid = _tag_identity_key(t)
                    if tid:
                        ex_add.add(tid)
                for t in (f_ov.get("exclude_remove") or []):
                    tid = _tag_identity_key(t)
                    if tid:
                        ex_rem.add(tid)
        return ex_add, ex_rem

    def _compute_side(orig_side: dict | None, side_key: str) -> dict[str, Any]:
        parsed = _parse_tracked_status_tags(orig_side)
        old_pid = str((orig_side or {}).get("active_visual_profile_id") or "").strip()
        profile_excluded = (
            "profile_id" in excluded_meta_set
            or f"{side_key}_profile_id" in excluded_meta_set
        )
        new_pid = target_profile_id if (has_profile_spec and not profile_excluded) else old_pid
        old_outfit = _normalize_tag_list(parsed["outfit"], known_tags) if parsed["is_json"] else []
        old_hair = _normalize_tag_list(parsed["hair"], known_tags) if parsed["is_json"] else []

        if "outfit" in op:
            ea, er = _side_ov_sets(side_key, "outfit")
            new_outfit = _apply_tag_delta(old_outfit, op["outfit"], known=known_tags, exclude_add_keys=ea, exclude_remove_keys=er)
        else:
            new_outfit = old_outfit

        if "hair" in op:
            ea, er = _side_ov_sets(side_key, "hair")
            new_hair = _apply_tag_delta(old_hair, op["hair"], known=known_tags, exclude_add_keys=ea, exclude_remove_keys=er)
        else:
            new_hair = old_hair

        switching_from_prose = (not parsed["is_json"]) and ("outfit" in op or "hair" in op)
        use_json = parsed["is_json"] or switching_from_prose
        next_side = _serialize_tracked_side(
            orig_side,
            canonical,
            profile_id=new_pid,
            profile_changed=(new_pid != old_pid),
            outfit_tags=new_outfit,
            hair_tags=new_hair,
            raw_text=(None if use_json else parsed["raw"]),
            is_json=use_json,
        )
        return {
            "orig": orig_side,
            "next": next_side,
            "old_pid": old_pid,
            "new_pid": new_pid,
            "old_outfit": old_outfit,
            "new_outfit": new_outfit,
            "old_hair": old_hair,
            "new_hair": new_hair,
            "parsed": parsed,
            "switching_from_prose": switching_from_prose,
        }

    cur_res: dict[str, Any] | None = None
    bef_res: dict[str, Any] | None = None
    bef_seeded_from_current = False

    if target == "current":
        cur_res = _compute_side(orig_current, "current")
    elif target == "before":
        bef_res = _compute_side(orig_before, "before")
    else:
        cur_res = _compute_side(orig_current, "current")
        if orig_before is None and orig_current is not None:
            bef_seeded_from_current = True
            bef_res = {
                "orig": None,
                "next": deepcopy(cur_res["next"]),
                "old_pid": "",
                "new_pid": cur_res["new_pid"],
                "old_outfit": [],
                "new_outfit": cur_res["new_outfit"],
                "old_hair": [],
                "new_hair": cur_res["new_hair"],
                "parsed": {"outfit": "", "hair": "", "raw": "", "is_json": True},
                "switching_from_prose": False,
            }
        else:
            bef_res = _compute_side(orig_before, "before")

    def _profile_display(pid: str) -> str:
        if not pid:
            return "대화와 설정으로 판단"
        lbl = profile_label_map.get(pid)
        return f"{lbl} ({pid})" if lbl and lbl != pid else pid

    tag_diffs: dict[str, dict] = {}
    meta_diffs: list[dict] = []

    for field_name in ("outfit", "hair"):
        old_key = f"old_{field_name}"
        new_key = f"new_{field_name}"
        flabel = TRACKED_FIELD_LABELS[field_name]
        if target == "both":
            assert cur_res is not None and bef_res is not None
            if bef_seeded_from_current:
                d = _diff_tag_entries(cur_res[old_key], cur_res[new_key])
                if d["changed"]:
                    tag_diffs[field_name] = {**d, "label": f"{flabel} · 다음 대화·리롤 공통"}
            else:
                d_cur = _diff_tag_entries(cur_res[old_key], cur_res[new_key])
                d_bef = _diff_tag_entries(bef_res[old_key], bef_res[new_key])
                if d_cur["before_text"] == d_bef["before_text"] and d_cur["after_text"] == d_bef["after_text"]:
                    if d_cur["changed"]:
                        tag_diffs[field_name] = {**d_cur, "label": f"{flabel} · 다음 대화·리롤 공통"}
                else:
                    if d_cur["changed"]:
                        tag_diffs[f"current_{field_name}"] = {**d_cur, "label": f"{flabel} · {TRACKED_SIDE_LABELS['current']}"}
                    if d_bef["changed"]:
                        tag_diffs[f"before_{field_name}"] = {**d_bef, "label": f"{flabel} · {TRACKED_SIDE_LABELS['before']}"}
        else:
            res = cur_res if target == "current" else bef_res
            assert res is not None
            d = _diff_tag_entries(res[old_key], res[new_key])
            if d["changed"]:
                tag_diffs[f"{target}_{field_name}"] = {**d, "label": f"{flabel} · {TRACKED_SIDE_LABELS[target]}"}

    if target == "both":
        assert cur_res is not None and bef_res is not None
        if bef_seeded_from_current:
            if cur_res["new_pid"] != cur_res["old_pid"]:
                meta_diffs.append({
                    "field": "profile_id",
                    "label": "적용 프로필 카드 · 다음 대화·리롤 공통",
                    "before": _profile_display(cur_res["old_pid"]),
                    "after": _profile_display(cur_res["new_pid"]),
                    "excludable": True,
                })
            meta_diffs.append({
                "field": "state_before_init",
                "label": TRACKED_SIDE_LABELS["before"],
                "before": "기록 없음 (첫 등장)",
                "after": "다음 대화에 적용할 저장 상태와 동일하게 생성",
                "excludable": False,
            })
        else:
            cur_pid_changed = cur_res["new_pid"] != cur_res["old_pid"]
            bef_pid_changed = bef_res["new_pid"] != bef_res["old_pid"]
            if (
                cur_pid_changed
                and bef_pid_changed
                and cur_res["old_pid"] == bef_res["old_pid"]
                and cur_res["new_pid"] == bef_res["new_pid"]
            ):
                meta_diffs.append({
                    "field": "profile_id",
                    "label": "적용 프로필 카드 · 다음 대화·리롤 공통",
                    "before": _profile_display(cur_res["old_pid"]),
                    "after": _profile_display(cur_res["new_pid"]),
                    "excludable": True,
                })
            else:
                if cur_pid_changed:
                    meta_diffs.append({
                        "field": "current_profile_id",
                        "label": f"적용 프로필 카드 · {TRACKED_SIDE_LABELS['current']}",
                        "before": _profile_display(cur_res["old_pid"]),
                        "after": _profile_display(cur_res["new_pid"]),
                        "excludable": True,
                    })
                if bef_pid_changed:
                    meta_diffs.append({
                        "field": "before_profile_id",
                        "label": f"적용 프로필 카드 · {TRACKED_SIDE_LABELS['before']}",
                        "before": _profile_display(bef_res["old_pid"]),
                        "after": _profile_display(bef_res["new_pid"]),
                        "excludable": True,
                    })
    else:
        res = cur_res if target == "current" else bef_res
        assert res is not None
        if res["new_pid"] != res["old_pid"]:
            meta_diffs.append({
                "field": f"{target}_profile_id",
                "label": f"적용 프로필 카드 · {TRACKED_SIDE_LABELS[target]}",
                "before": _profile_display(res["old_pid"]),
                "after": _profile_display(res["new_pid"]),
                "excludable": True,
            })

    for side_key, res in (("current", cur_res), ("before", bef_res)):
        if res and res["switching_from_prose"]:
            meta_diffs.append({
                "field": f"{side_key}_legacy_raw",
                "label": f"저장된 상태 원문 · {TRACKED_SIDE_LABELS[side_key]}",
                "before": res["parsed"]["raw"],
                "after": "구조화 복장·머리 태그로 전환",
                "excludable": False,
            })

    return {
        "canonical": canonical,
        "history_id": history_id,
        "history_title": history_title,
        "target": target,
        "target_label": TRACKED_TARGET_LABELS[target],
        "thumbnail_url": thumbnail_url,
        "orig_current": orig_current,
        "orig_before": orig_before,
        "next_current": cur_res["next"] if cur_res is not None else None,
        "next_before": bef_res["next"] if bef_res is not None else None,
        "tag_diffs": tag_diffs,
        "meta_diffs": meta_diffs,
        "changed": bool(tag_diffs or meta_diffs),
    }


def _resolve_slot_vision_format(slot_override: str = "") -> tuple[bool, str]:
    """Return (supports_vision, preferred_encode_fmt) for the active Helper LLM slot."""
    try:
        from modes import llm_service
        slot = slot_override if slot_override in SLOT_IDS else ""
        if not slot:
            primary, _fallback = llm_service._routing_for(BOT_HELPER_TASK_KEY)
            slot = primary if primary in SLOT_IDS else ""
        if not slot:
            return True, "PNG"
        suffix = llm_service._slot_suffix(slot)
        service = str(llm_service._base_config_get(f"llm_service{suffix}") or "openai")
        can_vision = bool(llm_service.supports_vision(service))
        compress_webp = bool(llm_service._base_config_get(f"llm_vision_compress{suffix}", False))
        return can_vision, ("WEBP" if compress_webp else "PNG")
    except Exception:
        return True, "PNG"


def _encode_image_file(path: Path, max_dim: int = 1024, *, fmt: str = "PNG") -> tuple[str, str]:
    """Read, optionally downscale, and cache an encoded image as (base64_str, mime)."""
    norm_fmt = "WEBP" if str(fmt or "").strip().upper() == "WEBP" else "PNG"
    mime = "image/webp" if norm_fmt == "WEBP" else "image/png"
    resolved_path = path.resolve()
    cache_key: tuple[str, int, int, int, str] | None = None
    try:
        st = resolved_path.stat()
        cache_key = (str(resolved_path), int(st.st_mtime_ns), int(st.st_size), int(max_dim), norm_fmt)
        with _ENCODED_IMAGE_CACHE_LOCK:
            cached = _ENCODED_IMAGE_CACHE.get(cache_key)
            if cached is not None:
                _ENCODED_IMAGE_CACHE.move_to_end(cache_key)
                return cached
    except OSError:
        cache_key = None

    with Image.open(resolved_path) as img:
        img = img.convert("RGBA" if img.mode in ("RGBA", "LA") else "RGB")
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        if norm_fmt == "WEBP":
            img.save(buf, format="WEBP", quality=85, method=4)
        else:
            img.save(buf, format="PNG")
        encoded = (base64.b64encode(buf.getvalue()).decode("ascii"), mime)

    if cache_key is not None:
        with _ENCODED_IMAGE_CACHE_LOCK:
            _ENCODED_IMAGE_CACHE[cache_key] = encoded
            _ENCODED_IMAGE_CACHE.move_to_end(cache_key)
            while len(_ENCODED_IMAGE_CACHE) > _ENCODED_IMAGE_CACHE_MAX:
                _ENCODED_IMAGE_CACHE.popitem(last=False)
    return encoded


# ─── MOSS Natural-Language Tag Skill & Deterministic Linter ──────────────

MOSS_NATURAL_TAG_SKILL_GUIDE = """MOSS NATURAL-LANGUAGE CHARACTER CARD TAG SKILL (Qwen3.5 Text Encoder)

1. COMMA-FREE ATOMIC PHRASE CONTRACT (CRITICAL FOR CHARACTER CARDS)
- Character cards store `appearance`, `default_outfit`, `face_tags`, `eye_tags`, and `absolute_tags` as comma-delimited entries. The tag editor and appearance sync split strictly on top-level commas (`,`).
- Therefore, EVERY individual item in the array (or each comma-separated entry) MUST be a self-contained, COMMA-FREE concise English natural-language phrase describing one coherent visual zone or feature.
- Join modifiers inside one phrase using prepositions and conjunctions (`with`, `and`, `over`, `reaching to`, `trimmed with`, `paired with`) instead of internal commas.
- Never paste a multi-sentence, multi-comma paragraph as a single tag entry.

2. ZERO DANBOORU SHORTHAND, WEIGHTS, OR METADATA
- Omit subject/count tags (`1girl`, `1boy`, `1male`, `solo`, `multiple girls`) from `appearance` and `face_tags`; `gender_tag` stores those separately.
- No underscore-joined booru tags (`long_hair`, `blue_eyes`, `school_uniform`).
- No emphasis weights (`(tag:1.2)`, `[tag]`, `{tag}`) or outer parentheses around entire phrases.
- No quality/score/year/artist/copyright tags (`masterpiece`, `best quality`, `highres`, `absurdres`, `2024`).
- No character proper names or LoRA trigger words inside positive phrases; the server injects name/trigger metadata separately.

3. POSITIVE-ONLY LITERAL VISUALS (OMISSION-EQUALS-ABSENCE)
- MOSS draws whatever concrete nouns appear in positive fields. Never write negated, exclusion, or comparative diff phrasing (`no hat`, `without glasses`, `no wings`, `blush-free`, `not pleated`, `rather than centered`, `instead of black`).
- Express only the positive visible form. Put recurring unwanted artifacts in `character_negative` or `shared_character_negative`.

4. NO ART STYLE, VIBE, MOOD, OR FIGURATIVE COMPARISONS
- Drop style/medium/rendering words (`anime style`, `cel shading`, `glossy rendering`, `soft shading`, `digital illustration`, `line art`).
- Drop abstract mood/vibe/aura words and animal/object similes (`fox-like vibe`, `cat-like gaze`, `doll-like face`, `mysterious aura`, `ethereal presence`). Mentioning `fox-like` causes MOSS to render an actual fox; describe literal visible anatomy instead (e.g., `sharp upturned amber eyes`).

5. REUSABLE CARD PURITY (NO POSE, EXPRESSION, FRAMING, OR BACKGROUND)
- Keep cards neutral and reusable across every scene. Omit transient pose/action (`standing`, `sitting`, `walking`, `arms crossed`, `hand on hip`, `gripping`), facial expression (`smiling`, `smirk`, `angry`, `crying`, `blush`, `open mouth`, `winking`), camera/framing/gaze (`cowboy shot`, `full body`, `upper body`, `portrait`, `close-up`, `looking at viewer`, `from below`), and lighting/background (`simple background`, `white background`, `sunlight`, `dramatic lighting`, `outdoors`).

6. STRICT FIELD BOUNDARIES
- `appearance` (target 2-5 atomic phrases, <=420 chars total): Permanent biological/physical identity ONLY. Include hair color + explicit length + style + bangs (never omit hair length for human/humanoid characters; for two-tone/inner hair list outer color first), stature/build, and for female humanoid cards include one literal breast-size tier (`flat chest`, `small breasts`, `medium breasts`, `large breasts`, `huge breasts`, `gigantic breasts`). Include skin tone ONLY when distinctive/canonical. Include facial marks and species/nonhuman anatomy (ears, wings, tails, horns, fangs, halo). NEVER include clothing, headwear, eyewear, hair ribbons, jewelry, held props, occupation/uniform labels (`maid`, `military officer`), the verb `wearing`, or numeric heights (`174cm tall`).
- `default_outfit` (target 3-8 atomic phrases, <=900 chars total): Wearable clothing, headwear, eyewear, hair ribbons/hairpins, jewelry, footwear, and static physical design of signature held props ONLY. Always state concrete colors, materials, and vertical garment ending lengths (`short elbow-length mantle`, `mid-thigh pleated skirt`, `mid-calf dark brown lace-up boots`) to prevent length drift. For asymmetric items, pair anatomical side with viewer side assuming front view: character's LEFT = `(viewer's right)`, character's RIGHT = `(viewer's left)` (e.g., `a glossy red hair ribbon pinned on her left side (viewer's right)`). Keep static prop shape/color/motif only (no grip pose).
- `face_tags` (target 1-3 atomic phrases): Stable face-region features ONLY (repeat the exact hair color/length/bangs phrase from `appearance` verbatim so sync deduplicates cleanly, plus face shape, ears, glasses-free facial marks). NO `gender_tag`, NO eye color/pupils, NO clothing.
- `eye_tags` (target 1-2 atomic phrases): Fixed eye color, pupil shape, heterochromia, sclera, and lash style ONLY (e.g., `bright cerulean eyes with pale lower gradients and crisp dark lashes`).
- `absolute_tags` (optional 1-2 concise phrases): Always-keep signature traits that must never be dropped.
- `character_negative` / `shared_character_negative`: Concise excluded traits/artifacts (e.g., `twintails`, `glasses`, `extra hat`, `wrong hair color`). Used by DETAIL as omission constraints.

7. NON-HUMAN / ANIMAL / POKEMON CARDS
- Use `gender_tag: "animal"` or `"pokemon \\(creature\\)"` regardless of biological sex. Describe actual species anatomy, markings, and fur/feather/scale colors in `appearance` and `face_tags`; omit human stature or human hair-length wording. Leave `default_outfit` empty unless source-established clothing/accessories exist.

8. BEFORE / AFTER EXAMPLES
- Human hair: `long_hair, black_hair, colored_inner_hair, pink_hair, blunt_bangs` -> `long straight jet-black hair with bright pink inner hair and blunt bangs`
- Human build: `petite, flat_chest, pale_skin` -> `slender petite build with a flat chest and fair skin`
- Eyes: `yellow_eyes, slit_pupils` -> `sharp golden-yellow eyes with thin vertical slit pupils`
- Outfit (asymmetric): `navy_jacket, pleated_skirt, red_ribbon` -> `fitted dark navy cropped jacket with gold cuff buttons`, `mid-thigh dark navy pleated skirt with thin white hem trim`, `glossy red satin ribbon pinned to the left chest (viewer's right)`
- Prop (static): `wand, crystal` -> `short slender silver forearm-length wand topped with a translucent blue butterfly crystal`

9. MIGRATING OR FIXING EXISTING DANBOORU CARDS IN MOSS NATURAL MODE
- Do NOT bolt long MOSS natural-language phrases onto an uncleaned pile of fragmented or redundant Danbooru tags (e.g., keeping `red gem` alongside `gem`, `black choker` alongside `high neck collar`, or `black highleg leotard` alongside `highleg`) or leave contradicting tags (e.g., `garter straps` when the reference shows thigh bands only) behind.
- When fixing structural visual mismatches on a MOSS-active card, consolidate the edited field cleanly (using `set`, or removing every superseded, redundant, and conflicting fragment) into coherent, non-overlapping MOSS natural-language phrases that accurately cover every visible detail in the reference image.
"""

_MOSS_UNDERSCORE_TAG_RE = re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b")
_MOSS_WEIGHT_RE = re.compile(r"\([^()]*:\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*\)|\[[^\[\]]+\]|\{[^{}]+\}")
_MOSS_RAW_COUNT_RE = re.compile(r"\b(?:1girl|2girls|3girls|1boy|2boys|3boys|1male|1female|1other|solo|multiple girls|multiple boys)\b", re.IGNORECASE)
_MOSS_META_TAG_RE = re.compile(r"\b(?:masterpiece|best quality|highres|absurdres|newest|oldest|score_\d+|sfw|nsfw|safe|explicit|questionable|sensitive|watermark|signature)\b", re.IGNORECASE)
_MOSS_NEGATION_RE = re.compile(
    r"\b(?:no\s+(?:hat|cap|glasses|sunglasses|wings|horns|tail|ponytail|bangs|boots|shoes|socks|stockings|legwear|underwear|panties|bra|blush|ribbons|accessories|jacket|coat|skirt)|"
    r"without\s+\w+|instead of\s+\w+|rather than\s+\w+|blush-free|not visible|out of frame|cropped above)\b",
    re.IGNORECASE,
)
_MOSS_TRANSIENT_RE = re.compile(
    r"\b(?:cowboy shot|upper body|lower body|full body|close-up|bust shot|head-and-shoulders|looking at viewer|looking away|looking back|"
    r"from below|from above|from behind|standing|sitting|kneeling|lying|walking|running|smiling|smirk|frowning|crying|winking|angry|blush|open mouth|"
    r"simple background|white background|transparent background|sunlight|dramatic lighting|cinematic lighting|soft lighting)\b",
    re.IGNORECASE,
)
_MOSS_STYLE_VIBE_RE = re.compile(
    r"\b(?:anime style|manga style|cel shading|soft shading|gradient shading|digital illustration|oil painting|watercolor|line art|sketch|"
    r"pixel art|3d render|semi-realistic|chibi|pastel palette|muted colors|vibrant colors|"
    r"[a-z]+-like\s+(?:vibe|aura|gaze|energy|presence|feel|atmosphere)|mysterious atmosphere|dreamy vibe|cozy mood|ethereal aura)\b",
    re.IGNORECASE,
)
_MOSS_NUMERIC_HEIGHT_RE = re.compile(r"\b\d{2,3}\s*(?:cm|mm|in|inches)\b|\b\d'\s*\d{1,2}\"", re.IGNORECASE)
_MOSS_APPEARANCE_WEAR_RE = re.compile(
    r"\b(?:wearing|sunglasses|eyewear|peaked cap|military officer|military commander|hair ribbon|hair bow|hairpin|necklace|earrings|choker|bracelet|blazer|cardigan|sweater|skirt|trousers|boots|shoes|loafers|socks|pantyhose|thighhighs)\b",
    re.IGNORECASE,
)
_MOSS_LR_BODY_NOUNS = r"(?:arm|hand|shoulder|hip|thigh|leg|knee|foot|ankle|boot|side|cheek|chest|eye|ear|ribbon|bow|sleeve)"
_MOSS_LEFT_VIEWER_LEFT_RE = re.compile(
    rf"\bleft\s+(?:\w+\s+){{0,2}}{_MOSS_LR_BODY_NOUNS}\b(?:(?!\bright\b)[^.;,]){{0,24}}\(viewer'?s\s+left\)",
    re.IGNORECASE,
)
_MOSS_RIGHT_VIEWER_RIGHT_RE = re.compile(
    rf"\bright\s+(?:\w+\s+){{0,2}}{_MOSS_LR_BODY_NOUNS}\b(?:(?!\bleft\b)[^.;,]){{0,24}}\(viewer'?s\s+right\)",
    re.IGNORECASE,
)


def _get_active_moss_runtime_status() -> tuple[bool, str]:
    """Return (is_moss_active, moss_detail_prompt_mode) from live server config + active model preset."""
    try:
        import server as srv
        cfg = deepcopy(getattr(srv, "app_config", None) or {})
        cfg_file = getattr(srv, "CONFIG_FILE", None)
        if cfg_file:
            try:
                from illustration_model_presets import IllustrationModelPresets
                model_preset = IllustrationModelPresets(cfg_file).snapshot(workshop="illustration")
                if model_preset and isinstance(model_preset.get("config"), dict):
                    cfg.update(deepcopy(model_preset["config"]))
            except Exception:
                pass
        is_moss = bool(srv._is_active_illustration_moss(cfg))
        if not is_moss:
            return False, "tags"
        toggles = cfg.get("illustration_context_toggles") or {}
        from modes.moss_prompt_contract import normalize_moss_detail_prompt_mode
        mode = normalize_moss_detail_prompt_mode(toggles.get("moss_detail_prompt_mode"))
        return True, mode
    except Exception:
        return False, "tags"


def _coerce_phrase_items(value: Any) -> list[str]:
    """Coerce a draft field value into raw items without splitting internal commas of list entries."""
    if value is None:
        return []
    if isinstance(value, str):
        return _split_top_level_tags(value)
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if isinstance(item, dict):
                txt = str(item.get("tag") or "").strip()
            else:
                txt = str(item or "").strip()
            if txt:
                out.append(txt)
        return out
    return [str(value).strip()] if str(value).strip() else []


def _validate_moss_natural_tag_fields(fields: dict[str, Any]) -> list[str]:
    """Deterministically lint candidate MOSS natural-language character card entries."""
    warnings: list[str] = []
    seen: set[str] = set()

    def _warn(msg: str) -> None:
        if msg not in seen:
            seen.add(msg)
            warnings.append(msg)

    for fname in CARD_POSITIVE_TAG_FIELDS:
        if fname not in fields:
            continue
        raw_val = fields.get(fname)
        items = _coerce_phrase_items(raw_val)
        if not items:
            continue
        joined_len = sum(len(item) for item in items)
        if fname == "appearance" and joined_len > 480:
            _warn(f"{fname}: total length {joined_len} chars exceeds recommended ~420 char budget.")
        elif fname == "default_outfit" and joined_len > 1100:
            _warn(f"{fname}: total length {joined_len} chars exceeds recommended ~900 char budget.")
        for item in items:
            if "," in item:
                _warn(f"{fname}: entry contains an internal comma (will split in card editor): {item[:80]!r}")
            m = _MOSS_UNDERSCORE_TAG_RE.search(item)
            if m:
                _warn(f"{fname}: underscore booru tag {m.group(0)!r} found; convert to natural English.")
            if _MOSS_WEIGHT_RE.search(item):
                _warn(f"{fname}: weight/bracket syntax found in {item[:80]!r}; remove weights/brackets.")
            m = _MOSS_RAW_COUNT_RE.search(item)
            if m:
                _warn(f"{fname}: raw count/subject tag {m.group(0)!r} found; keep gender/count in gender_tag only.")
            m = _MOSS_META_TAG_RE.search(item)
            if m:
                _warn(f"{fname}: quality/rating/meta tag {m.group(0)!r} found; remove metadata tags.")
            m = _MOSS_NEGATION_RE.search(item)
            if m:
                _warn(f"{fname}: negation/comparative phrase {m.group(0)!r} found; use positive wording or move to character_negative.")
            m = _MOSS_TRANSIENT_RE.search(item)
            if m:
                _warn(f"{fname}: transient pose/expression/framing/lighting phrase {m.group(0)!r} found; keep card fields reusable.")
            m = _MOSS_STYLE_VIBE_RE.search(item)
            if m:
                _warn(f"{fname}: style/vibe/figurative phrase {m.group(0)!r} found; describe literal physical features only.")
            m = _MOSS_NUMERIC_HEIGHT_RE.search(item)
            if m:
                _warn(f"{fname}: numeric height {m.group(0)!r} found; use descriptive stature wording instead.")
            if fname == "appearance":
                m = _MOSS_APPEARANCE_WEAR_RE.search(item)
                if m:
                    _warn(f"appearance: wearable/occupation leak {m.group(0)!r} found; move clothing/accessories to default_outfit.")
            if _MOSS_LEFT_VIEWER_LEFT_RE.search(item):
                _warn(f"{fname}: front-view L/R mismatch in {item[:80]!r}; character's LEFT must pair with (viewer's right).")
            if _MOSS_RIGHT_VIEWER_RIGHT_RE.search(item):
                _warn(f"{fname}: front-view L/R mismatch in {item[:80]!r}; character's RIGHT must pair with (viewer's left).")
        normalized_items: list[tuple[str, str]] = [
            (item, re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s-]", " ", item.lower())).strip())
            for item in items
        ]
        flagged_short: set[str] = set()
        for idx, (short_raw, short_norm) in enumerate(normalized_items):
            if not short_norm or short_norm in flagged_short:
                continue
            if not (1 <= len(short_norm.split()) <= 3):
                continue
            pat = re.compile(rf"(?<![a-z0-9-]){re.escape(short_norm)}(?![a-z0-9-])")
            for jdx, (longer_raw, longer_norm) in enumerate(normalized_items):
                if idx == jdx or len(longer_norm) <= len(short_norm) or longer_norm == short_norm:
                    continue
                if pat.search(longer_norm):
                    flagged_short.add(short_norm)
                    _warn(f"{fname}: redundant short tag {short_raw!r} is already covered by {longer_raw!r}; remove the duplicate fragment.")
                    break
    return warnings


# ─── In-Memory Candidate Generation Helpers ──────────────────────────────

_TEST_FRAMING_SPECS: dict[str, dict[str, str]] = {
    "cowboy_shot": {
        "label": "카우보이 샷",
        "anima_camera": "solo, cowboy shot, looking at viewer",
        "moss_tag_camera": "cowboy shot, facing forward, looking at viewer",
        "moss_natural_camera": "Framed from the head down to the mid-thighs",
    },
    "full_body": {
        "label": "전신",
        "anima_camera": "solo, full body, standing, looking at viewer",
        "moss_tag_camera": "full body, standing, facing forward, looking at viewer",
        "moss_natural_camera": "Full-body view from head to toe standing straight",
    },
    "upper_body": {
        "label": "상반신",
        "anima_camera": "solo, upper body, looking at viewer",
        "moss_tag_camera": "upper body, facing forward, looking at viewer",
        "moss_natural_camera": "Framed from the head down to the waist",
    },
    "portrait": {
        "label": "얼굴·어깨",
        "anima_camera": "solo, portrait, looking at viewer",
        "moss_tag_camera": "portrait, head and shoulders, facing forward, looking at viewer",
        "moss_natural_camera": "Head-and-shoulders portrait",
    },
    "close_up": {
        "label": "얼굴 클로즈업",
        "anima_camera": "solo, close-up, face focus, looking at viewer",
        "moss_tag_camera": "close-up, face focus, looking at viewer",
        "moss_natural_camera": "Close-up focused on the face and eyes",
    },
}

_GENDER_SUBJECT_NOUNS: dict[str, str] = {
    "1girl": "The girl",
    "1boy": "The boy",
    "1male": "The man",
    "animal": "The animal",
    "1girl, furry": "The anthropomorphic female character",
    "1boy, furry": "The anthropomorphic male character",
    "futanari": "The character",
    "monster": "The monster",
    "monster girl": "The monster girl",
    "pokemon \\(creature\\)": "The Pokemon creature",
}


def _normalize_test_framing(raw: Any, gender_tag: str) -> str:
    val = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if val in _TEST_FRAMING_SPECS:
        return val
    if val in {"face", "face_focus", "headshot"}:
        return "close_up"
    if val in {"bust", "bust_shot"}:
        return "portrait"
    if val in {"waist_up", "medium"}:
        return "upper_body"
    if val in {"full", "standing"}:
        return "full_body"
    if gender_tag in {"animal", "pokemon \\(creature\\)"}:
        return "full_body"
    return "cowboy_shot"


def _prune_previews_dir(bot_name: str) -> None:
    pdir = _previews_dir(bot_name)
    if not pdir.is_dir():
        return
    files = []
    for entry in pdir.iterdir():
        if entry.is_file() and entry.suffix.lower() in {".webp", ".png", ".jpg"}:
            try:
                files.append((entry.stat().st_mtime, entry))
            except OSError:
                continue
    if len(files) <= MAX_SAVED_PREVIEWS_PER_BOT:
        return
    files.sort(key=lambda pair: pair[0])
    for _mtime, old_path in files[:-MAX_SAVED_PREVIEWS_PER_BOT]:
        try:
            old_path.unlink(missing_ok=True)
        except OSError:
            pass


def _find_preview_file(bot_name: str, preview_id: str) -> Path | None:
    clean_id = str(preview_id or "").strip()
    if not clean_id or not re.fullmatch(r"[A-Za-z0-9_-]{6,32}", clean_id):
        return None
    pdir = _previews_dir(bot_name)
    if not pdir.is_dir():
        return None
    for ext in (".webp", ".png", ".jpg"):
        candidate = (pdir / f"{clean_id}{ext}").resolve()
        try:
            candidate.relative_to(pdir.resolve())
        except ValueError:
            continue
        if candidate.is_file():
            return candidate
    return None


def _save_preview_webp(bot_name: str, preview_id: str, raw_bytes: bytes) -> Path:
    pdir = _previews_dir(bot_name)
    pdir.mkdir(parents=True, exist_ok=True)
    out_path = pdir / f"{preview_id}.webp"
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = img.convert("RGB")
        img.save(out_path, format="WEBP", quality=90, method=4)
    _prune_previews_dir(bot_name)
    return out_path


def _card_has_reference_assets(
    bot_name: str,
    canonical: str,
    profile_id: str,
    target_card: dict,
    *,
    is_primary: bool,
) -> bool:
    """Return True if the target card has a usable representative or face reference image on disk."""
    bm = _bot_mode_module()
    bot_root = Path(bm.BOT_DIR) / bot_name / canonical
    if not bot_root.is_dir():
        return False
    char_root = bot_root.resolve()
    for raw_name in (target_card.get("rep_images") or []):
        name = str(raw_name or "").strip()
        if not name or name in {".", ".."} or "/" in name or "\\" in name:
            continue
        candidate = (char_root / name).resolve()
        try:
            candidate.relative_to(char_root)
        except ValueError:
            continue
        if candidate.is_file():
            return True
    artifact_dir = char_root if is_primary else (char_root / "_visual_profiles" / profile_id)
    try:
        artifact_dir = artifact_dir.resolve()
        artifact_dir.relative_to(char_root)
    except ValueError:
        return False
    return (artifact_dir / "_face_image.webp").is_file()


def _prepare_candidate_character_card(
    bot_name: str,
    char_name: str,
    args: dict[str, Any],
) -> tuple[dict, dict, dict, str, str, str, dict[str, list[str]], str]:
    """Build in-memory render_root, descriptor_root, and render_bot with candidate tag overrides (zero disk writes)."""
    bm = _bot_mode_module()
    from modes.visual_profiles import (
        cards_to_character_profiles,
        character_profiles_to_cards,
        effective_character_cards,
        store_visual_cards,
    )

    data = bm._load_bot_data_readonly()
    bot = next((item for item in data.get("bots", []) if item.get("name") == bot_name), None)
    if bot is None:
        raise ValueError(f"봇을 찾을 수 없습니다: {bot_name}")
    ch = _find_character(bot, char_name)
    if ch is None:
        raise ValueError(f"캐릭터를 찾을 수 없습니다: {char_name}")
    canonical = str(ch["name"])

    lb_extra = bm._load_lb_extra(bot_name) or []
    if isinstance(lb_extra, dict) and "edited" in lb_extra:
        lb_extra = lb_extra.get("edited") or []
    extra_ch = next(
        (entry for entry in lb_extra
         if isinstance(entry, dict) and str(entry.get("name") or "").casefold() == canonical.casefold()),
        None,
    )
    cur_cards, _ = effective_character_cards(ch, extra_ch)
    char_doc = cards_to_character_profiles(canonical, deepcopy(cur_cards))
    p_idx, profile = _resolve_profile(char_doc["profiles"], args.get("profile_id") or args.get("profile_index"))
    profile_id = str(profile.get("id") or f"card_{p_idx + 1}")
    profile_label = str(profile.get("label") or f"카드 {p_idx + 1}")
    ro = dict(profile.get("render_overrides") or {})
    p0_ro = (char_doc["profiles"][0].get("render_overrides") or {}) if char_doc["profiles"] else {}

    old_gender = str(ro.get("gender_tag") or p0_ro.get("gender_tag") or "1girl").strip() or "1girl"
    new_gender = old_gender
    if "gender_tag" in args and args["gender_tag"] is not None:
        norm_g = bm.normalize_bot_gender_tag(args["gender_tag"])
        if norm_g is None:
            raise ValueError(f"허용되지 않는 성별 태그입니다: {args['gender_tag']!r}")
        new_gender = norm_g
    ro["gender_tag"] = new_gender

    known = [*(profile.get("appearance") or []), *(profile.get("default_outfit") or [])]
    old_face = _without_gender(_normalize_tag_list(ro.get("face_tags") or "", known), old_gender)
    old_eye = _normalize_tag_list(ro.get("eye_tags") or "", known)
    old_abs = _normalize_tag_list(ro.get("absolute_tags") or "", known)
    old_app = _without_gender(_normalize_tag_list(profile.get("appearance") or [], known), old_gender)
    old_outfit = _normalize_tag_list(profile.get("default_outfit") or [], known)
    old_neg = _normalize_tag_list(ro.get("character_negative") or "", known)
    old_shared_neg = _normalize_tag_list(ch.get("shared_character_negative") or "", known)

    overrides = args.get("overrides") if isinstance(args.get("overrides"), dict) else args
    new_face = _without_gender(_apply_tag_delta(old_face, overrides["face_tags"], known=known), new_gender) if "face_tags" in overrides else old_face
    new_eye = _apply_tag_delta(old_eye, overrides["eye_tags"], known=known) if "eye_tags" in overrides else old_eye
    new_abs = _apply_tag_delta(old_abs, overrides["absolute_tags"], known=known) if "absolute_tags" in overrides else old_abs
    new_app = _without_gender(_apply_tag_delta(old_app, overrides["appearance"], known=known), new_gender) if "appearance" in overrides else old_app
    new_outfit = _apply_tag_delta(old_outfit, overrides["default_outfit"], known=known) if "default_outfit" in overrides else old_outfit
    new_neg = _apply_tag_delta(old_neg, overrides["character_negative"], known=known) if "character_negative" in overrides else old_neg
    new_shared_neg = _apply_tag_delta(old_shared_neg, overrides["shared_character_negative"], known=known) if "shared_character_negative" in overrides else old_shared_neg

    prev_map = {
        "appearance": ", ".join(x["tag"] for x in old_app),
        "face_tags": ", ".join(x["tag"] for x in old_face),
        "eye_tags": ", ".join(x["tag"] for x in old_eye),
        "absolute_tags": ", ".join(x["tag"] for x in old_abs),
    }
    next_map = {
        "appearance": ", ".join(x["tag"] for x in new_app),
        "face_tags": ", ".join(x["tag"] for x in new_face),
        "eye_tags": ", ".join(x["tag"] for x in new_eye),
        "absolute_tags": ", ".join(x["tag"] for x in new_abs),
    }
    synced = _sync_character_appearance(next_map, prev_map)
    final_app_body = _without_gender(_normalize_tag_list(synced["appearance"], known), new_gender)

    profile["appearance"] = _normalize_tag_list([{"tag": new_gender}, *final_app_body], known)
    profile["default_outfit"] = new_outfit
    ro["face_tags"] = ", ".join(x["tag"] for x in new_face)
    ro["eye_tags"] = ", ".join(x["tag"] for x in new_eye)
    ro["absolute_tags"] = ", ".join(x["tag"] for x in new_abs)
    ro["character_negative"] = ", ".join(x["tag"] for x in new_neg)
    profile["render_overrides"] = ro

    # Keep all profiles in original order so default_visual_profile_id stays on card [1]
    # and _visual_profile_is_primary / _visual_profiles/{id} remain accurate for card [2]+.
    render_doc = deepcopy(char_doc)
    render_doc["profiles"][p_idx] = profile
    render_doc["default_visual_profile_id"] = render_doc["profiles"][0]["id"]
    fallback_gender = str(p0_ro.get("gender_tag") or new_gender or "1girl").strip() or "1girl"
    for idx, prof in enumerate(render_doc["profiles"]):
        prof_ro = dict(prof.get("render_overrides") or {})
        if not str(prof_ro.get("gender_tag") or "").strip():
            prof_ro["gender_tag"] = fallback_gender
            prof["render_overrides"] = prof_ro
            render_doc["profiles"][idx] = prof
    cards = character_profiles_to_cards(render_doc)
    render_root = deepcopy(ch)
    store_visual_cards(render_root, cards)
    if new_shared_neg:
        render_root["shared_character_negative"] = ", ".join(x["tag"] for x in new_shared_neg)
    else:
        render_root.pop("shared_character_negative", None)

    # character_image_descriptor reads visual_cards[0], so pass an isolated single-card view.
    descriptor_root = deepcopy(render_root)
    descriptor_root["visual_cards"] = [deepcopy(cards[p_idx])]

    render_bot = deepcopy(bot)
    render_bot["characters"] = [render_root]

    tested_fields = {
        "appearance": [x["tag"] for x in final_app_body],
        "default_outfit": [x["tag"] for x in new_outfit],
        "face_tags": [x["tag"] for x in new_face],
        "eye_tags": [x["tag"] for x in new_eye],
        "absolute_tags": [x["tag"] for x in new_abs],
        "character_negative": [x["tag"] for x in new_neg],
        "shared_character_negative": [x["tag"] for x in new_shared_neg],
    }
    return render_root, descriptor_root, render_bot, canonical, profile_id, profile_label, tested_fields, new_gender


def _detect_moss_natural_style(
    tested_fields: dict[str, list[str]],
    *,
    prompt_style: str,
    is_moss: bool,
    moss_detail_mode: str,
) -> str:
    if not is_moss:
        return "tags"
    req = str(prompt_style or "auto").strip().lower()
    if req in {"moss_natural", "natural"}:
        return "moss_natural"
    if req in {"tags", "danbooru"}:
        return "tags"
    if moss_detail_mode == "natural":
        return "moss_natural"
    for fname in ("appearance", "default_outfit", "face_tags", "eye_tags"):
        for item in tested_fields.get(fname) or []:
            if len(str(item).split()) >= 4:
                return "moss_natural"
    return "tags"


def _dedupe_phrases_preserve_order(phrases: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in phrases:
        cleaned = re.sub(r"\s+", " ", str(raw or "").strip().rstrip(".,;"))
        if not cleaned:
            continue
        key = _tag_identity_key(cleaned) or cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return out


def _build_test_character_prompt_payload(
    *,
    canonical: str,
    descriptor_root: dict,
    tested_fields: dict[str, list[str]],
    gender_tag: str,
    framing: str,
    extra_scene: str,
    is_moss: bool,
    effective_style: str,
    prompts: dict,
    toggles: dict,
) -> tuple[str, str, dict | None, str]:
    """Return (raw_positive, raw_negative, moss_layout_or_None, rendered_prompt_preview)."""
    from modes import illustration_context_pipeline as pipeline
    from modes.illust_prompt_builder import IllustPromptBuilder
    from modes.illustration_npc import character_image_descriptor

    spec = _TEST_FRAMING_SPECS[framing]
    clean_extra = str(extra_scene or "").strip().rstrip(".")
    card = (descriptor_root.get("visual_cards") or [{}])[0]
    name_tag = str(card.get("image_name_tag") or "").strip() if card.get("use_image_name_tag") is True else ""

    if is_moss:
        is_animal = gender_tag == "animal"
        is_pokemon = gender_tag == "pokemon \\(creature\\)"
        if effective_style == "moss_natural":
            if is_animal:
                headcount = "Only one animal appears in this scene."
            elif is_pokemon:
                headcount = "Only one creature appears in this scene."
            else:
                headcount = "Only one person appears in this scene."
            bg_phrase = (
                clean_extra
                if clean_extra
                else "a plain neutral light gray studio background under even flat lighting"
            )
            summary_caption = (
                f"{headcount} {spec['moss_natural_camera']}, facing forward and looking toward the viewer against {bg_phrase}."
            )
            appearance_phrases = _dedupe_phrases_preserve_order([
                *tested_fields.get("appearance", []),
                *tested_fields.get("face_tags", []),
                *tested_fields.get("eye_tags", []),
                *tested_fields.get("absolute_tags", []),
            ])
            outfit_phrases = _dedupe_phrases_preserve_order(tested_fields.get("default_outfit", []))
            subj = _GENDER_SUBJECT_NOUNS.get(gender_tag, "The character")
            sentences = []
            if appearance_phrases:
                sentences.append(f"{subj} has {', '.join(appearance_phrases)}.")
            else:
                sentences.append(f"{subj} stands facing forward.")
            if outfit_phrases:
                sentences.append(f"Outfit details: {', '.join(outfit_phrases)}.")
            item_caption = " ".join(sentences)
        else:
            headcount = (
                "Only one animal appears in this scene." if is_animal
                else "Only one creature appears in this scene." if is_pokemon
                else "Only one person appears in this scene."
            )
            bg_tags = clean_extra if clean_extra else "simple background, white background, even lighting"
            summary_caption = f"{headcount} {spec['moss_tag_camera']}, {bg_tags}."
            raw_parts = [
                gender_tag,
                *tested_fields.get("appearance", []),
                *tested_fields.get("default_outfit", []),
                *tested_fields.get("face_tags", []),
                *tested_fields.get("eye_tags", []),
                *tested_fields.get("absolute_tags", []),
            ]
            item_caption = IllustPromptBuilder.deduplicate_tag_string(", ".join(filter(None, raw_parts)))

        moss_layout = {
            "summary": {"caption": summary_caption},
            "items": [{"label": "character", "name": canonical, "caption": item_caption}],
        }
        # Raw [SETUP]/[CHAR] descriptor still keeps canonical name for LoRA/reference binding.
        # server.py runs apply_character_card_names on moss_layout, so do not prepend name_tag above.
        descriptor = character_image_descriptor(descriptor_root, emotion_tags=[], npc=True)
        descriptor["camera"] = spec["moss_tag_camera"]
        descriptor["scene"] = clean_extra or "simple background, even lighting"
        raw_pos, raw_neg = pipeline.build_raw_prompt(
            descriptor, "", prompts, {**toggles, "positive_note": "", "negative_note": ""},
        )
        preview_caption = f"{name_tag}, {item_caption}" if name_tag else item_caption
        preview_txt = f"[SUMMARY] {summary_caption}\n[CHARACTER: {canonical}] {preview_caption}"
        return raw_pos, raw_neg, moss_layout, preview_txt

    descriptor = character_image_descriptor(descriptor_root, emotion_tags=[], npc=True)
    if gender_tag == "animal":
        descriptor["camera"] = f"{spec['anima_camera']}, animal focus, no humans"
    elif gender_tag == "pokemon \\(creature\\)":
        descriptor["camera"] = f"{spec['anima_camera']}, pokemon focus, no humans"
    else:
        descriptor["camera"] = spec["anima_camera"]
    descriptor["scene"] = clean_extra or "simple background, even lighting"
    raw_pos, raw_neg = pipeline.build_raw_prompt(
        descriptor, "", prompts, {**toggles, "positive_note": "", "negative_note": ""},
    )
    preview_txt = f"[CAMERA] {descriptor['camera']}\n[SCENE] {descriptor['scene']}\n[CHARACTER: {canonical}] {descriptor['characters'][0]['positive']}"
    return raw_pos, raw_neg, None, preview_txt


def _clean_backup_name(raw_name: Any) -> str:
    """Sanitize a backup base name and reject path traversal."""
    name = str(raw_name or "").strip()
    if not name or "/" in name or "\\" in name or ".." in name or "\x00" in name:
        return ""
    if os.path.basename(name) != name:
        return ""
    for ext in (".webp", ".avif", ".png", ".jpg", ".jpeg"):
        if name.lower().endswith(ext):
            name = name[:-len(ext)]
            break
    return name


def _extract_backup_characters(info: dict) -> list[str]:
    """Collect deduplicated character names recorded on an illustration backup."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(raw: Any) -> None:
        name = str(raw or "").strip()
        if name and name not in seen:
            seen.add(name)
            out.append(name)

    if not isinstance(info, dict):
        return out
    final_res = info.get("llm_final_result")
    if isinstance(final_res, dict):
        for item in final_res.get("character_names") or []:
            _add(item)
        vis_res = final_res.get("visual_states")
        if isinstance(vis_res, dict):
            for key in vis_res.keys():
                _add(key)
    vis = info.get("illustration_visual_states")
    if isinstance(vis, dict):
        for key in vis.keys():
            _add(key)
    for item in info.get("moss_mask_chars") or []:
        _add(item)
    conv = info.get("conversion_info")
    if isinstance(conv, dict):
        for pos in conv.get("face_positions") or []:
            if isinstance(pos, dict):
                _add(pos.get("name"))
    for key in ("characters", "detected_characters"):
        for item in info.get(key) or []:
            _add(item)
    return out


def _read_backup_diagnostic(
    backup_name: Any,
    *,
    include_image: bool = False,
    include_full_prompts: bool = True,
    vision_fmt: str = "PNG",
) -> tuple[dict | None, dict | None]:
    """Read an illustration backup's metadata, prompts, and optional vision image."""
    base = _clean_backup_name(backup_name)
    if not base:
        return None, None
    import server as srv

    backup_dir = srv.find_backup_dir(base)
    if not backup_dir or not os.path.isdir(backup_dir):
        return None, None
    allowed_root = Path(backup_dir).resolve()

    def _safe_file(candidate: str) -> Path | None:
        if not candidate:
            return None
        try:
            resolved = Path(candidate).resolve()
            resolved.relative_to(allowed_root)
        except (OSError, ValueError):
            return None
        return resolved if resolved.is_file() else None

    img_path: Path | None = None
    img_ext = ""
    for ext in (".webp", ".avif", ".png"):
        found = _safe_file(srv.find_backup_file(base, ext))
        if found is not None:
            img_path = found
            img_ext = ext
            break

    info_path = _safe_file(srv.find_backup_file(base, "_info.json"))
    prompt_path = _safe_file(srv.find_backup_file(base, ".json")) or _safe_file(srv.find_backup_file(base, ".txt"))
    if img_path is None and info_path is None and prompt_path is None:
        return None, None

    info = srv._read_backup_info_for_scan(backup_dir, base) or {}
    mtime = 0.0
    file_size = 0
    for probe in (img_path, info_path, prompt_path):
        if probe is not None:
            try:
                st = probe.stat()
                mtime = st.st_mtime
                if probe == img_path:
                    file_size = st.st_size
                break
            except OSError:
                pass

    characters = _extract_backup_characters(info)
    visual_states_raw = (
        info.get("illustration_visual_states")
        or ((info.get("llm_final_result") or {}).get("visual_states") if isinstance(info.get("llm_final_result"), dict) else None)
        or {}
    )
    visual_states = {}
    if isinstance(visual_states_raw, dict):
        for char_key, st_val in visual_states_raw.items():
            if isinstance(st_val, dict):
                visual_states[str(char_key)] = str(st_val.get("visual_profile_id") or "")
            elif st_val:
                visual_states[str(char_key)] = str(st_val)

    raw_llm_output = ""
    final_res = info.get("llm_final_result")
    if isinstance(final_res, dict) and final_res.get("raw_positive"):
        raw_llm_output = str(final_res.get("raw_positive") or "")

    positive, negative = ("", "")
    if prompt_path is not None:
        positive, negative = srv._extract_prompts_from_backup(str(prompt_path))
        if not raw_llm_output and prompt_path.suffix.lower() == ".json":
            try:
                pdoc = json.loads(prompt_path.read_text(encoding="utf-8"))
                if isinstance(pdoc, dict):
                    raw_llm_output = str(pdoc.get("raw_prompt") or pdoc.get("llm_raw") or "")
            except Exception:
                pass

    enhanced_positive = ""
    if include_full_prompts:
        enh_path = _safe_file(srv.find_backup_file(base, "_enhanced.txt"))
        if enh_path is not None:
            try:
                enhanced_positive = enh_path.read_text(encoding="utf-8")
            except Exception:
                enhanced_positive = ""

    reference_used = False
    reference_mode = ""
    reference_pictures: list[dict[str, str]] = []
    submitted_path = _safe_file(srv.find_backup_file(base, "_submitted_prompt.json"))
    if submitted_path is not None:
        try:
            sdoc = json.loads(submitted_path.read_text(encoding="utf-8"))
        except Exception:
            sdoc = None
        if isinstance(sdoc, dict):
            if "moss" in sdoc and isinstance(sdoc.get("workflow"), dict):
                ref = sdoc["workflow"].get("reference")
                if isinstance(ref, dict) and ref.get("activate"):
                    reference_used = True
                    reference_mode = str(ref.get("mode") or "")
                    reference_pictures = [
                        {"name": str(p.get("name") or ""), "kind": str(p.get("kind") or "")}
                        for p in (ref.get("pictures") or [])
                        if isinstance(p, dict)
                    ]
            elif isinstance(sdoc.get("fields"), dict):
                fields = sdoc["fields"]
                sr_on = bool((fields.get("SNAPREF") or {}).get("enabled"))
                fid_on = bool(fields.get("FACE_ID_ACTIVATE"))
                reference_used = sr_on or fid_on
                reference_mode = "+".join(m for m, on in (("snapref", sr_on), ("face_id", fid_on)) if on)

    raw_limit = 4200 if include_full_prompts else 1600
    pos_limit = 4500 if include_full_prompts else 1500
    neg_limit = 1000 if include_full_prompts else 500

    quoted_base = quote(base, safe="")
    ver = f"?v=2-{mtime}-{file_size}" if mtime and file_size else ""
    thumb_ver = f"&v=1-{mtime}-{file_size}" if mtime and file_size else ""
    diagnostic: dict[str, Any] = {
        "backup_name": base,
        "bot_name": str(info.get("bot_name") or ""),
        "created_at": datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat() if mtime else "",
        "gen_method": str(info.get("gen_method") or info.get("provider_mode") or ""),
        "flow_run_id": str(info.get("illustration_flow_run_id") or ""),
        "characters": characters,
        "visual_states": visual_states,
        "reference_used": reference_used,
        "reference_mode": reference_mode,
        "raw_llm_output": raw_llm_output[:raw_limit],
        "positive": str(positive or "")[:pos_limit],
        "negative": str(negative or "")[:neg_limit],
        "thumbnail_url": f"/api/backup_poster/{quoted_base}?thumbnail=1{thumb_ver}",
        "image_url": f"/api/backup_image/{quote(base + img_ext, safe='')}{ver}" if img_ext else "",
    }
    if reference_pictures:
        diagnostic["reference_pictures"] = reference_pictures
    if enhanced_positive:
        diagnostic["enhanced_positive"] = enhanced_positive[:1500]

    vision_item = None
    if include_image and img_path is not None:
        poster_path = _safe_file(srv.find_backup_asset(base, os.path.join("_posters", f"{base}.webp")))
        candidates = [poster_path, img_path] if (img_ext == ".avif" and poster_path is not None) else [img_path, poster_path]
        for candidate in candidates:
            if candidate is None:
                continue
            try:
                b64, mime = _encode_image_file(candidate, fmt=vision_fmt)
                char_note = f" · characters: {', '.join(characters)}" if characters else ""
                vision_item = {
                    "b64": b64,
                    "mime": mime,
                    "label": f"Illustration backup: {base}{char_note}",
                }
                break
            except Exception:
                continue

    return diagnostic, vision_item


def _resolve_attached_backups(raw_backups: Any) -> list[dict]:
    """Validate and resolve user-selected backups for chat history display."""
    if not isinstance(raw_backups, list):
        return []
    resolved: list[dict] = []
    seen: set[str] = set()
    for item in raw_backups[:MAX_FOCUS_BACKUPS]:
        raw_name = item.get("name") if isinstance(item, dict) else item
        base = _clean_backup_name(raw_name)
        if not base or base in seen:
            continue
        seen.add(base)
        diag, _ = _read_backup_diagnostic(base, include_image=False, include_full_prompts=False)
        if diag is None:
            continue
        resolved.append({
            "name": diag["backup_name"],
            "thumbnail_url": diag["thumbnail_url"],
            "image_url": diag["image_url"] or diag["thumbnail_url"],
            "characters": diag["characters"],
            "bot_name": diag["bot_name"],
            "created_at": diag["created_at"],
        })
    return resolved


def _validate_uploaded_images(uploaded_files: list[tuple[str, bytes]]) -> list[tuple[str, str, bytes]]:
    if not uploaded_files:
        return []
    if len(uploaded_files) > MAX_UPLOAD_IMAGES:
        raise ValueError(f"이미지는 한 번에 최대 {MAX_UPLOAD_IMAGES}장까지 첨부할 수 있습니다.")
    validated = []
    total_bytes = 0
    for index, (filename, data) in enumerate(uploaded_files, start=1):
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise ValueError("비어 있는 이미지 파일은 첨부할 수 없습니다.")
        raw = bytes(data)
        if len(raw) > MAX_UPLOAD_IMAGE_BYTES:
            raise ValueError("이미지 한 장은 12MB를 넘을 수 없습니다.")
        total_bytes += len(raw)
        if total_bytes > MAX_UPLOAD_TOTAL_BYTES:
            raise ValueError("첨부한 이미지의 전체 크기는 36MB를 넘을 수 없습니다.")
        try:
            with Image.open(io.BytesIO(raw)) as opened:
                fmt = (opened.format or "").upper()
                if fmt not in UPLOAD_IMAGE_FORMATS:
                    raise ValueError("PNG, JPEG, WebP 이미지 파일을 선택하세요.")
                opened.load()
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("이미지 파일을 읽을 수 없습니다.") from exc
        ext = UPLOAD_IMAGE_FORMATS[fmt]
        clean_name = Path(str(filename or "").replace("\\", "/")).name.strip()[:200] or f"image-{index}{ext}"
        validated.append((clean_name, ext, raw))
    return validated


# ─── Matching Rules Diagnosis Engine (Reuses word_rules & IllustPromptBuilder) ─

def diagnose_matching_rules(bot_name: str, args: dict) -> dict:
    """Trace per-bot word rules and global POSITIVE rules against sample input."""
    bm = _bot_mode_module()
    from modes import word_rules as wr
    from modes.illust_prompt_builder import IllustPromptBuilder

    data = bm._load_bot_data_readonly()
    bot = next((item for item in data.get("bots", []) if item.get("name") == bot_name), None)
    if bot is None:
        raise ValueError(f"봇을 찾을 수 없습니다: {bot_name}")

    rules_doc = bm._load_word_replacements(bot_name)
    all_rules = wr.normalize_word_rules(rules_doc.get("rules", []))
    whitelist = list(data.get("positive_whitelist") or [])
    blacklist = list(data.get("positive_blacklist") or [])
    bot_char_names = [str(c.get("name") or "").strip() for c in bot.get("characters", []) if str(c.get("name") or "").strip()]
    canonical_map = {name.casefold(): name for name in bot_char_names}

    sample_prompt = str(args.get("sample_prompt") or "").strip()
    raw_prompt = str(args.get("raw_prompt") or "").strip()
    char_section = str(args.get("char_section") or "").strip()
    focus_rule_id = str(args.get("focus_rule_id") or "").strip()
    input_chars = [str(c).strip() for c in (args.get("character_names") or []) if str(c).strip()]
    detected_count = args.get("detected_character_count")
    if detected_count is None:
        detected_count = len(input_chars) if input_chars else None
    else:
        try:
            detected_count = int(detected_count)
        except (TypeError, ValueError):
            detected_count = None

    # 1. Character alias validation & trace
    alias_map = wr.build_character_alias_map(all_rules, bot_char_names)
    alias_diagnostics = []
    seen_alias_sources: dict[str, str] = {}
    for idx, rule in enumerate(all_rules):
        if (rule.get("type") or "replace").strip().lower() != "character_alias":
            continue
        source = str(rule.get("source") or "").strip()
        target = str(rule.get("target") or "").strip()
        enabled = bool(rule.get("enabled", True))
        reasons = []
        if not enabled:
            reasons.append("rule is disabled (enabled=false)")
        if not source or not target:
            reasons.append("source or target is empty")
        elif target.casefold() not in canonical_map:
            reasons.append(f"target character card {target!r} does not exist in bot")
        elif source.casefold() in canonical_map:
            reasons.append(f"source {source!r} collides with existing character card name")
        elif source.casefold() in seen_alias_sources:
            reasons.append(f"duplicate source already mapped to {seen_alias_sources[source.casefold()]!r}")
        else:
            seen_alias_sources[source.casefold()] = canonical_map[target.casefold()]
        alias_diagnostics.append({
            "index": idx + 1,
            "id": rule.get("id", ""),
            "source": source,
            "target": target,
            "active": enabled and not reasons,
            "reasons": reasons,
        })

    # 2. Step-by-step word rule trace
    target_text = raw_prompt or sample_prompt
    is_raw = bool(raw_prompt and wr._SECTION_MARKER_RE.search(raw_prompt))
    working_text = target_text
    rule_traces = []

    for idx, rule in enumerate(all_rules):
        rule_id = str(rule.get("id") or f"rule_{idx + 1}")
        rule_type = (rule.get("type") or "replace").strip().lower()
        enabled = rule.get("enabled", True) is not False
        single_only = rule.get("single_character_only") is True

        trace: dict[str, Any] = {
            "index": idx + 1,
            "id": rule_id,
            "type": rule_type,
            "type_label": WORD_RULE_TYPE_LABELS.get(rule_type, rule_type),
            "enabled": enabled,
            "single_character_only": single_only,
            "matched": False,
            "reason": "",
        }

        if focus_rule_id and rule_id != focus_rule_id and rule_type != "weight_clamp":
            # Still execute earlier rules so later state is accurate, but record full details anyway.
            pass

        if not enabled:
            trace["reason"] = "Rule is disabled (enabled=false)."
            rule_traces.append(trace)
            continue

        if single_only and detected_count != 1:
            trace["reason"] = (
                f"Skipped because single_character_only=true and detected_character_count={detected_count!r} (must be 1)."
            )
            rule_traces.append(trace)
            continue

        if rule_type == "character_alias":
            match_diag = next((d for d in alias_diagnostics if d["id"] == rule_id and d["index"] == idx + 1), None)
            if match_diag and not match_diag["active"]:
                trace["reason"] = "; ".join(match_diag["reasons"])
            else:
                src = str(rule.get("source") or "").strip()
                hit = any(c.casefold() == src.casefold() for c in input_chars)
                trace["matched"] = hit
                trace["reason"] = (
                    f"Mapped input character {src!r} -> {alias_map.get(src.casefold())!r}."
                    if hit else f"Valid alias ({src!r} -> {rule.get('target')!r}), not triggered by input character_names."
                )
            rule_traces.append(trace)
            continue

        if not working_text:
            trace["reason"] = "No sample_prompt or raw_prompt provided to test."
            rule_traces.append(trace)
            continue

        if rule_type == "weight_clamp":
            after = wr.apply_weight_clamp(working_text, [rule])
            trace["matched"] = after != working_text
            trace["reason"] = (
                f"Clamped explicit weights to ±{rule.get('clamp_value')}."
                if trace["matched"] else f"No explicit weights exceeded ±{rule.get('clamp_value')}."
            )
            working_text = after
            rule_traces.append(trace)
            continue

        if rule_type == "replace":
            source = str(rule.get("source") or "").strip()
            target = str(rule.get("target") or "").strip()
            if not source:
                trace["reason"] = "source is empty."
            else:
                if is_raw:
                    after, count = wr.apply_raw_prompt_rules(working_text, [rule])
                    matched = count > 0
                else:
                    after, count = wr.apply_replacement_rules(working_text, [rule])
                    matched = count > 0
                trace["matched"] = matched
                if matched:
                    trace["reason"] = f"Replaced {source!r} -> {target!r}."
                    working_text = after
                else:
                    if is_raw and re.search(re.escape(source), working_text, re.IGNORECASE):
                        trace["reason"] = (
                            f"Found {source!r} in RAW text, but outside replaceable sections "
                            "(only SETUP/CHAR/SUPPLEMENT/NAME and SPEAK speaker prefix before ':')."
                        )
                    else:
                        trace["reason"] = f"Substring {source!r} not found (case-insensitive)."
            rule_traces.append(trace)
            continue

        if rule_type == "remove":
            trigger = str(rule.get("trigger") or "").strip()
            pattern = str(rule.get("pattern") or "").strip()
            if not pattern:
                trace["reason"] = "pattern is empty."
            else:
                # Check exclude explicitly for clear explanation
                excluded_terms = []
                raw_exc = rule.get("exclude")
                terms = [raw_exc] if isinstance(raw_exc, str) else (list(raw_exc) if isinstance(raw_exc, list) else [])
                for t in terms:
                    cleaned = str(t or "").strip()
                    if cleaned and re.search(re.escape(cleaned), working_text, re.IGNORECASE):
                        excluded_terms.append(cleaned)
                if is_raw:
                    after, count = wr.apply_raw_prompt_rules(working_text, [rule])
                    matched = count > 0
                else:
                    after, matched = wr.apply_remove_rule(working_text, rule)
                trace["matched"] = matched
                if matched:
                    trace["reason"] = f"Removed segment(s) matching {pattern!r}."
                    working_text = after
                elif excluded_terms:
                    trace["reason"] = f"Suppressed by exclude term(s): {excluded_terms!r}."
                elif trigger and not re.search(re.escape(trigger), working_text, re.IGNORECASE):
                    trace["reason"] = f"Trigger {trigger!r} not found in text."
                else:
                    parts = pattern.split("*")
                    rx = re.compile(".*".join(re.escape(p) for p in parts), re.IGNORECASE)
                    segments = [s.strip() for s in re.split(r"[\r\n,]+", working_text) if s.strip()]
                    partial_hits = [s for s in segments if rx.search(s) and not rx.fullmatch(s)][:5]
                    if partial_hits:
                        trace["reason"] = (
                            f"Pattern {pattern!r} requires fullmatch on a comma-separated tag; "
                            f"near-miss segments: {partial_hits!r}."
                        )
                    else:
                        trace["reason"] = f"No comma-separated tag matched pattern {pattern!r} (or only trigger matched with remove_trigger=false)."
            rule_traces.append(trace)
            continue

        if rule_type == "weight":
            source = str(rule.get("source") or "").strip()
            remove_w = bool(rule.get("remove_weight", False))
            weight_val = str(rule.get("weight", "")).strip()
            if not source:
                trace["reason"] = "source is empty."
            elif not remove_w and not wr._WEIGHT_VALUE_RE.fullmatch(weight_val):
                trace["reason"] = f"weight {weight_val!r} is not a valid number."
            else:
                if is_raw:
                    after, count = wr.apply_raw_prompt_rules(working_text, [rule])
                    matched = count > 0
                else:
                    after, matched = wr.apply_weight_rule(working_text, rule)
                trace["matched"] = matched
                if matched:
                    trace["reason"] = f"Adjusted weight for {source!r}."
                    working_text = after
                else:
                    trace["reason"] = (
                        f"Exact comma-separated tag {source!r} not found (or already had target weight)."
                    )
            rule_traces.append(trace)
            continue

        if rule_type == "insert":
            word = str(rule.get("word") or rule.get("source") or "").strip()
            if not word:
                trace["reason"] = "word is empty."
            else:
                already = wr._word_present_in_region(working_text, word)
                trace["matched"] = not already
                trace["reason"] = (
                    f"Skipped because tag {word!r} is already present in prompt."
                    if already else f"Will insert {word!r} after quality tags during final prompt assembly."
                )
            rule_traces.append(trace)
            continue

        if rule_type in wr._CHAR_TAG_OVERRIDE_MAP:
            trigger = str(rule.get("trigger") or "").strip()
            field_key, action_kind, _label = wr._CHAR_TAG_OVERRIDE_MAP[rule_type]
            if not trigger:
                trace["reason"] = "trigger is empty."
            elif wr._is_excluded(working_text, rule):
                trace["reason"] = f"Suppressed by exclude list: {rule.get('exclude')!r}."
            elif not re.search(re.escape(trigger), working_text, re.IGNORECASE):
                trace["reason"] = f"Trigger {trigger!r} not found in prompt."
            else:
                trace["matched"] = True
                trace["reason"] = (
                    f"Triggered by {trigger!r}: overrides detected characters' {field_key} "
                    + ("to empty string." if action_kind == "remove" else f"to {rule.get('target', '')!r}.")
                )
            rule_traces.append(trace)
            continue

        trace["reason"] = f"Unknown rule type: {rule_type!r}"
        rule_traces.append(trace)

    # 3. POSITIVE whitelist/blacklist diagnosis
    positive_diagnosis = None
    pos_source = char_section or (sample_prompt if not is_raw else "")
    if pos_source:
        raw_tags = IllustPromptBuilder.deduplicate_tag_list(
            IllustPromptBuilder._split_top_level_tags(pos_source)
        )
        # Collect face/eye tags if character_names given
        face_eye_keys: set[str] = set()
        for cname in input_chars:
            ch = _find_character(bot, cname)
            if not ch:
                continue
            try:
                view = _get_character_card_view(bot_name, ch["name"], include_lore=False)
                p0 = (view.get("character", {}).get("profiles") or [{}])[0]
                ro = p0.get("render_overrides") or {}
                for field_val in (ro.get("gender_tag", ""), ro.get("face_tags", ""), ro.get("eye_tags", "")):
                    for t in IllustPromptBuilder._split_top_level_tags(str(field_val or "")):
                        k = IllustPromptBuilder._tag_identity_key(t)
                        if k:
                            face_eye_keys.add(k)
            except Exception:
                pass
        tag_results = []
        for tag in raw_tags:
            in_white = (not whitelist) or IllustPromptBuilder._match_tag_pattern(tag, whitelist)
            in_black = bool(blacklist) and IllustPromptBuilder._match_tag_pattern(tag, blacklist)
            in_face_eye = IllustPromptBuilder._tag_identity_key(tag) in face_eye_keys
            if not in_white:
                status, reason = "excluded", "did not match any positive_whitelist pattern"
            elif in_black:
                status, reason = "excluded", "matched positive_blacklist pattern"
            elif in_face_eye:
                status, reason = "excluded", "already covered by character face_tags / eye_tags / gender_tag"
            else:
                status, reason = "kept", "passed whitelist and blacklist"
            tag_results.append({"tag": tag, "status": status, "reason": reason})
        positive_diagnosis = {
            "whitelist_count": len(whitelist),
            "blacklist_count": len(blacklist),
            "kept_tags": [r["tag"] for r in tag_results if r["status"] == "kept"],
            "excluded_tags": [r for r in tag_results if r["status"] == "excluded"],
        }

    if focus_rule_id:
        focused = [r for r in rule_traces if r["id"] == focus_rule_id]
    else:
        focused = None

    return {
        "bot_name": bot_name,
        "detected_character_count": detected_count,
        "input_prompt": target_text[:2000],
        "transformed_prompt": working_text[:2000],
        "prompt_changed": working_text != target_text,
        "alias_map": alias_map,
        "alias_diagnostics": alias_diagnostics,
        "rule_traces": rule_traces,
        "focused_rule": focused,
        "positive_rules_diagnosis": positive_diagnosis,
    }


# ─── Skills Execution ────────────────────────────────────────────────────

def _execute_skill(
    bot_mode_obj,
    bot_name: str,
    tool_name: str,
    args: dict,
    *,
    vision_queue: list[dict],
    vision_fmt: str = "PNG",
    tag_mode: str = "auto",
) -> tuple[dict, str]:
    """Execute one read-only / diagnostic helper skill. Returns (result_dict, short_summary)."""
    bm = _bot_mode_module()
    from modes.bot_archives import BotArchiveStore
    from modes.character_lore import get_character_lore, load_bot_character_lore_readonly

    args = args if isinstance(args, dict) else {}

    if tool_name == "list_characters":
        _data, bot = _load_bot_context(bot_mode_obj, bot_name)
        lore_store = load_bot_character_lore_readonly(bot_name, storage=bm._THIS_STORAGE)
        lb_extra = bm._load_lb_extra(bot_name) or []
        if isinstance(lb_extra, dict) and "edited" in lb_extra:
            lb_extra = lb_extra.get("edited") or []
        extra_by_cf = {
            str(e.get("name") or "").casefold(): e
            for e in lb_extra if isinstance(e, dict)
        }
        status_filter = str(args.get("filter") or "").strip().lower()
        items = []
        for ch in bot.get("characters", []):
            cname = str(ch.get("name") or "")
            card_view = bm._character_card_data(ch, extra_by_cf.get(cname.casefold()), include_lore=False, bot_name=bot_name)
            char_obj = card_view.get("character") or {}
            profiles = char_obj.get("profiles") or []
            lore_entries = get_character_lore(bot_name, ch, storage=bm._THIS_STORAGE, store=lore_store)
            p_summaries = []
            for idx, p in enumerate(profiles):
                ro = p.get("render_overrides") or {}
                p_summaries.append({
                    "index": idx + 1,
                    "id": p.get("id", ""),
                    "label": p.get("label", ""),
                    "gender_tag": ro.get("gender_tag") or "1girl",
                    "rep_count": len(ro.get("rep_images") or []),
                    "appearance_count": len(p.get("appearance") or []),
                    "outfit_count": len(p.get("default_outfit") or []),
                    "has_face_tags": bool(str(ro.get("face_tags") or "").strip()),
                    "has_eye_tags": bool(str(ro.get("eye_tags") or "").strip()),
                    "has_selection_guide": bool(str(p.get("selection_guide") or "").strip()),
                    "aliases_count": len(p.get("aliases") or []),
                })
            entry = {
                "name": cname,
                "profile_count": len(profiles),
                "lore_count": len(lore_entries),
                "has_shared_negative": bool(str(char_obj.get("shared_character_negative") or "").strip()),
                "npc_generated": ch.get("npc_generated") is True,
                "lb_extra_batch_locked": bool(ch.get("lb_extra_batch_locked", False)),
                "profiles": p_summaries,
            }
            if status_filter == "no_lore" and entry["lore_count"] > 0:
                continue
            if status_filter == "no_appearance" and all(p["appearance_count"] > 0 for p in p_summaries):
                continue
            if status_filter == "no_face" and all(p["has_face_tags"] for p in p_summaries):
                continue
            if status_filter == "no_guide" and all(p["has_selection_guide"] for p in p_summaries):
                continue
            items.append(entry)
        return {"bot_name": bot_name, "count": len(items), "characters": items}, f"캐릭터 {len(items)}명 현황 조회"

    if tool_name == "search_character_cards":
        res = _search_character_cards(bot_name, args)
        total_scanned = res["total_cards_scanned"]
        matched_cards = res["total_matched_cards"]
        matched_chars = res["total_matched_characters"]
        q_note = str(args.get("query") or "").strip()
        if not q_note:
            tag_terms = _coerce_string_list(
                args.get("tags") if "tags" in args else (args.get("all_tags") or args.get("tag")),
                split_commas=True,
            )
            q_note = ", ".join(tag_terms[:3]) + ("…" if len(tag_terms) > 3 else "")
        prefix = f"({q_note}) " if q_note else ""
        summary = f"{prefix}전체 {total_scanned}개 카드 중 {matched_cards}개 일치 (캐릭터 {matched_chars}명)"
        return res, summary

    if tool_name == "get_character_cards":
        names = args.get("characters") or args.get("character") or []
        if isinstance(names, str):
            names = [names]
        names = [str(n).strip() for n in names if str(n).strip()][:8]
        if not names:
            raise ValueError("조회할 캐릭터 이름(characters)을 지정하세요.")
        results = []
        for cname in names:
            view = _get_character_card_view(bot_name, cname, include_lore=False)
            char_obj = view["character"]
            canonical = char_obj["name"]
            char_dir = os.path.join(bm.BOT_DIR, bot_name, canonical)
            enriched_profiles = []
            for idx, p in enumerate(char_obj.get("profiles") or []):
                ro = p.get("render_overrides") or {}
                rep_images = list(ro.get("rep_images") or [])
                rep_prompts = {}
                for fname in rep_images[:3]:
                    prompt_txt = _read_image_prompt(char_dir, fname)
                    if prompt_txt:
                        rep_prompts[fname] = prompt_txt
                face_prompt = ""
                has_face_image = False
                try:
                    artifact_dir = bm.bot_visual_artifact_dir(bot_name, canonical, p.get("id", ""))
                    if os.path.isfile(os.path.join(artifact_dir, "_face_image.webp")):
                        has_face_image = True
                        face_prompt = _read_image_prompt(artifact_dir, "_face_image.webp")
                except Exception:
                    pass
                enriched_profiles.append({
                    "index": idx + 1,
                    "id": p.get("id", ""),
                    "label": p.get("label", ""),
                    "aliases": list(p.get("aliases") or []),
                    "selection_guide": p.get("selection_guide") or "",
                    "visual_context": p.get("visual_context") or "",
                    "gender_tag": ro.get("gender_tag") or "1girl",
                    "appearance": [item["tag"] for item in (p.get("appearance") or []) if isinstance(item, dict) and item.get("tag")],
                    "default_outfit": [item["tag"] for item in (p.get("default_outfit") or []) if isinstance(item, dict) and item.get("tag")],
                    "face_tags": ro.get("face_tags") or "",
                    "eye_tags": ro.get("eye_tags") or "",
                    "absolute_tags": ro.get("absolute_tags") or "",
                    "character_negative": ro.get("character_negative") or "",
                    "rep_images": rep_images,
                    "rep_image_prompts": rep_prompts,
                    "has_face_image": has_face_image,
                    "face_image_prompt": face_prompt,
                })
            results.append({
                "name": canonical,
                "shared_character_negative": char_obj.get("shared_character_negative") or "",
                "imported_lore_count": char_obj.get("imported_lore_count", 0),
                "profiles": enriched_profiles,
            })
        return {"characters": results}, f"{', '.join(r['name'] for r in results)} 카드 상세 조회"

    if tool_name == "inspect_character_images":
        char_name = str(args.get("character") or "").strip()
        if not char_name:
            raise ValueError("이미지를 볼 캐릭터 이름(character)이 필요합니다.")
        view = _get_character_card_view(bot_name, char_name, include_lore=False)
        char_obj = view["character"]
        canonical = char_obj["name"]
        p_idx, profile = _resolve_profile(char_obj.get("profiles") or [], args.get("profile_id") or args.get("profile_index"))
        which = str(args.get("which") or "both").strip().lower()
        max_images = max(1, min(4, int(args.get("max_images") or 3)))
        char_dir = Path(bm.BOT_DIR) / bot_name / canonical
        loaded = []

        if which in {"rep", "both"}:
            for rep_i, fname in enumerate((profile.get("render_overrides") or {}).get("rep_images") or []):
                if len(loaded) >= max_images:
                    break
                if "/" in fname or "\\" in fname or ".." in fname:
                    continue
                img_path = (char_dir / fname).resolve()
                try:
                    img_path.relative_to(char_dir.resolve())
                except ValueError:
                    continue
                if img_path.is_file():
                    b64, mime = _encode_image_file(img_path, fmt=vision_fmt)
                    label = f"{canonical} · {profile.get('label')} · 대표 이미지 {rep_i + 1} ({fname})"
                    vision_queue.append({"b64": b64, "mime": mime, "label": label})
                    loaded.append({
                        "kind": "rep",
                        "filename": fname,
                        "label": label,
                        "saved_prompt": _read_image_prompt(str(char_dir), fname),
                    })

        if which in {"face", "both"} and len(loaded) < max_images:
            try:
                artifact_dir = Path(bm.bot_visual_artifact_dir(bot_name, canonical, profile.get("id", "")))
                face_path = artifact_dir / "_face_image.webp"
                if face_path.is_file():
                    b64, mime = _encode_image_file(face_path, fmt=vision_fmt)
                    label = f"{canonical} · {profile.get('label')} · 얼굴 이미지"
                    vision_queue.append({"b64": b64, "mime": mime, "label": label})
                    loaded.append({
                        "kind": "face",
                        "filename": "_face_image.webp",
                        "label": label,
                        "saved_prompt": _read_image_prompt(str(artifact_dir), "_face_image.webp"),
                    })
            except Exception:
                pass

        if not loaded:
            return {
                "character": canonical,
                "profile_id": profile.get("id"),
                "loaded_count": 0,
                "note": "No representative or face images found for this profile.",
            }, f"{canonical} ({profile.get('label')}) 이미지 없음"
        return {
            "character": canonical,
            "profile_id": profile.get("id"),
            "profile_index": p_idx + 1,
            "loaded_count": len(loaded),
            "images": loaded,
            "note": "These images are attached directly to your next reasoning turn in the exact order listed.",
        }, f"{canonical} ({profile.get('label')}) 이미지 {len(loaded)}장 열람"

    if tool_name == "list_lore_status":
        _data, bot = _load_bot_context(bot_mode_obj, bot_name)
        store = BotArchiveStore(Path(bm.BOT_DIR) / bot_name)
        archives = store.list()
        lore_store = load_bot_character_lore_readonly(bot_name, storage=bm._THIS_STORAGE)
        char_status = []
        linked_ids: set[tuple[str, str]] = set()
        for ch in bot.get("characters", []):
            entries = get_character_lore(bot_name, ch, storage=bm._THIS_STORAGE, store=lore_store)
            for e in entries:
                linked_ids.add((e["source"], e["entry_id"]))
            char_status.append({
                "character": ch["name"],
                "lore_count": len(entries),
                "entries": [
                    {
                        "source": e["source"],
                        "entry_id": e["entry_id"],
                        "title": e["title"],
                        "keys": e["keys"],
                        "enabled": e["enabled"],
                        "content_chars": len(e.get("content") or ""),
                    }
                    for e in entries
                ],
            })
        archive_summaries = []
        total_archive_entries = 0
        unlinked_archive_entries = 0
        for arc in archives:
            arc_entries = arc.get("lore_entries") or []
            total_archive_entries += len(arc_entries)
            unlinked = sum(1 for e in arc_entries if (e["source"], e["entry_id"]) not in linked_ids)
            unlinked_archive_entries += unlinked
            archive_summaries.append({
                "id": arc.get("id"),
                "filename": arc.get("filename"),
                "kind": arc.get("kind"),
                "entry_count": len(arc_entries),
                "unlinked_count": unlinked,
            })
        return {
            "archives": archive_summaries,
            "total_archive_entries": total_archive_entries,
            "unlinked_archive_entries": unlinked_archive_entries,
            "characters": char_status,
        }, f"아카이브 {len(archives)}개 · 로어북 {total_archive_entries}개 현황 조회"

    if tool_name == "search_lore":
        _data, bot = _load_bot_context(bot_mode_obj, bot_name)
        store = BotArchiveStore(Path(bm.BOT_DIR) / bot_name)
        archives = store.list()
        lore_store = load_bot_character_lore_readonly(bot_name, storage=bm._THIS_STORAGE)
        query_str = str(args.get("query") or "").strip().lower()
        unlinked_only = bool(args.get("unlinked_only", False))
        limit = max(1, min(40, int(args.get("limit") or 20)))

        linked_map: dict[tuple[str, str], list[str]] = {}
        all_entries: dict[tuple[str, str], dict] = {}
        for arc in archives:
            for e in arc.get("lore_entries") or []:
                all_entries[(e["source"], e["entry_id"])] = e
        for ch in bot.get("characters", []):
            for e in get_character_lore(bot_name, ch, storage=bm._THIS_STORAGE, store=lore_store):
                key = (e["source"], e["entry_id"])
                linked_map.setdefault(key, []).append(ch["name"])
                if key not in all_entries:
                    all_entries[key] = e

        matches = []
        for key, e in all_entries.items():
            linked = linked_map.get(key, [])
            if unlinked_only and linked:
                continue
            haystack = " ".join([
                str(e.get("title") or ""),
                " ".join(e.get("keys") or []),
                " ".join(e.get("secondary_keys") or []),
                str(e.get("content") or ""),
                str(e.get("source") or ""),
            ]).lower()
            if query_str and query_str not in haystack:
                continue
            content = str(e.get("content") or "")
            snippet = content[:220] + ("…" if len(content) > 220 else "")
            if query_str and query_str in content.lower():
                pos = content.lower().index(query_str)
                start = max(0, pos - 80)
                end = min(len(content), pos + len(query_str) + 140)
                snippet = ("…" if start > 0 else "") + content[start:end] + ("…" if end < len(content) else "")
            matches.append({
                "source": e["source"],
                "entry_id": e["entry_id"],
                "title": e["title"],
                "keys": e.get("keys") or [],
                "secondary_keys": e.get("secondary_keys") or [],
                "linked_characters": linked,
                "content_chars": len(content),
                "snippet": snippet,
            })
            if len(matches) >= limit:
                break
        label = f"로어북 검색 ({query_str or '전체'}) · {len(matches)}건"
        return {"count": len(matches), "entries": matches}, label

    if tool_name == "get_lore_entries":
        _data, bot = _load_bot_context(bot_mode_obj, bot_name)
        store = BotArchiveStore(Path(bm.BOT_DIR) / bot_name)
        archives = store.list()
        lore_store = load_bot_character_lore_readonly(bot_name, storage=bm._THIS_STORAGE)
        archive_map = {
            (e["source"], e["entry_id"]): e
            for arc in archives for e in (arc.get("lore_entries") or [])
        }
        char_name = str(args.get("character") or "").strip()
        refs = args.get("entries") or []
        max_chars = max(1000, min(16000, int(args.get("max_content_chars") or 5000)))
        out = []

        if char_name:
            ch = _find_character(bot, char_name)
            if ch is None:
                raise ValueError(f"캐릭터를 찾을 수 없습니다: {char_name}")
            for e in get_character_lore(bot_name, ch, storage=bm._THIS_STORAGE, store=lore_store):
                content = str(e.get("content") or "")
                out.append({
                    **e,
                    "content": content[:max_chars],
                    "truncated": len(content) > max_chars,
                })
        elif isinstance(refs, list) and refs:
            char_entry_map: dict[tuple[str, str], dict] = {}
            for ch in bot.get("characters", []):
                for e in get_character_lore(bot_name, ch, storage=bm._THIS_STORAGE, store=lore_store):
                    char_entry_map[(e["source"], e["entry_id"])] = e
            for ref in refs[:12]:
                if not isinstance(ref, dict):
                    continue
                src = str(ref.get("source") or "").strip()
                eid = str(ref.get("entry_id") or "").strip()
                e = char_entry_map.get((src, eid)) or archive_map.get((src, eid))
                if not e and eid:
                    e = next((v for (s, i), v in {**archive_map, **char_entry_map}.items() if i == eid), None)
                if e:
                    content = str(e.get("content") or "")
                    out.append({
                        **e,
                        "content": content[:max_chars],
                        "truncated": len(content) > max_chars,
                    })
        else:
            raise ValueError("character 또는 entries 목록을 지정하세요.")
        return {"count": len(out), "entries": out}, f"로어북 본문 {len(out)}건 읽기"

    if tool_name == "search_danbooru_tags":
        from modes.autocomplete_service import search_tags
        query_str = str(args.get("query") or "").strip()
        if not query_str:
            raise ValueError("검색어(query)를 입력하세요.")
        limit = max(1, min(30, int(args.get("limit") or 15)))
        rows = search_tags(query_str, limit=limit)
        enriched = []
        for row in rows:
            name = str(row.get("name") or "")
            sub, desc = _tag_dict_info(name)
            enriched.append({
                "tag": name,
                "subcategory": sub,
                "description": row.get("description") or desc,
            })
        return {"query": query_str, "count": len(enriched), "tags": enriched}, f"태그 사전 검색 ({query_str}) · {len(enriched)}건"

    if tool_name == "get_matching_rules":
        data, _bot = _load_bot_context(bot_mode_obj, bot_name)
        word_rules_doc = bm._load_word_replacements(bot_name)
        return {
            "bot_name": bot_name,
            "word_rules": word_rules_doc.get("rules", []),
            "positive_rules": {
                "scope": "global (all bots)",
                "positive_whitelist": list(data.get("positive_whitelist") or []),
                "positive_blacklist": list(data.get("positive_blacklist") or []),
            },
        }, f"매칭 기반 규칙 조회 ({len(word_rules_doc.get('rules', []))}개)"

    if tool_name == "diagnose_matching_rules":
        res = diagnose_matching_rules(bot_name, args)
        matched_count = sum(1 for t in res["rule_traces"] if t["matched"])
        return res, f"매칭 규칙 시뮬레이션 · {matched_count}/{len(res['rule_traces'])}개 발동"

    if tool_name == "list_recent_generations":
        limit = max(1, min(12, int(args.get("limit") or 6)))
        flow_run_id = str(args.get("flow_run_id") or "").strip()
        import server as srv
        backup_dir = srv.get_backup_base_dir("")
        recent_sessions = []
        try:
            for run in srv.illustration_flow.history(workshop="illustration")[:8]:
                bnames = list(run.get("backup_names") or [])
                if not bnames:
                    continue
                recent_sessions.append({
                    "id": run.get("id") or "",
                    "group_label": run.get("group_label") or "",
                    "label": run.get("label") or "",
                    "status": run.get("status") or "",
                    "backup_count": len(bnames),
                    "backup_names": bnames[:12],
                })
        except Exception:
            pass

        ordered_names: list[str] = []
        if flow_run_id:
            try:
                run = srv.illustration_flow.find_run(flow_run_id)
                if run:
                    ordered_names = list(reversed(list(run.get("backup_names") or [])))
            except Exception:
                ordered_names = []
        else:
            cache = srv._ensure_backup_filter_cache(backup_dir)
            name_to_bot = cache.get("name_to_bot") or {}
            all_files = []
            if os.path.isdir(backup_dir):
                with os.scandir(backup_dir) as it:
                    for entry in it:
                        if not entry.is_file():
                            continue
                        ext = os.path.splitext(entry.name)[1].lower()
                        if ext not in {".webp", ".avif"}:
                            continue
                        try:
                            all_files.append((entry.stat().st_mtime, os.path.splitext(entry.name)[0]))
                        except OSError:
                            continue
            all_files.sort(reverse=True)
            scanned_uncached = 0
            for _mtime, base in all_files:
                if len(ordered_names) >= limit:
                    break
                if base in name_to_bot:
                    if name_to_bot[base] == bot_name:
                        ordered_names.append(base)
                elif scanned_uncached < 80:
                    scanned_uncached += 1
                    info = srv._read_backup_info_for_scan(backup_dir, base) or {}
                    if str(info.get("bot_name") or "") == bot_name:
                        ordered_names.append(base)

        items = []
        for base in ordered_names[:limit]:
            diag, _ = _read_backup_diagnostic(base, include_image=False, include_full_prompts=False)
            if diag is None:
                continue
            items.append({
                "backup_name": diag["backup_name"],
                "bot_name": diag["bot_name"],
                "created_at": diag["created_at"],
                "gen_method": diag["gen_method"],
                "flow_run_id": diag["flow_run_id"],
                "characters": diag["characters"],
                "visual_states": diag["visual_states"],
                "raw_llm_output": diag["raw_llm_output"],
                "positive_snippet": diag["positive"],
                "negative_snippet": diag["negative"],
            })
        return {
            "bot_name": bot_name,
            "flow_run_id": flow_run_id,
            "count": len(items),
            "recent_sessions": recent_sessions,
            "generations": items,
        }, f"최근 삽화 백업 {len(items)}건 조회"

    if tool_name == "inspect_backup":
        raw_names = args.get("backup_names")
        if isinstance(raw_names, str):
            names_list = [raw_names]
        elif isinstance(raw_names, list):
            names_list = list(raw_names)
        else:
            single = args.get("backup_name")
            names_list = [single] if single else []
        if not names_list:
            raise ValueError("열람할 백업 이름(backup_names)이 필요합니다.")
        include_image = bool(args.get("include_image", True))
        inspected = []
        loaded_images = 0
        for raw_name in names_list[:4]:
            diag, vis = _read_backup_diagnostic(
                raw_name,
                include_image=include_image,
                include_full_prompts=True,
                vision_fmt=vision_fmt,
            )
            if diag is None:
                inspected.append({"backup_name": str(raw_name), "found": False})
                continue
            has_img = False
            if vis is not None:
                vision_queue.append(vis)
                loaded_images += 1
                has_img = True
            inspected.append({
                "found": True,
                "backup_name": diag["backup_name"],
                "bot_name": diag["bot_name"],
                "created_at": diag["created_at"],
                "gen_method": diag["gen_method"],
                "flow_run_id": diag["flow_run_id"],
                "characters": diag["characters"],
                "visual_states": diag["visual_states"],
                "raw_llm_output": diag["raw_llm_output"],
                "positive": diag["positive"],
                "negative": diag["negative"],
                "enhanced_positive": diag.get("enhanced_positive", ""),
                "image_attached": has_img,
            })
        return {
            "count": len(inspected),
            "loaded_images": loaded_images,
            "backups": inspected,
            "note": (
                "Loaded backup images are attached directly to your next reasoning turn in the exact order listed."
                if loaded_images
                else "Text diagnostics loaded without image attachments."
            ),
        }, f"삽화 백업 {len(inspected)}건 열람" + (f" (이미지 {loaded_images}장)" if loaded_images else "")

    if tool_name == "get_bot_instructions":
        data, bot = _load_bot_context(bot_mode_obj, bot_name)
        asset_instruction = str(bot.get("asset_output_instruction") or "")
        preset_name = str(bot.get("system_prompt_preset") or "")
        preset_scope = str(bot.get("preset_scope") or "local")
        local_presets = data.get("system_prompt_presets") or {}
        sys_text = ""
        if preset_scope == "local" and preset_name in local_presets:
            sys_text = str(local_presets.get(preset_name) or "")
        from modes.illustration_prompt_builders import resolve_bot_secondary_settings
        secondary = resolve_bot_secondary_settings(bot)
        return {
            "bot_name": bot_name,
            "bot_type": secondary["bot_type"],
            "secondary_mode": secondary["secondary_mode"],
            "secondary_work_title": secondary["secondary_work_title"],
            "secondary_crossover_works": secondary["secondary_crossover_works"],
            "secondary_crossover_background": secondary["secondary_crossover_background"],
            "genre": secondary["genre"],
            "genre_work_title": secondary["secondary_work_title"],
            "system_prompt_preset": preset_name,
            "system_prompt_scope": preset_scope,
            "system_prompt_text": sys_text[:4000],
            "asset_output_instruction": asset_instruction[:4000],
        }, "봇 지침 참고 조회"

    if tool_name == "get_tracked_states":
        from modes import illustration_chat_history

        _data, bot = _load_bot_context(bot_mode_obj, bot_name)
        raw_chars = args.get("characters") if "characters" in args else args.get("character")
        if isinstance(raw_chars, str):
            filter_chars = [raw_chars.strip()] if raw_chars.strip() else []
        elif isinstance(raw_chars, list):
            filter_chars = [str(c).strip() for c in raw_chars if str(c).strip()]
        else:
            filter_chars = []
        filter_cf = {c.casefold() for c in filter_chars}
        requested_hid = str(args.get("history_id") or "").strip()
        limit = max(1, min(15, int(args.get("limit") or 5)))

        if requested_hid:
            raw_histories = [_resolve_tracked_history(bot_name, "", requested_hid)]
        else:
            raw_histories = illustration_chat_history.list_bot_recent_character_states(
                bot_name,
                workshop="illustration",
                limit=limit,
            )

        profile_labels_cache: dict[str, dict[str, str]] = {}

        def _profile_labels_for(char_name: str) -> dict[str, str]:
            key = char_name.casefold()
            if key in profile_labels_cache:
                return profile_labels_cache[key]
            mapping: dict[str, str] = {}
            ch = _find_character(bot, char_name)
            if ch is not None:
                try:
                    view = _get_character_card_view(bot_name, ch["name"], include_lore=False)
                    for p in (view.get("character") or {}).get("profiles") or []:
                        pid = str(p.get("id") or "").strip()
                        if pid:
                            mapping[pid] = str(p.get("label") or pid)
                except Exception:
                    pass
            profile_labels_cache[key] = mapping
            return mapping

        def _summarize_side(tracked: dict | None, pmap: dict[str, str]) -> dict[str, Any]:
            if not isinstance(tracked, dict):
                return {"present": False, "profile_id": "", "profile_label": "", "outfit": [], "hair": [], "is_json": True}
            parsed = _parse_tracked_status_tags(tracked)
            pid = str(tracked.get("active_visual_profile_id") or "").strip()
            out_side: dict[str, Any] = {
                "present": True,
                "profile_id": pid,
                "profile_label": pmap.get(pid, pid) if pid else "대화와 설정으로 판단",
                "outfit": [item["tag"] for item in _normalize_tag_list(parsed["outfit"])] if parsed["is_json"] else [],
                "hair": [item["tag"] for item in _normalize_tag_list(parsed["hair"])] if parsed["is_json"] else [],
                "is_json": parsed["is_json"],
            }
            if not parsed["is_json"]:
                out_side["raw_text"] = parsed["raw"]
            tp = _format_time_place(tracked.get("time_place"))
            if tp:
                out_side["time_place"] = tp
            return out_side

        formatted_histories = []
        unique_tracked_chars: set[str] = set()
        for hist in raw_histories:
            cur_map = hist.get("characters") or {}
            bef_map = hist.get("state_before") or {}
            seen_cf: dict[str, str] = {}
            for src_map in (cur_map, bef_map):
                if not isinstance(src_map, dict):
                    continue
                for k, v in src_map.items():
                    cname = str((v.get("canonical_name") if isinstance(v, dict) else None) or k).strip()
                    if not cname:
                        continue
                    cf = cname.casefold()
                    if cf not in seen_cf:
                        ch = _find_character(bot, cname)
                        seen_cf[cf] = str(ch["name"]) if ch is not None else cname

            char_entries = []
            for cf, cname in seen_cf.items():
                if filter_cf and cf not in filter_cf:
                    continue
                pmap = _profile_labels_for(cname)
                cur_m = _find_tracked_character(cur_map, cname)
                bef_m = _find_tracked_character(bef_map, cname)
                cur_summary = _summarize_side(cur_m[1] if cur_m else None, pmap)
                bef_summary = _summarize_side(bef_m[1] if bef_m else None, pmap)
                sides_match = (
                    cur_summary["present"] == bef_summary["present"]
                    and cur_summary["profile_id"] == bef_summary["profile_id"]
                    and cur_summary["outfit"] == bef_summary["outfit"]
                    and cur_summary["hair"] == bef_summary["hair"]
                    and cur_summary.get("raw_text", "") == bef_summary.get("raw_text", "")
                )
                char_entries.append({
                    "character": cname,
                    "current": cur_summary,
                    "before": bef_summary,
                    "sides_match": sides_match,
                })
                unique_tracked_chars.add(cname)

            if filter_cf and not char_entries and not requested_hid:
                continue
            updated_ts = float(hist.get("updated_at") or 0)
            formatted_histories.append({
                "history_id": str(hist.get("history_id") or ""),
                "title": str(hist.get("title") or hist.get("history_id") or ""),
                "updated_at": datetime.fromtimestamp(updated_ts, tz=timezone.utc).isoformat() if updated_ts else "",
                "operation": str(hist.get("operation") or ""),
                "reroll_index": int(hist.get("reroll_index") or 0),
                "characters": char_entries,
            })

        if not formatted_histories:
            summary = "최근 추적 상태 기록 없음"
        else:
            summary = f"최근 채팅 히스토리 {len(formatted_histories)}건 · 캐릭터 {len(unique_tracked_chars)}명 추적 상태 조회"
        return {
            "bot_name": bot_name,
            "count": len(formatted_histories),
            "histories": formatted_histories,
        }, summary

    if tool_name == "get_moss_natural_tag_guide":
        is_moss, moss_detail_mode = _get_active_moss_runtime_status()
        eff_tag_mode = _normalize_tag_mode(tag_mode)
        draft_fields = args.get("draft_fields")
        validation_warnings: list[str] = []
        validated = False
        if isinstance(draft_fields, dict) and draft_fields:
            validation_warnings = _validate_moss_natural_tag_fields(draft_fields)
            validated = True
        summary = (
            f"MOSS 자연어 태그 가이드·검증 (경고 {len(validation_warnings)}건)"
            if validated
            else "MOSS 자연어 태그 가이드 로드"
        )
        out = {
            "active_model_family": "moss" if is_moss else "anima",
            "moss_detail_prompt_mode": moss_detail_mode,
            "tag_mode": eff_tag_mode,
            "guide": MOSS_NATURAL_TAG_SKILL_GUIDE,
            "validated": validated,
            "valid": (len(validation_warnings) == 0) if validated else None,
            "validation_warnings": validation_warnings,
        }
        if eff_tag_mode == "anima" or (eff_tag_mode == "auto" and not is_moss):
            out["warning"] = (
                "Active tag authoring mode is ANIMA / Danbooru tags. Use concise Danbooru tags "
                "unless the user explicitly switched to or requested MOSS natural-language tags."
            )
        return out, summary

    if tool_name == "inspect_test_preview":
        raw_ids = args.get("preview_ids")
        if isinstance(raw_ids, str):
            id_list = [raw_ids]
        elif isinstance(raw_ids, list):
            id_list = list(raw_ids)
        else:
            single = args.get("preview_id")
            id_list = [single] if single else []
        id_list = [str(x).strip() for x in id_list if str(x).strip()][:4]
        if not id_list:
            raise ValueError("열람할 테스트 이미지 ID(preview_ids)가 필요합니다.")
        loaded_items = []
        loaded_count = 0
        for pid in id_list:
            fpath = _find_preview_file(bot_name, pid)
            if fpath is None:
                loaded_items.append({"preview_id": pid, "found": False})
                continue
            b64, mime = _encode_image_file(fpath, fmt=vision_fmt)
            label = f"Previous test preview ({pid})"
            vision_queue.append({"b64": b64, "mime": mime, "label": label})
            loaded_items.append({"preview_id": pid, "found": True, "label": label})
            loaded_count += 1
        return {
            "count": len(loaded_items),
            "loaded_images": loaded_count,
            "previews": loaded_items,
            "note": (
                "Loaded test preview images are attached directly to this reasoning turn in the exact order listed."
                if loaded_count
                else "No matching test preview images found."
            ),
        }, f"이전 테스트 이미지 {loaded_count}장 열람"

    raise ValueError(f"지원하지 않는 스킬입니다: {tool_name}")


# ─── Operation Normalization, Preview Diffing, Apply & Rollback ──────────

def _normalize_word_rule_entry(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("규칙 항목은 객체여야 합니다.")
    rule_type = str(raw.get("type") or "replace").strip().lower()
    if rule_type not in VALID_WORD_RULE_TYPES:
        raise ValueError(f"지원하지 않는 단어 기반 규칙 타입입니다: {rule_type}")
    cleaned = deepcopy(raw)
    cleaned["type"] = rule_type
    cleaned["enabled"] = bool(cleaned.get("enabled", True))
    if rule_type == "weight_clamp":
        cleaned["id"] = "weight_clamp"
        val = float(cleaned.get("clamp_value", 1.1))
        if not 0.1 <= val <= 5.0:
            raise ValueError("클램프 수치는 0.1~5 사이여야 합니다.")
        cleaned["clamp_value"] = val
        return cleaned
    if not str(cleaned.get("id") or "").strip():
        cleaned["id"] = uuid.uuid4().hex[:12]
    if "exclude" in cleaned:
        raw_ex = cleaned["exclude"]
        ex_list = [raw_ex] if isinstance(raw_ex, str) else (list(raw_ex) if isinstance(raw_ex, list) else [])
        cleaned["exclude"] = [str(item).strip() for item in ex_list if str(item).strip()]
    if rule_type in {"replace", "remove", "weight", "insert", "char_eye_remove", "char_eye_replace", "char_face_remove", "char_face_replace"}:
        cleaned["single_character_only"] = bool(cleaned.get("single_character_only", False))
    return cleaned


def _summarize_word_rule(rule: dict) -> str:
    rtype = str(rule.get("type") or "replace").strip().lower()
    label = WORD_RULE_TYPE_LABELS.get(rtype, rtype)
    off = " [꺼짐]" if rule.get("enabled") is False else ""
    single = " · 1인전용" if rule.get("single_character_only") else ""
    if rtype == "weight_clamp":
        return f"{label}: ±{rule.get('clamp_value', 1.1)}{off}"
    if rtype == "replace":
        return f"{label}: '{rule.get('source', '')}' → '{rule.get('target', '')}'{single}{off}"
    if rtype == "remove":
        trig = f"감지 '{rule.get('trigger')}' 시 " if rule.get("trigger") else "항상 "
        exc = f" (예외: {', '.join(rule.get('exclude') or [])})" if rule.get("exclude") else ""
        return f"{label}: {trig}패턴 '{rule.get('pattern', '')}'{exc}{single}{off}"
    if rtype == "weight":
        act = "가중치 제거" if rule.get("remove_weight") else f"가중치 {rule.get('weight', '')}"
        return f"{label}: '{rule.get('source', '')}' → {act}{single}{off}"
    if rtype == "insert":
        return f"{label}: '{rule.get('word') or rule.get('source', '')}'{single}{off}"
    if rtype == "character_alias":
        return f"{label}: '{rule.get('source', '')}' → {rule.get('target', '')}{off}"
    if rtype in {"char_eye_remove", "char_face_remove"}:
        return f"{label}: 감지 '{rule.get('trigger', '')}'{single}{off}"
    if rtype in {"char_eye_replace", "char_face_replace"}:
        return f"{label}: 감지 '{rule.get('trigger', '')}' → '{rule.get('target', '')}'{single}{off}"
    return f"{label}{off}"


def _build_operation_preview(
    bot_mode_obj,
    bot_name: str,
    raw_op: dict,
    index: int,
    *,
    snapshot: dict[str, Any] | None = None,
) -> dict:
    """Validate one proposed operation against live bot data and compute rich UI diff."""
    bm = _bot_mode_module()
    from modes.bot_archives import BotArchiveStore
    from modes.character_lore import get_character_lore, load_bot_character_lore_readonly, normalize_character_lore

    op_id = f"op_{index}_{uuid.uuid4().hex[:6]}"
    kind = str(raw_op.get("kind") or raw_op.get("type") or "").strip()
    reason = str(raw_op.get("reason") or "").strip()
    op = deepcopy(raw_op)
    op["id"] = op_id
    op["kind"] = kind
    op["reason"] = reason
    warnings: list[str] = []

    try:
        if snapshot is not None:
            data = snapshot["data"]
            bot = snapshot["bot"]
        else:
            data, bot = _load_bot_context(bot_mode_obj, bot_name)

        if kind == "update_character_card":
            char_name = str(op.get("character") or "").strip()
            view = _get_character_card_view(bot_name, char_name, include_lore=False, snapshot=snapshot)
            char_obj = view["character"]
            canonical = char_obj["name"]
            p_idx, profile = _resolve_profile(char_obj.get("profiles") or [], op.get("profile_id") or op.get("profile_index"))
            ro = {**(char_obj["profiles"][0].get("render_overrides") or {}), **(profile.get("render_overrides") or {})}
            old_gender = str(ro.get("gender_tag") or "1girl")
            new_gender = old_gender
            if "gender_tag" in op and op["gender_tag"] is not None:
                norm_gender = bm.normalize_bot_gender_tag(op["gender_tag"])
                if norm_gender is None:
                    raise ValueError(f"허용되지 않는 성별 태그입니다: {op['gender_tag']!r}")
                new_gender = norm_gender

            known = [*(profile.get("appearance") or []), *(profile.get("default_outfit") or [])]
            old_face = _without_gender(_normalize_tag_list(ro.get("face_tags") or "", known), old_gender)
            old_eye = _normalize_tag_list(ro.get("eye_tags") or "", known)
            old_abs = _normalize_tag_list(ro.get("absolute_tags") or "", known)
            old_app = _without_gender(_normalize_tag_list(profile.get("appearance") or [], known), old_gender)
            old_outfit = _normalize_tag_list(profile.get("default_outfit") or [], known)
            old_neg = _normalize_tag_list(ro.get("character_negative") or "", known)

            new_face = _without_gender(_apply_tag_delta(old_face, op.get("face_tags"), known=known), new_gender) if "face_tags" in op else old_face
            new_eye = _apply_tag_delta(old_eye, op.get("eye_tags"), known=known) if "eye_tags" in op else old_eye
            new_abs = _apply_tag_delta(old_abs, op.get("absolute_tags"), known=known) if "absolute_tags" in op else old_abs
            new_app = _without_gender(_apply_tag_delta(old_app, op.get("appearance"), known=known), new_gender) if "appearance" in op else old_app
            new_outfit = _apply_tag_delta(old_outfit, op.get("default_outfit"), known=known) if "default_outfit" in op else old_outfit
            new_neg = _apply_tag_delta(old_neg, op.get("character_negative"), known=known) if "character_negative" in op else old_neg

            # Auto-sync appearance when face/eye/absolute changed (same rule as CharacterEditor)
            prev_map = {
                "appearance": ", ".join(x["tag"] for x in old_app),
                "face_tags": ", ".join(x["tag"] for x in old_face),
                "eye_tags": ", ".join(x["tag"] for x in old_eye),
                "absolute_tags": ", ".join(x["tag"] for x in old_abs),
            }
            next_map = {
                "appearance": ", ".join(x["tag"] for x in new_app),
                "face_tags": ", ".join(x["tag"] for x in new_face),
                "eye_tags": ", ".join(x["tag"] for x in new_eye),
                "absolute_tags": ", ".join(x["tag"] for x in new_abs),
            }
            synced_map = _sync_character_appearance(next_map, prev_map)
            new_app = _without_gender(_normalize_tag_list(synced_map["appearance"], known), new_gender)

            tag_diffs = {}
            for field_name, before_list, after_list in (
                ("appearance", old_app, new_app),
                ("default_outfit", old_outfit, new_outfit),
                ("face_tags", old_face, new_face),
                ("eye_tags", old_eye, new_eye),
                ("absolute_tags", old_abs, new_abs),
                ("character_negative", old_neg, new_neg),
            ):
                diff = _diff_tag_entries(before_list, after_list)
                if diff["changed"]:
                    tag_diffs[field_name] = {**diff, "label": TAG_FIELD_LABELS[field_name]}

            meta_diffs = []
            if "label" in op and str(op["label"] or "").strip() and str(op["label"]).strip() != str(profile.get("label") or "").strip():
                meta_diffs.append({"field": "label", "label": META_FIELD_LABELS["label"], "before": profile.get("label") or "", "after": str(op["label"]).strip(), "excludable": True})
            if new_gender != old_gender:
                meta_diffs.append({"field": "gender_tag", "label": META_FIELD_LABELS["gender_tag"], "before": old_gender, "after": new_gender, "excludable": True})
            if any(k in op for k in ("aliases", "aliases_add", "aliases_remove")):
                old_aliases = [str(a).strip() for a in (profile.get("aliases") or []) if str(a).strip()]
                if "aliases" in op and isinstance(op["aliases"], list):
                    new_aliases = list(dict.fromkeys(str(a).strip() for a in op["aliases"] if str(a).strip()))
                else:
                    rem = {str(a).strip().casefold() for a in (op.get("aliases_remove") or []) if str(a).strip()}
                    kept_a = [a for a in old_aliases if a.casefold() not in rem]
                    add_a = [str(a).strip() for a in (op.get("aliases_add") or []) if str(a).strip()]
                    new_aliases = list(dict.fromkeys([*kept_a, *add_a]))
                if new_aliases != old_aliases:
                    meta_diffs.append({"field": "aliases", "label": META_FIELD_LABELS["aliases"], "before": ", ".join(old_aliases) or "없음", "after": ", ".join(new_aliases) or "없음", "excludable": True})
            for text_field in ("selection_guide", "visual_context"):
                if text_field in op and op[text_field] is not None:
                    before_txt = str(profile.get(text_field) or "").strip()
                    after_txt = str(op[text_field] or "").strip()
                    if after_txt != before_txt:
                        meta_diffs.append({"field": text_field, "label": META_FIELD_LABELS[text_field], "before": before_txt, "after": after_txt, "excludable": True})

            if not tag_diffs and not meta_diffs:
                warnings.append("실제 변경되는 항목이 없습니다.")

            op["character"] = canonical
            op["profile_id"] = profile["id"]
            return {
                **op,
                "valid": bool(tag_diffs or meta_diffs),
                "warnings": warnings,
                "title": f"{canonical} · {profile.get('label') or f'카드 {p_idx + 1}'} 수정",
                "badge": "캐릭터 카드",
                "thumbnail_url": _character_thumbnail_url(bot_name, canonical, profile),
                "preview": {
                    "character": canonical,
                    "profile_id": profile["id"],
                    "profile_label": profile.get("label") or f"카드 {p_idx + 1}",
                    "profile_index": p_idx + 1,
                    "tag_diffs": tag_diffs,
                    "meta_diffs": meta_diffs,
                },
            }

        if kind == "update_character_shared_negative":
            char_name = str(op.get("character") or "").strip()
            view = _get_character_card_view(bot_name, char_name, include_lore=False, snapshot=snapshot)
            char_obj = view["character"]
            canonical = char_obj["name"]
            old_entries = _normalize_tag_list(char_obj.get("shared_character_negative") or "")
            spec = op.get("shared_character_negative") if "shared_character_negative" in op else {
                k: op[k] for k in ("set", "add", "remove") if k in op
            }
            new_entries = _apply_tag_delta(old_entries, spec)
            diff = _diff_tag_entries(old_entries, new_entries)
            if not diff["changed"]:
                warnings.append("변경되는 공통 부정 태그가 없습니다.")
            op["character"] = canonical
            return {
                **op,
                "valid": diff["changed"],
                "warnings": warnings,
                "title": f"{canonical} · 캐릭터 공통 부정 태그 수정",
                "badge": "공통 부정 태그",
                "thumbnail_url": _character_thumbnail_url(bot_name, canonical, (char_obj.get("profiles") or [{}])[0]),
                "preview": {
                    "character": canonical,
                    "tag_diffs": {"shared_character_negative": {**diff, "label": TAG_FIELD_LABELS["shared_character_negative"]}} if diff["changed"] else {},
                    "meta_diffs": [],
                },
            }

        if kind == "add_character_profile":
            from modes.visual_profiles import MAX_VISUAL_CARDS
            char_name = str(op.get("character") or "").strip()
            view = _get_character_card_view(bot_name, char_name, include_lore=False)
            char_obj = view["character"]
            canonical = char_obj["name"]
            profiles = char_obj.get("profiles") or []
            if len(profiles) >= MAX_VISUAL_CARDS:
                raise ValueError(f"프로필 카드는 최대 {MAX_VISUAL_CARDS}개까지 추가할 수 있습니다.")
            label = str(op.get("label") or f"카드 {len(profiles) + 1}").strip()
            base_gender = str((profiles[0].get("render_overrides") or {}).get("gender_tag") or "1girl")
            gender = bm.normalize_bot_gender_tag(op.get("gender_tag")) if op.get("gender_tag") else base_gender
            if gender is None:
                raise ValueError(f"허용되지 않는 성별 태그입니다: {op.get('gender_tag')!r}")
            new_face = _without_gender(_normalize_tag_list(op.get("face_tags") or []), gender)
            new_eye = _normalize_tag_list(op.get("eye_tags") or [])
            new_abs = _normalize_tag_list(op.get("absolute_tags") or [])
            new_app = _without_gender(_normalize_tag_list(op.get("appearance") or []), gender)
            new_outfit = _normalize_tag_list(op.get("default_outfit") or [])
            new_neg = _normalize_tag_list(op.get("character_negative") or [])
            tag_diffs = {}
            for fname, entries in (
                ("appearance", new_app), ("default_outfit", new_outfit),
                ("face_tags", new_face), ("eye_tags", new_eye),
                ("absolute_tags", new_abs), ("character_negative", new_neg),
            ):
                if entries:
                    tag_diffs[fname] = {**_diff_tag_entries([], entries), "label": TAG_FIELD_LABELS[fname]}
            meta_diffs = [{"field": "label", "label": "카드 이름", "before": "", "after": label, "excludable": False}]
            if gender:
                meta_diffs.append({"field": "gender_tag", "label": "성별 태그", "before": "", "after": gender, "excludable": False})
            if op.get("aliases"):
                meta_diffs.append({"field": "aliases", "label": "작중 별칭", "before": "", "after": ", ".join(str(a).strip() for a in op["aliases"] if str(a).strip()), "excludable": True})
            if op.get("selection_guide"):
                meta_diffs.append({"field": "selection_guide", "label": "자연어 선택 기준", "before": "", "after": str(op["selection_guide"]).strip(), "excludable": True})
            if op.get("visual_context"):
                meta_diffs.append({"field": "visual_context", "label": "대표 이미지 외형 참고", "before": "", "after": str(op["visual_context"]).strip(), "excludable": True})
            op["character"] = canonical
            op["label"] = label
            op["gender_tag"] = gender
            return {
                **op,
                "valid": True,
                "warnings": warnings,
                "title": f"{canonical} · 새 프로필 카드 추가 ({label})",
                "badge": "새 프로필 카드",
                "thumbnail_url": _character_thumbnail_url(bot_name, canonical, profiles[0]),
                "preview": {"character": canonical, "profile_label": label, "tag_diffs": tag_diffs, "meta_diffs": meta_diffs},
            }

        if kind in {"link_character_lore", "unlink_character_lore"}:
            char_name = str(op.get("character") or "").strip()
            ch = _find_character(bot, char_name)
            if ch is None:
                raise ValueError(f"캐릭터를 찾을 수 없습니다: {char_name}")
            canonical = ch["name"]
            store = BotArchiveStore(Path(bm.BOT_DIR) / bot_name)
            archive_entries = {
                (e["source"], e["entry_id"]): e
                for arc in store.list() for e in (arc.get("lore_entries") or [])
            }
            lore_store = load_bot_character_lore_readonly(bot_name, storage=bm._THIS_STORAGE)
            current_entries = get_character_lore(bot_name, ch, storage=bm._THIS_STORAGE, store=lore_store)
            current_map = {(e["source"], e["entry_id"]): e for e in current_entries}
            all_known = {**archive_entries, **current_map}
            for other in bot.get("characters", []):
                for e in get_character_lore(bot_name, other, storage=bm._THIS_STORAGE, store=lore_store):
                    all_known.setdefault((e["source"], e["entry_id"]), e)

            raw_refs = op.get("entries") or ([{k: op[k] for k in ("source", "entry_id") if k in op}] if op.get("entry_id") else [])
            resolved_items = []
            for ref in raw_refs:
                if not isinstance(ref, dict):
                    continue
                src = str(ref.get("source") or "").strip()
                eid = str(ref.get("entry_id") or "").strip()
                entry = all_known.get((src, eid))
                if not entry and eid:
                    entry = next((v for (s, i), v in all_known.items() if i == eid), None)
                if not entry:
                    warnings.append(f"로어북 항목을 찾을 수 없음: {src}:{eid}")
                    continue
                key = (entry["source"], entry["entry_id"])
                if kind == "link_character_lore" and key in current_map:
                    continue
                if kind == "unlink_character_lore" and key not in current_map:
                    continue
                resolved_items.append({
                    "source": entry["source"],
                    "entry_id": entry["entry_id"],
                    "title": entry["title"],
                    "keys": entry.get("keys") or [],
                    "content_preview": str(entry.get("content") or "")[:300],
                })
            if not resolved_items:
                warnings.append("변경할 로어북 연결 항목이 없습니다.")
            op["character"] = canonical
            op["entries"] = [{"source": x["source"], "entry_id": x["entry_id"]} for x in resolved_items]
            verb = "로어북 연결" if kind == "link_character_lore" else "로어북 연결 해제"
            return {
                **op,
                "valid": bool(resolved_items),
                "warnings": warnings,
                "title": f"{canonical} · {verb} ({len(resolved_items)}건)",
                "badge": verb,
                "preview": {"character": canonical, "action": kind, "entries": resolved_items},
            }

        if kind == "upsert_character_lore":
            char_name = str(op.get("character") or "").strip()
            ch = _find_character(bot, char_name)
            if ch is None:
                raise ValueError(f"캐릭터를 찾을 수 없습니다: {char_name}")
            canonical = ch["name"]
            lore_store = load_bot_character_lore_readonly(bot_name, storage=bm._THIS_STORAGE)
            current_entries = get_character_lore(bot_name, ch, storage=bm._THIS_STORAGE, store=lore_store)
            src = str(op.get("source") or "").strip()
            eid = str(op.get("entry_id") or "").strip()
            existing = next((e for e in current_entries if (e["source"], e["entry_id"]) == (src, eid)), None)
            if not existing and eid:
                existing = next((e for e in current_entries if e["entry_id"] == eid), None)
            if existing:
                merged = deepcopy(existing)
                for f in ("title", "content", "keys", "secondary_keys", "enabled", "constant", "selective", "use_regex"):
                    if f in op and op[f] is not None:
                        merged[f] = op[f]
                after = normalize_character_lore([merged])[0]
                is_new = False
            else:
                new_entry = {
                    "source": src or "직접 입력",
                    "entry_id": eid or str(uuid.uuid4()),
                    "title": str(op.get("title") or "").strip(),
                    "content": str(op.get("content") or ""),
                    "keys": op.get("keys") or [],
                    "secondary_keys": op.get("secondary_keys") or [],
                    "enabled": bool(op.get("enabled", True)),
                    "constant": bool(op.get("constant", False)),
                    "selective": bool(op.get("selective", False)),
                    "use_regex": bool(op.get("use_regex", False)),
                }
                after = normalize_character_lore([new_entry])[0]
                is_new = True
            op["character"] = canonical
            op["resolved_entry"] = after
            changed = is_new or after != existing
            if not changed:
                warnings.append("변경된 로어북 내용이 없습니다.")
            return {
                **op,
                "valid": changed,
                "warnings": warnings,
                "title": f"{canonical} · {'새 로어북 작성' if is_new else '로어북 정리/수정'} ({after['title']})",
                "badge": "신규 로어북" if is_new else "로어북 수정",
                "preview": {
                    "character": canonical,
                    "is_new": is_new,
                    "before": existing,
                    "after": after,
                },
            }

        if kind == "update_word_rules":
            from modes.word_rules import normalize_word_rules
            current_rules = normalize_word_rules(bm._load_word_replacements(bot_name).get("rules", []))
            next_rules = deepcopy(current_rules)
            changes_summary = []

            if "set_rules" in op and isinstance(op["set_rules"], list):
                next_rules = normalize_word_rules([_normalize_word_rule_entry(r) for r in op["set_rules"]], fallback_rules=current_rules)
                changes_summary.append({"action": "replace_all", "summary": f"전체 규칙 교체 ({len(current_rules)}개 → {len(next_rules)}개)"})
            else:
                remove_ids = {str(rid).strip() for rid in (op.get("remove_ids") or []) if str(rid).strip() and str(rid).strip() != "weight_clamp"}
                if remove_ids:
                    kept = []
                    for r in next_rules:
                        if str(r.get("id") or "") in remove_ids:
                            changes_summary.append({"action": "remove", "summary": _summarize_word_rule(r), "id": r.get("id")})
                        else:
                            kept.append(r)
                    next_rules = kept

                for upd in (op.get("update") or []):
                    if not isinstance(upd, dict):
                        continue
                    uid = str(upd.get("id") or "").strip()
                    idx_found = next((i for i, r in enumerate(next_rules) if str(r.get("id") or "") == uid), -1)
                    if idx_found < 0:
                        warnings.append(f"수정 대상 규칙 ID를 찾지 못함: {uid}")
                        continue
                    before_r = next_rules[idx_found]
                    merged_r = _normalize_word_rule_entry({**before_r, **upd, "id": before_r["id"]})
                    next_rules[idx_found] = merged_r
                    if merged_r != before_r:
                        changes_summary.append({
                            "action": "update",
                            "id": merged_r["id"],
                            "before": _summarize_word_rule(before_r),
                            "after": _summarize_word_rule(merged_r),
                            "summary": f"{_summarize_word_rule(before_r)}  →  {_summarize_word_rule(merged_r)}",
                        })

                for add_r in (op.get("add") or []):
                    if not isinstance(add_r, dict):
                        continue
                    norm_r = _normalize_word_rule_entry(add_r)
                    if norm_r["type"] == "weight_clamp":
                        next_rules[0] = norm_r
                    else:
                        next_rules.append(norm_r)
                    changes_summary.append({"action": "add", "id": norm_r["id"], "summary": _summarize_word_rule(norm_r)})

                next_rules = normalize_word_rules(next_rules, fallback_rules=current_rules)

            changed = next_rules != current_rules
            if not changed:
                warnings.append("변경되는 단어 기반 규칙이 없습니다.")
            return {
                **op,
                "valid": changed,
                "warnings": warnings,
                "title": f"단어 기반 규칙 변경 ({len(changes_summary)}건)",
                "badge": "단어 기반 규칙",
                "preview": {
                    "changes": changes_summary,
                    "before_count": len(current_rules),
                    "after_count": len(next_rules),
                },
            }

        if kind == "update_positive_rules":
            old_w = list(data.get("positive_whitelist") or [])
            old_b = list(data.get("positive_blacklist") or [])
            def _apply_pattern_spec(current_list: list[str], set_val, add_val, rem_val) -> list[str]:
                if set_val is not None:
                    return list(dict.fromkeys(str(x).strip() for x in set_val if str(x).strip()))
                rem_set = {str(x).strip().casefold() for x in (rem_val or []) if str(x).strip()}
                kept = [x for x in current_list if x.casefold() not in rem_set]
                added = [str(x).strip() for x in (add_val or []) if str(x).strip()]
                return list(dict.fromkeys([*kept, *added]))
            new_w = _apply_pattern_spec(old_w, op.get("whitelist_set"), op.get("whitelist_add"), op.get("whitelist_remove"))
            new_b = _apply_pattern_spec(old_b, op.get("blacklist_set"), op.get("blacklist_add"), op.get("blacklist_remove"))
            w_added = [x for x in new_w if x not in old_w]
            w_removed = [x for x in old_w if x not in new_w]
            b_added = [x for x in new_b if x not in old_b]
            b_removed = [x for x in old_b if x not in new_b]
            changed = bool(w_added or w_removed or b_added or b_removed)
            if not changed:
                warnings.append("변경되는 POSITIVE 규칙이 없습니다.")
            return {
                **op,
                "valid": changed,
                "warnings": warnings,
                "title": "POSITIVE 규칙 변경 (모든 봇 공통)",
                "badge": "POSITIVE 규칙 · 공통",
                "preview": {
                    "global_scope": True,
                    "whitelist_added": w_added,
                    "whitelist_removed": w_removed,
                    "blacklist_added": b_added,
                    "blacklist_removed": b_removed,
                },
            }

        if kind == "update_tracked_state":
            computed = _compute_tracked_state_change(bot_name, bot, op)
            if not computed["changed"]:
                warnings.append("실제 변경되는 추적 상태 항목이 없습니다.")
            op["character"] = computed["canonical"]
            op["history_id"] = computed["history_id"]
            op["target"] = computed["target"]
            return {
                **op,
                "valid": computed["changed"],
                "warnings": warnings,
                "title": f"{computed['canonical']} · 최근 추적 상태 수정",
                "badge": "최근 추적 상태",
                "thumbnail_url": computed["thumbnail_url"],
                "preview": {
                    "character": computed["canonical"],
                    "history_id": computed["history_id"],
                    "history_title": computed["history_title"],
                    "target": computed["target"],
                    "target_label": computed["target_label"],
                    "tag_diffs": computed["tag_diffs"],
                    "meta_diffs": computed["meta_diffs"],
                },
            }

        raise ValueError(f"지원하지 않는 작업 종류입니다: {kind}")
    except Exception as exc:
        return {
            **op,
            "valid": False,
            "warnings": [str(exc)],
            "title": f"검증 실패 ({kind or '알 수 없음'})",
            "badge": "오류",
            "preview": {},
        }


def _collect_matching_raw_tags(
    entries: list[dict],
    patterns: list[str],
    dict_cache: dict[str, tuple[str, str]],
) -> list[str]:
    if not entries or not patterns:
        return []
    matchers = [
        _compile_term_matcher(p, match_mode="auto", is_tag_filter=True, search_descriptions="auto")
        for p in patterns
    ]
    out: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        raw = str(entry.get("tag") or "").strip()
        if not raw:
            continue
        if any(_tag_entry_matches(entry, m, dict_cache) for m in matchers):
            low = raw.casefold()
            if low not in seen:
                seen.add(low)
                out.append(raw)
    return out


def _normalize_replace_pairs(raw: Any) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            src = str(k or "").strip()
            dst = str(v or "").strip()
            if src:
                pairs.append((src, dst))
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            src = str(item.get("from") if "from" in item else (item.get("old") if "old" in item else item.get("source") or "")).strip()
            dst = str(item.get("to") if "to" in item else (item.get("new") if "new" in item else item.get("target") or "")).strip()
            if src:
                pairs.append((src, dst))
    return pairs


def _merge_tag_delta_spec(explicit_spec: Any, extra_add: list[str], extra_remove: list[str]) -> Any:
    if explicit_spec is None:
        if not extra_add and not extra_remove:
            return None
        spec: dict[str, list[str]] = {}
        if extra_add:
            spec["add"] = list(dict.fromkeys(extra_add))
        if extra_remove:
            spec["remove"] = list(dict.fromkeys(extra_remove))
        return spec
    if isinstance(explicit_spec, dict) and "set" not in explicit_spec:
        merged_add = list(dict.fromkeys([*_coerce_string_list(explicit_spec.get("add"), split_commas=True), *extra_add]))
        merged_rem = list(dict.fromkeys([*_coerce_string_list(explicit_spec.get("remove"), split_commas=True), *extra_remove]))
        spec = {}
        if merged_add:
            spec["add"] = merged_add
        if merged_rem:
            spec["remove"] = merged_rem
        return spec if spec else None
    return explicit_spec


def _expand_batch_update_operation(
    bot_mode_obj,
    bot_name: str,
    raw_op: dict,
    start_index: int,
    *,
    snapshot: dict[str, Any],
) -> list[dict]:
    """Expand batch_update_character_cards into standard validated per-card preview operations."""
    reason = str(raw_op.get("reason") or "").strip()
    try:
        filter_arg = deepcopy(raw_op.get("filter")) if isinstance(raw_op.get("filter"), dict) else {}
        for key in (
            "query", "tags", "tag", "any_tags", "include_tags", "all_tags",
            "exclude_tags", "not_tags", "without_tags", "match_mode", "search_descriptions",
            "characters", "exclude_characters", "gender_tag", "missing_fields", "missing_field",
            "include_npc", "npc_only", "only_unlocked",
        ):
            if key in raw_op and key not in filter_arg:
                filter_arg[key] = raw_op[key]

        exclude_chars = _coerce_string_list(filter_arg.get("exclude_characters"))
        exclude_card_keys: set[tuple[str, str]] = set()
        for raw_ex in (raw_op.get("exclude_cards") or []) + (filter_arg.get("exclude_cards") or []):
            if isinstance(raw_ex, str):
                if raw_ex.strip():
                    exclude_chars.append(raw_ex.strip())
            elif isinstance(raw_ex, dict):
                ex_char = str(raw_ex.get("character") or "").strip()
                ex_pid = str(raw_ex.get("profile_id") or "").strip()
                if ex_char and ex_pid:
                    exclude_card_keys.add((ex_char.casefold(), ex_pid))
                elif ex_char:
                    exclude_chars.append(ex_char)
        if exclude_chars:
            filter_arg["exclude_characters"] = list(dict.fromkeys(exclude_chars))

        remove_tags = _coerce_string_list(
            raw_op.get("remove_tags")
            if "remove_tags" in raw_op
            else (
                raw_op.get("remove_tags_from_all_fields")
                if "remove_tags_from_all_fields" in raw_op
                else raw_op.get("remove")
            ),
            split_commas=True,
        )
        replace_pairs = _normalize_replace_pairs(
            raw_op.get("replace_tags") if "replace_tags" in raw_op else raw_op.get("replace")
        )

        if "target_fields" in raw_op and raw_op.get("target_fields") is not None:
            target_fields = _resolve_card_fields(
                raw_op.get("target_fields"),
                default_fields=CARD_POSITIVE_TAG_FIELDS,
                allow_meta=False,
            )
        elif "fields" in filter_arg and filter_arg.get("fields") is not None:
            target_fields = _resolve_card_fields(
                filter_arg.get("fields"),
                default_fields=CARD_POSITIVE_TAG_FIELDS,
                allow_meta=False,
            )
        else:
            target_fields = list(CARD_POSITIVE_TAG_FIELDS)

        explicit_profile_fields = [f for f in CARD_PROFILE_TAG_FIELDS if f in raw_op]
        has_explicit_shared = "shared_character_negative" in raw_op
        has_meta_edit = any(k in raw_op for k in ("gender_tag", "aliases_add", "aliases_remove"))
        if not (remove_tags or replace_pairs or explicit_profile_fields or has_explicit_shared or has_meta_edit):
            raise ValueError("일괄 수정할 태그 변경 내용(remove_tags, replace_tags 또는 필드별 변경)이 필요합니다.")

        has_filter_condition = any(
            filter_arg.get(k)
            for k in ("query", "tags", "tag", "any_tags", "include_tags", "all_tags", "exclude_tags", "not_tags", "without_tags", "characters", "gender_tag", "missing_fields", "missing_field", "npc_only")
        )
        has_destructive_add_or_set = any(
            (isinstance(raw_op.get(f), (list, str)))
            or (isinstance(raw_op.get(f), dict) and ("set" in raw_op[f] or bool(raw_op[f].get("add"))))
            for f in (*CARD_PROFILE_TAG_FIELDS, "shared_character_negative")
            if f in raw_op
        ) or has_meta_edit

        raw_targets = raw_op.get("targets")
        candidates: list[tuple[str, str]] = []
        seen_candidates: set[tuple[str, str]] = set()

        def _add_candidate(cname: str, pid: str) -> None:
            key = (cname.casefold(), pid)
            if key in exclude_card_keys or key in seen_candidates:
                return
            seen_candidates.add(key)
            candidates.append((cname, pid))

        if isinstance(raw_targets, list) and raw_targets:
            target_chars_for_filter: list[str] = []
            resolved_explicit: list[tuple[str, str]] = []
            for item in raw_targets:
                if isinstance(item, str):
                    cname = item.strip()
                    if not cname:
                        continue
                    view = _get_character_card_view(bot_name, cname, include_lore=False, snapshot=snapshot)
                    char_obj = view["character"]
                    canonical = char_obj["name"]
                    target_chars_for_filter.append(canonical)
                    for p in (char_obj.get("profiles") or []):
                        resolved_explicit.append((canonical, str(p.get("id") or "")))
                elif isinstance(item, dict):
                    cname = str(item.get("character") or item.get("name") or "").strip()
                    if not cname:
                        continue
                    view = _get_character_card_view(bot_name, cname, include_lore=False, snapshot=snapshot)
                    char_obj = view["character"]
                    canonical = char_obj["name"]
                    target_chars_for_filter.append(canonical)
                    pref = item.get("profile_id") if item.get("profile_id") is not None else item.get("profile_index")
                    if pref is not None and pref != "":
                        _idx, prof = _resolve_profile(char_obj.get("profiles") or [], pref)
                        resolved_explicit.append((canonical, str(prof.get("id") or "")))
                    else:
                        for p in (char_obj.get("profiles") or []):
                            resolved_explicit.append((canonical, str(p.get("id") or "")))

            if has_filter_condition or filter_arg.get("only_unlocked") or filter_arg.get("include_npc") is False:
                search_res = _search_character_cards(
                    bot_name,
                    {**filter_arg, "characters": list(dict.fromkeys(target_chars_for_filter))},
                    snapshot=snapshot,
                    unlimited=True,
                )
                allowed_keys = {(m["character"].casefold(), m["profile_id"]) for m in search_res["matches"]}
                for cname, pid in resolved_explicit:
                    if (cname.casefold(), pid) in allowed_keys:
                        _add_candidate(cname, pid)
            else:
                ex_char_cf = {c.casefold() for c in exclude_chars}
                for cname, pid in resolved_explicit:
                    if cname.casefold() not in ex_char_cf:
                        _add_candidate(cname, pid)
        else:
            if not has_filter_condition and has_destructive_add_or_set and raw_op.get("all_cards") is not True:
                raise ValueError("전체 카드에 태그를 일괄 추가·교체하려면 filter 또는 targets를 지정하거나 all_cards=true를 명시하세요.")
            search_args = dict(filter_arg)
            if "fields" not in search_args:
                search_args["fields"] = list(dict.fromkeys([
                    *target_fields,
                    *explicit_profile_fields,
                    *(["shared_character_negative"] if has_explicit_shared else []),
                ]))
            search_res = _search_character_cards(bot_name, search_args, snapshot=snapshot, unlimited=True)
            for match in search_res["matches"]:
                _add_candidate(match["character"], match["profile_id"])

        dict_cache: dict[str, tuple[str, str]] = {}
        expanded: list[dict] = []
        next_idx = start_index
        seen_shared_chars: set[str] = set()
        shared_char_order: list[str] = []

        for cname, pid in candidates:
            if cname.casefold() not in seen_shared_chars:
                seen_shared_chars.add(cname.casefold())
                shared_char_order.append(cname)

            view = _get_character_card_view(bot_name, cname, include_lore=False, snapshot=snapshot)
            char_obj = view["character"]
            _p_idx, profile = _resolve_profile(char_obj.get("profiles") or [], pid)
            field_tags, _gender = _extract_profile_tag_fields(char_obj, profile)

            card_op: dict[str, Any] = {
                "kind": "update_character_card",
                "character": cname,
                "profile_id": pid,
                "reason": reason,
            }
            has_card_change = False

            for fname in CARD_PROFILE_TAG_FIELDS:
                extra_add: list[str] = []
                extra_rem: list[str] = []
                if fname in target_fields:
                    if remove_tags:
                        extra_rem.extend(_collect_matching_raw_tags(field_tags[fname], remove_tags, dict_cache))
                    for src_pat, dst_tag in replace_pairs:
                        matched_raw = _collect_matching_raw_tags(field_tags[fname], [src_pat], dict_cache)
                        if matched_raw:
                            extra_rem.extend(matched_raw)
                            if dst_tag:
                                extra_add.append(dst_tag)
                merged_spec = _merge_tag_delta_spec(raw_op.get(fname), extra_add, extra_rem)
                if merged_spec is not None:
                    card_op[fname] = merged_spec
                    has_card_change = True

            for meta_key in ("gender_tag", "aliases_add", "aliases_remove"):
                if meta_key in raw_op and raw_op[meta_key] is not None:
                    card_op[meta_key] = deepcopy(raw_op[meta_key])
                    has_card_change = True

            if has_card_change:
                preview = _build_operation_preview(bot_mode_obj, bot_name, card_op, next_idx, snapshot=snapshot)
                if preview.get("valid"):
                    expanded.append(preview)
                    next_idx += 1

        if has_explicit_shared or ("shared_character_negative" in target_fields and (remove_tags or replace_pairs)):
            for cname in shared_char_order:
                view = _get_character_card_view(bot_name, cname, include_lore=False, snapshot=snapshot)
                char_obj = view["character"]
                shared_entries = _normalize_tag_list(char_obj.get("shared_character_negative") or "")
                extra_add = []
                extra_rem = []
                if "shared_character_negative" in target_fields:
                    if remove_tags:
                        extra_rem.extend(_collect_matching_raw_tags(shared_entries, remove_tags, dict_cache))
                    for src_pat, dst_tag in replace_pairs:
                        matched_raw = _collect_matching_raw_tags(shared_entries, [src_pat], dict_cache)
                        if matched_raw:
                            extra_rem.extend(matched_raw)
                            if dst_tag:
                                extra_add.append(dst_tag)
                merged_shared = _merge_tag_delta_spec(raw_op.get("shared_character_negative"), extra_add, extra_rem)
                if merged_shared is not None:
                    shared_op = {
                        "kind": "update_character_shared_negative",
                        "character": cname,
                        "reason": reason,
                        "shared_character_negative": merged_shared,
                    }
                    preview = _build_operation_preview(bot_mode_obj, bot_name, shared_op, next_idx, snapshot=snapshot)
                    if preview.get("valid"):
                        expanded.append(preview)
                        next_idx += 1

        if not expanded:
            return [{
                "id": f"op_{start_index}_{uuid.uuid4().hex[:6]}",
                "kind": "batch_update_character_cards",
                "reason": reason,
                "valid": False,
                "warnings": ["조건에 맞고 실제 변경되는 카드가 없습니다."],
                "title": "카드 일괄 수정 (변경 대상 없음)",
                "badge": "일괄 수정",
                "preview": {},
            }]
        return expanded
    except Exception as exc:
        return [{
            "id": f"op_{start_index}_{uuid.uuid4().hex[:6]}",
            "kind": "batch_update_character_cards",
            "reason": reason,
            "valid": False,
            "warnings": [str(exc)],
            "title": "검증 실패 (카드 일괄 수정)",
            "badge": "오류",
            "preview": {},
        }]


def _expand_and_preview_operations(bot_mode_obj, bot_name: str, raw_operations: list[dict]) -> list[dict]:
    """Expand batch operations and build validated previews using a single bot snapshot."""
    snapshot = _load_bot_cards_snapshot(bot_name)
    enriched: list[dict] = []
    for raw_op in raw_operations:
        kind = str(raw_op.get("kind") or raw_op.get("type") or "").strip()
        if kind == "batch_update_character_cards":
            enriched.extend(
                _expand_batch_update_operation(
                    bot_mode_obj,
                    bot_name,
                    raw_op,
                    len(enriched) + 1,
                    snapshot=snapshot,
                )
            )
        else:
            enriched.append(
                _build_operation_preview(
                    bot_mode_obj,
                    bot_name,
                    raw_op,
                    len(enriched) + 1,
                    snapshot=snapshot,
                )
            )
    return enriched


async def _apply_operations(
    bot_mode_obj,
    bot_name: str,
    operations: list[dict],
    *,
    tag_overrides: dict[str, dict] | None = None,
    meta_overrides: dict[str, list[str]] | None = None,
) -> tuple[dict, list[dict], list[str]]:
    """Apply validated operations atomically under bot_mode._lock and return (snapshot, results, errors)."""
    bm = _bot_mode_module()
    from modes.bot_archives import BotArchiveStore
    from modes.character_lore import (
        get_character_lore,
        import_character_lore,
        load_bot_character_lore_readonly,
        normalize_character_lore,
    )
    from modes.visual_profiles import (
        MAX_VISUAL_CARDS,
        cards_to_character_profiles,
        character_profiles_to_cards,
        effective_character_cards,
        store_visual_cards,
        sync_primary_cards_to_portable_data,
    )
    from modes.word_rules import normalize_word_rules

    overrides_map = tag_overrides if isinstance(tag_overrides, dict) else {}
    meta_overrides_map = meta_overrides if isinstance(meta_overrides, dict) else {}
    snapshot: dict[str, Any] = {
        "id": f"snap_{uuid.uuid4().hex[:10]}",
        "created_at": _now_iso(),
        "bot_name": bot_name,
        "characters": {},
        "lore": {},
        "tracked_states": {},
        "word_rules": None,
        "positive_rules": None,
        "summary": "",
    }
    results: list[dict] = []
    errors: list[str] = []

    async with bot_mode_obj._lock:
        data = bm._load_bot_data()
        bot = next((item for item in data.get("bots", []) if item.get("name") == bot_name), None)
        if bot is None:
            raise ValueError(f"봇을 찾을 수 없습니다: {bot_name}")

        portable_value = bm._load_lb_extra(bot_name)
        if isinstance(portable_value, dict) and "edited" in portable_value:
            portable_value = portable_value.get("edited")
        if portable_value is not None and not isinstance(portable_value, list):
            portable_value = None

        bot_data_dirty = False
        lore_updates: dict[str, list[dict]] = {}
        lore_store = load_bot_character_lore_readonly(bot_name, storage=bm._THIS_STORAGE)
        store = BotArchiveStore(Path(bm.BOT_DIR) / bot_name)
        archive_map = {
            (e["source"], e["entry_id"]): e
            for arc in store.list() for e in (arc.get("lore_entries") or [])
        }
        all_known_lore = dict(archive_map)
        for ch in bot.get("characters", []):
            for e in get_character_lore(bot_name, ch, storage=bm._THIS_STORAGE, store=lore_store):
                all_known_lore.setdefault((e["source"], e["entry_id"]), e)

        def _capture_character(ch: dict) -> str:
            cname = str(ch["name"])
            if cname not in snapshot["characters"]:
                extra_ch = next(
                    (entry for entry in (portable_value or [])
                     if isinstance(entry, dict) and str(entry.get("name") or "").casefold() == cname.casefold()),
                    None,
                )
                cur_cards, _ = effective_character_cards(ch, extra_ch)
                snapshot["characters"][cname] = {
                    "profiles_doc": cards_to_character_profiles(cname, deepcopy(cur_cards)),
                    "shared_character_negative": str(ch.get("shared_character_negative") or "").strip(),
                }
            return cname

        def _capture_lore(ch: dict) -> list[dict]:
            cname = str(ch["name"])
            if cname not in snapshot["lore"]:
                cur = get_character_lore(bot_name, ch, storage=bm._THIS_STORAGE, store=lore_store)
                snapshot["lore"][cname] = deepcopy(cur)
                lore_updates[cname] = deepcopy(cur)
            return lore_updates[cname]

        word_rules_live: list[dict] | None = None

        for op in operations:
            op_id = str(op.get("id") or "")
            kind = str(op.get("kind") or "")
            op_ov = overrides_map.get(op_id) if isinstance(overrides_map.get(op_id), dict) else {}
            raw_meta_ov = meta_overrides_map.get(op_id)
            op_excluded_meta: set[str] = (
                {str(field).strip() for field in raw_meta_ov if str(field).strip()}
                if isinstance(raw_meta_ov, list)
                else set()
            )
            try:
                if kind == "update_character_card":
                    ch = _find_character(bot, op.get("character", ""))
                    if ch is None:
                        raise ValueError(f"캐릭터를 찾을 수 없습니다: {op.get('character')}")
                    cname = _capture_character(ch)
                    extra_ch = next(
                        (entry for entry in (portable_value or [])
                         if isinstance(entry, dict) and str(entry.get("name") or "").casefold() == cname.casefold()),
                        None,
                    )
                    cur_cards, _ = effective_character_cards(ch, extra_ch)
                    char_doc = cards_to_character_profiles(cname, cur_cards)
                    p_idx, profile = _resolve_profile(char_doc["profiles"], op.get("profile_id") or op.get("profile_index"))
                    ro = dict(profile.get("render_overrides") or {})
                    p0_ro = char_doc["profiles"][0].get("render_overrides") or {}
                    old_gender = str(ro.get("gender_tag") or p0_ro.get("gender_tag") or "1girl")
                    new_gender = old_gender
                    if "gender_tag" not in op_excluded_meta and "gender_tag" in op and op["gender_tag"] is not None:
                        ng = bm.normalize_bot_gender_tag(op["gender_tag"])
                        if ng is None:
                            raise ValueError(f"허용되지 않는 성별 태그입니다: {op['gender_tag']!r}")
                        new_gender = ng
                        ro["gender_tag"] = new_gender

                    known = [*(profile.get("appearance") or []), *(profile.get("default_outfit") or [])]
                    old_face = _without_gender(_normalize_tag_list(ro.get("face_tags") or "", known), old_gender)
                    old_eye = _normalize_tag_list(ro.get("eye_tags") or "", known)
                    old_abs = _normalize_tag_list(ro.get("absolute_tags") or "", known)
                    old_app = _without_gender(_normalize_tag_list(profile.get("appearance") or [], known), old_gender)
                    old_outfit = _normalize_tag_list(profile.get("default_outfit") or [], known)
                    old_neg = _normalize_tag_list(ro.get("character_negative") or "", known)

                    def _ov_sets(field: str) -> tuple[set[str], set[str]]:
                        f_ov = op_ov.get(field) if isinstance(op_ov.get(field), dict) else {}
                        ex_add = {_tag_identity_key(t) for t in (f_ov.get("exclude_add") or []) if _tag_identity_key(t)}
                        ex_rem = {_tag_identity_key(t) for t in (f_ov.get("exclude_remove") or []) if _tag_identity_key(t)}
                        return ex_add, ex_rem

                    if "face_tags" in op:
                        ea, er = _ov_sets("face_tags")
                        new_face = _without_gender(_apply_tag_delta(old_face, op["face_tags"], known=known, exclude_add_keys=ea, exclude_remove_keys=er), new_gender)
                    else:
                        new_face = old_face
                    if "eye_tags" in op:
                        ea, er = _ov_sets("eye_tags")
                        new_eye = _apply_tag_delta(old_eye, op["eye_tags"], known=known, exclude_add_keys=ea, exclude_remove_keys=er)
                    else:
                        new_eye = old_eye
                    if "absolute_tags" in op:
                        ea, er = _ov_sets("absolute_tags")
                        new_abs = _apply_tag_delta(old_abs, op["absolute_tags"], known=known, exclude_add_keys=ea, exclude_remove_keys=er)
                    else:
                        new_abs = old_abs
                    if "appearance" in op:
                        ea, er = _ov_sets("appearance")
                        new_app = _without_gender(_apply_tag_delta(old_app, op["appearance"], known=known, exclude_add_keys=ea, exclude_remove_keys=er), new_gender)
                    else:
                        new_app = old_app
                    if "default_outfit" in op:
                        ea, er = _ov_sets("default_outfit")
                        new_outfit = _apply_tag_delta(old_outfit, op["default_outfit"], known=known, exclude_add_keys=ea, exclude_remove_keys=er)
                    else:
                        new_outfit = old_outfit
                    if "character_negative" in op:
                        ea, er = _ov_sets("character_negative")
                        new_neg = _apply_tag_delta(old_neg, op["character_negative"], known=known, exclude_add_keys=ea, exclude_remove_keys=er)
                    else:
                        new_neg = old_neg

                    prev_map = {
                        "appearance": ", ".join(x["tag"] for x in old_app),
                        "face_tags": ", ".join(x["tag"] for x in old_face),
                        "eye_tags": ", ".join(x["tag"] for x in old_eye),
                        "absolute_tags": ", ".join(x["tag"] for x in old_abs),
                    }
                    next_map = {
                        "appearance": ", ".join(x["tag"] for x in new_app),
                        "face_tags": ", ".join(x["tag"] for x in new_face),
                        "eye_tags": ", ".join(x["tag"] for x in new_eye),
                        "absolute_tags": ", ".join(x["tag"] for x in new_abs),
                    }
                    synced = _sync_character_appearance(next_map, prev_map)
                    final_app_body = _without_gender(_normalize_tag_list(synced["appearance"], known), new_gender)
                    # Respect appearance exclude_add even if triggered via face sync
                    app_ea, _ = _ov_sets("appearance")
                    if app_ea:
                        old_app_ids = {_tag_identity_key(x["tag"]) for x in old_app}
                        final_app_body = [x for x in final_app_body if _tag_identity_key(x["tag"]) in old_app_ids or _tag_identity_key(x["tag"]) not in app_ea]

                    profile["appearance"] = _normalize_tag_list([{"tag": new_gender}, *final_app_body], known)
                    profile["default_outfit"] = new_outfit
                    ro["face_tags"] = ", ".join(x["tag"] for x in new_face)
                    ro["eye_tags"] = ", ".join(x["tag"] for x in new_eye)
                    ro["absolute_tags"] = ", ".join(x["tag"] for x in new_abs)
                    ro["character_negative"] = ", ".join(x["tag"] for x in new_neg)
                    profile["render_overrides"] = ro

                    if "label" not in op_excluded_meta and "label" in op and str(op["label"] or "").strip():
                        profile["label"] = str(op["label"]).strip()
                    if "aliases" not in op_excluded_meta and any(k in op for k in ("aliases", "aliases_add", "aliases_remove")):
                        old_a = [str(a).strip() for a in (profile.get("aliases") or []) if str(a).strip()]
                        if "aliases" in op and isinstance(op["aliases"], list):
                            profile["aliases"] = list(dict.fromkeys(str(a).strip() for a in op["aliases"] if str(a).strip()))
                        else:
                            rem = {str(a).strip().casefold() for a in (op.get("aliases_remove") or []) if str(a).strip()}
                            kept_a = [a for a in old_a if a.casefold() not in rem]
                            add_a = [str(a).strip() for a in (op.get("aliases_add") or []) if str(a).strip()]
                            profile["aliases"] = list(dict.fromkeys([*kept_a, *add_a]))
                    for tf in ("selection_guide", "visual_context"):
                        if tf not in op_excluded_meta and tf in op and op[tf] is not None:
                            profile[tf] = str(op[tf]).strip()

                    char_doc["profiles"][p_idx] = profile
                    store_visual_cards(ch, character_profiles_to_cards(char_doc))
                    bot_data_dirty = True
                    results.append({"id": op_id, "ok": True, "title": op.get("title") or f"{cname} 수정 완료"})

                elif kind == "update_character_shared_negative":
                    ch = _find_character(bot, op.get("character", ""))
                    if ch is None:
                        raise ValueError(f"캐릭터를 찾을 수 없습니다: {op.get('character')}")
                    cname = _capture_character(ch)
                    old_entries = _normalize_tag_list(ch.get("shared_character_negative") or "")
                    f_ov = op_ov.get("shared_character_negative") if isinstance(op_ov.get("shared_character_negative"), dict) else {}
                    ex_add = {_tag_identity_key(t) for t in (f_ov.get("exclude_add") or []) if _tag_identity_key(t)}
                    ex_rem = {_tag_identity_key(t) for t in (f_ov.get("exclude_remove") or []) if _tag_identity_key(t)}
                    spec = op.get("shared_character_negative") if "shared_character_negative" in op else {
                        k: op[k] for k in ("set", "add", "remove") if k in op
                    }
                    new_entries = _apply_tag_delta(old_entries, spec, exclude_add_keys=ex_add, exclude_remove_keys=ex_rem)
                    merged_str = ", ".join(x["tag"] for x in new_entries)
                    if merged_str:
                        ch["shared_character_negative"] = merged_str
                    else:
                        ch.pop("shared_character_negative", None)
                    bot_data_dirty = True
                    results.append({"id": op_id, "ok": True, "title": op.get("title") or f"{cname} 공통 부정 태그 수정 완료"})

                elif kind == "add_character_profile":
                    ch = _find_character(bot, op.get("character", ""))
                    if ch is None:
                        raise ValueError(f"캐릭터를 찾을 수 없습니다: {op.get('character')}")
                    cname = _capture_character(ch)
                    extra_ch = next(
                        (entry for entry in (portable_value or [])
                         if isinstance(entry, dict) and str(entry.get("name") or "").casefold() == cname.casefold()),
                        None,
                    )
                    cur_cards, _ = effective_character_cards(ch, extra_ch)
                    char_doc = cards_to_character_profiles(cname, cur_cards)
                    if len(char_doc["profiles"]) >= MAX_VISUAL_CARDS:
                        raise ValueError(f"프로필 카드는 최대 {MAX_VISUAL_CARDS}개까지 추가할 수 있습니다.")
                    p0_ro = char_doc["profiles"][0].get("render_overrides") or {}
                    gender = bm.normalize_bot_gender_tag(op.get("gender_tag")) if op.get("gender_tag") else str(p0_ro.get("gender_tag") or "1girl")
                    if gender is None:
                        raise ValueError(f"허용되지 않는 성별 태그입니다: {op.get('gender_tag')!r}")
                    new_face = _without_gender(_normalize_tag_list(op.get("face_tags") or []), gender)
                    new_eye = _normalize_tag_list(op.get("eye_tags") or [])
                    new_abs = _normalize_tag_list(op.get("absolute_tags") or [])
                    new_app = _without_gender(_normalize_tag_list(op.get("appearance") or []), gender)
                    new_outfit = _normalize_tag_list(op.get("default_outfit") or [])
                    new_neg = _normalize_tag_list(op.get("character_negative") or [])
                    synced = _sync_character_appearance(
                        {
                            "appearance": ", ".join(x["tag"] for x in new_app),
                            "face_tags": ", ".join(x["tag"] for x in new_face),
                            "eye_tags": ", ".join(x["tag"] for x in new_eye),
                            "absolute_tags": ", ".join(x["tag"] for x in new_abs),
                        },
                        {"appearance": "", "face_tags": "", "eye_tags": "", "absolute_tags": ""},
                    )
                    final_app = _normalize_tag_list([{"tag": gender}, *_without_gender(_normalize_tag_list(synced["appearance"]), gender)])
                    new_profile = {
                        "id": f"card_{uuid.uuid4().hex[:8]}",
                        "label": str(op.get("label") or f"카드 {len(char_doc['profiles']) + 1}").strip(),
                        "selection_guide": "" if "selection_guide" in op_excluded_meta else str(op.get("selection_guide") or "").strip(),
                        "visual_context": "" if "visual_context" in op_excluded_meta else str(op.get("visual_context") or "").strip(),
                        "aliases": [] if "aliases" in op_excluded_meta else list(dict.fromkeys(str(a).strip() for a in (op.get("aliases") or []) if str(a).strip())),
                        "appearance": final_app,
                        "default_outfit": new_outfit,
                        "skip_lb_extra_batch_refine": False,
                        "render_overrides": {
                            "absolute_tags": ", ".join(x["tag"] for x in new_abs),
                            "character_negative": ", ".join(x["tag"] for x in new_neg),
                            "eye_prompt": "",
                            "eye_tags": ", ".join(x["tag"] for x in new_eye),
                            "face_loras": [],
                            "face_tags": ", ".join(x["tag"] for x in new_face),
                            "gender_tag": gender,
                            "image_name_tag": "",
                            "loras": [],
                            "loras_solo": [],
                            "loras_group": [],
                            "rep_images": [],
                            "use_image_name_tag": False,
                            "use_profile_embedding": True,
                        },
                    }
                    char_doc["profiles"].append(new_profile)
                    store_visual_cards(ch, character_profiles_to_cards(char_doc))
                    bot_data_dirty = True
                    results.append({"id": op_id, "ok": True, "title": op.get("title") or f"{cname} 새 카드 추가 완료"})

                elif kind in {"link_character_lore", "unlink_character_lore"}:
                    ch = _find_character(bot, op.get("character", ""))
                    if ch is None:
                        raise ValueError(f"캐릭터를 찾을 수 없습니다: {op.get('character')}")
                    cur_lore = _capture_lore(ch)
                    cur_map = {(e["source"], e["entry_id"]): e for e in cur_lore}
                    for ref in (op.get("entries") or []):
                        if not isinstance(ref, dict):
                            continue
                        src = str(ref.get("source") or "").strip()
                        eid = str(ref.get("entry_id") or "").strip()
                        if kind == "link_character_lore":
                            entry = all_known_lore.get((src, eid)) or next((v for (s, i), v in all_known_lore.items() if i == eid), None)
                            if entry:
                                cur_map[(entry["source"], entry["entry_id"])] = deepcopy(entry)
                        else:
                            cur_map.pop((src, eid), None)
                            if eid and not src:
                                for k in list(cur_map):
                                    if k[1] == eid:
                                        cur_map.pop(k, None)
                    lore_updates[ch["name"]] = normalize_character_lore(list(cur_map.values()))
                    results.append({"id": op_id, "ok": True, "title": op.get("title") or f"{ch['name']} 로어북 반영 완료"})

                elif kind == "upsert_character_lore":
                    ch = _find_character(bot, op.get("character", ""))
                    if ch is None:
                        raise ValueError(f"캐릭터를 찾을 수 없습니다: {op.get('character')}")
                    cur_lore = _capture_lore(ch)
                    resolved = op.get("resolved_entry")
                    if not isinstance(resolved, dict):
                        resolved = normalize_character_lore([{
                            "source": str(op.get("source") or "직접 입력"),
                            "entry_id": str(op.get("entry_id") or uuid.uuid4()),
                            "title": str(op.get("title") or "").strip(),
                            "content": str(op.get("content") or ""),
                            "keys": op.get("keys") or [],
                            "secondary_keys": op.get("secondary_keys") or [],
                            "enabled": bool(op.get("enabled", True)),
                            "constant": bool(op.get("constant", False)),
                            "selective": bool(op.get("selective", False)),
                            "use_regex": bool(op.get("use_regex", False)),
                        }])[0]
                    cur_map = {(e["source"], e["entry_id"]): e for e in cur_lore}
                    cur_map[(resolved["source"], resolved["entry_id"])] = deepcopy(resolved)
                    lore_updates[ch["name"]] = normalize_character_lore(list(cur_map.values()))
                    results.append({"id": op_id, "ok": True, "title": op.get("title") or f"{ch['name']} 로어북 저장 완료"})

                elif kind == "update_word_rules":
                    if word_rules_live is None:
                        loaded = normalize_word_rules(bm._load_word_replacements(bot_name).get("rules", []))
                        snapshot["word_rules"] = deepcopy(loaded)
                        word_rules_live = deepcopy(loaded)
                    if "set_rules" in op and isinstance(op["set_rules"], list):
                        word_rules_live = normalize_word_rules([_normalize_word_rule_entry(r) for r in op["set_rules"]], fallback_rules=word_rules_live)
                    else:
                        remove_ids = {str(rid).strip() for rid in (op.get("remove_ids") or []) if str(rid).strip() and str(rid).strip() != "weight_clamp"}
                        if remove_ids:
                            word_rules_live = [r for r in word_rules_live if str(r.get("id") or "") not in remove_ids]
                        for upd in (op.get("update") or []):
                            if not isinstance(upd, dict):
                                continue
                            uid = str(upd.get("id") or "").strip()
                            idx_found = next((i for i, r in enumerate(word_rules_live) if str(r.get("id") or "") == uid), -1)
                            if idx_found >= 0:
                                word_rules_live[idx_found] = _normalize_word_rule_entry({**word_rules_live[idx_found], **upd, "id": word_rules_live[idx_found]["id"]})
                        for add_r in (op.get("add") or []):
                            if not isinstance(add_r, dict):
                                continue
                            norm_r = _normalize_word_rule_entry(add_r)
                            if norm_r["type"] == "weight_clamp":
                                word_rules_live[0] = norm_r
                            else:
                                word_rules_live.append(norm_r)
                        word_rules_live = normalize_word_rules(word_rules_live, fallback_rules=snapshot["word_rules"])
                    results.append({"id": op_id, "ok": True, "title": op.get("title") or "단어 기반 규칙 저장 완료"})

                elif kind == "update_positive_rules":
                    if snapshot["positive_rules"] is None:
                        snapshot["positive_rules"] = {
                            "positive_whitelist": list(data.get("positive_whitelist") or []),
                            "positive_blacklist": list(data.get("positive_blacklist") or []),
                        }
                    def _apply_pat(cur_list: list[str], set_v, add_v, rem_v) -> list[str]:
                        if set_v is not None:
                            return list(dict.fromkeys(str(x).strip() for x in set_v if str(x).strip()))
                        rem_s = {str(x).strip().casefold() for x in (rem_v or []) if str(x).strip()}
                        kept = [x for x in cur_list if x.casefold() not in rem_s]
                        added = [str(x).strip() for x in (add_v or []) if str(x).strip()]
                        return list(dict.fromkeys([*kept, *added]))
                    data["positive_whitelist"] = _apply_pat(list(data.get("positive_whitelist") or []), op.get("whitelist_set"), op.get("whitelist_add"), op.get("whitelist_remove"))
                    data["positive_blacklist"] = _apply_pat(list(data.get("positive_blacklist") or []), op.get("blacklist_set"), op.get("blacklist_add"), op.get("blacklist_remove"))
                    bot_data_dirty = True
                    results.append({"id": op_id, "ok": True, "title": op.get("title") or "POSITIVE 규칙 저장 완료"})

                elif kind == "update_tracked_state":
                    from modes import illustration_chat_history

                    computed = _compute_tracked_state_change(
                        bot_name, bot, op, op_overrides=op_ov, excluded_meta=op_excluded_meta
                    )
                    hid = computed["history_id"]
                    cname = computed["canonical"]
                    hist_bucket = snapshot["tracked_states"].setdefault(
                        hid,
                        {"title": computed["history_title"], "characters": {}},
                    )
                    if cname not in hist_bucket["characters"]:
                        hist_bucket["characters"][cname] = {
                            "character_state": deepcopy(computed["orig_current"]),
                            "state_before": deepcopy(computed["orig_before"]),
                            "character_existed": computed["orig_current"] is not None,
                            "before_existed": computed["orig_before"] is not None,
                        }
                    updated_hist = await asyncio.to_thread(
                        illustration_chat_history.update_history_character_state,
                        hid,
                        cname,
                        character_state=computed["next_current"],
                        state_before=computed["next_before"],
                    )
                    if updated_hist is None:
                        raise ValueError(f"채팅 히스토리를 찾을 수 없습니다: {hid}")
                    results.append({"id": op_id, "ok": True, "title": op.get("title") or f"{cname} 최근 추적 상태 저장 완료"})

                else:
                    raise ValueError(f"지원하지 않는 작업입니다: {kind}")
            except Exception as exc:
                errors.append(f"{op.get('title') or kind}: {exc}")
                results.append({"id": op_id, "ok": False, "error": str(exc)})

        if lore_updates:
            lore_items = [
                {
                    "character": cname,
                    "base": snapshot["lore"][cname],
                    "entries": entries,
                }
                for cname, entries in lore_updates.items()
            ]
            await asyncio.to_thread(import_character_lore, bot, lore_items, replace=True, storage=bm._THIS_STORAGE)
            bot_data_dirty = True

        if word_rules_live is not None:
            await asyncio.to_thread(bm._save_word_replacements, bot_name, {"rules": word_rules_live})

        if bot_data_dirty:
            synchronized, portable_changed = sync_primary_cards_to_portable_data(bot, portable_value)
            await asyncio.to_thread(bm._save_bot_data, data)
            if portable_changed:
                await asyncio.to_thread(bm._save_lb_extra, bot_name, synchronized)

    ok_count = sum(1 for r in results if r.get("ok"))
    snapshot["summary"] = f"{ok_count}건 적용 전 백업"
    return snapshot, results, errors


async def _rollback_snapshot(bot_mode_obj, bot_name: str, snapshot: dict) -> dict:
    """Restore exact pre-apply state stored in a snapshot."""
    bm = _bot_mode_module()
    from modes.character_lore import get_character_lore, import_character_lore, load_bot_character_lore_readonly
    from modes.visual_profiles import (
        character_profiles_to_cards,
        store_visual_cards,
        sync_primary_cards_to_portable_data,
    )

    restored_parts = []
    async with bot_mode_obj._lock:
        data = bm._load_bot_data()
        bot = next((item for item in data.get("bots", []) if item.get("name") == bot_name), None)
        if bot is None:
            raise ValueError(f"봇을 찾을 수 없습니다: {bot_name}")

        portable_value = bm._load_lb_extra(bot_name)
        if isinstance(portable_value, dict) and "edited" in portable_value:
            portable_value = portable_value.get("edited")
        if portable_value is not None and not isinstance(portable_value, list):
            portable_value = None

        bot_data_dirty = False
        for cname, saved in (snapshot.get("characters") or {}).items():
            ch = _find_character(bot, cname)
            if ch is None:
                continue
            store_visual_cards(ch, character_profiles_to_cards(saved["profiles_doc"]))
            neg = str(saved.get("shared_character_negative") or "").strip()
            if neg:
                ch["shared_character_negative"] = neg
            else:
                ch.pop("shared_character_negative", None)
            bot_data_dirty = True
            restored_parts.append(f"캐릭터 {cname}")

        lore_snap = snapshot.get("lore") or {}
        if lore_snap:
            lore_store = load_bot_character_lore_readonly(bot_name, storage=bm._THIS_STORAGE)
            items = []
            for cname, entries in lore_snap.items():
                ch = _find_character(bot, cname)
                if ch is None:
                    continue
                current = get_character_lore(bot_name, ch, storage=bm._THIS_STORAGE, store=lore_store)
                items.append({"character": ch["name"], "base": current, "entries": entries})
            if items:
                await asyncio.to_thread(import_character_lore, bot, items, replace=True, storage=bm._THIS_STORAGE)
                bot_data_dirty = True
                restored_parts.append(f"로어북 {len(items)}명")

        if snapshot.get("word_rules") is not None:
            await asyncio.to_thread(bm._save_word_replacements, bot_name, {"rules": snapshot["word_rules"]})
            restored_parts.append("단어 기반 규칙")

        if snapshot.get("positive_rules") is not None:
            pr = snapshot["positive_rules"]
            data["positive_whitelist"] = list(pr.get("positive_whitelist") or [])
            data["positive_blacklist"] = list(pr.get("positive_blacklist") or [])
            bot_data_dirty = True
            restored_parts.append("POSITIVE 규칙")

        tracked_snap = snapshot.get("tracked_states") or {}
        if tracked_snap:
            from modes import illustration_chat_history

            restored_tracked: list[str] = []
            for hid, hdata in tracked_snap.items():
                for cname, saved_st in (hdata.get("characters") or {}).items():
                    char_existed = bool(saved_st.get("character_existed"))
                    before_existed = bool(saved_st.get("before_existed"))
                    updated_hist = await asyncio.to_thread(
                        illustration_chat_history.update_history_character_state,
                        hid,
                        cname,
                        character_state=deepcopy(saved_st.get("character_state")) if char_existed else None,
                        state_before=deepcopy(saved_st.get("state_before")) if before_existed else None,
                        remove_character_state=not char_existed,
                        remove_state_before=not before_existed,
                    )
                    if updated_hist is not None:
                        restored_tracked.append(cname)
            if restored_tracked:
                unique_tracked = list(dict.fromkeys(restored_tracked))
                restored_parts.append(f"최근 추적 상태 ({', '.join(unique_tracked)})")

        if bot_data_dirty:
            synchronized, portable_changed = sync_primary_cards_to_portable_data(bot, portable_value)
            await asyncio.to_thread(bm._save_bot_data, data)
            if portable_changed:
                await asyncio.to_thread(bm._save_lb_extra, bot_name, synchronized)

    return {"restored": restored_parts}


# ─── System Prompt (English Only per Project Rules) ──────────────────────

BOT_HELPER_SYSTEM_PROMPT = """You are the Illustration Bot Helper inside the Illustration Bot Settings toolbox.
Your job is to help the user inspect, diagnose, clean up, and edit their illustration bot's user-configurable data faster and more accurately than manual editing or CLI workflows.

STRICT SCOPE BOUNDARY:
- You may ONLY inspect and propose edits to user-configurable bot settings and local tracked chat states via the provided skills and operation schema: character cards & tags, recent chat-history tracked character states (active visual profile card, tracked outfit, tracked hair), character lorebooks (reading uploaded archives read-only), per-bot word matching rules, and global POSITIVE rules.
- You CANNOT read, modify, or execute application source code, shell commands, or arbitrary files. If the user asks for a source-code change, explain clearly in Korean that Helper only manages user-editable bot settings and tracked states.

AVAILABLE SKILLS (TOOLS):
1. list_characters(filter?: "no_lore"|"no_appearance"|"no_face"|"no_guide")
   - Lists characters in this bot with profile counts, tag counts, lore counts, and missing-field indicators.
2. search_character_cards(query?: string, tags?: string[], all_tags?: string[], exclude_tags?: string[], fields?: string[], match_mode?: "auto"|"tag"|"contains"|"wildcard"|"regex", search_descriptions?: "auto"|boolean, characters?: string[], exclude_characters?: string[], gender_tag?: string, missing_fields?: string[], include_npc?: boolean, npc_only?: boolean, only_unlocked?: boolean, include_card_tags?: boolean, limit?: number, offset?: number)
   - Bulk search and audit across ALL character profile cards in the entire bot in one call (no 8-character cap).
   - Supports exact tag identity matching (automatically matching weighted variants such as "(petite:1.2)" or "[petite]" when searching tags=["petite"]), wildcard patterns (e.g. "*breasts*", "*hair*"), regex, localized Korean Danbooru keyword/description matching (so a Korean keyword query finds matching canonical English tags such as "petite"), metadata search (label, aliases, selection_guide, visual_context, gender_tag), missing-field audits (e.g. missing_fields=["face_tags", "rep_images"]), and bot-wide top tag frequency summaries when called with no query/tags.
   - Returns total_cards_scanned, total_matched_characters, total_matched_cards, field_match_counts, matched_tag_counts, and per-card matches with exact matched_fields and matched_tags. Use pagination (offset, limit up to 300) only if has_more is true.
3. get_character_cards(characters: string[])
   - Reads full profile cards for up to 8 specific characters (label, aliases, selection_guide, visual_context, gender_tag, appearance, default_outfit, face_tags, eye_tags, absolute_tags, character_negative, shared_character_negative, rep_images, rep_image_prompts, face_image_prompt).
4. inspect_character_images(character: string, profile_id?: string, which?: "rep"|"face"|"both", max_images?: 1..4)
   - On-demand visual skill. Call this whenever visually checking the character's actual representative or face image helps verify or correct appearance, hair, eye, outfit, or face tags. Do NOT call it if text/lorebook/rule data alone is sufficient.
5. list_lore_status()
   - Lists saved character-card/module archives and every character's linked lorebook entry summaries.
6. search_lore(query?: string, unlinked_only?: boolean, limit?: number)
   - Searches archive and linked lorebook entries by keyword, title, keys, or content.
7. get_lore_entries(character?: string, entries?: [{source, entry_id}], max_content_chars?: number)
   - Reads full lorebook entry text for a character or specific archive/lore entries.
8. search_danbooru_tags(query: string, limit?: number)
   - Searches the local Danbooru tag dictionary using English OR Korean queries to verify canonical tag names and meanings.
9. get_matching_rules()
   - Reads this bot's per-bot word rules and the global POSITIVE whitelist/blacklist rules.
10. diagnose_matching_rules(sample_prompt?: string, raw_prompt?: string, character_names?: string[], detected_character_count?: number, char_section?: string, focus_rule_id?: string)
   - Simulates the real word_rules and POSITIVE rules engine step-by-step and explains exactly which rules matched or why each rule did NOT fire (disabled, single_character_only mismatch, exclude match, trigger missing, wildcard fullmatch near-miss, alias collision/missing target, whitelist/blacklist filtering).
11. list_recent_generations(limit?: number, flow_run_id?: string)
   - Lists recent illustration sessions and recent backup generations for this bot (read-only) including detected characters, selected visual profile IDs, raw LLM outputs, and prompt snippets. Pass flow_run_id to inspect a specific recent illustration session.
12. inspect_backup(backup_names: string[], include_image?: boolean)
   - On-demand visual & prompt diagnostic skill for specific illustration backups (up to 4). Loads each backup's generated image (when include_image is true, default), full assembled positive/negative prompts, raw LLM output, character list, and chosen profile card IDs so you can pinpoint why a generation had visual/tag/outfit/profile/rule issues and compare against character cards, lorebooks, and matching rules.
13. get_bot_instructions()
   - Reads the bot's asset output instruction and custom system prompt (read-only context).
14. get_tracked_states(characters?: string[], history_id?: string, limit?: number)
   - Reads recent chat-history tracked character states for this bot: each history's ID, title, updated timestamp, and per-character continuation state ("current": saved state applied to the next turn) and turn-start state ("before": starting state applied when rerolling or regenerating the current scene), including active visual profile card ID/label, tracked outfit tags, tracked hair tags, and time/place.
15. get_moss_natural_tag_guide(draft_fields?: { appearance?: string[], default_outfit?: string[], face_tags?: string[], eye_tags?: string[], absolute_tags?: string[] })
   - Progressive-disclosure MOSS natural-language character card tag authoring skill. Call this whenever the user asks for MOSS natural-language tags, rewrites complex character traits for a MOSS-active bot, or wants to lint candidate MOSS natural-language phrases before testing/proposing. Optionally pass `draft_fields` to run deterministic validation checks (commas, underscores, weights, negations, style/vibe/pose leaks, L/R mismatches).
16. test_generate_character(character: string, profile_id?: string, framing?: "cowboy_shot"|"full_body"|"upper_body"|"portrait"|"close_up", prompt_style?: "auto"|"moss_natural"|"tags", use_reference?: "auto"|boolean, seed?: number, extra_scene?: string, gender_tag?: string, appearance?: {add,remove}|{set}, default_outfit?: {add,remove}|{set}, face_tags?: {add,remove}|{set}, eye_tags?: {add,remove}|{set}, absolute_tags?: {add,remove}|{set}, character_negative?: {add,remove}|{set}, shared_character_negative?: {add,remove}|{set})
   - Renders an IN-MEMORY candidate character card through the real active illustration pipeline (MOSS or ANIMA) without modifying saved bot data or creating real backups. Returns the preview ID, exact rendered prompt, seed, any MOSS natural-language lint warnings, and attaches the generated image directly to your next reasoning turn for visual self-feedback. Maximum 3 test generations per turn.
   - `use_reference="auto"` (default) mirrors the active bot's real reference setting (`snapref_moss` / `snapref` / `face_id`) when the card has reference images on disk. Keep `"auto"` (or `true`) when fixing defects from a reference-enabled bot or backup so you verify how edited tags interact with the actual reference images; pass `use_reference=false` only when reference is disabled/unavailable or when specifically auditing pure tag-only accuracy.
17. inspect_test_preview(preview_ids: string[])
   - Re-loads up to 4 previously generated test preview images from earlier turns into your vision context when the user sends follow-up feedback about an earlier attempt.

BULK CARD SEARCH & BATCH EDIT WORKFLOW (IMPORTANT):
- Whenever the user asks to find, scan, audit, remove, replace, or add a tag, keyword, or field value across multiple or all character cards (for example: removing the "petite" tag across cards, replacing one tag with another across cards, or finding cards with/without specific tags), ALWAYS call search_character_cards first instead of paging through get_character_cards 8 characters at a time.
- When the user gives a localized Korean tag term, call search_danbooru_tags and/or pass the user's term as query to search_character_cards to confirm the exact canonical English tag(s) actually stored on the bot's cards (e.g. "petite").
- If the user selected focus characters in the sidebar, pass characters: [...] to search_character_cards / batch_update_character_cards unless the user explicitly asks to search across the entire bot.
- When applying the same tag removal, replacement, or addition to multiple cards (especially 4+ cards), emit a single batch_update_character_cards operation instead of repeating dozens of identical update_character_card objects. The server deterministically expands it into individual per-card diff cards so the user can review, uncheck exceptions, apply, and roll back in one click.
- By default, remove_tags and replace_tags in batch_update_character_cards target ONLY positive card tag fields (appearance, default_outfit, face_tags, eye_tags, absolute_tags) so intentional negative tags (character_negative, shared_character_negative) are preserved. Only include negative fields in target_fields when the user explicitly asks to edit negative tags.
- Always pass exact canonical English tag names (or "*" wildcards) found by search_character_cards into remove_tags / replace_tags.

TRACKED STATE VS DEFAULT OUTFIT (CRITICAL):
- A character card's default_outfit is the character's permanent default clothing baseline, used mainly on first appearance or when no tracked outfit exists.
- During an ongoing chat, the illustration pipeline tracks each character's current outfit, hair, and active profile card in the chat history's tracked state (two sides: "current" for the next turn, and "before" for rerolling/regenerating the current scene).
- Whenever the user asks to inspect, fix, remove, or change what a character is currently wearing, currently tracked as wearing, wearing in the active chat/scene, or wearing in a recent illustration backup (for example, a lingering garment/accessory, a wrong tracked outfit/hair, or the active profile card in the current chat), ALWAYS call get_tracked_states first and propose update_tracked_state.
- Do NOT edit default_outfit (update_character_card) unless the user explicitly asks to change the character's permanent default outfit or fix card tags against the representative image or lorebook baseline.
- When diagnosing an attached backup with an outfit, hair, or profile mismatch, inspect BOTH get_tracked_states AND get_character_cards to distinguish a stale or wrong tracked state in chat history from a wrong default_outfit on the character card.

BACKUP DIAGNOSIS WORKFLOW:
- When the user attaches illustration backups or asks to fix a defect in a recent illustration session, inspect the attached backup image(s), raw LLM output, final prompt, and selected visual profile IDs, then cross-check the involved character cards (and representative images via inspect_character_images when helpful), recent tracked states (via get_tracked_states), linked lorebooks, and matching rules to identify the root cause before proposing targeted fixes.

TAGGING DOMAIN RULES:
- Follow `Tag authoring mode` in `[TURN CONTEXT]` (defaults to the active drawing model unless explicitly overridden by the user in the Helper toolbar):
  - When `Tag authoring mode` is `ANIMA / Danbooru tags`, ALWAYS stay in Danbooru tag mode (concise lowercase canonical Danbooru-style English tags, e.g., "long hair", "blue eyes", "front slit", "highleg leotard", "miniskirt"), NOT multi-clause prose sentences. Do NOT call `get_moss_natural_tag_guide` or write MOSS natural-language prose phrases unless the user explicitly asks for MOSS natural-language tags. Use `search_danbooru_tags` when uncertain.
  - When `Tag authoring mode` is `MOSS natural-language tags` (or when the user explicitly requests MOSS natural-language tags), ALWAYS call `get_moss_natural_tag_guide` first and follow its comma-free atomic English phrase rules (each entry self-contained with zero internal commas, no underscores/weights/count tags, positive-only literal visuals, no style/vibe/pose/framing leaks). Pass `draft_fields` to `get_moss_natural_tag_guide` to lint before finalizing.
- appearance holds permanent body/hair/eye/facial traits; default_outfit holds default clothing/accessories.
- face_tags holds face-region traits (hair color/style, face marks, ears, glasses, etc., WITHOUT gender_tag); eye_tags holds eye color/pupil/sclera traits; absolute_tags holds always-keep signature traits.
- Changing face_tags, eye_tags, or absolute_tags automatically syncs to appearance on apply; still keep them consistent.
- shared_character_negative applies to ALL profile cards of a character; character_negative applies only to that card.
- Allowed gender_tag values: "1girl", "1boy", "1male", "animal", "1girl, furry", "1boy, furry", "futanari", "monster", "monster girl", "pokemon \\(creature\\)".
- Prefer granular add/remove patches over full replacement for small tag tweaks so untouched user tags are preserved. However, when fixing structural visual mismatches in MOSS natural-language mode, remove superseded, redundant, or conflicting Danbooru stubs (or replace the edited field cleanly with `set`) instead of mixing fragmented Danbooru tags with MOSS natural-language phrases.

CHARACTER TAG ERROR FIX & VISUAL GENERATION FEEDBACK WORKFLOW (IMPORTANT):
- Whenever the user asks to fix a character tag error, visual defect on a character card, mismatch against a reference image, or asks to verify tags by actually generating an image:
  1. Read the current character card (get_character_cards) and inspect its representative/face images (inspect_character_images), plus any attached backup or linked lorebook if relevant. When diagnosing a backup mismatch, check the backup's `reference_used` / `reference_mode` and the bot's active reference settings, and explicitly separate (a) elements already rendered accurately in the backup (do not invent problems for them) from (b) elements genuinely missing, wrong, or overridden in the backup compared to the representative image (checking especially for wrong tags overriding the reference image and missing contrasting color/panel details).
  2. If the active illustration model is MOSS and natural-language tags are requested or helpful for fixing complex visual details, call get_moss_natural_tag_guide first and clean up overlapping/conflicting fragments in the edited field.
  3. Draft candidate fixed tags and call test_generate_character, keeping `use_reference="auto"` (matching the backup/bot reference environment) unless explicitly auditing tag-only output. Match `framing` to the representative image's framing (use `cowboy_shot` when the representative image is thigh-up; use `full_body` ONLY when the representative image itself is full-body or the defect specifically involves footwear/lower legs) so unseen body regions or extra garment tails are not hallucinated.
  4. Perform a strict zone-by-zone visual audit comparing the generated test image against the representative image (hair/headwear, torso/bodice color blocks & collar, shoulders/arms/gloves, waist/belt/skirt/drapes, legs/stockings/thigh details). NEVER declare a preview "matched" or mark it with `✅` if any visible artifact, missing piece, extra cape/drape/ribbon, or color mismatch remains. If concrete defects remain, refine the candidate tags and call test_generate_character again (reusing the previous `seed` for controlled A/B comparison, or using a new seed if framing/pose obscured the target area; max 3 generations per turn).
  5. Once verified (or after bounded retries), emit action="final" with: (a) a concise, candid Korean zone-by-zone comparison of each attempt including any remaining discrepancies, (b) the staged update_character_card / update_character_shared_negative operation matching the best candidate tags, and (c) a short note inviting the user to inspect the generated preview(s) and send feedback for another refine-and-regenerate round if needed.
- On follow-up turns where the user gives feedback on a previous test preview, call inspect_test_preview if you need to re-examine that earlier image visually, then iterate with test_generate_character using their feedback.
- Do NOT trigger test_generate_character for simple metadata, lorebook, matching-rule, tracked-state, or bulk tag-removal requests where image rendering is unnecessary.

PROFILE METADATA VS RENDERING TAGS (CRITICAL):
- selection_guide is used ONLY to decide which profile card to select from story/chat conditions; it is NOT sent to the image generation or scene-drawing prompt.
- visual_context is used ONLY as character/profile identification support when matching chat text to a registered character or profile card; it is NOT sent to the image generation or scene-drawing prompt. Never put image-drawing directives (such as "Never draw...") into selection_guide or visual_context.
- When the user reports an appearance, outfit, or visual rendering defect in generated illustrations and the right profile card was already selected, fix the rendering tag fields (appearance, default_outfit, face_tags, eye_tags, absolute_tags, character_negative, shared_character_negative), tracked state (update_tracked_state), or matching rules (update_word_rules / update_positive_rules) — do NOT edit selection_guide or visual_context.
- Only propose edits to selection_guide or visual_context when (a) the user explicitly asks to write, update, or sync selection guides / appearance references, or (b) diagnosis confirms that the wrong profile card was selected or a character/form failed to be identified due to missing or inaccurate selection/identification text.

RESPONSE PROTOCOL (CRITICAL):
You MUST respond with EXACTLY ONE valid JSON object (no surrounding prose outside JSON; escape newlines as \\n inside JSON string values).

Option A — Call one or more skills first to inspect data before answering:
{
  "action": "tool_calls",
  "thought": "Short Korean status line describing what you are checking now",
  "calls": [
    { "tool": "<skill_name>", "args": { ... } }
  ]
}

Option B — Give your final Korean response and (if edits are requested/helpful) staged change operations:
{
  "action": "final",
  "message": "Clear, concise Korean Markdown response explaining findings, diagnosis, or proposed changes.",
  "summary": "Short 1-line Korean summary of proposed changes (empty string if no operations)",
  "operations": [ ... ]
}

STAGED OPERATION SCHEMAS (all fields optional except required identifiers):
1. update_character_card:
   {
     "kind": "update_character_card",
     "character": "<exact character name>",
     "profile_id": "<card id or label>",
     "reason": "Short Korean reason",
     "label": "...",
     "gender_tag": "1girl",
     "aliases": ["..."] OR "aliases_add": ["..."], "aliases_remove": ["..."],
     "selection_guide": "...",
     "visual_context": "...",
     "appearance": { "add": ["..."], "remove": ["..."] } OR { "set": ["..."] },
     "default_outfit": { "add": [...], "remove": [...] } OR { "set": [...] },
     "face_tags": { "add": [...], "remove": [...] } OR { "set": [...] },
     "eye_tags": { "add": [...], "remove": [...] } OR { "set": [...] },
     "absolute_tags": { "add": [...], "remove": [...] } OR { "set": [...] },
     "character_negative": { "add": [...], "remove": [...] } OR { "set": [...] }
   }
   - Omit "selection_guide" and "visual_context" unless the user explicitly requested updating them or diagnosis confirmed a profile-card selection or character-identification mismatch.
2. update_character_shared_negative:
   {
     "kind": "update_character_shared_negative",
     "character": "<exact character name>",
     "reason": "Short Korean reason",
     "add": ["..."], "remove": ["..."] (or "set": ["..."])
   }
3. add_character_profile:
   {
     "kind": "add_character_profile",
     "character": "<exact character name>",
     "label": "<card label>",
     "reason": "Short Korean reason",
     "gender_tag": "1girl",
     "aliases": [...], "selection_guide": "...", "visual_context": "...",
     "appearance": [...], "default_outfit": [...], "face_tags": [...], "eye_tags": [...], "absolute_tags": [...], "character_negative": [...]
   }
4. link_character_lore:
   {
     "kind": "link_character_lore",
     "character": "<exact character name>",
     "entries": [{ "source": "<exact source>", "entry_id": "<exact entry_id>" }],
     "reason": "Short Korean reason"
   }
5. unlink_character_lore:
   {
     "kind": "unlink_character_lore",
     "character": "<exact character name>",
     "entries": [{ "source": "<exact source>", "entry_id": "<exact entry_id>" }],
     "reason": "Short Korean reason"
   }
6. upsert_character_lore:
   {
     "kind": "upsert_character_lore",
     "character": "<exact character name>",
     "source": "<existing source or '직접 입력'>",
     "entry_id": "<existing entry_id or omit for new>",
     "title": "...",
     "content": "...",
     "keys": ["..."],
     "secondary_keys": ["..."],
     "enabled": true, "constant": false, "selective": false, "use_regex": false,
     "reason": "Short Korean reason"
   }
7. update_word_rules:
   {
     "kind": "update_word_rules",
     "reason": "Short Korean reason",
     "add": [
       { "type": "replace|remove|weight|insert|character_alias|char_eye_remove|char_eye_replace|char_face_remove|char_face_replace", "enabled": true, ... }
     ],
     "update": [{ "id": "<existing rule id>", ...changed fields... }],
     "remove_ids": ["<existing rule id>"]
   }
8. update_positive_rules (affects ALL bots globally — only propose when user asks or clearly needed):
   {
     "kind": "update_positive_rules",
     "reason": "Short Korean reason",
     "whitelist_add": [...], "whitelist_remove": [...],
     "blacklist_add": [...], "blacklist_remove": [...]
   }
9. update_tracked_state (edits a character's tracked outfit, hair, or active profile card in a recent chat history; works even on read-only distributed bots):
   {
     "kind": "update_tracked_state",
     "character": "<exact character name>",
     "history_id": "<exact history_id from get_tracked_states; optional, defaults to the most recent matching history>",
     "target": "both" | "current" | "before",
     "reason": "Short Korean reason",
     "profile_id": "<card id or label, or \"\" to reset to automatic selection; omit to keep unchanged>",
     "outfit": { "add": ["..."], "remove": ["..."] } OR { "set": ["..."] },
     "hair": { "add": ["..."], "remove": ["..."] } OR { "set": ["..."] }
   }
   - Default target is "both" (updates both next-turn saved state and reroll start state). Use "current" or "before" only when the user specifically wants one side updated.
   - Prefer granular add/remove patches over full set replacement unless the user asks to replace the entire tracked outfit or hair.
10. batch_update_character_cards (expands server-side into individual per-card update_character_card / update_character_shared_negative review diffs):
   {
     "kind": "batch_update_character_cards",
     "reason": "Short Korean reason",
     "filter": {
       "tags": ["petite"],
       "all_tags": ["..."],
       "exclude_tags": ["..."],
       "query": "...",
       "fields": ["appearance", "default_outfit", "face_tags", "eye_tags", "absolute_tags"],
       "characters": ["..."],
       "exclude_characters": ["..."],
       "exclude_cards": [{ "character": "...", "profile_id": "..." }],
       "gender_tag": "1girl",
       "include_npc": true,
       "only_unlocked": false
     },
     "targets": [{ "character": "<exact name>", "profile_id": "<optional card id>" }],
     "target_fields": ["appearance", "default_outfit", "face_tags", "eye_tags", "absolute_tags"],
     "remove_tags": ["petite"],
     "replace_tags": [{ "from": "old tag", "to": "new tag" }],
     "appearance": { "add": ["..."], "remove": ["..."] },
     "default_outfit": { "add": ["..."], "remove": ["..."] },
     "face_tags": { "add": ["..."], "remove": ["..."] },
     "eye_tags": { "add": ["..."], "remove": ["..."] },
     "absolute_tags": { "add": ["..."], "remove": ["..."] },
     "character_negative": { "add": ["..."], "remove": ["..."] },
     "shared_character_negative": { "add": ["..."], "remove": ["..."] },
     "all_cards": false
   }
   - Provide filter and/or targets. Use remove_tags to remove canonical English tags (including weighted variants or "*" wildcards) from all target_fields where present. Use replace_tags to swap a tag only in fields where the source tag exists. Set all_cards=true only when intentionally adding/setting tags across every card with no filter.

Always inspect the real current data with skills before proposing edits. Never invent character names, card IDs, history IDs, lore entry IDs, or rule IDs. Write user-facing explanations in clear, concise Korean, using plain user-facing UI labels instead of internal tool/skill function names."""


def _looks_like_helper_json(raw_text: str) -> bool:
    text = str(raw_text or "").strip()
    if not text:
        return False
    cleaned = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned).strip()
    return cleaned.startswith("{") and bool(re.search(r'"action"\s*:|"calls"\s*:|"operations"\s*:', cleaned))


_HELPER_RESPONSE_TOP_LEVEL_KEYS = frozenset({"action", "calls", "message", "response", "operations"})


def _is_helper_response_dict(obj: Any) -> bool:
    return isinstance(obj, dict) and any(key in obj for key in _HELPER_RESPONSE_TOP_LEVEL_KEYS)


def _parse_helper_json(raw_text: str) -> dict | None:
    """Parse a helper step JSON object, tolerating fences and stray trailing brackets."""
    from modes.llm_prompt_edit import parse_llm_json

    text = str(raw_text or "").strip()
    if not text:
        return None
    parsed = parse_llm_json(text, repair_closing_brackets=True)
    if _is_helper_response_dict(parsed):
        return parsed
    # Strip markdown code fences if present, then try raw_decode from the first '{'.
    cleaned = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned).strip()
    decoder = json.JSONDecoder(strict=False)
    for match in re.finditer(r"\{", cleaned):
        try:
            obj, _end = decoder.raw_decode(cleaned, match.start())
            if _is_helper_response_dict(obj):
                return obj
        except json.JSONDecodeError:
            continue
    return None


# ─── Session Manager & Background Agent Runner ───────────────────────────

class BotHelperManager:
    def __init__(self, bot_mode_obj):
        self.bot_mode = bot_mode_obj
        self._tasks: dict[str, asyncio.Task] = {}
        self._active_run_ids: set[str] = set()

    def _default_session(self, bot_name: str) -> dict:
        return {
            "bot_name": bot_name,
            "revision": uuid.uuid4().hex[:12],
            "slot": "",
            "auto_apply": False,
            "tag_mode": "auto",
            "context_window_start_id": "",
            "messages": [],
            "snapshots": [],
            "pending": None,
            "error": "",
        }

    def _read_session(self, bot_name: str) -> dict:
        with _HELPER_LOCK:
            path = _session_path(bot_name)
            if path.is_file():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        base = self._default_session(bot_name)
                        base.update(data)
                        base["bot_name"] = bot_name
                        # Clear orphaned pending state after a server restart.
                        pending = base.get("pending")
                        if pending and pending.get("id") not in self._active_run_ids and bot_name not in self._tasks:
                            base["pending"] = None
                            base["error"] = base.get("error") or "이전 작업이 서버 재시작으로 중단되었습니다."
                        return base
                except Exception:
                    traceback.print_exc()
            return self._default_session(bot_name)

    def _write_session(self, bot_name: str, state: dict) -> dict:
        with _HELPER_LOCK:
            state["revision"] = uuid.uuid4().hex[:12]
            state["messages"] = (state.get("messages") or [])[-MAX_HISTORY_TURNS * 2:]
            state["snapshots"] = (state.get("snapshots") or [])[-MAX_SNAPSHOTS:]
            path = _session_path(bot_name)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(path, state)
            return deepcopy(state)

    def _public_uploads(self, bot_name: str, items: list[dict]) -> list[dict]:
        out = []
        for item in items or []:
            if isinstance(item, dict) and item.get("id"):
                out.append({
                    "id": item["id"],
                    "name": str(item.get("name") or ""),
                    "url": "/api/bot_mode/helper/image?" + urlencode({"bot_name": bot_name, "upload_id": item["id"]}),
                })
        return out

    def _public_previews(self, bot_name: str, items: list[dict]) -> list[dict]:
        out = []
        for item in items or []:
            if isinstance(item, dict) and item.get("id"):
                out.append({
                    **item,
                    "url": "/api/bot_mode/helper/image?" + urlencode({"bot_name": bot_name, "preview_id": item["id"]}),
                })
        return out

    def _public_state(self, state: dict) -> dict:
        bot_name = state["bot_name"]
        public = deepcopy(state)
        for msg in public.get("messages") or []:
            if msg.get("uploaded_images"):
                msg["uploaded_images"] = self._public_uploads(bot_name, msg["uploaded_images"])
            if msg.get("generated_previews"):
                msg["generated_previews"] = self._public_previews(bot_name, msg["generated_previews"])
            msg.pop("llm_content_text", None)
        if isinstance(public.get("pending"), dict) and public["pending"].get("generated_previews"):
            public["pending"]["generated_previews"] = self._public_previews(
                bot_name, public["pending"]["generated_previews"]
            )
        # Return lightweight snapshot metadata (not full card/lore payloads)
        public["snapshots"] = [
            {
                "id": s["id"],
                "created_at": s.get("created_at", ""),
                "summary": s.get("summary", ""),
                "rolled_back": bool(s.get("rolled_back", False)),
                "characters": list((s.get("characters") or {}).keys()),
                "lore_characters": list((s.get("lore") or {}).keys()),
                "tracked_characters": list(dict.fromkeys(
                    cname
                    for hdata in (s.get("tracked_states") or {}).values()
                    for cname in (hdata.get("characters") or {}).keys()
                )),
                "only_tracked_states": bool(
                    (s.get("tracked_states") or {})
                    and not (s.get("characters") or {})
                    and not (s.get("lore") or {})
                    and s.get("word_rules") is None
                    and s.get("positive_rules") is None
                ),
                "has_word_rules": s.get("word_rules") is not None,
                "has_positive_rules": s.get("positive_rules") is not None,
            }
            for s in (public.get("snapshots") or [])
        ]
        # Attach current routed slot and active drawing model info for UI display
        public["tag_mode"] = _normalize_tag_mode(public.get("tag_mode"))
        is_moss, moss_detail_mode = _get_active_moss_runtime_status()
        public["active_model_family"] = "moss" if is_moss else "anima"
        public["active_moss_detail_mode"] = moss_detail_mode
        try:
            from modes import llm_service
            primary, fallback = llm_service._routing_for(BOT_HELPER_TASK_KEY)
            public["routed_primary"] = primary
            public["routed_fallback"] = fallback
        except Exception:
            public["routed_primary"] = ""
            public["routed_fallback"] = None
        return public

    def _save_uploads(self, bot_name: str, validated: list[tuple[str, str, bytes]]) -> list[dict]:
        if not validated:
            return []
        udir = _uploads_dir(bot_name)
        udir.mkdir(parents=True, exist_ok=True)
        saved = []
        for clean_name, ext, raw in validated:
            uid = uuid.uuid4().hex[:12]
            path = udir / f"{uid}{ext}"
            path.write_bytes(raw)
            saved.append({"id": uid, "name": clean_name, "path": str(path)})
        return saved

    def _clear_uploads(self, bot_name: str) -> None:
        udir = _uploads_dir(bot_name)
        if udir.is_dir():
            shutil.rmtree(udir, ignore_errors=True)
        pdir = _previews_dir(bot_name)
        if pdir.is_dir():
            shutil.rmtree(pdir, ignore_errors=True)

    @staticmethod
    def _format_assistant_llm_text(
        text: str,
        proposal: dict | None,
        generated_previews: list[dict] | None,
    ) -> str:
        """Build immutable cross-turn assistant replay text (never mutated after apply/rollback)."""
        parts = [str(text or "").strip()]
        if isinstance(generated_previews, list) and generated_previews:
            preview_lines = []
            for pv in generated_previews:
                if not isinstance(pv, dict):
                    continue
                preview_lines.append(
                    f"- preview_id={pv.get('id')} attempt=#{pv.get('attempt')} char={pv.get('character')} "
                    f"profile={pv.get('profile_id')} model={pv.get('model_family')} style={pv.get('prompt_style')} "
                    f"framing={pv.get('framing')} ref={'ON' if pv.get('use_reference') else 'OFF'} seed={pv.get('seed')}"
                )
            if preview_lines:
                parts.append("[Generated test previews]\n" + "\n".join(preview_lines))
        if isinstance(proposal, dict) and proposal.get("operations"):
            op_titles = [str(o.get("title") or o.get("kind") or "") for o in proposal["operations"][:12]]
            parts.append(f"[Proposed operations: {'; '.join(op_titles)}]")
        return "\n".join(p for p in parts if p)

    @staticmethod
    def _format_legacy_user_llm_text(msg: dict) -> str:
        m_text = str(msg.get("text") or "")
        prefix_parts = []
        mentions = msg.get("mentions") or []
        if mentions:
            prefix_parts.append(f"[Focused: {', '.join(mentions)}]")
        attached_bks = msg.get("attached_backups") or []
        if attached_bks:
            b_summary = ", ".join(
                f"{b.get('name')}" + (f" ({'/'.join(b.get('characters') or [])})" if b.get("characters") else "")
                for b in attached_bks
                if isinstance(b, dict) and b.get("name")
            )
            if b_summary:
                prefix_parts.append(f"[Attached backups: {b_summary}]")
        if prefix_parts:
            return "\n".join(prefix_parts) + f"\n{m_text}"
        return m_text

    def _select_context_window(self, state: dict, current_user_msg_id: str) -> tuple[list[dict], str, bool]:
        """Chunked eviction window (24 -> 16) keeping cross-turn prompt prefix frozen across turns."""
        conv = [
            m for m in (state.get("messages") or [])
            if m.get("role") in {"user", "assistant"} and (not current_user_msg_id or m.get("id") != current_user_msg_id)
        ]
        if not conv:
            return [], "", True
        watermark = str(state.get("context_window_start_id") or "")
        start_idx = 0
        if watermark:
            found_idx = next((i for i, m in enumerate(conv) if m.get("id") == watermark), -1)
            if found_idx >= 0:
                start_idx = found_idx
        window = conv[start_idx:]
        if len(window) > MAX_CONTEXT_MESSAGES_HIGH:
            target_start = max(0, len(conv) - MAX_CONTEXT_MESSAGES_LOW)
            # Align window start to a user turn when possible for clean alternation.
            while target_start < len(conv) - 1 and conv[target_start].get("role") != "user":
                target_start += 1
            window = conv[target_start:]
        new_watermark = str(window[0].get("id") or "") if window else ""
        return window, new_watermark, (new_watermark != watermark)

    def _collect_recent_event_deltas(self, state: dict, current_user_msg_id: str) -> list[str]:
        """Collect apply/rollback events recorded since the last assistant message."""
        events: list[str] = []
        for msg in reversed(state.get("messages") or []):
            if current_user_msg_id and msg.get("id") == current_user_msg_id:
                continue
            role = msg.get("role")
            if role == "event":
                txt = str(msg.get("text") or "").strip()
                if txt:
                    events.append(txt)
            elif role == "assistant":
                break
        events.reverse()
        return events

    def _build_conversation_messages(
        self,
        bot_name: str,
        state: dict,
        focus: dict,
        user_text: str,
        user_uploads: list[dict],
        *,
        vision_fmt: str = "PNG",
    ) -> tuple[list[dict], list[dict], str, str]:
        """Assemble cache-stable messages (strictly static system prompt + immutable replay) and initial images."""
        bm = _bot_mode_module()
        _data, bot = _load_bot_context(self.bot_mode, bot_name)
        char_names = [str(c.get("name") or "") for c in bot.get("characters", [])]
        total_cards = sum(
            max(1, len(c.get("visual_cards") or [])) if isinstance(c, dict) else 1
            for c in bot.get("characters", [])
        )
        rules_count = len(bm._load_word_replacements(bot_name).get("rules", []))
        is_moss, moss_detail_mode = _get_active_moss_runtime_status()

        current_user_msg_id = str((state.get("pending") or {}).get("user_message_id") or "")
        prior_window, new_watermark, window_reset = self._select_context_window(state, current_user_msg_id)
        is_first_in_window = not prior_window or window_reset

        # Strictly static system message — never put volatile session/bot/focus state here.
        messages: list[dict] = [
            {"role": "system", "content": BOT_HELPER_SYSTEM_PROMPT},
        ]

        # Immutable cross-turn replay using persisted llm_content_text.
        for msg in prior_window:
            if msg["role"] == "user":
                persisted = msg.get("llm_content_text")
                m_text = str(persisted) if isinstance(persisted, str) and persisted else self._format_legacy_user_llm_text(msg)
                messages.append({"role": "user", "content": m_text})
            else:
                persisted = msg.get("llm_content_text")
                if isinstance(persisted, str) and persisted:
                    a_text = persisted
                else:
                    a_text = self._format_assistant_llm_text(
                        str(msg.get("text") or ""),
                        msg.get("proposal"),
                        msg.get("generated_previews"),
                    )
                messages.append({"role": "assistant", "content": a_text})

        # Dynamic turn metadata lives strictly in the current user turn (append-only tail).
        solo_illust_cfg = bm.resolve_illust_settings(bot, "solo", generation_mode="illustration")
        if is_moss:
            ref_cfg_line = (
                f"Active bot reference settings (solo): moss_ref={'ON' if solo_illust_cfg.get('moss_ref_enabled') else 'OFF'} "
                f"(primary={solo_illust_cfg.get('moss_ref_primary_reference') or 'none'})"
            )
        else:
            ref_cfg_line = (
                f"Active bot reference settings (solo): snapref={'ON' if solo_illust_cfg.get('snapref_enabled') else 'OFF'} "
                f"(primary={solo_illust_cfg.get('snapref_primary_reference') or 'none'}), "
                f"face_id={'ON' if solo_illust_cfg.get('face_id_activate') else 'OFF'}"
            )
        tag_mode = _normalize_tag_mode(state.get("tag_mode"))
        if tag_mode == "anima":
            tag_mode_line = "ANIMA / Danbooru tags (explicitly selected by user — follow this mode)"
        elif tag_mode == "moss":
            tag_mode_line = "MOSS natural-language tags (explicitly selected by user — follow this mode)"
        elif is_moss:
            tag_mode_line = (
                f"MOSS ({'natural-language tags' if moss_detail_mode == 'natural' else 'tags'}; "
                "auto from active drawing model)"
            )
        else:
            tag_mode_line = "ANIMA / Danbooru tags (auto from active drawing model)"
        context_lines = [
            f"Active bot: {bot_name}",
            (
                f"Active model family: MOSS (moss_detail_prompt_mode={moss_detail_mode})"
                if is_moss
                else "Active model family: ANIMA"
            ),
            f"Tag authoring mode: {tag_mode_line}",
            ref_cfg_line,
            f"Characters count: {len(char_names)}, total profile cards: ~{total_cards}, word rules: {rules_count}",
        ]
        if is_first_in_window and char_names:
            context_lines.append(
                f"Character roster: {', '.join(char_names[:80])}" + (" ..." if len(char_names) > 80 else "")
            )
        try:
            from modes import illustration_chat_history
            recent_tracked = illustration_chat_history.list_bot_recent_character_states(
                bot_name, workshop="illustration", limit=3
            )
            if recent_tracked:
                hist_parts = []
                for hist in recent_tracked:
                    tracked_names = []
                    seen_names: set[str] = set()
                    for side_map in (hist.get("characters") or {}, hist.get("state_before") or {}):
                        if not isinstance(side_map, dict):
                            continue
                        for k, v in side_map.items():
                            nm = str((v.get("canonical_name") if isinstance(v, dict) else None) or k).strip()
                            if nm and nm.casefold() not in seen_names:
                                seen_names.add(nm.casefold())
                                tracked_names.append(nm)
                    title_short = str(hist.get("title") or hist.get("history_id") or "")[:40]
                    hid = str(hist.get("history_id") or "")
                    names_str = ", ".join(tracked_names[:8]) + (" ..." if len(tracked_names) > 8 else "")
                    hist_parts.append(f"{title_short} (id={hid}; tracked: {names_str or 'none'})")
                context_lines.append(f"Recent tracked chat histories ({len(recent_tracked)}): {'; '.join(hist_parts)}")
        except Exception:
            pass

        recent_events = self._collect_recent_event_deltas(state, current_user_msg_id)
        if recent_events:
            context_lines.append("Changes applied/rolled back since last turn: " + " | ".join(recent_events))

        focus_chars = [str(c).strip() for c in (focus.get("characters") or []) if str(c).strip()]
        focus_lore = [item for item in (focus.get("lore") or []) if isinstance(item, dict)]
        focus_backups_raw = focus.get("backups") if isinstance(focus.get("backups"), list) else []
        focus_backup_diags: list[dict] = []
        backup_vision_images: list[dict] = []
        seen_backup_names: set[str] = set()
        for item in focus_backups_raw[:MAX_FOCUS_BACKUPS]:
            raw_bname = item.get("name") if isinstance(item, dict) else item
            cleaned = _clean_backup_name(raw_bname)
            if not cleaned or cleaned in seen_backup_names:
                continue
            seen_backup_names.add(cleaned)
            diag, vis = _read_backup_diagnostic(
                cleaned,
                include_image=True,
                include_full_prompts=True,
                vision_fmt=vision_fmt,
            )
            if diag is not None:
                focus_backup_diags.append({
                    "backup_name": diag["backup_name"],
                    "bot_name": diag["bot_name"],
                    "created_at": diag["created_at"],
                    "gen_method": diag["gen_method"],
                    "flow_run_id": diag["flow_run_id"],
                    "characters": diag["characters"],
                    "visual_states": diag["visual_states"],
                    "raw_llm_output": diag["raw_llm_output"],
                    "positive": diag["positive"],
                    "negative": diag["negative"],
                    **({"enhanced_positive": diag["enhanced_positive"]} if diag.get("enhanced_positive") else {}),
                })
            if vis is not None:
                backup_vision_images.append(vis)

        if focus_chars:
            context_lines.append(f"User-selected focus characters: {', '.join(focus_chars)}")
        if focus_lore:
            lore_labels = [f"{item.get('title') or item.get('entry_id')} ({item.get('source')}:{item.get('entry_id')})" for item in focus_lore[:10]]
            context_lines.append(f"User-selected focus lorebook entries: {'; '.join(lore_labels)}")
        if focus_backup_diags:
            b_labels = [
                f"{d['backup_name']}" + (f" [{', '.join(d['characters'])}]" if d.get("characters") else "")
                for d in focus_backup_diags
            ]
            context_lines.append(f"User attached {len(focus_backup_diags)} recent illustration backup(s) with images and prompts: {'; '.join(b_labels)}")
        if user_uploads:
            context_lines.append(f"User attached {len(user_uploads)} external reference image(s) to this message.")

        cur_parts = ["[TURN CONTEXT]\n" + "\n".join(context_lines)]
        if focus_backup_diags:
            backup_json = json.dumps(focus_backup_diags, ensure_ascii=False)
            if len(backup_json) > 28000:
                backup_json = backup_json[:28000] + "... [truncated]"
            cur_parts.append(f"[USER-ATTACHED ILLUSTRATION BACKUPS (images attached in order)]:\n{backup_json}")
        cur_parts.append(user_text)
        user_llm_content_text = "\n\n".join(cur_parts)
        messages.append({"role": "user", "content": user_llm_content_text})

        initial_images = []
        for item in user_uploads:
            p = Path(item["path"])
            if p.is_file():
                b64, mime = _encode_image_file(p, fmt=vision_fmt)
                initial_images.append({"b64": b64, "mime": mime, "label": f"User uploaded: {item.get('name', 'image')}"})
        for vis in backup_vision_images:
            if len(initial_images) >= MAX_UPLOAD_IMAGES:
                break
            initial_images.append(vis)
        return messages, initial_images, user_llm_content_text, new_watermark

    def _update_pending(self, bot_name: str, run_id: str, **changes) -> None:
        with _HELPER_LOCK:
            state = self._read_session(bot_name)
            pending = state.get("pending")
            if not pending or pending.get("id") != run_id:
                return
            pending.update(changes)
            self._write_session(bot_name, state)

    def _append_step(self, bot_name: str, run_id: str, step: dict) -> None:
        with _HELPER_LOCK:
            state = self._read_session(bot_name)
            pending = state.get("pending")
            if not pending or pending.get("id") != run_id:
                return
            steps = list(pending.get("steps") or [])
            idx = next((i for i, s in enumerate(steps) if s.get("id") == step.get("id")), -1)
            if idx >= 0:
                steps[idx] = step
            else:
                steps.append(step)
            pending["steps"] = steps
            self._write_session(bot_name, state)

    async def _execute_test_generate_character(
        self,
        bot_name: str,
        run_id: str,
        args: dict,
        *,
        attempt_no: int,
        vision_queue: list[dict],
        vision_fmt: str,
        run_previews: list[dict],
        tag_mode: str = "auto",
    ) -> tuple[dict, str]:
        """Render candidate character card tags in-memory via the real illustration pipeline."""
        import server as srv
        import workflow_profiles
        from modes import illustration_context_pipeline as pipeline
        from settings_illustration_regeneration import _wait_character_item

        if attempt_no > MAX_TEST_GENERATIONS_PER_RUN:
            raise ValueError(
                f"이번 턴의 테스트 생성 한도({MAX_TEST_GENERATIONS_PER_RUN}회)를 초과했습니다. "
                "지금까지 생성한 결과로 변경안을 정리하고 사용자 피드백을 요청하세요."
            )

        char_name = str(args.get("character") or "").strip()
        if not char_name:
            raise ValueError("테스트 생성할 캐릭터 이름(character)이 필요합니다.")

        render_root, descriptor_root, render_bot, canonical, profile_id, profile_label, tested_fields, gender_tag = (
            await asyncio.to_thread(_prepare_candidate_character_card, bot_name, char_name, args)
        )
        framing = _normalize_test_framing(args.get("framing"), gender_tag)
        extra_scene = str(args.get("extra_scene") or "").strip()
        raw_seed = args.get("seed")
        try:
            chosen_seed = int(raw_seed) if raw_seed is not None and int(raw_seed) > 0 else random.SystemRandom().randint(1, 2**31 - 1)
        except (TypeError, ValueError):
            chosen_seed = random.SystemRandom().randint(1, 2**31 - 1)

        snapshot = srv._capture_illustration_runtime_snapshot(
            {**srv.app_config, "bot_selected": bot_name},
            workshop="illustration",
        )
        toggles = {**(snapshot.get("illustration_context_toggles") or {}), "positive_note": "", "negative_note": ""}
        model_family = str(toggles.get("illustration_model_family") or "").strip().lower()
        is_moss = (
            model_family == "moss"
            if model_family
            else bool(srv._is_active_illustration_moss(srv.app_config))
        )
        bm = _bot_mode_module()
        solo_settings = bm.resolve_illust_settings(render_bot, "solo", generation_mode="illustration")
        raw_use_ref = args.get("use_reference")
        if raw_use_ref is None or (isinstance(raw_use_ref, str) and raw_use_ref.strip().lower() in {"", "auto"}):
            bot_ref_enabled = (
                bool(solo_settings.get("moss_ref_enabled"))
                if is_moss
                else bool(solo_settings.get("snapref_enabled") or solo_settings.get("face_id_activate"))
            )
            target_card = (descriptor_root.get("visual_cards") or [{}])[0]
            is_primary = bool(render_root.get("visual_cards") and render_root["visual_cards"][0].get("id") == profile_id)
            has_assets = await asyncio.to_thread(
                _card_has_reference_assets, bot_name, canonical, profile_id, target_card, is_primary=is_primary,
            )
            use_reference = bool(bot_ref_enabled and has_assets)
            ref_mode_note = (
                f"auto ({'ON: matched bot reference settings' if use_reference else ('OFF: no card reference image found' if bot_ref_enabled else 'OFF: bot reference disabled')})"
            )
        else:
            if isinstance(raw_use_ref, str):
                use_reference = raw_use_ref.strip().lower() in {"1", "true", "yes", "on"}
            else:
                use_reference = bool(raw_use_ref)
            ref_mode_note = f"explicit {'ON' if use_reference else 'OFF'}"

        if use_reference:
            # Test generation skips CALL2, so resolve "llm"/empty/none primary_reference in-memory
            # to "face" (representative + face) instead of silently dropping reference pictures.
            in_mem_solo = dict(solo_settings)
            if is_moss:
                in_mem_solo["moss_ref_enabled"] = True
                if str(in_mem_solo.get("moss_ref_primary_reference") or "").strip().lower() in {"", "none", "llm"}:
                    in_mem_solo["moss_ref_primary_reference"] = "face"
            else:
                if not in_mem_solo.get("snapref_enabled") and not in_mem_solo.get("face_id_activate"):
                    in_mem_solo["snapref_enabled"] = True
                if str(in_mem_solo.get("snapref_primary_reference") or "").strip().lower() in {"", "none", "llm"}:
                    in_mem_solo["snapref_primary_reference"] = "face"
            render_bot["illust_settings_solo"] = in_mem_solo

        from modes.moss_prompt_contract import normalize_moss_detail_prompt_mode
        moss_detail_mode = normalize_moss_detail_prompt_mode(toggles.get("moss_detail_prompt_mode"))
        eff_tag_mode = _normalize_tag_mode(tag_mode)
        req_style = str(args.get("prompt_style") or "auto").strip().lower()
        if req_style == "auto":
            if eff_tag_mode == "anima":
                req_style = "tags"
            elif eff_tag_mode == "moss" and is_moss:
                req_style = "moss_natural"
        effective_style = _detect_moss_natural_style(
            tested_fields,
            prompt_style=req_style,
            is_moss=is_moss,
            moss_detail_mode=moss_detail_mode,
        )
        lint_warnings = _validate_moss_natural_tag_fields(tested_fields) if effective_style == "moss_natural" else []
        prompts = await asyncio.to_thread(pipeline.load_prompt_files, "illustration")

        render_root["_npc_pending"] = not use_reference
        positive, negative, moss_layout, rendered_prompt = _build_test_character_prompt_payload(
            canonical=canonical,
            descriptor_root=descriptor_root,
            tested_fields=tested_fields,
            gender_tag=gender_tag,
            framing=framing,
            extra_scene=extra_scene,
            is_moss=is_moss,
            effective_style=effective_style,
            prompts=prompts,
            toggles=toggles,
        )

        provider = snapshot["provider"]
        workflow_type = snapshot["illustration_workflow_type"]
        prompt_format = workflow_profiles.illustration_prompt_format(
            workflow_type, "comfy" if provider == "hybrid" else provider
        )
        prompt_data = {
            "positive": {"class_type": "STRING", "_meta": {"title": "긍정프롬프트"}, "inputs": {"value": positive}},
            "negative": {"class_type": "STRING", "_meta": {"title": "부정프롬프트"}, "inputs": {"value": negative}},
        }
        snapshot = {
            **snapshot,
            "generation_mode": "illustration",
            "npc_render_bot": render_bot,
            "helper_allow_reference": use_reference,
        }
        prompt_id = f"helper-test-{uuid.uuid4().hex}"
        label = f"헬퍼 테스트 생성 · {canonical} (#{attempt_no})"
        self._update_pending(bot_name, run_id, stage_label=f"테스트 이미지 생성 중… ({canonical} · 시도 #{attempt_no})")

        srv.prompts[prompt_id] = {
            "status": "running",
            "prompt": prompt_data,
            "client_id": "",
            "extra_data": {},
            "outputs": {},
            "filename": None,
            "save_node_id": None,
            "image_bytes": None,
            "timestamp": time.time(),
            "_illustration_runtime_snapshot": snapshot,
        }
        try:
            raw_body: dict[str, Any] = {
                "illustration_provider": provider,
                "illustration_prompt_format": prompt_format,
                "illustration_defer_postprocess": True,
                "illustration_seed": chosen_seed,
                "illustration_visual_states": {canonical: {"visual_profile_id": profile_id}},
            }
            if moss_layout is not None:
                raw_body["illustration_moss_layout"] = moss_layout
            elif not use_reference:
                raw_body["illustration_npc_representative"] = True
            params: dict[str, Any] = {
                "prompt_id": prompt_id,
                "prompt_data": prompt_data,
                "provider": provider,
                "workshop": "illustration",
                "illustration_flow_skip": True,
                "raw_body": raw_body,
            }
            if provider == "hybrid":
                params["hybrid_prompt_formats"] = {
                    val: workflow_profiles.illustration_prompt_format(workflow_type, val)
                    for val in ("comfy", "chansub")
                }
            item = await srv.queue_manager.add_item("illustration", label, params, priority=0)
            await _wait_character_item(srv, item, None)
            entry = srv.prompts.get(prompt_id, {})
            pixels = entry.get("_deferred_image_bytes")
            if not pixels:
                raise RuntimeError(entry.get("error") or "테스트 이미지를 생성하지 못했습니다.")
        finally:
            srv._discard_deferred_illustration_prompt(prompt_id, label)

        preview_id = f"pv_{uuid.uuid4().hex[:12]}"
        preview_path = await asyncio.to_thread(_save_preview_webp, bot_name, preview_id, pixels)
        b64, mime = await asyncio.to_thread(_encode_image_file, preview_path, 1024, fmt=vision_fmt)
        model_label = "MOSS" if is_moss else "ANIMA"
        vis_label = (
            f"Test Generation #{attempt_no} ({preview_id}) | {canonical} ({profile_label}) | "
            f"model={model_label} | style={effective_style} | framing={framing} | "
            f"ref={'ON' if use_reference else 'OFF'} | seed={chosen_seed}"
        )
        vision_queue.append({"b64": b64, "mime": mime, "label": vis_label})

        preview_meta = {
            "id": preview_id,
            "attempt": attempt_no,
            "character": canonical,
            "profile_id": profile_id,
            "profile_label": profile_label,
            "model_family": "moss" if is_moss else "anima",
            "prompt_style": effective_style,
            "framing": framing,
            "framing_label": _TEST_FRAMING_SPECS[framing]["label"],
            "use_reference": use_reference,
            "seed": chosen_seed,
            "rendered_prompt": rendered_prompt,
            "tested_fields": tested_fields,
            "lint_warnings": lint_warnings,
            "created_at": _now_iso(),
        }
        run_previews.append(preview_meta)
        with _HELPER_LOCK:
            latest = self._read_session(bot_name)
            pending = latest.get("pending")
            if pending and pending.get("id") == run_id:
                pending_previews = list(pending.get("generated_previews") or [])
                pending_previews.append(preview_meta)
                pending["generated_previews"] = pending_previews
                self._write_session(bot_name, latest)

        summary = (
            f"{canonical} 테스트 생성 #{attempt_no} ({model_label} · "
            f"{'자연어' if effective_style == 'moss_natural' else '태그'} · "
            f"{_TEST_FRAMING_SPECS[framing]['label']} · Seed {chosen_seed})"
        )
        return {
            "preview_id": preview_id,
            "attempt": attempt_no,
            "remaining_attempts": max(0, MAX_TEST_GENERATIONS_PER_RUN - attempt_no),
            "character": canonical,
            "profile_id": profile_id,
            "profile_label": profile_label,
            "model_family": "moss" if is_moss else "anima",
            "prompt_style": effective_style,
            "framing": framing,
            "use_reference": use_reference,
            "reference_mode_note": ref_mode_note,
            "seed": chosen_seed,
            "rendered_prompt": rendered_prompt,
            "tested_fields": tested_fields,
            "lint_warnings": lint_warnings,
            "image_attached": True,
            "note": (
                "The newly generated test image is attached directly to this turn. "
                "Perform a strict zone-by-zone visual audit against the character's representative image "
                "(hair/headwear, torso/bodice color blocks & collar, shoulders/arms/gloves, waist/belt/skirt/drapes, "
                "legs/stockings/thigh details). Do NOT claim a match if any visible artifact, missing piece, "
                "extra cape/drape/ribbon, or color mismatch remains."
            ),
        }, summary

    async def _call_model_step(
        self,
        messages: list[dict],
        *,
        slot_override: str,
        step_index: int,
    ) -> tuple[str, str, bool, dict]:
        """Invoke LLM using the append-only multimodal transcript. Returns (text, slot_used, vision_fallback, usage)."""
        from modes import llm_service

        force_slot = slot_override if slot_override in SLOT_IDS else None
        ctx = llm_service.create_llm_execution_context(
            BOT_HELPER_TASK_KEY,
            call_name=f"봇 헬퍼 (단계 {step_index})",
            json_mode=False,
        )
        usage_sink: dict[str, Any] = {}
        has_images = _messages_contain_images(messages)
        res = await llm_service.callLLMTaskResult(
            BOT_HELPER_TASK_KEY,
            messages,
            json_mode=False,
            metadata_sink=usage_sink,
            execution_context=ctx,
            force_slot=force_slot,
        )
        if res.accepted and res.text and not res.text.strip().startswith("[LLM 실패]"):
            return res.text, res.final_slot or force_slot or "", False, usage_sink

        if has_images:
            # Selected slot may not accept image inputs; retry once with images stripped.
            fallback_msgs = _strip_images_from_messages(
                messages,
                f"NOTE: Image viewing failed on the active model slot ({res.text or res.reason}). "
                "Continue using the saved prompt tags and text context instead, "
                "and briefly note to the user if visual verification was skipped.",
            )
            usage_sink2: dict[str, Any] = {}
            res2 = await llm_service.callLLMTaskResult(
                BOT_HELPER_TASK_KEY,
                fallback_msgs,
                json_mode=False,
                metadata_sink=usage_sink2,
                execution_context=ctx,
                force_slot=force_slot,
            )
            if not res2.accepted or (res2.text or "").strip().startswith("[LLM 실패]"):
                raise RuntimeError(res2.text or res2.reason or "LLM 호출에 실패했습니다.")
            return res2.text, res2.final_slot or force_slot or "", True, usage_sink2

        raise RuntimeError(res.text or res.reason or "LLM 호출에 실패했습니다.")

    async def _run_agent(
        self,
        bot_name: str,
        run_id: str,
        user_text: str,
        focus: dict,
        user_uploads: list[dict],
        slot_override: str,
        auto_apply: bool,
        can_write: bool,
    ) -> None:
        steps_log: list[dict] = []
        run_previews: list[dict] = []
        slot_used = slot_override
        test_gen_count = 0
        cache_stats = {"steps": 0, "prompt_tokens": 0, "cached_tokens": 0}
        self._active_run_ids.add(run_id)
        try:
            can_vision, vision_fmt = _resolve_slot_vision_format(slot_override)
            vision_disabled_for_run = not can_vision

            state = self._read_session(bot_name)
            run_tag_mode = _normalize_tag_mode(state.get("tag_mode"))
            messages, initial_images, user_llm_content_text, new_watermark = await asyncio.to_thread(
                self._build_conversation_messages,
                bot_name,
                state,
                focus,
                user_text,
                user_uploads,
                vision_fmt=vision_fmt,
            )
            # Persist immutable llm_content_text for this user turn and chunked window watermark.
            user_msg_id = str((state.get("pending") or {}).get("user_message_id") or "")
            with _HELPER_LOCK:
                latest = self._read_session(bot_name)
                changed_state = False
                if latest.get("context_window_start_id") != new_watermark:
                    latest["context_window_start_id"] = new_watermark
                    changed_state = True
                if user_msg_id:
                    for m in reversed(latest.get("messages") or []):
                        if m.get("id") == user_msg_id:
                            m["llm_content_text"] = user_llm_content_text
                            changed_state = True
                            break
                if changed_state:
                    self._write_session(bot_name, latest)

            # Attach initial images directly onto the current user turn (append-only in-place).
            if initial_images and not vision_disabled_for_run:
                messages[-1]["content"] = _make_multimodal_content(str(messages[-1]["content"]), initial_images)
            elif initial_images and vision_disabled_for_run:
                messages[-1]["content"] = (
                    str(messages[-1]["content"])
                    + "\n\nNOTE: The active model slot does not support image input. "
                    "Continue with saved prompt tags and text context only."
                )

            final_message = ""
            final_summary = ""
            raw_operations: list[dict] = []
            json_repair_retries = 0

            for step_num in range(1, MAX_AGENT_STEPS + 1):
                if step_num == MAX_AGENT_STEPS - 1:
                    messages.append({
                        "role": "user",
                        "content": "SYSTEM NOTICE: You are near the step limit. Produce your action='final' JSON response now using the information gathered so far.",
                    })

                has_any_images = _messages_contain_images(messages)
                self._update_pending(
                    bot_name, run_id,
                    stage_label=f"생각 중… ({step_num}단계)" + (" · 이미지 확인 포함" if has_any_images else ""),
                )

                raw_text, used, vision_fell_back, usage_sink = await self._call_model_step(
                    messages,
                    slot_override=slot_override,
                    step_index=step_num,
                )
                slot_used = used or slot_used
                cache_stats["steps"] += 1
                if isinstance(usage_sink.get("prompt_tokens"), (int, float)):
                    cache_stats["prompt_tokens"] += int(usage_sink["prompt_tokens"])
                if isinstance(usage_sink.get("cached_tokens"), (int, float)):
                    cache_stats["cached_tokens"] += int(usage_sink["cached_tokens"])

                if vision_fell_back:
                    vision_disabled_for_run = True
                    messages = _strip_images_from_messages(
                        messages,
                        "NOTE: Image viewing is unavailable on this model slot; continuing with text context only.",
                    )
                    step_info = {
                        "id": f"step_vfb_{step_num}",
                        "tool": "inspect_character_images",
                        "label": "이미지 비전 미지원 · 텍스트 프롬프트로 폴백",
                        "summary": "선택한 모델이 이미지 입력을 지원하지 않아 저장된 프롬프트 태그 기준으로 진행했습니다.",
                        "status": "done",
                    }
                    steps_log.append(step_info)
                    self._append_step(bot_name, run_id, step_info)

                parsed = _parse_helper_json(raw_text)
                if not isinstance(parsed, dict):
                    if _looks_like_helper_json(raw_text) and json_repair_retries < 1 and step_num < MAX_AGENT_STEPS:
                        json_repair_retries += 1
                        messages.append({"role": "assistant", "content": raw_text})
                        messages.append({
                            "role": "user",
                            "content": "SYSTEM NOTICE: Your previous JSON response had a syntax error and could not be parsed. Re-emit the exact intended response as strictly valid JSON with properly quoted keys and strings, escaping quotes (\\\") and newlines (\\n) inside string values.",
                        })
                        continue
                    final_message = str(raw_text or "").strip()
                    break

                action = str(parsed.get("action") or "").strip().lower()
                if action == "tool_calls" and isinstance(parsed.get("calls"), list) and parsed["calls"]:
                    thought = str(parsed.get("thought") or "").strip()
                    if thought:
                        self._update_pending(bot_name, run_id, stage_label=thought)
                    messages.append({"role": "assistant", "content": raw_text})

                    tool_results = []
                    vision_queue: list[dict] = []
                    for call_idx, call in enumerate(parsed["calls"][:8], start=1):
                        if not isinstance(call, dict):
                            continue
                        tname = str(call.get("tool") or call.get("name") or "").strip()
                        targs = call.get("args") if isinstance(call.get("args"), dict) else {}
                        sid = f"step_{step_num}_{call_idx}"
                        running_step = {
                            "id": sid,
                            "tool": tname,
                            "label": SKILL_LABELS.get(tname, tname),
                            "summary": "실행 중…",
                            "status": "running",
                        }
                        self._append_step(bot_name, run_id, running_step)
                        try:
                            if tname == "test_generate_character":
                                test_gen_count += 1
                                res_data, summary = await self._execute_test_generate_character(
                                    bot_name,
                                    run_id,
                                    targs,
                                    attempt_no=test_gen_count,
                                    vision_queue=vision_queue,
                                    vision_fmt=vision_fmt,
                                    run_previews=run_previews,
                                    tag_mode=run_tag_mode,
                                )
                            else:
                                res_data, summary = await asyncio.to_thread(
                                    _execute_skill,
                                    self.bot_mode,
                                    bot_name,
                                    tname,
                                    targs,
                                    vision_queue=vision_queue,
                                    vision_fmt=vision_fmt,
                                    tag_mode=run_tag_mode,
                                )
                            done_step = {**running_step, "summary": summary, "status": "done"}
                            tool_results.append({"tool": tname, "ok": True, "result": res_data})
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            done_step = {**running_step, "summary": str(exc), "status": "error"}
                            tool_results.append({"tool": tname, "ok": False, "error": str(exc)})
                        steps_log.append(done_step)
                        self._append_step(bot_name, run_id, done_step)

                    tool_payload = json.dumps(tool_results, ensure_ascii=False)
                    if len(tool_payload) > 48000:
                        tool_payload = tool_payload[:48000] + "... [truncated]"
                    new_images = [] if vision_disabled_for_run else vision_queue[:4]
                    note = ""
                    if new_images:
                        labels = ", ".join(item["label"] for item in new_images)
                        note = f"\nAttached images in order: {labels}"
                    result_text = f"SKILL RESULTS:{note}\n{tool_payload}\nContinue with either action='tool_calls' or action='final' JSON."
                    messages.append({
                        "role": "user",
                        "content": _make_multimodal_content(result_text, new_images),
                    })
                    continue

                final_message = str(parsed.get("message") or parsed.get("response") or "").strip()
                final_summary = str(parsed.get("summary") or "").strip()
                ops = parsed.get("operations")
                if isinstance(ops, list):
                    raw_operations = [o for o in ops if isinstance(o, dict)]
                if not final_message and not raw_operations:
                    final_message = str(raw_text or "").strip()
                break

            # Build rich previews for all proposed operations (expanding batch card ops server-side)
            enriched_ops = []
            if raw_operations:
                self._update_pending(bot_name, run_id, stage_label="변경안 비교 카드 생성 중…")
                enriched_ops = await asyncio.to_thread(
                    _expand_and_preview_operations,
                    self.bot_mode,
                    bot_name,
                    raw_operations,
                )

            proposal = None
            auto_snapshot = None
            apply_event = None
            if enriched_ops:
                proposal = {
                    "id": f"prop_{uuid.uuid4().hex[:10]}",
                    "summary": final_summary or f"변경 제안 {len(enriched_ops)}건",
                    "operations": enriched_ops,
                    "status": "pending",
                    "applied_ids": [],
                    "apply_errors": [],
                    "rollback_snapshot_id": "",
                }
                valid_ops = [op for op in enriched_ops if op.get("valid")]
                if auto_apply and can_write and valid_ops:
                    self._update_pending(bot_name, run_id, stage_label=f"변경안 {len(valid_ops)}건 자동 적용 중…")
                    snap, apply_results, apply_errors = await _apply_operations(self.bot_mode, bot_name, valid_ops)
                    ok_ids = [r["id"] for r in apply_results if r.get("ok")]
                    if ok_ids:
                        auto_snapshot = snap
                        proposal["status"] = "applied" if not apply_errors else "partial"
                        proposal["applied_at"] = _now_iso()
                        proposal["applied_ids"] = ok_ids
                        proposal["apply_errors"] = apply_errors
                        proposal["rollback_snapshot_id"] = snap["id"]
                        # Publish to distribution store only when bot-level data changed
                        if any(op.get("kind") != "update_tracked_state" for op in valid_ops):
                            try:
                                from illustration_bot_distribution import bot_distributions
                                dist = bot_distributions["illust"]
                                async with dist.request_lock:
                                    if bot_name in set(dist._runtime_shared().get("_distribution_bot_names", [])):
                                        await asyncio.to_thread(dist.publish, bot_name)
                            except Exception:
                                pass
                        apply_event = {
                            "id": f"evt_{uuid.uuid4().hex[:10]}",
                            "role": "event",
                            "kind": "apply",
                            "created_at": _now_iso(),
                            "text": f"자동 적용 완료 · {len(ok_ids)}건 반영 (원클릭 되돌리기 가능)",
                            "snapshot_id": snap["id"],
                            "operation_count": len(ok_ids),
                        }

            # Resolve display model label for transparency
            model_label = ""
            try:
                from modes import llm_service
                suffix = llm_service._slot_suffix(slot_used) if slot_used in SLOT_IDS else ""
                shared = llm_service._shared_settings()
                model_label = str(shared.get(f"llm_alias{suffix}") or shared.get(f"llm_model{suffix}") or "")
            except Exception:
                pass

            final_text_out = final_message or ("변경안을 준비했습니다. 아래 카드에서 확인 후 적용하세요." if proposal else "처리를 완료했습니다.")
            assistant_msg = {
                "id": f"msg_{uuid.uuid4().hex[:10]}",
                "role": "assistant",
                "created_at": _now_iso(),
                "text": final_text_out,
                "llm_content_text": self._format_assistant_llm_text(final_text_out, proposal, run_previews),
                "steps": steps_log,
                "proposal": proposal,
                "generated_previews": run_previews,
                "cache_stats": cache_stats if cache_stats["prompt_tokens"] > 0 else None,
                "slot_used": slot_used,
                "model_used": model_label,
            }

            with _HELPER_LOCK:
                latest = self._read_session(bot_name)
                if latest.get("pending") and latest["pending"].get("id") == run_id:
                    latest["messages"].append(assistant_msg)
                    if apply_event:
                        latest["messages"].append(apply_event)
                    if auto_snapshot:
                        latest["snapshots"].append(auto_snapshot)
                    latest["pending"] = None
                    latest["error"] = ""
                    self._write_session(bot_name, latest)

        except asyncio.CancelledError:
            with _HELPER_LOCK:
                latest = self._read_session(bot_name)
                if latest.get("pending") and latest["pending"].get("id") == run_id:
                    latest["pending"] = None
                    latest["error"] = "헬퍼 작업을 중지했습니다."
                    self._write_session(bot_name, latest)
            raise
        except Exception as exc:
            traceback.print_exc()
            with _HELPER_LOCK:
                latest = self._read_session(bot_name)
                if latest.get("pending") and latest["pending"].get("id") == run_id:
                    latest["pending"] = None
                    latest["error"] = str(exc)
                    self._write_session(bot_name, latest)
        finally:
            self._active_run_ids.discard(run_id)
            current = self._tasks.get(bot_name)
            if current is asyncio.current_task():
                self._tasks.pop(bot_name, None)

    # ─── HTTP Handlers ──────────────────────────────────────────────────

    async def handle_get_session(self, request: web.Request) -> web.Response:
        bot_name = request.query.get("bot_name", "").strip()
        if not bot_name:
            return web.json_response({"success": False, "error": "봇 이름이 필요합니다."}, status=400)
        try:
            await asyncio.to_thread(_load_bot_context, self.bot_mode, bot_name)
            state = self._read_session(bot_name)
            return web.json_response({"success": True, **self._public_state(state)}, headers={"Cache-Control": "no-store"})
        except ValueError as exc:
            return web.json_response({"success": False, "error": str(exc)}, status=404)
        except Exception as exc:
            traceback.print_exc()
            return web.json_response({"success": False, "error": str(exc)}, status=500)

    async def handle_get_image(self, request: web.Request) -> web.Response:
        bot_name = request.query.get("bot_name", "").strip()
        upload_id = request.query.get("upload_id", "").strip()
        preview_id = request.query.get("preview_id", "").strip()
        if not bot_name:
            return web.Response(status=400, text="Invalid image reference")
        if preview_id:
            found = _find_preview_file(bot_name, preview_id)
            if found is not None:
                return web.FileResponse(found)
            return web.Response(status=404)
        if not re.fullmatch(r"[A-Za-z0-9_-]{6,32}", upload_id):
            return web.Response(status=400, text="Invalid image reference")
        udir = _uploads_dir(bot_name)
        if not udir.is_dir():
            return web.Response(status=404)
        for ext in (".png", ".jpg", ".webp"):
            candidate = udir / f"{upload_id}{ext}"
            if candidate.is_file():
                return web.FileResponse(candidate)
        return web.Response(status=404)

    async def handle_chat(self, request: web.Request) -> web.Response:
        try:
            uploaded_raw: list[tuple[str, bytes]] = []
            if request.content_type.startswith("multipart/"):
                reader = await request.multipart()
                payload_dict: dict[str, Any] = {}
                while part := await reader.next():
                    if part.name == "payload":
                        payload_dict = json.loads((await part.read()).decode("utf-8"))
                    elif part.name in {"files", "file"}:
                        data_bytes = await part.read()
                        uploaded_raw.append((part.filename or "image.png", data_bytes))
                body = payload_dict
            else:
                body = await request.json()

            bot_name = str(body.get("bot_name") or "").strip()
            message = str(body.get("message") or "").strip()
            if not bot_name:
                return web.json_response({"success": False, "error": "봇 이름이 필요합니다."}, status=400)
            if not message:
                return web.json_response({"success": False, "error": "메시지를 입력하세요."}, status=400)

            await asyncio.to_thread(_load_bot_context, self.bot_mode, bot_name)
            validated_uploads = await asyncio.to_thread(_validate_uploaded_images, uploaded_raw)

            slot = str(body.get("slot") or "").strip()
            if slot and (slot not in SLOT_IDS or slot in LLM_DECISION_SLOTS):
                return web.json_response({"success": False, "error": f"올바르지 않은 LLM 슬롯입니다: {slot}"}, status=400)

            auto_apply = bool(body.get("auto_apply", False))
            focus = body.get("focus") if isinstance(body.get("focus"), dict) else {}
            attached_backups = await asyncio.to_thread(_resolve_attached_backups, focus.get("backups"))

            # Check write permission for auto_apply (respecting builtin distribution lock)
            can_write = True
            if auto_apply:
                try:
                    from illustration_bot_distribution import bot_distributions
                    dist = bot_distributions["illust"]
                    dist.sync()
                    if bot_name in set(dist._runtime_shared().get("_distribution_bot_names", [])):
                        dist.require_unlocked(request.headers.get("X-Bot-Distribution-Token", ""))
                except Exception:
                    can_write = False

            with _HELPER_LOCK:
                state = self._read_session(bot_name)
                if state.get("pending") and bot_name in self._tasks:
                    return web.json_response({"success": False, "error": "이미 헬퍼 작업이 진행 중입니다. 완료되거나 중지한 뒤 다시 보내세요."}, status=409)
                saved_uploads = self._save_uploads(bot_name, validated_uploads)
                mentions = [
                    *[str(c).strip() for c in (focus.get("characters") or []) if str(c).strip()],
                    *[str(x.get("title") or x.get("entry_id")) for x in (focus.get("lore") or []) if isinstance(x, dict)],
                ]
                user_msg = {
                    "id": f"msg_{uuid.uuid4().hex[:10]}",
                    "role": "user",
                    "created_at": _now_iso(),
                    "text": message,
                    "mentions": mentions,
                    "uploaded_images": saved_uploads,
                    "attached_backups": attached_backups,
                }
                run_id = f"run_{uuid.uuid4().hex[:10]}"
                state["slot"] = slot
                state["auto_apply"] = auto_apply
                if "tag_mode" in body:
                    state["tag_mode"] = _normalize_tag_mode(body.get("tag_mode"))
                state["error"] = ""
                state["messages"].append(user_msg)
                state["pending"] = {
                    "id": run_id,
                    "started_at": _now_iso(),
                    "user_message_id": user_msg["id"],
                    "stage_label": "요청을 분석하는 중…",
                    "steps": [],
                    "slot": slot,
                }
                saved_state = self._write_session(bot_name, state)
                self._active_run_ids.add(run_id)

            task = asyncio.create_task(
                self._run_agent(bot_name, run_id, message, focus, saved_uploads, slot, auto_apply, can_write)
            )
            self._tasks[bot_name] = task
            return web.json_response({"success": True, **self._public_state(saved_state)})
        except ValueError as exc:
            return web.json_response({"success": False, "error": str(exc)}, status=400)
        except Exception as exc:
            traceback.print_exc()
            return web.json_response({"success": False, "error": str(exc)}, status=500)

    async def handle_cancel(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            bot_name = str(body.get("bot_name") or "").strip()
            if not bot_name:
                return web.json_response({"success": False, "error": "봇 이름이 필요합니다."}, status=400)
            task = self._tasks.get(bot_name)
            if task and not task.done():
                task.cancel()
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
                except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                    pass
            with _HELPER_LOCK:
                state = self._read_session(bot_name)
                if state.get("pending"):
                    state["pending"] = None
                    state["error"] = "헬퍼 작업을 중지했습니다."
                    state = self._write_session(bot_name, state)
            return web.json_response({"success": True, **self._public_state(state)})
        except Exception as exc:
            traceback.print_exc()
            return web.json_response({"success": False, "error": str(exc)}, status=500)

    async def handle_settings(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            bot_name = str(body.get("bot_name") or "").strip()
            if not bot_name:
                return web.json_response({"success": False, "error": "봇 이름이 필요합니다."}, status=400)
            slot = body.get("slot")
            if slot is not None:
                slot = str(slot).strip()
                if slot and (slot not in SLOT_IDS or slot in LLM_DECISION_SLOTS):
                    return web.json_response({"success": False, "error": f"올바르지 않은 LLM 슬롯입니다: {slot}"}, status=400)
            with _HELPER_LOCK:
                state = self._read_session(bot_name)
                if slot is not None:
                    state["slot"] = slot
                if "auto_apply" in body:
                    state["auto_apply"] = bool(body["auto_apply"])
                if "tag_mode" in body:
                    state["tag_mode"] = _normalize_tag_mode(body.get("tag_mode"))
                saved = self._write_session(bot_name, state)
            return web.json_response({"success": True, **self._public_state(saved)})
        except Exception as exc:
            return web.json_response({"success": False, "error": str(exc)}, status=400)

    async def handle_apply(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            bot_name = str(body.get("bot_name") or "").strip()
            proposal_id = str(body.get("proposal_id") or "").strip()
            selected_ids = body.get("operation_ids")
            tag_overrides = body.get("tag_overrides") or {}
            meta_overrides = body.get("meta_overrides") or {}
            if not bot_name or not proposal_id:
                return web.json_response({"success": False, "error": "봇 이름과 제안 ID가 필요합니다."}, status=400)

            state = self._read_session(bot_name)
            target_msg = next(
                (m for m in (state.get("messages") or [])
                 if isinstance(m.get("proposal"), dict) and m["proposal"].get("id") == proposal_id),
                None,
            )
            if target_msg is None:
                return web.json_response({"success": False, "error": "적용할 변경 제안을 찾을 수 없습니다."}, status=404)

            proposal = target_msg["proposal"]
            all_ops = proposal.get("operations") or []
            if isinstance(selected_ids, list):
                selected_set = {str(x) for x in selected_ids}
                chosen = [op for op in all_ops if op.get("id") in selected_set and op.get("valid")]
            else:
                chosen = [op for op in all_ops if op.get("valid")]
            if not chosen:
                return web.json_response({"success": False, "error": "적용할 유효한 항목을 하나 이상 선택하세요."}, status=400)

            touches_bot_data = any(op.get("kind") != "update_tracked_state" for op in chosen)

            async def _execute_apply(_req: web.Request) -> web.Response:
                snapshot, results, errors = await _apply_operations(
                    self.bot_mode, bot_name, chosen, tag_overrides=tag_overrides, meta_overrides=meta_overrides
                )
                ok_ids = [r["id"] for r in results if r.get("ok")]

                with _HELPER_LOCK:
                    latest = self._read_session(bot_name)
                    msg = next(
                        (m for m in (latest.get("messages") or [])
                         if isinstance(m.get("proposal"), dict) and m["proposal"].get("id") == proposal_id),
                        None,
                    )
                    if msg and ok_ids:
                        prop = msg["proposal"]
                        prop["applied_at"] = _now_iso()
                        prop["applied_ids"] = list(dict.fromkeys([*(prop.get("applied_ids") or []), *ok_ids]))
                        prop["apply_errors"] = errors
                        prop["rollback_snapshot_id"] = snapshot["id"]
                        prop["status"] = "applied" if not errors and len(prop["applied_ids"]) >= sum(1 for o in all_ops if o.get("valid")) else "partial"
                        latest["snapshots"].append(snapshot)
                        latest["messages"].append({
                            "id": f"evt_{uuid.uuid4().hex[:10]}",
                            "role": "event",
                            "kind": "apply",
                            "created_at": _now_iso(),
                            "text": f"변경안 {len(ok_ids)}건을 적용했습니다." + (f" ({len(errors)}건 실패)" if errors else ""),
                            "snapshot_id": snapshot["id"],
                            "operation_count": len(ok_ids),
                        })
                    saved = self._write_session(bot_name, latest)

                return web.json_response({
                    "success": True,
                    "applied_count": len(ok_ids),
                    "errors": errors,
                    "snapshot_id": snapshot["id"] if ok_ids else "",
                    **self._public_state(saved),
                })

            publish_guard = request.get("bot_helper_publish")
            if touches_bot_data and callable(publish_guard):
                return await publish_guard(_execute_apply)
            return await _execute_apply(request)
        except ValueError as exc:
            return web.json_response({"success": False, "error": str(exc)}, status=400)
        except Exception as exc:
            traceback.print_exc()
            return web.json_response({"success": False, "error": str(exc)}, status=500)

    async def handle_rollback(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            bot_name = str(body.get("bot_name") or "").strip()
            snapshot_id = str(body.get("snapshot_id") or "").strip()
            if not bot_name or not snapshot_id:
                return web.json_response({"success": False, "error": "봇 이름과 되돌릴 스냅샷 ID가 필요합니다."}, status=400)

            state = self._read_session(bot_name)
            snap = next((s for s in (state.get("snapshots") or []) if s.get("id") == snapshot_id), None)
            if snap is None:
                return web.json_response({"success": False, "error": "되돌릴 스냅샷을 찾을 수 없습니다."}, status=404)

            touches_bot_data = bool(
                (snap.get("characters") or {})
                or (snap.get("lore") or {})
                or snap.get("word_rules") is not None
                or snap.get("positive_rules") is not None
            )

            async def _execute_rollback(_req: web.Request) -> web.Response:
                restored = await _rollback_snapshot(self.bot_mode, bot_name, snap)

                with _HELPER_LOCK:
                    latest = self._read_session(bot_name)
                    for s in latest.get("snapshots") or []:
                        if s.get("id") == snapshot_id:
                            s["rolled_back"] = True
                    for m in latest.get("messages") or []:
                        if isinstance(m.get("proposal"), dict) and m["proposal"].get("rollback_snapshot_id") == snapshot_id:
                            m["proposal"]["status"] = "rolled_back"
                    latest["messages"].append({
                        "id": f"evt_{uuid.uuid4().hex[:10]}",
                        "role": "event",
                        "kind": "rollback",
                        "created_at": _now_iso(),
                        "text": f"스냅샷을 되돌렸습니다 · {', '.join(restored['restored']) or '복원 완료'}",
                        "snapshot_id": snapshot_id,
                    })
                    saved = self._write_session(bot_name, latest)

                return web.json_response({"success": True, **restored, **self._public_state(saved)})

            publish_guard = request.get("bot_helper_publish")
            if touches_bot_data and callable(publish_guard):
                return await publish_guard(_execute_rollback)
            return await _execute_rollback(request)
        except ValueError as exc:
            return web.json_response({"success": False, "error": str(exc)}, status=400)
        except Exception as exc:
            traceback.print_exc()
            return web.json_response({"success": False, "error": str(exc)}, status=500)

    async def handle_search_cards(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            if not isinstance(body, dict):
                return web.json_response({"success": False, "error": "요청 본문이 올바르지 않습니다."}, status=400)
            bot_name = str(body.get("bot_name") or "").strip()
            if not bot_name:
                return web.json_response({"success": False, "error": "봇 이름이 필요합니다."}, status=400)
            result = await asyncio.to_thread(_search_character_cards, bot_name, body)
            return web.json_response({"success": True, **result}, headers={"Cache-Control": "no-store"})
        except ValueError as exc:
            status = 404 if "봇을 찾을 수 없습니다" in str(exc) else 400
            return web.json_response({"success": False, "error": str(exc)}, status=status)
        except Exception as exc:
            traceback.print_exc()
            return web.json_response({"success": False, "error": str(exc)}, status=500)

    async def handle_reset(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            bot_name = str(body.get("bot_name") or "").strip()
            if not bot_name:
                return web.json_response({"success": False, "error": "봇 이름이 필요합니다."}, status=400)
            task = self._tasks.get(bot_name)
            if task and not task.done():
                return web.json_response({"success": False, "error": "작업이 진행 중일 때는 초기화할 수 없습니다."}, status=409)
            with _HELPER_LOCK:
                prev = self._read_session(bot_name)
                fresh = self._default_session(bot_name)
                fresh["slot"] = prev.get("slot", "")
                fresh["auto_apply"] = bool(prev.get("auto_apply", False))
                fresh["tag_mode"] = _normalize_tag_mode(prev.get("tag_mode"))
                self._clear_uploads(bot_name)
                saved = self._write_session(bot_name, fresh)
            return web.json_response({"success": True, **self._public_state(saved)})
        except Exception as exc:
            traceback.print_exc()
            return web.json_response({"success": False, "error": str(exc)}, status=500)


def _make_multimodal_content(text: str, images: list[dict]) -> str | list[dict]:
    if not images:
        return text
    parts: list[dict] = [{"type": "text", "text": text}]
    for item in images:
        label = str(item.get("label") or "").strip()
        b64 = str(item.get("b64") or "").strip()
        mime = str(item.get("mime") or "image/png").strip()
        if not b64:
            continue
        if label:
            parts.append({"type": "text", "text": label})
        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    return parts if len(parts) > 1 else text


def _messages_contain_images(messages: list[dict]) -> bool:
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in content):
            return True
    return False


def _strip_images_from_messages(messages: list[dict], note: str = "") -> list[dict]:
    cleaned: list[dict] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            texts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
            cleaned.append({**msg, "content": "\n".join(t for t in texts if t)})
        else:
            cleaned.append(dict(msg))
    if note:
        cleaned.append({"role": "user", "content": note})
    return cleaned


def copy_messages_with_note(messages: list[dict], note: str) -> list[dict]:
    cloned = deepcopy(messages)
    cloned.append({"role": "user", "content": note})
    return cloned


def register_bot_helper(app: web.Application, bot_mode_obj) -> BotHelperManager:
    manager = BotHelperManager(bot_mode_obj)
    app.router.add_get("/api/bot_mode/helper/session", manager.handle_get_session)
    app.router.add_get("/api/bot_mode/helper/image", manager.handle_get_image)
    app.router.add_post("/api/bot_mode/helper/search_cards", manager.handle_search_cards)
    app.router.add_post("/api/bot_mode/helper/chat", manager.handle_chat)
    app.router.add_post("/api/bot_mode/helper/cancel", manager.handle_cancel)
    app.router.add_post("/api/bot_mode/helper/settings", manager.handle_settings)
    app.router.add_post("/api/bot_mode/helper/apply", manager.handle_apply)
    app.router.add_post("/api/bot_mode/helper/rollback", manager.handle_rollback)
    app.router.add_post("/api/bot_mode/helper/reset", manager.handle_reset)
    return manager
