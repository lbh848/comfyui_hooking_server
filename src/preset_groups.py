"""User-defined preset group metadata stored separately from tags.json."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re

PRESET_GROUP_FILENAME = "preset_groups.json"
MAX_PRESET_GROUP_NAME_LENGTH = 60
RESERVED_GROUP_NAMES = frozenset({
    "전체",
    "배포",
    "배포자료",
    "비배포",
    "기본",
    "사용자",
    "사용자 그룹",
    "배포 그룹",
    "builtin",
    "local",
    "all",
})
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def default_preset_groups_document() -> dict:
    return {"version": 1, "groups": [], "assignments": {}}


def normalize_preset_group_name(value: str | None) -> str:
    """Normalize a user preset group label; empty string means default ungrouped local."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("사용자 그룹 이름은 문자열이어야 합니다.")
    normalized = " ".join(value.strip().split())
    if not normalized:
        return ""
    if len(normalized) > MAX_PRESET_GROUP_NAME_LENGTH:
        raise ValueError(f"사용자 그룹 이름은 {MAX_PRESET_GROUP_NAME_LENGTH}자 이하로 입력하세요.")
    if _CONTROL_CHAR_RE.search(normalized) or "/" in normalized or "\\" in normalized:
        raise ValueError("사용자 그룹 이름에 /, \\ 또는 제어 문자를 사용할 수 없습니다.")
    if normalized.casefold() in {name.casefold() for name in RESERVED_GROUP_NAMES}:
        raise ValueError(f"'{normalized}'은(는) 예약된 구분 이름이라 사용할 수 없습니다.")
    return normalized


def _validate_document(raw: object) -> dict:
    if not isinstance(raw, dict) or raw.get("version", 1) != 1:
        raise ValueError("preset_groups.json 파일 형식을 확인하세요.")
    raw_groups = raw.get("groups", [])
    raw_assignments = raw.get("assignments", {})
    if not isinstance(raw_groups, list) or not isinstance(raw_assignments, dict):
        raise ValueError("preset_groups.json 파일 형식을 확인하세요.")
    groups: list[str] = []
    seen_groups: set[str] = set()
    for entry in raw_groups:
        name = normalize_preset_group_name(entry)
        if name and name not in seen_groups:
            seen_groups.add(name)
            groups.append(name)
    assignments: dict[str, dict[str, str]] = {}
    for category, mapping in raw_assignments.items():
        if not isinstance(category, str) or not isinstance(mapping, dict):
            raise ValueError("preset_groups.json 카테고리 형식을 확인하세요.")
        cleaned: dict[str, str] = {}
        for preset_name, group_name in mapping.items():
            if not isinstance(preset_name, str) or not preset_name.strip():
                continue
            normalized_group = normalize_preset_group_name(group_name)
            if not normalized_group:
                continue
            cleaned[preset_name] = normalized_group
            if normalized_group not in seen_groups:
                seen_groups.add(normalized_group)
                groups.append(normalized_group)
        if cleaned:
            assignments[category] = cleaned
    return {"version": 1, "groups": groups, "assignments": assignments}


def load_preset_groups(storage_dir: Path | str) -> dict:
    path = Path(storage_dir) / PRESET_GROUP_FILENAME
    if not path.is_file():
        return default_preset_groups_document()
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    return _validate_document(raw)


def _ensure_group(doc: dict, group: str) -> None:
    if group and group not in doc["groups"]:
        doc["groups"].append(group)


def get_preset_group(doc: dict, category: str, name: str) -> str:
    return doc.get("assignments", {}).get(category, {}).get(name, "")


def prune_preset_groups(doc: dict, active_tags: dict, hidden_tags: dict | None = None) -> dict:
    """Drop assignments for deleted local presets while keeping declared groups."""
    hidden = hidden_tags or {}
    result = _validate_document(doc)
    next_assignments: dict[str, dict[str, str]] = {}
    for category, mapping in result["assignments"].items():
        active_cat = active_tags.get(category, {})
        hidden_cat = hidden.get(category, {})
        valid_names = set()
        if isinstance(active_cat, dict):
            valid_names.update(active_cat.keys())
        if isinstance(hidden_cat, dict):
            valid_names.update(hidden_cat.keys())
        kept = {name: group for name, group in mapping.items() if name in valid_names}
        if kept:
            next_assignments[category] = kept
            for group in kept.values():
                _ensure_group(result, group)
    result["assignments"] = next_assignments
    return result


def add_preset_group(doc: dict, group: str) -> dict:
    normalized = normalize_preset_group_name(group)
    if not normalized:
        raise ValueError("추가할 사용자 그룹 이름을 입력하세요.")
    result = copy.deepcopy(_validate_document(doc))
    if any(existing.casefold() == normalized.casefold() for existing in result["groups"]):
        raise ValueError(f"이미 존재하는 사용자 그룹입니다: {normalized}")
    result["groups"].append(normalized)
    return result


def set_preset_group_assignment(doc: dict, category: str, name: str, group: str) -> dict:
    normalized = normalize_preset_group_name(group)
    result = copy.deepcopy(_validate_document(doc))
    cat_map = result["assignments"].setdefault(category, {})
    if normalized:
        _ensure_group(result, normalized)
        cat_map[name] = normalized
    else:
        cat_map.pop(name, None)
        if not cat_map:
            result["assignments"].pop(category, None)
    return result


def rename_preset_group_assignment(
    doc: dict,
    category: str,
    old_name: str,
    new_name: str,
    group: str | None = None,
) -> dict:
    result = copy.deepcopy(_validate_document(doc))
    cat_map = result["assignments"].get(category, {})
    existing_group = cat_map.pop(old_name, "")
    target_group = existing_group if group is None else normalize_preset_group_name(group)
    if target_group:
        _ensure_group(result, target_group)
        result["assignments"].setdefault(category, {})[new_name] = target_group
    elif category in result["assignments"]:
        result["assignments"][category].pop(new_name, None)
        if not result["assignments"][category]:
            result["assignments"].pop(category, None)
    return result


def remove_preset_group_assignment(doc: dict, category: str, name: str) -> dict:
    result = copy.deepcopy(_validate_document(doc))
    cat_map = result["assignments"].get(category)
    if cat_map is not None:
        cat_map.pop(name, None)
        if not cat_map:
            result["assignments"].pop(category, None)
    return result


def rename_preset_group(doc: dict, old_group: str, new_group: str) -> dict:
    old_name = normalize_preset_group_name(old_group)
    new_name = normalize_preset_group_name(new_group)
    if not old_name or not new_name:
        raise ValueError("변경할 그룹 이름을 입력하세요.")
    result = copy.deepcopy(_validate_document(doc))
    if old_name not in result["groups"]:
        raise ValueError(f"그룹을 찾을 수 없습니다: {old_name}")
    if old_name != new_name and any(
        existing.casefold() == new_name.casefold() for existing in result["groups"]
    ):
        raise ValueError(f"이미 존재하는 사용자 그룹입니다: {new_name}")
    result["groups"] = [new_name if g == old_name else g for g in result["groups"]]
    for cat_map in result["assignments"].values():
        for preset_name, assigned in list(cat_map.items()):
            if assigned == old_name:
                cat_map[preset_name] = new_name
    return result


def preset_group_members(doc: dict, group: str) -> list[tuple[str, str]]:
    """List the (category, preset name) pairs assigned to a custom group."""
    target = normalize_preset_group_name(group)
    return [(category, name) for category, mapping in doc.get("assignments", {}).items()
            for name, assigned in mapping.items() if target and assigned == target]


def delete_preset_group(doc: dict, group: str) -> dict:
    """Remove a custom group and return its presets to default ungrouped local."""
    target = normalize_preset_group_name(group)
    if not target:
        raise ValueError("삭제할 사용자 그룹을 선택하세요.")
    result = copy.deepcopy(_validate_document(doc))
    if target not in result["groups"]:
        raise ValueError(f"그룹을 찾을 수 없습니다: {target}")
    result["groups"] = [g for g in result["groups"] if g != target]
    for category in list(result["assignments"]):
        cat_map = {
            preset_name: assigned
            for preset_name, assigned in result["assignments"][category].items()
            if assigned != target
        }
        if cat_map:
            result["assignments"][category] = cat_map
        else:
            result["assignments"].pop(category, None)
    return result


def public_preset_groups(doc: dict) -> dict:
    validated = _validate_document(doc)
    groups = sorted(validated["groups"], key=lambda item: item.casefold())
    assignments = {
        category: dict(sorted(mapping.items(), key=lambda pair: pair[0].casefold()))
        for category, mapping in validated["assignments"].items()
        if mapping
    }
    return {"groups": groups, "assignments": assignments}
