"""Persistent sidecar index for manual-draw character tag snapshots.

Avoids scanning and JSON-parsing thousands of ``*_info.json`` files on every
manual draw save or history lookup.
"""
from __future__ import annotations

import copy
import json
import os
import threading
from typing import Any, Iterable

INDEX_FILENAME = "_manual_tag_index.json"
_SCHEMA_VERSION = 1

_lock = threading.RLock()
_caches: dict[str, dict[str, Any]] = {}
_pending_reservations: dict[str, dict[str, dict[tuple[str, str, str], int]]] = {}


def _dir_key(backup_dir: str) -> str:
    return os.path.normcase(os.path.abspath(backup_dir))


def _index_path(backup_dir: str) -> str:
    return os.path.join(backup_dir, INDEX_FILENAME)


def _extract_slim_characters(raw_tags: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_tags, dict):
        return {}
    characters: dict[str, dict[str, Any]] = {}
    for char_name, item in raw_tags.items():
        if not isinstance(item, dict):
            continue
        raw_version = item.get("version")
        try:
            version = int(raw_version or 0)
        except (TypeError, ValueError):
            version = 0
        characters[str(char_name)] = {
            "visual_profile_id": item.get("visual_profile_id"),
            "version": version,
        }
    return characters


def _atomic_write_index(backup_dir: str, state: dict[str, Any]) -> None:
    target_path = _index_path(backup_dir)
    tmp_path = os.path.join(
        backup_dir,
        f".{INDEX_FILENAME}.{os.getpid()}.{threading.get_ident()}.tmp",
    )
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "entries": state["entries"],
        "scanned_empty": state["scanned_empty"],
    }
    try:
        with open(tmp_path, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp_path, target_path)
    except Exception as exc:
        print(f"[MANUAL_TAG_INDEX] 인덱스 저장 실패({target_path}): {exc}")
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass


def _load_existing_index(backup_dir: str) -> tuple[bool, dict[str, dict[str, Any]], dict[str, list[int]]]:
    path = _index_path(backup_dir)
    if not os.path.isfile(path):
        return False, {}, {}
    try:
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
    except Exception as exc:
        print(f"[MANUAL_TAG_INDEX] 기존 인덱스 읽기 실패, 재구축({path}): {exc}")
        return False, {}, {}
    if not isinstance(data, dict) or data.get("schema_version") != _SCHEMA_VERSION:
        return False, {}, {}
    raw_entries = data.get("entries")
    raw_empty = data.get("scanned_empty")
    if not isinstance(raw_entries, dict) or not isinstance(raw_empty, dict):
        return False, {}, {}
    entries: dict[str, dict[str, Any]] = {}
    for base, item in raw_entries.items():
        if (
            isinstance(base, str)
            and isinstance(item, dict)
            and isinstance(item.get("characters"), dict)
        ):
            entries[base] = item
    scanned_empty: dict[str, list[int]] = {}
    for base, sig in raw_empty.items():
        if (
            isinstance(base, str)
            and isinstance(sig, list)
            and len(sig) == 2
            and isinstance(sig[0], int)
            and isinstance(sig[1], int)
        ):
            scanned_empty[base] = sig
    return True, entries, scanned_empty


def _ensure_index_locked(backup_dir: str) -> dict[str, Any]:
    key = _dir_key(backup_dir)
    cached = _caches.get(key)
    if cached is not None:
        return cached

    had_index_file, entries, scanned_empty = _load_existing_index(backup_dir)
    info_stats: dict[str, tuple[int, int]] = {}
    info_suffix = "_info.json"
    info_suffix_len = len(info_suffix)
    try:
        with os.scandir(backup_dir) as it:
            for dir_entry in it:
                name = dir_entry.name
                if not name.endswith(info_suffix):
                    continue
                try:
                    if not dir_entry.is_file():
                        continue
                    st = dir_entry.stat()
                except OSError:
                    continue
                base = name[:-info_suffix_len]
                info_stats[base] = (int(st.st_mtime_ns), int(st.st_size))
    except FileNotFoundError:
        return {"entries": {}, "scanned_empty": {}}

    dirty = False
    for base in list(entries.keys()):
        if base not in info_stats:
            entries.pop(base, None)
            dirty = True
    for base in list(scanned_empty.keys()):
        if base not in info_stats:
            scanned_empty.pop(base, None)
            dirty = True

    to_read: list[str] = []
    scan_all_small_dir = not had_index_file and len(info_stats) <= 100
    for base, (mtime_ns, size) in info_stats.items():
        existing = entries.get(base)
        if existing is not None:
            if (existing.get("mtime_ns"), existing.get("size")) != (mtime_ns, size):
                to_read.append(base)
            continue
        is_manual = "_manual-" in base
        if is_manual:
            if scanned_empty.get(base) != [mtime_ns, size]:
                to_read.append(base)
        elif scan_all_small_dir:
            to_read.append(base)

    for base in to_read:
        mtime_ns, size = info_stats[base]
        info_path = os.path.join(backup_dir, f"{base}_info.json")
        try:
            with open(info_path, "r", encoding="utf-8") as fp:
                info = json.load(fp)
        except Exception:
            if entries.pop(base, None) is not None:
                dirty = True
            if "_manual-" in base:
                if scanned_empty.get(base) != [mtime_ns, size]:
                    scanned_empty[base] = [mtime_ns, size]
                    dirty = True
            continue
        if not isinstance(info, dict):
            if entries.pop(base, None) is not None:
                dirty = True
            if "_manual-" in base and scanned_empty.get(base) != [mtime_ns, size]:
                scanned_empty[base] = [mtime_ns, size]
                dirty = True
            continue
        characters = _extract_slim_characters(info.get("manual_character_tags"))
        if characters:
            entries[base] = {
                "bot_name": str(info.get("bot_name") or ""),
                "mtime_ns": mtime_ns,
                "size": size,
                "characters": characters,
            }
            scanned_empty.pop(base, None)
            dirty = True
        else:
            if entries.pop(base, None) is not None:
                dirty = True
            if "_manual-" in base and scanned_empty.get(base) != [mtime_ns, size]:
                scanned_empty[base] = [mtime_ns, size]
                dirty = True

    state: dict[str, Any] = {
        "entries": entries,
        "scanned_empty": scanned_empty,
    }
    if (not had_index_file or dirty) and (info_stats or entries):
        _atomic_write_index(backup_dir, state)
    _caches[key] = state
    return state


def allocate_manual_tag_versions(
    backup_dir: str,
    base_name: str,
    bot_name: str,
    manual_character_tags: dict[str, Any],
) -> dict[str, Any]:
    """Deep-copy manual character tag snapshots and reserve next version numbers."""
    bot_name = str(bot_name or "")
    key = _dir_key(backup_dir)
    with _lock:
        state = _ensure_index_locked(backup_dir)
        snapshots = copy.deepcopy(manual_character_tags)
        reservations: dict[tuple[str, str, str], int] = {}
        active_pending = _pending_reservations.get(key, {})
        for char_name, snapshot in snapshots.items():
            if not isinstance(snapshot, dict):
                continue
            profile_id = snapshot.get("visual_profile_id")
            profile_key = "" if profile_id is None else str(profile_id)
            max_version = 0
            for entry in state["entries"].values():
                if entry.get("bot_name") != bot_name:
                    continue
                char_meta = (entry.get("characters") or {}).get(char_name)
                if (
                    isinstance(char_meta, dict)
                    and char_meta.get("visual_profile_id") == profile_id
                ):
                    try:
                        ver = int(char_meta.get("version") or 0)
                    except (TypeError, ValueError):
                        ver = 0
                    if ver > max_version:
                        max_version = ver
            for reserved_base, reserved_map in active_pending.items():
                if reserved_base == base_name:
                    continue
                reserved_ver = reserved_map.get((bot_name, str(char_name), profile_key))
                if reserved_ver is not None and reserved_ver > max_version:
                    max_version = reserved_ver
            next_version = max_version + 1
            snapshot["version"] = next_version
            reservations[(bot_name, str(char_name), profile_key)] = next_version
        if reservations:
            _pending_reservations.setdefault(key, {})[base_name] = reservations
        return snapshots


def record_manual_tag_backup(
    backup_dir: str,
    base_name: str,
    bot_name: str,
    snapshots: dict[str, Any],
    *,
    info_signature: tuple[int, int] | None = None,
    info_path: str | None = None,
) -> None:
    """Persist a completed manual-draw backup into the index and clear its reservation."""
    bot_name = str(bot_name or "")
    key = _dir_key(backup_dir)
    if info_signature is not None:
        mtime_ns, size = int(info_signature[0]), int(info_signature[1])
    elif info_path:
        try:
            st = os.stat(info_path)
            mtime_ns, size = int(st.st_mtime_ns), int(st.st_size)
        except OSError:
            mtime_ns, size = 0, 0
    else:
        mtime_ns, size = 0, 0

    with _lock:
        state = _ensure_index_locked(backup_dir)
        characters = _extract_slim_characters(snapshots)
        if characters:
            state["entries"][base_name] = {
                "bot_name": bot_name,
                "mtime_ns": mtime_ns,
                "size": size,
                "characters": characters,
            }
            state["scanned_empty"].pop(base_name, None)
        pending = _pending_reservations.get(key)
        if pending is not None:
            pending.pop(base_name, None)
            if not pending:
                _pending_reservations.pop(key, None)
        if characters:
            _atomic_write_index(backup_dir, state)


def release_manual_tag_reservation(backup_dir: str, base_name: str) -> None:
    """Release version reservations if saving a manual-draw backup fails."""
    key = _dir_key(backup_dir)
    with _lock:
        pending = _pending_reservations.get(key)
        if pending is not None:
            pending.pop(base_name, None)
            if not pending:
                _pending_reservations.pop(key, None)


def remove_manual_tag_backups(backup_dir: str, base_names: Iterable[str]) -> None:
    """Remove deleted backups from the loaded index and persist if changed."""
    targets = {str(name) for name in base_names if name}
    if not targets:
        return
    key = _dir_key(backup_dir)
    with _lock:
        pending = _pending_reservations.get(key)
        if pending is not None:
            for name in targets:
                pending.pop(name, None)
            if not pending:
                _pending_reservations.pop(key, None)
        state = _caches.get(key)
        if state is None:
            return
        dirty = False
        for name in targets:
            if state["entries"].pop(name, None) is not None:
                dirty = True
            if state["scanned_empty"].pop(name, None) is not None:
                dirty = True
        if dirty:
            _atomic_write_index(backup_dir, state)


def observe_backup_info(
    backup_dir: str,
    base_name: str,
    info: dict[str, Any],
    info_signature: tuple[int, int] | None,
) -> None:
    """Record manual_character_tags discovered during background filter scans."""
    if not isinstance(info, dict) or not info.get("manual_character_tags"):
        return
    characters = _extract_slim_characters(info.get("manual_character_tags"))
    if not characters:
        return
    bot_name = str(info.get("bot_name") or "")
    mtime_ns, size = (
        (int(info_signature[0]), int(info_signature[1]))
        if info_signature is not None
        else (0, 0)
    )
    key = _dir_key(backup_dir)
    with _lock:
        state = _caches.get(key)
        if state is None:
            return
        new_entry = {
            "bot_name": bot_name,
            "mtime_ns": mtime_ns,
            "size": size,
            "characters": characters,
        }
        if state["entries"].get(base_name) == new_entry:
            return
        state["entries"][base_name] = new_entry
        state["scanned_empty"].pop(base_name, None)
        _atomic_write_index(backup_dir, state)


def find_matching_backups(
    backup_dir: str,
    bot_name: str,
    manual_character: str,
    profile_id: str,
) -> list[tuple[str, int]]:
    """Return ``(base_name, version)`` pairs matching the bot, character, and profile."""
    bot_name = str(bot_name or "")
    with _lock:
        state = _ensure_index_locked(backup_dir)
        matches: list[tuple[str, int]] = []
        for base_name, entry in state["entries"].items():
            if entry.get("bot_name") != bot_name:
                continue
            char_meta = (entry.get("characters") or {}).get(manual_character)
            if (
                isinstance(char_meta, dict)
                and char_meta.get("visual_profile_id") == profile_id
            ):
                try:
                    ver = int(char_meta.get("version") or 0)
                except (TypeError, ValueError):
                    ver = 0
                matches.append((base_name, ver))
        return matches
