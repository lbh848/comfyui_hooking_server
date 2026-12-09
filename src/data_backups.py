"""Bounded JSON histories for settings and presets, always outside shipped files."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import uuid

from app_paths import install_root
from preset_locations import PRESET_LOCATIONS

MAX_BACKUPS = 100
ASSET_PRESET_FILES = frozenset({
    "tags.json", "hidden_tags.json", "bot.json", "tag_filter_profiles.json",
    "lora_manage.json", "style_lora_manage.json", "bot_lora_manage.json",
} | {Path(location.local).name for location in PRESET_LOCATIONS.values()
     if location.local.startswith("data/asset_data/") and not location.directory})
BG_ASSET_PRESET_FILES = frozenset({
    "tags.json", "hidden_tags.json", "name_mapping.json",
} | {Path(location.local).name for location in PRESET_LOCATIONS.values()
     if location.local.startswith("data/bg_asset_data/") and not location.directory})
_digest_cache_lock = threading.RLock()
_digest_cache: dict[Path, tuple[tuple, str | None, str]] = {}
_DIGEST_INDEX_VERSION = 1


@dataclass(frozen=True)
class BackupPolicy:
    directory: Path
    prefix: str = "snapshot_"
    pattern: str = "snapshot_*.json"
    ignored_keys: tuple[str, ...] = ()


def backup_policy(path: str | Path) -> BackupPolicy | None:
    """Recognize only owned JSON documents; never walk Comfy or copy models."""
    path = Path(path).absolute()
    if path.suffix != ".json":
        return None
    for parent in path.parents:
        relative = path.relative_to(parent)
        parts = relative.parts
        root = parent.parent
        if parent.name == "config" and len(parts) == 1:
            if path.name == "settings.json":
                return BackupPolicy(root / "data/backups/config", "config_before_save_", "config_before_save_*.json")
            return BackupPolicy(root / "data/backups/presets/user/config" / path.name)
        if parent.name == "src" and (
            len(parts) == 2 and parts[0] == "presets"
            or len(parts) == 3 and parts[:2] == ("presets", "chain_presets")
            or relative.as_posix() in {"defaults/illustration/bot.json", "defaults/emotion/bot.json",
                                       "prompts/bot_system_prompt/presets.json"}
        ):
            # Adopt the existing tag catalog history rather than starting a second one.
            if relative.as_posix() == "presets/presets.json":
                return BackupPolicy(root / "data/asset_data/backup", "preset_import_presets_", "preset_import_presets_*.json")
            return BackupPolicy(root / "data/backups/presets/distribution" / relative)
        if parent.name == "data":
            if len(parts) == 2 and parts[0] == "asset_data" and path.name in ASSET_PRESET_FILES:
                if path.name == "bot.json":
                    return BackupPolicy(parent / "asset_data/backups", "bot.json.bak_", "bot.json.bak_*")
                if path.name in {"tags.json", "hidden_tags.json"}:
                    prefix = f"preset_import_{path.stem}_"
                    return BackupPolicy(parent / "asset_data/backup", prefix, prefix + "*.json")
                return BackupPolicy(parent / "backups/presets/user" / relative)
            if len(parts) == 2 and parts[0] == "bg_asset_data" and path.name in BG_ASSET_PRESET_FILES:
                return BackupPolicy(parent / "backups/presets/user" / relative)
            if parts[0] == "chain_presets" and (len(parts) == 2 or len(parts) == 3 and parts[1] == "hidden"):
                return BackupPolicy(parent / "backups/presets/user" / relative, ignored_keys=("saved_at",))
            if relative.as_posix() == "prompts/bot_system_prompt/presets.json":
                return BackupPolicy(parent / "backups/presets/user" / relative)
    return None


_UNSET = object()
_HASH_CHUNK_BYTES = 1024 * 1024


def _canonical_json_bytes(value, ignored_keys: tuple[str, ...] = ()) -> bytes:
    if ignored_keys and isinstance(value, dict):
        value = {key: item for key, item in value.items() if key not in ignored_keys}
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def content_digest(payload: bytes, ignored_keys: tuple[str, ...] = ()) -> str:
    try:
        payload = _canonical_json_bytes(json.loads(payload), ignored_keys)
    except (ValueError, UnicodeError):
        # A damaged previous document is still recoverable from its original bytes.
        pass
    return hashlib.sha256(payload).hexdigest()


def content_digest_value(value, ignored_keys: tuple[str, ...] = (), *, fallback_payload: bytes | None = None) -> str:
    try:
        return hashlib.sha256(_canonical_json_bytes(value, ignored_keys)).hexdigest()
    except TypeError:
        # Mixed dict key types become strings once serialized to JSON.
        if fallback_payload is None:
            fallback_payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        return content_digest(fallback_payload, ignored_keys)


def _cache_key(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path.absolute()


def _stat_signature(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)


def _file_signature(path: Path, ignored_keys: tuple[str, ...]) -> tuple:
    return (*_stat_signature(path), ignored_keys)


def _raw_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def _digest_index_path(policy: BackupPolicy) -> Path:
    return policy.directory / f".{policy.prefix}digests.json"


def _valid_index_entry(entry: object) -> tuple[tuple[int, int, int, int], str | None, str] | None:
    if not isinstance(entry, dict):
        return None
    sig = entry.get("sig")
    raw_sha256 = entry.get("raw_sha256")
    digest = entry.get("digest")
    if (
        not isinstance(sig, list)
        or len(sig) != 4
        or not all(isinstance(part, int) and not isinstance(part, bool) for part in sig)
        or not isinstance(raw_sha256, str)
        or not raw_sha256
        or (digest is not None and (not isinstance(digest, str) or not digest))
    ):
        return None
    return ((sig[0], sig[1], sig[2], sig[3]), digest, raw_sha256)


class _DigestIndex:
    """Per-channel on-disk digest cache synchronized under the backup history lock."""

    def __init__(self, policy: BackupPolicy):
        self.policy = policy
        self.path = _digest_index_path(policy)
        self.sources: dict[str, dict] = {}
        self.history: dict[str, dict] = {}
        self.dirty = False
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_bytes())
        except (OSError, ValueError, UnicodeError):
            return
        if (
            not isinstance(raw, dict)
            or raw.get("version") != _DIGEST_INDEX_VERSION
            or tuple(raw.get("ignored_keys") or ()) != self.policy.ignored_keys
        ):
            return
        for bucket_name, target in (("sources", self.sources), ("history", self.history)):
            loaded = raw.get(bucket_name)
            if not isinstance(loaded, dict):
                continue
            for key, entry in loaded.items():
                if not isinstance(key, str):
                    continue
                parsed = _valid_index_entry(entry)
                if parsed is not None:
                    sig, digest, raw_sha256 = parsed
                    target[key] = {"sig": list(sig), "digest": digest, "raw_sha256": raw_sha256}

    def _slot(self, path: Path, *, is_history: bool) -> tuple[dict[str, dict], str]:
        if is_history:
            return self.history, path.name
        return self.sources, str(_cache_key(path))

    def _lookup_cached(
        self,
        bucket: dict[str, dict],
        key: str,
        path: Path,
        sig: tuple[int, int, int, int],
    ) -> tuple[str | None, str] | None:
        full_sig = (*sig, self.policy.ignored_keys)
        cache_key = _cache_key(path)
        with _digest_cache_lock:
            mem = _digest_cache.get(cache_key)
        mem_hit = (mem[1], mem[2]) if mem and mem[0] == full_sig else None
        disk_parsed = _valid_index_entry(bucket.get(key))
        disk_hit = (disk_parsed[1], disk_parsed[2]) if disk_parsed and disk_parsed[0] == sig else None
        if mem_hit is None and disk_hit is None:
            return None
        if mem_hit is not None and disk_hit is not None:
            digest = mem_hit[0] if mem_hit[0] is not None else disk_hit[0]
            raw_sha256 = mem_hit[1] or disk_hit[1]
        else:
            digest, raw_sha256 = mem_hit if mem_hit is not None else disk_hit
        if mem_hit != (digest, raw_sha256):
            with _digest_cache_lock:
                _digest_cache[cache_key] = (full_sig, digest, raw_sha256)
        if disk_hit != (digest, raw_sha256):
            bucket[key] = {"sig": list(sig), "digest": digest, "raw_sha256": raw_sha256}
            self.dirty = True
        return digest, raw_sha256

    def cached(self, path: Path, *, is_history: bool) -> tuple[str | None, str] | None:
        try:
            sig = _stat_signature(path)
        except OSError:
            return None
        bucket, key = self._slot(path, is_history=is_history)
        return self._lookup_cached(bucket, key, path, sig)

    def record(
        self,
        path: Path,
        sig: tuple[int, int, int, int],
        digest: str | None,
        raw_sha256: str,
        *,
        is_history: bool,
    ) -> None:
        bucket, key = self._slot(path, is_history=is_history)
        full_sig = (*sig, self.policy.ignored_keys)
        cache_key = _cache_key(path)
        if digest is None:
            existing = self._lookup_cached(bucket, key, path, sig)
            if existing is not None and existing[0] is not None:
                digest = existing[0]
        with _digest_cache_lock:
            _digest_cache[cache_key] = (full_sig, digest, raw_sha256)
        new_entry = {"sig": list(sig), "digest": digest, "raw_sha256": raw_sha256}
        if bucket.get(key) != new_entry:
            bucket[key] = new_entry
            self.dirty = True

    def raw_sha256(self, path: Path, *, is_history: bool) -> str:
        sig = _stat_signature(path)
        bucket, key = self._slot(path, is_history=is_history)
        hit = self._lookup_cached(bucket, key, path, sig)
        if hit is not None:
            return hit[1]
        raw_sha256 = _raw_file_sha256(path)
        self.record(path, sig, None, raw_sha256, is_history=is_history)
        return raw_sha256

    def digests(self, path: Path, *, is_history: bool) -> tuple[str, str]:
        sig = _stat_signature(path)
        bucket, key = self._slot(path, is_history=is_history)
        hit = self._lookup_cached(bucket, key, path, sig)
        if hit is not None and hit[0] is not None:
            return hit[0], hit[1]
        raw = path.read_bytes()
        raw_sha256 = hashlib.sha256(raw).hexdigest()
        digest = content_digest(raw, self.policy.ignored_keys)
        self.record(path, sig, digest, raw_sha256, is_history=is_history)
        return digest, raw_sha256

    def move_history(self, old_path: Path, new_path: Path, digest: str, raw_sha256: str) -> None:
        if self.history.pop(old_path.name, None) is not None:
            self.dirty = True
        with _digest_cache_lock:
            _digest_cache.pop(_cache_key(old_path), None)
        try:
            sig = _stat_signature(new_path)
        except OSError:
            return
        self.record(new_path, sig, digest, raw_sha256, is_history=True)

    def remove_history(self, item: Path) -> None:
        if self.history.pop(item.name, None) is not None:
            self.dirty = True
        with _digest_cache_lock:
            _digest_cache.pop(_cache_key(item), None)

    def prune_missing_history(self, current_names: set[str]) -> None:
        missing = [name for name in self.history if name not in current_names]
        if missing:
            for name in missing:
                self.history.pop(name, None)
            self.dirty = True

    def record_source_after_write(
        self,
        path: Path,
        digest: str,
        raw_sha256: str,
        *,
        expected_size: int | None = None,
    ) -> None:
        try:
            sig = _stat_signature(path)
        except OSError:
            return
        if expected_size is not None and sig[0] != expected_size:
            return
        self.record(path, sig, digest, raw_sha256, is_history=False)

    def save(self) -> None:
        if not self.dirty or not self.policy.directory.is_dir():
            return
        payload = json.dumps(
            {
                "version": _DIGEST_INDEX_VERSION,
                "ignored_keys": list(self.policy.ignored_keys),
                "sources": self.sources,
                "history": self.history,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        temporary: str | None = None
        try:
            descriptor, temporary = tempfile.mkstemp(
                prefix=f".{self.path.name}.",
                suffix=".part",
                dir=self.policy.directory,
            )
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
            os.replace(temporary, self.path)
            self.dirty = False
        except OSError:
            pass
        finally:
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)


def _cache_file_digests(
    path: Path,
    policy: BackupPolicy,
    digest: str,
    raw_sha256: str,
    *,
    expected_size: int | None = None,
) -> None:
    try:
        signature = _file_signature(path, policy.ignored_keys)
    except OSError:
        return
    if expected_size is not None and signature[0] != expected_size:
        return
    with _digest_cache_lock:
        _digest_cache[_cache_key(path)] = (signature, digest, raw_sha256)


def _file_digests(path: Path, policy: BackupPolicy) -> tuple[str, str]:
    key = _cache_key(path)
    signature = _file_signature(path, policy.ignored_keys)
    with _digest_cache_lock:
        cached = _digest_cache.get(key)
        if cached and cached[0] == signature and cached[1] is not None:
            return cached[1], cached[2]
    raw = path.read_bytes()
    raw_sha256 = hashlib.sha256(raw).hexdigest()
    digest = content_digest(raw, policy.ignored_keys)
    with _digest_cache_lock:
        _digest_cache[key] = (signature, digest, raw_sha256)
    return digest, raw_sha256


def _file_digest(path: Path, policy: BackupPolicy) -> str:
    return _file_digests(path, policy)[0]


def _history(policy: BackupPolicy) -> list[Path]:
    def order(path):
        stamp = re.search(r"\d{8}_\d{6}(?:_\d{6})?", path.name)
        return (stamp.group() if stamp else "", path.stat().st_ctime_ns, path.name)
    return sorted((path for path in policy.directory.glob(policy.pattern)
                   if path.is_file() and not path.is_symlink()), key=order, reverse=True)


def _snapshot(
    path: Path,
    policy: BackupPolicy,
    *,
    current_digest: str | None = None,
    current_raw_sha256: str | None = None,
    index: _DigestIndex | None = None,
) -> Path | None:
    if not path.is_file():
        return None
    policy.directory.mkdir(parents=True, exist_ok=True)
    owns_index = index is None
    if index is None:
        index = _DigestIndex(policy)
    try:
        history = _history(policy)
        index.prune_missing_history({item.name for item in history})

        # Fast path when the file already matches the latest snapshot and history is bounded:
        # avoids canonical JSON parsing and scanning older backups on every startup.
        if history:
            head = history[0]
            head_matches = False
            path_cached = (
                (current_digest, current_raw_sha256)
                if current_raw_sha256 is not None
                else index.cached(path, is_history=False)
            )
            head_cached = index.cached(head, is_history=True)
            if path_cached is not None and head_cached is not None:
                if path_cached[1] == head_cached[1]:
                    head_matches = True
                elif path_cached[0] is not None and head_cached[0] is not None and path_cached[0] == head_cached[0]:
                    head_matches = True
            if not head_matches:
                try:
                    same_size = path.stat().st_size == head.stat().st_size
                except OSError:
                    same_size = False
                if same_size:
                    path_raw = current_raw_sha256 or index.raw_sha256(path, is_history=False)
                    head_raw = index.raw_sha256(head, is_history=True)
                    if path_raw == head_raw:
                        head_matches = True
            if head_matches and len(history) <= MAX_BACKUPS:
                return head

        if current_digest is None or current_raw_sha256 is None:
            digest, raw_sha256 = index.digests(path, is_history=False)
        else:
            digest, raw_sha256 = current_digest, current_raw_sha256

        existing = None
        existing_raw_sha256 = raw_sha256
        if history:
            head_digest, head_raw = index.digests(history[0], is_history=True)
            if head_digest == digest:
                existing = history[0]
                existing_raw_sha256 = head_raw
                if len(history) <= MAX_BACKUPS:
                    return existing
            else:
                for item in history[1:]:
                    item_digest, item_raw = index.digests(item, is_history=True)
                    if item_digest == digest:
                        existing = item
                        existing_raw_sha256 = item_raw
                        break

        if existing is None or existing != history[0]:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            destination = policy.directory / f"{policy.prefix}{stamp}_{uuid.uuid4().hex[:8]}.json"
            if existing is not None:
                existing.replace(destination)
                index.move_history(existing, destination, digest, existing_raw_sha256)
            else:
                temporary = destination.with_suffix(".part")
                try:
                    shutil.copy2(path, temporary)
                    temp_raw_sha256 = _raw_file_sha256(temporary)
                    if temp_raw_sha256 != raw_sha256 and content_digest(temporary.read_bytes(), policy.ignored_keys) != digest:
                        raise OSError(f"백업 중 원본이 변경되었습니다: {path}")
                    os.replace(temporary, destination)
                    try:
                        dest_sig = _stat_signature(destination)
                        index.record(destination, dest_sig, digest, temp_raw_sha256, is_history=True)
                    except OSError:
                        pass
                finally:
                    temporary.unlink(missing_ok=True)
            existing = destination

        seen = set()
        for item in _history(policy):
            if len(seen) >= MAX_BACKUPS:
                item.unlink()
                index.remove_history(item)
                continue
            item_digest, _ = index.digests(item, is_history=True)
            if item_digest in seen:
                item.unlink()
                index.remove_history(item)
            else:
                seen.add(item_digest)
        return existing
    finally:
        if owns_index:
            index.save()


def backup_json_file(path: str | Path, policy: BackupPolicy | None = None) -> Path | None:
    from configuration import settings_lock
    path = Path(path)
    policy = policy or backup_policy(path)
    if policy is None:
        raise ValueError(f"백업 대상 설정/프리셋 경로가 아닙니다: {path}")
    with settings_lock(policy.directory / f"{policy.prefix}history"):
        return _snapshot(path, policy)


@contextmanager
def backup_before_write(
    path: Path,
    payload: bytes,
    policy: BackupPolicy | None = None,
    *,
    value=_UNSET,
):
    """Serialize snapshot and replacement; identical saves do neither."""
    from configuration import settings_lock
    policy = policy or backup_policy(path)
    if policy is None:
        yield False
        return
    with settings_lock(policy.directory / f"{policy.prefix}history"):
        index = _DigestIndex(policy)
        payload_raw_sha256 = hashlib.sha256(payload).hexdigest()
        target_digest = None
        try:
            if path.exists():
                cached_source = index.cached(path, is_history=False)
                if cached_source is not None:
                    if cached_source[1] == payload_raw_sha256:
                        yield True
                        return
                else:
                    try:
                        same_size = path.stat().st_size == len(payload)
                    except OSError:
                        same_size = False
                    if same_size and index.raw_sha256(path, is_history=False) == payload_raw_sha256:
                        yield True
                        return
                current_digest, current_raw_sha256 = index.digests(path, is_history=False)
                if current_raw_sha256 == payload_raw_sha256:
                    yield True
                    return
                target_digest = (
                    content_digest_value(value, policy.ignored_keys, fallback_payload=payload)
                    if value is not _UNSET
                    else content_digest(payload, policy.ignored_keys)
                )
                if current_digest == target_digest:
                    yield True
                    return
                _snapshot(
                    path,
                    policy,
                    current_digest=current_digest,
                    current_raw_sha256=current_raw_sha256,
                    index=index,
                )
            else:
                target_digest = (
                    content_digest_value(value, policy.ignored_keys, fallback_payload=payload)
                    if value is not _UNSET
                    else content_digest(payload, policy.ignored_keys)
                )
            yield False
            if target_digest is not None and path.is_file():
                index.record_source_after_write(
                    path,
                    target_digest,
                    payload_raw_sha256,
                    expected_size=len(payload),
                )
        finally:
            index.save()


def backup_presets(project_root: str | Path) -> dict:
    """One startup sweep of explicit preset locations, including hidden chains."""
    root = install_root(project_root)
    paths = set((root / "src/presets").glob("*.json"))
    paths.update((root / "src/presets/chain_presets").glob("*.json"))
    paths.update((root / "config").glob("*_presets.json"))
    for location in PRESET_LOCATIONS.values():
        if not location.directory:
            paths.update((root / location.builtin, root / location.local))
    paths.update(root / "data/asset_data" / name for name in ASSET_PRESET_FILES)
    paths.update(root / "data/bg_asset_data" / name for name in BG_ASSET_PRESET_FILES)
    paths.update((root / "data/chain_presets").glob("*.json"))
    paths.update((root / "data/chain_presets/hidden").glob("*.json"))
    paths.update(root / relative for relative in (
        "src/defaults/illustration/bot.json", "src/defaults/emotion/bot.json",
        "src/prompts/bot_system_prompt/presets.json",
        "data/prompts/bot_system_prompt/presets.json",
    ))
    saved, errors = [], []
    for path in sorted(paths):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            saved.append(str(backup_json_file(path)))
        except Exception as exc:
            errors.append(str(path))
            print(f"[PRESET_BACKUP] 백업 실패: path={path}, error={exc}")
    print(f"[PRESET_BACKUP] 시작 백업 완료: 확인={len(saved)}, 실패={len(errors)}, 파일별 최대={MAX_BACKUPS}")
    return {"backups": saved, "errors": errors}
