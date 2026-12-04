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
_digest_cache: dict[Path, tuple[tuple, str, str]] = {}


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


def _file_signature(path: Path, ignored_keys: tuple[str, ...]) -> tuple:
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, ignored_keys)


def _raw_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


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
        if cached and cached[0] == signature:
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
) -> Path | None:
    if not path.is_file():
        return None
    policy.directory.mkdir(parents=True, exist_ok=True)
    if current_digest is None or current_raw_sha256 is None:
        digest, raw_sha256 = _file_digests(path, policy)
    else:
        digest, raw_sha256 = current_digest, current_raw_sha256
    history = _history(policy)
    existing = next((item for item in history if _file_digest(item, policy) == digest), None)
    if existing is None or existing != history[0]:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        destination = policy.directory / f"{policy.prefix}{stamp}_{uuid.uuid4().hex[:8]}.json"
        if existing is not None:
            existing_key = _cache_key(existing)
            with _digest_cache_lock:
                moved = _digest_cache.pop(existing_key, None)
            existing.replace(destination)
            if moved is not None:
                _cache_file_digests(destination, policy, moved[1], moved[2])
        else:
            temporary = destination.with_suffix(".part")
            try:
                shutil.copy2(path, temporary)
                temp_raw_sha256 = _raw_file_sha256(temporary)
                if temp_raw_sha256 != raw_sha256 and content_digest(temporary.read_bytes(), policy.ignored_keys) != digest:
                    raise OSError(f"백업 중 원본이 변경되었습니다: {path}")
                os.replace(temporary, destination)
                _cache_file_digests(destination, policy, digest, temp_raw_sha256)
            finally:
                temporary.unlink(missing_ok=True)
        existing = destination
    seen = set()
    for item in _history(policy):
        item_digest = _file_digest(item, policy)
        if item_digest in seen or len(seen) >= MAX_BACKUPS:
            item.unlink()
            with _digest_cache_lock:
                _digest_cache.pop(_cache_key(item), None)
        else:
            seen.add(item_digest)
    return existing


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
        payload_raw_sha256 = hashlib.sha256(payload).hexdigest()
        target_digest = None
        if path.exists():
            current_digest, current_raw_sha256 = _file_digests(path, policy)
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
            )
        else:
            target_digest = (
                content_digest_value(value, policy.ignored_keys, fallback_payload=payload)
                if value is not _UNSET
                else content_digest(payload, policy.ignored_keys)
            )
        yield False
        if target_digest is not None and path.is_file():
            _cache_file_digests(
                path,
                policy,
                target_digest,
                payload_raw_sha256,
                expected_size=len(payload),
            )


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
