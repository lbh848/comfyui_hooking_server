"""Export and import illustration bots as portable ZIP archives."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import stat
import threading
import time
import traceback
from urllib.parse import quote, unquote, urlencode, urlsplit
import uuid
import zipfile
import zlib

from aiohttp import web

from app_paths import SOURCE_DIR, data_root
from comfy_installer.model_metadata import complete_model_metadata
from comfy_installer.model_previews import PREVIEW_EXTENSIONS, preview_path
from configuration import config_path, read_config
from illustration_bot_distribution import bot_distribution
from lora_paths import MANAGED_LORA_ROOT, resolve_lora_load_paths, validate_lora_storage_name
from modes.character_lore import (
    CHARACTER_LORE_FILENAME,
    build_character_lore_store_payload,
    get_character_lore,
    load_bot_character_lore_readonly,
    unpack_character_lore_store_payload,
)
from modes.illust_prompt_builder import IllustPromptBuilder
from modes.lora_name_validation import validate_lora_project_name
from modes.visual_profiles import (
    PROFILE_ASSET_FOLDER,
    effective_character_cards,
    store_visual_cards,
    sync_primary_cards_to_portable_data,
)
from modes.word_rules import normalize_word_rules
from runtime_temp import runtime_temp_root
from settings_resources import ResourceLibrary

bot_mode_module = import_module("modes.bot_mode")
bot_lora_mode_module = import_module("modes.bot_lora_mode")


BOT_EXPORT_FORMAT = "soya-illustration-bot"
BOT_EXPORT_VERSION = 1
FALLBACK_IMPORTED_LORA_PROJECT = "imported"
IMPORTED_LORA_SESSION = "v1"
MAX_IMPORT_ZIP_SIZE_GB = 20
MAX_IMPORT_ZIP_SIZE = MAX_IMPORT_ZIP_SIZE_GB * 1024 * 1024 * 1024
MAX_MANIFEST_JSON_BYTES = 64 * 1024 * 1024
MAX_LORA_SIDECAR_BYTES = 8 * 1024 * 1024
STAGING_TTL_SECONDS = 30 * 60
STREAM_CHUNK_SIZE = 1024 * 1024

LORA_FILE_EXTENSIONS = {".safetensors", ".sft", ".ckpt", ".pt", ".pth", ".bin"}
CARD_LORA_KEYS = ("loras", "face_loras", "loras_solo", "loras_group", "style_loras")
ACTIVE_CARD_LORA_KEYS = ("loras", "face_loras", "loras_solo", "loras_group")
UNCOMPRESSED_EXTENSIONS = (
    set(bot_mode_module.IMAGE_EXTENSIONS)
    | LORA_FILE_EXTENSIONS
    | {".gif", ".bmp", ".zip"}
)
EXCLUDED_BOT_FIELDS = {"distribution_scope", "migration_id"}
EXCLUDED_CHARACTER_FIELDS = {"image_count"}
FACE_FILENAMES = (
    "_face_image.webp",
    "_face_image_prompt.json",
    "_face_image_source.json",
)
CHARACTER_CONFIG_FILENAMES = ("_utility_settings.json",)
_WINDOWS_RESERVED_STEMS = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}
_ILLEGAL_PART_RE = re.compile(r'[<>:"|?*\x00-\x1f]')


def _safe_relative_posix(value: str, *, single_segment: bool = False) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"허용되지 않는 상대 경로입니다: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts:
        raise ValueError(f"허용되지 않는 상대 경로입니다: {value!r}")
    if single_segment and len(path.parts) != 1:
        raise ValueError(f"파일 이름 형식을 확인하세요: {value!r}")
    for part in path.parts:
        if (
            not part
            or part in {".", ".."}
            or part.endswith((".", " "))
            or _ILLEGAL_PART_RE.search(part)
            or part.split(".", 1)[0].upper() in _WINDOWS_RESERVED_STEMS
        ):
            raise ValueError(f"허용되지 않는 경로 이름입니다: {value!r}")
    return path


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    return mode == stat.S_IFLNK


def _is_link_or_junction(path: Path) -> bool:
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def _ensure_inside(root: Path, candidate: Path) -> Path:
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    if resolved_candidate == resolved_root or not resolved_candidate.is_relative_to(resolved_root):
        raise ValueError(f"허용된 폴더 범위를 벗어난 경로입니다: {candidate}")
    return resolved_candidate


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(STREAM_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_stream_with_sha256(source: Path, writer) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    with source.open("rb") as reader:
        while chunk := reader.read(STREAM_CHUNK_SIZE):
            writer.write(chunk)
            digest.update(chunk)
            total += len(chunk)
    return total, digest.hexdigest()


def _loras_root(project_root: Path) -> Path:
    return data_root(project_root) / "comfy" / "models" / "loras"


def _bot_lora_root(project_root: Path) -> Path:
    cfg = read_config(config_path(project_root)) if config_path(project_root).is_file() else {}
    resolved = resolve_lora_load_paths(cfg, project_root)
    return Path(resolved["bot_lora_load_path"]).resolve()


def _normalize_lora_relative_path(entry: dict) -> str:
    raw = IllustPromptBuilder._resolve_lora_path(entry)
    normalized = str(raw or "").strip().replace("\\", "/").lstrip("/")
    if normalized.lower().startswith("loras/"):
        normalized = normalized[6:]
    if not normalized:
        return ""
    return _safe_relative_posix(normalized).as_posix()


def _find_lora_preview(lora_file: Path, entry: dict, read_root: Path) -> Path | None:
    raw_preview_url = str(entry.get("preview_url") or "").strip()
    if raw_preview_url:
        try:
            name = unquote(urlsplit(raw_preview_url).path.rsplit("/", 1)[-1])
            if name:
                safe_name = _safe_relative_posix(name, single_segment=True).as_posix()
                if Path(safe_name).suffix.lower() in PREVIEW_EXTENSIONS:
                    candidate = lora_file.parent / safe_name
                    if (
                        candidate.is_file()
                        and not _is_link_or_junction(candidate)
                        and candidate.resolve().is_relative_to(read_root.resolve())
                    ):
                        return candidate
        except ValueError:
            pass

    found = preview_path(lora_file, read_root)
    if found is not None and found.is_file():
        return found

    for ext in PREVIEW_EXTENSIONS:
        candidate = lora_file.parent / f"{lora_file.stem}-1{ext}"
        if (
            candidate.is_file()
            and not _is_link_or_junction(candidate)
            and candidate.resolve().is_relative_to(read_root.resolve())
        ):
            return candidate
    return None


def _find_lora_sidecar(
    lora_file: Path,
    suffix: str,
    read_root: Path,
    *,
    max_bytes: int = MAX_LORA_SIDECAR_BYTES,
) -> tuple[Path | None, str, int]:
    candidate = lora_file.with_suffix(suffix)
    try:
        if (
            not candidate.is_file()
            or _is_link_or_junction(candidate)
            or not candidate.resolve().is_relative_to(read_root.resolve())
        ):
            return None, "", 0
        size = candidate.stat().st_size
        if size <= 0 or size > max_bytes:
            return None, "", 0
        safe_name = _safe_relative_posix(candidate.name, single_segment=True).as_posix()
        return candidate.resolve(), safe_name, size
    except (ValueError, OSError):
        return None, "", 0


def _parse_bot_lora_path(original_path: str) -> dict | None:
    """Extract (project, character, visual_card_id, session) from a managed bot LoRA path."""
    parts = PurePosixPath(original_path).parts
    if (
        len(parts) < 8
        or parts[0].casefold() != MANAGED_LORA_ROOT.casefold()
        or parts[1].casefold() != "soya_bot_lora"
        or parts[3].casefold() != "lora"
    ):
        return None

    project = parts[4]
    char_name = parts[5]
    if parts[6] == PROFILE_ASSET_FOLDER:
        if len(parts) < 10:
            return None
        visual_card_id = parts[7]
        session = parts[8]
    else:
        visual_card_id = ""
        session = parts[6]

    if project.casefold() == "_imported" or validate_lora_project_name(project):
        return None
    if session.casefold() == "logs" or validate_lora_storage_name(session, "세션 이름"):
        return None
    if visual_card_id and validate_lora_storage_name(visual_card_id, "카드 ID"):
        return None
    return {
        "source_bot": parts[2],
        "project": project,
        "character": char_name,
        "visual_card_id": visual_card_id,
        "session": session,
    }


def _normalize_project_profile(raw_base: str) -> str:
    return "moss" if str(raw_base or "").strip().lower() == "moss" else "anima"


def _external_base_model_label(raw_base: str) -> str:
    return {
        "moss": "MOSS",
        "sdxl": "SDXL",
        "ilxl": "SDXL",
        "anima": "ANIMA",
    }.get(str(raw_base or "").strip().lower(), "")


def _build_bot_trained_preview_urls(
    bot_name: str,
    project_name: str,
    char_name: str,
    session_name: str,
    preview_filename: str,
    visual_card_id: str,
) -> tuple[str, str]:
    suffix = (
        f"bot_lora/trained/preview/"
        f"{quote(bot_name, safe='')}/{quote(project_name, safe='')}/"
        f"{quote(char_name, safe='')}/{quote(session_name, safe='')}/"
        f"{quote(preview_filename, safe='')}"
        f"?{urlencode({'visual_card_id': visual_card_id})}"
    )
    return f"/api/{suffix}", f"/api/setting/internal-lora/{suffix}"


def _resolve_external_lora_dest(
    loras_root: Path,
    original_path: str,
    target_bot_name: str,
    planned_paths_cf: set[str],
) -> tuple[Path, str]:
    """Choose a non-colliding local path inside loras_root (outside SOYA_CHAR_LORA and links)."""
    rel = _safe_relative_posix(original_path)
    if rel.parts[0].casefold() == MANAGED_LORA_ROOT.casefold():
        raise ValueError(f"외부 LoRA가 내부 관리 폴더 경로를 사용할 수 없습니다: {original_path}")

    resolved_root = loras_root.resolve()
    dest_parent = loras_root
    if len(rel.parts) > 1:
        candidate_parent = loras_root
        safe_parent = True
        for segment in rel.parts[:-1]:
            candidate_parent = candidate_parent / segment
            if candidate_parent.exists() or _is_link_or_junction(candidate_parent):
                if (
                    _is_link_or_junction(candidate_parent)
                    or not candidate_parent.is_dir()
                    or not candidate_parent.resolve().is_relative_to(resolved_root)
                ):
                    safe_parent = False
                    break
        if safe_parent:
            dest_parent = candidate_parent

    existing_names_cf: set[str] = set()
    if dest_parent.is_dir():
        try:
            existing_names_cf = {entry.name.casefold() for entry in dest_parent.iterdir()}
        except OSError:
            existing_names_cf = set()

    stem = Path(rel.name).stem
    suffix = Path(rel.name).suffix
    parent_rel = dest_parent.relative_to(loras_root).as_posix() if dest_parent != loras_root else ""

    def candidate_rel_posix(filename: str) -> str:
        return f"{parent_rel}/{filename}" if parent_rel else filename

    chosen_name = rel.name
    attempt = 0
    while (
        chosen_name.casefold() in existing_names_cf
        or candidate_rel_posix(chosen_name).casefold() in planned_paths_cf
    ):
        attempt += 1
        chosen_name = (
            f"{stem}_{target_bot_name}{suffix}"
            if attempt == 1
            else f"{stem}_{target_bot_name}_{attempt}{suffix}"
        )

    dest_file = dest_parent / chosen_name
    _ensure_inside(loras_root, dest_file)
    final_rel = candidate_rel_posix(chosen_name)
    planned_paths_cf.add(final_rel.casefold())
    return dest_file, final_rel


@dataclass
class PlannedCharacterFile:
    character_name: str
    relative_posix: str
    source_path: Path
    size: int
    is_image: bool

    @property
    def archive_path(self) -> str:
        return f"characters/{self.character_name}/{self.relative_posix}"


@dataclass
class PlannedLoraFile:
    lora_id: str
    original_lora_path: str
    filename: str
    source_path: Path
    size: int
    is_internal: bool
    preview_path: Path | None = None
    preview_filename: str = ""
    preview_size: int = 0
    checkpoint_json_path: Path | None = None
    checkpoint_json_filename: str = ""
    checkpoint_json_size: int = 0
    config_path: Path | None = None
    config_filename: str = ""
    config_size: int = 0
    metadata_path: Path | None = None
    metadata_filename: str = ""
    metadata_size: int = 0
    base: str = ""
    trigger: str = ""

    @property
    def archive_path(self) -> str:
        return f"loras/{self.lora_id}/{self.filename}"

    @property
    def preview_archive_path(self) -> str:
        return f"loras/{self.lora_id}/{self.preview_filename}" if self.preview_filename else ""

    @property
    def checkpoint_json_archive_path(self) -> str:
        return f"loras/{self.lora_id}/{self.checkpoint_json_filename}" if self.checkpoint_json_filename else ""

    @property
    def config_archive_path(self) -> str:
        return f"loras/{self.lora_id}/{self.config_filename}" if self.config_filename else ""

    @property
    def metadata_archive_path(self) -> str:
        return f"loras/{self.lora_id}/{self.metadata_filename}" if self.metadata_filename else ""

    @property
    def total_bytes(self) -> int:
        return (
            self.size
            + self.preview_size
            + self.checkpoint_json_size
            + self.config_size
            + self.metadata_size
        )


@dataclass
class BotExportPlan:
    bot_name: str
    include_loras: bool
    include_extras: bool
    include_all_images: bool
    bot_payload: dict
    system_prompt_preset: dict
    word_replacements: dict | None
    lb_extra: list[dict]
    character_lore: dict | None = None
    character_files: list[PlannedCharacterFile] = field(default_factory=list)
    lora_files: list[PlannedLoraFile] = field(default_factory=list)
    missing_loras: list[dict] = field(default_factory=list)
    main_character_count: int = 0
    extra_character_count: int = 0
    excluded_extra_count: int = 0
    image_count: int = 0
    image_bytes: int = 0
    character_file_bytes: int = 0
    lora_bytes: int = 0

    def public_summary(self) -> dict:
        return {
            "bot_name": self.bot_name,
            "options": {
                "include_loras": self.include_loras,
                "include_extras": self.include_extras,
                "include_all_images": self.include_all_images,
            },
            "character_count": self.main_character_count + self.extra_character_count,
            "main_character_count": self.main_character_count,
            "extra_character_count": self.extra_character_count,
            "excluded_extra_count": self.excluded_extra_count,
            "image_count": self.image_count,
            "image_bytes": self.image_bytes,
            "character_file_count": len(self.character_files),
            "character_file_bytes": self.character_file_bytes,
            "lora_count": len(self.lora_files),
            "lora_bytes": self.lora_bytes,
            "estimated_total_bytes": self.character_file_bytes + self.lora_bytes,
            "missing_lora_count": len(self.missing_loras),
            "missing_loras": self.missing_loras,
            "has_word_replacements": self.word_replacements is not None,
            "system_prompt_preset_name": self.system_prompt_preset.get("name", ""),
        }


def _resolve_system_prompt_preset(bot: dict, bot_data: dict) -> dict:
    builtin_presets = bot_mode_module._load_builtin_presets() or {}
    local_presets = bot_data.get("system_prompt_presets") or {}
    preset_name = str(bot.get("system_prompt_preset") or "").strip()
    scope = str(bot.get("preset_scope") or "").strip()
    if scope == "builtin" and preset_name in builtin_presets:
        content = str(builtin_presets[preset_name] or "")
    elif preset_name and preset_name in local_presets:
        content = str(local_presets[preset_name] or "")
        scope = "local"
    elif preset_name and preset_name in builtin_presets:
        content = str(builtin_presets[preset_name] or "")
        scope = "builtin"
    else:
        content = str(bot.get("system_prompt") or "")
        scope = "local"
    return {"name": preset_name, "scope": scope, "content": content}


def _load_lb_extra_list(bot_name: str) -> list[dict]:
    raw = bot_mode_module._load_lb_extra(bot_name)
    if isinstance(raw, dict) and "edited" in raw:
        raw = raw.get("edited")
    if not isinstance(raw, list):
        return []
    return [deepcopy(item) for item in raw if isinstance(item, dict)]


def _collect_character_files(
    char_dir: Path,
    char_name: str,
    cards: list[dict],
    *,
    include_all_images: bool,
) -> list[PlannedCharacterFile]:
    if not char_dir.is_dir() or _is_link_or_junction(char_dir):
        return []
    resolved_char_dir = char_dir.resolve()
    planned: dict[str, PlannedCharacterFile] = {}

    def add_file(path: Path) -> None:
        if not path.is_file() or _is_link_or_junction(path):
            return
        resolved = path.resolve()
        if not resolved.is_relative_to(resolved_char_dir):
            return
        rel = resolved.relative_to(resolved_char_dir).as_posix()
        try:
            rel_posix = _safe_relative_posix(rel).as_posix()
        except ValueError:
            return
        if rel_posix in planned:
            return
        size = resolved.stat().st_size
        is_image = resolved.suffix.lower() in bot_mode_module.IMAGE_EXTENSIONS
        planned[rel_posix] = PlannedCharacterFile(
            character_name=char_name,
            relative_posix=rel_posix,
            source_path=resolved,
            size=size,
            is_image=is_image,
        )

    # Always include representative images (plus prompt metadata) and face images.
    rep_names: set[str] = set()
    card_ids: set[str] = set()
    for card in cards:
        card_id = str(card.get("id") or "").strip()
        if card_id:
            card_ids.add(card_id)
        for filename in card.get("rep_images") or []:
            if not isinstance(filename, str):
                continue
            try:
                safe_name = _safe_relative_posix(filename, single_segment=True).as_posix()
            except ValueError:
                continue
            rep_names.add(safe_name)

    for filename in sorted(rep_names):
        rep_path = char_dir / filename
        if rep_path.is_file():
            add_file(rep_path)
            prompt_sidecar = char_dir / f"{Path(filename).stem}_prompt.json"
            if prompt_sidecar.is_file():
                add_file(prompt_sidecar)

    for special_name in (*FACE_FILENAMES, *CHARACTER_CONFIG_FILENAMES):
        add_file(char_dir / special_name)

    profiles_root = char_dir / PROFILE_ASSET_FOLDER
    if profiles_root.is_dir() and not _is_link_or_junction(profiles_root):
        for card_id in sorted(card_ids):
            try:
                safe_card_id = _safe_relative_posix(card_id, single_segment=True).as_posix()
            except ValueError:
                continue
            card_dir = profiles_root / safe_card_id
            if not card_dir.is_dir() or _is_link_or_junction(card_dir):
                continue
            for special_name in FACE_FILENAMES:
                add_file(card_dir / special_name)

    if include_all_images:
        image_exts = bot_mode_module.IMAGE_EXTENSIONS

        def walk_dir(directory: Path, rel_prefix: str) -> None:
            with os.scandir(directory) as entries:
                sorted_entries = sorted(entries, key=lambda item: item.name)
            for entry in sorted_entries:
                name = entry.name
                if name.startswith(".") or name == "__pycache__":
                    continue
                if not rel_prefix and name.casefold() == "lora":
                    continue
                if entry.is_symlink():
                    continue
                rel_posix = f"{rel_prefix}/{name}" if rel_prefix else name
                if entry.is_dir(follow_symlinks=False):
                    entry_path = Path(entry.path)
                    if hasattr(entry_path, "is_junction") and entry_path.is_junction():
                        continue
                    walk_dir(entry_path, rel_posix)
                elif entry.is_file(follow_symlinks=False):
                    if rel_posix in planned:
                        continue
                    try:
                        safe_rel = _safe_relative_posix(rel_posix).as_posix()
                    except ValueError:
                        continue
                    size = entry.stat(follow_symlinks=False).st_size
                    ext = os.path.splitext(name)[1].lower()
                    planned[safe_rel] = PlannedCharacterFile(
                        character_name=char_name,
                        relative_posix=safe_rel,
                        source_path=Path(entry.path),
                        size=size,
                        is_image=ext in image_exts,
                    )

        walk_dir(resolved_char_dir, "")

    return sorted(planned.values(), key=lambda item: item.relative_posix)


def build_bot_export_plan(
    bot_name: str,
    *,
    include_loras: bool = False,
    include_extras: bool = False,
    include_all_images: bool = False,
    project_root: Path = SOURCE_DIR,
) -> BotExportPlan:
    """Build a single canonical export plan reused for preview and ZIP writing."""
    error = bot_mode_module.validate_bot_storage_name(bot_name, "봇 이름")
    if error:
        raise ValueError(error)

    token = bot_mode_module.set_bot_scope("illust")
    try:
        bot_distribution.sync()
        bot_data = bot_mode_module._load_bot_data_readonly()
        source_bot = next(
            (item for item in bot_data.get("bots", []) if item.get("name") == bot_name),
            None,
        )
        if source_bot is None:
            raise ValueError(f"봇을 찾을 수 없습니다: {bot_name}")

        bot_root = Path(bot_mode_module.BOT_DIR)
        bot_dir = _ensure_inside(bot_root, bot_root / bot_name)
        loras_root = _loras_root(project_root)
        resource_library = ResourceLibrary(project_root)
        resource_links = resource_library.links.read()

        extras_list = _load_lb_extra_list(bot_name)
        extras_by_name = {
            str(entry.get("name") or "").casefold(): entry
            for entry in extras_list
            if entry.get("name")
        }
        lore_store = load_bot_character_lore_readonly(bot_name)
        exported_lore_by_character: dict[str, list[dict]] = {}

        system_prompt_preset = _resolve_system_prompt_preset(source_bot, bot_data)
        exported_bot = {
            key: deepcopy(value)
            for key, value in source_bot.items()
            if key not in EXCLUDED_BOT_FIELDS and key != "characters"
        }
        exported_bot["system_prompt"] = system_prompt_preset["content"]
        exported_bot["system_prompt_preset"] = system_prompt_preset["name"]
        exported_bot["preset_scope"] = system_prompt_preset["scope"]
        exported_bot["characters"] = []

        planned_loras_by_key: dict[str, PlannedLoraFile] = {}
        missing_loras_by_key: dict[str, dict] = {}
        all_character_files: list[PlannedCharacterFile] = []
        included_names_cf: set[str] = set()
        main_count = 0
        extra_count = 0
        excluded_extra_count = 0

        def register_lora(entry: dict, char_name: str, card_label: str) -> dict | None:
            if not isinstance(entry, dict):
                return None
            try:
                canonical_path = _normalize_lora_relative_path(entry)
            except ValueError:
                canonical_path = ""
            if not canonical_path:
                return None

            key = canonical_path.casefold()
            if key not in planned_loras_by_key:
                candidate = loras_root / PurePosixPath(canonical_path)
                read_root = resource_library._read_root(candidate, resource_links) if candidate.is_file() else None
                if read_root is None or not candidate.is_file():
                    missing_loras_by_key.setdefault(
                        key,
                        {
                            "lora_path": canonical_path,
                            "name": str(entry.get("name") or Path(canonical_path).stem),
                            "character": char_name,
                            "card": card_label,
                        },
                    )
                    return None
                filename = _safe_relative_posix(candidate.name, single_segment=True).as_posix()
                if Path(filename).suffix.lower() not in LORA_FILE_EXTENSIONS:
                    missing_loras_by_key.setdefault(
                        key,
                        {
                            "lora_path": canonical_path,
                            "name": str(entry.get("name") or Path(canonical_path).stem),
                            "character": char_name,
                            "card": card_label,
                        },
                    )
                    return None
                lora_index = len(planned_loras_by_key) + 1
                lora_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
                lora_id = f"lora_{lora_index:03d}_{lora_hash}"
                preview = _find_lora_preview(candidate, entry, read_root)
                preview_name = ""
                preview_size = 0
                if preview is not None:
                    try:
                        preview_name = _safe_relative_posix(preview.name, single_segment=True).as_posix()
                        preview_size = preview.stat().st_size
                    except (ValueError, OSError):
                        preview = None
                        preview_name = ""
                        preview_size = 0
                is_internal = canonical_path.lower().startswith(f"{MANAGED_LORA_ROOT.lower()}/")
                ckpt_json_path = None
                ckpt_json_name = ""
                ckpt_json_size = 0
                cfg_path = None
                cfg_name = ""
                cfg_size = 0
                meta_path = None
                meta_name = ""
                meta_size = 0
                if is_internal:
                    ckpt_json_path, ckpt_json_name, ckpt_json_size = _find_lora_sidecar(
                        candidate, ".json", read_root
                    )
                    cfg_path, cfg_name, cfg_size = _find_lora_sidecar(
                        candidate, ".toml", read_root
                    )
                else:
                    meta_path, meta_name, meta_size = _find_lora_sidecar(
                        candidate, ".metadata.json", read_root
                    )
                planned_loras_by_key[key] = PlannedLoraFile(
                    lora_id=lora_id,
                    original_lora_path=canonical_path,
                    filename=filename,
                    source_path=candidate.resolve(),
                    size=candidate.stat().st_size,
                    is_internal=is_internal,
                    preview_path=preview.resolve() if preview is not None else None,
                    preview_filename=preview_name,
                    preview_size=preview_size,
                    checkpoint_json_path=ckpt_json_path,
                    checkpoint_json_filename=ckpt_json_name,
                    checkpoint_json_size=ckpt_json_size,
                    config_path=cfg_path,
                    config_filename=cfg_name,
                    config_size=cfg_size,
                    metadata_path=meta_path,
                    metadata_filename=meta_name,
                    metadata_size=meta_size,
                    base=str(entry.get("BASE") or "").strip().lower(),
                    trigger=str(entry.get("trigger") or "").strip(),
                )

            normalized_entry = deepcopy(entry)
            normalized_entry["source"] = "library"
            normalized_entry["lora_path"] = canonical_path
            normalized_entry.pop("preview_url", None)
            return normalized_entry

        for raw_char in source_bot.get("characters", []):
            if not isinstance(raw_char, dict):
                continue
            is_extra = raw_char.get("npc_generated") is True
            if is_extra and not include_extras:
                excluded_extra_count += 1
                continue
            char_name = str(raw_char.get("name") or "")
            char_error = bot_mode_module.validate_bot_storage_name(char_name, "캐릭터 이름")
            if char_error:
                raise ValueError(f"캐릭터 '{char_name}'을(를) 내보낼 수 없습니다: {char_error}")

            exported_char = {
                key: deepcopy(value)
                for key, value in raw_char.items()
                if key not in EXCLUDED_CHARACTER_FIELDS and key != "imported_lore"
            }
            resolved_lore = get_character_lore(bot_name, raw_char, store=lore_store)
            if resolved_lore:
                exported_lore_by_character[char_name] = resolved_lore
                exported_char["imported_lore_count"] = len(resolved_lore)
            else:
                exported_char.pop("imported_lore_count", None)
            cards, _ = effective_character_cards(
                exported_char,
                extras_by_name.get(char_name.casefold()),
            )
            for card in cards:
                card["gender_tag"] = card.get("gender_tag") or exported_char.get("gender_tag") or "1girl"
                if not include_loras:
                    for key in CARD_LORA_KEYS:
                        card.pop(key, None)
                else:
                    card.pop("style_loras", None)
                    for key in ACTIVE_CARD_LORA_KEYS:
                        if key not in card:
                            continue
                        raw_list = card.get(key)
                        if not isinstance(raw_list, list):
                            card.pop(key, None)
                            continue
                        resolved_list = []
                        for item in raw_list:
                            normalized_item = register_lora(item, char_name, str(card.get("label") or card.get("id") or ""))
                            if normalized_item is not None:
                                resolved_list.append(normalized_item)
                        if resolved_list:
                            card[key] = resolved_list
                        else:
                            card.pop(key, None)

            store_visual_cards(exported_char, cards)
            if not include_loras:
                for key in CARD_LORA_KEYS:
                    exported_char.pop(key, None)

            char_dir = bot_dir / char_name
            char_files = _collect_character_files(
                char_dir,
                char_name,
                exported_char["visual_cards"],
                include_all_images=include_all_images,
            )
            all_character_files.extend(char_files)
            exported_bot["characters"].append(exported_char)
            included_names_cf.add(char_name.casefold())
            if is_extra:
                extra_count += 1
            else:
                main_count += 1

        persona_name = str(exported_bot.get("persona_character_name") or "").strip()
        if persona_name and persona_name.casefold() not in included_names_cf:
            exported_bot["persona_character_name"] = ""

        filtered_extra = [
            entry for entry in extras_list
            if str(entry.get("name") or "").casefold() in included_names_cf
        ]
        synchronized_extra, _ = sync_primary_cards_to_portable_data(exported_bot, filtered_extra)

        word_replacements_path = bot_dir / bot_mode_module.WORD_REPLACEMENTS_FILE
        word_replacements = (
            bot_mode_module._load_word_replacements(bot_name)
            if word_replacements_path.is_file()
            else None
        )

        lora_files = list(planned_loras_by_key.values())
        image_count = sum(1 for item in all_character_files if item.is_image)
        image_bytes = sum(item.size for item in all_character_files if item.is_image)
        char_file_bytes = sum(item.size for item in all_character_files)
        lora_bytes = sum(item.total_bytes for item in lora_files)

        character_lore_payload = (
            build_character_lore_store_payload(exported_lore_by_character)
            if exported_lore_by_character
            else None
        )

        return BotExportPlan(
            bot_name=bot_name,
            include_loras=include_loras,
            include_extras=include_extras,
            include_all_images=include_all_images,
            bot_payload=exported_bot,
            system_prompt_preset=system_prompt_preset,
            word_replacements=word_replacements,
            lb_extra=synchronized_extra,
            character_lore=character_lore_payload,
            character_files=all_character_files,
            lora_files=lora_files,
            missing_loras=list(missing_loras_by_key.values()),
            main_character_count=main_count,
            extra_character_count=extra_count,
            excluded_extra_count=excluded_extra_count,
            image_count=image_count,
            image_bytes=image_bytes,
            character_file_bytes=char_file_bytes,
            lora_bytes=lora_bytes,
        )
    finally:
        bot_mode_module.reset_bot_scope(token)


def write_bot_export_zip(plan: BotExportPlan, destination: Path) -> dict:
    """Write the export ZIP to disk using streaming I/O and return the manifest."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".zip.part")
    lora_manifest_entries: list[dict] = []

    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            def write_json(name: str, payload) -> None:
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_DEFLATED
                encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
                archive.writestr(info, encoded)

            def write_file(archive_name: str, source: Path, *, compute_sha256: bool = False) -> tuple[int, str]:
                compress_type = (
                    zipfile.ZIP_STORED
                    if source.suffix.lower() in UNCOMPRESSED_EXTENSIONS
                    else zipfile.ZIP_DEFLATED
                )
                info = zipfile.ZipInfo.from_file(source, arcname=archive_name)
                info.compress_type = compress_type
                with archive.open(info, "w", force_zip64=True) as writer:
                    if compute_sha256:
                        return _copy_stream_with_sha256(source, writer)
                    total = 0
                    with source.open("rb") as reader:
                        while chunk := reader.read(STREAM_CHUNK_SIZE):
                            writer.write(chunk)
                            total += len(chunk)
                    return total, ""

            for char_file in plan.character_files:
                write_file(char_file.archive_path, char_file.source_path)

            for lora in plan.lora_files:
                written_size, sha256 = write_file(
                    lora.archive_path,
                    lora.source_path,
                    compute_sha256=True,
                )
                preview_archive = ""
                if lora.preview_path is not None and lora.preview_filename:
                    write_file(lora.preview_archive_path, lora.preview_path)
                    preview_archive = lora.preview_archive_path
                checkpoint_json_archive = ""
                if lora.checkpoint_json_path is not None and lora.checkpoint_json_filename:
                    write_file(lora.checkpoint_json_archive_path, lora.checkpoint_json_path)
                    checkpoint_json_archive = lora.checkpoint_json_archive_path
                config_archive = ""
                if lora.config_path is not None and lora.config_filename:
                    write_file(lora.config_archive_path, lora.config_path)
                    config_archive = lora.config_archive_path
                metadata_archive = ""
                if lora.metadata_path is not None and lora.metadata_filename:
                    write_file(lora.metadata_archive_path, lora.metadata_path)
                    metadata_archive = lora.metadata_archive_path
                manifest_entry = {
                    "id": lora.lora_id,
                    "original_lora_path": lora.original_lora_path,
                    "filename": lora.filename,
                    "archive_path": lora.archive_path,
                    "preview_filename": lora.preview_filename,
                    "preview_archive_path": preview_archive,
                    "size": written_size,
                    "sha256": sha256,
                    "is_internal": lora.is_internal,
                }
                if checkpoint_json_archive:
                    manifest_entry["checkpoint_json_filename"] = lora.checkpoint_json_filename
                    manifest_entry["checkpoint_json_archive_path"] = checkpoint_json_archive
                if config_archive:
                    manifest_entry["config_filename"] = lora.config_filename
                    manifest_entry["config_archive_path"] = config_archive
                if metadata_archive:
                    manifest_entry["metadata_filename"] = lora.metadata_filename
                    manifest_entry["metadata_archive_path"] = metadata_archive
                if lora.base:
                    manifest_entry["base"] = lora.base
                if lora.trigger:
                    manifest_entry["trigger"] = lora.trigger
                lora_manifest_entries.append(manifest_entry)

            write_json("bot.json", plan.bot_payload)
            write_json("lb_extra.json", plan.lb_extra)
            if plan.character_lore is not None:
                write_json("character_lore.json", plan.character_lore)
            if plan.word_replacements is not None:
                write_json("word_replacements.json", plan.word_replacements)

            manifest = {
                "format": BOT_EXPORT_FORMAT,
                "version": BOT_EXPORT_VERSION,
                "exported_at": datetime.now(timezone.utc).isoformat(),
                "source_bot_name": plan.bot_name,
                "options": {
                    "include_loras": plan.include_loras,
                    "include_extras": plan.include_extras,
                    "include_all_images": plan.include_all_images,
                },
                "summary": plan.public_summary(),
                "system_prompt_preset": plan.system_prompt_preset,
                "loras": lora_manifest_entries,
                "has_word_replacements": plan.word_replacements is not None,
                "has_lb_extra": True,
                "has_character_lore": plan.character_lore is not None,
            }
            write_json("manifest.json", manifest)

        os.replace(temporary, destination)
        return manifest
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _rmdir_if_empty(folder: Path) -> None:
    try:
        folder.rmdir()
    except OSError:
        pass


def _occupied_bot_names(project_root: Path = SOURCE_DIR) -> set[str]:
    bot_distribution.sync()
    data = bot_mode_module._load_bot_data()
    occupied = {
        str(bot.get("name") or "").casefold()
        for bot in data.get("bots", [])
        if isinstance(bot, dict) and bot.get("name")
    }
    if bot_distribution.path.exists():
        try:
            doc = bot_distribution.read()
            occupied.update(
                str(bot.get("name") or "").casefold()
                for bot in doc.get("bots", [])
                if isinstance(bot, dict) and bot.get("name")
            )
        except (ValueError, OSError):
            pass
    bot_dir = Path(bot_mode_module.BOT_DIR)
    if bot_dir.is_dir():
        for entry in bot_dir.iterdir():
            if not entry.name.startswith("."):
                occupied.add(entry.name.casefold())
    try:
        manage_data = bot_lora_mode_module._load_bot_lora_manage()
        occupied.update(
            str(name).casefold()
            for name in (manage_data.get("bot_loras") or {}).keys()
            if name
        )
    except Exception:
        pass
    try:
        bot_lora_root = _bot_lora_root(project_root)
        if bot_lora_root.is_dir():
            for entry in bot_lora_root.iterdir():
                if not entry.name.startswith("."):
                    occupied.add(entry.name.casefold())
    except OSError:
        pass
    return occupied


def _sanitize_suggested_bot_name(raw_name: str) -> str:
    candidate = str(raw_name or "").strip()
    if not bot_mode_module.validate_bot_storage_name(candidate, "봇 이름"):
        return candidate
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", candidate).strip("._-")
    if not cleaned or bot_mode_module.validate_bot_storage_name(cleaned, "봇 이름"):
        return "imported_bot"
    return cleaned


def _suggest_bot_name(source_name: str, occupied: set[str]) -> tuple[str, bool]:
    base = _sanitize_suggested_bot_name(source_name)
    if base.casefold() not in occupied:
        return base, True
    candidate = f"{base}_import"
    suffix = 2
    while candidate.casefold() in occupied:
        candidate = f"{base}_import_{suffix}"
        suffix += 1
    return candidate, False


def _read_zip_json(archive: zipfile.ZipFile, name: str):
    try:
        info = archive.getinfo(name)
    except KeyError as exc:
        raise ValueError(f"봇 익스포트 파일에 '{name}'이 없습니다.") from exc
    if _is_zip_symlink(info):
        raise ValueError(f"안전하지 않은 링크 항목이 포함되어 있습니다: {name}")
    if info.file_size > MAX_MANIFEST_JSON_BYTES:
        raise ValueError(f"메타데이터 파일 크기가 너무 큽니다: {name}")
    try:
        raw = archive.read(info)
    except RuntimeError as exc:
        detail = str(exc).lower()
        if "encrypted" in detail or "password" in detail:
            raise ValueError("암호가 설정된 ZIP 파일은 가져올 수 없습니다.") from None
        raise ValueError(f"ZIP 파일 내부 '{name}'을(를) 읽지 못했습니다. 파일이 손상되었는지 확인하세요.") from None
    except NotImplementedError:
        raise ValueError("지원하지 않는 압축 방식의 ZIP 파일입니다.") from None
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, EOFError):
        raise ValueError(
            f"ZIP 파일이 손상되어 '{name}'을(를) 읽을 수 없습니다. 파일을 다시 익스포트하거나 다운로드한 뒤 시도하세요."
        ) from None
    try:
        return json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"'{name}' JSON 형식을 읽을 수 없습니다.") from exc


def _validate_archive_entries(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    entries: dict[str, zipfile.ZipInfo] = {}
    for info in archive.infolist():
        if info.is_dir():
            continue
        if _is_zip_symlink(info):
            raise ValueError(f"심볼릭 링크가 포함된 ZIP 파일은 가져올 수 없습니다: {info.filename}")
        normalized = _safe_relative_posix(info.filename).as_posix()
        if normalized in entries:
            raise ValueError(f"중복된 파일 경로가 포함되어 있습니다: {normalized}")
        entries[normalized] = info
    return entries


def inspect_bot_import_zip(zip_path: Path, *, project_root: Path = SOURCE_DIR) -> dict:
    """Validate an uploaded bot export ZIP and summarize its contents."""
    token = bot_mode_module.set_bot_scope("illust")
    try:
        if not zip_path.is_file():
            raise ValueError("업로드된 ZIP 파일을 찾을 수 없습니다.")
        try:
            archive = zipfile.ZipFile(zip_path, "r")
        except zipfile.BadZipFile as exc:
            raise ValueError("올바른 ZIP 파일이 아닙니다.") from exc

        with archive:
            entries = _validate_archive_entries(archive)
            manifest = _read_zip_json(archive, "manifest.json")
            if not isinstance(manifest, dict):
                raise ValueError("봇 익스포트 메타데이터 형식을 확인하세요.")
            if manifest.get("format") != BOT_EXPORT_FORMAT:
                raise ValueError("삽화용 봇 익스포트 파일이 아닙니다.")
            version = manifest.get("version")
            if version != BOT_EXPORT_VERSION:
                raise ValueError(f"지원하지 않는 익스포트 파일 버전입니다: {version}")

            bot_doc = _read_zip_json(archive, "bot.json")
            if not isinstance(bot_doc, dict) or not isinstance(bot_doc.get("characters"), list):
                raise ValueError("봇 설정 파일(bot.json) 형식을 확인하세요.")

            source_bot_name = str(manifest.get("source_bot_name") or bot_doc.get("name") or "").strip()
            characters = bot_doc["characters"]
            char_names: set[str] = set()
            main_count = 0
            extra_count = 0
            for character in characters:
                if not isinstance(character, dict):
                    raise ValueError("캐릭터 데이터 형식을 확인하세요.")
                cname = str(character.get("name") or "")
                cname_err = bot_mode_module.validate_bot_storage_name(cname, "캐릭터 이름")
                if cname_err:
                    raise ValueError(f"가져올 수 없는 캐릭터 이름입니다 ({cname!r}): {cname_err}")
                cf = cname.casefold()
                if cf in char_names:
                    raise ValueError(f"중복된 캐릭터 이름이 포함되어 있습니다: {cname}")
                char_names.add(cf)
                if character.get("npc_generated") is True:
                    extra_count += 1
                else:
                    main_count += 1

            warnings: list[str] = []
            lora_entries = manifest.get("loras") or []
            if not isinstance(lora_entries, list):
                raise ValueError("LoRA 목록 형식을 확인하세요.")
            lora_count = 0
            lora_bytes = 0
            for entry in lora_entries:
                if not isinstance(entry, dict):
                    raise ValueError("LoRA 항목 형식을 확인하세요.")
                arc_path = _safe_relative_posix(str(entry.get("archive_path") or "")).as_posix()
                filename = _safe_relative_posix(str(entry.get("filename") or ""), single_segment=True).as_posix()
                if Path(filename).suffix.lower() not in LORA_FILE_EXTENSIONS:
                    raise ValueError(f"지원하지 않는 LoRA 파일 형식입니다: {filename}")
                if arc_path not in entries:
                    warnings.append(f"ZIP 안에 LoRA 파일이 누락되었습니다: {filename}")
                    continue
                lora_count += 1
                lora_bytes += entries[arc_path].file_size
                for sidecar_key in (
                    "preview_archive_path",
                    "checkpoint_json_archive_path",
                    "config_archive_path",
                    "metadata_archive_path",
                ):
                    sidecar_arc = str(entry.get(sidecar_key) or "").strip()
                    if sidecar_arc:
                        safe_sidecar = _safe_relative_posix(sidecar_arc).as_posix()
                        if safe_sidecar in entries:
                            lora_bytes += entries[safe_sidecar].file_size

            image_count = 0
            image_bytes = 0
            character_file_count = 0
            character_file_bytes = 0
            for arc_name, info in entries.items():
                if not arc_name.startswith("characters/"):
                    continue
                parts = PurePosixPath(arc_name).parts
                if len(parts) < 3 or parts[1].casefold() not in char_names:
                    continue
                character_file_count += 1
                character_file_bytes += info.file_size
                if Path(parts[-1]).suffix.lower() in bot_mode_module.IMAGE_EXTENSIONS:
                    image_count += 1
                    image_bytes += info.file_size

            occupied = _occupied_bot_names(project_root)
            suggested_name, source_available = _suggest_bot_name(source_bot_name, occupied)
            options = manifest.get("options") if isinstance(manifest.get("options"), dict) else {}
            prompt_preset = (
                manifest.get("system_prompt_preset")
                if isinstance(manifest.get("system_prompt_preset"), dict)
                else {}
            )

            return {
                "source_bot_name": source_bot_name,
                "suggested_name": suggested_name,
                "source_name_available": source_available,
                "exported_at": str(manifest.get("exported_at") or ""),
                "archive_size": zip_path.stat().st_size,
                "options": {
                    "include_loras": bool(options.get("include_loras", False)),
                    "include_extras": bool(options.get("include_extras", False)),
                    "include_all_images": bool(options.get("include_all_images", False)),
                },
                "summary": {
                    "character_count": main_count + extra_count,
                    "main_character_count": main_count,
                    "extra_character_count": extra_count,
                    "image_count": image_count,
                    "image_bytes": image_bytes,
                    "character_file_count": character_file_count,
                    "character_file_bytes": character_file_bytes,
                    "lora_count": lora_count,
                    "lora_bytes": lora_bytes,
                    "has_word_replacements": "word_replacements.json" in entries,
                    "system_prompt_preset_name": str(prompt_preset.get("name") or ""),
                },
                "warnings": warnings,
            }
    finally:
        bot_mode_module.reset_bot_scope(token)


def _apply_imported_system_prompt(bot: dict, preset_info: dict, bot_data: dict, target_name: str) -> None:
    builtin_presets = bot_mode_module._load_builtin_presets() or {}
    local_presets = bot_data.setdefault("system_prompt_presets", {})
    if not isinstance(local_presets, dict):
        local_presets = {}
        bot_data["system_prompt_presets"] = local_presets

    preset_name = str(preset_info.get("name") or bot.get("system_prompt_preset") or "").strip()
    scope = str(preset_info.get("scope") or bot.get("preset_scope") or "local").strip()
    content = str(preset_info.get("content") if "content" in preset_info else (bot.get("system_prompt") or ""))

    if scope == "builtin" and preset_name in builtin_presets and str(builtin_presets[preset_name] or "") == content:
        bot["preset_scope"] = "builtin"
        bot["system_prompt_preset"] = preset_name
        bot["system_prompt"] = content
        return

    if preset_name and preset_name in local_presets and str(local_presets[preset_name] or "") == content:
        chosen = preset_name
    else:
        same = next((name for name, value in local_presets.items() if str(value or "") == content), None)
        if same is not None:
            chosen = same
        else:
            base = preset_name or f"{target_name} 기본"
            chosen = base
            suffix = 2
            while chosen in local_presets:
                chosen = f"{base} ({suffix})"
                suffix += 1
            local_presets[chosen] = content

    bot["preset_scope"] = "local"
    bot["system_prompt_preset"] = chosen
    bot["system_prompt"] = content


def _extract_zip_entry(archive: zipfile.ZipFile, info: zipfile.ZipInfo, destination: Path) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with archive.open(info, "r") as reader, destination.open("wb") as writer:
            while chunk := reader.read(STREAM_CHUNK_SIZE):
                writer.write(chunk)
                written += len(chunk)
    except RuntimeError as exc:
        detail = str(exc).lower()
        if "encrypted" in detail or "password" in detail:
            raise ValueError("암호가 설정된 ZIP 파일은 가져올 수 없습니다.") from None
        raise ValueError(f"ZIP 파일 내부 '{Path(info.filename).name}'을(를) 추출하지 못했습니다. 파일이 손상되었는지 확인하세요.") from None
    except NotImplementedError:
        raise ValueError("지원하지 않는 압축 방식의 ZIP 파일입니다.") from None
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, EOFError):
        raise ValueError(
            f"ZIP 파일이 손상되어 '{Path(info.filename).name}'을(를) 추출할 수 없습니다. "
            "파일을 다시 익스포트하거나 다운로드한 뒤 시도하세요."
        ) from None
    return written


def commit_bot_import(
    zip_path: Path,
    target_bot_name: str,
    *,
    project_root: Path = SOURCE_DIR,
) -> dict:
    """Import a validated bot ZIP as a brand-new local user bot (never overwrites)."""
    target_name = str(target_bot_name or "").strip()
    validation_error = bot_mode_module.validate_bot_storage_name(target_name, "봇 이름")
    if validation_error:
        raise ValueError(validation_error)

    token = bot_mode_module.set_bot_scope("illust")
    try:
        occupied = _occupied_bot_names(project_root)
        if target_name.casefold() in occupied:
            raise ValueError(f"이미 존재하는 봇 이름입니다: {target_name}")

        bot_root = Path(bot_mode_module.BOT_DIR)
        bot_root.mkdir(parents=True, exist_ok=True)
        final_bot_dir = _ensure_inside(bot_root, bot_root / target_name)
        if final_bot_dir.exists():
            raise ValueError(f"이미 존재하는 봇 폴더입니다: {target_name}")

        loras_root = _loras_root(project_root)
        bot_lora_root = _bot_lora_root(project_root)
        final_bot_lora_dir = _ensure_inside(bot_lora_root, bot_lora_root / target_name)
        if final_bot_lora_dir.exists():
            raise ValueError(f"이미 존재하는 봇 LoRA 폴더입니다: {target_name}")

        if not zip_path.is_file():
            raise ValueError("업로드된 ZIP 파일을 찾을 수 없습니다.")
        try:
            archive = zipfile.ZipFile(zip_path, "r")
        except zipfile.BadZipFile as exc:
            raise ValueError("올바른 ZIP 파일이 아닙니다.") from exc

        warnings: list[str] = []
        with archive, ExitStack() as cleanup_stack:
            entries = _validate_archive_entries(archive)
            manifest = _read_zip_json(archive, "manifest.json")
            if not isinstance(manifest, dict) or manifest.get("format") != BOT_EXPORT_FORMAT or manifest.get("version") != BOT_EXPORT_VERSION:
                raise ValueError("지원하지 않는 봇 익스포트 파일입니다.")

            bot_doc = _read_zip_json(archive, "bot.json")
            if not isinstance(bot_doc, dict) or not isinstance(bot_doc.get("characters"), list):
                raise ValueError("봇 설정 파일(bot.json) 형식을 확인하세요.")

            staged_bot_dir = bot_root / f".bot-import-{uuid.uuid4().hex}"
            staged_bot_dir.mkdir(parents=True, exist_ok=False)
            cleanup_stack.callback(shutil.rmtree, staged_bot_dir, True)

            # Build allowed character map first.
            characters_by_cf: dict[str, str] = {}
            for raw_char in bot_doc["characters"]:
                if not isinstance(raw_char, dict):
                    raise ValueError("캐릭터 데이터 형식을 확인하세요.")
                cname = str(raw_char.get("name") or "")
                cname_err = bot_mode_module.validate_bot_storage_name(cname, "캐릭터 이름")
                if cname_err:
                    raise ValueError(f"가져올 수 없는 캐릭터 이름입니다 ({cname!r}): {cname_err}")
                cf = cname.casefold()
                if cf in characters_by_cf:
                    raise ValueError(f"중복된 캐릭터 이름이 포함되어 있습니다: {cname}")
                characters_by_cf[cf] = cname
                (staged_bot_dir / cname).mkdir(parents=True, exist_ok=True)

            # Extract character files strictly inside their staged character directories.
            extracted_image_count = 0
            for arc_name, info in entries.items():
                if not arc_name.startswith("characters/"):
                    continue
                parts = PurePosixPath(arc_name).parts
                if len(parts) < 3:
                    continue
                canonical_char = characters_by_cf.get(parts[1].casefold())
                if canonical_char is None:
                    continue
                rel_inside_char = PurePosixPath(*parts[2:])
                char_stage_root = staged_bot_dir / canonical_char
                destination = _ensure_inside(char_stage_root, char_stage_root.joinpath(*rel_inside_char.parts))
                _extract_zip_entry(archive, info, destination)
                if destination.suffix.lower() in bot_mode_module.IMAGE_EXTENSIONS:
                    extracted_image_count += 1

            # Optional word replacements & portable lb_extra (read before LoRA mapping so card IDs match).
            if "word_replacements.json" in entries:
                raw_word_rules = _read_zip_json(archive, "word_replacements.json")
                if isinstance(raw_word_rules, dict):
                    normalized_rules = {
                        "rules": normalize_word_rules(raw_word_rules.get("rules", []))
                    }
                    (staged_bot_dir / bot_mode_module.WORD_REPLACEMENTS_FILE).write_text(
                        json.dumps(normalized_rules, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

            imported_lb_extra: list[dict] = []
            if "lb_extra.json" in entries:
                raw_extra = _read_zip_json(archive, "lb_extra.json")
                if isinstance(raw_extra, list):
                    imported_lb_extra = [item for item in raw_extra if isinstance(item, dict)]
            extra_by_name = {
                str(item.get("name") or "").casefold(): item
                for item in imported_lb_extra
                if item.get("name")
            }

            # Index normalized character cards and which cards reference each bundled LoRA.
            bot_cards_by_char: dict[str, list[dict]] = {}
            char_card_lookup: dict[tuple[str, str], dict] = {}
            lora_usages: dict[str, list[dict]] = {}
            for raw_char in bot_doc["characters"]:
                cname = str(raw_char.get("name") or "")
                cards, _ = effective_character_cards(deepcopy(raw_char), extra_by_name.get(cname.casefold()))
                indexed_cards: list[dict] = []
                for card_index, card in enumerate(cards, start=1):
                    raw_card_id = str(card.get("id") or "").strip()
                    card_id = "" if (raw_card_id and validate_lora_storage_name(raw_card_id, "카드 ID")) else raw_card_id
                    card_info = {
                        "char_name": cname,
                        "card_id": card_id,
                        "label": str(card.get("label") or f"카드 {card_index}"),
                        "visual_card_index": card_index,
                    }
                    indexed_cards.append(card_info)
                    if card_id:
                        char_card_lookup[(cname.casefold(), card_id.casefold())] = card_info
                    for lora_key in ACTIVE_CARD_LORA_KEYS:
                        raw_list = card.get(lora_key)
                        if not isinstance(raw_list, list):
                            continue
                        for item in raw_list:
                            if not isinstance(item, dict):
                                continue
                            try:
                                canonical = _normalize_lora_relative_path(item)
                            except ValueError:
                                continue
                            if not canonical:
                                continue
                            lora_usages.setdefault(canonical.casefold(), []).append({
                                **card_info,
                                "base": str(item.get("BASE") or "").strip().lower(),
                                "trigger": str(item.get("trigger") or "").strip(),
                                "name": str(item.get("name") or "").strip(),
                            })
                bot_cards_by_char[cname] = indexed_cards

            # Restore bundled LoRA files:
            # - External LoRAs reuse identical local files or restore into loras_root.
            # - Internal LoRAs restore as regular bot LoRA projects under target_name.
            restored_lora_map: dict[str, tuple[str, str]] = {}
            staged_lora_dir: Path | None = None
            staged_ext_dir: Path | None = None
            planned_external_writes: list[tuple[Path, Path, bool]] = []
            planned_external_paths_cf: set[str] = set()
            imported_manage_projects: dict[str, dict] = {}
            project_profiles: dict[str, str] = {}
            occupied_slots: set[tuple[str, str, str]] = set()
            restored_lora_count = 0
            reused_lora_count = 0
            manifest_loras = manifest.get("loras") or []
            if not isinstance(manifest_loras, list):
                raise ValueError("LoRA 목록 형식을 확인하세요.")

            for index, lora_meta in enumerate(manifest_loras, start=1):
                if not isinstance(lora_meta, dict):
                    continue
                original_path_raw = str(lora_meta.get("original_lora_path") or "").strip()
                if not original_path_raw:
                    continue
                original_path = _safe_relative_posix(original_path_raw).as_posix()
                key = original_path.casefold()
                if key in restored_lora_map:
                    continue
                arc_path = _safe_relative_posix(str(lora_meta.get("archive_path") or "")).as_posix()
                filename = _safe_relative_posix(str(lora_meta.get("filename") or ""), single_segment=True).as_posix()
                if Path(filename).suffix.lower() not in LORA_FILE_EXTENSIONS:
                    raise ValueError(f"지원하지 않는 LoRA 파일 형식입니다: {filename}")
                if arc_path not in entries:
                    warnings.append(f"누락된 LoRA 파일을 건너뛰었습니다: {filename}")
                    continue

                expected_sha = str(lora_meta.get("sha256") or "").strip().lower()
                is_internal = (
                    original_path.lower().startswith(f"{MANAGED_LORA_ROOT.lower()}/")
                    or bool(lora_meta.get("is_internal", False))
                )
                usages = lora_usages.get(key) or []
                lora_base = (
                    str(lora_meta.get("base") or "").strip().lower()
                    or next((item["base"] for item in usages if item["base"]), "")
                )
                lora_trigger = (
                    str(lora_meta.get("trigger") or "").strip()
                    or next((item["trigger"] for item in usages if item["trigger"]), "")
                )

                if not is_internal:
                    # Reuse an already-installed external library LoRA when content matches exactly.
                    reused = False
                    if expected_sha:
                        existing_file = loras_root / PurePosixPath(original_path)
                        try:
                            if (
                                existing_file.is_file()
                                and not _is_link_or_junction(existing_file)
                                and existing_file.resolve().is_relative_to(loras_root.resolve())
                                and _sha256_file(existing_file) == expected_sha
                            ):
                                restored_lora_map[key] = (original_path, "")
                                reused_lora_count += 1
                                reused = True
                        except OSError:
                            reused = False
                    if reused:
                        continue

                    loras_root.mkdir(parents=True, exist_ok=True)
                    ext_dest, ext_rel_posix = _resolve_external_lora_dest(
                        loras_root, original_path, target_name, planned_external_paths_cf
                    )
                    if staged_ext_dir is None:
                        staged_ext_dir = loras_root / f".bot-import-ext-{uuid.uuid4().hex}"
                        staged_ext_dir.mkdir(parents=True, exist_ok=False)
                        cleanup_stack.callback(shutil.rmtree, staged_ext_dir, True)

                    staged_ext_lora = staged_ext_dir / f"{index:03d}_{ext_dest.name}"
                    _extract_zip_entry(archive, entries[arc_path], staged_ext_lora)
                    planned_external_writes.append((staged_ext_lora, ext_dest, True))

                    ext_preview_dest: Path | None = None
                    preview_arc = str(lora_meta.get("preview_archive_path") or "").strip()
                    preview_filename = str(lora_meta.get("preview_filename") or "").strip()
                    if preview_arc and preview_filename:
                        safe_prev_arc = _safe_relative_posix(preview_arc).as_posix()
                        safe_prev_name = _safe_relative_posix(preview_filename, single_segment=True).as_posix()
                        prev_ext = Path(safe_prev_name).suffix.lower()
                        if safe_prev_arc in entries and prev_ext in PREVIEW_EXTENSIONS:
                            candidate_prev = ext_dest.with_suffix(f".preview{prev_ext}")
                            _ensure_inside(loras_root, candidate_prev)
                            staged_ext_prev = staged_ext_dir / f"{index:03d}_{candidate_prev.name}"
                            _extract_zip_entry(archive, entries[safe_prev_arc], staged_ext_prev)
                            planned_external_writes.append((staged_ext_prev, candidate_prev, False))
                            ext_preview_dest = candidate_prev

                    raw_ext_meta: dict = {}
                    meta_arc = str(lora_meta.get("metadata_archive_path") or "").strip()
                    if meta_arc:
                        safe_meta_arc = _safe_relative_posix(meta_arc).as_posix()
                        if safe_meta_arc in entries and entries[safe_meta_arc].file_size <= MAX_LORA_SIDECAR_BYTES:
                            loaded_meta = _read_zip_json(archive, safe_meta_arc)
                            if isinstance(loaded_meta, dict):
                                raw_ext_meta = loaded_meta
                    if not raw_ext_meta.get("base_model") and not raw_ext_meta.get("baseModel"):
                        base_label = _external_base_model_label(lora_base)
                        if base_label:
                            raw_ext_meta["base_model"] = base_label
                    if not raw_ext_meta.get("trainedWords") and not raw_ext_meta.get("trigger") and lora_trigger:
                        words = [word.strip() for word in lora_trigger.split(",") if word.strip()]
                        if words:
                            raw_ext_meta["trainedWords"] = words
                    if expected_sha:
                        raw_ext_meta.setdefault("sha256", expected_sha)
                    if raw_ext_meta:
                        ext_meta_dest = ext_dest.with_suffix(".metadata.json")
                        _ensure_inside(loras_root, ext_meta_dest)
                        completed_meta = complete_model_metadata(
                            ext_dest,
                            raw_ext_meta,
                            source=staged_ext_lora,
                            preview=ext_preview_dest,
                        )
                        staged_ext_meta = staged_ext_dir / f"{index:03d}_{ext_meta_dest.name}"
                        staged_ext_meta.write_text(
                            json.dumps(completed_meta, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                        planned_external_writes.append((staged_ext_meta, ext_meta_dest, False))

                    restored_lora_map[key] = (ext_rel_posix, "")
                    restored_lora_count += 1
                    continue

                # Internal LoRA -> restore into regular bot LoRA project layout under target_name.
                parsed = _parse_bot_lora_path(original_path)
                target_unit: dict | None = None
                if parsed is not None:
                    parsed_char_cf = parsed["character"].casefold()
                    parsed_card_cf = parsed["visual_card_id"].casefold()
                    if parsed_card_cf and (parsed_char_cf, parsed_card_cf) in char_card_lookup:
                        target_unit = char_card_lookup[(parsed_char_cf, parsed_card_cf)]
                    elif parsed_char_cf in characters_by_cf:
                        canonical_char = characters_by_cf[parsed_char_cf]
                        target_unit = next(
                            (item for item in usages if item["char_name"].casefold() == parsed_char_cf),
                            None,
                        )
                        if target_unit is None:
                            char_cards = bot_cards_by_char.get(canonical_char) or []
                            target_unit = char_cards[0] if char_cards else {
                                "char_name": canonical_char,
                                "card_id": "",
                                "label": "카드 1",
                                "visual_card_index": 1,
                            }
                if target_unit is None:
                    if not usages:
                        continue
                    target_unit = usages[0]

                resolved_char = target_unit["char_name"]
                resolved_card_id = target_unit["card_id"]
                resolved_label = target_unit["label"]
                resolved_card_index = target_unit["visual_card_index"]
                base_project = parsed["project"] if parsed is not None else FALLBACK_IMPORTED_LORA_PROJECT
                session_name = parsed["session"] if parsed is not None else IMPORTED_LORA_SESSION
                lora_profile = _normalize_project_profile(lora_base)
                resolved_trigger = lora_trigger or f"@{resolved_char}"

                # Keep one profile per project and one restored LoRA per (project, character, card)
                # so every imported LoRA is visible in the picker and remote sync catalog.
                final_project = base_project
                if (
                    final_project.casefold() in project_profiles
                    and project_profiles[final_project.casefold()] != lora_profile
                ):
                    final_project = f"{base_project}_{lora_profile}"
                suffix = 2
                while (
                    (final_project.casefold(), resolved_char.casefold(), resolved_card_id.casefold()) in occupied_slots
                    or (
                        final_project.casefold() in project_profiles
                        and project_profiles[final_project.casefold()] != lora_profile
                    )
                ):
                    final_project = f"{base_project}_{suffix}"
                    suffix += 1
                project_profiles[final_project.casefold()] = lora_profile
                occupied_slots.add((final_project.casefold(), resolved_char.casefold(), resolved_card_id.casefold()))

                if staged_lora_dir is None:
                    bot_lora_root.mkdir(parents=True, exist_ok=True)
                    staged_lora_dir = bot_lora_root / f".bot-import-lora-{uuid.uuid4().hex}"
                    staged_lora_dir.mkdir(parents=True, exist_ok=False)
                    cleanup_stack.callback(shutil.rmtree, staged_lora_dir, True)

                rel_unit_dir = Path("Lora") / final_project / resolved_char
                if resolved_card_id:
                    rel_unit_dir = rel_unit_dir / PROFILE_ASSET_FOLDER / resolved_card_id
                session_stage = staged_lora_dir / rel_unit_dir / session_name
                lora_dest = _ensure_inside(staged_lora_dir, session_stage / filename)
                _extract_zip_entry(archive, entries[arc_path], lora_dest)

                (staged_bot_dir / "Lora" / final_project).mkdir(parents=True, exist_ok=True)

                final_lora_file = final_bot_lora_dir / rel_unit_dir / session_name / filename
                try:
                    restored_rel = final_lora_file.resolve().relative_to(loras_root.resolve()).as_posix()
                except ValueError:
                    rel_posix = (rel_unit_dir / session_name / filename).as_posix()
                    restored_rel = f"{MANAGED_LORA_ROOT}/SOYA_BOT_LORA/{target_name}/{rel_posix}"

                manage_preview = ""
                card_preview = ""
                extracted_preview_name = ""
                preview_arc = str(lora_meta.get("preview_archive_path") or "").strip()
                preview_filename = str(lora_meta.get("preview_filename") or "").strip()
                if preview_arc and preview_filename:
                    safe_prev_arc = _safe_relative_posix(preview_arc).as_posix()
                    safe_prev_name = _safe_relative_posix(preview_filename, single_segment=True).as_posix()
                    if safe_prev_arc in entries and Path(safe_prev_name).suffix.lower() in PREVIEW_EXTENSIONS:
                        prev_dest = _ensure_inside(staged_lora_dir, session_stage / safe_prev_name)
                        _extract_zip_entry(archive, entries[safe_prev_arc], prev_dest)
                        extracted_preview_name = safe_prev_name
                        manage_preview, card_preview = _build_bot_trained_preview_urls(
                            target_name,
                            final_project,
                            resolved_char,
                            session_name,
                            safe_prev_name,
                            resolved_card_id,
                        )

                ckpt_stem = Path(filename).stem
                extracted_config_name = ""
                config_arc = str(lora_meta.get("config_archive_path") or "").strip()
                if config_arc:
                    safe_cfg_arc = _safe_relative_posix(config_arc).as_posix()
                    if safe_cfg_arc in entries and entries[safe_cfg_arc].file_size <= MAX_LORA_SIDECAR_BYTES:
                        cfg_name = f"{ckpt_stem}.toml"
                        cfg_dest = _ensure_inside(staged_lora_dir, session_stage / cfg_name)
                        _extract_zip_entry(archive, entries[safe_cfg_arc], cfg_dest)
                        extracted_config_name = cfg_name

                ckpt_json_payload: dict | None = None
                ckpt_json_arc = str(lora_meta.get("checkpoint_json_archive_path") or "").strip()
                if ckpt_json_arc:
                    safe_json_arc = _safe_relative_posix(ckpt_json_arc).as_posix()
                    if safe_json_arc in entries and entries[safe_json_arc].file_size <= MAX_LORA_SIDECAR_BYTES:
                        loaded_ckpt = _read_zip_json(archive, safe_json_arc)
                        if isinstance(loaded_ckpt, dict):
                            ckpt_json_payload = dict(loaded_ckpt)
                            ckpt_json_payload["previews"] = (
                                [extracted_preview_name] if extracted_preview_name else []
                            )
                            if extracted_config_name:
                                ckpt_json_payload["config_file"] = extracted_config_name
                            else:
                                ckpt_json_payload.pop("config_file", None)
                            if not (
                                isinstance(ckpt_json_payload.get("request"), dict)
                                and type(ckpt_json_payload.get("steps")) is int
                            ):
                                ckpt_json_payload["lora_file"] = filename
                if ckpt_json_payload is None and (extracted_preview_name or extracted_config_name):
                    ckpt_json_payload = {
                        "lora_file": filename,
                        "previews": [extracted_preview_name] if extracted_preview_name else [],
                    }
                    if extracted_config_name:
                        ckpt_json_payload["config_file"] = extracted_config_name
                if ckpt_json_payload is not None:
                    ckpt_json_dest = _ensure_inside(staged_lora_dir, session_stage / f"{ckpt_stem}.json")
                    ckpt_json_dest.write_text(
                        json.dumps(ckpt_json_payload, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

                project_entry = imported_manage_projects.setdefault(
                    final_project,
                    {
                        "training_config": {
                            "profile": lora_profile,
                            "lora_save_path": f"SOYA_BOT_LORA/{target_name}/Lora/{final_project}",
                        },
                        "characters": {},
                    },
                )
                char_entry = project_entry["characters"].setdefault(
                    resolved_char,
                    {
                        "trigger": resolved_trigger,
                        "profiles": {},
                    },
                )
                rep_payload = json.dumps(
                    {
                        "safetensors": filename,
                        "preview": manage_preview,
                    },
                    ensure_ascii=False,
                )
                char_entry["profiles"][resolved_card_id] = {
                    "label": resolved_label,
                    "visual_card_index": resolved_card_index,
                    "skip_training": True,
                    "session_representatives": {
                        session_name: rep_payload,
                    },
                    "session_priority": [session_name],
                }

                restored_lora_map[key] = (restored_rel, card_preview)
                restored_lora_count += 1

            # Rebuild clean bot record with remapped LoRAs and verified images.
            imported_bot = {
                key: deepcopy(value)
                for key, value in bot_doc.items()
                if key not in EXCLUDED_BOT_FIELDS and key != "characters"
            }
            imported_bot["name"] = target_name
            imported_bot["distribution_scope"] = "local"
            imported_bot["characters"] = []

            dropped_lora_count = 0
            main_count = 0
            extra_count = 0

            def remap_lora_entry(entry: dict) -> dict | None:
                nonlocal dropped_lora_count
                if not isinstance(entry, dict):
                    return None
                try:
                    canonical = _normalize_lora_relative_path(entry)
                except ValueError:
                    dropped_lora_count += 1
                    return None
                if not canonical:
                    return None
                mapped = restored_lora_map.get(canonical.casefold())
                if mapped is not None:
                    restored_path, restored_preview = mapped
                    updated = deepcopy(entry)
                    updated["source"] = "library"
                    updated["lora_path"] = restored_path
                    if restored_preview:
                        updated["preview_url"] = restored_preview
                    else:
                        updated.pop("preview_url", None)
                    return updated
                # Fallback if not bundled: allow only if the exact local file exists.
                candidate = loras_root / PurePosixPath(canonical)
                if candidate.is_file() and candidate.resolve().is_relative_to(loras_root.resolve()):
                    updated = deepcopy(entry)
                    updated["source"] = "library"
                    updated["lora_path"] = canonical
                    updated.pop("preview_url", None)
                    return updated
                dropped_lora_count += 1
                return None

            imported_lore_by_cf: dict[str, list[dict]] = {}
            if "character_lore.json" in entries:
                raw_lore_store = _read_zip_json(archive, "character_lore.json")
                for lore_char, lore_entries in unpack_character_lore_store_payload(raw_lore_store).items():
                    if lore_entries:
                        imported_lore_by_cf[lore_char.casefold()] = lore_entries
            staged_lore_by_character: dict[str, list[dict]] = {}

            for raw_char in bot_doc["characters"]:
                char = {
                    key: deepcopy(value)
                    for key, value in raw_char.items()
                    if key not in EXCLUDED_CHARACTER_FIELDS and key != "imported_lore"
                }
                cname = char["name"]
                inline_lore = raw_char.get("imported_lore")
                resolved_lore = (
                    [entry for entry in inline_lore if isinstance(entry, dict)]
                    if isinstance(inline_lore, list)
                    else imported_lore_by_cf.get(cname.casefold(), [])
                )
                if resolved_lore:
                    staged_lore_by_character[cname] = resolved_lore
                    char["imported_lore_count"] = len(resolved_lore)
                else:
                    char.pop("imported_lore_count", None)
                char_stage_dir = staged_bot_dir / cname
                cards, _ = effective_character_cards(char, extra_by_name.get(cname.casefold()))
                for card in cards:
                    card["gender_tag"] = card.get("gender_tag") or char.get("gender_tag") or "1girl"
                    card.pop("style_loras", None)
                    for key in ACTIVE_CARD_LORA_KEYS:
                        if key not in card:
                            continue
                        raw_list = card.get(key)
                        if not isinstance(raw_list, list):
                            card.pop(key, None)
                            continue
                        remapped = [item for entry in raw_list if (item := remap_lora_entry(entry)) is not None]
                        if remapped:
                            card[key] = remapped
                        else:
                            card.pop(key, None)
                    card["rep_images"] = [
                        fname for fname in (card.get("rep_images") or [])
                        if isinstance(fname, str)
                        and not ("/" in fname or "\\" in fname or fname in {".", ".."})
                        and (char_stage_dir / fname).is_file()
                    ]
                store_visual_cards(char, cards)
                imported_bot["characters"].append(char)
                if char.get("npc_generated") is True:
                    extra_count += 1
                else:
                    main_count += 1

            persona_name = str(imported_bot.get("persona_character_name") or "").strip()
            if persona_name and persona_name.casefold() not in characters_by_cf:
                imported_bot["persona_character_name"] = ""

            synchronized_extra, _ = sync_primary_cards_to_portable_data(imported_bot, imported_lb_extra)
            (staged_bot_dir / bot_mode_module.LB_EXTRA_FILE).write_text(
                json.dumps(synchronized_extra, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            if staged_lore_by_character:
                (staged_bot_dir / CHARACTER_LORE_FILENAME).write_text(
                    json.dumps(
                        build_character_lore_store_payload(staged_lore_by_character),
                        ensure_ascii=False,
                        indent=2,
                    ) + "\n",
                    encoding="utf-8",
                )

            bot_data = bot_mode_module._load_bot_data()
            preset_info = manifest.get("system_prompt_preset") if isinstance(manifest.get("system_prompt_preset"), dict) else {}
            _apply_imported_system_prompt(imported_bot, preset_info, bot_data, target_name)

            # Publish files, directories, bot_lora_manage.json, and bot.json with full rollback.
            with ExitStack() as rollback:
                for staged_ext_file, ext_dest, required in planned_external_writes:
                    if ext_dest.exists() or _is_link_or_junction(ext_dest):
                        if required:
                            raise ValueError(f"대상 외부 LoRA 파일이 이미 존재합니다: {ext_dest.name}")
                        continue
                    missing_parents: list[Path] = []
                    parent = ext_dest.parent
                    while parent != loras_root and not parent.exists():
                        missing_parents.append(parent)
                        parent = parent.parent
                    for folder in reversed(missing_parents):
                        folder.mkdir(exist_ok=True)
                        rollback.callback(_rmdir_if_empty, folder)
                    os.replace(staged_ext_file, ext_dest)
                    rollback.callback(ext_dest.unlink, missing_ok=True)

                if staged_lora_dir is not None:
                    if final_bot_lora_dir.exists():
                        raise ValueError(f"대상 LoRA 폴더가 이미 존재합니다: {final_bot_lora_dir}")
                    final_bot_lora_dir.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staged_lora_dir, final_bot_lora_dir)
                    rollback.callback(shutil.rmtree, final_bot_lora_dir, True)
                    staged_lora_dir = None

                os.replace(staged_bot_dir, final_bot_dir)
                rollback.callback(shutil.rmtree, final_bot_dir, True)
                staged_bot_dir = None

                if imported_manage_projects:
                    manage_data = bot_lora_mode_module._load_bot_lora_manage()
                    previous_manage_data = deepcopy(manage_data)
                    bot_loras = manage_data.setdefault("bot_loras", {})
                    if any(str(name).casefold() == target_name.casefold() for name in bot_loras):
                        raise ValueError(f"이미 존재하는 봇 LoRA 관리 항목입니다: {target_name}")
                    bot_loras[target_name] = imported_manage_projects
                    if not bot_lora_mode_module._save_bot_lora_manage(manage_data):
                        raise OSError("봇 LoRA 관리 파일 저장에 실패했습니다.")
                    rollback.callback(bot_lora_mode_module._save_bot_lora_manage, previous_manage_data)

                bot_data.setdefault("bots", []).append(imported_bot)
                bot_mode_module._save_bot_data(bot_data)
                rollback.pop_all()

            if dropped_lora_count:
                warnings.append(f"로컬 또는 ZIP에 파일이 없는 LoRA {dropped_lora_count}개 지정을 제외했습니다.")

            return {
                "bot_name": target_name,
                "summary": {
                    "character_count": main_count + extra_count,
                    "main_character_count": main_count,
                    "extra_character_count": extra_count,
                    "image_count": extracted_image_count,
                    "restored_lora_count": restored_lora_count,
                    "reused_lora_count": reused_lora_count,
                    "dropped_lora_count": dropped_lora_count,
                    "imported_lora_projects": sorted(imported_manage_projects.keys()),
                },
                "warnings": warnings,
            }
    finally:
        bot_mode_module.reset_bot_scope(token)


class BotTransferManager:
    """Manage staged export downloads and staged import uploads under runtime temp."""

    def __init__(self, project_root: Path = SOURCE_DIR):
        self.project_root = Path(project_root).resolve()
        self._lock = threading.RLock()
        self._exports: dict[str, dict] = {}
        self._imports: dict[str, dict] = {}

    def _dir(self, kind: str) -> Path:
        folder = runtime_temp_root(self.project_root) / "bot_transfer" / kind
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def sweep(self) -> None:
        now = time.monotonic()
        with self._lock:
            for store in (self._exports, self._imports):
                expired = [
                    token for token, entry in store.items()
                    if now - entry.get("created_at", 0.0) > STAGING_TTL_SECONDS
                ]
                for token in expired:
                    entry = store.pop(token, None)
                    if entry and isinstance(entry.get("path"), Path):
                        entry["path"].unlink(missing_ok=True)

    def clear_all(self) -> None:
        with self._lock:
            for store in (self._exports, self._imports):
                for entry in store.values():
                    if isinstance(entry.get("path"), Path):
                        entry["path"].unlink(missing_ok=True)
                store.clear()

    def register_export(self, download_id: str, path: Path, filename: str) -> None:
        self.sweep()
        with self._lock:
            self._exports[download_id] = {
                "path": path,
                "filename": filename,
                "created_at": time.monotonic(),
            }

    def get_export(self, download_id: str) -> dict | None:
        self.sweep()
        with self._lock:
            entry = self._exports.get(download_id)
            if entry is None:
                return None
            if not entry["path"].is_file():
                self._exports.pop(download_id, None)
                return None
            entry["created_at"] = time.monotonic()
            return dict(entry)

    def create_import_path(self) -> tuple[str, Path]:
        self.sweep()
        import_id = secrets.token_urlsafe(18)
        path = self._dir("import") / f"{import_id}.zip"
        return import_id, path

    def register_import(self, import_id: str, path: Path) -> None:
        with self._lock:
            self._imports[import_id] = {
                "path": path,
                "created_at": time.monotonic(),
            }

    def get_import(self, import_id: str) -> Path | None:
        self.sweep()
        with self._lock:
            entry = self._imports.get(import_id)
            if entry is None:
                return None
            path = entry["path"]
            if not path.is_file():
                self._imports.pop(import_id, None)
                return None
            entry["created_at"] = time.monotonic()
            return path

    def discard_import(self, import_id: str) -> None:
        with self._lock:
            entry = self._imports.pop(import_id, None)
            if entry and isinstance(entry.get("path"), Path):
                entry["path"].unlink(missing_ok=True)

    def create_export_path(self) -> tuple[str, Path]:
        self.sweep()
        download_id = secrets.token_urlsafe(18)
        path = self._dir("export") / f"{download_id}.zip"
        return download_id, path


def _parse_export_options(body: dict) -> tuple[str, bool, bool, bool]:
    if not isinstance(body, dict):
        raise ValueError("익스포트 요청 형식을 확인하세요.")
    bot_name = str(body.get("bot_name") or "").strip()
    if not bot_name:
        raise ValueError("익스포트할 봇을 선택하세요.")
    return (
        bot_name,
        bool(body.get("include_loras", False)),
        bool(body.get("include_extras", False)),
        bool(body.get("include_all_images", False)),
    )


def register_bot_transfer(app: web.Application, bot_mode_instance, project_root: Path = SOURCE_DIR) -> BotTransferManager:
    """Register bot export/import HTTP endpoints on the worker application."""
    manager = BotTransferManager(project_root)

    async def handle_export_preview(request: web.Request) -> web.Response:
        try:
            body = await request.json()
            bot_name, include_loras, include_extras, include_all_images = _parse_export_options(body)
            plan = await asyncio.to_thread(
                build_bot_export_plan,
                bot_name,
                include_loras=include_loras,
                include_extras=include_extras,
                include_all_images=include_all_images,
                project_root=project_root,
            )
            return web.json_response(
                {"success": True, "summary": plan.public_summary()},
                headers={"Cache-Control": "no-store"},
            )
        except (ValueError, TypeError, OSError) as exc:
            return web.json_response({"success": False, "error": str(exc)}, status=400)
        except Exception:
            traceback.print_exc()
            return web.json_response({"success": False, "error": "익스포트 정보를 계산하지 못했습니다."}, status=500)

    async def handle_export_prepare(request: web.Request) -> web.Response:
        zip_path: Path | None = None
        try:
            body = await request.json()
            bot_name, include_loras, include_extras, include_all_images = _parse_export_options(body)
            download_id, zip_path = manager.create_export_path()

            def _prepare() -> tuple[dict, int]:
                plan = build_bot_export_plan(
                    bot_name,
                    include_loras=include_loras,
                    include_extras=include_extras,
                    include_all_images=include_all_images,
                    project_root=project_root,
                )
                manifest = write_bot_export_zip(plan, zip_path)
                return manifest, zip_path.stat().st_size

            manifest, zip_size = await asyncio.to_thread(_prepare)
            filename = f"{bot_name}.zip"
            manager.register_export(download_id, zip_path, filename)
            return web.json_response(
                {
                    "success": True,
                    "download_id": download_id,
                    "filename": filename,
                    "size": zip_size,
                    "summary": manifest["summary"],
                },
                headers={"Cache-Control": "no-store"},
            )
        except (ValueError, TypeError, OSError) as exc:
            if zip_path is not None:
                zip_path.unlink(missing_ok=True)
            return web.json_response({"success": False, "error": str(exc)}, status=400)
        except Exception:
            if zip_path is not None:
                zip_path.unlink(missing_ok=True)
            traceback.print_exc()
            return web.json_response({"success": False, "error": "봇 익스포트 ZIP을 생성하지 못했습니다."}, status=500)

    async def handle_export_download(request: web.Request) -> web.StreamResponse:
        download_id = str(request.match_info.get("download_id") or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", download_id):
            return web.json_response({"success": False, "error": "다운로드 요청을 확인하세요."}, status=400)
        entry = manager.get_export(download_id)
        if entry is None:
            return web.json_response({"success": False, "error": "다운로드할 익스포트 파일이 만료되었거나 없습니다. 다시 생성하세요."}, status=404)
        file_path: Path = entry["path"]
        filename: str = entry["filename"]
        return web.FileResponse(
            file_path,
            headers={
                "Content-Type": "application/zip",
                "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}",
                "Cache-Control": "no-store",
            },
        )

    async def handle_import_inspect(request: web.Request) -> web.Response:
        import_id = ""
        temp_path: Path | None = None
        registered = False
        try:
            reader = await request.multipart()
            part = None
            while next_part := await reader.next():
                if next_part.name == "file":
                    part = next_part
                    break
            if part is None:
                raise ValueError("가져올 ZIP 파일을 선택하세요.")

            import_id, temp_path = manager.create_import_path()
            size = 0
            with temp_path.open("wb") as stream:
                while chunk := await part.read_chunk(size=STREAM_CHUNK_SIZE):
                    size += len(chunk)
                    if size > MAX_IMPORT_ZIP_SIZE:
                        raise ValueError(f"ZIP 파일은 {MAX_IMPORT_ZIP_SIZE_GB}GB 이하만 가져올 수 있습니다.")
                    writing = asyncio.create_task(asyncio.to_thread(stream.write, chunk))
                    try:
                        await asyncio.shield(writing)
                    except asyncio.CancelledError:
                        await asyncio.gather(writing, return_exceptions=True)
                        raise
            if size == 0:
                raise ValueError("선택한 ZIP 파일이 비어 있습니다.")

            inspected = await asyncio.to_thread(inspect_bot_import_zip, temp_path, project_root=project_root)
            manager.register_import(import_id, temp_path)
            registered = True
            return web.json_response(
                {"success": True, "import_id": import_id, **inspected},
                headers={"Cache-Control": "no-store"},
            )
        except (ValueError, TypeError, OSError) as exc:
            return web.json_response({"success": False, "error": str(exc)}, status=400)
        except Exception:
            traceback.print_exc()
            return web.json_response({"success": False, "error": "ZIP 파일을 검사하지 못했습니다."}, status=500)
        finally:
            if not registered and temp_path is not None:
                temp_path.unlink(missing_ok=True)

    async def handle_import_commit(request: web.Request) -> web.Response:
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("임포트 요청 형식을 확인하세요.")
            import_id = str(body.get("import_id") or "").strip()
            target_name = str(body.get("bot_name") or "").strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", import_id):
                raise ValueError("업로드된 파일 세션이 올바르지 않습니다. ZIP 파일을 다시 선택하세요.")
            zip_path = manager.get_import(import_id)
            if zip_path is None:
                raise ValueError("업로드된 파일 세션이 만료되었습니다. ZIP 파일을 다시 선택하세요.")

            async with bot_distribution.request_lock:
                async with bot_mode_instance._lock:
                    result = await asyncio.to_thread(
                        commit_bot_import,
                        zip_path,
                        target_name,
                        project_root=project_root,
                    )
            manager.discard_import(import_id)
            return web.json_response(
                {"success": True, **result},
                headers={"Cache-Control": "no-store"},
            )
        except (ValueError, TypeError, OSError) as exc:
            return web.json_response({"success": False, "error": str(exc)}, status=400)
        except Exception:
            traceback.print_exc()
            return web.json_response({"success": False, "error": "봇을 가져오지 못했습니다."}, status=500)

    async def handle_import_discard(request: web.Request) -> web.Response:
        try:
            body = await request.json()
            import_id = str(body.get("import_id") or "").strip() if isinstance(body, dict) else ""
            if re.fullmatch(r"[A-Za-z0-9_-]{8,64}", import_id):
                manager.discard_import(import_id)
            return web.json_response({"success": True}, headers={"Cache-Control": "no-store"})
        except (ValueError, TypeError):
            return web.json_response({"success": True}, headers={"Cache-Control": "no-store"})

    async def on_shutdown(_app: web.Application) -> None:
        manager.clear_all()

    app.router.add_post("/api/bot_mode/export/preview", handle_export_preview)
    app.router.add_post("/api/bot_mode/export/prepare", handle_export_prepare)
    app.router.add_get("/api/bot_mode/export/download/{download_id}", handle_export_download)
    app.router.add_post("/api/bot_mode/import/inspect", handle_import_inspect)
    app.router.add_post("/api/bot_mode/import/commit", handle_import_commit)
    app.router.add_post("/api/bot_mode/import/discard", handle_import_discard)
    app.on_shutdown.append(on_shutdown)
    return manager
