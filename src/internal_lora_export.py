"""Export trained asset and style LoRAs as direct .safetensors files or portable ZIP packages."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import threading
import time
import traceback
from urllib.parse import quote, unquote, urlsplit
import zipfile

from aiohttp import web

from app_paths import SOURCE_DIR
from comfy_installer.model_metadata import trigger_words
from comfy_installer.model_previews import PREVIEW_EXTENSIONS
from lora_training_results import _moss_step_name, read_lora_checkpoint_config
from runtime_temp import runtime_temp_root


SUPPORTED_EXPORT_CATEGORIES = ("asset", "style")
STYLE_PROFILES = ("anima", "sdxl", "moss")
PROFILE_DISPLAY_LABELS = {
    "anima": "ANIMA",
    "sdxl": "SDXL",
    "moss": "MOSS",
}
UNCOMPRESSED_ZIP_EXTENSIONS = {
    ".safetensors", ".sft", ".ckpt", ".pt", ".pth", ".bin",
    *PREVIEW_EXTENSIONS, ".gif", ".bmp", ".zip",
}
STREAM_CHUNK_SIZE = 1024 * 1024
EXPORT_TTL_SECONDS = 30 * 60
MAX_EXPORT_NAME_LENGTH = 120
MAX_EXPORT_TRIGGER_LENGTH = 16384
MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
_ILLEGAL_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED_STEMS = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


def _is_link_or_junction(path: Path) -> bool:
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def _ensure_inside(root: Path, candidate: Path) -> Path:
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    if resolved_candidate == resolved_root or not resolved_candidate.is_relative_to(resolved_root):
        raise ValueError("허용된 폴더 범위를 벗어난 LoRA 파일입니다.")
    return resolved_candidate


def _safe_relative_posix(value: str, *, single_segment: bool = False) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("허용되지 않는 파일 경로입니다.")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts:
        raise ValueError("허용되지 않는 파일 경로입니다.")
    if single_segment and len(path.parts) != 1:
        raise ValueError("파일 이름 형식을 확인하세요.")
    for part in path.parts:
        if (
            not part
            or part in {".", ".."}
            or part.endswith((".", " "))
            or _ILLEGAL_FILENAME_RE.search(part)
            or part.split(".", 1)[0].upper() in _WINDOWS_RESERVED_STEMS
        ):
            raise ValueError("허용되지 않는 파일 이름입니다.")
    return path


def validate_export_name(value: str) -> str:
    """Validate and normalize a user-supplied export filename stem (without extension)."""
    if not isinstance(value, str):
        raise ValueError("저장 파일명을 입력하세요.")
    stem = value.strip()
    if not stem:
        raise ValueError("저장 파일명을 입력하세요.")
    if len(stem) > MAX_EXPORT_NAME_LENGTH:
        raise ValueError(f"저장 파일명은 {MAX_EXPORT_NAME_LENGTH}자 이하로 입력하세요.")
    if stem in {".", ".."} or stem.endswith((".", " ")) or _ILLEGAL_FILENAME_RE.search(stem):
        raise ValueError('저장 파일명에 사용할 수 없는 문자(< > : " / \\ | ? *)나 끝 마침표가 포함되어 있습니다.')
    if stem.split(".", 1)[0].upper() in _WINDOWS_RESERVED_STEMS:
        raise ValueError(f"Windows 예약 이름 '{stem}'은(는) 파일명으로 사용할 수 없습니다.")
    return stem


def suggest_export_name(project_name: str, *, profile: str = "", include_profile: bool = False) -> str:
    raw = str(project_name or "").strip()
    cleaned = _ILLEGAL_FILENAME_RE.sub("_", raw).strip(" .")
    if not cleaned or cleaned in {".", ".."} or cleaned.split(".", 1)[0].upper() in _WINDOWS_RESERVED_STEMS:
        cleaned = "lora_export"
    if include_profile and profile:
        cleaned = f"{cleaned}_{profile}"
    return cleaned[:MAX_EXPORT_NAME_LENGTH].rstrip(" .") or "lora_export"


def _parse_representative(value) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            return {}
    return {}


def _preview_filename_from_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        return ""
    raw_name = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
    if not raw_name:
        return ""
    try:
        safe = _safe_relative_posix(raw_name, single_segment=True).as_posix()
    except ValueError:
        return ""
    return safe if Path(safe).suffix.lower() in PREVIEW_EXTENSIONS else ""


def _asset_representative_session(rep: dict, sessions: list[dict]) -> str:
    explicit = str(rep.get("session") or "").strip()
    if explicit and any(row["name"] == explicit for row in sessions):
        return explicit
    preview_url = str(rep.get("preview") or "").strip()
    if preview_url:
        parts = [unquote(part) for part in urlsplit(preview_url).path.strip("/").split("/")]
        # /api/lora/trained/preview/<character>/<entry>/<session>/<filename>
        if len(parts) >= 2:
            candidate = parts[-2]
            if any(row["name"] == candidate for row in sessions):
                return candidate
    return ""


def _matches_representative_safetensors(step: dict, rep_safetensors: str) -> bool:
    if not rep_safetensors:
        return False
    if step["safetensors"] == rep_safetensors:
        return True
    moved_name = _moss_step_name(Path(rep_safetensors))
    return bool(moved_name and step["name"] == moved_name)


def _content_disposition_header(filename: str) -> str:
    suffix = Path(filename).suffix
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(filename).stem).strip("._") or "lora_export"
    ascii_fallback = f"{stem}{suffix}"
    return f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{quote(filename)}'


@dataclass
class ResolvedThumbnailOption:
    id: str
    filename: str
    url: str
    path: Path
    size: int
    source: str
    is_representative: bool

    def public_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "url": self.url,
            "size": self.size,
            "source": self.source,
            "is_representative": self.is_representative,
        }


@dataclass
class ResolvedLoraStep:
    category: str
    project_name: str
    trigger: str
    description: str
    profile: str
    profile_label: str
    session: str
    step_name: str
    safetensors_rel: str
    safetensors_path: Path
    safetensors_size: int
    allowed_root: Path
    session_dir: Path
    step_number: int | None
    is_final: bool
    avr_loss: float | None
    loss: float | None
    is_session_representative: bool
    is_entry_representative: bool
    representative_preview: str
    representative_preview_url: str
    representative_preview_path: Path | None
    representative_preview_size: int
    preview_files: list[tuple[str, Path, int]]
    thumbnails: list[ResolvedThumbnailOption]
    default_thumbnail_id: str
    config_format: str | None
    config_filename: str | None
    config_size: int

    def public_dict(self) -> dict:
        return {
            "name": self.step_name,
            "safetensors": self.safetensors_rel,
            "size": self.safetensors_size,
            "step": self.step_number,
            "is_final": self.is_final,
            "avr_loss": self.avr_loss,
            "loss": self.loss,
            "is_session_representative": self.is_session_representative,
            "is_entry_representative": self.is_entry_representative,
            "representative_preview": self.representative_preview,
            "representative_preview_url": self.representative_preview_url,
            "preview_count": len(self.preview_files),
            "preview_bytes": sum(size for _, _, size in self.preview_files),
            "representative_preview_bytes": self.representative_preview_size,
            "thumbnails": [item.public_dict() for item in self.thumbnails],
            "default_thumbnail_id": self.default_thumbnail_id,
            "config_format": self.config_format,
            "config_filename": self.config_filename,
            "config_bytes": self.config_size,
        }


def _resolve_project_thumbnail(directory: Path, filename: str, url: str) -> ResolvedThumbnailOption | None:
    if not filename or not directory.is_dir() or _is_link_or_junction(directory):
        return None
    try:
        safe_name = _safe_relative_posix(filename, single_segment=True).as_posix()
        if Path(safe_name).suffix.lower() not in PREVIEW_EXTENSIONS:
            return None
        resolved_dir = directory.resolve()
        candidate = resolved_dir / safe_name
        if _is_link_or_junction(candidate) or not candidate.is_file():
            return None
        resolved = _ensure_inside(resolved_dir, candidate)
        return ResolvedThumbnailOption(
            id=f"project:{safe_name}",
            filename=safe_name,
            url=url,
            path=resolved,
            size=resolved.stat().st_size,
            source="project",
            is_representative=False,
        )
    except (ValueError, OSError):
        return None


def _inspect_session_steps(
    *,
    category: str,
    project_name: str,
    trigger: str,
    description: str,
    profile: str,
    session_name: str,
    session_dir: Path,
    allowed_root: Path,
    raw_steps: list[dict],
    session_rep: dict,
    entry_rep: dict,
    is_entry_rep_session: bool,
    preview_url_builder,
    project_thumbnail: ResolvedThumbnailOption | None = None,
) -> list[ResolvedLoraStep]:
    if not session_dir.is_dir() or _is_link_or_junction(session_dir):
        return []
    resolved_session_dir = _ensure_inside(allowed_root, session_dir)
    session_rep_st = str(session_rep.get("safetensors") or "")
    session_rep_preview_name = _preview_filename_from_url(str(session_rep.get("preview") or ""))
    entry_rep_st = str(entry_rep.get("safetensors") or "") if is_entry_rep_session else ""
    entry_rep_preview_name = (
        _preview_filename_from_url(str(entry_rep.get("preview") or ""))
        if is_entry_rep_session
        else ""
    )

    ordered_raw = sorted(
        raw_steps,
        key=lambda row: (
            1 if row.get("is_final") else 0,
            row.get("step") if isinstance(row.get("step"), int) else -1,
            str(row.get("name") or ""),
        ),
    )
    resolved_steps: list[ResolvedLoraStep] = []
    for step in ordered_raw:
        rel_st = str(step.get("safetensors") or "")
        if not rel_st:
            continue
        try:
            safe_st = _safe_relative_posix(rel_st).as_posix()
            st_path = resolved_session_dir / PurePosixPath(safe_st)
            if _is_link_or_junction(st_path) or not st_path.is_file():
                continue
            st_resolved = _ensure_inside(resolved_session_dir, st_path)
            st_size = st_resolved.stat().st_size
        except (ValueError, OSError):
            continue

        is_session_rep = _matches_representative_safetensors(step, session_rep_st)
        is_entry_rep = bool(entry_rep_st) and _matches_representative_safetensors(step, entry_rep_st)

        # Collect validated preview files belonging to this step.
        preview_map: dict[str, tuple[Path, int]] = {}
        candidate_preview_names: list[str] = []
        if is_entry_rep and entry_rep_preview_name:
            candidate_preview_names.append(entry_rep_preview_name)
        if is_session_rep and session_rep_preview_name:
            candidate_preview_names.append(session_rep_preview_name)
        for preview_name in step.get("previews") or []:
            if isinstance(preview_name, str) and preview_name:
                candidate_preview_names.append(preview_name)

        for raw_name in candidate_preview_names:
            try:
                safe_name = _safe_relative_posix(raw_name, single_segment=True).as_posix()
                if Path(safe_name).suffix.lower() not in PREVIEW_EXTENSIONS or safe_name in preview_map:
                    continue
                p_path = resolved_session_dir / safe_name
                if _is_link_or_junction(p_path) or not p_path.is_file():
                    continue
                p_resolved = _ensure_inside(resolved_session_dir, p_path)
                preview_map[safe_name] = (p_resolved, p_resolved.stat().st_size)
            except (ValueError, OSError):
                continue

        preview_files = [(name, path, size) for name, (path, size) in preview_map.items()]
        rep_preview_name = ""
        rep_preview_path: Path | None = None
        rep_preview_size = 0
        if is_entry_rep and entry_rep_preview_name in preview_map:
            rep_preview_name = entry_rep_preview_name
        elif is_session_rep and session_rep_preview_name in preview_map:
            rep_preview_name = session_rep_preview_name
        elif preview_files:
            rep_preview_name = preview_files[0][0]
        if rep_preview_name:
            rep_preview_path, rep_preview_size = preview_map[rep_preview_name]

        thumbnails: list[ResolvedThumbnailOption] = []
        ordered_preview_files = list(preview_files)
        if rep_preview_name:
            ordered_preview_files.sort(key=lambda item: 0 if item[0] == rep_preview_name else 1)
        for p_name, p_path, p_size in ordered_preview_files:
            thumbnails.append(
                ResolvedThumbnailOption(
                    id=f"trained:{p_name}",
                    filename=p_name,
                    url=preview_url_builder(p_name),
                    path=p_path,
                    size=p_size,
                    source="trained",
                    is_representative=(p_name == rep_preview_name),
                )
            )
        if project_thumbnail is not None:
            thumbnails.append(project_thumbnail)

        default_thumb = thumbnails[0] if thumbnails else None
        if not rep_preview_name and default_thumb is not None:
            rep_preview_name = default_thumb.filename
            rep_preview_path = default_thumb.path
            rep_preview_size = default_thumb.size
        rep_preview_url = default_thumb.url if default_thumb is not None else ""

        config_format = step.get("config_format")
        config_filename: str | None = None
        config_size = 0
        if config_format == "toml" and step.get("toml_file"):
            config_filename = str(step["toml_file"])
        elif config_format == "json" and step.get("moss_report"):
            config_filename = str(step["moss_report"])
        else:
            config_format = None
        if config_filename:
            try:
                safe_cfg = _safe_relative_posix(config_filename, single_segment=True).as_posix()
                cfg_path = resolved_session_dir / safe_cfg
                if not _is_link_or_junction(cfg_path) and cfg_path.is_file():
                    cfg_resolved = _ensure_inside(resolved_session_dir, cfg_path)
                    config_filename = safe_cfg
                    config_size = cfg_resolved.stat().st_size
                else:
                    config_format = None
                    config_filename = None
            except (ValueError, OSError):
                config_format = None
                config_filename = None

        resolved_steps.append(
            ResolvedLoraStep(
                category=category,
                project_name=project_name,
                trigger=trigger,
                description=description,
                profile=profile,
                profile_label=PROFILE_DISPLAY_LABELS.get(profile, profile.upper()),
                session=session_name,
                step_name=str(step["name"]),
                safetensors_rel=safe_st,
                safetensors_path=st_resolved,
                safetensors_size=st_size,
                allowed_root=allowed_root,
                session_dir=resolved_session_dir,
                step_number=step.get("step") if isinstance(step.get("step"), int) else None,
                is_final=bool(step.get("is_final")),
                avr_loss=step.get("avr_loss"),
                loss=step.get("loss"),
                is_session_representative=is_session_rep,
                is_entry_representative=is_entry_rep,
                representative_preview=rep_preview_name,
                representative_preview_url=rep_preview_url,
                representative_preview_path=rep_preview_path,
                representative_preview_size=rep_preview_size,
                preview_files=preview_files,
                thumbnails=thumbnails,
                default_thumbnail_id=default_thumb.id if default_thumb is not None else "",
                config_format=config_format,
                config_filename=config_filename,
                config_size=config_size,
            )
        )
    return resolved_steps


def _pick_default_step(profiles: list[dict], category: str) -> dict | None:
    if category == "asset":
        for profile_group in profiles:
            for session in profile_group["sessions"]:
                for step in session["steps"]:
                    if step.is_entry_representative:
                        return {
                            "profile": profile_group["profile"],
                            "session": session["name"],
                            "step": step.step_name,
                        }
    for profile_group in profiles:
        for session in profile_group["sessions"]:
            for step in session["steps"]:
                if step.is_session_representative:
                    return {
                        "profile": profile_group["profile"],
                        "session": session["name"],
                        "step": step.step_name,
                    }
    for profile_group in profiles:
        for session in profile_group["sessions"]:
            if not session["steps"]:
                continue
            final_step = next((step for step in reversed(session["steps"]) if step.is_final), None)
            chosen = final_step or session["steps"][-1]
            return {
                "profile": profile_group["profile"],
                "session": session["name"],
                "step": chosen.step_name,
            }
    return None


def inspect_internal_lora_export(config: dict, body: dict) -> dict:
    """Resolve all exportable trained LoRAs for an asset or style project."""
    if not isinstance(body, dict):
        raise ValueError("익스포트 요청 형식을 확인하세요.")
    category = str(body.get("category") or "").strip()
    if category not in SUPPORTED_EXPORT_CATEGORIES:
        raise ValueError("현재 에셋과 그림체 LoRA만 익스포트를 지원합니다.")

    if category == "asset":
        from modes import lora_mode

        character = str(body.get("character") or "").strip()
        entry_name = str(body.get("entry") or "").strip()
        if not character or not entry_name:
            raise ValueError("익스포트할 에셋 LoRA 프로젝트 정보가 필요합니다.")
        manage_data = lora_mode._load_lora_manage()
        manage_entry = lora_mode._get_entry(manage_data, character, entry_name)
        if manage_entry is None:
            raise ValueError("에셋 LoRA 프로젝트를 찾을 수 없습니다.")

        lora_load_path = str(config.get("lora_load_path") or "").strip()
        profile = str((manage_entry.get("training_config") or {}).get("profile") or "anima").strip().lower()
        if profile not in PROFILE_DISPLAY_LABELS:
            profile = "anima"
        trigger = str(manage_entry.get("trigger") or "").strip()
        description = str(manage_entry.get("description") or "").strip()
        entry_rep = _parse_representative(manage_entry.get("representative"))
        training_dir = Path(lora_mode._training_dir(character, entry_name))
        project_thumb_name = lora_mode.training_preview_filename(str(training_dir))
        project_thumbnail = (
            _resolve_project_thumbnail(
                training_dir,
                project_thumb_name,
                "/api/lora/training_image/" + "/".join(
                    quote(part, safe="") for part in (character, entry_name, project_thumb_name)
                ),
            )
            if project_thumb_name
            else None
        )

        profiles: list[dict] = []
        if lora_load_path and os.path.isdir(lora_load_path):
            allowed_root = Path(lora_load_path).resolve()
            raw_sessions = lora_mode.list_trained_sessions(lora_load_path, character, entry_name)
            entry_rep_session = _asset_representative_session(entry_rep, raw_sessions)
            entry_dir = Path(
                lora_load_path,
                lora_mode._safe_dirname(character),
                "Lora",
                lora_mode._safe_dirname(entry_name),
            )
            sessions_out = []
            for row in raw_sessions:
                session_name = row["name"]
                raw_steps = lora_mode.list_trained_steps(lora_load_path, character, entry_name, session_name)
                session_rep = _parse_representative(row.get("representative"))
                is_entry_session = bool(entry_rep_session) and session_name == entry_rep_session
                if not entry_rep_session and entry_rep.get("safetensors"):
                    is_entry_session = any(
                        _matches_representative_safetensors(step, str(entry_rep.get("safetensors") or ""))
                        for step in raw_steps
                    )

                def _asset_preview_url(filename: str, _s: str = session_name) -> str:
                    parts = [quote(part, safe="") for part in (character, entry_name, _s, filename)]
                    return "/api/lora/trained/preview/" + "/".join(parts)

                resolved_steps = _inspect_session_steps(
                    category="asset",
                    project_name=entry_name,
                    trigger=trigger,
                    description=description,
                    profile=profile,
                    session_name=session_name,
                    session_dir=entry_dir / session_name,
                    allowed_root=allowed_root,
                    raw_steps=raw_steps,
                    session_rep=session_rep,
                    entry_rep=entry_rep,
                    is_entry_rep_session=is_entry_session,
                    preview_url_builder=_asset_preview_url,
                    project_thumbnail=project_thumbnail,
                )
                if not resolved_steps:
                    continue
                sessions_out.append({
                    "name": session_name,
                    "priority_rank": 0,
                    "has_representative": any(step.is_session_representative for step in resolved_steps),
                    "is_entry_representative_session": any(step.is_entry_representative for step in resolved_steps),
                    "steps": resolved_steps,
                })
            if sessions_out:
                sessions_out.sort(
                    key=lambda row: (
                        0 if row["is_entry_representative_session"] else 1,
                        0 if row["has_representative"] else 1,
                    )
                )
                profiles.append({
                    "profile": profile,
                    "label": PROFILE_DISPLAY_LABELS[profile],
                    "sessions": sessions_out,
                })

        default_selection = _pick_default_step(profiles, "asset")
        return {
            "category": "asset",
            "project_name": entry_name,
            "trigger": trigger,
            "description": description,
            "default_export_name": suggest_export_name(entry_name),
            "default_selection": default_selection,
            "profiles": profiles,
        }

    # category == "style"
    from modes import style_lora_mode

    project_id = str(body.get("project") or "").strip()
    if not project_id:
        raise ValueError("익스포트할 그림체 LoRA 프로젝트 정보가 필요합니다.")
    data = style_lora_mode._load_data()
    safe_project_id = style_lora_mode._safe_dirname(project_id)
    project_data = data.get("projects", {}).get(safe_project_id)
    if not isinstance(project_data, dict):
        raise ValueError("그림체 LoRA 프로젝트를 찾을 수 없습니다.")

    style_lora_load_path = str(config.get("style_lora_load_path") or "").strip()
    project_name = str(project_data.get("name") or project_id).strip()
    trigger = str(project_data.get("trigger") or "").strip()
    description = str(project_data.get("description") or "").strip()
    style_images = project_data.get("images") or []
    first_style_image = style_images[0] if isinstance(style_images, list) and style_images else ""
    project_thumbnail = (
        _resolve_project_thumbnail(
            Path(style_lora_mode._project_dir(project_id)),
            str(first_style_image),
            f"/api/style_lora/image/{quote(project_id, safe='')}/{quote(str(first_style_image), safe='')}",
        )
        if first_style_image
        else None
    )
    primary_profile = str(
        project_data.get("profile")
        or (project_data.get("training_config") or {}).get("selected_profile")
        or "anima"
    ).strip().lower()
    ordered_profiles = [primary_profile] if primary_profile in STYLE_PROFILES else []
    ordered_profiles.extend(item for item in STYLE_PROFILES if item not in ordered_profiles)

    profiles = []
    if style_lora_load_path and os.path.isdir(style_lora_load_path):
        allowed_root = Path(style_lora_load_path).resolve()
        for profile in ordered_profiles:
            raw_sessions = style_lora_mode.list_style_trained_sessions(style_lora_load_path, profile, project_id)
            raw_sessions.sort(
                key=lambda row: row.get("priority_rank") or 10**9
            )
            profile_dir = Path(style_lora_mode._style_trained_dir(style_lora_load_path, profile, project_id))
            sessions_out = []
            for row in raw_sessions:
                session_name = row["name"]
                raw_steps = style_lora_mode.list_style_trained_steps(
                    style_lora_load_path, profile, project_id, session_name
                )
                session_rep = _parse_representative(row.get("representative"))

                def _style_preview_url(filename: str, _p: str = profile, _s: str = session_name) -> str:
                    parts = [quote(part, safe="") for part in (project_id, _p, _s, filename)]
                    return "/api/style_lora/trained/preview/" + "/".join(parts)

                resolved_steps = _inspect_session_steps(
                    category="style",
                    project_name=project_name,
                    trigger=trigger,
                    description=description,
                    profile=profile,
                    session_name=session_name,
                    session_dir=profile_dir / session_name,
                    allowed_root=allowed_root,
                    raw_steps=raw_steps,
                    session_rep=session_rep,
                    entry_rep={},
                    is_entry_rep_session=False,
                    preview_url_builder=_style_preview_url,
                    project_thumbnail=project_thumbnail,
                )
                if not resolved_steps:
                    continue
                sessions_out.append({
                    "name": session_name,
                    "priority_rank": int(row.get("priority_rank") or 0),
                    "has_representative": any(step.is_session_representative for step in resolved_steps),
                    "is_entry_representative_session": False,
                    "steps": resolved_steps,
                })
            if sessions_out:
                profiles.append({
                    "profile": profile,
                    "label": PROFILE_DISPLAY_LABELS[profile],
                    "sessions": sessions_out,
                })

    default_selection = _pick_default_step(profiles, "style")
    multi_profile = len(profiles) > 1
    default_profile = default_selection["profile"] if default_selection else ""
    return {
        "category": "style",
        "project_name": project_name,
        "trigger": trigger,
        "description": description,
        "default_export_name": suggest_export_name(
            project_name, profile=default_profile, include_profile=multi_profile
        ),
        "default_selection": default_selection,
        "profiles": profiles,
    }


def serialize_export_options(inspection: dict) -> dict:
    return {
        "success": True,
        "category": inspection["category"],
        "project_name": inspection["project_name"],
        "trigger": inspection["trigger"],
        "description": inspection["description"],
        "default_export_name": inspection["default_export_name"],
        "default_selection": inspection["default_selection"],
        "profiles": [
            {
                "profile": group["profile"],
                "label": group["label"],
                "sessions": [
                    {
                        "name": session["name"],
                        "priority_rank": session["priority_rank"],
                        "has_representative": session["has_representative"],
                        "is_entry_representative_session": session["is_entry_representative_session"],
                        "steps": [step.public_dict() for step in session["steps"]],
                    }
                    for session in group["sessions"]
                ],
            }
            for group in inspection["profiles"]
        ],
    }


def resolve_selected_step(inspection: dict, body: dict) -> ResolvedLoraStep:
    default = inspection.get("default_selection")
    if not default:
        raise ValueError("내보낼 학습된 LoRA 파일이 없습니다.")
    req_profile = str(body.get("profile") or default["profile"]).strip().lower()
    req_session = str(body.get("session") or default["session"]).strip()
    req_step = str(body.get("step") or default["step"]).strip()

    for group in inspection["profiles"]:
        if group["profile"] != req_profile:
            continue
        for session in group["sessions"]:
            if session["name"] != req_session:
                continue
            for step in session["steps"]:
                if step.step_name == req_step:
                    return step
    raise ValueError("선택한 학습된 LoRA 파일을 찾을 수 없습니다. 목록을 새로고침해 주세요.")


def _normalize_export_trigger(value, fallback: str = "") -> str:
    if value is None:
        text = str(fallback or "").strip()
    elif isinstance(value, str):
        text = value.strip()
    else:
        raise ValueError("트리거 키워드는 문자열이어야 합니다.")
    if len(text) > MAX_EXPORT_TRIGGER_LENGTH:
        raise ValueError(f"트리거 키워드는 {MAX_EXPORT_TRIGGER_LENGTH}자 이하로 입력하세요.")
    return text


def _split_trigger_words(trigger_text: str) -> list[str]:
    if not trigger_text:
        return []
    return trigger_words(
        [part.strip() for part in re.split(r"[,\n]", trigger_text) if part.strip()]
    )


def _safetensors_extra_metadata(step: ResolvedLoraStep, export_stem: str, trigger_text: str) -> dict[str, str]:
    extra: dict[str, str] = {}
    if trigger_text:
        triggers = _split_trigger_words(trigger_text)
        extra["modelspec.trigger_phrase"] = trigger_text
        extra["trigger"] = trigger_text
        if triggers:
            extra["trainedWords"] = json.dumps(triggers, ensure_ascii=False)
    if export_stem:
        extra["modelspec.title"] = export_stem
    return extra


def _copy_stream_with_sha256(source: Path, writer) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    with source.open("rb") as reader:
        while chunk := reader.read(STREAM_CHUNK_SIZE):
            writer.write(chunk)
            digest.update(chunk)
            total += len(chunk)
    return total, digest.hexdigest()


def _stream_safetensors_with_metadata(
    source: Path,
    writer,
    extra_metadata: dict[str, str],
    *,
    fallback_base_model: str = "",
    compute_sha256: bool = True,
) -> tuple[int, str]:
    """Stream a safetensors file while injecting string entries into __metadata__."""
    if not extra_metadata:
        if compute_sha256:
            return _copy_stream_with_sha256(source, writer)
        total = 0
        with source.open("rb") as reader:
            while chunk := reader.read(STREAM_CHUNK_SIZE):
                writer.write(chunk)
                total += len(chunk)
        return total, ""

    digest = hashlib.sha256() if compute_sha256 else None
    total = 0

    def emit(data: bytes) -> None:
        nonlocal total
        writer.write(data)
        if digest is not None:
            digest.update(data)
        total += len(data)

    with source.open("rb") as reader:
        file_size = os.fstat(reader.fileno()).st_size
        length_bytes = reader.read(8)
        rewritten = False
        if len(length_bytes) == 8:
            header_len = int.from_bytes(length_bytes, "little")
            if 0 < header_len <= min(MAX_SAFETENSORS_HEADER_BYTES, max(0, file_size - 8)):
                raw_header = reader.read(header_len)
                if len(raw_header) == header_len:
                    try:
                        header = json.loads(raw_header.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError):
                        header = None
                    if isinstance(header, dict):
                        existing_meta = header.get("__metadata__")
                        merged_meta: dict[str, str] = {}
                        if isinstance(existing_meta, dict):
                            for key, val in existing_meta.items():
                                if isinstance(key, str) and isinstance(val, str):
                                    merged_meta[key] = val
                        if fallback_base_model and not any(
                            merged_meta.get(key)
                            for key in ("base_model", "baseModel", "ss_base_model_version", "modelspec.architecture")
                        ):
                            merged_meta["base_model"] = fallback_base_model
                        for key, val in extra_metadata.items():
                            merged_meta[str(key)] = str(val)
                        updated_header = dict(header)
                        updated_header["__metadata__"] = merged_meta
                        encoded = json.dumps(
                            updated_header, ensure_ascii=False, separators=(",", ":")
                        ).encode("utf-8")
                        pad = (-len(encoded)) % 8
                        if pad:
                            encoded += b" " * pad
                        emit(len(encoded).to_bytes(8, "little"))
                        emit(encoded)
                        rewritten = True
        if not rewritten:
            reader.seek(0)
        while chunk := reader.read(STREAM_CHUNK_SIZE):
            emit(chunk)
    return total, (digest.hexdigest() if digest is not None else "")


def write_lora_export_safetensors(
    step: ResolvedLoraStep,
    destination: Path,
    *,
    export_stem: str,
    trigger_text: str,
) -> dict:
    """Write a temporary safetensors copy with trigger metadata embedded in its header."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".safetensors.part")
    extra_metadata = _safetensors_extra_metadata(step, export_stem, trigger_text)
    try:
        with temporary.open("wb") as writer:
            written_size, sha256 = _stream_safetensors_with_metadata(
                step.safetensors_path,
                writer,
                extra_metadata,
                fallback_base_model=step.profile_label,
                compute_sha256=False,
            )
        os.replace(temporary, destination)
        return {"size": written_size, "sha256": sha256}
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_lora_export_zip(
    step: ResolvedLoraStep,
    destination: Path,
    *,
    export_stem: str,
    include_preview: bool,
    include_all_previews: bool,
    include_metadata: bool,
    include_config: bool,
    thumbnail_id: str = "",
    trigger_text: str | None = None,
) -> dict:
    """Package the selected trained LoRA and optional sidecars into a ZIP archive."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".zip.part")
    included_files: list[str] = []
    effective_trigger = _normalize_export_trigger(trigger_text, fallback=step.trigger)

    chosen_thumbnail: ResolvedThumbnailOption | None = None
    if include_preview and step.thumbnails:
        if thumbnail_id:
            chosen_thumbnail = next((item for item in step.thumbnails if item.id == thumbnail_id), None)
            if chosen_thumbnail is None:
                raise ValueError("선택한 썸네일 이미지를 찾을 수 없습니다.")
        else:
            chosen_thumbnail = step.thumbnails[0]

    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            def write_file(archive_name: str, source: Path, *, compute_sha256: bool = False) -> tuple[int, str]:
                compress_type = (
                    zipfile.ZIP_STORED
                    if source.suffix.lower() in UNCOMPRESSED_ZIP_EXTENSIONS
                    else zipfile.ZIP_DEFLATED
                )
                info = zipfile.ZipInfo.from_file(source, arcname=archive_name)
                info.compress_type = compress_type
                with archive.open(info, "w", force_zip64=True) as writer:
                    if compute_sha256:
                        result = _copy_stream_with_sha256(source, writer)
                    else:
                        total = 0
                        with source.open("rb") as reader:
                            while chunk := reader.read(STREAM_CHUNK_SIZE):
                                writer.write(chunk)
                                total += len(chunk)
                        result = (total, "")
                included_files.append(archive_name)
                return result

            safetensors_name = f"{export_stem}.safetensors"
            extra_metadata = _safetensors_extra_metadata(step, export_stem, effective_trigger)
            st_info = zipfile.ZipInfo.from_file(step.safetensors_path, arcname=safetensors_name)
            st_info.compress_type = zipfile.ZIP_STORED
            with archive.open(st_info, "w", force_zip64=True) as writer:
                written_size, sha256 = _stream_safetensors_with_metadata(
                    step.safetensors_path,
                    writer,
                    extra_metadata,
                    fallback_base_model=step.profile_label,
                    compute_sha256=True,
                )
            included_files.append(safetensors_name)

            preview_archive_name = ""
            if include_preview and chosen_thumbnail is not None:
                ext = chosen_thumbnail.path.suffix.lower() or ".jpg"
                preview_archive_name = f"{export_stem}.preview{ext}"
                write_file(preview_archive_name, chosen_thumbnail.path)
                if include_all_previews and step.preview_files:
                    extra_index = 1
                    for filename, preview_path, _ in step.preview_files:
                        if chosen_thumbnail.source == "trained" and filename == chosen_thumbnail.filename:
                            continue
                        extra_ext = preview_path.suffix.lower() or ".jpg"
                        write_file(
                            f"{export_stem}_previews/{export_stem}_{extra_index:02d}{extra_ext}",
                            preview_path,
                        )
                        extra_index += 1

            if include_config and step.config_format and step.config_filename:
                config_result = read_lora_checkpoint_config(str(step.session_dir), step.step_name)
                if config_result.get("success") and isinstance(config_result.get("content"), str):
                    cfg_ext = "json" if config_result.get("format") == "json" else "toml"
                    cfg_name = f"{export_stem}_training_config.{cfg_ext}"
                    info = zipfile.ZipInfo(cfg_name)
                    info.compress_type = zipfile.ZIP_DEFLATED
                    archive.writestr(info, config_result["content"].encode("utf-8"))
                    included_files.append(cfg_name)

            if include_metadata:
                triggers = _split_trigger_words(effective_trigger)
                metadata = {
                    "file_name": export_stem,
                    "model_name": step.project_name,
                    "base_model": step.profile_label,
                    "trainedWords": triggers,
                    "trigger": effective_trigger,
                    "modelDescription": step.description,
                    "size": written_size,
                    "sha256": sha256,
                    "hash_status": "completed",
                    "from_civitai": False,
                    "tags": [],
                    "source": "comfy-workshop",
                    "workshop_export": {
                        "category": step.category,
                        "project_name": step.project_name,
                        "profile": step.profile,
                        "session": step.session,
                        "step_name": step.step_name,
                        "step": step.step_number,
                        "is_final": step.is_final,
                        "avr_loss": step.avr_loss,
                        "loss": step.loss,
                        "exported_at": datetime.now(timezone.utc).isoformat(),
                    },
                }
                if preview_archive_name:
                    metadata["preview_file"] = preview_archive_name
                meta_name = f"{export_stem}.metadata.json"
                info = zipfile.ZipInfo(meta_name)
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"))
                included_files.append(meta_name)

        os.replace(temporary, destination)
        return {
            "files": included_files,
            "size": destination.stat().st_size,
            "sha256": sha256,
        }
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


class InternalLoraExportManager:
    """Tracks short-lived export download tokens and cleans up temporary ZIPs."""

    def __init__(self, project_root: Path = SOURCE_DIR):
        self.project_root = Path(project_root).resolve()
        self._lock = threading.Lock()
        self._exports: dict[str, dict] = {}

    def _export_dir(self) -> Path:
        target = runtime_temp_root(self.project_root) / "internal-lora-export"
        target.mkdir(parents=True, exist_ok=True)
        return target

    def sweep(self) -> None:
        cutoff = time.monotonic() - EXPORT_TTL_SECONDS
        expired: list[Path] = []
        with self._lock:
            for download_id, entry in list(self._exports.items()):
                if entry["created_at"] < cutoff:
                    self._exports.pop(download_id, None)
                    if entry.get("owned"):
                        expired.append(entry["path"])
        for path in expired:
            path.unlink(missing_ok=True)

    def clear_all(self) -> None:
        with self._lock:
            owned_paths = [entry["path"] for entry in self._exports.values() if entry.get("owned")]
            self._exports.clear()
        for path in owned_paths:
            path.unlink(missing_ok=True)

    def create_temp_path(self, suffix: str = ".zip") -> tuple[str, Path]:
        self.sweep()
        download_id = secrets.token_urlsafe(18)
        return download_id, self._export_dir() / f"{download_id}{suffix}"

    def create_zip_path(self) -> tuple[str, Path]:
        return self.create_temp_path(".zip")

    def register_download(
        self,
        *,
        download_id: str | None = None,
        path: Path,
        filename: str,
        content_type: str,
        allowed_root: Path,
        owned: bool,
    ) -> str:
        self.sweep()
        token = download_id or secrets.token_urlsafe(18)
        with self._lock:
            self._exports[token] = {
                "path": path.resolve(),
                "filename": filename,
                "content_type": content_type,
                "allowed_root": allowed_root.resolve(),
                "owned": owned,
                "created_at": time.monotonic(),
            }
        return token

    def get_download(self, download_id: str) -> dict | None:
        self.sweep()
        with self._lock:
            entry = self._exports.get(download_id)
            if entry is None:
                return None
            path: Path = entry["path"]
            allowed_root: Path = entry["allowed_root"]
            if (
                not path.is_file()
                or _is_link_or_junction(path)
                or not path.resolve().is_relative_to(allowed_root)
            ):
                self._exports.pop(download_id, None)
                return None
            entry["created_at"] = time.monotonic()
            return dict(entry)


def register_internal_lora_export(server, project_root: Path = SOURCE_DIR) -> InternalLoraExportManager:
    """Register internal LoRA export endpoints on the internal-lora worker application."""
    manager = InternalLoraExportManager(project_root)

    async def handle_options(request: web.Request) -> web.Response:
        try:
            body = await request.json()
            config = server.load_config()
            inspection = await asyncio.to_thread(inspect_internal_lora_export, config, body)
            return web.json_response(
                serialize_export_options(inspection),
                headers={"Cache-Control": "no-store"},
            )
        except (ValueError, TypeError, OSError) as exc:
            return web.json_response({"success": False, "error": str(exc)}, status=400)
        except Exception:
            traceback.print_exc()
            return web.json_response(
                {"success": False, "error": "익스포트할 LoRA 목록을 불러오지 못했습니다."}, status=500
            )

    async def handle_prepare(request: web.Request) -> web.Response:
        temp_path: Path | None = None
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("익스포트 요청 형식을 확인하세요.")
            export_format = str(body.get("format") or "zip").strip().lower()
            if export_format not in {"zip", "safetensors"}:
                raise ValueError("지원하지 않는 익스포트 형식입니다.")

            config = server.load_config()
            inspection = await asyncio.to_thread(inspect_internal_lora_export, config, body)
            step = resolve_selected_step(inspection, body)
            raw_name = body.get("export_name")
            export_stem = (
                validate_export_name(raw_name)
                if raw_name is not None and str(raw_name).strip() != ""
                else inspection["default_export_name"]
            )
            trigger_text = _normalize_export_trigger(body.get("trigger"), fallback=step.trigger)

            if export_format == "safetensors":
                filename = f"{export_stem}.safetensors"
                if trigger_text:
                    download_id, temp_path = manager.create_temp_path(".safetensors")
                    written = await asyncio.to_thread(
                        write_lora_export_safetensors,
                        step,
                        temp_path,
                        export_stem=export_stem,
                        trigger_text=trigger_text,
                    )
                    manager.register_download(
                        download_id=download_id,
                        path=temp_path,
                        filename=filename,
                        content_type="application/octet-stream",
                        allowed_root=temp_path.parent,
                        owned=True,
                    )
                    size = written["size"]
                else:
                    download_id = manager.register_download(
                        path=step.safetensors_path,
                        filename=filename,
                        content_type="application/octet-stream",
                        allowed_root=step.allowed_root,
                        owned=False,
                    )
                    size = step.safetensors_size
                return web.json_response(
                    {
                        "success": True,
                        "download_id": download_id,
                        "filename": filename,
                        "size": size,
                        "format": "safetensors",
                        "files": [filename],
                    },
                    headers={"Cache-Control": "no-store"},
                )

            include_preview = bool(body.get("include_preview", True))
            include_all_previews = include_preview and bool(body.get("include_all_previews", False))
            include_metadata = bool(body.get("include_metadata", True))
            include_config = bool(body.get("include_config", False))
            thumbnail_id = str(body.get("thumbnail_id") or "").strip()

            download_id, temp_path = manager.create_zip_path()
            written = await asyncio.to_thread(
                write_lora_export_zip,
                step,
                temp_path,
                export_stem=export_stem,
                include_preview=include_preview,
                include_all_previews=include_all_previews,
                include_metadata=include_metadata,
                include_config=include_config,
                thumbnail_id=thumbnail_id,
                trigger_text=trigger_text,
            )
            filename = f"{export_stem}.zip"
            manager.register_download(
                download_id=download_id,
                path=temp_path,
                filename=filename,
                content_type="application/zip",
                allowed_root=temp_path.parent,
                owned=True,
            )
            return web.json_response(
                {
                    "success": True,
                    "download_id": download_id,
                    "filename": filename,
                    "size": written["size"],
                    "format": "zip",
                    "files": written["files"],
                },
                headers={"Cache-Control": "no-store"},
            )
        except (ValueError, TypeError, OSError) as exc:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            return web.json_response({"success": False, "error": str(exc)}, status=400)
        except Exception:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            traceback.print_exc()
            return web.json_response(
                {"success": False, "error": "LoRA 익스포트 파일을 준비하지 못했습니다."}, status=500
            )

    async def handle_download(request: web.Request) -> web.StreamResponse:
        download_id = str(request.match_info.get("download_id") or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", download_id):
            return web.json_response({"success": False, "error": "다운로드 요청을 확인하세요."}, status=400)
        entry = manager.get_download(download_id)
        if entry is None:
            return web.json_response(
                {"success": False, "error": "다운로드할 익스포트 파일이 만료되었거나 없습니다. 다시 생성하세요."},
                status=404,
            )
        return web.FileResponse(
            entry["path"],
            headers={
                "Content-Type": entry["content_type"],
                "Content-Disposition": _content_disposition_header(entry["filename"]),
                "Cache-Control": "no-store",
            },
        )

    async def on_shutdown(_app: web.Application) -> None:
        manager.clear_all()

    server.app.router.add_post("/api/internal-lora/export/options", handle_options)
    server.app.router.add_post("/api/internal-lora/export/prepare", handle_prepare)
    server.app.router.add_get("/api/internal-lora/export/download/{download_id}", handle_download)
    server.app.on_shutdown.append(on_shutdown)
    return manager
