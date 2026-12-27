"""
AssetMode - 에셋 생성 모드

외모/복장/표정 프리셋은 전역 관리, 캐릭터는 기본값과 적용값을 보관.
"""

from app_paths import data_root
from preset_catalog import load_builtin_presets, preset_catalog_only, resolve_preset_tags
from preset_groups import PRESET_GROUP_FILENAME, default_preset_groups_document, load_preset_groups
from json_store import write_json_atomic
from workflow_cache import copy_workflow_to_cache
from asset_character_presets import AssetCharacterPresets
from pathlib import Path

import asyncio
import json
import os
import copy
import filecmp
import time
import uuid
import hashlib
import shutil
import traceback
import re
import threading
import unicodedata
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait as wait_futures
from typing import Optional, Callable, Awaitable
import workflow_profiles


# ─── 상수 ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSET_DATA_DIR = os.path.join(data_root(BASE_DIR), "asset_data")
ASSET_DIR = os.path.join(data_root(BASE_DIR), "asset")
AUTOMATCH_DEFAULT_OUTFIT_DIR = "_automatch_defaults"
# 캐릭터 메이커 작업공간: 서버 재시작에도 살아있는 단일 영속 세션.
# 프로젝트 루트 안의 안정 디렉터리를 사용하며 .gitignore로 배포에서 제외한다.
CHARACTER_MAKER_TEMP_DIR = os.path.join(data_root(BASE_DIR), "character_maker_data")
os.makedirs(CHARACTER_MAKER_TEMP_DIR, exist_ok=True)
EMOTION_PRESET_STUDIO_DIR = os.path.join(data_root(BASE_DIR), "asset_emotion_preset_studio")
# 캐릭터 메이커 단일 영속 세션 식별자. character_maker_mode.SINGLE_SESSION_ID 와
# 동일한 값이어야 한다(순환 import 회피를 위해 이쪽에 리터럴로 정의).
CHARACTER_MAKER_SINGLE_SESSION_ID = "default"
TAGS_FILE = os.path.join(ASSET_DATA_DIR, "tags.json")
HIDDEN_TAGS_FILE = os.path.join(ASSET_DATA_DIR, "hidden_tags.json")
NAME_MAPPING_FILE = os.path.join(ASSET_DATA_DIR, "name_mapping.json")
NAME_MAPPING_BACKUP_DIR = os.path.join(data_root(BASE_DIR), "backups")
EXPORT_VIDEO_SESSION_DIR = os.path.join(ASSET_DATA_DIR, "export_video_sessions")
EXPORT_VIDEO_SESSION_TTL_SECONDS = 24 * 60 * 60

EXPORT_NAMING_BLOCKS = ("character", "outfit", "expression")
ASSET_MEDIA_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".avif")
ASSET_ANIMATION_EXTENSIONS = (".webp", ".avif")
_UNCOMPRESSED_ZIP_EXTENSIONS = {
    ".webp", ".png", ".jpg", ".jpeg", ".avif", ".gif",
    ".webm", ".mp4", ".mov", ".m4v", ".zip",
}
EXPORT_CONVERSION_MAX_WORKERS = max(1, min(8, os.cpu_count() or 1))
_INVALID_EXPORT_TOKEN_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def character_output_labels(character_entry: dict) -> dict[str, str]:
    """Folder labels normal generation uses for a saved character.

    Mirrors loadAssetCharacterSettings + assetOutputLabels in settings_ui/src/asset.ts:
    applied values win over the top-level preset name, and a blank label becomes "기본".
    """
    settings = character_entry.get("settings")
    values = settings.get("values") if isinstance(settings, dict) else None
    source = {**character_entry, **(values if isinstance(values, dict) else {})}
    return {
        key: source[key] if isinstance(source.get(key), str) and source[key].strip() else "기본"
        for key in ("appearance", "outfit")
    }


class AssetExportCancelledError(Exception):
    """Raised when an in-progress asset ZIP export is cancelled."""
_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

# {absolute_path: (mtime_ns, size, is_animated)}. 에셋 LV1/LV2를 다시 열 때
# 모든 WebP/AVIF를 Pillow로 반복 디코딩하지 않도록 파일 상태와 함께 캐시한다.
_ASSET_ANIMATION_CACHE: dict[str, tuple[int, int, bool]] = {}

# 프리셋매니징 대상 카테고리
PRESET_MGMT_CATEGORIES = [
    "appearances", "outfits", "expressions",
    "quality_presets", "composition_presets",
    "negative_presets", "character_negative_presets",
    "artist_presets", "background_presets", "natural_language_presets",
]
# 숨김 관리에서는 일반 프리셋 외에 캐릭터 정의도 활성/숨김 간 이동할 수 있다.
# 캐릭터는 일반 태그 프리셋 편집기와 데이터 구조가 다르므로 생성/수정 대상인
# PRESET_MGMT_CATEGORIES에는 넣지 않고 가시성 대상만 별도로 확장한다.
PRESET_VISIBILITY_CATEGORIES = [*PRESET_MGMT_CATEGORIES, "characters"]
CURRENT_MODE_WORK_DIR = os.path.join(data_root(BASE_DIR), "current_mode_workflow")
MODE_WORKFLOW_DIR = os.path.join(data_root(BASE_DIR), "mode_workflow")
ASSET_WORKFLOW_PREPARE_LOCK = asyncio.Lock()

DEFAULT_POSE_DATA = {
    "people": [
        {
            "pose_keypoints_2d": [
                381.10, 379.86, 1,
                413.21, 506.58, 1,
                223.64, 436.41, 1,
                55.33, 624.12, 1,
                64.77, 454.24, 1,
                579.09, 575.30, 1,
                362.22, 935.42, 1,
                331.06, 972.15, 1,
                196.97, 797.67, 1,
                264.96, 1013.47, 1,
                257.41, 1024.49, 1,
                350.89, 820.63, 1,
                419.82, 1011.63, 1,
                419.82, 1024.49, 1,
                315.95, 343.13, 1,
                462.31, 294.46, 1,
                263.07, 365.17, 1,
                546.35, 301.80, 1,
            ]
        }
    ],
    "canvas_height": 1024,
    "canvas_width": 700,
}

DEFAULT_TAGS = {
    "appearances": {},
    "outfits": {},
    "expressions": {},
    "characters": {},
    "quality_presets": {},
    "composition_presets": {},
    "negative_presets": {},
    "character_negative_presets": {},
    "artist_presets": {},          # { "name": ["tag1", "tag2"] }
    "background_presets": {},
    "natural_language_presets": {},  # { "name": "긴 텍스트" }
}


# ─── 프리셋 추적 병렬화 (I/O 바운드 → 스레드풀) ───────────────────────
def _trace_worker_count() -> int:
    """스레드풀 워커 수. 시스템 여유 확보를 위해 cpu-2 기반, 최소 2, 상한 16."""
    cpu = os.cpu_count() or 4
    base = max(2, cpu - 2)
    return min(16, base * 2)


_trace_executor: Optional[ThreadPoolExecutor] = None


def _get_trace_executor() -> ThreadPoolExecutor:
    """프리셋 추적 전용 공유 스레드풀(지연 생성, 재사용)."""
    global _trace_executor
    if _trace_executor is None:
        _trace_executor = ThreadPoolExecutor(
            max_workers=_trace_worker_count(), thread_name_prefix="preset-trace"
        )
    return _trace_executor


# 카테고리 → prompt_data 필드 매핑 (필드값 일치 후 태그 카운트)
_TRACE_FIELD_MAP = {
    "appearances": "appearance",
    "outfits": "outfit",
    "expressions": "expression",
}


def _collect_prompt_files(asset_dir: str = ASSET_DIR) -> list:
    """asset/ 트리의 모든 *_prompt.json 을 (char, outfit, expr, expr_dir, fname, path) 튜플로 수집.
    순회 1회만 수행하여 total 카운트/스캔 중복 순회를 제거한다."""
    files = []
    if not os.path.isdir(asset_dir):
        return files
    for char_name in os.listdir(asset_dir):
        char_dir = os.path.join(asset_dir, char_name)
        if not os.path.isdir(char_dir):
            continue
        for outfit_name in os.listdir(char_dir):
            outfit_dir = os.path.join(char_dir, outfit_name)
            if not os.path.isdir(outfit_dir):
                continue
            for expr_name in os.listdir(outfit_dir):
                expr_dir = os.path.join(outfit_dir, expr_name)
                if not os.path.isdir(expr_dir):
                    continue
                for fname in os.listdir(expr_dir):
                    if fname.endswith("_prompt.json"):
                        files.append((
                            char_name, outfit_name, expr_name,
                            expr_dir, fname, os.path.join(expr_dir, fname),
                        ))
    return files


def _match_one_prompt(args) -> Optional[dict]:
    """프롬프트 파일 1개를 읽어 프리셋 매칭. 스레드 안전(공유 가변 상태 없음, 읽기 전용).
    인자: (prompt_path, category, name, preset_tags, char_name, outfit_name, expr_name, expr_dir, fname)
    반환: 매치 시 dict(positive/negative/_prompt_data 포함 슈퍼셋), 미매치·실패 시 None."""
    (prompt_path, category, name, preset_tags,
     char_name, outfit_name, expr_name, expr_dir, fname) = args
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            prompt_data = json.load(f)
    except Exception as e:
        print(f"[ASSET_MODE] trace: {prompt_path} 읽기 실패: {e}")
        return None

    match_count = 0
    if category in _TRACE_FIELD_MAP:
        field = _TRACE_FIELD_MAP[category]
        if prompt_data.get(field) == name:
            positive = prompt_data.get("positive", "")
            match_count = sum(1 for tag in preset_tags if tag and tag.lower() in positive.lower())
            if match_count == 0:
                match_count = 1
    elif category in ("quality_presets", "composition_presets", "artist_presets", "background_presets"):
        positive = prompt_data.get("positive", "")
        match_count = sum(1 for tag in preset_tags if tag and tag.lower() in positive.lower())
    elif category in ("negative_presets", "character_negative_presets"):
        negative = prompt_data.get("negative", "")
        match_count = sum(1 for tag in preset_tags if tag and tag.lower() in negative.lower())
    elif category == "natural_language_presets":
        positive = prompt_data.get("positive", "")
        nl_text = preset_tags[0] if preset_tags else ""
        if nl_text and nl_text.lower() in positive.lower():
            match_count = 1

    if match_count <= 0:
        return None

    img_file = fname.replace("_prompt.json", "")
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        if os.path.isfile(os.path.join(expr_dir, img_file + ext)):
            img_file = img_file + ext
            break
    else:
        img_file = fname

    return {
        "character": prompt_data.get("character", char_name),
        "outfit": prompt_data.get("outfit", outfit_name),
        "expression": prompt_data.get("expression", expr_name),
        "image_file": img_file,
        "match_count": match_count,
        "positive": prompt_data.get("positive", ""),
        "negative": prompt_data.get("negative", ""),
        "_prompt_data": prompt_data,  # 내부용: 동기 경로만 사용
    }


def _split_chunks(seq, n):
    """seq를 n개 청크로 분할(균등). n > len(seq) 이면 빈 청크 없이 분배."""
    n = max(1, min(n, len(seq))) if seq else 1
    k, m = divmod(len(seq), n)
    out = []
    start = 0
    for i in range(n):
        size = k + (1 if i < m else 0)
        out.append(seq[start:start + size])
        start += size
    return out


def _match_chunk(file_args) -> list:
    """한 청크(파일 인자 리스트)를 순차 스캔해 매치 결과 리스트 반환.
    청크 단위로 future를 만들어 10k future 제출 오버헤드를 회피한다.
    웜 캐시에서 순차와 동급, 콜드 캐시에서 스레드풀 I/O 병렬 이득 유지."""
    out = []
    for a in file_args:
        m = _match_one_prompt(a)
        if m is not None:
            out.append(m)
    return out


class AssetMode:
    """에셋 생성 모드 매니저"""

    def __init__(
        self,
        *,
        asset_dir: Optional[str] = None,
        asset_data_dir: Optional[str] = None,
        tags_file: Optional[str] = None,
        hidden_tags_file: Optional[str] = None,
        name_mapping_file: Optional[str] = None,
        character_presets=None,
        sync_lora_manage: bool = True,
        asset_workspace: str = "asset",
        entity_labels: Optional[dict[str, str]] = None,
    ):
        self._asset_dir = asset_dir
        self._asset_data_dir = asset_data_dir
        self._tags_file = tags_file
        self._hidden_tags_file = hidden_tags_file
        self._name_mapping_file = name_mapping_file
        self.sync_lora_manage = sync_lora_manage
        self.asset_workspace = asset_workspace
        self._entity_labels = {
            "entity": "캐릭터",
            "level2": "복장",
            "level3": "표정",
            **(entity_labels or {}),
        }
        self.enabled: bool = False
        self.workflow_source_path: str = ""
        self.anima_workflow_source_path: str = ""
        self.anima_only_workflow_source_path: str = ""
        self.moss_workflow_source_path: str = ""
        self.workflow_type: str = workflow_profiles.ASSET_ILXL
        self._asset_api_workflow: Optional[dict] = None
        self._asset_hash: str = ""
        self._tags: dict = copy.deepcopy(DEFAULT_TAGS)
        self._tags_loaded: bool = False
        self.character_presets = character_presets if character_presets is not None else AssetCharacterPresets(self.tags_file)
        self._tags_file_stamp = None
        self._is_generating: bool = False
        self._lock = asyncio.Lock()
        self._export_video_session_lock = threading.RLock()
        self._save_generated_workflow_cache: bool = True

        # 콜백
        self.mode_log_func: Optional[Callable] = None
        self.notify_frontend_func: Optional[Callable] = None
        self.convert_workflow_func: Optional[Callable] = None
        self.compute_hash_func: Optional[Callable] = None
        self.submit_workflow_func: Optional[Callable] = None
        self.build_prompt_with_workflow_func: Optional[Callable] = None
        self.upload_reference_image_func: Optional[Callable] = None

    @property
    def asset_dir(self) -> str:
        return self._asset_dir if self._asset_dir is not None else ASSET_DIR

    @property
    def asset_data_dir(self) -> str:
        return self._asset_data_dir if self._asset_data_dir is not None else ASSET_DATA_DIR

    @property
    def tags_file(self) -> str:
        return self._tags_file if self._tags_file is not None else TAGS_FILE

    @property
    def hidden_tags_file(self) -> str:
        return self._hidden_tags_file if self._hidden_tags_file is not None else HIDDEN_TAGS_FILE

    @property
    def name_mapping_file(self) -> str:
        return self._name_mapping_file if self._name_mapping_file is not None else NAME_MAPPING_FILE

    @property
    def preset_groups_file(self) -> str:
        return os.path.join(os.path.dirname(self.tags_file), PRESET_GROUP_FILENAME)

    def fork_for_execution(self) -> "AssetMode":
        """병렬 큐 레인에서 사용할 작업별 실행 상태를 만든다.

        태그와 콜백은 읽기 전용으로 공유하고, 워크플로우 선택 상태와 생성 잠금은
        복사본에 격리한다. 준비 캐시는 공통 잠금 아래에서만 갱신한다.
        """

        worker = copy.copy(self)
        worker._lock = asyncio.Lock()
        worker._asset_api_workflow = copy.deepcopy(self._asset_api_workflow)
        worker._save_generated_workflow_cache = False
        return worker

    def _log(self, action: str, data: dict = None):
        if self.mode_log_func:
            self.mode_log_func("asset_mode", action, data)

    # ─── 태그 로드 / 마이그레이션 ──────────────────────────
    def load_tags(self):
        os.makedirs(self.asset_data_dir, exist_ok=True)
        if os.path.isfile(self.tags_file):
            try:
                with open(self.tags_file, "r", encoding="utf-8") as f:
                    stored_tags = json.load(f)
                self._tags = preset_catalog_only(stored_tags)
                self._migrate_if_needed()
                for k, v in DEFAULT_TAGS.items():
                    if k not in self._tags:
                        self._tags[k] = copy.deepcopy(v)
                self._tags_loaded = True
                if stored_tags.keys() != self._tags.keys():
                    self.save_tags()
                self._log("tags_loaded", {"characters": len(self._tags.get("characters", {}))})
            except Exception as e:
                self._log("tags_load_error", {"error": str(e)})
                self._tags = copy.deepcopy(DEFAULT_TAGS)
                self._tags_loaded = True
        else:
            self._tags = copy.deepcopy(DEFAULT_TAGS)
            self._tags_loaded = True
        self._tags_file_stamp = self._current_tags_file_stamp()
        if "업로드이미지" in self._tags.get("characters", {}):
            self.ensure_upload_character()

    def _current_tags_file_stamp(self):
        stamps = []
        for path in (self.tags_file, self.preset_groups_file):
            try:
                stat = os.stat(path)
                stamps.append((stat.st_mtime_ns, stat.st_size))
            except FileNotFoundError:
                stamps.append(None)
        return tuple(stamps)

    def _migrate_if_needed(self):
        """옛날 구조(캐릭터 하위 appearance/outfits/expressions 딕셔너리) → 새 구조로 변환."""
        chars = self._tags.get("characters", {})
        if not chars:
            return
        first_char = next(iter(chars.values()), None)
        if not isinstance(first_char, dict):
            return
        # 옛날 형식: {"appearance": {"name": [tags]}, "outfits": {...}, "expressions": {...}}
        if "appearance" in first_char and isinstance(first_char["appearance"], dict):
            g_apps = self._tags.setdefault("appearances", {})
            g_outs = self._tags.setdefault("outfits", {})
            g_exprs = self._tags.setdefault("expressions", {})
            for char_name, char_data in list(chars.items()):
                for n, t in char_data.get("appearance", {}).items():
                    if n not in g_apps:
                        g_apps[n] = list(t)
                for n, t in char_data.get("outfits", {}).items():
                    if n not in g_outs:
                        g_outs[n] = list(t)
                for n, t in char_data.get("expressions", {}).items():
                    if n not in g_exprs:
                        g_exprs[n] = list(t)
                chars[char_name] = {
                    "appearance": next(iter(char_data.get("appearance", {})), ""),
                    "outfit": next(iter(char_data.get("outfits", {})), ""),
                    "expression": next(iter(char_data.get("expressions", {})), ""),
                }
            for key in ["appearance_presets", "outfit_presets", "expression_presets"]:
                self._tags.pop(key, None)
            self.save_tags()
            self._log("tags_migrated", {})

    def save_tags(self):
        if not self._tags_loaded:
            print("[ASSET_MODE] WARNING: save_tags() called before load_tags(). Skipping to prevent data loss.")
            return
        self._tags = preset_catalog_only(self._tags)
        write_json_atomic(Path(self.tags_file), self._tags)
        self._tags_file_stamp = self._current_tags_file_stamp()

    def get_local_tags(self) -> dict:
        if self._tags_loaded and self._tags_file_stamp != self._current_tags_file_stamp():
            self.load_tags()
        return copy.deepcopy(preset_catalog_only(self._tags))

    def get_tags(self) -> dict:
        tags = self.get_local_tags()
        scopes = {}
        builtin = load_builtin_presets()
        builtin["characters"] = self.character_presets.builtin()
        for category in set(builtin) | set(tags):
            presets, local = builtin.get(category, {}), tags.get(category, {})
            scopes[category] = {**dict.fromkeys(presets, "builtin"), **dict.fromkeys(local, "local")}
            tags[category] = {**presets, **local}
        try:
            groups_doc = load_preset_groups(Path(self.tags_file).parent)
        except (ValueError, OSError):
            groups_doc = default_preset_groups_document()
        filtered_assignments = {}
        for category, mapping in groups_doc.get("assignments", {}).items():
            local_keys = {name for name, scope in scopes.get(category, {}).items() if scope == "local"}
            kept = {name: group for name, group in mapping.items() if name in local_keys}
            if kept:
                filtered_assignments[category] = kept
        tags["preset_scopes"] = scopes
        tags["preset_groups"] = filtered_assignments
        tags["custom_preset_groups"] = list(groups_doc.get("groups", []))
        return tags

    # ─── 전역 외모 관리 ──────────────────────────────────
    def list_appearances(self) -> list[str]:
        return list(self.get_tags().get("appearances", {}).keys())

    def add_appearance(self, name: str) -> dict:
        if not name.strip():
            return {"success": False, "error": "빈 이름"}
        apps = self._tags.setdefault("appearances", {})
        if name in apps:
            return {"success": False, "error": "이미 존재하는 외모"}
        apps[name] = [""]
        self.save_tags()
        return {"success": True}

    def remove_appearance(self, name: str) -> dict:
        apps = self._tags.get("appearances", {})
        if name not in apps:
            return {"success": False, "error": "존재하지 않는 외모"}
        del apps[name]
        self.save_tags()
        return {"success": True}

    def duplicate_appearance(self, name: str, new_name: str) -> dict:
        apps = self._tags.get("appearances", {})
        if name not in apps:
            return {"success": False, "error": "원본 외모가 존재하지 않음"}
        if not new_name.strip():
            return {"success": False, "error": "빈 이름"}
        if new_name in apps:
            return {"success": False, "error": "이미 존재하는 외모명"}
        apps[new_name] = list(apps[name])
        self.save_tags()
        return {"success": True}

    def add_appearance_tag(self, name: str, value: str) -> dict:
        apps = self._tags.get("appearances", {})
        if name not in apps:
            return {"success": False, "error": "존재하지 않는 외모"}
        if value.strip() in [t.strip() for t in apps[name]]:
            return {"success": False, "error": "이미 존재하는 태그"}
        apps[name].append(value)
        self.save_tags()
        return {"success": True}

    def remove_appearance_tag(self, name: str, index: int) -> dict:
        apps = self._tags.get("appearances", {})
        if name not in apps:
            return {"success": False, "error": "존재하지 않는 외모"}
        tags = apps[name]
        if index < 0 or index >= len(tags):
            return {"success": False, "error": "잘못된 인덱스"}
        tags.pop(index)
        self.save_tags()
        return {"success": True}

    # ─── 전역 복장 관리 ──────────────────────────────────
    def list_outfits(self) -> list[str]:
        return list(self.get_tags().get("outfits", {}).keys())

    def add_outfit(self, name: str) -> dict:
        if not name.strip():
            return {"success": False, "error": "빈 이름"}
        outs = self._tags.setdefault("outfits", {})
        if name in outs:
            return {"success": False, "error": "이미 존재하는 복장"}
        outs[name] = [""]
        self.save_tags()
        return {"success": True}

    def remove_outfit(self, name: str) -> dict:
        outs = self._tags.get("outfits", {})
        if name not in outs:
            return {"success": False, "error": "존재하지 않는 복장"}
        del outs[name]
        self.save_tags()
        return {"success": True}

    def add_outfit_tag(self, name: str, value: str) -> dict:
        outs = self._tags.get("outfits", {})
        if name not in outs:
            return {"success": False, "error": "존재하지 않는 복장"}
        if value.strip() in [t.strip() for t in outs[name]]:
            return {"success": False, "error": "이미 존재하는 태그"}
        outs[name].append(value)
        self.save_tags()
        return {"success": True}

    def remove_outfit_tag(self, name: str, index: int) -> dict:
        outs = self._tags.get("outfits", {})
        if name not in outs:
            return {"success": False, "error": "존재하지 않는 복장"}
        tags = outs[name]
        if index < 0 or index >= len(tags):
            return {"success": False, "error": "잘못된 인덱스"}
        tags.pop(index)
        self.save_tags()
        return {"success": True}

    def duplicate_outfit(self, name: str, new_name: str) -> dict:
        outs = self._tags.get("outfits", {})
        if name not in outs:
            return {"success": False, "error": "원본 복장이 존재하지 않음"}
        if not new_name.strip():
            return {"success": False, "error": "빈 이름"}
        if new_name in outs:
            return {"success": False, "error": "이미 존재하는 복장명"}
        outs[new_name] = list(outs[name])
        self.save_tags()
        return {"success": True}

    # ─── 전역 표정 관리 ──────────────────────────────────
    def list_expressions(self) -> list[str]:
        return list(self.get_tags().get("expressions", {}).keys())

    def add_expression(self, name: str) -> dict:
        if not name.strip():
            return {"success": False, "error": "빈 이름"}
        exprs = self._tags.setdefault("expressions", {})
        if name in exprs:
            return {"success": False, "error": "이미 존재하는 표정"}
        exprs[name] = [""]
        self.save_tags()
        return {"success": True}

    def remove_expression(self, name: str) -> dict:
        exprs = self._tags.get("expressions", {})
        if name not in exprs:
            return {"success": False, "error": "존재하지 않는 표정"}
        del exprs[name]
        self.save_tags()
        return {"success": True}

    def add_expression_tag(self, name: str, value: str) -> dict:
        exprs = self._tags.get("expressions", {})
        if name not in exprs:
            return {"success": False, "error": "존재하지 않는 표정"}
        if value.strip() in [t.strip() for t in exprs[name]]:
            return {"success": False, "error": "이미 존재하는 태그"}
        exprs[name].append(value)
        self.save_tags()
        return {"success": True}

    def remove_expression_tag(self, name: str, index: int) -> dict:
        exprs = self._tags.get("expressions", {})
        if name not in exprs:
            return {"success": False, "error": "존재하지 않는 표정"}
        tags = exprs[name]
        if index < 0 or index >= len(tags):
            return {"success": False, "error": "잘못된 인덱스"}
        tags.pop(index)
        self.save_tags()
        return {"success": True}

    def duplicate_expression(self, name: str, new_name: str) -> dict:
        exprs = self._tags.get("expressions", {})
        if name not in exprs:
            return {"success": False, "error": "원본 표정이 존재하지 않음"}
        if not new_name.strip():
            return {"success": False, "error": "빈 이름"}
        if new_name in exprs:
            return {"success": False, "error": "이미 존재하는 표정명"}
        exprs[new_name] = list(exprs[name])
        self.save_tags()
        return {"success": True}

    # ─── 태그 순서 변경 ──────────────────────────────────
    def reorder_sub_tags(self, sub: str, name: str, order: list[int]) -> dict:
        """sub: appearances / outfits / expressions"""
        group = self._tags.get(sub, {})
        if name not in group:
            return {"success": False, "error": "존재하지 않음"}
        tags = group[name]
        if not order or len(order) != len(tags):
            return {"success": False, "error": "순서 길이 불일치"}
        try:
            group[name] = [tags[i] for i in order]
        except (IndexError, TypeError):
            return {"success": False, "error": "잘못된 인덱스"}
        self.save_tags()
        return {"success": True}

    # ─── 품질 프리셋 ──────────────────────────────────────
    def get_quality_presets(self) -> dict:
        return self.get_tags().get("quality_presets", {})

    def save_quality_preset(self, name: str, tags: list[str]) -> dict:
        if not name.strip():
            return {"success": False, "error": "빈 이름"}
        self._tags.setdefault("quality_presets", {})[name.strip()] = list(tags)
        self.save_tags()
        return {"success": True}

    def delete_quality_preset(self, name: str) -> dict:
        presets = self._tags.get("quality_presets", {})
        if name not in presets:
            return {"success": False, "error": "존재하지 않는 프리셋"}
        del presets[name]
        self.save_tags()
        return {"success": True}

    # ─── 구도 프리셋 ──────────────────────────────────────
    def get_composition_presets(self) -> dict:
        return self.get_tags().get("composition_presets", {})

    def save_composition_preset(self, name: str, tags: list[str]) -> dict:
        if not name.strip():
            return {"success": False, "error": "빈 이름"}
        self._tags.setdefault("composition_presets", {})[name.strip()] = list(tags)
        self.save_tags()
        return {"success": True}

    def delete_composition_preset(self, name: str) -> dict:
        presets = self._tags.get("composition_presets", {})
        if name not in presets:
            return {"success": False, "error": "존재하지 않는 프리셋"}
        del presets[name]
        self.save_tags()
        return {"success": True}

    # ─── 부정 프리셋 ──────────────────────────────────────
    def get_negative_presets(self) -> dict:
        return self.get_tags().get("negative_presets", {})

    def save_negative_preset(self, name: str, tags: list[str]) -> dict:
        if not name.strip():
            return {"success": False, "error": "빈 이름"}
        self._tags.setdefault("negative_presets", {})[name.strip()] = list(tags)
        self.save_tags()
        return {"success": True}

    def delete_negative_preset(self, name: str) -> dict:
        presets = self._tags.get("negative_presets", {})
        if name not in presets:
            return {"success": False, "error": "존재하지 않는 프리셋"}
        del presets[name]
        self.save_tags()
        return {"success": True}

    # ─── 캐릭터 부정 태그 ──────────────────────────────────


    def get_character_negative_presets(self) -> dict:
        return self.get_tags().get("character_negative_presets", {})

    def save_character_negative_preset(self, name: str, tags: list[str]) -> dict:
        if not name.strip():
            return {"success": False, "error": "빈 이름"}
        self._tags.setdefault("character_negative_presets", {})[name.strip()] = list(tags)
        self.save_tags()
        return {"success": True}

    def delete_character_negative_preset(self, name: str) -> dict:
        presets = self._tags.get("character_negative_presets", {})
        if name not in presets:
            return {"success": False, "error": "존재하지 않는 프리셋"}
        del presets[name]
        self.save_tags()
        return {"success": True}

    # ─── 캐릭터 관리 ─────────────────────────
    def add_character(self, name: str) -> dict:
        try:
            result = self.character_presets.change({"action": "create", "name": name})
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        created_name = result["name"]
        self.load_tags()
        self._log("character_added", {"name": created_name})
        return {"success": True, "name": created_name}

    def remove_character(self, name: str, builtin_unlock_token=None) -> dict:
        try:
            char_dir = self._asset_delete_path(name)
            self.character_presets.change({"action": "delete", "name": name, "builtin_unlock_token": builtin_unlock_token})
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        self.load_tags()
        if os.path.isdir(char_dir):
            shutil.rmtree(char_dir)
        # lora_manage.json에서도 해당 캐릭터 제거
        if self.sync_lora_manage:
            try:
                from modes.lora_mode import _load_lora_manage, _save_lora_manage
                lora_data = _load_lora_manage()
                if name in lora_data.get("loras", {}):
                    del lora_data["loras"][name]
                    _save_lora_manage(lora_data)
                    print(f"[ASSET] lora_manage에서 캐릭터 제거: {name}")
            except Exception as e:
                print(f"[ASSET] lora_manage 캐릭터 제거 실패: {e}")
        self._log("character_removed", {"name": name})
        return {"success": True}

    def duplicate_character(self, source_name: str, new_name: str) -> dict:
        try:
            result = self.character_presets.change({"action": "duplicate", "source": source_name, "name": new_name})
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        created_name = result["name"]
        self.load_tags()
        # 에셋 폴더 전체 복사
        src_dir = os.path.join(self.asset_dir, self._safe_dirname(source_name))
        new_dir = os.path.join(self.asset_dir, self._safe_dirname(created_name))
        if os.path.isdir(src_dir):
            shutil.copytree(src_dir, new_dir)
        # 이름 매핑도 복사
        mapping = self._load_name_mapping()
        if source_name in mapping:
            mapping[created_name] = dict(mapping[source_name])
            self._save_name_mapping(mapping)
        self._log("character_duplicated", {"source": source_name, "new": created_name})
        return {"success": True, "name": created_name}

    def update_character(self, name: str, appearance: Optional[str] = None,
                         outfit: Optional[str] = None, expression: Optional[str] = None,
                         group: Optional[str] = None, settings: Optional[dict] = None,
                         builtin_unlock_token=None) -> dict:
        fields = {key: value for key, value in (("appearance", appearance), ("outfit", outfit),
                  ("expression", expression), ("group", group), ("settings", settings)) if value is not None}
        try:
            self.character_presets.change({"action": "save", "name": name, "fields": fields, "builtin_unlock_token": builtin_unlock_token})
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        self.load_tags()
        return {"success": True}

    def list_characters(self) -> list[str]:
        return list(self.get_tags().get("characters", {}).keys())

    def get_characters_representative(self) -> dict[str, dict]:
        """각 캐릭터의 첫 번째 대표이미지 정보를 반환.
        {char_name: {outfit, expression, filename}} 또는 {}
        """
        result = {}
        for char_name in self.list_characters():
            char_dir = os.path.join(self.asset_dir, self._safe_dirname(char_name))
            if not os.path.isdir(char_dir):
                continue
            for outfit_dir_name in sorted(os.listdir(char_dir)):
                outfit_path = os.path.join(char_dir, outfit_dir_name)
                if not os.path.isdir(outfit_path):
                    continue
                if outfit_dir_name in ("Lora", AUTOMATCH_DEFAULT_OUTFIT_DIR):
                    continue
                for expr_dir_name in sorted(os.listdir(outfit_path)):
                    expr_path = os.path.join(outfit_path, expr_dir_name)
                    if not os.path.isdir(expr_path):
                        continue
                    rep_path = os.path.join(expr_path, "_representative.json")
                    if os.path.isfile(rep_path):
                        try:
                            with open(rep_path, "r", encoding="utf-8-sig") as f:
                                rep_data = json.load(f)
                            rep_file = (
                                rep_data.get("filename", "")
                                if isinstance(rep_data, dict)
                                else ""
                            )
                            if (
                                isinstance(rep_file, str)
                                and rep_file
                                and os.path.basename(rep_file) == rep_file
                                and self.get_image_path(
                                    char_name, outfit_dir_name, expr_dir_name, rep_file
                                )
                            ):
                                result[char_name] = {
                                    "outfit": outfit_dir_name,
                                    "expression": expr_dir_name,
                                    "filename": rep_file,
                                }
                                break
                        except Exception:
                            pass
                if char_name in result:
                    break
        return result

    # ─── 복장×표정 그룹 (Level 1) ────────────────────────────
    def _expr_group_path(self, character: str, outfit: str, expression: str) -> str:
        return os.path.join(self.asset_dir, self._safe_dirname(character),
                            self._safe_dirname(outfit), self._safe_dirname(expression),
                            "_expr_group.json")

    def get_outfit_groups(self, character: str) -> dict:
        """캐릭터의 복장×표정 그룹을 {group_id: [{outfit, expression}, ...]} 반환."""
        groups: dict[str, list[dict]] = {}
        char_dir = os.path.join(self.asset_dir, self._safe_dirname(character))
        if not os.path.isdir(char_dir):
            return groups
        for outfit_dir in sorted(os.listdir(char_dir)):
            outfit_path = os.path.join(char_dir, outfit_dir)
            if not os.path.isdir(outfit_path):
                continue
            if outfit_dir == "Lora":
                continue
            for expr_dir in sorted(os.listdir(outfit_path)):
                expr_path = os.path.join(outfit_path, expr_dir)
                if not self._has_asset_media(expr_path):
                    continue
                gfile = os.path.join(expr_path, "_expr_group.json")
                if not os.path.isfile(gfile):
                    continue
                try:
                    with open(gfile, "r", encoding="utf-8") as f:
                        gid = json.load(f).get("group_id")
                    if gid:
                        groups.setdefault(gid, []).append({"outfit": outfit_dir, "expression": expr_dir})
                except Exception:
                    pass
        return groups

    def set_outfit_group(self, character: str, src_outfit: str, src_expr: str,
                         tgt_outfit: str, tgt_expr: str) -> dict:
        """두 복장×표정 조합을 같은 그룹으로 묶기."""
        if not all([character, src_outfit, src_expr, tgt_outfit, tgt_expr]):
            return {"success": False, "error": "필드 누락"}

        src_gfile = self._expr_group_path(character, src_outfit, src_expr)
        tgt_gfile = self._expr_group_path(character, tgt_outfit, tgt_expr)

        # 기존 그룹 ID 읽기
        tgt_gid = None
        if os.path.isfile(tgt_gfile):
            try:
                with open(tgt_gfile, "r", encoding="utf-8") as f:
                    tgt_gid = json.load(f).get("group_id")
            except Exception:
                pass

        src_gid = None
        if os.path.isfile(src_gfile):
            try:
                with open(src_gfile, "r", encoding="utf-8") as f:
                    src_gid = json.load(f).get("group_id")
            except Exception:
                pass

        if tgt_gid and src_gid and tgt_gid == src_gid:
            return {"success": True, "message": "이미 같은 그룹"}

        final_gid = tgt_gid or str(uuid.uuid4())

        if not tgt_gid:
            os.makedirs(os.path.dirname(tgt_gfile), exist_ok=True)
            with open(tgt_gfile, "w", encoding="utf-8") as f:
                json.dump({"group_id": final_gid}, f, ensure_ascii=False, indent=2)

        os.makedirs(os.path.dirname(src_gfile), exist_ok=True)
        with open(src_gfile, "w", encoding="utf-8") as f:
            json.dump({"group_id": final_gid}, f, ensure_ascii=False, indent=2)

        # 기존 그룹 병합
        if src_gid and src_gid != final_gid:
            groups = self.get_outfit_groups(character)
            for m in groups.get(src_gid, []):
                mf = self._expr_group_path(character, m["outfit"], m["expression"])
                os.makedirs(os.path.dirname(mf), exist_ok=True)
                with open(mf, "w", encoding="utf-8") as f:
                    json.dump({"group_id": final_gid}, f, ensure_ascii=False, indent=2)

        return {"success": True}

    def ungroup_outfit(self, character: str, outfit: str, expression: str) -> dict:
        """복장×표정 조합을 그룹에서 제거."""
        if not all([character, outfit, expression]):
            return {"success": False, "error": "필드 누락"}

        gfile = self._expr_group_path(character, outfit, expression)
        if not os.path.isfile(gfile):
            return {"success": True, "message": "그룹 없음"}

        try:
            with open(gfile, "r", encoding="utf-8") as f:
                old_gid = json.load(f).get("group_id")
        except Exception:
            old_gid = None

        os.remove(gfile)

        return {"success": True}

    def ensure_upload_character(self):
        """Keep the upload storage character hidden without changing its image paths."""
        self.get_local_tags()
        chars = self._tags.setdefault("characters", {})
        hidden = self.load_hidden_tags()
        hidden_chars = hidden.setdefault("characters", {})
        if "업로드이미지" in hidden_chars:
            # An older upload handler may have registered the same character again.
            if "업로드이미지" in chars:
                del chars["업로드이미지"]
                self.save_tags()
        elif "업로드이미지" in chars:
            result = self.hide_preset("characters", "업로드이미지")
            if not result.get("success"):
                raise ValueError(result.get("error", "업로드이미지 숨김 처리 실패"))
        else:
            hidden_chars["업로드이미지"] = {"appearance": "", "outfit": "", "expression": ""}
            self.save_hidden_tags(hidden)

    def get_character(self, name: str) -> dict:
        return copy.deepcopy(self._tags.get("characters", {}).get(name, {}))

    # ─── 아티스트 프리셋 ─────────────────────────────────
    def save_artist_preset(self, name: str, tags: list) -> dict:
        if not name.strip():
            return {"success": False, "error": "빈 이름"}
        self._tags.setdefault("artist_presets", {})[name.strip()] = [t for t in tags if t.strip()]
        self.save_tags()
        return {"success": True}

    def delete_artist_preset(self, name: str) -> dict:
        presets = self._tags.get("artist_presets", {})
        if name not in presets:
            return {"success": False, "error": "존재하지 않는 프리셋"}
        del presets[name]
        self.save_tags()
        return {"success": True}

    def get_artist_presets(self) -> dict:
        return self.get_tags().get("artist_presets", {})

    # ─── 자연어 프리셋 ────────────────────────────────────
    def save_natural_language_preset(self, name: str, text: str) -> dict:
        if not name.strip():
            return {"success": False, "error": "빈 이름"}
        self._tags.setdefault("natural_language_presets", {})[name.strip()] = text.strip()
        self.save_tags()
        return {"success": True}

    def delete_natural_language_preset(self, name: str) -> dict:
        presets = self._tags.get("natural_language_presets", {})
        if name not in presets:
            return {"success": False, "error": "존재하지 않는 프리셋"}
        del presets[name]
        self.save_tags()
        return {"success": True}

    def get_natural_language_presets(self) -> dict:
        return self.get_tags().get("natural_language_presets", {})

    # ─── 범용 프리셋 태그 편집 ──────────────────────────────
    VALID_PRESET_TYPES = (
        "artist_presets", "background_presets", "quality_presets", "negative_presets",
        "composition_presets", "character_negative_presets",
    )

    def add_preset_tag(self, preset_type: str, preset_name: str, value: str) -> dict:
        if preset_type not in self.VALID_PRESET_TYPES:
            return {"success": False, "error": f"지원하지 않는 프리셋 타입: {preset_type}"}
        if not preset_name or not value.strip():
            return {"success": False, "error": "프리셋명과 태그값 필요"}
        presets = self._tags.get(preset_type, {})
        if preset_name not in presets:
            return {"success": False, "error": f"프리셋 '{preset_name}' 없음"}
        tags = presets[preset_name]
        if not isinstance(tags, list):
            return {"success": False, "error": "리스트 형태 프리셋만 지원"}
        tags.append(value.strip())
        self.save_tags()
        return {"success": True, "tags": list(tags)}

    def remove_preset_tag(self, preset_type: str, preset_name: str, index: int) -> dict:
        if preset_type not in self.VALID_PRESET_TYPES:
            return {"success": False, "error": f"지원하지 않는 프리셋 타입: {preset_type}"}
        if not preset_name:
            return {"success": False, "error": "프리셋명 필요"}
        presets = self._tags.get(preset_type, {})
        if preset_name not in presets:
            return {"success": False, "error": f"프리셋 '{preset_name}' 없음"}
        tags = presets[preset_name]
        if not isinstance(tags, list):
            return {"success": False, "error": "리스트 형태 프리셋만 지원"}
        if index < 0 or index >= len(tags):
            return {"success": False, "error": "잘못된 인덱스"}
        tags.pop(index)
        self.save_tags()
        return {"success": True, "tags": list(tags)}

    def reorder_preset_tags(self, preset_type: str, preset_name: str, order: list) -> dict:
        if preset_type not in self.VALID_PRESET_TYPES:
            return {"success": False, "error": f"지원하지 않는 프리셋 타입: {preset_type}"}
        if not preset_name:
            return {"success": False, "error": "프리셋명 필요"}
        presets = self._tags.get(preset_type, {})
        if preset_name not in presets:
            return {"success": False, "error": f"프리셋 '{preset_name}' 없음"}
        tags = presets[preset_name]
        if not isinstance(tags, list):
            return {"success": False, "error": "리스트 형태 프리셋만 지원"}
        if len(order) != len(tags):
            return {"success": False, "error": "순서 길이 불일치"}
        try:
            reordered = [tags[i] for i in order]
        except (IndexError, TypeError):
            return {"success": False, "error": "잘못된 순서"}
        presets[preset_name] = reordered
        self.save_tags()
        return {"success": True, "tags": list(reordered)}

    # ─── 프롬프트 빌드 ────────────────────────────────────
    def build_prompts(
        self,
        appearance: str = "",
        outfit: str = "",
        expression: str = "",
        face_id_enabled: bool = False,
        face_id_strength: float = 0.55,
        face_id_dir: str = "",
        style_ref_enabled: bool = False,
        style_ref_strength: float = 0.55,
        style_ref_dir: str = "",
        lora_activate: bool = False,
        lora_data: str = "",
        pose_enabled: bool = False,
        pose_data: dict = None,
        hrf_activate: bool = False,
        anima_hrf_activate: bool = False,
        moss_hrf_activate: bool = False,
        hrf_size: float = 2.0,
        hrf_restore_size: bool = True,
        hrf_control_net: bool = False,
        img_w: int = 700,
        img_h: int = 1024,
        anima_fd_activate: bool = False,
        anima_hd_activate: bool = False,
        anima_ed_activate: bool = False,
        fd_activate: bool = False,
        hd_activate: bool = False,
        ed_activate: bool = False,
        face_lora_activate: bool = False,
        face_lora_data: str = "",
        style_lora_activate: bool = False,
        style_lora_data: str = "",
        face_crop_top: float = 2.5,
        face_crop_bottom: float = 1.0,
        char_face_tag_inform: str = "",
        seed: int = -1,
        artist_preset: str = "",
        natural_language: str = "",
        lora_trigger_words: str = "",
        anima_artist_preset: str = "",
        asset_workflow_type: str = workflow_profiles.ASSET_ILXL,
        anima_lora_trigger_words: str = "",
        sdxl_lora_trigger_words: str = "",
        snapref_enabled: bool = False,
        snapref_dir: str = "",
        snapref_strength: float = 0.0,
        snapref_mode: str = "char",
        snapref_megapixels: float = 1.0,
        quality_preset: str = "",
        composition_preset: str = "",
        negative_preset: str = "",
        character_negative_preset: str = "",
        anima_quality_preset: str = "",
        anima_negative_preset: str = "",
        background_preset: str = "",
    ) -> tuple[str, str]:
        tags = self.get_tags()
        asset_workflow_type = workflow_profiles.normalize_asset_workflow_type(
            asset_workflow_type
        )
        capabilities = workflow_profiles.asset_capabilities(asset_workflow_type)
        is_anima = capabilities["anima"]
        is_dual = capabilities["dual"]
        q_tags = resolve_preset_tags(tags, "quality_presets", quality_preset)
        c_tags = resolve_preset_tags(tags, "composition_presets", composition_preset)
        app_tags = tags.get("appearances", {}).get(appearance, [])
        outfit_tags = tags.get("outfits", {}).get(outfit, [])
        expr_tags = tags.get("expressions", {}).get(expression, [])
        background_tags = resolve_preset_tags(tags, "background_presets", background_preset)
        n_tags = resolve_preset_tags(tags, "negative_presets", negative_preset)
        cn_tags = resolve_preset_tags(tags, "character_negative_presets", character_negative_preset)
        artist_tags = resolve_preset_tags(tags, "artist_presets", artist_preset)
        anima_artist_tags = resolve_preset_tags(tags, "artist_presets", anima_artist_preset)
        anima_q_tags = resolve_preset_tags(tags, "quality_presets", anima_quality_preset)
        anima_n_tags = resolve_preset_tags(tags, "negative_presets", anima_negative_preset)

        if is_anima:
            # ANIMA 계열: ANIMA 블럭을 만들고, dual 프로필만 ILXL 블럭을 덧붙인다.
            anima_quality_parts = [t.strip() for t in anima_q_tags if t.strip()]
            anima_artist_parts = [t.strip() for t in anima_artist_tags if t.strip()]
            sdxl_quality_parts = [t.strip() for t in q_tags if t.strip()]
            sdxl_artist_parts = [t.strip() for t in artist_tags if t.strip()]

            section1_rest = []
            # ANIMA LoRA 트리거 워드
            if anima_lora_trigger_words.strip():
                section1_rest.append(anima_lora_trigger_words.strip())
            # ANIMA 아티스트 프리셋
            for t in anima_artist_tags:
                if t.strip():
                    section1_rest.append(t.strip())
            # ANIMA 품질 태그
            for t in anima_q_tags:
                if t.strip():
                    section1_rest.append(t.strip())
            # 공통 태그 (composition → appearance → expression → outfit)
            for t in c_tags:
                if t.strip():
                    section1_rest.append(t.strip())
            for t in app_tags:
                if t.strip():
                    section1_rest.append(t.strip())
            for t in expr_tags:
                if t.strip():
                    section1_rest.append(t.strip())
            for t in outfit_tags:
                if t.strip():
                    section1_rest.append(t.strip())
            section1_rest.extend(t.strip() for t in background_tags if t.strip())
            # 자연어
            if natural_language.strip():
                section1_rest.append(natural_language.strip())

            section2_rest = []
            # SDXL LoRA 트리거 워드
            if sdxl_lora_trigger_words.strip():
                section2_rest.append(sdxl_lora_trigger_words.strip())
            # SDXL 아티스트 프리셋
            for t in artist_tags:
                if t.strip():
                    section2_rest.append(t.strip())
            # SDXL 품질 태그
            for t in q_tags:
                if t.strip():
                    section2_rest.append(t.strip())
            # 공통 태그
            for t in c_tags:
                if t.strip():
                    section2_rest.append(t.strip())
            for t in app_tags:
                if t.strip():
                    section2_rest.append(t.strip())
            for t in expr_tags:
                if t.strip():
                    section2_rest.append(t.strip())
            for t in outfit_tags:
                if t.strip():
                    section2_rest.append(t.strip())
            section2_rest.extend(t.strip() for t in background_tags if t.strip())

            positive = "[ANIMA_QUALITY]\n" + ", ".join(anima_quality_parts)
            positive += "\n[ANIMA_ARTIST]\n" + ", ".join(anima_artist_parts)
            positive += "\n[ANIMA]\n" + ", ".join(section1_rest)
            if is_dual:
                positive += "\n[SDXL_QUALITY]\n" + ", ".join(sdxl_quality_parts)
                positive += "\n[SDXL_ARTIST]\n" + ", ".join(sdxl_artist_parts)
                positive += "\n[SDXL]"
                positive += "\n" + ", ".join(section2_rest)
            positive += "\n[CHAR_LIST]\nasset_mode"
        else:
            # ILXL 모드: 기존 평탄 프롬프트 유지
            positive_parts = []
            # 1. LoRA 트리거 워드
            if lora_trigger_words.strip():
                positive_parts.append(lora_trigger_words.strip())
            # 2. artist tags
            for t in artist_tags:
                if t.strip():
                    positive_parts.append(t.strip())
            # 3. quality tags
            for t in q_tags:
                if t.strip():
                    positive_parts.append(t.strip())
            # 4. composition tags
            for t in c_tags:
                if t.strip():
                    positive_parts.append(t.strip())
            # 5. appearance tags
            for t in app_tags:
                if t.strip():
                    positive_parts.append(t.strip())
            # 6. expression tags
            for t in expr_tags:
                if t.strip():
                    positive_parts.append(t.strip())
            # 7. outfit tags
            for t in outfit_tags:
                if t.strip():
                    positive_parts.append(t.strip())
            positive_parts.extend(t.strip() for t in background_tags if t.strip())
            # 8. natural language text
            if natural_language.strip():
                positive_parts.append(natural_language.strip())

            positive = ", ".join(positive_parts)

        if capabilities["reference"]:
            snapref_payload = {
                "enabled": bool(snapref_enabled), "strength": snapref_strength,
                "mode": snapref_mode, "megapixels": snapref_megapixels,
                "dir": snapref_dir if snapref_enabled else "",
            }
            if capabilities["moss_reference"]:
                snapref_payload["moss_megapixels"] = (
                    (preset_selections or {}).get("moss_ref_megapixels", 0.5)
                )
            positive += "\n[SNAPREF]\n" + json.dumps(snapref_payload, ensure_ascii=False)
        elif snapref_enabled:
            print(f"[ASSET] {asset_workflow_type}에서 지원하지 않는 Ref 이미지 옵션 무시")
        ipadapter_enabled = capabilities["ipadapter"]
        if not ipadapter_enabled and (face_id_enabled or style_ref_enabled):
            print(
                f"[ASSET] {asset_workflow_type}에서 지원하지 않는 IPAdapter 옵션 무시: "
                f"face_id={face_id_enabled}, style_ref={style_ref_enabled}"
            )
        positive += f"\n[FACE_ID_ACTIVATE]\n{'true' if face_id_enabled and ipadapter_enabled else 'false'}"
        positive += f"\n[FACE_ID_STR]\n{face_id_strength}"
        positive += f"\n[FACE_ID_DIR]\n{face_id_dir or 'soya_char_ref/fallback'}"
        positive += f"\n[STYLE_ACTIVATE]\n{'true' if style_ref_enabled and ipadapter_enabled else 'false'}"
        positive += f"\n[STYLE_STR]\n{style_ref_strength}"
        positive += f"\n[STYLE_DIR]\n{style_ref_dir or 'soya_style_ref/fallback'}"
        positive += f"\n[FACE_CROP_TOP]\n{face_crop_top}"
        positive += f"\n[FACE_CROP_BOTTOM]\n{face_crop_bottom}"
        positive += f"\n[LORA_ACTIVATE]\n{'true' if lora_activate else 'false'}"
        positive += f"\n[LORA_DATA]\n{lora_data or '{"list":[]}'}"
        effective_face_lora_activate = bool(
            face_lora_activate and capabilities["face_lora"]
        )
        if face_lora_activate and not capabilities["face_lora"]:
            print(f"[ASSET] {asset_workflow_type}에서 지원하지 않는 Face LoRA 옵션 무시")
        positive += (
            f"\n[FACE_LORA_ACTIVATE]\n"
            f"{'true' if effective_face_lora_activate else 'false'}"
        )
        # FACE_LORA_DATA에 CHAR 필드 추가
        if face_lora_data:
            try:
                flora_parsed = json.loads(face_lora_data)
                for item in flora_parsed.get("list", []):
                    item["CHAR"] = "asset_mode"
                positive += f"\n[FACE_LORA_DATA]\n{json.dumps(flora_parsed, ensure_ascii=False)}"
            except (json.JSONDecodeError, TypeError):
                positive += f"\n[FACE_LORA_DATA]\n{face_lora_data}"
        else:
            positive += f"\n[FACE_LORA_DATA]\n{'{\"list\":[]}'}"
        # Style(그림체) LoRA — ANIMA 모드에서만 별도 토큰(분리 로더) 출력.
        # ILXL 모드는 스타일 LoRA가 LORA_DATA에 흡수되므로 이 토큰들을 출력하지 않음.
        if is_anima:
            positive += f"\n[STYLE_LORA_ACTIVATE]\n{'true' if style_lora_activate else 'false'}"
            positive += f"\n[STYLE_LORA_DATA]\n{style_lora_data or '{"list":[]}'}"
        positive += f"\n[CHAR_FACE_TAG_INFORM]\n{char_face_tag_inform or '{"list":[]}'}"
        effective_pose_enabled = bool(pose_enabled and capabilities["pose"])
        if pose_enabled and not capabilities["pose"]:
            print(f"[ASSET] {asset_workflow_type}에서 지원하지 않는 포즈 옵션 무시")
        positive += f"\n[POSE_ACTIVATE]\n{'true' if effective_pose_enabled else 'false'}"
        if effective_pose_enabled and pose_data:
            positive += f"\n[POSE_DATA]\n{json.dumps(pose_data, ensure_ascii=False)}"
        else:
            positive += f"\n[POSE_DATA]\n{json.dumps(DEFAULT_POSE_DATA, ensure_ascii=False)}"
        positive += f"\n[HRF_ACTIVATE]\n{'true' if hrf_activate and capabilities['ilxl'] else 'false'}"
        if is_anima:
            positive += f"\n[ANIMA_HRF_ACTIVATE]\n{'true' if anima_hrf_activate else 'false'}"
        if capabilities["moss"]:
            positive += f"\n[MOSS_HRF_ACTIVATE]\n{'true' if moss_hrf_activate else 'false'}"
        positive += f"\n[HRF_SIZE]\n{hrf_size}"
        positive += f"\n[HRF_RESTORE_SIZE]\n{'true' if hrf_restore_size else 'false'}"
        positive += f"\n[HRF_CONTROL_NET]\n{'true' if hrf_control_net else 'false'}"
        positive += f"\n[IMG_W]\n{img_w}"
        positive += f"\n[IMG_H]\n{img_h}"
        positive += f"\n[ANIMA_FD_ACTIVATE]\n{'true' if anima_fd_activate and is_anima else 'false'}"
        positive += f"\n[ANIMA_HD_ACTIVATE]\n{'true' if anima_hd_activate and is_anima else 'false'}"
        positive += f"\n[ANIMA_ED_ACTIVATE]\n{'true' if anima_ed_activate and is_anima else 'false'}"
        positive += f"\n[FD_ACTIVATE]\n{'true' if fd_activate and capabilities['ilxl'] else 'false'}"
        positive += f"\n[HD_ACTIVATE]\n{'true' if hd_activate and capabilities['ilxl'] else 'false'}"
        positive += f"\n[ED_ACTIVATE]\n{'true' if ed_activate and capabilities['ilxl'] else 'false'}"
        positive += f"\n[SEED]\n{seed if capabilities['seed'] else -1}"
        positive += "\n[END]"

        if is_anima:
            anima_neg_parts = [t.strip() for t in cn_tags if t.strip()] + [t.strip() for t in anima_n_tags if t.strip()]
            # ANIMA-only 워크플로도 [SDXL]을 ANIMA 부정 프롬프트의 끝
            # 구분자로 사용하므로 빈 SDXL 영역을 유지한다.
            negative = ", ".join(anima_neg_parts) + "\n[SDXL]\n"
            if is_dual:
                sdxl_neg_parts = [t.strip() for t in cn_tags if t.strip()] + [t.strip() for t in n_tags if t.strip()]
                negative += ", ".join(sdxl_neg_parts)
        else:
            negative_parts = [t.strip() for t in cn_tags if t.strip()] + [t.strip() for t in n_tags if t.strip()]
            negative = ", ".join(negative_parts)
        return positive, negative

    # ─── 워크플로우 관리 ──────────────────────────────────
    def _compute_file_hash(self, filepath: str) -> str:
        if self.compute_hash_func:
            return self.compute_hash_func(filepath)
        with open(filepath, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    def _is_api_format(self, wf: dict) -> bool:
        return isinstance(wf, dict) and any(
            isinstance(v, dict) and "class_type" in v for v in wf.values()
        )

    def _load_stored_hash(self) -> str:
        hash_path = os.path.join(CURRENT_MODE_WORK_DIR, "asset_hash.txt")
        if os.path.isfile(hash_path):
            try:
                with open(hash_path, "r") as f:
                    return f.read().strip()
            except Exception:
                pass
        return ""

    def _save_stored_hash(self, h: str):
        os.makedirs(CURRENT_MODE_WORK_DIR, exist_ok=True)
        with open(os.path.join(CURRENT_MODE_WORK_DIR, "asset_hash.txt"), "w") as f:
            f.write(h)

    def _save_cached_api(self, wf: dict):
        try:
            os.makedirs(CURRENT_MODE_WORK_DIR, exist_ok=True)
            with open(os.path.join(CURRENT_MODE_WORK_DIR, "asset_api.json"), "w", encoding="utf-8") as f:
                json.dump(wf, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    async def _fallback_load_workflow(self) -> bool:
        """workflow_source_path 실패 시 mode_workflow 폴더에서 같은 이름의 워크플로우를 찾아 로드한다."""
        if not os.path.isdir(MODE_WORKFLOW_DIR):
            print("[ASSET][FALLBACK] mode_workflow 폴더가 없음")
            self._log("fallback_no_dir", {"dir": MODE_WORKFLOW_DIR})
            return False

        src = self.workflow_source_path or ""
        fname = os.path.basename(src) if src else ""
        fpath = os.path.join(MODE_WORKFLOW_DIR, fname) if fname else ""

        if not fname or not os.path.isfile(fpath):
            print(f"[ASSET][FALLBACK] mode_workflow에 같은 이름 파일 없음: '{fname or '(이름 없음)'}'")
            self._log("fallback_no_match", {"name": fname})
            return False

        print(f"[ASSET][FALLBACK] mode_workflow에서 '{fname}' 로드 시도")
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                wf_data = json.load(f)
        except Exception as e:
            print(f"[ASSET][FALLBACK] '{fname}' 로드 실패: {e}")
            self._log("fallback_load_error", {"name": fname, "error": str(e)})
            return False

        if self._is_api_format(wf_data):
            self._asset_api_workflow = wf_data
            self._save_cached_api(wf_data)
            print(f"[ASSET][FALLBACK] '{fname}' API 포맷 로드 성공 ({len(wf_data)}개 노드)")
            self._log("fallback_loaded_api", {"file": fname, "nodes": len(wf_data)})
            return True

        if self.convert_workflow_func:
            try:
                api_wf, error = await self.convert_workflow_func(wf_data)
                if api_wf is not None:
                    self._asset_api_workflow = api_wf
                    self._save_cached_api(api_wf)
                    print(f"[ASSET][FALLBACK] '{fname}' 변환 성공 ({len(api_wf)}개 노드)")
                    self._log("fallback_converted", {"file": fname, "nodes": len(api_wf)})
                    return True
                else:
                    print(f"[ASSET][FALLBACK] '{fname}' 변환 실패: {error}")
            except Exception as e:
                print(f"[ASSET][FALLBACK] '{fname}' 변환 예외: {e}")
        else:
            print(f"[ASSET][FALLBACK] '{fname}' - API 포맷이 아니고 변환 함수도 없음")

        self._log("fallback_failed", {"name": fname})
        return False

    async def update_asset_workflow(self) -> bool:
        src = self.workflow_source_path
        if not src or not os.path.isfile(src):
            reason = "경로 미설정" if not src else f"파일 없음: '{src}'"
            print(f"[ASSET] 워크플로우 소스 {reason} → mode_workflow 폴더에서 폴백 탐색")
            self._log("workflow_skip", {"reason": "no_source", "path": src or ""})
            return await self._fallback_load_workflow()

        try:
            file_hash = self._compute_file_hash(src)
        except Exception as e:
            print(f"[ASSET] 워크플로우 해시 계산 실패: {e} → mode_workflow 폴더에서 폴백 탐색")
            self._log("workflow_hash_error", {"error": str(e)})
            return False

        stored_hash = self._load_stored_hash()
        cache_api_path = os.path.join(CURRENT_MODE_WORK_DIR, "asset_api.json")

        if file_hash == stored_hash and self._asset_api_workflow is not None:
            self._log("workflow_cache_hit", {"hash": file_hash[:12]})
            return True

        if file_hash == stored_hash and os.path.exists(cache_api_path):
            try:
                with open(cache_api_path, "r", encoding="utf-8") as f:
                    self._asset_api_workflow = json.load(f)
                if self._asset_api_workflow:
                    self._asset_hash = file_hash
                    self._log("workflow_cache_loaded_from_disk", {"nodes": len(self._asset_api_workflow)})
                    return True
            except Exception:
                pass

        os.makedirs(MODE_WORKFLOW_DIR, exist_ok=True)
        dest = os.path.join(MODE_WORKFLOW_DIR, os.path.basename(src))
        copy_workflow_to_cache(src, dest)
        self._log("workflow_copied", {"src": src, "dest": dest})

        try:
            with open(dest, "r", encoding="utf-8") as f:
                wf_data = json.load(f)
        except Exception as e:
            print(f"[ASSET] 워크플로우 로드 실패: {e} → mode_workflow 폴더에서 폴백 탐색")
            self._log("workflow_load_error", {"error": str(e)})
            return await self._fallback_load_workflow()

        if self._is_api_format(wf_data):
            self._asset_api_workflow = wf_data
            self._asset_hash = file_hash
            self._save_stored_hash(file_hash)
            self._save_cached_api(wf_data)
            self._log("workflow_loaded_api", {"nodes": len(wf_data)})
            return True

        if self.convert_workflow_func:
            api_wf, error = await self.convert_workflow_func(wf_data)
            if api_wf is None:
                print(f"[ASSET] 워크플로우 변환 실패: {error} → mode_workflow 폴더에서 폴백 탐색")
                self._log("workflow_convert_error", {"error": str(error)})
                return await self._fallback_load_workflow()
            self._asset_api_workflow = api_wf
            self._asset_hash = file_hash
            self._save_stored_hash(file_hash)
            self._save_cached_api(api_wf)
            self._log("workflow_converted", {"nodes": len(api_wf)})
            return True

        self._log("workflow_no_converter", {})
        print("[ASSET] 워크플로우 변환 함수 없음 → mode_workflow 폴더에서 폴백 탐색")
        return await self._fallback_load_workflow()

    # ─── 이미지 생성 ──────────────────────────────────────
    @staticmethod
    def _apply_diagnostic_model_patch_override(
        workflow: dict,
        enabled: Optional[bool],
    ) -> list[dict]:
        """Record or disable DCW/CWM/SMC for the production-path diagnostic.

        ``None`` leaves ordinary generation completely untouched.  The image
        diagnostic uses ``True`` for the real workflow defaults and ``False``
        for its single controlled A/B delta; no model-probe node or graph
        pruning is introduced.
        """
        if enabled is None:
            return []
        found: list[dict] = []
        for node_id, node in workflow.items():
            if not isinstance(node, dict) or node.get("class_type") != "DCWModelPatch":
                continue
            inputs = node.get("inputs")
            if not isinstance(inputs, dict):
                print(
                    "[ASSET][IMAGE_DIAGNOSTIC] DCWModelPatch 입력 형식 오류: "
                    f"node={node_id}, inputs={inputs!r}"
                )
                continue
            before = {
                "dcw_enabled": inputs.get("dcw_enabled"),
                "cwm_enabled": inputs.get("cwm_enabled"),
                "smc_preset": inputs.get("smc_preset"),
            }
            if not enabled:
                inputs["dcw_enabled"] = False
                inputs["cwm_enabled"] = False
                inputs["smc_preset"] = "Off"
            effective = {
                "dcw_enabled": inputs.get("dcw_enabled"),
                "cwm_enabled": inputs.get("cwm_enabled"),
                "smc_preset": inputs.get("smc_preset"),
            }
            found.append(
                {
                    "node_id": str(node_id),
                    "before": before,
                    "effective": effective,
                }
            )
        if not found:
            print(
                "[ASSET][IMAGE_DIAGNOSTIC] DCWModelPatch 노드를 찾지 못함: "
                f"requested_enabled={enabled}"
            )
        else:
            print(
                "[ASSET][IMAGE_DIAGNOSTIC] 실제 에셋 워크플로 DCW/CWM/SMC 상태: "
                f"requested_enabled={enabled}, nodes={found}"
            )
        return found

    @staticmethod
    def _apply_diagnostic_model_patcher_refresh(
        workflow: dict,
        enabled: Optional[bool],
    ) -> list[dict]:
        """Insert a fresh ModelPatcher wrapper directly before real samplers.

        This reproduces only the ``model.clone()`` boundary from the retired
        diagnostic ModelProbe.  It does not add instrumentation, remove model
        patches, unload the resident model, or clear VRAM.
        """
        if enabled is None or not enabled:
            return []

        numeric_ids = []
        for node_id in workflow:
            try:
                numeric_ids.append(int(str(node_id)))
            except (TypeError, ValueError):
                continue
        next_id = max(numeric_ids, default=0) + 1
        inserted: list[dict] = []
        sampler_types = {"KSampler", "KSamplerAdvanced"}

        for sampler_id, sampler in list(workflow.items()):
            if not isinstance(sampler, dict):
                continue
            class_type = sampler.get("class_type")
            if class_type not in sampler_types:
                continue
            inputs = sampler.get("inputs")
            if not isinstance(inputs, dict):
                print(
                    "[ASSET][IMAGE_DIAGNOSTIC] sampler 입력 형식 오류: "
                    f"node={sampler_id}, class_type={class_type}, inputs={inputs!r}"
                )
                continue
            source_model = inputs.get("model")
            if not (
                isinstance(source_model, (list, tuple))
                and len(source_model) == 2
            ):
                print(
                    "[ASSET][IMAGE_DIAGNOSTIC] sampler MODEL 연결 형식 오류: "
                    f"node={sampler_id}, class_type={class_type}, model={source_model!r}"
                )
                continue

            refresh_id = str(next_id)
            next_id += 1
            workflow[refresh_id] = {
                "class_type": "SoyaModelPatcherRefresh_mdsoya",
                "inputs": {"model": list(source_model)},
                "_meta": {"title": "Image Diagnostic ModelPatcher Refresh"},
            }
            inputs["model"] = [refresh_id, 0]
            inserted.append(
                {
                    "sampler_node_id": str(sampler_id),
                    "sampler_class_type": str(class_type),
                    "source_model": list(source_model),
                    "refresh_node_id": refresh_id,
                }
            )

        if not inserted:
            raise RuntimeError(
                "ModelPatcher Refresh를 삽입할 KSampler/KSamplerAdvanced MODEL 연결을 "
                "찾지 못했습니다."
            )
        print(
            "[ASSET][IMAGE_DIAGNOSTIC] 실제 sampler 직전에 ModelPatcher Refresh 삽입: "
            f"nodes={inserted}"
        )
        return inserted

    @staticmethod
    def _apply_diagnostic_text_encoder_cpu_override(
        workflow: dict,
        enabled: Optional[bool],
    ) -> list[dict]:
        """Keep only supported text-encoder loaders on CPU for case E.

        The workflow passed here is the per-request deep copy.  The selected
        workflow file, diffusion model loader, and VAE loader remain untouched.
        """
        if enabled is None or not enabled:
            return []

        supported_loaders = {"CLIPLoader", "DualCLIPLoader"}
        changed: list[dict] = []
        for node_id, node in workflow.items():
            if not isinstance(node, dict):
                continue
            class_type = str(node.get("class_type") or "")
            if class_type not in supported_loaders:
                continue
            inputs = node.get("inputs")
            if not isinstance(inputs, dict):
                print(
                    "[ASSET][IMAGE_DIAGNOSTIC] 텍스트 인코더 로더 입력 형식 오류: "
                    f"node={node_id}, class_type={class_type}, inputs={inputs!r}"
                )
                continue
            before = inputs.get("device", "default")
            inputs["device"] = "cpu"
            changed.append(
                {
                    "node_id": str(node_id),
                    "class_type": class_type,
                    "before_device": before,
                    "effective_device": "cpu",
                    "text_encoders": {
                        key: value
                        for key, value in inputs.items()
                        if key.startswith("clip_name")
                    },
                }
            )

        if not changed:
            message = (
                "텍스트 인코더 CPU 진단을 적용할 CLIPLoader/DualCLIPLoader를 "
                "실제 제출 워크플로에서 찾지 못했습니다."
            )
            print(f"[ASSET][IMAGE_DIAGNOSTIC] {message}")
            raise RuntimeError(message)

        print(
            "[ASSET][IMAGE_DIAGNOSTIC] 텍스트 인코더만 CPU로 고정: "
            f"nodes={changed}"
        )
        return changed

    @staticmethod
    def _apply_diagnostic_stable_model_reuse(
        workflow: dict,
        enabled: Optional[bool],
        session_key: str,
        run_key: str,
    ) -> list[dict]:
        """Pin the LoRA-complete model immediately before DCW for case D.

        The controlled diagnostic keeps the logical LoRA configuration fixed.
        This node lets repeated upstream reconstruction continue, but returns
        the first resulting ModelPatcher so case D changes only that reuse
        boundary.  DCW and sampler execution remain fresh on every prompt.
        """
        if enabled is None or not enabled:
            return []
        if not session_key or not run_key:
            raise ValueError(
                "Stable ModelPatcher 진단 session_key/run_key가 비어 있습니다: "
                f"session_key={session_key!r}, run_key={run_key!r}"
            )

        numeric_ids = []
        for node_id in workflow:
            try:
                numeric_ids.append(int(str(node_id)))
            except (TypeError, ValueError):
                continue
        next_id = max(numeric_ids, default=0) + 1
        inserted: list[dict] = []
        for node_id, node in list(workflow.items()):
            if not isinstance(node, dict) or node.get("class_type") != "DCWModelPatch":
                continue
            inputs = node.get("inputs")
            if not isinstance(inputs, dict):
                print(
                    "[ASSET][IMAGE_DIAGNOSTIC] Stable reuse 대상 DCW 입력 형식 오류: "
                    f"node={node_id}, inputs={inputs!r}"
                )
                continue
            source_model = inputs.get("model")
            if not (
                isinstance(source_model, (list, tuple))
                and len(source_model) == 2
            ):
                print(
                    "[ASSET][IMAGE_DIAGNOSTIC] Stable reuse MODEL 연결 형식 오류: "
                    f"node={node_id}, model={source_model!r}"
                )
                continue
            reuse_id = str(next_id)
            next_id += 1
            node_session_key = f"{session_key}:dcw:{node_id}"
            workflow[reuse_id] = {
                "class_type": "SoyaDiagnosticStableModelReuse_mdsoya",
                "inputs": {
                    "model": list(source_model),
                    "session_key": node_session_key,
                    "run_key": run_key,
                },
                "_meta": {"title": "Image Diagnostic Stable Model Reuse"},
            }
            inputs["model"] = [reuse_id, 0]
            inserted.append(
                {
                    "dcw_node_id": str(node_id),
                    "source_model": list(source_model),
                    "reuse_node_id": reuse_id,
                    "session_key": node_session_key,
                }
            )

        if not inserted:
            raise RuntimeError(
                "Stable ModelPatcher reuse를 삽입할 DCWModelPatch MODEL 연결을 "
                "찾지 못했습니다."
            )
        print(
            "[ASSET][IMAGE_DIAGNOSTIC] LoRA 완료 ModelPatcher 고정 재사용 삽입: "
            f"run={run_key}, nodes={inserted}"
        )
        return inserted

    @staticmethod
    def _apply_diagnostic_runtime_probes(
        workflow: dict,
        run_key: str,
    ) -> list[dict]:
        """Add pass-through state probes without replacing sampler/VAE code."""
        if not run_key:
            raise ValueError("이미지 진단 runtime probe run_key가 비어 있습니다.")

        numeric_ids = []
        for node_id in workflow:
            try:
                numeric_ids.append(int(str(node_id)))
            except (TypeError, ValueError):
                continue
        next_id = max(numeric_ids, default=0) + 1

        def allocate_id() -> str:
            nonlocal next_id
            allocated = str(next_id)
            next_id += 1
            return allocated

        inserted: list[dict] = []
        sampler_types = {"KSampler", "KSamplerAdvanced"}
        samplers: list[tuple[str, dict, dict]] = []
        for node_id, node in list(workflow.items()):
            if not isinstance(node, dict) or node.get("class_type") not in sampler_types:
                continue
            inputs = node.get("inputs")
            if isinstance(inputs, dict):
                samplers.append((str(node_id), node, inputs))
            else:
                print(
                    "[ASSET][IMAGE_DIAGNOSTIC] runtime probe sampler 입력 오류: "
                    f"node={node_id}, inputs={inputs!r}"
                )

        if not samplers:
            raise RuntimeError(
                "runtime probe를 삽입할 KSampler/KSamplerAdvanced를 찾지 못했습니다."
            )

        for sampler_id, sampler, inputs in samplers:
            model_source = inputs.get("model")
            positive_source = inputs.get("positive")
            negative_source = inputs.get("negative")
            latent_source = inputs.get("latent_image")
            required_links = {
                "model": model_source,
                "positive": positive_source,
                "negative": negative_source,
                "latent_image": latent_source,
            }
            invalid = {
                key: value
                for key, value in required_links.items()
                if not (
                    isinstance(value, (list, tuple))
                    and len(value) == 2
                )
            }
            if invalid:
                raise RuntimeError(
                    "runtime probe sampler 연결 형식 오류: "
                    f"node={sampler_id}, invalid={invalid}"
                )

            model_probe_id = allocate_id()
            workflow[model_probe_id] = {
                "class_type": "SoyaDiagnosticModelProbe_mdsoya",
                "inputs": {
                    "model": list(model_source),
                    "stage": "model_before_sampler",
                    "run_key": run_key,
                },
                "_meta": {"title": "Image Diagnostic Model State"},
            }
            inputs["model"] = [model_probe_id, 0]

            for input_name, source, stage in (
                ("positive", positive_source, "conditioning_positive"),
                ("negative", negative_source, "conditioning_negative"),
            ):
                probe_id = allocate_id()
                workflow[probe_id] = {
                    "class_type": "SoyaDiagnosticConditioningProbe_mdsoya",
                    "inputs": {
                        "conditioning": list(source),
                        "stage": stage,
                        "run_key": run_key,
                    },
                    "_meta": {"title": f"Image Diagnostic {stage}"},
                }
                inputs[input_name] = [probe_id, 0]

            latent_before_id = allocate_id()
            workflow[latent_before_id] = {
                "class_type": "SoyaDiagnosticLatentProbe_mdsoya",
                "inputs": {
                    "latent": list(latent_source),
                    "model": [model_probe_id, 0],
                    "stage": "latent_before_sampler",
                    "run_key": run_key,
                },
                "_meta": {"title": "Image Diagnostic Latent Before Sampler"},
            }
            inputs["latent_image"] = [latent_before_id, 0]

            latent_after_id = allocate_id()
            workflow[latent_after_id] = {
                "class_type": "SoyaDiagnosticLatentProbe_mdsoya",
                "inputs": {
                    "latent": [sampler_id, 0],
                    "model": [model_probe_id, 0],
                    "stage": "latent_after_sampler",
                    "run_key": run_key,
                },
                "_meta": {"title": "Image Diagnostic Latent After Sampler"},
            }
            for consumer_id, consumer in list(workflow.items()):
                if str(consumer_id) == latent_after_id or not isinstance(consumer, dict):
                    continue
                consumer_inputs = consumer.get("inputs")
                if not isinstance(consumer_inputs, dict):
                    continue
                for key, value in list(consumer_inputs.items()):
                    if (
                        isinstance(value, (list, tuple))
                        and len(value) == 2
                        and str(value[0]) == sampler_id
                        and value[1] == 0
                    ):
                        consumer_inputs[key] = [latent_after_id, 0]

            inserted.append(
                {
                    "sampler_node_id": sampler_id,
                    "sampler_class_type": str(sampler.get("class_type")),
                    "model_probe_id": model_probe_id,
                    "latent_before_probe_id": latent_before_id,
                    "latent_after_probe_id": latent_after_id,
                }
            )

        vae_types = {"VAEDecode", "VAEDecodeTiled"}
        vae_nodes = [
            (str(node_id), node)
            for node_id, node in list(workflow.items())
            if isinstance(node, dict) and node.get("class_type") in vae_types
        ]
        if not vae_nodes:
            raise RuntimeError("runtime probe를 삽입할 VAEDecode 노드를 찾지 못했습니다.")
        for vae_id, vae_node in vae_nodes:
            image_probe_id = allocate_id()
            workflow[image_probe_id] = {
                "class_type": "SoyaDiagnosticImageProbe_mdsoya",
                "inputs": {
                    "image": [vae_id, 0],
                    "stage": f"vae_output:{vae_id}",
                    "run_key": run_key,
                },
                "_meta": {"title": "Image Diagnostic VAE Output"},
            }
            for consumer_id, consumer in list(workflow.items()):
                if str(consumer_id) == image_probe_id or not isinstance(consumer, dict):
                    continue
                consumer_inputs = consumer.get("inputs")
                if not isinstance(consumer_inputs, dict):
                    continue
                for key, value in list(consumer_inputs.items()):
                    if (
                        isinstance(value, (list, tuple))
                        and len(value) == 2
                        and str(value[0]) == vae_id
                        and value[1] == 0
                    ):
                        consumer_inputs[key] = [image_probe_id, 0]
            inserted.append(
                {
                    "vae_node_id": vae_id,
                    "vae_class_type": str(vae_node.get("class_type")),
                    "image_probe_id": image_probe_id,
                }
            )

        print(
            "[ASSET][IMAGE_DIAGNOSTIC] runtime state probe 삽입 완료: "
            f"run={run_key}, nodes={inserted}"
        )
        return inserted

    async def generate(
        self,
        character: str,
        appearance: str = "",
        outfit: str = "",
        expression: str = "",
        face_id_enabled: bool = False,
        face_id_strength: float = 0.55,
        reference_subfolder: str = "",
        style_ref_enabled: bool = False,
        style_ref_strength: float = 0.55,
        style_ref_subfolder: str = "",
        lora_activate: bool = False,
        lora_data: str = "",
        pose_enabled: bool = False,
        pose_id: str = "",
        hrf_activate: bool = False,
        anima_hrf_activate: bool = False,
        moss_hrf_activate: bool = False,
        hrf_size: float = 2.0,
        hrf_restore_size: bool = True,
        hrf_control_net: bool = False,
        img_w: int = 700,
        img_h: int = 1024,
        fd_activate: bool = False,
        hd_activate: bool = False,
        ed_activate: bool = False,
        artist_preset: str = "",
        natural_language: str = "",
        lora_trigger_words: str = "",
        anima_artist_preset: str = "",
        asset_workflow_type: str = workflow_profiles.ASSET_ILXL,
        anima_lora_trigger_words: str = "",
        sdxl_lora_trigger_words: str = "",
        positive_prompt: str = None,
        negative_prompt: str = None,
        style_lora_activate: bool = False,
        style_lora_data: str = "",
        storage_group: str = "",
        storage_session: str = "",
        modal_input_paths: Optional[list[str]] = None,
        diagnostic_dcw_cwm_smc_enabled: Optional[bool] = None,
        diagnostic_model_patcher_refresh: Optional[bool] = None,
        diagnostic_stable_model_reuse: Optional[bool] = None,
        diagnostic_text_encoder_cpu: Optional[bool] = None,
        diagnostic_session_key: str = "",
        diagnostic_run_key: str = "",
        diagnostic_capture_workflow: bool = False,
        snapref_enabled: bool = False,
        snapref_dir: str = "",
        snapref_strength: float = 0.0,
        snapref_mode: str = "char",
        snapref_megapixels: float = 1.0,
        preset_selections: dict | None = None,
        model_preset: dict | None = None,
        progress_callback: Optional[Callable[[int, int], Awaitable[None]]] = None,
    ) -> dict:
        async with self._lock:
            self._is_generating = True
            try:
                return await self._generate_internal(
                    character, appearance, outfit, expression,
                    face_id_enabled, face_id_strength, reference_subfolder,
                    style_ref_enabled, style_ref_strength, style_ref_subfolder,
                    lora_activate, lora_data,
                    pose_enabled, pose_id,
                    hrf_activate, anima_hrf_activate, hrf_size, hrf_restore_size, hrf_control_net, img_w, img_h,
                    fd_activate, hd_activate, ed_activate,
                    artist_preset, natural_language, lora_trigger_words,
                    anima_artist_preset, asset_workflow_type,
                    anima_lora_trigger_words, sdxl_lora_trigger_words,
                    positive_prompt, negative_prompt,
                    style_lora_activate, style_lora_data,
                    storage_group, storage_session,
                    modal_input_paths,
                    diagnostic_dcw_cwm_smc_enabled,
                    diagnostic_model_patcher_refresh,
                    diagnostic_stable_model_reuse,
                    diagnostic_text_encoder_cpu,
                    diagnostic_session_key,
                    diagnostic_run_key,
                    diagnostic_capture_workflow,
                    snapref_enabled,
                    snapref_dir,
                    snapref_strength,
                    snapref_mode,
                    snapref_megapixels,
                    preset_selections,
                    model_preset,
                    progress_callback,
                    moss_hrf_activate=moss_hrf_activate,
                )
            finally:
                self._is_generating = False

    async def _generate_internal(
        self,
        character: str,
        appearance: str,
        outfit: str,
        expression: str,
        face_id_enabled: bool,
        face_id_strength: float,
        reference_subfolder: str,
        style_ref_enabled: bool,
        style_ref_strength: float,
        style_ref_subfolder: str,
        lora_activate: bool,
        lora_data: str,
        pose_enabled: bool,
        pose_id: str,
        hrf_activate: bool,
        anima_hrf_activate: bool,
        hrf_size: float,
        hrf_restore_size: bool,
        hrf_control_net: bool,
        img_w: int,
        img_h: int,
        fd_activate: bool,
        hd_activate: bool,
        ed_activate: bool,
        artist_preset: str,
        natural_language: str,
        lora_trigger_words: str,
        anima_artist_preset: str = "",
        asset_workflow_type: str = workflow_profiles.ASSET_ILXL,
        anima_lora_trigger_words: str = "",
        sdxl_lora_trigger_words: str = "",
        positive_prompt: str = None,
        negative_prompt: str = None,
        style_lora_activate: bool = False,
        style_lora_data: str = "",
        storage_group: str = "",
        storage_session: str = "",
        modal_input_paths: Optional[list[str]] = None,
        diagnostic_dcw_cwm_smc_enabled: Optional[bool] = None,
        diagnostic_model_patcher_refresh: Optional[bool] = None,
        diagnostic_stable_model_reuse: Optional[bool] = None,
        diagnostic_text_encoder_cpu: Optional[bool] = None,
        diagnostic_session_key: str = "",
        diagnostic_run_key: str = "",
        diagnostic_capture_workflow: bool = False,
        snapref_enabled: bool = False,
        snapref_dir: str = "",
        snapref_strength: float = 0.0,
        snapref_mode: str = "char",
        snapref_megapixels: float = 1.0,
        preset_selections: dict | None = None,
        model_preset: dict | None = None,
        progress_callback: Optional[Callable[[int, int], Awaitable[None]]] = None,
        moss_hrf_activate: bool = False,
    ) -> dict:
        if storage_group not in ("", "automatch_defaults", "character_maker", "emotion_preset_studio"):
            error_msg = f"지원하지 않는 에셋 저장 분류: {storage_group}"
            print(f"[ASSET] {error_msg}")
            return {"success": False, "error": error_msg}
        if (storage_group == "character_maker"
                and str(storage_session or "") != CHARACTER_MAKER_SINGLE_SESSION_ID
                and not re.fullmatch(r"asset-[0-9a-f]{64}", str(storage_session or ""))):
            error_msg = (
                f"캐릭터 메이커 저장 세션 ID가 유효하지 않음: {storage_session!r}"
            )
            print(f"[ASSET] {error_msg}")
            return {"success": False, "error": error_msg}
        if (storage_group == "emotion_preset_studio"
                and not re.fullmatch(r"studio-[0-9a-f]{12,64}", str(storage_session or ""))):
            error_msg = (
                f"AI 감정 프리셋 저장 세션 ID가 유효하지 않음: {storage_session!r}"
            )
            print(f"[ASSET] {error_msg}")
            return {"success": False, "error": error_msg}
        storage_outfit = (
            AUTOMATCH_DEFAULT_OUTFIT_DIR
            if storage_group == "automatch_defaults"
            else outfit
        )

        asset_workflow_type = workflow_profiles.normalize_asset_workflow_type(
            asset_workflow_type
        )
        # 선택 에셋 프로필에 맞는 워크플로우 경로로 교체
        saved_workflow_path = self.workflow_source_path
        saved_api_workflow = self._asset_api_workflow
        saved_asset_hash = self._asset_hash
        selected_workflow_path = {
            workflow_profiles.ASSET_ILXL: self.workflow_source_path,
            workflow_profiles.ASSET_ANIMA_ILXL: self.anima_workflow_source_path,
            workflow_profiles.ASSET_ANIMA_ONLY: self.anima_only_workflow_source_path,
            workflow_profiles.ASSET_MOSS: self.moss_workflow_source_path,
        }[asset_workflow_type]
        if model_preset:
            selected_workflow_path = model_preset["config"]["asset_workflow_source_paths"][asset_workflow_type]
        if not selected_workflow_path and asset_workflow_type != workflow_profiles.ASSET_ILXL:
            error_msg = f"{asset_workflow_type} 에셋 워크플로우 소스 경로가 비어 있음"
            print(f"[ASSET] {error_msg}")
            return {"success": False, "error": error_msg}
        switched_workflow = selected_workflow_path != self.workflow_source_path
        try:
            async with ASSET_WORKFLOW_PREPARE_LOCK:
                if switched_workflow:
                    self.workflow_source_path = selected_workflow_path
                    self._asset_api_workflow = None
                    self._asset_hash = ""
                try:
                    ok = await self.update_asset_workflow()
                    prepared_api_workflow = copy.deepcopy(
                        self._asset_api_workflow
                    )
                finally:
                    if switched_workflow:
                        self.workflow_source_path = saved_workflow_path
                        self._asset_api_workflow = saved_api_workflow
                        self._asset_hash = saved_asset_hash
            if not ok:
                error_msg = "워크플로우 준비 실패 (소스 경로 및 mode_workflow 폴더 모두 탐색 실패)"
                print(f"[ASSET] {error_msg}")
                return {"success": False, "error": error_msg}

            if model_preset:
                from illustration_json import enabled_lora_fields, update_workflow_json_settings
                prepared_api_workflow = update_workflow_json_settings(
                    prepared_api_workflow, enabled_lora_fields(
                        model_preset["workflows"][asset_workflow_type]["fields"]))

            pose_data = None
            if pose_enabled and pose_id:
                pose_data = self._load_pose_data(pose_id)

            if positive_prompt is not None and negative_prompt is not None:
                positive, negative = positive_prompt, negative_prompt
                print(f"[ASSET] 프론트엔드 pre-built 프롬프트 사용 (길이: {len(positive)})")
            else:
                positive, negative = self.build_prompts(
                    appearance, outfit, expression,
                    face_id_enabled=face_id_enabled,
                    face_id_strength=face_id_strength,
                    face_id_dir=reference_subfolder,
                    style_ref_enabled=style_ref_enabled,
                    style_ref_strength=style_ref_strength,
                    style_ref_dir=style_ref_subfolder,
                    lora_activate=lora_activate,
                    lora_data=lora_data,
                    pose_enabled=pose_enabled,
                    pose_data=pose_data,
                    hrf_activate=hrf_activate,
                    anima_hrf_activate=anima_hrf_activate,
                    moss_hrf_activate=moss_hrf_activate,
                    hrf_size=hrf_size,
                    hrf_restore_size=hrf_restore_size,
                    hrf_control_net=hrf_control_net,
                    img_w=img_w,
                    img_h=img_h,
                    fd_activate=fd_activate,
                    hd_activate=hd_activate,
                    ed_activate=ed_activate,
                    artist_preset=artist_preset,
                    natural_language=natural_language,
                    lora_trigger_words=lora_trigger_words,
                    anima_artist_preset=anima_artist_preset,
                    asset_workflow_type=asset_workflow_type,
                    anima_lora_trigger_words=anima_lora_trigger_words,
                    sdxl_lora_trigger_words=sdxl_lora_trigger_words,
                    style_lora_activate=style_lora_activate,
                    style_lora_data=style_lora_data,
                    snapref_enabled=snapref_enabled,
                    snapref_dir=snapref_dir,
                    snapref_strength=snapref_strength,
                    snapref_mode=snapref_mode,
                    snapref_megapixels=snapref_megapixels,
                    **{key: (preset_selections or {}).get(key, "") for key in (
                        "quality_preset", "composition_preset", "negative_preset",
                        "character_negative_preset", "anima_quality_preset", "anima_negative_preset", "background_preset",
                    )},
                )
            if not positive:
                return {"success": False, "error": "프롬프트가 비어있음"}

            # Embed original references into JSON at the shared generation boundary.
            effective_snapref = bool(snapref_enabled and workflow_profiles.asset_capabilities(asset_workflow_type)["reference"])
            if snapref_enabled and not effective_snapref:
                print(f"[ASSET] {asset_workflow_type}에서 지원하지 않는 Ref 이미지 옵션 무시")
            from illustration_json import is_illustration_json_workflow
            json_workflow = is_illustration_json_workflow(prepared_api_workflow)
            if positive.lstrip().startswith("{") and not json_workflow:
                return {"success": False, "error": "JSON 에셋 워크플로우를 설치하고 선택해 주세요."}
            if json_workflow:
                from asset_json import prepare_asset_prompt
                positive = prepare_asset_prompt(
                    positive, negative, snapref_enabled=effective_snapref, snapref_dir=snapref_dir,
                    snapref_strength=snapref_strength, snapref_mode=snapref_mode,
                    snapref_megapixels=snapref_megapixels,
                    reference_job=preset_selections,
                )
            if not json_workflow and effective_snapref and not snapref_dir:
                print(f"[ASSET] Ref 이미지 생성 실패: 참조 경로 없음, character={character!r}")
                return {"success": False, "error": "Ref 이미지를 선택해 주세요."}
            if not json_workflow and (effective_snapref or "[SNAPREF]" in positive or "[SNAPREF_ENABLED]" in positive):
                from modes.llm_prompt_edit import parse_blocks, _replace_or_insert_block

                blocks = parse_blocks(positive)
                positive = re.sub(r'(?m)^\[SNAPREF_(?:ENABLED|DIR|STRENGTH|MODE|MEGAPIXELS)\][ \t]*\r?\n[^\r\n]*(?:\r?\n)?', '', positive).lstrip()
                if workflow_profiles.asset_capabilities(asset_workflow_type)["anima"]:
                    reference_settings = json.loads(blocks["SNAPREF"]) if "SNAPREF" in blocks else {
                        "strength": float(blocks.get("SNAPREF_STRENGTH", snapref_strength)),
                        "mode": blocks.get("SNAPREF_MODE", snapref_mode),
                        "megapixels": float(blocks.get("SNAPREF_MEGAPIXELS", snapref_megapixels)),
                    }
                    reference_settings.update(enabled=effective_snapref, dir=snapref_dir if effective_snapref else "")
                    positive = _replace_or_insert_block(
                        positive, "SNAPREF", json.dumps(reference_settings, ensure_ascii=False),
                    )
                else:
                    positive = re.sub(r'(?m)^\[SNAPREF\][ \t]*\r?\n[^\r\n]*(?:\r?\n)?', '', positive).lstrip()

            # seed=-1이면 매 생성마다 랜덤값으로 치환
            def _replace_seed(m):
                import random
                return "[SEED]\n" + str(random.randint(0, 2**32 - 1))
            positive = re.sub(r'\[SEED\]\n-1(?!\d)', _replace_seed, positive)

            self._log("generate_start", {
                "character": character, "outfit": outfit, "expression": expression,
                "positive_preview": positive[:100],
            })

            if self.notify_frontend_func:
                await self.notify_frontend_func("asset_generation_started", {
                    "character": character, "outfit": outfit, "expression": expression,
                    "asset_workspace": self.asset_workspace,
                })

            if self.build_prompt_with_workflow_func:
                workflow = self.build_prompt_with_workflow_func(
                    prepared_api_workflow, positive, negative,
                )
            else:
                workflow = copy.deepcopy(prepared_api_workflow)
                for nid, ninfo in workflow.items():
                    if not isinstance(ninfo, dict):
                        continue
                    title = ninfo.get("_meta", {}).get("title", "")
                    if title == "긍정프롬프트":
                        ninfo["inputs"]["value"] = positive
                    elif title == "부정프롬프트":
                        ninfo["inputs"]["value"] = negative

            diagnostic_model_patch = self._apply_diagnostic_model_patch_override(
                workflow,
                diagnostic_dcw_cwm_smc_enabled,
            )
            diagnostic_text_encoder_override = (
                self._apply_diagnostic_text_encoder_cpu_override(
                    workflow,
                    diagnostic_text_encoder_cpu,
                )
            )
            diagnostic_stable_reuse = self._apply_diagnostic_stable_model_reuse(
                workflow,
                diagnostic_stable_model_reuse,
                diagnostic_session_key,
                diagnostic_run_key,
            )
            diagnostic_model_refresh = self._apply_diagnostic_model_patcher_refresh(
                workflow,
                diagnostic_model_patcher_refresh,
            )
            diagnostic_runtime_probes = (
                self._apply_diagnostic_runtime_probes(
                    workflow,
                    diagnostic_run_key,
                )
                if diagnostic_run_key
                else []
            )

            final_positive = positive
            final_negative = negative
            for nid, ninfo in workflow.items():
                if not isinstance(ninfo, dict):
                    continue
                title = ninfo.get("_meta", {}).get("title", "")
                if title == "긍정프롬프트":
                    final_positive = ninfo.get("inputs", {}).get("value", positive)
                elif title == "부정프롬프트":
                    final_negative = ninfo.get("inputs", {}).get("value", negative)

            # 프롬프트 주입된 workflow를 asset_api.json에도 저장
            if self._save_generated_workflow_cache:
                self._save_cached_api(workflow)

            if self.submit_workflow_func:
                async def _on_progress(value, max_value):
                    if progress_callback:
                        await progress_callback(value, max_value)
                    if self.notify_frontend_func:
                        await self.notify_frontend_func("asset_generation_progress", {
                            "value": value, "max": max_value,
                            "character": character, "outfit": outfit, "expression": expression,
                            "asset_workspace": self.asset_workspace,
                        })

                submit_kwargs = {"progress_callback": _on_progress}
                if modal_input_paths:
                    submit_kwargs["input_paths"] = modal_input_paths
                # Measure each image independently, after the application queue wait.
                generation_started = time.perf_counter()
                img_bytes, error = await self.submit_workflow_func(
                    workflow,
                    **submit_kwargs,
                )
            else:
                return {"success": False, "error": "submit_workflow_func 미설정"}

            stable_model_reuse = []
            if isinstance(error, dict) and "_stable_model_reuse" in error:
                raw_reuse_traces = error.get("_stable_model_reuse")
                if isinstance(raw_reuse_traces, list):
                    stable_model_reuse = copy.deepcopy(raw_reuse_traces)
                else:
                    print(
                        "[ASSET] Stable ModelPatcher 계측 전달 형식 오류: "
                        f"type={type(raw_reuse_traces).__name__}, "
                        f"value={raw_reuse_traces!r}"
                    )

            if not img_bytes:
                error_msg = error if isinstance(error, str) else "이미지 생성 실패"
                print(f"[ASSET] 에셋 생성 실패 - 캐릭터: {character}, 복장: {outfit}, 표정: {expression}")
                print(f"[ASSET] 실패 사유: {error_msg}")
                if isinstance(error, dict):
                    print(f"[ASSET] 상세 에러: {json.dumps(error, ensure_ascii=False, indent=2)}")
                self._log("generate_failed", {"error": error_msg})
                if self.notify_frontend_func:
                    await self.notify_frontend_func("asset_generation_completed", {
                        "status": "error", "error": error_msg,
                        "character": character, "outfit": outfit, "expression": expression,
                        "asset_workspace": self.asset_workspace,
                    })
                failed_result = {"success": False, "error": error_msg}
                if diagnostic_dcw_cwm_smc_enabled is not None:
                    failed_result["diagnostic_model_patch"] = diagnostic_model_patch
                if diagnostic_model_patcher_refresh is not None:
                    failed_result["diagnostic_model_patcher_refresh"] = (
                        diagnostic_model_refresh
                    )
                if diagnostic_stable_model_reuse is not None:
                    failed_result["diagnostic_stable_model_reuse"] = (
                        diagnostic_stable_reuse
                    )
                if diagnostic_text_encoder_cpu is not None:
                    failed_result["diagnostic_text_encoder_cpu"] = (
                        diagnostic_text_encoder_override
                    )
                if diagnostic_run_key:
                    failed_result["diagnostic_runtime_probes"] = (
                        diagnostic_runtime_probes
                    )
                return failed_result

            if storage_group == "character_maker":
                save_dir = os.path.join(
                    CHARACTER_MAKER_TEMP_DIR,
                    storage_session,
                    "images",
                )
            elif storage_group == "emotion_preset_studio":
                save_dir = os.path.join(
                    EMOTION_PRESET_STUDIO_DIR,
                    storage_session,
                    "images",
                )
            else:
                save_dir = os.path.join(
                    self.asset_dir,
                    self._safe_dirname(character),
                    self._safe_dirname(storage_outfit),
                    self._safe_dirname(expression),
                )
            os.makedirs(save_dir, exist_ok=True)

            filename = f"{int(time.time())}_{uuid.uuid4().hex[:6]}.webp"
            filepath = os.path.join(save_dir, filename)

            try:
                from PIL import Image
                from io import BytesIO
                img = Image.open(BytesIO(img_bytes))
                save_img = img if img.mode == "RGBA" else img.convert("RGB")
                save_img.save(filepath, format="WEBP", quality=90, method=4)
            except Exception as webp_error:
                print(
                    f"[ASSET] WEBP 저장 실패, PNG 원본 저장 시도: "
                    f"path={filepath}, error={type(webp_error).__name__}: {webp_error}"
                )
                traceback.print_exc()
                filename = f"{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
                filepath = os.path.join(save_dir, filename)
                with open(filepath, "wb") as f:
                    f.write(img_bytes)

            generation_time = round(time.perf_counter() - generation_started, 3)
            created_at = time.time()
            prompt_record_path = os.path.join(save_dir, f"{os.path.splitext(filename)[0]}_prompt.json")
            tracked_region_mask = error.get("tracked_region_mask") if isinstance(error, dict) else None
            try:
                with open(prompt_record_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "positive": final_positive,
                        "negative": final_negative,
                        "character": character,
                        "appearance": appearance,
                        "outfit": outfit,
                        "expression": expression,
                        "storage_group": storage_group,
                        "storage_outfit": storage_outfit,
                        "asset_workspace": self.asset_workspace,
                        "stable_model_reuse": stable_model_reuse,
                        "generation_time": generation_time,
                        "created_at": created_at,
                        # Tells a real "기본" outfit apart from studio images made before labels were recorded.
                        **({"labels_recorded": True} if (preset_selections or {}).get("labels_recorded") is True else {}),
                        **({"tracked_region_mask": tracked_region_mask} if tracked_region_mask else {}),
                    }, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[ASSET] 프롬프트 기록 저장 실패: {prompt_record_path} ({e})")
                traceback.print_exc()
                if storage_group in ("character_maker", "emotion_preset_studio"):
                    try:
                        if os.path.isfile(filepath):
                            os.remove(filepath)
                    except Exception as cleanup_error:
                        print(
                            f"[ASSET] 임시 생성 실패 이미지 정리 실패: "
                            f"path={filepath}, error={cleanup_error}"
                        )
                        traceback.print_exc()
                    return {
                        "success": False,
                        "error": "임시 프롬프트 기록 저장 실패",
                    }

            self._log("generate_saved", {
                "character": character, "outfit": outfit, "expression": expression,
                "filename": filename, "size": len(img_bytes),
            })

            if self.notify_frontend_func:
                await self.notify_frontend_func("asset_generation_completed", {
                    "status": "success",
                    "character": character, "outfit": outfit, "expression": expression,
                    "filename": filename,
                    "storage_group": storage_group,
                    "storage_outfit": storage_outfit,
                    "asset_workspace": self.asset_workspace,
                    "generation_time": generation_time,
                })

            result = {
                "success": True,
                "filename": filename,
                "character": character,
                "outfit": outfit,
                "expression": expression,
                "storage_group": storage_group,
                "storage_outfit": storage_outfit,
                "asset_workspace": self.asset_workspace,
                "generation_time": generation_time,
            }
            if storage_group in ("character_maker", "emotion_preset_studio"):
                result["local_path"] = filepath
                result["prompt_record_path"] = prompt_record_path
                result["stable_model_reuse"] = stable_model_reuse
            if diagnostic_dcw_cwm_smc_enabled is not None:
                result["diagnostic_model_patch"] = diagnostic_model_patch
            if diagnostic_model_patcher_refresh is not None:
                result["diagnostic_model_patcher_refresh"] = (
                    diagnostic_model_refresh
                )
            if diagnostic_stable_model_reuse is not None:
                result["diagnostic_stable_model_reuse"] = (
                    diagnostic_stable_reuse
                )
            if diagnostic_text_encoder_cpu is not None:
                result["diagnostic_text_encoder_cpu"] = (
                    diagnostic_text_encoder_override
                )
            if diagnostic_run_key:
                result["diagnostic_runtime_probes"] = diagnostic_runtime_probes
            if diagnostic_capture_workflow:
                # Evidence only: return the exact API graph already submitted.
                # This does not alter, clone, or instrument the graph itself.
                result["diagnostic_workflow"] = workflow
                # QueueManager가 즉시 pop해 QueueItem에만 보관한다. 저장된 WebP를
                # 다시 읽으면 손실 압축 차이를 생성 차이로 오판할 수 있으므로,
                # 비교 진단에서만 Comfy가 반환한 원본 바이트를 함께 넘긴다.
                result["_diagnostic_image_bytes"] = img_bytes
            return result
        finally:
            # 임시 선택 워크플로우 경로 복원
            if self.workflow_source_path != saved_workflow_path:
                self.workflow_source_path = saved_workflow_path

    # ─── 폴더/이미지 관리 ─────────────────────────────────
    @staticmethod
    def _load_pose_data(pose_id: str) -> Optional[dict]:
        pose_dir = os.path.join(data_root(BASE_DIR), "pose_data")
        json_path = os.path.join(pose_dir, f"{pose_id}.json")
        if not os.path.isfile(json_path):
            return None
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    @staticmethod
    def _safe_dirname(name: str) -> str:
        safe = "".join(c for c in name if c.isalnum() or c in (' ', '_', '-', '.')).strip()
        return safe or f"unknown_{hash(name) % 10000}"

    @staticmethod
    def _asset_prompt_path(image_dir: str, filename: str) -> str:
        return os.path.join(
            image_dir,
            f"{os.path.splitext(filename)[0]}_prompt.json",
        )

    @staticmethod
    def _load_asset_prompt_metadata(image_dir: str, filename: str) -> dict:
        prompt_path = AssetMode._asset_prompt_path(image_dir, filename)
        if not os.path.isfile(prompt_path):
            return {}
        try:
            with open(prompt_path, "r", encoding="utf-8") as prompt_file:
                payload = json.load(prompt_file)
            if not isinstance(payload, dict):
                print(
                    "[ASSET_MEDIA] 프롬프트 메타데이터 형식 오류: "
                    f"path={prompt_path!r}, type={type(payload).__name__}"
                )
                return {}
            return payload
        except Exception as exc:
            print(
                "[ASSET_MEDIA] 프롬프트 메타데이터 로드 실패: "
                f"path={prompt_path!r}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            return {}

    @staticmethod
    def _looks_like_supported_animation_container(path: str) -> bool:
        """Avoid opening obvious non-images while still detecting legacy animations."""
        extension = os.path.splitext(path)[1].lower()
        if extension not in ASSET_ANIMATION_EXTENSIONS:
            return False
        try:
            with open(path, "rb") as media_file:
                header = media_file.read(16)
        except Exception as exc:
            print(
                "[ASSET_MEDIA] 애니메이션 헤더 읽기 실패: "
                f"path={path!r}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            return False
        if extension == ".webp":
            return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP"
        return len(header) >= 12 and header[4:8] == b"ftyp"

    @classmethod
    def _is_animated_asset(cls, path: str, prompt_data: dict | None = None) -> bool:
        if isinstance(prompt_data, dict) and "is_video_animation" in prompt_data:
            return prompt_data.get("is_video_animation") is True
        if not cls._looks_like_supported_animation_container(path):
            return False
        try:
            stat = os.stat(path)
            cache_key = os.path.realpath(path)
            cached = _ASSET_ANIMATION_CACHE.get(cache_key)
            signature = (stat.st_mtime_ns, stat.st_size)
            if cached and cached[:2] == signature:
                return cached[2]
            from PIL import Image

            with Image.open(path) as media:
                animated = bool(getattr(media, "is_animated", False))
            _ASSET_ANIMATION_CACHE[cache_key] = (*signature, animated)
            return animated
        except Exception as exc:
            print(
                "[ASSET_MEDIA] 애니메이션 판별 실패: "
                f"path={path!r}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            return False

    def _resolve_asset_reference_parts(self, reference: dict) -> tuple[dict, str, str]:
        if not isinstance(reference, dict):
            print(f"[ASSET_VIDEO] 에셋 참조 형식 오류: value={reference!r}")
            raise ValueError("에셋 영상 참조가 올바르지 않습니다")
        normalized = {
            "kind": "asset",
            "character": str(reference.get("character") or "").strip(),
            "outfit": str(reference.get("outfit") or "").strip(),
            "expression": str(reference.get("expression") or "").strip(),
            "filename": str(reference.get("filename") or "").strip(),
        }
        for field in ("character", "outfit", "expression"):
            value = normalized[field]
            if not value or self._safe_dirname(value) != value:
                print(
                    "[ASSET_VIDEO] 에셋 참조 디렉터리명 오류: "
                    f"field={field}, value={value!r}, reference={reference!r}"
                )
                raise ValueError("에셋 영상 참조 경로가 올바르지 않습니다")
        filename = normalized["filename"]
        extension = os.path.splitext(filename)[1].lower()
        if (
            not filename
            or os.path.basename(filename) != filename
            or filename in (".", "..")
            or extension not in ASSET_MEDIA_EXTENSIONS
        ):
            print(
                "[ASSET_VIDEO] 에셋 참조 파일명 오류: "
                f"filename={filename!r}, reference={reference!r}"
            )
            raise ValueError("에셋 영상 참조 파일명이 올바르지 않습니다")
        image_dir = os.path.realpath(os.path.join(
            self.asset_dir,
            normalized["character"],
            normalized["outfit"],
            normalized["expression"],
        ))
        asset_root = os.path.realpath(self.asset_dir)
        try:
            if os.path.commonpath([asset_root, image_dir]) != asset_root:
                raise ValueError("에셋 루트 밖 경로")
        except Exception as exc:
            print(
                "[ASSET_VIDEO] 에셋 참조 경로 검증 실패: "
                f"root={asset_root!r}, directory={image_dir!r}, error={exc}"
            )
            traceback.print_exc()
            raise ValueError("에셋 영상 참조 경로가 안전하지 않습니다") from exc
        image_path = os.path.realpath(os.path.join(image_dir, filename))
        if os.path.dirname(image_path) != image_dir or not os.path.isfile(image_path):
            print(
                "[ASSET_VIDEO] 에셋 참조 파일 없음: "
                f"reference={normalized!r}, path={image_path!r}"
            )
            raise FileNotFoundError("영상화할 에셋 파일을 찾지 못했습니다")
        return normalized, image_dir, image_path

    def resolve_video_reference(self, reference: dict) -> dict:
        normalized, image_dir, image_path = self._resolve_asset_reference_parts(reference)
        prompt_data = self._load_asset_prompt_metadata(
            image_dir,
            normalized["filename"],
        )
        return {
            "reference": normalized,
            "path": image_path,
            "positive": str(prompt_data.get("positive") or "").strip(),
            "info": prompt_data,
            "is_animated": self._is_animated_asset(image_path, prompt_data),
            "label": (
                f"{normalized['outfit']} / {normalized['expression']} / "
                f"{normalized['filename']}"
            ),
        }

    def list_video_references(self, character: str) -> list[dict]:
        safe_character = self._safe_dirname(str(character or "").strip())
        if not character or safe_character != character:
            print(f"[ASSET_VIDEO] 참조 목록 캐릭터명 오류: character={character!r}")
            raise ValueError("에셋 캐릭터명이 올바르지 않습니다")
        char_dir = os.path.join(self.asset_dir, safe_character)
        if not os.path.isdir(char_dir):
            print(f"[ASSET_VIDEO] 참조 목록 캐릭터 폴더 없음: path={char_dir!r}")
            return []
        references = []
        for outfit in sorted(os.listdir(char_dir)):
            outfit_dir = os.path.join(char_dir, outfit)
            if outfit in ("Lora", AUTOMATCH_DEFAULT_OUTFIT_DIR) or not os.path.isdir(outfit_dir):
                continue
            for expression in sorted(os.listdir(outfit_dir)):
                expression_dir = os.path.join(outfit_dir, expression)
                if not os.path.isdir(expression_dir):
                    continue
                listing = self.list_images(character, outfit, expression)
                for media in listing.get("images", []):
                    reference = {
                        "kind": "asset",
                        "character": character,
                        "outfit": outfit,
                        "expression": expression,
                        "filename": media["filename"],
                    }
                    references.append({
                        "reference": reference,
                        "label": f"{outfit} / {expression} / {media['filename']}",
                        "is_animated": bool(media.get("is_animated")),
                        "mtime": os.path.getmtime(media["local_path"]),
                    })
        references.sort(key=lambda item: item["mtime"], reverse=True)
        return references

    def get_video_poster_path(self, reference: dict) -> str:
        resolved = self.resolve_video_reference(reference)
        source_path = resolved["path"]
        if not resolved["is_animated"]:
            return source_path
        image_dir = os.path.dirname(source_path)
        poster_dir = os.path.join(image_dir, "_posters")
        os.makedirs(poster_dir, exist_ok=True)
        poster_path = os.path.join(
            poster_dir,
            f"{os.path.splitext(os.path.basename(source_path))[0]}.webp",
        )
        try:
            if (
                not os.path.isfile(poster_path)
                or os.path.getmtime(poster_path) < os.path.getmtime(source_path)
            ):
                from PIL import Image

                with Image.open(source_path) as media:
                    if getattr(media, "is_animated", False):
                        media.seek(0)
                    poster = media.convert("RGB")
                temp_path = f"{poster_path}.{uuid.uuid4().hex[:8]}.tmp"
                try:
                    poster.save(temp_path, format="WEBP", quality=82, method=4)
                    os.replace(temp_path, poster_path)
                finally:
                    if os.path.isfile(temp_path):
                        os.remove(temp_path)
                print(
                    "[ASSET_VIDEO] 애니메이션 poster 생성: "
                    f"source={source_path!r}, poster={poster_path!r}"
                )
            return poster_path
        except Exception as exc:
            print(
                "[ASSET_VIDEO] 애니메이션 poster 생성 실패: "
                f"source={source_path!r}, poster={poster_path!r}, "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            raise

    def commit_video_result(
        self,
        source_reference: dict,
        main_path: str,
        raw_path: str,
        extension: str,
        metadata: dict,
    ) -> dict:
        """Commit a completed animation beside its source without replacing it."""
        normalized, image_dir, source_path = self._resolve_asset_reference_parts(
            source_reference
        )
        normalized_extension = str(extension or "").lower()
        if normalized_extension not in ASSET_ANIMATION_EXTENSIONS:
            print(
                "[ASSET_VIDEO] 결과 확장자 오류: "
                f"extension={extension!r}, source={normalized!r}"
            )
            raise ValueError("에셋 영상 결과는 AVIF 또는 WebP여야 합니다")
        for label, staged_path in (("합성본", main_path), ("원본", raw_path)):
            if not os.path.isfile(staged_path):
                print(
                    f"[ASSET_VIDEO] 스테이징 {label} 없음: "
                    f"path={staged_path!r}, source={normalized!r}"
                )
                raise FileNotFoundError(f"에셋 영상 {label} 결과가 없습니다")

        requested_base = str((metadata or {}).get("base_name") or "").strip()
        safe_base = re.sub(r"[^A-Za-z0-9_-]", "", requested_base)
        if not safe_base:
            safe_base = f"video_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        raw_dir = os.path.join(image_dir, "_raw")
        filename = f"{safe_base}{normalized_extension}"
        target_path = os.path.join(image_dir, filename)
        prompt_path = self._asset_prompt_path(image_dir, filename)
        target_raw_path = os.path.join(raw_dir, filename)
        while any(os.path.exists(path) for path in (
            target_path,
            prompt_path,
            target_raw_path,
        )):
            filename = f"{safe_base}_{uuid.uuid4().hex[:6]}{normalized_extension}"
            target_path = os.path.join(image_dir, filename)
            prompt_path = self._asset_prompt_path(image_dir, filename)
            target_raw_path = os.path.join(raw_dir, filename)

        os.makedirs(raw_dir, exist_ok=True)
        created_paths: list[str] = []
        try:
            os.replace(main_path, target_path)
            created_paths.append(target_path)
            os.replace(raw_path, target_raw_path)
            created_paths.append(target_raw_path)
            instruction_source = str(
                (metadata or {}).get("instruction_source") or ""
            ).strip().lower()
            raw_auto_instruction = (metadata or {}).get("auto_instruction")
            auto_instruction = (
                raw_auto_instruction if isinstance(raw_auto_instruction, bool) else None
            )
            if raw_auto_instruction is not None and auto_instruction is None:
                print(
                    "[ASSET_VIDEO] AI 자동 연출 값 형식 오류, 출처 미상으로 보존: "
                    f"value={raw_auto_instruction!r}, source={normalized!r}"
                )
            if instruction_source not in {"user", "llm"}:
                if instruction_source:
                    print(
                        "[ASSET_VIDEO] 연출 지시 출처 값 오류, 실행 모드로 복구: "
                        f"value={instruction_source!r}, auto_instruction={auto_instruction!r}, "
                        f"source={normalized!r}"
                    )
                instruction_source = (
                    "llm" if auto_instruction else "user"
                    if isinstance(auto_instruction, bool)
                    else ""
                )
            prompt_record = {
                "positive": str((metadata or {}).get("positive") or ""),
                "negative": str((metadata or {}).get("negative") or ""),
                "character": normalized["character"],
                "appearance": "",
                "outfit": normalized["outfit"],
                "expression": normalized["expression"],
                "is_video_animation": True,
                "video_source_filename": normalized["filename"],
                "video_source_ref": normalized,
                "video_last_ref": copy.deepcopy((metadata or {}).get("last_ref") or {}),
                "video_mode": str((metadata or {}).get("mode") or ""),
                "video_duration_seconds": float((metadata or {}).get("duration") or 0),
                "video_fps": int((metadata or {}).get("fps") or 0),
                "video_seed": (metadata or {}).get("video_seed"),
                "video_width": int((metadata or {}).get("output_width") or 0),
                "video_height": int((metadata or {}).get("output_height") or 0),
                "video_upscale_enabled": bool((metadata or {}).get("upscale_enabled")),
                "video_upscale_scale": int((metadata or {}).get("upscale_scale") or 1),
                "video_upscale_model": str((metadata or {}).get("upscale_model") or ""),
                "video_output_format_requested": str(
                    (metadata or {}).get("output_format") or normalized_extension.lstrip(".")
                ),
                "video_target_size_bytes": int(
                    (metadata or {}).get("target_size_bytes") or 0
                ),
                "video_output_size_bytes": int(
                    (metadata or {}).get("output_size_bytes") or 0
                ),
                "video_encode_quality": int((metadata or {}).get("quality") or 0),
                "video_reprocess_source": (
                    normalized["filename"]
                    if str((metadata or {}).get("job_kind") or "")
                    == "existing_animation"
                    else ""
                ),
                "video_instruction": str((metadata or {}).get("instruction") or ""),
                "video_instruction_original": str(
                    (metadata or {}).get("instruction_original") or ""
                ),
                "video_instruction_source": instruction_source,
                "video_auto_instruction": auto_instruction,
                "video_visual_context": str(
                    (metadata or {}).get("visual_context") or ""
                ),
                "video_visual_context_source": str(
                    (metadata or {}).get("visual_context_source") or "image"
                ),
                "llm_trace": [
                    str(item)
                    for item in ((metadata or {}).get("llm_trace") or [])
                    if str(item).strip()
                ],
                "animation_format": normalized_extension.lstrip("."),
                "created_at": float((metadata or {}).get("created_at") or time.time()),
            }
            with open(prompt_path, "x", encoding="utf-8") as prompt_file:
                json.dump(prompt_record, prompt_file, ensure_ascii=False, indent=2)
                prompt_file.flush()
                os.fsync(prompt_file.fileno())
            created_paths.append(prompt_path)
            _ASSET_ANIMATION_CACHE.pop(os.path.realpath(target_path), None)
            print(
                "[ASSET_VIDEO] 새 영상 에셋 저장 완료: "
                f"source={source_path!r}, result={target_path!r}, raw={target_raw_path!r}"
            )
            return {
                "success": True,
                "character": normalized["character"],
                "outfit": normalized["outfit"],
                "expression": normalized["expression"],
                "filename": filename,
                "source_filename": normalized["filename"],
                "is_video_animation": True,
            }
        except Exception as exc:
            print(
                "[ASSET_VIDEO] 새 영상 에셋 저장 실패: "
                f"source={normalized!r}, target={target_path!r}, "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            for created_path in reversed(created_paths):
                try:
                    if os.path.isfile(created_path):
                        os.remove(created_path)
                except Exception as cleanup_exc:
                    print(
                        "[ASSET_VIDEO] 실패 결과 정리 실패: "
                        f"path={created_path!r}, error={cleanup_exc}"
                    )
                    traceback.print_exc()
            raise

    @staticmethod
    def update_prompt_negative_metadata(
        prompt_path: str,
        negative_prompt: str,
    ) -> dict:
        """이미지 프롬프트 메타데이터의 현재 부정 프롬프트를 갱신한다."""
        existing = {}
        if os.path.isfile(prompt_path):
            try:
                with open(prompt_path, "r", encoding="utf-8") as prompt_file:
                    existing = json.load(prompt_file)
            except Exception as exc:
                print(
                    "[ASSET_MODE] 부정 프롬프트 적용 전 메타데이터 로드 실패: "
                    f"path={prompt_path!r}, error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()
                raise
            if not isinstance(existing, dict):
                print(
                    "[ASSET_MODE] 부정 프롬프트 적용 실패: 메타데이터가 객체가 아님 "
                    f"path={prompt_path!r}, type={type(existing).__name__}"
                )
                raise ValueError("이미지 프롬프트 메타데이터 형식이 올바르지 않습니다")
        else:
            print(
                "[ASSET_MODE] 부정 프롬프트 메타데이터 신규 생성: "
                f"path={prompt_path!r}"
            )

        existing["negative"] = negative_prompt
        # EDIT 결과는 직전 EDIT용 부정 프롬프트를 우선 표시한다. 일괄 적용 후에도
        # 이전 값이 모달을 가리지 않도록 EDIT 메타데이터도 같은 값으로 맞춘다.
        if existing.get("is_edited") or "edit_negative_prompt" in existing:
            existing["edit_negative_prompt"] = negative_prompt

        try:
            with open(prompt_path, "w", encoding="utf-8") as prompt_file:
                json.dump(existing, prompt_file, ensure_ascii=False, indent=2)
        except Exception as exc:
            print(
                "[ASSET_MODE] 부정 프롬프트 메타데이터 저장 실패: "
                f"path={prompt_path!r}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            raise
        return existing

    def list_images(self, character: str, outfit: str, expression: str) -> dict:
        img_dir = os.path.join(
            self.asset_dir,
            self._safe_dirname(character),
            self._safe_dirname(outfit),
            self._safe_dirname(expression),
        )
        if not os.path.isdir(img_dir):
            return {"images": [], "representative": ""}

        rep_path = os.path.join(img_dir, "_representative.json")
        representative = ""
        if os.path.isfile(rep_path):
            try:
                with open(rep_path, "r", encoding="utf-8") as f:
                    representative = json.load(f).get("filename", "")
            except Exception:
                pass

        images = []
        for fname in sorted(os.listdir(img_dir)):
            if not self._is_asset_media_file(img_dir, fname):
                continue
            fpath = os.path.join(img_dir, fname)
            prompt_data = self._load_asset_prompt_metadata(img_dir, fname)
            is_animated = self._is_animated_asset(fpath, prompt_data)

            images.append({
                "filename": fname,
                "is_representative": fname == representative,
                "is_animated": is_animated,
                "is_video_animation": bool(
                    prompt_data.get("is_video_animation", is_animated)
                ),
                "has_prompt": bool(prompt_data),
                "positive": prompt_data.get("positive", ""),
                "negative": prompt_data.get("negative", ""),
                "tracked_region_mask": prompt_data.get("tracked_region_mask", ""),
                "prompt_character": prompt_data.get("character", ""),
                "prompt_appearance": prompt_data.get("appearance", ""),
                "prompt_outfit": prompt_data.get("outfit", ""),
                "prompt_expression": prompt_data.get("expression", ""),
                "is_edited": bool(prompt_data.get("is_edited", False)),
                "edit_prompt": prompt_data.get("edit_prompt", ""),
                "edit_prompt_original": prompt_data.get("edit_prompt_original", ""),
                "edit_negative_prompt": prompt_data.get("edit_negative_prompt", ""),
                "edit_source_filename": prompt_data.get("edit_source_filename", ""),
                "edit_model": prompt_data.get("edit_model", ""),
                "edited_at": prompt_data.get("edited_at", ""),
                "video_instruction": prompt_data.get("video_instruction", ""),
                "video_instruction_original": prompt_data.get(
                    "video_instruction_original", ""
                ),
                "video_instruction_source": prompt_data.get(
                    "video_instruction_source", ""
                ),
                "video_auto_instruction": prompt_data.get("video_auto_instruction"),
                "video_visual_context": prompt_data.get("video_visual_context", ""),
                "video_visual_context_source": prompt_data.get(
                    "video_visual_context_source", ""
                ),
                "video_fps": prompt_data.get("video_fps") or 0,
                "video_duration_seconds": prompt_data.get("video_duration_seconds") or 0,
                "video_width": prompt_data.get("video_width") or 0,
                "video_height": prompt_data.get("video_height") or 0,
                "file_size_bytes": os.path.getsize(fpath),
                "created_at": prompt_data.get("created_at"),
                "generation_time": prompt_data.get("generation_time"),
                "mtime": os.path.getmtime(fpath),
                "local_path": fpath,
            })
        return {"images": images, "representative": representative}

    @staticmethod
    def _preferred_image_filename(image_listing: dict) -> str:
        images = image_listing.get("images", []) if isinstance(image_listing, dict) else []
        filenames = [item.get("filename", "") for item in images if item.get("filename")]
        representative = image_listing.get("representative", "") if isinstance(image_listing, dict) else ""
        if representative and representative in filenames:
            return representative
        return filenames[0] if filenames else ""

    def list_automatch_compare_images(
        self,
        character: str,
        outfit: str,
        include_existing: bool = False,
    ) -> dict:
        """오토매치 비교 이미지의 명시적 우선순위를 반환한다.

        선택 복장의 ILXL 에셋 대표 이미지를 우선한다. ``include_existing``이
        활성화되면 외모/복장 프리셋과 무관하게 같은 캐릭터의 다른 일반 복장을
        표정 폴더명으로 탐색하고, 그래도 없을 때만 ``_automatch_defaults``
        분류 이미지를 사용한다.
        """
        if not character:
            print("[AUTOMATCH] 비교 이미지 조회 실패: character가 비어있음")
            return {
                "success": False,
                "error": "character 필수",
                "images": {},
                "default_outfit": AUTOMATCH_DEFAULT_OUTFIT_DIR,
            }

        char_dir = os.path.join(self.asset_dir, self._safe_dirname(character))
        other_outfits = []
        if include_existing:
            if os.path.isdir(char_dir):
                selected_outfit_dir = self._safe_dirname(outfit) if outfit else ""
                other_outfits = [
                    dirname
                    for dirname in sorted(os.listdir(char_dir))
                    if dirname not in ("Lora", AUTOMATCH_DEFAULT_OUTFIT_DIR, selected_outfit_dir)
                    and os.path.isdir(os.path.join(char_dir, dirname))
                ]
            else:
                print(
                    f"[AUTOMATCH] 기존 에셋 탐색 결과 없음: "
                    f"character={character!r}, 캐릭터 폴더가 존재하지 않음"
                )

        results = {}
        for expression in self.list_expressions():
            direct_filename = ""
            if outfit and outfit != AUTOMATCH_DEFAULT_OUTFIT_DIR:
                direct_listing = self.list_images(character, outfit, expression)
                direct_filename = self._preferred_image_filename(direct_listing)

            if direct_filename:
                results[expression] = {
                    "source": "direct",
                    "outfit": outfit,
                    "expression": expression,
                    "filename": direct_filename,
                }
                continue

            if include_existing:
                existing_match = None
                for existing_outfit in other_outfits:
                    existing_listing = self.list_images(
                        character,
                        existing_outfit,
                        expression,
                    )
                    existing_filename = self._preferred_image_filename(existing_listing)
                    if existing_filename:
                        existing_match = {
                            "source": "existing_asset",
                            "outfit": existing_outfit,
                            "expression": expression,
                            "filename": existing_filename,
                        }
                        break
                if existing_match:
                    results[expression] = existing_match
                    continue

            default_listing = self.list_images(
                character,
                AUTOMATCH_DEFAULT_OUTFIT_DIR,
                expression,
            )
            default_filename = self._preferred_image_filename(default_listing)
            if default_filename:
                results[expression] = {
                    "source": "generated_default",
                    "outfit": AUTOMATCH_DEFAULT_OUTFIT_DIR,
                    "expression": expression,
                    "filename": default_filename,
                }

        existing_count = sum(
            1 for item in results.values() if item.get("source") == "existing_asset"
        )
        if include_existing:
            print(
                f"[AUTOMATCH] 기존 에셋 탐색 완료: character={character!r}, "
                f"후보복장={len(other_outfits)}, 표정매칭={existing_count}"
            )

        return {
            "success": True,
            "character": character,
            "outfit": outfit,
            "include_existing": include_existing,
            "default_outfit": AUTOMATCH_DEFAULT_OUTFIT_DIR,
            "images": results,
        }

    def _automatch_default_storage_path(
        self,
        character: str,
        expression: str = "",
    ) -> str:
        """오토매치 전용 경로가 asset 루트 밖으로 벗어나지 않도록 조립한다."""
        asset_root = os.path.abspath(self.asset_dir)
        character_dir = os.path.abspath(os.path.join(
            asset_root,
            self._safe_dirname(character),
        ))
        if (
            character_dir == asset_root
            or os.path.commonpath((asset_root, character_dir)) != asset_root
        ):
            raise ValueError("유효하지 않은 캐릭터 경로")

        default_dir = os.path.join(character_dir, AUTOMATCH_DEFAULT_OUTFIT_DIR)
        if not expression:
            return default_dir

        expression_dir = os.path.abspath(os.path.join(
            default_dir,
            self._safe_dirname(expression),
        ))
        if (
            expression_dir == os.path.abspath(default_dir)
            or os.path.commonpath((os.path.abspath(default_dir), expression_dir))
            != os.path.abspath(default_dir)
        ):
            raise ValueError("유효하지 않은 표정 경로")
        return expression_dir

    def list_automatch_default_images(self, character: str) -> dict:
        """오토매치 전용 저장 구역의 모든 이미지를 관리 화면용으로 반환한다."""
        if not character:
            print("[AUTOMATCH_MANAGE] 이미지 목록 조회 실패: character가 비어있음")
            return {
                "success": False,
                "error": "character 필수",
                "character": "",
                "images": [],
                "image_count": 0,
                "expression_count": 0,
            }

        try:
            default_dir = self._automatch_default_storage_path(character)
        except ValueError as e:
            print(
                f"[AUTOMATCH_MANAGE] 이미지 목록 조회 거부: "
                f"character={character!r}, error={e}"
            )
            return {
                "success": False,
                "error": str(e),
                "character": character,
                "images": [],
                "image_count": 0,
                "expression_count": 0,
            }
        if not os.path.isdir(default_dir):
            print(
                f"[AUTOMATCH_MANAGE] 저장된 이미지 없음: "
                f"character={character!r}, path={default_dir!r}"
            )
            return {
                "success": True,
                "character": character,
                "images": [],
                "image_count": 0,
                "expression_count": 0,
            }

        images = []
        expressions = set()
        for expression in sorted(os.listdir(default_dir)):
            expression_dir = os.path.join(default_dir, expression)
            if not os.path.isdir(expression_dir):
                continue
            listing = self.list_images(
                character,
                AUTOMATCH_DEFAULT_OUTFIT_DIR,
                expression,
            )
            for item in listing.get("images", []):
                filename = item.get("filename", "")
                if not filename:
                    print(
                        f"[AUTOMATCH_MANAGE] 이미지 항목 건너뜀: 파일명이 비어있음, "
                        f"character={character!r}, expression={expression!r}"
                    )
                    continue
                image_path = os.path.join(expression_dir, filename)
                try:
                    modified_at = os.path.getmtime(image_path)
                except OSError as e:
                    print(
                        f"[AUTOMATCH_MANAGE] 이미지 수정시각 조회 실패: "
                        f"path={image_path!r}, error={type(e).__name__}: {e}"
                    )
                    traceback.print_exc()
                    modified_at = 0
                expressions.add(expression)
                images.append({
                    "expression": expression,
                    "filename": filename,
                    "is_representative": bool(item.get("is_representative", False)),
                    "has_prompt": bool(item.get("has_prompt", False)),
                    "modified_at": modified_at,
                })

        images.sort(key=lambda item: (
            item["expression"].casefold(),
            -item["modified_at"],
            item["filename"],
        ))
        print(
            f"[AUTOMATCH_MANAGE] 이미지 목록 조회 완료: character={character!r}, "
            f"expressions={len(expressions)}, images={len(images)}"
        )
        return {
            "success": True,
            "character": character,
            "images": images,
            "image_count": len(images),
            "expression_count": len(expressions),
        }

    def delete_automatch_default_image(
        self,
        character: str,
        expression: str,
        filename: str,
    ) -> dict:
        """오토매치 전용 저장 구역의 이미지 한 장만 안전하게 삭제한다."""
        if not character or not expression or not filename:
            print(
                f"[AUTOMATCH_MANAGE] 이미지 삭제 실패: 필수값 누락, "
                f"character={character!r}, expression={expression!r}, filename={filename!r}"
            )
            return {"success": False, "error": "캐릭터, 표정, 파일명을 모두 지정하세요"}
        if (
            filename != os.path.basename(filename)
            or "/" in filename
            or "\\" in filename
            or filename.startswith("_")
            or os.path.splitext(filename)[1].lower()
            not in (".png", ".jpg", ".jpeg", ".webp")
        ):
            print(
                f"[AUTOMATCH_MANAGE] 이미지 삭제 거부: 안전하지 않은 파일명, "
                f"character={character!r}, expression={expression!r}, filename={filename!r}"
            )
            return {"success": False, "error": "유효하지 않은 파일명"}

        try:
            expression_dir = self._automatch_default_storage_path(
                character,
                expression,
            )
        except ValueError as e:
            print(
                f"[AUTOMATCH_MANAGE] 이미지 삭제 거부: character={character!r}, "
                f"expression={expression!r}, filename={filename!r}, error={e}"
            )
            return {"success": False, "error": str(e)}

        result = self.delete_image(
            character,
            AUTOMATCH_DEFAULT_OUTFIT_DIR,
            expression,
            filename,
        )
        if not result.get("success"):
            print(
                f"[AUTOMATCH_MANAGE] 이미지 삭제 실패: character={character!r}, "
                f"expression={expression!r}, filename={filename!r}, "
                f"error={result.get('error', '알 수 없는 오류')}"
            )
            return result

        try:
            if os.path.isdir(expression_dir) and not os.listdir(expression_dir):
                os.rmdir(expression_dir)
        except OSError as e:
            print(
                f"[AUTOMATCH_MANAGE] 빈 표정 폴더 정리 실패: "
                f"path={expression_dir!r}, error={type(e).__name__}: {e}"
            )
            traceback.print_exc()

        print(
            f"[AUTOMATCH_MANAGE] 이미지 삭제 완료: character={character!r}, "
            f"expression={expression!r}, filename={filename!r}"
        )
        return {
            "success": True,
            "character": character,
            "expression": expression,
            "filename": filename,
        }

    def set_representative(
        self,
        character: str,
        outfit: str,
        expression: str,
        filename: str,
        *,
        toggle: bool = True,
        studio_session_id: str = "",
    ) -> dict:
        img_dir = os.path.join(
            self.asset_dir,
            self._safe_dirname(character),
            self._safe_dirname(outfit),
            self._safe_dirname(expression),
        )
        os.makedirs(img_dir, exist_ok=True)

        rep_path = os.path.join(img_dir, "_representative.json")

        if not filename:
            if os.path.isfile(rep_path):
                os.remove(rep_path)
            return {"success": True, "action": "unset"}

        if not toggle:
            target_path = os.path.join(img_dir, filename)
            if os.path.basename(filename) != filename or not os.path.isfile(target_path):
                return {"success": False, "error": f"대표로 설정할 이미지 파일을 찾을 수 없습니다: {filename}"}

        current_rep = ""
        if os.path.isfile(rep_path):
            try:
                with open(rep_path, "r", encoding="utf-8") as f:
                    current_rep = json.load(f).get("filename", "")
            except Exception:
                pass

        if current_rep == filename:
            if toggle:
                os.remove(rep_path)
                return {"success": True, "action": "unset"}
            return {"success": True, "action": "kept"}

        # Only an AI emotion studio save passes the session; a gallery pick rewrites the file without it.
        payload = {"filename": filename, **({"studio_session_id": studio_session_id} if studio_session_id else {})}
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        return {"success": True, "action": "set"}

    def get_image_path(self, character: str, outfit: str, expression: str, filename: str) -> Optional[str]:
        path = os.path.join(
            self.asset_dir,
            self._safe_dirname(character),
            self._safe_dirname(outfit),
            self._safe_dirname(expression),
            filename,
        )
        if os.path.isfile(path):
            return path
        return None

    def _asset_delete_path(self, *names: str) -> Path:
        """Resolve deletion targets without allowing parent paths or linked directories."""
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("삭제할 에셋 폴더를 선택하세요.")
        parts = [self._safe_dirname(name) for name in names]
        if any(part in {".", ".."} for part in parts):
            raise ValueError("삭제할 에셋 폴더 경로가 올바르지 않습니다.")
        root = Path(self.asset_dir).resolve()
        target = root.joinpath(*parts)
        if target.resolve() != target or not target.is_relative_to(root):
            raise ValueError("삭제할 에셋 폴더 경로가 올바르지 않습니다.")
        return target

    @staticmethod
    def _is_asset_media_file(directory: str, filename: str) -> bool:
        if filename.startswith("_"):
            return False
        ext = os.path.splitext(filename)[1].lower()
        if ext not in ASSET_MEDIA_EXTENSIONS:
            return False
        return os.path.isfile(os.path.join(directory, filename))

    @classmethod
    def _has_asset_media(cls, directory: str) -> bool:
        if not os.path.isdir(directory):
            return False
        try:
            return any(
                cls._is_asset_media_file(directory, fname)
                for fname in os.listdir(directory)
            )
        except OSError:
            return False

    def _cleanup_empty_outfit_dir(self, outfit_dir: Path, outfit: str) -> None:
        """Remove an outfit directory once it has no remaining child entries."""
        if outfit in ("Lora", AUTOMATCH_DEFAULT_OUTFIT_DIR):
            return
        try:
            root = Path(self.asset_dir).resolve()
            resolved = outfit_dir.resolve()
            if (
                resolved != outfit_dir
                or not resolved.is_relative_to(root)
                or resolved == root
                or resolved.parent == root
            ):
                return
            if outfit_dir.is_dir() and not os.listdir(outfit_dir):
                outfit_dir.rmdir()
        except OSError as exc:
            print(
                f"[ASSET_MODE] 빈 복장 폴더 정리 실패: "
                f"path={str(outfit_dir)!r}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()

    def _cleanup_empty_combination_dir(
        self, character: str, outfit: str, expression: str
    ) -> bool:
        """Remove an expression directory (and empty outfit parent) when no media remains."""
        try:
            expr_dir = self._asset_delete_path(character, outfit, expression)
        except ValueError:
            return False
        if not expr_dir.is_dir() or self._has_asset_media(str(expr_dir)):
            return False
        try:
            shutil.rmtree(expr_dir)
        except OSError as exc:
            print(
                f"[ASSET_MODE] 빈 표정 폴더 정리 실패: "
                f"path={str(expr_dir)!r}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            return False
        self._cleanup_empty_outfit_dir(expr_dir.parent, outfit)
        return True

    def delete_combination(self, character: str, outfit: str, expression: str) -> dict:
        """복장×표정 조합 전체(모든 이미지)를 삭제."""
        try:
            img_dir = self._asset_delete_path(character, outfit, expression)
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        if not os.path.isdir(img_dir):
            return {"success": False, "error": "존재하지 않는 조합"}
        shutil.rmtree(img_dir)
        self._cleanup_empty_outfit_dir(img_dir.parent, outfit)
        self._log("combination_deleted", {
            "character": character, "outfit": outfit, "expression": expression,
        })
        return {"success": True}

    def _delete_image_file(self, expr_dir: Path, filename: str) -> dict:
        if (
            not isinstance(filename, str)
            or not filename
            or os.path.basename(filename) != filename
            or filename in {".", ".."}
            or "/" in filename
            or "\\" in filename
            or ":" in filename
            or filename.startswith("_")
        ):
            return {"success": False, "error": "잘못된 파일 이름입니다."}

        fpath = expr_dir / filename
        try:
            resolved_dir = expr_dir.resolve()
            resolved_parent = fpath.parent.resolve()
        except OSError:
            return {"success": False, "error": "잘못된 파일 경로입니다."}
        if resolved_parent != resolved_dir:
            return {"success": False, "error": "잘못된 파일 경로입니다."}
        if not fpath.is_file():
            return {"success": False, "error": "파일이 존재하지 않음"}

        os.remove(fpath)
        _ASSET_ANIMATION_CACHE.pop(os.path.realpath(str(fpath)), None)

        # 프롬프트 JSON 삭제
        base, _ = os.path.splitext(filename)
        prompt_path = expr_dir / f"{base}_prompt.json"
        if prompt_path.is_file():
            os.remove(prompt_path)

        # 영상화 결과의 숨김 원본과 hover poster도 함께 정리한다.
        for companion_path in (
            expr_dir / "_raw" / filename,
            expr_dir / "_posters" / f"{base}.webp",
        ):
            try:
                if companion_path.is_file():
                    os.remove(companion_path)
            except Exception as exc:
                print(
                    "[ASSET_MODE] 영상 보조 파일 삭제 실패: "
                    f"path={str(companion_path)!r}, error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()

        for companion_dir in (
            expr_dir / "_raw",
            expr_dir / "_posters",
        ):
            try:
                if companion_dir.is_dir() and not os.listdir(companion_dir):
                    os.rmdir(companion_dir)
            except OSError:
                pass

        rep_path = expr_dir / "_representative.json"
        if rep_path.is_file():
            try:
                with open(rep_path, "r", encoding="utf-8") as f:
                    if json.load(f).get("filename") == filename:
                        os.remove(rep_path)
            except Exception:
                pass

        return {"success": True}

    def delete_image(self, character: str, outfit: str, expression: str, filename: str) -> dict:
        try:
            expr_dir = self._asset_delete_path(character, outfit, expression)
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        res = self._delete_image_file(expr_dir, filename)
        if not res.get("success"):
            return res
        folder_removed = self._cleanup_empty_combination_dir(
            character, outfit, expression
        )
        return {"success": True, "folder_removed": folder_removed}

    def delete_images(self, character: str, outfit: str, expression: str, filenames: list[str]) -> dict:
        if not isinstance(filenames, list):
            return {"success": False, "error": "삭제할 파일 목록 형식이 올바르지 않습니다."}
        normalized_filenames = list(dict.fromkeys(
            name.strip() for name in filenames if isinstance(name, str) and name.strip()
        ))
        if not normalized_filenames:
            return {"success": False, "error": "삭제할 이미지를 선택하세요."}
        try:
            expr_dir = self._asset_delete_path(character, outfit, expression)
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        if outfit.strip() in ("Lora", AUTOMATCH_DEFAULT_OUTFIT_DIR):
            return {"success": False, "error": "정리할 수 없는 시스템 폴더입니다."}
        if not expr_dir.is_dir():
            return {"success": False, "error": "존재하지 않는 폴더입니다."}

        deleted: list[str] = []
        failed: list[dict] = []
        for fname in normalized_filenames:
            if os.path.splitext(fname)[1].lower() not in ASSET_MEDIA_EXTENSIONS:
                failed.append({"filename": fname, "error": "삭제할 수 없는 파일 형식입니다."})
                continue
            try:
                res = self._delete_image_file(expr_dir, fname)
            except OSError as exc:
                failed.append({"filename": fname, "error": str(exc)})
                continue
            if res.get("success"):
                deleted.append(fname)
            else:
                failed.append({"filename": fname, "error": res.get("error", "삭제하지 못했습니다.")})

        if deleted:
            folder_removed = self._cleanup_empty_combination_dir(
                character, outfit, expression
            )
            self._log("images_deleted", {
                "character": character,
                "outfit": outfit,
                "expression": expression,
                "deleted_count": len(deleted),
                "failed_count": len(failed),
                "folder_removed": folder_removed,
            })
        else:
            folder_removed = False

        if not deleted and failed:
            return {
                "success": False,
                "error": failed[0]["error"],
                "deleted_filenames": [],
                "deleted_count": 0,
                "failed": failed,
                "folder_removed": False,
            }
        return {
            "success": True,
            "deleted_filenames": deleted,
            "deleted_count": len(deleted),
            "failed": failed,
            "folder_removed": folder_removed,
        }

    def _read_valid_representative(self, expr_dir: Path | str) -> str:
        """Return the representative filename only when its file exists in expr_dir."""
        rep_path = os.path.join(str(expr_dir), "_representative.json")
        if not os.path.isfile(rep_path):
            return ""
        try:
            with open(rep_path, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            rep_file = data.get("filename", "") if isinstance(data, dict) else ""
        except Exception:
            return ""
        if (
            isinstance(rep_file, str)
            and rep_file
            and os.path.basename(rep_file) == rep_file
            and self._is_asset_media_file(str(expr_dir), rep_file)
        ):
            return rep_file
        return ""

    @staticmethod
    def _representative_studio_session(expr_dir: Path | str) -> str:
        """Return the studio session whose save set the representative, or "" for any other choice."""
        try:
            data = json.loads(Path(expr_dir, "_representative.json").read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return ""
        return str(data.get("studio_session_id") or "") if isinstance(data, dict) else ""

    def delete_non_representative_images(
        self,
        character: str,
        outfit: str = "",
        expression: str = "",
    ) -> dict:
        """Delete non-representative media files in folders that have a valid representative."""
        if not isinstance(character, str) or not character.strip():
            return {"success": False, "error": "삭제할 대상을 선택하세요."}
        outfit = outfit.strip() if isinstance(outfit, str) else ""
        expression = expression.strip() if isinstance(expression, str) else ""
        if expression and not outfit:
            return {"success": False, "error": "삭제할 폴더 경로를 확인하세요."}
        if outfit in ("Lora", AUTOMATCH_DEFAULT_OUTFIT_DIR):
            return {"success": False, "error": "정리할 수 없는 시스템 폴더입니다."}

        single_combination = bool(outfit and expression)
        targets: list[tuple[str, str, Path]] = []
        try:
            if single_combination:
                expr_dir = self._asset_delete_path(character, outfit, expression)
                if not expr_dir.is_dir():
                    return {"success": False, "error": "존재하지 않는 폴더입니다."}
                targets.append((outfit, expression, expr_dir))
            elif outfit:
                outfit_dir = self._asset_delete_path(character, outfit)
                if not outfit_dir.is_dir():
                    return {"success": False, "error": "존재하지 않는 폴더입니다."}
                for entry in sorted(outfit_dir.iterdir(), key=lambda p: p.name):
                    if not entry.is_dir() or entry.is_symlink() or entry.is_junction():
                        continue
                    targets.append((outfit, entry.name, self._asset_delete_path(character, outfit, entry.name)))
            else:
                char_dir = self._asset_delete_path(character)
                if not char_dir.is_dir():
                    return {"success": False, "error": "존재하지 않는 폴더입니다."}
                for outfit_entry in sorted(char_dir.iterdir(), key=lambda p: p.name):
                    if (
                        not outfit_entry.is_dir()
                        or outfit_entry.is_symlink()
                        or outfit_entry.is_junction()
                        or outfit_entry.name in ("Lora", AUTOMATCH_DEFAULT_OUTFIT_DIR)
                    ):
                        continue
                    for expr_entry in sorted(outfit_entry.iterdir(), key=lambda p: p.name):
                        if not expr_entry.is_dir() or expr_entry.is_symlink() or expr_entry.is_junction():
                            continue
                        targets.append((
                            outfit_entry.name,
                            expr_entry.name,
                            self._asset_delete_path(character, outfit_entry.name, expr_entry.name),
                        ))
        except ValueError as exc:
            return {"success": False, "error": str(exc)}

        deleted_count = 0
        cleaned_folders = 0
        skipped_no_representative = 0
        kept_representatives = 0

        for target_outfit, target_expression, expr_dir in targets:
            if not expr_dir.is_dir() or not self._has_asset_media(str(expr_dir)):
                continue
            rep_file = self._read_valid_representative(expr_dir)
            if not rep_file:
                if single_combination:
                    return {
                        "success": False,
                        "error": "대표 이미지가 설정된 폴더에서만 대표 외 이미지를 삭제할 수 있습니다.",
                    }
                skipped_no_representative += 1
                continue

            kept_representatives += 1
            folder_deleted = 0
            for fname in sorted(os.listdir(expr_dir)):
                if fname == rep_file or not self._is_asset_media_file(str(expr_dir), fname):
                    continue
                res = self.delete_image(character, target_outfit, target_expression, fname)
                if res.get("success"):
                    deleted_count += 1
                    folder_deleted += 1
            if folder_deleted > 0:
                cleaned_folders += 1

        self._log("non_representative_deleted", {
            "character": character,
            "outfit": outfit,
            "expression": expression,
            "deleted_count": deleted_count,
            "cleaned_folders": cleaned_folders,
            "skipped_no_representative": skipped_no_representative,
            "kept_representatives": kept_representatives,
        })
        return {
            "success": True,
            "deleted_count": deleted_count,
            "cleaned_folders": cleaned_folders,
            "skipped_no_representative": skipped_no_representative,
            "kept_representatives": kept_representatives,
        }

    def upload_image(self, character: str, outfit: str, expression: str,
                     filename: str, image_data: bytes) -> dict:
        """외부 이미지를 에셋 폴더에 저장."""
        import re
        img_dir = os.path.join(
            self.asset_dir,
            self._safe_dirname(character),
            self._safe_dirname(outfit),
            self._safe_dirname(expression),
        )
        os.makedirs(img_dir, exist_ok=True)

        # 안전한 파일명 생성. 선두 '_'는 내부 관리 파일 접두사이므로 업로드명에서 제거한다.
        safe_name = os.path.splitext(filename)[0]
        safe_name = re.sub(r'[^\w\s\-\.]', '', safe_name).strip()
        safe_name = safe_name.lstrip("_") or "upload"
        ext = os.path.splitext(filename)[1].lower() or ".png"
        safe_filename = f"{safe_name}{ext}"

        # 중복 시 숫자 추가
        counter = 1
        final_path = os.path.join(img_dir, safe_filename)
        while os.path.exists(final_path):
            final_path = os.path.join(img_dir, f"{safe_name}_{counter}{ext}")
            counter += 1

        with open(final_path, "wb") as f:
            f.write(image_data)

        # 업로드 이미지용 빈 프롬프트 JSON 생성
        prompt_path = os.path.join(img_dir, f"{os.path.splitext(os.path.basename(final_path))[0]}_prompt.json")
        try:
            with open(prompt_path, "w", encoding="utf-8") as pf:
                json.dump({
                    "positive": "",
                    "negative": "",
                    "character": character,
                    "appearance": "",
                    "outfit": outfit,
                    "expression": expression,
                }, pf, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[ASSET_MODE] 프롬프트 JSON 생성 실패: {e}")

        print(f"[ASSET_MODE] 이미지 업로드: {final_path}")
        return {"success": True, "filename": os.path.basename(final_path)}

    def save_uploaded_character_image(
        self,
        character: str,
        outfit: str,
        expression: str,
        image_data: bytes,
        positive_prompt: str,
        negative_prompt: str = "",
    ) -> dict:
        """Save an uploaded character image and its initial style prompt metadata."""
        from io import BytesIO
        from PIL import Image, ImageOps

        try:
            with Image.open(BytesIO(image_data)) as opened:
                if opened.format not in {"PNG", "JPEG", "WEBP"}:
                    raise ValueError("PNG, JPEG, WebP 이미지 파일을 선택하세요.")
                opened.load()
                image = ImageOps.exif_transpose(opened)
                save_img = image if image.mode == "RGBA" else image.convert("RGB")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("이미지 파일을 읽을 수 없습니다.") from exc

        img_dir = os.path.join(
            self.asset_dir,
            self._safe_dirname(character),
            self._safe_dirname(outfit),
            self._safe_dirname(expression),
        )
        os.makedirs(img_dir, exist_ok=True)

        while True:
            stem = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
            webp_path = os.path.join(img_dir, f"{stem}.webp")
            png_path = os.path.join(img_dir, f"{stem}.png")
            prompt_path = os.path.join(img_dir, f"{stem}_prompt.json")
            if not any(os.path.exists(candidate) for candidate in (webp_path, png_path, prompt_path)):
                break

        filename = f"{stem}.webp"
        filepath = webp_path
        try:
            save_img.save(filepath, format="WEBP", quality=90, method=4)
        except Exception as webp_error:
            print(
                f"[ASSET] 업로드 WEBP 저장 실패, PNG 저장 시도: "
                f"path={filepath}, error={type(webp_error).__name__}: {webp_error}"
            )
            traceback.print_exc()
            filename = f"{stem}.png"
            filepath = png_path
            save_img.save(filepath, format="PNG")

        created_at = time.time()
        try:
            write_json_atomic(Path(prompt_path), {
                "positive": positive_prompt,
                "negative": negative_prompt,
                "character": character,
                "appearance": "",
                "outfit": outfit,
                "expression": expression,
                "storage_group": "",
                "storage_outfit": outfit,
                "created_at": created_at,
            })
        except Exception:
            if os.path.isfile(filepath):
                try:
                    os.remove(filepath)
                except OSError:
                    pass
            raise

        self._log("character_upload_saved", {
            "character": character,
            "outfit": outfit,
            "expression": expression,
            "filename": filename,
            "size": len(image_data),
        })
        return {
            "success": True,
            "filename": filename,
            "filepath": filepath,
            "prompt_record_path": prompt_path,
            "character": character,
            "outfit": outfit,
            "expression": expression,
            "created_at": created_at,
        }

    def import_studio_images(self, images: list[dict], studio_session_id: str, characters: dict) -> dict:
        """Copy AI emotion studio renders into the folders normal generation would use.

        Each image has source_path, history_id, expression, label and is_active. Originals stay untouched.
        """
        added = existing = 0
        failed: list[dict] = []
        representative_conflicts: list[str] = []
        claimed_folders: set[str] = set()
        for image in images:
            try:
                source = Path(image["source_path"])
                if not source.is_file():
                    raise ValueError("생성 이미지 파일을 찾을 수 없습니다.")
                metadata = self._load_asset_prompt_metadata(str(source.parent), source.name)
                character = metadata.get("character")
                if not isinstance(character, str) or not character.strip():
                    raise ValueError("생성 기록에서 캐릭터를 확인할 수 없습니다.")
                if not isinstance(characters.get(character), dict):
                    raise ValueError(f"캐릭터 ‘{character}’ 설정이 없습니다.")
                labels = (
                    {key: metadata[key] for key in ("appearance", "outfit")}
                    if metadata.get("labels_recorded") is True
                    else character_output_labels(characters[character])
                )
                expression = image["expression"]
                folder = Path(
                    self.asset_dir,
                    self._safe_dirname(character),
                    self._safe_dirname(labels["outfit"]),
                    self._safe_dirname(expression),
                )
                target = folder / source.name
                prompt_path = Path(self._asset_prompt_path(str(folder), source.name))
                already_present = target.exists()
                if already_present and not filecmp.cmp(source, target, shallow=False):
                    raise ValueError(f"같은 이름의 다른 파일이 이미 있습니다: {source.name}")
                if not prompt_path.exists():
                    folder.mkdir(parents=True, exist_ok=True)
                    # The .part extension keeps an unfinished copy out of every media listing.
                    temporary = folder / f".{source.name}.{uuid.uuid4().hex}.part"
                    created = False
                    try:
                        if not already_present:
                            shutil.copyfile(source, temporary)
                            # os.rename refuses an existing target on Windows but replaces it elsewhere.
                            if target.exists():
                                raise FileExistsError(f"같은 이름의 파일이 이미 있습니다: {target.name}")
                            os.rename(temporary, target)
                            created = True
                        write_json_atomic(prompt_path, {
                            **metadata,
                            **labels,
                            "expression": expression,
                            "storage_group": "",
                            "storage_outfit": labels["outfit"],
                            "studio_session_id": studio_session_id,
                            "studio_history_id": image["history_id"],
                        })
                    except Exception:
                        if created:
                            target.unlink(missing_ok=True)
                        raise
                    finally:
                        temporary.unlink(missing_ok=True)
                elif not already_present:
                    raise ValueError(f"같은 이름의 생성 기록이 이미 있습니다: {prompt_path.name}")
                if already_present:
                    existing += 1
                else:
                    added += 1
            except Exception as exc:
                print(f"[ASSET] 감정 제작소 이미지 복사 실패: source={image.get('source_path')!r}, error={exc}")
                failed.append({"name": image["label"], "error": str(exc)})
                continue

            if not image["is_active"]:
                continue
            folder_key = os.path.normcase(str(folder))
            if folder_key in claimed_folders:
                representative_conflicts.append(image["label"])
                continue
            claimed_folders.add(folder_key)
            if (
                self._read_valid_representative(folder)
                and self._representative_studio_session(folder) != studio_session_id
            ):
                continue
            try:
                self.set_representative(
                    character, labels["outfit"], expression, target.name,
                    toggle=False, studio_session_id=studio_session_id,
                )
            except OSError as exc:
                print(f"[ASSET] 감정 제작소 대표 이미지 설정 실패: path={str(target)!r}, error={exc}")
                failed.append({"name": image["label"], "error": f"대표 이미지 설정 실패: {exc}"})
        return {
            "added": added,
            "existing": existing,
            "failed": failed,
            "representative_conflicts": representative_conflicts,
        }

    def list_character_gallery(self, character: str) -> list[dict]:
        """캐릭터 폴더의 실제 복장×표정 조합을 스캔하여 반환."""
        char_dir = os.path.join(self.asset_dir, self._safe_dirname(character))
        if not os.path.isdir(char_dir):
            print(
                f"[ASSET_MODE] 캐릭터 갤러리 조회 결과 없음: "
                f"character={character!r}, path={char_dir!r}, reason=directory_not_found"
            )
            return []

        results = []
        for outfit_dir_name in sorted(os.listdir(char_dir)):
            outfit_path = os.path.join(char_dir, outfit_dir_name)
            if not os.path.isdir(outfit_path):
                continue
            if outfit_dir_name in ("Lora", AUTOMATCH_DEFAULT_OUTFIT_DIR):
                continue
            for expr_dir_name in sorted(os.listdir(outfit_path)):
                expr_path = os.path.join(outfit_path, expr_dir_name)
                if not os.path.isdir(expr_path):
                    continue

                rep_file = ""
                rep_path = os.path.join(expr_path, "_representative.json")
                if os.path.isfile(rep_path):
                    try:
                        with open(rep_path, "r", encoding="utf-8") as f:
                            rep_file = json.load(f).get("filename", "")
                    except Exception as e:
                        print(
                            f"[ASSET_MODE] 대표 이미지 메타데이터 로드 실패: "
                            f"character={character!r}, outfit={outfit_dir_name!r}, "
                            f"expression={expr_dir_name!r}, path={rep_path!r}, "
                            f"error={type(e).__name__}: {e}"
                        )
                        traceback.print_exc()

                image_count = 0
                modified_at = 0.0
                for fname in os.listdir(expr_path):
                    if not self._is_asset_media_file(expr_path, fname):
                        continue
                    image_count += 1
                    media_path = os.path.join(expr_path, fname)
                    try:
                        modified_at = max(modified_at, os.path.getmtime(media_path))
                    except OSError as e:
                        print(
                            f"[ASSET_MODE] 갤러리 이미지 수정시각 조회 실패: "
                            f"character={character!r}, outfit={outfit_dir_name!r}, "
                            f"expression={expr_dir_name!r}, filename={fname!r}, "
                            f"error={type(e).__name__}: {e}"
                        )
                        traceback.print_exc()

                if image_count > 0:
                    local_path = self.get_image_path(character, outfit_dir_name, expr_dir_name, rep_file) if rep_file else ""
                    representative_prompt = (
                        self._load_asset_prompt_metadata(expr_path, rep_file)
                        if rep_file and local_path
                        else {}
                    )
                    representative_is_animated = bool(
                        local_path
                        and self._is_animated_asset(local_path, representative_prompt)
                    )
                    gallery_item = {
                        "outfit": outfit_dir_name,
                        "expression": expr_dir_name,
                        "representative": rep_file,
                        "image_count": image_count,
                        "local_path": local_path,
                        "modified_at": modified_at,
                    }
                    if representative_is_animated:
                        gallery_item["representative_is_animated"] = True
                    results.append(gallery_item)
        return results

    def batch_analyze_representatives(self, character: str) -> list[dict]:
        """대표이미지가 있는 조합의 실제 파일 경로 목록을 반환."""
        gallery = self.list_character_gallery(character)
        results = []
        char_dir = os.path.join(self.asset_dir, self._safe_dirname(character))

        for item in gallery:
            rep_file = item.get("representative", "")
            if not rep_file:
                continue
            filepath = os.path.join(
                char_dir,
                self._safe_dirname(item["outfit"]),
                self._safe_dirname(item["expression"]),
                rep_file,
            )
            if os.path.isfile(filepath):
                results.append({
                    "outfit": item["outfit"],
                    "expression": item["expression"],
                    "filename": rep_file,
                    "filepath": filepath,
                })
            else:
                print(f"[ASSET_MODE] 대표이미지 파일 없음: {filepath}")

        print(f"[ASSET_MODE] 대표이미지 일괄 분석 대상: {len(results)}개")
        return results

    # ─── 이름 치환 규칙 ───────────────────────────────────────
    def _load_name_mapping(self) -> dict:
        mapping_file = self.name_mapping_file
        if os.path.isfile(mapping_file):
            try:
                with open(mapping_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    print(
                        f"[ASSET_NAME_MAPPING] 로드 실패: 최상위 값이 객체가 아님 "
                        f"path={mapping_file}, type={type(data).__name__}"
                    )
                    return {}
                return data
            except Exception as e:
                print(f"[ASSET_NAME_MAPPING] 로드 실패: path={mapping_file}, error={e}")
                traceback.print_exc()
        else:
            print(f"[ASSET_NAME_MAPPING] 매핑 파일 없음, 빈 규칙 사용: {mapping_file}")
        return {}

    def _save_name_mapping(self, data: dict):
        mapping_file = self.name_mapping_file
        if not isinstance(data, dict):
            print(f"[ASSET_NAME_MAPPING] 저장 거부: data type={type(data).__name__}")
            raise ValueError("이름 치환 데이터는 JSON 객체여야 합니다.")
        try:
            os.makedirs(os.path.dirname(mapping_file), exist_ok=True)
        except Exception as e:
            print(
                f"[ASSET_NAME_MAPPING] 저장 폴더 생성 실패: "
                f"path={os.path.dirname(mapping_file)}, error={e}"
            )
            traceback.print_exc()
            raise
        if os.path.isfile(mapping_file):
            try:
                os.makedirs(NAME_MAPPING_BACKUP_DIR, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                suffix = uuid.uuid4().hex[:8]
                backup_path = os.path.join(
                    NAME_MAPPING_BACKUP_DIR,
                    f"name_mapping_{stamp}_{suffix}.json",
                )
                shutil.copy2(mapping_file, backup_path)
                print(f"[ASSET_NAME_MAPPING] 저장 전 백업 완료: {backup_path}")
            except Exception as e:
                print(
                    f"[ASSET_NAME_MAPPING] 저장 중단: 백업 실패 "
                    f"source={mapping_file}, error={e}"
                )
                traceback.print_exc()
                raise RuntimeError("기존 이름 치환 파일 백업에 실패하여 저장을 중단했습니다.") from e
        temp_path = f"{mapping_file}.{uuid.uuid4().hex}.tmp"
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(temp_path, mapping_file)
        except Exception as e:
            print(f"[ASSET_NAME_MAPPING] UTF-8 저장 실패: path={mapping_file}, error={e}")
            traceback.print_exc()
            if os.path.isfile(temp_path):
                try:
                    os.remove(temp_path)
                    print(f"[ASSET_NAME_MAPPING] 실패한 임시 저장 파일 정리: {temp_path}")
                except Exception as cleanup_error:
                    print(
                        f"[ASSET_NAME_MAPPING] 임시 저장 파일 정리 실패: "
                        f"path={temp_path}, error={cleanup_error}"
                    )
                    traceback.print_exc()
            raise
        print(f"[ASSET_NAME_MAPPING] UTF-8 저장 완료: {mapping_file}")

    def get_character_export_info(self, character: str) -> dict:
        """캐릭터 폴더에서 실제 복장/표정 목록을 스캔하여 이름 치환 규칙과 함께 반환."""
        char_dir = os.path.join(self.asset_dir, self._safe_dirname(character))
        outfits = set()
        expressions = set()
        outfit_expressions: dict[str, list[str]] = {}
        if os.path.isdir(char_dir):
            for outfit_dir_name in sorted(os.listdir(char_dir)):
                outfit_path = os.path.join(char_dir, outfit_dir_name)
                if not os.path.isdir(outfit_path):
                    continue
                if outfit_dir_name in ("Lora", AUTOMATCH_DEFAULT_OUTFIT_DIR):
                    continue
                found_expressions = []
                for expr_dir_name in sorted(os.listdir(outfit_path)):
                    expr_path = os.path.join(outfit_path, expr_dir_name)
                    if self._has_asset_media(expr_path):
                        found_expressions.append(expr_dir_name)
                        expressions.add(expr_dir_name)
                if found_expressions:
                    outfits.add(outfit_dir_name)
                    outfit_expressions[outfit_dir_name] = found_expressions

        mapping = self._load_name_mapping().get(character, {})

        return {
            "character": character,
            "export_name": mapping.get("export_name", ""),
            "outfits": sorted(outfits),
            "outfit_mapping": mapping.get("outfits", {}),
            "expressions": sorted(expressions),
            "expression_mapping": mapping.get("expressions", {}),
            "outfit_expressions": outfit_expressions,
            "export_format": mapping.get("export_format", "webp"),
            "export_quality": mapping.get("export_quality", 90),
            "naming_order": mapping.get("naming_order", ["character", "outfit", "expression"]),
            "naming_enabled": mapping.get("naming_enabled", {"character": True, "outfit": True, "expression": True}),
        }

    @staticmethod
    def _export_issue(code: str, message: str, *, details=None, **extra) -> dict:
        issue = {"code": code, "message": message}
        if details:
            issue["details"] = details
        issue.update(extra)
        return issue

    @staticmethod
    def _normalize_export_collision_key(filename: str) -> str:
        """Windows/ZIP 소비 환경에서도 같은 이름으로 취급될 값을 하나로 묶는다."""
        return unicodedata.normalize("NFC", filename).rstrip(" .").casefold()

    @staticmethod
    def _export_video_slot_id(
        outfit: str,
        expression: str,
        source_filename: str,
    ) -> str:
        raw = json.dumps(
            [str(outfit), str(expression), str(source_filename)],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]

    @staticmethod
    def _validate_export_token(value, label: str) -> list[dict]:
        errors = []
        if not isinstance(value, str):
            return [AssetMode._export_issue(
                "invalid_mapping_type",
                f"{label} 치환값은 문자열이어야 합니다. 현재 형식: {type(value).__name__}",
            )]
        if not value:
            return [AssetMode._export_issue("empty_mapping", f"{label} 치환값이 비어 있습니다.")]
        if value != value.strip():
            errors.append(AssetMode._export_issue(
                "unsafe_mapping_name",
                f"{label} 치환값 '{value}'의 앞뒤 공백을 제거하세요.",
            ))
        if value.endswith((".", " ")):
            errors.append(AssetMode._export_issue(
                "unsafe_mapping_name",
                f"{label} 치환값 '{value}'은(는) 점이나 공백으로 끝날 수 없습니다.",
            ))
        if value in (".", "..") or _INVALID_EXPORT_TOKEN_RE.search(value):
            errors.append(AssetMode._export_issue(
                "unsafe_mapping_name",
                f"{label} 치환값 '{value}'에 파일명으로 사용할 수 없는 문자가 있습니다. "
                "금지 문자: < > : \" / \\ | ? *",
            ))
        stem = value.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            errors.append(AssetMode._export_issue(
                "unsafe_mapping_name",
                f"{label} 치환값 '{value}'은(는) Windows 예약 이름이라 사용할 수 없습니다.",
            ))
        return errors

    @staticmethod
    def _coerce_export_mapping(raw_mapping: dict | None) -> dict:
        """저장 스키마와 프론트엔드 draft 스키마를 하나의 내부 형식으로 맞춘다."""
        if not isinstance(raw_mapping, dict):
            return {}
        return {
            "export_name": raw_mapping.get("export_name", ""),
            "outfits": raw_mapping.get("outfits", raw_mapping.get("outfit_mapping", {})),
            "expressions": raw_mapping.get("expressions", raw_mapping.get("expression_mapping", {})),
            "export_format": raw_mapping.get("export_format", "webp"),
            "export_quality": raw_mapping.get("export_quality", 90),
            "naming_order": raw_mapping.get("naming_order", list(EXPORT_NAMING_BLOCKS)),
            "naming_enabled": raw_mapping.get(
                "naming_enabled",
                {"character": True, "outfit": True, "expression": True},
            ),
        }

    def build_character_export_plan(
        self,
        character: str,
        selected_outfits=None,
        selected_expressions=None,
        mapping_override: dict | None = None,
        video_overrides: dict | None = None,
    ) -> dict:
        """실제 대표 이미지와 최종 파일명을 기준으로 내보내기를 사전 검증한다."""
        errors = []
        warnings = []
        files = []

        if not isinstance(character, str) or not character.strip():
            print(f"[ASSET_EXPORT_VALIDATE] 캐릭터 이름 누락: value={character!r}")
            errors.append(self._export_issue("missing_character", "캐릭터 이름이 비어 있습니다."))
            return {"success": False, "errors": errors, "warnings": warnings, "files": files, "file_count": 0}

        char_dir = os.path.join(self.asset_dir, self._safe_dirname(character))
        if not os.path.isdir(char_dir):
            print(f"[ASSET_EXPORT_VALIDATE] 캐릭터 폴더 없음: {char_dir}")
            errors.append(self._export_issue(
                "character_directory_missing",
                f"캐릭터 에셋 폴더가 없습니다: {character}",
            ))
            return {"success": False, "errors": errors, "warnings": warnings, "files": files, "file_count": 0}

        stored = self._load_name_mapping().get(character, {})
        mapping = self._coerce_export_mapping(mapping_override if mapping_override is not None else stored)
        if mapping_override is not None and not isinstance(mapping_override, dict):
            print(f"[ASSET_EXPORT_VALIDATE] mapping_override 형식 오류: {type(mapping_override).__name__}")
            errors.append(self._export_issue("invalid_mapping", "이름 치환 규칙이 JSON 객체가 아닙니다."))

        outfit_map = mapping.get("outfits")
        expression_map = mapping.get("expressions")
        if not isinstance(outfit_map, dict):
            print(f"[ASSET_EXPORT_VALIDATE] outfits 매핑 형식 오류: {type(outfit_map).__name__}")
            errors.append(self._export_issue("invalid_mapping", "복장 치환 규칙이 JSON 객체가 아닙니다."))
            outfit_map = {}
        if not isinstance(expression_map, dict):
            print(f"[ASSET_EXPORT_VALIDATE] expressions 매핑 형식 오류: {type(expression_map).__name__}")
            errors.append(self._export_issue("invalid_mapping", "표정 치환 규칙이 JSON 객체가 아닙니다."))
            expression_map = {}

        naming_order = mapping.get("naming_order")
        if not isinstance(naming_order, list):
            naming_order = []
        invalid_blocks = [
            b for b in naming_order
            if not isinstance(b, str) or b not in EXPORT_NAMING_BLOCKS
        ]
        duplicate_blocks = sorted({
            b for b in naming_order
            if isinstance(b, str) and naming_order.count(b) > 1
        })
        missing_blocks = [b for b in EXPORT_NAMING_BLOCKS if b not in naming_order]
        if invalid_blocks or duplicate_blocks or missing_blocks or not naming_order:
            details = []
            if invalid_blocks:
                details.append(f"알 수 없는 블록: {', '.join(map(str, invalid_blocks))}")
            if duplicate_blocks:
                details.append(f"중복 블록: {', '.join(duplicate_blocks)}")
            if missing_blocks:
                details.append(f"누락 블록: {', '.join(missing_blocks)}")
            if not naming_order:
                details.append("파일명 블록 순서가 비어 있음")
            print(f"[ASSET_EXPORT_VALIDATE] 네이밍 순서 오류: {details}")
            errors.append(self._export_issue(
                "invalid_naming_order",
                "파일명 구성 순서가 올바르지 않습니다.",
                details=details,
            ))
            naming_order = list(EXPORT_NAMING_BLOCKS)

        naming_enabled = mapping.get("naming_enabled")
        if not isinstance(naming_enabled, dict):
            print(f"[ASSET_EXPORT_VALIDATE] naming_enabled 형식 오류: {type(naming_enabled).__name__}")
            errors.append(self._export_issue("invalid_naming_enabled", "파일명 블록 설정이 올바르지 않습니다."))
            naming_enabled = {block: True for block in EXPORT_NAMING_BLOCKS}
        invalid_enabled = [
            block for block in EXPORT_NAMING_BLOCKS
            if block in naming_enabled and not isinstance(naming_enabled[block], bool)
        ]
        if invalid_enabled:
            print(f"[ASSET_EXPORT_VALIDATE] 파일명 블록 토글 형식 오류: {invalid_enabled}")
            errors.append(self._export_issue(
                "invalid_naming_enabled",
                "파일명 블록의 켜기/끄기 값은 true 또는 false여야 합니다.",
                details=invalid_enabled,
            ))
            naming_enabled = {
                block: naming_enabled.get(block, True)
                if isinstance(naming_enabled.get(block, True), bool)
                else True
                for block in EXPORT_NAMING_BLOCKS
            }
        enabled_order = [block for block in naming_order if bool(naming_enabled.get(block, True))]
        if not enabled_order:
            print("[ASSET_EXPORT_VALIDATE] 모든 파일명 블록이 비활성화됨")
            errors.append(self._export_issue(
                "all_naming_blocks_disabled",
                "캐릭터·복장·표정 파일명 블록이 모두 꺼져 있습니다. 하나 이상 켜세요.",
            ))

        available_outfits = []
        available_expressions = set()
        for outfit_name in sorted(os.listdir(char_dir)):
            outfit_path = os.path.join(char_dir, outfit_name)
            if (
                outfit_name in ("Lora", AUTOMATCH_DEFAULT_OUTFIT_DIR)
                or not os.path.isdir(outfit_path)
            ):
                continue
            found_expressions = [
                expression_name
                for expression_name in sorted(os.listdir(outfit_path))
                if self._has_asset_media(os.path.join(outfit_path, expression_name))
            ]
            if not found_expressions:
                continue
            available_outfits.append(outfit_name)
            available_expressions.update(found_expressions)

        def _selection(raw, available, label, empty_code):
            if raw is None:
                return set(available)
            if not isinstance(raw, (list, tuple, set)):
                print(f"[ASSET_EXPORT_VALIDATE] {label} 선택 형식 오류: {type(raw).__name__}")
                errors.append(self._export_issue(
                    "invalid_selection",
                    f"선택한 {label} 목록 형식이 올바르지 않습니다.",
                ))
                return set()
            chosen = {value for value in raw if isinstance(value, str)}
            if not chosen:
                print(f"[ASSET_EXPORT_VALIDATE] 선택된 {label} 없음")
                errors.append(self._export_issue(empty_code, f"선택된 {label}이 없습니다."))
                return set()
            unknown = sorted(chosen - set(available))
            if unknown:
                print(f"[ASSET_EXPORT_VALIDATE] 존재하지 않는 {label} 선택: {unknown}")
                errors.append(self._export_issue(
                    "stale_selection",
                    f"선택한 {label} 중 현재 에셋 폴더에 없는 항목이 있습니다.",
                    details=unknown,
                ))
            return chosen & set(available)

        selected_outfit_set = _selection(
            selected_outfits, available_outfits, "복장", "empty_outfit_selection"
        )
        selected_expression_set = _selection(
            selected_expressions, available_expressions, "표정", "empty_expression_selection"
        )

        export_format = str(mapping.get("export_format") or "webp").lower()
        format_map = {
            "webp": ("WEBP", ".webp"),
            "png": ("PNG", ".png"),
            "jpeg": ("JPEG", ".jpg"),
            "jpg": ("JPEG", ".jpg"),
            "avif": ("AVIF", ".avif"),
        }
        if export_format not in format_map:
            print(f"[ASSET_EXPORT_VALIDATE] 지원하지 않는 출력 형식: {export_format!r}")
            errors.append(self._export_issue(
                "unsupported_export_format",
                f"지원하지 않는 이미지 형식입니다: {export_format}",
            ))
            export_format = "webp"
        pil_format, extension = format_map[export_format]

        missing_representatives = []
        raw_candidates = []
        for outfit_name in available_outfits:
            if outfit_name not in selected_outfit_set:
                continue
            outfit_path = os.path.join(char_dir, outfit_name)
            for expression_name in sorted(os.listdir(outfit_path)):
                expression_path = os.path.join(outfit_path, expression_name)
                if (
                    expression_name not in selected_expression_set
                    or not self._has_asset_media(expression_path)
                ):
                    continue
                rep_path = os.path.join(expression_path, "_representative.json")
                rep_file = ""
                if os.path.isfile(rep_path):
                    try:
                        with open(rep_path, "r", encoding="utf-8") as f:
                            rep_data = json.load(f)
                        if isinstance(rep_data, dict):
                            rep_file = rep_data.get("filename", "")
                    except Exception as e:
                        print(f"[ASSET_EXPORT_VALIDATE] 대표 이미지 정보 로드 실패: path={rep_path}, error={e}")
                        traceback.print_exc()
                if rep_file and (
                    not isinstance(rep_file, str)
                    or os.path.basename(rep_file) != rep_file
                    or rep_file in (".", "..")
                ):
                    print(
                        f"[ASSET_EXPORT_VALIDATE] 안전하지 않은 대표 이미지 파일명 무시: "
                        f"path={rep_path}, filename={rep_file!r}"
                    )
                    rep_file = ""
                if not rep_file or not os.path.isfile(os.path.join(expression_path, rep_file)):
                    missing_representatives.append({"outfit": outfit_name, "expression": expression_name})
                    continue
                image_path = os.path.join(expression_path, rep_file)
                prompt_data = self._load_asset_prompt_metadata(expression_path, rep_file)
                source_stat = os.stat(image_path)
                slot_id = self._export_video_slot_id(
                    outfit_name,
                    expression_name,
                    rep_file,
                )
                raw_candidates.append({
                    "slot_id": slot_id,
                    "outfit": outfit_name,
                    "expression": expression_name,
                    "source_filename": rep_file,
                    "image_path": image_path,
                    "source_size_bytes": int(source_stat.st_size),
                    "source_mtime_ns": int(source_stat.st_mtime_ns),
                    "is_video_animation": self._is_animated_asset(
                        image_path,
                        prompt_data,
                    ),
                })

        if missing_representatives:
            details = [f"{item['outfit']} / {item['expression']}" for item in missing_representatives]
            print(
                f"[ASSET_EXPORT_VALIDATE] 대표 이미지 누락으로 제외: "
                f"character={character!r}, combinations={details}"
            )
            warnings.append(self._export_issue(
                "missing_representative",
                f"대표 이미지가 없어 제외되는 조합이 {len(details)}개 있습니다.",
                details=details,
            ))
        if not raw_candidates:
            print(
                f"[ASSET_EXPORT_VALIDATE] 내보낼 대표 이미지 없음: character={character!r}, "
                f"outfits={sorted(selected_outfit_set)}, expressions={sorted(selected_expression_set)}"
            )
            errors.append(self._export_issue(
                "no_exportable_representatives",
                "선택한 복장·표정 조합에 내보낼 대표 이미지가 없습니다.",
                details=[f"복장: {', '.join(sorted(selected_outfit_set)) or '(없음)'}",
                         f"표정: {', '.join(sorted(selected_expression_set)) or '(없음)'}"],
            ))

        export_name = mapping.get("export_name") or character
        missing_outfits = set()
        missing_expressions = set()
        invalid_issue_keys = set()

        def _record_token_errors(token, label):
            token_errors = self._validate_export_token(token, label)
            for issue in token_errors:
                key = (issue["code"], issue["message"])
                if key not in invalid_issue_keys:
                    invalid_issue_keys.add(key)
                    errors.append(issue)
            return not token_errors

        for candidate in raw_candidates:
            parts = []
            valid = True
            for block in enabled_order:
                if block == "character":
                    token = export_name
                    label = "캐릭터 이름"
                elif block == "outfit":
                    token = outfit_map.get(candidate["outfit"], "")
                    label = f"복장 '{candidate['outfit']}'"
                    if not token:
                        missing_outfits.add(candidate["outfit"])
                        valid = False
                        continue
                else:
                    token = expression_map.get(candidate["expression"], "")
                    label = f"표정 '{candidate['expression']}'"
                    if not token:
                        missing_expressions.add(candidate["expression"])
                        valid = False
                        continue
                if not _record_token_errors(token, label):
                    valid = False
                parts.append(token)
            if not valid or not parts:
                continue
            candidate_extension = extension
            if candidate.get("is_video_animation"):
                candidate_extension = os.path.splitext(
                    candidate["source_filename"]
                )[1].lower()
                override = (
                    video_overrides.get(candidate["slot_id"])
                    if isinstance(video_overrides, dict)
                    else None
                )
                override_extension = str(
                    (override or {}).get("extension") or ""
                ).strip().lower()
                if override_extension in ASSET_ANIMATION_EXTENSIONS:
                    candidate_extension = override_extension
            filename = "_".join(parts) + candidate_extension
            if len(filename) > 240:
                errors.append(self._export_issue(
                    "filename_too_long",
                    f"최종 파일명이 240자를 초과합니다: {filename[:120]}…",
                ))
                continue
            files.append({**candidate, "filename": filename})

        if missing_outfits:
            names = sorted(missing_outfits)
            print(f"[ASSET_EXPORT_VALIDATE] 복장 매핑 누락으로 조합 제외: {names}")
            warnings.append(self._export_issue(
                "missing_outfit_mapping",
                f"선택한 복장 {len(names)}개의 치환 이름이 비어 있어 해당 조합을 제외합니다.",
                details=names,
            ))
        if missing_expressions:
            names = sorted(missing_expressions)
            print(f"[ASSET_EXPORT_VALIDATE] 표정 매핑 누락으로 조합 제외: {names}")
            warnings.append(self._export_issue(
                "missing_expression_mapping",
                f"선택한 표정 {len(names)}개의 치환 이름이 비어 있어 해당 조합을 제외합니다.",
                details=names,
            ))

        if raw_candidates and not files and (missing_outfits or missing_expressions):
            print(
                f"[ASSET_EXPORT_VALIDATE] 치환 이름이 채워진 내보내기 대상 없음: "
                f"character={character!r}, missing_outfits={sorted(missing_outfits)}, "
                f"missing_expressions={sorted(missing_expressions)}"
            )
            errors.append(self._export_issue(
                "no_mapped_export_files",
                "선택한 조합 중 치환 이름이 모두 채워진 이미지가 없습니다.",
                details=[
                    "치환 이름을 하나 이상 채우거나 LLM 자동 수정을 실행하세요.",
                    "빈 치환값이 있는 조합은 자동으로 제외됩니다.",
                ],
            ))

        collision_groups = {}
        for item in files:
            collision_groups.setdefault(
                self._normalize_export_collision_key(item["filename"]), []
            ).append(item)
        collisions = []
        for group in collision_groups.values():
            if len(group) < 2:
                continue
            collisions.append({
                "filename": group[0]["filename"],
                "sources": [
                    {"outfit": item["outfit"], "expression": item["expression"]}
                    for item in group
                ],
            })
        if collisions:
            details = []
            for collision in collisions:
                source_text = ", ".join(
                    f"{source['outfit']} / {source['expression']}"
                    for source in collision["sources"]
                )
                details.append(f"{collision['filename']} ← {source_text}")
            print(f"[ASSET_EXPORT_VALIDATE] 최종 파일명 충돌: {details}")
            errors.append(self._export_issue(
                "filename_collision",
                f"서로 다른 이미지가 같은 최종 파일명으로 매핑됩니다 ({len(collisions)}건).",
                details=details,
                collisions=collisions,
                resolution=(
                    "충돌한 복장·표정 치환값을 서로 다르게 바꾸거나, 파일명 구성에서 "
                    "복장/표정 블록을 다시 켠 뒤 재시도하세요."
                ),
            ))

        try:
            export_quality = max(1, min(90, int(mapping.get("export_quality", 90))))
        except (TypeError, ValueError) as e:
            print(f"[ASSET_EXPORT_VALIDATE] 출력 품질 형식 오류: {mapping.get('export_quality')!r}, error={e}")
            traceback.print_exc()
            errors.append(self._export_issue("invalid_export_quality", "이미지 품질은 1~90 사이 숫자여야 합니다."))
            export_quality = 90

        return {
            "success": not errors,
            "errors": errors,
            "warnings": warnings,
            "files": files,
            "file_count": len(files),
            "mapping": {
                **mapping,
                "export_name": export_name,
                "outfits": outfit_map,
                "expressions": expression_map,
                "export_format": export_format,
                "export_quality": export_quality,
                "pil_format": pil_format,
                "extension": extension,
                "naming_order": naming_order,
                "naming_enabled": naming_enabled,
            },
            "selection": {
                "outfits": sorted(selected_outfit_set),
                "expressions": sorted(selected_expression_set),
            },
        }

    @staticmethod
    def public_export_plan(plan: dict) -> dict:
        """로컬 절대 경로를 제외하고 API로 반환 가능한 검증 결과를 만든다."""
        return {
            "success": bool(plan.get("success")),
            "errors": plan.get("errors", []),
            "warnings": plan.get("warnings", []),
            "file_count": int(plan.get("file_count", 0)),
            "files": [
                {
                    "slot_id": item.get("slot_id", ""),
                    "outfit": item.get("outfit", ""),
                    "expression": item.get("expression", ""),
                    "filename": item.get("filename", ""),
                    "source_size_bytes": int(item.get("source_size_bytes", 0)),
                    "is_video_animation": bool(item.get("is_video_animation")),
                }
                for item in plan.get("files", [])
            ],
            "selection": plan.get("selection", {}),
        }

    @staticmethod
    def _validate_export_video_session_id(session_id: str) -> str:
        normalized = str(session_id or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{16}", normalized):
            print(
                f"[ASSET_EXPORT_VIDEO] 세션 id 검증 실패: "
                f"value={session_id!r}"
            )
            raise ValueError("영상 후처리 임시 저장소 식별자가 올바르지 않습니다")
        return normalized

    def _export_video_session_path(self, session_id: str) -> str:
        normalized = self._validate_export_video_session_id(session_id)
        root = os.path.realpath(EXPORT_VIDEO_SESSION_DIR)
        path = os.path.realpath(os.path.join(root, normalized))
        if os.path.commonpath([path, root]) != root or path == root:
            print(
                f"[ASSET_EXPORT_VIDEO] 안전하지 않은 세션 경로 거부: "
                f"session={session_id!r}, path={path!r}, root={root!r}"
            )
            raise ValueError("영상 후처리 임시 저장소 경로가 올바르지 않습니다")
        return path

    def _write_export_video_session(self, manifest: dict) -> None:
        session_id = self._validate_export_video_session_id(
            manifest.get("session_id", "")
        )
        session_path = self._export_video_session_path(session_id)
        os.makedirs(session_path, exist_ok=True)
        manifest["updated_at"] = time.time()
        manifest["expires_at"] = (
            manifest["updated_at"] + EXPORT_VIDEO_SESSION_TTL_SECONDS
        )
        manifest_path = os.path.join(session_path, "session.json")
        temp_path = f"{manifest_path}.{uuid.uuid4().hex}.tmp"
        try:
            with open(temp_path, "x", encoding="utf-8") as handle:
                json.dump(manifest, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, manifest_path)
        except Exception as exc:
            print(
                f"[ASSET_EXPORT_VIDEO] 세션 저장 실패: session={session_id!r}, "
                f"path={manifest_path!r}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            if os.path.isfile(temp_path):
                try:
                    os.remove(temp_path)
                except Exception as cleanup_exc:
                    print(
                        f"[ASSET_EXPORT_VIDEO] 실패 임시 manifest 정리 실패: "
                        f"path={temp_path!r}, error={cleanup_exc}"
                    )
                    traceback.print_exc()
            raise

    def _load_export_video_session(self, session_id: str) -> dict:
        normalized = self._validate_export_video_session_id(session_id)
        manifest_path = os.path.join(
            self._export_video_session_path(normalized),
            "session.json",
        )
        if not os.path.isfile(manifest_path):
            print(
                f"[ASSET_EXPORT_VIDEO] 세션 manifest 없음: "
                f"session={normalized!r}, path={manifest_path!r}"
            )
            raise FileNotFoundError("영상 후처리 임시 저장소를 찾을 수 없습니다")
        try:
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        except Exception as exc:
            print(
                f"[ASSET_EXPORT_VIDEO] 세션 manifest 로드 실패: "
                f"session={normalized!r}, path={manifest_path!r}, error={exc}"
            )
            traceback.print_exc()
            raise RuntimeError("영상 후처리 임시 저장소를 읽지 못했습니다") from exc
        if not isinstance(manifest, dict) or manifest.get("session_id") != normalized:
            print(
                f"[ASSET_EXPORT_VIDEO] 세션 manifest 형식 오류: "
                f"session={normalized!r}, value={manifest!r}"
            )
            raise RuntimeError("영상 후처리 임시 저장소 정보가 손상되었습니다")
        return manifest

    def _remove_export_video_session_path(self, session_path: str) -> None:
        root = os.path.realpath(EXPORT_VIDEO_SESSION_DIR)
        resolved = os.path.realpath(session_path)
        if os.path.commonpath([resolved, root]) != root or resolved == root:
            print(
                f"[ASSET_EXPORT_VIDEO] 안전하지 않은 세션 삭제 거부: "
                f"path={resolved!r}, root={root!r}"
            )
            raise ValueError("삭제할 영상 후처리 임시 저장소 경로가 올바르지 않습니다")
        if os.path.isdir(resolved):
            shutil.rmtree(resolved)

    def cleanup_expired_export_video_sessions(self) -> int:
        root = os.path.realpath(EXPORT_VIDEO_SESSION_DIR)
        if not os.path.isdir(root):
            print(
                f"[ASSET_EXPORT_VIDEO] 만료 세션 정리 스킵: 저장소 없음, root={root!r}"
            )
            return 0
        removed = 0
        now = time.time()
        with self._export_video_session_lock:
            for entry in os.scandir(root):
                if not entry.is_dir(follow_symlinks=False):
                    print(
                        f"[ASSET_EXPORT_VIDEO] 세션 외 파일 정리 스킵: path={entry.path!r}"
                    )
                    continue
                try:
                    manifest_path = os.path.join(entry.path, "session.json")
                    expires_at = 0.0
                    if os.path.isfile(manifest_path):
                        with open(manifest_path, "r", encoding="utf-8") as handle:
                            value = json.load(handle)
                        expires_at = float((value or {}).get("expires_at") or 0)
                    if expires_at > now:
                        continue
                    self._remove_export_video_session_path(entry.path)
                    removed += 1
                    print(
                        f"[ASSET_EXPORT_VIDEO] 만료 세션 정리 완료: path={entry.path!r}"
                    )
                except Exception as exc:
                    print(
                        f"[ASSET_EXPORT_VIDEO] 만료 세션 정리 실패: "
                        f"path={entry.path!r}, error={type(exc).__name__}: {exc}"
                    )
                    traceback.print_exc()
        return removed

    @staticmethod
    def _export_video_plan_signature(
        character: str,
        plan: dict,
        mapping: dict,
    ) -> str:
        payload = {
            "character": character,
            "selection": plan.get("selection", {}),
            "mapping": mapping,
            "files": [
                {
                    "slot_id": item.get("slot_id", ""),
                    "source_filename": item.get("source_filename", ""),
                    "source_size_bytes": int(item.get("source_size_bytes", 0)),
                    "source_mtime_ns": int(item.get("source_mtime_ns", 0)),
                    "filename": item.get("filename", ""),
                    "is_video_animation": bool(item.get("is_video_animation")),
                }
                for item in plan.get("files", [])
            ],
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _public_export_video_session(self, manifest: dict) -> dict:
        session_id = manifest.get("session_id", "")
        items = []
        for item in manifest.get("items", []):
            result_filename = str(item.get("result_filename") or "")
            result_url = ""
            if result_filename:
                result_url = (
                    f"/api/asset_mode/export_video_sessions/{session_id}/"
                    f"results/{item.get('slot_id', '')}?v={int(item.get('revision') or 0)}"
                )
            items.append({
                "slot_id": item.get("slot_id", ""),
                "outfit": item.get("outfit", ""),
                "expression": item.get("expression", ""),
                "source_filename": item.get("source_filename", ""),
                "export_filename": item.get("export_filename", ""),
                "source_size_bytes": int(item.get("source_size_bytes", 0)),
                "status": item.get("status", "idle"),
                "progress": float(item.get("progress", 0)),
                "phase": item.get("phase", ""),
                "error": item.get("error", ""),
                "queue_item_id": item.get("queue_item_id", ""),
                "result_url": result_url,
                "result_size_bytes": int(item.get("result_size_bytes", 0)),
                "result_fps": int(item.get("result_fps", 0)),
                "result_width": int(item.get("result_width", 0)),
                "result_height": int(item.get("result_height", 0)),
                "result_format": item.get("result_format", ""),
            })
        return {
            "success": True,
            "session_id": session_id,
            "character": manifest.get("character", ""),
            "created_at": float(manifest.get("created_at", 0)),
            "updated_at": float(manifest.get("updated_at", 0)),
            "expires_at": float(manifest.get("expires_at", 0)),
            "items": items,
        }

    def create_export_video_session(
        self,
        character: str,
        selected_outfits: list,
        selected_expressions: list,
        mapping: dict,
    ) -> dict:
        plan = self.build_character_export_plan(
            character,
            selected_outfits,
            selected_expressions,
            mapping_override=mapping,
        )
        if not plan.get("success"):
            print(
                f"[ASSET_EXPORT_VIDEO] 세션 생성 검증 실패: "
                f"character={character!r}, errors={plan.get('errors', [])!r}"
            )
            raise ValueError("영상 후처리 단계로 이동하기 전에 이름 치환 규칙을 확인하세요")
        video_files = [
            item for item in plan.get("files", [])
            if item.get("is_video_animation")
        ]
        if not video_files:
            print(
                f"[ASSET_EXPORT_VIDEO] 세션 생성 거부: 영상 대표 없음, "
                f"character={character!r}, selection={plan.get('selection', {})!r}"
            )
            raise ValueError("선택한 대표 이미지에 영상이 없습니다")
        signature = self._export_video_plan_signature(character, plan, mapping)
        now = time.time()
        os.makedirs(EXPORT_VIDEO_SESSION_DIR, exist_ok=True)
        self.cleanup_expired_export_video_sessions()
        with self._export_video_session_lock:
            for entry in os.scandir(EXPORT_VIDEO_SESSION_DIR):
                if not entry.is_dir(follow_symlinks=False):
                    continue
                try:
                    existing = self._load_export_video_session(entry.name)
                    if existing.get("plan_signature") == signature:
                        print(
                            f"[ASSET_EXPORT_VIDEO] 기존 세션 재사용: "
                            f"session={existing.get('session_id')!r}, character={character!r}"
                        )
                        return self._public_export_video_session(existing)
                except Exception as exc:
                    print(
                        f"[ASSET_EXPORT_VIDEO] 재사용 후보 세션 확인 실패: "
                        f"path={entry.path!r}, error={type(exc).__name__}: {exc}"
                    )
                    traceback.print_exc()
            session_id = uuid.uuid4().hex[:16]
            manifest = {
                "version": 1,
                "session_id": session_id,
                "character": character,
                "selection": copy.deepcopy(plan.get("selection", {})),
                "mapping": copy.deepcopy(mapping),
                "plan_signature": signature,
                "created_at": now,
                "updated_at": now,
                "expires_at": now + EXPORT_VIDEO_SESSION_TTL_SECONDS,
                "items": [
                    {
                        "slot_id": item["slot_id"],
                        "outfit": item["outfit"],
                        "expression": item["expression"],
                        "source_filename": item["source_filename"],
                        "export_filename": item["filename"],
                        "source_size_bytes": int(item.get("source_size_bytes", 0)),
                        "source_mtime_ns": int(item.get("source_mtime_ns", 0)),
                        "status": "idle",
                        "progress": 0.0,
                        "phase": "",
                        "error": "",
                        "queue_item_id": "",
                        "revision": 0,
                        "result_filename": "",
                        "result_size_bytes": 0,
                        "result_fps": 0,
                        "result_width": 0,
                        "result_height": 0,
                        "result_format": "",
                    }
                    for item in video_files
                ],
            }
            self._write_export_video_session(manifest)
            print(
                f"[ASSET_EXPORT_VIDEO] 세션 생성 완료: session={session_id!r}, "
                f"character={character!r}, videos={len(video_files)}"
            )
            return self._public_export_video_session(manifest)

    def get_export_video_session(self, session_id: str) -> dict:
        with self._export_video_session_lock:
            return self._public_export_video_session(
                self._load_export_video_session(session_id)
            )

    def prepare_export_video_jobs(
        self,
        session_id: str,
        slot_ids: list[str],
    ) -> list[dict]:
        normalized_slots = list(dict.fromkeys(
            str(value or "").strip() for value in slot_ids
            if str(value or "").strip()
        ))
        if not normalized_slots:
            print(
                f"[ASSET_EXPORT_VIDEO] 일괄 적용 거부: 선택 영상 없음, "
                f"session={session_id!r}, values={slot_ids!r}"
            )
            raise ValueError("후처리할 영상을 하나 이상 선택하세요")
        with self._export_video_session_lock:
            manifest = self._load_export_video_session(session_id)
            items = {
                item.get("slot_id", ""): item
                for item in manifest.get("items", [])
            }
            unknown = [slot_id for slot_id in normalized_slots if slot_id not in items]
            if unknown:
                print(
                    f"[ASSET_EXPORT_VIDEO] 일괄 적용 대상 불일치: "
                    f"session={session_id!r}, unknown={unknown!r}"
                )
                raise ValueError("선택한 영상 중 현재 임시 저장소에 없는 항목이 있습니다")
            active = [
                slot_id for slot_id in normalized_slots
                if items[slot_id].get("status") in {"staging", "queued", "processing"}
            ]
            if active:
                print(
                    f"[ASSET_EXPORT_VIDEO] 중복 실행 거부: "
                    f"session={session_id!r}, slots={active!r}"
                )
                raise ValueError("이미 후처리 중인 영상은 다시 등록할 수 없습니다")
            jobs = []
            for slot_id in normalized_slots:
                item = items[slot_id]
                revision = int(item.get("revision") or 0) + 1
                item.update({
                    "status": "staging",
                    "progress": 0.0,
                    "phase": "video_postprocess_preparing",
                    "error": "",
                    "queue_item_id": "",
                    "revision": revision,
                })
                jobs.append({
                    "slot_id": slot_id,
                    "revision": revision,
                    "source_ref": {
                        "kind": "asset",
                        "character": manifest.get("character", ""),
                        "outfit": item.get("outfit", ""),
                        "expression": item.get("expression", ""),
                        "filename": item.get("source_filename", ""),
                    },
                    "label": (
                        f"{item.get('outfit', '')} / {item.get('expression', '')} / "
                        f"{item.get('source_filename', '')}"
                    ),
                })
            self._write_export_video_session(manifest)
            return jobs

    def mark_export_video_jobs_queued(
        self,
        session_id: str,
        queue_items: dict[str, str],
    ) -> None:
        with self._export_video_session_lock:
            manifest = self._load_export_video_session(session_id)
            matched_slots = set()
            for item in manifest.get("items", []):
                slot_id = str(item.get("slot_id") or "")
                queue_id = str(queue_items.get(slot_id) or "")
                if not queue_id:
                    continue
                matched_slots.add(slot_id)
                item.update({
                    "status": "queued",
                    "phase": "video_postprocess_queued",
                    "queue_item_id": queue_id,
                    "error": "",
                })
            unmatched = sorted(set(queue_items) - matched_slots)
            if unmatched:
                print(
                    f"[ASSET_EXPORT_VIDEO] 큐 상태 저장 대상 누락: "
                    f"session={session_id!r}, slots={unmatched!r}"
                )
            self._write_export_video_session(manifest)

    def update_export_video_job_progress(
        self,
        session_id: str,
        slot_id: str,
        revision: int,
        detail: dict,
    ) -> None:
        with self._export_video_session_lock:
            manifest = self._load_export_video_session(session_id)
            item = next(
                (value for value in manifest.get("items", []) if value.get("slot_id") == slot_id),
                None,
            )
            if not item:
                print(
                    f"[ASSET_EXPORT_VIDEO] 진행 상태 대상 없음: "
                    f"session={session_id!r}, slot={slot_id!r}"
                )
                return
            if int(item.get("revision") or 0) != int(revision):
                print(
                    f"[ASSET_EXPORT_VIDEO] 오래된 진행 상태 무시: "
                    f"session={session_id!r}, slot={slot_id!r}, revision={revision!r}, "
                    f"current={item.get('revision')!r}"
                )
                return
            percentage = float((detail or {}).get("percentage") or 0)
            normalized_progress = max(0.0, min(100.0, percentage))
            phase = str((detail or {}).get("phase") or "")
            if (
                phase == str(item.get("phase") or "")
                and abs(normalized_progress - float(item.get("progress") or 0)) < 1.0
            ):
                return
            item["status"] = "processing" if percentage < 100 else item.get("status", "processing")
            item["progress"] = normalized_progress
            item["phase"] = phase
            self._write_export_video_session(manifest)

    def mark_export_video_job_failed(
        self,
        session_id: str,
        slot_id: str,
        revision: int,
        error: str,
    ) -> None:
        with self._export_video_session_lock:
            manifest = self._load_export_video_session(session_id)
            item = next(
                (value for value in manifest.get("items", []) if value.get("slot_id") == slot_id),
                None,
            )
            if not item or int(item.get("revision") or 0) != int(revision):
                print(
                    f"[ASSET_EXPORT_VIDEO] 실패 상태 대상 없음/교체됨: "
                    f"session={session_id!r}, slot={slot_id!r}, revision={revision!r}"
                )
                return
            result_filename = str(item.get("result_filename") or "")
            has_existing_result = False
            if result_filename:
                result_path = os.path.realpath(os.path.join(
                    self._export_video_session_path(session_id),
                    "results",
                    result_filename,
                ))
                result_root = os.path.realpath(os.path.join(
                    self._export_video_session_path(session_id),
                    "results",
                ))
                has_existing_result = (
                    os.path.commonpath([result_path, result_root]) == result_root
                    and os.path.isfile(result_path)
                )
            item.update({
                "status": "completed" if has_existing_result else "failed",
                "progress": 100.0 if has_existing_result else 0.0,
                "phase": "error",
                "error": (
                    "새 후처리에 실패해 기존 임시 결과를 유지했습니다: "
                    if has_existing_result else ""
                ) + str(error or "영상 후처리 실패"),
            })
            self._write_export_video_session(manifest)

    def commit_export_video_result(
        self,
        session_id: str,
        slot_id: str,
        revision: int,
        source_reference: dict,
        main_path: str,
        raw_path: str,
        extension: str,
        metadata: dict,
    ) -> dict:
        normalized_extension = str(extension or "").strip().lower()
        if normalized_extension not in ASSET_ANIMATION_EXTENSIONS:
            print(
                f"[ASSET_EXPORT_VIDEO] 결과 확장자 오류: extension={extension!r}, "
                f"session={session_id!r}, slot={slot_id!r}"
            )
            raise ValueError("영상 후처리 임시 결과는 AVIF 또는 WebP여야 합니다")
        for label, path in (("합성본", main_path), ("원본", raw_path)):
            if not os.path.isfile(path):
                print(
                    f"[ASSET_EXPORT_VIDEO] 스테이징 {label} 누락: path={path!r}, "
                    f"session={session_id!r}, slot={slot_id!r}"
                )
                raise FileNotFoundError(f"영상 후처리 {label} 결과가 없습니다")
        with self._export_video_session_lock:
            manifest = self._load_export_video_session(session_id)
            item = next(
                (value for value in manifest.get("items", []) if value.get("slot_id") == slot_id),
                None,
            )
            if not item:
                print(
                    f"[ASSET_EXPORT_VIDEO] 결과 저장 대상 없음: "
                    f"session={session_id!r}, slot={slot_id!r}"
                )
                raise FileNotFoundError("영상 후처리 임시 저장 대상을 찾을 수 없습니다")
            if int(item.get("revision") or 0) != int(revision):
                print(
                    f"[ASSET_EXPORT_VIDEO] 오래된 결과 폐기: session={session_id!r}, "
                    f"slot={slot_id!r}, revision={revision!r}, current={item.get('revision')!r}"
                )
                for path in (main_path, raw_path):
                    if os.path.isfile(path):
                        os.remove(path)
                return {"success": True, "discarded": True, "slot_id": slot_id}
            expected_ref = {
                "kind": "asset",
                "character": manifest.get("character", ""),
                "outfit": item.get("outfit", ""),
                "expression": item.get("expression", ""),
                "filename": item.get("source_filename", ""),
            }
            if any(
                str(source_reference.get(key) or "") != str(value or "")
                for key, value in expected_ref.items()
            ):
                print(
                    f"[ASSET_EXPORT_VIDEO] 결과 원본 참조 불일치: "
                    f"expected={expected_ref!r}, actual={source_reference!r}"
                )
                raise ValueError("영상 후처리 결과의 원본 정보가 임시 저장소와 다릅니다")
            session_path = self._export_video_session_path(session_id)
            result_dir = os.path.join(session_path, "results")
            os.makedirs(result_dir, exist_ok=True)
            result_filename = f"{slot_id}{normalized_extension}"
            result_path = os.path.join(result_dir, result_filename)
            previous_filename = str(item.get("result_filename") or "")
            os.replace(main_path, result_path)
            try:
                os.remove(raw_path)
            except Exception as exc:
                print(
                    f"[ASSET_EXPORT_VIDEO] 불필요한 raw 결과 정리 실패: "
                    f"path={raw_path!r}, error={exc}"
                )
                traceback.print_exc()
            if previous_filename and previous_filename != result_filename:
                previous_path = os.path.realpath(os.path.join(result_dir, previous_filename))
                if (
                    os.path.commonpath([previous_path, os.path.realpath(result_dir)])
                    == os.path.realpath(result_dir)
                    and os.path.isfile(previous_path)
                ):
                    try:
                        os.remove(previous_path)
                    except Exception as exc:
                        print(
                            f"[ASSET_EXPORT_VIDEO] 이전 결과 정리 실패: "
                            f"path={previous_path!r}, error={exc}"
                        )
                        traceback.print_exc()
            item.update({
                "status": "completed",
                "progress": 100.0,
                "phase": "video_postprocess_complete",
                "error": "",
                "result_filename": result_filename,
                "result_size_bytes": os.path.getsize(result_path),
                "result_fps": int((metadata or {}).get("fps") or 0),
                "result_width": int((metadata or {}).get("output_width") or 0),
                "result_height": int((metadata or {}).get("output_height") or 0),
                "result_format": normalized_extension.lstrip("."),
            })
            self._write_export_video_session(manifest)
            print(
                f"[ASSET_EXPORT_VIDEO] 임시 결과 저장 완료: session={session_id!r}, "
                f"slot={slot_id!r}, result={result_path!r}"
            )
            return {
                "success": True,
                "export_video_session_id": session_id,
                "export_video_slot_id": slot_id,
                "filename": result_filename,
                "is_video_animation": True,
            }

    def get_export_video_result_path(self, session_id: str, slot_id: str) -> str:
        with self._export_video_session_lock:
            manifest = self._load_export_video_session(session_id)
            item = next(
                (value for value in manifest.get("items", []) if value.get("slot_id") == slot_id),
                None,
            )
            if not item or not item.get("result_filename"):
                print(
                    f"[ASSET_EXPORT_VIDEO] 임시 결과 없음: "
                    f"session={session_id!r}, slot={slot_id!r}"
                )
                raise FileNotFoundError("영상 후처리 임시 결과가 없습니다")
            result_dir = os.path.realpath(os.path.join(
                self._export_video_session_path(session_id),
                "results",
            ))
            result_path = os.path.realpath(os.path.join(
                result_dir,
                str(item.get("result_filename") or ""),
            ))
            if (
                os.path.commonpath([result_path, result_dir]) != result_dir
                or not os.path.isfile(result_path)
            ):
                print(
                    f"[ASSET_EXPORT_VIDEO] 임시 결과 경로 오류/누락: "
                    f"session={session_id!r}, slot={slot_id!r}, path={result_path!r}"
                )
                raise FileNotFoundError("영상 후처리 임시 결과 파일이 없습니다")
            return result_path

    def build_export_video_session_plan(
        self,
        session_id: str,
    ) -> tuple[dict, dict, dict]:
        with self._export_video_session_lock:
            manifest = self._load_export_video_session(session_id)
            active_items = [
                item for item in manifest.get("items", [])
                if item.get("status") in {"staging", "queued", "processing"}
            ]
            if active_items:
                labels = [
                    f"{item.get('outfit', '')} / {item.get('expression', '')}"
                    for item in active_items
                ]
                print(
                    f"[ASSET_EXPORT_VIDEO] 처리 중 ZIP 생성 거부: "
                    f"session={session_id!r}, active={labels!r}"
                )
                raise ValueError("영상 후처리가 끝난 뒤 ZIP으로 내보내세요")
            overrides = {}
            for item in manifest.get("items", []):
                if item.get("status") != "completed" or not item.get("result_filename"):
                    continue
                result_path = self.get_export_video_result_path(
                    session_id,
                    item.get("slot_id", ""),
                )
                overrides[item["slot_id"]] = {
                    "path": result_path,
                    "extension": os.path.splitext(result_path)[1].lower(),
                }
            selection = manifest.get("selection", {})
            plan = self.build_character_export_plan(
                manifest.get("character", ""),
                selection.get("outfits", []),
                selection.get("expressions", []),
                mapping_override=manifest.get("mapping", {}),
                video_overrides=overrides,
            )
            if not plan.get("success"):
                print(
                    f"[ASSET_EXPORT_VIDEO] ZIP 직전 재검증 실패: "
                    f"session={session_id!r}, errors={plan.get('errors', [])!r}"
                )
                raise ValueError("임시 저장소 생성 후 대표 이미지나 이름 치환 규칙이 변경되었습니다")
            expected_sources = {
                item.get("slot_id", ""): (
                    item.get("source_filename", ""),
                    int(item.get("source_size_bytes", 0)),
                    int(item.get("source_mtime_ns", 0)),
                )
                for item in manifest.get("items", [])
            }
            current_sources = {
                item.get("slot_id", ""): (
                    item.get("source_filename", ""),
                    int(item.get("source_size_bytes", 0)),
                    int(item.get("source_mtime_ns", 0)),
                )
                for item in plan.get("files", [])
                if item.get("is_video_animation")
            }
            if expected_sources != current_sources:
                print(
                    f"[ASSET_EXPORT_VIDEO] 대표 영상 변경 감지: session={session_id!r}, "
                    f"expected={expected_sources!r}, current={current_sources!r}"
                )
                raise ValueError("영상 후처리 중 대표 영상이 변경되었습니다. 새 임시 저장소를 시작하세요")
            return manifest, plan, overrides

    def delete_export_video_session(self, session_id: str) -> None:
        with self._export_video_session_lock:
            session_path = self._export_video_session_path(session_id)
            if not os.path.isdir(session_path):
                print(
                    f"[ASSET_EXPORT_VIDEO] 정리할 세션 없음: session={session_id!r}"
                )
                return
            self._remove_export_video_session_path(session_path)
            print(
                f"[ASSET_EXPORT_VIDEO] ZIP 완료 세션 정리: session={session_id!r}"
            )

    def save_character_name_mapping(self, character: str, export_name: str,
                                    outfit_mapping: dict, expression_mapping: dict,
                                    export_format: str = "webp", export_quality: int = 90,
                                    naming_order: list = None, naming_enabled: dict = None) -> dict:
        """캐릭터 이름 치환 규칙 저장."""
        if not isinstance(character, str) or not character.strip():
            print(f"[ASSET_NAME_MAPPING] 저장 거부: character={character!r}")
            raise ValueError("캐릭터 이름이 필요합니다.")
        if not isinstance(export_name, str):
            print(f"[ASSET_NAME_MAPPING] 저장 거부: export_name type={type(export_name).__name__}")
            raise ValueError("캐릭터 치환 이름은 문자열이어야 합니다.")
        if not isinstance(outfit_mapping, dict) or not isinstance(expression_mapping, dict):
            print(
                f"[ASSET_NAME_MAPPING] 저장 거부: outfits={type(outfit_mapping).__name__}, "
                f"expressions={type(expression_mapping).__name__}"
            )
            raise ValueError("복장/표정 치환 규칙은 JSON 객체여야 합니다.")

        if export_name:
            token_errors = self._validate_export_token(export_name, "캐릭터 이름")
            if token_errors:
                print(f"[ASSET_NAME_MAPPING] 저장 거부: {token_errors[0]['message']}")
                raise ValueError(token_errors[0]["message"])
        cleaned_mappings = {}
        for category, mapping in (("outfits", outfit_mapping), ("expressions", expression_mapping)):
            label = "복장" if category == "outfits" else "표정"
            cleaned = {}
            for original, mapped in mapping.items():
                if not isinstance(original, str):
                    print(
                        f"[ASSET_NAME_MAPPING] 저장 거부: {label} 원본 키 형식="
                        f"{type(original).__name__}"
                    )
                    raise ValueError(f"{label} 원본 이름은 문자열이어야 합니다.")
                if mapped == "":
                    print(f"[ASSET_NAME_MAPPING] 빈 치환값 제거: {label}={original!r}")
                    continue
                token_errors = self._validate_export_token(mapped, f"{label} '{original}'")
                if token_errors:
                    print(f"[ASSET_NAME_MAPPING] 저장 거부: {token_errors[0]['message']}")
                    raise ValueError(token_errors[0]["message"])
                cleaned[original] = mapped
            cleaned_mappings[category] = cleaned
        outfit_mapping = cleaned_mappings["outfits"]
        expression_mapping = cleaned_mappings["expressions"]

        export_format = str(export_format or "webp").lower()
        if export_format not in ("webp", "png", "jpeg", "jpg", "avif"):
            print(f"[ASSET_NAME_MAPPING] 저장 거부: export_format={export_format!r}")
            raise ValueError(f"지원하지 않는 이미지 형식입니다: {export_format}")
        try:
            export_quality = max(1, min(90, int(export_quality)))
        except (TypeError, ValueError) as e:
            print(f"[ASSET_NAME_MAPPING] 저장 거부: export_quality={export_quality!r}, error={e}")
            traceback.print_exc()
            raise ValueError("이미지 품질은 1~90 사이 숫자여야 합니다.") from e

        if naming_order is None:
            naming_order = list(EXPORT_NAMING_BLOCKS)
        if (
            not isinstance(naming_order, list)
            or len(naming_order) != len(EXPORT_NAMING_BLOCKS)
            or not all(isinstance(block, str) for block in naming_order)
            or set(naming_order) != set(EXPORT_NAMING_BLOCKS)
        ):
            print(f"[ASSET_NAME_MAPPING] 저장 거부: naming_order={naming_order!r}")
            raise ValueError("파일명 블록 순서는 캐릭터·복장·표정을 각각 한 번씩 포함해야 합니다.")

        if naming_enabled is None:
            naming_enabled = {block: True for block in EXPORT_NAMING_BLOCKS}
        if not isinstance(naming_enabled, dict) or any(
            block in naming_enabled and not isinstance(naming_enabled[block], bool)
            for block in EXPORT_NAMING_BLOCKS
        ):
            print(f"[ASSET_NAME_MAPPING] 저장 거부: naming_enabled={naming_enabled!r}")
            raise ValueError("파일명 블록의 켜기/끄기 값은 true 또는 false여야 합니다.")
        naming_enabled = {
            block: naming_enabled.get(block, True) for block in EXPORT_NAMING_BLOCKS
        }
        if not any(naming_enabled.values()):
            print("[ASSET_NAME_MAPPING] 저장 거부: 모든 파일명 블록 비활성화")
            raise ValueError("캐릭터·복장·표정 파일명 블록을 하나 이상 켜야 합니다.")

        data = self._load_name_mapping()
        data[character] = {
            "export_name": export_name,
            "outfits": outfit_mapping,
            "expressions": expression_mapping,
            "export_format": export_format,
            "export_quality": export_quality,
            "naming_order": naming_order,
            "naming_enabled": naming_enabled,
        }
        self._save_name_mapping(data)
        return {"success": True}

    def get_ep_settings(self, character: str) -> dict:
        data = self._load_name_mapping()
        return data.get(character, {}).get("ep_settings", {})

    def get_last_ep_settings(self) -> dict:
        data = self._load_name_mapping()
        last_char = data.get("_last_ep_settings_character", "")
        if not last_char:
            return {}
        settings = data.get(last_char, {}).get("ep_settings", {})
        if settings:
            settings["character"] = last_char
        return settings

    def save_ep_settings(self, character: str, settings: dict) -> dict:
        data = self._load_name_mapping()
        if character not in data:
            data[character] = {
                "export_name": character,
                "outfits": {},
                "expressions": {},
            }
        data[character]["ep_settings"] = settings
        data["_last_ep_settings_character"] = character
        self._save_name_mapping(data)
        return {"success": True}

    def write_character_export_entries(
        self,
        zf,
        character: str,
        *,
        export_plan: dict,
        video_overrides: dict | None = None,
        postprocess_settings: dict | None = None,
        used_names: set[str] | None = None,
        on_file_start: Callable[[dict, str], None] | None = None,
        on_file_done: Callable[[dict, str], None] | None = None,
        cancel_event: threading.Event | None = None,
        executor: ThreadPoolExecutor | None = None,
        max_workers: int | None = None,
    ) -> int:
        """Write a validated character export plan directly into an open ZipFile."""
        import zipfile, io, logging
        from PIL import Image
        from asset_postprocess import apply_postprocess, has_active_postprocess

        log = logging.getLogger("asset_export")
        postprocess_active = has_active_postprocess(
            self.asset_workspace, postprocess_settings
        )
        mapping = export_plan["mapping"]
        export_format = mapping["export_format"]
        export_quality = mapping["export_quality"]
        pil_format = mapping["pil_format"]
        ext = mapping["extension"]

        # 로컬 저장 품질 (90) 대비 보정값 계산
        # 사용자가 80 설정 → PIL quality = round(80/0.9) ≈ 89 → 유효 품질 ~80%
        LOCAL_QUALITY = 90
        if export_quality >= LOCAL_QUALITY:
            pil_quality = LOCAL_QUALITY
            need_recompress = False
        else:
            pil_quality = min(100, round(export_quality / (LOCAL_QUALITY / 100)))
            need_recompress = True

        abort_event = threading.Event()

        def check_cancelled() -> None:
            if abort_event.is_set() or (cancel_event is not None and cancel_event.is_set()):
                raise AssetExportCancelledError("ZIP 내보내기가 취소되었습니다.")

        seen_names = used_names if used_names is not None else set()
        entries: list[tuple[dict, str, int]] = []
        for item in export_plan["files"]:
            check_cancelled()
            rep_file = item["source_filename"]
            zip_name = item["filename"]
            collision_key = self._normalize_export_collision_key(zip_name)
            if collision_key in seen_names:
                print(f"[ZIP 내보내기] 내부 충돌 감지: {zip_name}")
                raise RuntimeError(f"사전 검증 후 파일명 충돌이 다시 감지되었습니다: {zip_name}")
            seen_names.add(collision_key)

            orig_ext = os.path.splitext(rep_file)[1].lower()
            target_ext = os.path.splitext(zip_name)[1].lower()
            compress_type = (
                zipfile.ZIP_STORED
                if target_ext in _UNCOMPRESSED_ZIP_EXTENSIONS
                else zipfile.ZIP_DEFLATED
            )
            if item.get("is_video_animation"):
                action = "video"
            elif orig_ext == ext and not need_recompress and not postprocess_active:
                action = "copy"
            elif postprocess_active:
                action = "postprocess"
            else:
                action = "convert"
            entries.append((item, action, compress_type))

        conversion_count = sum(1 for _, action, _ in entries if action in ("convert", "postprocess"))
        configured_workers = EXPORT_CONVERSION_MAX_WORKERS if max_workers is None else max(1, int(max_workers))
        worker_count = max(1, min(configured_workers, conversion_count)) if conversion_count > 1 else 1

        log.info(
            f"[ZIP 내보내기] 시작 — 캐릭터: {character}, "
            f"선택 복장={export_plan['selection']['outfits']}, 선택 표정={export_plan['selection']['expressions']}, "
            f"파일={export_plan['file_count']}개, 포맷={export_format}, 품질={export_quality}, 스레드={worker_count}"
        )

        def _prepare_entry(entry: tuple[dict, str, int]):
            item, action, compress_type = entry
            check_cancelled()
            rep_file = item["source_filename"]
            img_path = item["image_path"]
            zip_name = item["filename"]
            orig_ext = os.path.splitext(rep_file)[1].lower()

            if action == "video":
                override = (
                    video_overrides.get(item.get("slot_id", ""))
                    if isinstance(video_overrides, dict)
                    else None
                )
                override_path = os.path.realpath(
                    str((override or {}).get("path") or "")
                )
                source_for_zip = img_path
                if override_path and os.path.isfile(override_path):
                    source_for_zip = override_path
                elif override:
                    print(
                        f"[ZIP 내보내기] 영상 임시 결과 누락: "
                        f"slot={item.get('slot_id', '')!r}, path={override_path!r}, "
                        f"source={img_path!r}"
                    )
                    raise FileNotFoundError(
                        "영상 후처리 임시 결과 파일이 없어 ZIP을 만들 수 없습니다"
                    )
                return ("video", item, action, compress_type, source_for_zip, source_for_zip != img_path)

            if action == "copy":
                return ("copy", item, action, compress_type, img_path, False)

            try:
                log.info(
                    f"[ZIP 내보내기] 변환 중: "
                    f"{rep_file} → {zip_name} ({pil_format}, q={pil_quality}"
                    f"{', 후처리' if postprocess_active else ''})"
                )
                with Image.open(img_path) as opened:
                    opened.load()
                    img = opened
                    created_images = []
                    try:
                        applied_postprocess = False
                        if postprocess_active:
                            processed, applied_postprocess = apply_postprocess(
                                img, self.asset_workspace, postprocess_settings
                            )
                            if processed is not img:
                                created_images.append(processed)
                            img = processed
                        check_cancelled()
                        if not applied_postprocess and orig_ext == ext and not need_recompress:
                            return ("copy_unmodified", item, action, compress_type, img_path, False)

                        if pil_format == "JPEG" and img.mode in ("RGBA", "LA", "P"):
                            converted = img.convert("RGB")
                            created_images.append(converted)
                            img = converted
                        elif pil_format != "AVIF" and img.mode not in ("RGB", "RGBA"):
                            converted = img.convert("RGBA") if pil_format != "JPEG" else img.convert("RGB")
                            created_images.append(converted)
                            img = converted

                        save_kwargs = {"format": pil_format}
                        if pil_format in ("WEBP", "JPEG", "AVIF"):
                            save_kwargs["quality"] = pil_quality
                        if pil_format == "WEBP":
                            save_kwargs["method"] = 6
                        with io.BytesIO() as img_buf:
                            img.save(img_buf, **save_kwargs)
                            check_cancelled()
                            encoded = img_buf.getvalue()
                        return ("bytes", item, action, compress_type, encoded, False)
                    finally:
                        for temp_img in created_images:
                            try:
                                temp_img.close()
                            except Exception:
                                pass
            except AssetExportCancelledError:
                raise
            except Exception as e:
                print(
                    f"[ZIP 내보내기] 이미지 변환 실패: source={img_path}, "
                    f"target={zip_name}, format={pil_format}, error={e}"
                )
                traceback.print_exc()
                raise RuntimeError(
                    f"이미지 변환에 실패했습니다: {rep_file} → {zip_name} ({e})"
                ) from e

        added = 0

        def _write_prepared(prepared) -> None:
            nonlocal added
            kind, item, action, compress_type, payload, is_video_override = prepared
            zip_name = item["filename"]
            if kind == "video":
                zf.write(payload, zip_name, compress_type=compress_type)
                log.info(
                    f"[ZIP 내보내기] [{added + 1}] 영상 "
                    f"{'후처리 결과' if is_video_override else '원본'} 추가: "
                    f"{zip_name} (포맷·품질 설정 무시)"
                )
            elif kind == "copy":
                zf.write(payload, zip_name, compress_type=compress_type)
                log.info(f"[ZIP 내보내기] [{added + 1}] 원본 그대로 추가: {zip_name}")
            elif kind == "copy_unmodified":
                zf.write(payload, zip_name, compress_type=compress_type)
                log.info(
                    f"[ZIP 내보내기] [{added + 1}] 후처리 미적용 대상 원본 그대로 추가: {zip_name}"
                )
            else:
                zf.writestr(zip_name, payload, compress_type=compress_type)
                log.info(
                    f"[ZIP 내보내기] [{added + 1}] 변환 완료: "
                    f"{zip_name} ({len(payload)} bytes)"
                )
            added += 1
            if on_file_done is not None:
                on_file_done(item, action)

        if worker_count <= 1:
            for entry in entries:
                check_cancelled()
                item, action, _ = entry
                if on_file_start is not None:
                    on_file_start(item, action)
                _write_prepared(_prepare_entry(entry))
            return added

        # Initialize Pillow format plugins on the calling thread before spawning workers.
        Image.init()
        if pil_format == "AVIF":
            try:
                import pillow_avif  # noqa: F401
            except ImportError:
                pass

        owns_executor = executor is None
        pool = executor or ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="asset-export-worker",
        )
        pending: dict = {}

        def _drain_one_batch() -> None:
            while pending:
                check_cancelled()
                done, _ = wait_futures(
                    pending.keys(),
                    timeout=0.2,
                    return_when=FIRST_COMPLETED,
                )
                if not done:
                    continue
                for future in done:
                    pending.pop(future, None)
                    prepared = future.result()
                    check_cancelled()
                    _write_prepared(prepared)
                return

        try:
            for entry in entries:
                check_cancelled()
                item, action, _ = entry
                if action in ("video", "copy"):
                    if on_file_start is not None:
                        on_file_start(item, action)
                    _write_prepared(_prepare_entry(entry))
                    continue
                while len(pending) >= worker_count:
                    _drain_one_batch()
                check_cancelled()
                if on_file_start is not None:
                    on_file_start(item, action)
                pending[pool.submit(_prepare_entry, entry)] = entry

            while pending:
                _drain_one_batch()
        except BaseException:
            abort_event.set()
            for future in list(pending):
                future.cancel()
            if pending:
                wait_futures(pending.keys())
            raise
        finally:
            if owns_executor:
                pool.shutdown(wait=True)

        return added

    def export_character_zip(
        self,
        character: str,
        selected_outfits=None,
        selected_expressions=None,
        mapping_override: dict | None = None,
        export_plan: dict | None = None,
        video_overrides: dict | None = None,
        postprocess_settings: dict | None = None,
    ):
        """캐릭터의 대표 이미지를 이름 치환 규칙에 따라 이름_복장_표정.ext로 만들어 zip 반환.
        selected_outfits / selected_expressions(디렉터리명 리스트)가 주어지면 해당 항목만 내보낸다.
        None이면 전체 내보내기(기존 동작)."""
        import zipfile, io, logging

        log = logging.getLogger("asset_export")
        plan = export_plan or self.build_character_export_plan(
            character,
            selected_outfits,
            selected_expressions,
            mapping_override,
            video_overrides,
        )
        if not plan.get("success"):
            for issue in plan.get("errors", []):
                print(
                    f"[ZIP 내보내기] 사전 검증 실패: code={issue.get('code')}, "
                    f"message={issue.get('message')}, details={issue.get('details', [])}"
                )
            return None

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
            added = self.write_character_export_entries(
                zf,
                character,
                export_plan=plan,
                video_overrides=video_overrides,
                postprocess_settings=postprocess_settings,
            )

        if added == 0:
            print(f"[ZIP 내보내기] 추가된 파일 없음: character={character!r}")
            return None
        buf.seek(0)
        log.info(
            f"[ZIP 내보내기] 완료 — 총 {added}개 파일, "
            f"ZIP 크기={buf.getbuffer().nbytes / 1024:.1f}KB"
        )
        return buf

    # ─── 표정 프로필 ─────────────────────────────────────
    def scan_expression_profiles(self, character: str, outfit: str) -> dict:
        """캐릭터/복장 경로에서 표정 프로필 폴더 상태를 스캔.
        tags.json의 표정 목록과 실제 폴더를 비교하여 상태 반환."""
        expr_list = self.list_expressions()
        char_dir = os.path.join(self.asset_dir, self._safe_dirname(character))
        outfit_dir = os.path.join(char_dir, self._safe_dirname(outfit))
        results = []
        for expr_name in expr_list:
            expr_dir = os.path.join(outfit_dir, self._safe_dirname(expr_name))
            exists = os.path.isdir(expr_dir)
            has_images = False
            representative = ""
            image_count = 0
            if exists:
                for f in os.listdir(expr_dir):
                    if f.startswith("_"):
                        continue
                    fp = os.path.join(expr_dir, f)
                    if os.path.isfile(fp):
                        ext = os.path.splitext(f)[1].lower()
                        if ext in (".webp", ".png", ".jpg", ".jpeg", ".avif"):
                            image_count += 1
                            has_images = True
                rep_path = os.path.join(expr_dir, "_representative.json")
                if os.path.isfile(rep_path):
                    try:
                        with open(rep_path, "r", encoding="utf-8") as f:
                            representative = json.load(f).get("filename", "")
                    except Exception:
                        pass
            results.append({
                "name": expr_name,
                "folder_exists": exists,
                "has_images": has_images,
                "image_count": image_count,
                "representative": representative,
            })
        return {"profiles": results, "character": character, "outfit": outfit}

    def create_expression_profile_folders(self, character: str, outfit: str, expressions: list = None) -> dict:
        """지정한 캐릭터/복장 경로에 표정 폴더를 생성.
        expressions가 None이면 tags.json의 모든 표정에 대해 생성."""
        if expressions is None:
            expressions = self.list_expressions()
        char_dir = os.path.join(self.asset_dir, self._safe_dirname(character))
        outfit_dir = os.path.join(char_dir, self._safe_dirname(outfit))
        created = []
        skipped = []
        for expr_name in expressions:
            expr_dir = os.path.join(outfit_dir, self._safe_dirname(expr_name))
            if os.path.isdir(expr_dir):
                skipped.append(expr_name)
            else:
                os.makedirs(expr_dir, exist_ok=True)
                created.append(expr_name)
        return {"success": True, "created": created, "skipped": skipped}

    # ─── 프리셋매니징: hidden_tags I/O ──────────────────────
    def load_hidden_tags(self):
        """hidden_tags.json 로드"""
        os.makedirs(self.asset_data_dir, exist_ok=True)
        if os.path.isfile(self.hidden_tags_file):
            try:
                with open(self.hidden_tags_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"[ASSET_MODE] hidden_tags 로드 실패: {e}")
                traceback.print_exc()
        return {}

    def save_hidden_tags(self, data: dict):
        """hidden_tags.json 저장"""
        write_json_atomic(Path(self.hidden_tags_file), data)

    def get_hidden_tags(self) -> dict:
        """프리셋매니징용: hidden_tags + 활성 tags 병합 반환"""
        return {
            "active": self._get_active_presets(),
            "hidden": self.load_hidden_tags(),
        }

    def _get_active_presets(self) -> dict:
        """현재 tags.json에서 숨김 관리 대상 카테고리만 추출"""
        result = {}
        for cat in PRESET_VISIBILITY_CATEGORIES:
            val = self._tags.get(cat, {})
            # appearances/outfits/expressions은 dict, quality_presets 등도 dict
            result[cat] = copy.deepcopy(val) if isinstance(val, dict) else list(val) if isinstance(val, list) else val
        return result

    # ─── 프리셋매니징: 숨기기 / 복원 ───────────────────────
    def hide_preset(self, category: str, name: str) -> dict:
        """프리셋을 tags.json에서 hidden_tags.json으로 이동"""
        if category not in PRESET_VISIBILITY_CATEGORIES:
            print(f"[ASSET_MODE] hide_preset: 지원하지 않는 카테고리 '{category}'")
            return {"success": False, "error": f"지원하지 않는 카테고리: {category}"}

        cat_data = self._tags.get(category, {})
        if isinstance(cat_data, dict):
            if name not in cat_data:
                print(f"[ASSET_MODE] hide_preset: '{name}'을(를) {category}에서 찾을 수 없음")
                return {"success": False, "error": f"'{name}'을(를) 찾을 수 없습니다."}
            tag_value = copy.deepcopy(cat_data[name])
        else:
            print(f"[ASSET_MODE] hide_preset: 카테고리 '{category}'가 dict가 아님")
            return {"success": False, "error": f"카테고리 '{category}' 구조 오류"}

        # hidden_tags에 추가
        hidden = self.load_hidden_tags()
        hidden_cat = hidden.setdefault(category, {})
        if name in hidden_cat:
            print(f"[ASSET_MODE] hide_preset: '{name}'이(가) 이미 숨김 상태")
            return {"success": False, "error": f"'{name}'은(는) 이미 숨김 처리되어 있습니다."}
        hidden_cat[name] = tag_value
        self.save_hidden_tags(hidden)

        # tags.json에서 제거
        del cat_data[name]
        self.save_tags()

        self._log("preset_hidden", {"category": category, "name": name})
        return {"success": True}

    def hide_presets_batch(self, category: str, names: list) -> dict:
        """여러 프리셋을 일괄 숨기기"""
        results = []
        for name in names:
            r = self.hide_preset(category, name)
            results.append({"name": name, **r})
        return {"success": True, "results": results}

    def restore_preset(self, category: str, name: str) -> dict:
        """숨김 프리셋을 hidden_tags.json에서 tags.json으로 복원"""
        if category not in PRESET_VISIBILITY_CATEGORIES:
            print(f"[ASSET_MODE] restore_preset: 지원하지 않는 카테고리 '{category}'")
            return {"success": False, "error": f"지원하지 않는 카테고리: {category}"}

        hidden = self.load_hidden_tags()
        hidden_cat = hidden.get(category, {})
        if name not in hidden_cat:
            print(f"[ASSET_MODE] restore_preset: '{name}'을(를) 숨김 목록에서 찾을 수 없음")
            return {"success": False, "error": f"'{name}'을(를) 숨김 목록에서 찾을 수 없습니다."}

        tag_value = copy.deepcopy(hidden_cat[name])

        # tags.json에 복원 (이미 존재하면 에러)
        cat_data = self._tags.setdefault(category, {})
        if isinstance(cat_data, dict) and name in cat_data:
            print(f"[ASSET_MODE] restore_preset: '{name}'이(가) 이미 tags.json에 존재함")
            return {"success": False, "error": f"'{name}'은(는) 이미 활성 상태입니다."}
        if isinstance(cat_data, dict):
            cat_data[name] = tag_value
        self.save_tags()

        # hidden_tags에서 제거
        del hidden_cat[name]
        if not hidden_cat:
            hidden.pop(category, None)
        self.save_hidden_tags(hidden)

        self._log("preset_restored", {"category": category, "name": name})
        return {"success": True}

    def restore_presets_batch(self, category: str, names: list) -> dict:
        """여러 숨김 프리셋을 일괄 복원"""
        results = []
        for name in names:
            r = self.restore_preset(category, name)
            results.append({"name": name, **r})
        return {"success": True, "results": results}

    # ─── 프리셋매니징: 이름 변경 ───────────────────────────
    # 카테고리 → characters[*] 참조 필드 매핑
    _PRESET_REF_FIELD = {
        "appearances": "appearance",
        "outfits": "outfit",
        "expressions": "expression",
    }

    def rename_preset(self, category: str, old_name: str, new_name: str) -> dict:
        """프리셋 이름 변경 (활성/숨김 모두 지원).
        appearances/outfits/expressions 인 경우 characters[*] 참조도 함께 갱신.
        """
        if category not in PRESET_MGMT_CATEGORIES:
            print(f"[ASSET_MODE] rename_preset: 지원하지 않는 카테고리 '{category}'")
            return {"success": False, "error": f"지원하지 않는 카테고리: {category}"}

        old_name = (old_name or "").strip()
        new_name = (new_name or "").strip()
        if not old_name:
            print("[ASSET_MODE] rename_preset: 기존 이름이 비어있음")
            return {"success": False, "error": "기존 이름이 비어있습니다."}
        if not new_name:
            print("[ASSET_MODE] rename_preset: 새 이름이 비어있음")
            return {"success": False, "error": "새 이름을 입력해주세요."}
        if old_name == new_name:
            return {"success": False, "error": "새 이름이 현재 이름과 같습니다."}

        # 활성(tags.json) / 숨김(hidden_tags.json) 양쪽 탐색
        cat_data = self._tags.get(category, {})
        hidden = self.load_hidden_tags()
        hidden_cat = hidden.get(category, {})

        in_active = isinstance(cat_data, dict) and old_name in cat_data
        in_hidden = isinstance(hidden_cat, dict) and old_name in hidden_cat
        if not in_active and not in_hidden:
            print(f"[ASSET_MODE] rename_preset: '{old_name}'을(를) {category}에서 찾을 수 없음")
            return {"success": False, "error": f"'{old_name}'을(를) 찾을 수 없습니다."}

        # 새 이름 충돌 검사 (같은 카테고리의 활성/숨김 양쪽)
        if isinstance(cat_data, dict) and new_name in cat_data and new_name != old_name:
            return {"success": False, "error": f"이미 존재하는 이름입니다: '{new_name}'"}
        if isinstance(hidden_cat, dict) and new_name in hidden_cat and new_name != old_name:
            return {"success": False, "error": f"숨김 목록에 이미 존재하는 이름입니다: '{new_name}'"}

        # 순서 보존하며 키 교체
        def _rebuild(d: dict) -> dict:
            return {(new_name if k == old_name else k): v for k, v in d.items()}

        touched_tags = False
        touched_hidden = False
        if in_active:
            self._tags[category] = _rebuild(cat_data)
            touched_tags = True
        if in_hidden:
            hidden[category] = _rebuild(hidden_cat)
            touched_hidden = True

        # 캐릭터 참조 갱신 (appearances/outfits/expressions)
        ref_field = self._PRESET_REF_FIELD.get(category)
        ref_count = 0
        if ref_field:
            chars = self._tags.get("characters", {})
            for c in chars.values():
                if isinstance(c, dict) and c.get(ref_field) == old_name:
                    c[ref_field] = new_name
                    ref_count += 1
            if ref_count > 0:
                touched_tags = True

        if touched_tags:
            self.save_tags()
        if touched_hidden:
            self.save_hidden_tags(hidden)

        self._log("preset_renamed", {
            "category": category, "old": old_name, "new": new_name,
            "ref_updated": ref_count,
        })
        print(f"[ASSET_MODE] rename_preset: '{old_name}' -> '{new_name}' ({category}), 참조 {ref_count}건 갱신")
        return {"success": True, "ref_updated": ref_count}

    @staticmethod
    def _split_tags_preserving_parens(text: str) -> list:
        """쉼표로 분리하되 괄호 () [] {} 내부의 쉼표는 무시."""
        tags = []
        depth = 0
        buf = []
        for ch in text:
            if ch in '({[':
                depth += 1
                buf.append(ch)
            elif ch in ')}]':
                depth = max(0, depth - 1)
                buf.append(ch)
            elif ch == ',' and depth == 0:
                tag = ''.join(buf).strip()
                if tag:
                    tags.append(tag)
                buf = []
            else:
                buf.append(ch)
        tag = ''.join(buf).strip()
        if tag:
            tags.append(tag)
        return tags

    # ─── 프리셋매니징: 추가 / 수정 ─────────────────────────
    def _parse_managed_preset_value(self, category: str, tags_text: str):
        """Parse editor content into its storage format, including empty presets."""
        if category == "natural_language_presets":
            return (tags_text or "").strip(), None
        return self._split_tags_preserving_parens(tags_text or ""), None

    def save_managed_preset(
        self,
        category: str,
        name: str,
        tags_text: str,
        operation: str = "create",
        original_name: str = "",
        target_state: str = "active",
    ) -> dict:
        """프리셋을 충돌 검사 후 생성하거나 활성/숨김 위치에서 명시적으로 수정한다."""
        if category not in PRESET_MGMT_CATEGORIES:
            print(f"[ASSET_MODE] save_managed_preset: 지원하지 않는 카테고리 '{category}'")
            return {"success": False, "error": f"지원하지 않는 카테고리: {category}"}

        operation = (operation or "").strip().lower()
        if operation not in {"create", "update"}:
            print(f"[ASSET_MODE] save_managed_preset: 지원하지 않는 작업 '{operation}'")
            return {"success": False, "error": f"지원하지 않는 작업: {operation}"}

        name = (name or "").strip()
        if not name:
            print("[ASSET_MODE] save_managed_preset: 이름이 비어있음")
            return {"success": False, "error": "이름을 입력해주세요."}

        cat_data = self._tags.setdefault(category, {})
        if not isinstance(cat_data, dict):
            print(f"[ASSET_MODE] save_managed_preset: 카테고리 '{category}'가 dict가 아님")
            return {"success": False, "error": f"카테고리 '{category}' 구조 오류"}

        hidden = self.load_hidden_tags()
        hidden_cat = hidden.get(category, {})
        if not isinstance(hidden_cat, dict):
            print(f"[ASSET_MODE] save_managed_preset: 숨김 카테고리 '{category}'가 dict가 아님")
            return {"success": False, "error": f"숨김 카테고리 '{category}' 구조 오류"}

        value, value_error = self._parse_managed_preset_value(category, tags_text)
        if value_error:
            return {"success": False, "error": value_error}

        active_exists = name in cat_data
        hidden_exists = name in hidden_cat

        if operation == "create":
            if active_exists or hidden_exists:
                conflict_state = "hidden" if hidden_exists and not active_exists else "active"
                state_label = "숨김" if conflict_state == "hidden" else "활성"
                print(
                    f"[ASSET_MODE] save_managed_preset: 신규 이름 충돌 "
                    f"category={category}, name={name!r}, state={conflict_state}"
                )
                return {
                    "success": False,
                    "error": f"'{name}' 이름의 {state_label} 프리셋이 이미 존재합니다.",
                    "conflict": True,
                    "conflict_state": conflict_state,
                }

            cat_data[name] = value
            self.save_tags()
            count = len(value)
            self._log("preset_created", {"category": category, "name": name, "count": count})
            print(f"[ASSET_MODE] save_managed_preset: 신규 저장 완료 ({category}/{name}, count={count})")
            return {
                "success": True,
                "operation": "create",
                "state": "active",
                "name": name,
                "count": count,
            }

        original_name = (original_name or "").strip()
        if not original_name:
            print("[ASSET_MODE] save_managed_preset: 수정할 기존 이름이 비어있음")
            return {"success": False, "error": "수정할 프리셋 이름이 비어있습니다."}
        if target_state not in {"active", "hidden"}:
            print(f"[ASSET_MODE] save_managed_preset: 잘못된 대상 상태 '{target_state}'")
            return {"success": False, "error": f"잘못된 프리셋 상태: {target_state}"}

        source = cat_data if target_state == "active" else hidden_cat
        if original_name not in source:
            print(
                f"[ASSET_MODE] save_managed_preset: 수정 대상 없음 "
                f"category={category}, name={original_name!r}, state={target_state}"
            )
            return {"success": False, "error": f"수정할 프리셋 '{original_name}'을(를) 찾을 수 없습니다."}

        if name != original_name and (name in cat_data or name in hidden_cat):
            conflict_state = "active" if name in cat_data else "hidden"
            state_label = "활성" if conflict_state == "active" else "숨김"
            print(
                f"[ASSET_MODE] save_managed_preset: 수정 이름 충돌 "
                f"category={category}, old={original_name!r}, new={name!r}, state={conflict_state}"
            )
            return {
                "success": False,
                "error": f"'{name}' 이름의 {state_label} 프리셋이 이미 존재합니다.",
                "conflict": True,
                "conflict_state": conflict_state,
            }

        # dict 순서를 유지하면서 이름과 값을 한 번에 교체한다.
        updated_source = {}
        for key, old_value in source.items():
            if key == original_name:
                updated_source[name] = value
            else:
                updated_source[key] = old_value

        if target_state == "active":
            self._tags[category] = updated_source
        else:
            hidden[category] = updated_source

        ref_count = 0
        if name != original_name:
            ref_field = self._PRESET_REF_FIELD.get(category)
            if ref_field:
                characters = self._tags.get("characters", {})
                for character in characters.values():
                    if isinstance(character, dict) and character.get(ref_field) == original_name:
                        character[ref_field] = name
                        ref_count += 1

        # 숨김 값 수정은 hidden_tags만, 활성 값 또는 참조 이름 수정은 tags를 저장한다.
        if target_state == "active" or ref_count > 0:
            self.save_tags()
        if target_state == "hidden":
            self.save_hidden_tags(hidden)

        count = len(value)
        self._log("preset_updated", {
            "category": category,
            "old": original_name,
            "name": name,
            "state": target_state,
            "count": count,
            "ref_updated": ref_count,
        })
        print(
            f"[ASSET_MODE] save_managed_preset: 수정 완료 "
            f"({category}/{original_name} -> {name}, state={target_state}, count={count}, refs={ref_count})"
        )
        return {
            "success": True,
            "operation": "update",
            "state": target_state,
            "name": name,
            "count": count,
            "ref_updated": ref_count,
        }

    def batch_insert_preset(self, category: str, name: str, tags_text: str) -> dict:
        """이전 호출 호환용 신규 추가. 같은 이름은 덮어쓰지 않는다."""
        return self.save_managed_preset(
            category=category,
            name=name,
            tags_text=tags_text,
            operation="create",
        )

    # ─── 프리셋매니징: 에셋 추적 ────────────────────────────
    def _get_preset_tags_raw(self, category: str, name: str) -> Optional[list]:
        """활성/숨김에서 프리셋 태그 원본 리스트를 가져온다. 못 찾으면 None."""
        active_cat = self._tags.get(category, {})
        hidden = self.load_hidden_tags()
        hidden_cat = hidden.get(category, {})
        if isinstance(active_cat, dict) and name in active_cat:
            v = active_cat[name]
            return v if isinstance(v, list) else [v]
        if isinstance(hidden_cat, dict) and name in hidden_cat:
            v = hidden_cat[name]
            return v if isinstance(v, list) else [v]
        return None

    def trace_preset_assets(self, category: str, name: str, *, asset_dir: str = ASSET_DIR) -> dict:
        """프리셋이 사용된 에셋 이미지를 추적 (스레드풀 병렬 스캔)."""
        if category not in PRESET_MGMT_CATEGORIES:
            print(f"[ASSET_MODE] trace_preset_assets: 지원하지 않는 카테고리 '{category}'")
            return {"success": False, "error": f"지원하지 않는 카테고리: {category}"}

        preset_tags = self._get_preset_tags_raw(category, name)
        if preset_tags is None:
            print(f"[ASSET_MODE] trace_preset_assets: '{name}'을(를) 찾을 수 없음")
            return {"success": False, "error": f"'{name}'을(를) 찾을 수 없습니다."}

        # 파일 목록 1회 수집
        files = _collect_prompt_files(asset_dir)
        if not files:
            print(f"[ASSET_MODE] trace_preset_assets: asset/ 디렉토리 없음 또는 프롬프트 파일 없음")
            return {"success": True, "results": [], "preset_tags": preset_tags}

        # 스레드풀 병렬 매칭 (청크 단위, I/O 바운드)
        executor = _get_trace_executor()
        args_list = [
            (path, category, name, preset_tags, char, outfit, expr, expr_dir, fname)
            for (char, outfit, expr, expr_dir, fname, path) in files
        ]
        chunks = _split_chunks(args_list, executor._max_workers)
        results = []
        for chunk_matches in executor.map(_match_chunk, chunks):
            for m in chunk_matches:
                results.append({
                    "character": m["character"],
                    "outfit": m["outfit"],
                    "expression": m["expression"],
                    "image_file": m["image_file"],
                    "prompt_data": m["_prompt_data"],
                    "match_count": m["match_count"],
                })

        # 일치순 정렬 (매칭 태그 수 많은 순)
        results.sort(key=lambda r: r.get("match_count", 0), reverse=True)
        self._log("preset_traced", {"category": category, "name": name, "matches": len(results)})
        return {"success": True, "results": results, "preset_tags": preset_tags}

    def trace_preset_assets_stream(self, category: str, name: str):
        """프리셋 추적 제너레이터 - 스레드풀 병렬 스캔, 매치 결과를 개별 이벤트로 yield.

        SSE 이벤트 계약 유지: start / progress / match / done / error (프론트엔드 변경 없음).
        매치는 완료 순서로 도착한다(디렉토리 순서 아님). UI는 도착 순 렌더라 무관."""
        if category not in PRESET_MGMT_CATEGORIES:
            yield ("error", {"error": f"지원하지 않는 카테고리: {category}"})
            return

        preset_tags_raw = self._get_preset_tags_raw(category, name)
        if preset_tags_raw is None:
            yield ("error", {"error": f"'{name}'을(를) 찾을 수 없습니다."})
            return

        # 중복 태그 제거 (순서 유지, 대소문자 무시, 빈 문자열 제거)
        seen = set()
        preset_tags = []
        for t in preset_tags_raw:
            if not isinstance(t, str) or not t.strip():
                continue
            t_lower = t.lower()
            if t_lower not in seen:
                seen.add(t_lower)
                preset_tags.append(t)

        # 파일 목록 1회 수집 (기존 2회 순회 → 1회)
        files = _collect_prompt_files()
        total = len(files)

        yield ("start", {"total": total, "preset_tags": preset_tags})

        scanned = 0
        found = 0
        if total == 0:
            yield ("done", {"total_found": 0})
            self._log("preset_traced", {"category": category, "name": name, "matches": 0})
            return

        # 스레드풀 병렬 매칭(청크 단위), 완료 순서대로 스트리밍
        executor = _get_trace_executor()
        args_list = [
            (path, category, name, preset_tags, char, outfit, expr, expr_dir, fname)
            for (char, outfit, expr, expr_dir, fname, path) in files
        ]
        chunks = _split_chunks(args_list, executor._max_workers)
        fut_to_len = {executor.submit(_match_chunk, ch): len(ch) for ch in chunks}

        for fut in as_completed(fut_to_len):
            ch_len = fut_to_len[fut]
            try:
                chunk_matches = fut.result()
            except Exception as e:
                print(f"[ASSET_MODE] trace: 청크 작업 예외 {type(e).__name__}: {e}")
                traceback.print_exc()
                chunk_matches = []
            for m in chunk_matches:
                found += 1
                yield ("match", {
                    "character": m["character"],
                    "outfit": m["outfit"],
                    "expression": m["expression"],
                    "image_file": m["image_file"],
                    "match_count": m["match_count"],
                    "positive": m["positive"],
                    "negative": m["negative"],
                })
            scanned += ch_len
            yield ("progress", {"scanned": scanned, "total": total, "found": found})

        yield ("done", {"total_found": found})
        self._log("preset_traced", {"category": category, "name": name, "matches": found})
    def get_status(self) -> dict:
        return {
            "workflow_source_path": self.workflow_source_path,
            "workflow_loaded": self._asset_api_workflow is not None,
            "is_generating": self._is_generating,
            "character_count": len(self._tags.get("characters", {})),
            "quality_presets": self._tags.get("quality_presets", {}),
            "composition_presets": self._tags.get("composition_presets", {}),
        }


asset_mode = AssetMode()
