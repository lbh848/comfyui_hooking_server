"""NovelAI-compatible image generation gateway for MOSS and ANIMA workflows.

Accepts standard NovelAI ``/ai/generate-image`` requests (RisuAI, Asset Maid,
IdleFarm, etc.), strips artist/quality/negative boilerplate via the routed LLM,
converts NovelAI center coordinates into MOSS or ANIMA bounding boxes, binds
NovelAI character/style/vibe references and img2img inputs onto the existing
ComfyUI V2 JSON document contract, executes on the shared GPU queue, and
returns a standard NovelAI PNG-in-ZIP response.
"""
from __future__ import annotations

import asyncio
import base64
import copy
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import threading
import time
import traceback
import uuid
import zipfile
from typing import Any

from aiohttp import web
from PIL import Image, ImageOps

from app_paths import config_root, data_root
from asset_json import join_moss_caption_parts
from asset_preset_scope import AssetPresetLock, write_scope_documents
from configuration import settings_lock
from illustration_json import (
    COMMON_ARTIST_KEY,
    DEFAULT_CLIP_DEVICE,
    MOSS_SNAPREF_ADAPTER,
    MOSS_SNAPREF_DEFAULT_MEGAPIXELS,
    MOSS_SNAPREF_MAX_MEGAPIXELS,
    MOSS_SNAPREF_MAX_PICTURES_PER_CHAR,
    MOSS_SNAPREF_MIN_MEGAPIXELS,
    REFERENCE_PREPROCESS_LABELS,
    SCHEMA as ILLUSTRATION_V2_SCHEMA,
    common_artist_tags_for_bases,
    enabled_lora_list,
    illustration_edit_prompts,
    workflow_json_defaults,
)
from illustration_model_presets import IllustrationModelPresets, read_workflow
from json_store import write_json_atomic
from manga_page_vocabulary import (
    balloon_caption,
    describe_actor_visual,
    describe_distinct_actors,
)
from modes import asset_mode, llm_service, multi_char_mask
from modes.moss_prompt_builder import (
    MANGA_META,
    MOSS_BBOX_COORD_SPACE,
    MOSS_BBOX_FORMAT,
    MossPromptBuilder,
    _absolute_moss_layout,
    build_controller,
    build_moss_hiresfix,
    clamp_centered_bbox,
    extract_dialogue_meta,
    merge_lora_lists,
    preview_layout as moss_preview_layout,
)
from modes.nai_prompt_parser import (
    ANIMA_WEIGHT_QUANTUM,
    DEFAULT_MAX_ABS_WEIGHT,
    _ARTIST_TAG_RE,
    _RELATION_RE,
    _TEXT_DIRECTIVE_RE,
    _clamp_weight,
    _escape_literal_parentheses,
    _render_weighted,
    _split_plain_fragments,
    _split_plain_fragments_preserving_boundaries,
    parse_nai_prompt,
)
from preset_catalog import resolve_preset_tags
from preset_locations import PRESET_LOCATIONS
from style_ref_storage import STYLE_REF_KEY, default_style_ref
import workflow_profiles

NAI_COMPAT_TASK_KEY = "nai_compat_convert"
NAI_COMPAT_GEN_METHOD = "NAI → Comfy"
NAI_COMPAT_HISTORY_LIMIT = 50
NAI_COMPAT_SETTINGS_FILENAME = "nai_compat_settings.json"
NAI_CONVERT_MODES = ("llm", "mechanical", "direct")
DEFAULT_NAI_CONVERT_MODE = "llm"
_PROMPT_DIR = Path(__file__).resolve().parent / "prompts" / "nai_compat"
_DATA_URI_RE = re.compile(r"^data:[^;]+;base64,", re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_LB_XNAI_RE = re.compile(r"<lb-xnai>\s*(.*?)\s*</lb-xnai>", re.DOTALL | re.IGNORECASE)
_YEAR_TAG_RE = re.compile(r"^year\s+\d{4}$", re.IGNORECASE)
_RATING_TAG_RE = re.compile(r"^rating\s*:\s*\S+$", re.IGNORECASE)
_SCORE_TAG_RE = re.compile(r"^score\s+\d+(?:\s+up)?$", re.IGNORECASE)
_BY_ARTIST_RE = re.compile(r"^by\s+([a-z0-9_.\-@()\[\]'\s]{2,48})$", re.IGNORECASE)
_BY_NON_ARTIST_FIRST_WORDS = frozenset({
    "the", "a", "an", "his", "her", "their", "my", "our", "your", "its",
    "this", "that", "these", "those", "each", "both", "one", "two",
    "side", "hand", "hands", "night", "day", "dawn", "dusk", "chance",
    "force", "accident", "oneself", "himself", "herself", "themselves",
    "candlelight", "firelight", "lamplight", "moonlight", "sunlight",
    "starlight", "torchlight", "lantern", "window", "door", "river",
    "sea", "lake", "water", "tree", "trees", "wall", "bed", "table",
    "chair", "fire", "hearth", "road", "path", "way", "default",
    "mistake", "surprise",
})
_SPEECH_BUBBLE_TAG_RE = re.compile(r"^(?:speech|dialogue|text)\s+(?:bubble|balloon)$", re.IGNORECASE)
_THOUGHT_BUBBLE_TAG_RE = re.compile(r"^thought\s+(?:bubble|balloon)$", re.IGNORECASE)
_NARRATION_BOX_TAG_RE = re.compile(r"^narration(?:\s+box)?$", re.IGNORECASE)
_TRAILING_BUBBLE_TAG_RE = re.compile(
    r"(?:[\s,;.]|^)(?:(?:speech|dialogue|text|thought|shout(?:ing)?|whisper(?:ing)?)\s+(?:bubble|balloon)|narration\s+box)\s*[,;.]?\s*$",
    re.IGNORECASE,
)
_INLINE_TEXT_DIRECTIVE_RE = re.compile(
    r"(?P<sep>(?:^|(?<=[\s,.!?;:{|])))\s*"
    r"(?:(?P<bubble>(?:speech|dialogue|text|thought|shout(?:ing)?|whisper(?:ing)?)\s+(?:bubble|balloon)|narration(?:\s+box)?)\s*,?\s*)?"
    r"text\s*:(?!:)\s*",
    re.IGNORECASE,
)
_NEG_WEIGHT_OPEN_RE = re.compile(r"(?:^|[\s,;(\[{|])-(?:\d+(?:\.\d*)?|\.\d+)::$")
_PERSON_COUNT_TAG_RE = re.compile(
    r"^(?:(?:[1-6]\+?)\s*(?:girl|girls|boy|boys|other|others|female|male|person|people)"
    r"|multiple\s+(?:girls|boys|others|people)"
    r"|solo(?:\s+focus)?)$",
    re.IGNORECASE,
)
_DETACHED_FOCUS_TAG_RE = re.compile(
    r"\b(?:hands?\s+focus|feet\s+focus|foot\s+focus|eyes?\s+focus|weapon\s+focus|object\s+focus|prop\s+focus|headless|no\s+face)\b",
    re.IGNORECASE,
)
_IDENTITY_HAIR_COLOR_RE = re.compile(
    r"\b(blonde|blond|black|brown|white|gray|grey|silver|red|blue|green|pink|purple|violet|orange|yellow|aqua|teal)\s+hair\b",
    re.IGNORECASE,
)
_IDENTITY_SPLIT_HAIR_COLOR_RE = re.compile(
    r"\b(blonde|blond|black|brown|white|gray|grey|silver|red|blue|green|pink|purple|violet|orange|yellow|aqua|teal)\s*,\s*(?:short|long|medium|very\s+long|straight|wavy|curly)\s+hair\b",
    re.IGNORECASE,
)
_IDENTITY_EYE_COLOR_RE = re.compile(
    r"\b(black|brown|white|gray|grey|silver|red|blue|green|pink|purple|violet|orange|yellow|gold|golden|amber|hazel|aqua|teal|crimson)\s+eyes\b",
    re.IGNORECASE,
)
_IDENTITY_GARMENT_RE = re.compile(
    r"\b(robe|qipao|uniform|coat|dress|shirt|blouse|jacket|cloak|cape|kimono|sweater|suit|armor|hoodie|tunic|cardigan|vest|hanfu|skirt|pants|trousers)\b",
    re.IGNORECASE,
)
_IDENTITY_TRANSIENT_TAGS = frozenset({
    "male", "female", "1boy", "1girl", "boy", "girl", "man", "woman",
    "portrait", "upper body", "cowboy shot", "full body", "close-up", "close up",
    "face", "profile", "bust", "headshot", "from side", "from behind", "from above",
    "from below", "dutch angle", "hand focus", "hands focus", "foot focus", "feet focus",
    "standing", "sitting", "squatting", "kneeling", "lying", "walking", "running", "leaning",
    "looking ahead", "looking down", "looking up", "looking back", "looking at another",
    "looking at viewer", "looking to the side", "looking away", "looking back at viewer",
    "serious", "angry", "smiling", "smile", "light smile", "gentle smile", "nervous smile",
    "grin", "smirk", "expressionless", "stoic", "surprised", "shocked", "embarrassed",
    "blush", "light blush", "frown", "pout", "tears", "crying", "scowl", "calm",
    "closed mouth", "open mouth", "parted lips", "clenched teeth", "speaking", "talking",
    "shouting", "whispering", "speech bubble", "thought bubble", "dialogue bubble",
    "arms crossed", "hands on hips", "holding",
    "reins", "saddle", "stirrup", "horse", "teacup", "ceramic teacup", "cup",
    "plate", "wooden plate", "pancake", "bamboo scroll", "cloth bundle",
})
_PANEL_CLAUSE_HEADER_RE = re.compile(
    r"(?:^|(?<=[\n.!?]))\s*"
    r"(?P<header>"
    r"(?:(?:dominant|large|huge|wide|broad|tall|narrow|small|compact|tight|thin|low|lower|upper|top|bottom|middle|central|center|left|right|foreground|background|deep|main|opening|closing|final|first|second|third|fourth|fifth|upper-left|upper-right|lower-left|lower-right|middle-left|middle-right|top-left|top-right|bottom-left|bottom-right|horizontal|vertical|diagonal|slanted|angled|alley|window|corner|side|reaction|action)\s+){0,4}"
    r"(?:panel|inset|close-up|closeup|cut-in|cut|band|frame|strip|banner|shot|beat)"
    r"(?:\s+(?:close-up|closeup|panel|inset|frame|shot|\d+))?"
    r")\s*:\s*",
    re.IGNORECASE,
)
_MULTI_PANEL_CUE_RE = re.compile(
    r"\b(?:manga\s+page|portrait\s+page|split\s+page|two-tier|two-panel|three-panel|four-panel|five-panel|"
    r"multi-panel|upper\s+wide\s+panel|lower\s+left\s+panel|lower\s+right\s+panel|top\s+panel|bottom\s+panel|"
    r"upper\s+inset|lower(?:-left|-right)?\s+inset|inset\s+close-up|narrow\s+inset|small\s+inset|"
    r"foreground\s+panel|middle\s+wide\s+band|cut-in)\b",
    re.IGNORECASE,
)
_LOWER_SPLIT_CUE_RE = re.compile(
    r"\b(?:lower[- ]left\s+panel|lower[- ]right\s+panel|tall\s+left\s+panel|adjacent\s+right\s+panel|"
    r"below,\s+a\s+diagonal\s+pair|left\s+panel.*right\s+panel|whispers\s+at\s+left.*at\s+right)\b",
    re.IGNORECASE,
)
_SPEAKING_PANEL_CUE_RE = re.compile(
    r"\b(?:speak(?:s|ing)?|whisper(?:s|ing)?|ask(?:s|ing)?|question|answer(?:s|ing)?|"
    r"protest|retort|warning|murmur(?:s|ing)?|exchange|call(?:s|ing)?|shout(?:s|ing)?|"
    r"reply|repli(?:es|ed)|say(?:s|ing)?|tell(?:s|ing)?|dialogue|speech)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset({
    "the", "and", "with", "from", "into", "onto", "that", "this", "their", "they",
    "them", "have", "been", "were", "while", "over", "under", "near", "beside",
    "across", "toward", "towards", "through", "between", "against", "along",
    "both", "each", "some", "very", "just", "only", "still", "slightly", "gently",
    "firmly", "calmly", "quietly", "panel", "inset", "close", "wide", "shot",
    "upper", "lower", "middle", "left", "right", "portrait", "standing", "sitting",
    "looking", "ahead", "down", "side", "another", "serious", "expressionless",
    "male", "female", "hair", "eyes", "long", "short", "straight", "skin",
})
_COMFY_WEIGHT_WRAP_RE = re.compile(r"^\((.+):[+-]?(?:\d+(?:\.\d*)?|\.\d+)\)$")
_MIN_MECHANICAL_WEIGHT = Decimal("0.05")
_NAI_BOILERPLATE_TAGS = frozenset({
    "masterpiece",
    "best quality",
    "great quality",
    "amazing quality",
    "good quality",
    "high quality",
    "very aesthetic",
    "aesthetic",
    "absurdres",
    "highres",
    "incredibly absurdres",
    "ultra-detailed",
    "ultra detailed",
    "extremely detailed",
    "newest",
    "recent",
    "latest",
    "old",
    "early",
    "mid",
    "late",
    "source anime",
    "no text",
    "no watermark",
    "safe",
    "sfw",
    "general",
    "sensitive",
    "questionable",
    "explicit",
    "anime style",
    "manga style",
    "official art",
    "official style",
    "novel illustration",
    "retro artstyle",
    "digital illustration",
    "digital art",
    "painting",
    "painterly",
    "watercolor",
    "watercolor (medium)",
    "oil painting",
    "oil painting (medium)",
    "sketch",
    "lineart",
    "thick lineart",
    "cel shading",
    "soft shading",
    "flat color",
    "chromatic aberration",
    "film grain",
    "bloom",
    "depth of field",
})
_HISTORY_LOCK = threading.Lock()


def normalize_convert_mode(raw_mode: Any, *, legacy_llm_enabled: Any = None) -> str:
    cleaned = str(raw_mode or "").strip().lower()
    if cleaned in NAI_CONVERT_MODES:
        return cleaned
    if legacy_llm_enabled is False:
        return "direct"
    return DEFAULT_NAI_CONVERT_MODE


def default_nai_compat_settings() -> dict[str, Any]:
    return {
        "enabled": True,
        "model_preset_id": "",
        "output_mode": "general",
        "convert_mode": DEFAULT_NAI_CONVERT_MODE,
        "llm_convert_enabled": True,
        "artist_preset": "",
        "artist_extra": "",
        "quality_preset": "",
        "quality_extra": "",
        "background_preset": "",
        "background_extra": "",
        "negative_preset": "",
        "negative_extra": "",
        "sdxl_artist_preset": "",
        "sdxl_quality_preset": "",
        "sdxl_background_preset": "",
        "sdxl_negative_preset": "",
        "resolution_mode": "request",
        "internal_resolution_scale": 1.0,
        "match_exact_request_size": True,
        "fixed_width": 832,
        "fixed_height": 1216,
        "seed_mode": "request",
        "fixed_seed": -1,
        "moss_ref_strength": 1.0,
        "moss_ref_fidelity": 1.0,
        "moss_ref_megapixels": MOSS_SNAPREF_DEFAULT_MEGAPIXELS,
        "moss_ref_cache_max": 40,
        "anima_ref_preprocess": "none",
        "anima_ref_bbox_enabled": True,
        "anima_ref_mode": "auto",
        "anima_ref_strength": 1.0,
        "anima_ref_fidelity": 1.0,
        "anima_ref_megapixels": 1.0,
        "anima_ref_cache_max": 40,
        "anima_style_ref_strength": 1.0,
        "anima_style_ref_fidelity": 1.0,
        "anima_style_ref_megapixels": 1.0,
        "moss_hrf_activate": False,
        "anima_hrf_activate": False,
        "hrf_activate": False,
        "hrf_size": 1.5,
        "hrf_restore_size": False,
        "anima_fd_activate": False,
        "anima_hd_activate": False,
        "anima_ed_activate": False,
        "fd_activate": False,
        "hd_activate": False,
        "ed_activate": False,
        "single_char_mask_enabled": True,
        "save_to_backup": True,
    }


def nai_compat_settings_path(project_root: str | Path) -> Path:
    return config_root(project_root) / NAI_COMPAT_SETTINGS_FILENAME


def nai_compat_history_dir(project_root: str | Path) -> Path:
    return data_root(project_root) / "nai_compat_history"


def _snap_16(value: int, *, minimum: int = 256, maximum: int = 4096) -> int:
    clamped = max(minimum, min(maximum, int(round(value))))
    return max(minimum, min(maximum, int(round(clamped / 16.0)) * 16))


def _clamp_float(value: Any, default: float, low: float, high: float, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} 값은 숫자여야 합니다.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} 값은 숫자여야 합니다.") from exc
    if not math.isfinite(number) or not (low <= number <= high):
        raise ValueError(f"{label} 값은 {low:g}~{high:g} 사이여야 합니다.")
    return round(number, 4)


def _clean_int(value: Any, low: int, high: int, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} 값은 정수여야 합니다.")
    try:
        number = int(value)
        if float(value) != number:
            raise ValueError()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} 값은 정수여야 합니다.") from exc
    if not (low <= number <= high):
        raise ValueError(f"{label} 값은 {low}~{high} 사이여야 합니다.")
    return number


def normalize_nai_compat_settings(raw: dict[str, Any] | None) -> dict[str, Any]:
    merged = default_nai_compat_settings()
    if not isinstance(raw, dict):
        return merged
    for key in merged:
        if key in raw:
            merged[key] = raw[key]
    merged["enabled"] = bool(merged["enabled"])
    merged["convert_mode"] = normalize_convert_mode(
        raw.get("convert_mode") if isinstance(raw, dict) else None,
        legacy_llm_enabled=raw.get("llm_convert_enabled") if isinstance(raw, dict) else None,
    )
    merged["llm_convert_enabled"] = merged["convert_mode"] == "llm"
    merged["model_preset_id"] = str(merged.get("model_preset_id") or "").strip()
    if "output_mode" not in raw:
        legacy_mode = str(raw.get("prompt_mode") or "").strip().lower()
        if legacy_mode == "moss_manga":
            merged["output_mode"] = "manga"
    raw_output_mode = str(merged.get("output_mode") or "").strip().lower()
    if raw_output_mode == "illustration":
        raw_output_mode = "general"
    merged["output_mode"] = raw_output_mode if raw_output_mode in {"general", "manga"} else "general"
    for key in (
        "artist_preset", "artist_extra", "quality_preset", "quality_extra",
        "background_preset", "background_extra",
        "negative_preset", "negative_extra", "sdxl_artist_preset",
        "sdxl_quality_preset", "sdxl_background_preset", "sdxl_negative_preset",
    ):
        merged[key] = str(merged.get(key) or "").strip()
    if merged["resolution_mode"] not in {"request", "fixed"}:
        merged["resolution_mode"] = "request"
    merged["match_exact_request_size"] = bool(merged["match_exact_request_size"])
    try:
        merged["fixed_width"] = _snap_16(int(merged["fixed_width"]))
    except (TypeError, ValueError):
        merged["fixed_width"] = 832
    try:
        merged["fixed_height"] = _snap_16(int(merged["fixed_height"]))
    except (TypeError, ValueError):
        merged["fixed_height"] = 1216
    if merged["seed_mode"] not in {"request", "random", "fixed"}:
        merged["seed_mode"] = "request"
    try:
        merged["fixed_seed"] = max(-1, min(4294967295, int(merged["fixed_seed"])))
    except (TypeError, ValueError):
        merged["fixed_seed"] = -1
    for key, low, high, default in (
        ("moss_ref_strength", 0.0, 2.0, 1.0),
        ("moss_ref_fidelity", 0.0, 1.0, 1.0),
        ("moss_ref_megapixels", MOSS_SNAPREF_MIN_MEGAPIXELS, MOSS_SNAPREF_MAX_MEGAPIXELS, MOSS_SNAPREF_DEFAULT_MEGAPIXELS),
        ("anima_ref_strength", 0.0, 2.0, 1.0),
        ("anima_ref_fidelity", 0.0, 1.0, 1.0),
        ("anima_ref_megapixels", 0.25, 2.0, 1.0),
        ("anima_style_ref_strength", 0.0, 2.0, 1.0),
        ("anima_style_ref_fidelity", 0.0, 1.0, 1.0),
        ("anima_style_ref_megapixels", 0.25, 2.0, 1.0),
        ("hrf_size", 1.0, 3.0, 1.5),
        ("internal_resolution_scale", 1.0, 3.0, 1.0),
    ):
        try:
            merged[key] = _clamp_float(merged.get(key, default), default, low, high, key)
        except ValueError:
            merged[key] = default
    for key, default in (("moss_ref_cache_max", 40), ("anima_ref_cache_max", 40)):
        try:
            merged[key] = _clean_int(merged.get(key, default), 0, 128, key)
        except ValueError:
            merged[key] = default
    if merged["anima_ref_preprocess"] not in REFERENCE_PREPROCESS_LABELS:
        merged["anima_ref_preprocess"] = "none"
    if merged["anima_ref_mode"] not in {"auto", "char", "cs"}:
        merged["anima_ref_mode"] = "auto"
    for key in (
        "anima_ref_bbox_enabled",
        "moss_hrf_activate", "anima_hrf_activate", "hrf_activate",
        "hrf_restore_size", "anima_fd_activate", "anima_hd_activate", "anima_ed_activate",
        "fd_activate", "hd_activate", "ed_activate", "single_char_mask_enabled",
        "save_to_backup",
    ):
        merged[key] = bool(merged[key])
    return merged


def load_nai_compat_settings(project_root: str | Path) -> dict[str, Any]:
    path = nai_compat_settings_path(project_root)
    if not path.is_file():
        return default_nai_compat_settings()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[NAI_COMPAT] 설정 파일 읽기 실패, 기본값 사용: {exc}")
        return default_nai_compat_settings()
    return normalize_nai_compat_settings(data)


def validate_nai_compat_patch(body: Any, current: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ValueError("NAI → Comfy 설정 요청은 JSON 객체여야 합니다.")
    allowed = set(default_nai_compat_settings())
    unknown = set(body) - allowed
    if unknown:
        raise ValueError(f"지원하지 않는 설정 항목입니다: {', '.join(sorted(unknown))}")
    next_settings = copy.deepcopy(current)
    bool_keys = {
        "enabled", "llm_convert_enabled", "match_exact_request_size",
        "anima_ref_bbox_enabled",
        "moss_hrf_activate", "anima_hrf_activate",
        "hrf_activate", "hrf_restore_size", "anima_fd_activate", "anima_hd_activate",
        "anima_ed_activate", "fd_activate", "hd_activate", "ed_activate",
        "single_char_mask_enabled", "save_to_backup",
    }
    str_keys = {
        "model_preset_id", "artist_preset", "artist_extra",
        "quality_preset", "quality_extra", "background_preset", "background_extra",
        "negative_preset", "negative_extra", "sdxl_artist_preset",
        "sdxl_quality_preset", "sdxl_background_preset", "sdxl_negative_preset",
    }
    float_specs = {
        "moss_ref_strength": (0.0, 2.0, "MOSS 레퍼런스 강도"),
        "moss_ref_fidelity": (0.0, 1.0, "MOSS 디테일 유지"),
        "moss_ref_megapixels": (MOSS_SNAPREF_MIN_MEGAPIXELS, MOSS_SNAPREF_MAX_MEGAPIXELS, "MOSS 레퍼런스 해상도"),
        "anima_ref_strength": (0.0, 2.0, "ANIMA 레퍼런스 강도"),
        "anima_ref_fidelity": (0.0, 1.0, "ANIMA 디테일 유지"),
        "anima_ref_megapixels": (0.25, 2.0, "ANIMA 레퍼런스 해상도"),
        "anima_style_ref_strength": (0.0, 2.0, "ANIMA 스타일 레퍼런스 강도"),
        "anima_style_ref_fidelity": (0.0, 1.0, "ANIMA 스타일 디테일 유지"),
        "anima_style_ref_megapixels": (0.25, 2.0, "ANIMA 스타일 레퍼런스 해상도"),
        "hrf_size": (1.0, 3.0, "HIRESFIX 확대 배율"),
        "internal_resolution_scale": (1.0, 3.0, "내부 생성 해상도 배율"),
    }
    enum_specs = {
        "output_mode": ({"general", "manga"}, "출력 모드"),
        "convert_mode": (set(NAI_CONVERT_MODES), "프롬프트 변환 방식"),
        "resolution_mode": ({"request", "fixed"}, "해상도 방식"),
        "seed_mode": ({"request", "random", "fixed"}, "시드 방식"),
        "anima_ref_preprocess": (set(REFERENCE_PREPROCESS_LABELS), "ANIMA 레퍼런스 전처리"),
        "anima_ref_mode": ({"auto", "char", "cs"}, "ANIMA 참조 방식"),
    }
    for key, value in body.items():
        if key in bool_keys:
            if type(value) is not bool:
                raise ValueError(f"{key}: 켜기 또는 끄기 값이어야 합니다.")
            next_settings[key] = value
            if key == "llm_convert_enabled" and "convert_mode" not in body:
                next_settings["convert_mode"] = "llm" if value else "direct"
        elif key in str_keys:
            if not isinstance(value, str):
                raise ValueError(f"{key}: 문자열이어야 합니다.")
            next_settings[key] = value.strip()
        elif key in float_specs:
            low, high, label = float_specs[key]
            next_settings[key] = _clamp_float(value, next_settings[key], low, high, label)
        elif key in enum_specs:
            choices, label = enum_specs[key]
            if not isinstance(value, str) or value not in choices:
                raise ValueError(f"{label} 값이 올바르지 않습니다.")
            next_settings[key] = value
            if key == "convert_mode":
                next_settings["llm_convert_enabled"] = value == "llm"
        elif key == "fixed_width":
            next_settings[key] = _snap_16(_clean_int(value, 256, 4096, "고정 너비"))
        elif key == "fixed_height":
            next_settings[key] = _snap_16(_clean_int(value, 256, 4096, "고정 높이"))
        elif key == "fixed_seed":
            next_settings[key] = _clean_int(value, -1, 4294967295, "고정 시드")
        elif key == "moss_ref_cache_max":
            next_settings[key] = _clean_int(value, 0, 128, "MOSS 레퍼런스 최대 캐시 개수")
        elif key == "anima_ref_cache_max":
            next_settings[key] = _clean_int(value, 0, 128, "ANIMA 레퍼런스 최대 캐시 개수")
    return normalize_nai_compat_settings(next_settings)


NAI_COMPAT_GENERATION_PRESET_KEYS: tuple[str, ...] = (
    "artist_preset",
    "artist_extra",
    "quality_preset",
    "quality_extra",
    "background_preset",
    "background_extra",
    "negative_preset",
    "negative_extra",
    "sdxl_artist_preset",
    "sdxl_quality_preset",
    "sdxl_background_preset",
    "sdxl_negative_preset",
    "resolution_mode",
    "internal_resolution_scale",
    "match_exact_request_size",
    "fixed_width",
    "fixed_height",
    "seed_mode",
    "fixed_seed",
    "moss_ref_strength",
    "moss_ref_fidelity",
    "moss_ref_megapixels",
    "moss_ref_cache_max",
    "anima_ref_preprocess",
    "anima_ref_bbox_enabled",
    "anima_ref_mode",
    "anima_ref_strength",
    "anima_ref_fidelity",
    "anima_ref_megapixels",
    "anima_ref_cache_max",
    "anima_style_ref_strength",
    "anima_style_ref_fidelity",
    "anima_style_ref_megapixels",
    "moss_hrf_activate",
    "anima_hrf_activate",
    "hrf_activate",
    "hrf_size",
    "hrf_restore_size",
    "anima_fd_activate",
    "anima_hd_activate",
    "anima_ed_activate",
    "fd_activate",
    "hd_activate",
    "ed_activate",
    "single_char_mask_enabled",
)
_PRESET_SCOPES = ("builtin", "local")


class NaiCompatPresetConflict(ValueError):
    pass


def normalize_nai_compat_generation_preset_settings(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("그리기 설정 프리셋 형식이 올바르지 않습니다.")
    filtered = {key: value[key] for key in NAI_COMPAT_GENERATION_PRESET_KEYS if key in value}
    validated = validate_nai_compat_patch(filtered, default_nai_compat_settings())
    return {key: validated[key] for key in NAI_COMPAT_GENERATION_PRESET_KEYS}


class NaiCompatGenerationPresets:
    """Reusable NAI → Comfy drawing settings with separate builtin/local channels."""

    def __init__(self, config_file: str | Path, builtin_file: str | Path | None = None):
        location = PRESET_LOCATIONS["nai_compat_generation"]
        self.path = location.local_path(config_file=config_file)
        self.builtin_file = Path(builtin_file) if builtin_file else location.builtin_path()
        self.guard = threading.RLock()
        self.scope_lock = AssetPresetLock()

    @staticmethod
    def _validate_name(value: Any) -> str:
        if not isinstance(value, str) or not value.strip() or len(value.strip()) > 100 or not value.strip().isprintable():
            raise ValueError("프리셋 이름은 1~100자여야 합니다.")
        return value.strip()

    @staticmethod
    def _read_file(path: Path, label: str) -> dict[str, Any]:
        if not path.exists():
            return {"version": 1, "presets": {}}
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        if (
            not isinstance(document, dict)
            or document.get("version") != 1
            or not isinstance(document.get("presets"), dict)
            or any(not isinstance(item, dict) for item in document["presets"].values())
        ):
            raise ValueError(f"{label} 파일 형식이 올바르지 않습니다.")
        return document

    def _read(self) -> dict[str, Any]:
        return self._read_file(self.path, "NAI → Comfy 그리기 설정 프리셋")

    def _builtin(self) -> dict[str, Any]:
        return self._read_file(self.builtin_file, "배포 NAI → Comfy 그리기 설정 프리셋")

    @staticmethod
    def _entries(document: dict[str, Any], scope: str) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "scope": scope,
                "settings": normalize_nai_compat_generation_preset_settings(item),
            }
            for name, item in sorted(document["presets"].items())
        ]

    def _snapshot(self, document: dict[str, Any], builtin: dict[str, Any] | None = None) -> dict[str, Any]:
        builtin = self._builtin() if builtin is None else builtin
        presets = [*self._entries(builtin, "builtin"), *self._entries(document, "local")]
        revision = hashlib.sha256(
            json.dumps(["nai_compat", presets], ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        return {"revision": revision, "presets": presets}

    def snapshot(self) -> dict[str, Any]:
        with self.guard:
            return self._snapshot(self._read())

    def mutate(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("그리기 설정 프리셋 요청 형식이 올바르지 않습니다.")
        action = body.get("action")
        if action in ("unlock", "lock"):
            with self.guard:
                return {**self._snapshot(self._read()), **self.scope_lock.change(body)}
        if action not in ("create", "update", "delete", "scope"):
            raise ValueError("지원하지 않는 프리셋 요청입니다.")
        name = self._validate_name(body.get("name"))
        scope = body.get("scope", "local")
        if scope not in _PRESET_SCOPES:
            raise ValueError("배포 또는 사용자 프리셋을 선택해야 합니다.")
        with self.guard:
            local = self._read()
            builtin = self._builtin()
            if body.get("revision") != self._snapshot(local, builtin)["revision"]:
                raise NaiCompatPresetConflict("다른 창에서 프리셋이 변경되었습니다. 목록을 새로고침한 뒤 다시 시도해야 합니다.")
            documents = {"builtin": builtin, "local": local}
            if action == "create":
                presets = local["presets"]
                if name in presets:
                    raise ValueError("같은 이름의 프리셋이 있습니다. 다른 이름으로 저장하거나 덮어쓰기를 사용해야 합니다.")
                presets[name] = normalize_nai_compat_generation_preset_settings(body.get("settings"))
                changed = {"local"}
            else:
                if scope == "builtin":
                    self.scope_lock.require(body)
                presets = documents[scope]["presets"]
                if name not in presets:
                    raise ValueError("선택한 프리셋을 찾을 수 없습니다. 목록을 새로고침해야 합니다.")
                changed = {scope}
                if action == "update":
                    presets[name] = normalize_nai_compat_generation_preset_settings(body.get("settings"))
                elif action == "delete":
                    del presets[name]
                else:
                    target = body.get("target_scope")
                    if target not in _PRESET_SCOPES:
                        raise ValueError("이동할 배포 또는 사용자 프리셋 그룹을 선택해야 합니다.")
                    if target != scope:
                        if target == "builtin":
                            self.scope_lock.require(body)
                        target_presets = documents[target]["presets"]
                        if name in target_presets:
                            raise ValueError("대상 그룹에 같은 이름의 프리셋이 있습니다.")
                        target_presets[name] = presets.pop(name)
                        changed.add(target)
            if changed == {"local"}:
                write_json_atomic(self.path, local)
            else:
                write_scope_documents({
                    self.builtin_file if item == "builtin" else self.path: documents[item]
                    for item in changed
                })
            return self._snapshot(documents["local"], documents["builtin"])


def save_nai_compat_settings(project_root: str | Path, patch: dict[str, Any]) -> dict[str, Any]:
    path = nai_compat_settings_path(project_root)
    with settings_lock(path):
        current = load_nai_compat_settings(project_root)
        updated = validate_nai_compat_patch(patch, current)
        write_json_atomic(path, updated)
        return updated


def _history_index_path(project_root: str | Path) -> Path:
    return nai_compat_history_dir(project_root) / "history.json"


def _history_images_dir(project_root: str | Path) -> Path:
    return nai_compat_history_dir(project_root) / "images"


def load_nai_compat_history(project_root: str | Path) -> list[dict[str, Any]]:
    path = _history_index_path(project_root)
    with _HISTORY_LOCK:
        if not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []


def record_nai_compat_history(
    project_root: str | Path,
    entry: dict[str, Any],
    *,
    preview_image_bytes: bytes | None = None,
) -> dict[str, Any]:
    index_path = _history_index_path(project_root)
    images_dir = _history_images_dir(project_root)
    stored = copy.deepcopy(entry)
    if preview_image_bytes and not stored.get("backup_name"):
        images_dir.mkdir(parents=True, exist_ok=True)
        image_filename = f"{stored['id']}.webp"
        try:
            with Image.open(io.BytesIO(preview_image_bytes)) as opened:
                rgb = ImageOps.exif_transpose(opened).convert("RGB")
                rgb.save(images_dir / image_filename, format="WEBP", quality=82)
            stored["preview_image"] = image_filename
        except Exception as exc:
            print(f"[NAI_COMPAT] 미리보기 이미지 저장 실패: {exc}")
    with _HISTORY_LOCK:
        entries: list[dict[str, Any]] = []
        if index_path.is_file():
            try:
                loaded = json.loads(index_path.read_text(encoding="utf-8-sig"))
                if isinstance(loaded, list):
                    entries = loaded
            except (OSError, json.JSONDecodeError):
                entries = []
        entries = [item for item in entries if item.get("id") != stored["id"]]
        entries.insert(0, stored)
        removed = entries[NAI_COMPAT_HISTORY_LIMIT:]
        entries = entries[:NAI_COMPAT_HISTORY_LIMIT]
        index_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(index_path, entries)
        for stale in removed:
            stale_name = str(stale.get("preview_image") or "").strip()
            if stale_name:
                try:
                    (images_dir / Path(stale_name).name).unlink(missing_ok=True)
                except OSError:
                    pass
    return stored


def clear_nai_compat_history(project_root: str | Path) -> None:
    index_path = _history_index_path(project_root)
    images_dir = _history_images_dir(project_root)
    with _HISTORY_LOCK:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(index_path, [])
        if images_dir.is_dir():
            for child in images_dir.iterdir():
                if child.is_file():
                    try:
                        child.unlink(missing_ok=True)
                    except OSError:
                        pass


def _decode_base64_image(raw_value: Any, *, label: str) -> bytes | None:
    if not isinstance(raw_value, str):
        return None
    cleaned = _DATA_URI_RE.sub("", raw_value.strip())
    if not cleaned:
        return None
    try:
        raw = base64.b64decode(cleaned, validate=False)
    except Exception as exc:
        raise ValueError(f"{label} Base64 이미지 디코딩 실패: {exc}") from exc
    if not raw:
        return None
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            im = ImageOps.exif_transpose(opened) or opened
            has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
            normalized = im.convert("RGBA") if has_alpha else im.convert("RGB")
            buf = io.BytesIO()
            normalized.save(buf, format="PNG")
            return buf.getvalue()
    except Exception as exc:
        raise ValueError(f"{label} 이미지 파일 형식이 올바르지 않습니다: {exc}") from exc


def _embed_png_asset(assets: dict[str, dict[str, Any]], png_bytes: bytes, name: str) -> str:
    digest = hashlib.sha256(png_bytes).hexdigest()
    assets.setdefault(digest, {
        "encoding": "base64",
        "name": name,
        "media_type": "image/png",
        "sha256": digest,
        "data": base64.b64encode(png_bytes).decode("ascii"),
    })
    return digest


def _split_clean_tags(value: str) -> list[str]:
    if not isinstance(value, str):
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _dedupe_tags(items: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = str(item or "").strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
    return result


def _parse_center(raw_center: Any) -> dict[str, float] | None:
    if not isinstance(raw_center, dict):
        return None
    try:
        cx = float(raw_center.get("x"))
        cy = float(raw_center.get("y"))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return None
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
        return None
    return {"x": round(cx, 4), "y": round(cy, 4)}


def parse_nai_request(payload: Any) -> dict[str, Any]:
    """Parse any standard NovelAI image generation request payload."""
    if not isinstance(payload, dict):
        raise ValueError("요청 본문이 JSON 객체가 아닙니다.")
    params = payload.get("parameters")
    if not isinstance(params, dict):
        params = {}

    v4_prompt = params.get("v4_prompt") if isinstance(params.get("v4_prompt"), dict) else {}
    v4_caption = v4_prompt.get("caption") if isinstance(v4_prompt.get("caption"), dict) else {}
    v4_neg = params.get("v4_negative_prompt") if isinstance(params.get("v4_negative_prompt"), dict) else {}
    v4_neg_caption = v4_neg.get("caption") if isinstance(v4_neg.get("caption"), dict) else {}

    base_caption = str(v4_caption.get("base_caption") or payload.get("input") or "").strip()
    negative_prompt = str(
        v4_neg_caption.get("base_caption")
        or params.get("negative_prompt")
        or params.get("uc")
        or ""
    ).strip()

    use_coords = bool(v4_prompt.get("use_coords", params.get("use_coords", False)))
    characters: list[dict[str, Any]] = []

    raw_v4_chars = v4_caption.get("char_captions")
    raw_v4_neg_chars = v4_neg_caption.get("char_captions") if isinstance(v4_neg_caption.get("char_captions"), list) else []
    if isinstance(raw_v4_chars, list) and raw_v4_chars:
        for idx, entry in enumerate(raw_v4_chars):
            if not isinstance(entry, dict):
                continue
            caption = str(entry.get("char_caption") or "").strip()
            if not caption:
                continue
            centers_raw = entry.get("centers")
            center = _parse_center(centers_raw[0]) if use_coords and isinstance(centers_raw, list) and centers_raw else None
            neg_text = ""
            if idx < len(raw_v4_neg_chars) and isinstance(raw_v4_neg_chars[idx], dict):
                neg_text = str(raw_v4_neg_chars[idx].get("char_caption") or "").strip()
            characters.append({
                "name": f"character_{len(characters) + 1}",
                "caption": caption,
                "negative": neg_text,
                "center": center,
            })
    else:
        raw_char_prompts = params.get("characterPrompts")
        if isinstance(raw_char_prompts, list) and raw_char_prompts:
            for entry in raw_char_prompts:
                if not isinstance(entry, dict):
                    continue
                caption = str(entry.get("prompt") or entry.get("char_caption") or "").strip()
                if not caption:
                    continue
                center = _parse_center(entry.get("center")) if use_coords else None
                if use_coords and center is None and isinstance(entry.get("centers"), list) and entry["centers"]:
                    center = _parse_center(entry["centers"][0])
                characters.append({
                    "name": f"character_{len(characters) + 1}",
                    "caption": caption,
                    "negative": str(entry.get("uc") or entry.get("negative") or "").strip(),
                    "center": center,
                })
        elif base_caption and not _looks_like_prestructured_json(base_caption):
            # Support single-pipe V4 syntax ("base | char1 | char2") via the shared NAI parser.
            parsed_pipe = parse_nai_prompt(base_caption)
            if len(parsed_pipe.regions) > 1:
                base_caption = parsed_pipe.regions[0].source_text.strip()
                for region in parsed_pipe.regions[1:]:
                    text = region.source_text.strip()
                    if text:
                        characters.append({
                            "name": f"character_{len(characters) + 1}",
                            "caption": text,
                            "negative": "",
                            "center": None,
                        })

    if not base_caption and not characters:
        raise ValueError("NovelAI 프롬프트(input 또는 v4_prompt)가 비어 있습니다.")

    def _safe_dim(raw_val: Any, fallback: int) -> int:
        try:
            num = int(round(float(raw_val)))
            if 64 <= num <= 4096:
                return num
        except (TypeError, ValueError):
            pass
        return fallback

    width = _safe_dim(params.get("width"), 832)
    height = _safe_dim(params.get("height"), 1216)

    raw_seed = params.get("seed")
    seed: int | None = None
    if raw_seed is not None and not isinstance(raw_seed, bool):
        try:
            candidate_seed = int(raw_seed)
            if 0 <= candidate_seed <= 4294967295:
                seed = candidate_seed
        except (TypeError, ValueError):
            seed = None

    # Decode Director / Character references (NAI V4.5 / V5).
    references: list[dict[str, Any]] = []
    dir_images = params.get("director_reference_images")
    if isinstance(dir_images, list) and dir_images:
        dir_descs = params.get("director_reference_descriptions") if isinstance(params.get("director_reference_descriptions"), list) else []
        dir_strengths = params.get("director_reference_strength_values") if isinstance(params.get("director_reference_strength_values"), list) else []
        dir_secondary = params.get("director_reference_secondary_strength_values") if isinstance(params.get("director_reference_secondary_strength_values"), list) else []
        for idx, raw_img in enumerate(dir_images):
            png_bytes = _decode_base64_image(raw_img, label=f"director_reference_images[{idx}]")
            if not png_bytes:
                continue
            ref_type = "character"
            if idx < len(dir_descs) and isinstance(dir_descs[idx], dict):
                cap = dir_descs[idx].get("caption")
                if isinstance(cap, dict) and str(cap.get("base_caption") or "").strip():
                    ref_type = str(cap.get("base_caption")).strip().lower()
            strength = 1.0
            if idx < len(dir_strengths):
                try:
                    val = float(dir_strengths[idx])
                    if math.isfinite(val):
                        strength = max(0.0, min(2.0, val))
                except (TypeError, ValueError):
                    pass
            fidelity = 1.0
            if idx < len(dir_secondary):
                try:
                    sec = float(dir_secondary[idx])
                    if math.isfinite(sec):
                        fidelity = max(0.0, min(1.0, 1.0 - sec))
                except (TypeError, ValueError):
                    pass
            references.append({
                "source": "director",
                "type": ref_type,
                "strength": round(strength, 4),
                "fidelity": round(fidelity, 4),
                "png_bytes": png_bytes,
            })

    # Decode Vibe Transfer references (reference_image_multiple).
    vibe_images = params.get("reference_image_multiple")
    if isinstance(vibe_images, list) and vibe_images:
        vibe_strengths = params.get("reference_strength_multiple") if isinstance(params.get("reference_strength_multiple"), list) else []
        vibe_info = params.get("reference_information_extracted_multiple") if isinstance(params.get("reference_information_extracted_multiple"), list) else []
        for idx, raw_img in enumerate(vibe_images):
            png_bytes = _decode_base64_image(raw_img, label=f"reference_image_multiple[{idx}]")
            if not png_bytes:
                continue
            strength = 0.6
            if idx < len(vibe_strengths):
                try:
                    val = float(vibe_strengths[idx])
                    if math.isfinite(val):
                        strength = max(0.0, min(2.0, val))
                except (TypeError, ValueError):
                    pass
            fidelity = 1.0
            if idx < len(vibe_info):
                try:
                    val = float(vibe_info[idx])
                    if math.isfinite(val):
                        fidelity = max(0.0, min(1.0, val))
                except (TypeError, ValueError):
                    pass
            references.append({
                "source": "vibe",
                "type": "style",
                "strength": round(strength, 4),
                "fidelity": round(fidelity, 4),
                "png_bytes": png_bytes,
            })

    # Decode optional img2img source image.
    i2i_image: bytes | None = None
    i2i_denoise = 0.6
    if params.get("image"):
        i2i_image = _decode_base64_image(params.get("image"), label="parameters.image")
        try:
            raw_denoise = float(params.get("strength", 0.6))
            if math.isfinite(raw_denoise):
                i2i_denoise = max(0.05, min(1.0, raw_denoise))
        except (TypeError, ValueError):
            i2i_denoise = 0.6

    return {
        "model": str(payload.get("model") or "").strip(),
        "action": str(payload.get("action") or "generate").strip().lower(),
        "base_caption": base_caption,
        "negative_prompt": negative_prompt,
        "use_coords": use_coords,
        "characters": characters,
        "width": width,
        "height": height,
        "seed": seed,
        "references": references,
        "i2i_image": i2i_image,
        "i2i_denoise": round(i2i_denoise, 4),
        "straight_alpha": bool(params.get("straight_alpha") or params.get("tag_hint_transparent_background")),
    }


def resolve_target_model_preset(
    config_file: str | Path,
    settings: dict[str, Any],
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve the model preset, local profile, and target family ('moss' or 'anima')."""
    store = IllustrationModelPresets(config_file)
    preset_id = str(settings.get("model_preset_id") or "").strip() or None
    try:
        preset = store.snapshot(config=config, preset_id=preset_id, workshop="illustration")
    except ValueError:
        if preset_id:
            raise ValueError("NAI → Comfy에 지정된 그림 모델 프리셋을 찾을 수 없습니다. 그림 모델을 다시 선택해야 합니다.")
        raise
    if not preset:
        raise ValueError("사용 가능한 그림 모델 프리셋이 없습니다. 그림 모델 설정에서 프리셋을 먼저 구성해야 합니다.")
    preset_config = preset.get("config") or {}
    workflow_type = workflow_profiles.normalize_illustration_workflow_type(
        preset_config.get("illustration_workflow_type")
    )
    local_profile = workflow_profiles.illustration_local_profile(workflow_type)
    if not local_profile:
        raise ValueError(
            f"선택한 그림 모델({preset.get('name', '')})은 로컬 ComfyUI(MOSS/ANIMA) 워크플로우가 아닙니다. "
            "NAI → Comfy 탭에서 MOSS 또는 ANIMA 프리셋을 선택해야 합니다."
        )
    source_path = str((preset_config.get("illustration_workflow_source_paths") or {}).get(local_profile) or "")
    family = workflow_profiles.illustration_model_family(
        workflow_type,
        source_path,
        preset_config.get("illustration_model_family", ""),
    )
    if family not in {"moss", "anima"}:
        raise ValueError(f"지원하지 않는 그림 모델 계열입니다: {family}")
    return {
        "preset": preset,
        "preset_id": str(preset.get("id") or ""),
        "preset_name": str(preset.get("name") or ""),
        "workflow_type": workflow_type,
        "local_profile": local_profile,
        "source_path": source_path,
        "family": family,
        "uses_sdxl": local_profile == workflow_profiles.ILLUST_V3 and family == "anima",
    }


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("LLM 응답이 비어 있습니다.")
    for pattern in (_LB_XNAI_RE, _FENCE_RE):
        match = pattern.search(text)
        if match:
            text = match.group(1).strip()
            break
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("LLM 응답에서 JSON 객체를 찾지 못했습니다.")
        parsed = json.loads(text[start:end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("LLM 응답 루트가 JSON 객체가 아닙니다.")
    return parsed


def _load_conversion_prompt(family: str, output_mode: str) -> str:
    if family == "moss":
        filename = "moss_manga.txt" if output_mode == "manga" else "moss_general.txt"
    else:
        filename = "anima_general.txt"
    path = _PROMPT_DIR / filename
    return path.read_text(encoding="utf-8")


def _validate_moss_conversion(raw_text: str, width: int, height: int) -> tuple[bool, str, dict[str, Any] | None]:
    try:
        data = _extract_json_object(raw_text)
    except Exception as exc:
        return False, f"JSON 파싱 실패: {exc}", None
    summary = data.get("summary")
    caption = str(summary.get("caption") or "").strip() if isinstance(summary, dict) else ""
    raw_items = data.get("items")
    if raw_items is None:
        raw_items = []
    if not isinstance(raw_items, list):
        return False, "items 필드가 배열이 아닙니다.", None
    items: list[dict[str, Any]] = []
    dialogue_meta_entries: list[dict[str, Any]] = []
    char_counter = 0
    char_index_by_key: dict[str, int] = {}
    visible_char_names: list[str] = []
    text_counter = 0
    full_panel_bbox = [-height // 2, -width // 2, height // 2, width // 2]
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        label = str(entry.get("label") or "").strip().lower()
        if label not in {"character", "object", "text"}:
            continue
        raw_bbox = entry.get("bbox")
        if raw_bbox is None:
            bbox = None
        else:
            bbox = clamp_centered_bbox(raw_bbox, width, height)
            if bbox is None:
                return False, f"잘못된 bbox 좌표: {raw_bbox!r}", None
        if label == "text":
            spoken = str(entry.get("text") or "").strip()
            if not spoken:
                continue
            item_caption = str(entry.get("caption") or "").strip() or "white speech balloon with thin black border"
            if bbox is not None:
                bw = bbox[3] - bbox[1]
                bh = bbox[2] - bbox[0]
                max_balloon_h = max(180, int(round(bw * 0.72)))
                if "narration" not in item_caption.lower() and len(spoken) <= 45 and bh > max_balloon_h:
                    clamped_h = max(110, min(bh, max(160, int(round(bw * 0.55)))))
                    new_y1 = min(height // 2, bbox[0] + clamped_h)
                    if new_y1 > bbox[0]:
                        bbox = [bbox[0], bbox[1], new_y1, bbox[3]]
            cap_low = item_caption.lower()
            balloon_kind = (
                "narration" if "narration" in cap_low else
                "thought" if "thought" in cap_low or "cloud" in cap_low else
                "shout" if "shout" in cap_low or "spiky" in cap_low or "burst" in cap_low else
                "oval"
            )
            speaker_raw = str(entry.get("speaker") or "").strip()
            speaker_idx = char_index_by_key.get(speaker_raw.casefold()) if speaker_raw else None
            if speaker_idx is None and not speaker_raw and balloon_kind != "narration" and len(visible_char_names) == 1:
                speaker_raw = visible_char_names[0]
                speaker_idx = char_index_by_key.get(speaker_raw.casefold())
            tail_kind = "none" if (balloon_kind == "narration" or "no tail" in cap_low or speaker_idx is None) else "down"
            item_idx = len(items)
            text_entry: dict[str, Any] = {
                "label": "text",
                "caption": item_caption,
                "text": spoken,
            }
            if bbox is not None:
                text_entry["bbox"] = bbox
            items.append(text_entry)
            dmeta: dict[str, Any] = {
                "item_index": item_idx,
                "text_index": text_counter,
                "speaker": speaker_raw if speaker_idx is not None else "",
                "speaker_raw": speaker_raw,
                "speaker_visible": speaker_idx is not None,
                "balloon": balloon_kind,
                "tail": tail_kind,
                "panel_bbox": full_panel_bbox,
                "panel_shape": "regular",
                "excluded_boxes": [],
                "visible_names": list(visible_char_names),
                "text": spoken,
                "balloon_bbox": list(bbox) if bbox is not None else None,
            }
            if speaker_idx is not None:
                dmeta["speaker_item_index"] = speaker_idx
            dialogue_meta_entries.append(dmeta)
            text_counter += 1
            continue
        item_caption = str(entry.get("caption") or "").strip()
        if not item_caption:
            continue
        name = str(entry.get("name") or "").strip()
        if label == "character":
            char_counter += 1
            if not name:
                name = f"character_{char_counter}"
            char_index_by_key.setdefault(name.casefold(), len(items))
            if name not in visible_char_names:
                visible_char_names.append(name)
        item: dict[str, Any] = {"label": label, "caption": item_caption}
        if bbox is not None:
            item["bbox"] = bbox
        if name:
            item["name"] = name
        items.append(item)
    if not caption and not items:
        return False, "summary.caption과 items가 모두 비어 있습니다.", None
    if dialogue_meta_entries:
        for dmeta in dialogue_meta_entries:
            dmeta["visible_names"] = list(visible_char_names)
            if not dmeta["speaker_visible"] and dmeta["speaker_raw"]:
                idx = char_index_by_key.get(dmeta["speaker_raw"].casefold())
                if idx is not None:
                    dmeta["speaker"] = dmeta["speaker_raw"]
                    dmeta["speaker_visible"] = True
                    dmeta["speaker_item_index"] = idx
                    if dmeta["balloon"] != "narration" and dmeta["tail"] == "none":
                        dmeta["tail"] = "down"
    has_any_bbox = any(it.get("bbox") is not None for it in items)
    layout: dict[str, Any] = {
        "summary": {"caption": caption},
        "items": items,
        "image_size": {"width": width, "height": height},
    }
    if has_any_bbox:
        layout["bbox_coord_space"] = MOSS_BBOX_COORD_SPACE
        layout["bbox_format"] = MOSS_BBOX_FORMAT
    if dialogue_meta_entries:
        layout["_dialogue_meta"] = dialogue_meta_entries
    return True, "", layout


def _flatten_moss_manga_plan(
    data: dict[str, Any],
    width: int,
    height: int,
    *,
    natural: bool = False,
) -> dict[str, Any]:
    """Flatten a layered DETAIL-MANGA plan into an absolute MOSS layout with dialogue metadata."""
    from modes.illustration_scene_pipeline import _flatten_layered_manga_page

    items, caption = _flatten_layered_manga_page(data, width, height, natural=natural)
    dialogue_meta_list: list[dict[str, Any]] = []
    text_idx = 0
    for item_idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            continue
        raw_dmeta = entry.pop("_dialogue_meta", None)
        if entry.get("label") == "text":
            if isinstance(raw_dmeta, dict):
                dialogue_meta_list.append({
                    **raw_dmeta,
                    "item_index": item_idx,
                    "text_index": text_idx,
                    "text": str(entry.get("text") or "").strip(),
                    "balloon_bbox": list(entry["bbox"]) if entry.get("bbox") is not None else None,
                })
            text_idx += 1
    layout = _absolute_moss_layout(
        {"summary": {"caption": caption}, "items": items},
        width,
        height,
    )
    if dialogue_meta_list:
        layout["_dialogue_meta"] = dialogue_meta_list
    return layout


def _public_converted_prompt(converted: Any) -> Any:
    """Return a history/API-safe view of ``converted`` without internal underscore keys."""
    if not isinstance(converted, dict):
        return converted
    if not any(isinstance(k, str) and k.startswith("_") for k in converted):
        return converted
    return {k: v for k, v in converted.items() if not (isinstance(k, str) and k.startswith("_"))}


def _validate_moss_manga_conversion(raw_text: str, width: int, height: int) -> tuple[bool, str, dict[str, Any] | None]:
    try:
        data = _extract_json_object(raw_text)
    except Exception as exc:
        return False, f"JSON 파싱 실패: {exc}", None
    if isinstance(data.get("panels"), list) and data["panels"]:
        try:
            layout = _flatten_moss_manga_plan(data, width, height)
            if not (layout.get("summary") or {}).get("caption") and not layout.get("items"):
                return False, "만화 페이지 변환 결과가 비어 있습니다.", None
            return True, "", layout
        except Exception as exc:
            return False, f"MOSS 만화 레이아웃 검증 실패: {exc}", None
    return _validate_moss_conversion(raw_text, width, height)


def _clamp_normalized_box(raw: dict[str, Any]) -> tuple[float, float, float, float]:
    def _num(field: str) -> float:
        val = raw.get(field)
        if isinstance(val, bool):
            raise ValueError(f"{field} 값이 bool입니다.")
        num = float(val)
        if not math.isfinite(num):
            raise ValueError(f"{field} 값이 유한수가 아닙니다.")
        return num

    x = max(0.0, min(0.98, _num("x")))
    y = max(0.0, min(0.98, _num("y")))
    w = max(0.02, min(1.0 - x, _num("width")))
    h = max(0.02, min(1.0 - y, _num("height")))
    return round(x, 4), round(y, 4), round(w, 4), round(h, 4)


def _validate_anima_conversion(raw_text: str, width: int, height: int) -> tuple[bool, str, dict[str, Any] | None]:
    try:
        data = _extract_json_object(raw_text)
    except Exception as exc:
        return False, f"JSON 파싱 실패: {exc}", None
    background_prompt = str(data.get("background_prompt") or "").strip()
    composition_prompt = str(data.get("composition_prompt") or "").strip()
    content_prompt = str(data.get("content_prompt") or "").strip()
    raw_regions = data.get("regions")
    if raw_regions is None:
        raw_regions = []
    if not isinstance(raw_regions, list):
        return False, "regions 필드가 배열이 아닙니다.", None
    regions: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for idx, entry in enumerate(raw_regions[:3]):
        if not isinstance(entry, dict):
            continue
        char_prompt = str(entry.get("character_prompt") or entry.get("positive") or "").strip()
        if not char_prompt:
            return False, f"regions[{idx}].character_prompt가 비어 있습니다.", None
        name = str(entry.get("name") or f"character_{idx + 1}").strip()
        if name.casefold() in seen_names:
            name = f"character_{idx + 1}"
        seen_names.add(name.casefold())
        try:
            x, y, w, h = _clamp_normalized_box(entry)
        except Exception as exc:
            return False, f"regions[{idx}] 좌표 오류: {exc}", None
        regions.append({
            "name": name,
            "character_prompt": char_prompt,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
        })
    if not content_prompt and not regions and not background_prompt:
        return False, "변환된 ANIMA 프롬프트가 비어 있습니다.", None
    if not content_prompt:
        content_prompt = ", ".join(filter(None, [
            *(r["character_prompt"] for r in regions),
            background_prompt,
            composition_prompt,
        ]))
    validated_layout = None
    if regions:
        try:
            validated_layout = multi_char_mask.validate_multi_char_layout(
                {
                    "mask_width": width,
                    "mask_height": height,
                    "background_prompt": background_prompt,
                    "composition_prompt": composition_prompt,
                    "regions": regions,
                },
                [r["name"] for r in regions],
                require_prompt_separation=False,
                require_character_prompt=True,
                max_characters=3,
            )
        except Exception as exc:
            return False, f"ANIMA 영역 레이아웃 검증 실패: {exc}", None
    return True, "", {
        "background_prompt": background_prompt,
        "composition_prompt": composition_prompt,
        "content_prompt": content_prompt,
        "regions": validated_layout["regions"] if validated_layout else [],
        "layout": validated_layout,
    }


async def convert_nai_prompt_with_llm(
    parsed_request: dict[str, Any],
    *,
    family: str,
    output_mode: str,
    width: int,
    height: int,
) -> tuple[dict[str, Any], float]:
    """Call the routed LLM to convert NAI prompt + coordinates into MOSS or ANIMA layout."""
    system_prompt = _load_conversion_prompt(family, output_mode)
    user_payload = {
        "image_size": {"width": width, "height": height},
        "base_prompt": parsed_request["base_caption"],
        "use_coords": parsed_request["use_coords"],
        "characters": [
            {
                "name": ch["name"],
                "caption": ch["caption"],
                **({"center": ch["center"]} if ch.get("center") else {}),
            }
            for ch in parsed_request.get("characters") or []
        ],
        "reference_summary": [
            {"index": idx + 1, "source": ref["source"], "type": ref["type"]}
            for idx, ref in enumerate(parsed_request.get("references") or [])
        ],
    }
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]

    parsed_holder: dict[str, Any] = {}

    def validator(text: str) -> tuple[bool, str]:
        if family == "moss":
            ok, reason, result = (
                _validate_moss_manga_conversion(text, width, height)
                if output_mode == "manga"
                else _validate_moss_conversion(text, width, height)
            )
        else:
            ok, reason, result = _validate_anima_conversion(text, width, height)
        if ok and result is not None:
            parsed_holder["result"] = result
        return ok, reason

    from modes.lighbd_service import call_logged_llm_task

    mode_label = (
        "MOSS 만화"
        if family == "moss" and output_mode == "manga"
        else "MOSS 범용"
        if family == "moss"
        else "ANIMA 범용"
    )
    context = llm_service.create_llm_execution_context(
        NAI_COMPAT_TASK_KEY,
        call_name=f"NAI → Comfy · {mode_label}",
        json_mode=True,
        metadata={
            "model_family": family,
            "output_mode": output_mode,
            "width": width,
            "height": height,
        },
    )

    started = time.monotonic()
    execution_result = await call_logged_llm_task(
        context,
        messages,
        result_validator=validator,
        retry_messages=messages,
    )
    elapsed = round(time.monotonic() - started, 3)
    raw_response = execution_result.to_legacy()
    if isinstance(execution_result.raw_response, llm_service.ManualCancelledText):
        raise RuntimeError("NAI → Comfy 프롬프트 LLM 변환이 중단되었습니다.")
    if not execution_result.accepted or "result" not in parsed_holder:
        if execution_result.accepted:
            ok, reason, result = (
                _validate_moss_manga_conversion(raw_response, width, height)
                if family == "moss" and output_mode == "manga"
                else _validate_moss_conversion(raw_response, width, height)
                if family == "moss"
                else _validate_anima_conversion(raw_response, width, height)
            )
            if ok and result is not None:
                parsed_holder["result"] = result
        if "result" not in parsed_holder:
            detail = execution_result.reason or str(raw_response or "")[:300]
            raise RuntimeError(f"NAI → Comfy 프롬프트 LLM 변환 실패: {detail}")
    return parsed_holder["result"], elapsed


def _try_extract_prestructured(
    base_caption: str,
    *,
    family: str,
    output_mode: str,
    width: int,
    height: int,
) -> dict[str, Any] | None:
    """Pass through pre-structured MOSS/DETAIL-MANGA/ANIMA JSON placed in ``base_caption``."""
    if not base_caption or not base_caption.lstrip().startswith(("{", "```", "<lb-xnai>")):
        return None
    try:
        raw_obj = _extract_json_object(base_caption)
    except Exception:
        return None
    if not isinstance(raw_obj, dict):
        return None
    if family == "moss":
        if isinstance(raw_obj.get("panels"), list) and raw_obj["panels"]:
            ok, _reason, result = _validate_moss_manga_conversion(base_caption, width, height)
            if ok and result is not None:
                return result
        moss_inner = raw_obj.get("moss") if isinstance(raw_obj.get("moss"), dict) else raw_obj
        if isinstance(moss_inner, dict) and (
            isinstance(moss_inner.get("summary"), dict) or isinstance(moss_inner.get("items"), list)
        ):
            has_panel_items = any(
                isinstance(entry, dict)
                and str(entry.get("caption") or "").strip().upper().startswith("PANEL ")
                for entry in (moss_inner.get("items") or [])
            )
            if has_panel_items or output_mode == "manga":
                try:
                    layout = _absolute_moss_layout(moss_inner, width, height)
                    if (layout.get("summary") or {}).get("caption") or layout.get("items"):
                        return layout
                except Exception:
                    pass
            ok, _reason, result = _validate_moss_conversion(
                json.dumps(moss_inner, ensure_ascii=False), width, height
            )
            if ok and result is not None:
                return result
        return None
    if any(
        key in raw_obj
        for key in ("background_prompt", "composition_prompt", "content_prompt", "regions")
    ):
        ok, _reason, result = _validate_anima_conversion(base_caption, width, height)
        if ok and result is not None:
            return result
    return None


def _looks_like_prestructured_json(text: str) -> bool:
    stripped = str(text or "").lstrip()
    if not stripped.startswith(("{", "```", "<lb-xnai>")):
        return False
    if stripped.startswith("{"):
        try:
            return isinstance(json.loads(stripped), dict)
        except Exception:
            return False
    try:
        return isinstance(_extract_json_object(stripped), dict)
    except Exception:
        return False


def _normalize_tag_spaces(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "").replace("_", " ")).strip()
    return cleaned


def _unescape_moss_literals(text: str) -> str:
    return re.sub(r"\\([()\[\]{}|])", r"\1", text)


def _is_by_artist_tag(norm_lower: str) -> bool:
    match = _BY_ARTIST_RE.match(norm_lower)
    if match is None:
        return False
    rest = match.group(1).strip()
    tokens = rest.split()
    if not tokens or len(tokens) > 3:
        return False
    first_word = tokens[0].strip("()[]'\".,")
    if not first_word or first_word in _BY_NON_ARTIST_FIRST_WORDS:
        return False
    return True


def _is_nai_boilerplate_tag(fragment: str) -> bool:
    stripped = str(fragment or "").strip()
    if not stripped:
        return True
    if _ARTIST_TAG_RE.match(stripped) or stripped.startswith("@"):
        return True
    norm = _normalize_tag_spaces(stripped).lower()
    if norm in _NAI_BOILERPLATE_TAGS:
        return True
    if _YEAR_TAG_RE.match(norm) or _RATING_TAG_RE.match(norm) or _SCORE_TAG_RE.match(norm):
        return True
    if _is_by_artist_tag(norm):
        return True
    return False


def _join_inline_pieces(pieces: list[tuple[str, bool, bool]]) -> str:
    """Join inline cleaned pieces while preserving original spacing and punctuation."""
    out = ""
    prev_trailing_space = False
    for text_piece, had_leading_space, had_trailing_space in pieces:
        part = text_piece.strip()
        if not part:
            if had_leading_space or had_trailing_space:
                prev_trailing_space = True
            continue
        if not out:
            out = part
        elif part[0] in ".,!?;:)" or out[-1] in "(\"'“":
            out += part
        elif prev_trailing_space or had_leading_space:
            out += " " + part
        elif part[0] in "\"'”":
            out += part
        else:
            out += " " + part
        prev_trailing_space = had_trailing_space
    return out


def _strip_person_count_tags(text: str) -> str:
    """Remove standalone Danbooru person-count tags from shared/background/manga prompts."""
    kept: list[str] = []
    for frag in _split_plain_fragments(text):
        core = frag
        weight_match = _COMFY_WEIGHT_WRAP_RE.match(frag)
        if weight_match is not None:
            core = weight_match.group(1).strip()
        if _PERSON_COUNT_TAG_RE.fullmatch(_normalize_tag_spaces(core)):
            continue
        kept.append(frag)
    return ", ".join(kept)


_strip_anima_background_count_tags = _strip_person_count_tags


def _bubble_type_from_prefix(prefix: str) -> str:
    low = str(prefix or "").strip().lower()
    if "thought" in low:
        return "thought"
    if "narration" in low:
        return "narration"
    if "shout" in low:
        return "shout"
    if "whisper" in low:
        return "soft"
    return "oval"


def _extract_nai_dialogues_from_text(source: str) -> tuple[str, list[dict[str, str]]]:
    """Extract verbatim NAI ``text:`` directives (preserving internal commas) and strip bubble markers."""
    if not source or "text" not in source.lower():
        return source, []

    quote_pairs = {'"': '"', "“": "”", "'": "'"}
    dialogues: list[dict[str, str]] = []
    out_lines: list[str] = []

    for line in source.splitlines():
        if "text" not in line.lower():
            out_lines.append(line)
            continue

        matches = list(_INLINE_TEXT_DIRECTIVE_RE.finditer(line))
        if not matches:
            out_lines.append(line)
            continue

        rebuilt: list[str] = []
        cursor = 0
        line_extracted = False
        idx = 0
        while idx < len(matches):
            match = matches[idx]
            if match.start() < cursor:
                idx += 1
                continue
            prefix_before = line[cursor:match.start()]
            # Do not extract dialogues inside negative numeric emphasis (e.g. -1::text:...::).
            if _NEG_WEIGHT_OPEN_RE.search(line[:match.start()].rstrip()):
                idx += 1
                continue

            bubble_kind = _bubble_type_from_prefix(match.group("bubble") or "")
            value_start = match.end()
            while value_start < len(line) and line[value_start].isspace():
                value_start += 1

            spoken = ""
            span_end = len(line)
            if value_start < len(line) and line[value_start] in quote_pairs:
                opening = line[value_start]
                closing = quote_pairs[opening]
                pos = value_start + 1
                found_close = -1
                while pos < len(line):
                    if line[pos] == "\\" and pos + 1 < len(line):
                        pos += 2
                        continue
                    if line[pos] == closing:
                        found_close = pos
                        break
                    pos += 1
                if found_close > value_start:
                    spoken = line[value_start + 1:found_close].strip()
                    span_end = found_close + 1
                else:
                    next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(line)
                    spoken = line[value_start:next_start].strip()
                    span_end = next_start
            else:
                next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(line)
                raw_spoken = line[value_start:next_start].strip()
                span_end = next_start
                # Strip dangling NAI emphasis closing delimiters if emphasis wrapped the directive.
                if raw_spoken.endswith("::") and re.search(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)::\s*$", prefix_before):
                    raw_spoken = raw_spoken[:-2].strip()
                    prefix_before = re.sub(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)::\s*$", "", prefix_before)
                while raw_spoken.endswith("}") and prefix_before.rstrip().endswith("{"):
                    raw_spoken = raw_spoken[:-1].strip()
                    prefix_before = prefix_before.rstrip()[:-1]
                while raw_spoken.endswith("]") and prefix_before.rstrip().endswith("["):
                    raw_spoken = raw_spoken[:-1].strip()
                    prefix_before = prefix_before.rstrip()[:-1]
                # Trim trailing separator comma only when another directive follows on the same line.
                if next_start < len(line):
                    raw_spoken = raw_spoken.rstrip(",").strip()
                spoken = raw_spoken.strip('"\'“”').strip()

            if not spoken:
                idx += 1
                continue

            # Clean dangling bubble tag right before the directive if it was separated by a comma/space.
            cleaned_before = prefix_before.rstrip()
            if not (match.group("bubble") or "").strip():
                if _TRAILING_BUBBLE_TAG_RE.search(cleaned_before):
                    tail_match = _TRAILING_BUBBLE_TAG_RE.search(cleaned_before)
                    if tail_match:
                        bubble_kind = _bubble_type_from_prefix(tail_match.group(0))
                        cleaned_before = cleaned_before[:tail_match.start()].rstrip()
            if cleaned_before.endswith(","):
                cleaned_before = cleaned_before[:-1].rstrip()
            rebuilt.append(cleaned_before)
            dialogues.append({"text": spoken, "balloon": bubble_kind})
            line_extracted = True
            cursor = span_end
            # Consume comma immediately following a quoted text:"...", tag.
            while cursor < len(line) and line[cursor] in " \t,":
                cursor += 1
            idx += 1

        tail = line[cursor:]
        if line_extracted:
            joined_line = " ".join(part.strip() for part in (*rebuilt, tail) if part.strip()).strip()
            joined_line = joined_line.rstrip(",").strip()
            if joined_line:
                out_lines.append(joined_line)
        else:
            out_lines.append(line)

    return "\n".join(out_lines), dialogues


def _clean_nai_text_mechanical(
    text: str,
    *,
    family: str,
    strip_boilerplate: bool = True,
    extract_directives: bool = True,
) -> tuple[str, list[tuple[str, str]], list[dict[str, str]]]:
    """Deterministically clean NAI syntax using the shared Canonical AST parser.

    Returns ``(cleaned_text, relations[(role, action)], extracted_dialogues[{"text", "balloon"}])``.
    - Extracts verbatim NAI ``text:`` directives before comma splitting so internal
      commas inside Korean/Japanese/English dialogue are never truncated or leaked.
    - Strips NAI emphasis delimiters (``{}``, ``[]``, ``1.2::...::``); drops
      negative/near-zero emphasis subtrees (e.g. ``-1::from above::``).
    - Picks the first non-empty option for ``||a|b||`` randomizers.
    - Preserves inline emphasis/randomizer pieces within the same prose clause.
    - Strips artist/quality/rating/style boilerplate when ``strip_boilerplate`` is True.
    - Converts underscores to spaces; for ANIMA preserves positive Comfy weights.
    """
    source = str(text or "").strip()
    if not source:
        return "", [], []

    extract_dialogues = extract_directives and family == "moss"
    dialogues: list[dict[str, str]] = []
    if extract_dialogues:
        source, dialogues = _extract_nai_dialogues_from_text(source)
        if not source.strip():
            return "", [], dialogues

    parsed = parse_nai_prompt(source)
    kept_parts: list[str] = []
    relations: list[tuple[str, str]] = []
    current_pieces: list[tuple[str, Decimal]] = []

    def flush_fragment() -> None:
        if not current_pieces:
            return
        pieces = list(current_pieces)
        current_pieces.clear()
        if not any(raw.strip() for raw, _w in pieces):
            return

        non_empty_weights = {w for raw, w in pieces if raw.strip()}
        joined_raw = _join_inline_pieces([
            (raw, raw[:1].isspace(), raw[-1:].isspace())
            for raw, _w in pieces
        ])
        if not joined_raw:
            return

        if extract_dialogues:
            text_match = _TEXT_DIRECTIVE_RE.match(joined_raw)
            if text_match is not None:
                spoken = text_match.group("text").strip().strip('"\'“”').strip()
                if spoken:
                    dialogues.append({"text": spoken, "balloon": "oval"})
                return
        if extract_directives:
            rel_match = _RELATION_RE.match(joined_raw)
            if rel_match is not None:
                role = rel_match.group("role").strip().lower()
                action = _normalize_tag_spaces(rel_match.group("action"))
                if action:
                    relations.append((role, action))
                return
        if strip_boilerplate and _is_nai_boilerplate_tag(joined_raw):
            return

        if family == "moss" or len(non_empty_weights) <= 1:
            cleaned = _normalize_tag_spaces(joined_raw)
            if not cleaned:
                return
            if family == "moss":
                kept_parts.append(_unescape_moss_literals(cleaned))
            else:
                weight = next(iter(non_empty_weights), Decimal(1))
                clamped, _ = _clamp_weight(weight, DEFAULT_MAX_ABS_WEIGHT)
                quantized = clamped.quantize(ANIMA_WEIGHT_QUANTUM, rounding=ROUND_HALF_UP)
                if quantized <= 0:
                    return
                escaped = _escape_literal_parentheses(cleaned)
                rendered = _render_weighted(escaped, quantized, "anima")
                if rendered:
                    kept_parts.append(rendered)
            return

        # Mixed weights inside a single prose clause on ANIMA: render inline Comfy weights.
        inline_rendered: list[tuple[str, bool, bool]] = []
        for raw, piece_weight in pieces:
            had_leading = raw[:1].isspace()
            had_trailing = raw[-1:].isspace()
            trimmed = raw.strip()
            if not trimmed:
                if had_leading or had_trailing:
                    inline_rendered.append(("", had_leading, had_trailing))
                continue
            if strip_boilerplate and (_ARTIST_TAG_RE.match(trimmed) or trimmed.startswith("@")):
                continue
            cleaned = _normalize_tag_spaces(trimmed)
            if not cleaned:
                continue
            clamped, _ = _clamp_weight(piece_weight, DEFAULT_MAX_ABS_WEIGHT)
            quantized = clamped.quantize(ANIMA_WEIGHT_QUANTUM, rounding=ROUND_HALF_UP)
            if quantized <= 0:
                continue
            escaped = _escape_literal_parentheses(cleaned)
            rendered = _render_weighted(escaped, quantized, "anima")
            if rendered:
                inline_rendered.append((rendered, had_leading, had_trailing))
        combined_inline = _join_inline_pieces(inline_rendered)
        if combined_inline:
            kept_parts.append(combined_inline)

    def walk(node, weight: Decimal) -> None:
        if weight < _MIN_MECHANICAL_WEIGHT:
            return
        if node.kind == "sequence":
            for child in node.children:
                walk(child, weight)
        elif node.kind == "emphasis":
            factor = node.factor if node.factor is not None else Decimal(1)
            next_weight = weight * factor
            if next_weight < _MIN_MECHANICAL_WEIGHT:
                return
            for child in node.children:
                walk(child, next_weight)
        elif node.kind == "randomizer":
            chosen = next((opt for opt in node.options if opt.raw.strip()), None)
            if chosen is not None:
                walk(chosen, weight)
        elif node.kind == "text":
            segments = _split_plain_fragments_preserving_boundaries(node.text)
            if len(segments) == 1:
                if segments[0]:
                    current_pieces.append((segments[0], weight))
            else:
                if segments[0]:
                    current_pieces.append((segments[0], weight))
                flush_fragment()
                for middle in segments[1:-1]:
                    if middle:
                        current_pieces.append((middle, weight))
                    flush_fragment()
                if segments[-1]:
                    current_pieces.append((segments[-1], weight))

    for region in parsed.regions:
        walk(region.ast, Decimal(1))
        flush_fragment()

    if extract_dialogues and dialogues:
        cleaned_parts: list[str] = []
        for part in kept_parts:
            stripped_part = part.strip()
            if (
                _SPEECH_BUBBLE_TAG_RE.fullmatch(stripped_part)
                or _THOUGHT_BUBBLE_TAG_RE.fullmatch(stripped_part)
                or _NARRATION_BOX_TAG_RE.fullmatch(stripped_part)
            ):
                continue
            # Also strip trailing "...with a pout. speech bubble" leftovers.
            trimmed = _TRAILING_BUBBLE_TAG_RE.sub("", stripped_part).strip()
            if trimmed:
                cleaned_parts.append(trimmed)
        kept_parts = cleaned_parts

    return ", ".join(_dedupe_tags(kept_parts)), relations, dialogues


def _classify_character_centers(
    char_entries: list[dict[str, Any]],
) -> str:
    """Classify NAI character centers into ``none``, ``synthetic_1d``, ``flat_y``, ``real_2d``, or ``real_1d``."""
    valid = [entry["center"] for entry in char_entries if isinstance(entry.get("center"), dict)]
    if not valid:
        return "none"
    if all(abs(float(c["x"]) - 0.5) < 0.04 and abs(float(c["y"]) - 0.5) < 0.04 for c in valid):
        return "none"
    ys = [float(c["y"]) for c in valid]
    xs = [float(c["x"]) for c in valid]
    n = len(valid)
    if n >= 2 and all(abs(y - 0.5) <= 0.035 for y in ys):
        expected_xs = [(i + 1) / (n + 1) for i in range(n)]
        if all(abs(x - exp) <= 0.035 for x, exp in zip(xs, expected_xs)):
            return "synthetic_1d"
    y_spread = max(ys) - min(ys)
    if y_spread >= 0.18:
        return "real_2d"
    if n >= 3 and y_spread < 0.14:
        return "flat_y"
    return "real_1d"


def _is_detached_detail_slot(caption: str) -> bool:
    """Return True when a character slot depicts only a detached hand/body-part/prop detail."""
    text = str(caption or "").strip()
    if not text or not _DETACHED_FOCUS_TAG_RE.search(text):
        return False
    if (
        _IDENTITY_HAIR_COLOR_RE.search(text)
        or _IDENTITY_SPLIT_HAIR_COLOR_RE.search(text)
        or _IDENTITY_EYE_COLOR_RE.search(text)
        or _IDENTITY_GARMENT_RE.search(text)
    ):
        return False
    return True


def _character_identity_signature(caption: str) -> dict[str, Any]:
    """Extract a deterministic appearance signature for matching repeated characters across panels."""
    text = str(caption or "").strip()
    frags = _split_plain_fragments(text)
    gender = ""
    identity_tags: set[str] = set()
    for frag in frags:
        raw_frag = frag.strip()
        if not raw_frag:
            continue
        # Stop at the start of natural-language action prose (e.g. "Absorbs her words, eyes lowered...").
        if re.match(r"^[A-Z][a-z]+\s+[a-z]", raw_frag) and not re.match(r"^(?:Mr|Ms|Dr)\.", raw_frag):
            break
        norm = _normalize_tag_spaces(raw_frag).lower()
        if not norm:
            continue
        if not gender:
            if re.fullmatch(r"(?:1?female|1?girl|woman|slim female|curvy female)", norm):
                gender = "female"
            elif re.fullmatch(r"(?:1?male|1?boy|man)", norm):
                gender = "male"
        # Prose sentences belong to panel-local action, not fixed appearance tags.
        if len(norm.split()) > 6 or norm.endswith(".") or norm.endswith("!") or norm.endswith("?"):
            break
        if norm in _IDENTITY_TRANSIENT_TAGS:
            continue
        identity_tags.add(norm)

    if not gender:
        if re.search(r"\b(?:female|1girl|girl|woman|breasts|qipao|dress|skirt)\b", text, re.IGNORECASE):
            gender = "female"
        elif re.search(r"\b(?:male|1boy|boy|man)\b", text, re.IGNORECASE):
            gender = "male"

    hair_colors = {m.group(1).lower() for m in _IDENTITY_HAIR_COLOR_RE.finditer(text)}
    hair_colors.update(m.group(1).lower() for m in _IDENTITY_SPLIT_HAIR_COLOR_RE.finditer(text))
    eye_colors = {m.group(1).lower() for m in _IDENTITY_EYE_COLOR_RE.finditer(text)}
    has_multicolor_hair = (
        len(hair_colors) >= 2
        or bool(re.search(r"\b(?:two-tone|multicolored|streaked|gradient)\s+hair\b", text, re.IGNORECASE))
    )
    return {
        "gender": gender,
        "hair_colors": hair_colors,
        "has_multicolor_hair": has_multicolor_hair,
        "eye_colors": eye_colors,
        "identity_tags": identity_tags,
    }


def _signatures_match(
    sig_a: dict[str, Any],
    sig_b: dict[str, Any],
    *,
    allow_bare_match: bool = False,
) -> bool:
    if sig_a["gender"] and sig_b["gender"] and sig_a["gender"] != sig_b["gender"]:
        return False
    if sig_a["eye_colors"] and sig_b["eye_colors"] and sig_a["eye_colors"].isdisjoint(sig_b["eye_colors"]):
        return False
    if sig_a["hair_colors"] and sig_b["hair_colors"]:
        if sig_a["hair_colors"].isdisjoint(sig_b["hair_colors"]):
            return False
        if sig_a["has_multicolor_hair"] != sig_b["has_multicolor_hair"]:
            return False
    tags_a: set[str] = sig_a["identity_tags"]
    tags_b: set[str] = sig_b["identity_tags"]
    min_size = min(len(tags_a), len(tags_b))
    if min_size >= 2:
        shared = len(tags_a & tags_b)
        return shared >= 2 and (shared / float(min_size)) >= 0.65
    if min_size == 1:
        return bool(tags_a & tags_b)
    return allow_bare_match and len(tags_a) == 0 and len(tags_b) == 0 and bool(sig_a["gender"])


def _base_single_gender_flags(base_caption: str) -> tuple[bool, bool]:
    low = str(base_caption or "").lower()
    single_female = bool(re.search(r"\b1\s*girl\b", low)) and not re.search(r"\b(?:[2-6]\+?\s*girls|multiple\s+girls)\b", low)
    single_male = bool(re.search(r"\b1\s*boy\b", low)) and not re.search(r"\b(?:[2-6]\+?\s*boys|multiple\s+boys)\b", low)
    return single_female, single_male


def _dedupe_character_identities(
    char_entries: list[dict[str, Any]],
    *,
    base_caption: str,
    center_regime: str,
) -> None:
    """Assign stable canonical names (``character_1``, ``character_2``, ...) per distinct person.

    Detached body-part/prop detail slots (e.g. ``hand focus`` without appearance tags)
    are marked ``is_detail=True`` so they never steal a SnapRef character slot.
    """
    single_female, single_male = _base_single_gender_flags(base_caption)
    canonicals: list[dict[str, Any]] = []

    for entry in char_entries:
        if _is_detached_detail_slot(entry.get("caption", "")):
            entry["is_detail"] = True
            entry["name"] = ""
            entry["signature"] = _character_identity_signature("")
            continue
        entry["is_detail"] = False
        sig = _character_identity_signature(entry.get("caption", ""))
        entry["signature"] = sig

        allow_bare = (
            (sig["gender"] == "female" and single_female)
            or (sig["gender"] == "male" and single_male)
        )
        matched_name = ""
        best_score = -1.0
        cur_center = entry.get("center") if center_regime == "real_2d" else None

        for canon in canonicals:
            # Two entries standing side-by-side at almost the same Y in real 2D coords
            # belong to the same shot unless separated horizontally into sub-panels;
            # guard bare-tag merges within the same vertical band.
            if cur_center and canon.get("last_center"):
                dy = abs(float(cur_center["y"]) - float(canon["last_center"]["y"]))
                dx = abs(float(cur_center["x"]) - float(canon["last_center"]["x"]))
                if dy < 0.14 and dx < 0.30 and len(sig["identity_tags"]) < 2:
                    continue
            if not _signatures_match(canon["signature"], sig, allow_bare_match=allow_bare):
                continue
            tags_a = canon["signature"]["identity_tags"]
            tags_b = sig["identity_tags"]
            min_size = min(len(tags_a), len(tags_b))
            score = (len(tags_a & tags_b) / float(min_size)) if min_size > 0 else 0.5
            if score > best_score:
                best_score = score
                matched_name = canon["name"]

        if matched_name:
            entry["name"] = matched_name
            for canon in canonicals:
                if canon["name"] == matched_name:
                    canon["signature"]["identity_tags"] |= sig["identity_tags"]
                    canon["signature"]["hair_colors"] |= sig["hair_colors"]
                    canon["signature"]["eye_colors"] |= sig["eye_colors"]
                    if cur_center:
                        canon["last_center"] = cur_center
                    break
        else:
            new_name = f"character_{len(canonicals) + 1}"
            entry["name"] = new_name
            canonicals.append({
                "name": new_name,
                "signature": {
                    "gender": sig["gender"],
                    "hair_colors": set(sig["hair_colors"]),
                    "has_multicolor_hair": sig["has_multicolor_hair"],
                    "eye_colors": set(sig["eye_colors"]),
                    "identity_tags": set(sig["identity_tags"]),
                },
                "last_center": cur_center,
            })


def _center_spatial_hint(
    center: dict[str, float] | None,
    all_centers: list[dict[str, float] | None],
    *,
    horizontal_only: bool = False,
) -> str:
    """Convert an explicit NAI normalized center ``(x, y)`` into a short English spatial cue."""
    if not isinstance(center, dict):
        return ""
    valid = [c for c in all_centers if isinstance(c, dict)]
    if not valid:
        return ""
    if all(abs(float(c["x"]) - 0.5) < 0.04 and abs(float(c["y"]) - 0.5) < 0.04 for c in valid):
        return ""
    nx = float(center["x"])
    ny = float(center["y"])
    xs = [float(c["x"]) for c in valid]
    horiz = ""
    if len(valid) >= 2 and (max(xs) - min(xs)) >= 0.12:
        if nx <= 0.38 or (nx == min(xs) and nx < 0.5):
            horiz = "left"
        elif nx >= 0.62 or (nx == max(xs) and nx > 0.5):
            horiz = "right"
        elif len(valid) >= 3:
            horiz = "center"
    else:
        if nx < 0.38:
            horiz = "left"
        elif nx > 0.62:
            horiz = "right"
    vert = "" if horizontal_only else ("upper" if ny < 0.32 else ("lower" if ny > 0.70 else ""))
    if vert and horiz in {"left", "right"}:
        return f"in the {vert}-{horiz}"
    if horiz == "left":
        return "on the left"
    if horiz == "right":
        return "on the right"
    if horiz == "center":
        return "in the center"
    if vert:
        return f"in the {vert} area"
    return ""


def _resolve_mechanical_relations(
    char_entries: list[dict[str, Any]],
) -> list[str]:
    """Resolve NAI ``source#`` / ``target#`` / ``mutual#`` tags into deduplicated spatial clauses.

    Mutates ``char_entries[i]['caption']`` only to add the acting character's own verb/tag,
    and returns unique directional clauses to append into the owning panel or scene summary.
    """
    active = [entry for entry in char_entries if not entry.get("is_detail")]
    any_rel = any(entry.get("relations") for entry in active)
    if not any_rel:
        return []
    # Give each entry a unique slot key for describe_distinct_actors in case names repeat.
    slot_keys = [f"slot_{idx}" for idx in range(len(active))]
    distinct = describe_distinct_actors([
        {"name": slot_keys[idx], "instruction": entry["caption"]}
        for idx, entry in enumerate(active)
    ])

    by_action: dict[str, dict[str, list[int]]] = {}
    action_display: dict[str, str] = {}
    for idx, entry in enumerate(active):
        for role, action in entry.get("relations") or ():
            key = action.casefold()
            action_display.setdefault(key, action)
            by_action.setdefault(key, {"source": [], "target": [], "mutual": []})
            if role in by_action[key] and idx not in by_action[key][role]:
                by_action[key][role].append(idx)

    def _append_caption_tag(entry: dict[str, Any], tag: str) -> None:
        if not tag:
            return
        if tag.casefold() in entry["caption"].casefold():
            return
        entry["caption"] = join_moss_caption_parts((entry["caption"], tag))

    clauses: list[str] = []
    seen_clauses: set[str] = set()

    def _push_clause(clause: str) -> None:
        norm = clause.strip().casefold()
        if norm and norm not in seen_clauses:
            seen_clauses.add(norm)
            clauses.append(clause.strip())

    for key, groups in by_action.items():
        action = action_display[key]
        sources = groups["source"]
        targets = groups["target"]
        mutuals = groups["mutual"]
        for s_idx in sources:
            _append_caption_tag(active[s_idx], action)
        if sources and targets:
            for s_idx in sources:
                s_desc = distinct.get(slot_keys[s_idx], "one character")
                for t_idx in targets:
                    if t_idx == s_idx:
                        continue
                    if active[t_idx].get("name") and active[t_idx].get("name") == active[s_idx].get("name"):
                        continue
                    t_desc = distinct.get(slot_keys[t_idx], "the other character")
                    if s_desc.casefold() == t_desc.casefold():
                        continue
                    _push_clause(f"{s_desc} directs {action} toward {t_desc}")
        elif targets and not sources:
            for t_idx in targets:
                t_desc = distinct.get(slot_keys[t_idx], f"character {t_idx + 1}")
                _push_clause(f"{t_desc} receives {action}")
        if mutuals:
            for m_idx in mutuals:
                _append_caption_tag(active[m_idx], action)
            if len(mutuals) >= 2:
                descs = [
                    distinct.get(slot_keys[m_idx], f"character {m_idx + 1}")
                    for m_idx in mutuals
                ]
                joined_descs = (
                    f"{descs[0]} and {descs[1]}"
                    if len(descs) == 2
                    else f"{', '.join(descs[:-1])}, and {descs[-1]}"
                )
                _push_clause(f"{joined_descs} mutually engaged in {action}")
            else:
                _push_clause(f"mutual {action}")
    return clauses


def _append_english_clauses(base_text: str, clauses: list[str]) -> str:
    """Append relation/summary sentences cleanly without creating lowercase-after-period glitches."""
    cleaned_clauses = [str(c or "").strip() for c in clauses if str(c or "").strip()]
    if not cleaned_clauses:
        return str(base_text or "").strip()
    base = str(base_text or "").strip()
    formatted = [
        (clause[0].upper() + clause[1:] if clause and clause[0].islower() else clause).rstrip(".") + "."
        for clause in cleaned_clauses
    ]
    if not base:
        return " ".join(formatted)
    if base[-1] in ".!?":
        return f"{base} {' '.join(formatted)}"
    return join_moss_caption_parts((base, *cleaned_clauses))


def _mechanical_balloon_bbox(
    speaker_center: dict[str, float] | None,
    slot_index: int,
    width: int,
    height: int,
    *,
    spoken_text: str = "",
    panel_bbox: list[int] | None = None,
    used_boxes: list[list[int]] | None = None,
) -> list[int]:
    """Place an extracted NAI ``text:`` dialogue balloon inside its panel or speaker vertical band."""
    text_len = len(str(spoken_text or "").strip())
    if panel_bbox is not None and len(panel_bbox) == 4:
        py0, px0, py1, px1 = (int(v) for v in panel_bbox)
        pw = max(120, px1 - px0)
        ph = max(120, py1 - py0)
        pad_x = max(12, int(round(pw * 0.03)))
        pad_y = max(12, int(round(ph * 0.03)))
        usable_w = max(96, pw - 2 * pad_x)
        usable_h = max(84, ph - 2 * pad_y)
        w_ratio = 0.72 if pw < width * 0.60 else (0.38 if text_len <= 14 else (0.48 if text_len <= 28 else 0.56))
        bw = max(min(usable_w, 160), min(usable_w, int(round(pw * w_ratio))))
        max_bh = max(84, min(int(round(ph * 0.34)), int(round(bw * 0.56))))
        h_ratio = 0.22 if text_len <= 18 else 0.28
        bh = max(84, min(usable_h, max_bh, int(round(ph * h_ratio))))
        if isinstance(speaker_center, dict):
            sx = int(round((float(speaker_center["x"]) - 0.5) * width))
            # Shift slightly toward the open side within the panel when near an edge.
            x0 = max(px0 + pad_x, min(px1 - pad_x - bw, sx - bw // 2))
        elif slot_index % 2 == 0:
            x0 = max(px0 + pad_x, px1 - pad_x - bw)
        else:
            x0 = px0 + pad_x
        y0 = py0 + pad_y
        if used_boxes:
            for existing in used_boxes:
                if min(x0 + bw, existing[3]) > max(x0, existing[1]) and min(y0 + bh, existing[2]) > max(y0, existing[0]):
                    alt_x0 = px0 + pad_x if x0 > (px0 + px1) // 2 else max(px0 + pad_x, px1 - pad_x - bw)
                    if not (min(alt_x0 + bw, existing[3]) > max(alt_x0, existing[1]) and min(y0 + bh, existing[2]) > max(y0, existing[0])):
                        x0 = alt_x0
                    else:
                        y0 = min(py1 - pad_y - bh, existing[2] + 10)
        box = clamp_centered_bbox([y0, x0, y0 + bh, x0 + bw], width, height)
        if box is not None:
            return box
        return [py0 + pad_y, px0 + pad_x, min(py1, py0 + pad_y + bh), min(px1, px0 + pad_x + bw)]

    bw = max(160, int(round(width * (0.34 if text_len <= 18 else 0.42))))
    bh = max(92, min(int(round(bw * 0.54)), int(round(height * 0.14))))
    half_w, half_h = width // 2, height // 2
    anchor_x = float(speaker_center["x"]) if isinstance(speaker_center, dict) else (0.72 if slot_index % 2 == 0 else 0.28)
    cx = int(round((anchor_x - 0.5) * width))
    x0 = max(-half_w + 16, min(half_w - bw - 16, cx - bw // 2))
    if isinstance(speaker_center, dict):
        # Anchor near the speaker's actual vertical zone instead of hardcoding the page top.
        anchor_y = max(0.05, min(0.84, float(speaker_center["y"]) - 0.18))
        y0 = int(round((anchor_y - 0.5) * height))
        y0 = max(-half_h + 20, min(half_h - bh - 16, y0))
    else:
        y0 = -half_h + 20 + (slot_index * (bh + 16))
        y0 = min(half_h - bh - 16, y0)
    if used_boxes:
        for existing in used_boxes:
            if min(x0 + bw, existing[3]) > max(x0, existing[1]) and min(y0 + bh, existing[2]) > max(y0, existing[0]):
                y0 = min(half_h - bh - 16, existing[2] + 14)
    return clamp_centered_bbox([y0, x0, y0 + bh, x0 + bw], width, height) or [-half_h + 20, -bw // 2, -half_h + 20 + bh, bw // 2]


def _split_english_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [part.strip() for part in parts if part.strip()]


def _parse_manga_base_caption(
    raw_base: str,
    cleaned_base: str,
) -> dict[str, Any]:
    """Parse leading setting tags, page overview, explicit labeled panels, and trailing setting prose."""
    raw_lines = [line.strip() for line in str(raw_base or "").splitlines() if line.strip()]
    setting_tag_lines: list[str] = []
    prose_lines: list[str] = []

    if len(raw_lines) >= 2:
        for idx, line in enumerate(raw_lines):
            cleaned_line, _, _ = _clean_nai_text_mechanical(
                line, family="moss", strip_boilerplate=True, extract_directives=True,
            )
            if not cleaned_line:
                continue
            frags = _split_plain_fragments(cleaned_line)
            looks_like_tag_line = (
                idx == 0
                and len(frags) >= 2
                and all(len(f.split()) <= 5 and not f.endswith(".") for f in frags)
            )
            if looks_like_tag_line:
                stripped = _strip_person_count_tags(cleaned_line)
                if stripped:
                    setting_tag_lines.append(stripped)
            else:
                prose_lines.append(cleaned_line)
    else:
        # Single-line base caption: separate leading short tags from trailing prose sentences.
        frags = _split_plain_fragments(cleaned_base)
        lead_tags: list[str] = []
        rest_frags: list[str] = []
        in_prose = False
        for frag in frags:
            if not in_prose and len(frag.split()) <= 5 and not frag.endswith(".") and ":" not in frag:
                lead_tags.append(frag)
            else:
                in_prose = True
                rest_frags.append(frag)
        if lead_tags and rest_frags:
            stripped = _strip_person_count_tags(", ".join(lead_tags))
            if stripped:
                setting_tag_lines.append(stripped)
            prose_lines.append(", ".join(rest_frags))
        elif cleaned_base:
            prose_lines.append(_strip_person_count_tags(cleaned_base) if not re.search(r"[.!?]", cleaned_base) else cleaned_base)

    setting_tags = ", ".join(part for part in setting_tag_lines if part).strip()
    prose_text = " ".join(part for part in prose_lines if part).strip()
    matches = list(_PANEL_CLAUSE_HEADER_RE.finditer(prose_text)) if prose_text else []

    panels: list[dict[str, Any]] = []
    page_overview = ""
    setting_prose = ""
    if 2 <= len(matches) <= 5:
        page_overview = prose_text[:matches[0].start()].strip()
        for idx, match in enumerate(matches):
            header = re.sub(r"\s+", " ", match.group("header")).strip()
            body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(prose_text)
            body = prose_text[match.end():body_end].strip()
            if idx == len(matches) - 1:
                sents = _split_english_sentences(body)
                if len(sents) >= 2:
                    setting_prose = sents[-1]
                    body = " ".join(sents[:-1]).strip()
            panels.append({
                "header": header,
                "instruction": body,
            })
    else:
        page_overview = prose_text

    return {
        "setting_tags": setting_tags,
        "page_overview": page_overview,
        "panels": panels,
        "setting_prose": setting_prose,
        "prose_sentences": _split_english_sentences(prose_text),
    }


def _content_word_set(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z'-]{2,}", str(text or "").lower())
    out: set[str] = set()
    for word in words:
        w = word.strip("'-")
        if len(w) < 3 or w in _STOPWORDS:
            continue
        out.add(w)
        # Include simple stem for plural / -ing / -ed matching (e.g. follows <-> following, nods <-> nod).
        if w.endswith("ing") and len(w) > 5:
            out.add(w[:-3])
        elif w.endswith("ed") and len(w) > 4:
            out.add(w[:-2])
        elif w.endswith("s") and len(w) > 4:
            out.add(w[:-1])
    return out


def _panel_descriptor_flags(panel: dict[str, Any]) -> dict[str, Any]:
    header_low = str(panel.get("header") or "").lower()
    body_low = str(panel.get("instruction") or "").lower()
    combined = f"{header_low} {body_low}"
    is_inset = bool(re.search(r"\b(?:inset|cut-in)\b", header_low)) and not bool(
        re.search(r"\b(?:dominant|wide\s+panel|broad|large)\b", header_low)
    )
    is_closeup = bool(re.search(r"\b(?:close-up|closeup|portrait|profile|face|eyes|inset|cut-in)\b", header_low)) or bool(
        re.search(r"\b(?:close-up|close\s+shot|profile|face\s+lifted|eyes\s+wide|brow\s+knits|narrowed\s+eyes|hands\s+tilt)\b", body_low)
    )
    is_wide = bool(re.search(r"\b(?:wide|broad|dominant|large|establishing|band|banner|crowd|two\s+horses|two-shot)\b", combined))
    is_detail_panel = bool(
        re.search(r"\b(?:hands?\s+tilt|hand-focus|hand\s+focus|wooden\s+box|pill\s+box|petals|sword\s+hilt|sheath)\b", body_low)
        and not re.search(r"\b(?:face|eyes|profile|smile|frown|stare|gaze|brow|lips|mouth)\b", body_low)
    )
    is_group_panel = bool(
        re.search(r"\b(?:two\s+horses|two\s+travelers|both\s+riders|both\s+peering|while\s+|between\s+the|steps\s+half\s+between|confronts|mounts\s+the|guards|crowd|pair)\b", body_low)
    )
    is_speaking = bool(_SPEAKING_PANEL_CUE_RE.search(combined))
    return {
        "is_inset": is_inset,
        "is_closeup": is_closeup,
        "is_wide": is_wide,
        "is_detail_panel": is_detail_panel,
        "is_group_panel": is_group_panel,
        "is_speaking": is_speaking,
        "words": _content_word_set(combined),
    }


def _char_panel_affinity(entry: dict[str, Any], panel: dict[str, Any], pflags: dict[str, Any]) -> float:
    caption = str(entry.get("caption") or "")
    cap_low = caption.lower()
    score = 0.0

    if entry.get("is_detail"):
        if pflags["is_detail_panel"] or "hand" in pflags["words"]:
            score += 9.0
        elif pflags["is_inset"] or pflags["is_closeup"]:
            score += 3.0
        else:
            score -= 5.0
    else:
        if pflags["is_detail_panel"]:
            score -= 5.0
        is_portrait = bool(re.search(r"\b(?:portrait|close-up|face|headshot)\b", cap_low))
        if is_portrait:
            if pflags["is_closeup"] or pflags["is_inset"]:
                score += 4.5
            elif pflags["is_wide"] and not pflags["is_closeup"]:
                score -= 2.5
        elif pflags["is_wide"] and not pflags["is_inset"]:
            score += 1.2

    if entry.get("dialogues") and pflags["is_speaking"]:
        score += 3.5

    # Gender & visual role cues between character and panel prose.
    sig = entry.get("signature") or {}
    gender = sig.get("gender", "")
    body_low = str(panel.get("instruction") or "").lower()
    if gender == "female":
        if re.search(r"\b(?:woman|girl|swordswoman|her|she|lady|leader)\b", body_low):
            score += 1.8
        elif re.search(r"\b(?:man|boy|scribe|secretary|inspector|official|almsgiver|his|he)\b", body_low):
            score -= 2.2
    elif gender == "male":
        if re.search(r"\b(?:man|boy|scribe|secretary|inspector|official|almsgiver|his|he|youth)\b", body_low):
            score += 1.8
        elif re.search(r"\b(?:woman|girl|swordswoman|her|she)\b", body_low):
            score -= 2.2

    # Lexical overlap on distinctive nouns/adjectives/verbs (colors, garments, props, actions).
    char_words = _content_word_set(caption)
    for _role, action in entry.get("relations") or ():
        char_words |= _content_word_set(action)
    if "squatting" in cap_low and "crouch" in body_low:
        score += 2.5
    if "reins" in cap_low and ("horse" in body_low or "reins" in body_low):
        score += 1.8
    overlap = char_words & pflags["words"]
    score += min(9.0, len(overlap) * 1.6)
    return score


def _align_characters_to_panels(
    char_entries: list[dict[str, Any]],
    panels: list[dict[str, Any]],
) -> list[list[int]]:
    """Monotonically align ``char_entries`` onto ``panels`` via contiguous-slice DP.

    Enforces that the same canonical character identity never appears twice inside one panel.
    """
    p_count = len(panels)
    c_count = len(char_entries)
    if p_count == 0:
        return []
    if c_count == 0:
        return [[] for _ in range(p_count)]

    pflags_list = [_panel_descriptor_flags(panel) for panel in panels]
    aff = [
        [_char_panel_affinity(char_entries[ci], panels[pi], pflags_list[pi]) for pi in range(p_count)]
        for ci in range(c_count)
    ]

    def slice_score(pi: int, start: int, end: int) -> float | None:
        # Hard constraint: distinct non-detail canonical names within a single panel.
        seen_names: set[str] = set()
        total = 0.0
        for ci in range(start, end):
            if not char_entries[ci].get("is_detail"):
                name = char_entries[ci].get("name", "")
                if name:
                    if name in seen_names:
                        return None
                    seen_names.add(name)
            total += aff[ci][pi]
        count = end - start
        pf = pflags_list[pi]
        if count == 0:
            return -1.0 if pf["is_detail_panel"] else -6.5
        if pf["is_closeup"] and not pf["is_group_panel"] and not pf["is_wide"]:
            total += 2.2 if count == 1 else -3.0 * (count - 1)
        elif pf["is_group_panel"]:
            total += 2.0 if count >= 2 else -1.2
        elif count == 1:
            total += 0.5
        return total

    neg_inf = float("-inf")
    dp: list[list[float]] = [[neg_inf] * (c_count + 1) for _ in range(p_count + 1)]
    parent: list[list[int]] = [[-1] * (c_count + 1) for _ in range(p_count + 1)]
    dp[0][0] = 0.0

    for pi in range(1, p_count + 1):
        for end in range(0, c_count + 1):
            best_val = neg_inf
            best_start = -1
            for start in range(0, end + 1):
                if dp[pi - 1][start] == neg_inf:
                    continue
                sc = slice_score(pi - 1, start, end)
                if sc is None:
                    continue
                cand = dp[pi - 1][start] + sc
                if cand > best_val:
                    best_val = cand
                    best_start = start
            dp[pi][end] = best_val
            parent[pi][end] = best_start

    if dp[p_count][c_count] == neg_inf:
        # Fallback: split evenly while respecting duplicate-name boundaries.
        groups: list[list[int]] = [[] for _ in range(p_count)]
        cur_p = 0
        seen: set[str] = set()
        for ci, entry in enumerate(char_entries):
            name = entry.get("name", "")
            if name and name in seen and cur_p + 1 < p_count:
                cur_p += 1
                seen.clear()
            groups[cur_p].append(ci)
            if name:
                seen.add(name)
        return groups

    groups = [[] for _ in range(p_count)]
    cur_end = c_count
    for pi in range(p_count, 0, -1):
        start = parent[pi][cur_end]
        groups[pi - 1] = list(range(start, cur_end))
        cur_end = start
    return groups


def _cluster_panels_from_2d_centers(
    char_entries: list[dict[str, Any]],
    base_info: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[list[int]], str]:
    """Cluster characters into 2-5 spatial panels when genuine 2D Y-separated centers exist."""
    indexed = [
        (idx, entry)
        for idx, entry in enumerate(char_entries)
        if isinstance(entry.get("center"), dict)
    ]
    if len(indexed) < 2:
        return [], [], "touching"

    by_y = sorted(indexed, key=lambda pair: (float(pair[1]["center"]["y"]), float(pair[1]["center"]["x"])))
    rows: list[list[tuple[int, dict[str, Any]]]] = [[by_y[0]]]
    for pair in by_y[1:]:
        prev_y = sum(float(item[1]["center"]["y"]) for item in rows[-1]) / len(rows[-1])
        if float(pair[1]["center"]["y"]) - prev_y >= 0.18:
            rows.append([pair])
        else:
            rows[-1].append(pair)
    if len(rows) < 2:
        return [], [], "touching"

    overview_low = str(base_info.get("page_overview") or "").lower()
    allow_lower_split = bool(_LOWER_SPLIT_CUE_RE.search(overview_low))
    allow_upper_split = bool(re.search(r"\b(?:upper[- ]left\s+panel|upper[- ]right\s+panel|top[- ]left\s+panel|top[- ]right\s+panel)\b", overview_low))
    panels: list[dict[str, Any]] = []
    groups: list[list[int]] = []

    for row_idx, row in enumerate(rows):
        row_sorted = sorted(row, key=lambda pair: float(pair[1]["center"]["x"]))
        names = [item[1].get("name", "") for item in row_sorted if not item[1].get("is_detail") and item[1].get("name")]
        has_dup_in_row = len(names) != len(set(names))
        xs = [float(item[1]["center"]["x"]) for item in row_sorted]
        x_spread = max(xs) - min(xs) if len(xs) >= 2 else 0.0
        all_portrait = all(
            bool(re.search(r"\b(?:portrait|close-up)\b", str(item[1].get("caption") or ""), re.IGNORECASE))
            for item in row_sorted
        )
        row_split_allowed = allow_upper_split if row_idx == 0 else allow_lower_split
        should_split_x = len(row_sorted) >= 2 and (
            has_dup_in_row
            or (x_spread >= 0.30 and (row_split_allowed or (row_idx > 0 and all_portrait)))
        )
        tier_label = "Upper" if row_idx == 0 else ("Lower" if row_idx == len(rows) - 1 else "Middle")
        if should_split_x:
            # Split at the largest horizontal gap.
            best_gap = -1.0
            split_at = 1
            for k in range(1, len(row_sorted)):
                gap = xs[k] - xs[k - 1]
                if gap > best_gap:
                    best_gap = gap
                    split_at = k
            left_group = [pair[0] for pair in row_sorted[:split_at]]
            right_group = [pair[0] for pair in row_sorted[split_at:]]
            panels.append({"header": f"{tier_label}-left panel", "instruction": "", "row": row_idx, "col": "left"})
            groups.append(left_group)
            panels.append({"header": f"{tier_label}-right panel", "instruction": "", "row": row_idx, "col": "right"})
            groups.append(right_group)
        else:
            panels.append({"header": f"{tier_label} wide panel", "instruction": "", "row": row_idx, "col": "full"})
            groups.append([pair[0] for pair in row_sorted])

    if not (2 <= len(panels) <= 5):
        return [], [], "touching"

    # Map shot sentences from base_caption onto clustered panels when sentence count matches.
    sents = list(base_info.get("prose_sentences") or [])
    p_count = len(panels)
    if len(sents) == p_count + 2:
        base_info["page_overview"] = sents[0]
        base_info["setting_prose"] = sents[-1]
        for idx in range(p_count):
            panels[idx]["instruction"] = sents[idx + 1]
    elif len(sents) == p_count + 1:
        base_info["page_overview"] = sents[0]
        for idx in range(p_count):
            panels[idx]["instruction"] = sents[idx + 1]

    return panels, groups, "touching"


def _compute_mechanical_panel_geometry(
    panels: list[dict[str, Any]],
    base_info: dict[str, Any],
    width: int,
    height: int,
) -> tuple[list[dict[str, Any]], str, str, str]:
    """Compute clean MOSS centered yxyx panel bboxes, shapes, and page flow/boundaries."""
    p_count = len(panels)
    half_w, half_h = width // 2, height // 2
    pad_x = max(16, int(round(width * 0.025)))
    pad_y = max(16, int(round(height * 0.02)))
    overview_low = str(base_info.get("page_overview") or "").lower()
    headers_low = [str(p.get("header") or "").lower() for p in panels]
    flags = [_panel_descriptor_flags(p) for p in panels]

    def _y_px(norm_y: float) -> int:
        return max(-half_h, min(half_h, int(round((norm_y - 0.5) * height))))

    def _x_px(norm_x: float) -> int:
        return max(-half_w, min(half_w, int(round((norm_x - 0.5) * width))))

    # Detect layered composition (one dominant/wide/central/low panel + 1-2 floating insets).
    inset_indices = [i for i, fl in enumerate(flags) if fl["is_inset"]]
    non_inset_indices = [i for i in range(p_count) if i not in inset_indices]
    is_layered_2 = (
        p_count == 2
        and len(inset_indices) == 1
        and (
            bool(re.search(r"\b(?:dominant|wide|broad|central|low|lower|large)\b", headers_low[non_inset_indices[0]]))
            or "inset" in overview_low
        )
    )
    is_layered_3 = (
        p_count == 3
        and len(inset_indices) >= 1
        and any(re.search(r"\b(?:large\s+central|dominant\s+central|background)\b", h) for h in headers_low)
    )

    if is_layered_2:
        main_i = non_inset_indices[0]
        inset_i = inset_indices[0]
        inset_hdr = headers_low[inset_i]
        main_hdr = headers_low[main_i]
        out = [{} for _ in range(p_count)]
        out[main_i] = {
            "bbox": [-half_h, -half_w, half_h, half_w],
            "shape": "borderless",
            "camera_distance": "wide" if flags[main_i]["is_wide"] else "medium",
        }
        # Place the inset in the described upper or lower quadrant so it never covers the main focus.
        inset_upper = (
            "upper" in inset_hdr or "top" in inset_hdr
            or "low" in main_hdr or "lower" in main_hdr
            or "central" in main_hdr
        )
        inset_left = "left" in inset_hdr or ("central" in main_hdr and "right" not in inset_hdr)
        if inset_upper:
            iy0 = -half_h + pad_y
            iy1 = _y_px(0.36)
        else:
            iy0 = _y_px(0.64)
            iy1 = half_h - pad_y
        if inset_left:
            ix0 = -half_w + pad_x
            ix1 = _x_px(0.58)
        else:
            ix0 = _x_px(0.42)
            ix1 = half_w - pad_x
        out[inset_i] = {
            "bbox": [iy0, ix0, iy1, ix1],
            "shape": "inset",
            "camera_distance": "close_up" if flags[inset_i]["is_closeup"] else "medium",
        }
        return out, "overlapping", "layered", "dominant_panel"

    if is_layered_3:
        main_i = next(
            (i for i, h in enumerate(headers_low) if re.search(r"\b(?:large\s+central|dominant|background)\b", h)),
            non_inset_indices[0] if non_inset_indices else 0,
        )
        out = [{} for _ in range(p_count)]
        out[main_i] = {
            "bbox": [-half_h, -half_w, half_h, half_w],
            "shape": "borderless",
            "camera_distance": "medium",
        }
        other_indices = [i for i in range(p_count) if i != main_i]
        for slot_i, pi in enumerate(other_indices):
            hdr = headers_low[pi]
            if "upper" in hdr or "top" in hdr or (slot_i == 0 and "lower" not in hdr):
                iy0, iy1 = -half_h + pad_y, _y_px(0.42 if "tall" in hdr else 0.34)
            else:
                iy0, iy1 = _y_px(0.62 if "tall" not in hdr else 0.56), half_h - pad_y
            if "right" in hdr or (slot_i == 0 and "left" not in hdr):
                ix0, ix1 = _x_px(0.54), half_w - pad_x
            else:
                ix0, ix1 = -half_w + pad_x, _x_px(0.46)
            out[pi] = {
                "bbox": [iy0, ix0, iy1, ix1],
                "shape": "inset",
                "camera_distance": "close_up" if flags[pi]["is_closeup"] else "medium",
            }
        return out, "overlapping", "layered", "dominant_panel"

    # Explicit row/col structure from 2D clustering or 3-panel top + 2-bottom split.
    has_row_col = all("row" in p and "col" in p for p in panels)
    lower_pair_3 = (
        not has_row_col
        and p_count == 3
        and ("upper" in headers_low[0] or "top" in headers_low[0])
        and bool(_LOWER_SPLIT_CUE_RE.search(overview_low))
    )
    if lower_pair_3:
        y_split = _y_px(0.46)
        return [
            {"bbox": [-half_h, -half_w, y_split, half_w], "shape": "wide", "camera_distance": "wide" if flags[0]["is_wide"] else "medium"},
            {"bbox": [y_split, -half_w, half_h, 0], "shape": "regular", "camera_distance": "close_up" if flags[1]["is_closeup"] else "medium"},
            {"bbox": [y_split, 0, half_h, half_w], "shape": "regular", "camera_distance": "close_up" if flags[2]["is_closeup"] else "medium"},
        ], "touching", "diagonal", "asymmetric"

    if has_row_col:
        row_ids = sorted({int(p["row"]) for p in panels})
        row_count = len(row_ids)
        row_weights = []
        for r in row_ids:
            row_panels = [p for p in panels if int(p["row"]) == r]
            row_weights.append(1.15 if len(row_panels) > 1 else 1.0)
        total_w = sum(row_weights) or 1.0
        y_edges = [-half_h]
        acc = 0.0
        for r_idx, rw in enumerate(row_weights[:-1]):
            acc += rw / total_w
            y_edges.append(_y_px(acc))
        y_edges.append(half_h)

        out = [{} for _ in range(p_count)]
        for r_pos, r_id in enumerate(row_ids):
            ry0, ry1 = y_edges[r_pos], y_edges[r_pos + 1]
            r_indices = [i for i, p in enumerate(panels) if int(p["row"]) == r_id]
            if len(r_indices) == 1:
                pi = r_indices[0]
                out[pi] = {
                    "bbox": [ry0, -half_w, ry1, half_w],
                    "shape": "wide",
                    "camera_distance": "wide" if flags[pi]["is_wide"] else ("close_up" if flags[pi]["is_closeup"] else "medium"),
                }
            else:
                cols = len(r_indices)
                x_edges = [-half_w] + [_x_px((c + 1) / cols) for c in range(cols - 1)] + [half_w]
                for c_pos, pi in enumerate(r_indices):
                    out[pi] = {
                        "bbox": [ry0, x_edges[c_pos], ry1, x_edges[c_pos + 1]],
                        "shape": "regular",
                        "camera_distance": "close_up" if flags[pi]["is_closeup"] else "medium",
                    }
        hierarchy = "asymmetric" if any(len([p for p in panels if int(p["row"]) == r]) > 1 for r in row_ids) else "balanced"
        return out, "touching", "linear", hierarchy

    # Default clean touching vertical stack with descriptor-weighted heights.
    weights: list[float] = []
    for i, hdr in enumerate(headers_low):
        if re.search(r"\b(?:dominant|large|huge|broad)\b", hdr):
            weights.append(1.32)
        elif re.search(r"\b(?:small|narrow|inset|thin)\b", hdr):
            weights.append(0.76)
        elif re.search(r"\b(?:wide|band|banner)\b", hdr):
            weights.append(1.08)
        else:
            weights.append(1.0)
    total_w = sum(weights) or 1.0
    y_edges = [-half_h]
    acc = 0.0
    for w_val in weights[:-1]:
        acc += w_val / total_w
        y_edges.append(_y_px(acc))
    y_edges.append(half_h)

    out = []
    for i in range(p_count):
        cam = (
            "extreme_close_up"
            if flags[i]["is_detail_panel"]
            else "close_up"
            if flags[i]["is_closeup"]
            else "wide"
            if flags[i]["is_wide"]
            else "medium"
        )
        out.append({
            "bbox": [y_edges[i], -half_w, y_edges[i + 1], half_w],
            "shape": "wide",
            "camera_distance": cam,
        })
    hierarchy = "dominant_panel" if max(weights) >= 1.25 else ("asymmetric" if max(weights) - min(weights) >= 0.2 else "balanced")
    return out, "touching", "linear", hierarchy


def _build_mechanical_manga_layout(
    *,
    raw_base: str,
    cleaned_base: str,
    base_rel_tags: list[str],
    base_dialogues: list[dict[str, str]],
    char_entries: list[dict[str, Any]],
    center_regime: str,
    width: int,
    height: int,
) -> dict[str, Any] | None:
    """Build a native MOSS DETAIL-MANGA layout mechanically from labeled panels or 2D coords."""
    base_info = _parse_manga_base_caption(raw_base, cleaned_base)
    panels = list(base_info["panels"])
    groups: list[list[int]] = []

    if 2 <= len(panels) <= 5:
        groups = _align_characters_to_panels(char_entries, panels)
    elif center_regime == "real_2d":
        panels, groups, _ = _cluster_panels_from_2d_centers(char_entries, base_info)

    if not (2 <= len(panels) <= 5) or len(groups) != len(panels):
        return None

    geoms, boundaries, flow, hierarchy = _compute_mechanical_panel_geometry(
        panels, base_info, width, height,
    )
    page_setting = join_moss_caption_parts((base_info["setting_tags"], base_info["setting_prose"], *base_rel_tags))
    page_instruction = str(base_info["page_overview"] or "").strip()
    if boundaries == "overlapping" and page_instruction:
        if "background" not in page_instruction.lower() and "superimposed" not in page_instruction.lower():
            page_instruction = (
                "One continuous full-canvas scene forms the background; smaller framed scenes are superimposed on it. "
                + page_instruction
            )

    plan_panels: list[dict[str, Any]] = []
    for p_idx, (panel_spec, char_indices, geom) in enumerate(zip(panels, groups, geoms)):
        panel_entries = [char_entries[ci] for ci in char_indices]
        actor_entries = [e for e in panel_entries if not e.get("is_detail")]
        detail_entries = [e for e in panel_entries if e.get("is_detail")]

        # Resolve source#/target#/mutual# strictly within this panel's actors!
        panel_rel_clauses = _resolve_mechanical_relations(actor_entries)

        panel_instruction = str(panel_spec.get("instruction") or "").strip()
        for detail in detail_entries:
            detail_cap = re.sub(r"^(?:male|female|1boy|1girl)\s*,\s*", "", str(detail.get("caption") or "").strip(), flags=re.IGNORECASE)
            if detail_cap:
                panel_instruction = _append_english_clauses(panel_instruction, [detail_cap])
        if panel_rel_clauses:
            panel_instruction = _append_english_clauses(panel_instruction, panel_rel_clauses)
        if not panel_instruction:
            header = str(panel_spec.get("header") or "").strip()
            panel_instruction = header or f"Manga panel {p_idx + 1}"

        panel_actors: list[dict[str, Any]] = []
        panel_centers = [e["center"] for e in actor_entries if center_regime == "real_2d"]
        for entry in actor_entries:
            cap = str(entry.get("caption") or "").strip()
            if center_regime == "real_2d" and len(actor_entries) >= 2:
                hint = _center_spatial_hint(entry.get("center"), panel_centers, horizontal_only=True)
                if hint and hint.casefold() not in cap.casefold():
                    cap = join_moss_caption_parts((cap, hint))
            if cap and entry.get("name"):
                panel_actors.append({
                    "name": entry["name"],
                    "instruction": cap,
                })

        panel_dialogues: list[dict[str, Any]] = []
        used_balloon_boxes: list[list[int]] = []
        if p_idx == 0:
            for dlg in base_dialogues:
                bbox = _mechanical_balloon_bbox(
                    None,
                    len(panel_dialogues),
                    width,
                    height,
                    spoken_text=dlg["text"],
                    panel_bbox=geom["bbox"],
                    used_boxes=used_balloon_boxes,
                )
                used_balloon_boxes.append(bbox)
                panel_dialogues.append({
                    "speaker": "",
                    "text": dlg["text"],
                    "balloon": dlg.get("balloon") or "oval",
                    "tail": "none",
                    "bbox": bbox,
                })
        for entry in actor_entries:
            for dlg in entry.get("dialogues") or ():
                spk_center = entry.get("center") if center_regime == "real_2d" else None
                bbox = _mechanical_balloon_bbox(
                    spk_center,
                    len(panel_dialogues),
                    width,
                    height,
                    spoken_text=dlg["text"],
                    panel_bbox=geom["bbox"],
                    used_boxes=used_balloon_boxes,
                )
                used_balloon_boxes.append(bbox)
                balloon_kind = dlg.get("balloon") or "oval"
                panel_dialogues.append({
                    "speaker": entry.get("name") or "",
                    "text": dlg["text"],
                    "balloon": balloon_kind,
                    "tail": "none" if balloon_kind == "narration" else "down",
                    "bbox": bbox,
                })

        panel_obj: dict[str, Any] = {
            "panelId": f"p{p_idx + 1}",
            "shape": geom["shape"],
            "camera_distance": geom["camera_distance"],
            "camera_angle": "eye_level",
            "focus": "shallow_focus" if geom["camera_distance"] in {"close_up", "extreme_close_up"} else "deep_focus",
            "instruction": panel_instruction,
            "bbox": geom["bbox"],
        }
        if detail_entries and not panel_actors:
            panel_obj["actor_binding"] = "independent"
        elif panel_actors:
            panel_obj["actors"] = panel_actors
        if panel_dialogues:
            panel_obj["dialogue"] = panel_dialogues
        plan_panels.append(panel_obj)

    plan = {
        "image_size": {"width": width, "height": height},
        "page": {
            "caption": page_setting,
            "instruction": page_instruction,
            "hierarchy": hierarchy,
            "flow": flow,
            "boundaries": boundaries,
        },
        "panels": plan_panels,
    }
    try:
        return _flatten_moss_manga_plan(plan, width, height, natural=True)
    except Exception as exc:
        print(f"[NAI_COMPAT] 기계적 만화 패널 조립 폴백: {exc}")
        return None


def _build_anima_regions(
    char_entries: list[dict[str, Any]],
    *,
    use_coords: bool,
    width: int,
    height: int,
    allow_auto_split: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Build normalized ANIMA regional boxes from coordinates or evenly tiled strips."""
    chosen = char_entries[:3]
    if not chosen:
        return [], None
    coord_chars = [ch for ch in chosen if isinstance(ch.get("center"), dict)] if use_coords else []
    regions: list[dict[str, Any]] = []
    if coord_chars:
        n = len(chosen)
        rw = round(0.58 if n == 1 else max(0.28, min(0.46, 0.90 / n)), 4)
        rh = 0.80
        known_xs = [float(ch["center"]["x"]) for ch in coord_chars]
        missing_indices = [
            idx for idx, ch in enumerate(chosen)
            if not isinstance(ch.get("center"), dict)
        ]
        fallback_xs: dict[int, float] = {}
        if missing_indices:
            if len(missing_indices) == 1 and len(known_xs) == 1:
                fallback_xs[missing_indices[0]] = round(max(0.18, min(0.82, 1.0 - known_xs[0])), 4)
            else:
                step = 0.70 / max(1, n - 1) if n > 1 else 0.0
                for idx in missing_indices:
                    fallback_xs[idx] = round(0.15 + idx * step, 4) if n > 1 else 0.5
        for idx, ch in enumerate(chosen):
            center = ch.get("center")
            if isinstance(center, dict):
                nx = float(center["x"])
                ny = float(center["y"])
            else:
                nx = fallback_xs.get(idx, 0.5)
                ny = 0.5
            rx = round(max(0.0, min(1.0 - rw, nx - rw / 2)), 4)
            ry = round(max(0.0, min(1.0 - rh, ny - rh / 2)), 4)
            regions.append({
                "name": ch["name"],
                "character_prompt": ch["caption"],
                "x": rx,
                "y": ry,
                "width": rw,
                "height": rh,
            })
    elif allow_auto_split:
        n = len(chosen)
        if n == 1:
            regions.append({
                "name": chosen[0]["name"],
                "character_prompt": chosen[0]["caption"],
                "x": 0.18,
                "y": 0.08,
                "width": 0.64,
                "height": 0.84,
            })
        else:
            rw = round(0.54 if n == 2 else 0.38, 4)
            rh = 0.84
            ry = 0.08
            step = (1.0 - rw) / max(1, n - 1)
            for idx, ch in enumerate(chosen):
                rx = round(min(1.0 - rw, idx * step), 4)
                regions.append({
                    "name": ch["name"],
                    "character_prompt": ch["caption"],
                    "x": rx,
                    "y": ry,
                    "width": rw,
                    "height": rh,
                })
    if not regions:
        return [], None
    return regions, None


def _mechanical_nai_conversion(
    parsed_request: dict[str, Any],
    *,
    family: str,
    output_mode: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Deterministically convert a NovelAI prompt to MOSS or ANIMA without calling an LLM."""
    base_caption = str(parsed_request.get("base_caption") or "").strip()
    prestructured = _try_extract_prestructured(
        base_caption, family=family, output_mode=output_mode, width=width, height=height
    )
    if prestructured is not None:
        return prestructured

    raw_characters = [
        ch for ch in (parsed_request.get("characters") or [])
        if isinstance(ch, dict) and str(ch.get("caption") or "").strip()
    ]
    use_coords = bool(parsed_request.get("use_coords"))

    cleaned_base, base_relations, base_dialogues = _clean_nai_text_mechanical(
        base_caption, family=family, strip_boilerplate=True,
    )
    char_entries: list[dict[str, Any]] = []
    for idx, ch in enumerate(raw_characters):
        cleaned_char, char_relations, char_dialogues = _clean_nai_text_mechanical(
            str(ch["caption"]), family=family, strip_boilerplate=True,
        )
        name = str(ch.get("name") or f"character_{idx + 1}").strip() or f"character_{idx + 1}"
        center = ch.get("center") if use_coords and isinstance(ch.get("center"), dict) else None
        if not cleaned_char and not char_relations and not char_dialogues:
            continue
        char_entries.append({
            "name": name,
            "caption": cleaned_char,
            "center": center,
            "relations": char_relations,
            "dialogues": char_dialogues,
        })

    base_rel_tags = [action for _role, action in base_relations]

    if family == "moss":
        center_regime = _classify_character_centers(char_entries) if use_coords else "none"
        _dedupe_character_identities(
            char_entries,
            base_caption=base_caption,
            center_regime=center_regime,
        )

        # In MOSS manga mode, construct a full layered/divided DETAIL-MANGA page
        # whenever explicit panel headers or genuine 2D panel coordinates exist.
        if output_mode == "manga":
            manga_layout = _build_mechanical_manga_layout(
                raw_base=base_caption,
                cleaned_base=cleaned_base,
                base_rel_tags=base_rel_tags,
                base_dialogues=base_dialogues,
                char_entries=char_entries,
                center_regime=center_regime,
                width=width,
                height=height,
            )
            if manga_layout is not None:
                return manga_layout

        # Single-scene MOSS general mode OR unstructured multi-panel fallback.
        non_detail = [entry for entry in char_entries if not entry.get("is_detail")]
        has_repeated_identity = (
            len({e["name"] for e in non_detail if e.get("name")}) < len(non_detail)
        )
        is_multi_panel_prompt = (
            output_mode == "manga"
            or has_repeated_identity
            or bool(_MULTI_PANEL_CUE_RE.search(base_caption))
        )
        allow_spatial_hints = (
            use_coords
            and center_regime != "none"
            and not (is_multi_panel_prompt and center_regime in {"synthetic_1d", "flat_y"})
        )

        relation_clauses = _resolve_mechanical_relations(char_entries)
        all_centers = [entry["center"] for entry in non_detail]
        items: list[dict[str, Any]] = []
        used_balloon_boxes: list[list[int]] = []

        for entry in char_entries:
            caption = entry["caption"]
            if entry.get("is_detail"):
                detail_caption = re.sub(r"^(?:male|female|1boy|1girl)\s*,\s*", "", caption, flags=re.IGNORECASE).strip()
                if detail_caption:
                    items.append({
                        "label": "object",
                        "caption": detail_caption,
                    })
                continue
            if allow_spatial_hints:
                hint = _center_spatial_hint(entry["center"], all_centers)
                if hint and hint.casefold() not in caption.casefold():
                    caption = join_moss_caption_parts((caption, hint))
            if not caption:
                continue
            # Character bboxes are intentionally omitted so MOSS's 1-Pass
            # attention routing handles occlusion-aware placement and SnapRef.
            entry["_moss_item_index"] = len(items)
            items.append({
                "label": "character",
                "name": entry["name"],
                "caption": caption,
            })

        # Emit extracted speech balloons with speaker visual identity and
        # dialogue_meta (including exact speaker_item_index) so MOSS's 1-step
        # attention scout can place each balloon next to its real speaker
        # occurrence even when pre-generation panel coordinates were absent.
        visible_char_names: list[str] = []
        seen_visible: set[str] = set()
        for it in items:
            if it.get("label") == "character" and it.get("name"):
                vk = str(it["name"]).casefold()
                if vk not in seen_visible:
                    seen_visible.add(vk)
                    visible_char_names.append(str(it["name"]))
        full_panel_bbox = [-height // 2, -width // 2, height // 2, width // 2]
        fallback_panel_shape = "unstructured" if is_multi_panel_prompt else "regular"
        dialogue_meta_list: list[dict[str, Any]] = []
        balloon_index = 0
        for dlg in base_dialogues:
            balloon_kind = dlg.get("balloon") or "oval"
            text_item: dict[str, Any] = {
                "label": "text",
                "caption": balloon_caption(balloon_kind, "none"),
                "text": dlg["text"],
            }
            ref_box = _mechanical_balloon_bbox(
                None, balloon_index, width, height,
                spoken_text=dlg["text"], used_boxes=used_balloon_boxes,
            )
            if not is_multi_panel_prompt:
                used_balloon_boxes.append(ref_box)
                text_item["bbox"] = ref_box
            item_idx = len(items)
            items.append(text_item)
            dialogue_meta_list.append({
                "item_index": item_idx,
                "text_index": balloon_index,
                "speaker": "",
                "speaker_raw": "",
                "speaker_visible": False,
                "balloon": balloon_kind,
                "tail": "none",
                "panel_bbox": full_panel_bbox,
                "panel_shape": fallback_panel_shape,
                "excluded_boxes": [],
                "visible_names": list(visible_char_names),
                "text": dlg["text"],
                "balloon_bbox": ref_box,
            })
            balloon_index += 1

        for entry in char_entries:
            if not entry.get("dialogues"):
                continue
            speaker_desc = describe_actor_visual(entry.get("caption") or "")
            use_speaker_box = (
                center_regime == "real_2d"
                or (not is_multi_panel_prompt and center_regime != "none")
            )
            spk_item_idx = entry.get("_moss_item_index")
            for dlg in entry["dialogues"]:
                balloon_kind = dlg.get("balloon") or "oval"
                tail_kind = "none" if balloon_kind == "narration" else "down"
                cap = balloon_caption(
                    balloon_kind,
                    tail_kind,
                    target="" if balloon_kind == "narration" else speaker_desc,
                )
                text_item = {
                    "label": "text",
                    "caption": cap,
                    "text": dlg["text"],
                }
                ref_box = _mechanical_balloon_bbox(
                    entry.get("center") if use_speaker_box else None,
                    balloon_index,
                    width,
                    height,
                    spoken_text=dlg["text"],
                    used_boxes=used_balloon_boxes if use_speaker_box else None,
                )
                if use_speaker_box:
                    used_balloon_boxes.append(ref_box)
                    text_item["bbox"] = ref_box
                item_idx = len(items)
                items.append(text_item)
                dmeta_entry: dict[str, Any] = {
                    "item_index": item_idx,
                    "text_index": balloon_index,
                    "speaker": str(entry.get("name") or ""),
                    "speaker_raw": str(entry.get("name") or ""),
                    "speaker_visible": isinstance(spk_item_idx, int),
                    "balloon": balloon_kind,
                    "tail": tail_kind,
                    "panel_bbox": full_panel_bbox,
                    "panel_shape": fallback_panel_shape,
                    "excluded_boxes": [],
                    "visible_names": list(visible_char_names),
                    "text": dlg["text"],
                    "balloon_bbox": ref_box,
                }
                if isinstance(spk_item_idx, int):
                    dmeta_entry["speaker_item_index"] = int(spk_item_idx)
                dialogue_meta_list.append(dmeta_entry)
                balloon_index += 1

        summary_base = _strip_person_count_tags(cleaned_base) if is_multi_panel_prompt else cleaned_base
        summary_caption = _append_english_clauses(
            join_moss_caption_parts((summary_base, *base_rel_tags)),
            relation_clauses,
        )
        if not summary_caption and not items:
            summary_caption = base_caption
        summary_obj: dict[str, Any] = {"caption": summary_caption}
        if output_mode == "manga":
            summary_obj["meta"] = list(MANGA_META)
        result: dict[str, Any] = {
            "summary": summary_obj,
            "items": items,
            "image_size": {"width": width, "height": height},
        }
        if dialogue_meta_list:
            result["_dialogue_meta"] = dialogue_meta_list
        if any("bbox" in item for item in items):
            result["bbox_coord_space"] = MOSS_BBOX_COORD_SPACE
            result["bbox_format"] = MOSS_BBOX_FORMAT
        return result

    # ANIMA mechanical path: clean NAI syntax -> Comfy weights + regional layout.
    relation_clauses = _resolve_mechanical_relations(char_entries)
    base_scene_prompt = join_moss_caption_parts((cleaned_base, *base_rel_tags))
    bg_prompt = _strip_anima_background_count_tags(base_scene_prompt)
    overflow_captions = [entry["caption"] for entry in char_entries[3:] if entry.get("caption")]
    comp_prompt = join_moss_caption_parts((base_scene_prompt, *relation_clauses, *overflow_captions))
    combined_base = join_moss_caption_parts((base_scene_prompt, *relation_clauses))
    combined_parts = [part for part in (combined_base, *(entry["caption"] for entry in char_entries)) if part]
    content_prompt = ", ".join(combined_parts) or base_caption
    regions, _ = _build_anima_regions(
        char_entries, use_coords=use_coords, width=width, height=height, allow_auto_split=True,
    )
    validated_layout = None
    if regions:
        try:
            validated_layout = multi_char_mask.validate_multi_char_layout(
                {
                    "mask_width": width,
                    "mask_height": height,
                    "background_prompt": bg_prompt,
                    "composition_prompt": comp_prompt or content_prompt,
                    "regions": regions,
                },
                [r["name"] for r in regions],
                require_prompt_separation=False,
                require_character_prompt=True,
                max_characters=3,
            )
        except Exception:
            validated_layout = None
            regions = []
    return {
        "background_prompt": bg_prompt if validated_layout else "",
        "composition_prompt": (comp_prompt or content_prompt) if validated_layout else "",
        "content_prompt": content_prompt,
        "regions": validated_layout["regions"] if validated_layout else [],
        "layout": validated_layout,
    }


def _direct_nai_conversion(
    parsed_request: dict[str, Any],
    *,
    family: str,
    output_mode: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Pass incoming NovelAI prompt verbatim without LLM rewriting or syntax stripping."""
    base_caption = str(parsed_request.get("base_caption") or "").strip()
    prestructured = _try_extract_prestructured(
        base_caption, family=family, output_mode=output_mode, width=width, height=height
    )
    if prestructured is not None:
        return prestructured

    characters = [
        ch for ch in (parsed_request.get("characters") or [])
        if isinstance(ch, dict) and str(ch.get("caption") or "").strip()
    ]
    use_coords = bool(parsed_request.get("use_coords"))

    if family == "moss":
        if characters:
            items: list[dict[str, Any]] = []
            for idx, ch in enumerate(characters):
                items.append({
                    "label": "character",
                    "name": str(ch.get("name") or f"character_{idx + 1}").strip() or f"character_{idx + 1}",
                    "caption": str(ch["caption"]).strip(),
                })
            return {
                "summary": {"caption": base_caption},
                "items": items,
                "image_size": {"width": width, "height": height},
            }
        return {
            "summary": {"caption": base_caption},
            "items": [],
            "image_size": {"width": width, "height": height},
        }

    combined_parts = [part for part in (base_caption, *(str(ch["caption"]).strip() for ch in characters)) if part]
    content_prompt = ", ".join(combined_parts)
    char_entries = [
        {
            "name": str(ch.get("name") or f"character_{idx + 1}").strip() or f"character_{idx + 1}",
            "caption": str(ch["caption"]).strip(),
            "center": ch.get("center"),
        }
        for idx, ch in enumerate(characters)
    ]
    regions, _ = _build_anima_regions(
        char_entries, use_coords=use_coords, width=width, height=height, allow_auto_split=False,
    )
    validated_layout = None
    if regions:
        try:
            validated_layout = multi_char_mask.validate_multi_char_layout(
                {
                    "mask_width": width,
                    "mask_height": height,
                    "background_prompt": base_caption,
                    "composition_prompt": base_caption or content_prompt,
                    "regions": regions,
                },
                [r["name"] for r in regions],
                require_prompt_separation=False,
                require_character_prompt=True,
                max_characters=3,
            )
        except Exception:
            validated_layout = None
            regions = []
    return {
        "background_prompt": base_caption if validated_layout else "",
        "composition_prompt": (base_caption or content_prompt) if validated_layout else "",
        "content_prompt": content_prompt,
        "regions": validated_layout["regions"] if validated_layout else [],
        "layout": validated_layout,
    }


def _resolve_managed_tags(settings: dict[str, Any]) -> dict[str, list[str]]:
    tags = asset_mode.get_tags()
    artist_tags = _dedupe_tags([
        *resolve_preset_tags(tags, "artist_presets", settings.get("artist_preset", "")),
        *_split_clean_tags(settings.get("artist_extra", "")),
    ])
    quality_tags = _dedupe_tags([
        *resolve_preset_tags(tags, "quality_presets", settings.get("quality_preset", "")),
        *_split_clean_tags(settings.get("quality_extra", "")),
    ])
    background_tags = _dedupe_tags([
        *resolve_preset_tags(tags, "background_presets", settings.get("background_preset", "")),
        *_split_clean_tags(settings.get("background_extra", "")),
    ])
    negative_tags = _dedupe_tags([
        *resolve_preset_tags(tags, "negative_presets", settings.get("negative_preset", "")),
        *_split_clean_tags(settings.get("negative_extra", "")),
    ])
    sdxl_artist_tags = _dedupe_tags(
        resolve_preset_tags(tags, "artist_presets", settings.get("sdxl_artist_preset", ""))
    )
    sdxl_quality_tags = _dedupe_tags(
        resolve_preset_tags(tags, "quality_presets", settings.get("sdxl_quality_preset", ""))
    )
    sdxl_background_tags = _dedupe_tags(
        resolve_preset_tags(tags, "background_presets", settings.get("sdxl_background_preset", ""))
    )
    sdxl_negative_tags = _dedupe_tags(
        resolve_preset_tags(tags, "negative_presets", settings.get("sdxl_negative_preset", ""))
    )
    return {
        "artist": artist_tags,
        "quality": quality_tags,
        "background": background_tags,
        "negative": negative_tags,
        "sdxl_artist": sdxl_artist_tags,
        "sdxl_quality": sdxl_quality_tags,
        "sdxl_background": sdxl_background_tags,
        "sdxl_negative": sdxl_negative_tags,
    }


def _preset_workflow_fields(target: dict[str, Any]) -> dict[str, Any]:
    preset = target["preset"]
    local_profile = target["local_profile"]
    entry = (preset.get("workflows") or {}).get(local_profile)
    if isinstance(entry, dict) and isinstance(entry.get("fields"), dict) and entry["fields"]:
        return copy.deepcopy(entry["fields"])
    source_path = target.get("source_path") or ""
    if source_path and Path(source_path).is_file():
        return workflow_json_defaults(read_workflow(source_path)[0])
    return {}


def _should_restore_request_size(settings: dict[str, Any]) -> bool:
    return bool(
        settings.get("resolution_mode") == "request"
        and (
            settings.get("match_exact_request_size", True)
            or float(settings.get("internal_resolution_scale", 1.0)) > 1.0
        )
    )


def _resolve_dimensions_and_seed(
    parsed_request: dict[str, Any],
    settings: dict[str, Any],
) -> tuple[tuple[int, int], tuple[int, int], int]:
    req_w, req_h = int(parsed_request["width"]), int(parsed_request["height"])
    if settings["resolution_mode"] == "fixed":
        gen_w = _snap_16(settings["fixed_width"])
        gen_h = _snap_16(settings["fixed_height"])
    else:
        scale = max(1.0, float(settings.get("internal_resolution_scale", 1.0)))
        max_dim = max(req_w, req_h)
        if max_dim > 0 and max_dim * scale > 4096:
            scale = 4096.0 / max_dim
        gen_w = _snap_16(round(req_w * scale))
        gen_h = _snap_16(round(req_h * scale))

    if settings["seed_mode"] == "fixed" and int(settings["fixed_seed"]) >= 0:
        seed = int(settings["fixed_seed"])
    elif settings["seed_mode"] == "request" and parsed_request.get("seed") is not None:
        seed = int(parsed_request["seed"])
    else:
        seed = random.randint(0, 2**32 - 1)
    return (req_w, req_h), (gen_w, gen_h), seed


def _classify_references(references: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    char_refs: list[dict[str, Any]] = []
    style_refs: list[dict[str, Any]] = []
    for ref in references:
        if ref.get("source") == "vibe" or ref.get("type") == "style":
            style_refs.append(ref)
        else:
            char_refs.append(ref)
    return char_refs, style_refs


def _assemble_moss_document(
    converted: dict[str, Any],
    parsed_request: dict[str, Any],
    settings: dict[str, Any],
    target: dict[str, Any],
    managed_tags: dict[str, list[str]],
    *,
    width: int,
    height: int,
    seed: int,
    dialogue_repair_enabled: bool = False,
) -> tuple[dict[str, Any], str, dict[str, Any] | None]:
    wf_fields = _preset_workflow_fields(target)
    common_loras = enabled_lora_list(wf_fields.get("STYLE_LORA_DATA", {}))
    merged_loras = [
        {**item, "lora_path": str(item["lora_path"]).replace("\\", "/")}
        for item in merge_lora_lists(common_loras)
    ]
    common_triggers = _dedupe_tags([
        tag for item in common_loras for tag in _split_clean_tags(str(item.get("trigger") or ""))
    ])
    common_artists = common_artist_tags_for_bases(
        wf_fields.get(COMMON_ARTIST_KEY), ("moss", "anima")
    )
    from modes.illust_prompt_builder import IllustPromptBuilder

    moss = copy.deepcopy(converted)
    source_dialogue_meta = moss.pop("_dialogue_meta", None)
    summary_obj = dict(moss.get("summary") or {}) if isinstance(moss.get("summary"), dict) else {}
    base_summary = str(summary_obj.get("caption") or "").strip()
    prefix_tags = IllustPromptBuilder.deduplicate_tag_list([
        *common_triggers,
        *common_artists,
        *managed_tags["artist"],
        *managed_tags["quality"],
        *managed_tags.get("background", []),
    ])
    existing_keys = {
        IllustPromptBuilder._tag_identity_key(tag)
        for tag in IllustPromptBuilder._split_top_level_tags(base_summary)
        if tag.strip()
    }
    missing_prefix = [
        tag for tag in prefix_tags
        if (key := IllustPromptBuilder._tag_identity_key(tag)) and key not in existing_keys
    ]
    summary_obj["caption"] = join_moss_caption_parts((*missing_prefix, base_summary))
    moss["summary"] = summary_obj
    if not moss.get("items"):
        moss = {"summary": moss["summary"]}
    else:
        moss["image_size"] = {"width": width, "height": height}
        if any(isinstance(item, dict) and item.get("bbox") is not None for item in moss["items"]):
            moss["bbox_coord_space"] = MOSS_BBOX_COORD_SPACE
            moss["bbox_format"] = MOSS_BBOX_FORMAT
        else:
            moss.pop("bbox_coord_space", None)
            moss.pop("bbox_format", None)

    negative_text = ", ".join(managed_tags["negative"])
    sampling = wf_fields.get("workflow.sampling") or wf_fields.get("MOSS_FIRST_SAMPLER") or {}
    hiresfix = build_moss_hiresfix(
        {
            "MOSS_HRF_ACTIVATE": bool(settings.get("moss_hrf_activate", False)),
            "HRF_SIZE": settings.get("hrf_size", 1.5),
            "HRF_RESTORE_SIZE": bool(settings.get("hrf_restore_size", False)),
        },
        wf_fields,
        fallback_sampling=sampling,
        default_size=1.5,
        default_restore_size=False,
    )
    controller = build_controller(
        model=wf_fields.get("workflow.model") or wf_fields.get("MOSS_DIFFUSION_MODEL") or "",
        clip=wf_fields.get("workflow.clip") or wf_fields.get("MOSS_CLIP_MODEL") or "",
        clip_device=wf_fields.get("workflow.clip_device") or DEFAULT_CLIP_DEVICE,
        vae=wf_fields.get("workflow.vae") or wf_fields.get("MOSS_VAE_MODEL") or "",
        width=width,
        height=height,
        batch_size=1,
        seed=seed,
        negative=negative_text,
        sampling=sampling,
        lora_list=merged_loras,
        lora_filter="",
        sequential_offload=wf_fields.get("workflow.sequential_offload") is True,
        hiresfix=hiresfix,
        nag=wf_fields.get("workflow.nag"),
    )
    document = MossPromptBuilder.build(moss, controller)
    if isinstance(source_dialogue_meta, list) and source_dialogue_meta:
        resolved_dialogue_meta = extract_dialogue_meta(
            {"_dialogue_meta": source_dialogue_meta},
            document["moss"],
            width,
            height,
        )
        if resolved_dialogue_meta:
            document["workflow"]["dialogue_meta"] = resolved_dialogue_meta
    has_text_items = any(
        isinstance(item, dict)
        and str(item.get("label") or "").strip().lower() == "text"
        and str(item.get("text") or "").strip()
        for item in (document.get("moss") or {}).get("items") or []
    )
    if dialogue_repair_enabled and has_text_items:
        source_parts = [
            str(parsed_request.get("base_caption") or "").strip(),
            *(
                str(ch.get("caption") or "").strip()
                for ch in (parsed_request.get("characters") or [])
                if isinstance(ch, dict)
            ),
        ]
        source_text = "\n".join(part for part in source_parts if part)
        if source_text:
            document["workflow"]["dialogue_repair"] = {
                "enabled": True,
                "anchor": "",
                "source": source_text,
            }
    assets: dict[str, dict[str, Any]] = {}

    # Bind NAI character / style references to SnapRef Moss.
    incoming_refs = parsed_request.get("references") or []
    if workflow_profiles.MOSS_REFERENCE_ENABLED and incoming_refs:
        char_refs, style_refs = _classify_references(incoming_refs)
        active_refs = char_refs if char_refs else style_refs
        only_style = not char_refs and bool(style_refs)
        char_items = [
            item for item in (document["moss"].get("items") or [])
            if isinstance(item, dict) and item.get("label") == "character" and str(item.get("name") or "").strip()
        ]
        char_names = list(dict.fromkeys(str(item["name"]).strip() for item in char_items))
        pictures: list[dict[str, Any]] = []
        per_char_counts: dict[str, int] = {}
        for idx, ref in enumerate(active_refs):
            if not char_names:
                target_name = "character"
            elif len(char_names) == 1:
                target_name = char_names[0]
            else:
                target_name = char_names[idx] if idx < len(char_names) else char_names[0]
            if per_char_counts.get(target_name, 0) >= MOSS_SNAPREF_MAX_PICTURES_PER_CHAR:
                continue
            digest = _embed_png_asset(assets, ref["png_bytes"], f"nai_ref_{idx + 1}.png")
            pictures.append({
                "picture": len(pictures) + 1,
                "name": target_name,
                "asset": digest,
                "source": digest,
                "kind": ref.get("type") or "representative",
                "weight": 1.0,
            })
            per_char_counts[target_name] = per_char_counts.get(target_name, 0) + 1
        if pictures:
            strength = float(settings.get("moss_ref_strength", 1.0))
            fidelity = float(settings.get("moss_ref_fidelity", 1.0))
            megapixels = round(
                max(MOSS_SNAPREF_MIN_MEGAPIXELS, min(MOSS_SNAPREF_MAX_MEGAPIXELS, float(settings.get("moss_ref_megapixels", MOSS_SNAPREF_DEFAULT_MEGAPIXELS)))),
                3,
            )
            if strength > 0:
                document["workflow"]["reference"] = {
                    "activate": True,
                    "mode": "snapref_moss",
                    "adapter": MOSS_SNAPREF_ADAPTER,
                    "pictures": pictures,
                    "char": pictures[0]["name"],
                    "strength": strength,
                    "fidelity": fidelity,
                    "megapixels": megapixels,
                    "cache_max": int(settings.get("moss_ref_cache_max", 40)),
                    "background": "keep" if only_style else "auto",
                }

    # Bind optional NAI img2img input.
    if parsed_request.get("i2i_image"):
        i2i_digest = _embed_png_asset(assets, parsed_request["i2i_image"], "nai_i2i.png")
        document["workflow"]["i2i"] = {
            "activate": True,
            "asset": i2i_digest,
            "denoise": float(parsed_request.get("i2i_denoise", 0.6)),
            "name": "nai_i2i.png",
        }

    if assets:
        document["assets"] = assets

    return document, negative_text, moss_preview_layout(document)


def _assemble_anima_document(
    converted: dict[str, Any],
    parsed_request: dict[str, Any],
    settings: dict[str, Any],
    target: dict[str, Any],
    managed_tags: dict[str, list[str]],
    *,
    width: int,
    height: int,
    seed: int,
) -> tuple[dict[str, Any], str, dict[str, Any] | None]:
    wf_fields = _preset_workflow_fields(target)
    common_loras = enabled_lora_list(wf_fields.get("STYLE_LORA_DATA", {}))
    anima_triggers = _dedupe_tags([
        tag for item in common_loras
        if str(item.get("BASE") or "").strip().lower() in {"anima", "moss", ""}
        for tag in _split_clean_tags(str(item.get("trigger") or ""))
    ])
    sdxl_triggers = _dedupe_tags([
        tag for item in common_loras
        if str(item.get("BASE") or "").strip().lower() in {"sdxl", "ilxl"}
        for tag in _split_clean_tags(str(item.get("trigger") or ""))
    ])

    from modes.illust_prompt_builder import IllustPromptBuilder

    common_anima_artists = common_artist_tags_for_bases(
        wf_fields.get(COMMON_ARTIST_KEY), ("anima",)
    )
    common_sdxl_artists = common_artist_tags_for_bases(
        wf_fields.get(COMMON_ARTIST_KEY), ("sdxl",)
    )
    artist_text = ", ".join(IllustPromptBuilder.deduplicate_tag_list([
        *common_anima_artists, *managed_tags["artist"],
    ]))
    quality_text = ", ".join(managed_tags["quality"])
    background_preset_tags = list(managed_tags.get("background", []))
    background_preset_text = ", ".join(background_preset_tags)
    negative_anima = ", ".join(managed_tags["negative"])
    sdxl_artist_text = ", ".join(IllustPromptBuilder.deduplicate_tag_list([
        *common_sdxl_artists, *(managed_tags["sdxl_artist"] or managed_tags["artist"]),
    ]))
    sdxl_quality_text = ", ".join(managed_tags["sdxl_quality"] or managed_tags["quality"])
    sdxl_background_preset_text = ", ".join(managed_tags.get("sdxl_background", []))
    negative_sdxl = ", ".join(managed_tags["sdxl_negative"] or managed_tags["negative"])

    content_core = str(converted.get("content_prompt") or "").strip()
    anima_content = ", ".join(filter(None, [*anima_triggers, artist_text, background_preset_text, content_core]))
    sdxl_content = ", ".join(filter(None, [*sdxl_triggers, sdxl_artist_text, sdxl_quality_text, sdxl_background_preset_text, content_core]))

    layout = converted.get("layout")
    regions = list(layout["regions"]) if isinstance(layout, dict) and isinstance(layout.get("regions"), list) else []
    incoming_refs = parsed_request.get("references") or []
    char_refs, style_refs = _classify_references(incoming_refs)

    # Enable ANIMA regional mask for 2+ characters, or 1 character when enabled (or when multiple refs require mask).
    # When anima_ref_bbox_enabled is False and SnapRef v3 is active for 1-2 characters/references,
    # release BBOX regional masks so SnapRef v3 handles character consistency freely.
    from illustration_reference_assets import SNAPREF_DUO_MAX_CHARACTERS, should_bypass_anima_bbox
    anima_ref_bbox_enabled = bool(settings.get("anima_ref_bbox_enabled", True))
    ref_strength = float(settings.get("anima_ref_strength", 1.0))
    effective_char_count = max(len(regions), len(char_refs))
    bypass_bbox, _bypass_reason = should_bypass_anima_bbox(
        {
            "enabled": bool(char_refs),
            "bbox_enabled": anima_ref_bbox_enabled,
            "strength": ref_strength,
            "strength_scale": "linear",
        },
        char_count=effective_char_count,
    )
    use_multi_char = (
        not bypass_bbox
        and bool(regions)
        and (
            len(regions) >= 2
            or bool(settings.get("single_char_mask_enabled", True))
            or len(char_refs) >= 2
        )
    )

    assets: dict[str, dict[str, Any]] = {}
    char_names = [region["name"] for region in regions]

    multi_payload: dict[str, Any] = {
        "enable": False,
        "char_num": len(char_names),
        "char_inform": [],
        "char_name_list": char_names,
        "char_trigger_list": [],
        "background_trigger_list": [],
        "background_prompt": "",
        "composition_prompt": "",
        "mask_fingerprint": "",
        "shared_tag": {"before_char": [], "after_char": []},
    }
    region_mask_digest = ""
    if use_multi_char and isinstance(layout, dict):
        mask_image = multi_char_mask.render_region_mask(layout, width=width, height=height)
        has_empty_channel = any(
            mask_image.getchannel(channel).getbbox() is None
            for channel in multi_char_mask.MASK_CHANNELS[:len(regions)]
        )
        if not has_empty_channel:
            mask_buf = io.BytesIO()
            mask_image.save(mask_buf, format="PNG")
            mask_bytes = mask_buf.getvalue()
            region_mask_digest = _embed_png_asset(assets, mask_bytes, "region_mask.png")
            raw_background_text = str(converted.get("background_prompt") or "").strip()
            background_text = ", ".join(filter(None, [*background_preset_tags, raw_background_text]))
            composition_text = (
                str(converted.get("composition_prompt") or "").strip()
                or background_text
                or content_core
                or "scene composition"
            )
            shared_before = [
                part for part in (
                    artist_text,
                    quality_text,
                    background_text,
                )
                if part
            ]
            mask_fingerprint = multi_char_mask.layout_fingerprint(layout)
            multi_payload = {
                "enable": True,
                "char_num": len(regions),
                "char_inform": [
                    str(region.get("character_prompt") or "").strip() or content_core or "1person"
                    for region in regions
                ],
                "char_name_list": char_names,
                "char_trigger_list": [list(anima_triggers) for _ in regions],
                "background_trigger_list": list(anima_triggers),
                "background_prompt": background_text,
                "composition_prompt": composition_text,
                "mask_fingerprint": mask_fingerprint,
                "mask_render_version": int(layout.get("mask_render_version") or multi_char_mask.MASK_RENDER_VERSION),
                "shared_tag": {
                    "before_char": shared_before,
                    "after_char": [],
                },
            }

    # Build SNAPREF (ANIMA character reference).
    snapref_payload: dict[str, Any] = {
        "enabled": False,
        "bbox_enabled": anima_ref_bbox_enabled,
        "preprocess": settings.get("anima_ref_preprocess", "none"),
        "strength": ref_strength,
        "strength_scale": "linear",
        "fidelity": float(settings.get("anima_ref_fidelity", 1.0)),
        "secondary_reference": "none",
        "primary_reference": "none",
        "detailer_reference": "none",
        "model": "snapref_v3.safetensors",
        "mode": "char",
        "megapixels": float(settings.get("anima_ref_megapixels", 1.0)),
        "cache_max": int(settings.get("anima_ref_cache_max", 40)),
        "two_characters": False,
        "references": [],
    }
    if char_refs:
        # Preserve input character order ("character_1", "character_2", ...) when binding refs,
        # so left-to-right mask sorting in validate_multi_char_layout keeps exact ownership.
        input_char_order = [ch["name"] for ch in (parsed_request.get("characters") or [])]
        if multi_payload["enable"]:
            target_pool = [name for name in input_char_order if name in char_names] or char_names
        else:
            target_pool = []
        ref_fidelity = float(settings.get("anima_ref_fidelity", 1.0))
        ref_mode = settings.get("anima_ref_mode", "auto")
        if ref_mode == "auto":
            resolved_mode = "cs" if any("style" in str(r.get("type") or "") for r in char_refs) else "char"
        else:
            resolved_mode = ref_mode
        snap_refs: list[dict[str, Any]] = []
        if not target_pool:
            if not anima_ref_bbox_enabled and len(char_refs) == SNAPREF_DUO_MAX_CHARACTERS and len(regions) != 1:
                # Unmasked SnapRef v3 two-character (duo) mode: 1 reference per character.
                duo_names = input_char_order[:2] if len(input_char_order) >= 2 else ["character_1", "character_2"]
                for idx, ref in enumerate(char_refs[:SNAPREF_DUO_MAX_CHARACTERS]):
                    digest = _embed_png_asset(assets, ref["png_bytes"], f"nai_snapref_{idx + 1}.png")
                    snap_refs.append({"CHAR": duo_names[idx], "asset": digest})
                snapref_payload["two_characters"] = True
            elif len(regions) == 1 and len(char_refs) >= 2:
                solo_name = char_names[0] if char_names else (input_char_order[0] if input_char_order else "")
                for idx, ref in enumerate(char_refs[:2]):
                    digest = _embed_png_asset(assets, ref["png_bytes"], f"nai_snapref_{idx + 1}.png")
                    entry = {"CHAR": solo_name, "asset": digest}
                    if idx == 1:
                        entry["role"] = "representative"
                    snap_refs.append(entry)
                snapref_payload["primary_reference"] = "representative"
                snapref_payload["secondary_reference"] = "representative"
            else:
                # Global single reference when no character region was emitted.
                digest = _embed_png_asset(assets, char_refs[0]["png_bytes"], "nai_snapref_1.png")
                snap_refs.append({"CHAR": "", "asset": digest})
        elif len(target_pool) == 1:
            for idx, ref in enumerate(char_refs[:2]):
                digest = _embed_png_asset(assets, ref["png_bytes"], f"nai_snapref_{idx + 1}.png")
                entry = {"CHAR": target_pool[0], "asset": digest}
                if idx == 1:
                    entry["role"] = "representative"
                snap_refs.append(entry)
            if len(snap_refs) > 1:
                snapref_payload["primary_reference"] = "representative"
                snapref_payload["secondary_reference"] = "representative"
        else:
            for idx, ref in enumerate(char_refs):
                if idx >= len(target_pool):
                    break
                digest = _embed_png_asset(assets, ref["png_bytes"], f"nai_snapref_{idx + 1}.png")
                snap_refs.append({"CHAR": target_pool[idx], "asset": digest})
        if snap_refs and ref_strength > 0:
            snapref_payload.update({
                "enabled": True,
                "strength": ref_strength,
                "fidelity": ref_fidelity,
                "mode": resolved_mode,
                "references": snap_refs,
            })

    # Build STYLE_REF (ANIMA style / vibe references).
    style_ref_payload = default_style_ref()
    style_ref_payload["references"] = []
    if style_refs:
        style_strength = float(settings.get("anima_style_ref_strength", 1.0))
        style_fidelity = float(settings.get("anima_style_ref_fidelity", 1.0))
        style_entries: list[dict[str, Any]] = []
        for idx, ref in enumerate(style_refs[:8]):
            digest = _embed_png_asset(assets, ref["png_bytes"], f"nai_style_ref_{idx + 1}.png")
            style_entries.append({
                "asset": digest,
                "weight": 1.0,
                "name": f"nai_style_ref_{idx + 1}.png",
            })
        if style_entries and style_strength > 0:
            style_ref_payload.update({
                "enabled": True,
                "strength": style_strength,
                "fidelity": style_fidelity,
                "megapixels": float(settings.get("anima_style_ref_megapixels", 1.0)),
                "apply_to_refiners": True,
                "references": style_entries,
            })

    fields: dict[str, Any] = {
        "ANIMA_QUALITY": quality_text,
        "ANIMA_ARTIST": artist_text,
        "ANIMA_CONTENT": anima_content,
        "SDXL_QUALITY": sdxl_quality_text,
        "SDXL_ARTIST": sdxl_artist_text,
        "SDXL_CONTENT": sdxl_content,
        "NEGATIVE_ANIMA": negative_anima,
        "NEGATIVE_SDXL": negative_sdxl,
        "CHAR_LIST": char_names if char_names else ["nai_compat"],
        "FACE_CROP_TOP": 1.0,
        "FACE_CROP_BOTTOM": 1.0,
        "LORA_ACTIVATE": False,
        "LORA_DATA": {"list": []},
        "FACE_LORA_ACTIVATE": False,
        "FACE_LORA_DATA": {"list": []},
        "STYLE_LORA_ACTIVATE": bool(common_loras),
        "STYLE_LORA_DATA": {"list": copy.deepcopy(common_loras)},
        "CHAR_FACE_TAG_INFORM": {"list": []},
        "MULTI_CHAR": multi_payload,
        "SNAPREF": snapref_payload,
        STYLE_REF_KEY: style_ref_payload,
        "HRF_ACTIVATE": bool(settings.get("hrf_activate", False)),
        "ANIMA_HRF_ACTIVATE": bool(settings.get("anima_hrf_activate", False)),
        "MOSS_HRF_ACTIVATE": False,
        "HRF_SIZE": float(settings.get("hrf_size", 1.5)),
        "HRF_RESTORE_SIZE": bool(settings.get("hrf_restore_size", False)),
        "IMG_W": width,
        "IMG_H": height,
        "ANIMA_FD_ACTIVATE": bool(settings.get("anima_fd_activate", False)),
        "ANIMA_HD_ACTIVATE": bool(settings.get("anima_hd_activate", False)),
        "ANIMA_ED_ACTIVATE": bool(settings.get("anima_ed_activate", False)),
        "FD_ACTIVATE": bool(settings.get("fd_activate", False)),
        "HD_ACTIVATE": bool(settings.get("hd_activate", False)),
        "ED_ACTIVATE": bool(settings.get("ed_activate", False)),
        "SEED": seed,
    }
    if region_mask_digest:
        fields["REGION_MASK"] = region_mask_digest

    # Bind optional NAI img2img input.
    if parsed_request.get("i2i_image"):
        i2i_digest = _embed_png_asset(assets, parsed_request["i2i_image"], "nai_i2i.png")
        fields["BG_I2I"] = {
            "enabled": True,
            "asset": i2i_digest,
            "denoise": float(parsed_request.get("i2i_denoise", 0.6)),
            "name": "nai_i2i.png",
        }

    document = {
        "schema": ILLUSTRATION_V2_SCHEMA,
        "fields": fields,
        "assets": assets,
    }
    negative_combined = f"{negative_anima}\n[SDXL]\n{negative_sdxl}"
    return document, negative_combined, layout


def _encode_nai_zip_response(
    image_bytes: bytes,
    *,
    requested_size: tuple[int, int],
    match_exact_request_size: bool,
) -> bytes:
    """Encode generated image bytes as a standard NovelAI ZIP containing image_0.png."""
    req_w, req_h = requested_size
    with Image.open(io.BytesIO(image_bytes)) as opened:
        im = ImageOps.exif_transpose(opened) or opened
        has_alpha = im.mode in ("RGBA", "LA")
        out = im.convert("RGBA") if has_alpha else im.convert("RGB")
        if match_exact_request_size and out.size != (req_w, req_h):
            resample = getattr(Image, "Resampling", Image).LANCZOS
            out = out.resize((req_w, req_h), resample)
        png_buf = io.BytesIO()
        out.save(png_buf, format="PNG")
        png_bytes = png_buf.getvalue()

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("image_0.png", png_bytes)
    return zip_buf.getvalue()


def _summarize_nai_input(parsed_request: dict[str, Any]) -> dict[str, Any]:
    refs = parsed_request.get("references") or []
    return {
        "model": parsed_request.get("model", ""),
        "action": parsed_request.get("action", "generate"),
        "base_caption": parsed_request.get("base_caption", ""),
        "negative_prompt": parsed_request.get("negative_prompt", ""),
        "use_coords": bool(parsed_request.get("use_coords", False)),
        "characters": [
            {
                "name": ch["name"],
                "caption": ch["caption"],
                "center": ch.get("center"),
            }
            for ch in (parsed_request.get("characters") or [])
        ],
        "reference_count": len(refs),
        "reference_types": [f"{ref['source']}:{ref['type']}" for ref in refs],
        "has_i2i": bool(parsed_request.get("i2i_image")),
        "i2i_denoise": parsed_request.get("i2i_denoise") if parsed_request.get("i2i_image") else None,
        "width": parsed_request.get("width"),
        "height": parsed_request.get("height"),
    }


def _summarize_assembled_document(document: dict[str, Any], family: str) -> dict[str, Any]:
    if family == "moss":
        wf = document.get("workflow") or {}
        ref = wf.get("reference") or {}
        return {
            "family": "moss",
            "moss": copy.deepcopy(document.get("moss") or {}),
            "negative": str(wf.get("negative") or ""),
            "width": wf.get("width"),
            "height": wf.get("height"),
            "seed": wf.get("seed"),
            "reference_active": bool(ref.get("activate")),
            "reference_count": len(ref.get("pictures") or []),
            "i2i_active": bool((wf.get("i2i") or {}).get("activate")),
        }
    fields = document.get("fields") or {}
    snapref = fields.get("SNAPREF") or {}
    style_ref = fields.get(STYLE_REF_KEY) or {}
    multi = fields.get("MULTI_CHAR") or {}
    return {
        "family": "anima",
        "artist": str(fields.get("ANIMA_ARTIST") or ""),
        "quality": str(fields.get("ANIMA_QUALITY") or ""),
        "content": str(fields.get("ANIMA_CONTENT") or ""),
        "negative": str(fields.get("NEGATIVE_ANIMA") or ""),
        "multi_char_enabled": bool(multi.get("enable")),
        "background_prompt": str(multi.get("background_prompt") or ""),
        "composition_prompt": str(multi.get("composition_prompt") or ""),
        "char_names": list(multi.get("char_name_list") or []),
        "char_prompts": list(multi.get("char_inform") or []),
        "width": fields.get("IMG_W"),
        "height": fields.get("IMG_H"),
        "seed": fields.get("SEED"),
        "reference_active": bool(snapref.get("enabled")),
        "reference_count": len(snapref.get("references") or []),
        "style_ref_active": bool(style_ref.get("enabled")),
        "style_ref_count": len(style_ref.get("references") or []),
        "i2i_active": bool((fields.get("BG_I2I") or {}).get("enabled")),
    }


def _routing_summary(server) -> dict[str, Any]:
    cfg = server.app_config if isinstance(getattr(server, "app_config", None), dict) else {}
    route = (cfg.get("llm_routing") or {}).get(NAI_COMPAT_TASK_KEY) or {}
    primary = str(route.get("primary") or "llm1")
    fallback = str(route.get("fallback_target") or "none")

    def _slot_model(slot: str) -> str:
        if not slot or slot == "none":
            return ""
        try:
            return str(llm_service._slot_config_overrides(slot).get("llm_model") or "").strip()
        except Exception:
            return ""

    return {
        "task_key": NAI_COMPAT_TASK_KEY,
        "primary": primary,
        "primary_model": _slot_model(primary),
        "fallback_target": fallback,
        "fallback_model": _slot_model(fallback),
    }


def register_nai_compat_routes(server) -> None:
    """Register both local management APIs and external NovelAI-compatible APIs."""
    project_root = Path(server.BASE_DIR).resolve()

    async def prepare_nai_document(
        parsed_request: dict[str, Any],
        settings: dict[str, Any],
    ) -> dict[str, Any]:
        target = resolve_target_model_preset(server.CONFIG_FILE, settings, config=server.app_config)
        requested_size, generated_size, seed = _resolve_dimensions_and_seed(parsed_request, settings)
        gen_w, gen_h = generated_size
        effective_output_mode = (
            "manga"
            if target["family"] == "moss" and str(settings.get("output_mode") or "general") == "manga"
            else "general"
        )
        convert_mode = normalize_convert_mode(
            settings.get("convert_mode"),
            legacy_llm_enabled=settings.get("llm_convert_enabled"),
        )
        llm_convert_enabled = convert_mode == "llm"
        if convert_mode == "llm":
            converted, elapsed_llm = await convert_nai_prompt_with_llm(
                parsed_request,
                family=target["family"],
                output_mode=effective_output_mode,
                width=gen_w,
                height=gen_h,
            )
        elif convert_mode == "mechanical":
            converted = await asyncio.to_thread(
                _mechanical_nai_conversion,
                parsed_request,
                family=target["family"],
                output_mode=effective_output_mode,
                width=gen_w,
                height=gen_h,
            )
            elapsed_llm = 0.0
        else:
            converted = await asyncio.to_thread(
                _direct_nai_conversion,
                parsed_request,
                family=target["family"],
                output_mode=effective_output_mode,
                width=gen_w,
                height=gen_h,
            )
            elapsed_llm = 0.0
        managed_tags = await asyncio.to_thread(_resolve_managed_tags, settings)
        if convert_mode != "llm" and not managed_tags["negative"] and parsed_request.get("negative_prompt"):
            if convert_mode == "mechanical":
                cleaned_neg, _, _ = _clean_nai_text_mechanical(
                    parsed_request["negative_prompt"],
                    family=target["family"],
                    strip_boilerplate=False,
                    extract_directives=False,
                )
                neg_list = _split_clean_tags(cleaned_neg)
            else:
                neg_list = _split_clean_tags(parsed_request["negative_prompt"])
            if neg_list:
                managed_tags = {**managed_tags, "negative": neg_list}
        if target["family"] == "moss":
            toggles = (server.app_config or {}).get("illustration_context_toggles") or {}
            dialogue_repair_enabled = bool(toggles.get("moss_dialogue_repair_enabled"))
            document, negative_text, preview_layout = await asyncio.to_thread(
                _assemble_moss_document,
                converted, parsed_request, settings, target, managed_tags,
                width=gen_w, height=gen_h, seed=seed,
                dialogue_repair_enabled=dialogue_repair_enabled,
            )
        else:
            document, negative_text, preview_layout = await asyncio.to_thread(
                _assemble_anima_document,
                converted, parsed_request, settings, target, managed_tags,
                width=gen_w, height=gen_h, seed=seed,
            )
        return {
            "target": target,
            "output_mode": effective_output_mode,
            "convert_mode": convert_mode,
            "llm_convert_enabled": llm_convert_enabled,
            "requested_size": requested_size,
            "generated_size": generated_size,
            "restored_to_requested_size": _should_restore_request_size(settings),
            "seed": seed,
            "converted": converted,
            "elapsed_llm": elapsed_llm,
            "document": document,
            "negative_text": negative_text,
            "preview_layout": preview_layout,
        }

    def _json_utf8(data: Any, *, status: int = 200) -> web.Response:
        return web.json_response(
            data,
            status=status,
            dumps=lambda value: json.dumps(value, ensure_ascii=False),
        )

    active_requests: set[str] = set()

    async def notify_activity(*, history_updated: bool = False) -> None:
        if not hasattr(server, "notify_frontend"):
            return
        payload: dict[str, Any] = {"active_count": len(active_requests)}
        if history_updated:
            payload["history_updated"] = True
        try:
            await server.notify_frontend("nai_compat_activity", payload)
        except Exception:
            pass

    async def handle_generate_image(request: web.Request) -> web.Response:
        settings = await asyncio.to_thread(load_nai_compat_settings, project_root)
        if not settings.get("enabled", True):
            return _json_utf8(
                {"statusCode": 503, "message": "Comfy공방 NAI → Comfy 기능이 꺼져 있습니다."},
                status=503,
            )
        try:
            payload = await request.json()
        except Exception:
            return _json_utf8(
                {"statusCode": 400, "message": "Invalid JSON body."},
                status=400,
            )
        try:
            parsed_request = await asyncio.to_thread(parse_nai_request, payload)
        except ValueError as exc:
            return _json_utf8({"statusCode": 400, "message": str(exc)}, status=400)

        entry_id = f"nai-{uuid.uuid4().hex[:12]}"
        created_at = datetime.now(timezone.utc).isoformat()
        input_summary = _summarize_nai_input(parsed_request)
        print(
            f"[NAI_COMPAT] 요청 수신: id={entry_id}, size={parsed_request['width']}x{parsed_request['height']}, "
            f"chars={len(parsed_request['characters'])}, refs={len(parsed_request['references'])}, "
            f"i2i={bool(parsed_request['i2i_image'])}"
        )

        prepared: dict[str, Any] | None = None
        queue_item = None
        history_written = False
        active_requests.add(entry_id)
        await notify_activity()
        try:
            prepared = await prepare_nai_document(parsed_request, settings)
            target = prepared["target"]
            document = prepared["document"]
            negative_text = prepared["negative_text"]
            seed = prepared["seed"]
            gen_w, gen_h = prepared["generated_size"]
            req_w, req_h = prepared["requested_size"]

            label = f"NAI → Comfy ({target['family'].upper()} · {gen_w}×{gen_h})"
            queue_item = await server.queue_manager.add_item(
                "nai_compat_generation",
                label,
                {
                    "positive": "",
                    "negative": negative_text,
                    "illustration_workflow_type": target["workflow_type"],
                    "model_preset": target["preset"],
                    "illustration_prompt_json": document,
                    "seed": seed,
                },
                priority=0,
            )
            try:
                queue_result = await asyncio.shield(queue_item.completion_future)
            except asyncio.CancelledError:
                if not queue_item.completion_future.done():
                    await server.queue_manager.cancel_item(queue_item.id)
                raise

            img_bytes = getattr(queue_item, "generated_image_bytes", None)
            if queue_item.status != "completed" or not img_bytes:
                raise RuntimeError(queue_item.error or "이미지를 생성하지 못했습니다.")

            elapsed_gen = round(float((queue_result or {}).get("generation_time") or 0.0), 3)
            wf_snapshot = getattr(queue_item, "nai_compat_workflow_snapshot", None) or {}
            submitted_doc = wf_snapshot.get("submitted_prompt") or document
            assembled_summary = _summarize_assembled_document(document, target["family"])
            has_moss_text = target["family"] == "moss" and any(
                isinstance(item, dict)
                and str(item.get("label") or "").strip().lower() == "text"
                and str(item.get("text") or "").strip()
                for item in (document.get("moss") or {}).get("items") or []
            )
            postprocess_settings = (
                server._get_illustration_postprocess_settings(
                    "",
                    output_mode="manga",
                    manga_disable_bubbles=False,
                )
                if has_moss_text and hasattr(server, "_get_illustration_postprocess_settings")
                else None
            )
            backup_name = ""
            final_img_bytes = img_bytes
            postprocess_ran = False
            if settings.get("save_to_backup", True):
                try:
                    backup_doc = (
                        {"moss": document["moss"], "workflow": document["workflow"]}
                        if target["family"] == "moss"
                        else document
                    )
                    positive_backup, negative_backup = illustration_edit_prompts(backup_doc, "")
                    backup_multi_char = None
                    if target["family"] == "anima" and prepared["preview_layout"]:
                        multi_field = (document.get("fields") or {}).get("MULTI_CHAR") or {}
                        if multi_field.get("enable"):
                            backup_multi_char = {
                                "enable": True,
                                "layout": prepared["preview_layout"],
                                "character_order": list(prepared["preview_layout"].get("character_order") or []),
                                "mask_fingerprint": str(multi_field.get("mask_fingerprint") or ""),
                            }
                    saved_name, processed_bytes = await server.save_backup(
                        img_bytes,
                        entry_id,
                        positive_backup,
                        negative_backup or negative_text,
                        generation_time=elapsed_gen,
                        bot_name="",
                        gen_method=NAI_COMPAT_GEN_METHOD,
                        workshop="illustration",
                        postprocess_settings=postprocess_settings,
                        provider="comfy",
                        provider_mode="comfy",
                        prompt_provider="comfy",
                        original_workflow_snapshot=wf_snapshot.get("original_workflow"),
                        api_workflow_snapshot=wf_snapshot.get("api_workflow"),
                        conversion_info_snapshot=wf_snapshot.get("conversion_info"),
                        submitted_prompt_snapshot=submitted_doc,
                        illustration_multi_char=backup_multi_char,
                        record_postprocess_stage=False,
                    )
                    backup_name = str(saved_name or "")
                    if processed_bytes:
                        final_img_bytes = processed_bytes
                        postprocess_ran = bool(postprocess_settings)
                except Exception as backup_exc:
                    print(f"[NAI_COMPAT] 삽화 백업 저장 실패(생성은 계속 반환): {backup_exc}")
                    traceback.print_exc()

            if postprocess_settings and not postprocess_ran and postprocess_settings.get("_mode") == "manga_text":
                try:
                    from modes.manga_text_render import compose_manga_text

                    manga_settings = {
                        key: value
                        for key, value in postprocess_settings.items()
                        if key != "_mode"
                    }
                    final_img_bytes = await asyncio.to_thread(
                        compose_manga_text,
                        img_bytes,
                        submitted_doc,
                        manga_settings,
                        "",
                        text_positions=(wf_snapshot.get("conversion_info") or {}).get("text_positions"),
                    )
                except Exception as pp_exc:
                    print(f"[NAI_COMPAT] 텍스트 교체 후처리 실패(원본 반환): {pp_exc}")
                    traceback.print_exc()

            zip_bytes = await asyncio.to_thread(
                _encode_nai_zip_response,
                final_img_bytes,
                requested_size=(req_w, req_h),
                match_exact_request_size=bool(prepared["restored_to_requested_size"]),
            )
            await asyncio.to_thread(
                record_nai_compat_history,
                project_root,
                {
                    "id": entry_id,
                    "created_at": created_at,
                    "status": "completed",
                    "error": "",
                    "dry_run": False,
                    "model_family": target["family"],
                    "output_mode": prepared["output_mode"],
                    "convert_mode": prepared.get("convert_mode", DEFAULT_NAI_CONVERT_MODE),
                    "llm_convert_enabled": bool(prepared.get("llm_convert_enabled", True)),
                    "model_preset_id": target["preset_id"],
                    "model_preset_name": target["preset_name"],
                    "elapsed_llm": prepared["elapsed_llm"],
                    "elapsed_gen": elapsed_gen,
                    "seed": seed,
                    "requested_size": [req_w, req_h],
                    "generated_size": [gen_w, gen_h],
                    "nai_input": input_summary,
                    "converted_prompt": _public_converted_prompt(prepared["converted"]),
                    "assembled_summary": assembled_summary,
                    "preview_layout": prepared["preview_layout"],
                    "backup_name": backup_name,
                    "preview_image": "",
                },
                preview_image_bytes=final_img_bytes,
            )
            history_written = True
            print(
                f"[NAI_COMPAT] 응답 완료: id={entry_id}, family={target['family']}, mode={prepared['output_mode']}, "
                f"llm={prepared['elapsed_llm']:.1f}s, gen={elapsed_gen:.1f}s, zip={len(zip_bytes):,}B"
            )
            return web.Response(
                body=zip_bytes,
                status=200,
                headers={
                    "Content-Type": "application/zip",
                    "Content-Disposition": 'attachment; filename="images.zip"',
                },
            )
        except web.HTTPException:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error_text = str(exc) or f"{type(exc).__name__}"
            print(f"[NAI_COMPAT] 요청 처리 실패: id={entry_id}, error={error_text}")
            traceback.print_exc()
            target_info = (prepared or {}).get("target") or {}
            await asyncio.to_thread(
                record_nai_compat_history,
                project_root,
                {
                    "id": entry_id,
                    "created_at": created_at,
                    "status": "failed",
                    "error": error_text,
                    "dry_run": False,
                    "model_family": target_info.get("family", ""),
                    "output_mode": (prepared or {}).get("output_mode", ""),
                    "convert_mode": (prepared or {}).get(
                        "convert_mode",
                        normalize_convert_mode(settings.get("convert_mode"), legacy_llm_enabled=settings.get("llm_convert_enabled")),
                    ),
                    "llm_convert_enabled": bool((prepared or {}).get("llm_convert_enabled", settings.get("llm_convert_enabled", True))),
                    "model_preset_id": target_info.get("preset_id", ""),
                    "model_preset_name": target_info.get("preset_name", ""),
                    "elapsed_llm": (prepared or {}).get("elapsed_llm", 0.0),
                    "elapsed_gen": 0.0,
                    "seed": (prepared or {}).get("seed"),
                    "requested_size": [parsed_request["width"], parsed_request["height"]],
                    "generated_size": list((prepared or {}).get("generated_size") or [parsed_request["width"], parsed_request["height"]]),
                    "nai_input": input_summary,
                    "converted_prompt": _public_converted_prompt((prepared or {}).get("converted")),
                    "assembled_summary": (
                        _summarize_assembled_document(prepared["document"], target_info["family"])
                        if prepared and target_info.get("family")
                        else None
                    ),
                    "preview_layout": (prepared or {}).get("preview_layout"),
                    "backup_name": "",
                    "preview_image": "",
                },
            )
            history_written = True
            return _json_utf8(
                {"statusCode": 500, "message": "Image generation failed."},
                status=500,
            )
        finally:
            active_requests.discard(entry_id)
            try:
                await asyncio.shield(notify_activity(history_updated=history_written))
            except asyncio.CancelledError:
                pass

    async def handle_user_subscription(request: web.Request) -> web.Response:
        settings = await asyncio.to_thread(load_nai_compat_settings, project_root)
        if not settings.get("enabled", True):
            return web.json_response({"statusCode": 503, "message": "NAI → Comfy 비활성화됨"}, status=503)
        return web.json_response({
            "tier": 3,
            "active": True,
            "expiresAt": 4102444800,
            "perks": {"maxPriorityActions": 1000, "unlimitedImageGeneration": True},
            "trainingStepsLeft": {"fixedTrainingStepsLeft": 10000, "purchasedTrainingSteps": 0},
        })

    async def handle_user_data(request: web.Request) -> web.Response:
        settings = await asyncio.to_thread(load_nai_compat_settings, project_root)
        if not settings.get("enabled", True):
            return web.json_response({"statusCode": 503, "message": "NAI → Comfy 비활성화됨"}, status=503)
        return web.json_response({
            "subscription": {
                "tier": 3,
                "active": True,
                "expiresAt": 4102444800,
                "trainingStepsLeft": {"fixedTrainingStepsLeft": 10000, "purchasedTrainingSteps": 0},
            }
        })

    # ─── Local Settings UI APIs (port 28201 only via /api/illust/nai-compat/*) ───

    async def handle_get_settings(request: web.Request) -> web.Response:
        settings = await asyncio.to_thread(load_nai_compat_settings, project_root)
        return web.json_response({
            "settings": settings,
            "moss_reference_available": bool(workflow_profiles.MOSS_REFERENCE_ENABLED),
            "llm_routing": _routing_summary(server),
            "active_count": len(active_requests),
        }, headers={"Cache-Control": "no-store"})

    async def handle_save_settings(request: web.Request) -> web.Response:
        try:
            body = await request.json()
            updated = await asyncio.to_thread(save_nai_compat_settings, project_root, body)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"error": f"설정 저장 실패: {exc}"}, status=500)
        return web.json_response({
            "settings": updated,
            "moss_reference_available": bool(workflow_profiles.MOSS_REFERENCE_ENABLED),
            "llm_routing": _routing_summary(server),
        }, headers={"Cache-Control": "no-store"})

    async def handle_test_convert(request: web.Request) -> web.Response:
        test_id = f"test-{uuid.uuid4().hex[:8]}"
        active_requests.add(test_id)
        await notify_activity()
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("테스트 요청은 JSON 객체여야 합니다.")
            settings = await asyncio.to_thread(load_nai_compat_settings, project_root)
            if isinstance(body.get("settings_override"), dict):
                settings = validate_nai_compat_patch(body["settings_override"], settings)
            nai_payload = body.get("payload") if isinstance(body.get("payload"), dict) else body
            parsed_request = await asyncio.to_thread(parse_nai_request, nai_payload)
            prepared = await prepare_nai_document(parsed_request, settings)
            target = prepared["target"]
            assembled_summary = _summarize_assembled_document(prepared["document"], target["family"])
            return web.json_response({
                "success": True,
                "model_family": target["family"],
                "model_preset_name": target["preset_name"],
                "output_mode": prepared["output_mode"],
                "convert_mode": prepared.get("convert_mode", DEFAULT_NAI_CONVERT_MODE),
                "llm_convert_enabled": bool(prepared.get("llm_convert_enabled", True)),
                "elapsed_llm": prepared["elapsed_llm"],
                "requested_size": list(prepared["requested_size"]),
                "generated_size": list(prepared["generated_size"]),
                "restored_to_requested_size": bool(prepared["restored_to_requested_size"]),
                "seed": prepared["seed"],
                "nai_input": _summarize_nai_input(parsed_request),
                "converted_prompt": _public_converted_prompt(prepared["converted"]),
                "assembled_summary": assembled_summary,
                "preview_layout": prepared["preview_layout"],
            }, headers={"Cache-Control": "no-store"})
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            print(f"[NAI_COMPAT] 변환 테스트 실패: {exc}")
            traceback.print_exc()
            return web.json_response({"error": str(exc)}, status=500)
        finally:
            active_requests.discard(test_id)
            try:
                await asyncio.shield(notify_activity())
            except asyncio.CancelledError:
                pass

    async def handle_get_history(request: web.Request) -> web.Response:
        entries = await asyncio.to_thread(load_nai_compat_history, project_root)
        return web.json_response({
            "entries": entries,
            "active_count": len(active_requests),
        }, headers={"Cache-Control": "no-store"})

    async def handle_history_image(request: web.Request) -> web.Response:
        entry_id = str(request.match_info.get("entry_id") or "").strip()
        if not re.fullmatch(r"nai-[a-f0-9]{12}", entry_id):
            raise web.HTTPNotFound()
        entries = await asyncio.to_thread(load_nai_compat_history, project_root)
        entry = next((item for item in entries if item.get("id") == entry_id), None)
        if not entry:
            raise web.HTTPNotFound()
        backup_name = str(entry.get("backup_name") or "").strip()
        if backup_name:
            backup_path = (
                server.find_backup_file(backup_name, ".webp", workshop="illustration")
                or server.find_backup_file(backup_name, ".avif", workshop="illustration")
                or server.find_backup_file(backup_name, ".png", workshop="illustration")
            )
            if backup_path and Path(backup_path).is_file():
                return web.FileResponse(backup_path)
        preview_name = str(entry.get("preview_image") or "").strip()
        if preview_name:
            candidate = (_history_images_dir(project_root) / Path(preview_name).name).resolve()
            if candidate.is_relative_to(_history_images_dir(project_root).resolve()) and candidate.is_file():
                return web.FileResponse(candidate)
        raise web.HTTPNotFound()

    async def handle_clear_history(request: web.Request) -> web.Response:
        await asyncio.to_thread(clear_nai_compat_history, project_root)
        return web.json_response({"entries": []}, headers={"Cache-Control": "no-store"})

    generation_presets = NaiCompatGenerationPresets(server.CONFIG_FILE)

    async def handle_generation_presets(request: web.Request) -> web.Response:
        headers = {"Cache-Control": "no-store"}
        try:
            if request.method == "GET":
                result = await asyncio.to_thread(generation_presets.snapshot)
            else:
                body = await request.json()
                result = await asyncio.to_thread(generation_presets.mutate, body)
            return web.json_response(result, headers=headers)
        except NaiCompatPresetConflict as exc:
            return web.json_response({"error": str(exc)}, status=409, headers=headers)
        except (ValueError, TypeError, OverflowError) as exc:
            return web.json_response({"error": str(exc)}, status=400, headers=headers)
        except OSError:
            return web.json_response({"error": "프리셋 파일을 읽거나 저장할 수 없습니다."}, status=500, headers=headers)

    # External NovelAI routes
    server.app.router.add_post("/ai/generate-image", handle_generate_image)
    server.app.router.add_post("/nai/ai/generate-image", handle_generate_image)
    server.app.router.add_get("/user/subscription", handle_user_subscription)
    server.app.router.add_get("/user/data", handle_user_data)

    # Local settings & diagnostics routes
    server.app.router.add_get("/api/nai-compat/settings", handle_get_settings)
    server.app.router.add_post("/api/nai-compat/settings", handle_save_settings)
    server.app.router.add_get("/api/nai-compat/generation-presets", handle_generation_presets)
    server.app.router.add_post("/api/nai-compat/generation-presets", handle_generation_presets)
    server.app.router.add_post("/api/nai-compat/test-convert", handle_test_convert)
    server.app.router.add_get("/api/nai-compat/history", handle_get_history)
    server.app.router.add_get("/api/nai-compat/history/{entry_id}/image", handle_history_image)
    server.app.router.add_post("/api/nai-compat/history/clear", handle_clear_history)
