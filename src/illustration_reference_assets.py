"""Reference-asset selection shared by server previews.

The ComfyUI custom node owns the image decoding and node execution; this helper
only mirrors the selected asset IDs for the application's flow previews.
"""
from __future__ import annotations

import math


REFERENCE_REFS = ("body", "face")
AGGREGATED_REFERENCE_REFS = ("body", "face", "both")
MOSS_REFERENCE_DELIVERY_MODES = frozenset({"none", "face_only", "face", "representative", "llm"})
DEFAULT_SNAPREF_CACHE_MAX = 40
MAX_SNAPREF_CACHE_MAX = 128
SNAPREF_DUO_MAX_CHARACTERS = 2
SNAPREF_SETTING_FIELDS = {
    "snapref_enabled": "enabled",
    "snapref_bbox_enabled": "bbox_enabled",
    "snapref_preprocess": "preprocess",
    "snapref_strength": "strength",
    "snapref_strength_scale": "strength_scale",
    "snapref_fidelity": "fidelity",
    "snapref_secondary_reference": "secondary_reference",
    "snapref_primary_reference": "primary_reference",
    "snapref_detailer_reference": "detailer_reference",
    "snapref_mode": "mode",
    "snapref_megapixels": "megapixels",
    "snapref_cache_max": "cache_max",
    "moss_ref_enabled": "moss_enabled",
    "moss_ref_strength": "moss_strength",
    "moss_ref_fidelity": "moss_fidelity",
    "moss_ref_primary_reference": "moss_primary_reference",
    "moss_ref_megapixels": "moss_megapixels",
    "moss_ref_cache_max": "moss_cache_max",
}


def normalize_snapref_cache_max(value, default: int = DEFAULT_SNAPREF_CACHE_MAX) -> int:
    """Normalize SnapRef reference CPU cache limit into ``[0, MAX_SNAPREF_CACHE_MAX]``."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        parsed = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            parsed = int(text)
        except ValueError:
            return default
    else:
        return default
    return max(0, min(MAX_SNAPREF_CACHE_MAX, parsed))


def build_snapref_payload(settings: dict) -> dict:
    """Build the canonical SNAPREF control payload from resolved bot drawing settings."""
    moss_delivery = str(settings.get("moss_ref_primary_reference") or "").strip()
    if moss_delivery not in MOSS_REFERENCE_DELIVERY_MODES:
        moss_delivery = "none"
    return {
        "enabled": bool(settings.get("snapref_enabled", False)),
        "bbox_enabled": bool(settings.get("snapref_bbox_enabled", True)),
        "preprocess": settings.get("snapref_preprocess", "none"),
        "strength": settings.get("snapref_strength", 1.0),
        "strength_scale": "linear",
        "fidelity": settings.get("snapref_fidelity", 1.0),
        "secondary_reference": settings.get("snapref_secondary_reference", "none"),
        "primary_reference": settings.get("snapref_primary_reference", ""),
        "detailer_reference": settings.get("snapref_detailer_reference", ""),
        "model": "snapref_v3.safetensors",
        "mode": settings.get("snapref_mode", "char"),
        "megapixels": settings.get("snapref_megapixels", 1.0),
        "cache_max": normalize_snapref_cache_max(settings.get("snapref_cache_max")),
        "moss_enabled": bool(settings.get("moss_ref_enabled", False)),
        "moss_strength": settings.get("moss_ref_strength", 1.0),
        "moss_fidelity": settings.get("moss_ref_fidelity", 1.0),
        "moss_primary_reference": moss_delivery,
        "moss_megapixels": settings.get("moss_ref_megapixels", 0.5),
        "moss_cache_max": normalize_snapref_cache_max(settings.get("moss_ref_cache_max")),
    }


def snapref_character_active(settings) -> bool:
    """Whether ANIMA character SnapRef is enabled with positive strength."""
    if not isinstance(settings, dict) or not settings.get("enabled"):
        return False
    if settings.get("strength_scale") == "linear" and float(settings.get("strength", 1.0)) <= 0:
        return False
    return True


def should_bypass_anima_bbox(
    snapref_settings,
    *,
    char_count: int,
    has_panels: bool = False,
    has_dialogue_mask: bool = False,
    has_anima_char_loras: bool = False,
    composite: bool = False,
) -> tuple[bool, str]:
    """Single source of truth for ANIMA BBOX regional-mask bypass under SnapRef v3.

    When ``bbox_enabled`` is False and ANIMA SnapRef is active, 1-2 character scenes
    skip regional BBOX masks so body/pose freedom is unconstrained and SnapRef v3's
    native two-character (duo) branch separates 2 characters. 3+ characters or active
    multi-character Anima LoRAs retain BBOX masks because SnapRef v3 duo supports at
    most 2 characters and global character LoRAs would bleed across people.
    """
    if composite:
        return False, "composite"
    if has_panels or has_dialogue_mask:
        return False, "panels"
    if not snapref_character_active(snapref_settings):
        return False, "snapref_inactive"
    if snapref_settings.get("bbox_enabled", True):
        return False, "bbox_enabled"
    if char_count <= 0:
        return False, "no_characters"
    if char_count > SNAPREF_DUO_MAX_CHARACTERS:
        return False, "exceeds_duo_limit"
    if char_count >= 2 and has_anima_char_loras:
        return False, "multi_char_anima_lora"
    return True, "snapref_bbox_disabled"


def moss_reference_enabled(settings) -> bool:
    """Read MOSS reference activation, falling back to generic enabled for asset/legacy documents."""
    if not isinstance(settings, dict):
        return False
    if "moss_enabled" in settings:
        return bool(settings.get("moss_enabled"))
    return bool(settings.get("enabled"))


def moss_reference_strength(settings) -> float:
    """Read MOSS reference strength, falling back to generic strength for asset/legacy documents."""
    if not isinstance(settings, dict):
        return 1.0
    raw = settings["moss_strength"] if "moss_strength" in settings else settings.get("strength", 1.0)
    return float(raw)


def moss_reference_fidelity(settings) -> float:
    """Read MOSS reference fidelity (0..1), falling back to generic fidelity for asset/legacy documents."""
    if not isinstance(settings, dict):
        return 1.0
    raw = settings["moss_fidelity"] if "moss_fidelity" in settings else settings.get("fidelity", 1.0)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(value):
        return 1.0
    return min(1.0, max(0.0, value))


def moss_reference_cache_max(settings) -> int:
    """Read MOSS reference CPU cache limit, falling back to generic cache_max or default 5."""
    if not isinstance(settings, dict):
        return DEFAULT_SNAPREF_CACHE_MAX
    raw = settings["moss_cache_max"] if "moss_cache_max" in settings else settings.get("cache_max")
    return normalize_snapref_cache_max(raw)


def moss_reference_active(settings) -> bool:
    """Whether MOSS reference should run for this SNAPREF control block."""
    if not moss_reference_enabled(settings):
        return False
    strength = moss_reference_strength(settings)
    if "moss_strength" in settings or settings.get("strength_scale") == "linear":
        return strength > 0
    return True


def moss_reference_delivery(settings, ref=None) -> str:
    """Select MOSS reference delivery mode, keeping MOSS independent of ANIMA stage delivery."""
    if not isinstance(settings, dict):
        return "none"
    if "moss_primary_reference" in settings:
        raw = str(settings.get("moss_primary_reference") or "").strip()
        mode = raw if raw in MOSS_REFERENCE_DELIVERY_MODES else "none"
        if mode == "llm":
            if ref == "both":
                return "face"
            return "face_only" if ref == "face" else "none"
        return mode
    return reference_stage_delivery(settings, "first", ref)


def reference_stage_delivery(settings, stage, ref=None):
    key = "detailer_reference" if stage in {"face", "eye"} else "primary_reference"
    mode = settings.get(key) or settings.get("secondary_reference", "none")
    if mode == "llm":
        if ref == "both":
            return "face"
        return "face_only" if ref == "face" else "none"
    return ("face_only" if stage in {"face", "eye"} else "none") if mode == "stage" else mode


def stage_reference_assets(payload, stage):
    """Select reference asset IDs for both execution and flow previews."""
    settings = payload["fields"].get("SNAPREF", {})
    if (not settings.get("enabled")
            or settings.get("strength_scale") == "linear" and float(settings.get("strength", 1.0)) <= 0):
        return {}
    grouped = {}
    for item in settings.get("references", []):
        grouped.setdefault(item["CHAR"], []).append(item)
    images = {}
    for name, refs in grouped.items():
        general, faces = [], []
        for index, item in enumerate(refs):
            # Older saved JSON represents a secondary face as a plain asset.
            is_face = item.get("role") == "face" or (index == 1 and "role" not in item
                       and settings.get("secondary_reference") == "face")
            if item.get("face_asset"):
                faces.append(item["face_asset"])
            (faces if is_face else general).append(item["asset"])
        mode = reference_stage_delivery(settings, stage, refs[0].get("ref"))
        if mode == "face_only":
            keys = faces[:1] if faces else general[:1]
        elif mode == "face":
            keys = general[:1] + faces[:1]
        elif mode == "representative":
            keys = general[:2]
        else:
            keys = general[:1]
        if keys:
            images[name] = list(dict.fromkeys(keys))
    multi = payload["fields"].get("MULTI_CHAR", {})
    if (
        not multi.get("enable")
        and settings.get("two_characters")
        and stage in {"first", "hires", "hand"}
        and len(images) > 1
    ):
        # SnapRef v3 duo mode encodes one image per character (up to two characters).
        return {
            name: keys[:1]
            for name, keys in list(images.items())[:SNAPREF_DUO_MAX_CHARACTERS]
            if keys
        }
    return images
