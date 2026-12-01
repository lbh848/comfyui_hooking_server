"""Reference-asset selection shared by server previews.

The ComfyUI custom node owns the image decoding and node execution; this helper
only mirrors the selected asset IDs for the application's flow previews.
"""
from __future__ import annotations

import math


REFERENCE_REFS = ("body", "face")
MOSS_REFERENCE_DELIVERY_MODES = frozenset({"none", "face_only", "face", "representative", "llm"})
SNAPREF_SETTING_FIELDS = {
    "snapref_enabled": "enabled",
    "snapref_preprocess": "preprocess",
    "snapref_strength": "strength",
    "snapref_strength_scale": "strength_scale",
    "snapref_fidelity": "fidelity",
    "snapref_secondary_reference": "secondary_reference",
    "snapref_primary_reference": "primary_reference",
    "snapref_detailer_reference": "detailer_reference",
    "snapref_mode": "mode",
    "snapref_megapixels": "megapixels",
    "moss_ref_enabled": "moss_enabled",
    "moss_ref_strength": "moss_strength",
    "moss_ref_fidelity": "moss_fidelity",
    "moss_ref_primary_reference": "moss_primary_reference",
    "moss_ref_megapixels": "moss_megapixels",
}


def build_snapref_payload(settings: dict) -> dict:
    """Build the canonical SNAPREF control payload from resolved bot drawing settings."""
    moss_delivery = str(settings.get("moss_ref_primary_reference") or "").strip()
    if moss_delivery not in MOSS_REFERENCE_DELIVERY_MODES:
        moss_delivery = "none"
    return {
        "enabled": bool(settings.get("snapref_enabled", False)),
        "preprocess": settings.get("snapref_preprocess", "none"),
        "strength": settings.get("snapref_strength", 1.0),
        "strength_scale": "linear",
        "fidelity": settings.get("snapref_fidelity", 1.0),
        "secondary_reference": settings.get("snapref_secondary_reference", "none"),
        "primary_reference": settings.get("snapref_primary_reference", ""),
        "detailer_reference": settings.get("snapref_detailer_reference", ""),
        "model": "snapref_v2a_pre2.safetensors",
        "mode": settings.get("snapref_mode", "char"),
        "megapixels": settings.get("snapref_megapixels", 1.0),
        "moss_enabled": bool(settings.get("moss_ref_enabled", False)),
        "moss_strength": settings.get("moss_ref_strength", 1.0),
        "moss_fidelity": settings.get("moss_ref_fidelity", 1.0),
        "moss_primary_reference": moss_delivery,
        "moss_megapixels": settings.get("moss_ref_megapixels", 0.5),
    }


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
            return "face_only" if ref == "face" else "none"
        return mode
    return reference_stage_delivery(settings, "first", ref)


def reference_stage_delivery(settings, stage, ref=None):
    key = "detailer_reference" if stage in {"face", "eye"} else "primary_reference"
    mode = settings.get(key) or settings.get("secondary_reference", "none")
    if mode == "llm":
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
    return images
