"""Dynamic image-size options for general illustration when LLM size selection is enabled.

Pixel budgets follow the ComfyUI/Soya megapixel convention (1.0 MP = 1024 * 1024 =
1,048,576 px), so 1.0 MP maps directly to 1024x1024. Every resolved width and height
is rounded to a multiple of 16 within [256, 4096].
"""
from __future__ import annotations

import math

LLM_IMAGE_SIZE_MIN_MEGAPIXELS = 0.25
LLM_IMAGE_SIZE_MAX_MEGAPIXELS = 4.0
LLM_IMAGE_SIZE_DEFAULT_MEGAPIXELS = 1.0
LLM_IMAGE_SIZE_STEP_MEGAPIXELS = 0.05
LLM_IMAGE_SIZE_MIN_SIDE = 256
LLM_IMAGE_SIZE_MAX_SIDE = 4096
LLM_IMAGE_SIZE_MULTIPLE = 16
PIXELS_PER_MEGAPIXEL = 1024 * 1024

# Aspect-ratio presets offered to the LLM at the user's target megapixel budget,
# ordered from tall portrait to wide landscape.
LLM_IMAGE_ASPECT_RATIOS = (
    ("9:16", 9, 16, "tall portrait"),
    ("2:3", 2, 3, "portrait"),
    ("3:4", 3, 4, "soft portrait"),
    ("1:1", 1, 1, "square"),
    ("4:3", 4, 3, "soft landscape"),
    ("3:2", 3, 2, "landscape"),
    ("16:9", 16, 9, "wide landscape"),
)

LLM_IMAGE_ASPECT_RATIO_TOKENS = tuple(label for label, _, _, _ in LLM_IMAGE_ASPECT_RATIOS)
DEFAULT_LLM_IMAGE_ASPECT_RATIOS = ",".join(LLM_IMAGE_ASPECT_RATIO_TOKENS)
_ASPECT_RATIO_BY_TOKEN = {label.lower(): label for label in LLM_IMAGE_ASPECT_RATIO_TOKENS}


def parse_llm_image_size_aspect_ratios(value) -> list[str]:
    """Return selected aspect ratios in canonical order, or [] if none are valid."""
    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        return []
    wanted: set[str] = set()
    for item in items:
        if isinstance(item, bool) or not isinstance(item, str):
            continue
        token = item.strip().lower().replace("：", ":").replace(" ", "")
        canonical = _ASPECT_RATIO_BY_TOKEN.get(token)
        if canonical is not None:
            wanted.add(canonical)
    return [label for label in LLM_IMAGE_ASPECT_RATIO_TOKENS if label in wanted]


def normalize_llm_image_size_aspect_ratios(value) -> str:
    """Normalize saved or incoming aspect ratios into a canonical non-empty CSV string."""
    selected = parse_llm_image_size_aspect_ratios(value)
    return ",".join(selected) if selected else DEFAULT_LLM_IMAGE_ASPECT_RATIOS


def normalize_llm_image_size_megapixels(value) -> float:
    """Clamp a saved or incoming megapixel value into the supported range."""
    if isinstance(value, bool):
        return LLM_IMAGE_SIZE_DEFAULT_MEGAPIXELS
    try:
        megapixels = float(value)
    except (TypeError, ValueError):
        return LLM_IMAGE_SIZE_DEFAULT_MEGAPIXELS
    if not math.isfinite(megapixels):
        return LLM_IMAGE_SIZE_DEFAULT_MEGAPIXELS
    clamped = min(LLM_IMAGE_SIZE_MAX_MEGAPIXELS, max(LLM_IMAGE_SIZE_MIN_MEGAPIXELS, megapixels))
    return round(clamped, 3)


def snap_dimension(value: float) -> int:
    """Round a positive pixel dimension to the nearest multiple of 16.

    Uses half-up rounding (floor(x + 0.5)) so Python and JavaScript Math.round
    produce identical dimensions for every megapixel setting.
    """
    snapped = int(math.floor(value / float(LLM_IMAGE_SIZE_MULTIPLE) + 0.5)) * LLM_IMAGE_SIZE_MULTIPLE
    return min(LLM_IMAGE_SIZE_MAX_SIDE, max(LLM_IMAGE_SIZE_MIN_SIDE, snapped))


def size_for_aspect_ratio(megapixels: float, ratio_w: float, ratio_h: float) -> tuple[int, int]:
    """Compute a 16-multiple (width, height) matching the target MP and ratio."""
    mp = normalize_llm_image_size_megapixels(megapixels)
    area = mp * PIXELS_PER_MEGAPIXEL
    ratio = float(ratio_w) / float(ratio_h)
    width = snap_dimension(math.sqrt(area * ratio))
    height = snap_dimension(math.sqrt(area / ratio))
    return (width, height)


def llm_image_size_options(
    megapixels: float = LLM_IMAGE_SIZE_DEFAULT_MEGAPIXELS,
    aspect_ratios=None,
) -> list[dict]:
    """Return deduplicated candidate sizes for prompts and UI previews."""
    mp = normalize_llm_image_size_megapixels(megapixels)
    allowed = set(parse_llm_image_size_aspect_ratios(aspect_ratios)) if aspect_ratios is not None else set()
    entries = [item for item in LLM_IMAGE_ASPECT_RATIOS if item[0] in allowed] if allowed else list(LLM_IMAGE_ASPECT_RATIOS)
    seen: set[tuple[int, int]] = set()
    options: list[dict] = []
    for label, rw, rh, orientation in entries:
        width, height = size_for_aspect_ratio(mp, rw, rh)
        if (width, height) in seen:
            continue
        seen.add((width, height))
        options.append({
            "aspect": label,
            "orientation": orientation,
            "width": width,
            "height": height,
        })
    return options


def llm_image_size_options_for_canvas(canvas_sizes: dict | None) -> list[dict]:
    """Return candidate sizes filtered by the canvas_sizes MP budget and selected ratios."""
    return llm_image_size_options(
        llm_image_size_megapixels(canvas_sizes),
        aspect_ratios=llm_image_size_aspect_ratios(canvas_sizes),
    )


def llm_image_size_config() -> dict:
    """Metadata exposed to the settings UI so frontend and backend stay aligned."""
    return {
        "min_megapixels": LLM_IMAGE_SIZE_MIN_MEGAPIXELS,
        "max_megapixels": LLM_IMAGE_SIZE_MAX_MEGAPIXELS,
        "default_megapixels": LLM_IMAGE_SIZE_DEFAULT_MEGAPIXELS,
        "step_megapixels": LLM_IMAGE_SIZE_STEP_MEGAPIXELS,
        "min_side": LLM_IMAGE_SIZE_MIN_SIDE,
        "max_side": LLM_IMAGE_SIZE_MAX_SIDE,
        "multiple": LLM_IMAGE_SIZE_MULTIPLE,
        "pixels_per_megapixel": PIXELS_PER_MEGAPIXEL,
        "default_aspect_ratios": list(LLM_IMAGE_ASPECT_RATIO_TOKENS),
        "aspect_ratios": [
            {"aspect": label, "ratio_w": rw, "ratio_h": rh, "orientation": orientation}
            for label, rw, rh, orientation in LLM_IMAGE_ASPECT_RATIOS
        ],
    }


def is_llm_image_size_enabled(canvas_sizes: dict | None) -> bool:
    return isinstance(canvas_sizes, dict) and bool(canvas_sizes.get("llm_image_size_enabled"))


def llm_image_size_megapixels(canvas_sizes: dict | None) -> float:
    if not isinstance(canvas_sizes, dict):
        return LLM_IMAGE_SIZE_DEFAULT_MEGAPIXELS
    return normalize_llm_image_size_megapixels(canvas_sizes.get("llm_image_size_megapixels"))


def llm_image_size_aspect_ratios(canvas_sizes: dict | None) -> list[str]:
    if isinstance(canvas_sizes, dict):
        selected = parse_llm_image_size_aspect_ratios(canvas_sizes.get("llm_image_size_aspect_ratios"))
        if selected:
            return selected
    return list(LLM_IMAGE_ASPECT_RATIO_TOKENS)


def llm_image_size_pairs(canvas_sizes: dict | None) -> list[list[int]]:
    return [
        [item["width"], item["height"]]
        for item in llm_image_size_options_for_canvas(canvas_sizes)
    ]


def default_llm_image_size(canvas_sizes: dict | None, *, character_count: int = 1) -> tuple[int, int]:
    """Fallback size within the user's MP budget and selected ratios when the LLM omits image_size."""
    options = llm_image_size_options_for_canvas(canvas_sizes)
    if character_count >= 2:
        preferred_aspect = "4:3"
        target_ratio = 4.0 / 3.0
    else:
        preferred_aspect = "1:1"
        target_ratio = 1.0
    for option in options:
        if option["aspect"] == preferred_aspect:
            return (option["width"], option["height"])
    target_log_ratio = math.log(target_ratio)
    best = min(
        options,
        key=lambda item: abs(math.log(item["width"] / item["height"]) - target_log_ratio),
    )
    return (best["width"], best["height"])


def parse_image_size_value(value, *, aspect_options: list[dict] | None = None) -> tuple[int, int] | None:
    """Parse ``{"width": W, "height": H}``, ``[W, H]``, ``"WxH"``, or aspect tokens like ``"2:3"``."""
    if isinstance(value, dict):
        raw_w, raw_h = value.get("width"), value.get("height")
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        raw_w, raw_h = value[0], value[1]
    elif isinstance(value, str):
        token = value.strip().lower().replace("×", "x").replace(" ", "")
        if not token:
            return None
        if ":" in token:
            for option in aspect_options or ():
                if str(option.get("aspect") or "").strip().lower() == token:
                    return (int(option["width"]), int(option["height"]))
            parts = token.split(":")
            if len(parts) == 2:
                try:
                    rw, rh = float(parts[0]), float(parts[1])
                except ValueError:
                    return None
                if rw > 0 and rh > 0 and math.isfinite(rw) and math.isfinite(rh):
                    return (max(16, int(round(rw * 100))), max(16, int(round(rh * 100))))
            return None
        parts = token.split("x")
        if len(parts) != 2:
            return None
        raw_w, raw_h = parts[0], parts[1]
    else:
        return None
    if isinstance(raw_w, bool) or isinstance(raw_h, bool):
        return None
    try:
        width = int(round(float(raw_w)))
        height = int(round(float(raw_h)))
    except (TypeError, ValueError):
        return None
    if width < 16 or height < 16:
        return None
    return (width, height)


def resolve_llm_chosen_image_size(
    raw_value,
    canvas_sizes: dict | None,
    *,
    character_count: int = 1,
) -> tuple[int, int]:
    """Resolve an LLM-selected image_size strictly onto the configured MP candidate list.

    Exact matches pass through unchanged. Out-of-list dimensions (for example,
    standard SDXL buckets or oversized hallucinations) snap to the closest
    candidate by log aspect-ratio distance so VRAM budgets are never exceeded.
    """
    options = llm_image_size_options_for_canvas(canvas_sizes)
    parsed = parse_image_size_value(raw_value, aspect_options=options)
    if parsed is None:
        return default_llm_image_size(canvas_sizes, character_count=character_count)
    width, height = parsed
    for option in options:
        if option["width"] == width and option["height"] == height:
            return (width, height)
    target_log_ratio = math.log(width / height)
    best = min(
        options,
        key=lambda item: abs(math.log(item["width"] / item["height"]) - target_log_ratio),
    )
    return (best["width"], best["height"])
