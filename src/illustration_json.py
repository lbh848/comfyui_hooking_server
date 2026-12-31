"""Self-contained JSON transport for the illustration V2 workflows.

The editor's tagged draft format is accepted at the server boundary only.
Comfy nodes receive one JSON document, including every required input asset.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import logging
import math
import mimetypes
import re
from pathlib import Path
import workflow_profiles

from illustration_reference_assets import (
    AGGREGATED_REFERENCE_REFS,
    REFERENCE_REFS,
    moss_reference_active,
    moss_reference_cache_max,
    moss_reference_delivery,
    moss_reference_fidelity,
    moss_reference_strength,
    reference_stage_delivery,
)
from modes.prompt_path_normalizer import _CONTROL_BLOCK_HEADER_RE, _normalize_payload_paths
from style_ref_storage import (
    STYLE_REF_KEY,
    default_style_ref,
    embed_style_ref_images,
    enabled_style_ref,
    normalize_style_ref,
    validate_style_ref,
)

SCHEMA = "soya.illustration.v2"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
JSON_FIELDS = {"CACHE_PATH", "FACE_ID_DIR", "LORA_DATA", "FACE_LORA_DATA",
               "STYLE_LORA_DATA", "STYLE_REF", "CHAR_FACE_TAG_INFORM", "MULTI_CHAR", "SNAPREF"}
JSON_FIELDS.update({"ANIMA_FIRST_SAMPLER", "ANIMA_HIRESFIX", "ILXL_HIRESFIX"} | {
    f"{model}_{stage}_DETAILER" for model in ("ANIMA", "ILXL") for stage in ("FACE", "HAND", "EYE")
})
FLOAT_FIELDS = {"FACE_CROP_TOP", "FACE_CROP_BOTTOM", "HRF_SIZE", "FACE_ID_STR"}
INT_FIELDS = {"IMG_W", "IMG_H", "SEED"}
FIRST_SAMPLER_MODES = ("KSampler", "FAST", "SpectrumKSamplerModGuidance")
FIRST_SAMPLER_NUMERIC_CONTROLS = {"spd_scale": (0.25, 1.0), "spd_sigma": (0.0, 1.0)}
FIRST_SAMPLER_CONTROLS = ("sampler_mode", "sage_attention", *FIRST_SAMPLER_NUMERIC_CONTROLS)
CLIP_DEVICES = ("gpu", "default", "cpu")
DEFAULT_CLIP_DEVICE = "gpu"
MOSS_CHARACTER_ROUTING_KEY = "workflow.character_routing"
MOSS_CHARACTER_ROUTING_MODES = ("attention", "bbox")
DEFAULT_MOSS_CHARACTER_ROUTING = "attention"
NAG_KEY = "workflow.nag"
NAG_NUMERIC_CONTROLS = {
    "scale": (1.0, 10.0),
    "alpha": (0.0, 1.0),
    "tau": (1.0, 10.0),
}
DEFAULT_NAG_SCALE = 3.0
DEFAULT_NAG_TAU = 2.5
DEFAULT_ANIMA_NAG_ALPHA = 0.3
DEFAULT_MOSS_NAG_ALPHA = 0.25
COMMON_ARTIST_KEY = "workflow.artist_tags"
_COMMON_ARTIST_BASES = ("anima", "sdxl", "moss")
_COMMON_ARTIST_ENTRY_FIELDS = {"name", "BASE", "tags", "enabled"}
_MAX_COMMON_ARTIST_NAME = 120
_MAX_COMMON_ARTIST_TAGS = 4000
REFERENCE_PREPROCESS_LABELS = {
    "none": "전처리 없음", "lineart": "선만 따기(흑백)",
    "lineart_color": "선만 따기(원본 색상)", "grayscale": "흑백화",
}


def default_common_artist_tags() -> dict:
    return {"list": []}


def normalize_common_artist_tags(value) -> dict:
    if not isinstance(value, dict):
        return default_common_artist_tags()
    merged = copy.deepcopy(value)
    if isinstance(merged.get("list"), list):
        normalized_items = []
        for item in merged["list"]:
            if not isinstance(item, dict):
                normalized_items.append(item)
                continue
            entry = copy.deepcopy(item)
            entry.setdefault("name", "")
            entry.setdefault("tags", "")
            entry.setdefault("enabled", True)
            normalized_items.append(entry)
        merged["list"] = normalized_items
    return merged


def validate_common_artist_tags(value) -> None:
    if not isinstance(value, dict) or set(value) != {"list"} or not isinstance(value["list"], list):
        raise ValueError("공통 아티스트 태그 설정에는 list 배열이 필요합니다.")
    for item in value["list"]:
        if (not isinstance(item, dict) or set(item) - _COMMON_ARTIST_ENTRY_FIELDS
                or item.get("BASE") not in _COMMON_ARTIST_BASES
                or not isinstance(item.get("name", ""), str)
                or len(item.get("name", "")) > _MAX_COMMON_ARTIST_NAME
                or not isinstance(item.get("tags", ""), str)
                or len(item.get("tags", "")) > _MAX_COMMON_ARTIST_TAGS
                or not isinstance(item.get("enabled", True), bool)):
            raise ValueError("공통 아티스트 태그의 이름·계열·태그·사용 여부를 확인하세요.")


def enabled_common_artist_list(value) -> list[dict]:
    """Return the common artist tag entries switched on in the preset editor."""
    items = value.get("list") if isinstance(value, dict) else value
    return [item for item in items or [] if isinstance(item, dict) and item.get("enabled", True) is not False]


def _has_balanced_brackets(text: str) -> bool:
    stack: list[str] = []
    closing_for = {"(": ")", "[": "]", "{": "}"}
    escaped = False
    for char in text or "":
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char in closing_for:
            stack.append(closing_for[char])
        elif char in closing_for.values():
            if not stack or char != stack[-1]:
                return False
            stack.pop()
    return not stack


def _split_common_artist_tags(text: str) -> list[str]:
    from modes.illust_prompt_builder import IllustPromptBuilder

    raw = str(text or "").strip()
    if not raw:
        return []
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) > 1 and all(_has_balanced_brackets(line) for line in lines):
        tags: list[str] = []
        for line in lines:
            tags.extend(IllustPromptBuilder._split_top_level_tags(line))
        return tags
    return IllustPromptBuilder._split_top_level_tags(raw)


def common_artist_tags_for_bases(value, bases: tuple[str, ...] = ("anima",)) -> list[str]:
    from modes.illust_prompt_builder import IllustPromptBuilder

    allowed = {base.strip().lower() for base in bases}
    collected: list[str] = []
    for item in enabled_common_artist_list(value):
        if str(item.get("BASE") or "anima").strip().lower() not in allowed:
            continue
        collected.extend(_split_common_artist_tags(item.get("tags", "")))
    return IllustPromptBuilder.deduplicate_tag_list(collected)


def _prepend_unique_tags(existing_text: str, additions: list[str]) -> str:
    from modes.illust_prompt_builder import IllustPromptBuilder

    existing = str(existing_text or "").strip()
    if not additions:
        return existing
    existing_keys = {
        IllustPromptBuilder._tag_identity_key(tag)
        for tag in IllustPromptBuilder._split_top_level_tags(existing)
        if tag.strip()
    }
    missing = [
        tag for tag in additions
        if (key := IllustPromptBuilder._tag_identity_key(tag)) and key not in existing_keys
    ]
    if not missing:
        return existing
    prefix = ", ".join(missing)
    return f"{prefix}, {existing}" if existing else prefix


def merge_common_artist_tags(fields: dict, defaults, *, anima_bases: tuple[str, ...] = ("anima",)) -> None:
    """Merge enabled common artist tags into V2 prompt fields without duplicates."""
    from modes.illust_prompt_builder import IllustPromptBuilder

    anima_tags = common_artist_tags_for_bases(defaults, anima_bases)
    if anima_tags:
        fields["ANIMA_ARTIST"] = ", ".join(IllustPromptBuilder.deduplicate_tag_list([
            *anima_tags,
            *IllustPromptBuilder._split_top_level_tags(str(fields.get("ANIMA_ARTIST") or "")),
        ]))
        if "ANIMA_CONTENT" in fields:
            fields["ANIMA_CONTENT"] = _prepend_unique_tags(str(fields.get("ANIMA_CONTENT") or ""), anima_tags)
        multi = fields.get("MULTI_CHAR")
        if isinstance(multi, dict) and multi.get("enable"):
            before_char = multi.setdefault("shared_tag", {}).setdefault("before_char", [])
            if isinstance(before_char, list):
                existing_keys = {
                    IllustPromptBuilder._tag_identity_key(tag)
                    for entry in before_char
                    if isinstance(entry, str)
                    for tag in IllustPromptBuilder._split_top_level_tags(entry)
                    if tag.strip()
                }
                missing = [
                    tag for tag in anima_tags
                    if (key := IllustPromptBuilder._tag_identity_key(tag)) and key not in existing_keys
                ]
                if missing:
                    before_char[:0] = missing

    sdxl_tags = common_artist_tags_for_bases(defaults, ("sdxl",))
    if sdxl_tags and ("SDXL_ARTIST" in fields or "SDXL_CONTENT" in fields):
        fields["SDXL_ARTIST"] = ", ".join(IllustPromptBuilder.deduplicate_tag_list([
            *sdxl_tags,
            *IllustPromptBuilder._split_top_level_tags(str(fields.get("SDXL_ARTIST") or "")),
        ]))
        if "SDXL_CONTENT" in fields:
            fields["SDXL_CONTENT"] = _prepend_unique_tags(str(fields.get("SDXL_CONTENT") or ""), sdxl_tags)


def _prepend_moss_summary_tags(moss: dict, tags: list[str]) -> None:
    if not tags or not isinstance(moss, dict):
        return
    summary = moss.setdefault("summary", {})
    if not isinstance(summary, dict):
        return
    caption = str(summary.get("caption") or "").strip()
    summary["caption"] = _prepend_unique_tags(caption, tags)


def default_nag_settings(family: str = "anima") -> dict:
    return {
        "enabled": False,
        "scale": DEFAULT_NAG_SCALE,
        "alpha": DEFAULT_MOSS_NAG_ALPHA if family == "moss" else DEFAULT_ANIMA_NAG_ALPHA,
        "tau": DEFAULT_NAG_TAU,
    }


def normalize_nag_settings(value, *, family: str = "anima") -> dict:
    defaults = default_nag_settings(family)
    if not isinstance(value, dict):
        return defaults
    result = dict(defaults)
    if isinstance(value.get("enabled"), bool):
        result["enabled"] = value["enabled"]
    for name, (minimum, maximum) in NAG_NUMERIC_CONTROLS.items():
        raw = value.get(name)
        if not isinstance(raw, bool) and isinstance(raw, (int, float)) and math.isfinite(raw):
            numeric = float(raw)
            if minimum <= numeric <= maximum:
                result[name] = numeric
    return result


def validate_nag_settings(value) -> None:
    expected = {"enabled", *NAG_NUMERIC_CONTROLS}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError("workflow.nag: NAG 설정 항목을 확인하세요.")
    if not isinstance(value.get("enabled"), bool):
        raise ValueError("workflow.nag.enabled: 켜기 또는 끄기를 선택하세요.")
    for name, (minimum, maximum) in NAG_NUMERIC_CONTROLS.items():
        setting = value.get(name)
        if (isinstance(setting, bool) or not isinstance(setting, (int, float))
                or not math.isfinite(setting) or not minimum <= setting <= maximum):
            raise ValueError(f"workflow.nag.{name}: {minimum:g}~{maximum:g} 사이의 숫자를 입력하세요.")


def normalize_clip_device(value, default: str = DEFAULT_CLIP_DEVICE) -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise ValueError("workflow.clip_device: gpu, default, cpu 중 하나를 선택하세요.")
    normalized = value.strip().lower()
    if not normalized:
        return default
    if normalized not in CLIP_DEVICES:
        raise ValueError("workflow.clip_device: gpu, default, cpu 중 하나를 선택하세요.")
    return normalized


def normalize_moss_character_routing(value, default: str = DEFAULT_MOSS_CHARACTER_ROUTING) -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        return default
    normalized = value.strip().lower()
    if normalized in MOSS_CHARACTER_ROUTING_MODES:
        return normalized
    return default


def _text(value) -> str:
    return str(value or "").strip()


def _split_prompt_key(payload: dict, key: str) -> tuple[dict, str]:
    """Resolve a stored-settings key to its container and dotted path.

    Legacy illustration documents keep every value under ``fields``. MOSS
    documents keep the layout under ``moss`` and everything else under
    ``workflow``. A ``fields.`` prefix always means the legacy container.
    """
    key = str(key or "").strip()
    if key.startswith("fields."):
        return payload.setdefault("fields", {}), key[len("fields."):]
    head = key.split(".", 1)[0]
    if head in {"moss", "workflow"} and head in payload:
        return payload, key
    return payload.setdefault("fields", {}), key


def read_prompt_path(payload: dict, key: str, default=None):
    """Read ``fields.X``, ``workflow.X`` or a nested path like ``workflow.loras``."""
    root, path = _split_prompt_key(payload, key)
    value = root
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def write_prompt_path(payload: dict, key: str, value) -> None:
    """Write a value at the same dotted path read by :func:`read_prompt_path`."""
    root, path = _split_prompt_key(payload, key)
    parts = path.split(".")
    target = root
    for part in parts[:-1]:
        child = target.get(part)
        if not isinstance(child, dict):
            child = {}
            target[part] = child
        target = child
    target[parts[-1]] = value


def prompt_payload(text: str) -> dict:
    """Parse a positive-prompt node payload (legacy V2 or MOSS document)."""
    try:
        payload = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return illustration_fields(text)
    if not isinstance(payload, dict):
        raise ValueError("프롬프트 JSON은 객체여야 합니다.")
    if isinstance(payload.get("moss"), dict) and isinstance(payload.get("workflow"), dict):
        return payload
    return illustration_fields(text)


def preprocess_reference_images(payload: dict) -> None:
    """Transform embedded references, retaining originals for later edits/replay."""
    settings = payload["fields"].get("SNAPREF", {})
    if not settings.get("enabled") or (settings.get("strength_scale") == "linear"
                                       and float(settings.get("strength", 1.0)) <= 0):
        return
    mode = settings.get("preprocess", "none")
    if mode not in REFERENCE_PREPROCESS_LABELS:
        raise ValueError(f"지원하지 않는 레퍼런스 전처리입니다: {mode}")
    assets = payload["assets"]
    processed = {}
    for reference in settings.get("references", []):
        for field in ("asset", "face_asset"):
            if not reference.get(field):
                continue
            source_field = "source_asset" if field == "asset" else "face_source_asset"
            source_key = reference.get(source_field, reference[field])
            if mode == "none":
                reference[field] = source_key
                continue
            reference[source_field] = source_key
            if source_key not in processed:
                import numpy as np
                from PIL import Image, ImageFilter, ImageOps

                original = assets[source_key]
                data = base64.b64decode(original["data"], validate=True)
                if hashlib.sha256(data).hexdigest() != original["sha256"]:
                    raise ValueError(f"레퍼런스 이미지 체크섬이 일치하지 않습니다: {source_key}")
                with Image.open(io.BytesIO(data)) as source:
                    rgba = ImageOps.exif_transpose(source).convert("RGBA")
                    image = Image.new("RGBA", rgba.size, "white")
                    image.alpha_composite(rgba)
                    image = image.convert("RGB")
                if mode == "grayscale":
                    image = ImageOps.grayscale(image).convert("RGB")
                else:
                    # Local dark strokes survive; uniform fills become white.
                    # Per-channel contrast also retains isoluminant colored ink.
                    radius = max(1, min(4, round(min(image.size) / 512)))
                    pixels = np.asarray(image, dtype=np.float32)
                    background = np.asarray(image.filter(ImageFilter.MaxFilter(radius * 2 + 1)), dtype=np.float32)
                    contrast = np.max(background - pixels, axis=2)
                    ink = np.clip((contrast - 8.0) / 48.0, 0, 1)[..., None]
                    color = pixels if mode == "lineart_color" else np.zeros_like(pixels)
                    image = Image.fromarray(np.rint(255 * (1 - ink) + color * ink).astype(np.uint8))
                output = io.BytesIO()
                image.save(output, format="PNG")
                data = output.getvalue()
                digest = hashlib.sha256(data).hexdigest()
                assets.setdefault(digest, {"encoding": "base64", "name": f"{Path(original['name']).stem}_{mode}.png",
                                          "media_type": "image/png", "sha256": digest,
                                          "data": base64.b64encode(data).decode("ascii")})
                processed[source_key] = digest
            reference[field] = processed[source_key]


def workflow_source_resolver(workflow: dict):
    """Resolve the existing UI Set/Get routes without converting or running nodes."""
    nodes = {node["id"]: node for node in workflow["nodes"]}
    links = {link[0]: link for link in workflow["links"]}
    setters = {node["widgets_values"][0]: node for node in nodes.values() if node["type"] == "SetNode"}

    def resolve(identity, slot, seen=None):
        seen = set() if seen is None else seen
        if identity in seen:
            raise ValueError("Cyclic Set/Get route")
        seen.add(identity)
        node = nodes[identity]
        if node["type"] == "GetNode":
            node = setters[node["widgets_values"][0]]
        if node["type"] == "SetNode":
            link = links[node["inputs"][0]["link"]]
            return resolve(link[1], link[2], seen)
        return identity, slot

    return resolve


def workflow_json_settings_nodes(workflow: dict, *, widget_names=None) -> dict:
    """Project UI widgets onto the same input contract used by API workflows."""
    if not isinstance(workflow.get("nodes"), list):
        return workflow
    links = {link[0]: link for link in workflow.get("links", [])}
    resolve = workflow_source_resolver(workflow)
    result = {}
    for node in workflow["nodes"]:
        inputs = {}
        widgets = [item for item in node.get("inputs", []) if item.get("widget")]
        values = node.get("widgets_values", [])
        selectors = widget_names if widget_names is not None else ("sampling_key", "model_key", *FIRST_SAMPLER_CONTROLS)
        spec = _illustration_v2_specs().get(node["type"], {})
        model = spec.get("model", {})
        if widget_names is None and model.get("fallback_widget"):
            selectors = (*selectors, model["input"])
        for selector in selectors:
            position = next((i for i, item in enumerate(widgets) if item["name"] == selector), None)
            if position is not None:
                if len(widgets) != len(values):
                    raise ValueError(f"Cannot map workflow widgets: node {node['id']}")
                inputs[selector] = values[position]
        for item in node.get("inputs", []):
            if (item["name"] == "prompt_json" or item.get("type") == "MODEL") and item.get("link") in links:
                link = links[item["link"]]
                identity, slot = resolve(link[1], link[2])
                inputs[item["name"]] = [str(identity), slot]
        if node.get("title") == "긍정프롬프트" and values:
            inputs["value"] = values[0]
        result[str(node["id"])] = {"inputs": inputs, "class_type": node["type"], "mode": node.get("mode", 0),
                                   "_meta": {"title": node.get("title", "")}}
    return result


def _basic_sampling_controls(nodes: dict) -> tuple[dict, dict]:
    """Locate the first sampler and only Sage patches on its upstream model."""
    defaults, bindings = {}, {}
    first = [(identity, node) for identity, node in nodes.items() if isinstance(node, dict)
             and node.get("class_type") == "SoyaFirstSamplerV2_mdsoya" and node.get("mode", 0) == 0
             and node.get("inputs", {}).get("sampling_key", "ANIMA_FIRST_SAMPLER") == "ANIMA_FIRST_SAMPLER"]
    for identity, node in first:
        mode = node.get("inputs", {}).get("sampler_mode")
        if isinstance(mode, str):
            if "sampler_mode" in defaults and defaults["sampler_mode"] != mode:
                raise ValueError("기본 생성 노드의 샘플러 종류가 서로 다릅니다.")
            defaults["sampler_mode"] = mode
            bindings.setdefault("sampler_mode", []).append((identity, "sampler_mode"))
        for name in FIRST_SAMPLER_NUMERIC_CONTROLS:
            value = node.get("inputs", {}).get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if name in defaults and defaults[name] != value:
                    raise ValueError(f"기본 생성 노드의 {name} 설정이 서로 다릅니다.")
                defaults[name] = value
                bindings.setdefault(name, []).append((identity, name))
    pending = [node.get("inputs", {}).get("model") for _, node in first]
    visited, sage = set(), []
    while pending:
        link = pending.pop()
        if not isinstance(link, list) or len(link) != 2 or str(link[0]) in visited:
            continue
        identity = str(link[0])
        visited.add(identity)
        node = nodes.get(identity, {})
        inputs = node.get("inputs", {})
        kind = node.get("class_type", "")
        if (kind == "PathchSageAttentionKJ" or kind.startswith("SoyaPathchSageAttentionKJV2_")) and node.get("mode", 0) == 0:
            mode = inputs.get("sage_attention")
            if isinstance(mode, str):
                sage.append(mode != "disabled")
                bindings.setdefault("sage_attention", []).append((identity, "sage_attention"))
        pending.extend(value for name, value in inputs.items() if "model" in name.lower())
    if sage:
        if len(set(sage)) != 1:
            raise ValueError("기본 생성 경로의 SAGE Attention 설정이 서로 다릅니다.")
        defaults["sage_attention"] = sage[0]
    return defaults, bindings


def _apply_basic_sampling_controls(workflow: dict, settings: dict) -> None:
    projected = workflow_json_settings_nodes(workflow)
    _, bindings = _basic_sampling_controls(projected)
    ui = isinstance(workflow.get("nodes"), list)
    nodes = {str(node["id"]): node for node in workflow["nodes"]} if ui else workflow
    for field, targets in bindings.items():
        for identity, name in targets:
            node = nodes[identity]
            value = settings[field]
            if field == "sage_attention":
                current = projected[identity]["inputs"][name]
                value = (current if current != "disabled" else "auto") if value else "disabled"
            if ui:
                widgets = [item for item in node["inputs"] if item.get("widget")]
                position = next(i for i, item in enumerate(widgets) if item["name"] == name)
                if widgets[position].get("link") is not None:
                    raise ValueError(f"{name}: 연결된 입력 대신 워크플로우 위젯을 사용하세요.")
                node["widgets_values"][position] = value
            else:
                node["inputs"][name] = value


def _normalize_prompt_keys(fields: dict) -> None:
    # Whole ANIMA prompts are assembled by the consuming node from their parts.
    fields.pop("ANIMA_ALL", None)
    if "SDXL" in fields:
        fields.setdefault("SDXL_CONTENT", fields.pop("SDXL"))


def illustration_fields(positive: str, negative: str = "") -> dict:
    """Normalize an editor draft or an already structured request once."""
    if positive.lstrip().startswith("{"):
        payload = json.loads(positive)
        if payload.get("schema") != SCHEMA:
            raise ValueError("Unsupported illustration JSON schema")
        if not isinstance(payload.get("fields"), dict):
            raise ValueError("Illustration JSON requires a fields object")
        _normalize_prompt_keys(payload["fields"])
        return copy.deepcopy(payload)
    fields = {}
    matches = list(_CONTROL_BLOCK_HEADER_RE.finditer(positive))
    for index, match in enumerate(matches):
        key = match.group("name")
        if key == "END":
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(positive)
        raw = positive[match.end():end].strip()
        if key in JSON_FIELDS:
            fields[key] = json.loads(raw) if raw else {}
        elif key in INT_FIELDS:
            fields[key] = int(raw)
        elif key in FLOAT_FIELDS:
            fields[key] = float(raw)
        elif key.endswith("_ACTIVATE") or key == "HRF_RESTORE_SIZE":
            fields[key] = raw.lower() == "true"
        elif key == "CHAR_LIST":
            fields[key] = [name.strip() for name in raw.split(",") if name.strip()]
        else:
            fields[key] = raw
    if not fields:
        raise ValueError("Illustration prompt has no structured fields")
    anima, marker, sdxl = negative.partition("[SDXL]")
    fields["NEGATIVE_ANIMA"] = anima.strip()
    fields["NEGATIVE_SDXL"] = sdxl.strip() if marker else anima.strip()
    # IPA is intentionally absent from the V2 contract. SnapRef uses images.
    fields.pop("FACE_ID_ACTIVATE", None)
    fields.pop("FACE_ID_STR", None)
    _normalize_prompt_keys(fields)
    return {"schema": SCHEMA, "fields": fields, "assets": {}}


def illustration_edit_document(positive: str, negative: str) -> dict:
    """Expose the existing editable prompt as one JSON document."""
    if positive.lstrip().startswith("{"):
        try:
            candidate = json.loads(positive)
        except json.JSONDecodeError:
            candidate = None
        if is_moss_document(candidate):
            # Keep the submitted MOSS layout/controller intact for editing.
            return candidate
    if positive.lstrip().startswith("{") or _CONTROL_BLOCK_HEADER_RE.search(positive):
        return illustration_fields(positive, negative)
    return {"positive": positive, "negative": negative}


def illustration_edit_prompts(document: dict, source_positive: str) -> tuple[str, str]:
    """Project JSON fields onto the existing scene editor and mask validators.

    The full document travels separately to the JSON workflow. Original path
    blocks remain available to the scene editor; embedded assets stay intact.
    """
    if not isinstance(document, dict):
        raise ValueError("프롬프트 JSON은 객체여야 합니다.")
    if is_moss_document(document):
        # MOSS has no V3 control blocks. Keep the edited layout/controller as
        # the positive transport; the MOSS builder re-emits it on redraw.
        return (json.dumps(document, ensure_ascii=False, separators=(",", ":")),
                str((document.get("workflow") or {}).get("negative") or ""))
    if "schema" not in document:
        if set(document) != {"positive", "negative"} or not all(isinstance(value, str) for value in document.values()):
            raise ValueError("프롬프트 JSON의 positive와 negative를 확인하세요.")
        return document["positive"], document["negative"]
    payload = illustration_fields(json.dumps(document, ensure_ascii=False))
    fields = payload["fields"]
    if not fields or not all(isinstance(key, str) and re.fullmatch(r"[A-Z][A-Z0-9_]*", key) for key in fields):
        raise ValueError("프롬프트 JSON의 fields를 확인하세요.")
    if not isinstance(payload.get("assets", {}), dict):
        raise ValueError("프롬프트 JSON의 assets는 객체여야 합니다.")
    for key in ("NEGATIVE_ANIMA", "NEGATIVE_SDXL"):
        if not isinstance(fields.get(key, ""), str):
            raise ValueError(f"{key}는 문자열이어야 합니다.")
    blocks = {}
    matches = list(_CONTROL_BLOCK_HEADER_RE.finditer(source_positive))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(source_positive)
        blocks[match.group("name")] = source_positive[match.end():end].strip()
    # These are the only draft-only fields omitted by the V2 JSON transport.
    preserved = {key: blocks[key] for key in ("CACHE_PATH", "FACE_ID_DIR", "FACE_ID_ACTIVATE", "FACE_ID_STR") if key in blocks}
    projected = {}
    for key, value in fields.items():
        if key in {"NEGATIVE_ANIMA", "NEGATIVE_SDXL", "FACE_EMBEDDINGS", "REGION_MASK"}:
            continue
        name = "SDXL" if key == "SDXL_CONTENT" else key
        if key == "CHAR_LIST":
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise ValueError("CHAR_LIST는 캐릭터 이름 배열이어야 합니다.")
            text = ", ".join(value)
        elif isinstance(value, str):
            text = value
        else:
            text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        projected[name] = text
    if "ANIMA_CONTENT" in projected:
        projected["ANIMA_ALL"] = ", ".join(filter(None, [projected.get("ANIMA_QUALITY", ""), projected["ANIMA_CONTENT"]]))
    projected.update(preserved)
    positive = "\n".join(f"[{key}]\n{value}" for key, value in projected.items()) + "\n[END]"
    negative = fields.get("NEGATIVE_ANIMA", "") + "\n[SDXL]\n" + fields.get("NEGATIVE_SDXL", "")
    return positive, negative


def merge_illustration_edit_document(document: dict, before: tuple[str, str], after: tuple[str, str]) -> dict:
    """Apply only scene-editor changes, retaining sampling and embedded assets."""
    if is_moss_document(document):
        # MOSS is edited directly as JSON; V3 block projection would drop the
        # bbox layout and controller. When the scene editor produced a revised
        # MOSS JSON string, adopt it while retaining any embedded assets.
        if after and after[0] != before[0] and is_moss_prompt(after[0]):
            updated = json.loads(after[0])
            if "assets" in document and "assets" not in updated:
                updated["assets"] = copy.deepcopy(document["assets"])
            return updated
        return copy.deepcopy(document)
    if document.get("schema") != SCHEMA:
        return illustration_edit_document(*after)
    result = copy.deepcopy(document)
    previous, updated = illustration_fields(*before)["fields"], illustration_fields(*after)["fields"]
    for key in previous.keys() | updated.keys():
        if previous.get(key) == updated.get(key):
            continue
        if key in updated:
            result["fields"][key] = updated[key]
        else:
            result["fields"].pop(key, None)
    return result


def _is_lora_data_key(key: str) -> bool:
    return key == "LORA_DATA" or key.endswith("_LORA_DATA")


def enabled_lora_list(value) -> list[dict]:
    """Return the LoRA entries switched on in the preset editor.

    Entries saved before the per-entry switch existed have no ``enabled`` key
    and stay active, so existing presets keep applying every LoRA.
    """
    items = value.get("list") if isinstance(value, dict) else value
    return [item for item in items or [] if isinstance(item, dict) and item.get("enabled", True) is not False]


def enabled_lora_fields(fields: dict) -> dict:
    """Copy preset fields with switched-off LoRAs and style references removed for generation."""
    fields = copy.deepcopy(fields)
    if not isinstance(fields, dict):
        return fields
    for key, value in fields.items():
        if _is_lora_data_key(key) and isinstance(value, dict) and isinstance(value.get("list"), list):
            value["list"] = enabled_lora_list(value)
        elif key == COMMON_ARTIST_KEY and isinstance(value, dict) and isinstance(value.get("list"), list):
            value["list"] = enabled_common_artist_list(value)
        elif key == STYLE_REF_KEY and isinstance(value, dict):
            fields[key] = enabled_style_ref(value)
    return fields


_LORA_SET_SPECS: dict | None = None


def _illustration_v2_specs() -> dict:
    global _LORA_SET_SPECS
    if _LORA_SET_SPECS is None:
        path = Path(__file__).parent / "comfy_installer" / "illustration_v2_specs.json"
        _LORA_SET_SPECS = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return _LORA_SET_SPECS


def _prompt_json_source(workflow: dict, identity: str, seen: frozenset[str] = frozenset()) -> str | None:
    """Follow pass-through prompt-JSON nodes (for example a render target selector)."""
    node = workflow.get(identity)
    if not isinstance(node, dict) or identity in seen:
        return None
    inputs = node.get("inputs", {})
    if isinstance(inputs.get("value"), str):
        return identity
    upstream = inputs.get("prompt_json")
    if isinstance(upstream, list) and len(upstream) == 2:
        return _prompt_json_source(workflow, str(upstream[0]), seen | {identity})
    return None


def _workflow_lora_data_sources(workflow: dict) -> dict[str, dict]:
    """LoRA sets read by prompt-JSON loader nodes.

    The result maps the preset-facing key (for example ``STYLE_LORA_DATA``) to
    the JSON path the node actually reads (``workflow.loras`` for MOSS) and the
    prompt-JSON source nodes that own that path.
    """
    specs = _illustration_v2_specs()
    result = {}
    for node in workflow.values():
        inputs = node.get("inputs", {}) if isinstance(node, dict) else {}
        prompt_json = inputs.get("prompt_json")
        if not isinstance(prompt_json, list) or len(prompt_json) != 2:
            continue
        spec = specs.get(str(node.get("class_type", "")))
        if not spec or spec.get("base") != "SoyaBatchLoraLoader_mdsoya":
            continue
        source = _prompt_json_source(workflow, str(prompt_json[0]))
        if source is None:
            continue
        for binding in spec.get("json_inputs", {}).values():
            key = str(binding.get("key", ""))
            preset_key = str(binding.get("preset_key") or "").strip()
            if not preset_key and _is_lora_data_key(key):
                preset_key = key
            if not preset_key:
                continue
            entry = result.setdefault(preset_key, {"key": key, "sources": set()})
            entry["sources"].add(source)
    return result


def workflow_lora_data_keys(workflow: dict) -> list[str]:
    """LoRA sets edited as separate preset areas.

    STYLE_LORA_DATA stays a workflow-wide setting. Workflows with two or more
    branch loader sets (for example character and background VAEs) expose each
    branch set so every VAE can carry its own LoRAs.
    """
    sources = _workflow_lora_data_sources(workflow_json_settings_nodes(workflow))
    branch = [key for key in sources if key != "STYLE_LORA_DATA"]
    return ["STYLE_LORA_DATA", *branch] if len(branch) >= 2 else ["STYLE_LORA_DATA"]


def workflow_json_defaults(workflow: dict) -> dict:
    """Read selected sampling settings and model names from the workflow JSON."""
    workflow = workflow_json_settings_nodes(workflow)
    specs = _illustration_v2_specs()
    sources = {}
    model_fallbacks = {}
    for node in workflow.values():
        inputs = node.get("inputs", {}) if isinstance(node, dict) else {}
        prompt_json = inputs.get("prompt_json")
        if not isinstance(prompt_json, list) or len(prompt_json) != 2:
            continue
        bindings = [(inputs[selector].strip().removeprefix("fields."), value_type)
                    for selector, value_type in (("sampling_key", dict), ("model_key", str))
                    if isinstance(inputs.get(selector), str)]
        spec = specs.get(node.get("class_type"), {})
        model = spec.get("model", {})
        clip_device = spec.get("clip_device", {})
        fallback = inputs.get(model.get("input")) if model.get("fallback_widget") else None
        if not bindings and not isinstance(fallback, str) and not clip_device:
            continue
        source_id = _prompt_json_source(workflow, str(prompt_json[0]))
        if source_id is None:
            raise ValueError("Workflow JSON prompt source is not reachable")
        if isinstance(fallback, str):
            bindings.append((model["key"], str))
            model_fallbacks.setdefault(source_id, {})[model["key"]] = fallback
        if clip_device:
            bindings.append((clip_device["key"], str))
            model_fallbacks.setdefault(source_id, {})[clip_device["key"]] = DEFAULT_CLIP_DEVICE
        for key, value_type in bindings:
            if key.startswith("workflow.detailer."):
                continue
            selected = sources.setdefault(source_id, {})
            if key in selected and selected[key] is not value_type:
                raise ValueError(f"Workflow JSON field {key} has conflicting uses")
            selected[key] = value_type
    lora_keys = workflow_lora_data_keys(workflow)
    lora_sources = _workflow_lora_data_sources(workflow)
    result = {}
    for source_id, keys in sources.items():
        source = workflow[source_id]["inputs"]["value"]
        payload = json.loads(source)
        if is_moss_document(payload) or "ANIMA_FIRST_SAMPLER" in keys:
            result["workflow.sequential_offload"] = read_prompt_path(payload, "workflow.sequential_offload") is True
            result[NAG_KEY] = normalize_nag_settings(
                read_prompt_path(payload, NAG_KEY),
                family="moss" if is_moss_document(payload) else "anima",
            )
            result[COMMON_ARTIST_KEY] = normalize_common_artist_tags(
                read_prompt_path(payload, COMMON_ARTIST_KEY),
            )
        if not is_moss_document(payload) and "ANIMA_FIRST_SAMPLER" in keys:
            result[STYLE_REF_KEY] = normalize_style_ref(read_prompt_path(payload, STYLE_REF_KEY))
        for key, value_type in keys.items():
            settings = read_prompt_path(payload, key, model_fallbacks.get(source_id, {}).get(key))
            if key == "workflow.clip_device":
                if settings is None:
                    settings = model_fallbacks.get(source_id, {}).get(key, DEFAULT_CLIP_DEVICE)
                if not isinstance(settings, str) or settings not in CLIP_DEVICES:
                    raise ValueError("workflow.clip_device: gpu, default, cpu 중 하나를 선택하세요.")
            elif not isinstance(settings, value_type) or value_type is str and not settings.strip():
                raise ValueError(f"Workflow JSON prompt requires {key}")
            if key in result and result[key] != settings:
                raise ValueError(f"Workflow JSON sources disagree on {key}")
            result[key] = settings
        # Workflow-wide LoRAs are additive to the character cards' own LoRAs.
        for key in lora_keys:
            entry = lora_sources.get(key)
            if key != "STYLE_LORA_DATA" and not entry:
                continue
            if entry and source_id not in entry["sources"]:
                continue
            shared = read_prompt_path(payload, entry["key"] if entry else key)
            if isinstance(shared, list):
                shared = {"list": copy.deepcopy(shared)}
            elif isinstance(shared, dict) and isinstance(shared.get("list"), list):
                shared = {"list": copy.deepcopy(shared["list"])}
            else:
                shared = {"list": []}
            if key in result and result[key] != shared:
                raise ValueError(f"Workflow JSON sources disagree on {key}")
            result[key] = shared
        del payload
    controls, _ = _basic_sampling_controls(workflow)
    if isinstance(result.get("ANIMA_FIRST_SAMPLER"), dict):
        for name, value in controls.items():
            result["ANIMA_FIRST_SAMPLER"].setdefault(name, value)
    return result


def validate_workflow_json_settings(fields: dict, defaults: dict) -> None:
    """Validate exactly the fields consumed by this workflow's JSON nodes."""
    if not isinstance(fields, dict) or set(fields) != set(defaults):
        raise ValueError("워크플로우에서 사용하는 모델·샘플링·LoRA 설정을 모두 입력하세요.")
    for key, value in fields.items():
        if isinstance(defaults[key], bool):
            if not isinstance(value, bool):
                raise ValueError(f"{key}: 켜기 또는 끄기를 선택하세요.")
            continue
        if key == STYLE_REF_KEY:
            validate_style_ref(value)
            continue
        if key == NAG_KEY:
            validate_nag_settings(value)
            continue
        if key == COMMON_ARTIST_KEY:
            validate_common_artist_tags(value)
            continue
        if _is_lora_data_key(key):
            if not isinstance(value, dict) or set(value) != {"list"} or not isinstance(value["list"], list):
                raise ValueError("LoRA 설정에는 list 배열이 필요합니다.")
            for item in value["list"]:
                if (not isinstance(item, dict) or set(item) - {"lora_path", "str", "BASE", "trigger", "enabled"}
                        or item.get("BASE") not in {"anima", "sdxl", "moss"}
                        or not isinstance(item.get("lora_path"), str) or not item["lora_path"].strip()
                        or not isinstance(item.get("str"), (int, float)) or isinstance(item["str"], bool)
                        or not math.isfinite(item["str"])
                        or not isinstance(item.get("enabled", True), bool)
                        or not isinstance(item.get("trigger", ""), str)):
                    raise ValueError("LoRA 파일·계열·강도·트리거를 확인하세요.")
            continue
        if key == "workflow.clip_device":
            if not isinstance(value, str) or value not in CLIP_DEVICES:
                raise ValueError("workflow.clip_device: gpu, default, cpu 중 하나를 선택하세요.")
            continue
        if isinstance(defaults[key], str):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key}: 모델 파일을 선택하세요.")
            continue
        if not isinstance(value, dict) or set(value) != set(defaults[key]):
            raise ValueError(f"{key}: 샘플링 설정 항목을 확인하세요.")
        for name, setting in value.items():
            if name == "sampler_mode" and setting not in FIRST_SAMPLER_MODES:
                raise ValueError(f"{key}.sampler_mode: 지원하는 샘플러 종류를 선택하세요.")
            if name in FIRST_SAMPLER_NUMERIC_CONTROLS:
                minimum, maximum = FIRST_SAMPLER_NUMERIC_CONTROLS[name]
                if (isinstance(setting, bool) or not isinstance(setting, (int, float))
                        or not math.isfinite(setting) or not minimum <= setting <= maximum):
                    raise ValueError(f"{key}.{name}: {minimum:g}~{maximum:g} 사이의 숫자를 입력하세요.")
            if isinstance(defaults[key][name], bool):
                if not isinstance(setting, bool):
                    raise ValueError(f"{key}.{name}: 켜기 또는 끄기를 선택하세요.")
            elif isinstance(defaults[key][name], str):
                if not isinstance(setting, str) or not setting.strip():
                    raise ValueError(f"{key}.{name}: 값을 입력하세요.")
            elif (isinstance(setting, bool) or not isinstance(setting, (int, float))
                  or not math.isfinite(setting) or setting < 0
                  or name == "steps" and (setting < 1 or int(setting) != setting)
                  or name == "denoise" and setting > 1):
                raise ValueError(f"{key}.{name}: 유효한 숫자를 입력하세요.")


def update_workflow_json_settings(workflow: dict, fields: dict) -> dict:
    defaults = workflow_json_defaults(workflow)
    if not defaults:
        raise ValueError("모델·샘플링 JSON 설정을 사용하는 삽화 워크플로우를 선택하세요.")
    fields = copy.deepcopy(fields)
    # Older presets inherit newly exposed controls from their source workflow.
    if isinstance(fields, dict) and isinstance(fields.get("ANIMA_FIRST_SAMPLER"), dict):
        for name in FIRST_SAMPLER_CONTROLS:
            if name in defaults.get("ANIMA_FIRST_SAMPLER", {}):
                fields["ANIMA_FIRST_SAMPLER"].setdefault(name, defaults["ANIMA_FIRST_SAMPLER"][name])
    if isinstance(fields, dict):
        for key, value in defaults.items():
            if _is_lora_data_key(key):
                fields.setdefault(key, copy.deepcopy(value))
        if is_moss_prompt_workflow(workflow, defaults):
            # Older MOSS presets used flat fields; the controller now lives
            # under workflow.*. Keep the saved values under the current keys
            # before dropping the obsolete ones.
            for legacy, current in (("MOSS_FIRST_SAMPLER", "workflow.sampling"),
                                    ("MOSS_DIFFUSION_MODEL", "workflow.model"),
                                    ("MOSS_CLIP_MODEL", "workflow.clip"),
                                    ("MOSS_VAE_MODEL", "workflow.vae")):
                if legacy not in fields or current in fields:
                    continue
                if isinstance(defaults.get(current), dict):
                    fields[current] = {**copy.deepcopy(defaults[current]),
                                       **copy.deepcopy(fields[legacy])}
                else:
                    fields[current] = copy.deepcopy(fields[legacy])
            for key in list(fields):
                if key not in defaults:
                    fields.pop(key)
            for key, value in defaults.items():
                fields.setdefault(key, copy.deepcopy(value))
            if NAG_KEY in defaults and isinstance(fields.get(NAG_KEY), dict):
                for subkey, subval in defaults[NAG_KEY].items():
                    fields[NAG_KEY].setdefault(subkey, subval)
            if COMMON_ARTIST_KEY in defaults and isinstance(fields.get(COMMON_ARTIST_KEY), dict):
                fields[COMMON_ARTIST_KEY] = normalize_common_artist_tags(fields[COMMON_ARTIST_KEY])
        else:
            for key in ("workflow.clip", "workflow.clip_device", "workflow.sequential_offload"):
                if key in defaults:
                    fields.setdefault(key, defaults[key])
            if NAG_KEY in defaults:
                if NAG_KEY not in fields:
                    fields[NAG_KEY] = copy.deepcopy(defaults[NAG_KEY])
                elif isinstance(fields[NAG_KEY], dict):
                    for subkey, subval in defaults[NAG_KEY].items():
                        fields[NAG_KEY].setdefault(subkey, subval)
            if STYLE_REF_KEY in defaults:
                if STYLE_REF_KEY not in fields:
                    fields[STYLE_REF_KEY] = copy.deepcopy(defaults[STYLE_REF_KEY])
                elif isinstance(fields[STYLE_REF_KEY], dict):
                    fields[STYLE_REF_KEY] = normalize_style_ref(fields[STYLE_REF_KEY])
            if COMMON_ARTIST_KEY in defaults:
                if COMMON_ARTIST_KEY not in fields:
                    fields[COMMON_ARTIST_KEY] = copy.deepcopy(defaults[COMMON_ARTIST_KEY])
                elif isinstance(fields[COMMON_ARTIST_KEY], dict):
                    fields[COMMON_ARTIST_KEY] = normalize_common_artist_tags(fields[COMMON_ARTIST_KEY])
    validate_workflow_json_settings(fields, defaults)
    result = copy.deepcopy(workflow)
    _apply_basic_sampling_controls(result, fields.get("ANIMA_FIRST_SAMPLER", {}))
    lora_sources = _workflow_lora_data_sources(workflow_json_settings_nodes(result))
    nodes = result["nodes"] if isinstance(result.get("nodes"), list) else result.values()
    updated = False
    for node in nodes:
        if node.get("title", node.get("_meta", {}).get("title")) != "긍정프롬프트":
            continue
        ui = "widgets_values" in node
        text = node["widgets_values"][0] if ui else node["inputs"]["value"]
        payload = prompt_payload(text)
        if isinstance(payload.get("fields"), dict):
            for key, value in fields.items():
                if key.startswith("workflow."):
                    payload.setdefault("workflow", {})
                write_prompt_path(payload, key, copy.deepcopy(value))
        else:
            # MOSS controller: write each stored setting at the path its node reads.
            for key, value in fields.items():
                if _is_lora_data_key(key):
                    entry = lora_sources.get(key)
                    path = entry["key"] if entry else key
                    current = read_prompt_path(payload, path)
                    target = dict(current) if isinstance(current, dict) else {}
                    items = value.get("list", []) if isinstance(value, dict) else []
                    target["activate"] = bool(items)
                    target["list"] = copy.deepcopy(items)
                    write_prompt_path(payload, path, target)
                else:
                    write_prompt_path(payload, key, copy.deepcopy(value))
        serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        if ui:
            node["widgets_values"][0] = serialized
        else:
            node["inputs"]["value"] = serialized
        updated = True
    if not updated or workflow_json_defaults(result) != fields:
        raise ValueError("긍정프롬프트 JSON 설정과 연결된 워크플로우 노드를 확인하세요.")
    return result


def merge_workflow_loras(fields: dict, key: str, defaults: dict, *, include_triggers=True) -> None:
    """Merge one workflow LoRA set into a generation document.

    The request's own LoRAs (character cards, camera edits) stay first; the
    preset set is appended once per path and its triggers reach the prompt.
    """
    existing = fields.setdefault(key, {"list": []}).setdefault("list", [])
    for item in enabled_lora_list(defaults):
        if not any(entry.get("BASE") == item["BASE"] and entry.get("lora_path", "").replace("\\", "/") == item["lora_path"].replace("\\", "/") for entry in existing):
            existing.append(copy.deepcopy(item))
        trigger = item.get("trigger", "").strip()
        if trigger and include_triggers:
            content = "ANIMA_CONTENT" if item["BASE"] in {"anima", "moss"} else "SDXL_CONTENT"
            fields[content] = ", ".join(filter(None, [trigger, fields.get(content, "")]))
            multi = fields.get("MULTI_CHAR")
            if item["BASE"] == "anima" and isinstance(multi, dict) and multi.get("enable"):
                # Regional sampling builds its own conditioning. Carry the
                # selected model preset's triggers there as well.
                if key == "LORA_DATA":
                    groups = multi.setdefault("char_trigger_list", [[] for _ in multi.get("char_name_list", [])])
                elif key == "BG_LORA_DATA":
                    groups = [multi.setdefault("background_trigger_list", [])]
                else:
                    groups = [multi.setdefault("shared_tag", {}).setdefault("before_char", [])]
                for group in groups:
                    if trigger not in group:
                        group.insert(0, trigger)
    fields[key.removesuffix("_DATA") + "_ACTIVATE"] = bool(existing)


def merge_shared_style_loras(fields: dict, defaults: dict) -> None:
    """Merge common model LoRAs and their triggers into a generation document."""
    merge_workflow_loras(fields, "STYLE_LORA_DATA", defaults)


def is_moss_prompt_workflow(workflow: dict, defaults: dict | None = None) -> bool:
    """A workflow whose prompt JSON uses the MOSS layout/controller document."""
    if not isinstance(workflow, dict):
        return False
    extra = workflow.get("extra")
    if isinstance(extra, dict) and extra.get("soya_prompt_schema") == "moss":
        return True
    try:
        defaults = workflow_json_defaults(workflow) if defaults is None else defaults
    except (ValueError, KeyError, TypeError):
        return False
    return any(key in defaults for key in
               ("MOSS_DIFFUSION_MODEL", "MOSS_FIRST_SAMPLER", "workflow.model", "workflow.sampling"))


def is_moss_prompt_defaults(defaults: dict | None) -> bool:
    """True when preset defaults were read from a MOSS prompt document.

    Callers that only have ``workflow_json_defaults`` (the manual-draw queue,
    for example) use this to choose the MOSS builder without the API workflow.
    """
    return is_moss_prompt_workflow({}, defaults if isinstance(defaults, dict) else {})


def is_moss_document(value) -> bool:
    """True for the ``{"moss": ..., "workflow": ...}`` submitted prompt shape."""
    return (isinstance(value, dict) and isinstance(value.get("moss"), dict)
            and isinstance(value.get("workflow"), dict))


def is_moss_prompt(value) -> bool:
    """True for a MOSS document supplied as a dict or a JSON string."""
    if isinstance(value, str):
        text = value.lstrip()
        if not text.startswith("{"):
            return False
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return False
    return is_moss_document(value)


def read_document_seed(document: dict):
    """Read the seed from a MOSS document or a soya.illustration.v2 document."""
    if not isinstance(document, dict):
        return None
    if is_moss_document(document):
        return document["workflow"].get("seed")
    fields = document.get("fields")
    if isinstance(fields, dict):
        return fields.get("SEED")
    workflow = document.get("workflow")
    if isinstance(workflow, dict):
        return workflow.get("seed")
    return None


def write_document_seed(document: dict, seed: int) -> bool:
    """Write the seed to a MOSS document or a soya.illustration.v2 document."""
    if not isinstance(document, dict):
        return False
    seed_value = int(seed)
    if is_moss_document(document):
        document["workflow"]["seed"] = seed_value
        return True
    fields = document.get("fields")
    if isinstance(fields, dict):
        fields["SEED"] = seed_value
        return True
    workflow = document.get("workflow")
    if isinstance(workflow, dict):
        workflow["seed"] = seed_value
        return True
    return False


MOSS_SNAPREF_ADAPTER = "snapref_moss_v4.safetensors"
MOSS_SNAPREF_MAX_PICTURES_PER_CHAR = 4
MOSS_SNAPREF_DEFAULT_MEGAPIXELS = 0.5
MOSS_SNAPREF_MIN_MEGAPIXELS = 0.2
MOSS_SNAPREF_MAX_MEGAPIXELS = 1.0
MOSS_EMBED_MAX_SIDE = 1024
MOSS_EMBED_COMPRESS_THRESHOLD = 120 * 1024
_MOSS_ASSET_CACHE: dict[tuple[str, int, int], tuple[str, str, str, str]] = {}


def current_moss_reference(reference):
    """Move a saved SnapRef Moss reference off the retired PRE1 adapter without mutating it."""
    # Only the retired name is replaced: the document editor lets users name another adapter.
    if (isinstance(reference, dict) and reference.get("mode") == "snapref_moss"
            and reference.get("adapter") == "snapref_moss_v1_pre1.safetensors"):
        return {**reference, "adapter": MOSS_SNAPREF_ADAPTER}
    return reference


def _embed_asset(assets: dict, path: Path) -> str:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assets.setdefault(digest, {
        "encoding": "base64", "name": path.name,
        "media_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        "sha256": digest, "data": base64.b64encode(data).decode("ascii"),
    })
    return digest


def _embed_moss_asset(assets: dict, path: Path) -> str:
    """Embed a MOSS SnapRef reference image compactly (<=1024px WebP q90, preserving alpha)."""
    try:
        st = path.stat()
        cache_key = (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        cache_key = None
    if cache_key is not None and cache_key in _MOSS_ASSET_CACHE:
        digest, name, media_type, encoded = _MOSS_ASSET_CACHE[cache_key]
        assets.setdefault(digest, {
            "encoding": "base64", "name": name, "media_type": media_type,
            "sha256": digest, "data": encoded,
        })
        return digest

    raw = path.read_bytes()
    data = raw
    name = path.name
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if len(raw) > MOSS_EMBED_COMPRESS_THRESHOLD:
        try:
            import io
            from PIL import Image, ImageOps
            with Image.open(io.BytesIO(raw)) as opened:
                im = ImageOps.exif_transpose(opened)
                has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
                if has_alpha:
                    rgba = im.convert("RGBA")
                    alpha_extrema = rgba.getchannel("A").getextrema()
                    if alpha_extrema and alpha_extrema[0] < 250:
                        # Preserve alpha so SnapRef Moss uses the exact foreground mask without re-matting.
                        im = rgba
                    else:
                        im = rgba.convert("RGB")
                else:
                    im = im.convert("RGB")
                if max(im.size) > MOSS_EMBED_MAX_SIDE:
                    im.thumbnail((MOSS_EMBED_MAX_SIDE, MOSS_EMBED_MAX_SIDE), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="WEBP", quality=90, method=2)
                compressed = buf.getvalue()
                if compressed and len(compressed) < len(raw):
                    data = compressed
                    name = f"{path.stem}.webp"
                    media_type = "image/webp"
        except Exception:
            # Non-image test payloads or unreadable metadata fall back to raw bytes.
            pass

    digest = hashlib.sha256(data).hexdigest()
    encoded = base64.b64encode(data).decode("ascii")
    if cache_key is not None:
        if len(_MOSS_ASSET_CACHE) >= 64:
            _MOSS_ASSET_CACHE.pop(next(iter(_MOSS_ASSET_CACHE)))
        _MOSS_ASSET_CACHE[cache_key] = (digest, name, media_type, encoded)
    assets.setdefault(digest, {
        "encoding": "base64", "name": name, "media_type": media_type,
        "sha256": digest, "data": encoded,
    })
    return digest


def _moss_character_paths(entry: dict, bot_root: Path | None) -> tuple[list[Path], Path | None]:
    """Representative image paths and the FACE image for one FACE_ID_DIR entry."""
    value = entry.get("snapref_path") or entry.get("ipa_path") or ""
    relative = Path(str(value).replace("\\", "/"))
    if ".." in relative.parts:
        raise ValueError(f"Illustration input is outside INPUT: {value}")
    relative = relative.parent if relative.suffix else relative
    artifact = char_root = None
    if bot_root and relative.parts and relative.parts[0] == "soya_bot":
        candidate = (bot_root / Path(*relative.parts[1:])).resolve()
        if candidate.is_relative_to(bot_root):
            artifact = candidate
        if len(relative.parts) >= 3:
            candidate = (bot_root / relative.parts[1] / relative.parts[2]).resolve()
            if candidate.is_relative_to(bot_root):
                char_root = candidate
    face = None
    if artifact and (artifact / "_face_image.webp").is_file():
        face = (artifact / "_face_image.webp").resolve()
    images = []
    if char_root:
        for name in entry.get("snapref_images") or []:
            name = str(name).strip()
            if not name or name in {".", ".."} or "/" in name or "\\" in name:
                continue
            candidate = (char_root / name).resolve()
            if candidate.is_relative_to(char_root) and candidate.is_file():
                images.append(candidate)
    if not images and artifact and char_root:
        record = artifact / "_face_image_source.json"
        source = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
        source = source.get("source_filename") if isinstance(source, dict) else ""
        candidate = (char_root / str(source or "")).resolve()
        if source and candidate.is_relative_to(char_root) and candidate.is_file():
            images = [candidate]
    return images, face


def moss_reference_roster(fields: dict, bot_dir, *, limit: int | None = None) -> list[dict]:
    """Characters that can supply MOSS SnapRef reference pictures, in roster order."""
    settings = fields.get("SNAPREF") if isinstance(fields.get("SNAPREF"), dict) else {}
    if not moss_reference_active(settings):
        return []
    multi = fields.get("MULTI_CHAR") if isinstance(fields.get("MULTI_CHAR"), dict) else {}
    names = [_text(name) for name in (
        multi.get("char_name_list") if multi.get("enable") else fields.get("CHAR_LIST")
    ) or [] if _text(name)]
    entries = (fields.get("FACE_ID_DIR") or {}).get("list", [])
    by_name = {_text(entry.get("CHAR")).casefold(): entry for entry in entries
               if isinstance(entry, dict) and _text(entry.get("CHAR"))}
    bot_root = Path(bot_dir).resolve() if bot_dir else None
    roster = []
    seen = set()
    for name in names:
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        entry = by_name.get(key)
        if entry is None:
            continue
        images, face = _moss_character_paths(entry, bot_root)
        if images or face:
            ref = entry.get("ref") if entry.get("ref") in AGGREGATED_REFERENCE_REFS else None
            roster.append({"name": name, "entry": entry, "images": images, "face": face, "ref": ref})
        if limit is not None and len(roster) >= limit:
            break
    return roster


def _moss_reference_pictures(fields: dict, bot_dir, assets: dict, layout: dict,
                             roster: list[dict]) -> list[dict]:
    """Pick per-character pictures (up to 4 each) from the roster and embed their Base64 bytes."""
    settings = fields.get("SNAPREF") if isinstance(fields.get("SNAPREF"), dict) else {}
    items = [item for item in (layout.get("items") or [])
             if isinstance(item, dict) and item.get("label") == "character"]
    layout_names = [_text(item.get("name")) for item in items if _text(item.get("name"))]
    order = _moss_reference_names(layout_names or [entry["name"] for entry in roster])
    by_name = {entry["name"].casefold(): entry for entry in roster}

    def choose(entry):
        images, face = entry.get("images") or [], entry.get("face")
        mode = moss_reference_delivery(settings, entry.get("ref"))
        if mode == "face_only":
            return [(face, "face")] if face else ([(images[0], "representative")] if images else [])
        if mode == "face":
            picked = []
            if images:
                picked.append((images[0], "representative"))
            if face:
                picked.append((face, "face"))
            return picked
        if mode == "representative":
            if images:
                return [
                    (path, "representative" if idx == 0 else "second_representative")
                    for idx, path in enumerate(images[:2])
                ]
            return [(face, "face")] if face else []
        return [(images[0], "representative")] if images else ([(face, "face")] if face else [])

    pictures = []
    for name in order:
        entry = by_name.get(name.casefold())
        if entry is None:
            continue
        seen_digests: set[str] = set()
        char_count = 0
        for path, kind in choose(entry):
            digest = _embed_moss_asset(assets, path)
            if digest in seen_digests:
                continue
            seen_digests.add(digest)
            pictures.append({
                "picture": len(pictures) + 1, "name": entry["name"],
                "asset": digest, "source": digest, "kind": kind,
            })
            char_count += 1
            if char_count >= MOSS_SNAPREF_MAX_PICTURES_PER_CHAR:
                break
    return pictures


def _moss_reference_names(names) -> list[str]:
    """Character names in first-appearance order, one entry per character.

    A manga page can place the same character in several panels; every panel
    reuses that character's SnapRef slot regardless of how many items use it.
    """
    unique = {}
    for name in names:
        unique.setdefault(name.casefold(), name)
    return list(unique.values())


def _moss_reference_from_existing(fields: dict, assets: dict, layout: dict) -> list[dict]:
    """Use already-embedded SNAPREF.references assets when the document carries them."""
    settings = fields.get("SNAPREF") if isinstance(fields.get("SNAPREF"), dict) else {}
    references = [item for item in settings.get("references") or [] if isinstance(item, dict)]
    if not references:
        return []
    by_name = {}
    for item in references:
        name = _text(item.get("CHAR"))
        if name:
            by_name.setdefault(name.casefold(), []).append(item)
    items = [item for item in (layout.get("items") or [])
             if isinstance(item, dict) and item.get("label") == "character"]
    order = _moss_reference_names(
        [_text(item.get("name")) for item in items if _text(item.get("name"))])
    if not order:
        order = _moss_reference_names(
            [_text(item.get("CHAR")) for item in references if _text(item.get("CHAR"))])
    pictures = []
    for name in order:
        entries = by_name.get(name.casefold(), [])
        if not entries:
            continue
        general, faces = [], []
        for idx, entry in enumerate(entries):
            is_face = entry.get("role") == "face" or (
                idx == 1 and "role" not in entry and settings.get("secondary_reference") == "face"
            )
            if entry.get("face_asset"):
                faces.append(entry["face_asset"])
            if entry.get("asset"):
                (faces if is_face else general).append(entry["asset"])
        general = list(dict.fromkeys(general))
        faces = list(dict.fromkeys(faces))
        per_char_mode = str(entries[0].get("delivery") or "").strip()
        if per_char_mode in {"none", "face_only", "face", "representative"}:
            mode = per_char_mode
        else:
            ref = entries[0].get("ref") if entries[0].get("ref") in AGGREGATED_REFERENCE_REFS else None
            mode = moss_reference_delivery(settings, ref)
        if mode == "face_only":
            chosen = [(faces[0], "face")] if faces else ([(general[0], "representative")] if general else [])
        elif mode == "face":
            chosen = []
            if general:
                chosen.append((general[0], "representative"))
            if faces:
                chosen.append((faces[0], "face"))
        elif mode == "representative":
            if general:
                chosen = [
                    (asset_id, "representative" if idx == 0 else "second_representative")
                    for idx, asset_id in enumerate(general[:2])
                ]
            else:
                chosen = [(faces[0], "face")] if faces else []
        else:
            chosen = [(general[0], "representative")] if general else ([(faces[0], "face")] if faces else [])
        seen_assets: set[str] = set()
        char_count = 0
        for asset, kind in chosen:
            if not asset or asset not in assets or asset in seen_assets:
                continue
            seen_assets.add(asset)
            source = next((entry.get("source_asset") or entry.get("face_source_asset") or asset
                           for entry in entries if entry.get("asset") == asset or entry.get("face_asset") == asset), asset)
            pictures.append({
                "picture": len(pictures) + 1, "name": name,
                "asset": asset, "source": source, "kind": kind,
            })
            char_count += 1
            if char_count >= MOSS_SNAPREF_MAX_PICTURES_PER_CHAR:
                break
    return pictures


def build_moss_reference(fields: dict, bot_dir, assets: dict, layout: dict) -> dict | None:
    """Build the ``workflow.reference`` control object (SnapRef Moss TA), or None when disabled."""
    if not workflow_profiles.MOSS_REFERENCE_ENABLED:
        return None
    settings = fields.get("SNAPREF") if isinstance(fields.get("SNAPREF"), dict) else {}
    if not moss_reference_active(settings):
        return None
    strength = moss_reference_strength(settings)
    fidelity = moss_reference_fidelity(settings)
    pictures = _moss_reference_from_existing(fields, assets, layout)
    if not pictures:
        pictures = _moss_reference_pictures(
            fields, bot_dir, assets, layout, moss_reference_roster(fields, bot_dir, limit=None)
        )
    if not pictures:
        return None
    raw_mp = settings.get("moss_megapixels")
    try:
        megapixels = float(raw_mp) if raw_mp is not None else MOSS_SNAPREF_DEFAULT_MEGAPIXELS
    except (TypeError, ValueError):
        megapixels = MOSS_SNAPREF_DEFAULT_MEGAPIXELS
    if not math.isfinite(megapixels) or megapixels <= 0:
        megapixels = MOSS_SNAPREF_DEFAULT_MEGAPIXELS
    megapixels = round(max(MOSS_SNAPREF_MIN_MEGAPIXELS, min(MOSS_SNAPREF_MAX_MEGAPIXELS, megapixels)), 3)
    return {
        "activate": True,
        "mode": "snapref_moss",
        "reference_mode": "cs" if settings.get("mode") == "cs" else "char",
        "adapter": MOSS_SNAPREF_ADAPTER,
        "pictures": pictures,
        "char": pictures[0]["name"],
        "strength": strength,
        "fidelity": fidelity,
        "megapixels": megapixels,
        "cache_max": moss_reference_cache_max(settings),
        "background": "auto",
    }


def disable_moss_detailer_branch(workflow: dict, document: dict) -> bool:
    """Bypass the removed text detailer in older saved workflows.

    ComfyUI executes only the ancestors of output nodes, so rewiring the
    consumers of the detailer decode makes that whole branch dormant without
    editing the saved workflow or the document contract.
    """
    if not isinstance(workflow, dict) or not workflow:
        return False
    reference = next((node for node in workflow.values() if isinstance(node, dict)
                      and node.get("class_type") == "SoyaMOSSi2iReferenceV2_moss_mdsoya"), None)
    first_image = ((reference or {}).get("inputs") or {}).get("image")
    if not (isinstance(first_image, list) and len(first_image) == 2):
        return False
    samplers = {identity for identity, node in workflow.items() if isinstance(node, dict)
                and (node.get("inputs") or {}).get("sampling_key") == "workflow.detailer.sampling"}
    if not samplers:
        samplers = {identity for identity, node in workflow.items() if isinstance(node, dict)
                    and node.get("class_type") == "SoyaMossSpectrumKSamplerV2_moss_mdsoya"}
    if not samplers:
        return False
    detailer_decodes = {identity for identity, node in workflow.items() if isinstance(node, dict)
                        and node.get("class_type") in {"VAEDecode", "VAEDecodeTiled"}
                        and any(isinstance(link, list) and len(link) == 2 and str(link[0]) in samplers
                                for link in (node.get("inputs") or {}).values())}
    if not detailer_decodes:
        return False
    changed = False
    for node in workflow.values():
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict):
            continue
        for name, link in inputs.items():
            if isinstance(link, list) and len(link) == 2 and str(link[0]) in detailer_decodes:
                inputs[name] = list(first_image)
                changed = True
    return changed


def disable_moss_dialogue_repair_branch(workflow: dict, document: dict) -> bool:
    """Drop the repair node from the executed graph when it cannot change output.

    The repair node feeds every MOSS node, so it stays an ancestor of the output
    even when its control block is off. Rewire its consumers to the document
    source so an off toggle skips the 9B pass.
    """
    if not isinstance(workflow, dict) or not workflow:
        return False
    workflow_document = document.get("workflow") if isinstance(document, dict) else None
    if not isinstance(workflow_document, dict):
        return False
    repair = workflow_document.get("dialogue_repair")
    if isinstance(repair, dict) and repair.get("enabled"):
        return False
    repair_id = next((identity for identity, node in workflow.items()
                      if isinstance(node, dict)
                      and node.get("class_type") == "SoyaMossDialogueRepairV2_mdsoya"), None)
    if repair_id is None:
        return False
    source = (workflow[repair_id].get("inputs") or {}).get("prompt_json")
    if not (isinstance(source, list) and len(source) == 2):
        return False
    changed = False
    for identity, node in workflow.items():
        if str(identity) == str(repair_id) or not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for name, link in inputs.items():
            if (isinstance(link, list) and len(link) == 2
                    and str(link[0]) == str(repair_id)):
                inputs[name] = list(source)
                changed = True
    return changed


def _moss_regeneration(document: dict, negative: str, workflow_defaults: dict,
                       seed=None, dialogue_repair: dict | None = None) -> str:
    """Re-emit a saved MOSS document, filling missing values from the preset."""
    from modes.moss_prompt_builder import (
        MossPromptBuilder, build_controller, drop_empty_moss_boxes,
        merge_lora_lists, prune_dropped_character_loras, resync_dialogue_meta,
    )

    workflow = document.get("workflow") or {}
    reference = workflow.get("reference") if isinstance(workflow.get("reference"), dict) else {}
    if not reference and isinstance(document.get("reference"), dict):
        reference = document["reference"]
    reference_active = workflow_profiles.MOSS_REFERENCE_ENABLED and bool(reference.get("activate"))
    width = workflow.get("width") or 1024
    height = workflow.get("height") or 1024
    moss = drop_empty_moss_boxes(document["moss"], width, height)
    saved_loras = workflow.get("loras") if isinstance(workflow.get("loras"), dict) else {}
    loras = merge_lora_lists(saved_loras)
    if not loras:
        loras = merge_lora_lists(workflow_defaults.get("STYLE_LORA_DATA", {}))
    loras = prune_dropped_character_loras(loras, moss, document["moss"])
    saved_sampling = workflow.get("sampling")
    if saved_sampling is not None and not isinstance(saved_sampling, dict):
        raise ValueError("MOSS sampling settings must be an object")
    sampling = {**workflow_defaults.get("workflow.sampling", {}), **(saved_sampling or {})}
    saved_hiresfix = workflow.get("hiresfix")
    if saved_hiresfix is not None and not isinstance(saved_hiresfix, dict):
        raise ValueError("MOSS hiresfix settings must be an object")
    hiresfix = None
    if isinstance(saved_hiresfix, dict):
        default_hrf_sampling = workflow_defaults.get("workflow.hiresfix.sampling")
        if not isinstance(default_hrf_sampling, dict):
            default_hrf_sampling = {}
        saved_hrf_sampling = saved_hiresfix.get("sampling")
        if saved_hrf_sampling is not None and not isinstance(saved_hrf_sampling, dict):
            raise ValueError("MOSS hiresfix sampling settings must be an object")
        hrf_sampling = {**default_hrf_sampling, **(saved_hrf_sampling or {})}
        if not hrf_sampling and sampling:
            hrf_sampling = {**sampling, "denoise": 0.25}
        activate = bool(saved_hiresfix.get("activate"))
        hiresfix = {
            "activate": activate,
            "scale_by": float(saved_hiresfix.get("scale_by", 1.0)) if activate else 1.0,
            "restore_size": bool(saved_hiresfix.get("restore_size", False)) if activate else False,
            "sampling": hrf_sampling,
        }
    model = workflow.get("model") or workflow_defaults.get("workflow.model", "")
    controller = build_controller(
        model=model,
        clip=workflow.get("clip") or workflow_defaults.get("workflow.clip", ""),
        vae=workflow.get("vae") or workflow_defaults.get("workflow.vae", ""),
        width=width,
        height=height,
        batch_size=workflow.get("batch_size") or 1,
        seed=int(seed) if seed is not None else int(workflow.get("seed") or 0),
        negative=workflow.get("negative") or negative or "",
        sampling=sampling, lora_list=loras,
        lora_filter=saved_loras.get("filter", ""),
        clip_device=workflow.get("clip_device") or workflow_defaults.get("workflow.clip_device") or DEFAULT_CLIP_DEVICE,
        sequential_offload=workflow.get("sequential_offload", workflow_defaults.get("workflow.sequential_offload", False)),
        hiresfix=hiresfix,
        nag=workflow.get("nag") if isinstance(workflow.get("nag"), dict) else workflow_defaults.get(NAG_KEY),
        character_routing=workflow.get("character_routing"),
    )
    rebuilt = MossPromptBuilder.build(moss, controller)
    # A replay keeps the source captured with the original request, but the
    # current request owns the enabled flag: turning the toggle off must also
    # skip repair when an already saved document is redrawn.
    control = dialogue_repair if isinstance(dialogue_repair, dict) else workflow.get("dialogue_repair")
    if isinstance(control, dict) and str(control.get("source") or "").strip():
        rebuilt["workflow"]["dialogue_repair"] = {
            "enabled": bool(control.get("enabled")),
            "anchor": str(control.get("anchor") or ""),
            "source": str(control.get("source") or ""),
        }
    if reference_active:
        rebuilt["workflow"]["reference"] = copy.deepcopy(current_moss_reference(reference))
    saved_dmeta = workflow.get("dialogue_meta")
    has_text_items = any(
        isinstance(entry, dict) and str(entry.get("label") or "").strip().lower() == "text"
        for entry in (rebuilt.get("moss", {}).get("items") or [])
    )
    if has_text_items and isinstance(saved_dmeta, list) and saved_dmeta:
        rebuilt["workflow"]["dialogue_meta"] = copy.deepcopy(saved_dmeta)
        saved_items = document["moss"]["items"]
        if len(moss["items"]) != len(saved_items):
            kept_indices = [
                index for index, item in enumerate(saved_items)
                if drop_empty_moss_boxes({**document["moss"], "items": [item]}, width, height).get("items")
            ]
            rebuilt["workflow"]["dialogue_meta"] = resync_dialogue_meta(
                saved_dmeta, rebuilt["moss"], kept_indices, width, height)
    i2i = workflow.get("i2i")
    if isinstance(i2i, dict) and i2i.get("activate"):
        rebuilt["workflow"]["i2i"] = copy.deepcopy(i2i)
    if "assets" in document:
        rebuilt["assets"] = copy.deepcopy(document["assets"])
    return MossPromptBuilder.dumps(rebuilt)


def _moss_style_lora_triggers(lora_list: list[dict]) -> list[str]:
    """Collect enabled global MOSS/ANIMA style LoRA triggers in order without duplicates."""
    from modes.illust_prompt_builder import IllustPromptBuilder

    collected: list[str] = []
    for item in lora_list or []:
        if not isinstance(item, dict):
            continue
        if item.get("enabled", True) is False:
            continue
        if str(item.get("CHAR") or "").strip():
            continue
        base = str(item.get("BASE") or "anima").strip().lower()
        if base not in {"moss", "anima"}:
            continue
        try:
            if not float(item.get("str", 1.0)):
                continue
        except (TypeError, ValueError):
            continue
        trigger = str(item.get("trigger") or "").strip()
        if trigger:
            collected.extend(_split_common_artist_tags(trigger))
    return IllustPromptBuilder.deduplicate_tag_list(collected)


def _moss_document(fields: dict, negative: str, layout, *, workflow_defaults: dict,
                   seed=None, single_subject: bool = False, bot_dir=None,
                   assets: dict | None = None,
                   dialogue_repair: dict | None = None) -> str:
    """Emit ``{"moss": ..., "workflow": ...}`` for a MOSS workflow."""
    from modes.illust_prompt_builder import IllustPromptBuilder
    from modes.moss_prompt_builder import (
        MossNpcPromptBuilder, MossPromptBuilder, add_character_lora_triggers,
        build_controller, build_moss_hiresfix, build_moss_layout, extract_dialogue_meta,
        merge_lora_lists, prune_dropped_character_loras,
    )
    assets = assets if isinstance(assets, dict) else {}

    width = int(fields.get("IMG_W") or workflow_defaults.get("workflow.width") or 1024)
    height = int(fields.get("IMG_H") or workflow_defaults.get("workflow.height") or 1024)
    if single_subject:
        # The NPC generation node's card values go straight into the dedicated
        # NPC builder: one summary caption, no regional items or bboxes.
        moss = MossNpcPromptBuilder.build_layout(
            fields.get("ANIMA_CONTENT", ""), fields=fields)
    else:
        moss = build_moss_layout(layout, fields.get("ANIMA_CONTENT", ""), fields=fields,
                                 image_width=width, image_height=height)
    # Character-card LoRAs have no loader of their own in the MOSS graph. Merge
    # them with the preset's common set so the one batch loader applies both.
    lora_list = merge_lora_lists(
        fields.get("LORA_DATA", {}),
        fields.get("STYLE_LORA_DATA", {}),
        workflow_defaults.get("STYLE_LORA_DATA", {}),
    )
    moss_style_triggers = _moss_style_lora_triggers(lora_list)
    moss_artist_tags = common_artist_tags_for_bases(
        workflow_defaults.get(COMMON_ARTIST_KEY), ("moss", "anima")
    )
    _prepend_moss_summary_tags(
        moss,
        IllustPromptBuilder.deduplicate_tag_list([*moss_style_triggers, *moss_artist_tags]),
    )
    reference = None if single_subject else build_moss_reference(fields, bot_dir, assets, moss)
    if not single_subject:
        lora_list = prune_dropped_character_loras(lora_list, moss, layout)
    sampling = (fields.get("workflow.sampling") or fields.get("MOSS_FIRST_SAMPLER")
                or workflow_defaults.get("workflow.sampling")
                or workflow_defaults.get("MOSS_FIRST_SAMPLER") or {})
    if not isinstance(sampling, dict):
        raise ValueError("MOSS sampling settings must be an object")
    model = (fields.get("workflow.model") or fields.get("MOSS_DIFFUSION_MODEL")
             or workflow_defaults.get("workflow.model")
             or workflow_defaults.get("MOSS_DIFFUSION_MODEL") or "")
    clip = (fields.get("workflow.clip") or fields.get("MOSS_CLIP_MODEL")
            or workflow_defaults.get("workflow.clip")
            or workflow_defaults.get("MOSS_CLIP_MODEL") or "")
    vae = (fields.get("workflow.vae") or fields.get("MOSS_VAE_MODEL")
           or workflow_defaults.get("workflow.vae")
           or workflow_defaults.get("MOSS_VAE_MODEL") or "")
    controller_loras = fields.get("workflow.loras")
    controller_loras = controller_loras if isinstance(controller_loras, dict) else {}
    seed_value = int(seed) if seed is not None else int(fields.get("SEED") or 0)
    hiresfix = build_moss_hiresfix(
        fields, workflow_defaults, fallback_sampling=sampling,
        default_size=1.5, default_restore_size=False,
    )
    controller = build_controller(
        model=model, clip=clip, vae=vae, width=width, height=height,
        batch_size=fields.get("workflow.batch_size") or 1, seed=seed_value,
        negative=fields.get("NEGATIVE_ANIMA") or negative or "",
        sampling=sampling, lora_list=lora_list,
        lora_filter=controller_loras.get("filter", ""),
        clip_device=fields.get("workflow.clip_device") or workflow_defaults.get("workflow.clip_device") or DEFAULT_CLIP_DEVICE,
        sequential_offload=fields.get("workflow.sequential_offload", workflow_defaults.get("workflow.sequential_offload", False)),
        hiresfix=hiresfix,
        nag=fields.get(NAG_KEY) if isinstance(fields.get(NAG_KEY), dict) else workflow_defaults.get(NAG_KEY),
        character_routing=fields.get(MOSS_CHARACTER_ROUTING_KEY),
    )
    rebuilt = MossPromptBuilder.build(moss, controller)
    add_character_lora_triggers(rebuilt["moss"], controller["loras"])
    if not single_subject:
        dialogue_meta = extract_dialogue_meta(layout, rebuilt["moss"], width, height)
        if dialogue_meta:
            rebuilt["workflow"]["dialogue_meta"] = dialogue_meta
    # The in-graph repair node reads this control block. Keep it even when the
    # toggle is off: the node sees enabled=false and passes the document through.
    if isinstance(dialogue_repair, dict) and str(dialogue_repair.get("source") or "").strip():
        rebuilt["workflow"]["dialogue_repair"] = {
            "enabled": bool(dialogue_repair.get("enabled")),
            "anchor": str(dialogue_repair.get("anchor") or ""),
            "source": str(dialogue_repair.get("source") or ""),
        }
    if reference:
        # Reference control stays in the workflow section; ``moss`` is pure layout.
        rebuilt["workflow"]["reference"] = reference
        if assets:
            rebuilt["assets"] = assets
        logging.info(
            "[MOSS:REF] document mode=%s pictures=%s assets=%d mp=%s strength=%s fidelity=%s model=%s sampling=%s loras=%d",
            reference.get("mode"),
            [(item["picture"], item["name"], item["kind"], str(item.get("asset") or "")[:12])
             for item in reference["pictures"]],
            len(assets), reference.get("megapixels"), reference.get("strength"), reference.get("fidelity"),
            model, sampling, len(lora_list),
        )
    return MossPromptBuilder.dumps(rebuilt)


def _without_moss_text_items(layout):
    """Drop entire balloon objects without changing the model's other output."""
    if not isinstance(layout, dict) or not isinstance(layout.get("items"), list):
        return layout
    out = {**layout, "items": [item for item in layout["items"]
        if not isinstance(item, dict) or str(item.get("label") or "").strip().lower() != "text"]}
    out.pop("_dialogue_meta", None)
    return out


def build_illustration_json(positive: str, negative: str, *, input_dir,
                            mask_location="region_mask", seed=None, workflow_defaults=None, bot_dir=None,
                            include_face_embeddings=True, render_target=None,
                            moss_layout=None, npc_representative=False,
                            dialogue_repair=None, manga_disable_bubbles=False) -> str:
    saved_moss = None
    if isinstance(positive, str) and positive.lstrip().startswith("{"):
        try:
            candidate = json.loads(positive)
        except json.JSONDecodeError:
            candidate = None
        if is_moss_document(candidate):
            saved_moss = candidate
    if saved_moss is not None:
        if manga_disable_bubbles:
            saved_moss["moss"] = _without_moss_text_items(saved_moss["moss"])
        # Regeneration/replay keeps the saved layout, models and sampling. The
        # current preset only fills values the saved document does not carry.
        return _moss_regeneration(saved_moss, negative, workflow_defaults or {}, seed,
                                  dialogue_repair=dialogue_repair)
    payload = illustration_fields(positive, negative)
    fields = payload["fields"]
    if render_target is not None:
        if render_target not in {"character", "background"}:
            raise ValueError(f"잘못된 DUAL_VAE 출력 대상: {render_target}")
        fields["RENDER_TARGET"] = render_target
    moss_workflow = moss_layout is not None or is_moss_prompt_defaults(workflow_defaults)
    if (not moss_workflow
            and not positive.lstrip().startswith("{")
            and isinstance(workflow_defaults, dict)
            and COMMON_ARTIST_KEY in workflow_defaults):
        merge_common_artist_tags(
            fields,
            workflow_defaults.get(COMMON_ARTIST_KEY),
            anima_bases=("anima",),
        )
    for key, defaults in (workflow_defaults or {}).items():
        if key == COMMON_ARTIST_KEY:
            continue
        if key.startswith("workflow.") and not moss_workflow:
            payload.setdefault("workflow", {})
            if read_prompt_path(payload, key) is None:
                write_prompt_path(payload, key, copy.deepcopy(defaults))
            continue
        if key == STYLE_REF_KEY:
            if positive.lstrip().startswith("{"):
                fields.setdefault(key, default_style_ref())
            else:
                fields[key] = copy.deepcopy(defaults)
            continue
        if _is_lora_data_key(key):
            if positive.lstrip().startswith("{"):
                # An already structured request is a complete saved generation.
                fields.setdefault(key, copy.deepcopy(defaults))
                fields.setdefault(key.removesuffix("_DATA") + "_ACTIVATE",
                                  bool((fields.get(key) or {}).get("list")))
                continue
            include_triggers = (
                not moss_workflow
                and (render_target is None or key not in {"LORA_DATA", "BG_LORA_DATA"}
                     or key == ("LORA_DATA" if render_target == "character" else "BG_LORA_DATA"))
            )
            merge_workflow_loras(fields, key, defaults, include_triggers=include_triggers)
            continue
        if key not in fields:
            fields[key] = copy.deepcopy(defaults)
        elif isinstance(defaults, dict) and isinstance(fields[key], dict):
            fields[key] = {**defaults, **fields[key]}
    if render_target is not None:
        # Both loaders are fed complete independent sets; the selector chooses
        # the model/VAE and suppresses a second sampler LoRA application.
        for key in ("LORA_DATA", "BG_LORA_DATA"):
            fields.setdefault(key, {"list": []})
            fields.setdefault(key.removesuffix("_DATA") + "_ACTIVATE", bool(fields[key]["list"]))
    assets = payload.setdefault("assets", {})
    for key in ("LORA_DATA", "FACE_LORA_DATA", "STYLE_LORA_DATA", "BG_LORA_DATA"):
        _normalize_payload_paths(fields.get(key, {}), path_fields=frozenset({"lora_path"}), block_name=key)
    if moss_workflow:
        # MOSS keeps the layout and controller in one document. When SnapRef Moss
        # is enabled, reference pictures and control data travel under
        # workflow.reference plus the shared base64 assets; the moss layout
        # itself stays a pure generation prompt.
        if manga_disable_bubbles:
            moss_layout = _without_moss_text_items(moss_layout)
        return _moss_document(fields, negative, moss_layout,
                              workflow_defaults=workflow_defaults or {}, seed=seed,
                              single_subject=bool(npc_representative),
                              bot_dir=bot_dir, assets=assets,
                              dialogue_repair=dialogue_repair)
    def input_path(value):
        # Resolve the Comfy directory only for legacy path-based assets.
        # Original bot references and embedded JSON must not access it.
        root = Path(input_dir).resolve()
        path = (root / str(value).replace("\\", "/")).resolve()
        if not path.is_relative_to(root) or path == root:
            raise ValueError(f"Illustration input is outside INPUT: {value}")
        return path

    def embed(path):
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        assets.setdefault(digest, {"encoding": "base64", "name": path.name,
                                  "media_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                                  "sha256": digest, "data": base64.b64encode(data).decode("ascii")})
        return digest

    # Legacy face matching needs embeddings; spatial face matching does not.
    cache = fields.pop("CACHE_PATH", {})
    if not include_face_embeddings:
        # Spatial FD/ED matching reads geometry, including for a new NPC whose
        # cache has never existed. Saved JSON may still contain old embeddings.
        old_embeddings = fields.pop("FACE_EMBEDDINGS", [])
        image_assets = {entry.get(key) for entry in fields.get("SNAPREF", {}).get("references", [])
                        for key in ("asset", "face_asset", "source_asset", "face_source_asset")}
        image_assets.update(
            entry.get("asset") for entry in fields.get(STYLE_REF_KEY, {}).get("references", [])
            if isinstance(entry, dict)
        )
        image_assets.add(fields.get("REGION_MASK"))
        for entry in old_embeddings:
            if entry.get("asset") not in image_assets:
                assets.pop(entry.get("asset"), None)
    elif "FACE_EMBEDDINGS" not in fields:
        fields["FACE_EMBEDDINGS"] = [
            {"CHAR": item["CHAR"], "asset": embed(input_path(item["emb_path"]))}
            for item in cache.get("list", [])
        ]
    refs = fields.pop("FACE_ID_DIR", {})
    snapref = fields.setdefault("SNAPREF", {"enabled": False})
    if "references" not in snapref:
        snapref["references"] = []
        if snapref.get("enabled") and (snapref.get("strength_scale") != "linear" or float(snapref.get("strength", 1.0)) > 0):
            # A user-selected reference directory can override face identity data.
            override = snapref.pop("dir", None)
            entries = refs.get("list", [])
            if override:
                entries = [{"CHAR": (fields.get("CHAR_LIST") or [""])[0], "ipa_path": override}]
            bot_root = Path(bot_dir).resolve() if bot_dir else None
            for entry in entries:
                value = entry.get("snapref_path") or entry["ipa_path"]
                relative = Path(str(value).replace("\\", "/"))
                if ".." in relative.parts:
                    raise ValueError(f"Illustration input is outside INPUT: {value}")
                relative = relative.parent if relative.suffix else relative
                artifact = char_root = None
                if bot_root and relative.parts and relative.parts[0] == "soya_bot":
                    candidate = (bot_root / Path(*relative.parts[1:])).resolve()
                    if candidate.is_relative_to(bot_root):
                        artifact = candidate
                    if len(relative.parts) >= 3:
                        candidate = (bot_root / relative.parts[1] / relative.parts[2]).resolve()
                        if candidate.is_relative_to(bot_root):
                            char_root = candidate
                face = None
                if artifact and (artifact / "_face_image.webp").is_file():
                    face = (artifact / "_face_image.webp").resolve()
                images = []
                if char_root:
                    # The bot project owns the representative images; the input
                    # folder only holds staging copies for path-based workflows.
                    for name in entry.get("snapref_images") or []:
                        name = str(name).strip()
                        if not name or name in {".", ".."} or "/" in name or "\\" in name:
                            continue
                        candidate = (char_root / name).resolve()
                        if candidate.is_relative_to(char_root) and candidate.is_file():
                            images.append(candidate)
                if not images and artifact and char_root:
                    # Older prompts carry no image names; the card still records
                    # which representative its FACE was generated from.
                    record = artifact / "_face_image_source.json"
                    source = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
                    source = source.get("source_filename") if isinstance(source, dict) else ""
                    candidate = (char_root / str(source or "")).resolve()
                    if source and candidate.is_relative_to(char_root) and candidate.is_file():
                        images = [candidate]
                        print(f"[SnapRef] {entry['CHAR']}: 입력 폴더 대신 봇 데이터 참조: {source}")
                if not images and "snapref_images" not in entry:
                    # Old prompts without original filenames can still use their
                    # explicit input directory. New bot prompts never need it.
                    directory = input_path(relative)
                    staged = sorted(p for p in directory.glob("*") if p.is_file()
                                    and p.stem.casefold() == "representation"
                                    and p.suffix.lower() in IMAGE_EXTENSIONS)
                    if staged:
                        second = next((p for p in sorted(directory.glob("sub_1.*"))
                                       if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS), None)
                        images = [staged[0], *([second] if second else [])]
                if not images and face:
                    # Face-only cards still carry identity, though framing is tighter.
                    images = [face]
                    print(f"[SnapRef] {entry['CHAR']}: 대표 이미지가 없어 얼굴 이미지 사용")
                if images:
                    reference = {"CHAR": entry["CHAR"], "asset": embed(images[0])}
                    if entry.get("ref") in AGGREGATED_REFERENCE_REFS:
                        reference["ref"] = entry["ref"]
                    if face:
                        reference["face_asset"] = embed(face)
                    snapref["references"].append(reference)
                    modes = {reference_stage_delivery(snapref, stage) for stage in ("first", "face")}
                    for secondary in ("face", "representative"):
                        if secondary not in modes:
                            continue
                        if secondary == "representative":
                            second = images[1] if len(images) > 1 else None
                        else:
                            second = face if face != images[0] else None
                        if second is None:
                            label = "얼굴 이미지" if secondary == "face" else "두 번째 대표 이미지"
                            print(f"[SnapRef] {entry['CHAR']}: {label}가 없어 대표 이미지 1장 사용")
                            continue
                        snapref["references"].append({"CHAR": entry["CHAR"], "asset": embed(second),
                                                      "role": secondary})
    preprocess_reference_images(payload)
    embed_style_ref_images(payload)
    multi = fields.get("MULTI_CHAR", {})
    if not multi.get("enable") and snapref.get("enabled"):
        ref_chars = list(dict.fromkeys(
            str(item.get("CHAR") or "")
            for item in (snapref.get("references") or [])
            if isinstance(item, dict) and item.get("asset")
        ))
        snapref["two_characters"] = (len(ref_chars) == 2)
    else:
        snapref["two_characters"] = False
    if multi.get("enable") and "REGION_MASK" not in fields:
        directory = input_path(mask_location)
        images = sorted(p for p in directory.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise FileNotFoundError(f"Regional mask is missing: {directory}")
        fields["REGION_MASK"] = embed(images[0])
    if seed is not None:
        fields["SEED"] = int(seed)
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def is_illustration_json_workflow(workflow: dict) -> bool:
    return any(isinstance(node, dict) and str(node.get("class_type", "")).startswith("Soya")
               and "V2" in node.get("class_type", "") and "prompt_json" in node.get("inputs", {})
               for node in workflow.values())
