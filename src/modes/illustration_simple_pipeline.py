"""Simple live-streaming illustration & manga orchestration pipeline.

Reuses the existing tuned OUTFIT (enhance.txt), NPC (npc_generation*.txt), and
DETAIL (detail*.txt / detail_manga*.txt) prompts and parsers so Simple Mode
produces one 3-zone JSON object per cut:
  1. "outfit" : current visible outfit/hair checkpoint (loop-fed to cut k+1 within one reply)
  2. "npc"    : new unregistered NPC visual cards (same schema as NPC generation node)
  3. "scene"  : single illustration or MOSS manga page descriptor
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
import traceback

from illustration_image_sizes import (
    default_llm_image_size,
    is_llm_image_size_enabled,
)
from manga_page_vocabulary import (
    CONTOUR_SHAPE_PREFIXES, PAGE_BOUNDARIES, PANEL_CAMERA_DISTANCE, PANEL_FRAME_CONTOUR, PANEL_SHAPE,
    PANEL_SLANT_DIRECTION, normalize_choice,
)
from modes import illustration_context_pipeline as pipeline
from modes import illustration_npc
from modes import illustration_prompt_builders as prompt_builders
from modes import illustration_scene_pipeline as scene_pipeline
from modes.illustration_prompt_assembly import PromptText, prompt_join, prompt_sub, variable
from modes.moss_prompt_builder import clamp_centered_bbox
from modes.moss_prompt_contract import is_moss_natural_detail, select_detail_prompt_key
from modes.visual_profiles import resolve_visual_base


SIMPLE_CUT_OPEN = "«soya_cut»"
SIMPLE_CUT_CLOSE = "«/soya_cut»"
_SIMPLE_CUT_BLOCK_RE = re.compile(
    r"«soya_cut»([\s\S]*?)«/soya_cut»",
    re.IGNORECASE,
)
_THINKING_BLOCK_RE = re.compile(
    r"<(?:Thoughts|think|thinking)\b[^>]*>[\s\S]*?</(?:Thoughts|think|thinking)>",
    re.IGNORECASE,
)
_UNCLOSED_THINKING_OPEN_RE = re.compile(
    r"<(?:Thoughts|think|thinking)\b[^>]*>[\s\S]*\Z",
    re.IGNORECASE,
)
_SIMPLE_CUT_FIELD_RE = re.compile(
    r"«\s*([a-zA-Z0-9_]+)\s*=\s*([\s\S]*?)\s*»",
)
_NPC_SPEC_RE = re.compile(r"^([^(（:：]+?)(?:\s*[\(（:：]\s*([\s\S]*?)\s*[\)）]?)?$")
_OUTPUT_FORMAT_SECTION_RE = re.compile(
    r"(?ms)^(?:#{1,6}[ \t]*)?OUTPUT(?: SCHEMA| FORMAT)?[ \t]*\r?\n"
    r".*?(?=^(?:#{1,6}[ \t]+\S|[A-Z][A-Z &/\u2014_-]*[ \t]*$)|\Z)"
)
_KEY_VISUAL_SECTION_RE = re.compile(
    r"(?ms)^KEY VISUAL[ \t]*\r?\n"
    r".*?(?=^(?:#{1,6}[ \t]+\S|[A-Z][A-Z &/\u2014_-]*[ \t]*$)|\Z)"
)
_OUTFIT_OUTPUT_SECTION_RE = re.compile(
    r"(?ms)^OUTPUT[ \t]*\r?\n"
    r".*?(?=^[A-Z][A-Z &/\u2014_-]*[ \t]*$|\Z)"
)
_COMPLETED_JSON_INTEGER_RE = re.compile(r"(\d+)\s*[,}]")
_RECENT_PAGE_LAYOUT_LIMIT = 4
_NPC_RETURN_HEADER_RE = re.compile(
    r"(?m)^Return one JSON object[^\r\n]*$"
)
_DETAIL_USER_TAIL_RE = re.compile(
    r"(?ms)\n\nReturn (?:one JSON object|TOON)[\s\S]*\Z"
)
_DIALOGUE_OUTPUT_FORMAT_SECTION_RE = re.compile(
    r"(?ms)^Output format:[ \t]*\r?\n"
    r".*?(?=^(?:Subtitle writing rules:|Rules:|Scene contract:|[A-Z][A-Za-z ]+:[ \t]*$)|\Z)"
)
_DIALOGUE_SCENE_CONTRACT_SECTION_RE = re.compile(
    r"(?ms)^Scene contract:[ \t]*\r?\n"
    r".*?(?=^(?:[A-Z][A-Za-z ]+:[ \t]*$|Set each emitted entry)|\Z)"
)
_DIALOGUE_WINDOW_BULLETS_RE = re.compile(
    r"(?m)^- (?:For each(?: selected)? scene, search its upper_window[^\r\n]*"
    r"|Use lower_window only when upper_window[^\r\n]*"
    r"|Never cross the supplied window boundaries[^\r\n]*"
    r"|If neither bounded window[^\r\n]*)\r?\n?"
)
_DIALOGUE_STANDALONE_BULLETS_RE = re.compile(
    r"(?m)^- (?:Emit exactly one scene object for every supplied selected scene[^\r\n]*"
    r"|Use each supplied exact Cxxx anchor once[^\r\n]*"
    r"|Never omit or skip a supplied scene object[^\r\n]*"
    r"|Do not output explanations, alternatives, confidence scores[^\r\n]*"
    r"|Output only the required JSON object, without Markdown fences[^\r\n]*)\r?\n?"
)


_GENERIC_GROUP_EXACT = frozenset({
    "crowd", "crowds", "bystander", "bystanders", "passerby", "passersby",
    "people", "person", "persons", "villagers", "townsfolk", "citizens",
    "audience", "spectators", "stranger", "strangers", "guests", "customers",
    "patrons", "students", "soldiers", "guards", "bandits", "thugs", "cultists",
    "assassins", "merchants", "servants", "maids", "monks", "disciples",
    "warriors", "knights", "riders", "sailors", "dockworkers", "workers",
    "laborers", "men", "women", "boys", "girls", "children", "kids",
    "enemies", "allies", "extras", "extra", "npc", "npcs", "mob", "mobs",
    "group", "others", "background", "anonymous", "unknown", "unnamed",
    "none", "n/a", "nobody", "someone", "somebody", "anyone", "silhouette",
    "silhouettes", "shadow", "shadows", "figure", "figures",
    "군중", "인파", "관중", "행인", "행인들", "사람들", "손님들", "병사들",
    "경비병들", "도적들", "산적들", "무사들", "사교도들", "학생들", "마을사람들",
    "마을 사람들", "엑스트라", "엑스트라들", "지나가는 사람들", "익명", "불명",
    "미상", "없음", "기타", "주변인", "주변인들", "배경인물", "배경 인물",
})
_GENERIC_GROUP_PREFIX_RE = re.compile(
    r"^(?:(?:\d+|two|three|four|five|six|seven|eight|nine|ten|several|multiple|many|some|a\s+group\s+of|group\s+of|pair\s+of|couple\s+of|crowd\s+of)\s+|"
    r"(?:\d+\s*명(?:의)?|두\s*명(?:의)?|세\s*명(?:의)?|여러|다수(?:의)?|수많은)\s+)",
    re.IGNORECASE,
)


def _is_generic_group_or_anonymous_label(raw_label: str) -> bool:
    """Return True for plural crowd/group or anonymous placeholders that should not become NPC cards."""
    cleaned = _collapse_ws(raw_label).strip("\"'“”[]()").casefold()
    if not cleaned:
        return True
    normalized_space = re.sub(r"[_\-]+", " ", cleaned).strip()
    if cleaned in _GENERIC_GROUP_EXACT or normalized_space in _GENERIC_GROUP_EXACT:
        return True
    if _GENERIC_GROUP_PREFIX_RE.match(normalized_space):
        return True
    if re.search(r"(?:^|\s)(?:crowd|bystanders|passersby|spectators|extras|background\s+\w+|군중|인파|엑스트라)$", normalized_space):
        return True
    if re.search(r"[가-힣]들$", normalized_space):
        return True
    return False


def _collapse_ws(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _sanitize_npc_storage_name(raw_name: str) -> str:
    """Convert a narrative NPC label into a storage-safe identifier matching bot_mode rules."""
    from modes.bot_mode import validate_bot_storage_name

    cleaned = _collapse_ws(raw_name).strip("\"'“”[]()").replace(",", "")
    if not cleaned:
        return ""
    if not validate_bot_storage_name(cleaned, "NPC 이름"):
        return cleaned
    candidate = re.sub(r"[\s/\\:*?\"<>|,]+", "_", cleaned).strip("._-")
    if candidate and not validate_bot_storage_name(candidate, "NPC 이름"):
        return candidate
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:8]
    return f"NPC_{digest}"


def _parse_csv_items(raw: str) -> list[str]:
    if not raw:
        return []
    # Split on commas outside parentheses so "Anna(silver hair, red coat), Bob" works cleanly.
    items: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in raw:
        if ch in "（(":
            depth += 1
            buf.append(ch)
        elif ch in "）)":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in ",，\n" and depth == 0:
            part = "".join(buf).strip()
            if part:
                items.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return [item for item in items if item and item.lower() not in ("none", "없음", "-", "n/a")]


def parse_simple_cut_marker(raw_inner: str) -> dict:
    """Parse inner content of one ``«soya_cut»...«/soya_cut»`` block."""
    fields: dict[str, str] = {}
    for match in _SIMPLE_CUT_FIELD_RE.finditer(str(raw_inner or "")):
        key = match.group(1).strip().lower()
        val = match.group(2).strip()
        if key:
            fields[key] = val

    chars = list(dict.fromkeys(_parse_csv_items(fields.get("chars", ""))))
    raw_npcs = _parse_csv_items(fields.get("new_npcs", ""))
    new_npcs: list[dict] = []
    seen_npc: set[str] = set()
    for spec in raw_npcs:
        m = _NPC_SPEC_RE.match(spec)
        if not m:
            continue
        raw_label = _collapse_ws(m.group(1))
        desc = _collapse_ws(m.group(2) or "")
        safe_name = _sanitize_npc_storage_name(raw_label)
        if not safe_name or safe_name.casefold() in seen_npc:
            continue
        seen_npc.add(safe_name.casefold())
        aliases = list(dict.fromkeys(x for x in (raw_label, safe_name) if x))
        new_npcs.append({
            "name": safe_name,
            "raw_name": raw_label,
            "aliases": aliases,
            "description": desc or f"Story character {raw_label}",
        })

    moment = _collapse_ws(fields.get("moment", ""))
    if not moment and not fields:
        moment = _collapse_ws(raw_inner)

    return {
        "chars": chars,
        "new_npcs": new_npcs,
        "moment": moment,
        "raw": str(raw_inner or "").strip(),
    }


def strip_thinking_blocks(text: str) -> str:
    """Remove model reasoning blocks (``<Thoughts>...</Thoughts>``, ``<think>...</think>``)."""
    cleaned = _THINKING_BLOCK_RE.sub("", str(text or ""))
    cleaned = _UNCLOSED_THINKING_OPEN_RE.sub("", cleaned)
    return cleaned


def strip_simple_cut_markers(text: str) -> str:
    """Remove thinking blocks and closed/unclosed ``«soya_cut»`` blocks from narrative text."""
    cleaned = strip_thinking_blocks(str(text or ""))
    cleaned = _SIMPLE_CUT_BLOCK_RE.sub("", cleaned)
    # Also remove any trailing unclosed marker fragment if streaming cut mid-marker.
    open_idx = cleaned.lower().rfind(SIMPLE_CUT_OPEN.lower())
    if open_idx != -1:
        cleaned = cleaned[:open_idx]
    return cleaned.strip()


def extract_simple_cuts_from_text(text: str) -> list[dict]:
    """Extract all closed ``«soya_cut»`` markers and their preceding narrative deltas."""
    source = strip_thinking_blocks(str(text or ""))
    cuts: list[dict] = []
    prev_end = 0
    accumulated_parts: list[str] = []
    segmented_parts: list[str] = []
    for idx, match in enumerate(_SIMPLE_CUT_BLOCK_RE.finditer(source)):
        delta = source[prev_end:match.start()].strip()
        prev_end = match.end()
        if delta:
            accumulated_parts.append(delta)
        parsed = parse_simple_cut_marker(match.group(1))
        anchor = f"C{idx + 1:03d}"
        seg_body = delta or parsed["moment"]
        delta_segmented = f"[{anchor}]\n{seg_body}" if seg_body else ""
        if delta_segmented:
            segmented_parts.append(delta_segmented)
        cuts.append({
            "cut_index": idx,
            "slot": idx,
            "anchor_segment": anchor,
            "chars": parsed["chars"],
            "new_npcs": parsed["new_npcs"],
            "moment": parsed["moment"],
            "raw": parsed["raw"],
            "delta_text": delta,
            "accumulated_text": "\n\n".join(accumulated_parts),
            "delta_segmented": delta_segmented,
            "accumulated_segmented": "\n\n".join(segmented_parts),
        })
    return cuts


def normalize_simple_cut_payload(raw_cut: dict, default_index: int = 0) -> dict:
    """Normalize a cut payload received from the plugin bridge or ``simple_attach``."""
    raw_cut = raw_cut if isinstance(raw_cut, dict) else {}
    try:
        cut_index = max(0, int(raw_cut.get("cut_index", raw_cut.get("slot", default_index))))
    except (TypeError, ValueError):
        cut_index = max(0, int(default_index))
    raw_block = str(raw_cut.get("raw") or raw_cut.get("marker") or "").strip()
    if raw_block:
        inner = raw_block
        m = _SIMPLE_CUT_BLOCK_RE.search(raw_block)
        if m:
            inner = m.group(1)
        parsed = parse_simple_cut_marker(inner)
    else:
        parsed = {"chars": [], "new_npcs": [], "moment": "", "raw": ""}

    chars = raw_cut.get("chars")
    if isinstance(chars, list):
        chars_list = [str(c).strip() for c in chars if str(c or "").strip()]
    elif isinstance(chars, str):
        chars_list = _parse_csv_items(chars)
    else:
        chars_list = list(parsed["chars"])

    raw_new_npcs = raw_cut.get("new_npcs")
    new_npcs: list[dict] = []
    if isinstance(raw_new_npcs, list):
        for entry in raw_new_npcs:
            if isinstance(entry, dict):
                raw_label = _collapse_ws(entry.get("raw_name") or entry.get("name") or "")
                safe_name = _sanitize_npc_storage_name(str(entry.get("name") or raw_label))
                if not safe_name:
                    continue
                aliases = entry.get("aliases") if isinstance(entry.get("aliases"), list) else []
                aliases = list(dict.fromkeys(
                    str(a).strip() for a in (raw_label, safe_name, *aliases) if str(a or "").strip()
                ))
                new_npc_entry = {
                    "name": safe_name,
                    "raw_name": raw_label or safe_name,
                    "aliases": aliases,
                    "description": _collapse_ws(entry.get("description") or "") or f"Story character {raw_label or safe_name}",
                }
                source_work = _collapse_ws(entry.get("source_work") or "")
                if source_work:
                    new_npc_entry["source_work"] = source_work
                new_npcs.append(new_npc_entry)
            elif isinstance(entry, str) and entry.strip():
                for parsed_npc in parse_simple_cut_marker(f"«new_npcs={entry}»")["new_npcs"]:
                    new_npcs.append(parsed_npc)
    elif isinstance(raw_new_npcs, str) and raw_new_npcs.strip():
        new_npcs = parse_simple_cut_marker(f"«new_npcs={raw_new_npcs}»")["new_npcs"]
    else:
        new_npcs = list(parsed["new_npcs"])

    moment = _collapse_ws(raw_cut.get("moment") or parsed["moment"])
    delta_text = strip_simple_cut_markers(str(raw_cut.get("delta_text") or ""))
    accumulated_text = strip_simple_cut_markers(str(raw_cut.get("accumulated_text") or ""))
    if not accumulated_text and delta_text:
        accumulated_text = delta_text

    return {
        "cut_index": cut_index,
        "slot": cut_index,
        "anchor_segment": f"C{cut_index + 1:03d}",
        "chars": list(dict.fromkeys(chars_list)),
        "new_npcs": new_npcs,
        "moment": moment,
        "raw": raw_block or parsed["raw"],
        "delta_text": delta_text,
        "accumulated_text": accumulated_text,
    }


def cut0_signature(cut0: dict | str | None) -> str:
    """Compute a deterministic signature for cut 0 so plugin & onOutput attach to the same session."""
    if isinstance(cut0, str):
        cleaned = cut0.strip()
        if re.fullmatch(r"[0-9a-f]{32,64}", cleaned.lower()):
            return cleaned.lower()
        normalized = normalize_simple_cut_payload({"raw": cleaned}, default_index=0)
    elif isinstance(cut0, dict):
        normalized = normalize_simple_cut_payload(cut0, default_index=0)
    else:
        return ""
    canonical = {
        "chars": [c.casefold() for c in normalized.get("chars") or []],
        "new_npcs": [str(n.get("name") or "").casefold() for n in normalized.get("new_npcs") or []],
        "moment": _collapse_ws(normalized.get("moment") or "").casefold(),
    }
    if not any((canonical["chars"], canonical["new_npcs"], canonical["moment"])):
        delta = _collapse_ws(normalized.get("delta_text") or "")[:160].casefold()
        if not delta:
            return ""
        canonical["delta"] = delta
    raw = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def build_simple_roster(
    bot: dict | None,
    *,
    output_mode: str,
    toggles: dict | None = None,
    workshop: str = "illustration",
    lb_extra_entries: list[dict] | None = None,
) -> dict:
    """Build lightweight character roster & mode payload for the companion plugin -> Risu chatVar."""
    mode = str(output_mode or "illustration").strip().lower()
    enabled = pipeline.is_simple_output_mode(mode)
    manga = pipeline.is_manga_output_mode(mode)
    secondary = pipeline.is_secondary_output_mode(mode)
    merged = pipeline.merged_toggles(toggles or {})
    bot_name = str((bot or {}).get("name") or "").strip()

    aliases_map = illustration_npc.registered_aliases_from_bot(bot or {}) if isinstance(bot, dict) else {}
    roster: list[dict] = []
    seen: set[str] = set()

    for char in (bot or {}).get("characters") or []:
        if not isinstance(char, dict):
            continue
        name = str(char.get("name") or "").strip()
        if not name or name.casefold() in seen:
            continue
        seen.add(name.casefold())
        aliases = [str(a).strip() for a in (aliases_map.get(name) or []) if str(a or "").strip()]
        cards = char.get("visual_cards") or []
        hint = ""
        gender_tag = ""
        if isinstance(cards, list) and cards and isinstance(cards[0], dict):
            first = cards[0]
            gender_tag = str(first.get("gender_tag") or "").strip()
            hint = _collapse_ws(first.get("selection_guide") or first.get("visual_context") or "")[:90]
        if not hint:
            hint = gender_tag
        roster.append({
            "name": name,
            "aliases": aliases[:8],
            "hint": hint,
            "is_npc": bool(char.get("npc_generated") is True or char.get("is_npc")),
        })

    for entry in lb_extra_entries or []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        if not name or name.casefold() in seen:
            continue
        seen.add(name.casefold())
        roster.append({
            "name": name,
            "aliases": [],
            "hint": "",
            "is_npc": False,
        })

    count_min = int(merged.get("manga_output_count_min" if manga else "output_count_min") or 1)
    count_max = int(merged.get("manga_output_count_max" if manga else "output_count_max") or 4)
    if count_min > count_max:
        count_min = count_max
    scene_mode = str(merged.get("manga_scene_mode" if manga else "scene_mode") or "manual").strip().lower()
    char_limit = int(merged.get("manga_character_limit" if manga else "character_limit") or 3)
    npc_auto = bool(merged.get("npc_generation_enabled"))
    focus_pref = _collapse_ws(merged.get("manga_focus" if manga else "focus") or "")
    direction_pref = _collapse_ws(merged.get("manga_direction" if manga else "direction") or "")

    def _compact_roster_label(item: dict) -> str:
        name = str(item.get("name") or "").strip()
        aliases = item.get("aliases") or []
        short_alias = ""
        for alias in aliases:
            cleaned = str(alias or "").strip()
            if not cleaned or cleaned.casefold() == name.casefold():
                continue
            if any(ord(ch) > 127 for ch in cleaned):
                short_alias = cleaned
                break
        return f"{name}({short_alias})" if short_alias else name

    main_labels = [_compact_roster_label(item) for item in roster if not item.get("is_npc")]
    npc_labels = [_compact_roster_label(item) for item in roster if item.get("is_npc")]
    roster_lines: list[str] = []
    if main_labels:
        roster_lines.append("Main: " + ", ".join(main_labels))
    if npc_labels:
        roster_lines.append("NPCs: " + ", ".join(npc_labels))
    roster_text = "\n".join(roster_lines) if roster_lines else "(no registered characters)"

    block_noun = "«soya_cut» block" if count_max == 1 else "«soya_cut» blocks"
    if count_min == count_max:
        count_line = (
            f"REQUIRED cut count for this reply: exactly {count_min} "
            f"(STRICTLY emit exactly {count_min} {block_noun} in this reply)."
        )
        budget_target = f"on exactly {count_min}"
    elif scene_mode == "auto":
        count_line = (
            f"REQUIRED cut count for this reply: between {count_min} and {count_max} "
            f"(choose the count within {count_min}-{count_max} based on how many genuinely strong visual beats occur; "
            f"STRICTLY emit at least {count_min} and no more than {count_max} {block_noun})."
        )
        budget_target = f"strictly within {count_min}-{count_max}"
    else:
        count_line = (
            f"REQUIRED cut count for this reply: minimum {count_min}, maximum {count_max} "
            f"(STRICTLY emit at least {count_min} and no more than {count_max} {block_noun} in this reply)."
        )
        budget_target = f"strictly within {count_min}-{count_max}"

    if manga:
        beat_guidance = (
            "Placement: DO NOT place markers on a rigid equal-interval timer. Place each «soya_cut» immediately after "
            "a standout story beat that merits a 2-3 panel manga page (up to 4 when needed) — defining action and consequence, emotional turn, "
            "reveal, clash, physical contact, or loaded dialogue exchange — skipping flat exposition or filler transitions."
        )
    else:
        beat_guidance = (
            "Placement: DO NOT place markers on a rigid equal-interval timer. Place each «soya_cut» immediately after "
            "a standout visual moment that merits a dedicated illustration — decisive action, vivid expression or gaze, "
            "reveal, physical contact, emotional shift, or striking atmosphere — skipping flat exposition or filler transitions."
        )

    if count_max == 1:
        pacing_line = (
            f"{beat_guidance} Choose the single strongest visual peak of the entire reply rather than spending "
            "the lone cut on minor setup."
        )
    else:
        pacing_line = (
            f"{beat_guidance} Variable density is encouraged: cluster cuts closer during intense or climactic sequences "
            f"and leave wider gaps across quiet passages. Keep a running count as you write so the total lands "
            f"{budget_target} — capture strong beats starting from the opening act, keep headroom so the climax and "
            "ending are not starved of cuts, and avoid panic-dumping leftover markers onto weak lines at the very end."
        )

    mode_slot_lines = [
        f"Mode: {'manga page (2-3 panels per cut, up to 4 when needed)' if manga else 'single illustration per cut'}",
        count_line,
        pacing_line,
        f"Max depicted characters per cut: {char_limit}.",
        "Always write «moment=...» in concise English only (even when the story prose is Korean or another language).",
    ]
    if focus_pref:
        mode_slot_lines.append(f"Focus character preference: prioritize visually compelling moments featuring {focus_pref}.")
    if direction_pref:
        mode_slot_lines.append(f"Priority visual direction: {direction_pref}.")
    mode_slot_lines.append(
        (
            "New unregistered NPC tagging: enabled — whenever a depicted named or individually identifiable character is "
            "not in the Registered Character Roster above, list them in «new_npcs=Name(brief role and visible traits)» "
            "on their first appearance (not only in «chars=...»). Write every new NPC Name in English letters only "
            "(A-Z, a-z, 0-9, underscore; never Korean or any other script): romanize a personal name (e.g. Park_Cheol_gyu) "
            "or use a short English role label for an unnamed character (e.g. Dead_Hunter), keep the original-script name "
            "inside the parentheses, and use the exact same English Name in «chars=...»."
            + (
                " If a new NPC comes from an existing fictional work, always include the canonical/English "
                "work title inside the parentheses even if the work title is not written verbatim in the story "
                "(e.g. Yumi(유미, Senran Kagura, Gessen shinobi))."
                if secondary else ""
            )
        )
        if npc_auto
        else "New unregistered NPC tagging: disabled — leave new_npcs empty."
    )
    mode_slot = "\n".join(mode_slot_lines)

    fingerprint_obj = {
        "enabled": enabled,
        "mode": mode,
        "bot_name": bot_name,
        "workshop": workshop,
        "roster_text": roster_text,
        "mode_slot": mode_slot,
    }
    revision = hashlib.sha256(
        json.dumps(fingerprint_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]

    return {
        "enabled": enabled,
        "mode": mode,
        "kind": "manga" if manga else "illustration",
        "bot_name": bot_name,
        "workshop": workshop,
        "revision": revision,
        "roster_count": len(roster),
        "roster_text": roster_text,
        "mode_slot": mode_slot,
        "count_min": count_min,
        "count_max": count_max,
        "character_limit": char_limit,
        "npc_generation_enabled": npc_auto,
    }


def _stringify_outfit_field(value: object) -> str | None:
    if isinstance(value, list):
        return ", ".join(str(x).strip() for x in value if str(x or "").strip())
    if isinstance(value, str):
        return value.strip()
    return None


def normalize_outfit_patch(raw_patch: object) -> dict[str, dict[str, str]] | None:
    """Normalize a Zone 1 outfit patch into ``{char_name: {outfit/hair: str}}``.

    Handles both the standard nested object form (``{"Name": {"outfit": "...", "hair": "..."}}``)
    and flattened LLM responses (``{"Name": "outfit tags...", "hair": "hair tags..."}``).
    Returns ``None`` if ``raw_patch`` is not a dict or contains invalid value shapes.
    """
    if not isinstance(raw_patch, dict):
        return None
    normalized: dict[str, dict[str, str]] = {}
    stray_fields: dict[str, str] = {}
    coerced_names: list[str] = []
    for raw_name, raw_state in raw_patch.items():
        cleaned_name = str(raw_name or "").strip()
        if not cleaned_name:
            continue
        folded_key = cleaned_name.casefold()
        if isinstance(raw_state, dict):
            entry: dict[str, str] = {}
            for field in ("outfit", "hair"):
                if field not in raw_state:
                    continue
                text_val = _stringify_outfit_field(raw_state.get(field))
                if text_val is None:
                    return None
                entry[field] = text_val
            if entry:
                normalized[cleaned_name] = entry
            continue
        text_val = _stringify_outfit_field(raw_state)
        if text_val is None:
            return None
        if folded_key in ("outfit", "hair"):
            stray_fields[folded_key] = text_val
        elif text_val:
            normalized[cleaned_name] = {"outfit": text_val}
            coerced_names.append(cleaned_name)
    if stray_fields and len(coerced_names) == 1:
        target = normalized[coerced_names[0]]
        for field, val in stray_fields.items():
            if val and not target.get(field):
                target[field] = val
    elif stray_fields and not normalized:
        return None
    return normalized


def format_simple_cut_call_name(cuts: list[dict]) -> str:
    """Return canonical call/node label like ``SIMPLE-CUT 1`` or ``SIMPLE-CUT 1-3``."""
    indices = sorted({
        int(cut.get("cut_index", cut.get("slot", 0)))
        for cut in (cuts or ())
        if isinstance(cut, dict)
    })
    if not indices:
        return "SIMPLE-CUT"
    if len(indices) == 1:
        return f"SIMPLE-CUT {indices[0] + 1}"
    if indices == list(range(indices[0], indices[-1] + 1)):
        return f"SIMPLE-CUT {indices[0] + 1}-{indices[-1] + 1}"
    return f"SIMPLE-CUT {','.join(str(i + 1) for i in indices)}"


def strip_simple_cut_blocks_preserving_slots(text: str) -> str:
    """Remove stale ``«soya_cut»`` marker blocks without shifting ``[Slot N]`` or ``[DRAW POINT]``."""
    source = str(text or "")
    if SIMPLE_CUT_OPEN.lower() not in source.lower():
        return source
    return _SIMPLE_CUT_BLOCK_RE.sub("", source)


def build_simple_cuts_from_character_resolve(
    *,
    scene_plan: list[dict],
    npc_candidates: list[dict] | None,
    current_segments: dict[str, dict],
    segment_slots: dict[str, int],
) -> list[dict]:
    """Convert CHARACTER-RESOLVE / MANGA-CHARACTER-RESOLVE output into Simple Mode cuts.

    Preserves each selected scene's real ``slot`` from ``segment_slots`` and exact ``Cxxx``
    ``anchor_segment``, while attaching contiguous ``[Cxxx]`` segmented slices so SIMPLE-OUTFIT
    and SIMPLE-CUT see every intervening segment without leaking future segments.
    """
    ordered_seg_ids = [
        str(sid).strip()
        for sid in (current_segments or {}).keys()
        if str(sid or "").strip()
    ]
    seg_rank = {sid: idx for idx, sid in enumerate(ordered_seg_ids)}
    candidate_by_folded = {
        str(entry.get("name") or "").strip().casefold(): entry
        for entry in (npc_candidates or [])
        if isinstance(entry, dict) and str(entry.get("name") or "").strip()
    }
    claimed_npc_folded: set[str] = set()
    cuts: list[dict] = []
    seen_anchors: set[str] = set()
    prev_seg_rank = -1

    def _join_plain(seg_ids: list[str]) -> str:
        return "\n\n".join(
            str((current_segments.get(sid) or {}).get("text") or "").strip()
            for sid in seg_ids
            if str((current_segments.get(sid) or {}).get("text") or "").strip()
        )

    def _join_segmented(seg_ids: list[str]) -> str:
        parts: list[str] = []
        for sid in seg_ids:
            body = str((current_segments.get(sid) or {}).get("text") or "").strip()
            if body:
                parts.append(f"[{sid}]\n{body}")
        return "\n\n".join(parts)

    for scene in scene_plan or ():
        if not isinstance(scene, dict):
            continue
        anchor = str(scene.get("anchor_segment") or "").strip()
        if not anchor or anchor in seen_anchors:
            continue
        if anchor not in segment_slots or anchor not in seg_rank:
            continue
        seen_anchors.add(anchor)
        slot = int(segment_slots[anchor])
        cur_rank = seg_rank[anchor]
        if cur_rank > prev_seg_rank:
            delta_seg_ids = ordered_seg_ids[prev_seg_rank + 1 : cur_rank + 1]
            prev_seg_rank = cur_rank
        else:
            delta_seg_ids = [anchor]
        acc_seg_ids = ordered_seg_ids[: cur_rank + 1]

        delta_text = _join_plain(delta_seg_ids)
        accumulated_text = _join_plain(acc_seg_ids) or delta_text
        delta_segmented = _join_segmented(delta_seg_ids)
        accumulated_segmented = _join_segmented(acc_seg_ids) or delta_segmented

        chars = list(dict.fromkeys(
            str(name).strip()
            for name in (scene.get("characters") or [])
            if str(name or "").strip()
        ))
        new_npcs: list[dict] = []
        for name in chars:
            folded = name.casefold()
            cand = candidate_by_folded.get(folded)
            if cand is None or folded in claimed_npc_folded:
                continue
            claimed_npc_folded.add(folded)
            cand_name = str(cand.get("name") or name).strip()
            aliases = list(dict.fromkeys(
                str(a).strip()
                for a in (*(cand.get("aliases") or ()), cand_name)
                if str(a or "").strip()
            ))
            new_npc_entry = {
                "name": cand_name,
                "raw_name": cand_name,
                "aliases": aliases or [cand_name],
                "description": _collapse_ws(cand.get("description") or "") or f"Story character {cand_name}",
            }
            source_work = _collapse_ws(cand.get("source_work") or "")
            if source_work:
                new_npc_entry["source_work"] = source_work
            new_npcs.append(new_npc_entry)

        moment = _collapse_ws(scene.get("scene_brief") or "")
        cuts.append({
            "cut_index": len(cuts),
            "slot": slot,
            "anchor_segment": anchor,
            "chars": chars,
            "new_npcs": new_npcs,
            "moment": moment,
            "raw": "",
            "delta_text": delta_text,
            "accumulated_text": accumulated_text,
            "delta_segmented": delta_segmented,
            "accumulated_segmented": accumulated_segmented,
        })
    return cuts


def _build_simple_batch_segmented(cuts: list[dict]) -> str:
    """Build one non-duplicated chronological narrative block for 1 or more cuts."""
    ordered = sorted(
        [c for c in (cuts or ()) if isinstance(c, dict)],
        key=lambda c: int(c.get("cut_index", c.get("slot", 0))),
    )
    if not ordered:
        return ""
    last_acc_segmented = str(ordered[-1].get("accumulated_segmented") or "").strip()
    if last_acc_segmented:
        return last_acc_segmented
    if len(ordered) == 1:
        cut = ordered[0]
        anchor = str(cut.get("anchor_segment") or f"C{int(cut.get('slot', cut.get('cut_index', 0))) + 1:03d}")
        accumulated = str(cut.get("accumulated_text") or "").strip()
        delta = str(cut.get("delta_text") or "").strip()
        segmented = f"[{anchor}]\n{delta or accumulated or cut.get('moment') or ''}"
        if accumulated and delta and accumulated != delta:
            earlier_in_turn = accumulated[: max(0, len(accumulated) - len(delta))].strip()
            if earlier_in_turn:
                segmented = f"[EARLIER_IN_CURRENT_REPLY]\n{earlier_in_turn}\n\n[{anchor}]\n{delta}"
        return segmented

    parts: list[str] = []
    first = ordered[0]
    first_acc = str(first.get("accumulated_text") or "").strip()
    first_delta = str(first.get("delta_text") or "").strip()
    if first_acc and first_delta and first_acc != first_delta:
        earlier_in_turn = first_acc[: max(0, len(first_acc) - len(first_delta))].strip()
        if earlier_in_turn:
            parts.append(f"[EARLIER_IN_CURRENT_REPLY]\n{earlier_in_turn}")
    for cut in ordered:
        anchor = str(cut.get("anchor_segment") or f"C{int(cut.get('slot', cut.get('cut_index', 0))) + 1:03d}")
        body = str(cut.get("delta_text") or "").strip() or str(cut.get("moment") or "").strip()
        parts.append(f"[{anchor}]\n{body}")
    return "\n\n".join(parts)


def build_live_accumulated_segmented(
    cut_inputs: dict[int, dict],
    up_to_cut_index: int,
) -> str:
    """Build a strict append-only ``[C001]...`` prefix across live cuts ``0..up_to_cut_index``.

    Returns empty string when earlier live cuts are missing so callers fall back to
    ``_build_simple_batch_segmented``.
    """
    if up_to_cut_index < 0 or not isinstance(cut_inputs, dict):
        return ""
    if not all(idx in cut_inputs for idx in range(up_to_cut_index + 1)):
        return ""
    parts: list[str] = []
    for idx in range(up_to_cut_index + 1):
        cut = cut_inputs.get(idx)
        if not isinstance(cut, dict):
            return ""
        anchor = str(cut.get("anchor_segment") or f"C{int(cut.get('slot', idx)) + 1:03d}")
        body = (
            str(cut.get("delta_text") or "").strip()
            or (str(cut.get("accumulated_text") or "").strip() if idx == 0 else "")
            or str(cut.get("moment") or "").strip()
        )
        if body:
            parts.append(f"[{anchor}]\n{body}")
    return "\n\n".join(parts)


def _build_simple_batch_outfit_segmented(cuts: list[dict]) -> str:
    """Build the chronological narrative slice consumed by SIMPLE-OUTFIT for 1 or more cuts."""
    ordered = sorted(
        [c for c in (cuts or ()) if isinstance(c, dict)],
        key=lambda c: int(c.get("cut_index", c.get("slot", 0))),
    )
    if not ordered:
        return ""
    delta_parts = [
        str(c.get("delta_segmented") or "").strip()
        for c in ordered
        if str(c.get("delta_segmented") or "").strip()
    ]
    if delta_parts:
        return "\n\n".join(delta_parts)
    return _build_simple_batch_segmented(ordered)


def _cut_anchor_lookup(cuts: list[dict]) -> dict[str, int]:
    """Map anchor labels (``C001``, ``SLOT0``, ``0``) to ``cut_index``.

    Explicit ``anchor_segment`` keys always take priority over synthesized fallback keys so
    non-contiguous resolved slots (e.g. ``C003`` at slot 3 and ``C004`` at slot 4) never collide.
    """
    lookup: dict[str, int] = {}
    normalized_entries: list[tuple[int, int, str]] = []
    for cut in cuts or ():
        if not isinstance(cut, dict):
            continue
        cidx = int(cut.get("cut_index", cut.get("slot", 0)))
        slot = int(cut.get("slot", cidx))
        anchor = str(cut.get("anchor_segment") or "").strip()
        normalized_entries.append((cidx, slot, anchor))
        if anchor:
            lookup[anchor.casefold()] = cidx
    for cidx, slot, _anchor in normalized_entries:
        for key in (f"C{slot + 1:03d}", f"SLOT{slot}", str(slot), f"CUT{cidx + 1}"):
            if key:
                lookup.setdefault(key.casefold(), cidx)
    return lookup


def normalize_batch_outfit_patches(
    raw_outfit: object,
    cuts: list[dict],
) -> dict[int, dict[str, dict[str, str]]] | None:
    """Normalize a single- or multi-cut Zone 1 outfit object into ``{cut_index: {char: {outfit/hair}}}``.

    Accepts both per-anchor objects (``{"C001": {"Alice": {"outfit": ...}}, "C002": {...}}``)
    and flat single-object patches (``{"Alice": {"outfit": ...}}``, applied to the first cut).
    """
    if not isinstance(raw_outfit, dict):
        return None
    ordered = sorted(
        [c for c in (cuts or ()) if isinstance(c, dict)],
        key=lambda c: int(c.get("cut_index", c.get("slot", 0))),
    )
    if not ordered:
        return {}
    if not raw_outfit:
        return {}
    anchor_lookup = _cut_anchor_lookup(ordered)
    has_anchor_keys = any(str(k or "").strip().casefold() in anchor_lookup for k in raw_outfit.keys())
    if has_anchor_keys:
        patches_by_cut: dict[int, dict[str, dict[str, str]]] = {}
        for raw_key, raw_val in raw_outfit.items():
            cidx = anchor_lookup.get(str(raw_key or "").strip().casefold())
            if cidx is None:
                if not isinstance(raw_val, dict):
                    return None
                continue
            if not isinstance(raw_val, dict):
                return None
            if not raw_val:
                patches_by_cut.setdefault(cidx, {})
                continue
            normalized = normalize_outfit_patch(raw_val)
            if normalized is None:
                return None
            if normalized:
                existing = patches_by_cut.setdefault(cidx, {})
                for char_name, fields in normalized.items():
                    existing.setdefault(char_name, {}).update(fields)
        return patches_by_cut

    flat = normalize_outfit_patch(raw_outfit)
    if flat is None:
        return None
    first_idx = int(ordered[0].get("cut_index", ordered[0].get("slot", 0)))
    return {first_idx: flat} if flat else {}


def fold_batch_outfit_patches(
    previous_state: dict[str, dict[str, str]] | None,
    patches_by_cut: dict[int, dict[str, dict[str, str]]] | None,
    cuts: list[dict],
    *,
    valid_names: list[str] | set[str],
    visual_profiles: dict | None = None,
    profile_ids_by_cut: dict[int, dict[str, str]] | None = None,
    initial_profile_ids: dict[str, str] | None = None,
) -> tuple[dict[int, dict[str, dict[str, str]]], dict[int, dict[str, dict[str, str]]], dict[str, dict[str, str]]]:
    """Fold per-cut outfit patches chronologically across ``cuts``."""
    ordered = sorted(
        [c for c in (cuts or ()) if isinstance(c, dict)],
        key=lambda c: int(c.get("cut_index", c.get("slot", 0))),
    )
    running = deepcopy(previous_state) if isinstance(previous_state, dict) else {}
    running_pids = {
        str(k).strip(): str(v).strip()
        for k, v in (initial_profile_ids or {}).items()
        if str(k or "").strip() and str(v or "").strip()
    }
    clean_patches: dict[int, dict[str, dict[str, str]]] = {}
    merged_by_cut: dict[int, dict[str, dict[str, str]]] = {}
    src = patches_by_cut if isinstance(patches_by_cut, dict) else {}
    for cut in ordered:
        cidx = int(cut.get("cut_index", cut.get("slot", 0)))
        slot = int(cut.get("slot", cidx))
        raw_patch = src.get(cidx)
        norm_patch = normalize_outfit_patch(raw_patch) if isinstance(raw_patch, dict) and raw_patch else {}
        filtered_patch: dict[str, dict[str, str]] = {}
        for raw_name, fields in (norm_patch or {}).items():
            canonical = scene_pipeline.resolve_canonical_tracked_name(
                raw_name,
                valid_names=valid_names,
                visual_profiles=visual_profiles,
                existing_names=running.keys(),
            )
            if canonical is not None:
                filtered_patch[canonical] = dict(fields)
        if filtered_patch:
            clean_patches[cidx] = filtered_patch
        cut_pids = (profile_ids_by_cut or {}).get(cidx) or {}
        running = merge_outfit_state(
            running,
            filtered_patch,
            valid_names=valid_names,
            visual_profiles=visual_profiles,
            slot=slot,
            profile_ids_by_name=cut_pids,
            prev_profile_ids=running_pids,
        )
        for char_name, pid in cut_pids.items():
            cleaned_char = str(char_name or "").strip()
            cleaned_pid = str(pid or "").strip()
            if cleaned_char and cleaned_pid:
                running_pids[cleaned_char] = cleaned_pid
        merged_by_cut[cidx] = deepcopy(running)
    return clean_patches, merged_by_cut, running


def _find_json_value_start(text: str, object_start: int, target_key: str) -> int | None:
    """Return where ``target_key``'s value starts among the direct keys of a possibly unclosed object."""
    decoder = json.JSONDecoder()
    pos = pipeline._skip_json_ws(text, object_start + 1)
    length = len(text)
    while pos < length:
        if text[pos] == "}":
            return None
        if text[pos] != '"':
            return None
        try:
            key, next_pos = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            return None
        if not isinstance(key, str):
            return None
        pos = pipeline._skip_json_ws(text, next_pos)
        if pos >= length or text[pos] != ":":
            return None
        pos = pipeline._skip_json_ws(text, pos + 1)
        if pos >= length:
            return None
        if key == target_key:
            return pos
        if text[pos] in "{[":
            val_end = pipeline._scan_balanced_json_container(text, pos)
            if val_end is None:
                return None
            pos = pipeline._skip_json_ws(text, val_end)
        else:
            try:
                _, next_pos = decoder.raw_decode(text, pos)
            except json.JSONDecodeError:
                return None
            pos = pipeline._skip_json_ws(text, next_pos)
        if pos >= length:
            return None
        if text[pos] == ",":
            pos = pipeline._skip_json_ws(text, pos + 1)
            continue
        return None
    return None


def extract_closed_json_zone(
    streamed_text: str,
    target_key: str,
    *,
    allow_array: bool = False,
) -> dict | list | None:
    """Detect when a top-level ``"target_key": {...}`` (or ``[...]``) has closed in streaming JSON."""
    text = str(streamed_text or "")
    if not text or not target_key:
        return None
    root_start = text.find("{")
    if root_start == -1:
        return None
    pos = _find_json_value_start(text, root_start, target_key)
    if pos is None:
        return None
    allowed_openers = ("{", "[") if allow_array else ("{",)
    if text[pos] not in allowed_openers:
        return None
    container_end = pipeline._scan_balanced_json_container(text, pos)
    if container_end is None:
        return None
    fragment = text[pos:container_end]
    try:
        parsed = json.loads(pipeline._strip_json_trailing_commas(fragment))
    except Exception:
        return None
    expected_types = (dict, list) if allow_array else dict
    return parsed if isinstance(parsed, expected_types) else None


def extract_closed_outfit_zone(
    streamed_text: str,
    *,
    cuts: list[dict] | None = None,
) -> dict | None:
    """Detect when Zone 1 (``"outfit": {...}``) has closed in the streaming LLM response.

    For single-cut calls (``cuts`` omitted or length 1), returns ``{char_name: {outfit/hair}}``.
    For multi-cut batches (``len(cuts) > 1``), returns ``{cut_index: {char_name: {outfit/hair}}}``.
    """
    parsed = extract_closed_json_zone(streamed_text, "outfit")
    if parsed is None:
        return None
    if cuts and len(cuts) > 1:
        return normalize_batch_outfit_patches(parsed, cuts)
    if cuts and len(cuts) == 1:
        per_cut = normalize_batch_outfit_patches(parsed, cuts)
        if per_cut is None:
            return None
        cidx = int(cuts[0].get("cut_index", cuts[0].get("slot", 0)))
        return per_cut.get(cidx, {})
    return normalize_outfit_patch(parsed)


def extract_closed_npc_zone(streamed_text: str) -> dict | list | None:
    """Detect when Zone 2 (``"npc": {...}`` or ``[...]``) has closed in the streaming LLM response."""
    return extract_closed_json_zone(streamed_text, "npc", allow_array=True)


def extract_streamed_manga_composition_id(streamed_text: str) -> int | None:
    """Read a single cut's completed integer ``summary`` before its scene object has closed.

    Only a direct key of root ``"scene"`` (or the first ``"scenes"`` item) counts, and the number
    must already be followed by its delimiter so a half-streamed ID is never returned.
    """
    text = str(streamed_text or "")
    root_start = text.find("{")
    if root_start == -1:
        return None
    scene_start = _find_json_value_start(text, root_start, "scene")
    if scene_start is None:
        scene_start = _find_json_value_start(text, root_start, "scenes")
        if scene_start is None or text[scene_start] != "[":
            return None
        scene_start = pipeline._skip_json_ws(text, scene_start + 1)
    if scene_start >= len(text) or text[scene_start] != "{":
        return None
    summary_start = _find_json_value_start(text, scene_start, "summary")
    if summary_start is None:
        return None
    match = _COMPLETED_JSON_INTEGER_RE.match(text, summary_start)
    return int(match.group(1)) if match else None


# Catalog IDs whose page is one full-canvas scene with insets; the other allowed IDs divide the page.
_LAYERED_COMPOSITION_IDS = frozenset((*range(123, 127), *range(135, 138), *range(139, 145), 147, 148, *range(151, 155)))
_DIVIDED_COMPOSITION_IDS = frozenset((*range(1, 29), 145, 146)) - {4, 18}


def _manga_composition_family(composition_id: int | None) -> str:
    """Return the page family a catalog ID stands for, or "" for an unknown ID."""
    if composition_id in _LAYERED_COMPOSITION_IDS:
        return "layered"
    return "divided" if composition_id in _DIVIDED_COMPOSITION_IDS else ""


def extract_initial_outfit_state(
    names: list[str],
    history_plan: dict | None,
    visual_profiles: dict | None,
) -> dict[str, dict[str, str]]:
    """Load each character's active saved outfit/hair overrides from ``illustration_chat_history``."""
    prior = scene_pipeline.previous_statuses(names, history_plan)
    negatives = scene_pipeline.prior_status_negatives(names, history_plan, visual_profiles)
    prior = scene_pipeline.sanitize_prior_statuses(prior, negatives)
    resolved: dict[str, dict[str, str]] = {}
    for name, entries in prior.items():
        if not isinstance(entries, list) or not entries:
            continue
        state: dict[str, str] = {}
        for entry in entries:
            if isinstance(entry, str) and entry.lstrip().startswith("{"):
                try:
                    parsed = json.loads(entry)
                except Exception:
                    continue
                if isinstance(parsed, dict):
                    for field in ("outfit", "hair"):
                        if isinstance(parsed.get(field), str):
                            state[field] = parsed[field].strip()
        cleaned = scene_pipeline.clean_tracked_override_state(state)
        if cleaned:
            resolved[name] = cleaned
    return resolved


def resolve_character_names_for_cut(
    cut: dict,
    *,
    bot: dict | None,
    visual_profiles: dict | None,
    session_npc_names: set[str] | None = None,
    session_npc_aliases: dict[str, list[str]] | None = None,
    promote_unregistered_chars: bool = False,
) -> tuple[list[str], list[dict]]:
    """Resolve cut ``chars`` to canonical registered names and separate truly new NPCs."""
    registered_names = list(dict.fromkeys([
        *(
            str(name).strip()
            for name in (visual_profiles or {}).keys()
            if str(name or "").strip()
        ),
        *(
            str(npc_name).strip()
            for npc_name in (session_npc_names or ())
            if str(npc_name or "").strip()
        ),
    ]))
    aliases_map: dict[str, list[str]] = {}
    for source_map in (
        illustration_npc.registered_aliases_from_bot(bot or {}) if isinstance(bot, dict) else {},
        illustration_npc.registered_aliases_from_profiles(visual_profiles or {}),
        session_npc_aliases or {},
    ):
        for canonical, values in (source_map or {}).items():
            cname = str(canonical or "").strip()
            if not cname:
                continue
            bucket = aliases_map.setdefault(cname, [])
            seen_a = {a.casefold() for a in bucket}
            for raw_alias in values or ():
                alias = str(raw_alias or "").strip()
                if alias and alias.casefold() not in seen_a:
                    seen_a.add(alias.casefold())
                    bucket.append(alias)
    alias_index = illustration_npc.build_registered_alias_index(registered_names, aliases_map)
    known_folded = {name.casefold(): name for name in registered_names}

    resolved_chars: list[str] = []
    seen_chars: set[str] = set()

    def _add_char(name: str) -> None:
        key = name.casefold()
        if name and key not in seen_chars:
            seen_chars.add(key)
            resolved_chars.append(name)

    def _match_known(raw_name: str, extra_aliases: list[str] | None = None) -> str | None:
        cleaned = str(raw_name or "").strip()
        if not cleaned:
            return None
        direct = known_folded.get(cleaned.casefold())
        if direct:
            return direct
        extra = [str(a).strip() for a in (extra_aliases or []) if str(a or "").strip()]
        matched = illustration_npc.match_registered_character(cleaned, extra, alias_index)
        if matched:
            return matched
        # Handle roster labels accidentally copied verbatim like "Jinryun(진륜)".
        spec = _NPC_SPEC_RE.match(cleaned)
        if spec:
            base_label = _collapse_ws(spec.group(1))
            paren_note = _collapse_ws(spec.group(2) or "")
            if base_label and base_label != cleaned:
                direct_base = known_folded.get(base_label.casefold())
                if direct_base:
                    return direct_base
                probe_aliases = list(dict.fromkeys([*extra, *(x for x in (paren_note,) if x)]))
                matched_base = illustration_npc.match_registered_character(base_label, probe_aliases, alias_index)
                if matched_base:
                    return matched_base
        return None

    # Process explicit new_npcs first so their richer descriptions and aliases win over bare chars entries.
    new_npc_candidates: list[dict] = []
    seen_new: set[str] = set()
    explicit_new_by_key: dict[str, str] = {}
    anchor = str(cut.get("anchor_segment") or "C001")
    moment = _collapse_ws(cut.get("moment") or "")

    for entry in cut.get("new_npcs") or []:
        if not isinstance(entry, dict):
            continue
        raw_label = _collapse_ws(entry.get("raw_name") or entry.get("name") or "")
        cand_name = _sanitize_npc_storage_name(str(entry.get("name") or raw_label))
        aliases = [str(a).strip() for a in (entry.get("aliases") or []) if str(a or "").strip()]
        if raw_label and all(a.casefold() != raw_label.casefold() for a in aliases):
            aliases.insert(0, raw_label)
        if not cand_name:
            continue
        matched = _match_known(cand_name, aliases)
        if matched:
            _add_char(matched)
            continue
        folded = cand_name.casefold()
        if folded in seen_new:
            continue
        seen_new.add(folded)
        all_aliases = list(dict.fromkeys([*aliases, cand_name]))
        candidate = {
            "name": cand_name,
            "aliases": all_aliases,
            "description": str(entry.get("description") or f"Story character {raw_label or cand_name}").strip(),
            "anchors": [anchor],
        }
        source_work = str(entry.get("source_work") or "").strip()
        if source_work:
            candidate["source_work"] = source_work
        new_npc_candidates.append(candidate)
        explicit_new_by_key[folded] = cand_name
        for alias in all_aliases:
            explicit_new_by_key.setdefault(alias.casefold(), cand_name)

    for raw_name in cut.get("chars") or []:
        cleaned = str(raw_name or "").strip()
        if not cleaned:
            continue
        matched = _match_known(cleaned)
        if matched:
            _add_char(matched)
            continue
        spec = _NPC_SPEC_RE.match(cleaned)
        raw_label = _collapse_ws(spec.group(1)) if spec else cleaned
        desc = _collapse_ws(spec.group(2) or "") if spec else ""
        explicit_match = (
            explicit_new_by_key.get(cleaned.casefold())
            or explicit_new_by_key.get(raw_label.casefold())
            or explicit_new_by_key.get(_sanitize_npc_storage_name(raw_label).casefold())
        )
        if explicit_match:
            _add_char(explicit_match)
            continue
        if promote_unregistered_chars and not _is_generic_group_or_anonymous_label(raw_label):
            safe_name = _sanitize_npc_storage_name(raw_label)
            if safe_name:
                matched_safe = _match_known(safe_name, [raw_label])
                if matched_safe:
                    _add_char(matched_safe)
                    continue
                folded = safe_name.casefold()
                if folded not in seen_new:
                    seen_new.add(folded)
                    aliases = list(dict.fromkeys(x for x in (raw_label, safe_name) if x))
                    if desc:
                        description = desc
                    elif moment:
                        description = f"Story character {raw_label} ({moment})"
                    else:
                        description = f"Story character {raw_label}"
                    new_npc_candidates.append({
                        "name": safe_name,
                        "aliases": aliases or [safe_name],
                        "description": description,
                        "anchors": [anchor],
                    })
                    explicit_new_by_key[folded] = safe_name
                    for alias in aliases:
                        explicit_new_by_key.setdefault(alias.casefold(), safe_name)
                _add_char(safe_name)
                continue
        # Keep unknown or generic crowd/role label as-is without creating an NPC card.
        _add_char(cleaned)

    for candidate in new_npc_candidates:
        _add_char(candidate["name"])

    return resolved_chars, new_npc_candidates


def _lookup_profile_id(profile_ids_by_name: dict[str, str] | None, name: str) -> str:
    if not isinstance(profile_ids_by_name, dict) or not name:
        return ""
    direct = profile_ids_by_name.get(name)
    if str(direct or "").strip():
        return str(direct).strip()
    folded = str(name).strip().casefold()
    for key, value in profile_ids_by_name.items():
        if str(key or "").strip().casefold() == folded and str(value or "").strip():
            return str(value).strip()
    return ""


def merge_outfit_state(
    previous_state: dict[str, dict[str, str]] | None,
    outfit_patch: dict | None,
    *,
    valid_names: list[str] | set[str],
    visual_profiles: dict | None = None,
    slot: int = 0,
    profile_ids_by_name: dict[str, str] | None = None,
    prev_profile_ids: dict[str, str] | None = None,
) -> dict[str, dict[str, str]]:
    """Merge override-only Zone 1 outfit/hair updates, handling resets, defaults, and typo rejection."""
    from modes.tag_classifier import resolve_outfit_coverage_conflicts

    merged = deepcopy(previous_state) if isinstance(previous_state, dict) else {}
    if prev_profile_ids and profile_ids_by_name:
        merged = scene_pipeline.apply_profile_switch_reset(
            merged, prev_profile_ids, profile_ids_by_name,
        )
    normalized_patch = normalize_outfit_patch(outfit_patch)
    if not normalized_patch:
        return merged

    for cleaned_name, raw_state in normalized_patch.items():
        canonical = scene_pipeline.resolve_canonical_tracked_name(
            cleaned_name,
            valid_names=valid_names,
            visual_profiles=visual_profiles,
            existing_names=merged.keys(),
        )
        if canonical is None:
            print(
                f"[ILLUST_SIMPLE:OUTFIT] 미등록/오타 캐릭터 복장 키 무시: "
                f"raw={cleaned_name!r}, slot={slot}"
            )
            continue
        current = dict(merged.get(canonical) or {})
        for field in ("outfit", "hair"):
            if field not in raw_state:
                continue
            text_val = raw_state[field].strip()
            if not text_val:
                current.pop(field, None)
                continue
            if field == "outfit":
                text_val = resolve_outfit_coverage_conflicts(text_val)
            current[field] = text_val

        # Collapse exact default-outfit echoes and apply character_negative exclusions.
        char_profiles = pipeline._authority_values_for_name(visual_profiles or {}, canonical)
        if isinstance(char_profiles, dict):
            base = resolve_visual_base(
                char_profiles,
                _lookup_profile_id(profile_ids_by_name, canonical),
            )
            if current.get("outfit") and scene_pipeline.outfit_matches_default_profile(current["outfit"], base):
                current.pop("outfit", None)
            char_neg = str(((base or {}).get("render_overrides") or {}).get("character_negative") or "").strip()
            if char_neg:
                current = scene_pipeline._strip_character_negative_from_state(
                    current, char_neg, character=canonical, slot=slot,
                )
        current = scene_pipeline.clean_tracked_override_state(current)
        if current:
            merged[canonical] = current
        else:
            merged.pop(canonical, None)
    return merged


def _adapt_scene_system_for_simple_cut(
    prompt_text: str,
    *,
    moss_manga: bool = False,
    moss: bool = False,
    multi_cut: bool = False,
    dialogue_enabled: bool = False,
) -> str:
    """Adapt reused DETAIL system prompt for simple-mode raw JSON without losing field schemas.

    ``detail_moss*.txt`` and ``detail.txt`` place their field specs in ``OUTPUT FIELDS`` and
    only wrap the ``<lb-xnai>`` example inside ``OUTPUT FORMAT``. In contrast,
    ``detail_manga*.txt`` places the entire scene/panel/bbox/actors/dialogue schema inside
    ``OUTPUT FORMAT``, so deleting that whole section strips required fields like
    ``panels[].bbox`` and ``image_size: {width, height}``.
    """
    text = prompt_text if isinstance(prompt_text, PromptText) else PromptText(str(prompt_text or ""))
    if moss_manga:
        def _rewrite_manga_output_format(match: re.Match) -> str:
            block = match.group(0)
            block = re.sub(
                r"(?ms)^(?:#{1,6}[ \t]*)?OUTPUT(?: SCHEMA| FORMAT)[ \t]*\r?\n+",
                "SCENE OBJECT FIELDS\n\n",
                block,
                count=1,
            )
            block = re.sub(
                r"(?ms)^Return one JSON object inside <lb-xnai>[^\n]*(?:\r?\n){1,2}",
                "",
                block,
            )
            block = block.replace("; use integer -1 for KEYVIS", "")
            if multi_cut:
                block = block.replace(
                    "(unique across all scenes and KEYVIS)",
                    "(distinct in this batch and not in ALREADY USED MANGA COMPOSITION IDS, unless the catalog exception applies)",
                )
                block = block.replace(
                    "Return every requested page in the scenes array with no extra analysis fields and no prose outside the JSON.",
                    'Populate every requested page inside the root "scenes" array following the output contract below, with no extra analysis fields and no prose outside the JSON.',
                )
            else:
                block = block.replace(
                    "(unique across all scenes and KEYVIS)",
                    "(not in ALREADY USED MANGA COMPOSITION IDS, unless the catalog exception applies)",
                )
                block = block.replace(
                    "Return every requested page in the scenes array with no extra analysis fields and no prose outside the JSON.",
                    'Populate this single requested page inside the root "scene" object following the output contract below, with no extra analysis fields and no prose outside the JSON.',
                )
            return block.strip() + "\n\n"

        text = prompt_sub(_OUTPUT_FORMAT_SECTION_RE, _rewrite_manga_output_format, text)
        text = prompt_sub(_KEY_VISUAL_SECTION_RE, "", text)
        text = text.replace(
            "Additionally output one page summarizing the entire CURRENT section at slot -1.",
            "",
        )
        if not multi_cut:
            text = text.replace(
                "Return all pages in the same scenes array as layered page plans for MOSS.",
                'Place this single cut\'s layered page plan for MOSS inside the root "scene" object.',
            )
    else:
        text = prompt_sub(_OUTPUT_FORMAT_SECTION_RE, "", text)
        if not multi_cut:
            text = text.replace(
                "The `scenes` array contains exactly one scene for EACH assigned slot. Each scene has:",
                "The `scene` object has:",
            )
            text = text.replace(
                "The `scenes` array contains exactly one scene for EACH assigned slot, with these fields:",
                "The `scene` object has these fields:",
            )
        if dialogue_enabled:
            text = text.replace(
                "Use English image-prompt content with no extra fields or prose.",
                'Use English for all visual image-prompt fields; include only the "dialogue" array specified in INLINE DIALOGUE RULES (no other extra fields or prose).',
            )
        text = prompt_sub(
            r" ?When a KEY VISUAL section is supplied, exactly one `?keyvis`? object is present in the same root object and (?:uses the keyvis image_size it was given|chooses its image_size from image_size_options)\.",
            "",
            text,
        )
        if moss and not multi_cut:
            text = text.replace(
                "Expand ONLY the assigned scenes into one single-image MOSS layout each,",
                'Expand THIS single cut into one single-image MOSS layout inside the root "scene" object,',
            )
    text = prompt_sub(r"(?is)<lb[-_]xnai[^>]*>[\s\S]*?</lb[-_]xnai>", "", text)
    text = prompt_sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _adapt_dialogue_system_for_simple(
    prompt_text: str,
    *,
    multi_cut: bool = False,
    speak_emotion_tag: bool = False,
) -> str:
    """Adapt reused CALL3 dialogue system prompt (subtitle/speak) for inline SimpleCut ``dialogue``."""
    text = prompt_text if isinstance(prompt_text, PromptText) else PromptText(str(prompt_text or ""))
    scene_scope = 'each cut object in "scenes"' if multi_cut else 'the "scene" object'
    text = text.replace(
        "The selected-scenes list is authoritative. For every supplied selected scene, emit a scene object with its exact slot value; subtitle text is optional.",
        f'For {scene_scope}, emit a "dialogue" array (empty [] when intentionally silent); subtitle text is optional.',
    )
    text = text.replace(
        "The selected-scenes list is authoritative. For every supplied selected scene, emit a scene object with its exact slot value.",
        f'For {scene_scope}, emit a "dialogue" array (empty [] when intentionally silent).',
    )
    tag_note = (
        ' The optional "tag" field holds one emotion label without # when requested.'
        if speak_emotion_tag else ""
    )
    inline_format_block = (
        'Inline dialogue field format (placed as "dialogue" inside each ordinary cut scene object, '
        'NOT a separate root "scenes" wrapper):\n'
        '"dialogue": [{"speaker": "NAME", "type": "speech", "text": "spoken line"}]\n'
        'or "dialogue": [{"speaker": "NAME", "type": "thought", "text": "thought or inner monologue"}]\n'
        'or "dialogue": []\n\n'
        'Write only the dialogue body in "text" as plain text, without surrounding speech quotes or thought parentheses.'
        + tag_note
        + " Do not Base64-encode.\n\n"
    )
    text = prompt_sub(_DIALOGUE_OUTPUT_FORMAT_SECTION_RE, inline_format_block, text)
    text = prompt_sub(_DIALOGUE_SCENE_CONTRACT_SECTION_RE, "", text)
    text = prompt_sub(_DIALOGUE_WINDOW_BULLETS_RE, "", text)
    text = prompt_sub(_DIALOGUE_STANDALONE_BULLETS_RE, "", text)
    text = text.replace("entries: []", '"dialogue": []')
    text = text.replace("an empty entries array", 'an empty "dialogue": [] array')
    text = text.replace("its entries array", 'its "dialogue" array')
    text = text.replace("Read the original narrative and bounded windows for meaning.", "Read the supplied narrative up through this cut's [Cxxx] passage for meaning.")
    text = text.replace("When the bounded source supplies only description, keep the scene object with \"dialogue\": [].", 'When the cut\'s [Cxxx] passage supplies only description, emit "dialogue": [].')
    boundary_note = (
        "- For each assigned cut anchor Cxxx, select speech or an inner thought strictly from that cut's own [Cxxx] passage "
        "(the story beat immediately preceding this cut). Never borrow dialogue belonging to another cut's anchor.\n"
        '- If the cut\'s [Cxxx] passage supplies only narration/description with no suitable speech or inner thought for the illustrated moment, emit "dialogue": [].\n'
        '- Key Visuals (slot -1) are excluded: never emit "dialogue" on a Key Visual.'
    )
    text = prompt_sub(r"\n{3,}", "\n\n", text).strip()
    if text:
        text = text + "\n" + boundary_note
    return text.strip()


def _adapt_outfit_system_for_simple(prompt_text: str, *, multi_cut: bool = False) -> str:
    """Strip CALL1's table/OUTPUT sections and adapt override-only wording for Simple Mode."""
    text = prompt_sub(_OUTFIT_OUTPUT_SECTION_RE, "", str(prompt_text or "")).strip()
    if multi_cut:
        text = text.replace(
            "Track ONLY active deviations (overrides) from each character's selected Profile baseline in `outfit` and `hair` English image tags. "
            "The server expands checkpoints rightward; never output the table, never restate unchanged fields, and never copy or paraphrase a character's `default_outfit` or baseline Profile hair into tracked state.",
            "Track ONLY active deviations (overrides) from each character's selected Profile baseline chronologically across the assigned cuts, "
            "starting from PRIOR_OUTFIT_STATE and emitting overrides or explicit `\"\"` clears at their assigned Cxxx anchors. "
            "Never copy or paraphrase a character's `default_outfit` or baseline Profile hair into tracked state.",
        )
        text = text.replace(
            "Record active overrides or clears at each C anchor boundary. Include delayed descriptions of already-worn deviating attire at the anchor where that continuous outfit began (not split mid-scene).",
            "Record active overrides or explicit `\"\"` clears at each assigned Cxxx anchor boundary. Never move an actual later change into an earlier anchor.",
        )
    else:
        text = text.replace(
            "Track ONLY active deviations (overrides) from each character's selected Profile baseline in `outfit` and `hair` English image tags. "
            "The server expands checkpoints rightward; never output the table, never restate unchanged fields, and never copy or paraphrase a character's `default_outfit` or baseline Profile hair into tracked state.",
            "Track ONLY active deviations (overrides) from each character's selected Profile baseline strictly for the assigned cut, "
            "starting from PRIOR_OUTFIT_STATE and updating for overrides or explicit `\"\"` clears established up through this cut's narrative. "
            "Never copy or paraphrase a character's `default_outfit` or baseline Profile hair into tracked state.",
        )
        text = text.replace(
            "Record active overrides or clears at each C anchor boundary. Include delayed descriptions of already-worn deviating attire at the anchor where that continuous outfit began (not split mid-scene).",
            "Record the resulting active overrides or explicit `\"\"` clears strictly for this cut's anchor after changes established up through this cut. Never apply a later change backward.",
        )
    return text.strip()


def _character_baselines_for_simple(
    names: list[str],
    visual_profiles: dict | None,
    extra_reference: str,
    *,
    profile_ids_by_name: dict[str, str] | None = None,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Return ``(profile_for_detail_by_name, visual_base_by_name)`` reusing existing helpers."""
    profiles_by_name: dict[str, dict] = {}
    bases_by_name: dict[str, dict] = {}
    for name in names:
        char_profiles = pipeline._authority_values_for_name(visual_profiles or {}, name)
        pid = _lookup_profile_id(profile_ids_by_name, name)
        base = resolve_visual_base(char_profiles, pid) if isinstance(char_profiles, dict) else {}
        if base:
            bases_by_name[name] = base
        profiles_by_name[name] = scene_pipeline.profile_for_detail(
            name, base, extra_reference, visual_profiles,
        )
    return profiles_by_name, bases_by_name


def _collect_mentioned_registered_names(
    texts: list[str],
    registered_names: list[str],
    visual_profiles: dict | None,
) -> list[str]:
    """Match registered characters explicitly named in cut moment/brief strings."""
    combined = "\n".join(str(t or "") for t in (texts or []) if str(t or "").strip())
    if not combined or not registered_names:
        return []
    combined_lower = combined.casefold()
    aliases_map = illustration_npc.registered_aliases_from_profiles(visual_profiles or {})
    matched: list[str] = []
    seen: set[str] = set()
    for canonical in registered_names:
        key = str(canonical or "").strip()
        if not key or key.casefold() in seen:
            continue
        candidates = [key, *(aliases_map.get(key) or ())]
        hit = False
        for alias in candidates:
            token = str(alias or "").strip()
            if not token:
                continue
            if token.isascii():
                # Allow optional whitespace at camelCase boundaries (e.g. "Jo Un" for "JoUn")
                # and collapse multi-space aliases to flexible whitespace.
                parts = re.split(r"\s+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", token))
                pattern = r"\s*".join(re.escape(p) for p in parts if p)
                if pattern and re.search(
                    rf"(?<![A-Za-z0-9_]){pattern}(?![A-Za-z0-9_])",
                    combined,
                    re.IGNORECASE,
                ):
                    hit = True
                    break
            elif token.casefold() in combined_lower:
                hit = True
                break
        if hit:
            seen.add(key.casefold())
            matched.append(key)
    return matched


def _build_additional_active_profiles_block(
    *,
    primary_names: list[str],
    prior_outfit_state: dict[str, dict[str, str]] | None,
    moment_texts: list[str],
    registered_names: list[str],
    visual_profiles: dict | None,
    extra_reference: str,
    profile_ids_by_name: dict[str, str] | None = None,
    context_texts: list[str] | None = None,
) -> tuple[str | PromptText | None, dict[str, dict]]:
    """Build a reference-only profile block for active/mentioned registered characters omitted from primary_names.

    When ``context_texts`` (the cut's own narrative delta) is supplied and non-empty,
    stale characters from ``prior_outfit_state`` who are not mentioned in either
    ``moment_texts`` or ``context_texts`` are omitted from the prompt block so
    unrelated previous-turn characters do not bleed into the current cut's panels.
    """
    primary_folded = {str(n or "").strip().casefold() for n in (primary_names or []) if str(n or "").strip()}
    known_by_folded = {
        str(n or "").strip().casefold(): str(n).strip()
        for n in (registered_names or [])
        if str(n or "").strip()
    }
    extra_names: list[str] = []
    seen_extra: set[str] = set()

    def _add(raw_name: str) -> None:
        cleaned = str(raw_name or "").strip()
        if not cleaned:
            return
        canonical = known_by_folded.get(cleaned.casefold(), cleaned)
        cf = canonical.casefold()
        if cf in primary_folded or cf in seen_extra:
            return
        seen_extra.add(cf)
        extra_names.append(canonical)

    non_empty_context = [str(t or "").strip() for t in (context_texts or []) if str(t or "").strip()]
    probe_texts = [*moment_texts, *non_empty_context]
    mentioned_in_cut = _collect_mentioned_registered_names(probe_texts, registered_names, visual_profiles)
    mentioned_folded = {str(n or "").strip().casefold() for n in mentioned_in_cut if str(n or "").strip()}
    for mentioned in mentioned_in_cut:
        _add(mentioned)
    for tracked_name in (prior_outfit_state or {}).keys():
        if non_empty_context:
            canonical_tracked = known_by_folded.get(str(tracked_name or "").strip().casefold(), str(tracked_name or "").strip())
            if canonical_tracked.casefold() not in mentioned_folded:
                continue
        _add(tracked_name)

    if not extra_names:
        return None, {}
    extra_profiles_raw, extra_bases = _character_baselines_for_simple(
        extra_names, visual_profiles, extra_reference,
        profile_ids_by_name=profile_ids_by_name,
    )
    extra_profiles = {
        name: prof
        for name, prof in extra_profiles_raw.items()
        if isinstance(prof, dict) and prof
    }
    if not extra_profiles:
        return None, extra_bases
    block = (
        "# ACTIVE CONTEXT CHARACTER PROFILES (IDENTITY & EXCLUSION REFERENCE ONLY; DO NOT ADD TO PANELS UNLESS PART OF THIS CUT)\n"
        + variable(
            json.dumps(extra_profiles, ensure_ascii=False),
            "동반·활성 등장인물 참조 프로필",
        )
    )
    return block, extra_bases


_SIMPLE_OUTFIT_BASELINE_KEYS = (
    "appearance",
    "default_outfit",
    "face_tags",
    "absolute_tags",
    "character_negative",
    "lb_extra",
    "outfit",
    "hair",
    "costume",
    "description",
)


def _extract_simple_outfit_baselines(
    profiles_by_name: dict[str, dict],
    relevant_names: list[str],
) -> dict[str, dict]:
    """Extract Profile baseline fields needed by SIMPLE-OUTFIT without dropping default_outfit/face_tags."""
    return {
        name: {
            k: v
            for k, v in (profiles_by_name.get(name) or {}).items()
            if k in _SIMPLE_OUTFIT_BASELINE_KEYS and v
        }
        for name in relevant_names
        if profiles_by_name.get(name)
    }


def build_simple_outfit_messages(
    *,
    prompts: dict,
    cut: dict,
    resolved_chars: list[str],
    prior_outfit_state: dict[str, dict[str, str]],
    visual_profiles: dict | None,
    lb_extra_system_prompt: str = "",
    extra_reference: str = "",
    segmented_override: str = "",
    profile_ids_by_name: dict[str, str] | None = None,
) -> list[dict]:
    """Build lightweight single-cut OUTFIT messages reusing the existing OUTFIT prompt."""
    anchor = str(cut.get("anchor_segment") or f"C{int(cut.get('slot', 0)) + 1:03d}")
    slot = int(cut.get("slot", cut.get("cut_index", 0)))
    relevant_names = list(dict.fromkeys([
        *resolved_chars,
        *(str(k).strip() for k in (prior_outfit_state or {}).keys() if str(k or "").strip()),
    ]))
    profiles_by_name, _ = _character_baselines_for_simple(
        relevant_names, visual_profiles, extra_reference,
        profile_ids_by_name=profile_ids_by_name,
    )
    outfit_system_clean = prompt_builders.outfit_system_prompt(
        _adapt_outfit_system_for_simple(prompts.get("call1_enhance", ""), multi_cut=False))
    outfit_contract = (
        "SINGLE-CUT OUTFIT LOOP OUTPUT CONTRACT\n"
        "Apply the override-only outfit/hair rules above strictly for the target anchor listed in CUT METADATA, "
        "starting from PRIOR_OUTFIT_STATE (active overrides only; omitted = selected Profile default). "
        "Emit ONLY active deviations that differ from the selected Profile baseline, or explicit `\"\"` to clear a prior "
        "override back to the Profile default (never use `\"\"` for nudity; never copy `default_outfit` or literary prose "
        "embellishments into tracked state). Omit unchanged characters/fields. Do NOT wrap in a `Cxxx` key.\n"
        'Return ONLY ONE raw JSON object: {"CharacterName": {"outfit": "..."}} (or {} when all characters match their Profile defaults or are unchanged). No prose or fences.'
    )
    system_text = prompt_join(
        "\n\n",
        (part for part in (outfit_system_clean, lb_extra_system_prompt, outfit_contract) if part),
    )

    baselines = _extract_simple_outfit_baselines(profiles_by_name, relevant_names)
    context_text = (
        str(segmented_override or "").strip()
        or str(cut.get("accumulated_segmented") or "").strip()
        or str(cut.get("delta_segmented") or "").strip()
        or str(cut.get("delta_text") or "").strip()
        or str(cut.get("accumulated_text") or "").strip()
    )
    moment = str(cut.get("moment") or "").strip()
    # Keep the append-only context segments at the front of the user message and
    # per-cut dynamic blocks (baselines, prior state, metadata) at the tail so
    # KV prefix caches stay warm across sequential SIMPLE-OUTFIT calls.
    user_parts = [
        "# FULL CURRENT CONTEXT SEGMENTS (REFERENCE CONTEXT UP TO THIS CUT; TRACK CHANGES AT TARGET ANCHOR)\n"
        + variable(context_text or moment, "현재까지 원문 구간"),
        "# CHARACTER VISUAL BASELINES\n"
        + variable(json.dumps(baselines, ensure_ascii=False), "캐릭터 기본 외형·복장 프로필"),
        "# PRIOR_OUTFIT_STATE (ACTIVE OVERRIDES ONLY; OMITTED = SELECTED PROFILE DEFAULT)\n"
        + variable(json.dumps(prior_outfit_state or {}, ensure_ascii=False), "이전 컷 복장·헤어 오버라이드"),
        "# CUT METADATA\n"
        + variable(json.dumps({
            "cut_index": slot,
            "anchor_segment": anchor,
            "chars": resolved_chars,
            "moment": moment,
        }, ensure_ascii=False), "현재 컷 메타데이터"),
        f'Return ONLY ONE valid JSON object for target anchor "{anchor}": '
        '{"CharacterName": {"outfit": "..."}} (only active overrides or "" clears; {} when unchanged / at Profile defaults).',
    ]
    return pipeline._normalize_messages([
        {"role": "system", "content": system_text},
        {"role": "user", "content": prompt_join("\n\n", user_parts)},
    ])


def parse_simple_outfit_response(
    response_text: str,
    *,
    previous_outfit_state: dict[str, dict[str, str]],
    valid_names: list[str],
    visual_profiles: dict | None,
    slot: int = 0,
    profile_ids_by_name: dict[str, str] | None = None,
    prev_profile_ids: dict[str, str] | None = None,
) -> tuple[dict, dict[str, dict[str, str]]]:
    """Parse lightweight SIMPLE-OUTFIT response and merge onto previous state."""
    raw = pipeline._json_object_from_text(response_text)
    if not isinstance(raw, dict):
        raise ValueError("SIMPLE-OUTFIT 응답에서 JSON object를 읽을 수 없습니다")
    if (
        len(raw) == 1
        and isinstance(raw.get("outfit"), dict)
        and all(isinstance(v, dict) for v in raw["outfit"].values())
    ):
        outfit_patch = raw["outfit"]
    else:
        outfit_patch = raw
    merged = merge_outfit_state(
        previous_outfit_state,
        outfit_patch,
        valid_names=valid_names,
        visual_profiles=visual_profiles,
        slot=slot,
        profile_ids_by_name=profile_ids_by_name,
        prev_profile_ids=prev_profile_ids,
    )
    return outfit_patch, merged


def build_simple_outfit_batch_messages(
    *,
    prompts: dict,
    cuts: list[dict],
    resolved_chars_by_cut: dict[int, list[str]],
    prior_outfit_state: dict[str, dict[str, str]],
    visual_profiles: dict | None,
    lb_extra_system_prompt: str = "",
    extra_reference: str = "",
    segmented_override: str = "",
    profile_ids_by_cut: dict[int, dict[str, str]] | None = None,
    profile_ids_by_name: dict[str, str] | None = None,
    force_multi_cut: bool = False,
) -> list[dict]:
    """Build single- or multi-cut SIMPLE-OUTFIT messages reusing the existing OUTFIT prompt."""
    ordered = sorted(
        [c for c in (cuts or ()) if isinstance(c, dict)],
        key=lambda c: int(c.get("cut_index", c.get("slot", 0))),
    )
    if not ordered:
        raise ValueError("SIMPLE-OUTFIT 배치가 비어 있습니다")
    if len(ordered) == 1 and not force_multi_cut:
        only = ordered[0]
        cidx = int(only.get("cut_index", only.get("slot", 0)))
        single_pids = {**(profile_ids_by_name or {}), **((profile_ids_by_cut or {}).get(cidx) or {})}
        return build_simple_outfit_messages(
            prompts=prompts,
            cut=only,
            resolved_chars=list(resolved_chars_by_cut.get(cidx) or []),
            prior_outfit_state=prior_outfit_state,
            visual_profiles=visual_profiles,
            lb_extra_system_prompt=lb_extra_system_prompt,
            extra_reference=extra_reference,
            segmented_override=segmented_override,
            profile_ids_by_name=single_pids or None,
        )

    anchors = [
        str(c.get("anchor_segment") or f"C{int(c.get('slot', c.get('cut_index', 0))) + 1:03d}")
        for c in ordered
    ]
    relevant_names = list(dict.fromkeys([
        *(
            name
            for c in ordered
            for name in (resolved_chars_by_cut.get(int(c.get("cut_index", c.get("slot", 0)))) or [])
            if str(name or "").strip()
        ),
        *(str(k).strip() for k in (prior_outfit_state or {}).keys() if str(k or "").strip()),
    ]))
    merged_pids: dict[str, str] = dict(profile_ids_by_name or {})
    for c in ordered:
        cidx = int(c.get("cut_index", c.get("slot", 0)))
        for char_name, pid in ((profile_ids_by_cut or {}).get(cidx) or {}).items():
            if str(pid or "").strip():
                merged_pids.setdefault(char_name, str(pid).strip())
    profiles_by_name, _ = _character_baselines_for_simple(
        relevant_names, visual_profiles, extra_reference,
        profile_ids_by_name=merged_pids or None,
    )
    outfit_system_clean = prompt_builders.outfit_system_prompt(
        _adapt_outfit_system_for_simple(prompts.get("call1_enhance", ""), multi_cut=True))
    anchors_json = json.dumps(anchors, ensure_ascii=False)
    outfit_contract = (
        "MULTI-CUT OUTFIT LOOP OUTPUT CONTRACT\n"
        "Track ONLY active outfit/hair overrides from each character's selected Profile baseline chronologically across "
        "ONLY the target cuts listed in CUTS METADATA (IN ORDER), using FULL CURRENT CONTEXT SEGMENTS up through those anchors "
        "for narrative reference.\n"
        "Start from PRIOR_OUTFIT_STATE (active overrides only; omitted = selected Profile default). Emit an entry only when "
        "a character wears attire/hairstyle genuinely deviating from their selected Profile baseline, changes an active override, "
        "or clears a prior override back to the Profile default using `\"\"` (never use `\"\"` for nudity; emit positive coverage tags "
        "like `nude`/`topless`/`bottomless`). Never copy or paraphrase `default_outfit` or literary prose embellishments into tracked state. "
        "When a target cut transitions out of a temporary disguise, sleepwear, or bath state to a new day, routine scene, or a different "
        "Profile card, emit a new override if deviating or `\"\"` to clear the stale override back to the Profile baseline. "
        "Drop any drifted hair-color tag without physical cause under HAIR AND EYE COLOR AUTHORITY (emitting the corrected `hair` override "
        "or `\"\"` if no other hair deviation remains). Never emit skin-tone or complexion tags in outfit or hair.\n"
        "Return ONLY ONE raw JSON object keyed by the assigned cut anchors from CUTS METADATA (IN ORDER), mapping each "
        'character with a new override, changed override, or `""` clear at that anchor to {"outfit": "..."} / {"hair": "..."}.\n'
        "Omit unchanged characters, fields, and anchors (do NOT emit every character at the first anchor when they match their Profile default). "
        "Return {} if no character has an active override to establish, change, or clear. No prose, no markdown fences, and no wrapper keys."
    )
    system_text = prompt_join(
        "\n\n",
        (part for part in (outfit_system_clean, lb_extra_system_prompt, outfit_contract) if part),
    )

    baselines = _extract_simple_outfit_baselines(profiles_by_name, relevant_names)
    cuts_meta = [
        {
            "cut_index": int(c.get("slot", c.get("cut_index", 0))),
            "anchor_segment": str(c.get("anchor_segment") or f"C{int(c.get('slot', c.get('cut_index', 0))) + 1:03d}"),
            "chars": list(resolved_chars_by_cut.get(int(c.get("cut_index", c.get("slot", 0)))) or []),
            "moment": str(c.get("moment") or "").strip(),
        }
        for c in ordered
    ]
    segmented = str(segmented_override or "").strip() or _build_simple_batch_segmented(ordered)
    # Keep the append-only context segments at the front of the user message and
    # per-batch dynamic blocks at the tail so KV prefix caches hit across batches.
    user_parts = [
        "# FULL CURRENT CONTEXT SEGMENTS (REFERENCE CONTEXT UP TO THIS BATCH; TRACK CHANGES AT TARGET ANCHORS)\n"
        + variable(segmented, "현재까지 원문 구간"),
        "# CHARACTER VISUAL BASELINES\n"
        + variable(json.dumps(baselines, ensure_ascii=False), "캐릭터 기본 외형·복장 프로필"),
        "# PRIOR_OUTFIT_STATE (ACTIVE OVERRIDES ONLY; OMITTED = SELECTED PROFILE DEFAULT)\n"
        + variable(json.dumps(prior_outfit_state or {}, ensure_ascii=False), "이전 배치 복장·헤어 오버라이드"),
        "# CUTS METADATA (IN ORDER)\n"
        + variable(json.dumps(cuts_meta, ensure_ascii=False), "현재 배치 컷 메타데이터"),
        f'Return ONLY ONE valid JSON object keyed by anchors {anchors_json}: '
        f'{{"{anchors[0]}": {{"CharacterName": {{"outfit": "..."}}}}}} (only active overrides or "" clears; {{}} when unchanged / at Profile defaults).',
    ]
    return pipeline._normalize_messages([
        {"role": "system", "content": system_text},
        {"role": "user", "content": prompt_join("\n\n", user_parts)},
    ])


def parse_simple_outfit_batch_response(
    response_text: str,
    *,
    cuts: list[dict],
    previous_outfit_state: dict[str, dict[str, str]],
    valid_names: list[str],
    visual_profiles: dict | None,
    profile_ids_by_cut: dict[int, dict[str, str]] | None = None,
    initial_profile_ids: dict[str, str] | None = None,
) -> tuple[dict[int, dict[str, dict[str, str]]], dict[int, dict[str, dict[str, str]]], dict[str, dict[str, str]]]:
    """Parse single- or multi-cut SIMPLE-OUTFIT response and fold chronologically."""
    ordered = sorted(
        [c for c in (cuts or ()) if isinstance(c, dict)],
        key=lambda c: int(c.get("cut_index", c.get("slot", 0))),
    )
    if not ordered:
        return {}, {}, deepcopy(previous_outfit_state or {})
    if len(ordered) == 1:
        only = ordered[0]
        cidx = int(only.get("cut_index", only.get("slot", 0)))
        slot = int(only.get("slot", cidx))
        raw = pipeline._json_object_from_text(response_text)
        if not isinstance(raw, dict):
            raise ValueError("SIMPLE-OUTFIT 응답에서 JSON object를 읽을 수 없습니다")
        if (
            len(raw) == 1
            and isinstance(raw.get("outfit"), dict)
            and all(isinstance(v, dict) for v in raw["outfit"].values())
        ):
            raw_payload = raw["outfit"]
        else:
            raw_payload = raw
        patches_by_cut = normalize_batch_outfit_patches(raw_payload, ordered)
        if patches_by_cut is None:
            raise ValueError("SIMPLE-OUTFIT 응답의 복장 데이터 형식이 올바르지 않습니다")
        return fold_batch_outfit_patches(
            previous_outfit_state,
            patches_by_cut,
            ordered,
            valid_names=valid_names,
            visual_profiles=visual_profiles,
            profile_ids_by_cut=profile_ids_by_cut,
            initial_profile_ids=initial_profile_ids,
        )

    raw = pipeline._json_object_from_text(response_text)
    if not isinstance(raw, dict):
        raise ValueError("SIMPLE-OUTFIT 응답에서 JSON object를 읽을 수 없습니다")
    if (
        len(raw) == 1
        and isinstance(raw.get("outfit"), dict)
        and all(isinstance(v, dict) for v in raw["outfit"].values())
    ):
        raw_payload = raw["outfit"]
    else:
        raw_payload = raw
    patches_by_cut = normalize_batch_outfit_patches(raw_payload, ordered)
    if patches_by_cut is None:
        raise ValueError("SIMPLE-OUTFIT 배치 응답의 앵커/복장 형식이 올바르지 않습니다")
    return fold_batch_outfit_patches(
        previous_outfit_state,
        patches_by_cut,
        ordered,
        valid_names=valid_names,
        visual_profiles=visual_profiles,
        profile_ids_by_cut=profile_ids_by_cut,
        initial_profile_ids=initial_profile_ids,
    )


def parse_npc_zone(
    raw_npc: object,
    new_npc_candidates: list[dict],
    *,
    name_tag_candidates: dict | None = None,
    require_non_empty: bool = True,
) -> tuple[list[dict], dict[str, dict]]:
    """Parse Zone 2 ``"npc"`` payload using the existing ``illustration_npc.parse_cards``."""
    npc_roots: list[dict] = []
    prepared_npc_cards: dict[str, dict] = {}
    if not new_npc_candidates:
        return npc_roots, prepared_npc_cards
    normalized_npc = illustration_npc.normalize_cards_payload(raw_npc, new_npc_candidates)
    if normalized_npc is None:
        if require_non_empty:
            raise ValueError("SIMPLE-CUT Zone 2 'npc' object가 누락되었거나 형식이 올바르지 않습니다")
        return npc_roots, prepared_npc_cards
    try:
        parsed_roots = illustration_npc.parse_cards(
            normalized_npc, new_npc_candidates, salvage=True, name_tag_candidates=name_tag_candidates,
        )
    except ValueError:
        if not require_non_empty:
            return npc_roots, prepared_npc_cards
        raise
    expected = {candidate["name"]: candidate for candidate in new_npc_candidates}
    expected_lookup = illustration_npc._build_candidate_name_lookup(expected)
    raw_entries_by_name: dict[str, dict] = {}
    for raw_entry in normalized_npc.get("characters") or []:
        if not isinstance(raw_entry, dict):
            continue
        flattened = illustration_npc._flatten_card_entry(raw_entry)
        resolved_name = illustration_npc._resolve_expected_card_name(
            flattened.get("name"), expected, expected_lookup,
        )
        if resolved_name:
            raw_entries_by_name[resolved_name] = {**flattened, "name": resolved_name}
    for root in parsed_roots:
        cname = root["name"]
        card = (root.get("visual_cards") or [{}])[0]
        if not card.get("appearance"):
            print(f"[ILLUST_SIMPLE:NPC] 외모 태그 누락으로 카드 제외: name={cname!r}")
            continue
        raw_entry = raw_entries_by_name.get(cname)
        if raw_entry is None:
            continue
        prepared_entry = deepcopy(raw_entry)
        if card.get("use_image_name_tag") and card.get("image_name_tag"):
            prepared_entry["name_tag"] = card["image_name_tag"]
        prepared_npc_cards[cname] = prepared_entry
        npc_roots.append(root)
    if require_non_empty and not npc_roots:
        raise ValueError("SIMPLE-CUT Zone 2 'npc'에서 유효한 외모 태그가 있는 카드를 읽지 못했습니다")
    return npc_roots, prepared_npc_cards


_SIMPLE_SELF_CHECK_TAIL = (
    '\n\nInclude the concise "audit" string key immediately before "scene"/"scenes"/"keyvis" '
    "locking down PRE-OUTPUT SELF-CHECK (including each visible character's actual selected-Profile "
    "hair color, eye color, and outfit-based ref in CAST) with zero conflicts before drafting."
)


def _simple_scene_shape_spec(
    *,
    moss_manga: bool,
    moss: bool,
    mask_inline: bool,
    manga: bool,
    composition_hints: bool,
    speak_language: str,
    moss_ref_active: bool,
    anima_ref_active: bool = False,
    multi_cut: bool = False,
    llm_image_size: bool = False,
    default_image_size: tuple[int, int] = (1024, 1024),
    dialogue_enabled: bool = False,
    speak_emotion_tag: bool = False,
) -> tuple[str, str, str]:
    """Build cut-independent ``(scene_shape_hint, scene_extra_rules, user_scene_reminder)`` for 1-cut & multi-cut."""
    ref_example = '"ref":"face",' if moss_ref_active else ""
    container_word = 'each item in "scenes"' if multi_cut else '"scene"'
    dialogue_tag_example = ',"tag":"..."' if speak_emotion_tag else ""
    dialogue_tag_shape = ', "tag": "..."' if speak_emotion_tag else ""
    dialogue_json_suffix = (
        f',"dialogue":[{{"speaker":"...","type":"speech","text":"..."{dialogue_tag_example}}}]'
        if dialogue_enabled else ""
    )
    dialogue_hint_suffix = ", dialogue" if dialogue_enabled else ""
    dialogue_extra_rule = (
        f'\n- Include "dialogue": [{{"speaker": "...", "type": "speech"|"thought", "text": "..."{dialogue_tag_shape}}}] '
        f'(0–2 items; emit [] when intentionally silent) following INLINE DIALOGUE RULES. '
        f'Keep all visual prompts/captions in English; write ONLY "dialogue[].text" in {speak_language}.'
        if dialogue_enabled else ""
    )
    dialogue_user_reminder = (
        f' Include "dialogue": [...] ([] when silent); keep all visual descriptions in English and write ONLY "dialogue[].text" in {speak_language}.'
        if dialogue_enabled else ""
    )
    if moss_manga:
        summary_example = '"summary":9,' if composition_hints else ""
        scene_json_shape = (
            f'{{"slot":"Cxxx",{summary_example}"image_size":{{"width":1152,"height":1728}},'
            '"page":{"hierarchy":"balanced|asymmetric|dominant_panel","flow":"linear|diagonal|layered","boundaries":"touching|overlapping|mixed","instruction":"...","caption":"..."},'
            '"panels":[{"panelId":"P1","bbox":[y0,x0,y1,x1],"attachedTo":[],"shape":"wide|tall|regular|borderless|inset",'
            f'"frame_contour":"{"|".join(PANEL_FRAME_CONTOUR)}",'
            f'"slant_direction":"{"|".join(PANEL_SLANT_DIRECTION)}",'
            '"camera_distance":"...","camera_angle":"...","focus":"...","visibleNames":["..."],'
            f'"instruction":"...","actors":[{{"name":"...",{ref_example}"instruction":"..."}}],'
            '"dialogue":[{"speaker":"...","text":"...","balloon":"oval","tail":"down"}],'
            '"objects":[]}],"cross_panel_actors":[]}'
        )
        scene_shape_hint = (
            (
                'an array of MOSS manga page objects using the exact SCENE OBJECT FIELDS above '
                '(each with its assigned slot "Cxxx", '
                if multi_cut
                else 'one MOSS manga page object using the exact SCENE OBJECT FIELDS above '
                '(slot: the assigned anchor "Cxxx" from CUT MARKER METADATA, '
            )
            + ("summary: integer composition ID, " if composition_hints else "")
            + 'image_size: {"width": W, "height": H}, page, panels, cross_panel_actors)'
        )
        scene_extra_rules = (
            f'\nRequired scene item JSON shape: {scene_json_shape}\n'
            '- "image_size" MUST be {"width": W, "height": H} chosen from page_size_options (NOT [W, H]).\n'
            f'- Close "page": {{...}} with "}}" BEFORE "panels": [...] ("page", "panels", and "cross_panel_actors" are sibling keys inside {container_word}).\n'
            '- Emit integer [y0, x0, y1, x1] "bbox" on EVERY panel in "panels" ONLY (NO "bbox" on "actors", "cross_panel_actors", "objects", or "dialogue").\n'
            f'- Keep "dialogue" inside its owning panel ("panels[].dialogue"). Write all captions/instructions in English; write ONLY "dialogue[].text" in {speak_language}.'
        )
        user_scene_reminder = (
            ' Choose image_size as {"width": W, "height": H} from page_size_options; '
            'emit bbox on panels[] only (NO bbox on actors, cross_panel_actors, objects, or dialogue); '
            f'close "page": {{...}} with "}}" before "panels": [...] under {container_word}.'
            + (
                ' Include an integer "summary" composition ID per scene, distinct and unused unless the catalog exception applies.'
                if composition_hints and multi_cut
                else ' Include an integer "summary" composition ID inside "scene", unused unless the catalog exception applies.'
                if composition_hints else ""
            )
            + (
                ' In "audit", LAYOUT names the chosen and the rejected page family with a few-word scene reason for each, '
                'and CAST locks each visible character\'s actual selected-Profile hair color, eye color, and outfit-based ref.'
                if moss_ref_active
                else ' In "audit", LAYOUT names the chosen and the rejected page family with a few-word scene reason for each, '
                'and CAST locks each visible character\'s actual selected-Profile hair color and eye color.'
            )
            + f' English for all instructions; {speak_language} ONLY for dialogue[].text.'
        )
    elif moss:
        ex_w, ex_h = default_image_size if llm_image_size else (1024, 1024)
        scene_json_shape = (
            f'{{"slot":"Cxxx","image_size":{{"width":{ex_w},"height":{ex_h}}},'
            '"summary":{"caption":"..."},'
            f'"items":[{{"label":"character","name":"...",{ref_example}"caption":"..."}}]{dialogue_json_suffix}}}'
        )
        scene_shape_hint = (
            (
                f'an array of single-image MOSS layout objects using the exact OUTPUT FIELDS above '
                f'(each with its assigned slot "Cxxx", image_size, summary: {{"caption": "..."}}, items{dialogue_hint_suffix})'
                if multi_cut
                else f'one single-image MOSS layout object using the exact OUTPUT FIELDS above '
                f'(slot: the assigned anchor "Cxxx" from CUT MARKER METADATA, image_size, summary: {{"caption": "..."}}, items{dialogue_hint_suffix})'
            )
        )
        llm_size_rule = (
            '- "image_size" MUST be {"width": W, "height": H} chosen from IMAGE SIZE OPTIONS (NOT [W, H]).\n'
            if llm_image_size else ""
        )
        scene_extra_rules = (
            f'\nRequired scene item JSON shape: {scene_json_shape}\n'
            + llm_size_rule
            + '- Close "summary": {"caption": "..."} with "}" BEFORE "items": [...] (NEVER nest "items" inside "summary").\n'
            '- Omit "bbox" on "character" and standalone "object" items; emit "bbox", "bbox_coord_space": "abs_centralized", and "bbox_format": "yxyx" ONLY for a framed inset.'
            + dialogue_extra_rule
        )
        user_scene_reminder = (
            (' Choose image_size as {"width": W, "height": H} from IMAGE SIZE OPTIONS;' if llm_image_size else "")
            + ' Close "summary": {"caption": "..."} with "}" before "items": [...], and omit "bbox" on characters and standalone objects.'
            + dialogue_user_reminder
        )
    elif mask_inline:
        ex_w, ex_h = default_image_size if llm_image_size else (1024, 1024)
        size_hint = 'image_size: {"width": W, "height": H}, ' if llm_image_size else ""
        size_prefix = f'"image_size":{{"width":{ex_w},"height":{ex_h}}},' if llm_image_size else ""
        anima_ref_example = '"ref":"face",' if anima_ref_active else ""
        ref_key_note = '"ref", ' if anima_ref_active else ""
        scene_json_shape = (
            f'{{"slot":"Cxxx",{size_prefix}'
            '"background_prompt":"...",'
            '"composition_prompt":"...",'
            f'"regions":[{{"name":"...","character_prompt":"...",{anima_ref_example}"x":0.1,"y":0.1,"width":0.4,"height":0.8}}]{dialogue_json_suffix}}}'
        )
        scene_shape_hint = (
            f'an array of inline-mask scene objects using the exact fields above '
            f'(each with its assigned slot "Cxxx", {size_hint}background_prompt, composition_prompt, regions{dialogue_hint_suffix})'
            if multi_cut
            else f'one inline-mask scene object using the exact fields above '
            f'(slot: the assigned anchor "Cxxx" from CUT MARKER METADATA, {size_hint}background_prompt, composition_prompt, regions{dialogue_hint_suffix})'
        )
        scene_extra_rules = (
            f'\nRequired scene item JSON shape: {scene_json_shape}\n'
            f'- Every region in "regions" MUST include exact keys "name", "character_prompt", {ref_key_note}"x", "y", "width", "height" '
            '(normalized 0..1 floats with x+width<=1, y+height<=1; NEVER use a "bbox" array and NEVER omit "name").'
            + (
                '\n- Include "image_size": {"width": W, "height": H} chosen from IMAGE SIZE OPTIONS before "regions", and normalize all region coordinates against that chosen image_size.'
                if llm_image_size else ""
            )
            + dialogue_extra_rule
        )
        user_scene_reminder = (
            f' Every region in "regions" MUST have exact keys "name", "character_prompt", {ref_key_note}"x", "y", "width", "height" (NO "bbox" array).'
            + (' Choose image_size as {"width": W, "height": H} from IMAGE SIZE OPTIONS.' if llm_image_size else "")
            + dialogue_user_reminder
            + (f" Dialogue output language: {speak_language}." if manga else "")
        )
    else:
        ex_w, ex_h = default_image_size if llm_image_size else (1024, 1024)
        size_hint = 'image_size: {"width": W, "height": H}, ' if llm_image_size else ""
        size_prefix = f'"image_size":{{"width":{ex_w},"height":{ex_h}}},' if llm_image_size else ""
        scene_json_shape = (
            f'{{"slot":"Cxxx",{size_prefix}'
            '"camera":"...",'
            '"characters":[{"name":"...","positive":"...","position":"..."}],'
            f'"scene":"...","supplement":"..."{dialogue_json_suffix}}}'
        )
        scene_shape_hint = (
            f'an array of scene JSON objects using the exact OUTPUT FIELDS above '
            f'(each with its assigned slot "Cxxx", {size_hint}camera, characters: [{{"name": "...", "positive": "...", "position": "..."}}], scene, supplement{dialogue_hint_suffix})'
            if multi_cut
            else f'one scene JSON object using the exact OUTPUT FIELDS above '
            f'(slot: the assigned anchor "Cxxx" from CUT MARKER METADATA, {size_hint}camera, characters: [{{"name": "...", "positive": "...", "position": "..."}}], scene, supplement{dialogue_hint_suffix})'
        )
        scene_extra_rules = (
            (f'\nRequired scene item JSON shape: {scene_json_shape}' if dialogue_enabled else "")
            + (
                '\n- Include "image_size": {"width": W, "height": H} chosen from IMAGE SIZE OPTIONS to fit this scene\'s framing and composition.'
                if llm_image_size else ""
            )
            + dialogue_extra_rule
        )
        user_scene_reminder = (
            (' Choose image_size as {"width": W, "height": H} from IMAGE SIZE OPTIONS.' if llm_image_size else "")
            + dialogue_user_reminder
        )
    return scene_shape_hint, scene_extra_rules, user_scene_reminder


def build_simple_keyvis_segmented(
    last_cut_segmented: str,
    full_text: str,
    last_cut: dict | None = None,
) -> str:
    """Extend the last SIMPLE-CUT's segmented source strictly append-only for KEYVIS.

    Preserves ``last_cut_segmented`` byte-for-byte at the front so KV prefix caches
    warmed by the final SIMPLE-CUT hit through the entire accumulated narrative, while
    appending any trailing post-cut text under ``[AFTER_LAST_CUT]``.
    """
    prefix = str(last_cut_segmented or "").strip()
    cleaned_full = strip_simple_cut_markers(str(full_text or ""))
    if not prefix:
        return cleaned_full
    if not cleaned_full:
        return prefix

    trailing = ""
    raw_delta = str((last_cut or {}).get("delta_text") or "").strip()
    search_anchors: list[str] = []
    if raw_delta:
        search_anchors.append(raw_delta)
        if len(raw_delta) > 80:
            search_anchors.append(raw_delta[-80:].strip())
    tail_lines = [line.strip() for line in prefix.splitlines() if line.strip() and not line.strip().startswith("[C")]
    if tail_lines:
        last_line = tail_lines[-1]
        if last_line and last_line not in search_anchors:
            search_anchors.append(last_line)
        if len(last_line) > 80:
            tail_frag = last_line[-80:].strip()
            if tail_frag and tail_frag not in search_anchors:
                search_anchors.append(tail_frag)

    for probe in search_anchors:
        if not probe:
            continue
        idx = cleaned_full.rfind(probe)
        if idx != -1:
            candidate = cleaned_full[idx + len(probe) :].strip()
            if candidate:
                trailing = candidate
            break

    if trailing:
        return f"{prefix}\n\n[AFTER_LAST_CUT]\n{trailing}"
    return prefix


def _build_session_delta_user_blocks(
    *,
    registered_names: list[str] | None,
    session_registered_names: list[str] | None,
    baseline_moss_reference_names: list[str] | None,
    session_moss_reference_names: list[str] | None,
    moss: bool,
    toggles: dict,
) -> list:
    """Build dynamic tail blocks for mid-session NPC additions without mutating prefix blocks."""
    blocks: list = []
    base_reg_folded = {
        str(name).strip().casefold()
        for name in (registered_names or ())
        if str(name or "").strip()
    }
    extra_reg: list[str] = []
    seen_reg = set(base_reg_folded)
    for raw_name in session_registered_names or ():
        cleaned = str(raw_name or "").strip()
        if cleaned and cleaned.casefold() not in seen_reg:
            seen_reg.add(cleaned.casefold())
            extra_reg.append(cleaned)
    if extra_reg:
        blocks.append(
            "# ADDITIONAL REGISTERED PARTICIPANTS (ADDED IN THIS REPLY; IDENTITY REFERENCE)\n"
            + variable(json.dumps(extra_reg, ensure_ascii=False), "이번 응답에서 추가된 등록 인물")
        )

    if moss and toggles.get("moss_reference"):
        base_ref_folded = {
            str(name).strip().casefold()
            for name in (
                baseline_moss_reference_names
                if baseline_moss_reference_names is not None
                else (toggles.get("moss_reference_names") or ())
            )
            if str(name or "").strip()
        }
        extra_ref: list[str] = []
        seen_ref = set(base_ref_folded)
        for raw_name in session_moss_reference_names or ():
            cleaned = str(raw_name or "").strip()
            if cleaned and cleaned.casefold() not in seen_ref:
                seen_ref.add(cleaned.casefold())
                extra_ref.append(cleaned)
        if extra_ref:
            blocks.append(
                "# ADDITIONAL REFERENCE PICTURES (ADDED IN THIS REPLY; WRITE APPEARANCE WORDS; NO IDENTITY NAMES)\n"
                + variable(json.dumps(extra_ref, ensure_ascii=False), "이번 응답에서 추가된 참조 이미지 캐릭터")
            )
    return blocks


def _build_simple_shared_prompt_prefix(
    *,
    prompts: dict,
    toggles: dict,
    base_scenes: list[dict],
    slots: list[int],
    past_text: str,
    segmented: str,
    registered_names: list[str],
    lb_extra_system_prompt: str,
    canvas_sizes: dict | None,
    provider: str,
    include_outfit_zone: bool,
    multi_cut: bool,
    baseline_moss_reference_names: list[str] | None = None,
) -> tuple[PromptText, PromptText, dict]:
    """Assemble the session-invariant system prompt and cache-ordered user base shared by SIMPLE-CUT & KEYVIS.

    All dynamic per-cut fields (new NPC candidates, outfit state, cut metadata, session-added
    NPC names/references, and KEYVIS-specific instructions) are excluded from the system prompt
    and from the user prefix so KV prefix caches stay warm across every cut and KEYVIS.
    """
    output_mode = str(toggles.get("illustration_output_mode") or "illustration_simple").strip().lower()
    manga = pipeline.is_manga_output_mode(output_mode)
    secondary = pipeline.is_secondary_output_mode(output_mode)
    moss = str(toggles.get("illustration_model_family") or "anima").strip().lower() == "moss"
    moss_manga = bool(manga and moss)
    natural = bool(moss and is_moss_natural_detail(toggles))
    mask_inline = bool(not moss and pipeline.should_enable_multi_char_layout(toggles, provider))
    npc_enabled = bool(toggles.get("npc_generation_enabled"))
    keyvis_override_enabled = bool(toggles.get("key_visual"))
    dialogue_enabled = bool(not manga and toggles.get("speak_enabled"))
    dialogue_prompt_mode = str(toggles.get("call3_prompt_mode") or "subtitle").strip().lower()
    speak_emotion_tag = bool(
        dialogue_enabled and dialogue_prompt_mode == "speak" and toggles.get("speak_emotion_enabled")
    )

    scene_toggles = {
        **toggles,
        "illustration_output_mode": "manga" if manga else "illustration",
        "_secondary_orchestration_active": secondary,
        "key_visual": False,
        "keyvis_in_detail_enabled": False,
    }
    if baseline_moss_reference_names is not None:
        scene_toggles["moss_reference_names"] = list(baseline_moss_reference_names)

    protected = pipeline.render_call2_prompt(
        prompts.get("call2_jailbreak", ""), scene_toggles, include_server_limits=False,
    )
    explicit_policy = ""
    if scene_toggles.get("nsfw"):
        explicit_policy = pipeline.render_call2_prompt(
            prompts.get("call2_explicit", ""), scene_toggles, include_server_limits=False,
        )
    detail_prompt_key = select_detail_prompt_key(
        moss=moss, moss_manga=moss_manga, composite=False, toggles=scene_toggles,
    )
    detail_system = prompt_builders.detail_system_prompt(
        protected,
        lb_extra_system_prompt,
        prompts[detail_prompt_key],
        explicit_policy=explicit_policy,
        moss_manga=moss_manga,
        natural=natural,
        **prompt_builders.genre_role_kwargs(prompts, scene_toggles),
    )
    base_messages = prompt_builders.detail_messages(
        detail_system,
        base_scenes,
        slots,
        past_text=past_text,
        segmented=segmented,
        toggles=scene_toggles,
        prior_status=None,
        registered_names=registered_names,
        mask_inline=mask_inline,
        mask_prompt=prompts.get("multi_char_mask", ""),
        canvas_sizes=canvas_sizes,
        moss=moss,
        single_cut=not multi_cut,
        raw_json=multi_cut,
        cache_friendly_order=True,
        always_include_reference_instruction=bool(
            moss and scene_toggles.get("moss_reference") and npc_enabled
        ),
    )
    scene_system_raw = base_messages[0]["content"] or ""
    scene_user_raw = base_messages[1]["content"] or ""

    scene_system_clean = _adapt_scene_system_for_simple_cut(
        scene_system_raw,
        moss_manga=moss_manga,
        moss=moss,
        multi_cut=multi_cut,
        dialogue_enabled=dialogue_enabled,
    )

    outfit_system_clean = ""
    if include_outfit_zone:
        outfit_system_clean = _adapt_outfit_system_for_simple(
            prompts.get("call1_enhance", ""), multi_cut=multi_cut,
        )
        outfit_system_clean = prompt_builders._deduplicate_system_paragraphs(
            scene_system_clean, outfit_system_clean,
        )

    # Keep NPC CARD RULES permanently mounted in system whenever npc_generation_enabled is ON
    # so cuts with and without new NPC candidates share an identical system prompt prefix.
    npc_system_clean = ""
    if npc_enabled:
        npc_msgs = prompt_builders.npc_generation_messages(
            prompts, [], "", "", scene_toggles, include_genre=False,
        )
        npc_raw = prompt_sub(
            _NPC_RETURN_HEADER_RE,
            'NPC object shape for root "npc" (exactly one entry per requested candidate name, copied verbatim):',
            str(npc_msgs[0]["content"] or ""),
        ).strip()
        npc_system_clean = prompt_builders._deduplicate_system_paragraphs(
            scene_system_clean, npc_raw,
        )

    dialogue_system_clean = ""
    if dialogue_enabled:
        dialogue_toggles = {
            **scene_toggles,
            "speak_enabled": True,
            "call3_prompt_mode": dialogue_prompt_mode,
        }
        dialogue_roster = ", ".join(
            str(name).strip() for name in (registered_names or ()) if str(name or "").strip()
        )
        _dialogue_mode, dialogue_raw = pipeline.build_call3_dialogue_system_prompt(
            prompts,
            dialogue_toggles,
            dialogue_roster,
        )
        dialogue_adapted = _adapt_dialogue_system_for_simple(
            dialogue_raw,
            multi_cut=multi_cut,
            speak_emotion_tag=speak_emotion_tag,
        )
        dialogue_system_clean = prompt_builders._deduplicate_system_paragraphs(
            scene_system_clean, dialogue_adapted,
        )

    composition_hints = bool(moss_manga and scene_toggles.get("manga_composition_hint_enabled"))
    speak_language = str(scene_toggles.get("speak_language") or "한국어").strip() or "한국어"
    moss_ref_active = bool(
        moss
        and scene_toggles.get("moss_reference")
        and prompt_builders._reference_delivery_uses_llm(scene_toggles, "moss_reference_delivery")
        and (
            any(str(name).strip() for name in (scene_toggles.get("moss_reference_names") or []))
            or npc_enabled
        )
    )
    anima_ref_active = bool(
        mask_inline
        and not moss
        and prompt_builders._reference_delivery_uses_llm(scene_toggles, "anima_reference_delivery")
    )
    llm_image_size = bool(not manga and is_llm_image_size_enabled(canvas_sizes))
    default_image_size = default_llm_image_size(canvas_sizes, character_count=1) if llm_image_size else (1024, 1024)
    scene_shape_hint, scene_extra_rules, user_scene_reminder = _simple_scene_shape_spec(
        moss_manga=moss_manga,
        moss=moss,
        mask_inline=mask_inline,
        manga=manga,
        composition_hints=composition_hints,
        speak_language=speak_language,
        moss_ref_active=moss_ref_active,
        anima_ref_active=anima_ref_active,
        multi_cut=multi_cut,
        llm_image_size=llm_image_size,
        default_image_size=default_image_size,
        dialogue_enabled=dialogue_enabled,
        speak_emotion_tag=speak_emotion_tag,
    )

    nsfw_user_note = (
        "\n\nNSFW mode enabled; follow the source-based content policy above."
        if manga and scene_toggles.get("nsfw")
        else ""
    )

    audit_rule_text = (
        '"audit": one concise string (<=340 chars; discarded by the server) locking down PRE-OUTPUT SELF-CHECK '
        "items 1–6 before drafting (CORE(emotional focus) -> DIRECTING(vivid poses, body acting, camera angles) -> "
        "LAYOUT(chosen page family: scene reason; not the other family: scene reason; for insets, what area is open and what is protected) -> "
        "CAST(each visible character's actual selected-Profile hair color, eye color, and outfit-based ref — never a generic \"state/refs ok\"), "
        "per-panel single instant & 1-to-1 panel/actor alignment, "
        "non-collinear object angles/contact boundary, visible silhouette/exclusions, and no duplicate props).\n"
        if moss_manga
        else '"audit": one concise string (<=260 chars; discarded by the server) locking down PRE-OUTPUT SELF-CHECK '
        "items 1–5 before drafting (single instant, each character's left/right hands & held items matched 1-to-1, "
        "non-collinear object angles/contact boundary, no literal metaphors/symbolic names, visible silhouette/"
        "exclusions, no duplicate props, and CAST(each visible character's actual selected-Profile hair color, "
        "eye color, and outfit-based ref — never a generic \"checked\" placeholder)).\n"
    )

    if multi_cut:
        inline_outfit_rule = (
            '1. "outfit": apply ZONE 1 override-only rules chronologically across the assigned cuts in CUT MARKERS METADATA order, '
            "starting from PRIOR_OUTFIT_STATE (omitted = selected Profile default). Emit "
            '{"Cxxx": {"CharacterName": {"outfit": "..."}}} ONLY for active deviations or explicit "" clears '
            "(never copy Profile `default_outfit` or literary prose embellishments; {} if everyone matches their Profile default or is unchanged).\n"
        )
        if include_outfit_zone and npc_enabled:
            envelope_contract = (
                "MULTI-CUT SIMPLE OUTPUT CONTRACT\n"
                "Return ONE valid raw JSON object for all assigned cuts with keys in this EXACT order:\n"
                + inline_outfit_rule
                + '2. "npc" (CONDITIONAL — include ONLY when "# NEW_NPC_CANDIDATES" is supplied in the user message; '
                'OMIT "npc" completely when "# NEW_NPC_CANDIDATES" is absent): apply NPC CARD RULES strictly for '
                'NEW_NPC_CANDIDATES and emit {"characters": [...]} with one entry per requested candidate name copied verbatim.\n'
                + "3. " + audit_rule_text
                + '4. "scenes": apply SCENE RULES for ALL assigned cuts in exact chronological order '
                f"(matching CUT MARKERS METADATA) and emit {scene_shape_hint} with one scene object per assigned anchor. "
                'Every character\'s visible outfit, hair/eye color, and ref at each cut anchor in "scenes" MUST agree with Zone 1 "outfit" at that anchor and "audit" CAST (selected Profile hair/eye color unless physically changed in story), '
                'and any newly created NPC in "npc" MUST use that exact design across every scene where they appear.'
                + scene_extra_rules
                + '\nReturn ONLY the raw JSON object {"outfit":{...},"audit":"...","scenes":[...]} '
                '(or {"outfit":{...},"npc":{"characters":[...]},"audit":"...","scenes":[...]} ONLY when "# NEW_NPC_CANDIDATES" is supplied). '
                'No prose, no markdown fences, no <lb-xnai> wrapper, and no "negative" field.'
            )
        elif include_outfit_zone:
            envelope_contract = (
                "MULTI-CUT OUTFIT + SCENES OUTPUT CONTRACT\n"
                "Return ONE valid JSON object for all assigned cuts with keys in this EXACT order:\n"
                + inline_outfit_rule
                + "2. " + audit_rule_text
                + f'3. "scenes": apply SCENE RULES for ALL assigned cuts in exact chronological order (matching CUT MARKERS METADATA) '
                f"and emit {scene_shape_hint} with one scene object per assigned anchor. "
                'Every character\'s visible outfit, hair/eye color, and ref at each cut anchor in "scenes" MUST agree with "outfit" at that anchor and "audit" CAST (selected Profile hair/eye color unless physically changed in story).'
                + scene_extra_rules
                + '\nReturn ONLY the raw JSON object {"outfit":{...},"audit":"...","scenes":[...]}. '
                'No prose, no markdown fences, no <lb-xnai> wrapper, and no "negative" field.'
            )
        elif npc_enabled:
            envelope_contract = (
                "MULTI-CUT SIMPLE OUTPUT CONTRACT\n"
                "Return ONE valid raw JSON object for all assigned cuts with keys in this EXACT order:\n"
                '1. "npc" (CONDITIONAL — include ONLY when "# NEW_NPC_CANDIDATES" is supplied in the user message; '
                'OMIT "npc" completely when "# NEW_NPC_CANDIDATES" is absent): apply NPC CARD RULES strictly for '
                'NEW_NPC_CANDIDATES and emit {"characters": [...]} with one entry per requested candidate name copied verbatim.\n'
                + "2. " + audit_rule_text
                + f'3. "scenes": apply SCENE RULES for ALL assigned cuts in exact chronological order (matching CUT MARKERS METADATA) '
                f"and emit {scene_shape_hint} with one scene object per assigned anchor. "
                "Respect each cut's CONFIRMED_OUTFIT_STATE and \"audit\" CAST for every character's visible outfit, hair/eye color, and ref, and use the exact "
                'design from "npc" for any newly created NPC across every scene where they appear.'
                + scene_extra_rules
                + '\nReturn ONLY the raw JSON object {"audit":"...","scenes":[...]} '
                '(or {"npc":{"characters":[...]},"audit":"...","scenes":[...]} ONLY when "# NEW_NPC_CANDIDATES" is supplied). '
                'No prose, no markdown fences, no <lb-xnai> wrapper, and no "negative" field.'
            )
        else:
            envelope_contract = (
                "MULTI-CUT SCENES OUTPUT CONTRACT\n"
                "Return ONE valid raw JSON object for all assigned cuts with keys in this EXACT order:\n"
                + "1. " + audit_rule_text
                + f'2. "scenes": apply SCENE RULES for ALL assigned cuts in exact chronological order (matching CUT MARKERS METADATA) and emit '
                f"{scene_shape_hint} with one scene object per assigned anchor. "
                "Respect each cut's CONFIRMED_OUTFIT_STATE and \"audit\" CAST for every character's visible outfit, hair/eye color, and ref."
                + scene_extra_rules
                + '\nReturn ONLY the raw JSON object {"audit":"...","scenes":[...]}. '
                'No prose, no markdown fences, no <lb-xnai> wrapper, and no "negative" field.'
            )
    else:
        inline_outfit_rule = (
            '1. "outfit": apply ZONE 1 override-only rules for THIS cut\'s anchor (from CUT MARKER METADATA), '
            "starting from PRIOR_OUTFIT_STATE (omitted = selected Profile default). Emit "
            '{"CharacterName": {"outfit": "..."}} ONLY for active deviations or explicit "" clears '
            "(never copy Profile `default_outfit` or literary prose embellishments; {} if everyone matches their Profile default or is unchanged).\n"
        )
        if include_outfit_zone and npc_enabled:
            envelope_contract = (
                "SINGLE-CUT SIMPLE OUTPUT CONTRACT\n"
                "Return ONE valid raw JSON object with keys in this EXACT order:\n"
                + inline_outfit_rule
                + '2. "npc" (CONDITIONAL — include ONLY when "# NEW_NPC_CANDIDATES" is supplied in the user message; '
                'OMIT "npc" completely when "# NEW_NPC_CANDIDATES" is absent): apply NPC CARD RULES strictly for '
                'NEW_NPC_CANDIDATES and emit {"characters": [...]} with one entry per requested candidate name copied verbatim.\n'
                + "3. " + audit_rule_text
                + '4. "scene": apply SCENE RULES strictly for THIS single cut (using the assigned anchor in CUT MARKER METADATA) and emit '
                + scene_shape_hint
                + '. Every character\'s visible outfit, hair/eye color, and ref in "scene" MUST agree with Zone 1 "outfit" and "audit" CAST (selected Profile hair/eye color unless physically changed in story), and any newly '
                'created NPC in "npc" MUST use that exact design in "scene".'
                + scene_extra_rules
                + '\nReturn ONLY the raw JSON object {"outfit":{...},"audit":"...","scene":{...}} '
                '(or {"outfit":{...},"npc":{"characters":[...]},"audit":"...","scene":{...}} ONLY when "# NEW_NPC_CANDIDATES" is supplied). '
                'No prose, no markdown fences, no <lb-xnai> wrapper, and no "negative" field.'
            )
        elif include_outfit_zone:
            envelope_contract = (
                "SINGLE-CUT OUTFIT + SCENE OUTPUT CONTRACT\n"
                "Return ONE valid JSON object with keys in this EXACT order:\n"
                + inline_outfit_rule
                + "2. " + audit_rule_text
                + f'3. "scene": apply SCENE RULES strictly for THIS single cut (using the assigned anchor in CUT MARKER METADATA) and emit {scene_shape_hint}. '
                'Every character\'s visible outfit, hair/eye color, and ref in "scene" MUST agree with "outfit" and "audit" CAST (selected Profile hair/eye color unless physically changed in story).'
                + scene_extra_rules
                + '\nReturn ONLY the raw JSON object {"outfit":{...},"audit":"...","scene":{...}}. '
                'No prose, no markdown fences, no <lb-xnai> wrapper, and no "negative" field.'
            )
        elif npc_enabled:
            envelope_contract = (
                "SINGLE-CUT SIMPLE OUTPUT CONTRACT\n"
                "Return ONE valid raw JSON object with keys in this EXACT order:\n"
                '1. "npc" (CONDITIONAL — include ONLY when "# NEW_NPC_CANDIDATES" is supplied in the user message; '
                'OMIT "npc" completely when "# NEW_NPC_CANDIDATES" is absent): apply NPC CARD RULES strictly for '
                'NEW_NPC_CANDIDATES and emit {"characters": [...]} with one entry per requested candidate name copied verbatim.\n'
                + "2. " + audit_rule_text
                + f'3. "scene": apply SCENE RULES strictly for THIS single cut (using the assigned anchor in CUT MARKER METADATA) and emit {scene_shape_hint}. '
                "Respect CONFIRMED_OUTFIT_STATE and \"audit\" CAST for every character's visible outfit, hair/eye color, and ref, and use the exact design from "
                '"npc" for any newly created NPC.'
                + scene_extra_rules
                + '\nReturn ONLY the raw JSON object {"audit":"...","scene":{...}} '
                '(or {"npc":{"characters":[...]},"audit":"...","scene":{...}} ONLY when "# NEW_NPC_CANDIDATES" is supplied). '
                'No prose, no markdown fences, no <lb-xnai> wrapper, and no "negative" field.'
            )
        else:
            envelope_contract = (
                "SINGLE-CUT SCENE OUTPUT CONTRACT\n"
                "Return ONE valid raw JSON object with keys in this EXACT order:\n"
                + "1. " + audit_rule_text
                + f'2. "scene": apply SCENE RULES strictly for THIS single cut (using the assigned anchor in CUT MARKER METADATA) and emit {scene_shape_hint}. '
                "Respect CONFIRMED_OUTFIT_STATE and \"audit\" CAST for every character's visible outfit, hair/eye color, and ref."
                + scene_extra_rules
                + '\nReturn ONLY the raw JSON object {"audit":"...","scene":{...}}. '
                'No prose, no markdown fences, no <lb-xnai> wrapper, and no "negative" field.'
            )

    if keyvis_override_enabled:
        if moss_manga:
            envelope_contract += (
                '\n\nKEY VISUAL OVERRIDE (applies ONLY when "# KEY VISUAL TASK" appears in the user message):\n'
                'Ignore ordinary cut zones ("outfit", "npc"); follow "# KEY VISUAL RULES (SLOT -1)" and '
                '"# KEY VISUAL OUTPUT" in the user message to summarize the entire CURRENT section as ONE '
                'Key Visual manga page at slot -1, and return ONLY the raw JSON object {"audit":"...","scenes":[{...}]} '
                '(with the concise "audit" pre-check string before "scenes", and one page object with "slot": -1).'
            )
        else:
            envelope_contract += (
                '\n\nKEY VISUAL OVERRIDE (applies ONLY when "# KEY VISUAL TASK" appears in the user message):\n'
                'Ignore ordinary cut zones ("outfit", "npc")'
                + (' and omit "dialogue" (Key Visuals never carry subtitle dialogue)' if dialogue_enabled else '')
                + '; follow "# KEY VISUAL RULES (SLOT -1)" and '
                '"# KEY VISUAL OUTPUT" in the user message to create ONE standalone Key Visual for the entire '
                'CURRENT section, and return ONLY the raw JSON object {"audit":"...","keyvis":{...}}.'
            )

    secondary_rules = (
        "SECONDARY WORK CHARACTER TAG RULES\n"
        "- For any depicted character with a confirmed Danbooru character name tag (from their registered card "
        "or from supplied NAME TAG CANDIDATES), include BOTH the exact Danbooru character tag (preserving "
        "`name (work)` format and escaping as supplied) AND concrete physical appearance tags together. "
        "Do not omit appearance tags on the assumption that the image model already knows the character.\n"
        "- For original, minor, or unidentified characters without a confirmed Danbooru name tag, write "
        "physical appearance tags only and never insert a raw story name or card storage name as an image tag.\n"
        "- When NAME TAG CANDIDATES are provided without NEW_NPC_CANDIDATES (NPC card creation disabled), "
        "use them solely as inline scene drafting hints; do not emit an \"npc\" root object."
        if secondary else ""
    )

    scene_root_label = 'SCENE RULES (applies to root "scenes")\n\n' if multi_cut else 'SCENE RULES (applies to root "scene")\n\n'
    system_parts = [
        scene_root_label + scene_system_clean,
        secondary_rules,
        'ZONE 1: OUTFIT AND HAIR RULES (applies to root "outfit")\n\n' + outfit_system_clean
        if outfit_system_clean else "",
        'NPC CARD RULES (applies to root "npc" when NEW_NPC_CANDIDATES is supplied)\n\n' + npc_system_clean
        if npc_system_clean else "",
        'INLINE DIALOGUE RULES (applies ONLY to "dialogue" inside each ordinary cut scene; keep all visual/outfit/npc fields in English and omit "dialogue" on KEYVIS)\n\n'
        + dialogue_system_clean
        if dialogue_system_clean else "",
        envelope_contract,
    ]
    combined_system = prompt_join("\n\n", (part for part in system_parts if part))

    flags = {
        "manga": manga,
        "secondary": secondary,
        "moss": moss,
        "moss_manga": moss_manga,
        "natural": natural,
        "mask_inline": mask_inline,
        "npc_enabled": npc_enabled,
        "dialogue_enabled": dialogue_enabled,
        "composition_hints": composition_hints,
        "speak_language": speak_language,
        "user_scene_reminder": user_scene_reminder,
        "nsfw_user_note": nsfw_user_note,
        "explicit_policy": explicit_policy,
    }
    return combined_system, scene_user_raw, flags


def _page_area_words(bbox: list[int], width: int, height: int) -> tuple[str, str]:
    """Return the vertical and horizontal area words of a centered ``[y0, x0, y1, x1]`` box."""
    y0, x0, y1, x1 = bbox
    center_y = (y0 + y1) / 2 / height
    center_x = (x0 + x1) / 2 / width
    vertical = "upper" if center_y < -1 / 6 else "lower" if center_y > 1 / 6 else ""
    horizontal = "left" if center_x < -1 / 6 else "right" if center_x > 1 / 6 else ""
    return vertical, horizontal


def _describe_inset_areas(insets: list[tuple[list[int], str]], width: int, height: int) -> str:
    """Describe ``(bbox, shot)`` insets, naming side-by-side bands and stacked columns as groups."""
    def describe(inset: tuple[list[int], str]) -> str:
        (y0, x0, y1, x1), shot = inset
        return f"{round(100 * (x1 - x0) / width)}%w x {round(100 * (y1 - y0) / height)}%h {shot}"

    remaining = list(insets)
    areas: list[str] = []
    # ``axis`` is the shared one: a band's members overlap vertically, a column's horizontally.
    for group, axis, words in (("band", 0, ("upper", "lower")), ("column", 1, ("left", "right"))):
        for word in words:
            members = sorted(
                (inset for inset in remaining if _page_area_words(inset[0], width, height)[axis] == word),
                key=lambda inset: inset[0][1 - axis],
            )
            if len(members) < 2 or any(
                min(first[axis + 2], second[axis + 2]) <= max(first[axis], second[axis])
                for (first, _), (second, _) in zip(members, members[1:])
            ):
                continue
            count = "pair" if len(members) == 2 else f"of {len(members)}"
            areas.append(f"{word} {group} {count} (" + ", ".join(map(describe, members)) + ")")
            remaining = [inset for inset in remaining if inset not in members]
    for inset in remaining:
        vertical, horizontal = _page_area_words(inset[0], width, height)
        if vertical and horizontal:
            area = f"{vertical}-{horizontal} corner"
        elif vertical:
            area = f"{vertical} center"
        else:
            area = f"{horizontal} side" if horizontal else "center"
        areas.append(f"{area} {describe(inset)}")
    return "; ".join(areas)


def _drawn_page_contours(numbered_panels: list[tuple[int, dict]], boundaries, width: int, height: int,
                         page_order: int) -> list[str]:
    """Name the slants a divided page really draws, one entry per shared line or own frame edge."""
    if normalize_choice(boundaries, PAGE_BOUNDARIES, "touching", "boundaries") == "touching":
        lines = [
            edge["line"] for edge in scene_pipeline._manga_shared_edges(
                [panel for _, panel in numbered_panels], width, height, page_order)
            if edge["line"]["requested_by"]
        ]
        slants = {min(line["panel_edges"]): line["slant_direction"] for line in lines}
        return [f"P{numbered_panels[index][0]} {edge} edge {slant_direction}"
                for (index, edge), slant_direction in slants.items()]
    return [
        f"P{number} {edge} edge {slant_direction}"
        for number, panel in numbered_panels
        if normalize_choice(panel.get("shape"), PANEL_SHAPE, "regular", "shape") in CONTOUR_SHAPE_PREFIXES
        for edge, slant_direction in scene_pipeline._manga_own_slanted_edges(panel, page_order).items()
    ]


def _describe_manga_page_layout(manga_page_record: dict) -> str:
    """Summarize one recorded page as a short line opening with its family.

    An in-flight page carries only its composition ID.
    """
    composition_id = manga_page_record.get("manga_composition_id")
    family = _manga_composition_family(composition_id)
    parts = [f"ID {composition_id}"] if composition_id is not None else []
    # ``comic_page`` keeps the model's raw plan, so every value read from it is type-checked here.
    descriptor = manga_page_record.get("descriptor")
    descriptor = descriptor if isinstance(descriptor, dict) else {}
    comic_page = descriptor.get("comic_page")
    comic_page = comic_page if isinstance(comic_page, dict) else {}
    image_size = descriptor.get("moss_image_size")
    image_size = image_size if isinstance(image_size, dict) else {}
    width, height = image_size.get("width"), image_size.get("height")
    has_canvas = isinstance(width, int) and isinstance(height, int) and min(width, height) >= 16
    panels = comic_page.get("panels")
    # A panel without a usable bbox is not drawn, so it is not described either.
    placed_panels = [
        (number, panel, bbox)
        for number, panel in enumerate(panels if has_canvas and isinstance(panels, list) else [], start=1)
        if isinstance(panel, dict)
        and (bbox := clamp_centered_bbox(panel.get("bbox"), width, height)) is not None
    ]
    if placed_panels:
        parts.append(f"{width}x{height}")
        page = comic_page.get("page")
        page = page if isinstance(page, dict) else {}
        flow_layered = str(page.get("flow") or "").strip().lower() == "layered"
        has_main_scene = False
        insets: list[tuple[list[int], str]] = []
        inset_shaped: list[tuple[list[int], str]] = []
        for _number, panel, bbox in placed_panels:
            shape = normalize_choice(panel.get("shape"), PANEL_SHAPE, "regular", "shape")
            full_canvas = bbox[2] - bbox[0] >= 0.9 * height and bbox[3] - bbox[1] >= 0.9 * width
            if not has_main_scene and full_canvas and (flow_layered or shape == "borderless"):
                has_main_scene = True
                continue
            distance = normalize_choice(
                panel.get("camera_distance"), PANEL_CAMERA_DISTANCE, "medium", "camera_distance",
            )
            insets.append((bbox, distance))
            if shape == "inset":
                inset_shaped.append((bbox, distance))
        # Over a full-canvas main scene every other panel floats.
        if not has_main_scene:
            insets = inset_shaped if flow_layered else []
        if insets:
            family = "layered"
            parts.append("insets: " + _describe_inset_areas(insets, width, height))
        elif len(placed_panels) > 1:
            family = "divided"
            contours = _drawn_page_contours(
                [(number, panel) for number, panel, _ in placed_panels], page.get("boundaries"), width, height,
                int(comic_page.get("page_order") or 0))
            parts.append(f"{len(placed_panels)} panels" + (f" ({', '.join(contours)})" if contours else ""))
        else:
            family = ""
            parts.append("single panel")
    if not parts:
        return ""
    return f"- {manga_page_record['anchor_segment']}: " + " | ".join([family, *parts] if family else parts)


def build_manga_page_history_blocks(
    manga_page_records: dict[int, dict] | None,
    *,
    toggles: dict,
    cut_indices: list[int] | tuple[int, ...] = (),
) -> list[str]:
    """Build the used-ID and recent-layout tail blocks from the reply's per-cut page records.

    ``cut_indices`` are the cuts being requested: their own records are ignored, and only
    earlier cuts count as recent pages. Leave it empty for KEYVIS, which follows every cut.
    """
    if not manga_page_records or not pipeline.is_manga_output_mode(toggles.get("illustration_output_mode")):
        return []
    others = {
        cut_index: record
        for cut_index, record in sorted(manga_page_records.items())
        if cut_index not in cut_indices
    }
    blocks: list[str] = []
    used_ids = sorted({
        int(record["manga_composition_id"])
        for record in others.values()
        if record.get("manga_composition_id") is not None
    })
    if toggles.get("manga_composition_hint_enabled") and used_ids:
        blocks.append(
            "# ALREADY USED MANGA COMPOSITION IDS IN THIS REPLY (DO NOT REUSE UNLESS THE CATALOG EXCEPTION APPLIES)\n"
            + json.dumps(used_ids)
        )
    if str(toggles.get("illustration_model_family") or "anima").strip().lower() == "moss":
        layouts = [
            layout
            for cut_index, record in others.items()
            if not cut_indices or cut_index < min(cut_indices)
            if (layout := _describe_manga_page_layout(record))
        ][-_RECENT_PAGE_LAYOUT_LIMIT:]
        if layouts:
            blocks.append(
                "# RECENT PAGE LAYOUTS IN THIS REPLY\n"
                "Input for the Scene-Fit Layout Check: if the last two or more pages share one family, choose the "
                "other family unless that would clearly damage this scene; otherwise only break ties with these lines. "
                "No area is forbidden.\n"
                + "\n".join(layouts)
            )
    return blocks


def build_simple_cut_messages(
    *,
    prompts: dict,
    toggles: dict,
    cut: dict,
    resolved_chars: list[str],
    new_npc_candidates: list[dict],
    prior_outfit_state: dict[str, dict[str, str]],
    visual_profiles: dict | None,
    registered_names: list[str],
    past_text: str = "",
    lb_extra_system_prompt: str = "",
    extra_reference: str = "",
    canvas_sizes: dict | None = None,
    provider: str = "comfy",
    name_tag_candidates: dict | None = None,
    manga_page_records: dict[int, dict] | None = None,
    include_outfit_zone: bool = False,
    segmented_override: str = "",
    session_registered_names: list[str] | None = None,
    baseline_moss_reference_names: list[str] | None = None,
    session_moss_reference_names: list[str] | None = None,
    profile_ids_by_name: dict[str, str] | None = None,
) -> tuple[list[dict], dict, dict[str, dict]]:
    """Build single-cut messages reusing existing DETAIL (and optional NPC / OUTFIT) prompts.

    Returns ``(messages, prepared_base_scene, visual_bases_by_name)``.
    """
    anchor = str(cut.get("anchor_segment") or f"C{int(cut.get('slot', 0)) + 1:03d}")
    slot = int(cut.get("slot", cut.get("cut_index", 0)))
    profiles_by_name, bases_by_name = _character_baselines_for_simple(
        resolved_chars, visual_profiles, extra_reference,
        profile_ids_by_name=profile_ids_by_name,
    )

    candidate_by_folded = {
        str(c.get("name") or "").casefold(): c for c in (new_npc_candidates or []) if isinstance(c, dict)
    }
    scene_characters: list[dict] = []
    for name in resolved_chars:
        char_entry: dict = {
            "name": name,
            "profile": profiles_by_name.get(name) or {},
        }
        cand = candidate_by_folded.get(name.casefold())
        if cand and not char_entry["profile"].get("id"):
            char_entry["candidate"] = {
                "name": cand["name"],
                "description": cand["description"],
            }
        if not include_outfit_zone:
            prior_char_state = prior_outfit_state.get(name)
            if isinstance(prior_char_state, dict) and prior_char_state:
                char_entry["state"] = deepcopy(prior_char_state)
        scene_characters.append(char_entry)

    # Build the segmented source block using the cut's anchor so existing DETAIL rules apply cleanly.
    override_text = (
        str(segmented_override or "").strip()
        or str(cut.get("accumulated_segmented") or "").strip()
    )
    if override_text:
        segmented = override_text
        source_context = override_text
    else:
        accumulated = str(cut.get("accumulated_text") or "").strip()
        delta = str(cut.get("delta_text") or "").strip()
        segmented = f"[{anchor}]\n{delta or accumulated or cut.get('moment') or ''}"
        source_context = segmented
        if accumulated and delta and accumulated != delta:
            earlier_in_turn = accumulated[: max(0, len(accumulated) - len(delta))].strip()
            if earlier_in_turn:
                segmented = f"[EARLIER_IN_CURRENT_REPLY]\n{earlier_in_turn}\n\n[{anchor}]\n{delta}"
                source_context = segmented

    base_scene: dict = {
        "anchor_segment": anchor,
        "slot": slot,
        "brief": str(cut.get("moment") or "").strip(),
        "characters": scene_characters,
        "source_context": source_context,
    }

    combined_system, scene_user_raw, flags = _build_simple_shared_prompt_prefix(
        prompts=prompts,
        toggles=toggles,
        base_scenes=[base_scene],
        slots=[slot],
        past_text=past_text,
        segmented=segmented,
        registered_names=registered_names,
        lb_extra_system_prompt=lb_extra_system_prompt,
        canvas_sizes=canvas_sizes,
        provider=provider,
        include_outfit_zone=include_outfit_zone,
        multi_cut=False,
        baseline_moss_reference_names=baseline_moss_reference_names,
    )
    moss = flags["moss"]
    npc_enabled = flags["npc_enabled"]
    user_scene_reminder = flags["user_scene_reminder"]
    nsfw_user_note = flags["nsfw_user_note"]
    include_npc_prompt = bool(new_npc_candidates) and npc_enabled
    omit_npc_note = ' Omit "npc" (no NEW_NPC_CANDIDATES supplied).' if (npc_enabled and not include_npc_prompt) else ""

    if include_outfit_zone and include_npc_prompt:
        return_tail = (
            "Return ONLY ONE valid JSON object with keys in exact order: "
            '{"outfit": {...}, "npc": {"characters": [...]}, "audit": "...", "scene": {...}}. '
            f'Use slot "{anchor}" inside "scene".{user_scene_reminder} No prose, no markdown fences, no <lb-xnai> wrapper.'
            + nsfw_user_note
        )
    elif include_outfit_zone:
        return_tail = (
            "Return ONLY ONE valid JSON object with keys in exact order: "
            '{"outfit": {...}, "audit": "...", "scene": {...}}.'
            f'{omit_npc_note} Use slot "{anchor}" inside "scene".{user_scene_reminder} No prose, no markdown fences, no <lb-xnai> wrapper.'
            + nsfw_user_note
        )
    elif include_npc_prompt:
        return_tail = (
            'Return ONLY ONE valid JSON object: {"npc": {"characters": [...]}, "audit": "...", "scene": {...}}. '
            f'Use slot "{anchor}" inside "scene".{user_scene_reminder} No prose, no markdown fences, no <lb-xnai> wrapper.'
            + nsfw_user_note
        )
    else:
        return_tail = (
            'Return ONLY ONE valid JSON object: {"audit": "...", "scene": {...}}.'
            f'{omit_npc_note} Use slot "{anchor}" inside "scene".{user_scene_reminder} No prose, no markdown fences, no <lb-xnai> wrapper.'
            + nsfw_user_note
        )
    return_tail += _SIMPLE_SELF_CHECK_TAIL

    # Build user content with static/append-only blocks first (inside scene_user_body)
    # and per-cut dynamic blocks at the tail so prefix caches hit across cuts.
    scene_user_body = prompt_sub(_DETAIL_USER_TAIL_RE, "", scene_user_raw).strip()
    outfit_header = (
        "# ZONE 1: PRIOR_OUTFIT_STATE (ACTIVE OVERRIDES ONLY; OMITTED = SELECTED PROFILE DEFAULT; SUPERSEDED BY CURRENT NARRATIVE, EXCEPT HAIR COLOR: FOLLOW HAIR AND EYE COLOR AUTHORITY)\n"
        if include_outfit_zone
        else "# CONFIRMED_OUTFIT_STATE (ACTIVE OVERRIDES ONLY; OMITTED = SELECTED PROFILE DEFAULT)\n"
    )
    outfit_var_label = "이전 컷·턴 복장·헤어 오버라이드" if include_outfit_zone else "현재 확정 복장·헤어 오버라이드"
    additional_profiles_block, extra_bases = _build_additional_active_profiles_block(
        primary_names=resolved_chars,
        prior_outfit_state=prior_outfit_state,
        moment_texts=[str(cut.get("moment") or "")],
        registered_names=registered_names,
        visual_profiles=visual_profiles,
        extra_reference=extra_reference,
        profile_ids_by_name=profile_ids_by_name,
        context_texts=[str(cut.get("delta_text") or "")],
    )
    for extra_name, extra_base in extra_bases.items():
        bases_by_name.setdefault(extra_name, extra_base)
    extra_user_blocks: list = [
        *_build_session_delta_user_blocks(
            registered_names=registered_names,
            session_registered_names=session_registered_names,
            baseline_moss_reference_names=baseline_moss_reference_names,
            session_moss_reference_names=session_moss_reference_names,
            moss=moss,
            toggles=toggles,
        ),
        *([additional_profiles_block] if additional_profiles_block else []),
        outfit_header
        + variable(json.dumps(prior_outfit_state or {}, ensure_ascii=False), outfit_var_label),
        "# CUT MARKER METADATA\n"
        + variable(json.dumps({
            "cut_index": slot,
            "anchor_segment": anchor,
            "chars": resolved_chars,
            "moment": str(cut.get("moment") or ""),
        }, ensure_ascii=False), "현재 컷 마커"),
    ]
    if include_npc_prompt:
        extra_user_blocks.append(
            "# NEW_NPC_CANDIDATES\n"
            + variable(json.dumps(new_npc_candidates, ensure_ascii=False), "신규 미등록 NPC 후보")
            + "\n\n# GENDER DROPDOWN VALUES\n"
            + json.dumps(illustration_npc.NPC_GENDER_TAGS)
        )
        if name_tag_candidates:
            extra_user_blocks.append(
                "# NAME TAG CANDIDATES BY NPC\n"
                + variable(json.dumps(name_tag_candidates, ensure_ascii=False), "NPC별 단부루 이름 태그 후보")
            )
    elif name_tag_candidates:
        extra_user_blocks.append(
            "# NAME TAG CANDIDATES BY CHARACTER (SCENE HINT ONLY)\n"
            + variable(json.dumps(name_tag_candidates, ensure_ascii=False), "캐릭터별 단부루 이름 태그 후보")
        )
    extra_user_blocks.extend(build_manga_page_history_blocks(
        manga_page_records,
        toggles=toggles,
        cut_indices=[int(cut.get("cut_index", cut.get("slot", 0)))],
    ))

    final_user = prompt_join(
        "\n\n",
        (scene_user_body, *extra_user_blocks, return_tail),
    )

    messages = pipeline._normalize_messages([
        {"role": "system", "content": combined_system},
        {"role": "user", "content": final_user},
    ])
    return messages, base_scene, bases_by_name


def build_simple_cut_batch_messages(
    *,
    prompts: dict,
    toggles: dict,
    cuts: list[dict],
    resolved_chars_by_cut: dict[int, list[str]],
    new_npc_candidates: list[dict],
    prior_outfit_state: dict[str, dict[str, str]],
    confirmed_outfit_by_cut: dict[int, dict[str, dict[str, str]]] | None = None,
    visual_profiles: dict | None,
    registered_names: list[str],
    past_text: str = "",
    lb_extra_system_prompt: str = "",
    extra_reference: str = "",
    canvas_sizes: dict | None = None,
    provider: str = "comfy",
    name_tag_candidates: dict | None = None,
    manga_page_records: dict[int, dict] | None = None,
    include_outfit_zone: bool = False,
    segmented_override: str = "",
    session_registered_names: list[str] | None = None,
    baseline_moss_reference_names: list[str] | None = None,
    session_moss_reference_names: list[str] | None = None,
    force_multi_cut: bool = False,
    profile_ids_by_cut: dict[int, dict[str, str]] | None = None,
    profile_ids_by_name: dict[str, str] | None = None,
) -> tuple[list[dict], list[dict], dict[int, dict[str, dict]]]:
    """Build single- or multi-cut SIMPLE-CUT messages reusing existing DETAIL/NPC/OUTFIT prompts.

    Returns ``(messages, base_scenes, visual_bases_by_cut)``.
    """
    ordered = sorted(
        [c for c in (cuts or ()) if isinstance(c, dict)],
        key=lambda c: int(c.get("cut_index", c.get("slot", 0))),
    )
    if not ordered:
        raise ValueError("SIMPLE-CUT 배치가 비어 있습니다")
    if len(ordered) == 1 and not force_multi_cut:
        only = ordered[0]
        cidx = int(only.get("cut_index", only.get("slot", 0)))
        cut_outfit = (
            (confirmed_outfit_by_cut or {}).get(cidx, prior_outfit_state)
            if not include_outfit_zone
            else prior_outfit_state
        )
        single_pids = {**(profile_ids_by_name or {}), **((profile_ids_by_cut or {}).get(cidx) or {})}
        msgs, base_scene, bases_by_name = build_simple_cut_messages(
            prompts=prompts,
            toggles=toggles,
            cut=only,
            resolved_chars=list(resolved_chars_by_cut.get(cidx) or []),
            new_npc_candidates=new_npc_candidates,
            prior_outfit_state=cut_outfit or {},
            visual_profiles=visual_profiles,
            registered_names=registered_names,
            past_text=past_text,
            lb_extra_system_prompt=lb_extra_system_prompt,
            extra_reference=extra_reference,
            canvas_sizes=canvas_sizes,
            provider=provider,
            name_tag_candidates=name_tag_candidates,
            manga_page_records=manga_page_records,
            include_outfit_zone=include_outfit_zone,
            segmented_override=segmented_override,
            session_registered_names=session_registered_names,
            baseline_moss_reference_names=baseline_moss_reference_names,
            session_moss_reference_names=session_moss_reference_names,
            profile_ids_by_name=single_pids or None,
        )
        return msgs, [base_scene], {cidx: bases_by_name}

    all_batch_chars = list(dict.fromkeys([
        name
        for cut in ordered
        for name in (resolved_chars_by_cut.get(int(cut.get("cut_index", cut.get("slot", 0)))) or [])
        if str(name or "").strip()
    ]))
    merged_batch_pids: dict[str, str] = dict(profile_ids_by_name or {})
    for cut in ordered:
        cidx_pid = int(cut.get("cut_index", cut.get("slot", 0)))
        for char_name, pid in ((profile_ids_by_cut or {}).get(cidx_pid) or {}).items():
            if str(pid or "").strip():
                merged_batch_pids[char_name] = str(pid).strip()
    candidate_by_folded = {
        str(c.get("name") or "").casefold(): c for c in (new_npc_candidates or []) if isinstance(c, dict)
    }

    segmented = str(segmented_override or "").strip() or _build_simple_batch_segmented(ordered)
    base_scenes: list[dict] = []
    visual_bases_by_cut: dict[int, dict[str, dict]] = {}
    anchors: list[str] = []
    slots: list[int] = []
    cuts_meta: list[dict] = []
    confirmed_outfit_summary: dict[str, dict[str, dict[str, str]]] = {}

    for cut in ordered:
        cidx = int(cut.get("cut_index", cut.get("slot", 0)))
        slot = int(cut.get("slot", cidx))
        anchor = str(cut.get("anchor_segment") or f"C{slot + 1:03d}")
        chars = list(resolved_chars_by_cut.get(cidx) or [])
        cut_pids = {**(profile_ids_by_name or {}), **((profile_ids_by_cut or {}).get(cidx) or {})}
        cut_profiles_by_name, cut_bases_by_name = _character_baselines_for_simple(
            chars, visual_profiles, extra_reference,
            profile_ids_by_name=cut_pids or None,
        )
        cut_confirmed = (confirmed_outfit_by_cut or {}).get(cidx) or prior_outfit_state or {}
        scene_characters: list[dict] = []
        cut_bases: dict[str, dict] = {}
        for name in chars:
            if name in cut_bases_by_name:
                cut_bases[name] = cut_bases_by_name[name]
            char_entry: dict = {
                "name": name,
                "profile": deepcopy(cut_profiles_by_name.get(name) or {}),
            }
            cand = candidate_by_folded.get(name.casefold())
            if cand and not char_entry["profile"].get("id"):
                char_entry["candidate"] = {
                    "name": cand["name"],
                    "description": cand["description"],
                }
            if not include_outfit_zone:
                char_state = cut_confirmed.get(name)
                if isinstance(char_state, dict) and char_state:
                    char_entry["state"] = deepcopy(char_state)
            scene_characters.append(char_entry)
        visual_bases_by_cut[cidx] = cut_bases
        base_scenes.append({
            "anchor_segment": anchor,
            "slot": slot,
            "cut_index": cidx,
            "brief": str(cut.get("moment") or "").strip(),
            "characters": scene_characters,
            "source_context": segmented,
        })
        anchors.append(anchor)
        slots.append(slot)
        cuts_meta.append({
            "cut_index": slot,
            "anchor_segment": anchor,
            "chars": chars,
            "moment": str(cut.get("moment") or ""),
        })
        if not include_outfit_zone and cut_confirmed:
            confirmed_outfit_summary[anchor] = {
                name: cut_confirmed[name]
                for name in chars
                if isinstance(cut_confirmed.get(name), dict) and cut_confirmed[name]
            }

    combined_system, scene_user_raw, flags = _build_simple_shared_prompt_prefix(
        prompts=prompts,
        toggles=toggles,
        base_scenes=base_scenes,
        slots=slots,
        past_text=past_text,
        segmented=segmented,
        registered_names=registered_names,
        lb_extra_system_prompt=lb_extra_system_prompt,
        canvas_sizes=canvas_sizes,
        provider=provider,
        include_outfit_zone=include_outfit_zone,
        multi_cut=True,
        baseline_moss_reference_names=baseline_moss_reference_names,
    )
    moss = flags["moss"]
    npc_enabled = flags["npc_enabled"]
    user_scene_reminder = flags["user_scene_reminder"]
    nsfw_user_note = flags["nsfw_user_note"]
    include_npc_prompt = bool(new_npc_candidates) and npc_enabled
    omit_npc_note = ' Omit "npc" (no NEW_NPC_CANDIDATES supplied).' if (npc_enabled and not include_npc_prompt) else ""
    anchors_json = json.dumps(anchors, ensure_ascii=False)
    count_str = str(len(ordered))
    scene_noun = "scene" if len(ordered) == 1 else "scenes"

    if include_outfit_zone and include_npc_prompt:
        return_tail = (
            "Return ONLY ONE valid JSON object with keys in exact order: "
            '{"outfit": {...}, "npc": {"characters": [...]}, "audit": "...", "scenes": [...]}. '
            f'Emit EXACTLY {count_str} {scene_noun} in "scenes" matching these anchors in order: {anchors_json}.'
            f"{user_scene_reminder} No prose, no markdown fences, no <lb-xnai> wrapper."
            + nsfw_user_note
        )
    elif include_outfit_zone:
        return_tail = (
            "Return ONLY ONE valid JSON object with keys in exact order: "
            '{"outfit": {...}, "audit": "...", "scenes": [...]}.'
            f'{omit_npc_note} Emit EXACTLY {count_str} {scene_noun} in "scenes" matching these anchors in order: {anchors_json}.'
            f"{user_scene_reminder} No prose, no markdown fences, no <lb-xnai> wrapper."
            + nsfw_user_note
        )
    elif include_npc_prompt:
        return_tail = (
            'Return ONLY ONE valid JSON object: {"npc": {"characters": [...]}, "audit": "...", "scenes": [...]}. '
            f'Emit EXACTLY {count_str} {scene_noun} in "scenes" matching these anchors in order: {anchors_json}.'
            f"{user_scene_reminder} No prose, no markdown fences, no <lb-xnai> wrapper."
            + nsfw_user_note
        )
    else:
        return_tail = (
            'Return ONLY ONE valid JSON object: {"audit": "...", "scenes": [...]}.'
            f'{omit_npc_note} Emit EXACTLY {count_str} {scene_noun} in "scenes" matching these anchors in order: {anchors_json}.'
            f"{user_scene_reminder} No prose, no markdown fences, no <lb-xnai> wrapper."
            + nsfw_user_note
        )
    if flags.get("moss_manga") and len(ordered) > 1:
        return_tail += (
            " Keep full visual directing, expressive acting, and roomy 2-3 panel scene-fit layouts "
            "across every page through the final anchor—do not rush or shorten later pages."
        )
    return_tail += _SIMPLE_SELF_CHECK_TAIL

    scene_user_body = prompt_sub(_DETAIL_USER_TAIL_RE, "", scene_user_raw).strip()
    if include_outfit_zone:
        outfit_block = (
            "# ZONE 1: PRIOR_OUTFIT_STATE (ACTIVE OVERRIDES ONLY; OMITTED = SELECTED PROFILE DEFAULT; SUPERSEDED BY CURRENT NARRATIVE, EXCEPT HAIR COLOR: FOLLOW HAIR AND EYE COLOR AUTHORITY)\n"
            + variable(json.dumps(prior_outfit_state or {}, ensure_ascii=False), "이전 배치·턴 복장·헤어 오버라이드")
        )
    else:
        outfit_block = (
            "# CONFIRMED_OUTFIT_STATE BY CUT (ACTIVE OVERRIDES ONLY; OMITTED = SELECTED PROFILE DEFAULT)\n"
            + variable(
                json.dumps(confirmed_outfit_summary or prior_outfit_state or {}, ensure_ascii=False),
                "컷별 확정 복장·헤어 오버라이드",
            )
        )
    additional_profiles_block, extra_bases = _build_additional_active_profiles_block(
        primary_names=all_batch_chars,
        prior_outfit_state=prior_outfit_state,
        moment_texts=[str(cut.get("moment") or "") for cut in ordered],
        registered_names=registered_names,
        visual_profiles=visual_profiles,
        extra_reference=extra_reference,
        profile_ids_by_name=merged_batch_pids or None,
        context_texts=[str(cut.get("delta_text") or "") for cut in ordered],
    )
    for cut_bases in visual_bases_by_cut.values():
        for extra_name, extra_base in extra_bases.items():
            cut_bases.setdefault(extra_name, extra_base)
    extra_user_blocks: list = [
        *_build_session_delta_user_blocks(
            registered_names=registered_names,
            session_registered_names=session_registered_names,
            baseline_moss_reference_names=baseline_moss_reference_names,
            session_moss_reference_names=session_moss_reference_names,
            moss=moss,
            toggles=toggles,
        ),
        *([additional_profiles_block] if additional_profiles_block else []),
        outfit_block,
        "# CUT MARKERS METADATA (IN ORDER)\n"
        + variable(json.dumps(cuts_meta, ensure_ascii=False), "현재 배치 컷 마커 목록"),
    ]
    if include_npc_prompt:
        extra_user_blocks.append(
            "# NEW_NPC_CANDIDATES\n"
            + variable(json.dumps(new_npc_candidates, ensure_ascii=False), "신규 미등록 NPC 후보")
            + "\n\n# GENDER DROPDOWN VALUES\n"
            + json.dumps(illustration_npc.NPC_GENDER_TAGS)
        )
        if name_tag_candidates:
            extra_user_blocks.append(
                "# NAME TAG CANDIDATES BY NPC\n"
                + variable(json.dumps(name_tag_candidates, ensure_ascii=False), "NPC별 단부루 이름 태그 후보")
            )
    elif name_tag_candidates:
        extra_user_blocks.append(
            "# NAME TAG CANDIDATES BY CHARACTER (SCENE HINT ONLY)\n"
            + variable(json.dumps(name_tag_candidates, ensure_ascii=False), "캐릭터별 단부루 이름 태그 후보")
        )
    extra_user_blocks.extend(build_manga_page_history_blocks(
        manga_page_records,
        toggles=toggles,
        cut_indices=[int(cut.get("cut_index", cut.get("slot", 0))) for cut in ordered],
    ))

    final_user = prompt_join(
        "\n\n",
        (scene_user_body, *extra_user_blocks, return_tail),
    )

    messages = pipeline._normalize_messages([
        {"role": "system", "content": combined_system},
        {"role": "user", "content": final_user},
    ])
    return messages, base_scenes, visual_bases_by_cut


def build_simple_keyvis_messages(
    *,
    prompts: dict,
    toggles: dict,
    keyvis_messages: list[dict],
    prior_status: dict | None,
    registered_names: list[str],
    past_text: str,
    segmented: str,
    lb_extra_system_prompt: str = "",
    canvas_sizes: dict | None = None,
    provider: str = "comfy",
    manga_page_records: dict[int, dict] | None = None,
    include_outfit_zone: bool = False,
    multi_cut: bool = False,
    session_registered_names: list[str] | None = None,
    baseline_moss_reference_names: list[str] | None = None,
    session_moss_reference_names: list[str] | None = None,
) -> list[dict]:
    """Build Simple Mode CALL2-KEYVIS messages sharing the exact SIMPLE-CUT system & user prefix.

    Reuses ``_build_simple_shared_prompt_prefix`` so ``messages[0]`` and the user prefix through
    the last SIMPLE-CUT's accumulated ``[C001]..[C00N]`` segments match byte-for-byte, placing all
    KEYVIS-specific rules, authoritative profiles, confirmed outfits, and output specs in the tail.
    """
    placeholder_scenes = [{"anchor_segment": "C001", "slot": 0, "characters": []}]
    combined_system, scene_user_raw, flags = _build_simple_shared_prompt_prefix(
        prompts=prompts,
        toggles=toggles,
        base_scenes=placeholder_scenes,
        slots=[0],
        past_text=past_text,
        segmented=segmented,
        registered_names=registered_names,
        lb_extra_system_prompt=lb_extra_system_prompt,
        canvas_sizes=canvas_sizes,
        provider=provider,
        include_outfit_zone=include_outfit_zone,
        multi_cut=multi_cut,
        baseline_moss_reference_names=baseline_moss_reference_names,
    )
    manga = flags["manga"]
    moss = flags["moss"]
    moss_manga = flags["moss_manga"]
    natural = flags["natural"]
    mask_inline = flags["mask_inline"]
    composition_hints = flags["composition_hints"]
    dialogue_enabled = flags["dialogue_enabled"]
    speak_language = flags["speak_language"]
    nsfw_user_note = flags["nsfw_user_note"]
    kv_omit_fields = 'Omit "outfit", "npc", "scenes", and "dialogue". ' if dialogue_enabled else 'Omit "outfit", "npc", and "scenes". '

    # Keep ONLY the static/append-only prefix ending right after FULL CURRENT SOURCE SEGMENTS.
    prepared_marker = "\n\n# ONLY THIS BATCH'S PREPARED SCENES"
    marker_idx = scene_user_raw.find(prepared_marker)
    if marker_idx != -1:
        scene_user_prefix = scene_user_raw[:marker_idx].strip()
    else:
        scene_user_prefix = prompt_sub(_DETAIL_USER_TAIL_RE, "", scene_user_raw).strip()

    raw_kv_system = str((keyvis_messages[0] or {}).get("content") or "") if keyvis_messages else ""
    kv_policy = prompt_sub(_OUTPUT_FORMAT_SECTION_RE, "", raw_kv_system).strip()
    if moss and not manga:
        kv_policy = prompt_builders.moss_instruction_fields(kv_policy, natural=natural)
    kv_policy = prompt_builders._deduplicate_system_paragraphs(combined_system, kv_policy).strip()

    authoritative_profiles_block = ""
    for msg in (keyvis_messages or [])[1:]:
        content = msg.get("content") or ""
        first_line = str(content).strip().splitlines()[0].strip() if str(content).strip() else ""
        if first_line == "# AUTHORITATIVE FIXED APPEARANCE BY STORY INSTANT":
            authoritative_profiles_block = content
            break

    llm_image_size = bool(not manga and is_llm_image_size_enabled(canvas_sizes))
    keyvis_canvas = {
        profile: [int(canvas_sizes[profile][0]), int(canvas_sizes[profile][1])]
        for profile in ("solo", "group")
        if canvas_sizes and canvas_sizes.get(profile)
    }

    if moss_manga:
        kv_output_block = (
            "# KEY VISUAL OUTPUT\n"
            "Include slot -1 in the scenes array: one representative MANGA PAGE summarizing the entire CURRENT section. "
            "It uses the exact SCENE OBJECT FIELDS above; do not add a separate keyvis field. "
            "Follow the KEY VISUAL-specific section coverage and panel-count guidance above. "
            "Choose image_size from these page_size_options (already scaled):\n"
            + variable(
                json.dumps(
                    {"page_size_options": prompt_builders.manga_page_size_options(canvas_sizes)},
                    ensure_ascii=False,
                ),
                "KEYVIS 만화 페이지 크기",
            )
        )
        comp_note = (
            ' Include "summary" as an integer composition ID not in ALREADY USED MANGA COMPOSITION IDS unless the catalog exception applies.'
            if composition_hints else ""
        )
        return_tail = (
            'Return ONLY ONE valid raw JSON object: {"audit": "...", "scenes": [{...}]} containing EXACTLY ONE Key Visual manga page '
            'with "slot": -1. Omit "outfit" and "npc". '
            'Choose image_size as {"width": W, "height": H} from page_size_options; include integer [y0,x0,y1,x1] '
            'bbox on EVERY panel in panels[] (NO bbox on actors, cross_panel_actors, objects, or dialogue); close "page": {...} with "}" '
            'before "panels": [...] directly under the scene object, and keep dialogue[] inside each panel.'
            + comp_note
            + f" Write all captions and instructions in English; ONLY dialogue[].text uses the dialogue output language: {speak_language}. "
            "No prose, no markdown fences, no <lb-xnai> wrapper."
            + nsfw_user_note
        )
    elif moss:
        kv_output_block = (
            "# KEY VISUAL OUTPUT\n"
            'Return {"keyvis": {...}} using the ordinary single-image MOSS layout fields: image_size, '
            "summary {caption}, items (character items and standalone independent object items use {label, name, caption} "
            "with NO bbox; omit character-bound held weapons/tools/garments as separate objects; emit bbox, "
            'bbox_coord_space "abs_centralized", and bbox_format "yxyx" ONLY for a framed inset). '
            + (
                'Choose keyvis image_size as {"width": W, "height": H} from IMAGE SIZE OPTIONS above to best fit the Key Visual composition and cast.'
                if llm_image_size else
                "Choose keyvis image_size from the supplied key visual canvases (use group when depicting "
                "two or more people, otherwise solo):\n"
                + variable(
                    json.dumps(keyvis_canvas or {"solo": [1024, 1024], "group": [1024, 1024]}, ensure_ascii=False),
                    "KEYVIS 캔버스 크기 (solo/group)",
                )
            )
        )
        return_tail = (
            'Return ONLY ONE valid raw JSON object: {"audit": "...", "keyvis": {...}}. '
            + kv_omit_fields
            + ('Choose image_size as {"width": W, "height": H} from IMAGE SIZE OPTIONS above. ' if llm_image_size else "")
            + 'Close "summary": {"caption": "..."} before "items": [...], and omit "bbox" on "character" and standalone "object" items. '
            "No prose, no markdown fences, no <lb-xnai> wrapper."
            + nsfw_user_note
        )
    elif mask_inline:
        ex_w, ex_h = default_llm_image_size(canvas_sizes, character_count=1) if llm_image_size else (1024, 1024)
        size_field = f'"image_size": {{"width": {ex_w}, "height": {ex_h}}}, ' if llm_image_size else ""
        kv_output_block = (
            "# KEY VISUAL OUTPUT\n"
            f'Return {{"keyvis": {{{size_field}"background_prompt": "...", "composition_prompt": "...", '
            '"regions": [{"name": "...", "character_prompt": "...", "ref": "body"|"face", '
            '"x": number, "y": number, "width": number, "height": number}]}}.\n'
            + (
                "Choose keyvis image_size from IMAGE SIZE OPTIONS above before computing region coordinates, and normalize regions against it."
                if llm_image_size else (
                    "Available canvases:\n"
                    + variable(json.dumps(keyvis_canvas, ensure_ascii=False), "KEYVIS 캔버스 크기 (solo/group)")
                    if keyvis_canvas else ""
                )
            )
        ).strip()
        return_tail = (
            'Return ONLY ONE valid raw JSON object: {"audit": "...", "keyvis": {...}}. '
            + kv_omit_fields
            + ('Choose image_size as {"width": W, "height": H} from IMAGE SIZE OPTIONS above. ' if llm_image_size else "")
            + "No prose, no markdown fences, no <lb-xnai> wrapper."
            + nsfw_user_note
        )
    else:
        ex_w, ex_h = default_llm_image_size(canvas_sizes, character_count=1) if llm_image_size else (1024, 1024)
        size_field = f'"image_size": {{"width": {ex_w}, "height": {ex_h}}}, ' if llm_image_size else ""
        kv_output_block = (
            "# KEY VISUAL OUTPUT\n"
            f'Return {{"keyvis": {{{size_field}"camera": "...", "characters": [{{"name": "...", "positive": "...", '
            '"position": "...", "outfit_state": {"body_state": "...", "worn": [...], "removed": [...]}}], '
            '"scene": "...", "supplement": "..."}}.'
            + (" Choose keyvis image_size from IMAGE SIZE OPTIONS above." if llm_image_size else "")
        )
        return_tail = (
            'Return ONLY ONE valid raw JSON object: {"audit": "...", "keyvis": {...}}. '
            + kv_omit_fields
            + ('Choose image_size as {"width": W, "height": H} from IMAGE SIZE OPTIONS above. ' if llm_image_size else "")
            + "No prose, no markdown fences, no <lb-xnai> wrapper."
            + nsfw_user_note
        )
    return_tail += _SIMPLE_SELF_CHECK_TAIL

    tail_blocks: list = [
        *_build_session_delta_user_blocks(
            registered_names=registered_names,
            session_registered_names=session_registered_names,
            baseline_moss_reference_names=baseline_moss_reference_names,
            session_moss_reference_names=session_moss_reference_names,
            moss=moss,
            toggles=toggles,
        ),
        "# KEY VISUAL TASK\nThis call generates ONLY the Key Visual (slot -1) summarizing the entire CURRENT section above.",
    ]
    if kv_policy:
        tail_blocks.append("# KEY VISUAL RULES (SLOT -1)\n" + kv_policy)
    if authoritative_profiles_block:
        tail_blocks.append(authoritative_profiles_block)
    if prior_status:
        tail_blocks.append(
            "# PREVIOUS SAVED OUTFIT (BEFORE CURRENT; APPLY SOURCE CHANGES)\n"
            + variable(json.dumps(prior_status, ensure_ascii=False), "이전 저장 복장")
        )
    tail_blocks.append(kv_output_block)
    if moss_manga:
        tail_blocks.extend(build_manga_page_history_blocks(manga_page_records, toggles=toggles))

    final_user = prompt_join(
        "\n\n",
        (scene_user_prefix, *tail_blocks, return_tail),
    )
    return pipeline._normalize_messages([
        {"role": "system", "content": combined_system},
        {"role": "user", "content": final_user},
    ])


_STRAY_PAGE_CLOSE_QUOTE_RE = re.compile(
    r'"(\s*\}\s*,\s*)(?="(?:panels|cross_panel_actors|items|dialogue)"\s*:)'
)
_BOUNDARY_SIBLING_KEYS = {
    "page": frozenset({"panels", "cross_panel_actors"}),
    "summary": frozenset({"items", "bbox_coord_space", "bbox_format", "dialogue"}),
}


def _pop_trailing_comma(out: list[str]) -> bool:
    """Remove a trailing JSON comma (and following whitespace) from ``out`` in-place."""
    idx = len(out) - 1
    while idx >= 0 and out[idx].isspace():
        idx -= 1
    if idx >= 0 and out[idx] == ",":
        del out[idx:]
        return True
    return False


def _repair_simple_cut_page_boundary(text: str) -> str:
    """Repair unambiguous missing-``}`` boundaries in MOSS manga (``page``→``panels``) and single-cut (``summary``→``items``) JSON.

    Uses a string-aware JSON container tracker (never editing text inside string literals
    and never inventing closing delimiters for truncated output) to fix:
      1. Missing ``}`` closing ``"page": {...}`` right before ``,"panels":`` or ``,"cross_panel_actors":``
      2. Missing ``}`` closing ``"summary": {...}`` right before ``,"items":`` (or ``bbox_coord_space``/``bbox_format``)
      3. Stray opening quote ``,"},"panels":`` / ``,"},"items":`` emitted right at that closing boundary.
    """
    source = str(text or "")
    has_page_pair = ('"page"' in source) and ('"panels"' in source or '"cross_panel_actors"' in source)
    has_summary_pair = ('"summary"' in source) and ('"items"' in source)
    if not source or (not has_page_pair and not has_summary_pair):
        return source
    out: list[str] = []
    stack: list[dict] = []
    decoder = json.JSONDecoder()
    n = len(source)
    i = 0
    changed = False
    while i < n:
        ch = source[i]
        if ch in " \t\r\n":
            out.append(ch)
            i += 1
            continue
        top = stack[-1] if stack else None
        if ch == '"':
            if (
                top
                and top["kind"] == "{"
                and top["owner_key"] in _BOUNDARY_SIBLING_KEYS
                and top["expect"] == "key"
            ):
                stray_match = _STRAY_PAGE_CLOSE_QUOTE_RE.match(source, i)
                if stray_match and _pop_trailing_comma(out):
                    out.append(stray_match.group(1))
                    stack.pop()
                    if stack:
                        stack[-1]["expect"] = "key"
                    i = stray_match.end()
                    changed = True
                    continue
            try:
                decoded, next_i = decoder.raw_decode(source, i)
            except json.JSONDecodeError:
                out.append(source[i:])
                break
            expected_siblings = _BOUNDARY_SIBLING_KEYS.get(top["owner_key"]) if (top and top["kind"] == "{" and top["expect"] == "key") else None
            if (
                isinstance(decoded, str)
                and expected_siblings
                and decoded in expected_siblings
            ):
                colon_pos = next_i
                while colon_pos < n and source[colon_pos] in " \t\r\n":
                    colon_pos += 1
                if colon_pos < n and source[colon_pos] == ":" and _pop_trailing_comma(out):
                    out.append("},")
                    stack.pop()
                    top = stack[-1] if stack else None
                    if top:
                        top["expect"] = "key"
                    changed = True
            out.append(source[i:next_i])
            if top and top["kind"] == "{" and top["expect"] == "key" and isinstance(decoded, str):
                top["last_key"] = decoded
                top["expect"] = "colon"
            elif top:
                top["expect"] = "comma"
            i = next_i
            continue
        if ch == "{":
            owner = top["last_key"] if (top and top["kind"] == "{" and top["expect"] == "value") else None
            stack.append({"kind": "{", "owner_key": owner, "last_key": None, "expect": "key"})
            out.append(ch)
            i += 1
            continue
        if ch == "[":
            stack.append({"kind": "[", "owner_key": None, "last_key": None, "expect": "value"})
            out.append(ch)
            i += 1
            continue
        if ch == "}" or ch == "]":
            expected_open = "{" if ch == "}" else "["
            if stack and stack[-1]["kind"] == expected_open:
                stack.pop()
                if stack:
                    stack[-1]["expect"] = "comma"
            out.append(ch)
            i += 1
            continue
        if ch == ":":
            if top and top["kind"] == "{":
                top["expect"] = "value"
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            if top:
                top["expect"] = "key" if top["kind"] == "{" else "value"
            out.append(ch)
            i += 1
            continue
        # Primitive token (number, true, false, null)
        j = i
        while j < n and source[j] not in ' \t\r\n,}]":':
            j += 1
        out.append(source[i:j])
        if top:
            top["expect"] = "comma"
        i = j
    return "".join(out) if changed else source


def _decode_simple_cut_json_object(
    response_text: str,
    *,
    allow_partial: bool = True,
) -> dict | None:
    """Decode SIMPLE-CUT JSON, falling back to narrow ``page``-boundary repair when needed."""
    raw = pipeline._json_object_from_text(response_text, allow_partial=allow_partial)
    if isinstance(raw, dict):
        return raw
    repaired = _repair_simple_cut_page_boundary(response_text)
    if repaired != response_text:
        raw = pipeline._json_object_from_text(repaired, allow_partial=allow_partial)
        if isinstance(raw, dict):
            print("[ILLUST_SIMPLE:PARSE] page/panels 경계 닫는 괄호 누락 자동 복구 성공")
            return raw
    return None


_DIALOGUE_THOUGHT_TYPES = frozenset({
    "thought", "monologue", "inner_thought", "inner thought", "internal", "thinking",
})
_DIALOGUE_OUTER_SPEECH_QUOTES = (
    ('"', '"'),
    ("“", "”"),
    ("«", "»"),
    ("「", "」"),
    ("『", "』"),
)


def _strip_single_outer_dialogue_wrapper(body: str, kind: str) -> str:
    """Strip one accidental enclosing speech quote pair or thought parenthesis pair."""
    cleaned = str(body or "").strip()
    if len(cleaned) < 2:
        return cleaned
    if kind == "thought":
        if cleaned.startswith("(") and cleaned.endswith(")"):
            inner = cleaned[1:-1].strip()
            if inner and "(" not in inner and ")" not in inner:
                return inner
        if cleaned.startswith("（") and cleaned.endswith("）"):
            inner = cleaned[1:-1].strip()
            if inner and "（" not in inner and "）" not in inner:
                return inner
        return cleaned
    for left, right in _DIALOGUE_OUTER_SPEECH_QUOTES:
        if cleaned.startswith(left) and cleaned.endswith(right):
            inner = cleaned[len(left) : -len(right)].strip()
            if inner and left not in inner and right not in inner:
                return inner
    return cleaned


def _parse_simple_cut_dialogue(
    raw_dialogue: object,
    *,
    slot: int,
    toggles: dict,
    valid_names: list[str] | set[str] | None = None,
    anchor: str = "",
    fallback_speaker: str = "",
) -> str:
    """Normalize and sanitize inline SimpleCut ``dialogue`` into a ``[SPEAK]`` string.

    Reuses the existing CALL3 normalization, roster-leak filtering, emotion placement,
    and speak parser so SimpleCut produces the exact ``descriptor["speak"]`` contract
    consumed by ``build_raw_prompt`` and ``compose_subtitle``.
    """
    if pipeline.is_manga_output_mode(toggles.get("illustration_output_mode")):
        return ""
    if not toggles.get("speak_enabled"):
        return ""
    if raw_dialogue is None:
        print(
            f"[ILLUST_SIMPLE:DIALOGUE] dialogue 필드 생략(무대사 처리): "
            f"slot={slot}, anchor={anchor!r}"
        )
        return ""

    call3_mode = str(toggles.get("call3_prompt_mode") or "subtitle").strip().lower()
    raw_entries: list | None = None
    legacy_lines: list[str] = []

    if isinstance(raw_dialogue, dict):
        if isinstance(raw_dialogue.get("entries"), list):
            raw_entries = raw_dialogue["entries"]
        elif isinstance(raw_dialogue.get("dialogue"), list):
            raw_entries = raw_dialogue["dialogue"]
        elif "text" in raw_dialogue:
            raw_entries = [raw_dialogue]
        else:
            raw_entries = []
    elif isinstance(raw_dialogue, list):
        raw_entries = raw_dialogue
    elif isinstance(raw_dialogue, str):
        stripped = raw_dialogue.strip()
        if not stripped or stripped.lower() in {"none", "null", "nil", "empty"}:
            return ""
        legacy_lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    else:
        print(
            f"[ILLUST_SIMPLE:DIALOGUE] 지원하지 않는 dialogue 형식(무대사 처리): "
            f"slot={slot}, type={type(raw_dialogue).__name__}"
        )
        return ""

    normalized = ""
    if raw_entries is not None:
        if not raw_entries:
            return ""
        cleaned_entries: list[dict] = []
        string_entries: list[str] = []
        default_speaker = str(fallback_speaker or "").strip() or "Character"
        for entry in raw_entries:
            if isinstance(entry, str):
                cleaned_line = entry.strip()
                if cleaned_line:
                    string_entries.append(cleaned_line)
                continue
            if not isinstance(entry, dict):
                continue
            raw_kind = str(entry.get("type") or "speech").strip().lower()
            kind = "thought" if raw_kind in _DIALOGUE_THOUGHT_TYPES else "speech"
            body = _strip_single_outer_dialogue_wrapper(str(entry.get("text") or ""), kind)
            if not body:
                continue
            speaker = str(entry.get("speaker") or "").strip() or default_speaker
            item: dict[str, str] = {"speaker": speaker, "type": kind, "text": body}
            if call3_mode == "speak":
                tag = str(entry.get("tag") or "").strip().lstrip("#")
                if tag:
                    item["tag"] = tag
            cleaned_entries.append(item)
        if cleaned_entries:
            synthetic_doc = {"scenes": [{"slot": int(slot), "entries": cleaned_entries}]}
            normalized = pipeline.normalize_call3_dialogue_output(
                json.dumps(synthetic_doc, ensure_ascii=False),
            )
        if string_entries:
            legacy_norm = pipeline.normalize_call3_dialogue_output(
                f"[Scene slot={int(slot)}]\n" + "\n".join(string_entries),
            )
            if legacy_norm:
                extra_body = [
                    line for line in legacy_norm.splitlines()
                    if line.strip() and not line.lstrip().startswith("[Scene")
                ]
                if extra_body:
                    if normalized:
                        normalized = normalized.rstrip() + "\n" + "\n".join(extra_body)
                    else:
                        normalized = legacy_norm
    elif legacy_lines:
        normalized = pipeline.normalize_call3_dialogue_output(
            f"[Scene slot={int(slot)}]\n" + "\n".join(legacy_lines),
        )

    if not normalized:
        return ""

    output_language = str(toggles.get("speak_language") or "한국어").strip() or "한국어"
    roster_str = ", ".join(
        str(name).strip() for name in (valid_names or ()) if str(name or "").strip()
    )
    if (
        roster_str
        and pipeline._call3_dialogue_requires_localized_names(output_language)
        and pipeline._call3_dialogue_roster_leaks(normalized, roster_str)
    ):
        normalized, removed = pipeline._remove_call3_roster_leaking_dialogue_entries(
            normalized,
            roster_str,
        )
        if removed:
            print(
                f"[ILLUST_SIMPLE:DIALOGUE] 내부 발화자 ID 유출 대사 제거: "
                f"slot={slot}, anchor={anchor!r}, language={output_language!r}, removed={removed}"
            )

    from modes import postprocess as _postprocess

    normalized = _postprocess.postprocess_call3_emotion_placement(normalized)
    speak_map = pipeline.parse_speak_output(
        normalized,
        max_entries_per_scene=(2 if call3_mode in {"speak", "subtitle"} else None),
    )
    return speak_map.get(int(slot), "")


def parse_simple_cut_response(
    response_text: str,
    *,
    base_scene: dict,
    toggles: dict,
    new_npc_candidates: list[dict],
    visual_bases_by_name: dict[str, dict],
    previous_outfit_state: dict[str, dict[str, str]],
    valid_names: list[str],
    visual_profiles: dict | None,
    provider: str = "comfy",
    name_tag_candidates: dict | None = None,
    require_outfit_zone: bool = False,
    canvas_sizes: dict | None = None,
    profile_ids_by_name: dict[str, str] | None = None,
    prev_profile_ids: dict[str, str] | None = None,
) -> dict:
    """Parse and validate the 3-zone JSON output using the existing NPC & DETAIL parsers."""
    raw = _decode_simple_cut_json_object(response_text, allow_partial=True)
    if not isinstance(raw, dict):
        raise ValueError("SIMPLE-CUT 응답에서 JSON object를 읽을 수 없습니다")

    # Zone 1: outfit
    raw_outfit = raw.get("outfit")
    if raw_outfit is None:
        if require_outfit_zone and (base_scene.get("characters") or []):
            raise ValueError("SIMPLE-CUT Zone 1 'outfit' object가 누락되었습니다")
        raw_outfit = {}
    if not isinstance(raw_outfit, dict):
        raise ValueError("SIMPLE-CUT Zone 1 'outfit'는 JSON object여야 합니다")

    # Zone 2: npc
    npc_roots: list[dict] = []
    prepared_npc_cards: dict[str, dict] = {}
    if new_npc_candidates and bool(toggles.get("npc_generation_enabled")):
        npc_roots, prepared_npc_cards = parse_npc_zone(
            raw.get("npc"),
            new_npc_candidates,
            name_tag_candidates=name_tag_candidates,
            require_non_empty=True,
        )

    # Scene extraction: supports {"scene": {...}}, {"scenes": [...]}, or a direct scene object.
    raw_scene = raw.get("scene")
    if raw_scene is None and isinstance(raw.get("scenes"), list) and raw["scenes"]:
        raw_scene = raw["scenes"][0]
    if raw_scene is None and any(
        k in raw for k in ("panels", "items", "regions", "characters", "image_size", "page")
    ):
        raw_scene = raw
    if not isinstance(raw_scene, dict):
        raise ValueError("SIMPLE-CUT 'scene' object가 누락되었습니다")

    scene_item = deepcopy(raw_scene)
    expected_slot = int(base_scene["slot"])
    expected_anchor = str(base_scene.get("anchor_segment") or f"C{expected_slot + 1:03d}")
    scene_item["slot"] = expected_slot
    is_manga = pipeline.is_manga_output_mode(toggles.get("illustration_output_mode"))
    raw_dialogue = None if is_manga else scene_item.pop("dialogue", None)
    if not is_manga and raw_dialogue is None and raw is not raw_scene and "dialogue" in raw:
        raw_dialogue = raw.get("dialogue")

    manga_composition_id: int | None = None
    if isinstance(scene_item.get("summary"), int) and not isinstance(scene_item.get("summary"), bool):
        manga_composition_id = int(scene_item["summary"])

    moss = str(toggles.get("illustration_model_family") or "anima").strip().lower() == "moss"
    natural = bool(moss and is_moss_natural_detail(toggles))
    mask_inline = bool(not moss and pipeline.should_enable_multi_char_layout(toggles, provider))

    descriptor = scene_pipeline._parse_detail_scene(
        scene_item,
        base_scene,
        mask_inline=mask_inline,
        single_char_mask_enabled=bool(toggles.get("single_char_mask_enabled", True)),
        moss=moss,
        natural=natural,
        canvas_sizes=canvas_sizes,
    )
    descriptor["anchor_segment"] = expected_anchor
    if not is_manga and toggles.get("speak_enabled"):
        fallback_speaker = next(
            (
                str(ch.get("name") or "").strip()
                for ch in (descriptor.get("characters") or [])
                if isinstance(ch, dict) and str(ch.get("name") or "").strip()
            ),
            "",
        )
        descriptor["speak"] = _parse_simple_cut_dialogue(
            raw_dialogue,
            slot=expected_slot,
            toggles=toggles,
            valid_names=valid_names,
            anchor=expected_anchor,
            fallback_speaker=fallback_speaker,
        )
    if base_scene.get("brief"):
        descriptor["scene_brief"] = str(base_scene["brief"])
    descriptor["visual_base_snapshot"] = deepcopy(visual_bases_by_name)

    batch_outfit = normalize_batch_outfit_patches(
        raw_outfit,
        [{"cut_index": expected_slot, "slot": expected_slot, "anchor_segment": expected_anchor}],
    )
    raw_normalized_outfit_patch = (
        (batch_outfit.get(expected_slot) if isinstance(batch_outfit, dict) else None)
        or normalize_outfit_patch(raw_outfit)
        or {}
    )
    normalized_outfit_patch: dict[str, dict[str, str]] = {}
    for raw_name, fields in raw_normalized_outfit_patch.items():
        canonical = scene_pipeline.resolve_canonical_tracked_name(
            raw_name,
            valid_names=valid_names,
            visual_profiles=visual_profiles,
            existing_names=(previous_outfit_state or {}).keys(),
        )
        if canonical is not None:
            normalized_outfit_patch[canonical] = dict(fields)
    merged_outfit = merge_outfit_state(
        previous_outfit_state,
        normalized_outfit_patch,
        valid_names=valid_names,
        visual_profiles=visual_profiles,
        slot=expected_slot,
        profile_ids_by_name=profile_ids_by_name,
        prev_profile_ids=prev_profile_ids,
    )
    descriptor["call1_scene_state"] = {
        ch["name"]: {"state": deepcopy(merged_outfit.get(ch["name"]) or {})}
        for ch in descriptor.get("characters") or []
        if isinstance(ch, dict) and ch.get("name")
    }

    return {
        "outfit_patch": normalized_outfit_patch,
        "merged_outfit": merged_outfit,
        "npc_roots": npc_roots,
        "prepared_npc_cards": prepared_npc_cards,
        "descriptor": descriptor,
        "manga_composition_id": manga_composition_id,
    }


def parse_simple_cut_batch_response(
    response_text: str,
    *,
    cuts: list[dict],
    base_scenes: list[dict],
    toggles: dict,
    new_npc_candidates: list[dict],
    visual_bases_by_cut: dict[int, dict[str, dict]],
    previous_outfit_state: dict[str, dict[str, str]],
    confirmed_outfit_by_cut: dict[int, dict[str, dict[str, str]]] | None = None,
    valid_names: list[str],
    visual_profiles: dict | None,
    provider: str = "comfy",
    name_tag_candidates: dict | None = None,
    require_outfit_zone: bool = False,
    allow_partial: bool = False,
    streaming: bool = False,
    canvas_sizes: dict | None = None,
    profile_ids_by_cut: dict[int, dict[str, str]] | None = None,
    initial_profile_ids: dict[str, str] | None = None,
) -> dict:
    """Parse single- or multi-cut SIMPLE-CUT JSON output, supporting partial streaming extraction."""
    ordered_cuts = sorted(
        [c for c in (cuts or ()) if isinstance(c, dict)],
        key=lambda c: int(c.get("cut_index", c.get("slot", 0))),
    )
    if not ordered_cuts or not base_scenes:
        raise ValueError("SIMPLE-CUT 배치에 대상 컷이 없습니다")
    for cut, base in zip(ordered_cuts, base_scenes):
        base["page_order"] = int(cut.get("cut_index", cut.get("slot", 0)))

    if len(ordered_cuts) == 1 and len(base_scenes) == 1 and not streaming:
        cidx = int(ordered_cuts[0].get("cut_index", ordered_cuts[0].get("slot", 0)))
        single_prev_outfit = (
            (confirmed_outfit_by_cut or {}).get(cidx, previous_outfit_state)
            if not require_outfit_zone
            else previous_outfit_state
        )
        single = parse_simple_cut_response(
            response_text,
            base_scene=base_scenes[0],
            toggles=toggles,
            new_npc_candidates=new_npc_candidates,
            visual_bases_by_name=visual_bases_by_cut.get(cidx) or {},
            previous_outfit_state=single_prev_outfit or {},
            valid_names=valid_names,
            visual_profiles=visual_profiles,
            provider=provider,
            name_tag_candidates=name_tag_candidates,
            require_outfit_zone=require_outfit_zone,
            canvas_sizes=canvas_sizes,
            profile_ids_by_name=(profile_ids_by_cut or {}).get(cidx),
            prev_profile_ids=initial_profile_ids,
        )
        comp_id = single.get("manga_composition_id")
        return {
            "has_outfit_zone": True,
            "outfit_patches_by_cut": ({cidx: single["outfit_patch"]} if single.get("outfit_patch") else {}),
            "merged_outfit_by_cut": {cidx: single["merged_outfit"]},
            "final_merged_outfit": single["merged_outfit"],
            "npc_roots": single["npc_roots"],
            "prepared_npc_cards": single["prepared_npc_cards"],
            "descriptors_by_cut": {cidx: single["descriptor"]},
            "manga_composition_ids_by_cut": ({cidx: comp_id} if comp_id is not None else {}),
            "missing_cut_indices": [],
            "scene_errors": [],
        }

    raw: dict | None = None
    if streaming:
        stream_source = _repair_simple_cut_page_boundary(response_text)
        recovered, _skipped = pipeline._recover_structured_scene_document(stream_source, streaming=True)
        if isinstance(recovered, dict):
            raw = recovered
    else:
        raw = _decode_simple_cut_json_object(response_text, allow_partial=allow_partial)
        if not isinstance(raw, dict) and allow_partial:
            repaired_source = _repair_simple_cut_page_boundary(response_text)
            recovered, _skipped = pipeline._recover_structured_scene_document(repaired_source, streaming=False)
            if isinstance(recovered, dict):
                raw = recovered
    if not isinstance(raw, dict):
        if allow_partial or streaming:
            return {
                "has_outfit_zone": False,
                "outfit_patches_by_cut": {},
                "merged_outfit_by_cut": deepcopy(confirmed_outfit_by_cut or {}),
                "final_merged_outfit": deepcopy(previous_outfit_state or {}),
                "npc_roots": [],
                "prepared_npc_cards": {},
                "descriptors_by_cut": {},
                "manga_composition_ids_by_cut": {},
                "missing_cut_indices": [int(c.get("cut_index", c.get("slot", 0))) for c in ordered_cuts],
                "scene_errors": [],
            }
        raise ValueError("SIMPLE-CUT 응답에서 JSON object를 읽을 수 없습니다")

    any_chars = any(bool(scene.get("characters")) for scene in base_scenes)
    raw_outfit = raw.get("outfit")
    has_outfit_zone = isinstance(raw_outfit, dict)
    outfit_patches_by_cut: dict[int, dict[str, dict[str, str]]] = {}
    merged_outfit_by_cut: dict[int, dict[str, dict[str, str]]] = {}
    final_merged_outfit = deepcopy(previous_outfit_state or {})
    if require_outfit_zone:
        if raw_outfit is None:
            if not streaming and not allow_partial and any_chars:
                raise ValueError("SIMPLE-CUT Zone 1 'outfit' object가 누락되었습니다")
            raw_outfit = {}
        if not isinstance(raw_outfit, dict):
            if not streaming and not allow_partial:
                raise ValueError("SIMPLE-CUT Zone 1 'outfit'는 JSON object여야 합니다")
            raw_outfit = {}
        parsed_patches = normalize_batch_outfit_patches(raw_outfit, ordered_cuts)
        if parsed_patches is None:
            if not streaming and not allow_partial:
                raise ValueError("SIMPLE-CUT Zone 1 'outfit' 형식이 올바르지 않습니다")
            parsed_patches = {}
        outfit_patches_by_cut, merged_outfit_by_cut, final_merged_outfit = fold_batch_outfit_patches(
            previous_outfit_state,
            parsed_patches,
            ordered_cuts,
            valid_names=valid_names,
            visual_profiles=visual_profiles,
            profile_ids_by_cut=profile_ids_by_cut,
            initial_profile_ids=initial_profile_ids,
        )
    else:
        for cut in ordered_cuts:
            cidx = int(cut.get("cut_index", cut.get("slot", 0)))
            cut_state = (confirmed_outfit_by_cut or {}).get(cidx)
            merged_outfit_by_cut[cidx] = deepcopy(
                cut_state if isinstance(cut_state, dict) else final_merged_outfit
            )
            if isinstance(cut_state, dict) and cut_state:
                final_merged_outfit = deepcopy(cut_state)

    npc_roots: list[dict] = []
    prepared_npc_cards: dict[str, dict] = {}
    if new_npc_candidates and bool(toggles.get("npc_generation_enabled")):
        npc_roots, prepared_npc_cards = parse_npc_zone(
            raw.get("npc"),
            new_npc_candidates,
            name_tag_candidates=name_tag_candidates,
            require_non_empty=not streaming and not allow_partial,
        )

    raw_scenes: list[dict] = []
    if isinstance(raw.get("scenes"), list):
        raw_scenes = [item for item in raw["scenes"] if isinstance(item, dict)]
    elif isinstance(raw.get("scene"), dict):
        raw_scenes = [raw["scene"]]
    elif len(base_scenes) == 1 and any(
        k in raw for k in ("panels", "items", "regions", "characters", "image_size", "page")
    ):
        raw_scenes = [raw]
    elif not streaming and not allow_partial:
        raise ValueError("SIMPLE-CUT 'scenes' 배열이 누락되었습니다")

    base_by_cut: dict[int, dict] = {}
    slot_to_cut: dict[int, int] = {}
    anchor_lookup_cuts: list[dict] = []
    for cut, base in zip(ordered_cuts, base_scenes):
        cidx = int(cut.get("cut_index", cut.get("slot", 0)))
        slot = int(base.get("slot", cut.get("slot", cidx)))
        anchor = str(base.get("anchor_segment") or cut.get("anchor_segment") or f"C{slot + 1:03d}").strip()
        base_by_cut[cidx] = base
        slot_to_cut[slot] = cidx
        anchor_lookup_cuts.append({"cut_index": cidx, "slot": slot, "anchor_segment": anchor})
    anchor_to_cut = _cut_anchor_lookup(anchor_lookup_cuts)

    moss = str(toggles.get("illustration_model_family") or "anima").strip().lower() == "moss"
    natural = bool(moss and is_moss_natural_detail(toggles))
    mask_inline = bool(not moss and pipeline.should_enable_multi_char_layout(toggles, provider))

    descriptors_by_cut: dict[int, dict] = {}
    manga_composition_ids_by_cut: dict[int, int] = {}
    scene_errors: list[str] = []

    for item in raw_scenes:
        raw_slot = item.get("slot")
        matched_cidx: int | None = None
        if isinstance(raw_slot, str):
            matched_cidx = anchor_to_cut.get(raw_slot.strip().casefold())
            if matched_cidx is None and re.fullmatch(r"[+-]?\d+", raw_slot.strip()):
                matched_cidx = slot_to_cut.get(int(raw_slot.strip()))
        elif type(raw_slot) is int:
            matched_cidx = slot_to_cut.get(raw_slot)
        elif len(base_scenes) == 1:
            matched_cidx = int(ordered_cuts[0].get("cut_index", ordered_cuts[0].get("slot", 0)))
        if matched_cidx is None or matched_cidx not in base_by_cut:
            msg = f"배정되지 않은 장면 slot: {raw_slot!r}"
            scene_errors.append(msg)
            if not streaming and not allow_partial:
                raise ValueError(msg)
            continue
        if matched_cidx in descriptors_by_cut:
            continue

        base_scene = base_by_cut[matched_cidx]
        expected_slot = int(base_scene["slot"])
        expected_anchor = str(base_scene.get("anchor_segment") or f"C{expected_slot + 1:03d}")
        scene_item = deepcopy(item)
        scene_item["slot"] = expected_slot
        is_manga = pipeline.is_manga_output_mode(toggles.get("illustration_output_mode"))
        raw_dialogue = None if is_manga else scene_item.pop("dialogue", None)
        if (
            not is_manga
            and raw_dialogue is None
            and len(base_scenes) == 1
            and raw is not item
            and "dialogue" in raw
        ):
            raw_dialogue = raw.get("dialogue")

        comp_id: int | None = None
        if isinstance(scene_item.get("summary"), int) and not isinstance(scene_item.get("summary"), bool):
            comp_id = int(scene_item["summary"])

        try:
            descriptor = scene_pipeline._parse_detail_scene(
                scene_item,
                base_scene,
                mask_inline=mask_inline,
                single_char_mask_enabled=bool(toggles.get("single_char_mask_enabled", True)),
                moss=moss,
                natural=natural,
                canvas_sizes=canvas_sizes,
            )
        except Exception as exc:
            msg = f"{expected_anchor} 파싱 실패: {exc}"
            scene_errors.append(msg)
            if not streaming and not allow_partial:
                raise ValueError(msg) from exc
            continue

        descriptor["anchor_segment"] = expected_anchor
        if not is_manga and toggles.get("speak_enabled"):
            fallback_speaker = next(
                (
                    str(ch.get("name") or "").strip()
                    for ch in (descriptor.get("characters") or [])
                    if isinstance(ch, dict) and str(ch.get("name") or "").strip()
                ),
                "",
            )
            descriptor["speak"] = _parse_simple_cut_dialogue(
                raw_dialogue,
                slot=expected_slot,
                toggles=toggles,
                valid_names=valid_names,
                anchor=expected_anchor,
                fallback_speaker=fallback_speaker,
            )
        if base_scene.get("brief"):
            descriptor["scene_brief"] = str(base_scene["brief"])
        descriptor["visual_base_snapshot"] = deepcopy(visual_bases_by_cut.get(matched_cidx) or {})
        cut_outfit = merged_outfit_by_cut.get(matched_cidx) or {}
        descriptor["call1_scene_state"] = {
            ch["name"]: {"state": deepcopy(cut_outfit.get(ch["name"]) or {})}
            for ch in descriptor.get("characters") or []
            if isinstance(ch, dict) and ch.get("name")
        }
        descriptors_by_cut[matched_cidx] = descriptor
        if comp_id is not None:
            manga_composition_ids_by_cut[matched_cidx] = comp_id

    missing_cut_indices = [
        int(cut.get("cut_index", cut.get("slot", 0)))
        for cut in ordered_cuts
        if int(cut.get("cut_index", cut.get("slot", 0))) not in descriptors_by_cut
    ]
    if missing_cut_indices and not streaming and not allow_partial:
        missing_anchors = [
            str(base_by_cut[idx].get("anchor_segment") or f"C{idx + 1:03d}")
            for idx in missing_cut_indices
        ]
        detail = "; ".join(scene_errors)
        raise ValueError(
            f"SIMPLE-CUT 배치 누락 장면: {missing_anchors}"
            + (f" ({detail})" if detail else "")
        )

    return {
        "has_outfit_zone": has_outfit_zone,
        "outfit_patches_by_cut": outfit_patches_by_cut,
        "merged_outfit_by_cut": merged_outfit_by_cut,
        "final_merged_outfit": final_merged_outfit,
        "npc_roots": npc_roots,
        "prepared_npc_cards": prepared_npc_cards,
        "descriptors_by_cut": descriptors_by_cut,
        "manga_composition_ids_by_cut": manga_composition_ids_by_cut,
        "missing_cut_indices": missing_cut_indices,
        "scene_errors": scene_errors,
    }


def build_character_states_after_simple(
    *,
    final_outfit_state: dict[str, dict[str, str]],
    history_plan: dict | None,
    visual_profiles: dict | None,
    used_names: list[str],
    updated_names: list[str] | set[str] | None = None,
    resolved_profile_ids: dict[str, str] | None = None,
    resolved_profile_states: dict[str, str] | None = None,
    valid_names: list[str] | set[str] | None = None,
) -> dict:
    """Build ``character_states_after`` compatible with ``illustration_chat_history.finalize_history``.

    Only characters actually seen or updated in this turn receive a refreshed
    ``last_seen_message_id`` so absent characters age out normally when
    ``illustration_chat_history._prune_character_states`` runs. Empty override
    states remove ``call1_status`` / ``call1_status_history`` so the character
    cleanly falls back to their selected Profile default.
    """
    states_after = deepcopy((history_plan or {}).get("state_before") or {})
    current_msg_id = str((history_plan or {}).get("current_message_id") or "")
    known_names = list(dict.fromkeys([*(valid_names or ()), *(used_names or ())]))
    final_by_folded = {
        str(name).strip().casefold(): state
        for name, state in (final_outfit_state or {}).items()
        if str(name or "").strip() and isinstance(state, dict)
    }
    canonical_by_folded = {
        str(name).strip().casefold(): str(name).strip()
        for name in (*known_names, *(final_outfit_state or {}).keys())
        if str(name or "").strip()
    }
    touched_names: list[str] = []
    seen_touched: set[str] = set()
    for raw_name in (used_names or ()):
        cleaned = str(raw_name or "").strip()
        if not cleaned:
            continue
        folded = cleaned.casefold()
        if folded in seen_touched:
            continue
        seen_touched.add(folded)
        touched_names.append(canonical_by_folded.get(folded, cleaned))
    for raw_name in (updated_names or ()):
        canonical = scene_pipeline.resolve_canonical_tracked_name(
            raw_name,
            valid_names=known_names or None,
            visual_profiles=visual_profiles,
            existing_names=states_after.keys(),
        )
        if canonical is None:
            print(f"[ILLUST_SIMPLE:OUTFIT] 미등록/오타 캐릭터 히스토리 저장 제외: raw={raw_name!r}")
            continue
        folded = canonical.casefold()
        if folded in seen_touched:
            continue
        seen_touched.add(folded)
        touched_names.append(canonical_by_folded.get(folded, canonical))
    for name in touched_names:
        key = next(
            (
                k for k, v in states_after.items()
                if isinstance(v, dict) and str(v.get("canonical_name") or k).strip().casefold() == name.casefold()
            ),
            name.casefold(),
        )
        stored = states_after.setdefault(key, {})
        stored["canonical_name"] = name
        state = (final_outfit_state or {}).get(name) or final_by_folded.get(name.casefold())
        compact = scene_pipeline.clean_tracked_override_state(state)
        if compact:
            serialized = json.dumps(compact, ensure_ascii=False)
            stored["call1_status"] = serialized
            stored["call1_status_history"] = [serialized]
        else:
            stored.pop("call1_status", None)
            stored.pop("call1_status_history", None)
        if current_msg_id:
            stored["last_seen_message_id"] = current_msg_id
        char_profiles = pipeline._authority_values_for_name(visual_profiles or {}, name)
        if isinstance(char_profiles, dict):
            pid = _lookup_profile_id(resolved_profile_ids, name)
            base = resolve_visual_base(char_profiles, pid)
            if base and base.get("visual_profile_id"):
                stored["active_visual_profile_id"] = str(base["visual_profile_id"])
            reason = _lookup_profile_id(resolved_profile_states, name)
            if reason:
                stored["active_visual_profile_state"] = reason
    return states_after


def build_simple_outfit_state_table(
    *,
    initial_state: dict[str, dict[str, str]] | None,
    cut_patches: dict[int, dict] | None = None,
    cut_merged_states: dict[int, dict[str, dict[str, str]]] | None = None,
    slots: list[int] | None = None,
    characters: list[str] | None = None,
) -> dict:
    """Build a ``call1_state_table`` compatible with ``IllustrationFlowResults.tsx``."""
    init = deepcopy(initial_state) if isinstance(initial_state, dict) else {}
    patches = cut_patches if isinstance(cut_patches, dict) else {}
    merged_map = cut_merged_states if isinstance(cut_merged_states, dict) else {}
    ordered_slots = sorted(
        {int(s) for s in (slots if slots is not None else merged_map.keys())}
    )

    char_order: list[str] = []
    seen_folded: dict[str, str] = {}

    def _register(raw_name: object) -> str:
        cleaned = str(raw_name or "").strip()
        if not cleaned:
            return ""
        folded = cleaned.casefold()
        if folded not in seen_folded:
            seen_folded[folded] = cleaned
            char_order.append(cleaned)
        return seen_folded[folded]

    for name in (characters or ()):
        _register(name)
    for name in init.keys():
        _register(name)
    for slot in ordered_slots:
        for name in (merged_map.get(slot) or {}).keys():
            _register(name)
        for name in (patches.get(slot) or {}).keys():
            _register(name)

    def _clean_state(raw: object, *, keep_empty: bool = False) -> dict[str, str]:
        if not isinstance(raw, dict):
            return {}
        out: dict[str, str] = {}
        for field in ("outfit", "hair"):
            if field not in raw:
                continue
            val = raw.get(field)
            if isinstance(val, list):
                val = ", ".join(str(x).strip() for x in val if str(x or "").strip())
            if isinstance(val, str):
                stripped = val.strip()
                if stripped or keep_empty:
                    out[field] = stripped
        return out

    table_slots: list[str | int] = ["START", *ordered_slots]
    states: dict[str, dict[str, dict[str, str]]] = {}
    changes: dict[str, dict[str, dict[str, str]]] = {}

    start_states: dict[str, dict[str, str]] = {}
    start_changes: dict[str, dict[str, str]] = {}
    for name in char_order:
        cleaned = _clean_state(init.get(name))
        start_states[name] = cleaned
        if cleaned:
            start_changes[name] = dict(cleaned)
    states["START"] = start_states
    changes["START"] = start_changes

    prev_states = start_states
    for slot in ordered_slots:
        key = f"SLOT{slot}"
        has_slot_merged = slot in merged_map and isinstance(merged_map.get(slot), dict)
        slot_merged = merged_map.get(slot) if has_slot_merged else {}
        slot_patch = patches.get(slot) if isinstance(patches.get(slot), dict) else {}
        patch_by_folded = {
            str(k).strip().casefold(): _clean_state(v, keep_empty=True)
            for k, v in slot_patch.items()
            if str(k or "").strip()
        }
        merged_by_folded = {
            str(k).strip().casefold(): _clean_state(v)
            for k, v in slot_merged.items()
            if str(k or "").strip()
        }
        row_states: dict[str, dict[str, str]] = {}
        row_changes: dict[str, dict[str, str]] = {}
        for name in char_order:
            folded = name.casefold()
            cur = merged_by_folded.get(folded, {}) if has_slot_merged else dict(prev_states.get(name) or {})
            row_states[name] = cur
            direct = patch_by_folded.get(folded) or {}
            prev_char = prev_states.get(name) or {}
            changed_fields: dict[str, str] = {}
            for field, val in direct.items():
                if field in cur and cur[field] != prev_char.get(field):
                    changed_fields[field] = cur[field]
                elif not val and prev_char.get(field):
                    changed_fields[field] = ""
            for field, prev_val in prev_char.items():
                if prev_val and field not in cur and field not in changed_fields:
                    changed_fields[field] = ""
            if changed_fields:
                row_changes[name] = changed_fields
        states[key] = row_states
        changes[key] = row_changes
        prev_states = row_states

    return {
        "slots": table_slots,
        "characters": char_order,
        "changes": changes,
        "states": states,
    }
