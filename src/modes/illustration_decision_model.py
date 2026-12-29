"""System One decision-model orchestration for character and profile prediction.

When ``character_profile_prediction_mode == "decision_model"``:
- Non-simple mode predicts appearing registered characters (``DECISION-CHARACTER``)
  and then immediately predicts multi-profile character timelines
  (``DECISION-PROFILE``, plus cached ``DECISION-PROFILE-TIMELINE`` only when a
  completed mid-turn transition is detected). Both stages share the exact
  byte-for-byte ``base_state`` prefix so KV cache is preserved across sequential
  requests. The downstream LLM then handles only generative work that selection
  mode cannot perform (``npc_candidates`` and ``scene_plan``).
- Simple mode already knows the appearing characters per cut from markers, so it
  only calls ``DECISION-PROFILE`` before DETAIL when at least one appearing
  character has multiple registered profiles; otherwise no decision call is made.
"""

from __future__ import annotations

from collections import deque
import datetime
import json
import math
import os
import re
import time
import traceback
import uuid
from copy import deepcopy
from typing import Any, Callable

import illustration_flow
from modes import lighbd_service, llm_service
from modes.bot_profile_split import match_hint_rank, normalize_image_hint_key
from modes.illustration_npc import registered_aliases_from_profiles
from modes.visual_profiles import build_natural_profile_catalog, profile_by_id


SYSTEMONE_MAX_QUESTIONS = 64
SYSTEMONE_MAX_CHOICES = 26
SYSTEMONE_DEFAULT_MAX_TOKENS = 65536
SYSTEMONE_SAFE_REQUEST_RATIO = 0.88
SYSTEMONE_SAFE_STATE_RATIO = 0.72
SYSTEMONE_MIN_QUESTION_BUDGET = 4096
SYSTEMONE_BASE_OVERHEAD_TOKENS = 512
SYSTEMONE_PER_QUESTION_OVERHEAD_TOKENS = 36

DECISION_CHARACTER_CALL_NAME = "DECISION-CHARACTER"
DECISION_PROFILE_CALL_NAME = "DECISION-PROFILE"
DECISION_PROFILE_TIMELINE_CALL_NAME = "DECISION-PROFILE-TIMELINE"

CHARACTER_PRESENT_THRESHOLD = 0.5
PROFILE_CHANGE_THRESHOLD = 0.5
SINGLE_SNAPSHOT_OVERRIDE_PROB = 0.90
SINGLE_SNAPSHOT_OVERRIDE_CONF = 0.80
IMAGE_HINT_MIN_RANK = 2

_CRITERIA_MAX_CHARS = 420
_IDENTITY_SUMMARY_MAX_CHARS = 240
_SEGMENT_HEADER_RE = re.compile(r"^\[([A-Za-z]\d+)\]\s*$")
_HTML_IMG_SRC_RE = re.compile(
    r"""<img\b[^>]*?\bsrc\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s"'=<>`]+))""",
    re.IGNORECASE,
)
_MACRO_IMG_TAG_RE = re.compile(
    r"\{\{(?:img|raw|asset)::([^}|]+)(?:\|[^}]*)?\}\}",
    re.IGNORECASE,
)
_GENERIC_CARD_LABEL_RE = re.compile(r"^(?:카드\s*\d+|card[_\s-]*\d+)$", re.IGNORECASE)
_IMAGE_EXTENSIONS = {".webp", ".png", ".avif", ".jpg", ".jpeg", ".gif", ".bmp"}
_DECISION_BOILERPLATE_STATE_PREFIXES = (
    "Decision model selected ",
    "Decision model detected ",
    "Decision model preserved ",
)


def _decision_slot_metadata() -> dict[str, str]:
    """Read display metadata for the dedicated ``llm_decision`` slot."""
    slot = llm_service.LLM_DECISION_SLOT
    try:
        overrides = llm_service._slot_config_overrides(slot)
    except Exception:
        overrides = {}
    service = str(
        overrides.get("llm_service")
        or llm_service.LLM_DECISION_SERVICE
    ).strip()
    model = str(overrides.get("llm_model") or "").strip()
    alias = str(overrides.get("llm_alias") or "").strip()
    return {
        "slot": slot,
        "service": service,
        "model": model,
        "alias": alias,
    }


def _truncate_criteria_text(text: str, limit: int = _CRITERIA_MAX_CHARS) -> str:
    cleaned = " ".join(str(text or "").split()).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(1, limit - 3)].rstrip() + "..."


def _format_registered_alias_lines(
    selected_names: list[str],
    registered_aliases: dict[str, list[str]] | None,
) -> str:
    if not registered_aliases:
        return ""
    lines: list[str] = []
    for name in selected_names:
        aliases = [
            str(alias).strip()
            for alias in (registered_aliases.get(name) or ())
            if str(alias or "").strip() and str(alias).strip().casefold() != name.casefold()
        ]
        if aliases:
            lines.append(f"- {name}: {json.dumps(aliases, ensure_ascii=False)}")
    return "\n".join(lines)


def _estimate_systemone_text_tokens(text: str) -> int:
    """Return a conservative UTF-8/CJK-aware token estimate for System One budgeting."""
    if not text:
        return 0
    return (len(str(text).encode("utf-8")) + 2) // 3


def _estimate_question_tokens(qkey: str, qspec: dict) -> int:
    serialized = json.dumps({qkey: qspec}, ensure_ascii=False, separators=(",", ":"))
    return _estimate_systemone_text_tokens(serialized) + SYSTEMONE_PER_QUESTION_OVERHEAD_TOKENS


def _estimate_questions_tokens(questions: dict[str, dict]) -> int:
    return sum(_estimate_question_tokens(k, v) for k, v in questions.items())


def _safe_request_token_budget(max_tokens: int = SYSTEMONE_DEFAULT_MAX_TOKENS) -> int:
    limit = max(2048, int(max_tokens or SYSTEMONE_DEFAULT_MAX_TOKENS))
    return max(2048, int(limit * SYSTEMONE_SAFE_REQUEST_RATIO))


def _safe_state_token_budget(max_tokens: int = SYSTEMONE_DEFAULT_MAX_TOKENS) -> int:
    limit = max(2048, int(max_tokens or SYSTEMONE_DEFAULT_MAX_TOKENS))
    req_budget = _safe_request_token_budget(limit)
    return max(
        1024,
        min(
            int(limit * SYSTEMONE_SAFE_STATE_RATIO),
            req_budget - SYSTEMONE_MIN_QUESTION_BUDGET,
        ),
    )


def _extract_character_identity_entries(
    selected_profiles: dict[str, dict],
    selected_names: list[str],
    registered_aliases: dict[str, list[str]] | None,
) -> list[dict[str, Any]]:
    """Collect deduplicated canonical names, non-canonical aliases, and card identity descriptions."""
    entries: list[dict[str, Any]] = []
    for raw_name in selected_names:
        name = str(raw_name or "").strip()
        if not name:
            continue
        aliases: list[str] = []
        seen_aliases: set[str] = {name.casefold()}
        if registered_aliases:
            for raw_alias in registered_aliases.get(name) or ():
                alias = str(raw_alias or "").strip()
                folded = alias.casefold()
                if alias and folded not in seen_aliases:
                    seen_aliases.add(folded)
                    aliases.append(alias)

        descriptions: list[str] = []
        seen_descriptions: set[str] = set()
        profile_group = selected_profiles.get(name) if isinstance(selected_profiles, dict) else None
        for profile in (profile_group.get("profiles") or []) if isinstance(profile_group, dict) else []:
            if not isinstance(profile, dict):
                continue
            raw_desc = (
                profile.get("visual_context_english")
                or profile.get("visual_context")
                or ""
            )
            cleaned_desc = " ".join(str(raw_desc).split()).strip()
            folded_desc = cleaned_desc.casefold()
            if cleaned_desc and folded_desc not in seen_descriptions:
                seen_descriptions.add(folded_desc)
                descriptions.append(cleaned_desc)

        entries.append({
            "name": name,
            "aliases": aliases,
            "descriptions": descriptions,
        })
    return entries


def _format_compact_character_directory(
    entries: list[dict[str, Any]],
    *,
    include_descriptions: bool = True,
    desc_max_chars: int = _IDENTITY_SUMMARY_MAX_CHARS,
) -> str:
    """Format a compact, deduplicated identity lookup directory without repeating headers or aliases."""
    if not entries:
        return ""
    if include_descriptions:
        subtitle = (
            "Canonical roster with known aliases and card-authored identity references "
            "(identity lookup only; does not establish CURRENT participation, story chronology, "
            "wardrobe, action, or active profile):"
        )
    else:
        subtitle = (
            "Canonical roster with known aliases "
            "(identity lookup only; does not establish CURRENT participation):"
        )
    lines = ["# REGISTERED CHARACTER IDENTITY DIRECTORY", subtitle]
    for entry in entries:
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        aliases = [str(a).strip() for a in (entry.get("aliases") or ()) if str(a).strip()]
        alias_part = f" ({', '.join(aliases)})" if aliases else ""
        desc_part = ""
        if include_descriptions:
            descriptions = [
                str(d).strip() for d in (entry.get("descriptions") or ()) if str(d).strip()
            ]
            if len(descriptions) == 1:
                summary = _truncate_criteria_text(descriptions[0], limit=desc_max_chars)
                desc_part = f": {summary}"
            elif len(descriptions) > 1:
                selected_descs = descriptions[:3]
                per_limit = max(60, (desc_max_chars - 6) // len(selected_descs))
                joined = " | ".join(
                    _truncate_criteria_text(desc, limit=per_limit)
                    for desc in selected_descs
                )
                summary = _truncate_criteria_text(joined, limit=desc_max_chars)
                desc_part = f": {summary}"
        lines.append(f"- {name}{alias_part}{desc_part}")
    return "\n".join(lines)


def build_decision_base_state(
    *,
    segmented_current: str,
    selected_names: list[str] | None = None,
    registered_aliases: dict[str, list[str]] | None = None,
    card_identity_context: str = "",
    persona_context: str = "",
    character_directory: str = "",
    current_first: bool = False,
) -> str:
    """Build the shared static prefix state reused across sequential decision calls.

    Ordering is strictly deterministic so ``DECISION-PROFILE`` appends its
    profile-specific suffix after the exact byte-for-byte ``DECISION-CHARACTER``
    state, maximizing KV-cache reuse.
    """
    sections: list[str] = []
    if str(persona_context or "").strip():
        sections.append(str(persona_context).strip())

    roster_sections: list[str] = []
    if str(character_directory or "").strip():
        roster_sections.append(str(character_directory).strip())
    else:
        names = [str(name or "").strip() for name in (selected_names or []) if str(name or "").strip()]
        if names:
            roster_lines = [
                "# COMPLETE REGISTERED CHARACTER ROSTER",
                json.dumps(names, ensure_ascii=False),
            ]
            alias_lines = _format_registered_alias_lines(names, registered_aliases)
            if alias_lines:
                roster_lines.append("Registered canonical name to known aliases:")
                roster_lines.append(alias_lines)
            roster_sections.append("\n".join(roster_lines))

        if str(card_identity_context or "").strip():
            roster_sections.append(str(card_identity_context).strip())

    current_section = (
        "# FULL CURRENT CONTEXT SEGMENTS\n"
        + str(segmented_current or "").strip()
    )
    if current_first:
        sections.append(current_section)
        sections.extend(roster_sections)
    else:
        sections.extend(roster_sections)
        sections.append(current_section)
    return "\n\n".join(sections)


def _build_decision_profile_catalog(
    effective_profiles: dict[str, dict] | None,
) -> str:
    """Build a neutral, label-preserving profile catalog for System One decision calls.

    Omits ``Declared default profile_id`` headers that create prior bias toward
    ``card_1`` when a character's default card is civilian/casual and CURRENT takes
    place in a school or specialized setting.
    """
    sections: list[str] = []
    for character_name, character in (effective_profiles or {}).items():
        profiles = character.get("profiles") or []
        if not profiles:
            continue
        lines = [f"### {character_name}"]
        for prof in profiles:
            if not isinstance(prof, dict):
                continue
            pid = str(prof.get("id") or "").strip()
            if not pid:
                continue
            label = _meaningful_profile_label(prof)
            title = f"`{pid}` ({label})" if label else f"`{pid}`"
            guide = str(
                prof.get("selection_guide_english")
                or prof.get("selection_guide")
                or "No selection guide supplied."
            ).strip()
            visual_ctx = str(
                prof.get("visual_context_english")
                or prof.get("visual_context")
                or ""
            ).strip()
            line = f"- {title}: {guide}"
            if visual_ctx:
                line += f" | Visual reference: {visual_ctx}"
            lines.append(line)
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _sanitize_tracked_state_for_decision_prompt(
    tracked_state: dict[str, dict] | None,
) -> dict[str, dict]:
    """Omit boilerplate decision-log probabilities while keeping IDs and authored state notes."""
    if not isinstance(tracked_state, dict):
        return {}
    cleaned: dict[str, dict] = {}
    for name, raw_entry in tracked_state.items():
        if not isinstance(raw_entry, dict):
            continue
        entry = deepcopy(raw_entry)
        state_text = str(entry.get("active_visual_profile_state") or "").strip()
        if state_text and state_text.startswith(_DECISION_BOILERPLATE_STATE_PREFIXES):
            entry.pop("active_visual_profile_state", None)
        cleaned[name] = entry
    return cleaned


def build_decision_profile_state(
    *,
    base_state: str,
    tracked_state: dict[str, dict] | None,
    catalog: str,
) -> str:
    """Append profile continuity and catalog strictly after ``base_state``.

    Guarantees ``profile_state.startswith(base_state)`` byte-for-byte.
    """
    prefix = str(base_state or "")
    sanitized_tracked = _sanitize_tracked_state_for_decision_prompt(tracked_state)
    suffix = (
        "# PREVIOUSLY TRACKED PROFILE STATE\n"
        + json.dumps(sanitized_tracked, ensure_ascii=False, indent=2)
        + "\n\n# REGISTERED PROFILE CATALOG FOR RESOLVED CURRENT CHARACTERS\n"
        + (str(catalog or "").strip() or "(none)")
    )
    if not prefix:
        return suffix
    return prefix + "\n\n" + suffix


def build_simple_decision_profile_prefix(
    *,
    all_multi_profiles: dict[str, dict],
    initial_state: dict | None,
    persona_context: str = "",
) -> str:
    """Build the session-invariant static prefix for Simple Mode decision calls.

    Placing persona, turn-initial tracked profile state, and the full multi-profile
    catalog BEFORE the append-only ``# FULL CURRENT CONTEXT SEGMENTS`` guarantees
    that every subsequent cut/batch in the same reply reuses the entire KV cache
    of all previous cuts byte-for-byte (``cut_next_state.startswith(cut_prev_state)``).
    """
    from modes import illustration_context_pipeline as pipeline

    all_names = list(all_multi_profiles or {})
    tracked_initial = _sanitize_tracked_state_for_decision_prompt(
        pipeline._profile_state_for_prompt(
            initial_state,
            all_names,
            all_multi_profiles,
        )
    )
    catalog = _build_decision_profile_catalog(all_multi_profiles or {})

    sections: list[str] = []
    if str(persona_context or "").strip():
        sections.append(str(persona_context).strip())
    sections.append(
        "# INITIAL TRACKED PROFILE STATE (BEFORE THIS REPLY)\n"
        + json.dumps(tracked_initial, ensure_ascii=False, indent=2)
    )
    sections.append(
        "# REGISTERED MULTI-PROFILE CATALOG (SESSION REFERENCE)\n"
        + (str(catalog or "").strip() or "(none)")
    )
    return "\n\n".join(sections)


def append_simple_decision_profile_journal(
    journal_state: str,
    *,
    new_multi_profiles: dict[str, dict] | None,
    initial_state: dict | None,
    new_segments_text: str,
    persona_context: str = "",
    has_prior_segments: bool = False,
) -> str:
    """Append newly appearing multi-profile specs and new segments strictly at the tail.

    Guarantees ``updated.startswith(journal_state)`` byte-for-byte across every
    cut/batch in a Simple Mode reply so System One KV prefix caches stay warm
    without preloading absent characters from large bot rosters.
    """
    from modes import illustration_context_pipeline as pipeline

    prev = str(journal_state or "")
    additions: list[str] = []
    if not prev and str(persona_context or "").strip():
        additions.append(str(persona_context).strip())

    new_profiles = new_multi_profiles or {}
    added_catalog = False
    if new_profiles:
        new_names = list(new_profiles)
        tracked_initial = _sanitize_tracked_state_for_decision_prompt(
            pipeline._profile_state_for_prompt(
                initial_state,
                new_names,
                new_profiles,
            )
        )
        catalog = _build_decision_profile_catalog(new_profiles)
        additions.append(
            "# REGISTERED MULTI-PROFILE REFERENCE (NEWLY APPEARING CHARACTERS)\n"
            "Tracked profile state before this reply:\n"
            + json.dumps(tracked_initial, ensure_ascii=False, indent=2)
            + "\n\nProfile catalog:\n"
            + (str(catalog or "").strip() or "(none)")
        )
        added_catalog = True

    cleaned_segments = str(new_segments_text or "").strip()
    if cleaned_segments:
        if not has_prior_segments:
            additions.append("# FULL CURRENT CONTEXT SEGMENTS\n" + cleaned_segments)
        elif added_catalog:
            additions.append("# FULL CURRENT CONTEXT SEGMENTS (CONTINUED)\n" + cleaned_segments)
        else:
            additions.append(cleaned_segments)

    if not additions:
        return prev
    tail = "\n\n".join(additions)
    if not prev:
        return tail
    return prev + "\n\n" + tail


def build_simple_decision_profile_state(
    *,
    static_prefix: str,
    segmented_current: str,
) -> str:
    """Combine static Simple Mode catalog prefix with strictly append-only segments."""
    prefix = str(static_prefix or "").strip()
    segments_block = (
        "# FULL CURRENT CONTEXT SEGMENTS\n"
        + str(segmented_current or "").strip()
    )
    if not prefix:
        return segments_block
    return prefix + "\n\n" + segments_block


def _select_coarse_anchor_indices(total_anchors: int, max_points: int = 16) -> list[int]:
    """Return evenly spaced anchor indices across ``0..total_anchors - 1`` including both ends."""
    if total_anchors <= 0:
        return []
    if total_anchors <= max_points:
        return list(range(total_anchors))
    points = max(2, int(max_points))
    indices = sorted({
        round(k * (total_anchors - 1) / (points - 1))
        for k in range(points)
    })
    if indices[0] != 0:
        indices.insert(0, 0)
    if indices[-1] != total_anchors - 1:
        indices.append(total_anchors - 1)
    return indices


def _chunk_questions(questions: dict[str, dict], chunk_size: int = SYSTEMONE_MAX_QUESTIONS) -> list[dict[str, dict]]:
    items = list(questions.items())
    if not items:
        return []
    limit = max(1, min(SYSTEMONE_MAX_QUESTIONS, int(chunk_size)))
    return [dict(items[i:i + limit]) for i in range(0, len(items), limit)]


def _chunk_questions_for_budget(
    state: str,
    questions: dict[str, dict],
    *,
    max_questions: int = SYSTEMONE_MAX_QUESTIONS,
    token_budget: int | None = None,
) -> list[dict[str, dict]]:
    """Pack questions sequentially into chunks respecting both count and token budget."""
    if not questions:
        return []
    limit = max(1, min(SYSTEMONE_MAX_QUESTIONS, int(max_questions)))
    effective_budget = (
        int(token_budget)
        if token_budget is not None
        else _safe_request_token_budget()
    )
    state_tokens = _estimate_systemone_text_tokens(state) + SYSTEMONE_BASE_OVERHEAD_TOKENS
    available = max(0, effective_budget - state_tokens)

    chunks: list[dict[str, dict]] = []
    cur: dict[str, dict] = {}
    cur_tokens = 0
    for qkey, qspec in questions.items():
        q_tokens = _estimate_question_tokens(qkey, qspec)
        if cur and (len(cur) >= limit or cur_tokens + q_tokens > available):
            chunks.append(cur)
            cur = {}
            cur_tokens = 0
        cur[qkey] = qspec
        cur_tokens += q_tokens
    if cur:
        chunks.append(cur)
    return chunks


def _parse_noul_answer(answer: Any, *, threshold: float = CHARACTER_PRESENT_THRESHOLD) -> tuple[bool, float]:
    """Return ``(is_true, probability)`` from one System One ``noul`` answer."""
    if not isinstance(answer, dict):
        return False, 0.0
    raw_prob = answer.get("noul")
    if isinstance(raw_prob, (int, float)) and not isinstance(raw_prob, bool):
        prob = max(0.0, min(1.0, float(raw_prob)))
        return prob >= threshold, prob
    if "answer" in answer:
        flag = bool(answer.get("answer"))
        return flag, (1.0 if flag else 0.0)
    return False, 0.0


def _parse_choice_answer(
    answer: Any,
    *,
    valid_ids: list[str],
    fallback_id: str,
) -> tuple[str, float, float]:
    """Return ``(chosen_id, selected_prob, confidence)`` from a ``choice`` answer."""
    valid_set = set(valid_ids)
    if not isinstance(answer, dict):
        return fallback_id, 0.0, 0.0
    raw_choice = str(answer.get("choice") or "").strip()
    probs = answer.get("probabilities") if isinstance(answer.get("probabilities"), dict) else {}
    raw_conf = answer.get("confidence")
    confidence = (
        max(0.0, min(1.0, float(raw_conf)))
        if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool)
        else 0.0
    )
    if raw_choice in valid_set:
        raw_p = probs.get(raw_choice)
        prob = (
            max(0.0, min(1.0, float(raw_p)))
            if isinstance(raw_p, (int, float)) and not isinstance(raw_p, bool)
            else confidence
        )
        return raw_choice, prob, confidence
    best_id = ""
    best_prob = -1.0
    for pid in valid_ids:
        raw_p = probs.get(pid)
        if isinstance(raw_p, (int, float)) and not isinstance(raw_p, bool):
            p = float(raw_p)
            if p > best_prob:
                best_prob = p
                best_id = pid
    if best_id:
        return best_id, max(0.0, min(1.0, best_prob)), confidence
    return fallback_id, 0.0, confidence


def _meaningful_profile_label(prof: dict | None) -> str:
    """Return a profile's non-generic display label, or empty string if only a card index."""
    if not isinstance(prof, dict):
        return ""
    label = str(prof.get("label") or prof.get("name") or "").strip()
    if not label or _GENERIC_CARD_LABEL_RE.fullmatch(label):
        return ""
    return label


def _display_profile_label(prof: dict | None, fallback_id: str) -> str:
    """Return a readable label for logs/state tables, falling back to ``fallback_id``."""
    return _meaningful_profile_label(prof) or str(
        (prof or {}).get("label") or (prof or {}).get("name") or fallback_id
    ).strip() or fallback_id


def _extract_image_filename_and_stem(raw_ref: str) -> tuple[str, str]:
    """Normalize an HTML/macro image reference into ``(filename, stem)``."""
    cleaned = str(raw_ref or "").strip()
    if not cleaned:
        return "", ""
    cleaned = re.split(r"[?#]", cleaned, maxsplit=1)[0].strip()
    cleaned = cleaned.replace("\\", "/")
    filename = os.path.basename(cleaned).strip()
    if not filename:
        return "", ""
    base, ext = os.path.splitext(filename)
    stem = base.strip() if ext.lower() in _IMAGE_EXTENSIONS else filename
    return filename, stem


def _extract_segment_image_refs(
    segmented_text: str,
) -> tuple[list[tuple[str, list[tuple[str, str]]]], dict[str, int]]:
    """Extract ordered ``(anchor, [(filename, stem), ...])`` sprite refs per segment."""
    if not segmented_text:
        return [], {}
    blocks: list[tuple[str, list[str]]] = []
    current_anchor = ""
    current_lines: list[str] = []
    saw_header = False
    for line in str(segmented_text).splitlines():
        match = _SEGMENT_HEADER_RE.match(line.strip())
        if match:
            if current_anchor:
                blocks.append((current_anchor, current_lines))
            current_anchor = match.group(1).upper()
            current_lines = []
            saw_header = True
        elif current_anchor:
            current_lines.append(line)
        else:
            current_lines.append(line)
    if current_anchor:
        blocks.append((current_anchor, current_lines))
    elif not saw_header and current_lines:
        blocks.append(("CURRENT", current_lines))

    segment_image_refs: list[tuple[str, list[tuple[str, str]]]] = []
    segment_order: dict[str, int] = {}
    for order_idx, (anchor, lines) in enumerate(blocks):
        segment_order[anchor] = order_idx
        body = "\n".join(lines)
        raw_hits: list[tuple[int, str]] = []
        for m in _HTML_IMG_SRC_RE.finditer(body):
            src = next((g for g in m.groups() if g is not None), "")
            if src:
                raw_hits.append((m.start(), src))
        for m in _MACRO_IMG_TAG_RE.finditer(body):
            src = m.group(1)
            if src:
                raw_hits.append((m.start(), src))
        if not raw_hits:
            continue
        raw_hits.sort(key=lambda item: item[0])
        refs: list[tuple[str, str]] = []
        for _pos, src in raw_hits:
            filename, stem = _extract_image_filename_and_stem(src)
            if filename and stem:
                refs.append((filename, stem))
        if refs:
            segment_image_refs.append((anchor, refs))
    return segment_image_refs, segment_order


def _match_profile_by_image_hint(
    stem: str,
    character_profiles: dict,
    valid_ids: set[str],
) -> str:
    """Return the unique profile ID matching ``stem`` via ``image_match_hints``."""
    if not stem or not isinstance(character_profiles, dict) or not valid_ids:
        return ""
    best_score: tuple[int, int] = (0, 0)
    winners: set[str] = set()
    for prof in character_profiles.get("profiles") or []:
        if not isinstance(prof, dict):
            continue
        pid = str(prof.get("id") or "").strip()
        if not pid or pid not in valid_ids:
            continue
        for hint in prof.get("image_match_hints") or []:
            hint_str = str(hint or "").strip()
            if not hint_str:
                continue
            rank = match_hint_rank(stem, hint_str)
            if rank < IMAGE_HINT_MIN_RANK:
                continue
            literal_len = len(normalize_image_hint_key(hint_str).replace("*", ""))
            score = (rank, literal_len)
            if score > best_score:
                best_score = score
                winners = {pid}
            elif score == best_score:
                winners.add(pid)
    return next(iter(winners)) if len(winners) == 1 else ""


def _collect_character_image_hint_matches(
    segment_image_refs: list[tuple[str, list[tuple[str, str]]]],
    character_profiles: dict,
    valid_ids: set[str],
) -> list[tuple[str, str, str]]:
    """Return chronological ``[(anchor, filename, matched_profile_id), ...]`` matches."""
    matches: list[tuple[str, str, str]] = []
    for anchor, refs in segment_image_refs:
        for filename, stem in refs:
            matched_pid = _match_profile_by_image_hint(stem, character_profiles, valid_ids)
            if matched_pid:
                matches.append((anchor, filename, matched_pid))
    return matches


def _latest_image_hint_match(
    matches: list[tuple[str, str, str]],
    *,
    segment_order: dict[str, int],
    upto_anchor: str = "",
    allowed_anchors: set[str] | None = None,
) -> tuple[str, str, str] | None:
    """Return the latest matched sprite cue at or before ``upto_anchor`` without leaking future cuts."""
    target = str(upto_anchor or "").strip().upper()
    limit_idx = segment_order.get(target) if target else None
    latest: tuple[str, str, str] | None = None
    for item in matches:
        m_anchor = item[0]
        if allowed_anchors is not None and m_anchor not in allowed_anchors:
            continue
        if limit_idx is not None:
            m_idx = segment_order.get(m_anchor)
            if m_idx is None or m_idx > limit_idx:
                continue
        latest = item
    return latest


def _latest_image_hint_in_anchor(
    matches: list[tuple[str, str, str]],
    anchor: str,
) -> tuple[str, str, str] | None:
    """Return the last matched sprite cue appearing directly inside ``anchor``."""
    target = str(anchor or "").strip().upper()
    if not target:
        return None
    latest: tuple[str, str, str] | None = None
    for item in matches:
        if item[0] == target:
            latest = item
    return latest


def _earliest_image_hint_match(
    matches: list[tuple[str, str, str]],
    *,
    allowed_anchors: set[str] | None = None,
) -> tuple[str, str, str] | None:
    """Return the earliest matched sprite cue (optionally scoped to ``allowed_anchors``)."""
    for item in matches:
        if allowed_anchors is not None and item[0] not in allowed_anchors:
            continue
        return item
    return None


def _format_image_hint_snapshot_note(
    name: str,
    match: tuple[str, str, str] | None,
    *,
    target_anchor: str,
) -> str:
    """Format a concise sprite-image evidence note for snapshot or anchor-level instructions."""
    if match is None:
        return ""
    m_anchor, m_file, m_pid = match
    target = str(target_anchor or "").strip().upper()
    if target and m_anchor == target:
        return (
            f" Direct sprite image cue in [{m_anchor}]: '{m_file}' matches registered profile '{m_pid}' "
            f"via image_match_hints; treat this matched chat sprite tag as strong direct evidence for '{m_pid}' "
            "unless later narrative text explicitly completes a transition to a different registered form."
        )
    scope_label = f"[{target}]" if target else "CURRENT"
    return (
        f" Most recent sprite image cue up through {scope_label} (at [{m_anchor}]): '{m_file}' matches "
        f"registered profile '{m_pid}' via image_match_hints; preserve '{m_pid}' unless a later segment "
        "explicitly completes a profile transition or scene shift/time skip."
    )


def _format_image_hint_change_note(
    name: str,
    matches: list[tuple[str, str, str]],
    *,
    allowed_anchors: set[str] | None = None,
) -> str:
    """Format a sprite-image continuity/switch note for multi-anchor change questions."""
    scoped = [
        item for item in matches
        if allowed_anchors is None or item[0] in allowed_anchors
    ]
    if not scoped:
        return ""
    transitions: list[tuple[str, str]] = []
    for m_anchor, _m_file, m_pid in scoped:
        if not transitions or transitions[-1][1] != m_pid:
            transitions.append((m_anchor, m_pid))
    distinct_pids = {pid for _anc, pid in transitions}
    if len(distinct_pids) >= 2:
        trail = " -> ".join(f"{anc}:{pid}" for anc, pid in transitions)
        return (
            f" Matched chat sprite image cues for '{name}' across these segments switch profiles "
            f"({trail}), which is strong evidence of a profile change."
        )
    latest_anchor, latest_file, latest_pid = scoped[-1]
    return (
        f" All matched chat sprite image cues for '{name}' across these segments point to "
        f"'{latest_pid}' (latest at [{latest_anchor}]: '{latest_file}')."
    )


def _default_profile_id(character_profiles: dict | None) -> str:
    if not isinstance(character_profiles, dict):
        return ""
    explicit = str(
        character_profiles.get("default_visual_profile_id")
        or character_profiles.get("default_profile_id")
        or ""
    ).strip()
    profiles = [p for p in (character_profiles.get("profiles") or []) if isinstance(p, dict)]
    if explicit and any(str(p.get("id") or "").strip() == explicit for p in profiles):
        return explicit
    for p in profiles:
        if p.get("is_default") is True and str(p.get("id") or "").strip():
            return str(p["id"]).strip()
    for p in profiles:
        pid = str(p.get("id") or "").strip()
        if pid:
            return pid
    return ""


def _profile_choice_criteria(
    character_profiles: dict,
    *,
    tracked_profile_id: str = "",
    reply_prior_profile_id: str = "",
    matched_image_profile_id: str = "",
    matched_image_anchor: str = "",
) -> tuple[dict[str, str], list[str], str]:
    """Build plain-string ``criteria`` mapping ``profile_id -> English description``."""
    raw_profiles = [
        p for p in (character_profiles.get("profiles") or [])
        if isinstance(p, dict) and str(p.get("id") or "").strip()
    ]
    default_id = _default_profile_id(character_profiles)
    if len(raw_profiles) > SYSTEMONE_MAX_CHOICES:
        priority_ids = {
            pid
            for pid in (
                default_id,
                tracked_profile_id,
                reply_prior_profile_id,
                matched_image_profile_id,
            )
            if pid
        }
        prioritized = [p for p in raw_profiles if str(p.get("id") or "").strip() in priority_ids]
        others = [p for p in raw_profiles if str(p.get("id") or "").strip() not in priority_ids]
        raw_profiles = (prioritized + others)[:SYSTEMONE_MAX_CHOICES]
        print(
            "[ILLUST_DECISION:PROFILE] System One choice 상한(26) 초과로 후보 제한: "
            f"selected={len(raw_profiles)}"
        )

    criteria: dict[str, str] = {}
    valid_ids: list[str] = []
    for prof in raw_profiles:
        pid = str(prof.get("id") or "").strip()
        if not pid or pid in criteria:
            continue
        valid_ids.append(pid)
        parts: list[str] = []
        label = _meaningful_profile_label(prof)
        header_tags: list[str] = []
        if reply_prior_profile_id and pid == reply_prior_profile_id:
            header_tags.append("current active profile from earlier cut in this reply")
        if matched_image_profile_id and pid == matched_image_profile_id:
            if matched_image_anchor:
                header_tags.append(f"matched sprite tag in {matched_image_anchor}")
            else:
                header_tags.append("matched sprite tag")
        title = label or pid
        if header_tags:
            parts.append(f"{title} ({', '.join(header_tags)}).")
        else:
            parts.append(f"{title}.")

        guide = str(
            prof.get("selection_guide_english")
            or prof.get("selection_guide")
            or ""
        ).strip()
        visual_ctx = str(
            prof.get("visual_context_english")
            or prof.get("visual_context")
            or ""
        ).strip()
        if guide:
            parts.append(f"Selection guide: {guide}")
        if visual_ctx and (not guide or len(guide) < 160):
            parts.append(f"Visual reference: {visual_ctx}")
        if not guide and not visual_ctx:
            appearance = prof.get("appearance") or []
            default_outfit = prof.get("default_outfit") or []
            tag_preview: list[str] = []
            for entry in (*appearance[:6], *default_outfit[:4]):
                if isinstance(entry, dict):
                    tag_text = str(entry.get("tag") or "").strip()
                else:
                    tag_text = str(entry or "").strip()
                if tag_text:
                    tag_preview.append(tag_text)
            if tag_preview:
                parts.append("Tags: " + ", ".join(tag_preview))
            elif pid == default_id:
                parts.append("Baseline default visual card when no specialized profile condition is active.")
            else:
                parts.append(f"Alternate visual profile card '{title}'.")

        criteria[pid] = _truncate_criteria_text(" ".join(parts))

    return criteria, valid_ids, default_id


@illustration_flow.llm_call
async def _invoke_decision_flow_call(
    call_name: str,
    messages: list[dict],
    *,
    state: str,
    questions: dict[str, dict],
    task_key: str,
    layout_group: str,
    layout_order: int = 0,
    stream_notify=None,
    history_ids_sink: list[str] | None = None,
    result_out: dict[str, Any] | None = None,
    batch_calls: list[tuple[str, dict[str, dict]]] | None = None,
    rebuild_batches_for_limit: Callable[
        [int, dict[str, dict]], list[tuple[str, dict[str, dict]]] | None
    ] | None = None,
) -> str:
    """Execute one System One decision stage with flow tracking and history logging."""
    from modes import illustration_context_pipeline as pipeline

    started = time.time()
    meta = _decision_slot_metadata()
    execution_id = uuid.uuid4().hex
    if history_ids_sink is not None:
        if execution_id not in history_ids_sink:
            history_ids_sink.append(execution_id)
    else:
        pipeline._trace_append(execution_id)

    illustration_flow.llm_metadata(
        execution_id=execution_id,
        task_key=task_key,
        model=meta["model"],
        alias=meta["alias"],
        service=meta["service"],
        llm_slot=meta["slot"],
        layout_group=layout_group,
        layout_order=layout_order,
    )

    queue_subtask_group = pipeline._CALL_QUEUE_SUBTASK_GROUPS.get(call_name) or (
        layout_group,
        call_name,
    )

    async def _notify(event: dict) -> None:
        if not stream_notify:
            return
        payload = {
            **event,
            "execution_id": execution_id,
            "queue_subtask": {
                "group_id": queue_subtask_group[0],
                "group_label": queue_subtask_group[1],
                "index": 1,
                "total": 1,
            },
        }
        await stream_notify(payload)

    history_record: dict[str, Any] = {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "prompt_id": f"illustration_context:{call_name}",
        "call_name": call_name,
        "task_key": task_key,
        "model": meta["model"],
        "service": meta["service"],
        "input": deepcopy(messages),
        "output": "",
        "completion_tokens": 0,
        "prompt_tokens": 0,
        "elapsed": 0.0,
        "tps": 0.0,
        "ttft": 0.0,
        "history_id": execution_id,
        "execution_id": execution_id,
        "parent_execution_id": "",
        "phase": "primary",
        "llm_slot": meta["slot"],
        "attempt": 1,
        "total_attempts": 1,
        "attempt_id": execution_id,
        "finish_reason": "",
        "finish_message": "",
        "max_output_tokens": 0,
    }

    await _notify({
        "type": "start",
        "call_name": call_name,
        "model": meta["model"],
        "service": meta["service"],
        "llm_slot": meta["slot"],
    })

    work_queue: deque[tuple[str, dict[str, dict]]] = deque()
    current_max_tokens = SYSTEMONE_DEFAULT_MAX_TOKENS
    current_chunk_cap = SYSTEMONE_MAX_QUESTIONS
    rebuilt_limits: set[int] = set()
    total_chunks_sent = 0
    merged_answers: dict[str, Any] = {}
    total_input_tokens = 0
    total_output_tokens = 0
    total_cached_tokens = 0
    has_cached_tokens = False
    any_cached_estimated = False
    last_model = meta["model"]

    def _enqueue_batches(
        batches: list[tuple[str, dict[str, dict]]],
        *,
        max_q: int,
        limit_tokens: int,
        prepend: bool = False,
    ) -> None:
        token_budget = _safe_request_token_budget(limit_tokens)
        packed: list[tuple[str, dict[str, dict]]] = []
        for b_state, b_q in batches:
            for sub in _chunk_questions_for_budget(
                b_state,
                b_q,
                max_questions=max_q,
                token_budget=token_budget,
            ):
                packed.append((b_state, sub))
        if prepend:
            for item in reversed(packed):
                work_queue.appendleft(item)
        else:
            work_queue.extend(packed)

    initial_batches = batch_calls if batch_calls is not None else [(state, questions)]
    _enqueue_batches(
        initial_batches,
        max_q=current_chunk_cap,
        limit_tokens=current_max_tokens,
    )

    try:
        while work_queue:
            illustration_flow.raise_if_cancel_requested()
            chunk_state, raw_chunk = work_queue.popleft()
            chunk = {
                k: v for k, v in raw_chunk.items() if k not in merged_answers
            }
            if not chunk:
                continue
            chunk_usage: dict[str, Any] = {}
            usage_token = llm_service._usage_sink_ctx.set(chunk_usage)
            try:
                response = await llm_service.callSystemOne(
                    chunk_state,
                    chunk,
                    slot=llm_service.LLM_DECISION_SLOT,
                    log_history=True,
                    task_key=task_key,
                    call_name=call_name,
                )
            except llm_service.SystemOneError as exc:
                if not exc.is_token_limit_error:
                    raise
                effective_limit = (
                    min(current_max_tokens, exc.max_tokens)
                    if (exc.max_tokens and exc.max_tokens > 0)
                    else current_max_tokens
                )
                current_max_tokens = effective_limit
                est_chunk_q = _estimate_questions_tokens(chunk)
                state_too_large = bool(
                    exc.required_tokens is not None
                    and exc.max_tokens is not None
                    and (exc.required_tokens - int(est_chunk_q * 1.35)) >= exc.max_tokens
                )
                if len(chunk) > 1 and not state_too_large:
                    if (
                        exc.required_tokens is not None
                        and exc.max_tokens is not None
                        and est_chunk_q > 0
                    ):
                        excess = max(1, exc.required_tokens - exc.max_tokens)
                        per_q = max(1.0, est_chunk_q / len(chunk))
                        drop_count = math.ceil(
                            (excess + max(1024, int(exc.max_tokens * 0.05))) / per_q
                        )
                        new_cap = max(1, min(len(chunk) // 2, len(chunk) - drop_count))
                    else:
                        new_cap = max(1, len(chunk) // 2)
                    current_chunk_cap = min(current_chunk_cap, new_cap)
                    print(
                        f"[ILLUST_DECISION] System One 토큰 한도 초과({exc}) -> "
                        f"질문 청크 축소 재시도: {len(chunk)} -> {new_cap}"
                    )
                    old_remaining = list(work_queue)
                    work_queue.clear()
                    if old_remaining:
                        _enqueue_batches(
                            old_remaining,
                            max_q=current_chunk_cap,
                            limit_tokens=effective_limit,
                        )
                    for sub in reversed(_chunk_questions(chunk, new_cap)):
                        work_queue.appendleft((chunk_state, sub))
                    continue

                if (
                    rebuild_batches_for_limit is not None
                    and effective_limit not in rebuilt_limits
                ):
                    remaining_questions: dict[str, dict] = {}
                    for qk, qv in chunk.items():
                        if qk not in merged_answers:
                            remaining_questions[qk] = qv
                    for _, pending_q in work_queue:
                        for qk, qv in pending_q.items():
                            if qk not in merged_answers and qk not in remaining_questions:
                                remaining_questions[qk] = qv
                    rebuilt_limits.add(effective_limit)
                    rebuilt = rebuild_batches_for_limit(effective_limit, remaining_questions)
                    if rebuilt and any(
                        len(bs) < len(chunk_state) or len(bq) < len(chunk)
                        for bs, bq in rebuilt
                    ):
                        if any(len(bs) < len(chunk_state) for bs, _ in rebuilt):
                            current_chunk_cap = SYSTEMONE_MAX_QUESTIONS
                        work_queue.clear()
                        _enqueue_batches(
                            rebuilt,
                            max_q=current_chunk_cap,
                            limit_tokens=effective_limit,
                        )
                        print(
                            f"[ILLUST_DECISION] System One 토큰 한도 초과({exc}) -> "
                            f"경량/분할 상태로 재구성 후 재시도 "
                            f"(limit={effective_limit}, batches={len(work_queue)})"
                        )
                        continue
                raise

            finally:
                llm_service._usage_sink_ctx.reset(usage_token)

            total_chunks_sent += 1
            if isinstance(response.get("answers"), dict):
                merged_answers.update(response["answers"])
            usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
            in_tok = usage.get("input_tokens", usage.get("prompt_tokens"))
            out_tok = usage.get("output_tokens", usage.get("completion_tokens"))
            if isinstance(in_tok, (int, float)):
                total_input_tokens += int(in_tok)
            if isinstance(out_tok, (int, float)):
                total_output_tokens += int(out_tok)
            chunk_cached = chunk_usage.get("cached_tokens")
            chunk_cached_est = bool(chunk_usage.get("cached_tokens_estimated"))
            if chunk_cached is None:
                chunk_cached = llm_service._extract_cached_tokens(usage)
                chunk_cached_est = False
            if isinstance(chunk_cached, (int, float)) and not isinstance(chunk_cached, bool):
                total_cached_tokens += int(chunk_cached)
                has_cached_tokens = True
                if chunk_cached_est:
                    any_cached_estimated = True
            if str(response.get("model") or "").strip():
                last_model = str(response["model"]).strip()

        elapsed = max(0.0, time.time() - started)
        if has_cached_tokens and total_input_tokens > 0:
            total_cached_tokens = min(total_cached_tokens, total_input_tokens)
        cached_fields: dict[str, Any] = (
            {
                "cached_tokens": total_cached_tokens,
                **({"cached_tokens_estimated": True} if any_cached_estimated else {}),
            }
            if has_cached_tokens
            else {}
        )
        merged_usage: dict[str, Any] = {
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
        }
        if has_cached_tokens and not any_cached_estimated:
            merged_usage["cached_tokens"] = total_cached_tokens
        merged_result: dict[str, Any] = {
            "model": last_model,
            "answers": merged_answers,
            "usage": merged_usage,
            "chunks": total_chunks_sent,
        }
        if isinstance(result_out, dict):
            result_out["result"] = merged_result
        formatted_output = llm_service.format_systemone_result(merged_result)
        tps = total_output_tokens / elapsed if elapsed > 0 and total_output_tokens > 0 else 0.0

        illustration_flow.llm_metadata(
            model=last_model,
            tps=tps,
            prompt_tokens=total_input_tokens,
            completion_tokens=total_output_tokens,
            **cached_fields,
        )
        history_record.update({
            "model": last_model,
            "output": formatted_output,
            "prompt_tokens": total_input_tokens,
            "completion_tokens": total_output_tokens,
            "elapsed": round(elapsed, 3),
            "tps": round(tps, 1),
            "ttft": round(elapsed, 3),
            "finish_reason": "stop",
            **cached_fields,
        })
        await lighbd_service._log_lighbd_history_async(history_record)
        await _notify({
            "type": "done",
            "call_name": call_name,
            "model": last_model,
            "text": formatted_output,
            "prompt_tokens": total_input_tokens,
            "completion_tokens": total_output_tokens,
            "elapsed": elapsed,
            "tps": tps,
            "ttft": elapsed,
            **cached_fields,
        })
        return formatted_output
    except BaseException as exc:
        elapsed = max(0.0, time.time() - started)
        history_record.update({
            "error": str(exc),
            "elapsed": round(elapsed, 3),
            "finish_reason": "cancelled" if isinstance(exc, Exception) is False else "error",
        })
        try:
            await lighbd_service._log_lighbd_history_async(history_record)
        except Exception:
            pass
        try:
            await _notify({
                "type": "error",
                "call_name": call_name,
                "model": meta["model"],
                "error": str(exc),
            })
        except Exception:
            pass
        raise


def _decision_flow_messages(state: str, questions: dict[str, dict]) -> list[dict]:
    """Represent a System One call cleanly as flow-node input messages."""
    return [
        {"role": "user", "content": state},
        {
            "role": "system",
            "content": json.dumps(questions, ensure_ascii=False, indent=2),
        },
    ]


async def predict_registered_characters_with_decision_model(
    *,
    segmented_current: str,
    candidate_names: list[str],
    visual_profiles: dict[str, dict] | None,
    stream_notify=None,
    history_ids_sink: list[str] | None = None,
    call_name: str = DECISION_CHARACTER_CALL_NAME,
    threshold: float = CHARACTER_PRESENT_THRESHOLD,
) -> dict[str, Any]:
    """Predict which registered characters participate in CURRENT via System One.

    Returns a dictionary with:
    - ``base_state``: the exact ``state`` string sent to System One (reuse as the
      verbatim prefix of ``predict_profiles_with_decision_model`` for KV cache!).
    - ``selected_names``: ordered list of confirmed registered canonical names.
    - ``probabilities``: mapping of ``canonical_name -> probability``.
    - ``raw_output``: formatted System One summary string.
    - ``parsed``: character-stage result dict matching ``_run_character_resolution``
      without ``scene_plan``/``npc_candidates``.
    """
    from modes import illustration_context_pipeline as pipeline

    current_names = list(dict.fromkeys(
        str(name or "").strip() for name in (candidate_names or []) if str(name or "").strip()
    ))
    selected_profiles = pipeline._selected_visual_profiles(
        visual_profiles,
        current_names,
        multiple_only=False,
    )
    selected_roster = list(selected_profiles)
    registered_aliases = registered_aliases_from_profiles(selected_profiles)
    persona_context = pipeline._persona_identity_context(selected_profiles, selected_roster)
    identity_entries = _extract_character_identity_entries(
        selected_profiles,
        selected_roster,
        registered_aliases,
    )
    if not selected_roster:
        base_state = build_decision_base_state(
            segmented_current=segmented_current,
            persona_context=persona_context,
        )
        print("[ILLUST_DECISION:CHARACTER] 등록 캐릭터가 없어 판단 모델 호출 건너뜀")
        return {
            "base_state": base_state,
            "selected_names": [],
            "probabilities": {},
            "raw_output": "",
            "parsed": pipeline._empty_profile_result(),
        }

    entry_by_name = {entry["name"]: entry for entry in identity_entries}
    questions: dict[str, dict] = {}
    key_to_name: dict[str, str] = {}
    entry_by_qkey: dict[str, dict[str, Any]] = {}
    for index, name in enumerate(selected_roster):
        qkey = f"char_{index}"
        key_to_name[qkey] = name
        entry = entry_by_name.get(name)
        if entry is not None:
            entry_by_qkey[qkey] = entry
        aliases = (
            list(entry.get("aliases") or ())
            if entry is not None
            else [
                str(alias).strip()
                for alias in (registered_aliases.get(name) or ())
                if str(alias or "").strip() and str(alias).strip().casefold() != name.casefold()
            ]
        )
        alias_hint = (
            f" (aliases: {', '.join(aliases)})"
            if aliases
            else ""
        )
        is_persona = bool((selected_profiles.get(name) or {}).get("is_persona") is True)
        persona_hint = (
            " Configured user persona: first-person user/player self-reference counts as participation."
            if is_persona
            else ""
        )
        questions[qkey] = {
            "type": "noul",
            "instructions": (
                f"Does registered character '{name}'{alias_hint} actively participate in FULL CURRENT CONTEXT SEGMENTS "
                "(physically present, acting, speaking, addressed, or visually depicted)? "
                "Resolve aliases, titles, pronouns, and delayed identity reveals from CURRENT only; "
                "false if only mentioned in memory/dialogue/rumor, absent, or a different unregistered person."
                + persona_hint
            ),
            "criteria": {
                "true": f"'{name}' actively participates in at least one CURRENT segment.",
                "false": f"'{name}' does not participate in CURRENT (absent, only mentioned, or a different person).",
            },
        }

    current_only_base_state = build_decision_base_state(
        segmented_current=segmented_current,
        persona_context=persona_context,
    )

    def _build_scoped_batches(
        target_limit: int,
        target_questions: dict[str, dict],
    ) -> list[tuple[str, dict[str, dict]]]:
        req_budget = _safe_request_token_budget(target_limit)
        prefix_tokens = (
            _estimate_systemone_text_tokens(current_only_base_state)
            + SYSTEMONE_BASE_OVERHEAD_TOKENS
        )
        include_desc = (req_budget - prefix_tokens) >= 12000
        batches: list[tuple[str, dict[str, dict]]] = []
        cur_entries: list[dict[str, Any]] = []
        cur_questions: dict[str, dict] = {}
        cur_q_tokens = 0
        for qkey, qspec in target_questions.items():
            entry = entry_by_qkey.get(qkey)
            q_tokens = _estimate_question_tokens(qkey, qspec)
            if cur_questions:
                cand_entries = (
                    [*cur_entries, entry] if entry is not None else cur_entries
                )
                cand_dir = _format_compact_character_directory(
                    cand_entries,
                    include_descriptions=include_desc,
                )
                cand_dir_tokens = _estimate_systemone_text_tokens(cand_dir)
                if (
                    len(cur_questions) >= SYSTEMONE_MAX_QUESTIONS
                    or prefix_tokens + cand_dir_tokens + cur_q_tokens + q_tokens > req_budget
                ):
                    batch_dir = _format_compact_character_directory(
                        cur_entries,
                        include_descriptions=include_desc,
                    )
                    batch_state = build_decision_base_state(
                        segmented_current=segmented_current,
                        persona_context=persona_context,
                        character_directory=batch_dir,
                        current_first=True,
                    )
                    batches.append((batch_state, cur_questions))
                    cur_entries = []
                    cur_questions = {}
                    cur_q_tokens = 0
            if entry is not None:
                cur_entries.append(entry)
            cur_questions[qkey] = qspec
            cur_q_tokens += q_tokens
        if cur_questions:
            batch_dir = _format_compact_character_directory(
                cur_entries,
                include_descriptions=include_desc,
            )
            batch_state = build_decision_base_state(
                segmented_current=segmented_current,
                persona_context=persona_context,
                character_directory=batch_dir,
                current_first=True,
            )
            batches.append((batch_state, cur_questions))
        return batches

    state_budget = _safe_state_token_budget(SYSTEMONE_DEFAULT_MAX_TOKENS)
    full_dir = _format_compact_character_directory(
        identity_entries,
        include_descriptions=True,
    )
    full_state = build_decision_base_state(
        segmented_current=segmented_current,
        persona_context=persona_context,
        character_directory=full_dir,
    )
    batch_calls: list[tuple[str, dict[str, dict]]] | None = None
    if _estimate_systemone_text_tokens(full_state) <= state_budget:
        base_state = full_state
    else:
        alias_dir = _format_compact_character_directory(
            identity_entries,
            include_descriptions=False,
        )
        alias_state = build_decision_base_state(
            segmented_current=segmented_current,
            persona_context=persona_context,
            character_directory=alias_dir,
        )
        if _estimate_systemone_text_tokens(alias_state) <= state_budget:
            base_state = alias_state
            print(
                "[ILLUST_DECISION:CHARACTER] 전체 디렉터리 토큰 예산 초과 -> "
                f"별칭 전용 경량 디렉터리로 전환 (roster={len(selected_roster)})"
            )
        else:
            base_state = current_only_base_state
            batch_calls = _build_scoped_batches(SYSTEMONE_DEFAULT_MAX_TOKENS, questions)
            print(
                "[ILLUST_DECISION:CHARACTER] 디렉터리 토큰 예산 초과 -> "
                f"현재 문맥 우선 분할 배치로 전환 (roster={len(selected_roster)}, batches={len(batch_calls)})"
            )

    active_base_state = [base_state]

    def _rebuild_character_batches(
        limit_tokens: int,
        remaining_questions: dict[str, dict],
    ) -> list[tuple[str, dict[str, dict]]] | None:
        if not remaining_questions:
            return None
        active_base_state[0] = current_only_base_state
        return _build_scoped_batches(limit_tokens, remaining_questions)

    result_box: dict[str, Any] = {}
    raw_output = await _invoke_decision_flow_call(
        call_name,
        _decision_flow_messages(base_state, questions),
        state=base_state,
        questions=questions,
        task_key="illustration_character_resolve",
        layout_group="character_resolve",
        layout_order=0,
        stream_notify=stream_notify,
        history_ids_sink=history_ids_sink,
        result_out=result_box,
        batch_calls=batch_calls,
        rebuild_batches_for_limit=_rebuild_character_batches,
    )
    answers = (result_box.get("result") or {}).get("answers") or {}

    confirmed_names: list[str] = []
    probabilities: dict[str, float] = {}
    for qkey, canonical_name in key_to_name.items():
        present, prob = _parse_noul_answer(answers.get(qkey), threshold=threshold)
        probabilities[canonical_name] = prob
        if present:
            confirmed_names.append(canonical_name)

    parsed = pipeline._materialize_profile_character_records(
        [
            {"name": name, "in_history": False, "profile_timeline": []}
            for name in confirmed_names
        ],
        selected_profiles,
    )
    print(
        f"[ILLUST_DECISION:CHARACTER] 판단 완료: roster={len(selected_roster)}, "
        f"selected={confirmed_names}, "
        f"scores={{{', '.join(f'{k}: {v:.2f}' for k, v in probabilities.items())}}}"
    )
    return {
        "base_state": active_base_state[0],
        "selected_names": confirmed_names,
        "probabilities": probabilities,
        "raw_output": raw_output,
        "parsed": parsed,
    }


async def predict_profiles_with_decision_model(
    *,
    segmented_current: str,
    candidate_names: list[str],
    previous_state: dict | None,
    visual_profiles: dict[str, dict] | None,
    anchors: list[str] | None = None,
    base_state: str | None = None,
    static_prefix: str | None = None,
    prebuilt_state: str | None = None,
    prior_resolved_in_reply: dict[str, str] | None = None,
    single_snapshot: bool = False,
    stream_notify=None,
    history_ids_sink: list[str] | None = None,
    call_name: str = DECISION_PROFILE_CALL_NAME,
    timeline_call_name: str = DECISION_PROFILE_TIMELINE_CALL_NAME,
    change_threshold: float = PROFILE_CHANGE_THRESHOLD,
) -> tuple[str, dict]:
    """Predict visual profiles for appearing multi-profile characters via System One.

    - When ``static_prefix`` is supplied (Simple Mode), ``profile_state`` places
      the session-invariant catalog prefix FIRST and appends the monotonically
      growing ``segmented_current`` at the end so every cut/batch in the same
      reply hits the KV prefix cache of all earlier cuts byte-for-byte.
    - When ``base_state`` is supplied (non-simple mode from
      ``predict_registered_characters_with_decision_model``), ``profile_state``
      appends tracked continuity and the profile catalog strictly after
      ``base_state`` so KV cache is preserved across Call 1 -> Call 2.
    - When ``single_snapshot=True`` (single-cut simple mode), issues exactly 1
      ``choice`` question per multi-profile character (no transition check call).
    - Otherwise issues ``start`` (``choice``) + ``has_change`` (``noul``) per
      multi-profile character. If any character has ``has_change >= change_threshold``
      and ``anchors`` is non-empty, immediately issues a cached follow-up call
      using the exact same ``profile_state`` to resolve per-anchor transitions.
    - Returns ``(raw_output_json, parsed_profile_result)`` matching
      ``_run_profile_resolution``.
    """
    from modes import illustration_context_pipeline as pipeline
    from modes.illustration_scene_pipeline import fill_state_table

    selected_profiles = pipeline._selected_visual_profiles(
        visual_profiles,
        candidate_names,
        multiple_only=True,
    )
    if not selected_profiles:
        print("[ILLUST_DECISION:PROFILE] 다중 프로필 판정 대상이 없어 판단 모델 호출 건너뜀")
        return "", pipeline._empty_profile_result()

    target_names = list(selected_profiles)
    ordered_anchors = [
        str(anchor or "").strip().upper()
        for anchor in (anchors or [])
        if str(anchor or "").strip()
    ]
    tracked_state = pipeline._profile_state_for_prompt(
        previous_state,
        target_names,
        selected_profiles,
    )
    if prebuilt_state is not None:
        profile_state = str(prebuilt_state)
    elif static_prefix is not None:
        profile_state = build_simple_decision_profile_state(
            static_prefix=static_prefix,
            segmented_current=segmented_current,
        )
    else:
        catalog = _build_decision_profile_catalog(selected_profiles)
        if base_state is None:
            persona_context = pipeline._persona_identity_context(selected_profiles, target_names)
            effective_base_state = build_decision_base_state(
                segmented_current=segmented_current,
                selected_names=None,
                persona_context=persona_context,
            )
        else:
            effective_base_state = base_state
        profile_state = build_decision_profile_state(
            base_state=effective_base_state,
            tracked_state=tracked_state,
            catalog=catalog,
        )

    minimal_profile_state_cache: list[str] = []

    def _minimal_profile_state() -> str:
        if not minimal_profile_state_cache:
            minimal_persona = pipeline._persona_identity_context(selected_profiles, target_names)
            minimal_base = build_decision_base_state(
                segmented_current=segmented_current,
                selected_names=None,
                persona_context=minimal_persona,
            )
            minimal_profile_state_cache.append(
                build_decision_profile_state(
                    base_state=minimal_base,
                    tracked_state=tracked_state,
                    catalog=_build_decision_profile_catalog(selected_profiles),
                )
            )
        return minimal_profile_state_cache[0]

    if _estimate_systemone_text_tokens(profile_state) > _safe_state_token_budget(SYSTEMONE_DEFAULT_MAX_TOKENS):
        minimal_state = _minimal_profile_state()
        if _estimate_systemone_text_tokens(minimal_state) < _estimate_systemone_text_tokens(profile_state):
            print("[ILLUST_DECISION:PROFILE] 상태 토큰 예산 초과로 경량 프로필 상태로 전환")
            profile_state = minimal_state

    def _rebuild_profile_batches(
        limit_tokens: int,
        remaining_questions: dict[str, dict],
    ) -> list[tuple[str, dict[str, dict]]] | None:
        minimal_state = _minimal_profile_state()
        if len(minimal_state) < len(profile_state) and remaining_questions:
            return [(minimal_state, remaining_questions)]
        return None

    is_simple_batched = (static_prefix is not None) or (prebuilt_state is not None)
    per_char_meta: dict[str, dict[str, Any]] = {}
    stage1_questions: dict[str, dict] = {}
    ask_change = (not single_snapshot) and bool(ordered_anchors)
    ask_end_choice = ask_change and len(ordered_anchors) >= 2
    first_anchor_label = ordered_anchors[0] if ordered_anchors else "CURRENT"
    last_anchor_label = ordered_anchors[-1] if ordered_anchors else "CURRENT"
    anchor_range_label = (
        f"{ordered_anchors[0]} through {ordered_anchors[-1]}"
        if len(ordered_anchors) > 4
        else ", ".join(ordered_anchors)
    )
    reply_resolved_by_folded = {
        str(k or "").strip().casefold(): str(v or "").strip()
        for k, v in (prior_resolved_in_reply or {}).items()
        if str(k or "").strip() and str(v or "").strip()
    }

    segment_image_refs, segment_order = _extract_segment_image_refs(segmented_current or profile_state)
    ordered_anchor_set = set(ordered_anchors) if ordered_anchors else None

    for index, name in enumerate(target_names):
        char_profiles = selected_profiles[name]
        tracked_entry = tracked_state.get(name) or {}
        tracked_id = str(tracked_entry.get("active_visual_profile_id") or "").strip()
        reply_prior_id = reply_resolved_by_folded.get(name.casefold(), "")
        effective_prior_id = reply_prior_id or tracked_id
        raw_valid_ids = {
            str(p.get("id") or "").strip()
            for p in (char_profiles.get("profiles") or [])
            if isinstance(p, dict) and str(p.get("id") or "").strip()
        }
        char_img_matches = _collect_character_image_hint_matches(
            segment_image_refs,
            char_profiles,
            raw_valid_ids,
        )
        if single_snapshot:
            criteria_img_match = _latest_image_hint_match(
                char_img_matches,
                segment_order=segment_order,
                upto_anchor=last_anchor_label,
            )
        elif is_simple_batched and ordered_anchors and first_anchor_label != "C001":
            criteria_img_match = _latest_image_hint_match(
                char_img_matches,
                segment_order=segment_order,
                upto_anchor=first_anchor_label,
            )
        else:
            criteria_img_match = _earliest_image_hint_match(
                char_img_matches,
                allowed_anchors=ordered_anchor_set,
            )
        criteria, valid_ids, default_id = _profile_choice_criteria(
            char_profiles,
            tracked_profile_id=tracked_id,
            reply_prior_profile_id=reply_prior_id,
            matched_image_profile_id=(criteria_img_match[2] if criteria_img_match else ""),
            matched_image_anchor=(criteria_img_match[0] if criteria_img_match else ""),
        )
        fallback_id = effective_prior_id if effective_prior_id in valid_ids else default_id
        ask_snapshot_change = single_snapshot and bool(reply_prior_id and reply_prior_id in valid_ids)
        start_qkey = f"p{index}_start"
        end_qkey = f"p{index}_end"
        change_qkey = f"p{index}_changed"
        per_char_meta[name] = {
            "index": index,
            "criteria": criteria,
            "valid_ids": valid_ids,
            "default_id": default_id,
            "tracked_id": effective_prior_id,
            "pre_reply_tracked_id": tracked_id,
            "reply_prior_id": reply_prior_id,
            "char_img_matches": char_img_matches,
            "ask_snapshot_change": ask_snapshot_change,
            "fallback_id": fallback_id,
            "start_qkey": start_qkey,
            "end_qkey": end_qkey,
            "change_qkey": change_qkey,
        }
        if len(valid_ids) < 2:
            continue

        if reply_prior_id and reply_prior_id in valid_ids:
            if tracked_id and tracked_id != reply_prior_id:
                continuity_hint = (
                    f" An earlier cut in this same reply already resolved '{name}' to '{reply_prior_id}', "
                    f"superseding the pre-reply tracked state ('{tracked_id}'); preserve '{reply_prior_id}' "
                    "unless a later segment explicitly completes a transition or depicts "
                    f"'{name}' in a different registered profile after a scene shift/time skip."
                )
            else:
                continuity_hint = (
                    f" An earlier cut in this same reply already resolved '{name}' to '{reply_prior_id}'; "
                    f"preserve '{reply_prior_id}' unless a later segment explicitly completes a transition "
                    f"or depicts '{name}' in a different registered profile after a scene shift/time skip."
                )
        elif tracked_id:
            continuity_hint = (
                f" Pre-reply tracked profile: '{tracked_id}' (only preserve if still valid for CURRENT "
                "setting/state; never keep a civilian/casual tracked profile when CURRENT is an on-campus "
                "school/classroom scene)."
            )
        else:
            continuity_hint = f" Use '{default_id}' only if CURRENT provides no setting, role, or form cues."
        attire_rule = (
            " Apply this strict priority order: "
            "(1) Story state & form first (normal vs. corrupted vs. overcome; untransformed vs. transformed). "
            "(2) Scene setting & role next: when an untransformed student character appears inside a school or "
            "classroom with classmates during school/after-school hours, select their matching school-uniform profile "
            "(not a civilian/casual profile) UNLESS the narrative explicitly states they changed out of their school "
            "uniform or describes multiple distinct casual garments (e.g., hat + crop top + shorts). "
            "Mentioning only one outer layer or athletic jacket (such as a track jacket, hoodie, cardigan, or coat) "
            "in a classroom does NOT switch a school-uniform profile to a civilian casual profile. "
            "Conversely, outside school (off-campus street, park, home) or after explicitly changing out of uniform, "
            "select the matching civilian/casual profile."
        )
        if single_snapshot:
            snapshot_img_note = _format_image_hint_snapshot_note(
                name,
                criteria_img_match,
                target_anchor=last_anchor_label,
            )
            stage1_questions[start_qkey] = {
                "type": "choice",
                "instructions": (
                    f"Select the active registered visual profile for '{name}' at the end of '{last_anchor_label}' "
                    "in FULL CURRENT CONTEXT SEGMENTS. Use each profile's label and selection guide as the semantic "
                    "contract, and apply any completed visual/form transition or later-scene reappearance in a "
                    "different profile established up through this segment. Ignore attempted, resisted, interrupted, "
                    "or merely threatened changes, and treat ordinary outfit adjustments or outer-layer removal as "
                    "wardrobe unless a profile's guide explicitly requires it."
                    + attire_rule
                    + continuity_hint
                    + snapshot_img_note
                ),
                "criteria": criteria,
            }
            if ask_snapshot_change:
                prior_prof = profile_by_id(char_profiles, reply_prior_id)
                prior_label = _display_profile_label(prior_prof, reply_prior_id)
                stage1_questions[change_qkey] = {
                    "type": "noul",
                    "instructions": (
                        f"Between the earlier cut in this reply where '{name}' was resolved to '{reply_prior_id}' ({prior_label}) "
                        f"and the end of segment [{last_anchor_label}], did '{name}' actually complete a transition to a different "
                        "registered visual profile (transformation, state change, or full outfit change), reappear after a scene "
                        "shift/time skip in a different registered profile, or show a newer matched sprite tag for a different profile? "
                        "Answer false if this is the same continuous scene with no completed profile change (including mentioning an "
                        "outer layer/jacket/accessory, minor wardrobe adjustments, or attempted/interrupted changes)."
                        + snapshot_img_note
                    ),
                    "criteria": {
                        "true": (
                            f"By the end of [{last_anchor_label}], '{name}' completed a profile transition, reappeared after a "
                            f"scene shift/time skip in a different profile, or showed a newer matched sprite tag differing from '{reply_prior_id}'."
                        ),
                        "false": (
                            f"'{name}' remains in '{reply_prior_id}' ({prior_label}) in the same continuous scene with no completed "
                            "transition or newer conflicting sprite tag."
                        ),
                    },
                }
        else:
            start_scope = (
                f"entering segment [{first_anchor_label}] (immediately before any new transition completes inside [{first_anchor_label}])"
                if (is_simple_batched and ordered_anchors and first_anchor_label != "C001")
                else f"START (when '{name}' first participates or is depicted in FULL CURRENT CONTEXT SEGMENTS, before any later mid-turn transition completes)"
            )
            start_img_note = _format_image_hint_snapshot_note(
                name,
                criteria_img_match,
                target_anchor=first_anchor_label,
            )
            stage1_questions[start_qkey] = {
                "type": "choice",
                "instructions": (
                    f"Select the active registered visual profile for '{name}' at {start_scope}. "
                    "Use each profile's label and selection guide as the semantic contract."
                    + attire_rule
                    + continuity_hint
                    + start_img_note
                ),
                "criteria": criteria,
            }
            if ask_end_choice:
                end_img_match = _latest_image_hint_match(
                    char_img_matches,
                    segment_order=segment_order,
                    upto_anchor=last_anchor_label,
                    allowed_anchors=ordered_anchor_set,
                )
                end_img_note = _format_image_hint_snapshot_note(
                    name,
                    end_img_match,
                    target_anchor=last_anchor_label,
                )
                stage1_questions[end_qkey] = {
                    "type": "choice",
                    "instructions": (
                        f"Select the active registered visual profile for '{name}' at the END of the final segment among "
                        f"{anchor_range_label} in FULL CURRENT CONTEXT SEGMENTS where '{name}' is depicted or "
                        "actively participates (reflecting any completed on-screen transformation, state/form shift, OR "
                        "later-scene/time-skip reappearance already wearing a different registered profile's form or outfit). "
                        f"Use each profile's label and selection guide as the semantic contract. If '{name}' remains in the same "
                        "profile through their final appearance, select that same profile."
                        + attire_rule
                        + continuity_hint
                        + end_img_note
                    ),
                    "criteria": criteria,
                }
            if ask_change:
                change_img_note = _format_image_hint_change_note(
                    name,
                    char_img_matches,
                    allowed_anchors=ordered_anchor_set,
                )
                stage1_questions[change_qkey] = {
                    "type": "noul",
                    "instructions": (
                        f"Across target segments {anchor_range_label} in FULL CURRENT CONTEXT SEGMENTS, does '{name}' "
                        "ever appear in or transition to a DIFFERENT registered visual profile listed in the catalog compared to "
                        "their starting profile for these target segments? "
                        f"Answer true if EITHER: (1) '{name}' completes an on-screen transformation, state change, or form/outfit "
                        f"shift satisfying another registered profile's selection guide, OR (2) '{name}' reappears in a later "
                        "segment (such as after a scene shift or time skip) already in a different registered profile's form or "
                        "outfit (for example, school uniform in an earlier scene vs. casual clothes or magical girl form in a "
                        "later scene). "
                        f"Answer false only if '{name}' stays in the same registered profile across all appearances in these "
                        "segments (including attempted, partial, resisted, or interrupted changes, or ordinary wardrobe damage/"
                        "layer removal or outer-layer mention that still matches the same profile)."
                        + change_img_note
                    ),
                    "criteria": {
                        "true": (
                            f"In at least one later segment among {anchor_range_label}, '{name}' completes a "
                            "transition to or reappears in a DIFFERENT registered visual profile than their starting profile."
                        ),
                        "false": (
                            f"Across all of {anchor_range_label}, '{name}' remains in the same starting visual "
                            "profile with no completed transition or shift to another registered profile."
                        ),
                    },
                }

    if not stage1_questions:
        return "", pipeline._empty_profile_result()

    stage1_box: dict[str, Any] = {}
    await _invoke_decision_flow_call(
        call_name,
        _decision_flow_messages(profile_state, stage1_questions),
        state=profile_state,
        questions=stage1_questions,
        task_key="illustration_profile_resolve",
        layout_group="profile_resolve",
        layout_order=0,
        stream_notify=stream_notify,
        history_ids_sink=history_ids_sink,
        result_out=stage1_box,
        rebuild_batches_for_limit=_rebuild_profile_batches,
    )
    stage1_answers = (stage1_box.get("result") or {}).get("answers") or {}

    start_choices: dict[str, tuple[str, float, float]] = {}
    end_choices: dict[str, str] = {}
    changing_names: list[str] = []
    change_probs: dict[str, float] = {}
    preserved_prior_info: dict[str, tuple[str, float, float, float]] = {}

    for name in target_names:
        meta = per_char_meta[name]
        valid_ids = meta["valid_ids"]
        fallback_id = meta["fallback_id"]
        if len(valid_ids) < 2:
            start_choices[name] = (fallback_id, 1.0, 1.0)
            continue
        start_answer = stage1_answers.get(meta["start_qkey"])
        chosen_id, prob, conf = _parse_choice_answer(
            start_answer,
            valid_ids=valid_ids,
            fallback_id=fallback_id,
        )
        start_choices[name] = (chosen_id, prob, conf)
        if single_snapshot and meta.get("ask_snapshot_change"):
            has_change, change_prob = _parse_noul_answer(
                stage1_answers.get(meta["change_qkey"]),
                threshold=change_threshold,
            )
            change_probs[name] = change_prob
            reply_prior_id = meta["reply_prior_id"]
            if chosen_id != reply_prior_id:
                in_anchor_match = _latest_image_hint_in_anchor(
                    meta["char_img_matches"],
                    last_anchor_label,
                )
                direct_anchor_sprite_switch = bool(
                    in_anchor_match and in_anchor_match[2] == chosen_id
                )
                overwhelming_evidence = (
                    prob >= SINGLE_SNAPSHOT_OVERRIDE_PROB
                    and conf >= SINGLE_SNAPSHOT_OVERRIDE_CONF
                )
                if not has_change and not direct_anchor_sprite_switch and not overwhelming_evidence:
                    probs_map = (
                        start_answer.get("probabilities")
                        if isinstance(start_answer, dict) and isinstance(start_answer.get("probabilities"), dict)
                        else {}
                    )
                    raw_prior_prob = probs_map.get(reply_prior_id)
                    reply_prior_prob = (
                        max(0.0, min(1.0, float(raw_prior_prob)))
                        if isinstance(raw_prior_prob, (int, float)) and not isinstance(raw_prior_prob, bool)
                        else max(0.0, 1.0 - prob)
                    )
                    start_choices[name] = (reply_prior_id, reply_prior_prob, conf)
                    preserved_prior_info[name] = (chosen_id, prob, conf, change_prob)
                    print(
                        f"[ILLUST_DECISION:PROFILE] 단일 컷 연속성 유지: "
                        f"character={name!r}, kept={reply_prior_id!r}, rejected={chosen_id!r} "
                        f"(p={prob:.2f}, conf={conf:.2f}, change_p={change_prob:.2f})"
                    )
            continue
        end_id = ""
        if ask_end_choice and meta["end_qkey"] in stage1_questions:
            end_id, _end_prob, _end_conf = _parse_choice_answer(
                stage1_answers.get(meta["end_qkey"]),
                valid_ids=valid_ids,
                fallback_id=chosen_id,
            )
            end_choices[name] = end_id
        if ask_change:
            has_change, change_prob = _parse_noul_answer(
                stage1_answers.get(meta["change_qkey"]),
                threshold=change_threshold,
            )
            change_probs[name] = change_prob
            if has_change or (end_id and end_id != chosen_id):
                changing_names.append(name)

    # Cached Call 2b: reuse exact same ``profile_state`` when any character transitioned mid-turn.
    # For long chapters (>24 slots), use coarse-to-fine search so flat regions are not probed slot-by-slot,
    # keeping token usage & latency ~4-5x smaller and eliminating 1-slot flat-region jitter blips.
    resolved_anchor_results: dict[tuple[str, str], tuple[str, float, float]] = {}
    table_node_label = call_name
    start_ref_label = (
        f"entering [{first_anchor_label}]"
        if (is_simple_batched and ordered_anchors and first_anchor_label != "C001")
        else "START"
    )
    if changing_names and ordered_anchors:
        total_anchors = len(ordered_anchors)
        if total_anchors <= 24:
            stage2_questions: dict[str, dict] = {}
            timeline_qkeys: dict[tuple[str, str], str] = {}
            for name in changing_names:
                meta = per_char_meta[name]
                idx = meta["index"]
                start_id = start_choices[name][0]
                for anchor in ordered_anchors:
                    qkey = f"p{idx}_{anchor}"
                    timeline_qkeys[(name, anchor)] = qkey
                    anchor_img_note = _format_image_hint_snapshot_note(
                        name,
                        _latest_image_hint_match(
                            meta["char_img_matches"],
                            segment_order=segment_order,
                            upto_anchor=anchor,
                        ),
                        target_anchor=anchor,
                    )
                    stage2_questions[qkey] = {
                        "type": "choice",
                        "instructions": (
                            f"Select the active registered visual profile for '{name}' immediately after segment [{anchor}] "
                            f"finishes in FULL CURRENT CONTEXT SEGMENTS (starting from '{start_id}' at {start_ref_label}). "
                            "Reflect any transition already completed by the end of this segment OR any scene-shift/time-skip "
                            f"reappearance in this segment where '{name}' is depicted in a different registered profile's form "
                            f"or outfit. Do not anticipate a later segment's change early; when '{name}' is absent or unchanged "
                            "in this segment, preserve the previous segment's profile."
                            + anchor_img_note
                        ),
                        "criteria": meta["criteria"],
                    }
            stage2_box: dict[str, Any] = {}
            await _invoke_decision_flow_call(
                timeline_call_name,
                _decision_flow_messages(profile_state, stage2_questions),
                state=profile_state,
                questions=stage2_questions,
                task_key="illustration_profile_resolve",
                layout_group="profile_resolve",
                layout_order=1,
                stream_notify=stream_notify,
                history_ids_sink=history_ids_sink,
                result_out=stage2_box,
                rebuild_batches_for_limit=_rebuild_profile_batches,
            )
            timeline_answers = (stage2_box.get("result") or {}).get("answers") or {}
            for name in changing_names:
                meta = per_char_meta[name]
                current_pid = start_choices[name][0]
                for anchor in ordered_anchors:
                    qkey = timeline_qkeys[(name, anchor)]
                    seg_id, seg_prob, seg_conf = _parse_choice_answer(
                        timeline_answers.get(qkey),
                        valid_ids=meta["valid_ids"],
                        fallback_id=current_pid,
                    )
                    resolved_anchor_results[(name, anchor)] = (seg_id, seg_prob, seg_conf)
                    current_pid = seg_id
        else:
            per_char_budget = max(8, min(16, SYSTEMONE_MAX_QUESTIONS // max(1, len(changing_names))))
            coarse_indices = _select_coarse_anchor_indices(total_anchors, max_points=per_char_budget)
            coarse_questions: dict[str, dict] = {}
            coarse_qkeys: dict[tuple[str, int], str] = {}
            for name in changing_names:
                meta = per_char_meta[name]
                idx = meta["index"]
                start_id = start_choices[name][0]
                for a_idx in coarse_indices:
                    anchor = ordered_anchors[a_idx]
                    qkey = f"p{idx}_c_{anchor}"
                    coarse_qkeys[(name, a_idx)] = qkey
                    anchor_img_note = _format_image_hint_snapshot_note(
                        name,
                        _latest_image_hint_match(
                            meta["char_img_matches"],
                            segment_order=segment_order,
                            upto_anchor=anchor,
                        ),
                        target_anchor=anchor,
                    )
                    coarse_questions[qkey] = {
                        "type": "choice",
                        "instructions": (
                            f"Select the active registered visual profile for '{name}' immediately after segment [{anchor}] "
                            f"finishes in FULL CURRENT CONTEXT SEGMENTS (starting from '{start_id}' at {start_ref_label}). "
                            "Reflect any transition already completed by the end of this segment OR any scene-shift/time-skip "
                            f"reappearance by this segment where '{name}' is depicted in a different registered profile's form "
                            f"or outfit. Do not anticipate a later segment's change early; when '{name}' is absent or unchanged "
                            "up through this segment, preserve the previous profile."
                            + anchor_img_note
                        ),
                        "criteria": meta["criteria"],
                    }
            coarse_box: dict[str, Any] = {}
            await _invoke_decision_flow_call(
                timeline_call_name,
                _decision_flow_messages(profile_state, coarse_questions),
                state=profile_state,
                questions=coarse_questions,
                task_key="illustration_profile_resolve",
                layout_group="profile_resolve",
                layout_order=1,
                stream_notify=stream_notify,
                history_ids_sink=history_ids_sink,
                result_out=coarse_box,
                rebuild_batches_for_limit=_rebuild_profile_batches,
            )
            coarse_answers = (coarse_box.get("result") or {}).get("answers") or {}

            fine_questions: dict[str, dict] = {}
            fine_qmeta: dict[str, tuple[str, str, list[str], str]] = {}
            fine_brackets: list[tuple[str, list[str], str, str, float, float]] = []
            for name in changing_names:
                meta = per_char_meta[name]
                idx = meta["index"]
                prev_idx = -1
                prev_id, prev_prob, prev_conf = start_choices[name]
                found_bracket = False
                for a_idx in coarse_indices:
                    anchor = ordered_anchors[a_idx]
                    qkey = coarse_qkeys[(name, a_idx)]
                    seg_id, seg_prob, seg_conf = _parse_choice_answer(
                        coarse_answers.get(qkey),
                        valid_ids=meta["valid_ids"],
                        fallback_id=prev_id,
                    )
                    resolved_anchor_results[(name, anchor)] = (seg_id, seg_prob, seg_conf)
                    interior_start = max(0, prev_idx + 1)
                    if seg_id == prev_id:
                        for k in range(interior_start, a_idx):
                            resolved_anchor_results[(name, ordered_anchors[k])] = (prev_id, prev_prob, prev_conf)
                    else:
                        found_bracket = True
                        left_label = ordered_anchors[prev_idx] if prev_idx >= 0 else start_ref_label
                        pair_ids = [prev_id, seg_id]
                        pair_criteria = {
                            pid: meta["criteria"][pid]
                            for pid in pair_ids
                            if pid in meta["criteria"]
                        }
                        bracket_anchors = [ordered_anchors[k] for k in range(interior_start, a_idx)]
                        if bracket_anchors:
                            fine_brackets.append((name, bracket_anchors, prev_id, seg_id, prev_prob, seg_prob))
                        for fine_anchor in bracket_anchors:
                            fqkey = f"p{idx}_f_{fine_anchor}"
                            fine_qmeta[fqkey] = (name, fine_anchor, pair_ids, prev_id)
                            fine_img_note = _format_image_hint_snapshot_note(
                                name,
                                _latest_image_hint_match(
                                    meta["char_img_matches"],
                                    segment_order=segment_order,
                                    upto_anchor=fine_anchor,
                                ),
                                target_anchor=fine_anchor,
                            )
                            fine_questions[fqkey] = {
                                "type": "choice",
                                "instructions": (
                                    f"Between [{left_label}] (profile '{prev_id}') and [{anchor}] (profile '{seg_id}'), "
                                    f"'{name}' switches from '{prev_id}' to '{seg_id}'. Immediately after segment "
                                    f"[{fine_anchor}] finishes in FULL CURRENT CONTEXT SEGMENTS, has '{name}' ALREADY "
                                    f"switched to / appeared in '{seg_id}', or is '{name}' still in '{prev_id}'? "
                                    "Do not anticipate a change that occurs in a later segment."
                                    + fine_img_note
                                ),
                                "criteria": pair_criteria,
                            }
                    prev_idx, prev_id, prev_prob, prev_conf = a_idx, seg_id, seg_prob, seg_conf

                # If coarse checkpoints missed a short A->B->A excursion while noul flagged a change,
                # probe the midpoint of each gap once with the full profile criteria.
                if not found_bracket and change_probs.get(name, 0.0) >= change_threshold:
                    for left_i, right_i in zip(coarse_indices, coarse_indices[1:]):
                        if right_i - left_i <= 1:
                            continue
                        mid_i = (left_i + right_i) // 2
                        mid_anchor = ordered_anchors[mid_i]
                        fqkey = f"p{idx}_m_{mid_anchor}"
                        fine_qmeta[fqkey] = (name, mid_anchor, meta["valid_ids"], start_choices[name][0])
                        mid_img_note = _format_image_hint_snapshot_note(
                            name,
                            _latest_image_hint_match(
                                meta["char_img_matches"],
                                segment_order=segment_order,
                                upto_anchor=mid_anchor,
                            ),
                            target_anchor=mid_anchor,
                        )
                        fine_questions[fqkey] = {
                            "type": "choice",
                            "instructions": (
                                f"Select the active registered visual profile for '{name}' immediately after segment "
                                f"[{mid_anchor}] finishes in FULL CURRENT CONTEXT SEGMENTS."
                                + mid_img_note
                            ),
                            "criteria": meta["criteria"],
                        }

            if fine_questions:
                fine_box: dict[str, Any] = {}
                await _invoke_decision_flow_call(
                    timeline_call_name,
                    _decision_flow_messages(profile_state, fine_questions),
                    state=profile_state,
                    questions=fine_questions,
                    task_key="illustration_profile_resolve",
                    layout_group="profile_resolve",
                    layout_order=2,
                    stream_notify=stream_notify,
                    history_ids_sink=history_ids_sink,
                    result_out=fine_box,
                    rebuild_batches_for_limit=_rebuild_profile_batches,
                )
                fine_answers = (fine_box.get("result") or {}).get("answers") or {}
                for fqkey, (name, fine_anchor, valid_pair, fallback_pid) in fine_qmeta.items():
                    seg_id, seg_prob, seg_conf = _parse_choice_answer(
                        fine_answers.get(fqkey),
                        valid_ids=valid_pair,
                        fallback_id=fallback_pid,
                    )
                    resolved_anchor_results[(name, fine_anchor)] = (seg_id, seg_prob, seg_conf)

                # Fit a clean single monotonic changepoint inside each 2-way transition bracket
                # so isolated 1-slot anticipatory blips inside the bracket never create A->B->A->B noise.
                for name, bracket_anchors, left_id, right_id, left_prob, right_prob in fine_brackets:
                    p_left_list: list[float] = []
                    p_right_list: list[float] = []
                    raw_confs: list[float] = []
                    for fine_anchor in bracket_anchors:
                        raw_id, raw_prob, raw_conf = resolved_anchor_results.get(
                            (name, fine_anchor),
                            (left_id, left_prob, left_prob),
                        )
                        p_val = max(0.0, min(1.0, float(raw_prob)))
                        if raw_id == right_id:
                            p_right = p_val if p_val > 0.0 else 0.75
                            p_left = 1.0 - p_right
                        else:
                            p_left = p_val if p_val > 0.0 else 0.75
                            p_right = 1.0 - p_left
                        p_left_list.append(p_left)
                        p_right_list.append(p_right)
                        raw_confs.append(raw_conf)
                    m = len(bracket_anchors)
                    best_split = m
                    best_score = -1.0
                    for split in range(m + 1):
                        score = sum(p_left_list[:split]) + sum(p_right_list[split:])
                        # Prefer the later split on ties to avoid anticipating a transition early.
                        if score >= best_score - 1e-9:
                            best_score = score
                            best_split = split
                    for j, fine_anchor in enumerate(bracket_anchors):
                        if j < best_split:
                            resolved_anchor_results[(name, fine_anchor)] = (left_id, p_left_list[j], raw_confs[j])
                        else:
                            resolved_anchor_results[(name, fine_anchor)] = (right_id, p_right_list[j], raw_confs[j])

        table_node_label = timeline_call_name

    # Assemble canonical sparse timelines [START, ...transitions].
    character_records: list[dict] = []
    for name in target_names:
        meta = per_char_meta[name]
        start_id, start_prob, start_conf = start_choices[name]
        prof = profile_by_id(selected_profiles[name], start_id)
        prof_label = _display_profile_label(prof, start_id)
        if name in preserved_prior_info:
            cand_id, cand_prob, cand_conf, cand_change_p = preserved_prior_info[name]
            start_reason = (
                f"Decision model preserved earlier-cut profile '{start_id}' ({prof_label}) at {last_anchor_label} "
                f"(candidate '{cand_id}' p={cand_prob:.2f}, confidence={cand_conf:.2f}, "
                f"change_p={cand_change_p:.2f} below transition gate)."
            )
        elif single_snapshot:
            start_reason = (
                f"Decision model selected profile '{start_id}' ({prof_label}) at {last_anchor_label} "
                f"(p={start_prob:.2f}, confidence={start_conf:.2f}) from CURRENT context and registered guides."
            )
        else:
            start_reason = (
                f"Decision model selected initial START profile '{start_id}' ({prof_label}) "
                f"(p={start_prob:.2f}, confidence={start_conf:.2f}) from CURRENT context, continuity, and registered guides."
            )
        timeline = [
            {
                "at": "START",
                "profile_id": start_id,
                "reason": start_reason,
            }
        ]
        if name in changing_names and ordered_anchors:
            current_pid = start_id
            for anchor in ordered_anchors:
                seg_id, seg_prob, seg_conf = resolved_anchor_results.get(
                    (name, anchor),
                    (current_pid, 1.0, 1.0),
                )
                if seg_id != current_pid:
                    seg_prof = profile_by_id(selected_profiles[name], seg_id)
                    seg_label = _display_profile_label(seg_prof, seg_id)
                    timeline.append({
                        "at": anchor,
                        "profile_id": seg_id,
                        "reason": (
                            f"Decision model detected completed profile transition to '{seg_id}' ({seg_label}) "
                            f"at {anchor} (p={seg_prob:.2f}, confidence={seg_conf:.2f}, "
                            f"change_p={change_probs.get(name, 0.0):.2f})."
                        ),
                    })
                    current_pid = seg_id

        character_records.append({
            "name": name,
            "in_history": False,
            "profile_timeline": timeline,
        })

    merged = pipeline._materialize_profile_character_records(
        character_records,
        selected_profiles,
    )
    merged = pipeline._apply_profile_resolution_fallbacks(
        merged,
        selected_profiles,
        previous_state,
        default_only=False,
    )

    slots_for_table = ["START", *ordered_anchors]
    changes: dict[str, dict[str, dict[str, str]]] = {}
    for event in merged.get("profile_events") or []:
        cell = {"profile": event["profile_id"], "reason": event["state"]}
        changes.setdefault(event["segment_id"], {})[event["character"]] = cell
    merged["state_table"] = fill_state_table(changes, target_names, slots_for_table)
    illustration_flow.record_state_table(
        merged["state_table"],
        label=table_node_label,
        field="profile_state_table",
    )

    raw_characters = [
        {
            "name": str(character.get("name") or "").strip(),
            "profile_timeline": [
                {
                    "at": str(event.get("at") or "").strip().upper(),
                    "profile_id": str(event.get("profile_id") or "").strip(),
                    "reason": str(event.get("reason") or "").strip(),
                }
                for event in character.get("profile_timeline") or []
            ],
        }
        for character in merged.get("characters") or []
    ]
    raw_output = json.dumps(
        {
            "characters": raw_characters,
            "uncertainties": list(merged.get("uncertainties") or []),
        },
        ensure_ascii=False,
    )
    print(
        f"[ILLUST_DECISION:PROFILE] 프로필 판단 완료: targets={target_names}, "
        f"single_snapshot={single_snapshot}, changing={changing_names}, "
        f"change_probs={{{', '.join(f'{k}: {v:.2f}' for k, v in change_probs.items())}}}, "
        f"end_choices={end_choices}, events={len(merged.get('profile_events') or [])}"
    )
    return raw_output, merged


def profile_ids_for_anchors(
    profile_result: dict | None,
    anchors: list[str],
) -> tuple[dict[str, dict[str, str]], dict[str, str], dict[str, str]]:
    """Extract per-anchor profile IDs plus latest profile IDs & reasons from a profile result.

    Returns ``(profile_ids_by_anchor, latest_profile_ids, latest_profile_reasons)``.
    """
    by_anchor: dict[str, dict[str, str]] = {
        str(a).strip().upper(): {} for a in (anchors or []) if str(a or "").strip()
    }
    latest_ids: dict[str, str] = {}
    latest_reasons: dict[str, str] = {}
    if not isinstance(profile_result, dict):
        return by_anchor, latest_ids, latest_reasons

    state_table = profile_result.get("state_table")
    if isinstance(state_table, dict) and isinstance(state_table.get("states"), dict):
        states = state_table["states"]
        slots = [str(s).strip().upper() for s in (state_table.get("slots") or [])]
        for anchor in list(by_anchor):
            row = states.get(anchor) or states.get("START") or {}
            if isinstance(row, dict):
                for char_name, cell in row.items():
                    if isinstance(cell, dict) and str(cell.get("profile") or "").strip():
                        by_anchor[anchor][char_name] = str(cell["profile"]).strip()
        for slot in slots:
            row = states.get(slot)
            if not isinstance(row, dict):
                continue
            for char_name, cell in row.items():
                if isinstance(cell, dict) and str(cell.get("profile") or "").strip():
                    latest_ids[char_name] = str(cell["profile"]).strip()
                    reason = str(cell.get("reason") or "").strip()
                    if reason:
                        latest_reasons[char_name] = reason

    for character in profile_result.get("characters") or []:
        if not isinstance(character, dict):
            continue
        name = str(character.get("name") or "").strip()
        if not name:
            continue
        timeline = [ev for ev in (character.get("profile_timeline") or []) if isinstance(ev, dict)]
        last_ev = timeline[-1] if timeline else {}
        active_id = str(
            character.get("active_visual_profile_id")
            or last_ev.get("profile_id")
            or ""
        ).strip()
        active_state = str(
            character.get("active_visual_profile_state")
            or last_ev.get("reason")
            or ""
        ).strip()
        if active_id:
            latest_ids.setdefault(name, active_id)
            for anchor_map in by_anchor.values():
                anchor_map.setdefault(name, active_id)
        if active_state:
            latest_reasons.setdefault(name, active_state)

    return by_anchor, latest_ids, latest_reasons
