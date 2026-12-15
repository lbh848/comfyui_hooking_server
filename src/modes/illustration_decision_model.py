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

import datetime
import json
import time
import traceback
import uuid
from copy import deepcopy
from typing import Any

import illustration_flow
from modes import lighbd_service, llm_service
from modes.illustration_npc import registered_aliases_from_profiles
from modes.visual_profiles import build_natural_profile_catalog, profile_by_id


SYSTEMONE_MAX_QUESTIONS = 64
SYSTEMONE_MAX_CHOICES = 26

DECISION_CHARACTER_CALL_NAME = "DECISION-CHARACTER"
DECISION_PROFILE_CALL_NAME = "DECISION-PROFILE"
DECISION_PROFILE_TIMELINE_CALL_NAME = "DECISION-PROFILE-TIMELINE"

CHARACTER_PRESENT_THRESHOLD = 0.5
PROFILE_CHANGE_THRESHOLD = 0.5

_CRITERIA_MAX_CHARS = 360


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


def build_decision_base_state(
    *,
    segmented_current: str,
    selected_names: list[str] | None = None,
    registered_aliases: dict[str, list[str]] | None = None,
    card_identity_context: str = "",
    persona_context: str = "",
) -> str:
    """Build the shared static prefix state reused across sequential decision calls.

    Ordering is strictly deterministic so ``DECISION-PROFILE`` appends its
    profile-specific suffix after the exact byte-for-byte ``DECISION-CHARACTER``
    state, maximizing KV-cache reuse.
    """
    sections: list[str] = []
    if str(persona_context or "").strip():
        sections.append(str(persona_context).strip())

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
        sections.append("\n".join(roster_lines))

    if str(card_identity_context or "").strip():
        sections.append(str(card_identity_context).strip())

    sections.append(
        "# FULL CURRENT CONTEXT SEGMENTS\n"
        + str(segmented_current or "").strip()
    )
    return "\n\n".join(sections)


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
    suffix = (
        "# PREVIOUSLY TRACKED PROFILE STATE\n"
        + json.dumps(tracked_state or {}, ensure_ascii=False, indent=2)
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
    tracked_initial = pipeline._profile_state_for_prompt(
        initial_state,
        all_names,
        all_multi_profiles,
    )
    catalog = build_natural_profile_catalog(all_multi_profiles or {})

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
        tracked_initial = pipeline._profile_state_for_prompt(
            initial_state,
            new_names,
            new_profiles,
        )
        catalog = build_natural_profile_catalog(new_profiles)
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


def _default_profile_id(character_profiles: dict | None) -> str:
    if not isinstance(character_profiles, dict):
        return ""
    explicit = str(character_profiles.get("default_profile_id") or "").strip()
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
) -> tuple[dict[str, str], list[str], str]:
    """Build plain-string ``criteria`` mapping ``profile_id -> English description``."""
    raw_profiles = [
        p for p in (character_profiles.get("profiles") or [])
        if isinstance(p, dict) and str(p.get("id") or "").strip()
    ]
    default_id = _default_profile_id(character_profiles)
    if len(raw_profiles) > SYSTEMONE_MAX_CHOICES:
        priority_ids = {pid for pid in (default_id, tracked_profile_id) if pid}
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
        label = str(prof.get("name") or "").strip()
        header_tags: list[str] = []
        if pid == default_id:
            header_tags.append("default")
        if tracked_profile_id and pid == tracked_profile_id:
            header_tags.append("previously tracked active profile")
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

    chunks = _chunk_questions(questions, SYSTEMONE_MAX_QUESTIONS)
    merged_answers: dict[str, Any] = {}
    total_input_tokens = 0
    total_output_tokens = 0
    last_model = meta["model"]

    try:
        for chunk in chunks:
            illustration_flow.raise_if_cancel_requested()
            response = await llm_service.callSystemOne(
                state,
                chunk,
                slot=llm_service.LLM_DECISION_SLOT,
                log_history=True,
                task_key=task_key,
                call_name=call_name,
            )
            if isinstance(response.get("answers"), dict):
                merged_answers.update(response["answers"])
            usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
            in_tok = usage.get("input_tokens", usage.get("prompt_tokens"))
            out_tok = usage.get("output_tokens", usage.get("completion_tokens"))
            if isinstance(in_tok, (int, float)):
                total_input_tokens += int(in_tok)
            if isinstance(out_tok, (int, float)):
                total_output_tokens += int(out_tok)
            if str(response.get("model") or "").strip():
                last_model = str(response["model"]).strip()

        elapsed = max(0.0, time.time() - started)
        merged_result: dict[str, Any] = {
            "model": last_model,
            "answers": merged_answers,
            "usage": {
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
            },
            "chunks": len(chunks),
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
    card_identity_context = pipeline._character_card_identity_context(selected_profiles, selected_roster)

    base_state = build_decision_base_state(
        segmented_current=segmented_current,
        selected_names=selected_roster,
        registered_aliases=registered_aliases,
        card_identity_context=card_identity_context,
        persona_context=persona_context,
    )
    if not selected_roster:
        print("[ILLUST_DECISION:CHARACTER] 등록 캐릭터가 없어 판단 모델 호출 건너뜀")
        return {
            "base_state": base_state,
            "selected_names": [],
            "probabilities": {},
            "raw_output": "",
            "parsed": pipeline._empty_profile_result(),
        }

    questions: dict[str, dict] = {}
    key_to_name: dict[str, str] = {}
    for index, name in enumerate(selected_roster):
        qkey = f"char_{index}"
        key_to_name[qkey] = name
        aliases = [
            str(alias).strip()
            for alias in (registered_aliases.get(name) or ())
            if str(alias or "").strip() and str(alias).strip().casefold() != name.casefold()
        ]
        alias_hint = (
            f" (known aliases: {', '.join(aliases)})"
            if aliases
            else ""
        )
        is_persona = bool((selected_profiles.get(name) or {}).get("is_persona") is True)
        persona_hint = (
            " This character is the configured user persona; first-person self-reference written from the user/player perspective counts as participation."
            if is_persona
            else ""
        )
        questions[qkey] = {
            "type": "noul",
            "instructions": (
                f"Does registered character '{name}'{alias_hint} actively participate in FULL CURRENT CONTEXT SEGMENTS "
                "(physically present, acting, speaking, addressed in scene, or visually depicted)? "
                "Resolve aliases, titles, pronouns, and delayed identity reveals semantically from CURRENT only. "
                "Do not mark true if the character is only mentioned in memory, conversation, rumor, or absent from the scene, "
                "or if an unregistered person merely shares a similar role or trait."
                + persona_hint
            ),
            "criteria": {
                "true": (
                    f"'{name}' is established in CURRENT as physically present, acting, speaking, directly addressed, "
                    "or visually depicted in at least one CURRENT segment."
                ),
                "false": (
                    f"'{name}' does not participate in CURRENT (absent, only mentioned in passing/memory/dialogue, "
                    "or confused with a different unregistered person)."
                ),
            },
        }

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
        "base_state": base_state,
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
        catalog = build_natural_profile_catalog(selected_profiles)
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

    for index, name in enumerate(target_names):
        char_profiles = selected_profiles[name]
        tracked_entry = tracked_state.get(name) or {}
        tracked_id = str(tracked_entry.get("active_visual_profile_id") or "").strip()
        reply_prior_id = reply_resolved_by_folded.get(name.casefold(), "")
        effective_prior_id = reply_prior_id or tracked_id
        criteria, valid_ids, default_id = _profile_choice_criteria(
            char_profiles,
            tracked_profile_id=effective_prior_id,
        )
        fallback_id = effective_prior_id if effective_prior_id in valid_ids else default_id
        start_qkey = f"p{index}_start"
        end_qkey = f"p{index}_end"
        change_qkey = f"p{index}_changed"
        per_char_meta[name] = {
            "index": index,
            "criteria": criteria,
            "valid_ids": valid_ids,
            "default_id": default_id,
            "tracked_id": effective_prior_id,
            "fallback_id": fallback_id,
            "start_qkey": start_qkey,
            "end_qkey": end_qkey,
            "change_qkey": change_qkey,
        }
        if len(valid_ids) < 2:
            continue

        if reply_prior_id and reply_prior_id in valid_ids:
            continuity_hint = (
                f" An earlier cut in this same reply already resolved '{name}' to '{reply_prior_id}'; "
                f"preserve '{reply_prior_id}' unless a later segment completes a transition or depicts '{name}' "
                "in a different registered profile after a scene shift/time skip."
            )
        elif tracked_id:
            continuity_hint = f" Previously tracked active profile before CURRENT: '{tracked_id}'."
        else:
            continuity_hint = f" No prior tracked profile; default profile is '{default_id}'."
        attire_rule = (
            " Match core state, form, and primary attire category against each profile's selection guide "
            "(for example, wearing an extra jacket or hoodie layered over a school uniform still matches a "
            "school-uniform profile rather than a separate casual-clothes profile)."
        )
        if single_snapshot:
            stage1_questions[start_qkey] = {
                "type": "choice",
                "instructions": (
                    f"Select the active registered visual profile for '{name}' at the end of '{last_anchor_label}' "
                    "in FULL CURRENT CONTEXT SEGMENTS. Use each profile's selection guide as the semantic contract, "
                    "preserve previously tracked continuity while its conditions remain valid, and apply any completed "
                    "visual/form transition or later-scene reappearance in a different profile established up through this segment. "
                    "Ignore attempted, resisted, interrupted, or merely threatened changes, and treat ordinary outfit "
                    "adjustments or outer-layer removal as wardrobe unless a profile's guide explicitly requires it."
                    + attire_rule
                    + continuity_hint
                ),
                "criteria": criteria,
            }
        else:
            start_scope = (
                f"entering segment [{first_anchor_label}] (immediately before any new transition completes inside [{first_anchor_label}])"
                if (is_simple_batched and ordered_anchors and first_anchor_label != "C001")
                else f"START (when '{name}' first participates or is depicted in FULL CURRENT CONTEXT SEGMENTS, before any later mid-turn transition completes)"
            )
            stage1_questions[start_qkey] = {
                "type": "choice",
                "instructions": (
                    f"Select the active registered visual profile for '{name}' at {start_scope}. "
                    "Use each profile's selection guide as the semantic contract. Preserve previously tracked continuity "
                    "when valid, or use the explicitly depicted active form; if neither applies, use "
                    "the default profile unless contradicted."
                    + attire_rule
                    + continuity_hint
                ),
                "criteria": criteria,
            }
            if ask_end_choice:
                stage1_questions[end_qkey] = {
                    "type": "choice",
                    "instructions": (
                        f"Select the active registered visual profile for '{name}' at the END of the final segment among "
                        f"{anchor_range_label} in FULL CURRENT CONTEXT SEGMENTS where '{name}' is depicted or "
                        "actively participates (reflecting any completed on-screen transformation, state/form shift, OR "
                        "later-scene/time-skip reappearance already wearing a different registered profile's form or outfit). "
                        "Use each profile's selection guide as the semantic contract. If '{name}' remains in the same "
                        "profile through their final appearance, select that same profile."
                        + attire_rule
                    ),
                    "criteria": criteria,
                }
            if ask_change:
                stage1_questions[change_qkey] = {
                    "type": "noul",
                    "instructions": (
                        f"Across target segments {anchor_range_label} in FULL CURRENT CONTEXT SEGMENTS, does '{name}' "
                        "ever appear in or transition to a DIFFERENT registered visual profile listed in the catalog compared to "
                        "their starting profile for these target segments? "
                        "Answer true if EITHER: (1) '{name}' completes an on-screen transformation, state change, or form/outfit "
                        "shift satisfying another registered profile's selection guide, OR (2) '{name}' reappears in a later "
                        "segment (such as after a scene shift or time skip) already in a different registered profile's form or "
                        "outfit (for example, school uniform in an earlier scene vs. casual clothes or magical girl form in a "
                        "later scene). "
                        "Answer false only if '{name}' stays in the same registered profile across all appearances in these "
                        "segments (including attempted, partial, resisted, or interrupted changes, or ordinary wardrobe damage/"
                        "layer removal that still matches the same profile)."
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
    )
    stage1_answers = (stage1_box.get("result") or {}).get("answers") or {}

    start_choices: dict[str, tuple[str, float, float]] = {}
    end_choices: dict[str, str] = {}
    changing_names: list[str] = []
    change_probs: dict[str, float] = {}

    for name in target_names:
        meta = per_char_meta[name]
        valid_ids = meta["valid_ids"]
        fallback_id = meta["fallback_id"]
        if len(valid_ids) < 2:
            start_choices[name] = (fallback_id, 1.0, 1.0)
            continue
        chosen_id, prob, conf = _parse_choice_answer(
            stage1_answers.get(meta["start_qkey"]),
            valid_ids=valid_ids,
            fallback_id=fallback_id,
        )
        start_choices[name] = (chosen_id, prob, conf)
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
                    stage2_questions[qkey] = {
                        "type": "choice",
                        "instructions": (
                            f"Select the active registered visual profile for '{name}' immediately after segment [{anchor}] "
                            f"finishes in FULL CURRENT CONTEXT SEGMENTS (starting from '{start_id}' at {start_ref_label}). "
                            "Reflect any transition already completed by the end of this segment OR any scene-shift/time-skip "
                            "reappearance in this segment where '{name}' is depicted in a different registered profile's form "
                            "or outfit. Do not anticipate a later segment's change early; when '{name}' is absent or unchanged "
                            "in this segment, preserve the previous segment's profile."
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
                    coarse_questions[qkey] = {
                        "type": "choice",
                        "instructions": (
                            f"Select the active registered visual profile for '{name}' immediately after segment [{anchor}] "
                            f"finishes in FULL CURRENT CONTEXT SEGMENTS (starting from '{start_id}' at {start_ref_label}). "
                            "Reflect any transition already completed by the end of this segment OR any scene-shift/time-skip "
                            "reappearance by this segment where '{name}' is depicted in a different registered profile's form "
                            "or outfit. Do not anticipate a later segment's change early; when '{name}' is absent or unchanged "
                            "up through this segment, preserve the previous profile."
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
                            fine_questions[fqkey] = {
                                "type": "choice",
                                "instructions": (
                                    f"Between [{left_label}] (profile '{prev_id}') and [{anchor}] (profile '{seg_id}'), "
                                    f"'{name}' switches from '{prev_id}' to '{seg_id}'. Immediately after segment "
                                    f"[{fine_anchor}] finishes in FULL CURRENT CONTEXT SEGMENTS, has '{name}' ALREADY "
                                    f"switched to / appeared in '{seg_id}', or is '{name}' still in '{prev_id}'? "
                                    "Do not anticipate a change that occurs in a later segment."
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
                        fine_questions[fqkey] = {
                            "type": "choice",
                            "instructions": (
                                f"Select the active registered visual profile for '{name}' immediately after segment "
                                f"[{mid_anchor}] finishes in FULL CURRENT CONTEXT SEGMENTS."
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
        prof_label = str((prof or {}).get("name") or start_id).strip()
        if single_snapshot:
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
                    seg_label = str((seg_prof or {}).get("name") or seg_id).strip()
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
