"""Native single-call MOSS manual draw (general illustration & 1-page manga).

Reuses the main illustration pipeline's MOSS DETAIL prompt builders and
parsers so manual draw emits native ``moss_layout`` documents (headcount
sentence, action-first captions, pre-scene audit, reference choice, and
exact canvas) in a single ``restore_workflow`` LLM call without routing
through ANIMA's ``restore_workflow_prompt_llm.py`` + ``multi_char_mask.txt``
stages.
"""
from __future__ import annotations

import copy
import datetime
import json
import math
import re
import time
import traceback
import uuid

from illustration_reference_assets import AGGREGATED_REFERENCE_REFS
from manga_page_sizes import MANGA_PAGE_SIZES, parse_manga_page_sizes

LOG_PREFIX = "[RESTORE_MANUAL:MOSS]"
MANUAL_DRAW_OUTPUT_MODES = ("illustration", "manga")
_DEFAULT_MANGA_PAGE_SIZE = "auto"


def normalize_manual_output_mode(value, *, moss: bool) -> str:
    """Validate manual draw output mode ('illustration' or 'manga')."""
    mode = str(value if value is not None else "illustration").strip().lower()
    if not mode:
        mode = "illustration"
    if mode not in MANUAL_DRAW_OUTPUT_MODES:
        raise ValueError(f"알 수 없는 출력 방식입니다: {value!r}")
    if mode == "manga" and not moss:
        raise ValueError("만화 수동 그리기는 MOSS 모델에서만 사용할 수 있습니다")
    return mode


def parse_manual_manga_page_size(value) -> tuple[int, int] | None:
    """Parse manual manga page size token ('auto' -> None, or one MANGA_PAGE_SIZES tuple)."""
    if value is None:
        return None
    raw = str(value).strip().lower().replace("×", "x").replace(" ", "")
    if not raw or raw == _DEFAULT_MANGA_PAGE_SIZE:
        return None
    parsed = parse_manga_page_sizes(raw)
    if len(parsed) != 1:
        raise ValueError(f"지원하지 않는 만화 페이지 크기입니다: {value!r}")
    return parsed[0]


def build_manual_manga_page_size_catalog(solo_settings: dict | None) -> tuple[float, list[dict]]:
    """Return effective manga scale and all resolution options annotated with bot state."""
    settings = solo_settings if isinstance(solo_settings, dict) else {}
    try:
        raw_scale = float(settings.get("manga_scale", 1.0))
    except (TypeError, ValueError):
        raw_scale = 1.0
    scale = raw_scale if math.isfinite(raw_scale) and 0.2 <= raw_scale <= 2.0 else 1.0
    enabled = parse_manga_page_sizes(settings.get("manga_page_sizes")) or list(MANGA_PAGE_SIZES)
    enabled_set = set(enabled)
    options = [
        {
            "value": f"{width}x{height}",
            "width": width,
            "height": height,
            "scaled_width": max(16, round(width * scale / 16) * 16),
            "scaled_height": max(16, round(height * scale / 16) * 16),
            "bot_enabled": (width, height) in enabled_set,
        }
        for width, height in MANGA_PAGE_SIZES
    ]
    return scale, options


def _prepare_manual_character_profiles(
    bot_name: str,
    bot: dict,
    char_names: list[str],
    visual_profile_ids: dict[str, str],
    character_tags: dict | None = None,
) -> tuple[list[dict], dict[str, dict]]:
    """Build DETAIL-compatible character entries and backup character_tags metadata."""
    from modes.bot_mode import _load_lb_extra
    from modes.illustration_scene_pipeline import profile_for_detail
    from modes.visual_profiles import (
        effective_character_profiles,
        normalize_tag_entries,
        resolve_visual_base,
    )

    lb_extra_data = _load_lb_extra(bot_name) or []
    if isinstance(lb_extra_data, dict) and "edited" in lb_extra_data:
        lb_extra_data = lb_extra_data.get("edited") or []
    lb_by_name = {
        str(entry.get("name") or "").strip().casefold(): entry
        for entry in (lb_extra_data if isinstance(lb_extra_data, list) else [])
        if isinstance(entry, dict) and str(entry.get("name") or "").strip()
    }
    roots_by_name = {
        str(entry.get("name") or "").strip().casefold(): entry
        for entry in (bot.get("characters") or [])
        if isinstance(entry, dict) and str(entry.get("name") or "").strip()
    }
    draft_by_name = {
        str(name).strip().casefold(): tags
        for name, tags in (character_tags.items() if isinstance(character_tags, dict) else ())
        if str(name).strip() and isinstance(tags, dict)
    }
    profile_ids_by_name = {
        str(name).strip().casefold(): str(profile_id or "").strip()
        for name, profile_id in (visual_profile_ids or {}).items()
        if str(name).strip()
    }

    prepared_characters: list[dict] = []
    manual_character_tags: dict[str, dict] = {}
    for canonical_name in char_names:
        folded = canonical_name.casefold()
        root_character = roots_by_name.get(folded)
        if root_character is None:
            raise ValueError(f"선택된 봇에서 캐릭터를 찾을 수 없습니다: {canonical_name!r}")
        character_profiles, _source = effective_character_profiles(
            canonical_name,
            root_character,
            lb_by_name.get(folded),
        )
        requested_profile_id = profile_ids_by_name.get(folded, "")
        visual_base = copy.deepcopy(resolve_visual_base(character_profiles, requested_profile_id))
        if requested_profile_id and visual_base["visual_profile_id"] != requested_profile_id:
            raise ValueError(
                f"선택한 프로필 카드가 다른 카드로 대체되었습니다: "
                f"character={canonical_name!r}, requested={requested_profile_id!r}, "
                f"resolved={visual_base['visual_profile_id']!r}"
            )
        draft_tags = draft_by_name.get(folded)
        if draft_tags is not None:
            if "appearance" in draft_tags:
                visual_base["appearance"] = normalize_tag_entries(
                    draft_tags["appearance"], field="appearance"
                )
            if "outfit" in draft_tags:
                visual_base["outfit"] = normalize_tag_entries(
                    draft_tags["outfit"], field="outfit"
                )
            overrides = dict(visual_base.get("render_overrides") or {})
            for key in (
                "face_tags",
                "eye_tags",
                "eye_prompt",
                "absolute_tags",
                "character_negative",
                "gender_tag",
            ):
                if key in draft_tags:
                    overrides[key] = str(draft_tags[key] or "").strip()
            visual_base["render_overrides"] = overrides

        detail_profile = profile_for_detail(canonical_name, visual_base, "", None)
        prepared_characters.append({
            "name": canonical_name,
            "profile": detail_profile,
        })
        manual_character_tags[canonical_name] = {
            "appearance": copy.deepcopy(visual_base.get("appearance") or []),
            "outfit": copy.deepcopy(visual_base.get("outfit") or []),
            "visual_profile_id": str(visual_base.get("visual_profile_id") or ""),
        }
    return prepared_characters, manual_character_tags


def _build_manual_constraints_block(
    *,
    char_names: list[str],
    output_mode: str,
    situation: str,
    generate_speak: bool,
    postprocess_mode: str,
    speak_language: str,
    manga_disable_bubbles: bool,
) -> str:
    """English-only manual-draw instructions appended to DETAIL-MOSS / DETAIL-MANGA system prompt."""
    cast_json = json.dumps(char_names, ensure_ascii=False)
    lines = [
        "# MANUAL DRAW CONSTRAINTS",
        f"- Assigned exact cast ({len(char_names)} selected character(s)): {cast_json}.",
        "- Depict every selected character using its exact canonical `name` and supplied `appearance` / `default_outfit` (respecting `character_negative` exclusions only).",
        "- Do not omit any selected character and do not insert any unselected character from the bot.",
    ]
    if situation:
        lines.append(
            "- The supplied situation is the user's own direction: a hair or eye color it explicitly requests for a character "
            "overrides that character's Profile color."
        )
    if output_mode == "manga":
        lines.append("- Return a single 1-page layered manga plan at slot `\"C001\"` using the `page`, `panels`, and `cross_panel_actors` schema.")
        lines.append("- Choose expressive panel staging that clearly showcases every selected character and their supplied appearance/outfit details.")
        if manga_disable_bubbles:
            lines.append("- Speech bubbles are DISABLED for this manual draw page: set `\"dialogue\": []` on every panel and do not place speech bubbles or narration boxes anywhere.")
        else:
            lines.append(
                "- Standalone manual draw override: unlike RP-chat extraction, author natural, concise dialogue/narration lines inside `panels[].dialogue` "
                f"in {speak_language} (at most 30 characters per balloon; use only exact selected character names as `speaker`, or `\"\"` for brief narration) "
                "that fit the staged situation. Keep visual descriptions free of dialogue text."
            )
    else:
        if situation:
            lines.append(
                "- Follow the supplied situation closely while keeping all selected characters visually distinct and clearly positioned "
                "so none are duplicated or merged."
            )
        else:
            lines.append(
                f"- Depict ONLY these exact {len(char_names)} selected character(s) and no other people. "
                "Choose a natural setting, framing, and pose that clearly display all supplied appearance and outfit details without duplication or occlusion."
            )
        if generate_speak:
            lines.append(
                f"- Place a top-level `\"dialogue\"` array as the FIRST key inside the `<lb-xnai>` JSON root object, before `\"audit\"` and `\"scenes\"`: "
                f"`{{\"dialogue\": [{{\"speaker\": \"<exact selected name>\", \"type\": \"speech\"|\"thought\", \"text\": \"<concise natural line in {speak_language} without quotation marks>\"}}], \"audit\": \"...\", \"scenes\": [...]}}` "
                f"(1 to 3 dialogue entries fitting the scene and presentation mode `{postprocess_mode}`). "
                "Use only exact selected character names as `speaker`, and never place dialogue text inside `summary.caption` or item captions."
            )
    return "\n".join(lines)


def build_moss_manual_messages(
    *,
    runtime_snapshot: dict,
    bot_name: str,
    bot: dict,
    char_names: list[str],
    visual_profile_ids: dict[str, str],
    canvas_sizes: dict | None,
    extra_instruction: str,
    output_mode: str,
    situation: str = "",
    postprocess_test: bool = False,
    speak_text: str = "",
    postprocess_mode: str = "subtitle",
    character_tags: dict | None = None,
    manga_page_size: tuple[int, int] | None = None,
    manga_disable_bubbles: bool = False,
) -> dict:
    """Build normalized single-call messages and context for native MOSS manual draw."""
    from modes import illustration_context_pipeline, illustration_prompt_builders
    from modes.moss_prompt_contract import is_moss_natural_detail, select_detail_prompt_key

    prepared_characters, manual_character_tags = _prepare_manual_character_profiles(
        bot_name, bot, char_names, visual_profile_ids, character_tags=character_tags,
    )
    direct_speak = str(speak_text or "").strip() if output_mode != "manga" else ""
    generate_speak = bool(output_mode != "manga" and postprocess_test and not direct_speak)
    clean_situation = str(situation or "").strip()

    toggles = copy.deepcopy(runtime_snapshot.get("illustration_context_toggles") or {})
    toggles["illustration_model_family"] = "moss"
    toggles["illustration_output_mode"] = "manga" if output_mode == "manga" else "illustration"
    toggles["manga_disable_bubbles"] = bool(manga_disable_bubbles) if output_mode == "manga" else False
    toggles["key_visual"] = False
    toggles["character_limit"] = len(char_names)
    toggles["focus"] = ""
    toggles["direction"] = ""
    if output_mode == "manga":
        toggles["speak_enabled"] = False
        toggles["visual_correction_enabled"] = False

    # Filter MOSS reference names strictly to the selected cast so
    # detail_moss_messages never falls back to the entire bot roster.
    selected_folded = {name.casefold() for name in char_names}
    filtered_ref_names = [
        str(name)
        for name in (toggles.get("moss_reference_names") or [])
        if str(name).strip().casefold() in selected_folded
    ]
    toggles["moss_reference_names"] = filtered_ref_names
    if not filtered_ref_names:
        toggles["moss_reference"] = False

    local_canvas_sizes = copy.deepcopy(canvas_sizes) if isinstance(canvas_sizes, dict) else {}
    if output_mode == "manga":
        if manga_page_size is not None:
            local_canvas_sizes["manga"] = tuple(manga_page_size)
            local_canvas_sizes["manga_page_sizes"] = [tuple(manga_page_size)]
        else:
            local_canvas_sizes.pop("manga", None)

    prompts = illustration_context_pipeline.load_prompt_files("illustration")
    moss_manga = output_mode == "manga"
    natural = bool(is_moss_natural_detail(toggles))
    detail_prompt_key = select_detail_prompt_key(
        moss=True, moss_manga=moss_manga, composite=False, toggles=toggles,
    )
    protected = illustration_context_pipeline.render_call2_prompt(
        prompts.get("call2_jailbreak", ""), toggles, include_server_limits=False,
    )
    explicit_policy = (
        illustration_context_pipeline.render_call2_prompt(
            prompts.get("call2_explicit", ""), toggles, include_server_limits=False,
        )
        if toggles.get("nsfw")
        else ""
    )
    detail_system = illustration_prompt_builders.detail_system_prompt(
        protected,
        extra_instruction,
        prompts[detail_prompt_key],
        explicit_policy=explicit_policy,
        moss_manga=moss_manga,
        natural=natural,
        **illustration_prompt_builders.genre_role_kwargs(prompts, toggles),
    )
    speak_language = str(toggles.get("speak_language") or "한국어").strip() or "한국어"
    detail_system = detail_system.rstrip() + "\n\n" + _build_manual_constraints_block(
        char_names=char_names,
        output_mode=output_mode,
        situation=clean_situation,
        generate_speak=generate_speak,
        postprocess_mode=postprocess_mode,
        speak_language=speak_language,
        manga_disable_bubbles=bool(toggles["manga_disable_bubbles"]),
    )

    if clean_situation:
        brief = clean_situation
        segmented = f"[C001]\n{clean_situation}"
    else:
        cast_label = ", ".join(char_names)
        if moss_manga:
            brief = (
                f"Create an engaging 1-page manga featuring {cast_label}. "
                "Choose a natural setting, dynamic panel beats, and clear framing that showcase all supplied appearance and outfit details."
            )
        else:
            brief = (
                f"Stage a natural single scene featuring {cast_label}. "
                "Choose framing, pose, and action that clearly show all supplied appearance and outfit details together."
            )
        segmented = f"[C001]\n{brief}"

    # Omit source_context intentionally so the in-graph dialogue repair node
    # never rewrites standalone manual-draw manga dialogue against RP text.
    scene = {
        "slot": 1,
        "anchor_segment": "C001",
        "characters": prepared_characters,
        "brief": brief,
    }
    messages = illustration_context_pipeline._normalize_messages(
        illustration_prompt_builders.detail_moss_messages(
            detail_system,
            [scene],
            toggles=toggles,
            canvas_sizes=local_canvas_sizes,
            segmented=segmented,
            registered_names=list(char_names),
            single_cut=False,
        )
    )
    if generate_speak and messages and isinstance(messages[-1], dict) and isinstance(messages[-1].get("content"), str):
        messages[-1]["content"] = (
            messages[-1]["content"].rstrip()
            + '\n\nAlso include a top-level "dialogue" array as the first key in the same JSON object before "audit" and "scenes": '
            '{"dialogue": [{"speaker": "...", "type": "speech"|"thought", "text": "..."}], "audit": "...", "scenes": [...]}.'
        )
    return {
        "messages": messages,
        "scene": scene,
        "prompts": prompts,
        "toggles": toggles,
        "canvas_sizes": local_canvas_sizes,
        "natural": natural,
        "moss_manga": moss_manga,
        "segmented": segmented,
        "direct_speak": direct_speak,
        "generate_speak": generate_speak,
        "manual_character_tags": manual_character_tags,
    }


def _extract_root_document(text: str) -> dict:
    """Extract a JSON object from either `<lb-xnai>` wrappers or bare/fenced JSON."""
    from modes import illustration_context_pipeline
    from modes.illustration_simple_pipeline import _repair_simple_cut_page_boundary

    raw_text = str(text or "").strip()
    if not raw_text:
        raise ValueError("LLM 응답이 비어 있습니다")
    blocks = list(re.finditer(r"<lb[-_]xnai[^>]*>([\s\S]*?)</lb[-_]xnai>", raw_text, re.I))
    candidates = [match.group(1) for match in blocks] if blocks else [raw_text]
    for candidate in candidates:
        parsed = illustration_context_pipeline._json_object_from_text(
            candidate, array_key="scenes",
        )
        if parsed is None:
            unwrapped = illustration_context_pipeline._strip_structured_document_wrappers(candidate) or candidate
            repaired = _repair_simple_cut_page_boundary(unwrapped)
            if repaired != unwrapped:
                parsed = illustration_context_pipeline._json_object_from_text(
                    repaired, array_key="scenes",
                )
                if parsed is None:
                    parsed, _skipped = illustration_context_pipeline._recover_structured_scene_document(
                        repaired, streaming=False,
                    )
                if isinstance(parsed, dict):
                    print(f"{LOG_PREFIX} summary/page 경계 닫는 괄호 누락 자동 복구 성공")
                    return parsed
        if parsed is None:
            parsed, _skipped = illustration_context_pipeline._recover_structured_scene_document(
                candidate, streaming=False,
            )
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("LLM 응답에서 JSON object를 추출하지 못했습니다")


def _dialogue_to_speak(dialogue: list[dict]) -> str:
    """Format validated dialogue entries into `[SPEAK]` lines."""
    lines: list[str] = []
    for item in dialogue:
        speaker = str(item.get("speaker") or "").strip()
        text = str(item.get("text") or "").replace("\r", " ").replace("\n", " ").strip()
        if not speaker or not text:
            continue
        if item.get("type") == "thought":
            lines.append(f"{speaker}: ({text})")
        else:
            safe_text = text.replace('"', "'")
            lines.append(f'{speaker}: "{safe_text}"')
    return "\n".join(lines)


def _validate_and_format_root_dialogue(raw_dialogue, char_names: list[str]) -> str:
    """Validate optional root `dialogue` array for general illustration postprocess testing."""
    if not isinstance(raw_dialogue, list) or not raw_dialogue:
        raise ValueError("후처리 테스트용 LLM dialogue 배열이 비어 있습니다")
    canonical_by_folded = {name.casefold(): name for name in char_names}
    cleaned: list[dict] = []
    for index, entry in enumerate(raw_dialogue):
        if not isinstance(entry, dict):
            raise ValueError(f"LLM dialogue[{index}]가 object가 아닙니다")
        raw_speaker = str(entry.get("speaker") or "").strip()
        speaker = canonical_by_folded.get(raw_speaker.casefold())
        if not speaker:
            raise ValueError(f"LLM 대사 발화자가 선택 캐릭터가 아닙니다: {raw_speaker!r}")
        dialogue_type = str(entry.get("type") or "speech").strip().lower()
        if dialogue_type not in ("speech", "thought"):
            raise ValueError(f"LLM 대사 type이 올바르지 않습니다: {dialogue_type!r}")
        text = str(entry.get("text") or "").strip()
        if not text:
            raise ValueError(f"LLM dialogue[{index}].text가 비어 있습니다")
        cleaned.append({"speaker": speaker, "type": dialogue_type, "text": text})
    formatted = _dialogue_to_speak(cleaned)
    if not formatted:
        raise ValueError("후처리 테스트용 LLM 대사가 비어 있습니다")
    return formatted


def parse_moss_manual_response(
    response_text: str,
    *,
    context: dict,
    char_names: list[str],
    bot_character_names: list[str],
    output_mode: str,
    situation: str = "",
    postprocess_test: bool = False,
    manga_page_size: tuple[int, int] | None = None,
) -> dict:
    """Parse and validate one native MOSS/DETAIL-MANGA manual draw LLM response."""
    from modes import illustration_context_pipeline, illustration_prompt_builders, illustration_scene_pipeline

    raw = _extract_root_document(response_text)
    audit = str(raw.get("audit") or "").strip()

    if "scenes" not in raw and (isinstance(raw.get("items"), list) or isinstance(raw.get("panels"), list)):
        scenes_list = [raw]
    else:
        scenes_list = raw.get("scenes")
        if not isinstance(scenes_list, list) or not scenes_list:
            raise ValueError("LLM 응답에 scenes 배열이 없습니다")

    target_item = None
    for entry in scenes_list:
        if isinstance(entry, dict) and str(entry.get("slot") or "").strip().upper() in ("C001", "1"):
            target_item = entry
            break
    if target_item is None and len(scenes_list) == 1 and isinstance(scenes_list[0], dict):
        target_item = scenes_list[0]
    if target_item is None:
        raise ValueError("LLM 응답에서 slot C001 장면을 찾지 못했습니다")

    layout = target_item.get("moss") if isinstance(target_item.get("moss"), dict) else target_item
    if output_mode == "manga":
        if not (isinstance(layout.get("panels"), list) and layout["panels"]):
            raise ValueError("DETAIL-MANGA 응답에 layered panels 배열이 없습니다")
        if manga_page_size is not None:
            raw_size = target_item.get("image_size")
            if raw_size is not None:
                parsed_size = illustration_scene_pipeline._coerce_moss_image_size(raw_size)
                expected_w, expected_h = illustration_prompt_builders.manga_page_size_options(
                    context["canvas_sizes"]
                )[0]
                if not parsed_size or (parsed_size["width"], parsed_size["height"]) != (expected_w, expected_h):
                    raise ValueError(
                        f"만화 페이지 image_size 불일치: expected={expected_w}x{expected_h}, actual={raw_size!r}"
                    )

    scene_copy = copy.deepcopy(context["scene"])
    descriptor = illustration_scene_pipeline._parse_detail_moss_scene(
        {**target_item, "slot": 1},
        scene_copy,
        canvas_sizes=context["canvas_sizes"],
        kind="scene",
        natural=context["natural"],
    )

    canonical_by_folded = {name.casefold(): name for name in char_names}
    bot_names_folded = {str(name).strip().casefold() for name in bot_character_names if str(name).strip()}

    # Canonicalize character item names and descriptor character names.
    moss_layout = descriptor.get("moss_layout") or {}
    for entry in moss_layout.get("items") or []:
        if isinstance(entry, dict) and entry.get("label") == "character":
            raw_name = str(entry.get("name") or "").strip().strip('"“”').strip()
            if raw_name.casefold() in canonical_by_folded:
                entry["name"] = canonical_by_folded[raw_name.casefold()]
    raw_dmeta = moss_layout.get("_dialogue_meta")
    if isinstance(raw_dmeta, list):
        for entry in raw_dmeta:
            if not isinstance(entry, dict):
                continue
            for field in ("speaker", "speaker_raw"):
                val = str(entry.get(field) or "").strip()
                if val.casefold() in canonical_by_folded:
                    entry[field] = canonical_by_folded[val.casefold()]
            if isinstance(entry.get("visible_names"), list):
                entry["visible_names"] = [
                    canonical_by_folded.get(str(v).strip().casefold(), str(v).strip())
                    for v in entry["visible_names"]
                    if str(v).strip()
                ]
    for ch in descriptor.get("characters") or []:
        if isinstance(ch, dict):
            raw_name = str(ch.get("name") or "").strip().strip('"“”').strip()
            if raw_name.casefold() in canonical_by_folded:
                ch["name"] = canonical_by_folded[raw_name.casefold()]

    expected_folded = set(canonical_by_folded)
    actual_folded = {
        str(ch.get("name") or "").strip().casefold()
        for ch in (descriptor.get("characters") or [])
        if isinstance(ch, dict) and str(ch.get("name") or "").strip()
    }
    missing = [name for name in char_names if name.casefold() not in actual_folded]
    if missing:
        raise ValueError(f"선택한 캐릭터가 결과에서 누락되었습니다: {missing}")
    unselected_bot_chars = sorted(
        name for name in actual_folded
        if name in bot_names_folded and name not in expected_folded
    )
    if unselected_bot_chars:
        raise ValueError(f"선택하지 않은 봇 캐릭터가 포함되었습니다: {unselected_bot_chars}")
    if output_mode == "illustration" and not str(situation or "").strip():
        if actual_folded != expected_folded:
            extras = sorted(actual_folded - expected_folded)
            raise ValueError(f"지정 인원 외 추가 캐릭터가 포함되었습니다: {extras}")

    final_speak = ""
    if output_mode == "illustration" and postprocess_test:
        final_speak = context["direct_speak"] or _validate_and_format_root_dialogue(
            raw.get("dialogue"), char_names,
        )
    descriptor["speak"] = final_speak

    raw_positive, raw_negative = illustration_context_pipeline.build_raw_prompt(
        descriptor, context["segmented"], context["prompts"], context["toggles"],
    )
    descriptor["raw_positive"] = raw_positive
    descriptor["raw_negative"] = raw_negative

    reference_regions = [
        {"name": ch["name"], "ref": ch["ref"]}
        for ch in (descriptor.get("characters") or [])
        if isinstance(ch, dict) and ch.get("ref") in AGGREGATED_REFERENCE_REFS
    ]
    return {
        "positive": raw_positive,
        "negative": raw_negative,
        "descriptor": descriptor,
        "moss_layout": moss_layout,
        "canvas": list(descriptor["canvas"]) if descriptor.get("canvas") else None,
        "reference_regions": reference_regions,
        "character_tags": context["manual_character_tags"],
        "speak_text": final_speak,
        "audit": audit,
    }


async def _notify_llm_widget(event_type: str, data: dict | None = None) -> None:
    try:
        import server as server_module

        await server_module.notify_frontend(
            "lighbd_llm_stream", {"type": event_type, **(data or {})}
        )
    except Exception as exc:
        print(f"{LOG_PREFIX} LLM 위젯 알림 실패: type={event_type!r}, error={exc}")
        traceback.print_exc()


def _record_llm_history(logger, entry: dict) -> None:
    if logger is None:
        return
    try:
        logger(entry)
    except Exception as exc:
        print(f"{LOG_PREFIX} LLM 히스토리 기록 실패: {exc}")
        traceback.print_exc()


async def generate_moss_manual_draw(
    *,
    runtime_snapshot: dict,
    bot_name: str,
    bot: dict,
    char_names: list[str],
    visual_profile_ids: dict[str, str],
    canvas_sizes: dict | None,
    extra_instruction: str,
    output_mode: str,
    situation: str = "",
    postprocess_test: bool = False,
    speak_text: str = "",
    postprocess_mode: str = "subtitle",
    character_tags: dict | None = None,
    manga_page_size: tuple[int, int] | None = None,
    manga_disable_bubbles: bool = False,
) -> dict:
    """Run one native MOSS/DETAIL-MANGA LLM call and return the queue payload."""
    context = build_moss_manual_messages(
        runtime_snapshot=runtime_snapshot,
        bot_name=bot_name,
        bot=bot,
        char_names=char_names,
        visual_profile_ids=visual_profile_ids,
        canvas_sizes=canvas_sizes,
        extra_instruction=extra_instruction,
        output_mode=output_mode,
        situation=situation,
        postprocess_test=postprocess_test,
        speak_text=speak_text,
        postprocess_mode=postprocess_mode,
        character_tags=character_tags,
        manga_page_size=manga_page_size,
        manga_disable_bubbles=manga_disable_bubbles,
    )
    bot_character_names = [
        str(entry.get("name") or "").strip()
        for entry in (bot.get("characters") or [])
        if isinstance(entry, dict) and str(entry.get("name") or "").strip()
    ]
    call_name = "DETAIL-MANGA" if output_mode == "manga" else "DETAIL-MOSS"
    history_id = uuid.uuid4().hex
    prompt_id = f"restore_moss_{output_mode}:" + ",".join(char_names)
    messages = context["messages"]

    print(
        f"{LOG_PREFIX} 네이티브 LLM 장면 생성 시작: call={call_name}, bot={bot_name!r}, "
        f"characters={char_names}, mode={output_mode}, natural={context['natural']}, "
        f"page_size={manga_page_size}, disable_bubbles={bool(manga_disable_bubbles)}, "
        f"postprocess={bool(postprocess_test)}, speak={'llm' if context['generate_speak'] else ('custom' if context['direct_speak'] else 'off')}"
    )

    def validate_result(raw_output: str) -> tuple[bool, str]:
        try:
            parse_moss_manual_response(
                raw_output,
                context=context,
                char_names=char_names,
                bot_character_names=bot_character_names,
                output_mode=output_mode,
                situation=situation,
                postprocess_test=postprocess_test,
                manga_page_size=manga_page_size,
            )
            return True, ""
        except Exception as exc:
            snippet = str(raw_output or "")
            if len(snippet) > 800:
                snippet = f"{snippet[:400]} ... {snippet[-400:]}"
            print(f"{LOG_PREFIX} 응답 검증 실패: {exc} | raw={snippet!r}")
            return False, str(exc)

    await _notify_llm_widget("start", {"model": "restore_workflow"})
    started_at = time.time()
    result = None
    error_message = None
    usage: dict = {}
    execution_complete: dict = {}
    resolved_slot = ""
    resolved_service = ""
    resolved_model = ""
    from llm_token_usage import resolve_usage_summary, usage_history_fields

    def observe_execution(event):
        event_type = str(event.get("type") or "")
        if event_type == "attempt_start":
            usage.clear()
        elif event_type == "execution_complete":
            execution_complete.update(event)

    try:
        from modes.llm_service import (
            callLLMTask,
            routing_primary_model,
            routing_primary_service,
            routing_primary_slot,
        )

        resolved_slot = str(routing_primary_slot("restore_workflow") or "")
        resolved_service = str(routing_primary_service("restore_workflow") or "")
        resolved_model = str(routing_primary_model("restore_workflow") or "")
        result = await callLLMTask(
            "restore_workflow",
            messages,
            json_mode=False,
            result_validator=validate_result,
            metadata_sink=usage,
            execution_id=history_id,
            execution_observer=observe_execution,
        )
        if execution_complete.get("llm_slot"):
            resolved_slot = str(execution_complete["llm_slot"])
        if execution_complete.get("service"):
            resolved_service = str(execution_complete["service"])
        if execution_complete.get("model"):
            resolved_model = str(execution_complete["model"])
    except Exception as exc:
        error_message = f"{type(exc).__name__}: {exc}"
        print(f"{LOG_PREFIX} callLLMTask 예외: {error_message}")
        traceback.print_exc()
        await _notify_llm_widget("error", {"error": error_message})

    elapsed = round(time.time() - started_at, 3)
    try:
        from modes.lighbd_service import _log_lighbd_history

        history_logger = _log_lighbd_history
    except Exception as exc:
        print(f"{LOG_PREFIX} LLM 히스토리 로거 import 실패: {exc}")
        traceback.print_exc()
        history_logger = None

    if error_message or not result or str(result).startswith("[LLM 실패]"):
        message = error_message or str(result or "LLM 응답을 받지 못함")
        _record_llm_history(history_logger, {
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "history_id": history_id,
            "prompt_id": prompt_id,
            "call_name": call_name,
            "task_key": "restore_workflow",
            "llm_slot": resolved_slot,
            "service": resolved_service,
            "model": resolved_model,
            "input": messages,
            "output": result or "",
            **usage_history_fields(usage),
            "elapsed": elapsed,
            "status": "error",
            "error": message,
        })
        raise RuntimeError(f"MOSS 수동 그리기 LLM 생성 실패: {message}")

    try:
        parsed = parse_moss_manual_response(
            result,
            context=context,
            char_names=char_names,
            bot_character_names=bot_character_names,
            output_mode=output_mode,
            situation=situation,
            postprocess_test=postprocess_test,
            manga_page_size=manga_page_size,
        )
    except Exception as exc:
        await _notify_llm_widget("error", {"error": str(exc)})
        _record_llm_history(history_logger, {
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "history_id": history_id,
            "prompt_id": prompt_id,
            "call_name": call_name,
            "task_key": "restore_workflow",
            "llm_slot": resolved_slot,
            "service": resolved_service,
            "model": resolved_model,
            "input": messages,
            "output": result,
            **usage_history_fields(usage),
            "elapsed": elapsed,
            "status": "error",
            "error": str(exc),
        })
        raise RuntimeError(f"MOSS 수동 그리기 응답 파싱 실패: {exc}") from exc

    completion_tokens, recorded_elapsed, recorded_tps = resolve_usage_summary(
        usage, str(result), elapsed,
    )
    await _notify_llm_widget("done", {
        "text": str(result),
        "completion_tokens": completion_tokens,
        "elapsed": recorded_elapsed,
        "tps": recorded_tps,
        "ttft": usage.get("ttft"),
    })
    _record_llm_history(history_logger, {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "history_id": history_id,
        "prompt_id": prompt_id,
        "call_name": call_name,
        "task_key": "restore_workflow",
        "llm_slot": resolved_slot,
        "service": resolved_service,
        "model": resolved_model,
        "input": messages,
        "output": result,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": completion_tokens,
        **usage_history_fields(usage),
        "elapsed": recorded_elapsed,
        "tps": recorded_tps,
        "status": "ok",
    })
    if parsed.get("audit"):
        print(f"{LOG_PREFIX} audit={parsed['audit']!r}")
    print(
        f"{LOG_PREFIX} 네이티브 생성 완료: mode={output_mode}, canvas={parsed.get('canvas')}, "
        f"items={len((parsed.get('moss_layout') or {}).get('items') or [])}, "
        f"speak_len={len(parsed.get('speak_text') or '')}"
    )
    return {**parsed, "llm_trace": [history_id]}
