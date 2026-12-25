"""Two-stage roster-aware character and profile LoRA allocation."""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import re
from typing import Any, Literal

from aiohttp import web
from pydantic import BaseModel, Field

from modes.bot_lora_mode import IMAGE_EXTENSIONS, _bot_project_training_dir
from modes.bot_mode import get_bot_asset_output_instruction
from modes.llm_prompt_edit import parse_llm_json
from modes.llm_service import callLLMTaskResult, create_llm_execution_context


TASK_KEY = "bot_lora_allocation"
_PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
_CHARACTER_MATCH_PROMPT_PATH = _PROMPTS_DIR / "bot_lora_allocation_characters.txt"
_PROFILE_MATCH_PROMPT_PATH = _PROMPTS_DIR / "bot_lora_allocation_profiles.txt"

_CONFIDENCE_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}
_GENERIC_NAME_TOKENS = {
    "the",
    "of",
    "sir",
    "lord",
    "lady",
    "card",
    "카드",
    "기본",
    "default",
    "nude",
    "robe",
    "tunic",
    "dress",
    "casual",
    "uniform",
    "swimsuit",
    "underwear",
    "sportswear",
    "bikini",
    "nun",
}
_LOGGER = logging.getLogger(__name__)


class ProfileInput(BaseModel):
    label: str = ""
    aliases: list[str] = Field(default_factory=list)
    selection_guide: str = ""
    visual_context: str = ""
    image_match_hints: list[str] = Field(default_factory=list)
    gender_tag: str = ""
    outfit_tags: list[str] = Field(default_factory=list)
    appearance_tags: list[str] = Field(default_factory=list)


class CandidateInput(ProfileInput):
    number: int | None = None
    character: str = Field(min_length=1)
    name: str = ""
    visual_card_id: str = ""
    visual_card_label: str = ""
    trigger: str = ""


class TargetCharacterInput(BaseModel):
    character: str = Field(min_length=1)
    profiles: dict[str, ProfileInput] = Field(min_length=1)


class CharacterAllocationRequest(BaseModel):
    stage: Literal["characters"]
    bot_name: str = Field(min_length=1)
    source_bot_name: str = ""
    project_name: str = ""
    all_target_characters: list[str] = Field(default_factory=list)
    targets: list[TargetCharacterInput] = Field(min_length=1)
    candidates: list[CandidateInput] = Field(min_length=1)


class ProfileAllocationRequest(BaseModel):
    stage: Literal["profiles"]
    bot_name: str = Field(min_length=1)
    source_bot_name: str = ""
    project_name: str = ""
    character: str = Field(min_length=1)
    profiles: dict[str, ProfileInput] = Field(min_length=1)
    candidates: list[CandidateInput] = Field(min_length=1)


def _truncate(text: str, limit: int) -> str:
    cleaned = str(text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip()


def _dedupe_clean(values: list[str], limit: int) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in values:
        text = str(raw or "").strip()
        if not text:
            continue
        folded = text.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        result.append(text)
        if len(result) >= limit:
            break
    return result


def _compact(data: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in data.items() if value not in ("", [], {}, None)}


def _extract_prompt_snippet(raw_positive: str, limit: int = 240) -> str:
    text = str(raw_positive or "").strip()
    if not text:
        return ""
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except Exception:
            parsed = None
        if isinstance(parsed, dict):
            fields = parsed.get("fields")
            if isinstance(fields, dict):
                for key in ("ANIMA_CONTENT", "SDXL_CONTENT", "MOSS_CONTENT", "content", "caption"):
                    value = fields.get(key)
                    if isinstance(value, str) and value.strip():
                        text = value.strip()
                        break
            else:
                summary = parsed.get("summary")
                if isinstance(summary, dict) and isinstance(summary.get("caption"), str) and summary["caption"].strip():
                    text = summary["caption"].strip()
    text = re.sub(r"\s+", " ", text).strip(" ,")
    return _truncate(text, limit)


def _load_candidate_training_hints(
    source_bot_name: str,
    project_name: str,
    candidate: CandidateInput,
) -> dict[str, Any]:
    if not source_bot_name.strip() or not project_name.strip():
        return {}
    try:
        directory = Path(
            _bot_project_training_dir(
                source_bot_name,
                project_name,
                candidate.character,
                candidate.visual_card_id,
            )
        )
        if not directory.is_dir():
            return {}
        image_stems: list[str] = []
        prompt_excerpts: list[str] = []
        for entry in sorted(directory.iterdir(), key=lambda item: item.name.casefold()):
            if not entry.is_file():
                continue
            if len(image_stems) < 4 and entry.suffix.lower() in IMAGE_EXTENSIONS:
                image_stems.append(_truncate(entry.stem, 100))
            if len(prompt_excerpts) < 2 and entry.name.endswith("_prompt.json"):
                try:
                    payload = json.loads(entry.read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    continue
                if isinstance(payload, dict):
                    raw_positive = payload.get("positive") or payload.get("original_positive") or ""
                    snippet = _extract_prompt_snippet(raw_positive, limit=240)
                    if snippet and snippet not in prompt_excerpts:
                        prompt_excerpts.append(snippet)
        return _compact({
            "training_files": image_stems,
            "training_prompt_excerpt": prompt_excerpts,
        })
    except Exception:
        return {}


def _distinctive_name_tokens(value: str) -> set[str]:
    tokens: set[str] = set()
    for token in re.findall(r"[^\W_]+", str(value or "").casefold()):
        if token in _GENERIC_NAME_TOKENS or token.isdigit():
            continue
        if token.isascii() and len(token) <= 1:
            continue
        tokens.add(token)
    return tokens


def _numbered_candidates(candidates: list[CandidateInput]) -> list[tuple[int, CandidateInput]]:
    numbered: list[tuple[int, CandidateInput]] = []
    seen: set[int] = set()
    for fallback_number, candidate in enumerate(candidates, 1):
        number = candidate.number if candidate.number is not None else fallback_number
        if type(number) is not int or number < 1 or number in seen:
            raise ValueError("후보 LoRA 번호가 중복되었거나 올바르지 않습니다.")
        seen.add(number)
        numbered.append((number, candidate))
    return numbered


def _chunk_items_by_json_size(
    items: list[dict[str, Any]],
    *,
    max_items: int,
    max_chars: int,
) -> list[list[dict[str, Any]]]:
    if not items:
        return []
    batches: list[list[dict[str, Any]]] = [[]]
    batch_chars = 0
    for item in items:
        item_chars = len(json.dumps(item, ensure_ascii=False))
        if batches[-1] and (len(batches[-1]) >= max_items or batch_chars + item_chars > max_chars):
            batches.append([])
            batch_chars = 0
        batches[-1].append(item)
        batch_chars += item_chars
    return batches


def _build_source_character_summaries(
    numbered: list[tuple[int, CandidateInput]],
    source_bot_name: str,
    project_name: str,
) -> tuple[dict[str, list[tuple[int, CandidateInput]]], list[dict[str, Any]]]:
    grouped: dict[str, list[tuple[int, CandidateInput]]] = {}
    for number, candidate in numbered:
        grouped.setdefault(candidate.character, []).append((number, candidate))

    summaries: list[dict[str, Any]] = []
    for char_name, entries in grouped.items():
        aliases = _dedupe_clean([alias for _, cand in entries for alias in cand.aliases], 16)
        lora_labels = _dedupe_clean([
            cand.visual_card_label or cand.label or cand.name
            for _, cand in entries
        ], 10)
        triggers = _dedupe_clean([cand.trigger for _, cand in entries], 6)
        gender_tags = _dedupe_clean([cand.gender_tag for _, cand in entries], 4)
        summary_parts = _dedupe_clean([
            _truncate(cand.visual_context, 180) or _truncate(cand.selection_guide, 180)
            for _, cand in entries
        ], 2)
        summary = " / ".join(summary_parts)
        training_files: list[str] = []
        if not summary and not aliases and source_bot_name and project_name:
            for _, cand in entries[:2]:
                hints = _load_candidate_training_hints(source_bot_name, project_name, cand)
                training_files.extend(hints.get("training_files") or [])
            training_files = _dedupe_clean(training_files, 6)
        summaries.append(_compact({
            "character": char_name,
            "aliases": aliases,
            "lora_labels": lora_labels,
            "triggers": triggers,
            "gender_tags": gender_tags,
            "summary": _truncate(summary, 320),
            "training_files": training_files,
        }))
    return grouped, summaries


def _exact_same_bot_matches(
    targets: list[TargetCharacterInput],
    all_target_characters: list[str],
    source_groups: dict[str, list[tuple[int, CandidateInput]]],
    same_bot: bool,
) -> dict[str, list[str]]:
    if not same_bot:
        return {}
    source_by_fold: dict[str, list[str]] = {}
    for src_name in source_groups:
        source_by_fold.setdefault(src_name.casefold(), []).append(src_name)

    all_target_folds = {
        str(name).strip().casefold()
        for name in [*all_target_characters, *(target.character for target in targets)]
        if str(name).strip()
    }
    already_exact_sources = {
        src_name for src_name in source_groups if src_name.casefold() in all_target_folds
    }
    unmatched_source_tokens = {
        src_name: _distinctive_name_tokens(src_name)
        for src_name in source_groups
        if src_name not in already_exact_sources
    }

    exact: dict[str, list[str]] = {}
    for target in targets:
        matches = source_by_fold.get(target.character.casefold())
        if not matches:
            continue
        target_tokens = _distinctive_name_tokens(target.character)
        for profile in target.profiles.values():
            for alias in profile.aliases:
                target_tokens.update(_distinctive_name_tokens(alias))
        has_unmatched_sibling = any(
            bool(target_tokens & tokens) for tokens in unmatched_source_tokens.values()
        )
        if not has_unmatched_sibling:
            exact[target.character] = matches
    return exact


def _build_target_character_summary(target: TargetCharacterInput) -> dict[str, Any]:
    profiles = list(target.profiles.values())
    aliases = _dedupe_clean([alias for prof in profiles for alias in prof.aliases], 16)
    hints = _dedupe_clean([hint for prof in profiles for hint in prof.image_match_hints], 12)
    labels = _dedupe_clean([prof.label for prof in profiles], 10)
    gender_tags = _dedupe_clean([prof.gender_tag for prof in profiles], 4)
    summary_parts = _dedupe_clean([
        _truncate(prof.visual_context, 180) or _truncate(prof.selection_guide, 180)
        for prof in profiles
    ], 2)
    return _compact({
        "character": target.character,
        "aliases": aliases,
        "image_match_hints": hints,
        "card_labels": labels,
        "gender_tags": gender_tags,
        "summary": _truncate(" / ".join(summary_parts), 320),
    })


def _resolve_source_name(raw_name: str, chunk_lookup: dict[str, str], chunk_folded: dict[str, list[str]]) -> str | None:
    if raw_name in chunk_lookup:
        return chunk_lookup[raw_name]
    folded_matches = chunk_folded.get(raw_name.casefold())
    if folded_matches and len(folded_matches) == 1:
        return folded_matches[0]
    return None


def _build_character_resolution(
    target: TargetCharacterInput,
    matched_sources: list[str],
    source_groups: dict[str, list[tuple[int, CandidateInput]]],
    same_bot: bool,
    reason: str,
) -> tuple[dict[str, dict[str, Any]] | None, dict[str, Any] | None]:
    matched_candidates: list[tuple[int, CandidateInput]] = []
    for src_name in matched_sources:
        matched_candidates.extend(source_groups.get(src_name, ()))

    if not matched_candidates:
        unmatched_reason = reason or "원본 프로젝트에 이 캐릭터의 대표 LoRA가 없어 건너뜁니다."
        return {
            pid: {"candidate": None, "reason": unmatched_reason, "match_type": "unmatched"}
            for pid in target.profiles
        }, None

    if len(matched_candidates) == 1:
        cand_num, cand = matched_candidates[0]
        resolved = {}
        for pid in target.profiles:
            is_exact_card = same_bot and bool(cand.visual_card_id) and cand.visual_card_id == pid
            if is_exact_card:
                card_reason = reason or "동일 봇의 캐릭터 이름과 프로필 카드가 정확히 일치합니다."
                match_type = "exact"
            else:
                card_reason = reason or "이 캐릭터의 단일 대표 LoRA를 모든 프로필에 배분했습니다."
                match_type = "single"
            resolved[pid] = {"candidate": cand_num, "reason": card_reason, "match_type": match_type}
        return resolved, None

    if same_bot and len(target.profiles) >= 2:
        by_card_id: dict[str, list[tuple[int, CandidateInput]]] = {}
        for entry in matched_candidates:
            card_id = entry[1].visual_card_id
            if card_id:
                by_card_id.setdefault(card_id, []).append(entry)
        if all(len(by_card_id.get(pid, ())) == 1 for pid in target.profiles):
            return {
                pid: {
                    "candidate": by_card_id[pid][0][0],
                    "reason": "동일 봇의 캐릭터 이름과 프로필 카드가 정확히 일치합니다.",
                    "match_type": "exact",
                }
                for pid in target.profiles
            }, None

    return None, {
        "character": target.character,
        "source_characters": matched_sources,
        "candidate_numbers": [num for num, _ in matched_candidates],
        "character_reason": reason,
    }


async def _run_character_match_batch(
    *,
    prompt: str,
    allocation: CharacterAllocationRequest,
    target_batch: list[TargetCharacterInput],
    source_chunk: list[dict[str, Any]],
    all_roster: list[str],
    already_matched: dict[str, list[str]],
    target_instruction: str,
    source_instruction: str,
    batch_index: int,
    batch_count: int,
    chunk_index: int,
    chunk_count: int,
) -> tuple[bool, dict[str, dict[str, Any]], str]:
    target_names = [target.character for target in target_batch]
    target_set = set(target_names)
    chunk_names = [item["character"] for item in source_chunk]
    chunk_lookup = {name: name for name in chunk_names}
    chunk_folded: dict[str, list[str]] = {}
    for name in chunk_names:
        chunk_folded.setdefault(name.casefold(), []).append(name)

    accepted: dict[str, dict[str, Any]] = {}

    def validate(raw: str) -> tuple[bool, str]:
        parsed = parse_llm_json(raw)
        rows = parsed.get("matches") if isinstance(parsed, dict) else None
        if not isinstance(rows, list):
            return False, "Return a JSON object with a matches array covering every target character."
        result: dict[str, dict[str, Any]] = {}
        invalid_sources: list[str] = []
        invalid_confidence: list[str] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            char_name = row.get("character")
            if not isinstance(char_name, str) or char_name not in target_set:
                continue
            raw_sources = row.get("source_characters")
            if not isinstance(raw_sources, list) or any(not isinstance(item, str) for item in raw_sources):
                return False, f"source_characters for {char_name!r} must be an array of strings."
            raw_conf = row.get("confidence")
            if raw_conf is None and not raw_sources:
                confidence = "none"
            elif isinstance(raw_conf, str) and raw_conf.strip().casefold() in _CONFIDENCE_RANK:
                confidence = raw_conf.strip().casefold()
            else:
                invalid_confidence.append(f"{char_name}:{raw_conf!r}")
                continue
            resolved_sources: list[str] = []
            for raw_src in raw_sources:
                cleaned = raw_src.strip()
                if not cleaned:
                    continue
                canonical = _resolve_source_name(cleaned, chunk_lookup, chunk_folded)
                if canonical is None:
                    invalid_sources.append(f"{char_name}:{raw_src!r}")
                    continue
                if canonical not in resolved_sources:
                    resolved_sources.append(canonical)
            if confidence in {"low", "none"}:
                resolved_sources = []
            reason = _truncate(row.get("reason") if isinstance(row.get("reason"), str) else "", 300)
            result[char_name] = {
                "source_characters": resolved_sources,
                "confidence": confidence,
                "reason": reason,
            }
        if invalid_confidence:
            return False, f"Use confidence from high, medium, low, none. Invalid: {invalid_confidence[:8]}"
        if invalid_sources:
            return False, f"Copy source_characters verbatim from the supplied source_characters list. Unknown: {invalid_sources[:8]}"
        missing = sorted(target_set - result.keys())
        if missing:
            return False, f"Return exactly one match entry for every target character. Missing: {missing}"
        accepted.clear()
        accepted.update(result)
        return True, ""

    payload = _compact({
        "asset_output_instruction": target_instruction,
        "source_asset_output_instruction": source_instruction,
        "all_target_characters": all_roster,
        "already_matched": already_matched,
        "target_characters": [_build_target_character_summary(target) for target in target_batch],
        "source_characters": source_chunk,
    })
    context = create_llm_execution_context(
        TASK_KEY,
        call_name="LoRA LLM 배분 (캐릭터 매칭)",
        json_mode=True,
        metadata={
            "stage": "characters",
            "bot_name": allocation.bot_name,
            "source_bot_name": allocation.source_bot_name,
            "project_name": allocation.project_name,
            "target_count": len(target_batch),
            "source_count": len(source_chunk),
            "batch": batch_index,
            "batch_count": batch_count,
            "source_chunk": chunk_index,
            "source_chunk_count": chunk_count,
        },
    )
    result = await callLLMTaskResult(
        TASK_KEY,
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        json_mode=True,
        result_validator=validate,
        execution_context=context,
    )
    if result.accepted and accepted:
        return True, accepted, ""
    return False, {}, result.reason or "LLM 캐릭터 매칭 응답을 확인하지 못했습니다."


async def _handle_character_stage(allocation: CharacterAllocationRequest) -> web.Response:
    try:
        numbered = _numbered_candidates(allocation.candidates)
    except ValueError as exc:
        return web.json_response({"success": False, "error": str(exc)}, status=400)

    target_bot = allocation.bot_name.strip()
    source_bot = allocation.source_bot_name.strip() or target_bot
    same_bot = source_bot == target_bot

    target_instruction = _truncate(
        await asyncio.to_thread(get_bot_asset_output_instruction, target_bot),
        6000,
    )
    source_instruction = ""
    if not same_bot:
        source_instruction = _truncate(
            await asyncio.to_thread(get_bot_asset_output_instruction, source_bot),
            4000,
        )

    source_groups, source_summaries = await asyncio.to_thread(
        _build_source_character_summaries,
        numbered,
        source_bot,
        allocation.project_name.strip(),
    )
    all_roster = _dedupe_clean(
        [*allocation.all_target_characters, *(target.character for target in allocation.targets)],
        1000,
    )
    exact_matches = _exact_same_bot_matches(allocation.targets, all_roster, source_groups, same_bot)
    matched_by_character: dict[str, dict[str, Any]] = {
        char_name: {"source_characters": src_list, "confidence": "high", "reason": ""}
        for char_name, src_list in exact_matches.items()
    }
    unresolved_targets = [target for target in allocation.targets if target.character not in matched_by_character]
    failed_characters: dict[str, str] = {}

    if unresolved_targets:
        prompt = await asyncio.to_thread(_CHARACTER_MATCH_PROMPT_PATH.read_text, encoding="utf-8")
        target_summaries = [_build_target_character_summary(target) for target in unresolved_targets]
        target_lookup = {target.character: target for target in unresolved_targets}
        target_batches_raw = _chunk_items_by_json_size(target_summaries, max_items=25, max_chars=14000)
        source_chunks = _chunk_items_by_json_size(source_summaries, max_items=500, max_chars=24000)
        already_matched = {char_name: list(src_list) for char_name, src_list in exact_matches.items()}

        for batch_index, raw_batch in enumerate(target_batches_raw, 1):
            batch_targets = [target_lookup[item["character"]] for item in raw_batch]
            batch_failed = ""
            batch_merged: dict[str, dict[str, Any]] = {
                target.character: {"source_characters": [], "confidence": "none", "reason": ""}
                for target in batch_targets
            }
            for chunk_index, source_chunk in enumerate(source_chunks, 1):
                ok, chunk_matches, error_reason = await _run_character_match_batch(
                    prompt=prompt,
                    allocation=allocation,
                    target_batch=batch_targets,
                    source_chunk=source_chunk,
                    all_roster=all_roster,
                    already_matched=already_matched,
                    target_instruction=target_instruction,
                    source_instruction=source_instruction,
                    batch_index=batch_index,
                    batch_count=len(target_batches_raw),
                    chunk_index=chunk_index,
                    chunk_count=len(source_chunks),
                )
                if not ok:
                    batch_failed = error_reason
                    _LOGGER.warning(
                        "LoRA LLM 배분(캐릭터 매칭) 실패: batch=%s/%s chunk=%s/%s reason=%s",
                        batch_index,
                        len(target_batches_raw),
                        chunk_index,
                        len(source_chunks),
                        error_reason,
                    )
                    break
                for char_name, entry in chunk_matches.items():
                    current = batch_merged[char_name]
                    src_list = entry["source_characters"]
                    if src_list:
                        for src_name in src_list:
                            if src_name not in current["source_characters"]:
                                current["source_characters"].append(src_name)
                        if _CONFIDENCE_RANK[entry["confidence"]] >= _CONFIDENCE_RANK[current["confidence"]]:
                            current["confidence"] = entry["confidence"]
                        if entry["reason"]:
                            current["reason"] = " · ".join(
                                part for part in (current["reason"], entry["reason"]) if part
                            )
                    elif not current["source_characters"] and entry["reason"] and not current["reason"]:
                        current["reason"] = entry["reason"]
            if batch_failed:
                for target in batch_targets:
                    failed_characters[target.character] = batch_failed
            else:
                matched_by_character.update(batch_merged)

    resolved: dict[str, dict[str, dict[str, Any]]] = {}
    pending_profiles: list[dict[str, Any]] = []
    for target in allocation.targets:
        if target.character in failed_characters:
            continue
        match = matched_by_character.get(target.character) or {
            "source_characters": [],
            "confidence": "none",
            "reason": "",
        }
        char_resolved, pending = _build_character_resolution(
            target,
            match["source_characters"],
            source_groups,
            same_bot,
            _truncate(match.get("reason", ""), 300),
        )
        if char_resolved is not None:
            resolved[target.character] = char_resolved
        elif pending is not None:
            pending_profiles.append(pending)

    return web.json_response({
        "resolved": resolved,
        "pending_profiles": pending_profiles,
        "failed_characters": failed_characters,
    })


async def _handle_profile_stage(allocation: ProfileAllocationRequest) -> web.Response:
    try:
        numbered = _numbered_candidates(allocation.candidates)
    except ValueError as exc:
        return web.json_response({"success": False, "error": str(exc)}, status=400)

    target_bot = allocation.bot_name.strip()
    source_bot = allocation.source_bot_name.strip() or target_bot
    project_name = allocation.project_name.strip()

    target_instruction = _truncate(
        await asyncio.to_thread(get_bot_asset_output_instruction, target_bot),
        6000,
    )
    prompt = await asyncio.to_thread(_PROFILE_MATCH_PROMPT_PATH.read_text, encoding="utf-8")

    local_to_pool: dict[int, int] = {}
    candidate_payload: list[dict[str, Any]] = []
    for local_num, (pool_num, candidate) in enumerate(numbered, 1):
        local_to_pool[local_num] = pool_num
        training_hints = await asyncio.to_thread(
            _load_candidate_training_hints,
            source_bot,
            project_name,
            candidate,
        )
        candidate_payload.append(_compact({
            "number": local_num,
            "character": candidate.character,
            "name": candidate.name,
            "label": candidate.visual_card_label or candidate.label,
            "trigger": candidate.trigger,
            "aliases": _dedupe_clean(candidate.aliases, 16),
            "selection_guide": _truncate(candidate.selection_guide, 1000),
            "visual_context": _truncate(candidate.visual_context, 800),
            "outfit_tags": _dedupe_clean(candidate.outfit_tags, 16),
            "training_hints": training_hints,
        }))

    profile_payload = {
        pid: _compact({
            "label": profile.label,
            "aliases": _dedupe_clean(profile.aliases, 16),
            "image_match_hints": _dedupe_clean(profile.image_match_hints, 12),
            "selection_guide": _truncate(profile.selection_guide, 1200),
            "visual_context": _truncate(profile.visual_context, 800),
            "outfit_tags": _dedupe_clean(profile.outfit_tags, 16),
            "appearance_tags": _dedupe_clean(profile.appearance_tags, 16),
        })
        for pid, profile in allocation.profiles.items()
    }

    accepted: dict[str, dict[str, Any]] = {}

    def validate(raw: str) -> tuple[bool, str]:
        parsed = parse_llm_json(raw)
        choices = parsed.get("assignments") if isinstance(parsed, dict) else None
        if not isinstance(choices, dict) or choices.keys() != allocation.profiles.keys():
            return False, "Return exactly one assignment for every supplied target profile ID."
        normalized: dict[str, dict[str, Any]] = {}
        for pid, entry in choices.items():
            reason = ""
            if isinstance(entry, dict):
                local_num = entry.get("candidate")
                if isinstance(entry.get("reason"), str):
                    reason = _truncate(entry["reason"], 300)
            else:
                local_num = entry
            if type(local_num) is not int or not 1 <= local_num <= len(allocation.candidates):
                return False, f"Each assignment candidate must be an integer between 1 and {len(allocation.candidates)}."
            normalized[pid] = {
                "candidate": local_to_pool[local_num],
                "reason": reason,
                "match_type": "llm",
            }
        accepted.clear()
        accepted.update(normalized)
        return True, ""

    try:
        context = create_llm_execution_context(
            TASK_KEY,
            call_name="LoRA LLM 배분 (프로필 배분)",
            json_mode=True,
            metadata={
                "stage": "profiles",
                "bot_name": allocation.bot_name,
                "source_bot_name": source_bot,
                "project_name": project_name,
                "character": allocation.character,
                "profile_count": len(allocation.profiles),
                "candidate_count": len(allocation.candidates),
            },
        )
        payload = _compact({
            "asset_output_instruction": target_instruction,
            "character": allocation.character,
            "target_profiles": profile_payload,
            "candidates": candidate_payload,
        })
        result = await callLLMTaskResult(
            TASK_KEY,
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            json_mode=True,
            result_validator=validate,
            execution_context=context,
        )
        if result.accepted and accepted:
            return web.json_response({"assignments": accepted})
        _LOGGER.warning("LoRA LLM 배분(프로필 배분) 실패: %s", result.reason)
    except Exception:
        _LOGGER.exception("LoRA LLM 배분(프로필 배분) 실패")
    return web.json_response(
        {"success": False, "error": "모든 프로필에 대한 LLM 배분 결과를 받지 못했습니다. LLM 로그를 확인하고 다시 시도하세요."},
        status=502,
    )


async def handle_bot_lora_allocation(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"success": False, "error": "배분 요청 JSON을 확인하세요."}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"success": False, "error": "배분 요청 형식을 확인하세요."}, status=400)

    stage = body.get("stage")
    try:
        if stage == "characters":
            allocation = CharacterAllocationRequest.model_validate(body)
        elif stage == "profiles":
            allocation = ProfileAllocationRequest.model_validate(body)
        else:
            return web.json_response({"success": False, "error": "배분 단계(stage)와 요청 형식을 확인하세요."}, status=400)
    except ValueError:
        return web.json_response({"success": False, "error": "배분할 캐릭터, 프로필 카드와 프로젝트 LoRA를 확인하세요."}, status=400)

    if isinstance(allocation, CharacterAllocationRequest):
        return await _handle_character_stage(allocation)
    return await _handle_profile_stage(allocation)
