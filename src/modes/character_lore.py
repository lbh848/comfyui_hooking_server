"""Imported lore belongs to a character, independently of its visual cards."""
from copy import deepcopy
import asyncio
import hashlib
from importlib import import_module
import json
from pathlib import Path
import re
import threading
import traceback

from json_store import JsonFileCache, write_json_atomic


CHARACTER_LORE_AUTO_LINK_TASK = "character_lore_auto_link"
LORE_NPC_GENERATION_TASK = "lore_npc_generation"
CHARACTER_LORE_FILENAME = ".character_lore.json"
CHARACTER_LORE_STORE_VERSION = 1
LORE_NPC_MAX_CARDS_PER_BATCH = 5
LORE_PROFILE_MAX_CHARS_PER_BATCH = 6
LORE_PROFILE_MAX_ESTIMATED_PROFILES_PER_BATCH = 24

_lore_store_lock = threading.RLock()
_lore_store_caches: dict[str, JsonFileCache] = {}

_IMAGE_EXT_RE = re.compile(r"\.(?:webp|png|jpe?g|gif|bmp|avif)$", re.IGNORECASE)
_MARKDOWN_SUBHEADING_RE = re.compile(r"^#{2,4}\s+(.+?)\s*$", re.MULTILINE)
_IMAGE_GUIDANCE_PRIORITY_RE = re.compile(
    r"<img\b|\{\{(?:img|raw)::|\bimage\s+(?:output|command|protocol|tag|format|rule|prefix|asset)"
    r"|\basset\s+(?:output|prompt|list|command)|이미지\s*(?:에셋|출력|태그|명령)|에셋\s*(?:출력|목록)",
    re.IGNORECASE,
)
_DOT_SEP_RE = re.compile(r"\.(?!\s)")
_OPAQUE_TOKEN_RE = re.compile(r"^(?:[0-9a-f]{12,}|\d+)$", re.IGNORECASE)
_HINT_SPLIT_RE = re.compile(r"[^\w\uAC00-\uD7A3\u3040-\u30FF\u4E00-\u9FFF]+")
_GENERIC_IMAGE_PREFIXES = frozenset({
    "char", "chr", "ch", "character", "npc", "img", "image", "pic", "cg",
    "bg", "background", "event", "ev", "icon", "ui", "portrait", "stand",
    "standing", "sprite", "sd", "chibi", "face", "bust", "full", "sub",
    "main", "extra", "asset", "assets", "st", "ill", "illust", "art",
    "cut", "scene", "ep", "act", "frame", "card", "avatar", "thumb",
    "thumbnail", "misc", "other", "common", "shared", "system", "sys",
})
_TITLE_WORD_PREFIXES = frozenset({
    "sir", "lord", "lady", "abbess", "brother", "sister", "father", "mother",
    "king", "queen", "prince", "princess", "duke", "duchess", "count", "baron",
    "bishop", "captain", "general", "commander", "chief", "master", "elder",
    "doctor", "dr", "mr", "ms", "mrs", "miss", "gm", "the", "a", "an",
})
_VARIANT_SUBPREFIX_TOKENS = frozenset({
    "alter", "ts", "genderbend", "girl", "boy", "female", "male", "fem", "futa",
    "child", "young", "kid", "loli", "shota", "adult", "lily", "chibi", "sd",
})
_COMPOUND_TOKEN_SPLIT_RE = re.compile(r"(?:_|[^\w\uAC00-\uD7A3\u3040-\u30FF\u4E00-\u9FFF])+")
_SPACE_DOT_UNDERSCORE_SPLIT_RE = re.compile(r"[\s_.]+")


def _normalize_roster_variants(raw_variants) -> list[str]:
    if isinstance(raw_variants, str):
        raw_variants = [raw_variants]
    if not isinstance(raw_variants, list):
        return []
    result = []
    seen = set()
    for item in raw_variants:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()[:120]
        if not cleaned:
            continue
        folded = cleaned.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        result.append(cleaned)
        if len(result) >= 19:
            break
    return result


def _parse_lore_npc_candidates(raw, anchors, *, secondary_bot):
    from modes.illustration_npc import lore_npc_card, parse_candidate
    from modes.llm_prompt_edit import parse_llm_json, salvage_json_array_objects
    from modes.visual_profiles import MAX_VISUAL_CARDS

    issues = []
    result = parse_llm_json(raw, repair_closing_brackets=True)
    if result is None:
        rows, skipped = salvage_json_array_objects(raw, ("characters", "candidates", "npc_candidates"))
        if not rows:
            raise ValueError("LLM 응답을 JSON으로 읽을 수 없습니다.")
        if skipped:
            issues.append(f"JSON 구문이 손상된 인물 항목 {skipped}개를 건너뛰고 {len(rows)}개를 복구했습니다.")
    else:
        rows = result
        if isinstance(result, dict):
            rows = next((result[key] for key in ("candidates", "npc_candidates", "characters") if key in result), None)
        if not isinstance(rows, list):
            raise ValueError("LLM 응답에서 인물 목록(candidates)을 읽을 수 없습니다.")
    candidates = []
    for index, row in enumerate(rows, 1):
        name = row.get("name") if isinstance(row, dict) else None
        try:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("인물 이름이 없습니다.")
            raw_profiles = row.get("profiles") if isinstance(row.get("profiles"), list) else None
            fields = row.get("card", row)
            raw_extras = row.get("extra_profiles") if isinstance(row.get("extra_profiles"), list) else None
            if (
                isinstance(fields, dict)
                and not fields.get("appearance")
                and not fields.get("gender_tag")
                and raw_profiles
                and isinstance(raw_profiles[0], dict)
            ):
                fields = {**row, **raw_profiles[0]}
                if raw_extras is None:
                    raw_extras = raw_profiles[1:]
            elif raw_extras is None and raw_profiles:
                raw_extras = raw_profiles
            description = row.get("description")
            if description is None and isinstance(fields, dict):
                description = fields.get("visual_context") or fields.get("selection_guide")
            if not isinstance(description, str) or not description.strip():
                raise ValueError("인물 설명이 없습니다.")
            storage_name = "_".join(name.split())
            aliases = row.get("aliases", [])
            if isinstance(aliases, str):
                aliases = [aliases]
            elif not isinstance(aliases, list):
                aliases = []
            if storage_name != name.strip():
                aliases = [*aliases, name.strip()]
            references = row.get("anchors")
            if type(references) is int:
                references = [references]
            candidate = parse_candidate({**row, "name": storage_name, "aliases": aliases, "description": description,
                                         "anchors": references}, anchors, repair=True)
            candidate["card"] = lore_npc_card(candidate, fields, secondary_bot=secondary_bot)
            primary_sig = (
                candidate["card"]["gender_tag"],
                tuple(tag.casefold() for tag in candidate["card"]["appearance"]),
                tuple(tag.casefold() for tag in candidate["card"]["default_outfit"]),
            )
            extra_profiles = []
            for extra_row in raw_extras or ():
                if len(extra_profiles) >= MAX_VISUAL_CARDS - 1:
                    break
                if not isinstance(extra_row, dict):
                    continue
                raw_label = str(extra_row.get("label") or extra_row.get("name") or "").strip()
                extra_label = raw_label[:80] or f"카드 {len(extra_profiles) + 2}"
                extra_guide = str(extra_row.get("selection_guide") or extra_row.get("description") or "").strip()[:500] or extra_label
                raw_extra_aliases = extra_row.get("aliases", [])
                if isinstance(raw_extra_aliases, str):
                    raw_extra_aliases = [raw_extra_aliases]
                elif not isinstance(raw_extra_aliases, list):
                    raw_extra_aliases = []
                extra_aliases = list(dict.fromkeys(
                    item.strip() for item in raw_extra_aliases if isinstance(item, str) and item.strip()
                ))
                extra_candidate = {
                    **candidate,
                    "name": storage_name,
                    "aliases": extra_aliases,
                    "description": extra_guide,
                }
                try:
                    extra_card = lore_npc_card(extra_candidate, extra_row, secondary_bot=secondary_bot)
                except ValueError as exc:
                    issues.append(f"{storage_name} ({extra_label}) · {exc}")
                    continue
                extra_sig = (
                    extra_card["gender_tag"],
                    tuple(tag.casefold() for tag in extra_card["appearance"]),
                    tuple(tag.casefold() for tag in extra_card["default_outfit"]),
                )
                generic_label = not raw_label or raw_label.casefold() in {"card_1", "카드 1", "primary", "default", storage_name.casefold()}
                if extra_sig == primary_sig and generic_label:
                    continue
                extra_profiles.append({
                    "label": extra_label,
                    "selection_guide": extra_guide,
                    "aliases": extra_aliases,
                    "card": extra_card,
                })
            candidate["extra_profiles"] = extra_profiles
            candidates.append(candidate)
        except ValueError as exc:
            label = name.strip() if isinstance(name, str) and name.strip() else f"{index}번째 후보"
            issues.append(f"{label} · {exc}")
    return candidates, issues


def lore_entry_batches(entries, batch_chars):
    if type(batch_chars) is not int or not 5000 <= batch_chars <= 80000:
        raise ValueError("한 번에 분석할 글자 수는 5,000~80,000자 범위에서 선택하세요.")
    batches = [[]]
    size = 2  # The brackets in the JSON entries array.
    for index, entry in enumerate(entries):
        anchor = f"C{index + 1:03d}"
        content = format_character_lore([entry])
        offset = 0
        while offset < len(content):
            # format_character_lore includes the original title, keys and body.
            length = min(batch_chars, len(content) - offset)
            part = {"anchor": anchor, "text": content[offset:offset + length]}
            part_size = len(json.dumps(part, ensure_ascii=False))
            while part_size + 2 > batch_chars:
                length = min(length - 1, length * (batch_chars - 2) // part_size)
                part["text"] = content[offset:offset + length]
                part_size = len(json.dumps(part, ensure_ascii=False))
            if batches[-1] and size + 2 + part_size > batch_chars:
                batches.append([])
                size = 2
            size += part_size + (2 if batches[-1] else 0)
            batches[-1].append(part)
            offset += length
    return batches


_lore_npc_batches = lore_entry_batches


def _lore_task_max_concurrency(task_key: str) -> int:
    from modes.llm_service import routing_primary_max_concurrency

    try:
        return max(1, int(routing_primary_max_concurrency(task_key) or 1))
    except Exception:
        return 1


async def _run_lore_batches(batches, concurrency: int, run_batch, *, warmup_first: bool = False) -> bool:
    if not batches:
        return False
    start_index = 1
    remaining_batches = batches
    if warmup_first and len(batches) > 1 and concurrency > 1:
        try:
            first_cancelled = await run_batch(1, batches[0])
        except asyncio.CancelledError:
            return True
        if first_cancelled:
            return True
        start_index = 2
        remaining_batches = batches[1:]
    worker_count = min(max(1, concurrency), len(remaining_batches))
    pending = iter(enumerate(remaining_batches, start=start_index))
    cancelled = False
    workers: list[asyncio.Task] = []

    def _cancel_other_workers(current: asyncio.Task | None = None) -> None:
        for task in workers:
            if task is not current and not task.done():
                task.cancel()

    async def _worker() -> None:
        nonlocal cancelled
        current = asyncio.current_task()
        while not cancelled:
            try:
                number, batch = next(pending)
            except StopIteration:
                return
            try:
                batch_cancelled = await run_batch(number, batch)
            except asyncio.CancelledError:
                cancelled = True
                _cancel_other_workers(current)
                raise
            if batch_cancelled:
                cancelled = True
                _cancel_other_workers(current)
                return

    workers.extend(asyncio.create_task(_worker()) for _ in range(worker_count))
    try:
        await asyncio.gather(*workers)
    except asyncio.CancelledError:
        cancelled = True
        _cancel_other_workers()
        await asyncio.gather(*workers, return_exceptions=True)
    except Exception:
        cancelled = True
        _cancel_other_workers()
        await asyncio.gather(*workers, return_exceptions=True)
        raise
    return cancelled


def _merge_tag_lists(existing, incoming) -> list[str]:
    merged = []
    seen = set()
    for raw in (*(existing or ()), *(incoming or ())):
        tag = str(raw).strip()
        if not tag:
            continue
        folded = tag.casefold()
        if folded not in seen:
            seen.add(folded)
            merged.append(tag)
    return merged


def _verbatim_aliases_for_entries(aliases, entry_indexes, entries, *, extra_evidence_text: str = "") -> list[str]:
    evidence_parts = []
    for index in entry_indexes:
        if 0 <= index < len(entries):
            entry = entries[index]
            evidence_parts.extend((entry["title"], *entry["keys"], *entry["secondary_keys"], entry["content"]))
    if extra_evidence_text:
        evidence_parts.append(extra_evidence_text)
    evidence = "\n".join(evidence_parts).casefold()
    kept = []
    seen = set()
    for raw in aliases or ():
        alias = str(raw or "").strip()
        if not alias:
            continue
        folded = alias.casefold()
        if folded in seen or folded not in evidence:
            continue
        seen.add(folded)
        kept.append(alias)
    return kept


def _compact_match_key(text: str) -> str:
    return re.sub(r"[\W_]+", "", str(text or "").casefold())


def _normalize_target_key(name: str) -> str:
    return re.sub(r"[\s_]+", "_", str(name or "")).strip("_").casefold()


def _parse_lore_roster_mentions(raw, anchors):
    from modes.illustration_npc import parse_candidate
    from modes.llm_prompt_edit import parse_llm_json, salvage_json_array_objects

    issues = []
    result = parse_llm_json(raw, repair_closing_brackets=True)
    if result is None:
        rows, skipped = salvage_json_array_objects(raw, ("characters", "candidates", "npc_candidates"))
        if not rows:
            raise ValueError("LLM 응답을 JSON으로 읽을 수 없습니다.")
        if skipped:
            issues.append(f"JSON 구문이 손상된 인물 항목 {skipped}개를 건너뛰고 {len(rows)}개를 복구했습니다.")
    else:
        rows = result
        if isinstance(result, dict):
            rows = next((result[key] for key in ("characters", "candidates", "npc_candidates") if key in result), None)
        if not isinstance(rows, list):
            raise ValueError("LLM 응답에서 인물 목록(characters)을 읽을 수 없습니다.")
    mentions = []
    for index, row in enumerate(rows, 1):
        name = row.get("name") if isinstance(row, dict) else None
        try:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("인물 이름이 없습니다.")
            storage_name = "_".join(name.split())
            aliases = row.get("aliases", [])
            if isinstance(aliases, str):
                aliases = [aliases]
            elif not isinstance(aliases, list):
                aliases = []
            if storage_name != name.strip():
                aliases = [*aliases, name.strip()]
            references = row.get("anchors")
            if type(references) is int:
                references = [references]
            identity = str(row.get("identity") or row.get("description") or "").strip()
            if not identity:
                identity = name.replace("_", " ").strip()
            parsed = parse_candidate(
                {**row, "name": storage_name, "aliases": aliases, "description": identity, "anchors": references},
                anchors,
                repair=True,
            )
            mentions.append({
                "name": parsed["name"],
                "aliases": parsed["aliases"],
                "identity": parsed["description"],
                "variants": _normalize_roster_variants(row.get("variants")),
                "anchors": parsed["anchors"],
            })
        except ValueError as exc:
            label = name.strip() if isinstance(name, str) and name.strip() else f"{index}번째 인물"
            issues.append(f"{label} · {exc}")
    return mentions, issues


def _parse_lore_roster_reconciliation(raw, valid_ids, existing_roster):
    from modes.bot_mode import validate_bot_storage_name
    from modes.llm_prompt_edit import parse_llm_json

    result = parse_llm_json(raw, repair_closing_brackets=True)
    if isinstance(result, dict):
        rows = result.get("merges")
    elif isinstance(result, list):
        rows = result
    else:
        raise ValueError("LLM 응답을 JSON으로 읽을 수 없습니다.")
    if not isinstance(rows, list):
        raise ValueError("LLM 응답에서 인물 통합 목록(merges)을 읽을 수 없습니다.")

    existing_by_cf = {str(name).casefold(): name for name in existing_roster}
    claimed_ids = set()
    merges = []
    issues = []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            issues.append(f"통합 항목 {index}번 형식이 올바르지 않습니다.")
            continue
        raw_canonical = row.get("canonical")
        if not isinstance(raw_canonical, str) or not raw_canonical.strip():
            issues.append(f"통합 항목 {index}번의 canonical 이름이 없습니다.")
            continue
        canonical = "_".join(raw_canonical.split())
        if canonical.casefold() in existing_by_cf:
            canonical = existing_by_cf[canonical.casefold()]
        else:
            error = validate_bot_storage_name(canonical, "NPC 이름")
            if error or "," in canonical or "\n" in canonical:
                issues.append(f"{canonical} · {error or '이름에 쉼표나 줄바꿈을 사용할 수 없습니다.'}")
                continue
        raw_ids = row.get("ids")
        if not isinstance(raw_ids, list):
            issues.append(f"{canonical} · ids 배열이 없습니다.")
            continue
        ids = []
        seen_local = set()
        for raw_id in raw_ids:
            if type(raw_id) is not int or raw_id not in valid_ids:
                continue
            if raw_id in seen_local:
                continue
            if raw_id in claimed_ids:
                issues.append(f"{canonical} · 중복 참조된 후보 ID {raw_id}를 제외했습니다.")
                continue
            seen_local.add(raw_id)
            ids.append(raw_id)
        if not ids:
            continue
        if len(ids) == 1 and canonical.casefold() not in existing_by_cf:
            continue
        claimed_ids.update(ids)
        merge_entry = {"canonical": canonical, "ids": ids}
        variants = _normalize_roster_variants(row.get("variants"))
        if variants:
            merge_entry["variants"] = variants
        merges.append(merge_entry)
    return merges, issues


def _join_identities(values, limit=400) -> str:
    unique = []
    seen = set()
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        folded = text.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        unique.append(text)
    return "; ".join(unique)[:limit]


def _merge_raw_roster_item(roster_map: dict, number: int, mention: dict, entries, existing_by_cf: dict) -> None:
    name = mention["name"]
    key = name.casefold()
    canonical = existing_by_cf.get(key, name)
    current = roster_map.setdefault(key, {
        "name": canonical,
        "aliases": [],
        "identities": [],
        "variants": [],
        "entry_indexes": [],
        "source_batches": set(),
    })
    current["source_batches"].add(number)
    new_indexes = [int(anchor[1:]) - 1 for anchor in mention["anchors"]]
    for index in new_indexes:
        if 0 <= index < len(entries) and index not in current["entry_indexes"]:
            current["entry_indexes"].append(index)
    current["entry_indexes"].sort()
    combined_aliases = _verbatim_aliases_for_entries(
        [*current["aliases"], *mention["aliases"]], current["entry_indexes"], entries,
    )
    current["aliases"] = combined_aliases
    identity = str(mention.get("identity") or "").strip()
    if identity and identity.casefold() not in {item.casefold() for item in current["identities"]}:
        current["identities"].append(identity)
    current["variants"] = _normalize_roster_variants([*current["variants"], *(mention.get("variants") or ())])


def _apply_roster_reconciliation(raw_roster, merges, entries, existing_roster) -> list[dict]:
    existing_by_cf = {str(name).casefold(): name for name in existing_roster}
    canonical_for_id = {}
    merge_variants_by_key: dict[str, list[str]] = {}
    for merge in merges:
        target = merge["canonical"]
        if target.casefold() in existing_by_cf:
            target = existing_by_cf[target.casefold()]
        target_key = target.casefold()
        if merge.get("variants"):
            merge_variants_by_key.setdefault(target_key, []).extend(merge["variants"])
        for cid in merge["ids"]:
            canonical_for_id[cid] = target

    unified_map = {}
    for idx, item in enumerate(raw_roster, 1):
        target_name = canonical_for_id.get(idx, item["name"])
        if target_name.casefold() in existing_by_cf:
            target_name = existing_by_cf[target_name.casefold()]
        key = target_name.casefold()
        current = unified_map.setdefault(key, {
            "name": target_name,
            "raw_aliases": [],
            "identities": [],
            "raw_variants": list(merge_variants_by_key.get(key, ())),
            "entry_indexes": set(),
        })
        current["entry_indexes"].update(item["entry_indexes"])
        current["raw_aliases"].extend(item["aliases"])
        current["identities"].extend(item["identities"])
        current["raw_variants"].extend(item.get("variants") or ())
        if item["name"].casefold() != target_name.casefold():
            current["raw_aliases"].append(item["name"])
            item_cf = item["name"].casefold()
            item_tokens = [token for token in _COMPOUND_TOKEN_SPLIT_RE.split(item_cf) if token]
            is_variant_name = (
                any(token in _VARIANT_SUBPREFIX_TOKENS for token in item_tokens)
                or item_cf.startswith(f"{target_name.casefold()}_")
            )
            if is_variant_name:
                current["raw_variants"].append(item["name"])

    unified = []
    for current in unified_map.values():
        sorted_indexes = sorted(i for i in current["entry_indexes"] if 0 <= i < len(entries))
        aliases = _verbatim_aliases_for_entries(current["raw_aliases"], sorted_indexes, entries)
        unified.append({
            "name": current["name"],
            "aliases": aliases,
            "identity": _join_identities(current["identities"]),
            "variants": _normalize_roster_variants(current["raw_variants"]),
            "entry_indexes": sorted_indexes,
            "anchors": [f"C{i + 1:03d}" for i in sorted_indexes],
        })
    return unified


def _slice_shared_lore_entry(formatted_text: str, target_characters, anchor: str) -> str:
    if len(formatted_text) <= 6000:
        return formatted_text
    marker = "Content:\n"
    marker_pos = formatted_text.find(marker)
    if marker_pos == -1:
        return formatted_text
    prefix = formatted_text[:marker_pos + len(marker)]
    content_body = formatted_text[marker_pos + len(marker):]
    matches = list(_MARKDOWN_SUBHEADING_RE.finditer(content_body))
    if len(matches) < 8:
        return formatted_text
    preamble = content_body[:matches[0].start()]
    sections = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content_body)
        heading = match.group(1).strip()
        sections.append((heading.casefold(), _compact_match_key(heading), content_body[match.start():end].strip()))

    citing_targets = [target for target in target_characters if anchor in target["anchors"]]
    if not citing_targets:
        return formatted_text

    matched_indices = set()
    for target in citing_targets:
        tokens = []
        for raw_token in (target["name"], target["name"].replace("_", " "), *(target.get("aliases") or ())):
            token = str(raw_token or "").strip()
            if len(token) < 2:
                continue
            tokens.append((token.casefold(), _compact_match_key(token)))
        target_matched = False
        for sec_idx, (heading_cf, heading_compact, _body) in enumerate(sections):
            for tok_cf, tok_compact in tokens:
                if tok_cf in heading_cf or (len(tok_compact) >= 2 and tok_compact in heading_compact):
                    matched_indices.add(sec_idx)
                    target_matched = True
        if not target_matched:
            return formatted_text

    return f"{prefix}{preamble}" + "\n\n".join(sections[i][2] for i in sorted(matched_indices))


def _prune_shared_roster_entries(unified_roster, entries) -> None:
    owner_count: dict[int, int] = {}
    for target in unified_roster:
        for index in target["entry_indexes"]:
            if 0 <= index < len(entries):
                owner_count[index] = owner_count.get(index, 0) + 1

    def is_broad_shared(index: int) -> bool:
        count = owner_count.get(index, 0)
        if count >= 5:
            return True
        if count < 2:
            return False
        entry = entries[index]
        title = str(entry.get("title") or "")
        content = str(entry.get("content") or "")
        if _IMAGE_GUIDANCE_PRIORITY_RE.search(f"{title}\n{content[:2000]}"):
            return True
        if entry.get("constant") is True and len(content) >= 8000:
            return True
        return False

    for target in unified_roster:
        valid_indexes = [index for index in target["entry_indexes"] if 0 <= index < len(entries)]
        target["evidence_indexes"] = list(valid_indexes)
        specific = [index for index in valid_indexes if not is_broad_shared(index)]
        shared = [index for index in valid_indexes if is_broad_shared(index)]
        if specific:
            kept = specific
        else:
            smaller = [index for index in shared if len(str(entries[index].get("content") or "")) <= 25000]
            if smaller:
                kept = smaller
            else:
                kept = sorted(shared, key=lambda index: len(str(entries[index].get("content") or "")))[:2]
        target["entry_indexes"] = kept
        target["anchors"] = [f"C{index + 1:03d}" for index in kept]


def _lore_card_batches(
    unified_roster,
    entries,
    batch_chars,
    *,
    max_cards_per_batch=LORE_NPC_MAX_CARDS_PER_BATCH,
    profile_budget: int | None = None,
    profile_counts: dict[str, int] | None = None,
):
    formatted_entries = {f"C{i + 1:03d}": format_character_lore([entry]) for i, entry in enumerate(entries)}
    anchor_owner_count = {}
    for target in unified_roster:
        for anchor in target["anchors"]:
            anchor_owner_count[anchor] = anchor_owner_count.get(anchor, 0) + 1
    char_limit = max(batch_chars, 20000)

    def build_entries_for_targets(targets):
        anchors = sorted({anchor for target in targets for anchor in target["anchors"]}, key=lambda a: int(a[1:]))
        result = []
        for anchor in anchors:
            full = formatted_entries[anchor]
            text = _slice_shared_lore_entry(full, targets, anchor) if anchor_owner_count.get(anchor, 0) > 1 else full
            result.append({"anchor": anchor, "text": text})
        return result

    def serialized_size(entry_parts):
        return sum(len(json.dumps(part, ensure_ascii=False)) for part in entry_parts)

    def target_profile_estimate(target) -> int:
        if not profile_counts:
            return 1
        return max(1, int(profile_counts.get(target["name"].casefold(), 1)))

    groups: list[dict] = []
    for target in unified_roster:
        target_anchors = set(target["anchors"])
        target_profiles = target_profile_estimate(target)
        open_candidates = [
            batch for batch in groups
            if len(batch["targets"]) < max_cards_per_batch
            and (profile_budget is None or batch["profile_count"] + target_profiles <= profile_budget)
        ]
        open_candidates.sort(
            key=lambda batch: (len(batch["anchors"] & target_anchors), -batch["size"]),
            reverse=True,
        )
        placed = False
        for batch in open_candidates:
            candidate_targets = [*batch["targets"], target]
            size = serialized_size(build_entries_for_targets(candidate_targets))
            if size <= char_limit:
                batch["targets"].append(target)
                batch["anchors"].update(target_anchors)
                batch["size"] = size
                batch["profile_count"] += target_profiles
                placed = True
                break
        if not placed:
            initial_size = serialized_size(build_entries_for_targets([target]))
            groups.append({
                "targets": [target],
                "anchors": set(target_anchors),
                "size": initial_size,
                "profile_count": target_profiles,
            })
    built_batches = [
        {"targets": batch["targets"], "entries": build_entries_for_targets(batch["targets"])}
        for batch in groups
    ]
    if len(built_batches) <= 1:
        return built_batches

    entry_batch_freq: dict[tuple[str, str], int] = {}
    for batch in built_batches:
        for key in {(part["anchor"], part["text"]) for part in batch["entries"]}:
            entry_batch_freq[key] = entry_batch_freq.get(key, 0) + 1

    if not any(freq > 1 for freq in entry_batch_freq.values()):
        return built_batches

    grouped_indices: dict[tuple[tuple[str, str], ...], list[int]] = {}
    for idx, batch in enumerate(built_batches):
        batch["entries"].sort(
            key=lambda part: (
                0 if entry_batch_freq[(part["anchor"], part["text"])] > 1 else 1,
                -entry_batch_freq[(part["anchor"], part["text"])],
                -len(part["text"]),
                int(part["anchor"][1:]),
            )
        )
        shared_prefix = tuple(
            (part["anchor"], part["text"])
            for part in batch["entries"]
            if entry_batch_freq[(part["anchor"], part["text"])] > 1
        )
        grouped_indices.setdefault(shared_prefix, []).append(idx)

    shared_groups = [
        indices for prefix, indices in grouped_indices.items()
        if prefix and len(indices) > 1
    ]
    shared_groups.sort(key=lambda indices: (-len(indices), indices[0]))
    placed_indices: set[int] = set()
    ordered_batches: list[dict] = []
    for indices in shared_groups:
        for idx in indices:
            ordered_batches.append(built_batches[idx])
            placed_indices.add(idx)
    for idx, batch in enumerate(built_batches):
        if idx not in placed_indices:
            ordered_batches.append(batch)
    return ordered_batches


def _select_image_guidance(raw_notes, max_chars=12000) -> str:
    if not isinstance(raw_notes, list):
        return ""
    priority = []
    other = []
    seen = set()
    for raw in raw_notes:
        if not isinstance(raw, str):
            continue
        text = raw.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        if _IMAGE_GUIDANCE_PRIORITY_RE.search(text):
            priority.append(text)
        else:
            other.append(text)
    if not priority and not other:
        return ""
    return "\n\n---\n\n".join([*priority, *other])[:max_chars]


def _extract_character_guidance_excerpt(
    guidance: str,
    target: dict,
    asset_summary: dict,
    *,
    max_chars: int = 1600,
) -> str:
    text = str(guidance or "").strip()
    if not text:
        return ""
    search_terms: list[str] = []
    seen_terms: set[str] = set()

    def _add_term(raw: str) -> None:
        cleaned = str(raw or "").strip().casefold()
        if not cleaned or cleaned in seen_terms:
            return
        if cleaned.isascii() and len(cleaned) < 3:
            return
        if not cleaned.isascii() and len(cleaned) < 2:
            return
        seen_terms.add(cleaned)
        search_terms.append(cleaned)

    _add_term(target.get("name", ""))
    _add_term(str(target.get("name") or "").replace("_", " "))
    for alias in target.get("aliases") or ():
        _add_term(alias)
    for group in (asset_summary or {}).get("state_groups") or ():
        label = str(group.get("label") or "")
        key = str(group.get("key") or "")
        _add_term(label)
        _add_term(label.replace("_", " "))
        _add_term(key)
        _add_term(key.replace("_", " "))

    if not search_terms:
        return ""

    matched_lines: list[str] = []
    last_heading = ""
    included_heading = ""
    total_len = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            last_heading = line
            continue
        folded = line.casefold()
        if not any(term in folded for term in search_terms):
            continue
        if last_heading and last_heading != included_heading:
            heading_len = len(last_heading) + (1 if matched_lines else 0)
            if total_len + heading_len <= max_chars:
                matched_lines.append(last_heading)
                total_len += heading_len
                included_heading = last_heading
        line_len = len(line) + (1 if matched_lines else 0)
        if total_len + line_len > max_chars:
            break
        matched_lines.append(line)
        total_len += line_len
    return "\n".join(matched_lines)


def _parse_guidance_lines(text: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    heading = ""
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            heading = line
            continue
        items.append((heading, line))
    return items


def _format_guidance_lines(
    items: list[tuple[str, str]],
    *,
    max_chars: int | None = None,
) -> tuple[str, set[tuple[str, str]]]:
    lines: list[str] = []
    included: set[tuple[str, str]] = set()
    last_heading = ""
    total_len = 0
    for heading, line in items:
        pending_lines: list[str] = []
        if heading and heading != last_heading:
            pending_lines.append(heading)
        pending_lines.append(line)
        added_text = "\n".join(pending_lines)
        cost = len(added_text) + (1 if lines else 0)
        if max_chars is not None and total_len + cost > max_chars:
            break
        lines.extend(pending_lines)
        total_len += cost
        last_heading = heading
        included.add((heading, line))
    return "\n".join(lines), included


def _split_shared_asset_guidance(
    guidance_by_cf: dict[str, str],
    ordered_cfs: list[str],
    *,
    max_shared_chars: int = 8000,
) -> tuple[str, dict[str, str]]:
    if len(ordered_cfs) < 2:
        return "", {cf: guidance_by_cf[cf] for cf in ordered_cfs if guidance_by_cf.get(cf)}
    item_counts: dict[tuple[str, str], int] = {}
    item_order: list[tuple[str, str]] = []
    parsed_by_cf: dict[str, list[tuple[str, str]]] = {}
    for cf in ordered_cfs:
        text = guidance_by_cf.get(cf)
        if not text:
            continue
        parsed = _parse_guidance_lines(text)
        parsed_by_cf[cf] = parsed
        for item in dict.fromkeys(parsed):
            if item not in item_counts:
                item_order.append(item)
            item_counts[item] = item_counts.get(item, 0) + 1
    shared_candidates = [item for item in item_order if item_counts[item] >= 2]
    if not shared_candidates:
        return "", {cf: guidance_by_cf[cf] for cf in ordered_cfs if guidance_by_cf.get(cf)}
    shared_text, included_shared = _format_guidance_lines(shared_candidates, max_chars=max_shared_chars)
    target_guidance_by_cf: dict[str, str] = {}
    for cf in ordered_cfs:
        parsed = parsed_by_cf.get(cf)
        if not parsed:
            continue
        remaining = [item for item in parsed if item not in included_shared]
        if remaining:
            rebuilt, _ = _format_guidance_lines(remaining)
            if rebuilt:
                target_guidance_by_cf[cf] = rebuilt
    return shared_text, target_guidance_by_cf


def _parse_script_rule_blocks(text: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    section = ""
    current_block: list[str] = []
    for raw_line in str(text or "").splitlines():
        stripped = raw_line.strip()
        if stripped in ("[Asset Regex Rules]", "[Related Lua Rules]"):
            if current_block:
                block = "\n".join(current_block).strip()
                if block:
                    items.append((section, block))
                current_block = []
            section = stripped
            continue
        if raw_line.startswith("- ["):
            if current_block:
                block = "\n".join(current_block).strip()
                if block:
                    items.append((section, block))
            current_block = [raw_line]
        elif current_block:
            current_block.append(raw_line)
        elif stripped:
            current_block = [raw_line]
    if current_block:
        block = "\n".join(current_block).strip()
        if block:
            items.append((section, block))
    return items


def _format_script_rule_blocks(
    items: list[tuple[str, str]],
    *,
    max_chars: int | None = None,
) -> tuple[str, set[tuple[str, str]]]:
    by_section: dict[str, list[str]] = {}
    section_order: list[str] = []
    included: set[tuple[str, str]] = set()

    def _render(sec_map: dict[str, list[str]], order: list[str]) -> str:
        sections: list[str] = []
        for sec in order:
            joiner = "\n" if sec == "[Asset Regex Rules]" else "\n\n"
            body = joiner.join(sec_map[sec])
            sections.append(f"{sec}\n{body}" if sec else body)
        return "\n\n".join(sections)

    for section, block in items:
        candidate_order = section_order if section in by_section else [*section_order, section]
        candidate_map = {sec: list(blks) for sec, blks in by_section.items()}
        candidate_map.setdefault(section, []).append(block)
        rendered = _render(candidate_map, candidate_order)
        if max_chars is not None and len(rendered) > max_chars:
            break
        by_section = candidate_map
        section_order = candidate_order
        included.add((section, block))
    return _render(by_section, section_order), included


def _split_shared_asset_script_rules(
    script_rules_by_cf: dict[str, str],
    ordered_cfs: list[str],
    *,
    max_shared_chars: int = 8000,
) -> tuple[str, dict[str, str]]:
    if len(ordered_cfs) < 2:
        return "", {cf: script_rules_by_cf[cf] for cf in ordered_cfs if script_rules_by_cf.get(cf)}
    item_counts: dict[tuple[str, str], int] = {}
    item_order: list[tuple[str, str]] = []
    parsed_by_cf: dict[str, list[tuple[str, str]]] = {}
    for cf in ordered_cfs:
        text = script_rules_by_cf.get(cf)
        if not text:
            continue
        parsed = _parse_script_rule_blocks(text)
        parsed_by_cf[cf] = parsed
        for item in dict.fromkeys(parsed):
            if item not in item_counts:
                item_order.append(item)
            item_counts[item] = item_counts.get(item, 0) + 1
    shared_candidates = [item for item in item_order if item_counts[item] >= 2]
    if not shared_candidates:
        return "", {cf: script_rules_by_cf[cf] for cf in ordered_cfs if script_rules_by_cf.get(cf)}
    shared_text, included_shared = _format_script_rule_blocks(shared_candidates, max_chars=max_shared_chars)
    target_script_rules_by_cf: dict[str, str] = {}
    for cf in ordered_cfs:
        parsed = parsed_by_cf.get(cf)
        if not parsed:
            continue
        remaining = [item for item in parsed if item not in included_shared]
        if remaining:
            rebuilt, _ = _format_script_rule_blocks(remaining)
            if rebuilt:
                target_script_rules_by_cf[cf] = rebuilt
    return shared_text, target_script_rules_by_cf


def _parse_lore_profile_structure(raw, anchors, *, secondary_bot, allowed_gender_tags):
    from modes.bot_profile_split import normalize_image_hint_key
    from modes.illustration_npc import parse_candidate
    from modes.llm_prompt_edit import parse_llm_json, salvage_json_array_objects
    from modes.visual_profiles import MAX_VISUAL_CARDS

    issues = []
    result = parse_llm_json(raw, repair_closing_brackets=True)
    if result is None:
        rows, skipped = salvage_json_array_objects(raw, ("characters", "candidates", "npc_candidates"))
        if not rows:
            raise ValueError("LLM 응답을 JSON으로 읽을 수 없습니다.")
        if skipped:
            issues.append(f"JSON 구문이 손상된 인물 항목 {skipped}개를 건너뛰고 {len(rows)}개를 복구했습니다.")
    else:
        rows = result
        if isinstance(result, dict):
            rows = next((result[key] for key in ("characters", "candidates", "npc_candidates") if key in result), None)
        if not isinstance(rows, list):
            raise ValueError("LLM 응답에서 인물 목록(characters)을 읽을 수 없습니다.")

    allowed_by_cf = {str(tag).casefold(): str(tag) for tag in allowed_gender_tags}
    candidates = []
    for index, row in enumerate(rows, 1):
        name = row.get("name") if isinstance(row, dict) else None
        try:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("인물 이름이 없습니다.")
            storage_name = "_".join(name.split())
            aliases = row.get("aliases", [])
            if isinstance(aliases, str):
                aliases = [aliases]
            elif not isinstance(aliases, list):
                aliases = []
            if storage_name != name.strip():
                aliases = [*aliases, name.strip()]
            references = row.get("anchors")
            if type(references) is int:
                references = [references]
            description = row.get("description")
            raw_profiles = row.get("profiles") if isinstance(row.get("profiles"), list) else []
            if (description is None or not str(description).strip()) and raw_profiles and isinstance(raw_profiles[0], dict):
                description = raw_profiles[0].get("visual_context") or raw_profiles[0].get("selection_guide")
            if not isinstance(description, str) or not description.strip():
                raise ValueError("인물 설명이 없습니다.")
            candidate = parse_candidate(
                {**row, "name": storage_name, "aliases": aliases, "description": description, "anchors": references},
                anchors,
                repair=True,
            )
            profile_sources = [item for item in raw_profiles if isinstance(item, dict)] or [row]
            row_gender_raw = str(row.get("gender_tag") or "").strip()
            default_gender = allowed_by_cf.get(row_gender_raw.casefold(), "1girl")
            row_name_tag = str(row.get("name_tag") or "").strip()
            row_source_work = str(row.get("source_work") or "").strip()

            profiles = []
            for p_idx, profile_row in enumerate(profile_sources[:MAX_VISUAL_CARDS], 1):
                raw_label = str(profile_row.get("label") or profile_row.get("name") or "").strip()
                label = raw_label[:80] or f"카드 {p_idx}"
                selection_guide = str(
                    profile_row.get("selection_guide")
                    or profile_row.get("description")
                    or (candidate["description"] if p_idx == 1 else label)
                ).strip()[:4000]
                # Image-backed profiles get visual_context from their actual representative image later, not pre-image lore guesses.
                visual_context = ""
                raw_p_aliases = profile_row.get("aliases", [])
                if isinstance(raw_p_aliases, str):
                    raw_p_aliases = [raw_p_aliases]
                elif not isinstance(raw_p_aliases, list):
                    raw_p_aliases = []
                p_aliases = list(dict.fromkeys(
                    item.strip()[:160] for item in raw_p_aliases if isinstance(item, str) and item.strip()
                ))[:32]
                raw_hints = profile_row.get("image_match_hints", [])
                if isinstance(raw_hints, str):
                    raw_hints = raw_hints.split(",")
                elif not isinstance(raw_hints, list):
                    raw_hints = []
                hints = []
                seen_hints = set()
                for raw_hint in raw_hints:
                    if not isinstance(raw_hint, str):
                        continue
                    normalized_hint = normalize_image_hint_key(raw_hint)[:120].strip()
                    if normalized_hint and normalized_hint not in seen_hints:
                        seen_hints.add(normalized_hint)
                        hints.append(normalized_hint)
                        if len(hints) >= 32:
                            break
                raw_gender = str(profile_row.get("gender_tag") or "").strip()
                gender_tag = allowed_by_cf.get(raw_gender.casefold(), default_gender)
                card = {
                    "gender_tag": gender_tag,
                    "visual_context": visual_context,
                    "appearance": [],
                    "default_outfit": [],
                    "face_tags": [],
                    "eye_tags": [],
                }
                if secondary_bot:
                    p_name_tag = str(profile_row.get("name_tag") if "name_tag" in profile_row else (row_name_tag if p_idx == 1 else "") or "").strip()
                    card["name_tag"] = p_name_tag
                    p_source_work = str(profile_row.get("source_work") if "source_work" in profile_row else (row_source_work if p_idx == 1 else "") or "").strip()
                    if p_source_work:
                        card["source_work"] = p_source_work
                profile_item = {
                    "id": f"card_{p_idx}",
                    "label": label,
                    "selection_guide": selection_guide,
                    "aliases": p_aliases,
                    "card": card,
                }
                if hints:
                    profile_item["image_match_hints"] = hints
                profiles.append(profile_item)

            candidate["card"] = deepcopy(profiles[0]["card"])
            candidate["profiles"] = profiles
            candidates.append(candidate)
        except ValueError as exc:
            label = name.strip() if isinstance(name, str) and name.strip() else f"{index}번째 후보"
            issues.append(f"{label} · {exc}")
    return candidates, issues


def _expand_character_image_groups(
    stage3_groups: list[dict],
    filenames: list[str],
    candidates_by_cf: dict[str, dict],
    asset_summaries_by_cf: dict[str, dict],
) -> list[dict]:
    from modes.bot_auto_batch import image_stem
    from modes.bot_profile_split import best_hint_owner, normalize_image_hint_key

    expanded: list[dict] = []
    stage3_reason_by_cf: dict[str, str] = {}
    stage3_groups_by_cf: dict[str, list[dict]] = {}
    for group in stage3_groups:
        char_name = group.get("character")
        if not char_name:
            expanded.append({
                "group": group["group"],
                "count": group["count"],
                "samples": list(group.get("samples") or []),
                "indexes": list(group.get("indexes") or []),
                "character": None,
                "profile_index": None,
                "reason": str(group.get("reason") or ""),
            })
            continue
        cf = str(char_name).casefold()
        stage3_groups_by_cf.setdefault(cf, []).append(group)
        if cf not in stage3_reason_by_cf and group.get("reason"):
            stage3_reason_by_cf[cf] = str(group.get("reason") or "")

    for cf, original_groups in stage3_groups_by_cf.items():
        candidate = candidates_by_cf.get(cf)
        summary = asset_summaries_by_cf.get(cf)
        if summary and summary.get("groups"):
            canonical_name = candidate["name"] if candidate else None
            profiles = (candidate.get("profiles") or []) if candidate else []
            hint_entries: list[tuple[str, str]] = []
            if len(profiles) > 1:
                for idx, profile in enumerate(profiles):
                    for raw_hint in profile.get("image_match_hints") or ():
                        norm_hint = normalize_image_hint_key(raw_hint)
                        if norm_hint:
                            hint_entries.append((norm_hint, str(idx)))
            base_reason = (
                stage3_reason_by_cf.get(cf, "")
                if canonical_name
                else "프로필 구성 응답 누락"
            )
            for sub in summary["groups"]:
                profile_index: int | None = None
                if canonical_name and len(profiles) > 1 and hint_entries:
                    owner = best_hint_owner(sub.get("key") or "", hint_entries)
                    if not owner:
                        owner = best_hint_owner(sub.get("label") or "", hint_entries)
                    if not owner and sub.get("samples"):
                        owner = best_hint_owner(image_stem(sub["samples"][0]), hint_entries)
                    profile_index = int(owner) if owner.isdigit() else None
                reason = base_reason or ("반복 감정 에셋 묶음" if sub.get("is_parallel_state") else "로어북 인물 매칭")
                expanded.append({
                    "key": sub["key"],
                    "group": sub["label"],
                    "count": sub["count"],
                    "samples": list(sub.get("samples") or []),
                    "indexes": list(sub.get("indexes") or []),
                    "character": canonical_name,
                    "profile_index": profile_index,
                    "reason": reason,
                })
        else:
            canonical_name = candidate["name"] if candidate else None
            for group in original_groups:
                expanded.append({
                    "group": group["group"],
                    "count": group["count"],
                    "samples": list(group.get("samples") or []),
                    "indexes": list(group.get("indexes") or []),
                    "character": canonical_name,
                    "profile_index": None,
                    "reason": str(group.get("reason") or "") if canonical_name else "프로필 구성 응답 누락",
                })

    expanded.sort(key=lambda item: item["indexes"][0] if item["indexes"] else 0)
    seen_indexes: list[int] = []
    result: list[dict] = []
    for group_id, item in enumerate(expanded, start=1):
        seen_indexes.extend(item["indexes"])
        result.append({"id": group_id, **item})

    expected_count = len(filenames)
    if len(seen_indexes) != expected_count or len(set(seen_indexes)) != expected_count:
        raise RuntimeError(
            f"이미지 묶음 확장 후 파일 인덱스가 일치하지 않습니다. expected={expected_count}, got={len(seen_indexes)}, unique={len(set(seen_indexes))}"
        )
    return result


async def generate_lore_npc_cards(
    entries,
    bot,
    *,
    batch_chars=20000,
    toggles=None,
    workshop="illustration",
    filenames=None,
    global_notes=None,
    asset_scripts=None,
):
    from modes.archive_asset_scripts import (
        extract_asset_script_evidence,
        extract_script_suffix_candidates,
        normalize_asset_scripts_payload,
    )
    from modes.bot_profile_split import fill_empty_profile_aliases, summarize_parallel_asset_sets
    from modes.illustration_npc import NPC_GENDER_TAGS
    from modes.illustration_prompt_builders import (
        npc_generation_instruction_block,
        npc_world_context_block,
        parse_crossover_works,
        prompt_join,
        resolve_bot_secondary_settings,
    )
    from modes.lighbd_service import call_logged_llm_task
    from modes.llm_service import ManualCancelledText, create_llm_execution_context
    from modes.visual_profiles import MAX_VISUAL_CARDS

    clean_filenames: list[str] = []
    if filenames is not None:
        if not isinstance(filenames, list) or len(filenames) > 50000:
            raise ValueError("분류할 이미지 목록은 50,000장 이하이어야 합니다.")
        if any(not isinstance(name, str) or not name.strip() or len(name) > 1024 for name in filenames):
            raise ValueError("이미지 파일명 형식을 확인하세요.")
        clean_filenames = list(filenames)

    entries = normalize_character_lore(entries)
    if not entries:
        raise ValueError("분석할 로어북이 없습니다.")
    scan_batches = _lore_npc_batches(entries, batch_chars)
    prompt_dir = Path(__file__).resolve().parents[1] / "prompts"
    scan_prompt = (prompt_dir / "lore_npc_roster_scan.txt").read_text(encoding="utf-8")
    reconcile_prompt = (prompt_dir / "lore_npc_reconcile.txt").read_text(encoding="utf-8")
    card_prompt = (prompt_dir / "lore_npc_generation.txt").read_text(encoding="utf-8")
    profile_structure_prompt = (prompt_dir / "lore_profile_structure.txt").read_text(encoding="utf-8")

    effective_toggles = dict(toggles or {})
    if not str(effective_toggles.get("npc_generation_instruction") or "").strip():
        effective_toggles["npc_generation_instruction"] = str(
            (bot or {}).get("npc_generation_instruction") or ""
        ).strip()
    resolved_secondary = resolve_bot_secondary_settings(bot)
    secondary_bot = resolved_secondary["bot_type"] == "secondary"
    crossover = secondary_bot and (
        resolved_secondary["secondary_mode"] == "crossover"
        or not resolved_secondary["secondary_work_title"]
    )
    secondary_prompt = ""
    if secondary_bot:
        effective_toggles.update(
            resolved_secondary,
            _secondary_orchestration_active=True,
        )
        secondary_prompt = (
            prompt_dir / (
                "lore_npc_generation_secondary_crossover.txt"
                if crossover else "lore_npc_generation_secondary.txt"
            )
        ).read_text(encoding="utf-8")
    else:
        effective_toggles.update(
            bot_type="original",
            genre=resolved_secondary["genre"],
            _secondary_orchestration_active=False,
        )
    moss = effective_toggles.get("illustration_model_family") == "moss"
    if moss:
        model_target_block = (
            "Target image model: MOSS. The NPC representative is one standalone subject rendered from a "
            "single summary caption with no bounding boxes, regions, or regional layout metadata. Write "
            "concise English visual text (tags or short visual phrases separated by commas) so each field "
            "reads cleanly on its own; never output bbox, x/y/width/height, region, layout, camera, crop, "
            "framing, lighting, or expression fields."
        )
    else:
        model_target_block = (
            "Target image model: ANIMA. Write concise English Danbooru-style image tags separated by commas "
            "for appearance, default_outfit, face_tags, and eye_tags; keep transient actions, camera, "
            "framing, lighting, and expressions out of these reusable fields."
        )
    world_context = npc_world_context_block(effective_toggles)
    bot_npc_instruction = npc_generation_instruction_block(effective_toggles.get("npc_generation_instruction", ""))
    scan_system_prompt = prompt_join("\n\n", filter(None, [scan_prompt, world_context]))
    reconcile_system_prompt = prompt_join("\n\n", filter(None, [reconcile_prompt, world_context]))
    secondary_profile_note = (
        "For this lightweight profile-structure response, place name_tag"
        + (" and source_work" if crossover else "")
        + " inside each object in profiles (evaluated independently per profile) instead of extra_profiles."
        if secondary_bot
        else ""
    )
    profile_system_prompt = prompt_join("\n\n", filter(None, [
        profile_structure_prompt,
        world_context,
        secondary_prompt,
        secondary_profile_note,
    ]))
    card_system_prompt = prompt_join("\n\n", filter(None, [
        card_prompt,
        model_target_block,
        bot_npc_instruction,
        world_context,
        secondary_prompt,
    ]))

    existing_roster = {character["name"]: list(dict.fromkeys(
        alias for card in character.get("visual_cards", []) for alias in card.get("aliases", [])
    )) for character in bot.get("characters", [])}
    existing_by_cf = {name.casefold(): name for name in existing_roster}
    scan_roster = {
        name: {"aliases": aliases[:10], "identity": ""}
        for name, aliases in existing_roster.items()
    }
    scan_roster_keys_cf = {name.casefold() for name in scan_roster}
    raw_roster_map = {}
    scan_results: dict[int, dict] = {}
    warnings = []

    # Stage 1: sequential lightweight roster discovery so each batch sees prior characters.
    async def run_scan_batch(number, batch) -> bool:
        anchors = {part["anchor"] for part in batch}
        mentions = []
        issues = []
        messages = [
            {"role": "system", "content": scan_system_prompt},
            {"role": "user", "content": json.dumps({"roster": scan_roster, "entries": batch}, ensure_ascii=False)},
        ]
        retry_messages = list(messages)

        def validate(raw):
            try:
                parsed, row_issues = _parse_lore_roster_mentions(raw, anchors)
            except (ValueError, TypeError) as exc:
                parsed, row_issues = [], [str(exc)]
            mentions[:] = parsed
            issues[:] = row_issues
            if parsed or not issues:
                return True, ""
            retry_messages[:] = [*messages, {"role": "user", "content":
                "Return one minified single-line JSON object with a characters array. For each character include "
                "name (reusing exact roster names when matching), verbatim aliases array, brief English identity, "
                "and exact supplied anchors."}]
            return False, issues[0]

        context = create_llm_execution_context(
            LORE_NPC_GENERATION_TASK,
            call_name=f"로어북 기반 인물 식별 · {number}/{len(scan_batches)}묶음",
            json_mode=True,
            metadata={"stage": "roster_scan", "bot_name": bot["name"], "batch": number,
                      "batch_count": len(scan_batches), "batch_chars": batch_chars, "entry_count": len(anchors)},
        )
        usage = {}
        batch_cancelled = False
        try:
            result = await call_logged_llm_task(context, messages, result_validator=validate,
                                                retry_messages=retry_messages, metadata_sink=usage)
            batch_cancelled = isinstance(result.raw_response, ManualCancelledText)
            if not result.accepted and not batch_cancelled:
                reason = result.reason or str(result.exception or "응답이 비어 있습니다.")
                if reason not in issues:
                    issues.append(reason)
            elif result.accepted and not batch_cancelled:
                finish_reason = str(usage.get("finish_reason") or "").strip().upper()
                if finish_reason in {"MAX_TOKENS", "LENGTH"}:
                    issues.append("출력 토큰 한도에 도달해 일부 인물이 누락되었을 수 있습니다.")
        except asyncio.CancelledError:
            batch_cancelled = True
        except Exception as exc:
            issues.append(str(exc) or type(exc).__name__)
        if not batch_cancelled:
            scan_results[number] = {"batch": batch, "mentions": list(mentions), "issues": list(dict.fromkeys(issues))}
            new_keys_in_batch: list[str] = []
            seen_new_keys: set[str] = set()
            for mention in mentions:
                _merge_raw_roster_item(raw_roster_map, number, mention, entries, existing_by_cf)
                key = mention["name"].casefold()
                if key not in scan_roster_keys_cf and key not in seen_new_keys:
                    seen_new_keys.add(key)
                    new_keys_in_batch.append(key)
            for key in new_keys_in_batch:
                item = raw_roster_map[key]
                scan_roster_keys_cf.add(key)
                scan_roster[item["name"]] = {
                    "aliases": list(dict.fromkeys(item["aliases"]))[:10],
                    "identity": _join_identities(item["identities"], limit=140),
                    **({"variants": item["variants"][:10]} if item["variants"] else {}),
                }
        return batch_cancelled

    scan_cancelled = await _run_lore_batches(scan_batches, 1, run_scan_batch)
    for number in sorted(scan_results):
        record = scan_results[number]
        if record["issues"]:
            first = entries[int(record["batch"][0]["anchor"][1:]) - 1]
            warnings.append({"batch": number, "source": first["source"], "title": first["title"], "issues": record["issues"]})
    if scan_cancelled:
        return {"candidates": [], "warnings": warnings, "cancelled": True,
                "batch_count": len(scan_batches), "processed_batches": len(scan_results)}
    raw_roster = list(raw_roster_map.values())
    if not raw_roster:
        return {"candidates": [], "warnings": warnings, "cancelled": False,
                "batch_count": len(scan_batches), "processed_batches": len(scan_results)}

    # Stage 2: lightweight global LLM reconciliation safety net.
    merges = []
    if (len(scan_batches) > 1 and len(raw_roster) >= 2) or (existing_roster and raw_roster):
        valid_ids = set(range(1, len(raw_roster) + 1))
        reconcile_payload = {
            "existing_roster": existing_roster,
            "candidates": [
                {
                    "id": idx,
                    "name": item["name"],
                    "aliases": item["aliases"][:16],
                    "identity": _join_identities(item["identities"], limit=240),
                    **({"variants": item["variants"][:10]} if item.get("variants") else {}),
                    "anchors": [f"C{i + 1:03d}" for i in item["entry_indexes"]],
                    "batches": sorted(item["source_batches"]),
                }
                for idx, item in enumerate(raw_roster, 1)
            ],
        }
        reconcile_messages = [
            {"role": "system", "content": reconcile_system_prompt},
            {"role": "user", "content": json.dumps(reconcile_payload, ensure_ascii=False)},
        ]
        reconcile_retry = list(reconcile_messages)
        reconcile_issues = []
        parsed_merges = []

        def validate_reconcile(raw):
            try:
                found_merges, row_issues = _parse_lore_roster_reconciliation(raw, valid_ids, existing_roster)
            except (ValueError, TypeError) as exc:
                found_merges, row_issues = [], [str(exc)]
                reconcile_retry[:] = [*reconcile_messages, {"role": "user", "content":
                    'Return one minified single-line JSON object with a merges array of {"canonical":"name","ids":[1,2]} '
                    'entries, or {"merges":[]} when no merges or renames are needed.'}]
                return False, row_issues[0]
            parsed_merges[:] = found_merges
            reconcile_issues[:] = row_issues
            return True, ""

        reconcile_context = create_llm_execution_context(
            LORE_NPC_GENERATION_TASK,
            call_name="로어북 기반 인물 통합",
            json_mode=True,
            metadata={"stage": "roster_reconcile", "bot_name": bot["name"],
                      "candidate_count": len(raw_roster), "scan_batch_count": len(scan_batches)},
        )
        reconcile_cancelled = False
        try:
            reconcile_result = await call_logged_llm_task(
                reconcile_context, reconcile_messages, result_validator=validate_reconcile,
                retry_messages=reconcile_retry,
            )
            reconcile_cancelled = isinstance(reconcile_result.raw_response, ManualCancelledText)
            if not reconcile_result.accepted and not reconcile_cancelled:
                reason = reconcile_result.reason or str(reconcile_result.exception or "응답이 비어 있습니다.")
                reconcile_issues.append(f"인물 중복 통합 단계를 완료하지 못해 추출된 이름 그대로 카드를 생성했습니다. ({reason})")
            elif reconcile_result.accepted and not reconcile_cancelled:
                merges = list(parsed_merges)
        except asyncio.CancelledError:
            reconcile_cancelled = True
        except Exception as exc:
            reconcile_issues.append(f"인물 중복 통합 단계를 완료하지 못해 추출된 이름 그대로 카드를 생성했습니다. ({exc or type(exc).__name__})")
        if reconcile_issues:
            warnings.append({"batch": 0, "source": "인물 통합", "title": "로어북 인물 통합", "issues": list(dict.fromkeys(reconcile_issues))})
        if reconcile_cancelled:
            return {"candidates": [], "warnings": warnings, "cancelled": True,
                    "batch_count": len(scan_batches), "processed_batches": len(scan_results)}

    unified_roster = _apply_roster_reconciliation(raw_roster, merges, entries, existing_roster)
    _prune_shared_roster_entries(unified_roster, entries)

    max_concurrency = _lore_task_max_concurrency(LORE_NPC_GENERATION_TASK)
    stage3_groups: list[dict] = []
    asset_summaries_by_cf: dict[str, dict] = {}
    guidance_by_cf: dict[str, str] = {}
    script_rules_by_cf: dict[str, str] = {}
    image_backed_roster: list[dict] = []
    imageless_roster: list[dict] = unified_roster
    normalized_scripts = normalize_asset_scripts_payload(asset_scripts)
    script_suffix_hints = extract_script_suffix_candidates(normalized_scripts) if normalized_scripts else []

    # Stage 3 (when archive filenames are provided): character-only image attribution first.
    if clean_filenames:
        classify_payload = {
            "characters": [
                {
                    "name": target["name"],
                    "aliases": target["aliases"],
                    "description": target["identity"],
                }
                for target in unified_roster
            ],
            "filenames": clean_filenames,
            "global_notes": global_notes if isinstance(global_notes, list) else [],
        }
        if normalized_scripts:
            classify_payload["asset_scripts"] = normalized_scripts
        classified = await classify_lore_images(
            classify_payload,
            bot,
            include_profiles=False,
        )
        warnings.extend(classified.get("warnings") or [])
        if classified.get("cancelled"):
            return {
                "candidates": [],
                "image_groups": [],
                "warnings": warnings,
                "cancelled": True,
                "batch_count": len(scan_batches),
                "processed_batches": len(scan_results),
            }
        stage3_groups = list(classified.get("groups") or [])
        char_files_by_cf: dict[str, tuple[list[int], list[str]]] = {}
        for group in stage3_groups:
            char_name = group.get("character")
            if not char_name:
                continue
            cf = str(char_name).casefold()
            indexes, names = char_files_by_cf.setdefault(cf, ([], []))
            for file_index in group.get("indexes") or ():
                if 0 <= file_index < len(clean_filenames):
                    indexes.append(file_index)
                    names.append(clean_filenames[file_index])

        guidance_text = _select_image_guidance(global_notes if isinstance(global_notes, list) else [], max_chars=24000)
        image_backed_roster = []
        imageless_roster = []
        for target in unified_roster:
            cf = target["name"].casefold()
            assigned = char_files_by_cf.get(cf)
            if assigned and assigned[0]:
                file_indexes, char_filenames = assigned
                summary = summarize_parallel_asset_sets(
                    char_filenames,
                    file_indexes=file_indexes,
                    max_groups=0,
                    max_samples=40,
                    extra_suffixes=script_suffix_hints,
                )
                asset_summaries_by_cf[cf] = summary
                guidance_excerpt = _extract_character_guidance_excerpt(guidance_text, target, summary)
                if guidance_excerpt:
                    guidance_by_cf[cf] = guidance_excerpt
                if normalized_scripts:
                    script_excerpt = extract_asset_script_evidence(
                        normalized_scripts,
                        character_name=target["name"],
                        aliases=target["aliases"],
                        asset_summary=summary,
                        sample_filenames=char_filenames[:40],
                    )
                    if script_excerpt:
                        script_rules_by_cf[cf] = script_excerpt
                image_backed_roster.append(target)
            else:
                imageless_roster.append(target)

    final_by_key = {}
    cancelled = False

    # Stage 4A: lightweight asset-aware profile structure for image-backed characters.
    profile_batches: list[dict] = []
    profile_results: dict[int, dict] = {}
    if image_backed_roster:
        ordered_image_cfs = [target["name"].casefold() for target in image_backed_roster]
        shared_asset_guidance, target_guidance_by_cf = _split_shared_asset_guidance(
            guidance_by_cf, ordered_image_cfs,
        )
        shared_asset_script_rules, target_script_rules_by_cf = _split_shared_asset_script_rules(
            script_rules_by_cf, ordered_image_cfs,
        )
        profile_counts_est = {
            target["name"].casefold(): max(1, len((asset_summaries_by_cf.get(target["name"].casefold()) or {}).get("state_groups") or []))
            for target in image_backed_roster
        }
        profile_batches = _lore_card_batches(
            image_backed_roster,
            entries,
            batch_chars,
            max_cards_per_batch=LORE_PROFILE_MAX_CHARS_PER_BATCH,
            profile_budget=LORE_PROFILE_MAX_ESTIMATED_PROFILES_PER_BATCH,
            profile_counts=profile_counts_est,
        )

        async def run_profile_batch(number, batch) -> bool:
            anchors = {part["anchor"] for part in batch["entries"]}
            batch_candidates = []
            issues = []
            target_payloads = []
            for target in batch["targets"]:
                cf = target["name"].casefold()
                summary = asset_summaries_by_cf.get(cf) or {}
                recurring_sets = []
                for g in (summary.get("state_groups") or [])[:MAX_VISUAL_CARDS]:
                    entry_item = {
                        "key": g["key"],
                        "label": g["label"],
                        "count": g["count"],
                        "emotion_count": g["emotion_count"],
                        "samples": g["samples"][:3],
                    }
                    axis_kind = str(g.get("axis_kind") or "")
                    if axis_kind and axis_kind != "prefix":
                        entry_item["axis_kind"] = axis_kind
                    if g.get("variant_token") or g.get("is_numeric_variant"):
                        entry_item["variant_token"] = str(g.get("variant_token") or "")
                    if g.get("parent_key"):
                        entry_item["parent_key"] = str(g.get("parent_key"))
                    if g.get("is_numeric_variant"):
                        entry_item["is_numeric_variant"] = True
                    recurring_sets.append(entry_item)
                asset_sets_payload = {
                    "recurring_emotion_sets": recurring_sets,
                    "other_groups": [
                        {
                            "key": g["key"],
                            "label": g["label"],
                            "count": g["count"],
                            "samples": g["samples"][:3],
                        }
                        for g in (summary.get("other_groups") or [])[:20]
                    ],
                }
                if summary.get("naming_axes"):
                    asset_sets_payload["naming_axes"] = list(summary["naming_axes"])
                item_payload = {
                    "name": target["name"],
                    "aliases": target["aliases"],
                    "anchors": target["anchors"],
                    "identity": target["identity"],
                    "asset_sets": asset_sets_payload,
                }
                if target_guidance_by_cf.get(cf):
                    item_payload["asset_guidance"] = target_guidance_by_cf[cf]
                if target_script_rules_by_cf.get(cf):
                    item_payload["asset_script_rules"] = target_script_rules_by_cf[cf]
                target_payloads.append(item_payload)

            user_payload = {"gender_values": NPC_GENDER_TAGS}
            if shared_asset_guidance:
                user_payload["shared_asset_guidance"] = shared_asset_guidance
            if shared_asset_script_rules:
                user_payload["shared_asset_script_rules"] = shared_asset_script_rules
            user_payload["entries"] = batch["entries"]
            user_payload["target_characters"] = target_payloads
            messages = [
                {"role": "system", "content": profile_system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ]
            retry_messages = list(messages)

            def validate(raw):
                try:
                    parsed, row_issues = _parse_lore_profile_structure(
                        raw,
                        anchors,
                        secondary_bot=secondary_bot,
                        allowed_gender_tags=NPC_GENDER_TAGS,
                    )
                except (ValueError, TypeError) as exc:
                    parsed, row_issues = [], [str(exc)]
                batch_candidates[:] = parsed
                issues[:] = row_issues
                if parsed or not issues:
                    return True, ""
                retry_messages[:] = [*messages, {"role": "user", "content":
                    "Return one minified single-line JSON object with a characters array containing exactly one row "
                    "per target in target_characters (copying name verbatim), with description, anchors, aliases, "
                    "and profiles (label, selection_guide, aliases, image_match_hints, gender_tag). "
                    "Do not output Danbooru tag lists."}]
                return False, issues[0]

            context = create_llm_execution_context(
                LORE_NPC_GENERATION_TASK,
                call_name=f"로어북 기반 프로필 구성 · {number}/{len(profile_batches)}묶음",
                json_mode=True,
                metadata={"stage": "profile_structure", "bot_name": bot["name"], "batch": number,
                          "batch_count": len(profile_batches), "character_count": len(batch["targets"]),
                          "entry_count": len(batch["entries"])},
            )
            usage = {}
            batch_cancelled = False
            try:
                result = await call_logged_llm_task(context, messages, result_validator=validate,
                                                    retry_messages=retry_messages, metadata_sink=usage)
                batch_cancelled = isinstance(result.raw_response, ManualCancelledText)
                if not result.accepted and not batch_cancelled:
                    reason = result.reason or str(result.exception or "응답이 비어 있습니다.")
                    if reason not in issues:
                        issues.append(reason)
                elif result.accepted and not batch_cancelled:
                    finish_reason = str(usage.get("finish_reason") or "").strip().upper()
                    if finish_reason in {"MAX_TOKENS", "LENGTH"}:
                        issues.append("출력 토큰 한도에 도달해 일부 인물이 생략되었을 수 있습니다.")
            except asyncio.CancelledError:
                batch_cancelled = True
            except Exception as exc:
                issues.append(str(exc) or type(exc).__name__)
            if not batch_cancelled:
                profile_results[number] = {
                    "batch": batch,
                    "candidates": list(batch_candidates),
                    "issues": list(dict.fromkeys(issues)),
                }
            return batch_cancelled

        cancelled = await _run_lore_batches(
            profile_batches, max_concurrency, run_profile_batch, warmup_first=True
        )
        for number in sorted(profile_results):
            record = profile_results[number]
            targets = record["batch"]["targets"]
            target_by_cf = {target["name"].casefold(): target for target in targets}
            norm_counts = {}
            for target in targets:
                norm = _normalize_target_key(target["name"])
                norm_counts[norm] = target if norm not in norm_counts else None
            matched_targets = set()
            batch_issues = list(record["issues"])
            for candidate in record["candidates"]:
                target = target_by_cf.get(candidate["name"].casefold())
                if target is None:
                    target = norm_counts.get(_normalize_target_key(candidate["name"]))
                if target is None:
                    continue
                target_key = target["name"].casefold()
                if target_key in matched_targets:
                    continue
                matched_targets.add(target_key)
                returned_indexes = [int(anchor[1:]) - 1 for anchor in candidate["anchors"]]
                merged_indexes = sorted({i for i in (*target["entry_indexes"], *returned_indexes) if 0 <= i < len(entries)})
                alias_evidence_indexes = sorted({
                    i for i in (*(target.get("evidence_indexes") or target["entry_indexes"]), *returned_indexes)
                    if 0 <= i < len(entries)
                })
                extra_evidence = guidance_by_cf.get(target_key, "")
                profiles = []
                merged_aliases = _verbatim_aliases_for_entries(
                    [*target["aliases"], *candidate["aliases"]],
                    alias_evidence_indexes,
                    entries,
                    extra_evidence_text=extra_evidence,
                )
                seen_aliases = {alias.casefold() for alias in merged_aliases}
                for p_idx, raw_profile in enumerate(candidate.get("profiles") or (), 1):
                    if len(profiles) >= MAX_VISUAL_CARDS:
                        break
                    p_aliases = _verbatim_aliases_for_entries(
                        raw_profile.get("aliases"),
                        alias_evidence_indexes,
                        entries,
                        extra_evidence_text=extra_evidence,
                    )
                    for alias in p_aliases:
                        folded = alias.casefold()
                        if folded not in seen_aliases:
                            seen_aliases.add(folded)
                            merged_aliases.append(alias)
                    profile_obj = {
                        "id": f"card_{p_idx}",
                        "label": raw_profile["label"],
                        "selection_guide": raw_profile["selection_guide"],
                        "aliases": p_aliases,
                        "card": raw_profile["card"],
                    }
                    if raw_profile.get("image_match_hints"):
                        profile_obj["image_match_hints"] = list(raw_profile["image_match_hints"])
                    profiles.append(profile_obj)
                if not profiles:
                    batch_issues.append(f"{target['name']} · 프로필 구성이 비어 있습니다.")
                    continue
                fill_empty_profile_aliases(profiles, merged_aliases)
                final_by_key[target_key] = {
                    "name": target["name"],
                    "aliases": merged_aliases,
                    "description": candidate["description"],
                    "entry_indexes": merged_indexes,
                    "card": profiles[0]["card"],
                    "profiles": profiles,
                }
            for target in targets:
                if target["name"].casefold() not in matched_targets:
                    batch_issues.append(f"{target['name']} · 프로필 구성 응답에서 누락되었습니다.")
            if batch_issues:
                first_entry = entries[int(record["batch"]["entries"][0]["anchor"][1:]) - 1]
                warnings.append({"batch": number, "source": first_entry["source"], "title": first_entry["title"],
                                 "issues": list(dict.fromkeys(batch_issues))})

    # Stage 4B: parallel fixed-target full Danbooru card generation for imageless NPCs.
    card_batches: list[dict] = []
    card_results: dict[int, dict] = {}
    if not cancelled and imageless_roster:
        card_batches = _lore_card_batches(imageless_roster, entries, batch_chars)

        async def run_card_batch(number, batch) -> bool:
            anchors = {part["anchor"] for part in batch["entries"]}
            batch_candidates = []
            issues = []
            user_payload = {
                "gender_values": NPC_GENDER_TAGS,
                "entries": batch["entries"],
                "target_characters": [
                    {
                        "name": target["name"],
                        "aliases": target["aliases"],
                        "anchors": target["anchors"],
                        "identity": target["identity"],
                        **({"variants": target["variants"]} if target.get("variants") else {}),
                    }
                    for target in batch["targets"]
                ],
            }
            messages = [
                {"role": "system", "content": card_system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ]
            retry_messages = list(messages)

            def validate(raw):
                try:
                    parsed, row_issues = _parse_lore_npc_candidates(raw, anchors, secondary_bot=secondary_bot)
                except (ValueError, TypeError) as exc:
                    parsed, row_issues = [], [str(exc)]
                batch_candidates[:] = parsed
                issues[:] = row_issues
                if parsed or not issues:
                    return True, ""
                retry_messages[:] = [*messages, {"role": "user", "content":
                    "Return one minified single-line JSON object with a characters array containing exactly one card "
                    "for each target in target_characters (copying name verbatim), with concise grounded description, "
                    "exact supplied anchors, valid gender_tag, and comma-separated visual tag strings."}]
                return False, issues[0]

            context = create_llm_execution_context(
                LORE_NPC_GENERATION_TASK,
                call_name=f"로어북 기반 NPC 생성 · {number}/{len(card_batches)}묶음",
                json_mode=True,
                metadata={"stage": "card_generation", "bot_name": bot["name"], "batch": number,
                          "batch_count": len(card_batches), "character_count": len(batch["targets"]),
                          "entry_count": len(batch["entries"])},
            )
            usage = {}
            batch_cancelled = False
            try:
                result = await call_logged_llm_task(context, messages, result_validator=validate,
                                                    retry_messages=retry_messages, metadata_sink=usage)
                batch_cancelled = isinstance(result.raw_response, ManualCancelledText)
                if not result.accepted and not batch_cancelled:
                    reason = result.reason or str(result.exception or "응답이 비어 있습니다.")
                    if reason not in issues:
                        issues.append(reason)
                elif result.accepted and not batch_cancelled:
                    finish_reason = str(usage.get("finish_reason") or "").strip().upper()
                    if finish_reason in {"MAX_TOKENS", "LENGTH"}:
                        issues.append("출력 토큰 한도에 도달해 일부 인물이 생략되었을 수 있습니다.")
                    for diagnostic in usage.get("response_diagnostics") or ():
                        if isinstance(diagnostic, str) and diagnostic.startswith("JSON 인물 응답 불완전/파싱 실패"):
                            issues.append(diagnostic)
            except asyncio.CancelledError:
                batch_cancelled = True
            except Exception as exc:
                issues.append(str(exc) or type(exc).__name__)
            if not batch_cancelled:
                card_results[number] = {
                    "batch": batch,
                    "candidates": list(batch_candidates),
                    "issues": list(dict.fromkeys(issues)),
                }
            return batch_cancelled

        cancelled = await _run_lore_batches(
            card_batches, max_concurrency, run_card_batch, warmup_first=True
        )
        for number in sorted(card_results):
            record = card_results[number]
            targets = record["batch"]["targets"]
            target_by_cf = {target["name"].casefold(): target for target in targets}
            norm_counts = {}
            for target in targets:
                norm = _normalize_target_key(target["name"])
                norm_counts[norm] = target if norm not in norm_counts else None
            matched_targets = set()
            batch_issues = list(record["issues"])
            for candidate in record["candidates"]:
                target = target_by_cf.get(candidate["name"].casefold())
                if target is None:
                    target = norm_counts.get(_normalize_target_key(candidate["name"]))
                if target is None:
                    continue
                target_key = target["name"].casefold()
                if target_key in matched_targets:
                    continue
                matched_targets.add(target_key)
                returned_indexes = [int(anchor[1:]) - 1 for anchor in candidate["anchors"]]
                merged_indexes = sorted({i for i in (*target["entry_indexes"], *returned_indexes) if 0 <= i < len(entries)})
                alias_evidence_indexes = sorted({
                    i for i in (*(target.get("evidence_indexes") or target["entry_indexes"]), *returned_indexes)
                    if 0 <= i < len(entries)
                })
                primary_aliases = _verbatim_aliases_for_entries(
                    [*target["aliases"], *candidate["aliases"]], alias_evidence_indexes, entries,
                )
                profiles = [{
                    "id": "card_1",
                    "label": "카드 1",
                    "selection_guide": candidate["description"],
                    "aliases": list(primary_aliases),
                    "card": candidate["card"],
                }]
                merged_aliases = list(primary_aliases)
                seen_aliases = {alias.casefold() for alias in merged_aliases}
                for extra in candidate.get("extra_profiles") or ():
                    if len(profiles) >= MAX_VISUAL_CARDS:
                        break
                    profile_aliases = _verbatim_aliases_for_entries(
                        extra.get("aliases"), alias_evidence_indexes, entries,
                    )
                    for alias in profile_aliases:
                        folded = alias.casefold()
                        if folded not in seen_aliases:
                            seen_aliases.add(folded)
                            merged_aliases.append(alias)
                    profiles.append({
                        "id": f"card_{len(profiles) + 1}",
                        "label": extra["label"],
                        "selection_guide": extra["selection_guide"],
                        "aliases": profile_aliases,
                        "card": extra["card"],
                    })
                fill_empty_profile_aliases(profiles, merged_aliases)
                final_by_key[target_key] = {
                    "name": target["name"],
                    "aliases": merged_aliases,
                    "description": candidate["description"],
                    "entry_indexes": merged_indexes,
                    "card": candidate["card"],
                    "profiles": profiles,
                }
            for target in targets:
                if target["name"].casefold() not in matched_targets:
                    batch_issues.append(f"{target['name']} · 외형 카드 응답에서 누락되었습니다.")
            if batch_issues:
                first_entry = entries[int(record["batch"]["entries"][0]["anchor"][1:]) - 1]
                warnings.append({"batch": number, "source": first_entry["source"], "title": first_entry["title"],
                                 "issues": list(dict.fromkeys(batch_issues))})

    candidates = {}
    for target in unified_roster:
        key = target["name"].casefold()
        if key in final_by_key:
            candidates[key] = final_by_key[key]

    if secondary_bot and candidates:
        from modes.bot_name_tags import load_dictionary, lookup_soft_name_tag_candidates

        work_hints = (
            parse_crossover_works(resolved_secondary["secondary_crossover_works"])
            if crossover
            else ([resolved_secondary["secondary_work_title"]]
                  if resolved_secondary["secondary_work_title"] else [])
        )
        def _lookup_all():
            _, dictionary_entries = load_dictionary()
            results = {}
            for key, item in candidates.items():
                base_work = (item.get("card") or {}).get("source_work", "")
                profile_matches = []
                for idx, profile in enumerate(item.get("profiles") or ()):
                    profile_card = profile.get("card") or {}
                    profile_aliases = (
                        item.get("aliases") or ()
                        if idx == 0
                        else [*profile.get("aliases", ()), *(item.get("aliases") or ())]
                    )
                    profile_matches.append(lookup_soft_name_tag_candidates(
                        dictionary_entries,
                        name=item["name"] if idx == 0 else profile["label"],
                        aliases=profile_aliases,
                        proposed_tag=profile_card.get("name_tag", ""),
                        source_work=profile_card.get("source_work", "") or base_work,
                        work_hints=work_hints,
                    ))
                results[key] = profile_matches
            return results

        try:
            matches = await asyncio.to_thread(_lookup_all)
        except (OSError, ValueError) as exc:
            print(f"[CHARACTER_LORE] 단부루 이름 태그 사전을 읽지 못했습니다: {exc}")
            matches = {}
        for key, profile_matches in matches.items():
            profiles = candidates[key].get("profiles") or ()
            for profile, match in zip(profiles, profile_matches):
                profile["name_tag_match"] = match
            if profile_matches:
                candidates[key]["name_tag_match"] = profile_matches[0]
    response_payload = {
        "candidates": list(candidates.values()),
        "warnings": warnings,
        "cancelled": cancelled,
        "batch_count": len(profile_batches) + len(card_batches),
        "processed_batches": len(profile_results) + len(card_results),
    }
    if clean_filenames:
        response_payload["image_groups"] = _expand_character_image_groups(
            stage3_groups,
            clean_filenames,
            candidates,
            asset_summaries_by_cf,
        )
    return response_payload


def _unique_character_hint_tokens(characters):
    owners = {}
    for index, character in enumerate(characters):
        sources = [character["name"], *(character.get("aliases") or [])]
        tokens = set()
        for source in sources:
            cleaned = str(source or "").strip().casefold()
            if not cleaned:
                continue
            tokens.add(cleaned)
            for token in _HINT_SPLIT_RE.split(cleaned):
                if not token or token in _GENERIC_IMAGE_PREFIXES:
                    continue
                if token.isascii() and len(token) < 3:
                    continue
                if not token.isascii() and len(token) < 2:
                    continue
                tokens.add(token)
        for token in tokens:
            owners.setdefault(token, set()).add(index)
    return {token: next(iter(chars)) for token, chars in owners.items() if len(chars) == 1}


def _select_diverse_image_samples(items, limit=6):
    samples = []
    seen_files = set()
    seen_second = set()
    seen_pair = set()

    def add(filename):
        if filename not in seen_files:
            seen_files.add(filename)
            samples.append(filename)

    for _idx, filename, parts in items:
        second = parts[1].casefold() if len(parts) > 1 else ""
        if second not in seen_second:
            seen_second.add(second)
            add(filename)
            if len(samples) >= limit:
                return samples
    for _idx, filename, parts in items:
        pair = (parts[1].casefold() if len(parts) > 1 else "",
                parts[2].casefold() if len(parts) > 2 else "")
        if pair not in seen_pair:
            seen_pair.add(pair)
            add(filename)
            if len(samples) >= limit:
                return samples
    for _idx, filename, _parts in items:
        add(filename)
        if len(samples) >= limit:
            break
    return samples


_BRACKET_PATTERNS = {
    "()": re.compile(r"\(([^()]{1,60})\)"),
    "[]": re.compile(r"\[([^\[\]]{1,60})\]"),
}
_TRAILING_DIGITS_RE = re.compile(r"^(.*?)(\d+)$")
_ADAPTIVE_EXTRACTORS = (
    ("delim", ".", "first"),
    ("delim", "_", "first"),
    ("delim", "-", "first"),
    ("delim", " ", "first"),
    ("delim", ".", "second"),
    ("delim", "_", "second"),
    ("delim", "-", "second"),
    ("delim", ".", "last"),
    ("delim", "_", "last"),
    ("delim", "-", "last"),
    ("bracket", "()", "inside"),
    ("bracket", "[]", "inside"),
    ("trailing_digits", "", "base"),
)


def _match_character_hint(key_text, character_hints):
    if not character_hints:
        return None
    cleaned = str(key_text or "").strip().casefold()
    if not cleaned:
        return None
    if cleaned in character_hints:
        return character_hints[cleaned]
    matched = set()
    for token in _HINT_SPLIT_RE.split(cleaned):
        if token and token in character_hints:
            matched.add(character_hints[token])
    return next(iter(matched)) if len(matched) == 1 else None


def _extract_filename_key(stem, extractor):
    """Apply one candidate extractor to a stem -> (key, rest_tokens, sample_parts) or None."""
    kind, param, slot = extractor
    if kind == "delim":
        parts = [part.strip() for part in (_DOT_SEP_RE.split(stem) if param == "." else stem.split(param)) if part.strip()]
        if len(parts) < 2:
            return None
        if slot == "first":
            key = parts[0]
            if param == " " and key.casefold() in _TITLE_WORD_PREFIXES:
                return None
            return key, parts[1:], parts
        if slot == "second":
            key = parts[1]
            if _OPAQUE_TOKEN_RE.match(key):
                return None
            return key, [parts[0], *parts[2:]], [key, parts[0], *parts[2:]]
        if slot == "last":
            non_opaque = [part for part in parts if not _OPAQUE_TOKEN_RE.match(part)]
            if len(non_opaque) < 2:
                return None
            key = non_opaque[-1]
            return key, non_opaque[:-1], [key, *non_opaque[:-1]]
    elif kind == "bracket":
        match = _BRACKET_PATTERNS[param].search(stem)
        if not match:
            return None
        key = match.group(1).strip()
        if not key or _OPAQUE_TOKEN_RE.match(key):
            return None
        outside = f"{stem[:match.start()]} {stem[match.end():]}".strip()
        rest = [token for token in _HINT_SPLIT_RE.split(outside) if token]
        return key, rest, [key, *rest]
    elif kind == "trailing_digits":
        match = _TRAILING_DIGITS_RE.match(stem)
        if not match:
            return None
        base = match.group(1).rstrip("_- .").strip()
        if len(base) < 2 or base.casefold() in _GENERIC_IMAGE_PREFIXES or _OPAQUE_TOKEN_RE.match(base):
            return None
        return base, [match.group(2)], [base, match.group(2)]
    return None


def _score_filename_extractor(remaining, extractor, character_hints):
    """Score how cleanly an extractor explains the naming structure of remaining files."""
    kind, param, slot = extractor
    buckets = {}
    unextracted = []
    for item in remaining:
        index, filename, stem = item
        extracted = _extract_filename_key(stem, extractor)
        if extracted is None:
            unextracted.append(item)
            continue
        key, rest, sample_parts = extracted
        key_cf = key.casefold()
        buckets.setdefault(key_cf, []).append((index, filename, key, rest, sample_parts))

    if slot == "first" and unextracted:
        for index, filename, stem in unextracted:
            stem_cf = stem.casefold()
            if stem_cf in buckets:
                buckets[stem_cf].append((index, filename, stem, [], [stem]))

    meaningful = {}
    matched_chars = set()
    char_matched_files = 0
    generic_files = 0
    for key_cf, entries in buckets.items():
        hint_char = _match_character_hint(entries[0][2], character_hints)
        if len(entries) < 2 and hint_char is None:
            continue
        meaningful[key_cf] = entries
        if hint_char is not None:
            matched_chars.add(hint_char)
            char_matched_files += len(entries)
        if key_cf in _GENERIC_IMAGE_PREFIXES or _OPAQUE_TOKEN_RE.match(key_cf):
            generic_files += len(entries)

    if not meaningful:
        return None
    grouped_files = sum(len(entries) for entries in meaningful.values())
    num_groups = len(meaningful)
    non_generic_files = grouped_files - generic_files

    if grouped_files < 2:
        return None
    if non_generic_files == 0 and num_groups == 1:
        return None
    if grouped_files == num_groups and len(matched_chars) < 2:
        return None

    compression = (grouped_files - num_groups) / grouped_files

    # Count remainder tokens that genuinely repeat across multiple distinct group keys
    # (strong structural signal of Name + shared Emotion/Outfit/Frame vocabulary).
    rest_owners = {}
    if kind != "trailing_digits":
        for key_cf, entries in meaningful.items():
            for _idx, _fn, _key, rest, _parts in entries:
                for token in rest:
                    token_cf = token.casefold()
                    if token_cf and not _OPAQUE_TOKEN_RE.match(token_cf):
                        rest_owners.setdefault(token_cf, set()).add(key_cf)
    repeating_rest = {token for token, owners in rest_owners.items() if len(owners) >= 2}
    shared_rest_files = 0
    if repeating_rest:
        for entries in meaningful.values():
            for _idx, _fn, _key, rest, _parts in entries:
                if any(token.casefold() in repeating_rest for token in rest):
                    shared_rest_files += 1

    if len(matched_chars) == 0 and shared_rest_files < 2 and compression < 0.35:
        return None
    if slot in ("second", "last") and len(matched_chars) == 0:
        # Never group unrelated singletons by a shared trailing suffix (e.g. "_default")
        # unless character hints confirm that slot holds character names, or slot 0 is generic.
        if not (slot == "second" and all(
            (entries[0][3][0].casefold() in _GENERIC_IMAGE_PREFIXES or entries[0][3][0].isdigit())
            for entries in meaningful.values() if entries[0][3]
        )):
            return None
    if kind == "delim" and param == " " and len(matched_chars) < 2 and shared_rest_files < max(4, grouped_files * 0.25):
        return None

    slot_bonus = 1.05 if slot == "first" else (1.02 if kind == "bracket" else 1.0)
    delim_bonus = 1.02 if param in (".", "_") else 1.0
    score = (
        char_matched_files * 4.0
        + len(matched_chars) * 25.0
        + shared_rest_files * 2.5
        + non_generic_files * compression * 1.5
        - generic_files * 1.5
    ) * slot_bonus * delim_bonus
    if score <= 0:
        return None
    return score, meaningful


def _split_generic_or_multi_char_bucket(key_cf, entries, sep, character_hints):
    """Split a container bucket (e.g. char_alice/char_bob) one level deeper when needed."""
    second_tokens = {}
    matched_characters = set()
    non_opaque_second = set()
    for index, filename, key, rest, sample_parts in entries:
        second = rest[0].casefold() if rest else ""
        if not second:
            return None
        second_tokens.setdefault(second, []).append((index, filename, sample_parts, rest[0]))
        if not _OPAQUE_TOKEN_RE.match(second):
            non_opaque_second.add(second)
        hint_char = _match_character_hint(second, character_hints)
        if hint_char is not None:
            matched_characters.add(hint_char)

    should_split = (
        2 <= len(second_tokens) <= 200
        and (
            ((key_cf in _GENERIC_IMAGE_PREFIXES or key_cf.isdigit()) and len(non_opaque_second) >= 2)
            or len(matched_characters) >= 2
        )
    )
    if not should_split:
        return None
    joiner = sep if sep in (".", "_", "-") else "_"
    prefix_display = entries[0][2]
    split_buckets = []
    for sub_entries in second_tokens.values():
        label = f"{prefix_display}{joiner}{sub_entries[0][3]}"
        split_buckets.append((label, [(idx, fn, parts) for idx, fn, parts, _sec in sub_entries]))
    return split_buckets


def _finalize_image_groups(buckets):
    ordered = sorted(buckets, key=lambda bucket: bucket[1][0][0])
    groups = []
    for group_id, (label, items) in enumerate(ordered, start=1):
        items_sorted = sorted(items, key=lambda item: item[0])
        groups.append({
            "id": group_id,
            "group": label,
            "count": len(items_sorted),
            "samples": _select_diverse_image_samples(items_sorted),
            "indexes": [item[0] for item in items_sorted],
        })
    return groups


def _collect_compound_image_prefixes(characters) -> set[tuple[str, ...]]:
    prefixes: set[tuple[str, ...]] = set()
    for character in characters or ():
        sources = [character.get("name"), *(character.get("aliases") or ())]
        for profile in character.get("profiles") or ():
            if isinstance(profile, dict):
                sources.extend(profile.get("aliases") or ())
        for source in sources:
            if not isinstance(source, str):
                continue
            cleaned = source.strip().casefold()
            for splitter in (_COMPOUND_TOKEN_SPLIT_RE, _SPACE_DOT_UNDERSCORE_SPLIT_RE):
                tokens = [token for token in splitter.split(cleaned) if token]
                if 2 <= len(tokens) <= 4 and not tokens[0].isdigit() and tokens[0] not in _GENERIC_IMAGE_PREFIXES:
                    prefixes.add(tuple(tokens))
    return prefixes


def _split_variant_subprefixes(key_cf, entries, sep, compound_prefixes):
    if key_cf in _GENERIC_IMAGE_PREFIXES or key_cf.isdigit():
        return None
    carved = {}
    base_entries = []
    for entry in entries:
        _index, _filename, _key, _rest, sample_parts = entry
        tokens_cf = [part.casefold() for part in sample_parts]
        matched_prefix = None
        max_len = min(4, len(tokens_cf))
        for length in range(max_len, 1, -1):
            prefix = tuple(tokens_cf[:length])
            if not (len(tokens_cf) > length or prefix in compound_prefixes):
                continue
            if prefix in compound_prefixes or (
                length in (2, 3) and all(token in _VARIANT_SUBPREFIX_TOKENS for token in prefix[1:length])
            ):
                matched_prefix = prefix
                break
        if matched_prefix is not None:
            carved.setdefault(matched_prefix, []).append(entry)
        else:
            base_entries.append(entry)
    if not carved:
        return None
    joiner = sep if sep in (".", "_", "-") else "_"
    split_buckets = []
    if base_entries:
        split_buckets.append((
            base_entries[0][2],
            [(idx, fn, parts) for idx, fn, _key, _rest, parts in base_entries],
        ))
    for prefix, sub_entries in carved.items():
        prefix_len = len(prefix)
        label = joiner.join(sub_entries[0][4][:prefix_len])
        items = [
            (idx, fn, parts[prefix_len - 1:] if len(parts) > prefix_len else parts)
            for idx, fn, _key, _rest, parts in sub_entries
        ]
        split_buckets.append((label, items))
    return split_buckets


def group_lore_image_filenames(filenames, character_hints=None, compound_prefixes=None, *, split_variants=True):
    """Adaptively cluster archive filenames using data-driven delimiter/slot scoring."""
    character_hints = character_hints or {}
    compound_prefixes = compound_prefixes or set()
    remaining = []
    for index, filename in enumerate(filenames):
        stem = _IMAGE_EXT_RE.sub("", str(filename or "")).strip() or str(filename or "")
        remaining.append((index, filename, stem))

    final_buckets = []
    established_keys = {}  # key_cf -> bucket index in final_buckets (only for unsplit buckets)
    used_delims = set()

    for _pass in range(3):
        if len(remaining) < 2:
            break
        best = None
        for extractor in _ADAPTIVE_EXTRACTORS:
            if extractor[0] == "delim" and extractor[1] in used_delims:
                continue
            scored = _score_filename_extractor(remaining, extractor, character_hints)
            if scored is None:
                continue
            if best is None or scored[0] > best[0]:
                best = (scored[0], extractor, scored[1])
        if best is None:
            break

        _score, extractor, meaningful = best
        kind, param, slot = extractor
        if kind == "delim":
            used_delims.add(param)
        consumed = set()

        for key_cf, entries in meaningful.items():
            for entry in entries:
                consumed.add(entry[0])
            split = None
            if kind == "delim" and slot == "first":
                split = _split_generic_or_multi_char_bucket(key_cf, entries, param, character_hints)
                if split is None and split_variants:
                    split = _split_variant_subprefixes(key_cf, entries, param, compound_prefixes)
            if split is not None:
                for sub_label, sub_items in split:
                    sub_cf = sub_label.casefold()
                    if sub_cf in established_keys:
                        final_buckets[established_keys[sub_cf]][1].extend(sub_items)
                    else:
                        established_keys[sub_cf] = len(final_buckets)
                        final_buckets.append((sub_label, sub_items))
            else:
                label = entries[0][2]
                items = [(idx, fn, parts) for idx, fn, _key, _rest, parts in entries]
                if key_cf in established_keys:
                    final_buckets[established_keys[key_cf]][1].extend(items)
                else:
                    established_keys[key_cf] = len(final_buckets)
                    final_buckets.append((label, items))

        # Merge standalone stems whose full name matches an established group key
        # (e.g. "ZizonJaehyun.png" -> "ZizonJaehyun_reallife.png", "Orca.webp" -> "Orca.Standing.1.webp").
        next_remaining = []
        for item in remaining:
            index, filename, stem = item
            if index in consumed:
                continue
            stem_cf = stem.casefold()
            if stem_cf in established_keys:
                final_buckets[established_keys[stem_cf]][1].append((index, filename, [stem]))
            else:
                next_remaining.append(item)
        remaining = next_remaining

    exact_standalone = {}
    for index, filename, stem in remaining:
        exact_standalone.setdefault(stem.casefold(), []).append((index, filename, [stem]))
    for items in exact_standalone.values():
        label = items[0][1] if len(items) == 1 else items[0][2][0]
        final_buckets.append((label, items))

    return _finalize_image_groups(final_buckets)


def _parse_lore_image_classification(raw, expected_ids, valid_characters, profile_counts=None):
    from modes.llm_prompt_edit import parse_llm_json, salvage_json_array_objects

    issues = []
    result = parse_llm_json(raw, repair_closing_brackets=True)
    if result is None:
        rows, skipped = salvage_json_array_objects(raw, ("groups", "items", "results", "classifications"))
        if not rows:
            raise ValueError("LLM 응답을 JSON으로 읽을 수 없습니다.")
        if skipped:
            issues.append(f"JSON 구문이 손상된 묶음 {skipped}개를 건너뛰고 {len(rows)}개를 복구했습니다.")
    else:
        rows = result
        if isinstance(result, dict):
            rows = next((result[key] for key in ("groups", "items", "results", "classifications") if key in result), None)
        if not isinstance(rows, list):
            raise ValueError("LLM 응답에서 이미지 분류 목록(groups)을 읽을 수 없습니다.")

    assigned = {}
    counts = profile_counts or {}
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            issues.append(f"{index}번째 항목 형식이 잘못되었습니다.")
            continue
        group_id = row.get("id")
        if type(group_id) is not int or group_id not in expected_ids:
            continue
        raw_char = row.get("character")
        reason = str(row.get("reason") or "").strip()[:300]
        if raw_char is None or (isinstance(raw_char, str) and raw_char.strip().casefold() in {"", "null", "none", "unmatched"}):
            assigned[group_id] = {"character": None, "profile_index": None, "reason": reason}
            continue
        if not isinstance(raw_char, str):
            issues.append(f"묶음 {group_id} · 캐릭터 이름 형식이 올바르지 않습니다.")
            assigned[group_id] = {"character": None, "profile_index": None, "reason": reason}
            continue
        canonical = valid_characters.get(raw_char.strip().casefold())
        if canonical is None:
            issues.append(f"묶음 {group_id} · 목록에 없는 캐릭터({raw_char.strip()})를 제외했습니다.")
            assigned[group_id] = {"character": None, "profile_index": None, "reason": reason}
            continue
        raw_profile_index = row.get("profile_index")
        profile_count = int(counts.get(canonical) or 0)
        profile_index = (
            raw_profile_index
            if (
                isinstance(raw_profile_index, int)
                and not isinstance(raw_profile_index, bool)
                and profile_count > 1
                and 0 <= raw_profile_index < profile_count
            )
            else None
        )
        assigned[group_id] = {"character": canonical, "profile_index": profile_index, "reason": reason}

    missing = sorted(expected_ids - assigned.keys())
    if missing and not assigned:
        raise ValueError(f"분류 결과를 읽지 못했습니다. 누락된 묶음 ID: {missing[:10]}")
    if missing:
        issues.append(f"응답에서 누락된 묶음 {len(missing)}개는 미분류로 처리했습니다.")
    return assigned, issues


async def classify_lore_images(body, bot, *, include_profiles=True):
    """Map archive image filename clusters onto lorebook-extracted characters."""
    from modes.lighbd_service import call_logged_llm_task
    from modes.llm_service import ManualCancelledText, create_llm_execution_context

    raw_characters = body.get("characters")
    if not isinstance(raw_characters, list) or not 1 <= len(raw_characters) <= 500:
        raise ValueError("이미지를 분류할 로어북 인물 목록(1~500명)이 필요합니다.")
    characters = []
    valid_characters = {}
    profile_counts = {}
    for entry in raw_characters:
        if not isinstance(entry, dict):
            raise ValueError("인물 항목 형식이 올바르지 않습니다.")
        name = str(entry.get("name") or "").strip()
        if not name or len(name) > 200:
            raise ValueError("인물 이름을 확인하세요.")
        if name.casefold() in valid_characters:
            continue
        aliases = entry.get("aliases") or []
        if not isinstance(aliases, list):
            aliases = []
        clean_aliases = list(dict.fromkeys(
            str(alias).strip()[:160] for alias in aliases if isinstance(alias, str) and alias.strip()
        ))[:16]
        description = str(entry.get("description") or "").strip()[:300]
        source_work = str(entry.get("source_work") or "").strip()[:160]
        raw_profiles = entry.get("profiles") if include_profiles else None
        clean_profiles = []
        if isinstance(raw_profiles, list):
            for profile in raw_profiles[:20]:
                if not isinstance(profile, dict):
                    continue
                label = str(profile.get("label") or "").strip()[:80]
                p_aliases_raw = profile.get("aliases") or []
                if not isinstance(p_aliases_raw, list):
                    p_aliases_raw = []
                p_aliases = list(dict.fromkeys(
                    str(alias).strip()[:160] for alias in p_aliases_raw if isinstance(alias, str) and alias.strip()
                ))[:12]
                if label or p_aliases:
                    profile_item = {"index": len(clean_profiles), "label": label, "aliases": p_aliases}
                    if len(raw_profiles) > 1:
                        selection_guide = str(profile.get("selection_guide") or "").strip()[:200]
                        if selection_guide:
                            profile_item["selection_guide"] = selection_guide
                    clean_profiles.append(profile_item)
        valid_characters[name.casefold()] = name
        profile_counts[name] = len(clean_profiles)
        character_item = {"name": name, "aliases": clean_aliases, "description": description}
        if source_work:
            character_item["source_work"] = source_work
        if clean_profiles:
            character_item["profiles"] = clean_profiles
        characters.append(character_item)

    filenames = body.get("filenames")
    if not isinstance(filenames, list) or len(filenames) > 50000:
        raise ValueError("분류할 이미지 목록은 50,000장 이하이어야 합니다.")
    if any(not isinstance(name, str) or not name.strip() or len(name) > 1024 for name in filenames):
        raise ValueError("이미지 파일명 형식을 확인하세요.")
    if not filenames:
        return {"groups": [], "warnings": [], "cancelled": False, "batch_count": 0, "processed_batches": 0}

    guidance = _select_image_guidance(body.get("global_notes") or [], max_chars=12000)
    raw_asset_scripts = body.get("asset_scripts")
    if raw_asset_scripts:
        from modes.archive_asset_scripts import extract_bot_asset_script_summary

        script_summary = extract_bot_asset_script_summary(
            raw_asset_scripts,
            characters=characters,
            filenames=filenames,
        )
        if script_summary:
            guidance = "\n\n---\n\n".join(filter(None, [guidance, script_summary]))[:16000]

    hints = _unique_character_hint_tokens(characters)
    compound_prefixes = _collect_compound_image_prefixes(characters) if include_profiles else set()
    groups = group_lore_image_filenames(filenames, hints, compound_prefixes, split_variants=include_profiles)

    batches = [[]]
    batch_size = 0
    for group in groups:
        payload_item = {
            "id": group["id"],
            "group": group["group"],
            "count": group["count"],
            "samples": group["samples"],
        }
        item_size = len(json.dumps(payload_item, ensure_ascii=False))
        if batches[-1] and (len(batches[-1]) >= 80 or batch_size + item_size > 18000):
            batches.append([])
            batch_size = 0
        batches[-1].append(payload_item)
        batch_size += item_size

    prompt = (Path(__file__).resolve().parents[1] / "prompts" / "lore_image_classification.txt").read_text(encoding="utf-8")
    assignments = {}
    warnings = []
    results_by_number: dict[int, dict] = {}
    max_concurrency = _lore_task_max_concurrency(LORE_NPC_GENERATION_TASK)

    async def run_batch(number, batch) -> bool:
        expected_ids = {item["id"] for item in batch}
        batch_assigned = {}
        issues = []
        user_payload = {"characters": characters}
        if guidance:
            user_payload["image_guidance"] = guidance
        user_payload["groups"] = batch
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        retry_messages = list(messages)

        def validate(raw):
            try:
                parsed, row_issues = _parse_lore_image_classification(raw, expected_ids, valid_characters, profile_counts=profile_counts)
            except (ValueError, TypeError) as exc:
                parsed, row_issues = {}, [str(exc)]
            batch_assigned.clear()
            batch_assigned.update(parsed)
            issues[:] = row_issues
            if parsed:
                return True, ""
            retry_messages[:] = [*messages, {"role": "user", "content":
                "Return one JSON object with a groups array containing every supplied integer id, "
                "an exact character name from characters or null, and a brief Korean reason."}]
            return False, issues[0] if issues else "분류 응답이 비어 있습니다."

        context = create_llm_execution_context(
            LORE_NPC_GENERATION_TASK,
            call_name=f"로어북 기반 이미지 분류 · {number}/{len(batches)}묶음",
            json_mode=True,
            metadata={"bot_name": bot["name"], "batch": number, "batch_count": len(batches),
                      "group_count": len(batch), "character_count": len(characters)},
        )
        batch_cancelled = False
        try:
            result = await call_logged_llm_task(context, messages, result_validator=validate, retry_messages=retry_messages)
            batch_cancelled = isinstance(result.raw_response, ManualCancelledText)
            if not result.accepted and not batch_cancelled:
                reason = result.reason or str(result.exception or "응답이 비어 있습니다.")
                if reason not in issues:
                    issues.append(reason)
        except asyncio.CancelledError:
            batch_cancelled = True
        except Exception as exc:
            issues.append(str(exc) or type(exc).__name__)

        if not batch_cancelled:
            results_by_number[number] = {
                "batch": batch,
                "assigned": batch_assigned,
                "issues": list(dict.fromkeys(issues)),
            }
        return batch_cancelled

    cancelled = await _run_lore_batches(batches, max_concurrency, run_batch, warmup_first=True)
    for number in sorted(results_by_number):
        record = results_by_number[number]
        if record["issues"]:
            warnings.append({
                "batch": number,
                "source": "이미지 분류",
                "title": record["batch"][0]["group"],
                "issues": record["issues"],
            })
        assignments.update(record["assigned"])

    classified_groups = []
    for group in groups:
        decision = assignments.get(group["id"], {"character": None, "profile_index": None, "reason": ""})
        classified_groups.append({
            **group,
            "character": decision["character"],
            "profile_index": decision.get("profile_index"),
            "reason": decision["reason"],
        })
    return {
        "groups": classified_groups,
        "warnings": warnings,
        "cancelled": cancelled,
        "batch_count": len(batches),
        "processed_batches": len(results_by_number),
    }


async def auto_link_character_lore(body):
    """Suggest links for the current editor without changing stored lore."""
    from modes.llm_prompt_edit import parse_llm_json
    from modes.llm_service import callLLMTask, create_llm_execution_context

    names = body.get("character_names")
    if (not isinstance(names, list) or not 1 <= len(names) <= 500
            or any(not isinstance(name, str) or not name.strip() or len(name) > 200 for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("자동 연결할 캐릭터 이름을 확인하세요. 최대 500명까지 연결할 수 있습니다.")
    target_names = body.get("target_character_names", names)
    if (not isinstance(target_names, list) or not target_names
            or any(not isinstance(name, str) or name not in names for name in target_names)
            or len(set(target_names)) != len(target_names)):
        raise ValueError("로어북 자동 연결 대상은 캐릭터 목록에서 선택하세요.")
    entries = normalize_character_lore(body.get("entries"))
    if not entries:
        raise ValueError("자동 연결할 로어북이 없습니다.")
    if len({(entry["source"], entry["entry_id"]) for entry in entries}) != len(entries):
        raise ValueError("로어북 항목이 중복되었습니다. 파일 목록을 다시 확인하세요.")

    prompt = (Path(__file__).resolve().parents[1] / "prompts" / "character_lore_auto_link.txt").read_text(encoding="utf-8")
    # Send only titles; activation keys, lore content and source filenames never enter the prompt.
    batches = [[]]
    batch_size = 0
    for index, entry in enumerate(entries, start=1):
        item = {"entry": index, "title": entry["title"]}
        size = len(json.dumps(item, ensure_ascii=False))
        if batches[-1] and batch_size + size > 24000:
            batches.append([])
            batch_size = 0
        batches[-1].append(item)
        batch_size += size

    characters = {name: {"character": name, "entries": [], "reason": ""} for name in target_names}
    for batch_index, batch in enumerate(batches, start=1):
        expected = {entry["entry"] for entry in batch}
        accepted = []

        def validate(raw):
            parsed = parse_llm_json(raw)
            rows = parsed.get("characters") if isinstance(parsed, dict) else None
            if not isinstance(rows, list):
                return False, "Return a characters array containing every target character."
            result = {}
            for row in rows:
                if not isinstance(row, dict):
                    continue
                name = row.get("character")
                # Extra characters are ignored; they never invalidate complete target results.
                if not isinstance(name, str) or name not in target_names:
                    continue
                entry_numbers = row.get("entries")
                if not isinstance(entry_numbers, list):
                    continue
                item = result.setdefault(name, {"character": name, "entries": [], "reason": ""})
                for entry_number in entry_numbers:
                    if type(entry_number) is int and entry_number in expected:
                        entry = entries[entry_number - 1]
                        reference = {"source": entry["source"], "entry_id": entry["entry_id"]}
                        if reference not in item["entries"]:
                            item["entries"].append(reference)
                if isinstance(row.get("reason"), str):
                    item["reason"] = row["reason"].strip()[:1000]
            missing = set(target_names) - result.keys()
            if missing:
                return False, f"Return a row for every target character. Missing character names: {sorted(missing)}. Use entries: [] when there is no matching lore."
            accepted[:] = result.values()
            return True, ""

        context = create_llm_execution_context(
            CHARACTER_LORE_AUTO_LINK_TASK, call_name="로어북 자동 연결 LLM", json_mode=True,
            metadata={"bot_name": body.get("bot_name", ""), "character_count": len(names),
                      "target_character_count": len(target_names),
                      "entry_count": len(batch), "batch": batch_index, "batch_count": len(batches)},
        )
        raw = await callLLMTask(CHARACTER_LORE_AUTO_LINK_TASK, [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps({
                "characters": names,
                "target_characters": target_names,
                "entries": batch,
            }, ensure_ascii=False)},
        ], json_mode=True, result_validator=validate, execution_context=context)
        valid, error = validate(raw)
        if not valid:
            raise ValueError("로어북 자동 연결 응답을 확인하지 못했습니다. 외부 LLM 분기의 로어북 자동 연결 LLM과 LLM 로그를 확인하세요. " + error)
        for item in accepted:
            current = characters[item["character"]]
            current["entries"].extend(item["entries"])
            if item["entries"] or not current["entries"]:
                current["reason"] = " · ".join(filter(None, [current["reason"] if item["entries"] and len(current["entries"]) > len(item["entries"]) else "", item["reason"]]))
    return {"characters": list(characters.values())}


def format_character_lore(entries):
    """Render linked lore consistently for model-facing reference context."""
    sections = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            continue
        sections.append("\n".join([
            f"### Lorebook entry {index}: {entry.get('title') or '(untitled)'}",
            f"Primary activation keys: {json.dumps(entry.get('keys') or [], ensure_ascii=False)}",
            f"Secondary activation keys: {json.dumps(entry.get('secondary_keys') or [], ensure_ascii=False)}",
            "Activation settings: " + json.dumps({
                field: entry.get(field, field == "enabled")
                for field in ("enabled", "constant", "selective", "use_regex")
            }),
            "Content:",
            str(entry.get("content") or ""),
        ]))
    return "\n\n".join(sections)


def normalize_character_lore(entries):
    if not isinstance(entries, list) or len(entries) > 1000:
        raise ValueError("캐릭터 로어북은 1,000개 이하의 목록이어야 합니다.")
    result = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("로어북 항목 형식이 올바르지 않습니다.")
        normalized = {}
        for field, limit in (("source", 1024), ("entry_id", 8192), ("title", 2048), ("content", 500000)):
            value = entry.get(field, "")
            if not isinstance(value, str) or len(value) > limit:
                raise ValueError(f"로어북 {field} 형식 또는 길이를 확인하세요.")
            normalized[field] = value
        if not normalized["source"] or not normalized["entry_id"]:
            raise ValueError("로어북의 원본 파일과 항목 식별자가 필요합니다.")
        for field in ("keys", "secondary_keys"):
            values = entry.get(field, [])
            if not isinstance(values, list) or len(values) > 200 or any(not isinstance(value, str) or len(value) > 2048 for value in values):
                raise ValueError("로어북 활성화키 형식 또는 길이를 확인하세요.")
            normalized[field] = list(dict.fromkeys(value.strip() for value in values if value.strip()))
        for field in ("enabled", "constant", "selective", "use_regex"):
            value = entry.get(field, field == "enabled")
            if not isinstance(value, bool):
                raise ValueError("로어북 활성화 조건 형식이 올바르지 않습니다.")
            normalized[field] = value
        result.append(normalized)
    return result


def _empty_character_lore_store() -> dict:
    return {"version": CHARACTER_LORE_STORE_VERSION, "entries": {}, "characters": {}}


def _lore_entry_digest(entry: dict) -> str:
    payload = json.dumps(entry, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_character_lore_store_payload(entries_by_character: dict[str, list[dict]]) -> dict:
    """Pack per-character lore lists into a deduplicated entry table + reference map."""
    entries: dict[str, dict] = {}
    characters: dict[str, list[str]] = {}
    for char_name, raw_entries in (entries_by_character or {}).items():
        if not isinstance(char_name, str) or not char_name or not isinstance(raw_entries, list):
            continue
        refs: list[str] = []
        for entry in raw_entries:
            if not isinstance(entry, dict):
                continue
            digest = _lore_entry_digest(entry)
            if digest not in entries:
                entries[digest] = deepcopy(entry)
            refs.append(digest)
        if refs:
            characters[char_name] = refs
    return {
        "version": CHARACTER_LORE_STORE_VERSION,
        "entries": entries,
        "characters": characters,
    }


def _normalize_character_lore_store(raw) -> dict:
    if not isinstance(raw, dict):
        return _empty_character_lore_store()
    raw_entries = raw.get("entries")
    raw_characters = raw.get("characters")
    if not isinstance(raw_entries, dict) or not isinstance(raw_characters, dict):
        return _empty_character_lore_store()
    valid_entries = {
        key: value
        for key, value in raw_entries.items()
        if isinstance(key, str) and key and isinstance(value, dict)
    }
    used_keys: set[str] = set()
    characters: dict[str, list[str]] = {}
    for char_name, refs in raw_characters.items():
        if not isinstance(char_name, str) or not char_name or not isinstance(refs, list):
            continue
        cleaned = [ref for ref in refs if isinstance(ref, str) and ref in valid_entries]
        if cleaned:
            characters[char_name] = cleaned
            used_keys.update(cleaned)
    entries = {key: valid_entries[key] for key in used_keys}
    return {
        "version": CHARACTER_LORE_STORE_VERSION,
        "entries": entries,
        "characters": characters,
    }


def unpack_character_lore_store_payload(raw) -> dict[str, list[dict]]:
    """Expand a deduplicated character lore store into per-character entry lists."""
    store = _normalize_character_lore_store(raw)
    entries = store["entries"]
    return {
        char_name: [deepcopy(entries[ref]) for ref in refs if ref in entries]
        for char_name, refs in store["characters"].items()
    }


def _lore_storage(storage=None):
    return storage if storage is not None else import_module("modes.bot_mode")


def character_lore_path(bot_name: str, *, storage=None) -> Path:
    storage = _lore_storage(storage)
    error = storage.validate_bot_storage_name(bot_name, "봇 이름")
    if error:
        raise ValueError(error)
    root = Path(storage.BOT_DIR).resolve()
    target = (root / bot_name / CHARACTER_LORE_FILENAME).resolve()
    if not target.is_relative_to(root):
        raise ValueError("로어북 저장 경로를 확인하세요.")
    return target


def _lore_store_cache(path: Path) -> JsonFileCache:
    key = str(path.resolve())
    with _lore_store_lock:
        cache = _lore_store_caches.get(key)
        if cache is None:
            cache = JsonFileCache()
            _lore_store_caches[key] = cache
        return cache


def invalidate_character_lore_cache(bot_name: str, *, storage=None) -> None:
    try:
        path = character_lore_path(bot_name, storage=storage)
    except ValueError:
        return
    _lore_store_cache(path).invalidate()


def load_bot_character_lore_readonly(bot_name: str, *, storage=None) -> dict:
    """Return cached read-only deduplicated character lore for one bot."""
    if not isinstance(bot_name, str) or not bot_name.strip():
        return _empty_character_lore_store()
    try:
        path = character_lore_path(bot_name, storage=storage)
    except ValueError:
        return _empty_character_lore_store()
    if not path.is_file():
        return _empty_character_lore_store()
    try:
        return _lore_store_cache(path).read_shared(
            path,
            loader=lambda p: _normalize_character_lore_store(json.loads(p.read_text(encoding="utf-8"))),
        )
    except Exception as exc:
        print(f"[CHARACTER_LORE] 사이드카 읽기 실패 — 기본값 사용: path={path}, error={exc}")
        traceback.print_exc()
        return _empty_character_lore_store()


def _save_bot_character_lore(path: Path, store: dict) -> dict:
    normalized = _normalize_character_lore_store(store)
    cache = _lore_store_cache(path)
    if not normalized["characters"]:
        path.unlink(missing_ok=True)
        cache.invalidate()
        return normalized
    write_json_atomic(path, normalized, backup_policy=None)
    cache.seed(path, normalized, copy=False)
    return normalized


def _lookup_character_refs(store: dict, char_name: str) -> list[str]:
    characters = store.get("characters")
    if not isinstance(characters, dict) or not char_name:
        return []
    if char_name in characters:
        return characters[char_name]
    folded = char_name.casefold()
    for key, refs in characters.items():
        if key.casefold() == folded:
            return refs
    return []


def summarize_lore_entry(entry: dict) -> dict:
    """Return lightweight lore metadata without the body content."""
    return {
        "source": str(entry.get("source") or ""),
        "entry_id": str(entry.get("entry_id") or ""),
        "title": str(entry.get("title") or ""),
        "keys": list(entry.get("keys") or []),
        "secondary_keys": list(entry.get("secondary_keys") or []),
    }


def get_character_lore(
    bot_name: str,
    character,
    *,
    storage=None,
    store: dict | None = None,
    include_content: bool = True,
    summary_entries: dict[str, dict] | None = None,
) -> list[dict]:
    """Return one character's lore entries (inline data overrides sidecar during migration)."""
    if isinstance(character, dict):
        if "imported_lore" in character:
            raw = character.get("imported_lore")
            if not isinstance(raw, list):
                return []
            if include_content:
                return deepcopy(raw)
            return [summarize_lore_entry(item) for item in raw if isinstance(item, dict)]
        char_name = str(character.get("name") or "").strip()
    else:
        char_name = str(character or "").strip()
    if not bot_name or not char_name:
        return []
    loaded = load_bot_character_lore_readonly(bot_name, storage=storage) if store is None else store
    entries = loaded.get("entries") or {}
    refs = _lookup_character_refs(loaded, char_name)
    if include_content:
        return [deepcopy(entries[ref]) for ref in refs if ref in entries]
    if summary_entries is not None:
        return [summary_entries[ref] for ref in refs if ref in summary_entries]
    return [summarize_lore_entry(entries[ref]) for ref in refs if ref in entries]


def get_character_lore_count(
    bot_name: str,
    character,
    *,
    storage=None,
    store: dict | None = None,
) -> int:
    if isinstance(character, dict):
        if "imported_lore" in character:
            raw = character.get("imported_lore")
            return len(raw) if isinstance(raw, list) else 0
        cached_count = character.get("imported_lore_count")
        if store is None and isinstance(cached_count, int) and not isinstance(cached_count, bool):
            return max(0, cached_count)
        char_name = str(character.get("name") or "").strip()
    else:
        char_name = str(character or "").strip()
    if not bot_name or not char_name:
        return 0
    loaded = load_bot_character_lore_readonly(bot_name, storage=storage) if store is None else store
    entries = loaded.get("entries") or {}
    refs = _lookup_character_refs(loaded, char_name)
    return sum(1 for ref in refs if ref in entries)


def set_bot_characters_lore(
    bot_name: str,
    updates: dict[str, list[dict]],
    *,
    storage=None,
) -> dict:
    """Atomically update one or more characters in the bot's deduplicated lore sidecar."""
    path = character_lore_path(bot_name, storage=storage)
    with _lore_store_lock:
        current = load_bot_character_lore_readonly(bot_name, storage=storage)
        entries = dict(current["entries"])
        characters = {name: list(refs) for name, refs in current["characters"].items()}
        changed = False
        for char_name, raw_entries in (updates or {}).items():
            if not isinstance(char_name, str) or not char_name:
                continue
            folded = char_name.casefold()
            existing_keys = [key for key in list(characters) if key.casefold() == folded]
            old_refs = characters.get(char_name)
            for existing_key in existing_keys:
                if existing_key != char_name:
                    old_refs = characters.pop(existing_key)
                    changed = True
            new_refs: list[str] = []
            for entry in raw_entries or []:
                if not isinstance(entry, dict):
                    continue
                digest = _lore_entry_digest(entry)
                if digest not in entries:
                    entries[digest] = deepcopy(entry)
                new_refs.append(digest)
            if new_refs:
                if old_refs != new_refs:
                    characters[char_name] = new_refs
                    changed = True
            else:
                if char_name in characters:
                    characters.pop(char_name, None)
                    changed = True
        if not changed:
            return current
        return _save_bot_character_lore(path, {
            "version": CHARACTER_LORE_STORE_VERSION,
            "entries": entries,
            "characters": characters,
        })


def set_character_lore(
    bot_name: str,
    char_name: str,
    entries: list[dict],
    *,
    storage=None,
) -> dict:
    return set_bot_characters_lore(bot_name, {char_name: entries}, storage=storage)


def rename_character_lore(
    bot_name: str,
    old_name: str,
    new_name: str,
    *,
    storage=None,
) -> bool:
    if not bot_name or not old_name or not new_name or old_name == new_name:
        return False
    try:
        path = character_lore_path(bot_name, storage=storage)
    except ValueError:
        return False
    with _lore_store_lock:
        if not path.is_file():
            return False
        current = load_bot_character_lore_readonly(bot_name, storage=storage)
        characters = {name: list(refs) for name, refs in current["characters"].items()}
        matched = next((key for key in list(characters) if key.casefold() == old_name.casefold()), None)
        if matched is None:
            return False
        refs = characters.pop(matched)
        for key in [k for k in list(characters) if k.casefold() == new_name.casefold()]:
            characters.pop(key, None)
        characters[new_name] = refs
        _save_bot_character_lore(path, {
            "version": CHARACTER_LORE_STORE_VERSION,
            "entries": dict(current["entries"]),
            "characters": characters,
        })
        return True


def remove_character_lore(
    bot_name: str,
    names: list[str],
    *,
    storage=None,
) -> bool:
    if not bot_name or not names:
        return False
    removed = {str(name or "").strip().casefold() for name in names if str(name or "").strip()}
    if not removed:
        return False
    try:
        path = character_lore_path(bot_name, storage=storage)
    except ValueError:
        return False
    with _lore_store_lock:
        if not path.is_file():
            return False
        current = load_bot_character_lore_readonly(bot_name, storage=storage)
        characters = {name: list(refs) for name, refs in current["characters"].items()}
        changed = False
        for key in list(characters):
            if key.casefold() in removed:
                characters.pop(key, None)
                changed = True
        if not changed:
            return False
        _save_bot_character_lore(path, {
            "version": CHARACTER_LORE_STORE_VERSION,
            "entries": dict(current["entries"]),
            "characters": characters,
        })
        return True


def extract_bot_inline_lore(bot: dict, *, storage=None) -> bool:
    """Move any inline character['imported_lore'] into the bot's deduplicated sidecar."""
    if not isinstance(bot, dict):
        return False
    bot_name = str(bot.get("name") or "").strip()
    if not bot_name:
        return False
    updates: dict[str, list[dict]] = {}
    migrated_characters: list[tuple[dict, int]] = []
    for character in bot.get("characters", []):
        if not isinstance(character, dict) or "imported_lore" not in character:
            continue
        char_name = str(character.get("name") or "").strip()
        if not char_name:
            continue
        raw_entries = character.get("imported_lore")
        entries = [entry for entry in raw_entries if isinstance(entry, dict)] if isinstance(raw_entries, list) else []
        updates[char_name] = entries
        migrated_characters.append((character, len(entries)))
    if not migrated_characters:
        return False
    try:
        set_bot_characters_lore(bot_name, updates, storage=storage)
    except ValueError:
        return False
    for character, count in migrated_characters:
        character.pop("imported_lore", None)
        if count > 0:
            character["imported_lore_count"] = count
        else:
            character.pop("imported_lore_count", None)
    return True


def import_character_lore(bot, items, *, replace=False, storage=None):
    """Validate the whole import before changing any character; reimports update in place."""
    if not isinstance(items, list) or not items or len(items) > 500:
        raise ValueError("로어북을 저장할 캐릭터 목록이 필요합니다.")
    bot_name = str(bot.get("name") or "").strip() if isinstance(bot, dict) else ""
    lore_store = load_bot_character_lore_readonly(bot_name, storage=storage) if bot_name else _empty_character_lore_store()
    characters = {str(character.get("name", "")).casefold(): character for character in bot.get("characters", [])}
    pending = []
    seen = set()
    imported = 0
    for item in items:
        name = item.get("character") if isinstance(item, dict) else None
        if not isinstance(name, str) or name.casefold() not in characters:
            raise ValueError(f"캐릭터를 찾을 수 없습니다: {name}")
        character = characters[name.casefold()]
        if name.casefold() in seen:
            raise ValueError(f"캐릭터가 중복 지정되었습니다: {name}")
        seen.add(name.casefold())
        incoming = normalize_character_lore(item.get("entries"))
        current = normalize_character_lore(get_character_lore(bot_name, character, storage=storage, store=lore_store))
        if replace and normalize_character_lore(item.get("base")) != current:
            raise ValueError(f"{name}의 로어북이 다른 화면에서 변경되었습니다. 다시 열어 확인하세요.")
        merged = {} if replace else {(entry["source"], entry["entry_id"]): entry for entry in current}
        merged.update({(entry["source"], entry["entry_id"]): entry for entry in incoming})
        pending.append((character, normalize_character_lore(list(merged.values()))))
        imported += len({(entry["source"], entry["entry_id"]) for entry in incoming})
    if bot_name:
        set_bot_characters_lore(
            bot_name,
            {character["name"]: entries for character, entries in pending},
            storage=storage,
        )
        for character, entries in pending:
            character.pop("imported_lore", None)
            if entries:
                character["imported_lore_count"] = len(entries)
            else:
                character.pop("imported_lore_count", None)
    else:
        for character, entries in pending:
            character["imported_lore"] = deepcopy(entries)
    return {"imported_entries": imported, "characters": [character["name"] for character, _ in pending]}
