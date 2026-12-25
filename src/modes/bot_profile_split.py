"""Folder image clustering and LLM-assisted profile splitting before representative selection."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import statistics
import uuid

from modes.visual_profiles import MAX_VISUAL_CARDS

SPLIT_MODE_VARIANTS = "variants"
SPLIT_MODE_OUTFITS = "outfits"
VALID_SPLIT_MODES = {SPLIT_MODE_VARIANTS, SPLIT_MODE_OUTFITS}
PROFILE_SPLIT_PHASE = "visual_profile_split"
PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "bot_profile_split.txt"
_TRAILING_DIGITS_RE = re.compile(r"^(.*?)(\d+)$")
_GENERIC_AXIS_LIMIT = 10


def normalize_split_mode(value) -> str:
    text = str(value or "").strip().lower()
    return text if text in VALID_SPLIT_MODES else SPLIT_MODE_OUTFITS


def normalize_image_hint_key(value: str) -> str:
    text = re.sub(r"[_\s.\-]+", "_", str(value or "").strip(" _-.")).casefold()
    text = re.sub(r"\*+", "*", text)
    return text.strip("_")


@lru_cache(maxsize=2048)
def _compile_hint_regex(norm_hint: str) -> re.Pattern[str]:
    parts: list[str] = ["^"]
    idx = 0
    length = len(norm_hint)
    if norm_hint.startswith("*_"):
        parts.append("(?:.+_)?")
        idx = 2
    while idx < length:
        if norm_hint.startswith("_*_", idx):
            parts.append("(?:_.+_|_)")
            idx += 3
        elif idx + 2 == length and norm_hint.startswith("_*", idx):
            parts.append("(?:_.+)?")
            idx += 2
        elif norm_hint[idx] == "*":
            parts.append(".*")
            idx += 1
        else:
            parts.append(re.escape(norm_hint[idx]))
            idx += 1
    parts.append("$")
    return re.compile("".join(parts))


def is_constrained_wildcard_hint(hint: str) -> bool:
    norm = normalize_image_hint_key(hint)
    if not norm or "*" not in norm or norm == "*":
        return False
    if norm.endswith("_*") and norm.count("*") == 1:
        return False
    return True


def match_hint_rank(target: str, hint: str) -> int:
    """Return canonical match rank (5=exact, 4=constrained wildcard, 2=prefix/trailing wildcard, 1=token, 0=none)."""
    norm_target = normalize_image_hint_key(target)
    norm_hint = normalize_image_hint_key(hint)
    if not norm_target or not norm_hint or norm_hint == "*":
        return 0
    if norm_target == norm_hint:
        return 5
    if "*" in norm_hint:
        if _compile_hint_regex(norm_hint).fullmatch(norm_target):
            return 4 if is_constrained_wildcard_hint(norm_hint) else 2
        return 0
    if norm_target.startswith(f"{norm_hint}_"):
        return 2
    if norm_target.endswith(f"_{norm_hint}") or f"_{norm_hint}_" in norm_target:
        return 1
    return 0


def best_hint_owner(target: str, hint_entries: list[tuple[str, str]]) -> str:
    """Pick the unique owner ID with the highest (match_hint_rank, literal_length) score."""
    best_score: tuple[int, int] = (0, 0)
    winners: set[str] = set()
    for hint, owner_id in hint_entries:
        rank = match_hint_rank(target, hint)
        if not rank:
            continue
        literal_len = len(normalize_image_hint_key(hint).replace("*", ""))
        score = (rank, literal_len)
        if score > best_score:
            best_score = score
            winners = {owner_id}
        elif score == best_score:
            winners.add(owner_id)
    return next(iter(winners)) if len(winners) == 1 else ""


def _clean_string_list(values, *, max_items: int, max_len: int, normalize_fn=None) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = values.split(",")
    if not isinstance(values, list):
        return []
    result: list[str] = []
    seen: set[str] = set()
    for raw in values:
        if not isinstance(raw, str):
            continue
        text = normalize_fn(raw) if normalize_fn else raw.strip()
        text = text[:max_len].strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
        if len(result) >= max_items:
            break
    return result


def _detect_primary_delim(stems: list[str]) -> str:
    if not stems:
        return "_"
    threshold = max(2, int(len(stems) * 0.5))
    dot_lead = sum(1 for stem in stems if "." in stem and ("_" not in stem or stem.index(".") < stem.index("_")))
    dot_multi = sum(1 for stem in stems if stem.count(".") >= 2)
    if dot_lead >= threshold or dot_multi >= threshold:
        return "."
    underscore_count = sum(1 for stem in stems if "_" in stem)
    if underscore_count >= max(1, int(len(stems) * 0.3)):
        return "_"
    dash_count = sum(1 for stem in stems if "-" in stem)
    if dash_count >= threshold:
        return "-"
    return "_"


def _split_asset_tokens(stem: str, primary_delim: str) -> list[str]:
    if primary_delim == "." and "." in stem:
        return [part.strip() for part in stem.split(".") if part.strip()]
    if primary_delim == "-" and "-" in stem:
        return [part.strip() for part in stem.split("-") if part.strip()]
    if "_" in stem:
        return [part.strip() for part in stem.split("_") if part.strip()]
    if "." in stem:
        return [part.strip() for part in stem.split(".") if part.strip()]
    if "-" in stem:
        return [part.strip() for part in stem.split("-") if part.strip()]
    return [part.strip() for part in stem.split() if part.strip()]


def _find_parallel_keys(folded: dict[str, dict], total_files: int) -> set[str]:
    keys = list(folded.keys())
    parallel: set[str] = set()
    for i, key1 in enumerate(keys):
        suffixes1 = folded[key1]["suffixes"]
        if not suffixes1:
            continue
        for key2 in keys[i + 1:]:
            suffixes2 = folded[key2]["suffixes"]
            if not suffixes2:
                continue
            shared = len(suffixes1 & suffixes2)
            min_len = min(len(suffixes1), len(suffixes2))
            max_len = max(len(suffixes1), len(suffixes2))
            if (
                (shared >= 3 and shared >= max(3, int(min_len * 0.3)) and min_len >= int(max_len * 0.2))
                or (shared >= 1 and total_files <= 20 and max_len <= 5)
            ):
                parallel.add(key1)
                parallel.add(key2)

    if parallel:
        max_sfx = max(len(folded[key]["suffixes"]) for key in parallel)
        if max_sfx >= 8:
            anchor_key = max(parallel, key=lambda key: (len(folded[key]["suffixes"]), len(folded[key]["items"])))
            anchor_s = folded[anchor_key]["suffixes"]
            parallel = {
                key for key in parallel
                if key == anchor_key or (
                    len(folded[key]["suffixes"] & anchor_s) >= max(3, int(min(len(folded[key]["suffixes"]), len(anchor_s)) * 0.25))
                    and len(folded[key]["suffixes"]) >= max(3, int(len(anchor_s) * 0.2))
                )
            }
    return parallel if len(parallel) >= 2 else set()


def _bucket_mode_metrics(axis_kind: str, folded: dict[str, dict], parallel: set[str]) -> dict:
    covered = sum(len(folded[key]["items"]) for key in parallel)
    vocab_sizes = [len(folded[key]["suffixes"]) for key in parallel]
    median_vocab = float(statistics.median(vocab_sizes)) if vocab_sizes else 0.0
    return {
        "axis_kind": axis_kind,
        "folded": folded,
        "parallel": parallel,
        "group_count": len(parallel),
        "covered_files": covered,
        "median_vocab": median_vocab,
    }


def _build_prefix_mode_buckets(
    stems: list[tuple[int, str, str]],
    primary_delim: str,
    total_files: int,
) -> dict:
    by_prefix: dict[str, dict] = {}
    for idx, name, stem in stems:
        parts = _split_asset_tokens(stem, primary_delim)
        if len(parts) >= 2:
            prefix_display = primary_delim.join(parts[:-1])
            prefix_key = normalize_image_hint_key(prefix_display)
            suffix_raw = parts[-1]
            suffix_key = normalize_image_hint_key(suffix_raw)
        else:
            prefix_display = stem
            prefix_key = normalize_image_hint_key(stem)
            suffix_raw = ""
            suffix_key = ""
        if not prefix_key:
            prefix_display = stem
            prefix_key = stem.casefold()
        bucket = by_prefix.setdefault(prefix_key, {
            "key": prefix_key,
            "display": prefix_display,
            "items": [],
            "suffixes": set(),
            "axis_kind": "prefix",
            "variant_token": "",
            "parent_key": "",
            "is_numeric_variant": False,
        })
        bucket["items"].append((idx, name, suffix_key))
        if suffix_key and not suffix_key.isdigit():
            bucket["suffixes"].add(suffix_key)

    folded = {
        key: {
            "key": value["key"],
            "display": value["display"],
            "items": list(value["items"]),
            "suffixes": set(value["suffixes"]),
            "axis_kind": "prefix",
            "variant_token": "",
            "parent_key": "",
            "is_numeric_variant": False,
        }
        for key, value in by_prefix.items()
    }

    changed = True
    while changed:
        changed = False
        for key in sorted(list(folded.keys()), key=lambda k: (-k.count("_"), -len(k))):
            if key not in folded:
                continue
            parts = key.split("_")
            ancestor = None
            for cut in range(len(parts) - 1, 0, -1):
                candidate = "_".join(parts[:cut])
                if candidate in folded:
                    ancestor = candidate
                    break
            if ancestor is None:
                continue
            child_s = folded[key]["suffixes"]
            anc_s = folded[ancestor]["suffixes"]
            shared = len(child_s & anc_s)
            is_parallel_with_ancestor = (
                (shared >= max(3, int(len(anc_s) * 0.25)) and len(child_s) >= max(3, int(len(anc_s) * 0.25)))
                or (shared >= 1 and len(anc_s) <= 5 and len(child_s) <= 5)
            )
            if (
                not is_parallel_with_ancestor
                and len(anc_s) >= len(child_s)
                and len(folded[ancestor]["items"]) >= len(folded[key]["items"])
            ):
                anc_len = len(ancestor.split("_"))
                extra_prefix = "_".join(parts[anc_len:])
                for item_idx, item_name, item_rem in folded[key]["items"]:
                    merged_rem = f"{extra_prefix}_{item_rem}" if item_rem else extra_prefix
                    folded[ancestor]["items"].append((item_idx, item_name, merged_rem))
                del folded[key]
                changed = True

    parallel = _find_parallel_keys(folded, total_files)
    return _bucket_mode_metrics("prefix", folded, parallel)


def _find_constant_edge_token(tokenized: list[tuple[int, str, list[str]]], index: int) -> str:
    counts: dict[str, int] = {}
    multi_count = 0
    for _idx, _name, parts in tokenized:
        if len(parts) < 2:
            continue
        tok = normalize_image_hint_key(parts[index])
        if not tok:
            continue
        multi_count += 1
        counts[tok] = counts.get(tok, 0) + 1
    if not counts or multi_count < 2:
        return ""
    best_tok, best_cnt = max(counts.items(), key=lambda item: item[1])
    return best_tok if best_cnt >= multi_count * 0.75 else ""


def _build_last_slot_mode_buckets(
    tokenized: list[tuple[int, str, list[str]]],
    total_files: int,
    const_prefix: str,
) -> dict | None:
    min_parts = 3 if const_prefix else 2
    by_slot: dict[str, dict] = {}
    for idx, name, parts in tokenized:
        if len(parts) < min_parts:
            continue
        if const_prefix and normalize_image_hint_key(parts[0]) != const_prefix:
            continue
        last_key = normalize_image_hint_key(parts[-1])
        if not last_key:
            continue
        rem_parts = parts[1:-1] if const_prefix else parts[:-1]
        remainder = normalize_image_hint_key("_".join(rem_parts))
        if not remainder:
            continue
        group_key = f"{const_prefix}_*_{last_key}" if const_prefix else f"*_{last_key}"
        bucket = by_slot.setdefault(group_key, {
            "key": group_key,
            "display": group_key,
            "items": [],
            "suffixes": set(),
            "axis_kind": "suffix_slot",
            "variant_token": last_key,
            "parent_key": "",
            "is_numeric_variant": last_key.isdigit(),
        })
        bucket["items"].append((idx, name, remainder))
        bucket["suffixes"].add(remainder)
    if len(by_slot) < 2:
        return None
    parallel = _find_parallel_keys(by_slot, total_files)
    if not parallel:
        return None
    return _bucket_mode_metrics("suffix_slot", by_slot, parallel)


def _build_first_slot_mode_buckets(
    tokenized: list[tuple[int, str, list[str]]],
    total_files: int,
    const_prefix: str,
    const_suffix: str,
) -> dict | None:
    if not const_suffix or const_prefix:
        return None
    by_slot: dict[str, dict] = {}
    for idx, name, parts in tokenized:
        if len(parts) < 3:
            continue
        if normalize_image_hint_key(parts[-1]) != const_suffix:
            continue
        first_key = normalize_image_hint_key(parts[0])
        if not first_key:
            continue
        remainder = normalize_image_hint_key("_".join(parts[1:-1]))
        if not remainder:
            continue
        group_key = f"{first_key}_*_{const_suffix}"
        bucket = by_slot.setdefault(group_key, {
            "key": group_key,
            "display": group_key,
            "items": [],
            "suffixes": set(),
            "axis_kind": "first_slot",
            "variant_token": first_key,
            "parent_key": "",
            "is_numeric_variant": first_key.isdigit(),
        })
        bucket["items"].append((idx, name, remainder))
        bucket["suffixes"].add(remainder)
    if len(by_slot) < 2:
        return None
    parallel = _find_parallel_keys(by_slot, total_files)
    if not parallel:
        return None
    return _bucket_mode_metrics("first_slot", by_slot, parallel)


def _select_outer_axis_mode(prefix_mode: dict, alternate_modes: list[dict]) -> dict:
    filtered_alts = [mode for mode in alternate_modes if mode and len(mode["parallel"]) >= 2 and mode["median_vocab"] >= 2]
    valid = [mode for mode in [prefix_mode, *filtered_alts] if mode and len(mode["parallel"]) >= 2]
    if not valid:
        return prefix_mode
    if len(valid) == 1:
        return valid[0]

    within_limit = [mode for mode in valid if mode["group_count"] <= MAX_VISUAL_CARDS]
    pool = within_limit if within_limit else valid
    if len(pool) == 1:
        return pool[0]

    max_covered = max(mode["covered_files"] for mode in pool)
    coverage_top = [mode for mode in pool if mode["covered_files"] * 1.2 >= max_covered]
    if len(coverage_top) == 1:
        return coverage_top[0]

    best_vocab = max(mode["median_vocab"] for mode in coverage_top)
    vocab_top = [mode for mode in coverage_top if mode["median_vocab"] * 1.15 >= best_vocab]
    if prefix_mode in vocab_top:
        return prefix_mode
    return max(vocab_top, key=lambda mode: (mode["median_vocab"], mode["covered_files"], -mode["group_count"]))


def _check_parallel_sub_buckets(buckets: dict[str, dict]) -> bool:
    if not (2 <= len(buckets) <= _GENERIC_AXIS_LIMIT):
        return False
    keys = list(buckets.keys())
    max_len = max(len(buckets[k]["bases"]) for k in keys)
    if max_len < 3:
        return False
    for i, k1 in enumerate(keys):
        b1 = buckets[k1]["bases"]
        if len(b1) < 3:
            continue
        for k2 in keys[i + 1:]:
            b2 = buckets[k2]["bases"]
            if len(b2) < 3:
                continue
            shared = len(b1 & b2)
            min_len = min(len(b1), len(b2))
            pair_max = max(len(b1), len(b2))
            if shared >= max(3, int(min_len * 0.4)) and min_len >= max(3, int(pair_max * 0.25)):
                return True
    return False


def _split_sub_axis_groups(
    entry: dict,
    *,
    is_parallel_state: bool,
    extra_suffixes: list[str],
) -> list[dict] | None:
    items = entry.get("items") or []
    if len(items) < 6:
        return None
    parent_key = str(entry["key"])
    parent_display = str(entry["display"])
    outer_axis = str(entry.get("axis_kind") or "prefix")

    # Sub-check 1: un-delimited trailing digit affix (e.g., angry / angry1 / angry2).
    digit_buckets: dict[str, dict] = {}
    for idx, name, rem in items:
        rem_norm = str(rem or "").strip("_")
        if not rem_norm:
            continue
        match = _TRAILING_DIGITS_RE.match(rem_norm)
        if match and match.group(1) and not match.group(1)[-1].isdigit() and len(match.group(1).rstrip("_")) >= 2:
            base = match.group(1).rstrip("_")
            sfx = match.group(2)
        else:
            base = rem_norm
            sfx = ""
        bucket = digit_buckets.setdefault(sfx, {"items": [], "bases": set()})
        bucket["items"].append((idx, name, base))
        bucket["bases"].add(base)

    if _check_parallel_sub_buckets(digit_buckets):
        out: list[dict] = []
        for sfx in sorted(digit_buckets.keys(), key=lambda s: (0 if s == "" else 1, int(s) if s.isdigit() else 999, s)):
            b = digit_buckets[sfx]
            if not b["items"]:
                continue
            sub_key = parent_key if sfx == "" else f"{parent_key}_*{sfx}"
            sub_display = parent_display if sfx == "" else f"{parent_key}_*{sfx}"
            out.append({
                "key": sub_key,
                "display": sub_display,
                "items": b["items"],
                "suffixes": b["bases"],
                "axis_kind": "trailing_affix",
                "variant_token": sfx,
                "parent_key": parent_key,
                "is_numeric_variant": True,
                "is_parallel_state": True,
            })
        return out

    # Sub-check 2: delimited trailing token inside a Prefix Mode group (e.g., uniform_angry_summer / _winter).
    if outer_axis == "prefix":
        token_buckets: dict[str, dict] = {}
        for idx, name, rem in items:
            rem_norm = str(rem or "").strip("_")
            if "_" not in rem_norm:
                continue
            base, sub_tok = rem_norm.rsplit("_", 1)
            if not base or not sub_tok:
                continue
            bucket = token_buckets.setdefault(sub_tok, {"items": [], "bases": set()})
            bucket["items"].append((idx, name, base))
            bucket["bases"].add(base)
        if _check_parallel_sub_buckets(token_buckets):
            covered_count = sum(len(b["items"]) for b in token_buckets.values())
            if covered_count >= int(len(items) * 0.6):
                out = []
                for sub_tok in sorted(token_buckets.keys()):
                    b = token_buckets[sub_tok]
                    sub_key = f"{parent_key}_*_{sub_tok}"
                    out.append({
                        "key": sub_key,
                        "display": sub_key,
                        "items": b["items"],
                        "suffixes": b["bases"],
                        "axis_kind": "suffix_slot",
                        "variant_token": sub_tok,
                        "parent_key": parent_key,
                        "is_numeric_variant": sub_tok.isdigit(),
                        "is_parallel_state": True,
                    })
                # Keep any non-matching remainder items on the parent group only if significant.
                covered_indexes = {idx for b in token_buckets.values() for idx, _n, _r in b["items"]}
                leftovers = [(idx, name, rem) for idx, name, rem in items if idx not in covered_indexes]
                if leftovers:
                    out.append({
                        "key": parent_key,
                        "display": parent_display,
                        "items": leftovers,
                        "suffixes": {rem for _idx, _name, rem in leftovers if rem},
                        "axis_kind": outer_axis,
                        "variant_token": "",
                        "parent_key": parent_key,
                        "is_numeric_variant": False,
                        "is_parallel_state": is_parallel_state,
                    })
                return out

    # Sub-check 3: script-derived non-digit un-delimited suffixes (only when base overlaps another bucket).
    if extra_suffixes:
        ordered_sfx = sorted(
            {s.casefold() for s in extra_suffixes if s and not s.isdigit()},
            key=lambda s: (-len(s), s),
        )
        if ordered_sfx:
            raw_rem_set = {str(rem or "").strip("_") for _idx, _name, rem in items if str(rem or "").strip("_")}
            sfx_buckets: dict[str, dict] = {}
            for idx, name, rem in items:
                rem_norm = str(rem or "").strip("_")
                if not rem_norm:
                    continue
                matched_sfx = ""
                matched_base = rem_norm
                for sfx in ordered_sfx:
                    if rem_norm.endswith(sfx) and len(rem_norm) > len(sfx) + 1:
                        cand_base = rem_norm[:-len(sfx)].rstrip("_")
                        if len(cand_base) >= 2 and cand_base in raw_rem_set:
                            matched_sfx = sfx
                            matched_base = cand_base
                            break
                bucket = sfx_buckets.setdefault(matched_sfx, {"items": [], "bases": set()})
                bucket["items"].append((idx, name, matched_base))
                bucket["bases"].add(matched_base)
            if _check_parallel_sub_buckets(sfx_buckets):
                out = []
                for sfx in sorted(sfx_buckets.keys(), key=lambda s: (0 if s == "" else 1, s)):
                    b = sfx_buckets[sfx]
                    sub_key = parent_key if sfx == "" else f"{parent_key}_*{sfx}"
                    out.append({
                        "key": sub_key,
                        "display": parent_display if sfx == "" else sub_key,
                        "items": b["items"],
                        "suffixes": b["bases"],
                        "axis_kind": "trailing_affix",
                        "variant_token": sfx,
                        "parent_key": parent_key,
                        "is_numeric_variant": False,
                        "is_parallel_state": True,
                    })
                return out

    return None


def summarize_parallel_asset_sets(
    filenames,
    *,
    file_indexes=None,
    max_groups: int = 60,
    max_samples: int = 40,
    extra_suffixes=None,
) -> dict:
    """Detect recurring parallel emotion/expression sets regardless of filename slot order."""
    from modes.bot_auto_batch import image_stem

    filename_list = list(filenames or ())
    if not filename_list:
        return {
            "total_count": 0,
            "state_groups": [],
            "other_groups": [],
            "groups": [],
            "naming_axes": [],
            "sample_filenames": [],
        }
    if file_indexes is None:
        index_list = list(range(len(filename_list)))
    else:
        index_list = list(file_indexes)
        if len(index_list) != len(filename_list):
            raise ValueError("file_indexes length must match filenames length.")

    stems: list[tuple[int, str, str]] = []
    for idx, raw_name in zip(index_list, filename_list):
        name = str(raw_name)
        stem = image_stem(name).strip(" _-.") or name
        stems.append((idx, name, stem))

    total_files = len(filename_list)
    primary_delim = _detect_primary_delim([stem for _, _, stem in stems])
    tokenized = [(idx, name, _split_asset_tokens(stem, primary_delim)) for idx, name, stem in stems]
    const_prefix = _find_constant_edge_token(tokenized, 0)
    const_suffix = _find_constant_edge_token(tokenized, -1)

    prefix_mode = _build_prefix_mode_buckets(stems, primary_delim, total_files)
    alternate_modes: list[dict] = []
    last_slot_mode = _build_last_slot_mode_buckets(tokenized, total_files, const_prefix)
    if last_slot_mode is not None:
        alternate_modes.append(last_slot_mode)
    first_slot_mode = _build_first_slot_mode_buckets(tokenized, total_files, const_prefix, const_suffix)
    if first_slot_mode is not None:
        alternate_modes.append(first_slot_mode)

    chosen_mode = _select_outer_axis_mode(prefix_mode, alternate_modes)
    folded = chosen_mode["folded"]
    parallel = chosen_mode["parallel"]
    clean_extra_suffixes = [
        str(sfx).strip() for sfx in (extra_suffixes or ())
        if isinstance(sfx, str) and str(sfx).strip()
    ]

    def _build_group(entry: dict, *, is_parallel_state: bool) -> dict:
        items_sorted = sorted(entry["items"], key=lambda item: item[0])
        names = [item[1] for item in items_sorted]
        group = {
            "key": entry["key"],
            "label": entry["display"],
            "count": len(items_sorted),
            "emotion_count": len(entry["suffixes"]),
            "samples": names[:4],
            "filenames": names,
            "indexes": [item[0] for item in items_sorted],
            "is_parallel_state": is_parallel_state,
            "axis_kind": entry.get("axis_kind") or "prefix",
            "variant_token": entry.get("variant_token") or "",
            "parent_key": entry.get("parent_key") or "",
            "is_numeric_variant": bool(entry.get("is_numeric_variant")),
        }
        return group

    raw_state_groups: list[dict] = []
    raw_other_groups: list[dict] = []
    outer_values: list[str] = []
    inner_axes: dict[str, dict] = {}
    for key, entry in folded.items():
        is_parallel = key in parallel
        if is_parallel:
            outer_values.append(str(entry.get("variant_token") or entry["key"]))
        split_children = _split_sub_axis_groups(
            entry,
            is_parallel_state=is_parallel,
            extra_suffixes=clean_extra_suffixes,
        )
        if split_children is not None:
            for child in split_children:
                child_is_parallel = bool(child.get("is_parallel_state"))
                built = _build_group(child, is_parallel_state=child_is_parallel)
                if child_is_parallel:
                    raw_state_groups.append(built)
                else:
                    raw_other_groups.append(built)
                if child.get("axis_kind") != entry.get("axis_kind"):
                    axis_rec = inner_axes.setdefault(
                        str(child.get("axis_kind")),
                        {"axis_kind": str(child.get("axis_kind")), "parent_keys": [], "values": []},
                    )
                    pkey = str(child.get("parent_key") or "")
                    if pkey and pkey not in axis_rec["parent_keys"]:
                        axis_rec["parent_keys"].append(pkey)
                    vtok = str(child.get("variant_token") or "")
                    if vtok not in axis_rec["values"]:
                        axis_rec["values"].append(vtok)
        else:
            built = _build_group(entry, is_parallel_state=is_parallel)
            if is_parallel:
                raw_state_groups.append(built)
            else:
                raw_other_groups.append(built)

    state_groups = sorted(raw_state_groups, key=lambda group: (-group["count"], group["key"]))
    other_groups = sorted(raw_other_groups, key=lambda group: (-group["count"], group["key"]))
    naming_axes: list[dict] = []
    if outer_values:
        naming_axes.append({
            "axis_kind": chosen_mode["axis_kind"],
            "values": sorted(dict.fromkeys(outer_values)),
        })
    for axis_rec in inner_axes.values():
        naming_axes.append({
            "axis_kind": axis_rec["axis_kind"],
            "parent_keys": sorted(axis_rec["parent_keys"]),
            "values": sorted(axis_rec["values"], key=lambda v: (0 if v == "" else 1, int(v) if v.isdigit() else 999, v)),
        })

    if max_groups and max_groups > 0:
        state_out = state_groups[:max_groups]
        other_out = other_groups[:max(0, max_groups - len(state_out))]
        groups_out = [*state_out, *other_out]
    else:
        state_out = state_groups
        other_out = other_groups
        groups_out = [*state_groups, *other_groups]

    sample_limit = max(0, int(max_samples)) if max_samples is not None else 40
    return {
        "total_count": total_files,
        "state_groups": state_out,
        "other_groups": other_out,
        "groups": groups_out,
        "naming_axes": naming_axes,
        "sample_filenames": [str(name) for name in filename_list[:sample_limit]] if sample_limit else [],
    }


def summarize_character_image_groups(
    directory: Path,
    *,
    exclude_patterns=(),
    max_groups: int = 60,
    max_samples: int = 40,
    extra_suffixes=None,
) -> dict:
    """Cluster a character folder's images by recurring parallel emotion axis."""
    from modes.bot_auto_batch import IMAGE_EXTENSIONS, _is_excluded_stem, image_stem

    resolved_dir = directory.resolve()
    filenames: list[str] = []
    if resolved_dir.is_dir():
        with os.scandir(resolved_dir) as scan:
            entries = sorted(scan, key=lambda entry: entry.name.casefold())
        for entry in entries:
            name = entry.name
            if name.startswith("_") or os.path.splitext(name)[1].lower() not in IMAGE_EXTENSIONS:
                continue
            stem = image_stem(name)
            if exclude_patterns and _is_excluded_stem(stem, exclude_patterns):
                continue
            if entry.is_symlink():
                path = Path(entry.path)
                if not path.is_file() or path.resolve().parent != resolved_dir:
                    continue
            elif not entry.is_file(follow_symlinks=False):
                continue
            filenames.append(name)

    return summarize_parallel_asset_sets(
        filenames,
        max_groups=max_groups,
        max_samples=max_samples,
        extra_suffixes=extra_suffixes,
    )


def build_profile_split_messages(
    *,
    character: str,
    existing_cards: list[dict],
    folder_summary: dict,
    asset_output_instruction: str,
    lore_text: str,
    activation_keys: list[dict],
    split_mode: str,
    output_language: str,
    allowed_gender_tags: tuple[str, ...],
    asset_script_rules: str = "",
) -> list[dict]:
    """Build system/user messages for proposing a character's visual profile split."""
    mode = normalize_split_mode(split_mode)
    lang = "en" if output_language == "en" else "ko"
    system_message = PROMPT_PATH.read_text(encoding="utf-8")
    existing_payload = [
        {
            "id": str(card.get("id") or ""),
            "label": str(card.get("label") or ""),
            "aliases": list(card.get("aliases") or []),
            "selection_guide": str(card.get("selection_guide") or ""),
            "gender_tag": str(card.get("gender_tag") or "1girl"),
            "rep_images": list(card.get("rep_images") or []),
            "image_match_hints": list(card.get("image_match_hints") or []),
        }
        for card in existing_cards
    ]
    recurring_sets_payload = []
    for group in (folder_summary.get("state_groups") or []):
        item = {
            "key": str(group.get("key") or ""),
            "label": str(group.get("label") or group.get("key") or ""),
            "count": int(group.get("count") or 0),
            "emotion_count": int(group.get("emotion_count") or 0),
            "samples": list(group.get("samples") or [])[:4],
        }
        axis_kind = str(group.get("axis_kind") or "")
        if axis_kind and axis_kind != "prefix":
            item["axis_kind"] = axis_kind
        if group.get("variant_token") != "" and group.get("variant_token") is not None:
            item["variant_token"] = str(group.get("variant_token"))
        if group.get("parent_key"):
            item["parent_key"] = str(group.get("parent_key"))
        if group.get("is_numeric_variant"):
            item["is_numeric_variant"] = True
        recurring_sets_payload.append(item)
    folder_payload = {
        "total_count": int(folder_summary.get("total_count") or 0),
        "recurring_emotion_sets": recurring_sets_payload,
        "other_groups": [
            {
                "key": str(group.get("key") or ""),
                "label": str(group.get("label") or group.get("key") or ""),
                "count": int(group.get("count") or 0),
                "samples": list(group.get("samples") or [])[:4],
            }
            for group in (folder_summary.get("other_groups") or [])[:20]
        ],
        "groups": [
            {
                "key": str(group.get("key") or ""),
                "count": int(group.get("count") or 0),
                "samples": list(group.get("samples") or [])[:4],
            }
            for group in (folder_summary.get("groups") or [])[:60]
        ],
        "sample_filenames": list(folder_summary.get("sample_filenames") or [])[:40],
    }
    if folder_summary.get("naming_axes"):
        folder_payload["naming_axes"] = list(folder_summary["naming_axes"])
    user_payload = {
        "character": character,
        "split_mode": mode,
        "output_language": lang,
        "max_profiles": MAX_VISUAL_CARDS,
        "existing_profiles": existing_payload,
        "folder_images": folder_payload,
        "asset_output_instruction": str(asset_output_instruction or "").strip() or "(none)",
        "character_lore": str(lore_text or "").strip() or "(no imported lorebook for this character)",
        "author_activation_keys": activation_keys,
        "allowed_gender_tags": list(allowed_gender_tags),
    }
    clean_script_rules = str(asset_script_rules or "").strip()
    if clean_script_rules:
        user_payload["asset_script_rules"] = clean_script_rules
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def fill_empty_profile_aliases(profiles: list[dict], character_aliases: list[str]) -> list[dict]:
    """Fill empty profile alias lists with shared personal aliases without leaking form-only titles."""
    clean_char_aliases = _clean_string_list(character_aliases, max_items=32, max_len=160)
    if not profiles or not clean_char_aliases:
        return profiles
    if all(isinstance(profile, dict) and _clean_string_list(profile.get("aliases"), max_items=32, max_len=160) for profile in profiles):
        return profiles

    claimed_by_nonempty: set[str] = set()
    freq: dict[str, int] = {}
    for profile in profiles:
        if not isinstance(profile, dict):
            continue
        cleaned = _clean_string_list(profile.get("aliases"), max_items=32, max_len=160)
        for alias in cleaned:
            folded = alias.casefold()
            claimed_by_nonempty.add(folded)
            freq[folded] = freq.get(folded, 0) + 1

    unclaimed_shared = [alias for alias in clean_char_aliases if alias.casefold() not in claimed_by_nonempty]
    if unclaimed_shared:
        fallback = unclaimed_shared
    else:
        shared_multi = [alias for alias in clean_char_aliases if freq.get(alias.casefold(), 0) >= 2]
        if shared_multi:
            fallback = shared_multi
        else:
            first_aliases = _clean_string_list(profiles[0].get("aliases") if isinstance(profiles[0], dict) else None, max_items=32, max_len=160)
            fallback = first_aliases or list(clean_char_aliases)

    for profile in profiles:
        if not isinstance(profile, dict):
            continue
        if not _clean_string_list(profile.get("aliases"), max_items=32, max_len=160):
            profile["aliases"] = list(fallback)
    return profiles


def normalize_profile_split_result(
    parsed,
    *,
    existing_cards: list[dict],
    allowed_gender_tags: tuple[str, ...],
) -> tuple[dict | None, str]:
    """Validate and normalize a proposed profile split against existing cards."""
    if parsed is None:
        return None, "LLM 응답의 JSON 문법이 올바르지 않거나 응답이 비어 있습니다."
    if not isinstance(parsed, dict):
        return None, "LLM 응답의 최상위 값은 JSON 객체여야 합니다."
    raw_profiles = parsed.get("profiles")
    if not isinstance(raw_profiles, list) or not raw_profiles:
        return None, "profiles 배열이 비어 있거나 없습니다."
    if len(raw_profiles) > MAX_VISUAL_CARDS:
        return None, f"프로필 수는 최대 {MAX_VISUAL_CARDS}개까지 제안할 수 있습니다."
    if not existing_cards:
        return None, "기존 기본 프로필이 없습니다."

    primary_id = str(existing_cards[0].get("id") or "")
    primary_gender = str(existing_cards[0].get("gender_tag") or "1girl").strip() or "1girl"
    secondary_by_id = {
        str(card.get("id") or ""): card
        for card in existing_cards[1:]
        if str(card.get("id") or "").strip()
    }
    allowed_by_cf = {tag.casefold(): tag for tag in allowed_gender_tags}
    used_secondary_ids: set[str] = set()

    normalized_profiles: list[dict] = []
    for index, raw in enumerate(raw_profiles):
        if not isinstance(raw, dict):
            return None, f"profiles[{index}]는 object여야 합니다."
        if index == 0:
            existing_id: str | None = primary_id
            fallback_gender = primary_gender
        else:
            raw_existing_id = str(raw.get("existing_id") or "").strip()
            if raw_existing_id in secondary_by_id and raw_existing_id not in used_secondary_ids:
                existing_id = raw_existing_id
                used_secondary_ids.add(raw_existing_id)
                fallback_gender = str(secondary_by_id[raw_existing_id].get("gender_tag") or primary_gender).strip() or primary_gender
            else:
                existing_id = None
                fallback_gender = primary_gender

        label = str(raw.get("label") or "").strip()[:80] or f"카드 {index + 1}"
        selection_guide = str(raw.get("selection_guide") or "").strip()[:4000]
        if not selection_guide:
            return None, f"profiles[{index}].selection_guide가 비어 있습니다."
        raw_gender = str(raw.get("gender_tag") or "").strip()
        gender_tag = allowed_by_cf.get(raw_gender.casefold(), fallback_gender)
        aliases = _clean_string_list(raw.get("aliases"), max_items=32, max_len=160)
        image_match_hints = _clean_string_list(
            raw.get("image_match_hints"),
            max_items=32,
            max_len=120,
            normalize_fn=normalize_image_hint_key,
        )
        evidence = str(raw.get("evidence") or "").strip()[:1000]
        normalized_profiles.append({
            "existing_id": existing_id,
            "label": label,
            "gender_tag": gender_tag,
            "aliases": aliases,
            "image_match_hints": image_match_hints,
            "selection_guide": selection_guide,
            "evidence": evidence,
        })

    existing_char_aliases: list[str] = []
    for card in existing_cards:
        if isinstance(card, dict):
            existing_char_aliases.extend(card.get("aliases") or ())
    for profile in normalized_profiles:
        existing_char_aliases.extend(profile.get("aliases") or ())
    fill_empty_profile_aliases(normalized_profiles, existing_char_aliases)

    confidence = str(parsed.get("confidence") or "medium").strip().lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "medium"
    return {"profiles": normalized_profiles, "confidence": confidence}, ""


def _new_card_id(used_ids: set[str]) -> str:
    while True:
        candidate = f"card_{uuid.uuid4().hex[:12]}"
        if candidate not in used_ids:
            used_ids.add(candidate)
            return candidate


def apply_profile_split_to_cards(
    existing_cards: list[dict],
    proposed_profiles: list[dict],
    *,
    remove_unlisted: bool = False,
) -> tuple[list[dict], dict]:
    """Apply validated split proposals onto existing cards without losing render/rep fields."""
    if not existing_cards:
        raise ValueError("기존 기본 프로필이 없습니다.")
    if not proposed_profiles:
        raise ValueError("적용할 프로필 목록이 비어 있습니다.")

    primary_source = deepcopy(existing_cards[0])
    secondary_sources = {
        str(card.get("id") or ""): deepcopy(card)
        for card in existing_cards[1:]
        if str(card.get("id") or "").strip()
    }
    used_ids = {str(card.get("id") or "") for card in existing_cards if str(card.get("id") or "").strip()}
    referenced_secondary_ids: set[str] = set()

    result_cards: list[dict] = []
    updated_count = 0
    added_count = 0

    for index, item in enumerate(proposed_profiles):
        if index == 0:
            card = primary_source
            updated_count += 1
        else:
            existing_id = str(item.get("existing_id") or "").strip()
            if existing_id in secondary_sources and existing_id not in referenced_secondary_ids:
                card = secondary_sources[existing_id]
                referenced_secondary_ids.add(existing_id)
                updated_count += 1
            else:
                card = {
                    "id": _new_card_id(used_ids),
                    "label": "",
                    "selection_guide": "",
                    "visual_context": "",
                    "aliases": [],
                    "appearance": [],
                    "default_outfit": [],
                    "absolute_tags": "",
                    "character_negative": "",
                    "eye_prompt": "",
                    "eye_tags": "",
                    "face_loras": [],
                    "face_tags": "",
                    "gender_tag": str(primary_source.get("gender_tag") or "1girl"),
                    "image_name_tag": "",
                    "loras": [],
                    "rep_images": [],
                    "use_image_name_tag": False,
                    "use_profile_embedding": True,
                }
                added_count += 1

        card["label"] = str(item.get("label") or card.get("label") or f"카드 {index + 1}").strip()[:80]
        card["selection_guide"] = str(item.get("selection_guide") or "").strip()[:4000]
        card["aliases"] = _clean_string_list(item.get("aliases"), max_items=32, max_len=160)
        if item.get("gender_tag"):
            card["gender_tag"] = str(item["gender_tag"]).strip()
        hints = _clean_string_list(
            item.get("image_match_hints"),
            max_items=32,
            max_len=120,
            normalize_fn=normalize_image_hint_key,
        )
        if hints:
            card["image_match_hints"] = hints
        else:
            card.pop("image_match_hints", None)
        result_cards.append(card)

    removed_count = 0
    for card in existing_cards[1:]:
        card_id = str(card.get("id") or "")
        if card_id in referenced_secondary_ids:
            continue
        if remove_unlisted:
            removed_count += 1
        else:
            result_cards.append(deepcopy(card))

    if len(result_cards) > MAX_VISUAL_CARDS:
        raise ValueError(
            f"적용 후 프로필 수가 최대 {MAX_VISUAL_CARDS}개를 초과합니다({len(result_cards)}개). "
            "일부 프로필을 줄이거나 미포함 보조 프로필 정리를 선택하세요."
        )

    return result_cards, {
        "updated": updated_count,
        "added": added_count,
        "removed": removed_count,
    }
