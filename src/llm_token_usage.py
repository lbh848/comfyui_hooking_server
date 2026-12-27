"""Token estimates and history metadata helpers shared by live streams and LLM logs."""
from __future__ import annotations

from collections import deque
import hashlib
import json
import threading
from typing import Iterable

USAGE_HISTORY_FIELDS = (
    "cached_tokens",
    "cached_tokens_estimated",
    "reasoning_tokens",
    "reasoning_chars",
    "reasoning_text",
    "reasoning_tokens_estimated",
    "tokens_estimated",
    "ttft",
)

SYSTEMONE_PREFIX_CACHE_TTL_SECONDS = 300.0
SYSTEMONE_PREFIX_CACHE_MAX_ENTRIES = 8
SYSTEMONE_PREFIX_MIN_MATCH_TOKENS = 64


def systemone_canonical_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def systemone_utf8_token_weight(text: str) -> int:
    if not text:
        return 0
    return (len(text.encode("utf-8")) + 2) // 3


def systemone_image_signature(prepared_images: list[str] | tuple[str, ...] | None) -> str:
    if not prepared_images:
        return ""
    joined = "\0".join(str(img) for img in prepared_images)
    return hashlib.sha256(joined.encode("ascii", errors="ignore")).hexdigest()


def _longest_common_prefix_len(a: str, b: str) -> int:
    if a[:48] != b[:48]:
        return 0
    limit = min(len(a), len(b))
    pos = 48
    block_size = 4096
    while pos < limit:
        end = min(limit, pos + block_size)
        if a[pos:end] != b[pos:end]:
            for idx in range(pos, end):
                if a[idx] != b[idx]:
                    return idx
        pos = end
    return limit


def estimate_systemone_prefix_cached_tokens(
    state_text: str,
    questions_text: str,
    *,
    prompt_tokens: int,
    previous_states: Iterable[str],
    image_count: int = 0,
) -> int:
    if prompt_tokens <= 0 or not state_text:
        return 0
    best_lcp = max(
        (_longest_common_prefix_len(prev, state_text) for prev in previous_states),
        default=0,
    )
    matched_weight = systemone_utf8_token_weight(state_text[:best_lcp])
    if matched_weight < SYSTEMONE_PREFIX_MIN_MATCH_TOKENS:
        return 0
    total_weight = (
        systemone_utf8_token_weight(state_text)
        + systemone_utf8_token_weight(questions_text)
    )
    if total_weight <= 0:
        return 0
    scaled = round(prompt_tokens * matched_weight / total_weight)
    if image_count > 0:
        return max(0, min(prompt_tokens, matched_weight, scaled))
    return max(0, min(prompt_tokens, scaled))


class SystemOnePrefixCacheTracker:
    """Thread-safe bounded sliding window for System One state prefix matching."""

    def __init__(
        self,
        *,
        ttl_seconds: float = SYSTEMONE_PREFIX_CACHE_TTL_SECONDS,
        max_entries: int = SYSTEMONE_PREFIX_CACHE_MAX_ENTRIES,
    ) -> None:
        self.ttl_seconds = float(ttl_seconds)
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._buckets: dict[tuple, deque[tuple[float, str, str]]] = {}

    def _prune(self, bucket: deque[tuple[float, str, str]], now: float) -> None:
        kept = [
            entry
            for entry in bucket
            if not (now - entry[0] > self.ttl_seconds or entry[0] > now)
        ]
        if len(kept) != len(bucket):
            bucket.clear()
            bucket.extend(kept)

    def _record(
        self,
        bucket: deque[tuple[float, str, str]],
        state_text: str,
        now: float,
        image_signature: str,
    ) -> None:
        if not state_text:
            return
        deduped = [
            entry
            for entry in bucket
            if not (entry[1] == state_text and entry[2] == image_signature)
        ]
        bucket.clear()
        bucket.extend(deduped)
        bucket.append((now, state_text, image_signature))
        while len(bucket) > self.max_entries:
            bucket.popleft()

    def record_only(
        self,
        scope_key: tuple,
        *,
        state: object,
        now: float,
        image_signature: str = "",
    ) -> None:
        state_text = systemone_canonical_text(state)
        with self._lock:
            bucket = self._buckets.setdefault(scope_key, deque())
            self._prune(bucket, now)
            self._record(bucket, state_text, now, image_signature)

    def estimate_and_record(
        self,
        scope_key: tuple,
        *,
        state: object,
        questions: object,
        prompt_tokens: int,
        now: float,
        image_signature: str = "",
        image_count: int = 0,
    ) -> int:
        state_text = systemone_canonical_text(state)
        questions_text = systemone_canonical_text(questions)
        with self._lock:
            bucket = self._buckets.setdefault(scope_key, deque())
            self._prune(bucket, now)
            previous_states = [
                entry[1] for entry in bucket if entry[2] == image_signature
            ]
            estimated = estimate_systemone_prefix_cached_tokens(
                state_text,
                questions_text,
                prompt_tokens=prompt_tokens,
                previous_states=previous_states,
                image_count=image_count,
            )
            self._record(bucket, state_text, now, image_signature)
            return estimated


def extract_systemone_input_parts(record: dict) -> tuple[str, str, int, bool]:
    """Extract (state_text, questions_text, image_count, can_backfill) from a log record."""
    raw_input = record.get("input") if isinstance(record, dict) else None
    if not isinstance(raw_input, list) or not raw_input:
        return "", "", 0, False
    first = raw_input[0]
    if not isinstance(first, dict):
        return "", "", 0, False
    first_role = str(first.get("role") or "").strip().lower()
    if first_role != "user":
        # Legacy decision_representative.py records put system first and always send images.
        return "", "", 0, False

    raw_first_content = first.get("content")
    if len(raw_input) == 1 and isinstance(raw_first_content, str):
        try:
            parsed = json.loads(raw_first_content)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, dict) and "state" in parsed and "questions" in parsed:
            state_text = systemone_canonical_text(parsed.get("state"))
            questions_text = systemone_canonical_text(parsed.get("questions"))
            try:
                image_count = int(parsed.get("image_count") or record.get("image_count") or 0)
            except (TypeError, ValueError):
                image_count = 0
            return state_text, questions_text, image_count, bool(state_text) and image_count == 0

    state_text = systemone_canonical_text(raw_first_content)
    questions_text = ""
    if len(raw_input) > 1 and isinstance(raw_input[1], dict):
        questions_text = systemone_canonical_text(raw_input[1].get("content"))
    try:
        image_count = int(record.get("image_count") or 0)
    except (TypeError, ValueError):
        image_count = 0
    return state_text, questions_text, image_count, bool(state_text) and image_count == 0


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 3) if text else 0


def usage_history_fields(usage: dict | None) -> dict:
    """Return non-None optional token, reasoning, and timing metadata for logs."""
    if not usage:
        return {}
    return {
        key: usage[key]
        for key in USAGE_HISTORY_FIELDS
        if usage.get(key) is not None
    }


def resolve_usage_summary(
    usage: dict | None,
    raw_text: str,
    fallback_elapsed: float,
) -> tuple[int, float, float]:
    """Resolve (completion_tokens, elapsed, tps) preferring provider usage."""
    source = usage or {}
    raw_completion = source.get("completion_tokens")
    completion_tokens = (
        int(raw_completion) if raw_completion is not None else approx_tokens(raw_text)
    )
    raw_elapsed = source.get("elapsed")
    elapsed = (
        float(raw_elapsed)
        if raw_elapsed is not None and float(raw_elapsed) > 0
        else max(0.0, float(fallback_elapsed or 0.0))
    )
    raw_tps = source.get("tps")
    tps = (
        round(float(raw_tps), 1)
        if raw_tps is not None
        else (round(completion_tokens / elapsed, 1) if elapsed > 0 else 0.0)
    )
    return completion_tokens, round(elapsed, 3), tps


def output_token_stats(
    text: str,
    reasoning_text: str = "",
    *,
    completion_tokens: int | None = None,
    reasoning_tokens: int | None = None,
    reasoning_chars: int = 0,
) -> dict:
    """Completion usage includes reasoning; never add it to an existing total.

    When a provider omits ``reasoning_tokens`` while returning reasoning text
    or character counts, split an existing ``completion_tokens`` total by the
    reasoning/answer character ratio (or estimate from ``reasoning_chars`` when
    only reasoning text is available).
    """
    fields = {}
    answer_text = text or ""
    chars = len(reasoning_text or "") or max(0, int(reasoning_chars or 0))
    if reasoning_tokens is None and chars > 0:
        if completion_tokens is not None:
            total_tokens = max(0, int(completion_tokens))
            answer_chars = len(answer_text)
            if total_tokens == 0:
                reasoning_tokens = 0
            elif answer_chars > 0:
                if total_tokens == 1:
                    reasoning_tokens = 1
                else:
                    estimated = round(total_tokens * chars / (chars + answer_chars))
                    reasoning_tokens = max(1, min(estimated, total_tokens - 1))
            else:
                reasoning_tokens = min(max(1, chars // 3), total_tokens)
        else:
            reasoning_tokens = max(1, chars // 3)
        fields["reasoning_tokens_estimated"] = True
    elif reasoning_tokens is not None:
        fields["reasoning_tokens_estimated"] = False
    if reasoning_tokens is not None:
        fields["reasoning_tokens"] = reasoning_tokens
    fields["tokens_estimated"] = completion_tokens is None
    fields["completion_tokens"] = (
        approx_tokens(answer_text) + (reasoning_tokens or 0)
        if completion_tokens is None else completion_tokens
    )
    return fields
