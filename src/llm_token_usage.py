"""Token estimates and history metadata helpers shared by live streams and LLM logs."""

USAGE_HISTORY_FIELDS = (
    "cached_tokens",
    "reasoning_tokens",
    "reasoning_chars",
    "reasoning_text",
    "reasoning_tokens_estimated",
    "tokens_estimated",
    "ttft",
)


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
