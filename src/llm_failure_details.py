"""Keep provider termination details alongside application validation errors."""
from __future__ import annotations

from collections.abc import Mapping
import re


_UNDECODED_BASE64_VALUE_RE = re.compile(r"^base64:[A-Za-z0-9+/=_-]{4,}", re.IGNORECASE)


def is_undecoded_base64_value(raw: object) -> bool:
    """Return True when a string still carries an undecoded `base64:` payload."""
    if not isinstance(raw, str):
        return False
    return bool(_UNDECODED_BASE64_VALUE_RE.match(raw.strip()))


_NORMAL_FINISH_REASONS = {
    "STOP", "END_TURN", "STOP_SEQUENCE", "TOOL_CALLS", "FUNCTION_CALL",
    "PAUSE_TURN", "FINISH_REASON_UNSPECIFIED",
}
_FINISH_EXPLANATIONS = {
    "SAFETY": "공급자 안전 필터로 응답 생성이 중단되었습니다.",
    "CONTENT_FILTER": "공급자 콘텐츠 필터로 응답 생성이 중단되었습니다.",
    "MAX_TOKENS": "출력 토큰 한도에 도달했습니다.",
    "LENGTH": "출력 토큰 한도에 도달했습니다.",
    "RECITATION": "공급자의 인용·재현 제한으로 응답 생성이 중단되었습니다.",
    "BLOCKLIST": "공급자의 차단 목록에 의해 응답 생성이 중단되었습니다.",
    "PROHIBITED_CONTENT": "공급자가 금지된 콘텐츠로 판단해 응답 생성을 중단했습니다.",
    "SPII": "공급자가 민감한 개인정보로 판단해 응답 생성을 중단했습니다.",
    "MALFORMED_FUNCTION_CALL": "공급자가 잘못된 형식의 함수 호출로 응답을 종료했습니다.",
}


def format_llm_failure(error: str, metadata: Mapping | None = None) -> str:
    """Enrich failures only; repeated formatting leaves the message unchanged."""
    result = str(error or "")
    details = metadata or {}
    diagnostics = []
    reason = str(details.get("finish_reason") or "").strip()
    if reason and reason.upper() not in _NORMAL_FINISH_REASONS:
        label = f"LLM 종료 사유: {reason}"
        if label not in result:
            explanation = _FINISH_EXPLANATIONS.get(reason.upper(), "")
            diagnostics.append(f"{label} · {explanation}" if explanation else label)
    message = str(details.get("finish_message") or "").strip()
    if message and message not in result:
        diagnostics.append(f"공급자 상세: {message}")
    stream_error = str(details.get("error") or "").strip()
    if stream_error and stream_error not in result:
        diagnostics.append(f"통신/스트림 오류: {stream_error}")
    for diagnostic in details.get("response_diagnostics") or []:
        diagnostic = str(diagnostic).strip()
        if diagnostic and diagnostic not in result:
            line = f"응답 처리 상세: {diagnostic}"
            if line not in diagnostics:
                diagnostics.append(line)
    # Put causes ahead of retry policy so the history preview shows them too.
    return "\n".join(filter(None, (*diagnostics, result)))
