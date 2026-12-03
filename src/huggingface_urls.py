"""Shared Hugging Face URL fallback helpers."""

from __future__ import annotations

import re
import urllib.parse

_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def huggingface_main_fallback_url(url: str) -> str | None:
    """Return a ``main``-branch fallback URL for a commit-pinned Hugging Face resolve URL.

    Returns ``None`` when ``url`` is not an HTTPS ``huggingface.co``
    ``/resolve/<40-hex-sha>/...`` URL (including URLs that already target
    ``main`` or another named branch/tag).
    """
    if not isinstance(url, str) or not url:
        return None
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != "huggingface.co":
        return None
    if parsed.username or parsed.password or parsed.port not in (None, 443):
        return None
    segments = parsed.path.split("/")
    if (
        len(segments) >= 7
        and segments[1] in {"datasets", "spaces"}
        and segments[2]
        and segments[3]
        and segments[4] == "resolve"
    ):
        revision_index = 5
    elif (
        len(segments) >= 6
        and segments[1] not in {"", "datasets", "spaces", "api"}
        and segments[2]
        and segments[3] == "resolve"
    ):
        revision_index = 4
    else:
        return None
    if not any(segments[revision_index + 1 :]):
        return None
    if not _COMMIT_SHA_RE.fullmatch(segments[revision_index]):
        return None
    fallback_segments = list(segments)
    fallback_segments[revision_index] = "main"
    return urllib.parse.urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            "/".join(fallback_segments),
            parsed.query,
            parsed.fragment,
        )
    )
