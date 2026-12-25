"""Fetch canonical character reference images for secondary-work NPCs.

Queries NamuWiki infobox, Bing web image search, and AniList GraphQL official
portraits concurrently, then selects the clearest upright canonical reference
via the System One decision model.
All network, parsing, and image errors are swallowed so generation never fails.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import difflib
import html
import io
import json
import re
import time
import weakref
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

import aiohttp

from modes import bot_name_tags, decision_representative, illustration_prompt_builders

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NAMUWIKI_BASE_URL = "https://namu.wiki"
BING_IMAGES_URL = "https://www.bing.com/images/async"
ANILIST_GRAPHQL_URL = "https://graphql.anilist.co"
BING_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
NAMUWIKI_MIN_INTERVAL_SEC = 0.6
NAMUWIKI_CONNECT_TIMEOUT_SEC = 3.5
NAMUWIKI_READ_TIMEOUT_SEC = 6.0
NAMUWIKI_COOLDOWN_SEC = 90.0
BING_MIN_INTERVAL_SEC = 0.4
BING_CONNECT_TIMEOUT_SEC = 3.5
BING_READ_TIMEOUT_SEC = 6.0
BING_COOLDOWN_SEC = 60.0
BING_FETCH_THUMB_POOL = 8
CDN_CONNECT_TIMEOUT_SEC = 3.5
CDN_READ_TIMEOUT_SEC = 8.0
ANILIST_TIMEOUT_SEC = 5.0
MAX_IMAGE_SIDE = 768
JPEG_QUALITY = 88
MAX_TOTAL_IMAGES_PER_CALL = 3
MAX_IMAGE_BYTES = 12 * 1024 * 1024
DECISION_MAX_CANDIDATES = 4
IDENTITY_DECISION_MAX_CANDIDATES = 8
IDENTITY_DECISION_MIN_PROB = 0.65
VERIFIED_DECISION_MIN_PROB = 0.30
NAMUWIKI_MAX_CANDIDATES = 3
NARRATIVE_EXCERPT_MAX_CHARS = 1500
DECISION_TASK_KEY = "secondary_reference_image_select"
DECISION_PROMPT_PATH = PROJECT_ROOT / "prompts" / "secondary_reference_decision.txt"

_QUALIFIER_EXTRACT_RE = re.compile(r"\s*\(([^()]+)\)\s*$")
_TOKEN_SPLIT_RE = re.compile(r"[\s_\-/,.:;!?()\[\]{}\"'`]+")
_NAMUWIKI_SEARCH_LINK_RE = re.compile(r'href="(/w/[^"#?]+)"')
_NAMUWIKI_RASTER_IMG_RE = re.compile(
    r'(?:https?:)?//i\.namu\.wiki/i/[^"\'\\<>\s)]+\.(?:webp|png|jpg|jpeg)',
    re.I,
)
_NAMUWIKI_IMG_TAG_RE = re.compile(r"<img\b[^>]*i\.namu\.wiki/i/[^>]*>", re.I)
_NAMUWIKI_SVG_SRC_RE = re.compile(r"src=['\"]data:image/svg\+xml;base64,([A-Za-z0-9+/=]+)['\"]", re.I)
_NAMUWIKI_DATA_SRC_RE = re.compile(
    r"data-src=['\"]((?:https?:)?//i\.namu\.wiki/i/[^'\"]+\.(?:webp|png|jpg|jpeg))['\"]",
    re.I,
)
_NAMUWIKI_IMG_ALT_RE = re.compile(r"alt=['\"]([^'\"]*)['\"]", re.I)
_NAMUWIKI_SVG_DIM_RE = re.compile(r'width="(\d+)"\s+height="(\d+)"')
_NAMUWIKI_HARD_SKIP_ALT = ("아이콘", "icon", "로고", "logo", "공백", "blank", "배너", "banner")
_NAMUWIKI_SOFT_SKIP_ALT = ("상세정보", "스킨", "skin", "표지", "sd", "chibi", "치비", "4컷", "만화")
_NAMUWIKI_SKIP_PREFIXES = ("나무위키:", "틀:", "분류:", "파일:", "사용자:", "더미:", "위키:")
_NAMUWIKI_SPINOFF_MARKERS = ("bravesouls", "러시듀얼", "카드군")
_BING_META_RE = re.compile(r'm="(\{[^"]*?murl[^"]*?\})"')
_BING_REJECT_KEYWORDS = (
    "figure", "scale", "cosplay", "cosplayer", "nendoroid", "figma", "plush",
    "dakimakura", "body pillow", "statue", "resin", "keychain", "acrylic",
    "merch", "amazon.", "ebay.", "aliexpress", "etsy.", "redbubble", "t-shirt",
    "wall scroll", "sticker", "garage kit", "1/4", "1/6", "1/7", "1/8",
    "chibi", "pixel art", "coloring page", "lineart", "sketch", "manga page",
    "4koma", "communityicon", "redditmedia.com", "ytimg.com", "youtube.com",
    "패치노트", "신규 캐릭터", "업데이트 안내",
)
_BING_LOW_SIGNAL_HOSTS = (
    "pinimg.com", "pinterest.", "artstation.com", "deviantart.com",
)
_BING_AI_HOSTS = (
    "tensorart", "tensor.art", "civitai", "pixai", "prompthero",
    "seaart", "yodayo", "openart", "civarchive",
)
_BING_OFF_CANON_KEYWORDS = (
    "swimsuit", "bikini", "santa", "christmas", "halloween",
    "bridal", "wedding", "bunny", "maid", "bondage", "fanon",
)
_BING_TRUSTED_HOSTS = (
    "wikia.nocookie.net", "fandom.com", "zerochan.net", "myanimelist.net",
    "anilist.co", "tvtropes.org", "behindthevoiceactors.com", "anibase.net",
    "anime-planet.com", ".jp/",
)
_GENERIC_DESC_TOKENS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "over",
    "under", "about", "after", "before", "their", "there", "where", "which",
    "while", "when", "what", "who", "her", "his", "she", "him", "its", "are",
    "was", "were", "has", "have", "had", "not", "but", "all", "one", "two",
    "three", "new", "old", "young", "girl", "boy", "man", "woman", "male",
    "female", "character", "story", "npc", "person", "people", "student",
    "leader", "member", "teacher", "master", "maid", "hair", "eyes", "long",
    "short", "dark", "black", "white", "red", "blue", "green", "pink",
    "purple", "yellow", "gold", "silver", "brown", "gray", "grey", "wear",
    "wearing", "outfit", "dress", "uniform", "school", "academy", "high",
    "looks", "look", "tall", "small", "cute", "cool", "kind", "calm",
    "strong", "brave", "quiet", "main", "side", "first", "second", "third",
})

_ANILIST_QUERY = """
query ($search: String) {
  Page(perPage: 10) {
    characters(search: $search) {
      name { full native alternative }
      image { large }
      media(perPage: 10) {
        nodes { title { romaji english native } }
      }
    }
  }
}
""".strip()

_ANILIST_MEDIA_ROSTER_QUERY = """
query ($search: String) {
  Page(perPage: 4) {
    media(search: $search, sort: POPULARITY_DESC) {
      title { romaji english native }
      characters(perPage: 50, sort: [ROLE, ID]) {
        nodes {
          name { full native alternative }
          image { large }
        }
      }
    }
  }
}
""".strip()

_ROMAN_NUMERAL_TOKENS = frozenset({"ii", "iii", "iv", "vi", "vii", "viii"})
_INVALID_EXPLICIT_WORKS = frozenset({"original", "unknown", "none", "n/a"})

_namuwiki_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()
_last_namuwiki_request_at = 0.0
_namuwiki_cooldown_until = 0.0
_bing_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()
_last_bing_request_at = 0.0
_bing_cooldown_until = 0.0
_anilist_media_cache: dict[str, list[dict[str, Any]]] = {}


def _get_namuwiki_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _namuwiki_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _namuwiki_locks[loop] = lock
    return lock


def _get_bing_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _bing_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _bing_locks[loop] = lock
    return lock


def _unescape_danbooru_tag(tag: str) -> str:
    return str(tag or "").strip().replace(r"\(", "(").replace(r"\)", ")")


def _extract_tag_work_qualifier(tag: str) -> str:
    unescaped = _unescape_danbooru_tag(tag)
    match = _QUALIFIER_EXTRACT_RE.search(unescaped)
    if not match:
        return ""
    return match.group(1).strip()


def _name_match_keys(raw_value: str) -> set[str]:
    text = str(raw_value or "").strip()
    if not text:
        return set()
    keys = set()
    base = bot_name_tags.normalized(text)
    if base:
        keys.add(base)
    tokens = [tok for tok in re.split(r"[\s_\-]+", text) if tok]
    if len(tokens) == 2:
        swapped = bot_name_tags.normalized(f"{tokens[1]} {tokens[0]}")
        if swapped:
            keys.add(swapped)
    return keys


def _clean_search_name(raw: str) -> str:
    text = str(raw or "").replace("_", " ")
    text = re.sub(r"['’`]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _phonetic_lr_key(norm: str) -> str:
    if norm and norm.isascii() and len(norm) >= 8:
        return norm.replace("l", "r")
    return ""


def _candidate_latin_names(candidate: dict[str, Any] | None) -> list[str]:
    if not isinstance(candidate, dict):
        return []
    raw_names = [
        str(candidate.get("name") or "").strip(),
        *[str(a or "").strip() for a in (candidate.get("aliases") or ())],
    ]
    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_names:
        cleaned = _clean_search_name(raw)
        if not cleaned:
            continue
        if not all(ord(ch) < 128 for ch in cleaned) or not any(ch.isascii() and ch.isalpha() for ch in cleaned):
            continue
        norm = bot_name_tags.normalized(cleaned)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        out.append(cleaned)
    return out


def _candidate_non_ascii_names(candidate: dict[str, Any] | None) -> list[str]:
    if not isinstance(candidate, dict):
        return []
    raw_names = [
        str(candidate.get("name") or "").strip(),
        *[str(a or "").strip() for a in (candidate.get("aliases") or ())],
    ]
    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_names:
        cleaned = str(raw or "").strip()
        if not cleaned or all(ord(ch) < 128 for ch in cleaned):
            continue
        norm = bot_name_tags.normalized(cleaned)
        if len(norm) < 2 or norm in seen:
            continue
        seen.add(norm)
        out.append(cleaned)
    return out


def _candidate_search_names(danbooru_base: str, candidate: dict[str, Any] | None) -> list[str]:
    seeds: list[str] = []
    cleaned_base = _clean_search_name(danbooru_base)
    if cleaned_base:
        seeds.append(cleaned_base)
    for latin in _candidate_latin_names(candidate):
        seeds.append(latin)

    out: list[str] = []
    seen: set[str] = set()

    def _add(text: str) -> None:
        cleaned = _clean_search_name(text)
        norm = bot_name_tags.normalized(cleaned)
        if cleaned and norm and norm not in seen:
            seen.add(norm)
            out.append(cleaned)

    for seed in seeds:
        _add(seed)
        tokens = [tok for tok in re.split(r"[\s_\-]+", seed) if tok]
        if len(tokens) == 2:
            _add(f"{tokens[1]} {tokens[0]}")
    return out


def _multi_word_phonetic_keys(raw_names: list[str] | set[str]) -> set[str]:
    keys: set[str] = set()
    for raw in raw_names:
        cleaned = _clean_search_name(raw)
        tokens = [tok for tok in re.split(r"[\s_\-]+", cleaned) if tok]
        if len(tokens) < 2:
            continue
        for match_key in _name_match_keys(cleaned):
            pkey = _phonetic_lr_key(match_key)
            if pkey:
                keys.add(pkey)
    return keys


def _is_valid_anilist_image_url(url: str) -> bool:
    cleaned = str(url or "").strip()
    if not cleaned or not cleaned.startswith(("https://", "http://")):
        return False
    lowered = cleaned.split("?", 1)[0].casefold()
    return not lowered.endswith(("/default.jpg", "/default.png"))


def _distinctive_tokens(text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in _TOKEN_SPLIT_RE.split(str(text or "")):
        tok = raw.strip()
        if not tok:
            continue
        norm = bot_name_tags.normalized(tok)
        if len(norm) < 2 or norm in _GENERIC_DESC_TOKENS or norm in seen:
            continue
        if norm.isascii() and len(norm) < 3:
            continue
        seen.add(norm)
        out.append(norm)
    return out


def _match_danbooru_tag_entries(
    candidate: dict[str, Any],
    tag_candidates: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    if not isinstance(candidate, dict) or not tag_candidates:
        return []

    from modes.autocomplete_service import _parse_description

    raw_names = [
        str(candidate.get("name") or "").strip(),
        *[str(a or "").strip() for a in (candidate.get("aliases") or ())],
    ]
    candidate_keys: set[str] = set()
    for raw in raw_names:
        candidate_keys.update(_name_match_keys(raw))
    candidate_non_ascii_keys = {
        bot_name_tags.normalized(name)
        for name in _candidate_non_ascii_names(candidate)
        if bot_name_tags.normalized(name)
    }
    candidate_phonetic_keys = _multi_word_phonetic_keys(raw_names)
    if not candidate_keys and not candidate_non_ascii_keys:
        return []

    exact_matches: list[dict[str, Any]] = []
    for entry in tag_candidates:
        if not isinstance(entry, dict):
            continue
        tag = str(entry.get("tag") or "").strip()
        if not tag:
            continue
        base = _unescape_danbooru_tag(bot_name_tags.strip_tag_work_qualifier(tag))
        base_norm = bot_name_tags.normalized(base)
        base_tokens = [tok for tok in re.split(r"[\s_\-]+", base) if tok]
        entry_desc = str(entry.get("description") or "")
        parsed_desc = _parse_description(entry_desc)
        cat_tail = parsed_desc["category"].split(">")[-1].strip() if parsed_desc.get("category") else ""
        entry_non_ascii_kws = {
            bot_name_tags.normalized(kw)
            for kw in (*(parsed_desc.get("plain_kws") or ()), cat_tail)
            if kw and not all(ord(ch) < 128 for ch in kw) and len(bot_name_tags.normalized(kw)) >= 2
        }
        base_phonetic = _phonetic_lr_key(base_norm) if len(base_tokens) >= 2 else ""
        matched_exact = bool(base_norm and base_norm in candidate_keys)
        matched_phonetic = bool(base_phonetic and base_phonetic in candidate_phonetic_keys)
        matched_localized = bool(candidate_non_ascii_keys and (candidate_non_ascii_keys & entry_non_ascii_kws))
        if not (matched_exact or matched_phonetic or matched_localized):
            continue
        qualifier = _unescape_danbooru_tag(_extract_tag_work_qualifier(tag))
        qualifier_norm = bot_name_tags.normalized(qualifier)
        entry_haystack = bot_name_tags.normalized(f"{base} {qualifier} {entry_desc}")
        exact_matches.append({
            "entry": entry,
            "base": base,
            "base_tokens": base_tokens,
            "qualifier_norm": qualifier_norm,
            "entry_haystack": entry_haystack,
        })
    return exact_matches


def select_confident_danbooru_tag(
    candidate: dict[str, Any],
    tag_candidates: list[dict[str, Any]] | None,
    *,
    secondary_work_title: str = "",
    crossover_works: tuple[str, ...] | list[str] = (),
) -> dict[str, Any] | None:
    """Return a single high-confidence Danbooru character tag entry, or None."""
    if not isinstance(candidate, dict) or not tag_candidates:
        return None

    exact_matches = _match_danbooru_tag_entries(candidate, tag_candidates)
    if not exact_matches:
        return None

    source_work = str(candidate.get("source_work") or "").strip()
    source_work_norm = bot_name_tags.normalized(source_work)
    work_hints_norm = list(dict.fromkeys(
        bot_name_tags.normalized(item)
        for item in (source_work, secondary_work_title, *(crossover_works or ()))
        if str(item or "").strip() and bot_name_tags.normalized(item)
    ))
    desc_tokens = _distinctive_tokens(str(candidate.get("description") or ""))

    scored: list[tuple[int, int, dict[str, Any]]] = []
    for item in exact_matches:
        source_hit = bool(
            source_work_norm
            and (
                (item["qualifier_norm"] and (source_work_norm in item["qualifier_norm"] or item["qualifier_norm"] in source_work_norm))
                or source_work_norm in item["entry_haystack"]
            )
        )
        work_hit = any(
            (item["qualifier_norm"] and (hint in item["qualifier_norm"] or item["qualifier_norm"] in hint))
            or hint in item["entry_haystack"]
            for hint in work_hints_norm
        )
        desc_hits = sum(1 for tok in desc_tokens if tok in item["entry_haystack"])
        score = 0
        if source_hit:
            score += 6
        elif work_hit:
            score += 4
        score += min(desc_hits, 3) * 2
        item["source_hit"] = source_hit
        item["work_hit"] = work_hit
        item["desc_hits"] = desc_hits
        item["contradicts_source_work"] = bool(source_work_norm and item["qualifier_norm"] and not source_hit)
        scored.append((score, len(item["base_tokens"]), item))

    scored.sort(key=lambda pair: (-pair[0], -pair[1]))
    top_score, _, top_item = scored[0]

    # Confident via explicit work/context/description clue.
    if top_score >= 2:
        tied = [pair for pair in scored if pair[0] == top_score]
        if len(tied) == 1:
            return dict(top_item["entry"])
        winner = _unique_base_prefix_winner([pair[2] for pair in tied])
        if winner is not None:
            return dict(winner["entry"])
        return None

    # No clue matched: accept only a unique multi-word base name (or strict base prefix) without contradicting source_work.
    if len(exact_matches) == 1 and len(top_item["base_tokens"]) >= 2 and not top_item["contradicts_source_work"]:
        return dict(top_item["entry"])
    if len(exact_matches) >= 2:
        winner = _unique_base_prefix_winner([pair[2] for pair in scored])
        if winner is not None and len(winner["base_tokens"]) >= 2 and not winner["contradicts_source_work"]:
            return dict(winner["entry"])

    return None


def _unique_base_prefix_winner(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    if len(items) < 2:
        return items[0] if len(items) == 1 else None
    normalized_lists = [
        (item, [bot_name_tags.normalized(t) for t in item["base_tokens"] if bot_name_tags.normalized(t)])
        for item in items
    ]
    normalized_lists.sort(key=lambda pair: len(pair[1]))
    shortest_item, shortest_tokens = normalized_lists[0]
    if not shortest_tokens:
        return None
    for _, other_tokens in normalized_lists[1:]:
        if len(other_tokens) <= len(shortest_tokens):
            return None
        if other_tokens[:len(shortest_tokens)] != shortest_tokens:
            return None
    return shortest_item


def _format_desc_clue(char_desc: str) -> str:
    cleaned = str(char_desc or "").strip()[:220]
    if not cleaned:
        return ""
    return (
        " Informal chat description clue (useful for spotting unrelated generic art or clearly wrong "
        "gender/species/franchise; minor color-shade inaccuracies or temporary scene outfits may differ "
        f"from canonical official art): {cleaned}"
    )


def _description_work_segments(char_desc: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for seg in re.split(r"[,;/|()\[\]]+", str(char_desc or "")):
        cleaned = seg.strip()
        if not cleaned or len(cleaned.split()) > 6:
            continue
        seg_norm = bot_name_tags.normalized(cleaned)
        if len(seg_norm) < 4 or seg_norm in _GENERIC_DESC_TOKENS or seg_norm in seen:
            continue
        seen.add(seg_norm)
        out.append(seg_norm)
    return out


def _series_matches_context(
    series_text: str,
    hint_norms: list[str],
    desc_norm: str,
    desc_seg_norms: list[str],
) -> bool:
    norm_series = bot_name_tags.normalized(series_text)
    if not norm_series:
        return False
    if hint_norms and any(h in norm_series or norm_series in h for h in hint_norms):
        return True
    if len(norm_series) >= 4:
        if desc_norm and norm_series in desc_norm:
            return True
        if any(
            (seg == norm_series) or (len(seg) >= 5 and (seg in norm_series or norm_series in seg))
            for seg in desc_seg_norms
        ):
            return True
    return False


def parse_bing_image_items(html_text: str) -> list[dict[str, Any]]:
    """Extract deduplicated Bing image result metadata blobs from async HTML."""
    if not html_text or not isinstance(html_text, str):
        return []
    items: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for raw in _BING_META_RE.findall(html_text):
        try:
            obj = json.loads(html.unescape(raw))
        except (ValueError, json.JSONDecodeError):
            continue
        if not isinstance(obj, dict):
            continue
        turl = str(obj.get("turl") or "").strip()
        murl = str(obj.get("murl") or "").strip()
        if not turl and not murl:
            continue
        dedup_key = (turl or murl).casefold()
        if dedup_key in seen_urls:
            continue
        seen_urls.add(dedup_key)
        items.append(obj)
    return items


def _build_bing_queries(
    primary_name: str,
    work_label: str,
    char_desc: str,
    *,
    korean_work: str = "",
    korean_names: list[str] | tuple[str, ...] = (),
) -> list[str]:
    clean_name = _clean_search_name(primary_name)
    if not clean_name:
        return []
    clean_name_norm = bot_name_tags.normalized(clean_name)
    work_term = str(work_label or "").strip() or str(korean_work or "").strip()
    if not work_term:
        for seg in re.split(r"[,;/|()\[\]]+", str(char_desc or "")):
            cleaned = seg.strip()
            if not cleaned or not all(ord(ch) < 128 for ch in cleaned):
                continue
            if not cleaned[0].isupper():
                continue
            if cleaned.casefold().startswith("story character"):
                continue
            words = [w for w in cleaned.split() if w]
            if not (1 <= len(words) <= 3):
                continue
            norm = bot_name_tags.normalized(cleaned)
            if len(norm) >= 3 and norm != clean_name_norm and norm not in _GENERIC_DESC_TOKENS:
                work_term = cleaned
                break
    if not work_term:
        work_term = "anime"
    has_non_ascii_work = any(ord(ch) >= 128 for ch in work_term)
    first_korean_name = str(korean_names[0]).strip() if korean_names and str(korean_names[0] or "").strip() else ""
    if has_non_ascii_work and first_korean_name:
        queries = (
            f"{first_korean_name} {work_term} 일러스트",
            f"{clean_name} {work_term} official character art",
        )
    else:
        queries = (
            f"{clean_name} {work_term} official character art",
            f"{clean_name} {work_term} character",
        )
    return list(dict.fromkeys(queries))


def _probe_image_dimensions(raw_bytes: bytes) -> tuple[int, int] | None:
    with contextlib.suppress(ImportError):
        import pillow_avif  # noqa: F401
    from PIL import Image

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            if width > 0 and height > 0:
                return int(width), int(height)
    except Exception:
        return None
    return None


def _is_blank_image(raw_bytes: bytes) -> bool:
    with contextlib.suppress(ImportError):
        import pillow_avif  # noqa: F401
    from PIL import Image, ImageStat

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                canvas = Image.new("RGB", rgba.size, (255, 255, 255))
                canvas.paste(rgba, mask=rgba.split()[-1])
                rgb = canvas
            else:
                rgb = img.convert("RGB")
            stddev = ImageStat.Stat(rgb).stddev
            return bool(stddev) and max(stddev) < 4.0
    except Exception:
        return True


def _extract_namuwiki_candidate_urls(
    body_html: str,
    max_candidates: int = NAMUWIKI_MAX_CANDIDATES,
) -> list[tuple[str, str]]:
    primary: list[tuple[str, str]] = []
    secondary: list[tuple[str, str]] = []
    seen_urls: set[str] = set()

    for match in _NAMUWIKI_IMG_TAG_RE.finditer(body_html):
        tag_html = match.group(0)
        svg_match = _NAMUWIKI_SVG_SRC_RE.search(tag_html)
        src_match = _NAMUWIKI_DATA_SRC_RE.search(tag_html)
        if not svg_match or not src_match:
            continue
        raw_url = src_match.group(1)
        full_url = f"https:{raw_url}" if raw_url.startswith("//") else raw_url
        url_key = full_url.casefold()
        if url_key in seen_urls:
            continue
        try:
            svg_text = base64.b64decode(svg_match.group(1)).decode("utf-8", errors="ignore")
        except Exception:
            continue
        dim_match = _NAMUWIKI_SVG_DIM_RE.search(svg_text)
        if not dim_match:
            continue
        w, h = int(dim_match.group(1)), int(dim_match.group(2))
        if max(w, h) < 260 or min(w, h) < 170 or not (0.35 <= (w / h) <= 2.2):
            continue
        alt_match = _NAMUWIKI_IMG_ALT_RE.search(tag_html)
        alt_text = html.unescape(alt_match.group(1)).strip() if alt_match else ""
        alt_cf = alt_text.casefold()
        if alt_cf and any(bad in alt_cf for bad in _NAMUWIKI_HARD_SKIP_ALT):
            continue
        seen_urls.add(url_key)
        if alt_cf and any(soft in alt_cf for soft in _NAMUWIKI_SOFT_SKIP_ALT):
            secondary.append((full_url, alt_text))
        else:
            primary.append((full_url, alt_text))

    if primary:
        return primary[:max_candidates]
    if secondary:
        return secondary[:max_candidates]

    fallback: list[tuple[str, str]] = []
    seen_fallback: set[str] = set()
    for raw_url in _NAMUWIKI_RASTER_IMG_RE.findall(body_html):
        full_url = f"https:{raw_url}" if raw_url.startswith("//") else raw_url
        key = full_url.casefold()
        if key not in seen_fallback:
            seen_fallback.add(key)
            fallback.append((full_url, ""))
        if len(fallback) >= 6:
            break
    return fallback


def _normalize_image_to_jpeg(raw_bytes: bytes) -> bytes:
    with contextlib.suppress(ImportError):
        import pillow_avif  # noqa: F401
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as img:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            canvas = Image.new("RGB", rgba.size, (255, 255, 255))
            canvas.paste(rgba, mask=rgba.split()[-1])
            rgb = canvas
        else:
            rgb = img.convert("RGB")
        rgb.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        return buf.getvalue()


def _trip_bing_cooldown(reason: str) -> None:
    global _bing_cooldown_until
    _bing_cooldown_until = time.monotonic() + BING_COOLDOWN_SEC
    print(f"[ILLUST_SECONDARY_REF] Bing 이미지 검색 쿨다운 진입 ({BING_COOLDOWN_SEC:.0f}s): {reason}")


async def _download_raw_bytes(
    session: aiohttp.ClientSession,
    url: str,
    *,
    referer: str = "",
) -> bytes | None:
    if not url or not url.startswith(("https://", "http://")):
        return None
    headers = {"User-Agent": BING_USER_AGENT}
    if referer:
        headers["Referer"] = referer
    timeout = aiohttp.ClientTimeout(connect=CDN_CONNECT_TIMEOUT_SEC, sock_read=CDN_READ_TIMEOUT_SEC)
    try:
        async with session.get(url, headers=headers, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.content.iter_chunked(65536):
                total += len(chunk)
                if total > MAX_IMAGE_BYTES:
                    return None
                chunks.append(chunk)
            raw = b"".join(chunks)
    except asyncio.CancelledError:
        raise
    except (asyncio.TimeoutError, aiohttp.ClientError, OSError):
        return None
    return raw or None


async def _download_and_normalize_image(
    session: aiohttp.ClientSession,
    url: str,
    *,
    referer: str = "",
) -> bytes | None:
    raw = await _download_raw_bytes(session, url, referer=referer)
    if not raw:
        return None
    try:
        return await asyncio.to_thread(_normalize_image_to_jpeg, raw)
    except Exception:
        return None


def _decision_model_available() -> bool:
    try:
        return bool(decision_representative.decision_transport_info().get("configured"))
    except Exception:
        return False


def _load_decision_instructions() -> str:
    return DECISION_PROMPT_PATH.read_text(encoding="utf-8").strip()


def _extract_korean_danbooru_clues(danbooru_desc: str) -> tuple[str, list[str]]:
    text = str(danbooru_desc or "").strip()
    if not text:
        return "", []
    from modes.autocomplete_service import _parse_description

    parsed = _parse_description(text)
    cat_tail = parsed["category"].split(">")[-1].strip() if parsed.get("category") else ""
    korean_work = ""
    if cat_tail and not all(ord(ch) < 128 for ch in cat_tail) and cat_tail != "캐릭터":
        korean_work = cat_tail

    korean_names: list[str] = []
    seen_norms: set[str] = set()
    for raw_kw in parsed.get("plain_kws") or ():
        kw = str(raw_kw or "").strip()
        if not kw or all(ord(ch) < 128 for ch in kw) or kw.endswith("캐릭터"):
            continue
        norm = bot_name_tags.normalized(kw)
        if len(norm) >= 2 and norm not in seen_norms:
            seen_norms.add(norm)
            korean_names.append(kw)
    if korean_work and bot_name_tags.normalized(korean_work) in seen_norms:
        korean_work = ""
    return korean_work, korean_names


def parse_namuwiki_search_titles(html_text: str, query: str = "") -> list[str]:
    """Extract unique candidate NamuWiki article titles from search result HTML."""
    if not html_text or not isinstance(html_text, str):
        return []
    titles: list[str] = []
    seen: set[str] = set()
    query_cf = str(query or "").strip().casefold()
    for raw_href in _NAMUWIKI_SEARCH_LINK_RE.findall(html_text):
        title = unquote(raw_href[3:]).strip()
        if not title or title.startswith(_NAMUWIKI_SKIP_PREFIXES) or "/" in title:
            continue
        if query_cf and " " in query_cf and title.casefold() == query_cf:
            continue
        folded = title.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        titles.append(title)
    return titles


def _match_namuwiki_page_title(
    page_title: str,
    candidate_names: list[str],
    work_hints: list[str],
) -> tuple[int, int] | None:
    title = str(page_title or "").strip()
    if not title or title.startswith(_NAMUWIKI_SKIP_PREFIXES) or "/" in title:
        return None
    page_base = bot_name_tags.strip_tag_work_qualifier(title).strip()
    page_qual = _extract_tag_work_qualifier(title).strip()
    base_norm = bot_name_tags.normalized(page_base)
    qual_norm = bot_name_tags.normalized(page_qual)
    if not base_norm:
        return None

    exact_name_norms = {
        bot_name_tags.normalized(n) for n in candidate_names if bot_name_tags.normalized(n)
    }
    match_tier = 0
    if base_norm in exact_name_norms:
        match_tier = 2
    elif not base_norm.isascii() and len(base_norm) >= 4:
        for cnorm in exact_name_norms:
            if cnorm.isascii() or len(cnorm) < 4 or cnorm[0] != base_norm[0]:
                continue
            if difflib.SequenceMatcher(None, base_norm, cnorm).ratio() >= 0.78:
                match_tier = 1
                break
    if match_tier == 0:
        return None

    hint_norms = [
        bot_name_tags.normalized(h) for h in work_hints if bot_name_tags.normalized(h)
    ]
    if page_qual:
        if not hint_norms:
            return None
        qual_matched = any(
            h in qual_norm or qual_norm in h for h in hint_norms if len(h) >= 2
        )
        if not qual_matched:
            return None
        if any(marker in qual_norm for marker in _NAMUWIKI_SPINOFF_MARKERS):
            qual_score = 1
        else:
            qual_score = 3
    else:
        qual_score = 2
    return (match_tier, qual_score)


def _trip_namuwiki_cooldown(reason: str) -> None:
    global _namuwiki_cooldown_until
    _namuwiki_cooldown_until = time.monotonic() + NAMUWIKI_COOLDOWN_SEC
    print(f"[ILLUST_SECONDARY_REF] 나무위키 쿨다운 진입 ({NAMUWIKI_COOLDOWN_SEC:.0f}s): {reason}")


async def _namuwiki_get_text(
    session: aiohttp.ClientSession,
    url: str,
) -> str | None:
    global _last_namuwiki_request_at
    if time.monotonic() < _namuwiki_cooldown_until:
        return None
    lock = _get_namuwiki_lock()
    async with lock:
        if time.monotonic() < _namuwiki_cooldown_until:
            return None
        elapsed = time.monotonic() - _last_namuwiki_request_at
        if elapsed < NAMUWIKI_MIN_INTERVAL_SEC:
            await asyncio.sleep(NAMUWIKI_MIN_INTERVAL_SEC - elapsed)
        _last_namuwiki_request_at = time.monotonic()
        timeout = aiohttp.ClientTimeout(
            connect=NAMUWIKI_CONNECT_TIMEOUT_SEC,
            sock_read=NAMUWIKI_READ_TIMEOUT_SEC,
        )
        headers = {"User-Agent": BING_USER_AGENT, "Accept": "text/html,application/xhtml+xml,*/*"}
        try:
            async with session.get(url, headers=headers, timeout=timeout) as resp:
                status = resp.status
                cf_mitigated = "cf-mitigated" in {k.lower() for k in resp.headers.keys()}
                body = await resp.text(errors="replace")
        except asyncio.CancelledError:
            raise
        except (asyncio.TimeoutError, aiohttp.ClientError, OSError) as exc:
            _trip_namuwiki_cooldown(f"{type(exc).__name__}: {exc}")
            return None
        if cf_mitigated or status in (403, 429, 503):
            _trip_namuwiki_cooldown(f"HTTP {status}")
            return None
        if "just a moment" in body[:2000].casefold():
            _trip_namuwiki_cooldown("Cloudflare challenge")
            return None
        if status != 200:
            return None
        return body


async def _fetch_from_namuwiki(
    session: aiohttp.ClientSession,
    *,
    korean_names: list[str],
    latin_names: list[str],
    korean_work: str,
    work_hints: list[str],
) -> list[dict[str, Any]]:
    if time.monotonic() < _namuwiki_cooldown_until:
        return []

    all_work_hints = list(dict.fromkeys(
        str(h or "").strip() for h in (korean_work, *(work_hints or ())) if str(h or "").strip()
    ))
    all_names = list(dict.fromkeys(
        str(n or "").strip() for n in (*(korean_names or ()), *(latin_names or ())) if str(n or "").strip()
    ))
    if not all_names:
        return []

    if korean_names and korean_work:
        query = f"{korean_names[0]} {korean_work}"
    elif korean_names and work_hints:
        query = f"{korean_names[0]} {work_hints[0]}"
    elif korean_names and len(bot_name_tags.normalized(korean_names[0])) >= 3:
        query = korean_names[0]
    elif latin_names and work_hints:
        query = f"{latin_names[0]} {work_hints[0]}"
    else:
        return []

    search_html = await _namuwiki_get_text(session, f"{NAMUWIKI_BASE_URL}/Search?q={quote(query)}")
    if not search_html:
        return []
    titles = parse_namuwiki_search_titles(search_html, query=query)
    scored: list[tuple[tuple[int, int, int], str]] = []
    for idx, title in enumerate(titles):
        score = _match_namuwiki_page_title(title, all_names, all_work_hints)
        if score is not None:
            scored.append(((score[0], score[1], -idx), title))
    if not scored:
        return []
    scored.sort(key=lambda row: row[0], reverse=True)

    for _, page_title in scored[:2]:
        page_html = await _namuwiki_get_text(
            session, f"{NAMUWIKI_BASE_URL}/w/{quote(page_title, safe='()')}"
        )
        if not page_html:
            if time.monotonic() < _namuwiki_cooldown_until:
                return []
            continue
        body_html = page_html.split("</head>", 1)[-1]
        page_qual = _extract_tag_work_qualifier(page_title).strip()
        if not page_qual:
            head_slice = page_html[:4000]
            if "동음이의어" in head_slice and "문서입니다." in head_slice:
                continue
            page_base_norm = bot_name_tags.normalized(page_title)
            if all_work_hints:
                body_folded = body_html.casefold()
                if not any(h.casefold() in body_folded for h in all_work_hints if len(h) >= 2):
                    continue
            elif len(page_base_norm) < 3:
                continue

        candidate_urls = _extract_namuwiki_candidate_urls(body_html, max_candidates=NAMUWIKI_MAX_CANDIDATES)
        if not candidate_urls:
            continue
        downloaded = await asyncio.gather(*[
            _download_raw_bytes(session, img_url, referer=f"{NAMUWIKI_BASE_URL}/")
            for img_url, _ in candidate_urls
        ])
        candidates: list[dict[str, Any]] = []
        for (_, alt_text), raw_bytes in zip(candidate_urls, downloaded):
            if not raw_bytes:
                continue
            dims = await asyncio.to_thread(_probe_image_dimensions, raw_bytes)
            if dims is None:
                continue
            width, height = dims
            if max(width, height) < 220 or min(width, height) < 150:
                continue
            aspect = width / height
            if not (0.35 <= aspect <= 2.2):
                continue
            if await asyncio.to_thread(_is_blank_image, raw_bytes):
                continue
            try:
                jpeg_bytes = await asyncio.to_thread(_normalize_image_to_jpeg, raw_bytes)
            except Exception:
                continue
            candidates.append({
                "source": "namuwiki",
                "matched_tag": page_title,
                "tier": "namuwiki_infobox",
                "jpeg_bytes": jpeg_bytes,
                "alt": alt_text,
                "item_id": "",
                "selected_by": "heuristic",
            })
            if len(candidates) >= NAMUWIKI_MAX_CANDIDATES:
                break
        if candidates:
            return candidates
    return []


async def _bing_search_items(
    session: aiohttp.ClientSession,
    query: str,
) -> list[dict[str, Any]]:
    global _last_bing_request_at
    if not query or time.monotonic() < _bing_cooldown_until:
        return []
    lock = _get_bing_lock()
    async with lock:
        if time.monotonic() < _bing_cooldown_until:
            return []
        elapsed = time.monotonic() - _last_bing_request_at
        if elapsed < BING_MIN_INTERVAL_SEC:
            await asyncio.sleep(BING_MIN_INTERVAL_SEC - elapsed)
        _last_bing_request_at = time.monotonic()
        timeout = aiohttp.ClientTimeout(
            connect=BING_CONNECT_TIMEOUT_SEC,
            sock_read=BING_READ_TIMEOUT_SEC,
        )
        headers = {"User-Agent": BING_USER_AGENT, "Accept": "text/html,*/*"}
        params = {"q": query, "first": 1, "count": 20, "mmasync": 1}
        try:
            async with session.get(BING_IMAGES_URL, params=params, headers=headers, timeout=timeout) as resp:
                status = resp.status
                body = await resp.text(errors="replace")
        except asyncio.CancelledError:
            raise
        except (asyncio.TimeoutError, aiohttp.ClientError, OSError) as exc:
            _trip_bing_cooldown(f"{type(exc).__name__}: {exc}")
            return []
        if status in (403, 429, 503):
            _trip_bing_cooldown(f"HTTP {status}")
            return []
        if status != 200:
            return []
        return parse_bing_image_items(body)


async def _fetch_bing_candidates(
    session: aiohttp.ClientSession,
    *,
    primary_name: str,
    candidate: dict[str, Any],
    work_label: str,
    char_desc: str,
    korean_work: str = "",
    korean_names: list[str] | tuple[str, ...] = (),
    work_hints: list[str] | tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    queries = _build_bing_queries(
        primary_name,
        work_label,
        char_desc,
        korean_work=korean_work,
        korean_names=korean_names,
    )
    if not queries or time.monotonic() < _bing_cooldown_until:
        return []

    name_groups: list[tuple[str, list[str]]] = []
    seen_group_keys: set[tuple[str, tuple[str, ...]]] = set()
    for raw in (primary_name, str(candidate.get("name") or ""), *(candidate.get("aliases") or ()), *(korean_names or ())):
        cleaned = _clean_search_name(str(raw or ""))
        if not cleaned:
            continue
        full_norm = bot_name_tags.normalized(cleaned)
        tokens = [
            tok.casefold()
            for tok in _TOKEN_SPLIT_RE.split(cleaned)
            if len(tok) >= (2 if any(ord(c) >= 128 for c in tok) else 3)
        ]
        if not full_norm and not tokens:
            continue
        group_key = (full_norm, tuple(tokens))
        if group_key not in seen_group_keys:
            seen_group_keys.add(group_key)
            name_groups.append((full_norm, tokens))

    work_needles: list[str] = []
    seen_work_needles: set[str] = set()
    for raw_work in (work_label, korean_work, *(work_hints or ())):
        wn = bot_name_tags.normalized(str(raw_work or ""))
        if len(wn) >= 2 and wn not in seen_work_needles:
            seen_work_needles.add(wn)
            work_needles.append(wn)

    for query in queries:
        items = await _bing_search_items(session, query)
        if not items:
            if time.monotonic() < _bing_cooldown_until:
                return []
            continue

        prescored: list[tuple[tuple[bool, bool, bool, bool, bool, bool, bool, int], dict[str, Any], dict[str, Any]]] = []
        for idx, item in enumerate(items):
            title = str(item.get("t") or "").strip()
            murl = str(item.get("murl") or "").strip()
            turl = str(item.get("turl") or "").strip()
            purl = str(item.get("purl") or "").strip()
            if not turl:
                continue
            low = f"{title} {murl} {purl}".casefold()
            if any(bad in low for bad in _BING_REJECT_KEYWORDS):
                continue
            low_norm = bot_name_tags.normalized(f"{title} {murl} {purl}")
            host_low = f"{murl} {purl}".casefold()
            has_name_hit = any(
                (len(full_norm) >= 2 and full_norm in low_norm)
                or (len(tokens) == 1 and tokens[0] in low)
                or (len(tokens) >= 2 and sum(1 for tok in tokens if tok in low) >= 2)
                for full_norm, tokens in name_groups
            )
            has_work_hit = bool(work_needles and any(wn in low_norm for wn in work_needles))
            is_ai_host = any(host in low for host in _BING_AI_HOSTS)
            is_low_signal_host = any(host in host_low for host in _BING_LOW_SIGNAL_HOSTS)
            has_off_canon = any(kw in low for kw in _BING_OFF_CANON_KEYWORDS)
            is_trusted_host = any(host in host_low for host in _BING_TRUSTED_HOSTS)
            meta = {
                "title": title,
                "murl": murl,
                "turl": turl,
                "item_id": str(item.get("mid") or "").strip(),
                "has_name_hit": has_name_hit,
                "has_work_hit": has_work_hit,
                "is_ai_host": is_ai_host,
                "is_low_signal_host": is_low_signal_host,
                "has_off_canon": has_off_canon,
                "is_trusted_host": is_trusted_host,
                "idx": idx,
            }
            prescored.append((
                (
                    has_name_hit or has_work_hit,
                    has_name_hit,
                    has_work_hit,
                    not is_ai_host,
                    not is_low_signal_host,
                    not has_off_canon,
                    is_trusted_host,
                    -idx,
                ),
                item,
                meta,
            ))

        if not prescored:
            continue

        prescored.sort(key=lambda row: row[0], reverse=True)
        shortlist = prescored[:BING_FETCH_THUMB_POOL]
        downloaded = await asyncio.gather(*[
            _download_raw_bytes(session, meta["turl"])
            for _, _, meta in shortlist
        ])
        probe_targets = [
            (meta, raw_bytes)
            for (_, _, meta), raw_bytes in zip(shortlist, downloaded)
            if raw_bytes
        ]
        if not probe_targets:
            continue
        dims_list = await asyncio.gather(*[
            asyncio.to_thread(_probe_image_dimensions, raw_bytes)
            for _, raw_bytes in probe_targets
        ])

        verified: list[tuple[tuple[bool, bool, bool, bool, bool, int, bool, bool, int], dict[str, Any]]] = []
        for (meta, raw_bytes), dims in zip(probe_targets, dims_list):
            if dims is None:
                continue
            width, height = dims
            if max(width, height) < 120:
                continue
            aspect = width / height
            if aspect < 0.28 or aspect > 2.6:
                continue
            if 0.45 <= aspect <= 1.15:
                aspect_score = 2
            elif 1.15 < aspect <= 1.45 or 0.35 <= aspect < 0.45:
                aspect_score = 1
            else:
                aspect_score = 0
            rank_key = (
                meta["has_name_hit"] or meta["has_work_hit"],
                meta["has_name_hit"],
                meta["has_work_hit"],
                not meta["is_ai_host"],
                not meta["is_low_signal_host"],
                aspect_score,
                not meta["has_off_canon"],
                meta["is_trusted_host"],
                -meta["idx"],
            )
            verified.append((rank_key, {
                "source": "bing",
                "tier": "web_official",
                "matched_tag": primary_name,
                "item_id": meta["item_id"],
                "title": meta["title"],
                "murl": meta["murl"],
                "turl": meta["turl"],
                "thumb_bytes": raw_bytes,
                "width": width,
                "height": height,
                "aspect_score": aspect_score,
                "has_work_hit": meta["has_work_hit"],
                "is_ai_host": meta["is_ai_host"],
                "is_low_signal_host": meta["is_low_signal_host"],
                "has_off_canon": meta["has_off_canon"],
                "is_trusted_host": meta["is_trusted_host"],
            }))

        if verified:
            verified.sort(key=lambda row: row[0], reverse=True)
            return [entry for _, entry in verified]

    return []


async def _materialize_bing_candidate(
    session: aiohttp.ClientSession,
    cand_item: dict[str, Any],
    *,
    selected_by: str,
) -> dict[str, Any] | None:
    jpeg_bytes: bytes | None = None
    murl = str(cand_item.get("murl") or "").strip()
    if murl and "wikia.nocookie.net" not in murl.casefold():
        jpeg_bytes = await _download_and_normalize_image(session, murl)
    if not jpeg_bytes:
        thumb_bytes = cand_item.get("thumb_bytes")
        if isinstance(thumb_bytes, (bytes, bytearray)) and thumb_bytes:
            try:
                jpeg_bytes = await asyncio.to_thread(_normalize_image_to_jpeg, bytes(thumb_bytes))
            except Exception:
                jpeg_bytes = None
    if not jpeg_bytes:
        return None
    return {
        "source": "bing",
        "matched_tag": str(cand_item.get("matched_tag") or "").strip(),
        "tier": str(cand_item.get("tier") or "web_official"),
        "jpeg_bytes": jpeg_bytes,
        "item_id": str(cand_item.get("item_id") or "").strip(),
        "selected_by": selected_by,
    }


async def _select_reference_candidate(
    session: aiohttp.ClientSession,
    namuwiki_found: dict[str, Any] | list[dict[str, Any]] | None,
    bing_candidates: list[dict[str, Any]],
    anilist_found: dict[str, Any] | None,
    *,
    char_name: str,
    char_desc: str = "",
    work_label: str,
    decision_enabled: bool,
) -> dict[str, Any] | None:
    if isinstance(namuwiki_found, list):
        namuwiki_list = [
            item for item in namuwiki_found
            if isinstance(item, dict) and item.get("jpeg_bytes")
        ]
    elif isinstance(namuwiki_found, dict) and namuwiki_found.get("jpeg_bytes"):
        namuwiki_list = [namuwiki_found]
    else:
        namuwiki_list = []

    if not namuwiki_list and not bing_candidates and anilist_found is None:
        return None

    async def _heuristic_pick_bing() -> dict[str, Any] | None:
        upright_trusted = [
            item for item in bing_candidates
            if item.get("aspect_score") == 2
            and not item.get("is_ai_host")
            and not item.get("has_off_canon")
            and item.get("is_trusted_host")
        ]
        for item in upright_trusted[:2]:
            found = await _materialize_bing_candidate(session, item, selected_by="heuristic")
            if found:
                return found
        for item in bing_candidates[:2]:
            found = await _materialize_bing_candidate(session, item, selected_by="heuristic")
            if found:
                return found
        return None

    async def _heuristic_pick() -> dict[str, Any] | None:
        if namuwiki_list:
            return namuwiki_list[0]
        upright_trusted_bing = [
            item for item in bing_candidates
            if item.get("aspect_score") == 2
            and not item.get("is_ai_host")
            and not item.get("has_off_canon")
            and item.get("is_trusted_host")
        ]
        for item in upright_trusted_bing[:2]:
            found = await _materialize_bing_candidate(session, item, selected_by="heuristic")
            if found:
                return found
        if anilist_found is not None:
            return anilist_found
        return await _heuristic_pick_bing()

    if not decision_enabled:
        return await _heuristic_pick()

    def _candidate_provenance_label(entry: dict[str, Any], slot_idx: int = 0) -> str:
        kind = entry.get("kind")
        if kind == "namuwiki":
            found_obj = entry.get("found") or {}
            title = str(found_obj.get("matched_tag") or "").strip()
            alt = str(found_obj.get("alt") or "").strip()[:50]
            base_label = f"NamuWiki verified character article '{title}'" if title else "NamuWiki verified character article"
            suffix_parts: list[str] = []
            if slot_idx > 0:
                suffix_parts.append(f"image {slot_idx}")
            if alt:
                suffix_parts.append(f"alt: '{alt}'")
            return f"{base_label} ({', '.join(suffix_parts)})" if suffix_parts else base_label
        if kind == "anilist":
            title = str((entry.get("found") or {}).get("matched_tag") or "").strip()
            return f"AniList verified character portrait '{title}'" if title else "AniList verified character portrait"
        title = str((entry.get("item") or {}).get("title") or "").strip()[:90]
        return f"unverified web search result (title: '{title}')" if title else "unverified web search result"

    instructions = _load_decision_instructions()
    work_context = f" from '{work_label}'" if work_label else ""
    desc_clue = _format_desc_clue(char_desc)

    async def _judge_verified_single(entry: dict[str, Any]) -> dict[str, Any] | None:
        source_kind = entry["kind"]
        source_label = "나무위키 인포박스" if source_kind == "namuwiki" else "AniList 공식 프로필"
        try:
            state = (
                f"Evaluate this single verified character reference ({_candidate_provenance_label(entry)}) "
                f"for character '{char_name}'{work_context}.{desc_clue} Decide whether it is visually usable "
                "as a solo color character appearance reference."
            )
            usable, prob = await decision_representative.judge_image_with_decision_model(
                image_bytes=entry["image_bytes"],
                state=state,
                instructions=instructions,
                true_criteria=(
                    "The verified character image clearly shows a single prominent character in full color "
                    "with readable hair color, hairstyle, eye color, and canonical appearance suitable as a "
                    "reference (accept official art even if an informal chat description slightly differs in "
                    "hair shade or temporary scene outfit, or if an animal companion or prop appears beside "
                    "the character)."
                ),
                false_criteria=(
                    "The image is visually unusable as a solo color character reference (such as a "
                    "multi-character human group shot/duo, monochrome/grayscale manga scan or lineart, "
                    "chibi/SD, real-world photo/cosplay/figure/merchandise, back-view only, heavily obscured "
                    "face, or unmistakably a completely different gender or unrelated franchise namesake)."
                ),
                threshold=VERIFIED_DECISION_MIN_PROB,
                task_key=DECISION_TASK_KEY,
                call_name=f"2차 NPC 참고 이미지 검증 · {char_name}",
                metadata={"character": char_name, "source": source_kind},
            )
            if usable:
                picked = dict(entry["found"])
                picked["selected_by"] = "decision"
                return picked
            print(
                f"[ILLUST_SECONDARY_REF] 판단 모델이 {source_label} 후보 제외(시각 부적합): "
                f"npc={char_name} prob={prob:.2f}"
            )
            return None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(
                f"[ILLUST_SECONDARY_REF] {source_label} 판단 모델 검증 실패 → 공식 출처 그대로 사용: "
                f"npc={char_name} error={type(exc).__name__}: {exc}"
            )
            return entry["found"]

    # Tier 1: Verified NamuWiki character article images (1-3 candidates).
    if namuwiki_list:
        namu_pool = [
            {"kind": "namuwiki", "found": item, "image_bytes": item["jpeg_bytes"]}
            for item in namuwiki_list[:NAMUWIKI_MAX_CANDIDATES]
        ]
        if len(namu_pool) == 1:
            picked = await _judge_verified_single(namu_pool[0])
            if picked is not None:
                return picked
        else:
            try:
                sheet_bytes = await asyncio.to_thread(
                    decision_representative.build_comparison_sheet_from_images,
                    [entry["image_bytes"] for entry in namu_pool],
                )
                panel_notes = "; ".join(
                    f"candidate_{idx} = {_candidate_provenance_label(entry, slot_idx=idx)}"
                    for idx, entry in enumerate(namu_pool, start=1)
                )
                state = (
                    f"The attached comparison sheet contains {len(namu_pool)} candidate panels from the "
                    f"verified NamuWiki character article (Candidate 1 to Candidate {len(namu_pool)}) for "
                    f"character '{char_name}'{work_context}.{desc_clue} Panel sources: {panel_notes}. "
                    "Select the single clearest upright solo FULL-BODY or outfit-visible standing reference "
                    "(avoid novel/book covers with extra characters or large title logos, monochrome scans, "
                    "and tight face-only crops when a full-body standing image is present)."
                )
                selected_idx, prob, _ = await decision_representative.select_chunk_with_decision_model(
                    count=len(namu_pool),
                    sheet_bytes=sheet_bytes,
                    state=state,
                    instructions=instructions,
                    task_key=DECISION_TASK_KEY,
                    call_name=f"2차 NPC 공식 원화 선정 · {char_name}",
                    metadata={
                        "character": char_name,
                        "source": "namuwiki_pool",
                        "candidate_count": len(namu_pool),
                    },
                    allow_none=True,
                    none_criteria=(
                        "Select none ONLY if EVERY NamuWiki panel is visually unusable (for example, all are "
                        "multi-character group shots/book covers with other characters, monochrome/grayscale, "
                        "chibi/SD, real-world photos/figures, or heavily obscured)."
                    ),
                )
                if selected_idx > 0:
                    chosen = namu_pool[selected_idx - 1]
                    picked = dict(chosen["found"])
                    picked["selected_by"] = "decision"
                    return picked
                print(
                    f"[ILLUST_SECONDARY_REF] 판단 모델이 나무위키 후보 전체 제외 → Bing/AniList 폴백 시도: "
                    f"npc={char_name} prob={prob:.2f}"
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(
                    f"[ILLUST_SECONDARY_REF] 나무위키 판단 모델 비교 실패 → 첫 번째 이미지 사용: "
                    f"npc={char_name} error={type(exc).__name__}: {exc}"
                )
                return namu_pool[0]["found"]

    # Tier 2: Bing + AniList combined comparison (prioritizing full-body/outfit-visible over AniList face crop).
    has_anilist = bool(anilist_found is not None and anilist_found.get("jpeg_bytes"))
    bing_limit = max(0, DECISION_MAX_CANDIDATES - (1 if has_anilist else 0))
    tier2_pool: list[dict[str, Any]] = [
        {"kind": "bing", "item": item, "image_bytes": item["thumb_bytes"]}
        for item in bing_candidates[:bing_limit]
        if item.get("thumb_bytes")
    ]
    if has_anilist and anilist_found is not None:
        tier2_pool.append({
            "kind": "anilist",
            "found": anilist_found,
            "image_bytes": anilist_found["jpeg_bytes"],
        })
    if not tier2_pool:
        return None

    if len(tier2_pool) == 1:
        only = tier2_pool[0]
        if only["kind"] == "anilist":
            return await _judge_verified_single(only)
        try:
            state = (
                f"Evaluate this single candidate image ({_candidate_provenance_label(only)}) "
                f"for character '{char_name}'{work_context}.{desc_clue} Decide whether it is a usable "
                "solo color character appearance reference matching the requested character."
            )
            usable, prob = await decision_representative.judge_image_with_decision_model(
                image_bytes=only["image_bytes"],
                state=state,
                instructions=instructions,
                true_criteria=(
                    "The image shows the matching character clearly alone in full color with readable hair color, "
                    "hairstyle, eye color, and canonical appearance suitable as a reference."
                ),
                false_criteria=(
                    "The image clearly depicts a different/mismatched character whose core physical traits "
                    "(hair color, skin tone, gender, or species) contradict the requested character, "
                    "is unrelated generic art or a different franchise, a multi-character group shot/duo, "
                    "a text-heavy character bio/profile card, a real-world photo/cosplay/figure/merchandise, "
                    "monochrome/grayscale/lineart, chibi/SD, back-view only, heavily obscured by text/effects, "
                    "or otherwise unusable as a solo color reference."
                ),
                task_key=DECISION_TASK_KEY,
                call_name=f"2차 NPC 참고 이미지 검증 · {char_name}",
                metadata={"character": char_name, "source": "bing"},
            )
            if not usable:
                print(
                    f"[ILLUST_SECONDARY_REF] 판단 모델이 웹 검색 후보 제외(단독/컬러/정체성 부적합): "
                    f"npc={char_name} prob={prob:.2f}"
                )
                return None
            return await _materialize_bing_candidate(session, only["item"], selected_by="decision")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(
                f"[ILLUST_SECONDARY_REF] 웹 검색 판단 모델 검증 실패 → 휴리스틱 폴백: "
                f"npc={char_name} error={type(exc).__name__}: {exc}"
            )
            return await _materialize_bing_candidate(session, only["item"], selected_by="heuristic")

    try:
        sheet_bytes = await asyncio.to_thread(
            decision_representative.build_comparison_sheet_from_images,
            [entry["image_bytes"] for entry in tier2_pool],
        )
        panel_notes = "; ".join(
            f"candidate_{idx} = {_candidate_provenance_label(entry)}"
            for idx, entry in enumerate(tier2_pool, start=1)
        )
        state = (
            f"The attached comparison sheet contains {len(tier2_pool)} candidate panels "
            f"(Candidate 1 to Candidate {len(tier2_pool)}) for character '{char_name}'{work_context}.{desc_clue} "
            f"Panel sources: {panel_notes}. "
            "Select the single clearest upright solo color FULL-BODY or outfit-visible standing reference "
            "matching the requested character (prefer full-body/waist-up showing the outfit over a tight "
            "face-only crop when both depict the right character), or select none if no panel is reliable."
        )
        selected_idx, prob, _ = await decision_representative.select_chunk_with_decision_model(
            count=len(tier2_pool),
            sheet_bytes=sheet_bytes,
            state=state,
            instructions=instructions,
            task_key=DECISION_TASK_KEY,
            call_name=f"2차 NPC 공식 원화 선정 · {char_name}",
            metadata={
                "character": char_name,
                "source": "tier2_pool",
                "candidate_count": len(tier2_pool),
            },
            allow_none=True,
            none_criteria=(
                "Select none if no panel is a reliable solo color reference matching the requested character—"
                "especially when every panel is unrelated generic art, a different character/franchise whose "
                "core physical traits (hair color, skin tone, gender, or species) contradict the requested "
                "character, a multi-character group shot, a text-heavy character bio/profile card, a real-world "
                "photo/cosplay/figure, monochrome/grayscale, chibi/SD, or back-view only."
            ),
        )
        if selected_idx == 0:
            print(
                f"[ILLUST_SECONDARY_REF] 판단 모델이 참고 원화 후보 전체 제외(단체샷/부적합): "
                f"npc={char_name} prob={prob:.2f}"
            )
            return None
        chosen = tier2_pool[selected_idx - 1]
        if chosen["kind"] == "anilist":
            picked = dict(chosen["found"])
            picked["selected_by"] = "decision"
            return picked
        found = await _materialize_bing_candidate(session, chosen["item"], selected_by="decision")
        if found is not None:
            return found
        if has_anilist and anilist_found is not None:
            return anilist_found
        return None
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        print(
            f"[ILLUST_SECONDARY_REF] 참고 원화 판단 모델 선별 실패 → 휴리스틱 폴백: "
            f"npc={char_name} error={type(exc).__name__}: {exc}"
        )
        if has_anilist and anilist_found is not None:
            return anilist_found
        return await _heuristic_pick_bing()


def _name_tokens_for_roster(raw: str) -> list[str]:
    cleaned = _clean_search_name(raw)
    out: list[str] = []
    for tok in re.split(r"[\s_\-]+", cleaned):
        norm = bot_name_tags.normalized(tok)
        if len(norm) >= 3 and norm not in _ROMAN_NUMERAL_TOKENS:
            out.append(norm)
    return out


def _token_ratio(left: str, right: str) -> float:
    raw_ratio = difflib.SequenceMatcher(None, left, right).ratio()
    if left.isascii() and right.isascii():
        folded_ratio = difflib.SequenceMatcher(
            None, left.replace("l", "r"), right.replace("l", "r")
        ).ratio()
        return max(raw_ratio, folded_ratio)
    return raw_ratio


def _match_anilist_roster_character(
    roster: list[dict[str, Any]],
    search_names: list[str],
    native_names: tuple[str, ...] | list[str] = (),
) -> dict[str, Any] | None:
    if not roster or (not search_names and not native_names):
        return None

    exact_keys: set[str] = set()
    for raw in (*search_names, *(native_names or ())):
        exact_keys.update(_name_match_keys(_clean_search_name(raw)))
        exact_keys.update(_name_match_keys(raw))

    query_token_lists = [
        toks for raw in search_names
        if (toks := _name_tokens_for_roster(raw))
    ]
    unique_query_token_lists: list[list[str]] = []
    seen_tl: set[tuple[str, ...]] = set()
    for toks in query_token_lists:
        key = tuple(toks)
        if key not in seen_tl:
            seen_tl.add(key)
            unique_query_token_lists.append(toks)

    scored_entries: list[tuple[int, float, dict[str, Any]]] = []
    single_token_hits: dict[str, list[dict[str, Any]]] = {}

    for entry in roster:
        if not isinstance(entry, dict):
            continue
        names = entry.get("name") or {}
        full_name = str(names.get("full") or "").strip()
        native_name = str(names.get("native") or "").strip()
        alt_names = [str(a or "").strip() for a in (names.get("alternative") or ()) if str(a or "").strip()]
        all_entry_names = [n for n in (full_name, native_name, *alt_names) if n]
        if not all_entry_names:
            continue

        full_keys = _name_match_keys(_clean_search_name(full_name)) | _name_match_keys(full_name)
        native_keys = _name_match_keys(_clean_search_name(native_name)) | _name_match_keys(native_name)
        alt_keys: set[str] = set()
        for ename in alt_names:
            alt_keys.update(_name_match_keys(_clean_search_name(ename)))
            alt_keys.update(_name_match_keys(ename))

        best_score = 0
        best_tiebreak = 0.0
        if exact_keys & full_keys:
            best_score = 100
            best_tiebreak = 1.0
        elif exact_keys & native_keys:
            best_score = 95
            best_tiebreak = 1.0
        elif exact_keys & alt_keys:
            best_score = 78
            best_tiebreak = 1.0
        if best_score < 95:
            entry_latin_names = [n for n in (full_name, *alt_names) if n and any(ch.isascii() and ch.isalpha() for ch in n)]
            for qtoks in unique_query_token_lists:
                for ename in entry_latin_names:
                    etoks = _name_tokens_for_roster(ename)
                    if not etoks:
                        continue
                    # Score 85: multi-token subset match (e.g. Romilda Garde <-> Romilda Garde Eldant).
                    shorter, longer = (qtoks, etoks) if len(qtoks) <= len(etoks) else (etoks, qtoks)
                    if len(shorter) >= 2:
                        remaining = list(longer)
                        ratios: list[float] = []
                        all_matched = True
                        for stok in shorter:
                            best_idx = -1
                            best_r = 0.0
                            for idx, ltok in enumerate(remaining):
                                r = 1.0 if stok == ltok else _token_ratio(stok, ltok)
                                if r > best_r:
                                    best_r = r
                                    best_idx = idx
                            if best_idx >= 0 and best_r >= 0.82:
                                ratios.append(best_r)
                                remaining.pop(best_idx)
                            else:
                                all_matched = False
                                break
                        if all_matched:
                            avg_r = sum(ratios) / len(ratios)
                            if (85, avg_r) > (best_score, best_tiebreak):
                                best_score, best_tiebreak = 85, avg_r
                            continue
                    # Score 75: multi-token fuzzy match (e.g. Darwen Brooke <-> Brooke Darwin).
                    if len(qtoks) >= 2 and len(etoks) >= 2 and abs(len(qtoks) - len(etoks)) <= 1:
                        # Option (a): at least one exact token (len >= 4) + paired remaining >= 0.72.
                        shared_exact = [t for t in qtoks if len(t) >= 4 and t in etoks]
                        if shared_exact:
                            q_rem = list(qtoks)
                            e_rem = list(etoks)
                            for tok in shared_exact:
                                if tok in q_rem and tok in e_rem:
                                    q_rem.remove(tok)
                                    e_rem.remove(tok)
                            if q_rem and e_rem:
                                pair_best = max(_token_ratio(qt, et) for qt in q_rem for et in e_rem)
                                if pair_best >= 0.72 and (75, pair_best) > (best_score, best_tiebreak):
                                    best_score, best_tiebreak = 75, pair_best
                        # Option (b): sorted-token overall ratio >= 0.86.
                        q_sorted = " ".join(sorted(qtoks))
                        e_sorted = " ".join(sorted(etoks))
                        overall = _token_ratio(q_sorted, e_sorted)
                        if overall >= 0.86 and (75, overall) > (best_score, best_tiebreak):
                            best_score, best_tiebreak = 75, overall

        if best_score > 0:
            scored_entries.append((best_score, best_tiebreak, entry))
        else:
            # Record single-token exact matches (len >= 4) for Score 70 fallback.
            for qtoks in unique_query_token_lists:
                if len(qtoks) != 1 or len(qtoks[0]) < 4:
                    continue
                qtok = qtoks[0]
                if any(
                    qtok in _name_tokens_for_roster(ename)
                    for ename in (full_name, *alt_names)
                ):
                    single_token_hits.setdefault(qtok, []).append(entry)

    if scored_entries:
        scored_entries.sort(key=lambda item: (-item[0], -item[1]))
        top_score = scored_entries[0][0]
        tied = [item for item in scored_entries if item[0] == top_score]
        if len(tied) == 1:
            return tied[0][2]
        # Allow tiebreak only when the second score is distinctly lower on tiebreak? No, require unique top score.
        return None

    unique_singles = [
        entries[0] for entries in single_token_hits.values() if len(entries) == 1
    ]
    if len(unique_singles) == 1:
        return unique_singles[0]
    return None


async def _fetch_anilist_media_roster(
    session: aiohttp.ClientSession,
    work_hint: str,
) -> list[dict[str, Any]]:
    norm_hint = bot_name_tags.normalized(work_hint)
    if not norm_hint:
        return []
    if norm_hint in _anilist_media_cache:
        return _anilist_media_cache[norm_hint]

    timeout = aiohttp.ClientTimeout(total=ANILIST_TIMEOUT_SEC)
    try:
        async with session.post(
            ANILIST_GRAPHQL_URL,
            json={"query": _ANILIST_MEDIA_ROSTER_QUERY, "variables": {"search": work_hint}},
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            timeout=timeout,
        ) as resp:
            if resp.status != 200:
                return []
            payload = await resp.json()
    except asyncio.CancelledError:
        raise
    except (asyncio.TimeoutError, aiohttp.ClientError, OSError, ValueError):
        return []

    media_list = (((payload or {}).get("data") or {}).get("Page") or {}).get("media") or []
    roster: list[dict[str, Any]] = []
    seen_char_keys: set[str] = set()
    for media in media_list:
        if not isinstance(media, dict):
            continue
        titles = media.get("title") or {}
        title_matched = False
        for key in ("romaji", "english", "native"):
            t_norm = bot_name_tags.normalized(str(titles.get(key) or ""))
            if t_norm and (norm_hint in t_norm or t_norm in norm_hint):
                title_matched = True
                break
        if not title_matched:
            continue
        nodes = ((media.get("characters") or {}).get("nodes")) or []
        for node in nodes:
            if not isinstance(node, dict):
                continue
            image_url = str(((node.get("image") or {}).get("large")) or "").strip()
            if not _is_valid_anilist_image_url(image_url):
                continue
            full_name = str(((node.get("name") or {}).get("full")) or "").strip()
            native_name = str(((node.get("name") or {}).get("native")) or "").strip()
            dedup_key = f"{bot_name_tags.normalized(full_name)}|{bot_name_tags.normalized(native_name)}"
            if dedup_key in seen_char_keys:
                continue
            seen_char_keys.add(dedup_key)
            roster.append(node)

    _anilist_media_cache[norm_hint] = roster
    return roster


async def _fetch_from_anilist(
    session: aiohttp.ClientSession,
    search_names: list[str] | str,
    work_hints: list[str],
    *,
    native_names: tuple[str, ...] | list[str] = (),
    char_desc: str = "",
    allow_unique_full_without_work: bool = False,
) -> dict[str, Any] | None:
    raw_list = [search_names] if isinstance(search_names, str) else list(search_names or ())
    cleaned_names: list[str] = []
    seen_names: set[str] = set()
    for raw in raw_list:
        cleaned = _clean_search_name(raw)
        norm = bot_name_tags.normalized(cleaned)
        if cleaned and norm and norm not in seen_names:
            seen_names.add(norm)
            cleaned_names.append(cleaned)
    hint_norms = list(dict.fromkeys(bot_name_tags.normalized(h) for h in work_hints if bot_name_tags.normalized(h)))
    desc_norm = bot_name_tags.normalized(char_desc)
    desc_seg_norms = _description_work_segments(char_desc)
    if not cleaned_names or not (hint_norms or desc_norm or allow_unique_full_without_work):
        return None

    query_keys: set[str] = set()
    for cname in (*cleaned_names, *(native_names or ())):
        query_keys.update(_name_match_keys(_clean_search_name(cname)))
        query_keys.update(_name_match_keys(cname))

    timeout = aiohttp.ClientTimeout(total=ANILIST_TIMEOUT_SEC)
    # First pass: direct character search (up to 2 distinct cleaned names), ranking full > native > alternative.
    direct_candidates: list[tuple[int, int, str, str]] = []
    seen_direct_urls: set[str] = set()
    unscoped_full_candidates: list[tuple[str, str]] = []
    seen_unscoped_urls: set[str] = set()
    order_idx = 0
    for query_name in cleaned_names[:2]:
        try:
            async with session.post(
                ANILIST_GRAPHQL_URL,
                json={"query": _ANILIST_QUERY, "variables": {"search": query_name}},
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                timeout=timeout,
            ) as resp:
                if resp.status != 200:
                    continue
                payload = await resp.json()
        except asyncio.CancelledError:
            raise
        except (asyncio.TimeoutError, aiohttp.ClientError, OSError, ValueError):
            continue

        chars = (((payload or {}).get("data") or {}).get("Page") or {}).get("characters") or []
        for char in chars:
            if not isinstance(char, dict):
                continue
            names = char.get("name") or {}
            full_name = str(names.get("full") or "").strip()
            native_name = str(names.get("native") or "").strip()
            alt_names = [str(a or "").strip() for a in (names.get("alternative") or ()) if str(a or "").strip()]
            full_keys = _name_match_keys(_clean_search_name(full_name)) | _name_match_keys(full_name)
            native_keys = _name_match_keys(_clean_search_name(native_name)) | _name_match_keys(native_name)
            alt_keys: set[str] = set()
            for cname in alt_names:
                alt_keys.update(_name_match_keys(_clean_search_name(cname)))
                alt_keys.update(_name_match_keys(cname))
            if full_keys & query_keys:
                match_score = 100
            elif native_keys & query_keys:
                match_score = 95
            elif alt_keys & query_keys:
                match_score = 70
            else:
                continue
            media_nodes = ((char.get("media") or {}).get("nodes")) or []
            media_matched = False
            for node in media_nodes:
                titles = (node or {}).get("title") or {}
                for key in ("romaji", "english", "native"):
                    if _series_matches_context(
                        str(titles.get(key) or ""), hint_norms, desc_norm, desc_seg_norms
                    ):
                        media_matched = True
                        break
                if media_matched:
                    break
            image_url = str(((char.get("image") or {}).get("large")) or "").strip()
            if not _is_valid_anilist_image_url(image_url):
                continue
            if media_matched:
                if image_url not in seen_direct_urls:
                    seen_direct_urls.add(image_url)
                    direct_candidates.append((match_score, -order_idx, full_name or query_name, image_url))
                    order_idx += 1
            elif allow_unique_full_without_work and not hint_norms and match_score == 100:
                if image_url not in seen_unscoped_urls:
                    seen_unscoped_urls.add(image_url)
                    unscoped_full_candidates.append((full_name or query_name, image_url))

        if any(item[0] >= 95 for item in direct_candidates):
            break

    if direct_candidates:
        direct_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, _, matched_label, image_url in direct_candidates[:2]:
            jpeg_bytes = await _download_and_normalize_image(session, image_url)
            if jpeg_bytes:
                return {
                    "source": "anilist",
                    "matched_tag": matched_label,
                    "tier": "anilist_official",
                    "jpeg_bytes": jpeg_bytes,
                    "item_id": "",
                    "selected_by": "heuristic",
                }
    elif allow_unique_full_without_work and len(unscoped_full_candidates) == 1:
        matched_label, image_url = unscoped_full_candidates[0]
        jpeg_bytes = await _download_and_normalize_image(session, image_url)
        if jpeg_bytes:
            return {
                "source": "anilist",
                "matched_tag": matched_label,
                "tier": "anilist_official",
                "jpeg_bytes": jpeg_bytes,
                "item_id": "",
                "selected_by": "heuristic",
            }

    # Second pass: work roster fallback (catches dropped surnames / spelling differences).
    for work_hint in list(dict.fromkeys(h.strip() for h in work_hints if str(h or "").strip()))[:2]:
        roster = await _fetch_anilist_media_roster(session, work_hint)
        if not roster:
            continue
        matched = _match_anilist_roster_character(roster, cleaned_names, native_names)
        if not matched:
            continue
        image_url = str(((matched.get("image") or {}).get("large")) or "").strip()
        if not _is_valid_anilist_image_url(image_url):
            continue
        jpeg_bytes = await _download_and_normalize_image(session, image_url)
        if jpeg_bytes:
            full_name = str(((matched.get("name") or {}).get("full")) or "").strip()
            return {
                "source": "anilist",
                "matched_tag": full_name or cleaned_names[0],
                "tier": "anilist_official",
                "jpeg_bytes": jpeg_bytes,
                "item_id": "",
                "selected_by": "heuristic",
            }
    return None


def _build_reference_entry(
    character_name: str,
    danbooru_tag: str,
    *,
    matched_tag: str,
    source: str,
    tier: str,
    jpeg_bytes: bytes,
    selected_by: str = "heuristic",
    item_id: str = "",
) -> dict[str, Any]:
    return {
        "character_name": character_name,
        "matched_tag": matched_tag,
        "danbooru_tag": danbooru_tag,
        "source": source,
        "tier": tier,
        "selected_by": selected_by,
        "item_id": item_id,
        "image_b64": base64.b64encode(jpeg_bytes).decode("ascii"),
        "image_mime": "image/jpeg",
        "label": (
            f"[REFERENCE IMAGE FOR NEW NPC: {character_name} ({matched_tag}, {tier})] "
            "Examine this image closely and transcribe all clearly visible canonical visual details into "
            "appearance, default_outfit, face_tags, eye_tags, and visual_context instead of over-summarizing "
            "into a few generic tags: hair color/length/style/bangs, eye color/shape, skin tone (if non-default), "
            "build, species traits (ears/horns/wings/tail), headwear/hair/forehead ornaments, collar/neckline/cutouts, "
            "garment silhouette/colors/trims, sleeves/gloves/armlets/bracelets, belts/ribbons, and legwear/footwear. "
            "Carry those exact visual details into any scene depicting their canonical look; omit transient pose, "
            "expression, framing, lighting, and background from reusable card fields. "
            "Still prioritize CURRENT narrative and trusted bot instructions for current scene clothing (outfit) "
            "or explicit canon deviations."
        ),
    }


def _extract_narrative_excerpt(
    narrative_context: str,
    candidate: dict[str, Any],
    max_chars: int = NARRATIVE_EXCERPT_MAX_CHARS,
) -> str:
    text = str(narrative_context or "").strip()
    if not text or max_chars <= 0:
        return ""
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    if not paragraphs:
        return ""

    needles: list[str] = []
    seen_needles: set[str] = set()
    raw_terms = [
        str(candidate.get("name") or "").strip(),
        str(candidate.get("name") or "").replace("_", " ").strip(),
        *[str(a or "").strip() for a in (candidate.get("aliases") or ())],
    ]
    for term in raw_terms:
        folded = term.casefold()
        if len(folded) >= 2 and folded not in seen_needles:
            seen_needles.add(folded)
            needles.append(folded)

    matched_indices: list[int] = []
    matched_set: set[int] = set()
    if needles:
        for idx, para in enumerate(paragraphs):
            para_cf = para.casefold()
            if any(needle in para_cf for needle in needles):
                for neighbor in (idx - 1, idx, idx + 1):
                    if 0 <= neighbor < len(paragraphs) and neighbor not in matched_set:
                        matched_set.add(neighbor)
                        matched_indices.append(neighbor)

    chosen_set: set[int] = set()
    used_chars = 0
    for idx in matched_indices:
        p_len = len(paragraphs[idx]) + (1 if chosen_set else 0)
        if used_chars + p_len > max_chars:
            if not chosen_set:
                chosen_set.add(idx)
                used_chars = max_chars
            break
        chosen_set.add(idx)
        used_chars += p_len

    if used_chars < 600:
        for idx, para in enumerate(paragraphs):
            if idx in chosen_set:
                continue
            p_len = len(para) + (1 if chosen_set else 0)
            if used_chars + p_len > max_chars:
                break
            chosen_set.add(idx)
            used_chars += p_len

    out_parts: list[str] = []
    total = 0
    for idx in sorted(chosen_set):
        para = paragraphs[idx]
        sep = 1 if out_parts else 0
        if total + sep + len(para) > max_chars:
            remain = max_chars - total - sep
            if remain > 40:
                out_parts.append(para[:remain].rstrip())
            break
        out_parts.append(para)
        total += sep + len(para)
    return "\n".join(out_parts)


async def _disambiguate_danbooru_tag_with_decision_model(
    candidate: dict[str, Any],
    tag_candidates: list[dict[str, Any]] | None,
    *,
    narrative_context: str = "",
    work_title: str = "",
    crossover_works: tuple[str, ...] | list[str] = (),
) -> tuple[dict[str, Any] | None, float]:
    """Use the System One decision model to disambiguate Danbooru character candidates."""
    if not isinstance(candidate, dict) or not tag_candidates:
        return None, 0.0

    excerpt = _extract_narrative_excerpt(narrative_context, candidate)
    raw_desc = str(candidate.get("description") or "").strip()
    has_meaningful_desc = bool(raw_desc and not raw_desc.startswith("Story character "))
    if not excerpt and not has_meaningful_desc:
        return None, 0.0

    shortlist: list[dict[str, Any]] = []
    seen_tags: set[str] = set()
    for match in _match_danbooru_tag_entries(candidate, tag_candidates):
        entry = match.get("entry")
        if not isinstance(entry, dict):
            continue
        tag = str(entry.get("tag") or "").strip()
        if tag and tag.casefold() not in seen_tags:
            seen_tags.add(tag.casefold())
            shortlist.append(entry)
        if len(shortlist) >= IDENTITY_DECISION_MAX_CANDIDATES:
            break
    if len(shortlist) < IDENTITY_DECISION_MAX_CANDIDATES:
        for entry in tag_candidates:
            if not isinstance(entry, dict):
                continue
            tag = str(entry.get("tag") or "").strip()
            if tag and tag.casefold() not in seen_tags:
                seen_tags.add(tag.casefold())
                shortlist.append(entry)
            if len(shortlist) >= IDENTITY_DECISION_MAX_CANDIDATES:
                break
    if not shortlist:
        return None, 0.0

    char_name = str(candidate.get("name") or "").strip()
    aliases = [str(a).strip() for a in (candidate.get("aliases") or ()) if str(a or "").strip()]
    source_work = str(candidate.get("source_work") or "").strip()
    state_lines: list[str] = []
    if work_title:
        state_lines.append(f"Active secondary work setting: {work_title}")
    elif crossover_works:
        state_lines.append(f"Active crossover works: {', '.join(crossover_works)}")
    state_lines.extend([
        "Character candidate to identify:",
        f"- Name: {char_name}",
    ])
    if aliases:
        state_lines.append(f"- Aliases: {', '.join(aliases)}")
    if source_work:
        state_lines.append(f"- Source work: {source_work}")
    if has_meaningful_desc:
        state_lines.append(f"- Description: {raw_desc}")
    if excerpt:
        state_lines.append(f"- Narrative excerpt:\n{excerpt}")
    state_lines.append("")
    state_lines.append("Candidate Danbooru character entries:")

    criteria: dict[str, str] = {}
    for idx, entry in enumerate(shortlist, start=1):
        key = f"candidate_{idx}"
        unescaped_tag = _unescape_danbooru_tag(str(entry.get("tag") or "").strip())
        entry_desc = str(entry.get("description") or "").strip()
        if entry_desc:
            state_lines.append(f"{key}: {unescaped_tag} — {entry_desc}")
        else:
            state_lines.append(f"{key}: {unescaped_tag}")
        criteria[key] = f"Matches {key} ({unescaped_tag})"
    criteria["none"] = (
        "Original character, a different character not listed above, "
        "or insufficient evidence to identify confidently."
    )

    instructions = (
        "Identify which candidate Danbooru character entry, if any, matches the described narrative character. "
        "Only pick a candidate when narrative clues (name, school or faction, abilities, signature weapons, "
        "role, or work setting) clearly identify that specific fictional character. "
        "Choose none if the character is original, unlisted, or ambiguous."
    )
    try:
        from modes import llm_service

        result = await llm_service.callSystemOne(
            state="\n".join(state_lines),
            questions={
                "matched_entry": {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": criteria,
                }
            },
            task_key=DECISION_TASK_KEY,
            call_name=f"2차 NPC 정체성 판별 · {char_name}",
        )
        ans = ((result or {}).get("answers") or {}).get("matched_entry") or {}
        choice = str(ans.get("choice") or "").strip()
        probs = ans.get("probabilities") if isinstance(ans.get("probabilities"), dict) else {}
        prob = float(probs.get(choice, 0.0) or 0.0)
        if choice.startswith("candidate_"):
            try:
                idx = int(choice.split("_", 1)[1])
            except (ValueError, IndexError):
                return None, prob
            if 1 <= idx <= len(shortlist) and prob >= IDENTITY_DECISION_MIN_PROB:
                return dict(shortlist[idx - 1]), prob
        return None, prob
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        print(
            f"[ILLUST_SECONDARY_REF] 판단 모델 정체성 판별 실패(스킵): "
            f"npc={char_name} error={type(exc).__name__}: {exc}"
        )
        return None, 0.0


async def fetch_secondary_npc_reference_images(
    candidates: list[dict[str, Any]] | None,
    name_tag_candidates: dict[str, list[dict[str, Any]]] | None,
    *,
    toggles: dict[str, Any] | None = None,
    narrative_context: str = "",
    max_images: int = MAX_TOTAL_IMAGES_PER_CALL,
) -> list[dict[str, Any]]:
    """Fetch canonical reference images for confident secondary-work NPC candidates."""
    if not candidates or max_images <= 0:
        return []
    if not bool((toggles or {}).get("npc_secondary_reference_image_enabled", False)):
        return []

    resolved = illustration_prompt_builders.resolve_bot_secondary_settings(toggles)
    work_title = resolved["secondary_work_title"]
    crossover_works = illustration_prompt_builders.parse_crossover_works(resolved["secondary_crossover_works"])
    decision_enabled = (
        bool((toggles or {}).get("npc_secondary_reference_decision_enabled", False))
        and _decision_model_available()
    )

    planned: list[tuple[dict[str, Any], str, str, bool, str]] = []
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        name = str(cand.get("name") or "").strip()
        if not name:
            continue
        cand_tags = (name_tag_candidates or {}).get(name)
        selected = select_confident_danbooru_tag(
            cand,
            cand_tags,
            secondary_work_title=work_title,
            crossover_works=crossover_works,
        )
        if selected is None and decision_enabled and cand_tags:
            selected, id_prob = await _disambiguate_danbooru_tag_with_decision_model(
                cand,
                cand_tags,
                narrative_context=narrative_context,
                work_title=work_title,
                crossover_works=crossover_works,
            )
            if selected is not None:
                print(
                    f"[ILLUST_SECONDARY_REF] 판단 모델 정체성 확정: "
                    f"npc={name} tag={selected['tag']} prob={id_prob:.2f}"
                )
        if selected is not None:
            planned.append((
                cand,
                str(selected["tag"]).strip(),
                str(selected.get("description") or ""),
                False,
                str(cand.get("source_work") or "").strip() or work_title,
            ))
        else:
            explicit_work = str(cand.get("source_work") or "").strip() or work_title
            latin_names = _candidate_latin_names(cand)
            if (
                explicit_work
                and explicit_work.casefold() not in _INVALID_EXPLICIT_WORKS
                and latin_names
            ):
                planned.append((cand, "", "", True, explicit_work))
            else:
                continue
        if len(planned) >= max_images:
            break

    if not planned:
        return []

    results: list[dict[str, Any]] = []
    session: aiohttp.ClientSession | None = None
    try:
        for cand, danbooru_tag, selected_desc, _, explicit_work in planned:
            char_name = str(cand["name"]).strip()
            latin_names = _candidate_latin_names(cand)
            primary_latin = latin_names[0] if latin_names else _clean_search_name(char_name)
            label_tag = danbooru_tag or primary_latin

            if session is None:
                session = aiohttp.ClientSession()
            source_work = str(cand.get("source_work") or "").strip()
            qualifier = _unescape_danbooru_tag(_extract_tag_work_qualifier(danbooru_tag)) if danbooru_tag else ""
            base = _unescape_danbooru_tag(bot_name_tags.strip_tag_work_qualifier(danbooru_tag)) if danbooru_tag else ""
            bing_primary_name = _clean_search_name(base) or primary_latin
            search_names = _candidate_search_names(base, cand)
            native_names = _candidate_non_ascii_names(cand)
            korean_work, danbooru_korean_names = _extract_korean_danbooru_clues(selected_desc)
            namu_korean_names = list(dict.fromkeys([
                *danbooru_korean_names,
                *native_names,
            ]))
            work_hints = list(dict.fromkeys(
                h for h in (source_work, explicit_work, qualifier, work_title, *crossover_works) if h
            ))
            work_label = work_hints[0] if work_hints else korean_work
            char_desc = str(cand.get("description") or "").strip()[:220]
            danbooru_base_tokens = [tok for tok in re.split(r"[\s_\-]+", _clean_search_name(base)) if tok]
            allow_unique_full_without_work = bool(danbooru_tag and len(danbooru_base_tokens) >= 2)

            async def _empty_anilist() -> dict[str, Any] | None:
                return None

            namu_coro = _fetch_from_namuwiki(
                session,
                korean_names=namu_korean_names,
                latin_names=search_names,
                korean_work=korean_work,
                work_hints=work_hints,
            )
            if search_names and (work_hints or char_desc or allow_unique_full_without_work):
                anilist_coro = _fetch_from_anilist(
                    session,
                    search_names,
                    work_hints,
                    native_names=native_names,
                    char_desc=char_desc,
                    allow_unique_full_without_work=allow_unique_full_without_work,
                )
            else:
                anilist_coro = _empty_anilist()

            namu_candidates, ani = await asyncio.gather(namu_coro, anilist_coro)
            found = None
            if namu_candidates:
                found = await _select_reference_candidate(
                    session,
                    namu_candidates,
                    [],
                    None,
                    char_name=char_name,
                    char_desc=char_desc,
                    work_label=work_label,
                    decision_enabled=decision_enabled,
                )
            if found is None:
                bing_candidates = await _fetch_bing_candidates(
                    session,
                    primary_name=bing_primary_name,
                    candidate=cand,
                    work_label=work_label,
                    char_desc=char_desc,
                    korean_work=korean_work,
                    korean_names=namu_korean_names,
                    work_hints=work_hints,
                )
                if bing_candidates or ani is not None:
                    found = await _select_reference_candidate(
                        session,
                        [],
                        bing_candidates,
                        ani,
                        char_name=char_name,
                        char_desc=char_desc,
                        work_label=work_label,
                        decision_enabled=decision_enabled,
                    )

            if found is None:
                print(f"[ILLUST_SECONDARY_REF] 참고 이미지 없음: npc={char_name} tag={label_tag}")
                continue

            results.append(_build_reference_entry(
                char_name,
                label_tag,
                matched_tag=found["matched_tag"],
                source=found["source"],
                tier=found["tier"],
                jpeg_bytes=found["jpeg_bytes"],
                selected_by=str(found.get("selected_by") or "heuristic"),
                item_id=str(found.get("item_id") or ""),
            ))
            print(
                f"[ILLUST_SECONDARY_REF] 참고 이미지 확보: npc={char_name} "
                f"tag={label_tag} source={found['source']} tier={found['tier']} "
                f"selected_by={found.get('selected_by', 'heuristic')}"
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        print(f"[ILLUST_SECONDARY_REF] 참고 이미지 조회 오류(무시하고 계속): {type(exc).__name__}: {exc}")
    finally:
        if session is not None:
            with contextlib.suppress(Exception):
                await session.close()
    return results


async def prepare_secondary_npc_references(
    candidates: list[dict[str, Any]] | None,
    *,
    toggles: dict[str, Any] | None = None,
    name_tag_lookup_targets: list[dict[str, Any]] | None = None,
    narrative_context: str = "",
    fetch_images: bool = True,
    max_images: int = MAX_TOTAL_IMAGES_PER_CALL,
    record_flow: bool = True,
    flow_parent_node_ids: tuple[str, ...] | list[str] | None = None,
    flow_target_node_id: str | None = None,
    flow_advance_frontier: bool = True,
    flow_layout_order_base: int = 0,
) -> dict[str, Any]:
    """Run unified Danbooru tag lookup, reference image fetch, and flow recording."""
    lookup_targets = (
        list(name_tag_lookup_targets)
        if name_tag_lookup_targets is not None
        else list(candidates or ())
    )
    if not lookup_targets:
        return {
            "name_tag_candidates": None,
            "ref_entries": [],
            "ref_node_ids": [],
            "vision_images": [],
        }

    from modes import illustration_npc as _npc_mod

    resolved_secondary = illustration_prompt_builders.resolve_bot_secondary_settings(toggles or {})
    work_title = resolved_secondary["secondary_work_title"]
    crossover = (
        resolved_secondary["secondary_mode"] == "crossover"
        or not work_title
    )
    if crossover:
        name_tag_candidates = await asyncio.to_thread(
            _npc_mod._find_name_tag_candidates,
            lookup_targets,
            "",
            work_hints=illustration_prompt_builders.parse_crossover_works(
                resolved_secondary["secondary_crossover_works"]
            ),
        )
    else:
        name_tag_candidates = await asyncio.to_thread(
            _npc_mod._find_name_tag_candidates,
            lookup_targets,
            work_title,
        )

    ref_entries: list[dict[str, Any]] = []
    ref_node_ids: list[str] = []
    vision_images: list[tuple[str, str, str]] = []
    if (
        fetch_images
        and candidates
        and bool((toggles or {}).get("npc_secondary_reference_image_enabled", False))
    ):
        ref_entries = await fetch_secondary_npc_reference_images(
            list(candidates),
            name_tag_candidates or {},
            toggles=toggles,
            narrative_context=narrative_context,
            max_images=max_images,
        )
        if ref_entries and record_flow:
            import illustration_flow

            ref_node_ids = illustration_flow.record_secondary_reference_images(
                ref_entries,
                parent_node_ids=flow_parent_node_ids,
                target_node_id=flow_target_node_id,
                advance_frontier=flow_advance_frontier,
                layout_order_base=flow_layout_order_base,
            )
        vision_images = [
            (entry["image_b64"], entry["image_mime"], entry["label"])
            for entry in ref_entries
        ]

    return {
        "name_tag_candidates": name_tag_candidates,
        "ref_entries": ref_entries,
        "ref_node_ids": ref_node_ids,
        "vision_images": vision_images,
    }
