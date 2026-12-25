"""Best-effort static extraction and retrieval of RisuAI asset Regex/CBS and Lua rules."""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import re
import struct
import threading
import zipfile

# RisuAI RISUM RPack decode table (matches src/settings_ui/src/archiveAssetScripts.ts).
RPACK_DECODE_MAP = bytes([
    44, 247, 132, 139, 201, 101, 251, 182, 159, 174, 179, 3, 45, 1, 105, 116,
    31, 228, 163, 236, 238, 92, 52, 33, 147, 74, 15, 106, 226, 98, 2, 158,
    34, 156, 253, 60, 252, 113, 199, 198, 173, 89, 103, 5, 112, 109, 138, 68,
    18, 250, 36, 134, 95, 175, 209, 122, 71, 206, 254, 80, 99, 221, 81, 6,
    111, 24, 224, 82, 168, 9, 157, 86, 115, 76, 184, 83, 108, 195, 160, 14,
    25, 207, 62, 13, 126, 7, 50, 104, 70, 234, 72, 249, 153, 46, 171, 164,
    73, 32, 94, 85, 53, 56, 12, 188, 211, 177, 88, 22, 121, 40, 10, 26,
    225, 242, 205, 196, 57, 219, 162, 186, 96, 114, 118, 125, 149, 239, 127, 200,
    192, 222, 55, 148, 191, 181, 20, 129, 146, 37, 69, 172, 231, 245, 102, 167,
    43, 54, 90, 193, 19, 227, 75, 58, 232, 141, 131, 27, 124, 39, 176, 154,
    66, 235, 135, 170, 220, 84, 142, 120, 38, 210, 87, 41, 212, 183, 248, 47,
    143, 137, 117, 240, 65, 119, 194, 30, 255, 216, 21, 17, 229, 4, 151, 23,
    243, 49, 208, 155, 0, 215, 202, 180, 79, 42, 59, 217, 178, 107, 218, 93,
    161, 63, 48, 97, 189, 145, 61, 78, 230, 223, 190, 77, 130, 140, 29, 35,
    16, 152, 100, 244, 133, 51, 123, 144, 67, 187, 169, 136, 241, 214, 165, 28,
    246, 204, 110, 185, 91, 11, 150, 237, 213, 233, 197, 203, 8, 166, 128, 64,
])
_RPACK_TRANS = bytes.maketrans(bytes(range(256)), RPACK_DECODE_MAP)

_MAX_ARCHIVE_SOURCES = 32
_MAX_REGEXES_PER_SOURCE = 200
_MAX_LUA_PER_SOURCE = 32
_MAX_REGEX_FIELD_CHARS = 4000
_MAX_LUA_CHARS = 200_000
_MAX_METADATA_SIZE = 32 * 1024 * 1024
_CACHE_MAX_ENTRIES = 64

_STYLE_BLOCK_RE = re.compile(r"<style\b[^>]*>[\s\S]*?</style>", re.IGNORECASE)
_HTML_ERROR_BLOCK_RE = re.compile(
    r"\{\{#if\s+\{\{equal::\{\{get(?:temp)?var::asset_found\}\}::0\}\}\s*\}\}[\s\S]*?\{\{/if\}\}",
    re.IGNORECASE,
)
_WARN_DIV_RE = re.compile(r"<div\b[^>]*>[^<]*(?:⚠️|Asset Error|찾을\s*수\s*없)[\s\S]*?</div>", re.IGNORECASE)
_CSS_LINE_PROP_RE = re.compile(r"\{[^{}]*:[^;{}]+;[^{}]*:[^;{}]+[;}]")

_ASSET_REGEX_MARKER_RE = re.compile(
    r"<img\b|\{\{(?:raw|img|asset)::|module_assetlist|assetlist|\.(?:avif|webp|png|jpe?g|gif|bmp)\b",
    re.IGNORECASE,
)
_EXT_RE = re.compile(r"\.(avif|webp|png|jpe?g|gif|bmp)$", re.IGNORECASE)
_CBS_VAR_RE = re.compile(r"\{\{get(?:global)?var::([A-Za-z0-9_.-]{1,80})\}\}")
_CBS_TEMPVAR_SET_RE = re.compile(
    r"\{\{settempvar::([A-Za-z0-9_.-]{1,80})::([^{}]*\{\{get(?:global)?var::([A-Za-z0-9_.-]{1,80})\}\}[^{}]*)\}\}"
)
_ASSET_VAR_CONCAT_RE = re.compile(
    r"(?:\$1|\{\{gettempvar::[A-Za-z0-9_.-]+\}\}|\{\{get(?:global)?var::[A-Za-z0-9_.-]+\}\})"
    r"\s*(?:\{\{get(?:global)?var::([A-Za-z0-9_.-]{1,80})\}\}|\{\{gettempvar::([A-Za-z0-9_.-]{1,80})\}\})"
    r"(?:\.(?:avif|webp|png|jpe?g|gif|bmp))?",
    re.IGNORECASE,
)
_EXT_PRECEDED_BY_VAR_RE = re.compile(
    r"\{\{(get(?:global)?var|gettempvar)::([A-Za-z0-9_.-]{1,80})\}\}\.(?:avif|webp|png|jpe?g|gif|bmp)\b",
    re.IGNORECASE,
)
_LUA_VAR_WRITE_RE = re.compile(
    r"\b(?:setChatVar|setState|setVar|setGlobalVar|setVarIfChanged)\s*\([^,]+,\s*[\"']([A-Za-z0-9_.-]{1,80})[\"']\s*,\s*([^,\)\n]+)",
)
_LUA_QUOTED_STR_RE = re.compile(r"[\"']([A-Za-z0-9_.-]{1,80})[\"']")
_LUA_ASSIGN_KEY_VAL_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]{2,63})\s*=\s*(?:\"([^\"\n]{1,120})\"|'([^'\n]{1,120})')"
)
_LUA_ASSET_TERM_RE = re.compile(
    r"\b(?:asset|outfit|costume|season|suffix|prefix|uniform|casual|form|stage|state|portrait|sprite|image|img|raw::|assetId)\b",
    re.IGNORECASE,
)
_LUA_TABLE_ASSET_RE = re.compile(
    r"(?:raw::|img::|assetId\s*=|\burl\s*=|\.(?:avif|webp|png|jpe?g|gif|bmp)\b)",
    re.IGNORECASE,
)
_SPLIT_TOKEN_RE = re.compile(r"[_\s.\-*]+")

_IGNORED_CBS_VARS = frozenset({
    "lang", "language", "asset_mode", "fold", "folding", "lite",
    "nsfw_mode", "nsfw", "chat_index", "lastmessageid", "asset_found",
    "asset_in", "asset_find", "font", "theme",
})
_GENERIC_AXIS_TOKENS = frozenset({
    "card", "default", "normal", "base", "main", "img", "image", "char", "npc",
    "sf", "sfw", "nsfw", "bg", "icon", "ui", "misc", "other", "all",
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "0",
})
_PREFERRED_REGEX_TYPES = {"editdisplay": 2, "editoutput": 2, "editprocess": 1, "": 1}

_archive_cache_lock = threading.Lock()
_archive_scripts_cache: OrderedDict[tuple, list[dict]] = OrderedDict()


def decode_risum_metadata_from_bytes(
    raw: bytes,
    *,
    max_metadata_size: int = _MAX_METADATA_SIZE,
) -> dict | None:
    """Decode a RISUM header + metadata JSON chunk without failing on invalid inputs."""
    try:
        if not isinstance(raw, (bytes, bytearray, memoryview)) or len(raw) < 6:
            return None
        if raw[0] != 111 or raw[1] != 0:
            return None
        metadata_len = struct.unpack_from("<I", raw, 2)[0]
        if metadata_len <= 0 or metadata_len > max_metadata_size:
            return None
        if 6 + metadata_len > len(raw):
            return None
        encoded = bytes(raw[6:6 + metadata_len])
        doc = json.loads(encoded.translate(_RPACK_TRANS).decode("utf-8"))
        if not isinstance(doc, dict) or doc.get("type") != "risuModule":
            return None
        module = doc.get("module")
        return module if isinstance(module, dict) else None
    except Exception:
        return None


def decode_risum_metadata_from_file(
    path: Path,
    *,
    max_metadata_size: int = _MAX_METADATA_SIZE,
) -> dict | None:
    """Read only the RISUM header and metadata block from disk (skipping image payloads)."""
    try:
        with open(path, "rb") as handle:
            header = handle.read(6)
            if len(header) < 6 or header[0] != 111 or header[1] != 0:
                return None
            metadata_len = struct.unpack("<I", header[2:6])[0]
            if metadata_len <= 0 or metadata_len > max_metadata_size:
                return None
            metadata_raw = handle.read(metadata_len)
            if len(metadata_raw) != metadata_len:
                return None
        doc = json.loads(metadata_raw.translate(_RPACK_TRANS).decode("utf-8"))
        if not isinstance(doc, dict) or doc.get("type") != "risuModule":
            return None
        module = doc.get("module")
        return module if isinstance(module, dict) else None
    except Exception:
        return None


def _strip_large_style_blocks(text: str, *, threshold: int = 200) -> str:
    def _replace(match: re.Match[str]) -> str:
        return "" if len(match.group(0)) > threshold else match.group(0)

    return _STYLE_BLOCK_RE.sub(_replace, text)


def _is_css_or_html_heavy_line(line: str) -> bool:
    if len(line) <= 400:
        return False
    lowered = line.lower()
    if "<style" in lowered or "</style>" in lowered or "@keyframes" in lowered or "@font-face" in lowered:
        return True
    if lowered.count("background:") + lowered.count("position:") + lowered.count("border-radius:") + lowered.count("transform:") >= 2:
        return True
    if _CSS_LINE_PROP_RE.search(line) and not re.search(r"\b(?:setChatVar|setState|setVar|getText|getVar|getChatVar|assetId)\b", line):
        return True
    return False


def _filter_lua_code(code: str, *, max_chars: int = _MAX_LUA_CHARS) -> str:
    if not code:
        return ""
    if len(code) > 150_000:
        kept = [line for line in code.splitlines() if not _is_css_or_html_heavy_line(line)]
        code = "\n".join(kept)
    if len(code) > max_chars:
        code = code[:max_chars]
    return code


def _extract_regexes_from_list(raw_list) -> list[dict]:
    if not isinstance(raw_list, list):
        return []
    regexes: list[dict] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        regex_type = str(item.get("type") or "").strip().lower()
        if regex_type == "disabled":
            continue
        pattern_in = str(item.get("in") or "")
        replace_out = _strip_large_style_blocks(str(item.get("out") or ""))
        if not pattern_in and not replace_out:
            continue
        comment = str(item.get("comment") or "").strip()[:160]
        regexes.append({
            "comment": comment,
            "type": regex_type,
            "in": pattern_in[:_MAX_REGEX_FIELD_CHARS],
            "out": replace_out[:_MAX_REGEX_FIELD_CHARS],
        })
        if len(regexes) >= _MAX_REGEXES_PER_SOURCE:
            break
    return regexes


def _extract_lua_from_triggers(raw_triggers) -> list[dict]:
    if not isinstance(raw_triggers, list):
        return []
    scripts: list[dict] = []
    for trigger in raw_triggers:
        if not isinstance(trigger, dict):
            continue
        trigger_comment = str(trigger.get("comment") or "").strip()[:160]
        trigger_type = str(trigger.get("type") or "").strip()[:40]
        effects = trigger.get("effect")
        if not isinstance(effects, list):
            continue
        for effect in effects:
            if not isinstance(effect, dict):
                continue
            effect_type = str(effect.get("type") or "").strip().lower()
            code = effect.get("code")
            if not isinstance(code, str) or not code.strip():
                continue
            if effect_type and effect_type != "triggerlua":
                continue
            filtered = _filter_lua_code(code)
            if not filtered.strip():
                continue
            scripts.append({
                "comment": trigger_comment,
                "type": trigger_type,
                "code": filtered,
            })
            if len(scripts) >= _MAX_LUA_PER_SOURCE:
                return scripts
    return scripts


def normalize_asset_scripts_payload(raw_scripts) -> list[dict]:
    """Validate and normalize client-supplied or archive-extracted script sources."""
    if not isinstance(raw_scripts, list):
        return []
    normalized: list[dict] = []
    for entry in raw_scripts:
        if not isinstance(entry, dict):
            continue
        source = str(entry.get("source") or "").strip()[:240]
        regexes = _extract_regexes_from_list(entry.get("regexes"))
        lua_scripts: list[dict] = []
        raw_lua = entry.get("lua_scripts")
        if isinstance(raw_lua, list):
            for item in raw_lua:
                if not isinstance(item, dict):
                    continue
                code = item.get("code")
                if not isinstance(code, str) or not code.strip():
                    continue
                filtered = _filter_lua_code(code)
                if not filtered.strip():
                    continue
                lua_scripts.append({
                    "comment": str(item.get("comment") or "").strip()[:160],
                    "type": str(item.get("type") or "").strip()[:40],
                    "code": filtered,
                })
                if len(lua_scripts) >= _MAX_LUA_PER_SOURCE:
                    break
        if regexes or lua_scripts:
            normalized.append({
                "source": source,
                "regexes": regexes,
                "lua_scripts": lua_scripts,
            })
            if len(normalized) >= _MAX_ARCHIVE_SOURCES:
                break
    return normalized


def _extract_source_from_module(module: dict, source: str) -> dict | None:
    regexes = _extract_regexes_from_list(module.get("regex"))
    lua_scripts = _extract_lua_from_triggers(module.get("trigger"))
    if not regexes and not lua_scripts:
        return None
    return {"source": source, "regexes": regexes, "lua_scripts": lua_scripts}


def load_bot_archive_asset_scripts(bot_dir: Path) -> list[dict]:
    """Load asset Regex/Lua scripts from saved archives inside a bot directory (cached)."""
    from modes.bot_archives import BotArchiveStore

    resolved_dir = Path(bot_dir).resolve()
    if not resolved_dir.is_dir():
        return []
    try:
        archives = BotArchiveStore(resolved_dir).list()
    except Exception as exc:
        print(f"[ARCHIVE_SCRIPTS] 아카이브 목록 조회 실패: dir={resolved_dir}, error={exc}")
        return []
    if not archives:
        return []

    archive_files: list[tuple[dict, Path, int, int]] = []
    for entry in archives:
        if not isinstance(entry, dict):
            continue
        stored_name = str(entry.get("stored_name") or "").strip()
        if not stored_name:
            continue
        path = (resolved_dir / stored_name).resolve()
        if path.parent != resolved_dir or not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in {".charx", ".risum"}:
            continue
        try:
            st = path.stat()
        except OSError:
            continue
        archive_files.append((entry, path, st.st_mtime_ns, st.st_size))

    cache_key = (
        str(resolved_dir),
        tuple((path.name, mtime_ns, size) for _entry, path, mtime_ns, size in archive_files),
    )
    with _archive_cache_lock:
        cached = _archive_scripts_cache.get(cache_key)
        if cached is not None:
            _archive_scripts_cache.move_to_end(cache_key)
            return cached

    sources: list[dict] = []
    for entry, path, _mtime_ns, _size in archive_files:
        kind_label = "봇" if entry.get("kind") == "bot" else "모듈"
        filename = str(entry.get("filename") or path.name)
        label = f"{kind_label}/{filename}"
        suffix = path.suffix.lower()
        try:
            if suffix == ".risum":
                module = decode_risum_metadata_from_file(path)
                if module is not None:
                    src = _extract_source_from_module(module, label)
                    if src is not None:
                        sources.append(src)
            elif suffix == ".charx":
                with zipfile.ZipFile(path, "r") as zf:
                    names = set(zf.namelist())
                    if "card.json" in names:
                        info = zf.getinfo("card.json")
                        if info.file_size <= _MAX_METADATA_SIZE:
                            card = json.loads(zf.read("card.json").decode("utf-8"))
                            data = card.get("data") if isinstance(card, dict) and isinstance(card.get("data"), dict) else card
                            risu = ((data.get("extensions") or {}).get("risuai") or {}) if isinstance(data, dict) else {}
                            if isinstance(risu, dict):
                                regexes = _extract_regexes_from_list(risu.get("customScripts"))
                                lua_scripts = _extract_lua_from_triggers(risu.get("triggerscript"))
                                if regexes or lua_scripts:
                                    sources.append({
                                        "source": label,
                                        "regexes": regexes,
                                        "lua_scripts": lua_scripts,
                                    })
                    if "module.risum" in names:
                        info = zf.getinfo("module.risum")
                        if info.file_size <= _MAX_METADATA_SIZE:
                            module = decode_risum_metadata_from_bytes(zf.read("module.risum"))
                            if module is not None:
                                src = _extract_source_from_module(module, f"{label}/module.risum")
                                if src is not None:
                                    sources.append(src)
        except Exception as exc:
            print(f"[ARCHIVE_SCRIPTS] 스크립트 추출 실패(무시): archive={path.name}, error={exc}")
        if len(sources) >= _MAX_ARCHIVE_SOURCES:
            break

    with _archive_cache_lock:
        _archive_scripts_cache[cache_key] = sources
        _archive_scripts_cache.move_to_end(cache_key)
        while len(_archive_scripts_cache) > _CACHE_MAX_ENTRIES:
            _archive_scripts_cache.popitem(last=False)
    return sources


def _collect_asset_regex_vars(regexes: list[dict]) -> tuple[list[str], set[str]]:
    """Return (ordered CBS var names, suffix-position var names) referenced by asset regexes."""
    all_vars: list[str] = []
    seen_vars: set[str] = set()
    suffix_vars: set[str] = set()

    def _add_var(name: str, *, is_suffix: bool = False) -> None:
        cleaned = name.strip()
        if not cleaned or cleaned.casefold() in _IGNORED_CBS_VARS:
            return
        if cleaned not in seen_vars:
            seen_vars.add(cleaned)
            all_vars.append(cleaned)
        if is_suffix:
            suffix_vars.add(cleaned)

    for rx in regexes:
        rx_in = rx.get("in") or ""
        rx_out = rx.get("out") or ""
        if not _ASSET_REGEX_MARKER_RE.search(f"{rx_in}\n{rx_out}"):
            continue
        temp_to_var: dict[str, str] = {}
        for m in _CBS_TEMPVAR_SET_RE.finditer(rx_out):
            temp_name, _expr, var_name = m.group(1), m.group(2), m.group(3)
            temp_to_var[temp_name] = var_name
        for m in _CBS_VAR_RE.finditer(rx_out):
            _add_var(m.group(1))
        for m in _ASSET_VAR_CONCAT_RE.finditer(rx_out):
            gvar, tvar = m.group(1), m.group(2)
            if gvar:
                _add_var(gvar, is_suffix=True)
            elif tvar and tvar in temp_to_var:
                _add_var(temp_to_var[tvar], is_suffix=True)
        for m in _EXT_PRECEDED_BY_VAR_RE.finditer(rx_out):
            kind, name = m.group(1).lower(), m.group(2)
            if kind == "gettempvar":
                if name in temp_to_var:
                    _add_var(temp_to_var[name], is_suffix=True)
            else:
                _add_var(name, is_suffix=True)
    return all_vars, suffix_vars


def extract_script_suffix_candidates(script_sources: list[dict]) -> list[str]:
    """Return short non-digit string literals assigned in Lua to regex suffix variables."""
    sources = normalize_asset_scripts_payload(script_sources)
    if not sources:
        return []
    suffix_vars: set[str] = set()
    all_lua: list[str] = []
    for src in sources:
        _all_v, svars = _collect_asset_regex_vars(src["regexes"])
        suffix_vars.update(svars)
        for lua_item in src["lua_scripts"]:
            all_lua.append(lua_item["code"])
    if not suffix_vars or not all_lua:
        return []

    candidates: list[str] = []
    seen: set[str] = set()

    def _add(raw_val: str) -> None:
        val = raw_val.strip()
        if not val or len(val) > 16 or val.isdigit():
            return
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", val):
            return
        cf = val.casefold()
        if cf not in seen:
            seen.add(cf)
            candidates.append(val)

    for code in all_lua:
        local_aliases: set[str] = set()
        for m in _LUA_VAR_WRITE_RE.finditer(code):
            var_name, rhs = m.group(1), m.group(2).strip()
            if var_name not in suffix_vars:
                continue
            q = _LUA_QUOTED_STR_RE.fullmatch(rhs)
            if q:
                _add(q.group(1))
            elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", rhs):
                local_aliases.add(rhs)
        for alias in local_aliases:
            pat = re.compile(rf"\b{re.escape(alias)}\s*=\s*([\"'])([A-Za-z0-9_-]{{1,16}})\1")
            for m in pat.finditer(code):
                _add(m.group(2))
    return candidates[:24]


def _compact_regex_output(rx_out: str, *, max_len: int = 600) -> str:
    text = _strip_large_style_blocks(rx_out, threshold=80)
    text = _HTML_ERROR_BLOCK_RE.sub("", text)
    text = _WARN_DIV_RE.sub("", text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) > max_len:
        text = text[:max_len].rstrip() + " ..."
    return text


def _collect_query_clues(
    character_name: str = "",
    aliases=(),
    asset_summary: dict | None = None,
    sample_filenames=(),
) -> tuple[set[str], set[str], list[str], bool]:
    axis_tokens: set[str] = set()
    has_numeric_variants = False
    if isinstance(asset_summary, dict):
        for group in (asset_summary.get("state_groups") or ()):
            if not isinstance(group, dict):
                continue
            if group.get("is_numeric_variant"):
                has_numeric_variants = True
            vtok = str(group.get("variant_token") or "").strip().casefold()
            if len(vtok) >= 2 and vtok not in _GENERIC_AXIS_TOKENS and not vtok.isdigit():
                axis_tokens.add(vtok)
            key = str(group.get("key") or "")
            for tok in _SPLIT_TOKEN_RE.split(key):
                t = tok.strip().casefold()
                if len(t) >= 3 and t not in _GENERIC_AXIS_TOKENS and not t.isdigit():
                    axis_tokens.add(t)
        for group in (asset_summary.get("other_groups") or ())[:20]:
            if not isinstance(group, dict):
                continue
            key = str(group.get("key") or "")
            for tok in _SPLIT_TOKEN_RE.split(key):
                t = tok.strip().casefold()
                if len(t) >= 3 and t not in _GENERIC_AXIS_TOKENS and not t.isdigit():
                    axis_tokens.add(t)

    extensions: set[str] = set()
    for fname in sample_filenames or ():
        m = _EXT_RE.search(str(fname or "").strip())
        if m:
            extensions.add(m.group(1).lower())

    name_terms: list[str] = []
    seen_names: set[str] = set()
    for raw in [character_name, *(aliases or ())]:
        cleaned = str(raw or "").strip().casefold()
        if not cleaned:
            continue
        variants = [cleaned]
        if "_" in cleaned:
            variants.append(cleaned.replace("_", " "))
        for v in variants:
            if v in seen_names:
                continue
            if (v.isascii() and len(v) < 3) or (not v.isascii() and len(v) < 2):
                continue
            seen_names.add(v)
            name_terms.append(v)
            if len(name_terms) >= 24:
                break

    return axis_tokens, extensions, name_terms, has_numeric_variants


def _resolve_lua_labels(selected_text: str, full_code: str, *, max_pairs: int = 24) -> list[str]:
    referenced: list[str] = []
    seen_refs: set[str] = set()
    for m in re.finditer(r"getText\s*\([^,]+,\s*([\"'])([A-Za-z_][A-Za-z0-9_]{2,63})\1", selected_text):
        key = m.group(2)
        if key not in seen_refs:
            seen_refs.add(key)
            referenced.append(key)
    for m in re.finditer(r"[\"']([A-Za-z_][A-Za-z0-9_]{2,63})[\"']", selected_text):
        key = m.group(1)
        if "_" in key and key not in seen_refs:
            seen_refs.add(key)
            referenced.append(key)
    if not referenced:
        return []

    ref_set = set(referenced)
    resolved_map: dict[str, str] = {}
    for m in _LUA_ASSIGN_KEY_VAL_RE.finditer(full_code):
        key = m.group(1)
        val = (m.group(2) if m.group(2) is not None else m.group(3)).strip()
        if key in ref_set and key not in resolved_map and val and key != val:
            resolved_map[key] = val
            if len(resolved_map) >= max_pairs:
                break
    return [f'{k} = "{resolved_map[k]}"' for k in referenced if k in resolved_map]


def _slice_lua_hunks(
    code: str,
    *,
    cbs_vars: list[str],
    name_terms: list[str],
    axis_tokens: set[str],
    has_numeric_variants: bool,
    max_chars: int,
) -> str:
    if max_chars <= 0 or not code.strip():
        return ""
    lines = code.splitlines()
    if not lines:
        return ""
    cbs_lower = [v.casefold() for v in cbs_vars if v]
    axis_non_name = sorted(tok for tok in axis_tokens if tok not in name_terms)[:20]

    scored_hits: list[tuple[int, int]] = []
    for idx, raw_line in enumerate(lines):
        if _is_css_or_html_heavy_line(raw_line):
            continue
        stripped = raw_line.strip()
        if not stripped:
            continue
        folded = stripped.casefold()
        score = 0
        if cbs_lower and any(var in folded for var in cbs_lower):
            score += 10
        if ("setchatvar" in folded or "setstate" in folded or "setvar" in folded) and _LUA_ASSET_TERM_RE.search(stripped):
            score += 5
        if _LUA_TABLE_ASSET_RE.search(stripped) and (
            any(term in folded for term in name_terms)
            or any(tok in folded for tok in axis_non_name)
        ):
            score += 8
        if has_numeric_variants and re.search(r"\b(?:suffix|season|variant)\b", folded) and (
            "\"1\"" in stripped or "'1'" in stripped or "\"2\"" in stripped or "'2'" in stripped
        ):
            score += 4
        if score > 0:
            scored_hits.append((score, idx))

    if not scored_hits:
        return ""

    scored_hits.sort(key=lambda item: (-item[0], item[1]))
    ranges: list[tuple[int, int]] = []
    for _score, hit_idx in scored_hits[:12]:
        start = max(0, hit_idx - 6)
        end = min(len(lines), hit_idx + 15)
        merged = False
        for r_idx, (rs, re_) in enumerate(ranges):
            if start <= re_ + 2 and end >= rs - 2:
                ns, ne = min(rs, start), max(re_, end)
                if ne - ns <= 45:
                    ranges[r_idx] = (ns, ne)
                    merged = True
                    break
        if not merged:
            ranges.append((start, end))
    ranges.sort()

    chunks: list[str] = []
    selected_text_parts: list[str] = []
    used_chars = 0
    for rs, re_ in ranges:
        hunk_lines: list[str] = []
        for idx in range(rs, min(re_, rs + 35)):
            line = lines[idx]
            if _is_css_or_html_heavy_line(line):
                continue
            if not line.strip() and (not hunk_lines or not hunk_lines[-1].strip()):
                continue
            if len(line) > 300:
                line = line[:300] + " ..."
            hunk_lines.append(line)
        hunk = "\n".join(hunk_lines).strip()
        if not hunk:
            continue
        cost = len(hunk) + (8 if chunks else 0)
        if used_chars + cost > max_chars - 240:
            if not chunks:
                hunk = hunk[:max(0, max_chars - 260)].rstrip()
                if hunk:
                    chunks.append(hunk)
                    selected_text_parts.append(hunk)
                    used_chars += len(hunk)
            break
        chunks.append(hunk)
        selected_text_parts.append(hunk)
        used_chars += cost

    if not chunks:
        return ""
    body = "\n...\n".join(chunks)
    labels = _resolve_lua_labels("\n".join(selected_text_parts), code)
    if labels:
        label_line = "Referenced labels: " + ", ".join(labels)
        if len(body) + len(label_line) + 1 <= max_chars:
            body = f"{body}\n{label_line}"
    return body[:max_chars]


def _score_and_select_regexes(
    sources: list[dict],
    *,
    axis_tokens: set[str],
    extensions: set[str],
    name_terms: list[str],
    max_items: int = 6,
    max_chars: int = 1500,
) -> tuple[str, list[str]]:
    scored: list[tuple[int, dict, str]] = []
    matched_regex_dicts: list[dict] = []
    for src in sources:
        src_name = src["source"]
        for rx in src["regexes"]:
            rx_type = rx.get("type") or ""
            if rx_type not in _PREFERRED_REGEX_TYPES:
                continue
            rx_in = rx.get("in") or ""
            rx_out = rx.get("out") or ""
            combined = f"{rx_in}\n{rx_out}"
            if not _ASSET_REGEX_MARKER_RE.search(combined):
                continue
            score = _PREFERRED_REGEX_TYPES[rx_type]
            combined_cf = combined.casefold()
            if any(tok in combined_cf for tok in axis_tokens):
                score += 6
            if any(term in combined_cf for term in name_terms):
                score += 5
            if extensions and any(f".{ext}" in combined_cf for ext in extensions):
                score += 3
            if _CBS_VAR_RE.search(rx_out):
                score += 4
            if "module_assetlist" in combined_cf or "assetlist" in combined_cf:
                score += 3
            if "raw::" in combined_cf or "img::" in combined_cf or "asset::" in combined_cf:
                score += 2
            scored.append((score, rx, src_name))

    if not scored:
        return "", []
    scored.sort(key=lambda item: (-item[0], len(item[1].get("in") or "")))
    lines: list[str] = []
    used = 0
    for _score, rx, src_name in scored[:max_items]:
        comment = rx.get("comment") or "(unnamed)"
        rx_type = rx.get("type") or "regex"
        rx_in = (rx.get("in") or "").strip()
        if len(rx_in) > 220:
            rx_in = rx_in[:220] + " ..."
        rx_out = _compact_regex_output(rx.get("out") or "")
        block = f"- [{src_name}] {comment} ({rx_type})\n  IN: {rx_in}"
        if rx_out:
            block += f"\n  OUT: {rx_out}"
        cost = len(block) + (1 if lines else 0)
        if used + cost > max_chars:
            if not lines:
                lines.append(block[:max_chars].rstrip())
                matched_regex_dicts.append(rx)
            break
        lines.append(block)
        used += cost
        matched_regex_dicts.append(rx)

    cbs_vars, _suffix_vars = _collect_asset_regex_vars(matched_regex_dicts)
    return "\n".join(lines), cbs_vars


def extract_asset_script_evidence(
    script_sources,
    *,
    character_name: str = "",
    aliases=(),
    asset_summary: dict | None = None,
    sample_filenames=(),
    max_chars: int = 3200,
) -> str:
    """Retrieve compact regex/CBS and Lua rules relevant to one character's filenames."""
    sources = normalize_asset_scripts_payload(script_sources)
    if not sources or max_chars <= 0:
        return ""
    axis_tokens, extensions, name_terms, has_numeric_variants = _collect_query_clues(
        character_name=character_name,
        aliases=aliases,
        asset_summary=asset_summary,
        sample_filenames=sample_filenames,
    )
    regex_budget = min(1500, int(max_chars * 0.48))
    regex_block, cbs_vars = _score_and_select_regexes(
        sources,
        axis_tokens=axis_tokens,
        extensions=extensions,
        name_terms=name_terms,
        max_items=6,
        max_chars=regex_budget,
    )
    # Also scan all asset regexes for suffix vars in case the matching regex ranked past budget.
    if not cbs_vars:
        all_regexes = [rx for src in sources for rx in src["regexes"]]
        cbs_vars, _ = _collect_asset_regex_vars(all_regexes)

    sections: list[str] = []
    remaining = max_chars
    if regex_block:
        header = "[Asset Regex Rules]\n"
        section = f"{header}{regex_block}"
        sections.append(section)
        remaining -= len(section) + 2

    if remaining > 200:
        lua_sections: list[str] = []
        lua_budget = remaining - len("[Related Lua Rules]\n")
        for src in sources:
            if lua_budget <= 120:
                break
            for lua_item in src["lua_scripts"]:
                if lua_budget <= 120:
                    break
                sliced = _slice_lua_hunks(
                    lua_item["code"],
                    cbs_vars=cbs_vars,
                    name_terms=name_terms,
                    axis_tokens=axis_tokens,
                    has_numeric_variants=has_numeric_variants,
                    max_chars=lua_budget,
                )
                if not sliced:
                    continue
                label = src["source"] + (f" ({lua_item['comment']})" if lua_item.get("comment") else "")
                block = f"- [{label}]\n{sliced}"
                if len(block) > lua_budget:
                    block = block[:lua_budget].rstrip()
                lua_sections.append(block)
                lua_budget -= len(block) + 2
        if lua_sections:
            sections.append("[Related Lua Rules]\n" + "\n\n".join(lua_sections))

    if not sections:
        return ""
    return "\n\n".join(sections)[:max_chars].strip()


def extract_bot_asset_script_summary(
    script_sources,
    *,
    characters=(),
    filenames=(),
    max_chars: int = 4500,
) -> str:
    """Retrieve bot-wide asset regexes and Lua character-to-asset mapping rules for image classification."""
    sources = normalize_asset_scripts_payload(script_sources)
    if not sources or max_chars <= 0:
        return ""
    name_terms: list[str] = []
    seen_terms: set[str] = set()
    for ch in characters or ():
        if not isinstance(ch, dict):
            continue
        for raw in [ch.get("name"), *(ch.get("aliases") or ())]:
            val = str(raw or "").strip().casefold()
            if not val or val in seen_terms:
                continue
            if (val.isascii() and len(val) < 3) or (not val.isascii() and len(val) < 2):
                continue
            seen_terms.add(val)
            name_terms.append(val)
            if len(name_terms) >= 80:
                break

    extensions: set[str] = set()
    for fname in (filenames or ())[:200]:
        m = _EXT_RE.search(str(fname or "").strip())
        if m:
            extensions.add(m.group(1).lower())

    regex_budget = min(2200, int(max_chars * 0.52))
    regex_block, cbs_vars = _score_and_select_regexes(
        sources,
        axis_tokens=set(),
        extensions=extensions,
        name_terms=name_terms[:40],
        max_items=10,
        max_chars=regex_budget,
    )

    sections: list[str] = []
    remaining = max_chars
    if regex_block:
        sec = f"[Asset Regex Rules]\n{regex_block}"
        sections.append(sec)
        remaining -= len(sec) + 2

    if remaining > 240:
        mapping_lines: list[str] = []
        used = 0
        budget = remaining - len("[Asset Mapping Lua Rules]\n")
        for src in sources:
            if used >= budget:
                break
            for lua_item in src["lua_scripts"]:
                if used >= budget:
                    break
                for raw_line in lua_item["code"].splitlines():
                    if _is_css_or_html_heavy_line(raw_line):
                        continue
                    line = raw_line.strip()
                    if not line:
                        continue
                    folded = line.casefold()
                    is_mapping = (
                        bool(_LUA_TABLE_ASSET_RE.search(line))
                        and (any(term in folded for term in name_terms) or "assetid" in folded or "keywords" in folded)
                    )
                    is_cbs_var = bool(cbs_vars) and any(v.casefold() in folded for v in cbs_vars)
                    if not is_mapping and not is_cbs_var:
                        continue
                    trimmed = line[:220] + (" ..." if len(line) > 220 else "")
                    cost = len(trimmed) + 1
                    if used + cost > budget:
                        break
                    mapping_lines.append(trimmed)
                    used += cost
        if mapping_lines:
            sections.append("[Asset Mapping Lua Rules]\n" + "\n".join(mapping_lines))

    if not sections:
        return ""
    return "\n\n".join(sections)[:max_chars].strip()
