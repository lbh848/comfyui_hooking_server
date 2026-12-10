"""Persistent illustration chat history with continuation and reroll detection.

Runtime records live below ``workflow_backup`` so they are never committed.  A
record keeps the original CHAT messages separately from derived CALL results.
Incoming requests contain a past-context snapshot plus the current CHAR
response; only the non-overlapping delta is appended.  When the past snapshot
matches the base of the active turn and only the current response changed, the
active turn is replaced as a Risu reroll.
"""

from __future__ import annotations

from app_paths import data_root

import difflib
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from collections import Counter
from copy import deepcopy


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY_ROOT = os.path.join(data_root(BASE_DIR), "workflow_backup", "illustration_chat_history")
RECORDS_DIR = os.path.join(HISTORY_ROOT, "records")
TRASH_DIR = os.path.join(HISTORY_ROOT, "trash")
SETTINGS_PATH = os.path.join(HISTORY_ROOT, "settings.json")
SETTINGS_PATH_EMOTION = os.path.join(HISTORY_ROOT, "settings_emotion.json")
REQUIREMENTS_BACKUP_DIR = os.path.join(
    data_root(BASE_DIR),
    "backups",
    "illustration_chat_history_backups",
)

DEFAULT_SETTINGS = {
    "storage_max_chars": 50_000,
    "call1_history_chars": 30_000,
    "call2_fallback_history_chars": 12_000,
    "call3_fallback_history_chars": 6_000,
    "reroll_archive_limit": 3,
}

_IO_LOCK = threading.RLock()
_SAFE_HISTORY_ID = re.compile(r"hist_[0-9a-f]{32}")
# Keep only file metadata and bot ownership; CHAT and pipeline results stay on disk.
_RECORD_BOT_INDEX: dict[str, tuple[tuple[int, int, int, int], str]] = {}
_LAST_MATCHED_HISTORY: dict[tuple[str, str], str] = {}


def _ensure_dirs() -> None:
    try:
        os.makedirs(RECORDS_DIR, exist_ok=True)
        os.makedirs(TRASH_DIR, exist_ok=True)
        os.makedirs(REQUIREMENTS_BACKUP_DIR, exist_ok=True)
    except Exception as e:
        print(f"[ILLUST_HISTORY] 저장 폴더 생성 실패: root={HISTORY_ROOT}, error={e}")
        traceback.print_exc()
        raise


def _record_path(history_id: str) -> str:
    value = str(history_id or "")
    if not _SAFE_HISTORY_ID.fullmatch(value):
        raise ValueError(f"잘못된 illustration history id: {value!r}")
    return os.path.join(RECORDS_DIR, f"{value}.json")


def _normalize_content(value: str) -> str:
    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def _collapsed_content(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _content_hash(value: str) -> str:
    normalized = _normalize_content(value)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _message_features(message: dict, feature_cache: dict | None = None) -> dict:
    key = id(message)
    if feature_cache is not None and key in feature_cache:
        return feature_cache[key]
    content = str(message.get("content") or "")
    features = {
        "role": str(message.get("role") or "user"),
        "content": content,
        "full_content_hash": str(message.get("full_content_hash") or _content_hash(content)),
        "trimmed_prefix_chars": int(message.get("trimmed_prefix_chars") or 0),
    }
    if feature_cache is not None:
        feature_cache[key] = features
    return features


def _collapsed_features(features: dict) -> tuple[str, str]:
    collapsed = features.get("collapsed_text")
    if collapsed is None:
        collapsed = _collapsed_content(features["content"])
        features["collapsed_text"] = collapsed
        features["collapsed_hash"] = hashlib.sha256(collapsed.encode("utf-8")).hexdigest()
    return collapsed, features["collapsed_hash"]


def _normalized_text(features: dict) -> str:
    normalized = features.get("normalized_text")
    if normalized is None:
        normalized = _normalize_content(features["content"])
        features["normalized_text"] = normalized
    return normalized


def _word_features(features: dict) -> tuple[list[str], int, Counter]:
    words = features.get("words")
    if words is None:
        words = _normalized_text(features).split()[-2_000:]
        features["words"] = words
        features["word_count"] = len(words)
        features["word_counter"] = Counter(words)
    return words, features["word_count"], features["word_counter"]


def _char_counter(features: dict) -> tuple[int, Counter]:
    counter = features.get("char_counter")
    if counter is None:
        normalized = _normalized_text(features)
        counter = Counter(normalized)
        features["char_count"] = len(normalized)
        features["char_counter"] = counter
    return features["char_count"], counter


def _snapshot_hash(messages: list[dict]) -> str:
    joined = "\n".join(
        str(message.get("role") or "user")
        + ":"
        + str(message.get("full_content_hash") or _content_hash(message.get("content", "")))
        for message in messages
    )
    return hashlib.sha256(joined.encode("ascii", errors="ignore")).hexdigest()


def _message_from_input(item: dict) -> dict:
    content = str(item.get("data") or item.get("content") or "")
    role = "char" if str(item.get("role") or "user").lower() in ("char", "assistant") else "user"
    return {
        "id": f"msg_{uuid.uuid4().hex}",
        "role": role,
        "content": content,
        "full_content_hash": _content_hash(content),
        "trimmed_prefix_chars": 0,
        "created_at": time.time(),
    }


def _atomic_write_json(path: str, value: dict) -> None:
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".tmp_illust_history_", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    except Exception:
        try:
            if os.path.exists(temporary):
                os.unlink(temporary)
        except Exception as cleanup_error:
            print(
                f"[ILLUST_HISTORY] 임시 파일 정리 실패: path={temporary}, "
                f"error={cleanup_error}"
            )
            traceback.print_exc()
        raise


def _backup_existing(path: str, label: str) -> str:
    if not os.path.isfile(path):
        return ""
    _ensure_dirs()
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1_000_000_000:09d}"
    safe_label = re.sub(r"[^A-Za-z0-9_.-]", "_", str(label or "history"))[:96]
    backup = os.path.join(REQUIREMENTS_BACKUP_DIR, f"{safe_label}.{stamp}.bak")
    try:
        shutil.copy2(path, backup)
        return backup
    except Exception as e:
        print(
            f"[ILLUST_HISTORY] 기존 데이터 백업 실패: source={path}, "
            f"backup={backup}, error={e}"
        )
        traceback.print_exc()
        raise


def _load_json(path: str) -> dict | None:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as stream:
            value = json.load(stream)
        if not isinstance(value, dict):
            print(f"[ILLUST_HISTORY] JSON 루트가 object가 아님: path={path}")
            return None
        return value
    except Exception as e:
        print(f"[ILLUST_HISTORY] JSON 읽기 실패: path={path}, error={e}")
        traceback.print_exc()
        return None


def normalize_settings(value: dict | None) -> dict:
    source = value if isinstance(value, dict) else {}
    out = deepcopy(DEFAULT_SETTINGS)
    try:
        out["storage_max_chars"] = max(
            1_000,
            min(500_000, int(source.get("storage_max_chars", out["storage_max_chars"]))),
        )
        for key in (
            "call1_history_chars",
            "call2_fallback_history_chars",
            "call3_fallback_history_chars",
        ):
            out[key] = max(0, min(
                out["storage_max_chars"],
                int(source.get(key, out[key])),
            ))
        out["reroll_archive_limit"] = max(
            0,
            min(10, int(source.get("reroll_archive_limit", out["reroll_archive_limit"]))),
        )
    except Exception as e:
        print(f"[ILLUST_HISTORY] 히스토리 설정 숫자 보정 실패: value={value!r}, error={e}")
        traceback.print_exc()
        return deepcopy(DEFAULT_SETTINGS)
    return out


def _settings_path(workshop: str = "illustration") -> str:
    return SETTINGS_PATH_EMOTION if str(workshop or "").strip().lower() == "emotion" else SETTINGS_PATH


def load_settings(workshop: str = "illustration") -> dict:
    path = _settings_path(workshop)
    with _IO_LOCK:
        _ensure_dirs()
        value = _load_json(path)
        if value is None:
            return deepcopy(DEFAULT_SETTINGS)
        return normalize_settings(value)


def save_settings(value: dict, workshop: str = "illustration") -> dict:
    path = _settings_path(workshop)
    with _IO_LOCK:
        _ensure_dirs()
        settings = normalize_settings(value)
        _backup_existing(path, "settings_emotion.json" if path == SETTINGS_PATH_EMOTION else "settings.json")
        try:
            _atomic_write_json(path, settings)
            _trim_all_records_locked(settings["storage_max_chars"])
            print(
                f"[ILLUST_HISTORY] 설정 저장 완료: max_chars={settings['storage_max_chars']}, "
                f"call1={settings['call1_history_chars']}, "
                f"call2_fallback={settings['call2_fallback_history_chars']}, "
                f"call3_fallback={settings['call3_fallback_history_chars']}"
            )
            return settings
        except Exception as e:
            print(f"[ILLUST_HISTORY] 설정 저장 실패: error={e}")
            traceback.print_exc()
            raise


def _record_signature(stat) -> tuple[int, int, int, int]:
    return (stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns, stat.st_ino)


def _load_valid_record_locked(
    path: str,
    name: str,
    signature: tuple[int, int, int, int],
) -> tuple[dict | None, str]:
    record = _load_json(path)
    if not isinstance(record, dict):
        print(f"[ILLUST_HISTORY] 손상된 레코드 제외: name={name}")
        return None, ""
    history_id = str(record.get("history_id") or "")
    if not _SAFE_HISTORY_ID.fullmatch(history_id):
        print(f"[ILLUST_HISTORY] history_id 형식 불일치 레코드 제외: name={name}")
        return None, ""
    record_bot = str((record.get("source") or {}).get("bot_name") or "")
    _RECORD_BOT_INDEX[path] = (signature, record_bot)
    return record, record_bot


def _find_recent_record_locked(
    bot_name: str,
    *,
    workshop: str = "",
) -> tuple[dict | None, str, tuple[int, int, int, int] | None]:
    """Return the most recently modified record for ``bot_name`` without loading older records."""
    if not bot_name:
        return None, "", None
    target_workshop = (
        ("emotion" if str(workshop or "").strip().lower() == "emotion" else "illustration")
        if str(workshop or "").strip()
        else ""
    )
    _ensure_dirs()
    candidates = []
    try:
        with os.scandir(RECORDS_DIR) as entries:
            for entry in entries:
                if not entry.name.endswith(".json"):
                    continue
                path = os.path.abspath(entry.path)
                try:
                    stat = entry.stat()
                except OSError:
                    continue
                candidates.append((stat.st_mtime_ns, entry.name, path, _record_signature(stat)))
    except Exception as e:
        print(f"[ILLUST_HISTORY] 최근 레코드 탐색 실패: bot={bot_name!r}, error={e}")
        traceback.print_exc()
        return None, "", None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for _, name, path, signature in candidates:
        indexed = _RECORD_BOT_INDEX.get(path)
        if indexed is not None and indexed[0] == signature:
            record_bot = indexed[1]
            if record_bot and record_bot != bot_name:
                continue
        record, record_bot = _load_valid_record_locked(path, name, signature)
        if record is None:
            continue
        if record_bot and record_bot != bot_name:
            continue
        if target_workshop:
            record_workshop = str((record.get("source") or {}).get("workshop") or "illustration").strip().lower()
            if record_workshop != target_workshop:
                continue
        return record, path, signature
    return None, "", None


def _iter_records_locked(
    bot_name: str = "",
    preloaded: dict[str, tuple[tuple[int, int, int, int], dict]] | None = None,
) -> list[dict]:
    _ensure_dirs()
    records = []
    next_index = {}
    skipped_other_bots = 0
    try:
        with os.scandir(RECORDS_DIR) as entries:
            files = sorted(entries, key=lambda entry: entry.name)
    except Exception as e:
        print(f"[ILLUST_HISTORY] 레코드 목록 읽기 실패: error={e}")
        traceback.print_exc()
        return []
    for entry in files:
        name = entry.name
        if not name.endswith(".json"):
            continue
        path = os.path.abspath(entry.path)
        try:
            stat = entry.stat()
        except OSError as e:
            print(f"[ILLUST_HISTORY] 레코드 파일 정보 읽기 실패: path={path}, bot={bot_name!r}, error={e}")
            traceback.print_exc()
            continue
        signature = _record_signature(stat)
        preloaded_entry = preloaded.get(path) if preloaded else None
        if preloaded_entry is not None and preloaded_entry[0] == signature:
            record = preloaded_entry[1]
            record_bot = str((record.get("source") or {}).get("bot_name") or "")
            next_index[path] = (signature, record_bot)
            if bot_name and record_bot and record_bot != bot_name:
                skipped_other_bots += 1
                continue
            records.append(record)
            continue
        indexed = _RECORD_BOT_INDEX.get(path)
        if indexed is not None and indexed[0] == signature:
            record_bot = indexed[1]
            if bot_name and record_bot and record_bot != bot_name:
                next_index[path] = indexed
                skipped_other_bots += 1
                continue
        # First access and externally changed/new files refresh their ownership.
        record, record_bot = _load_valid_record_locked(path, name, signature)
        if record is None:
            continue
        next_index[path] = (signature, record_bot)
        if bot_name and record_bot and record_bot != bot_name:
            skipped_other_bots += 1
            continue
        records.append(record)
    # Drop deleted records and entries from a previous storage root.
    _RECORD_BOT_INDEX.clear()
    _RECORD_BOT_INDEX.update(next_index)
    if skipped_other_bots:
        print(
            f"[ILLUST_HISTORY] 다른 봇 히스토리 탐색 제외: bot={bot_name!r}, "
            f"excluded={skipped_other_bots}, candidates={len(records)}"
        )
    return records


def _messages_exact_match(
    saved_message: dict,
    incoming_message: dict,
    feature_cache: dict | None = None,
    perf: dict | None = None,
) -> bool:
    """Return True when two messages have identical prose (ignoring blank-line/whitespace shifts)."""
    left = _message_features(saved_message, feature_cache)
    right = _message_features(incoming_message, feature_cache)
    if left["role"] != right["role"]:
        return False
    if left["full_content_hash"] == right["full_content_hash"]:
        if perf is not None:
            perf["exact_hash_matches"] = int(perf.get("exact_hash_matches") or 0) + 1
        return True
    left_collapsed, left_collapsed_hash = _collapsed_features(left)
    right_collapsed, right_collapsed_hash = _collapsed_features(right)
    if not left_collapsed or not right_collapsed:
        return False
    if left["trimmed_prefix_chars"] <= 0:
        if left_collapsed_hash == right_collapsed_hash:
            if perf is not None:
                perf["exact_hash_matches"] = int(perf.get("exact_hash_matches") or 0) + 1
            return True
        return False
    if len(left_collapsed) >= 80 and right_collapsed.endswith(left_collapsed):
        if perf is not None:
            perf["exact_hash_matches"] = int(perf.get("exact_hash_matches") or 0) + 1
        return True
    return False


def _multiset_ratio_upper_bound(
    left_counter: Counter,
    left_length: int,
    right_counter: Counter,
    right_length: int,
    min_ratio: float = 0.0,
) -> float:
    if not left_length or not right_length:
        return 0.0
    total = left_length + right_length
    length_bound = (2.0 * min(left_length, right_length)) / total
    if length_bound < min_ratio:
        return length_bound
    if len(left_counter) > len(right_counter):
        left_counter, right_counter = right_counter, left_counter
    matches = 0
    for token, count in left_counter.items():
        other = right_counter.get(token)
        if other:
            matches += count if count < other else other
    return (2.0 * matches) / total


def _message_similarity(
    left: dict,
    right: dict,
    perf: dict | None = None,
    *,
    min_similarity: float = 0.0,
    feature_cache: dict | None = None,
) -> float:
    started_at = time.perf_counter()
    if perf is not None:
        perf["message_similarity_calls"] = int(perf.get("message_similarity_calls") or 0) + 1
    try:
        left_features = _message_features(left, feature_cache)
        right_features = _message_features(right, feature_cache)
        if left_features["role"] != right_features["role"]:
            return 0.0
        if _messages_exact_match(left, right, feature_cache, perf):
            return 1.0
        left_text = _normalized_text(left_features)
        right_text = _normalized_text(right_features)
        if not left_text or not right_text:
            return 0.0

        # SequenceMatcher on words is much faster than character-level matching
        # on long prose while recovering small wording edits and autojunk collapses.
        word_ratio = 0.0
        left_words, left_word_count, left_word_counter = _word_features(left_features)
        right_words, right_word_count, right_word_counter = _word_features(right_features)
        if left_words and right_words:
            word_upper = _multiset_ratio_upper_bound(
                left_word_counter,
                left_word_count,
                right_word_counter,
                right_word_count,
                min_similarity,
            )
            if word_upper > 0.0 and word_upper >= min_similarity:
                word_started_at = time.perf_counter()
                word_ratio = difflib.SequenceMatcher(
                    None,
                    left_words,
                    right_words,
                    autojunk=False,
                ).ratio()
                if perf is not None:
                    perf["word_sequence_calls"] = int(perf.get("word_sequence_calls") or 0) + 1
                    perf["word_sequence_ms"] = float(
                        perf.get("word_sequence_ms") or 0.0
                    ) + (time.perf_counter() - word_started_at) * 1000.0
                if word_ratio >= 0.95:
                    return word_ratio

        # Run character-level SequenceMatcher only if its exact multiset upper
        # bound can beat both min_similarity and word_ratio.
        char_threshold = max(min_similarity, word_ratio)
        left_len = len(left_text)
        right_len = len(right_text)
        if (2.0 * min(left_len, right_len)) / (left_len + right_len) < char_threshold:
            return word_ratio
        left_char_count, left_char_counter = _char_counter(left_features)
        right_char_count, right_char_counter = _char_counter(right_features)
        char_upper = _multiset_ratio_upper_bound(
            left_char_counter,
            left_char_count,
            right_char_counter,
            right_char_count,
            char_threshold,
        )
        if char_upper <= 0.0 or char_upper < char_threshold:
            return word_ratio

        character_started_at = time.perf_counter()
        character_ratio = difflib.SequenceMatcher(
            None,
            left_text,
            right_text,
            autojunk=True,
        ).ratio()
        if perf is not None:
            perf["character_sequence_calls"] = int(
                perf.get("character_sequence_calls") or 0
            ) + 1
            perf["character_sequence_ms"] = float(
                perf.get("character_sequence_ms") or 0.0
            ) + (time.perf_counter() - character_started_at) * 1000.0
        return max(character_ratio, word_ratio)
    finally:
        if perf is not None:
            perf["message_similarity_ms"] = float(
                perf.get("message_similarity_ms") or 0.0
            ) + (time.perf_counter() - started_at) * 1000.0


def _tail_alignment(
    saved: list[dict],
    incoming: list[dict],
    perf: dict | None = None,
    *,
    exact_only: bool = False,
    require_incoming_end: bool = False,
    feature_cache: dict | None = None,
) -> dict | None:
    """Find a contiguous incoming range that matches the end of ``saved``."""
    started_at = time.perf_counter()
    if perf is not None:
        perf["tail_alignment_calls"] = int(perf.get("tail_alignment_calls") or 0) + 1
    try:
        if not saved or not incoming:
            return None
        best = None
        saved_end = len(saved) - 1
        end_indices = (len(incoming) - 1,) if require_incoming_end else range(len(incoming))
        for incoming_end in end_indices:
            saved_index = saved_end
            incoming_index = incoming_end
            similarities = []
            overlap_chars = 0
            exact_count = 0
            while saved_index >= 0 and incoming_index >= 0:
                if exact_only:
                    similarity = 1.0 if _messages_exact_match(
                        saved[saved_index],
                        incoming[incoming_index],
                        feature_cache,
                        perf,
                    ) else 0.0
                else:
                    similarity = _message_similarity(
                        saved[saved_index],
                        incoming[incoming_index],
                        perf,
                        min_similarity=0.88,
                        feature_cache=feature_cache,
                    )
                if similarity < 0.88:
                    break
                similarities.append(similarity)
                overlap_chars += min(
                    len(str(saved[saved_index].get("content") or "")),
                    len(str(incoming[incoming_index].get("content") or "")),
                )
                if similarity == 1.0:
                    exact_count += 1
                saved_index -= 1
                incoming_index -= 1
            if not similarities:
                continue
            matched_messages = len(similarities)
            average = sum(similarities) / matched_messages
            accepted = (
                (exact_count >= 1 and overlap_chars >= 80)
                or (matched_messages >= 2 and overlap_chars >= 40 and average >= 0.90)
                or (matched_messages == 1 and overlap_chars >= 300 and average >= 0.95)
            )
            if not accepted:
                continue
            candidate = {
                "incoming_start": incoming_index + 1,
                "incoming_end": incoming_end + 1,
                "matched_messages": matched_messages,
                "exact_messages": exact_count,
                "overlap_chars": overlap_chars,
                "similarity": average,
                "score": overlap_chars * average + exact_count * 250 + matched_messages * 25,
            }
            if best is None or candidate["score"] > best["score"]:
                best = candidate
        return best
    finally:
        if perf is not None:
            perf["tail_alignment_ms"] = float(
                perf.get("tail_alignment_ms") or 0.0
            ) + (time.perf_counter() - started_at) * 1000.0


def _active_base_messages(record: dict) -> list[dict]:
    messages = list(record.get("messages") or [])
    current_id = str((record.get("active_turn") or {}).get("current_message_id") or "")
    if not current_id:
        return messages[:-1] if messages else []
    return [message for message in messages if str(message.get("id") or "") != current_id]


def _is_same_current_message(
    record: dict,
    incoming_current: dict | None,
    current_hash: str,
    feature_cache: dict | None = None,
) -> bool:
    active_turn = record.get("active_turn") or {}
    if str(active_turn.get("current_context_hash") or "") == current_hash:
        return True
    if not isinstance(incoming_current, dict):
        return False
    current_id = str(active_turn.get("current_message_id") or "")
    messages = record.get("messages") or []
    stored_current = next(
        (msg for msg in reversed(messages) if str(msg.get("id") or "") == current_id),
        messages[-1] if (messages and not current_id) else None,
    )
    if not isinstance(stored_current, dict):
        return False
    return _messages_exact_match(stored_current, incoming_current, feature_cache)


def _exact_candidate_for_record(
    record: dict,
    incoming_past: list[dict],
    current_hash: str,
    incoming_snapshot_hash: str,
    *,
    incoming_current: dict | None = None,
    feature_cache: dict | None = None,
) -> dict | None:
    active_messages = list(record.get("messages") or [])
    if active_messages and _snapshot_hash(active_messages) == incoming_snapshot_hash:
        exact_chars = sum(len(str(item.get("content") or "")) for item in incoming_past)
        return {
            "record": record,
            "operation": "append",
            "alignment": {
                "incoming_start": 0,
                "incoming_end": len(incoming_past),
                "matched_messages": len(incoming_past),
                "exact_messages": len(incoming_past),
                "overlap_chars": exact_chars,
                "similarity": 1.0,
                "score": exact_chars + len(incoming_past) * 275,
            },
            "score": exact_chars + len(incoming_past) * 275 + 500,
        }
    active_turn = record.get("active_turn") or {}
    if (
        incoming_past
        and str(active_turn.get("base_context_hash") or "") == incoming_snapshot_hash
    ):
        exact_chars = sum(len(str(item.get("content") or "")) for item in incoming_past)
        same_current = _is_same_current_message(
            record, incoming_current, current_hash, feature_cache,
        )
        return {
            "record": record,
            "operation": "duplicate" if same_current else "reroll",
            "alignment": {
                "incoming_start": 0,
                "incoming_end": len(incoming_past),
                "matched_messages": len(incoming_past),
                "exact_messages": len(incoming_past),
                "overlap_chars": exact_chars,
                "similarity": 1.0,
                "score": exact_chars + len(incoming_past) * 275,
            },
            "score": exact_chars + len(incoming_past) * 275 + 300,
        }
    return None


def _exact_tail_candidate_for_record(
    record: dict,
    incoming_past: list[dict],
    current_hash: str,
    incoming_snapshot_hash: str,
    perf: dict | None = None,
    *,
    incoming_current: dict | None = None,
    feature_cache: dict | None = None,
) -> dict | None:
    exact = _exact_candidate_for_record(
        record,
        incoming_past,
        current_hash,
        incoming_snapshot_hash,
        incoming_current=incoming_current,
        feature_cache=feature_cache,
    )
    if exact is not None:
        return exact

    active_messages = list(record.get("messages") or [])
    active_alignment = _tail_alignment(
        active_messages,
        incoming_past,
        perf,
        exact_only=True,
        feature_cache=feature_cache,
    )
    if active_alignment is not None:
        return {
            "record": record,
            "operation": "append",
            "alignment": active_alignment,
            "score": active_alignment["score"] + 500,
        }

    base_messages = _active_base_messages(record)
    base_alignment = _tail_alignment(
        base_messages,
        incoming_past,
        perf,
        exact_only=True,
        require_incoming_end=True,
        feature_cache=feature_cache,
    )
    if base_alignment is not None and base_alignment["incoming_end"] == len(incoming_past):
        same_current = _is_same_current_message(
            record, incoming_current, current_hash, feature_cache,
        )
        return {
            "record": record,
            "operation": "duplicate" if same_current else "reroll",
            "alignment": base_alignment,
            "score": base_alignment["score"] + 300,
        }
    return None


def _fuzzy_candidate_for_record(
    record: dict,
    incoming_past: list[dict],
    current_hash: str,
    perf: dict | None = None,
    *,
    incoming_current: dict | None = None,
    feature_cache: dict | None = None,
) -> dict | None:
    active_messages = list(record.get("messages") or [])
    active_alignment = _tail_alignment(
        active_messages,
        incoming_past,
        perf,
        feature_cache=feature_cache,
    )
    if active_alignment:
        return {
            "record": record,
            "operation": "append",
            "alignment": active_alignment,
            "score": active_alignment["score"] + 500,
        }

    base_messages = _active_base_messages(record)
    base_alignment = _tail_alignment(
        base_messages,
        incoming_past,
        perf,
        require_incoming_end=True,
        feature_cache=feature_cache,
    )
    if base_alignment and base_alignment["incoming_end"] == len(incoming_past):
        same_current = _is_same_current_message(
            record, incoming_current, current_hash, feature_cache,
        )
        return {
            "record": record,
            "operation": "duplicate" if same_current else "reroll",
            "alignment": base_alignment,
            "score": base_alignment["score"] + 300,
        }
    return None


def _candidate_for_record(
    record: dict,
    incoming_past: list[dict],
    current_hash: str,
    perf: dict | None = None,
    *,
    incoming_current: dict | None = None,
    feature_cache: dict | None = None,
) -> dict | None:
    """Compatibility helper: exact identity first, then the full fuzzy fallback."""
    exact = _exact_tail_candidate_for_record(
        record,
        incoming_past,
        current_hash,
        _snapshot_hash(incoming_past),
        perf,
        incoming_current=incoming_current,
        feature_cache=feature_cache,
    )
    if exact:
        return exact
    return _fuzzy_candidate_for_record(
        record,
        incoming_past,
        current_hash,
        perf,
        incoming_current=incoming_current,
        feature_cache=feature_cache,
    )


def _choose_candidate(candidates: list[dict], stage: str) -> dict | None:
    if not candidates:
        return None
    candidates.sort(key=lambda item: item["score"], reverse=True)
    if len(candidates) > 1:
        first = candidates[0]
        second = candidates[1]
        margin = first["score"] - second["score"]
        if margin <= max(75.0, first["score"] * 0.05):
            print(
                "[ILLUST_HISTORY] 연속성 후보가 모호해 새 히스토리로 분리: "
                f"stage={stage}, "
                f"first={first['record'].get('history_id')}:{first['score']:.1f}, "
                f"second={second['record'].get('history_id')}:{second['score']:.1f}"
            )
            return None
    return candidates[0]


def _alignment_reaches_latest_char(candidate: dict, incoming_past: list[dict]) -> bool:
    incoming_end = int((candidate.get("alignment") or {}).get("incoming_end") or 0)
    return not any(
        str(message.get("role") or "user") == "char"
        for message in incoming_past[incoming_end:]
    )


def _select_candidate(
    records: list[dict],
    bot_name: str,
    incoming_past: list[dict],
    current_hash: str,
    perf: dict | None = None,
    *,
    incoming_current: dict | None = None,
    feature_cache: dict | None = None,
) -> dict | None:
    eligible_records = []
    for record in records:
        record_bot = str((record.get("source") or {}).get("bot_name") or "")
        if bot_name and record_bot and record_bot != bot_name:
            continue
        eligible_records.append(record)
    if perf is not None:
        perf["eligible_records"] = len(eligible_records)

    incoming_snapshot_hash = _snapshot_hash(incoming_past)
    exact_started_at = time.perf_counter()
    exact_candidates = []
    for record in eligible_records:
        candidate = _exact_candidate_for_record(
            record,
            incoming_past,
            current_hash,
            incoming_snapshot_hash,
            incoming_current=incoming_current,
            feature_cache=feature_cache,
        )
        if candidate:
            exact_candidates.append(candidate)
    if exact_candidates:
        if perf is not None:
            perf["exact_pass_ms"] = (time.perf_counter() - exact_started_at) * 1000.0
            perf["exact_candidates"] = len(exact_candidates)
            perf["candidate_strategy"] = "exact"
        return _choose_candidate(exact_candidates, "exact")

    exact_tail_candidates = []
    for record in eligible_records:
        candidate = _exact_tail_candidate_for_record(
            record,
            incoming_past,
            current_hash,
            incoming_snapshot_hash,
            perf,
            incoming_current=incoming_current,
            feature_cache=feature_cache,
        )
        if candidate:
            exact_tail_candidates.append(candidate)
    if perf is not None:
        perf["exact_pass_ms"] = (time.perf_counter() - exact_started_at) * 1000.0
        perf["exact_candidates"] = len(exact_tail_candidates)
    if exact_tail_candidates and any(
        _alignment_reaches_latest_char(candidate, incoming_past)
        for candidate in exact_tail_candidates
    ):
        if perf is not None:
            perf["candidate_strategy"] = "exact_tail"
        return _choose_candidate(exact_tail_candidates, "exact_tail")

    # Exact identity did not resolve continuity at the latest turn. Preserve the
    # full fuzzy alignment across every eligible record using bounded similarity.
    fuzzy_started_at = time.perf_counter()
    fuzzy_candidates = []
    for record in eligible_records:
        candidate = _fuzzy_candidate_for_record(
            record,
            incoming_past,
            current_hash,
            perf,
            incoming_current=incoming_current,
            feature_cache=feature_cache,
        )
        if candidate:
            fuzzy_candidates.append(candidate)
    if perf is not None:
        perf["fuzzy_pass_ms"] = (time.perf_counter() - fuzzy_started_at) * 1000.0
        perf["fuzzy_candidates"] = len(fuzzy_candidates)
        perf["candidate_strategy"] = "fuzzy" if fuzzy_candidates else "new"
    return _choose_candidate(fuzzy_candidates, "fuzzy")


def _copy_messages(messages: list[dict]) -> list[dict]:
    return [deepcopy(message) for message in messages if isinstance(message, dict)]


def _slice_messages_by_chars(messages: list[dict], limit: int) -> list[dict]:
    if limit <= 0:
        return []
    remaining = int(limit)
    selected = []
    for message in reversed(messages):
        content = str(message.get("content") or "")
        if not content:
            continue
        piece = content[-remaining:] if len(content) > remaining else content
        selected.append({"role": message.get("role", "user"), "data": piece})
        remaining -= len(piece)
        if remaining <= 0:
            break
    selected.reverse()
    return selected


def _trim_messages(messages: list[dict], max_chars: int) -> tuple[list[dict], int]:
    trimmed = _copy_messages(messages)
    total = sum(len(str(message.get("content") or "")) for message in trimmed)
    excess = max(0, total - int(max_chars))
    while excess > 0 and trimmed:
        message = trimmed[0]
        content = str(message.get("content") or "")
        if len(content) <= excess:
            excess -= len(content)
            trimmed.pop(0)
            continue
        message["content"] = content[excess:]
        message["trimmed_prefix_chars"] = int(message.get("trimmed_prefix_chars") or 0) + excess
        excess = 0
    stored_chars = sum(len(str(message.get("content") or "")) for message in trimmed)
    return trimmed, stored_chars


def _prune_character_states(
    states: dict,
    messages: list[dict],
) -> tuple[dict, list[str]]:
    retained_message_ids = {
        str(message.get("id") or "")
        for message in messages
        if str(message.get("id") or "")
    }
    result = deepcopy(states or {})
    pruned = []
    for key, value in list(result.items()):
        if not isinstance(value, dict):
            continue
        last_seen_id = str(value.get("last_seen_message_id") or "")
        if last_seen_id and last_seen_id not in retained_message_ids:
            pruned.append(str(value.get("canonical_name") or key))
            result.pop(key, None)
    return result, pruned


def prepare_history(
    chats: list[dict],
    target_index: int,
    bot_name: str = "",
    trace_id: str = "",
    workshop: str = "illustration",
) -> dict:
    """Build an uncommitted history view for OUTFIT/CALL2/CALL3."""
    total_started_at = time.perf_counter()
    perf: dict = {}
    if target_index < 0 or target_index >= len(chats):
        print(
            f"[ILLUST_HISTORY] 현재 context 인덱스 범위 오류: "
            f"target_index={target_index}, chats={len(chats)}"
        )
        raise ValueError("현재 context 인덱스가 CHAT 범위를 벗어났습니다")
    input_started_at = time.perf_counter()
    incoming_past = [_message_from_input(item) for item in chats[:target_index]]
    incoming_current = _message_from_input(chats[target_index])
    current_hash = incoming_current["full_content_hash"]
    perf["input_prepare_ms"] = (time.perf_counter() - input_started_at) * 1000.0
    settings_started_at = time.perf_counter()
    settings = load_settings(workshop)
    perf["settings_load_ms"] = (time.perf_counter() - settings_started_at) * 1000.0

    lock_wait_started_at = time.perf_counter()
    with _IO_LOCK:
        perf["lock_wait_ms"] = (time.perf_counter() - lock_wait_started_at) * 1000.0
        bot_name = str(bot_name or "")
        feature_cache: dict = {}
        incoming_snapshot_hash = _snapshot_hash(incoming_past)
        recent_key = (os.path.abspath(RECORDS_DIR), bot_name)
        recent_id = _LAST_MATCHED_HISTORY.get(recent_key) if bot_name else None
        records = []
        candidate = None
        recent = None
        recent_path = ""
        recent_signature = None
        records_started_at = time.perf_counter()
        if recent_id:
            candidate_path = os.path.abspath(_record_path(recent_id))
            try:
                recent_signature = _record_signature(os.stat(candidate_path))
            except OSError:
                recent_signature = None
            loaded = _load_json(candidate_path) if recent_signature is not None else None
            if (
                isinstance(loaded, dict)
                and loaded.get("history_id") == recent_id
                and str((loaded.get("source") or {}).get("bot_name") or "") in ("", bot_name)
            ):
                recent = loaded
                recent_path = candidate_path
            else:
                print(
                    f"[ILLUST_HISTORY] 최근 히스토리 없음 또는 소속 변경, 최신 레코드 재탐색: "
                    f"bot={bot_name!r}, history={recent_id}"
                )
                _LAST_MATCHED_HISTORY.pop(recent_key, None)
        if recent is None and bot_name:
            recent, recent_path, recent_signature = _find_recent_record_locked(bot_name)
        perf["records_load_ms"] = (time.perf_counter() - records_started_at) * 1000.0
        if recent is not None:
            recent_history_id = str(recent.get("history_id") or "")
            candidate_started_at = time.perf_counter()
            candidate = _exact_tail_candidate_for_record(
                recent,
                incoming_past,
                current_hash,
                incoming_snapshot_hash,
                perf,
                incoming_current=incoming_current,
                feature_cache=feature_cache,
            )
            perf["candidate_match_ms"] = (time.perf_counter() - candidate_started_at) * 1000.0
            # A recent match gets priority only for unchanged source prose.
            # Edited/approximately matching text still uses the full search.
            if candidate is not None:
                records = [recent]
                perf.update(eligible_records=1, exact_candidates=1, candidate_strategy="recent_exact")
            else:
                print(
                    f"[ILLUST_HISTORY] 최근 히스토리 원문 일치 없음, 봇 전체 탐색: "
                    f"bot={bot_name!r}, history={recent_history_id}"
                )
        else:
            print(f"[ILLUST_HISTORY] 최근 히스토리 참조 없음, 봇 전체 탐색: bot={bot_name!r}")
        if candidate is None:
            preloaded = (
                {recent_path: (recent_signature, recent)}
                if recent is not None and recent_path and recent_signature is not None
                else None
            )
            records_started_at = time.perf_counter()
            records = _iter_records_locked(bot_name, preloaded=preloaded)
            perf["records_load_ms"] = float(perf.get("records_load_ms") or 0) + (
                time.perf_counter() - records_started_at
            ) * 1000.0
            candidate_started_at = time.perf_counter()
            candidate = _select_candidate(
                records,
                bot_name,
                incoming_past,
                current_hash,
                perf,
                incoming_current=incoming_current,
                feature_cache=feature_cache,
            )
            perf["candidate_match_ms"] = float(perf.get("candidate_match_ms") or 0) + (
                time.perf_counter() - candidate_started_at
            ) * 1000.0
        if bot_name:
            if candidate is not None:
                _LAST_MATCHED_HISTORY[recent_key] = str(candidate["record"]["history_id"])
            else:
                _LAST_MATCHED_HISTORY.pop(recent_key, None)
        plan_started_at = time.perf_counter()
        now = time.time()
        if candidate is None:
            history_id = f"hist_{uuid.uuid4().hex}"
            record = {
                "schema_version": 1,
                "history_id": history_id,
                "source": {"bot_name": str(bot_name or ""), "branch_id": "main"},
                "revision": 0,
                "created_at": now,
                "updated_at": now,
                "messages": [],
                "stored_chars": 0,
                "characters": {},
                "active_turn": {},
                "last_pipeline": {},
                "reroll_archive": [],
            }
            operation = "new"
            proposed_messages = incoming_past + [incoming_current]
            state_before = {}
            match = {"similarity": 0.0, "overlap_chars": 0, "matched_messages": 0}
        else:
            record = deepcopy(candidate["record"])
            history_id = str(record["history_id"])
            operation = str(candidate["operation"])
            match = deepcopy(candidate["alignment"])
            if operation == "append":
                new_past = incoming_past[int(match["incoming_end"]):]
                proposed_messages = _copy_messages(record.get("messages") or []) + new_past + [incoming_current]
                state_before = deepcopy(record.get("characters") or {})
            elif operation in ("reroll", "duplicate"):
                base_messages = _active_base_messages(record)
                if operation == "duplicate":
                    proposed_messages = _copy_messages(record.get("messages") or [])
                else:
                    # Risu reroll sends the same past snapshot and a replacement
                    # current response. Rebuild the active turn from that snapshot
                    # so a previously character-trimmed base can be recovered.
                    proposed_messages = incoming_past + [incoming_current]
                stored_state_before = (record.get("active_turn") or {}).get("state_before")
                state_before = deepcopy(
                    stored_state_before
                    if isinstance(stored_state_before, dict)
                    else (record.get("characters") or {})
                )
            else:
                print(f"[ILLUST_HISTORY] 지원하지 않는 준비 연산: operation={operation}")
                raise RuntimeError(f"지원하지 않는 히스토리 연산: {operation}")

        current_id = (
            str((record.get("active_turn") or {}).get("current_message_id") or "")
            if operation == "duplicate"
            else incoming_current["id"]
        )
        base_messages = [
            message for message in proposed_messages
            if str(message.get("id") or "") != current_id
        ]
        call1_history = _slice_messages_by_chars(base_messages, settings["call1_history_chars"])
        call2_history = _slice_messages_by_chars(base_messages, settings["call2_fallback_history_chars"])
        call3_history = _slice_messages_by_chars(base_messages, settings["call3_fallback_history_chars"])
        print(
            f"[ILLUST_HISTORY] 연속성 판정: history={history_id}, operation={operation}, "
            f"matched={match.get('matched_messages', 0)}, "
            f"overlap_chars={match.get('overlap_chars', 0)}, "
            f"similarity={float(match.get('similarity', 0.0)):.3f}"
        )
        result = {
            "history_id": history_id,
            "operation": operation,
            "expected_revision": int(record.get("revision") or 0),
            "record_before": record,
            "proposed_messages": proposed_messages,
            "current_message_id": current_id,
            "current_context": str(chats[target_index].get("data") or chats[target_index].get("content") or ""),
            "current_context_hash": current_hash,
            "base_context_hash": _snapshot_hash(base_messages),
            "state_before": state_before,
            "call1_history": call1_history,
            "call2_fallback_history": call2_history,
            "call3_fallback_history": call3_history,
            "settings": settings,
            "match": match,
            "bot_name": str(bot_name or ""),
            "workshop": "emotion" if str(workshop or "").strip().lower() == "emotion" else "illustration",
            "prepared_at": now,
        }
        perf["plan_build_ms"] = (time.perf_counter() - plan_started_at) * 1000.0

    total_ms = (time.perf_counter() - total_started_at) * 1000.0
    sequence_matcher_ms = float(perf.get("character_sequence_ms") or 0.0) + float(
        perf.get("word_sequence_ms") or 0.0
    )
    print(
        "[ILLUST_PERF] prepare_history 완료: "
        f"trace={str(trace_id or '-')!r}, bot={str(bot_name or '')!r}, "
        f"total_ms={total_ms:.1f}, input_ms={float(perf.get('input_prepare_ms') or 0.0):.1f}, "
        f"settings_ms={float(perf.get('settings_load_ms') or 0.0):.1f}, "
        f"lock_wait_ms={float(perf.get('lock_wait_ms') or 0.0):.1f}, "
        f"records_load_ms={float(perf.get('records_load_ms') or 0.0):.1f}, "
        f"candidate_match_ms={float(perf.get('candidate_match_ms') or 0.0):.1f}, "
        f"exact_pass_ms={float(perf.get('exact_pass_ms') or 0.0):.1f}, "
        f"fuzzy_pass_ms={float(perf.get('fuzzy_pass_ms') or 0.0):.1f}, "
        f"plan_build_ms={float(perf.get('plan_build_ms') or 0.0):.1f}, "
        f"records={len(records)}, eligible_records={int(perf.get('eligible_records') or 0)}, "
        f"incoming_past={len(incoming_past)}, operation={operation!r}, "
        f"strategy={str(perf.get('candidate_strategy') or 'new')!r}, "
        f"exact_candidates={int(perf.get('exact_candidates') or 0)}, "
        f"fuzzy_candidates={int(perf.get('fuzzy_candidates') or 0)}, "
        f"tail_calls={int(perf.get('tail_alignment_calls') or 0)}, "
        f"tail_ms={float(perf.get('tail_alignment_ms') or 0.0):.1f}, "
        f"similarity_calls={int(perf.get('message_similarity_calls') or 0)}, "
        f"similarity_ms={float(perf.get('message_similarity_ms') or 0.0):.1f}, "
        f"exact_hash_matches={int(perf.get('exact_hash_matches') or 0)}, "
        f"character_sequence_calls={int(perf.get('character_sequence_calls') or 0)}, "
        f"word_sequence_calls={int(perf.get('word_sequence_calls') or 0)}, "
        f"sequence_matcher_ms={sequence_matcher_ms:.1f}"
    )
    return result


def _safe_multi_char_results(value: dict) -> list[dict]:
    """분석에 필요한 다중 분리 입출력만 원본 프롬프트와 분리해 보존한다."""
    saved = []
    for item in value.get("items") or []:
        if not isinstance(item, dict):
            continue
        request = item.get("multi_char_layout_request")
        raw_response = str(item.get("multi_char_layout_raw_response") or "")
        layout = item.get("multi_char_layout")
        layout_error = str(item.get("multi_char_layout_error") or "")
        if not request and not raw_response and not isinstance(layout, dict) and not layout_error:
            continue
        saved.append({
            "slot": item.get("slot"),
            "request": deepcopy(request) if isinstance(request, dict) else {},
            "raw_response": raw_response[:50_000],
            "normalized_layout": deepcopy(layout) if isinstance(layout, dict) else {},
            "error": layout_error[:2_000],
        })
    return saved


def _safe_pipeline_snapshot(result: dict | None, error: str = "") -> dict:
    value = result if isinstance(result, dict) else {}
    return {
        "input_hash": str(value.get("history_input_hash") or ""),
        "status": "error" if error else "success",
        "error": str(error or "")[:2_000],
        "call1_result": deepcopy(value.get("call1_result") or {}),
        "time_place_result": deepcopy(value.get("time_place_result") or {}),
        "npc_generation_result": deepcopy(value.get("npc_generation_result") or {}),
        "profile_result": deepcopy(value.get("profile_result") or {}),
        **({"wardrobe_events": deepcopy(value["wardrobe_events"])}
           if "wardrobe_events" in value else {}),
        "call3_initial_out": str(value.get("call3_initial_output") or ""),
        "call3_out": str(value.get("call3_output") or ""),
        "call3_correction_used": bool(value.get("call3_correction_used")),
        "last_visual_by_character": deepcopy(value.get("last_visual_by_character") or {}),
        "multi_char_results": _safe_multi_char_results(value),
        "updated_at": time.time(),
    }


def finalize_history(plan: dict, result: dict | None = None, error: str = "") -> dict:
    """Commit original CHAT after the pipeline reaches a terminal state."""
    history_id = str(plan.get("history_id") or "")
    workshop = "emotion" if str(plan.get("workshop") or "").strip().lower() == "emotion" else "illustration"
    path = _record_path(history_id)
    with _IO_LOCK:
        _ensure_dirs()
        current = _load_json(path)
        record = deepcopy(plan.get("record_before") or {})
        operation = str(plan.get("operation") or "new")
        if current is not None:
            current_revision = int(current.get("revision") or 0)
            expected_revision = int(plan.get("expected_revision") or 0)
            if current_revision != expected_revision:
                conflicted_history_id = history_id
                history_id = f"hist_{uuid.uuid4().hex}"
                path = _record_path(history_id)
                print(
                    f"[ILLUST_HISTORY] 저장 revision 충돌로 독립 분기 보존: "
                    f"source_history={conflicted_history_id}, fork_history={history_id}, "
                    f"expected={expected_revision}, current={current_revision}"
                )
                record = deepcopy(plan.get("record_before") or {})
                record["history_id"] = history_id
                record["revision"] = 0
                record["created_at"] = time.time()
                source = deepcopy(record.get("source") or {})
                source["branch_id"] = f"revision_conflict_{uuid.uuid4().hex[:12]}"
                record["source"] = source
            else:
                record = current

        previous_turn = deepcopy(record.get("active_turn") or {})
        archive = list(record.get("reroll_archive") or [])
        if operation == "reroll" and previous_turn:
            archive.append({
                "reroll_index": int(previous_turn.get("reroll_index") or 0),
                "current_context_hash": previous_turn.get("current_context_hash", ""),
                "current_content": next((
                    str(message.get("content") or "")
                    for message in record.get("messages") or []
                    if str(message.get("id") or "") == str(previous_turn.get("current_message_id") or "")
                ), ""),
                "last_pipeline": deepcopy(record.get("last_pipeline") or {}),
                "archived_at": time.time(),
            })

        settings = normalize_settings(plan.get("settings"))
        archive = archive[-int(settings["reroll_archive_limit"]):] if settings["reroll_archive_limit"] else []
        proposed_messages, stored_chars = _trim_messages(
            plan.get("proposed_messages") or [],
            settings["storage_max_chars"],
        )
        result_value = result if isinstance(result, dict) else {}
        if error and operation == "duplicate":
            state_after = deepcopy(record.get("characters") or {})
        else:
            state_after = deepcopy(
                result_value.get("character_states_after")
                or plan.get("state_before")
                or {}
            )
        state_after, pruned_characters = _prune_character_states(
            state_after,
            proposed_messages,
        )
        if pruned_characters:
            print(
                f"[ILLUST_HISTORY] 보존 범위 밖 캐릭터 상태 정리: "
                f"history={history_id}, characters={pruned_characters}"
            )
        current_message_id = str(plan.get("current_message_id") or "")
        if not any(str(message.get("id") or "") == current_message_id for message in proposed_messages):
            # 현재 본문 하나가 저장 상한보다 길어 앞이 잘렸더라도 message 자체는 남는다.
            if proposed_messages:
                current_message_id = str(proposed_messages[-1].get("id") or current_message_id)
            else:
                print(f"[ILLUST_HISTORY] 저장 상한 적용 후 현재 메시지가 사라짐: history={history_id}")

        if operation == "reroll":
            reroll_index = int(previous_turn.get("reroll_index") or 0) + 1
        elif operation == "duplicate":
            reroll_index = int(previous_turn.get("reroll_index") or 0)
        else:
            reroll_index = 0
        record.update({
            "schema_version": 1,
            "history_id": history_id,
            "source": {
                "bot_name": str(plan.get("bot_name") or (record.get("source") or {}).get("bot_name") or ""),
                "branch_id": str((record.get("source") or {}).get("branch_id") or "main"),
                "workshop": "emotion" if str(workshop or "").strip().lower() == "emotion" else "illustration",
            },
            "revision": int(record.get("revision") or 0) + 1,
            "created_at": float(record.get("created_at") or time.time()),
            "updated_at": time.time(),
            "messages": proposed_messages,
            "stored_chars": stored_chars,
            "characters": state_after,
            "active_turn": {
                "base_context_hash": str(plan.get("base_context_hash") or ""),
                "current_context_hash": str(plan.get("current_context_hash") or ""),
                "current_message_id": current_message_id,
                "reroll_index": reroll_index,
                "state_before": deepcopy(plan.get("state_before") or {}),
                "state_after": state_after,
                "operation": operation,
                "committed_at": time.time(),
            },
            "last_pipeline": _safe_pipeline_snapshot(result, error),
            "reroll_archive": archive,
        })
        title_source = str(plan.get("current_context") or "").strip().replace("\n", " ")
        if title_source:
            record["title"] = title_source[:100]
        _backup_existing(path, f"{history_id}.json")
        try:
            _atomic_write_json(path, record)
            saved_bot = str(record["source"].get("bot_name") or "")
            try:
                _RECORD_BOT_INDEX[os.path.abspath(path)] = (_record_signature(os.stat(path)), saved_bot)
            except OSError:
                pass
            if saved_bot:
                _LAST_MATCHED_HISTORY[(os.path.abspath(RECORDS_DIR), saved_bot)] = history_id
            print(
                f"[ILLUST_HISTORY] 원문 히스토리 갱신 완료: history={history_id}, "
                f"operation={operation}, revision={record['revision']}, "
                f"chars={stored_chars}, pipeline_status={'error' if error else 'success'}"
            )
            return record
        except Exception as e:
            print(f"[ILLUST_HISTORY] 원문 히스토리 저장 실패: history={history_id}, error={e}")
            traceback.print_exc()
            raise


def _trim_all_records_locked(max_chars: int) -> None:
    for record in _iter_records_locked():
        messages, stored_chars = _trim_messages(record.get("messages") or [], max_chars)
        characters, pruned_characters = _prune_character_states(
            record.get("characters") or {},
            messages,
        )
        active_turn = deepcopy(record.get("active_turn") or {})
        if isinstance(active_turn.get("state_before"), dict):
            active_turn["state_before"], _ = _prune_character_states(
                active_turn["state_before"],
                messages,
            )
        if isinstance(active_turn.get("state_after"), dict):
            active_turn["state_after"], _ = _prune_character_states(
                active_turn["state_after"],
                messages,
            )
        if (
            messages == (record.get("messages") or [])
            and stored_chars == int(record.get("stored_chars") or 0)
            and characters == (record.get("characters") or {})
        ):
            continue
        path = _record_path(str(record.get("history_id") or ""))
        _backup_existing(path, f"{record.get('history_id')}.json")
        record["messages"] = messages
        record["stored_chars"] = stored_chars
        record["characters"] = characters
        record["active_turn"] = active_turn
        record["revision"] = int(record.get("revision") or 0) + 1
        record["updated_at"] = time.time()
        _atomic_write_json(path, record)
        if pruned_characters:
            print(
                f"[ILLUST_HISTORY] 설정 축소로 캐릭터 상태 정리: "
                f"history={record.get('history_id')}, characters={pruned_characters}"
            )
        print(
            f"[ILLUST_HISTORY] 저장 상한 즉시 적용: history={record.get('history_id')}, "
            f"chars={stored_chars}, max={max_chars}"
        )


def list_histories(query: str = "", limit: int = 100, workshop: str = "illustration") -> list[dict]:
    normalized_query = str(query or "").strip().casefold()
    target_workshop = "emotion" if str(workshop or "").strip().lower() == "emotion" else "illustration"
    safe_limit = max(1, min(500, int(limit)))
    with _IO_LOCK:
        records = _iter_records_locked()
    summaries = []
    for record in records:
        record_workshop = str((record.get("source") or {}).get("workshop") or "illustration").strip().lower()
        if record_workshop != target_workshop:
            continue
        message_text = "\n".join(str(item.get("content") or "") for item in record.get("messages") or [])
        character_names = " ".join(
            str((value or {}).get("canonical_name") or key)
            for key, value in (record.get("characters") or {}).items()
            if isinstance(value, dict)
        )
        haystack = "\n".join((
            str(record.get("history_id") or ""),
            str(record.get("title") or ""),
            str((record.get("source") or {}).get("bot_name") or ""),
            character_names,
            message_text,
        )).casefold()
        if normalized_query and normalized_query not in haystack:
            continue
        last_pipeline = record.get("last_pipeline") or {}
        active_turn = record.get("active_turn") or {}
        summaries.append({
            "history_id": record.get("history_id", ""),
            "title": record.get("title", ""),
            "bot_name": (record.get("source") or {}).get("bot_name", ""),
            "updated_at": record.get("updated_at", 0),
            "stored_chars": record.get("stored_chars", 0),
            "message_count": len(record.get("messages") or []),
            "character_count": len(record.get("characters") or {}),
            "reroll_index": active_turn.get("reroll_index", 0),
            "pipeline_status": last_pipeline.get("status", ""),
            "last_operation": active_turn.get("operation", ""),
        })
    summaries.sort(key=lambda item: float(item.get("updated_at") or 0), reverse=True)
    return summaries[:safe_limit]


def _tracked_history_summary(record: dict) -> dict:
    active_turn = record.get("active_turn") or {}
    return {
        "history_id": record.get("history_id", ""),
        "title": record.get("title", ""),
        "bot_name": (record.get("source") or {}).get("bot_name", ""),
        "updated_at": record.get("updated_at", 0),
        "revision": record.get("revision", 0),
        "operation": active_turn.get("operation", ""),
        "reroll_index": active_turn.get("reroll_index", 0),
        "characters": deepcopy(record.get("characters") or {}),
        "state_before": deepcopy(active_turn.get("state_before") or {}),
    }


def _save_history_states_locked(
    path: str,
    record: dict,
    characters: dict,
    state_before: dict,
) -> dict:
    history_id = str(record.get("history_id") or "")
    active_turn = record.setdefault("active_turn", {})
    if (record.get("characters") == characters
            and active_turn.get("state_before") == state_before
            and active_turn.get("state_after") == characters):
        print(f"[ILLUST_HISTORY] 상태 편집 변경 없음, 저장 생략: history={history_id}")
        return record
    _backup_existing(path, f"{history_id}.json")
    record["characters"] = deepcopy(characters)
    active_turn["state_before"] = deepcopy(state_before)
    active_turn["state_after"] = deepcopy(characters)
    record["revision"] = int(record.get("revision") or 0) + 1
    record["updated_at"] = time.time()
    try:
        _atomic_write_json(path, record)
    except Exception as e:
        print(f"[ILLUST_HISTORY] 상태 편집 저장 실패: history={history_id}, error={e}")
        traceback.print_exc()
        raise
    print(
        f"[ILLUST_HISTORY] 캐릭터 추적 상태 편집 저장: history={history_id}, "
        f"characters={list(characters)}, revision={record['revision']}"
    )
    return record


def list_bot_recent_character_states(
    bot_name: str,
    *,
    workshop: str = "illustration",
    limit: int = 8,
) -> list[dict]:
    """Return lightweight recent tracked character states for one bot without loading messages."""
    target_bot = str(bot_name or "").strip()
    if not target_bot:
        return []
    target_workshop = "emotion" if str(workshop or "").strip().lower() == "emotion" else "illustration"
    safe_limit = max(1, min(30, int(limit)))
    with _IO_LOCK:
        _ensure_dirs()
        candidates = []
        try:
            with os.scandir(RECORDS_DIR) as entries:
                for entry in entries:
                    if not entry.name.endswith(".json"):
                        continue
                    path = os.path.abspath(entry.path)
                    try:
                        stat = entry.stat()
                    except OSError:
                        continue
                    candidates.append((stat.st_mtime_ns, entry.name, path, _record_signature(stat)))
        except Exception as e:
            print(f"[ILLUST_HISTORY] 봇별 최근 상태 스캔 실패: bot={target_bot!r}, error={e}")
            traceback.print_exc()
            return []
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        matched = []
        for _, name, path, signature in candidates:
            indexed = _RECORD_BOT_INDEX.get(path)
            if indexed is not None and indexed[0] == signature:
                if indexed[1] != target_bot:
                    continue
            record, record_bot = _load_valid_record_locked(path, name, signature)
            if record is None or record_bot != target_bot:
                continue
            record_workshop = str((record.get("source") or {}).get("workshop") or "illustration").strip().lower()
            if record_workshop != target_workshop:
                continue
            matched.append(_tracked_history_summary(record))
            if len(matched) >= safe_limit:
                break
    matched.sort(key=lambda item: float(item.get("updated_at") or 0), reverse=True)
    return matched[:safe_limit]


def update_history_character_state(
    history_id: str,
    character_name: str,
    *,
    character_state: dict | None = None,
    state_before: dict | None = None,
    remove_character_state: bool = False,
    remove_state_before: bool = False,
) -> dict | None:
    """Update a single character's tracked state in one history without clobbering other characters."""
    target_name = str(character_name or "").strip()
    if not target_name:
        raise ValueError("캐릭터 이름이 필요합니다.")
    if (
        character_state is None
        and state_before is None
        and not remove_character_state
        and not remove_state_before
    ):
        raise ValueError("저장할 캐릭터 상태가 필요합니다.")
    if character_state is not None and not isinstance(character_state, dict):
        raise ValueError("캐릭터 상태는 JSON 객체여야 합니다.")
    if state_before is not None and not isinstance(state_before, dict):
        raise ValueError("현재 턴 시작 상태는 JSON 객체여야 합니다.")

    def _find_key(mapping: dict) -> str:
        for key, value in mapping.items():
            if isinstance(value, dict) and str(value.get("canonical_name") or key).strip().casefold() == target_name.casefold():
                return key
            if str(key).strip().casefold() == target_name.casefold():
                return key
        return target_name.casefold()

    with _IO_LOCK:
        path = _record_path(history_id)
        record = _load_json(path)
        if record is None:
            print(f"[ILLUST_HISTORY] 단일 캐릭터 상태 편집 대상 없음: history={history_id}")
            return None
        next_characters = deepcopy(record.get("characters") or {})
        next_state_before = deepcopy((record.get("active_turn") or {}).get("state_before") or {})
        if remove_character_state:
            next_characters.pop(_find_key(next_characters), None)
        elif character_state is not None:
            key = _find_key(next_characters)
            entry = deepcopy(character_state)
            entry.setdefault("canonical_name", target_name)
            next_characters[key] = entry
        if remove_state_before:
            next_state_before.pop(_find_key(next_state_before), None)
        elif state_before is not None:
            key = _find_key(next_state_before)
            entry = deepcopy(state_before)
            entry.setdefault("canonical_name", target_name)
            next_state_before[key] = entry
        saved = _save_history_states_locked(path, record, next_characters, next_state_before)
        return _tracked_history_summary(saved)


def get_history(
    history_id: str,
    *,
    characters: dict | None = None,
    state_before: dict | None = None,
) -> dict | None:
    """Read a history, optionally saving edited continuation and reroll states."""
    with _IO_LOCK:
        path = _record_path(history_id)
        record = _load_json(path)
        if record is None:
            print(f"[ILLUST_HISTORY] 상세 조회 대상 없음: history={history_id}")
            return None
        if characters is not None or state_before is not None:
            if not isinstance(characters, dict) or not isinstance(state_before, dict):
                print(
                    f"[ILLUST_HISTORY] 상태 편집 형식 오류: history={history_id}, "
                    f"characters={characters!r}, state_before={state_before!r}"
                )
                raise ValueError("캐릭터 상태와 현재 턴 시작 상태는 JSON 객체여야 합니다.")
            return _save_history_states_locked(path, record, characters, state_before)
        return record


def delete_history(history_id: str) -> str:
    path = _record_path(history_id)
    with _IO_LOCK:
        if not os.path.isfile(path):
            print(f"[ILLUST_HISTORY] 삭제 대상 없음: history={history_id}")
            raise FileNotFoundError(f"채팅 히스토리를 찾지 못했습니다: {history_id}")
        _ensure_dirs()
        _backup_existing(path, f"{history_id}.json")
        destination = os.path.join(
            TRASH_DIR,
            f"{history_id}.{time.strftime('%Y%m%d_%H%M%S')}.{time.time_ns()}.json",
        )
        try:
            shutil.move(path, destination)
            _RECORD_BOT_INDEX.pop(os.path.abspath(path), None)
            for key, value in list(_LAST_MATCHED_HISTORY.items()):
                if value == history_id:
                    _LAST_MATCHED_HISTORY.pop(key, None)
            print(
                f"[ILLUST_HISTORY] 히스토리 휴지통 이동 완료: "
                f"history={history_id}, destination={destination}"
            )
            return destination
        except Exception as e:
            print(f"[ILLUST_HISTORY] 히스토리 삭제 실패: history={history_id}, error={e}")
            traceback.print_exc()
            raise
