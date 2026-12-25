"""Illustration history and live video-render/video-input execution graphs."""
import asyncio
import base64
import contextvars
import copy
import functools
import hashlib
import inspect
import json
import os
import re
import shutil
import time
import traceback
import uuid

from app_paths import DATA_DIR
from json_store import _write_bytes_atomic, write_json_atomic
from modes.illustration_prompt_assembly import input_variables

_run = contextvars.ContextVar("illustration_flow_run", default=None)
_frontier = contextvars.ContextVar("illustration_flow_frontier", default=())
_node = contextvars.ContextVar("illustration_flow_node", default=None)
_branches = contextvars.ContextVar("illustration_flow_branches", default=None)
_reserved = contextvars.ContextVar("illustration_flow_reserved", default=None)
_latest = None
_latest_video = None
_latest_video_input = None
_latest_lora_feedback = None
_notify = None
HISTORY_LIMIT = 8
WORKSHOPS = ("illustration", "emotion")
# Each workshop owns a separate record space. Emotion illustrations must never
# share the illustration store or directory; the history API reads one space
# and never filters another workshop's runs out of it.
_history_dirs = {
    "illustration": DATA_DIR / "illustration_flow",
    "emotion": DATA_DIR / "emotion_illustration_flow",
}
_histories = {workshop: {} for workshop in WORKSHOPS}
# Direct id lookup across both spaces (cancel, node detail, continuation).
_history = {}
_history_dirty = set()
_history_task = None
HISTORY_SAVE_INTERVAL = 2.0
_HISTORY_IMAGE_FIELDS = ("_preview_image", "_preview_mask", "_preview_source")
_HISTORY_STORED_FIELDS = (
    *_HISTORY_IMAGE_FIELDS,
    "submitted_prompt",
    "input",
    "input_variables",
    "output",
    "attempts",
    "call1_state_table",
    "time_place_state_table",
    "profile_state_table",
    "emotion_state_table",
    "validation_warnings",
)
_HISTORY_STORED_FIELD_SET = frozenset(_HISTORY_STORED_FIELDS)
_history_field_cache = {}


def normalize_workshop(value) -> str:
    return "emotion" if str(value or "").strip().lower() == "emotion" else "illustration"


def run_workshop(run) -> str:
    return normalize_workshop((run or {}).get("workshop"))


def _session_workshop(session_id) -> str:
    """Resolve a run's workshop from its persisted session metadata."""
    session_id = str(session_id or "")
    if not session_id:
        return "illustration"
    try:
        from modes import illustration_context_pipeline
        return normalize_workshop(
            (illustration_context_pipeline.get_session(session_id) or {}).get("workshop")
        )
    except Exception:
        return "illustration"


def _legacy_workshop(run) -> str:
    """Place records written before per-workshop storage in their real space.

    Composite assembly is the emotion workshop's exclusive output, so a node
    from that stage identifies its run even when the session is gone.
    """
    if "workshop" in run:
        return run_workshop(run)
    for node in (run.get("nodes") or {}).values():
        if node.get("layout_group") == "illustration_postprocess":
            return "emotion"
    return _session_workshop(run.get("session_id"))


ROOT_TYPES = {"illustration", "illustration_llm_build", "illustration_easy_edit", "character_maker_illustration", "regenerate"}
BACKGROUND_LLM_TYPES = {"illustration_quality_inspection", "illustration_visual_correction", "illustration_visual_selection"}
VIDEO_INPUT_TYPES = {
    "video_instruction_draft", "video_instruction_refine", "video_instruction_direct",
}
VIDEO_TYPES = {
    "video_prompt_build", "video_i2v", "video_first_last", "video_ref2v", "video_postprocess",
}
VIDEO_RENDER_TYPES = {"video_i2v", "video_first_last", "video_ref2v"}
VIDEO_INPUT_EVENT_LABELS = {
    "session_start": "영상 입력 시작",
    "restore_original": "원문으로 되돌리기",
    "apply_direction": "방향 수정안 적용",
    "discard_direction": "방향 수정안 폐기",
}
TERMINAL = {"completed", "failed", "cancelled", "skipped"}


def configure(notify):
    global _notify, _latest
    _notify = notify
    if any(_histories.values()):
        return
    for directory_workshop, directory in _history_dirs.items():
        restored = []
        if directory.is_dir():
            for path in directory.glob("*.json"):
                try:
                    run = json.loads(path.read_text(encoding="utf-8"))
                    if run.get("kind") != "illustration" or path.stem != run["id"]:
                        continue
                    for node in run["nodes"].values():
                        for key, filename in node.pop("_stored_fields", {}).items():
                            if key not in _HISTORY_STORED_FIELDS or os.path.basename(filename) != filename:
                                raise ValueError("Invalid illustration flow field reference")
                            stored_path = directory / run["id"] / filename
                            node[key] = (stored_path.read_bytes() if key in _HISTORY_IMAGE_FIELDS
                                         else json.loads(stored_path.read_text(encoding="utf-8")))
                    # Existing standalone character regenerations were recorded before
                    # their queue requests explicitly opted out of illustration history.
                    if (not run.get("session_id") and not run.get("backup_names")
                            and str(run.get("label") or "").startswith("캐릭터 이미지 재생성 · ")
                            and any(node.get("kind") == "request" and node.get("task_key") == "illustration"
                                    and not node.get("dependencies") for node in run["nodes"].values())):
                        path.unlink(missing_ok=True)
                        print(f"[ILLUST_FLOW] 캐릭터 이미지 재생성 기록 제거: run={run['id']}")
                        continue
                    run["workshop"] = _legacy_workshop(run)
                    for node in run["nodes"].values():
                        for key in _HISTORY_IMAGE_FIELDS:
                            if isinstance(node.get(key), str):
                                node[key] = base64.b64decode(node[key], validate=True)
                        if node["status"] not in TERMINAL:
                            node.update(status="cancelled", ended_at=run["updated_at"],
                                        error="프로그램이 종료되어 중단된 작업입니다.")
                    if run["status"] not in TERMINAL:
                        run.update(status="cancelled", cancel_requested=True)
                    run["_active_llm_tasks"] = set()
                    # Move legacy records out of the shared directory so the next
                    # startup restores them in their own space.
                    if run["workshop"] != directory_workshop:
                        destination = _history_dirs[run["workshop"]] / path.name
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        stored_directory = directory / run["id"]
                        if stored_directory.is_dir():
                            shutil.copytree(stored_directory, destination.with_suffix(""), dirs_exist_ok=True)
                        shutil.copy2(path, destination)
                        path.unlink(missing_ok=True)
                        if stored_directory.is_dir():
                            shutil.rmtree(stored_directory)
                        print(
                            f"[ILLUST_FLOW] 흐름 기록 공간 이동: run={run['id']}, "
                            f"{directory_workshop} -> {run['workshop']}"
                        )
                    restored.append(run)
                except Exception:
                    print(f"[ILLUST_FLOW] 기록 복원 실패: {path}")
                    traceback.print_exc()
        for run in sorted(restored, key=lambda value: value["created_at"])[-HISTORY_LIMIT:]:
            workshop = run_workshop(run)
            _histories[workshop][run["id"]] = run
            _history[run["id"]] = run
            if workshop == "illustration":
                _latest = run


def find_run(run_id, *, kind="illustration"):
    if kind == "illustration":
        return _history.get(run_id)
    run = {"video": _latest_video, "video_input": _latest_video_input,
           "lora_feedback": _latest_lora_feedback}.get(kind)
    return run if run and run["id"] == run_id else None


def active_run_ids_for_session(session_id: str) -> list[str]:
    normalized = str(session_id or "").strip()
    if not normalized:
        return []
    return [
        run["id"]
        for run in _history.values()
        if (
            str(run.get("session_id") or "").strip() == normalized
            or normalized in (run.get("_alias_session_ids") or ())
        )
        and run.get("status") not in TERMINAL
    ]


def _register_illustration_run(
    label: str,
    *,
    workshop: str = "illustration",
    session_id: str = "",
    status: str = "waiting",
    auto_open: bool | None = None,
    extra: dict | None = None,
) -> dict:
    """Create and register one illustration flow run in its workshop history."""
    global _latest
    normalized_workshop = normalize_workshop(workshop)
    normalized_session_id = str(session_id or "").strip()
    now = time.time()
    run = {
        "id": uuid.uuid4().hex,
        "kind": "illustration",
        "label": str(label),
        "status": status,
        "cancel_requested": False,
        "created_at": now,
        "updated_at": now,
        "revision": 0,
        "nodes": {},
        "_active_llm_tasks": set(),
        "session_id": normalized_session_id,
        "backup_names": [],
        "workshop": normalized_workshop,
    }
    if auto_open is not None:
        run["auto_open"] = bool(auto_open)
    if extra:
        run.update(extra)
    run["group_label"] = (
        normalized_session_id[:12]
        if normalized_session_id
        else f"flow_{run['id'][:8]}"
    )
    if normalized_workshop == "illustration":
        _latest = run
    _histories[normalized_workshop][run["id"]] = run
    _history[run["id"]] = run
    while len(_histories[normalized_workshop]) > HISTORY_LIMIT:
        expired = next(iter(_histories[normalized_workshop]))
        del _histories[normalized_workshop][expired]
        _history.pop(expired, None)
    return run


def start_batch_run(
    label: str,
    *,
    workshop: str = "illustration",
    session_id: str = "",
    task_key: str = "illustration_batch_redraw",
    auto_open: bool = False,
    input_data: dict | None = None,
    summary: str = "",
) -> tuple[dict, str]:
    """Create one shared flow run with a single root request node for a batch of images."""
    run = _register_illustration_run(
        label,
        workshop=workshop,
        session_id=session_id,
        status="waiting",
        auto_open=auto_open,
        extra={"_batch_enqueuing": True},
    )
    root_node_id = add_node(
        run,
        run["label"],
        dependencies=(),
        kind="request",
        task_key=task_key,
        executor="process",
        layout_group=None,
        status="waiting",
        summary=summary or "배치 생성 대기",
        input=serializable(input_data or {}),
    )
    run["_batch_root_node_id"] = root_node_id
    return run, root_node_id


def finish_batch_enqueue(run: dict | None) -> None:
    """Finish batch enqueueing, discarding empty runs or syncing completed ones."""
    global _latest
    if not isinstance(run, dict) or not run.get("_batch_root_node_id"):
        return
    run["_batch_enqueuing"] = False
    jobs = [node for node in run["nodes"].values() if node.get("kind") == "image"]
    if not jobs:
        workshop = run_workshop(run)
        _histories[workshop].pop(run["id"], None)
        _history.pop(run["id"], None)
        _history_dirty.discard(run["id"])
        if _latest is run:
            _latest = next(reversed(list(_histories["illustration"].values())), None)
        return
    _sync_batch_run(run)


def _sync_batch_run(run: dict) -> None:
    """Keep a batch redraw flow's root node, status, and single result node in sync."""
    batch_root_id = run.get("_batch_root_node_id")
    if not batch_root_id:
        return
    jobs = [node for node in run["nodes"].values() if node.get("kind") == "image"]
    root_node = run["nodes"].get(batch_root_id)
    if any(node["status"] == "processing" for node in jobs):
        if root_node is not None and root_node.get("status") == "waiting":
            update(
                run,
                batch_root_id,
                status="processing",
                started_at=root_node.get("started_at") or time.time(),
                summary=f"{len(jobs)}장 생성 진행 중",
            )
        if run["status"] == "waiting":
            run["status"] = "processing"
            changed(run)
    if run.get("_batch_enqueuing") or run["status"] in TERMINAL or not jobs:
        return
    if any(node["status"] not in TERMINAL for node in jobs):
        if (
            run.get("cancel_requested")
            and root_node is not None
            and root_node.get("status") not in TERMINAL
            and root_node.get("status") != "cancelling"
        ):
            update(run, batch_root_id, status="cancelling", summary="작업 중단 중")
        return
    completed_count = sum(node["status"] == "completed" for node in jobs)
    failed_count = sum(node["status"] == "failed" for node in jobs)
    cancelled_count = sum(node["status"] == "cancelled" for node in jobs)
    if run.get("cancel_requested") or (cancelled_count and not failed_count):
        status = "cancelled"
    elif failed_count:
        status = "failed"
    else:
        status = "completed"
    now = time.time()
    if root_node is not None and root_node.get("status") not in TERMINAL:
        parts = [f"{completed_count}장 완료"]
        if failed_count:
            parts.append(f"{failed_count}장 실패")
        if cancelled_count:
            parts.append(f"{cancelled_count}장 취소")
        update(
            run,
            batch_root_id,
            status=status,
            started_at=root_node.get("started_at") or run.get("created_at") or now,
            ended_at=now,
            summary=" · ".join(parts),
            error=("사용자가 삽화 처리 흐름을 중단했습니다" if status == "cancelled" else ""),
        )
    delivery_nodes = {
        key: value for key, value in run["nodes"].items()
        if value.get("task_key") != "illustration_quality_inspection"
        and value.get("kind") != "result"
    }
    depended = {dep for node in delivery_nodes.values() for dep in node["dependencies"]}
    leaves = [node_id for node_id in delivery_nodes if node_id not in depended]
    image_nodes = [
        key for key, value in delivery_nodes.items()
        if value.get("image_url")
        and value.get("kind") != "reference"
        and value.get("task_key") not in BACKGROUND_LLM_TYPES
    ]
    if not any(node.get("kind") == "result" for node in run["nodes"].values()):
        add_node(
            run,
            "결과 반환",
            dependencies=leaves,
            status=status,
            ended_at=now,
            kind="result",
            executor="process",
            output={
                "total": len(jobs),
                "completed": completed_count,
                "failed": failed_count,
                "cancelled": cancelled_count,
                "backup_names": list(run.get("backup_names") or []),
            },
            image_nodes=image_nodes,
        )
    run["status"] = status
    changed(run)


def ensure_simple_live_run(
    session_id: str,
    label: str,
    *,
    workshop: str = "illustration",
    input_data: dict | None = None,
) -> tuple[dict, str]:
    """Create one unified chapter flow run for a live Simple Mode reply."""
    normalized_session_id = str(session_id or "").strip()
    run = _register_illustration_run(
        str(label or f"심플 실시간 삽화 · {normalized_session_id[:12]}"),
        workshop=workshop,
        session_id=normalized_session_id,
        status="processing",
        extra={
            "_alias_session_ids": {normalized_session_id} if normalized_session_id else set(),
        },
    )
    root_node_id = add_node(
        run,
        run["label"],
        dependencies=(),
        kind="request",
        task_key="illustration_llm_build",
        executor="process",
        layout_group=None,
        status="processing",
        started_at=run["created_at"],
        summary="심플 실시간 생성 진행 중",
        input=serializable(input_data or {"session_id": run["session_id"]}),
    )
    return run, root_node_id


def bind_simple_live_session_id(
    run: dict,
    root_node_id: str,
    *,
    session_id: str,
    label: str | None = None,
    input_data: dict | None = None,
) -> None:
    """Bind a canonical Risu session ID onto an already-running Simple Mode flow."""
    if not isinstance(run, dict):
        return
    normalized = str(session_id or "").strip()
    if normalized:
        aliases = run.setdefault("_alias_session_ids", set())
        if run.get("session_id"):
            aliases.add(str(run["session_id"]).strip())
        aliases.add(normalized)
        run["session_id"] = normalized
        run["group_label"] = normalized[:12]
    if label:
        run["label"] = str(label)
    node = run.get("nodes", {}).get(root_node_id)
    if node is not None:
        if label:
            node["label"] = str(label)
        if input_data is not None:
            node["input"] = serializable(input_data)
    changed(run)


def cancel_simple_live_run(run: dict, reason: str = "사용자가 심플 실시간 삽화를 취소했습니다") -> None:
    """Terminate an unattached Simple Mode flow run on live cancellation/reroll."""
    if not isinstance(run, dict) or run.get("status") in TERMINAL:
        return
    now = time.time()
    run["cancel_requested"] = True
    for node_id, node in list(run.get("nodes", {}).items()):
        if node.get("status") not in TERMINAL:
            node.update(
                status="cancelled",
                ended_at=node.get("ended_at") or now,
                error=reason,
                output=_failure_output(node, reason, "작업 취소"),
            )
    run["status"] = "cancelled"
    changed(run)


def history(workshop="illustration"):
    """Return lightweight newest-first entries from one workshop's own space."""
    runs = _histories[normalize_workshop(workshop)]
    return [{key: copy.deepcopy(run.get(key)) for key in
             ("id", "label", "session_id", "group_label", "status", "created_at", "updated_at", "revision")} | {
                 "active": run["status"] not in TERMINAL or any(
                     node["status"] not in TERMINAL for node in run["nodes"].values()),
                 "backup_names": list(run.get("backup_names", [])),
             } for run in reversed(list(runs.values()))]


_PREVIEW_IMAGE_COMPACT_MIN_BYTES = 256 * 1024
_TRANSIENT_NODE_FIELDS = frozenset({"_cached_moss_layout", "_preview_image_from_backup"})


def _is_webp_bytes(data: bytes) -> bool:
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"


def _compact_preview_image_bytes(image_bytes: bytes) -> bytes:
    """Re-encode oversized raw PNG flow previews to WebP off the event loop."""
    if (
        not isinstance(image_bytes, bytes)
        or len(image_bytes) <= _PREVIEW_IMAGE_COMPACT_MIN_BYTES
        or _is_webp_bytes(image_bytes)
    ):
        return image_bytes
    try:
        from io import BytesIO
        from PIL import Image, ImageOps

        with Image.open(BytesIO(image_bytes)) as opened:
            image = ImageOps.exif_transpose(opened)
            image = image.convert("RGBA" if "A" in image.getbands()
                                  or "transparency" in image.info else "RGB")
            image.info.clear()
            out = BytesIO()
            image.save(out, format="WEBP", quality=88, method=2)
            encoded = out.getvalue()
            if encoded and len(encoded) < len(image_bytes):
                return encoded
    except Exception:
        pass
    return image_bytes


def record_backup(backup_name, *, preview_image_bytes=None):
    run = _run.get()
    if run is None or run.get("kind") != "illustration":
        return None
    if isinstance(preview_image_bytes, bytes) and preview_image_bytes:
        # Reuse the already-encoded backup WebP (~150 KB) instead of keeping a
        # duplicate 2.5 MB raw PNG in RAM and data/illustration_flow/.
        target_node = None
        for node_id in _frontier.get():
            candidate = run["nodes"].get(node_id)
            if not candidate:
                continue
            if candidate.get("kind") == "image" or candidate.get("image_url"):
                target_node = candidate
                break
            for dep_id in candidate.get("dependencies") or ():
                dep = run["nodes"].get(dep_id)
                if dep and (dep.get("kind") == "image" or dep.get("image_url")):
                    target_node = dep
                    break
            if target_node is not None:
                break
        if target_node is not None:
            target_node["_preview_image"] = preview_image_bytes
            target_node["_preview_image_from_backup"] = True
            if not target_node.get("image_url"):
                target_node["image_url"] = (
                    f"/api/illustration_flow?run={run['id']}&node={target_node['id']}&image=1&v={time.time_ns()}"
                )
    names = run.setdefault("backup_names", [])
    if backup_name not in names:
        names.append(backup_name)
        changed(run)
    return run["id"]


def current_workshop():
    """Workshop of the flow run executing in this queue context, if any."""
    run = _run.get()
    if run is None or run.get("kind") != "illustration":
        return None
    return run_workshop(run)


def backup_workshops():
    """Map each retained backup name to the workshop that produced it.

    Backups are already bound to their flow run; this gives the backup listing
    the same separation as the flow history even when the image metadata has
    no workshop stamp (records written before the stamp existed).
    """
    mapping = {}
    for workshop, runs in _histories.items():
        for run in runs.values():
            for name in run.get("backup_names") or ():
                mapping[name] = workshop
    return mapping


def _write_history(payloads, retained):
    """Write large node fields once; recurring checkpoints contain only references."""
    for run_id, (workshop, payload) in payloads.items():
        directory = _history_dirs[workshop]
        stored_directory = directory / run_id
        cache = _history_field_cache.setdefault((workshop, run_id), {})
        referenced = set()
        for node_id, node in payload["nodes"].items():
            stored_fields = {}
            for key in _HISTORY_STORED_FIELDS:
                if key not in node:
                    continue
                value = node.pop(key)
                if value is None or value == "":
                    node[key] = value
                    continue
                cached = cache.get((node_id, key))
                if cached is not None and (cached[0] is value or cached[0] == value):
                    filename = cached[1]
                else:
                    if key == "_preview_image" and isinstance(value, bytes):
                        compacted = _compact_preview_image_bytes(value)
                        if compacted is not value:
                            live_run = _history.get(run_id)
                            live_node = (live_run or {}).get("nodes", {}).get(node_id)
                            if live_node is not None and live_node.get(key) is value:
                                live_node[key] = compacted
                            value = compacted
                    data = (value if key in _HISTORY_IMAGE_FIELDS else
                            json.dumps(serializable(value), ensure_ascii=False, allow_nan=False,
                                       separators=(",", ":")).encode("utf-8"))
                    filename = hashlib.sha256(data).hexdigest() + (".bin" if key in _HISTORY_IMAGE_FIELDS else ".json")
                    stored_path = stored_directory / filename
                    if not stored_path.is_file():
                        _write_bytes_atomic(stored_path, data)
                    cache[node_id, key] = (value, filename)
                stored_fields[key] = filename
                referenced.add(filename)
            if stored_fields:
                node["_stored_fields"] = stored_fields
        # Publish references only after their data is durably stored.
        write_json_atomic(directory / f"{run_id}.json", serializable(payload))
        if stored_directory.is_dir():
            for path in stored_directory.iterdir():
                if path.is_file() and path.name not in referenced:
                    path.unlink(missing_ok=True)
        for key in list(cache):
            if key[1] not in payload["nodes"].get(key[0], {}).get("_stored_fields", {}):
                del cache[key]
    for workshop, directory in _history_dirs.items():
        if not directory.is_dir():
            continue
        for path in directory.glob("*.json"):
            if path.stem not in retained[workshop]:
                path.unlink(missing_ok=True)
                stored_directory = directory / path.stem
                if stored_directory.is_dir():
                    shutil.rmtree(stored_directory)
        for cache_key in list(_history_field_cache):
            if cache_key[0] == workshop and cache_key[1] not in retained[workshop]:
                del _history_field_cache[cache_key]


async def _persist_history():
    while _history_dirty:
        await asyncio.sleep(HISTORY_SAVE_INTERVAL)
        dirty = set(_history_dirty)
        _history_dirty.clear()
        payloads = {}
        for run_id in dirty & _history.keys():
            run = _history[run_id]
            workshop = run_workshop(run)
            # Detach lightweight metadata on the loop while sharing immutable/replaced
            # stored field references (images, prompts, state tables, attempts) so
            # checkpointing does not deep-copy megabytes on the event loop.
            nodes_snapshot = {}
            for node_id, node in run["nodes"].items():
                copied_node = {}
                for field_key, field_val in node.items():
                    if field_key in _TRANSIENT_NODE_FIELDS:
                        continue
                    if field_key in _HISTORY_STORED_FIELD_SET:
                        copied_node[field_key] = field_val
                    else:
                        copied_node[field_key] = copy.deepcopy(field_val)
                nodes_snapshot[node_id] = copied_node
            payload = {
                key: copy.deepcopy(value)
                for key, value in run.items()
                if not key.startswith("_") and key not in {"publish_pending", "nodes"}
            }
            payload["nodes"] = nodes_snapshot
            payload["workshop"] = workshop
            payloads[run_id] = (workshop, payload)
        retained = {workshop: set(runs) for workshop, runs in _histories.items()}
        try:
            await asyncio.to_thread(_write_history, payloads, retained)
        except Exception:
            print("[ILLUST_FLOW] 기록 저장 실패")
            traceback.print_exc()


async def flush_history(_app=None):
    if _history_task is not None:
        await _history_task


def _compact_submitted_prompt(value):
    """Strip heavy inline base64 asset blobs from flow-stored submitted_prompt copies.

    The real backup file under data/workflow_backup/*_submitted_prompt.json retains
    full Base64 bytes for regeneration. Flow nodes only inspect layout/settings and
    already display reference images via image_url, so carrying 1..4 MB of Base64
    per image node only bloats RAM, disk I/O, and detail responses.
    """
    if not isinstance(value, dict):
        return value
    assets = value.get("assets")
    if not isinstance(assets, dict) or not assets:
        return value
    compact_assets = {}
    changed_any = False
    for key, entry in assets.items():
        if isinstance(entry, dict) and isinstance(entry.get("data"), str):
            raw_len = len(entry["data"])
            compact_assets[key] = {
                **{k: v for k, v in entry.items() if k != "data"},
                "bytes": (raw_len * 3) // 4,
                "omitted": True,
            }
            changed_any = True
        elif isinstance(entry, str) and len(entry) > 256:
            compact_assets[key] = {"bytes": (len(entry) * 3) // 4, "omitted": True}
            changed_any = True
        else:
            compact_assets[key] = entry
    if not changed_any:
        return value
    return {**value, "assets": compact_assets}


def _moss_preview_layout(node):
    """Normalized bbox layout for a MOSS generation node, if it has one."""
    prompt = node.get("submitted_prompt")
    if not isinstance(prompt, dict) or not isinstance(prompt.get("moss"), dict):
        return None
    cached = node.get("_cached_moss_layout")
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] is prompt:
        return cached[1]
    try:
        from modes.moss_prompt_builder import preview_layout
        layout = preview_layout(prompt)
        node["_cached_moss_layout"] = (prompt, layout)
        return layout
    except Exception as exc:
        print(f"[ILLUST_FLOW:MOSS] bbox 미리보기 변환 실패: node={node.get('id')!r}, error={exc}")
        traceback.print_exc()
        return None


def snapshot(run=None, *, kind="illustration", workshop="illustration"):
    latest_by_kind = {
        "illustration": next(
            reversed(list(_histories[normalize_workshop(workshop)].values())), None
        ),
        "video": _latest_video,
        "video_input": _latest_video_input,
        "lora_feedback": _latest_lora_feedback,
    }
    run = run if run is not None else latest_by_kind.get(kind)
    if run is None:
        return None
    # Backfill the final-result view for emotion runs recorded before it existed.
    if run_workshop(run) == "emotion":
        for node in run["nodes"].values():
            if node.get("kind") == "result" and "final_result" not in node:
                node["final_result"] = _final_result_payload(run)
                _mark_changed(run)
    nodes = []
    for node in run["nodes"].values():
        preview = {k: copy.deepcopy(v) for k, v in node.items()
                   if k not in {"input", "input_variables", "output", "submitted_prompt", "attempts", "_preview_image", "_preview_mask", "_preview_source", "_cached_moss_layout", "_preview_image_from_backup", "call1_state_table", "time_place_state_table", "profile_state_table", "emotion_state_table", "validation_warnings"}}
        preview["attempt_count"] = sum(
            event.get("type") == "attempt_start" for event in node.get("attempts", []))
        preview["validation_warnings"] = [
            {k: copy.deepcopy(v) for k, v in warning.items() if k != "input"}
            for warning in node.get("validation_warnings", [])]
        # MOSS generation nodes carry their boxes in the submitted layout
        # document instead of a MULTI-CHAR-MASK node. Expose the normalized
        # regions so the flow preview can draw the same bbox overlay.
        moss_layout = _moss_preview_layout(node)
        if moss_layout is not None:
            preview["moss_layout"] = moss_layout
        nodes.append(preview)
    return {
        key: copy.deepcopy(value)
        for key, value in run.items()
        if not key.startswith("_") and key not in {"nodes", "publish_pending"}
    } | {
        "nodes": nodes,
    }


def detail(run_id, node_id):
    for run in (find_run(run_id), _latest_video, _latest_video_input, _latest_lora_feedback):
        if run is not None and run["id"] == run_id:
            node = run["nodes"].get(node_id)
            if (node is not None and node.get("kind") == "result"
                    and "final_result" not in node and run_workshop(run) == "emotion"):
                node["final_result"] = _final_result_payload(run)
                _mark_changed(run)
            if node is None:
                return None
            details = {
                key: copy.deepcopy(value)
                for key, value in node.items()
                if key not in {"_preview_image", "_preview_mask", "_preview_source", "_cached_moss_layout", "_preview_image_from_backup"}
            }
            moss_layout = _moss_preview_layout(node)
            if moss_layout is not None:
                details["moss_layout"] = moss_layout
            return details
    print(f"[ILLUST_FLOW] 상세 정보 없음: run={run_id}, node={node_id}")
    return None


def preview_image(run_id, node_id, *, source=False):
    run = find_run(run_id)
    if run is not None and run["id"] == run_id:
        image = run["nodes"].get(node_id, {}).get("_preview_source" if source else "_preview_image")
        if image:
            return image
    print(f"[ILLUST_FLOW] 생성 이미지 없음: run={run_id}, node={node_id}")
    return None


async def preview_thumbnail(run_id, node_id, *, source=False):
    """Share a small, metadata-free image between viewers of the same node (deduped by content hash)."""
    image_bytes = preview_image(run_id, node_id, source=source)
    if not image_bytes:
        return None
    run = find_run(run_id)
    # Keep derived images with their retained run, outside persisted history.
    # Deduplicate by content digest so repeated reference images across multi-page
    # manga runs only decode/encode one WebP thumbnail instead of N copies.
    cache = run.setdefault("_preview_thumbnails", {})
    digest = hashlib.sha256(image_bytes).digest()
    cached = cache.get(digest)
    if cached is None:
        def build():
            from io import BytesIO
            from PIL import Image, ImageOps

            with Image.open(BytesIO(image_bytes)) as opened:
                thumbnail = ImageOps.exif_transpose(opened)
                thumbnail.thumbnail((512, 512), Image.Resampling.LANCZOS)
                thumbnail = thumbnail.convert("RGBA" if "A" in thumbnail.getbands()
                                              or "transparency" in thumbnail.info else "RGB")
                thumbnail.info.clear()
                output = BytesIO()
                thumbnail.save(output, format="WEBP", quality=80, method=2)
                return output.getvalue()

        cached = (image_bytes, asyncio.create_task(asyncio.to_thread(build)))
        cache[digest] = cached
    try:
        # A viewer closing must not cancel a conversion another viewer needs.
        return await asyncio.shield(cached[1])
    except Exception:
        if cache.get(digest) is cached:
            cache.pop(digest)
        raise


_SLOT_MARKER_IN_TEXT_RE = re.compile(r"\[Slot\s+(\d+)\]")


def _emotion_asset_image_bytes(asset):
    """Read one emotion asset image without depending on the live session cache."""
    from modes.bot_mode import IMAGE_EXTENSIONS

    candidates = []
    saved_path = str(asset.get("saved_path") or "").strip()
    if saved_path:
        candidates.append(saved_path)
    target_dir = str(asset.get("target_dir") or "").strip()
    if target_dir and os.path.isdir(target_dir):
        try:
            candidates.extend(
                os.path.join(target_dir, name)
                for name in sorted(os.listdir(target_dir))
                if not name.startswith((".", "_"))
                and os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS
                and os.path.isfile(os.path.join(target_dir, name))
            )
        except OSError as exc:
            print(
                "[ILLUST_FLOW:FINAL] 감정 에셋 폴더 확인 실패: "
                f"dir={target_dir!r}, error={exc}"
            )
    for path in candidates:
        try:
            with open(path, "rb") as handle:
                data = handle.read()
        except OSError as exc:
            print(
                "[ILLUST_FLOW:FINAL] 감정 에셋 이미지 읽기 실패: "
                f"path={path!r}, error={exc}"
            )
            continue
        if data:
            return data
    return None


def preview_final_image(run_id, slot):
    """Serve the final-result image for one insertion slot of an emotion run."""
    run = find_run(run_id)
    if run is None or run["id"] != run_id:
        print(f"[ILLUST_FLOW:FINAL] 흐름 없음: run={run_id}, slot={slot}")
        return None
    try:
        slot_number = int(slot)
    except (TypeError, ValueError):
        print(f"[ILLUST_FLOW:FINAL] 슬롯 파싱 실패: run={run_id}, slot={slot!r}")
        return None
    session_id = str(run.get("session_id") or "").strip()
    if not session_id:
        return None
    from modes import illustration_context_pipeline

    # Emotion sessions persist no image bytes; the store folder owns the asset.
    # Prefer it first so a restored session never logs a missing-backup warning.
    item = illustration_context_pipeline.session_item_by_slot(session_id, slot_number)
    asset = (item or {}).get("emotion_asset")
    if isinstance(asset, dict):
        image = _emotion_asset_image_bytes(asset)
        if image:
            return image
    return illustration_context_pipeline.session_image_by_slot(session_id, slot_number)


def _final_result_payload(run):
    """Build the body text with each emotion asset at its parsed insertion slot.

    Emotion illustrations are character assets: the result is not a set of
    numbered images but the original passage with the asset placed where its
    ``[Slot N]`` marker was parsed. The flow keeps that association so the
    viewer can show the actual final result instead of a flat image list.
    """
    session_id = str(run.get("session_id") or "").strip()
    if not session_id:
        return None
    from modes import illustration_context_pipeline

    session = illustration_context_pipeline.get_session(session_id)
    if not isinstance(session, dict) or session.get("status") != "ready":
        return None
    items = [item for item in (session.get("items") or []) if isinstance(item, dict)]
    if not items:
        return None
    slotted = ""
    for flow_node in run.get("nodes", {}).values():
        input_value = flow_node.get("input")
        payload = input_value.get("payload") if isinstance(input_value, dict) else None
        if not isinstance(payload, dict):
            continue
        candidate = str(payload.get("target_slotted") or "")
        if candidate.strip():
            slotted = candidate
            break
    image_blocks = {}
    for item in items:
        try:
            slot = int(item.get("slot"))
        except (TypeError, ValueError):
            continue
        asset = item.get("emotion_asset") if isinstance(item.get("emotion_asset"), dict) else {}
        image_blocks[slot] = {
            "type": "image",
            "slot": slot,
            "anchor": str(asset.get("anchor") or ""),
            "character": str(asset.get("character") or ""),
            "emotion": str(asset.get("emotion_name") or ""),
            "outfit": str(asset.get("outfit") or ""),
            "image_url": f"/api/illustration_flow?run={run['id']}&final_image={slot}",
        }
    blocks = []
    if slotted:
        cursor = 0
        for match in _SLOT_MARKER_IN_TEXT_RE.finditer(slotted):
            text = slotted[cursor:match.start()]
            if text.strip():
                blocks.append({"type": "text", "text": text.strip("\n")})
            block = image_blocks.pop(int(match.group(1)), None)
            if block is not None:
                blocks.append(block)
            cursor = match.end()
        tail = slotted[cursor:]
        if tail.strip():
            blocks.append({"type": "text", "text": tail.strip("\n")})
    # A requested slot without its marker still belongs to the result; append it
    # rather than dropping the asset and shifting the remaining anchors.
    blocks.extend(image_blocks[slot] for slot in sorted(image_blocks))
    if not any(block["type"] == "image" for block in blocks):
        return None
    return {
        "session_id": session_id,
        "kind": "emotion_asset",
        "blocks": blocks,
    }


def decode_reference_assets(payload):
    """Decode base64 reference images off the event loop before recording nodes."""
    if not isinstance(payload, dict):
        return {}
    assets = payload.get("assets")
    if not isinstance(assets, dict) or not assets:
        return {}
    keys = set()
    fields = payload.get("fields")
    if isinstance(fields, dict):
        settings = fields.get("SNAPREF", {})
        mode = settings.get("preprocess", "none")
        if mode != "none" and settings.get("enabled") and not (
            settings.get("strength_scale") == "linear" and float(settings.get("strength", 1.0)) <= 0
        ):
            for reference in settings.get("references", []):
                for field in ("asset", "source_asset", "face_asset", "face_source_asset"):
                    key = reference.get(field)
                    if key:
                        keys.add(key)
    else:
        workflow = payload.get("workflow") if isinstance(payload.get("workflow"), dict) else {}
        reference = workflow.get("reference") if isinstance(workflow.get("reference"), dict) else {}
        if reference.get("activate"):
            for entry in reference.get("pictures") or ():
                if isinstance(entry, dict):
                    if entry.get("asset"):
                        keys.add(entry["asset"])
                    if entry.get("source"):
                        keys.add(entry["source"])
    decoded = {}
    for key in keys:
        entry = assets.get(key)
        if isinstance(entry, dict) and isinstance(entry.get("data"), str):
            decoded[key] = base64.b64decode(entry["data"], validate=True)
    return decoded


def record_reference_images(prompt_json, *, decoded_assets=None):
    """Show the exact submitted reference bytes before the generation node."""
    run = _run.get()
    if run is None or run.get("kind") != "illustration":
        return
    from illustration_json import REFERENCE_PREPROCESS_LABELS
    from illustration_reference_assets import stage_reference_assets
    payload = prompt_json if isinstance(prompt_json, dict) else json.loads(prompt_json)
    decoded = decoded_assets if isinstance(decoded_assets, dict) else {}

    def asset_bytes(assets_map, key):
        if key in decoded:
            return decoded[key]
        return base64.b64decode(assets_map[key]["data"], validate=True)

    fields = payload.get("fields")
    if not isinstance(fields, dict):
        # MOSS documents keep reference data under workflow.reference.
        workflow = payload.get("workflow") if isinstance(payload.get("workflow"), dict) else {}
        reference = workflow.get("reference") if isinstance(workflow.get("reference"), dict) else {}
        pictures = reference.get("pictures") if reference.get("activate") else []
        if not pictures:
            return
        generation = next((run["nodes"][key] for key in _frontier.get()
                           if run["nodes"][key].get("kind") == "image"
                           or run["nodes"][key].get("layout_group") == "illustration_generation"), None)
        if generation is None:
            print(f"[ILLUST_FLOW:REFERENCE] MOSS 생성 노드가 없어 미리보기 생략: run={run['id']}")
            return
        dependencies = [key for key in generation["dependencies"]
                        if run["nodes"].get(key, {}).get("kind") != "reference"]
        node_ids = []
        ref_urls = run.setdefault("_ref_image_urls", {})
        for entry in pictures:
            if not isinstance(entry, dict):
                continue
            asset = entry.get("asset")
            source = entry.get("source", asset)
            assets = payload.get("assets") if isinstance(payload.get("assets"), dict) else {}
            if asset not in assets:
                continue
            character = str(entry.get("name") or "")
            kind = str(entry.get("kind") or "representative")
            role = {"face": "얼굴 이미지", "second_representative": "두 번째 대표 이미지"}.get(kind, "대표 이미지")
            picture = entry.get("picture")
            node_id = f"{generation['id']}-reference-{len(node_ids)}"
            label = f"MOSS SnapRef · {character or '참조'} · {role}"
            if node_id not in run["nodes"]:
                add_node(run, label, dependencies=dependencies, node_id=node_id,
                         kind="reference", executor="process", layout_group="reference_preprocessing",
                         **({"prompt_id": generation["prompt_id"]} if generation.get("prompt_id") else {}))
            url = f"/api/illustration_flow?run={run['id']}&node={node_id}&image=1"
            shared_image_url = ref_urls.setdefault(asset, f"{url}&v={asset}")
            preview_fields = {
                "label": label, "dependencies": dependencies, "status": "completed",
                "image_url": shared_image_url,
                "input": {"character": character, "reference": role, "picture": picture},
                "output": {"reference": role, "picture": picture},
                "_preview_image": asset_bytes(assets, asset),
            }
            if source != asset and source in assets:
                preview_fields["source_image_url"] = ref_urls.setdefault(source, f"{url}&source=1&v={source}")
                preview_fields["_preview_source"] = asset_bytes(assets, source)
            update(run, node_id, **preview_fields)
            node_ids.append(node_id)
        if node_ids:
            update(run, generation["id"], dependencies=list(dict.fromkeys([*dependencies, *node_ids])))
        return
    settings = fields.get("SNAPREF", {})
    mode = settings.get("preprocess", "none")
    if mode == "none" or not settings.get("enabled") or (
            settings.get("strength_scale") == "linear" and float(settings.get("strength", 1.0)) <= 0):
        return
    generation = next((run["nodes"][key] for key in _frontier.get()
                       if run["nodes"][key].get("kind") == "image"
                       or run["nodes"][key].get("layout_group") == "illustration_generation"), None)
    if generation is None:
        print(f"[ILLUST_FLOW:REFERENCE] 생성 노드가 없어 전처리 미리보기 생략: run={run['id']}")
        return
    dependencies = [key for key in generation["dependencies"]
                    if run["nodes"].get(key, {}).get("kind") != "reference"]
    sources, roles = {}, {}
    for reference in settings.get("references", []):
        key = (reference["CHAR"], reference["asset"])
        sources[key] = reference.get("source_asset", reference["asset"])
        roles[key] = "얼굴 이미지" if reference.get("role") == "face" else (
            "두 번째 대표 이미지" if reference.get("role") == "representative" else "대표 이미지")
        if reference.get("face_asset"):
            key = (reference["CHAR"], reference["face_asset"])
            sources[key] = reference.get("face_source_asset", reference["face_asset"])
            roles[key] = "얼굴 이미지"
    selected = stage_reference_assets(payload, "first")
    for stage, enabled in (("face", "ANIMA_FD_ACTIVATE"), ("eye", "ANIMA_ED_ACTIVATE")):
        if payload["fields"].get(enabled):
            for name, keys in stage_reference_assets(payload, stage).items():
                selected.setdefault(name, []).extend(keys)
    node_ids = []
    for name, keys in selected.items():
        for asset in dict.fromkeys(keys):
            source, role = sources[(name, asset)], roles[(name, asset)]
            node_id = f"{generation['id']}-reference-{len(node_ids)}"
            label = f"레퍼런스 전처리 · {name or '참조'} · {role}"
            if node_id not in run["nodes"]:
                add_node(run, label, dependencies=dependencies, node_id=node_id,
                         kind="reference", executor="process", layout_group="reference_preprocessing",
                         **({"prompt_id": generation["prompt_id"]} if generation.get("prompt_id") else {}))
            url = f"/api/illustration_flow?run={run['id']}&node={node_id}&image=1"
            update(run, node_id, label=label, dependencies=dependencies, status="completed",
                   image_url=f"{url}&v={asset}", source_image_url=f"{url}&source=1&v={source}",
                   input={"character": name, "reference": role, "preprocess": REFERENCE_PREPROCESS_LABELS[mode]},
                   output={"preprocess": REFERENCE_PREPROCESS_LABELS[mode], "reference": role},
                   _preview_image=asset_bytes(payload["assets"], asset),
                   _preview_source=asset_bytes(payload["assets"], source))
            node_ids.append(node_id)
    if node_ids:
        update(run, generation["id"], dependencies=list(dict.fromkeys([*dependencies, *node_ids])))


def record_secondary_reference_images(
    entries: list[dict],
    *,
    parent_node_ids: tuple[str, ...] | list[str] | None = None,
    target_node_id: str | None = None,
    advance_frontier: bool = True,
    layout_order_base: int = 0,
) -> list[str]:
    """Record fetched secondary-work NPC reference images as previewable flow nodes."""
    run = _run.get()
    if run is None or run.get("kind") != "illustration" or not entries:
        return []
    raw_parents = parent_node_ids if parent_node_ids is not None else (_frontier.get() or ())
    dependencies = list(dict.fromkeys(str(n) for n in raw_parents if n and n in run["nodes"]))
    now = time.time()
    created_ids: list[str] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        image_bytes: bytes | None = None
        raw_jpeg = entry.get("jpeg_bytes")
        if isinstance(raw_jpeg, (bytes, bytearray)) and raw_jpeg:
            image_bytes = bytes(raw_jpeg)
        elif isinstance(entry.get("image_b64"), str) and entry["image_b64"]:
            try:
                decoded = base64.b64decode(entry["image_b64"], validate=True)
                if decoded:
                    image_bytes = decoded
            except Exception:
                image_bytes = None
        if not image_bytes:
            continue

        char_name = str(entry.get("character_name") or "").strip() or "NPC"
        digest = hashlib.sha256(image_bytes).hexdigest()[:12]
        source = str(entry.get("source") or "").strip()
        tier = str(entry.get("tier") or "").strip()
        matched_tag = str(entry.get("matched_tag") or "").strip()
        danbooru_tag = str(entry.get("danbooru_tag") or "").strip()
        selected_by = str(entry.get("selected_by") or "heuristic").strip() or "heuristic"
        item_id = str(entry.get("item_id") or "").strip()
        prompt_label = str(entry.get("label") or "").strip()
        summary_parts = [
            part for part in (
                source,
                tier,
                "판단 모델" if selected_by == "decision" else "휴리스틱",
            ) if part
        ]
        summary = " · ".join(summary_parts)

        node_id = add_node(
            run,
            f"2차 NPC 참고 원화 · {char_name}",
            dependencies=dependencies,
            kind="reference",
            executor="process",
            layout_group="secondary_reference_image",
            layout_order=layout_order_base + index,
            status="completed",
            started_at=now,
            ended_at=now,
            summary=summary,
        )
        image_url = f"/api/illustration_flow?run={run['id']}&node={node_id}&image=1&v={digest}"
        update(
            run,
            node_id,
            image_url=image_url,
            _preview_image=image_bytes,
            input={"character": char_name, "danbooru_tag": danbooru_tag},
            output={
                "source": source,
                "tier": tier,
                "matched_tag": matched_tag,
                "danbooru_tag": danbooru_tag,
                "selected_by": selected_by,
                "item_id": item_id,
                "label": prompt_label,
            },
        )
        created_ids.append(node_id)

    if created_ids:
        if target_node_id and target_node_id in run["nodes"]:
            dep_set = set(dependencies)
            existing_deps = list(run["nodes"][target_node_id].get("dependencies") or ())
            updated_deps: list[str] = []
            replaced = False
            for dep in existing_deps:
                if dep in dep_set:
                    if not replaced:
                        updated_deps.extend(created_ids)
                        replaced = True
                else:
                    updated_deps.append(dep)
            if not replaced:
                updated_deps.extend(created_ids)
            update(run, target_node_id, dependencies=list(dict.fromkeys(updated_deps)))
        if advance_frontier:
            _frontier.set(tuple(created_ids))
    return created_ids


def record_image_mask(image_bytes):
    """Keep the exact mask used by this image, independent of the shared input file."""
    run = _run.get()
    if run is None:
        print("[ILLUST_FLOW:MASK] 작업흐름 기록 없음; 마스크 미리보기 생략")
        return
    for node_id in _frontier.get():
        node = run["nodes"].get(node_id)
        if node is not None and node.get("kind") == "image":
            if image_bytes:
                node["_preview_mask"] = bytes(image_bytes)
                url = f"/api/illustration_flow?run={run['id']}&node={node_id}&mask=1&v={time.time_ns()}"
            else:
                node.pop("_preview_mask", None)
                url = ""
            update(run, node_id, mask_url=url)
            return
    print(f"[ILLUST_FLOW:MASK] 실행 중인 삽화 노드 없음: run={run['id']}, frontier={_frontier.get()}")


async def fetch_comfy_dynamic_mask(outputs, fetch_image, *, port):
    """Fetch the mask exported by the first sampler after face tracking."""
    for node_id, output in outputs.items():
        references = output.get("soya_dynamic_mask", [])
        if not references:
            continue
        try:
            reference = references[-1]
            image_bytes = await fetch_image(
                reference["filename"], reference.get("subfolder", ""),
                reference.get("type", "temp"), port=port,
            )
            if image_bytes and image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
                return image_bytes
            print(f"[COMFY:MASK] Dynamic mask PNG unavailable: node={node_id}, ref={reference}")
        except Exception as exc:
            print(f"[COMFY:MASK] Dynamic mask download failed: node={node_id}, refs={references}, error={exc}")
            traceback.print_exc()


async def record_comfy_dynamic_mask(outputs, fetch_image, *, port):
    """Record tracked face positions, MOSS mask channel labels, and the final mask actually used by Comfy."""
    for node_id, output in outputs.items():
        if "soya_face_positions" not in output:
            continue
        run = _run.get()
        for image_node_id in _frontier.get():
            node = run["nodes"].get(image_node_id) if run is not None else None
            if node is not None and node.get("kind") == "image":
                update(run, image_node_id, face_positions=copy.deepcopy(output["soya_face_positions"]))
                break
        else:
            print(f"[ILLUST_FLOW:FACE] No active image node; positions not recorded: node={node_id}")
        break
    moss_mask_chars = next(
        (list(output["soya_moss_mask_chars"]) for output in outputs.values()
         if isinstance(output, dict)
         and isinstance(output.get("soya_moss_mask_chars"), list)
         and output["soya_moss_mask_chars"]),
        [],
    )
    moss_mask_entries = next(
        (copy.deepcopy(output["soya_moss_mask_entries"]) for output in outputs.values()
         if isinstance(output, dict)
         and isinstance(output.get("soya_moss_mask_entries"), list)
         and output["soya_moss_mask_entries"]),
        [],
    )
    if moss_mask_chars or moss_mask_entries:
        run = _run.get()
        for image_node_id in _frontier.get():
            node = run["nodes"].get(image_node_id) if run is not None else None
            if node is not None and node.get("kind") == "image":
                update(
                    run,
                    image_node_id,
                    **({"moss_mask_chars": moss_mask_chars} if moss_mask_chars else {}),
                    **({"moss_mask_entries": moss_mask_entries} if moss_mask_entries else {}),
                )
                break
    image_bytes = await fetch_comfy_dynamic_mask(outputs, fetch_image, port=port)
    if image_bytes:
        record_image_mask(image_bytes)
        print("[ILLUST_FLOW:MASK] Dynamic final mask recorded")
        return image_bytes
    print("[ILLUST_FLOW:MASK] No dynamic output; retaining initial mask or intentional bypass")


def preview_mask(run_id, node_id):
    run = find_run(run_id)
    if run is not None and run["id"] == run_id:
        mask = run["nodes"].get(node_id, {}).get("_preview_mask")
        if mask:
            return mask
    print(f"[ILLUST_FLOW] 생성 마스크 없음: run={run_id}, node={node_id}")
    return None


def request_cancel(run_id):
    normalized = str(run_id or "").strip()
    if not normalized:
        print(f"[ILLUST_FLOW] 중단 요청 실패: run_id={run_id!r}")
        return False
    run = next((r for r in (find_run(normalized), _latest_lora_feedback) if r is not None and r["id"] == normalized), None)
    if run is None:
        print(f"[ILLUST_FLOW] 중단할 실행 없음: run={normalized}")
        return False
    if run["status"] in TERMINAL:
        print(
            f"[ILLUST_FLOW] 이미 종료된 실행 중단 생략: "
            f"run={normalized}, status={run['status']}"
        )
        return False
    run["cancel_requested"] = True
    run["status"] = "cancelling"
    active_llm_tasks = [
        task
        for task in list(run.get("_active_llm_tasks") or ())
        if task is not None and not task.done()
    ]
    for task in active_llm_tasks:
        task.cancel("사용자가 삽화 처리 흐름을 중단했습니다")
    print(
        f"[ILLUST_FLOW] 사용자 중단 요청 등록: run={normalized}, "
        f"active_llm_cancelled={len(active_llm_tasks)}"
    )
    changed(run)
    return True


def cancel_requested(run=None):
    current = run if run is not None else _run.get()
    return bool(current and current.get("cancel_requested"))


def raise_if_cancel_requested(run=None):
    if cancel_requested(run):
        raise asyncio.CancelledError("사용자가 삽화 처리 흐름을 중단했습니다")


def register_active_llm_task(task=None):
    run = _run.get()
    if run is None:
        return None
    task = task or asyncio.current_task()
    if task is None:
        return None
    run.setdefault("_active_llm_tasks", set()).add(task)
    return run, task


def unregister_active_llm_task(registration):
    if not registration:
        return
    run, task = registration
    active = run.get("_active_llm_tasks")
    if active is not None:
        active.discard(task)


def _mark_changed(run):
    """Schedule persistence for a lazily derived field without requiring a loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        run["revision"] += 1
        run["updated_at"] = time.time()
        if _history.get(run["id"]) is run:
            _history_dirty.add(run["id"])
        return
    changed(run)


def _schedule_ws_publish(run):
    latest_runs = (_latest, _latest_video, _latest_video_input, _latest_lora_feedback)
    if any(run is latest for latest in latest_runs) and _notify is not None:
        event_type = {
            "video": "video_flow",
            "video_input": "video_input_flow",
            "lora_feedback": "lora_feedback_flow",
        }.get(run.get("kind"), "illustration_flow")
        has_subscribers = getattr(_notify, "has_subscribers", None)
        if has_subscribers is not None and not has_subscribers(event_type):
            return
        # Coalesce a burst of state changes without streaming full prompts.
        if not run.get("publish_pending"):
            run["publish_pending"] = True
            async def publish():
                try:
                    await asyncio.sleep(0.05)
                    run["publish_pending"] = False
                    if any(run is latest for latest in (_latest, _latest_video, _latest_video_input, _latest_lora_feedback)):
                        if has_subscribers is not None and not has_subscribers(event_type):
                            return
                        await _notify(event_type, snapshot(run))
                except Exception as exc:
                    run["publish_pending"] = False
                    print(f"[ILLUST_FLOW] 알림 실패: run={run['id']}, error={exc}")
                    traceback.print_exc()
            asyncio.create_task(publish())


def changed(run):
    global _history_task
    run["revision"] += 1
    run["updated_at"] = time.time()
    if _history.get(run["id"]) is run:
        _history_dirty.add(run["id"])
        if _history_task is None or _history_task.done():
            _history_task = asyncio.create_task(_persist_history())
    _schedule_ws_publish(run)


def add_node(run, label, *, dependencies=(), node_id=None, **fields):
    if "submitted_prompt" in fields:
        fields["submitted_prompt"] = _compact_submitted_prompt(fields["submitted_prompt"])
    node_id = node_id or uuid.uuid4().hex
    run["nodes"][node_id] = {
        "id": node_id, "label": label, "dependencies": list(dict.fromkeys(dependencies)),
        "status": "waiting", "created_at": time.time(), "started_at": None,
        "ended_at": None, "input": "", "output": "", "attempts": [], **fields,
    }
    changed(run)
    return node_id


def update(run, node_id, **fields):
    if "submitted_prompt" in fields:
        fields["submitted_prompt"] = _compact_submitted_prompt(fields["submitted_prompt"])
    node = run["nodes"][node_id]
    if fields.get("status") == "processing" and node["started_at"] is None:
        fields.setdefault("started_at", time.time())
    if fields.get("status") in TERMINAL:
        fields.setdefault("ended_at", node.get("ended_at") or time.time())
    node.update(fields)
    changed(run)


def record_video_input_event(session_id, action, *, input=None, output=None):
    """Append a human choice to one video-input editing session."""
    global _latest_video_input
    normalized_session = str(session_id or "").strip()
    normalized_action = str(action or "").strip()
    if not normalized_session:
        print(
            f"[VIDEO_INPUT_FLOW] 사람 조작 기록 실패: session_id={session_id!r}, "
            f"action={normalized_action!r}, input={serializable(input)}"
        )
        return None
    label = VIDEO_INPUT_EVENT_LABELS.get(normalized_action)
    if label is None:
        print(
            f"[VIDEO_INPUT_FLOW] 지원하지 않는 사람 조작: session={normalized_session}, "
            f"action={normalized_action!r}, input={serializable(input)}"
        )
        return None
    run = _latest_video_input
    if normalized_action == "session_start":
        if run is None or run.get("session_id") != normalized_session:
            now = time.time()
            run = {
                "id": uuid.uuid4().hex,
                "kind": "video_input",
                "session_id": normalized_session,
                "label": "영상 입력 개선",
                "status": "completed",
                "cancel_requested": False,
                "created_at": now,
                "updated_at": now,
                "revision": 0,
                "nodes": {},
                "_frontier": [],
                "_active_llm_tasks": set(),
            }
            _latest_video_input = run
        elif run["nodes"]:
            return snapshot(run)
    elif run is None or run.get("session_id") != normalized_session:
        print(
            f"[VIDEO_INPUT_FLOW] 현재 세션과 다른 사람 조작 생략: "
            f"session={normalized_session}, latest={run.get('session_id') if run else None}, "
            f"action={normalized_action}, input={serializable(input)}"
        )
        return None
    now = time.time()
    node_id = add_node(
        run,
        label,
        dependencies=run.get("_frontier") or (),
        kind="human",
        task_key=f"video_input_{normalized_action}",
        executor="human",
        status="completed",
        started_at=now,
        ended_at=now,
        input=serializable(input),
        output=serializable(output),
    )
    run["_frontier"] = [node_id]
    run["status"] = "completed"
    changed(run)
    return snapshot(run)


def serializable(value):
    if isinstance(value, bytes):
        return {"image_bytes": len(value)}
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items() if not callable(v)}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _failure_reason(error, default="작업 실패"):
    text = str(error).strip() if error is not None else ""
    if text:
        return text
    if isinstance(error, BaseException):
        return type(error).__name__
    return default


def _failure_output(node, error, default="작업 실패"):
    """Build useful detail output without adding another flow-state schema."""
    current = node.get("output")
    if current is not None and (not isinstance(current, str) or current.strip()):
        return current
    output = {"error": _failure_reason(error, default)}
    for attempt in reversed(node.get("attempts") or []):
        if not isinstance(attempt, dict):
            continue
        raw_response = attempt.get("raw_response")
        if raw_response is not None and (not isinstance(raw_response, str) or raw_response.strip()):
            output["raw_response"] = serializable(raw_response)
            break
    return output


def stage(label, *, executor="process", layout_group=None, details=None):
    """Record executable non-LLM stages, retaining only displayable data."""
    def decorate(fn):
        signature = inspect.signature(fn)
        @functools.wraps(fn)
        async def wrapped(*args, **kwargs):
            run = _run.get()
            if run is None:
                return await fn(*args, **kwargs)
            inputs = signature.bind(*args, **kwargs).arguments
            try:
                resolved_executor = executor(inputs) if callable(executor) else executor
                resolved_executor = str(resolved_executor or "process")
            except Exception as exc:
                print(
                    f"[ILLUST_FLOW] 실행 주체 판정 실패, process 사용: "
                    f"label={label}, error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()
                resolved_executor = "process"
            dependencies = _frontier.get()
            preceding = run["nodes"].get(dependencies[0]) if len(dependencies) == 1 else None
            queued_image = (
                run.get("kind") == "illustration"
                and layout_group == "illustration_generation"
                and preceding is not None
                and preceding.get("kind") == "image"
                and preceding.get("status") in ("waiting", "processing")
            )
            if queued_image:
                # The queue and generator execute the same slot, with one identity.
                node_id = preceding["id"]
                update(run, node_id, input=serializable(preceding["input"] | inputs),
                       executor=resolved_executor, status=preceding["status"], ended_at=None,
                       summary="생성 대기" if preceding["status"] == "waiting" else "이미지 생성 중", error="")
            else:
                node_id = add_node(
                    run,
                    label,
                    dependencies=dependencies,
                    kind="stage",
                    executor=resolved_executor,
                    layout_group=layout_group,
                    **({"prompt_id": inputs["prompt_id"]} if inputs.get("prompt_id") else {}),
                    input=serializable(inputs),
                    status="processing",
                    started_at=time.time(),
                )
            try:
                if layout_group == "illustration_generation":
                    _frontier.set((node_id,))
                result = await fn(*args, **kwargs)
                failed = isinstance(result, tuple) and len(result) == 2 and not result[0]
                output = serializable(result)
                preview = {}
                preview_bytes = None
                if run.get("kind") == "illustration":
                    if (layout_group == "illustration_generation"
                            and isinstance(result, tuple) and result
                            and isinstance(result[0], bytes) and result[0]):
                        preview_bytes = result[0]
                    elif (layout_group == "illustration_image_postprocess"
                            and isinstance(result, bytes) and result):
                        preview_bytes = result
                if preview_bytes is not None:
                    if layout_group == "illustration_generation":
                        run["nodes"][node_id]["_preview_image"] = preview_bytes
                        preview["image_url"] = f"/api/illustration_flow?run={run['id']}&node={node_id}&image=1&v={time.time_ns()}"
                    else:
                        # 후처리 결과는 원본 이미지 노드의 미리보기를 갱신해 같은
                        # 바이트를 별도 노드에 중복 저장하지 않는다.
                        for source_id in dependencies:
                            source = run["nodes"].get(source_id)
                            if source and source.get("image_url"):
                                update(run, source_id, _preview_image=preview_bytes,
                                       image_url=f"/api/illustration_flow?run={run['id']}&node={source_id}&image=1&v={time.time_ns()}")
                                print(f"[ILLUST_FLOW] 후처리 결과 미리보기 갱신: node={source_id}")
                                break
                if queued_image:
                    output = {"generation": output}
                update(run, node_id,
                       status="failed" if failed else "processing" if queued_image else "completed",
                       output=output, error=str(result[1]) if failed else "", **preview,
                       **(serializable(details()) if details else {}))
                if failed:
                    print(f"[ILLUST_FLOW] 단계 결과 실패: label={label}, output={serializable(result)}")
                return result
            except BaseException as exc:
                status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
                reason = _failure_reason(exc, "작업 취소" if status == "cancelled" else "작업 실패")
                print(
                    f"[ILLUST_FLOW] 단계 실패: label={label}, status={status}, "
                    f"error={reason}, input={serializable(inputs)}"
                )
                traceback.print_exc()
                output = (
                    {"generation": {"error": reason}}
                    if queued_image
                    else _failure_output(run["nodes"][node_id], reason)
                )
                update(run, node_id, status=status, error=reason,
                       output=output)
                raise
            finally:
                _frontier.set((node_id,))
        return wrapped
    return decorate


def queue_added(item):
    global _latest, _latest_video, _latest_video_input, _latest_lora_feedback
    if (item.params or {}).get("illustration_flow_skip") is True:
        print(f"[ILLUST_FLOW] 작업 흐름 기록 생략: item={item.id}")
        return
    run = _run.get()
    if item.type == "bot_lora_feedback" or (item.type == "bot_lora_training" and (item.params or {}).get("feedback_run_id") and run is not None and run.get("kind") == "lora_feedback"):
        root = item.type == "bot_lora_feedback"
        if root:
            run = {"id": item.id, "kind": "lora_feedback", "label": item.label,
                   "status": "waiting", "cancel_requested": False, "created_at": time.time(),
                   "updated_at": time.time(), "revision": 0, "nodes": {}, "_active_llm_tasks": set()}
            _latest_lora_feedback = run
        node_id = add_node(run, item.label, dependencies=() if root else _frontier.get(),
                           node_id=item.id, kind="request" if root else "training", task_key=item.type,
                           executor="process" if root else "comfy", input=serializable(item.params))
        item._illustration_flow = (run, node_id, root)
        return
    if item.type in VIDEO_INPUT_TYPES:
        session_id = str((item.params or {}).get("video_input_session_id") or item.id).strip()
        nested = run is not None and run.get("kind") == "video_input"
        if not nested:
            if _latest_video_input is not None and _latest_video_input.get("session_id") == session_id:
                run = _latest_video_input
            else:
                now = time.time()
                run = {
                    "id": uuid.uuid4().hex,
                    "kind": "video_input",
                    "session_id": session_id,
                    "label": "영상 입력 개선",
                    "status": "waiting",
                    "cancel_requested": False,
                    "created_at": now,
                    "updated_at": now,
                    "revision": 0,
                    "nodes": {},
                    "_frontier": [],
                    "_active_llm_tasks": set(),
                }
                _latest_video_input = run
        operation_root = not nested
        dependencies = _frontier.get() if nested else tuple(run.get("_frontier") or ())
        is_first_node = not run["nodes"]
        node_id = add_node(
            run,
            item.label,
            dependencies=dependencies,
            node_id=item.id,
            kind="request" if is_first_node else "input_action",
            task_key=item.type,
            executor="process",
            input=serializable(item.params),
        )
        if operation_root:
            run["status"] = "waiting"
            changed(run)
        item._illustration_flow = (run, node_id, operation_root)
        return
    if item.type in VIDEO_TYPES:
        # A video request can be submitted while an illustration is executing.
        # Only video queue handoffs share the originating video graph.
        if run is None or run.get("kind") != "video":
            run = {"id": uuid.uuid4().hex, "kind": "video", "label": item.label,
                   "status": "waiting", "cancel_requested": False, "created_at": time.time(),
                   "updated_at": time.time(), "revision": 0, "nodes": {}, "_active_llm_tasks": set()}
            _latest_video = run
        is_root = not run["nodes"]
        node_id = add_node(
            run, item.label, dependencies=() if is_root else _frontier.get(),
            node_id=item.id, kind="request" if is_root else "video", task_key=item.type,
            executor="comfy" if item.type in VIDEO_RENDER_TYPES else "process",
            input=serializable(item.params),
        )
        item._illustration_flow = (run, node_id, is_root)
        return
    if run is not None and run.get("kind") in {"video", "video_input", "lora_feedback"}:
        run = None
    if run is None and item.type not in ROOT_TYPES:
        return
    # Reviews belong to the originating flow, but cannot start a new image flow.
    if item.type not in ROOT_TYPES | BACKGROUND_LLM_TYPES:
        return
    is_root = run is None
    continuation = str((item.params or {}).get("illustration_flow_run_id") or "")
    attach_root_node_id = str((item.params or {}).get("illustration_flow_attach_root_node_id") or "")
    parent_node_id = str((item.params or {}).get("illustration_flow_parent_node_id") or "")
    explicit_dependencies = None
    if is_root and continuation:
        previous = find_run(continuation)
        if previous is not None and parent_node_id and parent_node_id in previous["nodes"]:
            run = previous
            is_root = False
            explicit_dependencies = (parent_node_id,)
        elif previous is not None and not previous.get("cancel_requested"):
            run = previous
            if attach_root_node_id and attach_root_node_id in run["nodes"]:
                params = item.params or {}
                session_id = str(
                    params.get("session_id")
                    or (params.get("payload") or {}).get("session_id")
                    or run.get("session_id")
                    or ""
                ).strip()
                bind_simple_live_session_id(
                    run,
                    attach_root_node_id,
                    session_id=session_id,
                    label=item.label,
                    input_data={
                        k: params[k]
                        for k in ("payload", "edit_body", "prompt_data", "provider", "scope", "session_id", "slots", "backup_name", "positive", "negative")
                        if k in params
                    },
                )
                item._illustration_flow = (run, attach_root_node_id, True)
                return
            run["status"] = "waiting"
        else:
            print(f"[ILLUST_FLOW] 이전 수정 흐름 연결 불가; 새 흐름 시작: run={continuation}, item={item.id}")
    if run is None:
        params = item.params or {}
        session_id = str(params.get("session_id") or (params.get("payload") or {}).get("session_id")
                         or (params.get("raw_body") or {}).get("illustration_context_session_id")
                         or (params.get("raw_body") or {}).get("illustration_regenerate_session_id") or "")
        workshop = normalize_workshop(
            params.get("workshop") or (params.get("payload") or {}).get("workshop")
            or _session_workshop(session_id)
        )
        run = _register_illustration_run(
            item.label,
            workshop=workshop,
            session_id=session_id,
            status="waiting",
        )
    # Manager edits are reviewed in the prompt editor; keep their graph available
    # without interrupting that review with an automatically opened dialog.
    if "edit_body" in (item.params or {}) or (item.params or {}).get("illustration_flow_auto_open") is False:
        run["auto_open"] = False
    provider = str((item.params or {}).get("provider") or "comfy").strip().lower()
    is_review = item.type in BACKGROUND_LLM_TYPES
    dependencies = explicit_dependencies if explicit_dependencies is not None else (
        _frontier.get() if not is_root else tuple(
            [next(reversed(run["nodes"]))] if run["nodes"] else []
        )
    )
    mask_context = (item.params or {}).get("illustration_multi_char")
    if item.type == "regenerate" and isinstance(mask_context, dict) and mask_context.get("enable"):
        mask_id = add_node(
            run, "재생성 마스크", dependencies=dependencies, kind="stage", executor="process",
            layout_group="illustration_multi_char_mask", status="completed", ended_at=time.time(),
            output=serializable(mask_context.get("layout")),
        )
        dependencies = (mask_id,)
    executor = "llm" if is_review else ("process" if is_root and item.type != "regenerate" else ("comfy" if provider == "comfy" else "process"))
    layout_order = (item.params or {}).get("illustration_flow_layout_order")
    node_id = add_node(
        run,
        item.label,
        dependencies=dependencies,
        node_id=item.id,
        kind="llm" if is_review else ("image" if item.type == "regenerate" else "request" if is_root else "image"),
        task_key=item.type,
        executor=executor,
        layout_group=(f"visual_correction_{item.id}" if item.type in {"illustration_visual_correction", "illustration_visual_selection"}
                      else "illustration_images" if item.type == "regenerate"
                      else None if is_root or is_review else "illustration_images"),
        **({"layout_order": int(layout_order)} if layout_order is not None else {}),
        **({"prompt_id": item.params["prompt_id"]} if not is_root and item.params.get("prompt_id") else {}),
        **({"inspection_scope": item.params.get("scope", "")} if is_review else {}),
        input={
            k: item.params[k]
            for k in ("payload", "edit_body", "prompt_data", "provider", "scope", "session_id", "slots", "backup_name", "positive", "negative")
            if k in item.params
        },
    )
    item._illustration_flow = (run, node_id, is_root)
    if not is_root and run.get("cancel_requested"):
        reason = "사용자가 삽화 처리 흐름을 중단했습니다"
        item.status = "cancelled"
        item.completed_at = time.time()
        item.error = reason
        item._illustration_cancelled_on_add = True
        print(
            f"[ILLUST_FLOW] 중단된 실행의 늦은 큐 등록 취소: "
            f"run={run['id']}, item={item.id}, label={item.label}"
        )
        update(
            run, node_id, status="cancelled", error=reason,
            output=_failure_output(run["nodes"][node_id], reason, "작업 취소"),
        )


def finish_video(run):
    """The prompt job finishing is a handoff, not completion of the video."""
    jobs = [n for n in run["nodes"].values() if n.get("kind") in {"request", "video"}]
    if any(n["status"] not in TERMINAL for n in jobs):
        return
    status = "failed" if any(n["status"] == "failed" for n in jobs) else (
        "cancelled" if any(n["status"] == "cancelled" for n in jobs) else "completed"
    )
    if run["status"] in TERMINAL:
        return
    if status == "completed":
        depended = {d for n in run["nodes"].values() for d in n["dependencies"]}
        leaves = [n for n in run["nodes"] if n not in depended]
        add_node(run, "결과 반환", dependencies=leaves, status=status,
                 ended_at=time.time(), kind="result", executor="process",
                 output=jobs[-1].get("output", ""))
    run["status"] = status
    changed(run)


def queue_progress(item):
    binding = getattr(item, "_illustration_flow", None)
    if binding and (
        binding[0].get("kind") in {"video", "video_input"}
        or binding[0]["nodes"][binding[1]].get("kind") == "image"
    ):
        run, node_id, _ = binding
        if run.get("kind") == "illustration":
            # Avoid bumping revision or scheduling disk checkpoints on every ComfyUI
            # sampling tick; live progress is already delivered via queue_progress WS.
            node = run["nodes"][node_id]
            node["progress"] = item.progress
            node["summary"] = f"진행률 {item.progress:g}%"
            node["progress_detail"] = serializable(item.progress_detail)
            run["updated_at"] = time.time()
            has_subscribers = getattr(_notify, "has_subscribers", None)
            if _notify is not None and (has_subscribers is None or has_subscribers("illustration_flow")):
                _schedule_ws_publish(run)
            return
        update(run, node_id, progress=item.progress, summary=f"진행률 {item.progress:g}%",
               progress_detail=serializable(item.progress_detail))


def queue_sync(items):
    for item in items:
        binding = getattr(item, "_illustration_flow", None)
        if not binding:
            continue
        run, node_id, root = binding
        status = {"pending": "waiting"}.get(item.status, item.status)
        node = run["nodes"][node_id]
        if (node.get("kind") == "image" and getattr(item, "_comfy_submission", None) is not None
                and status in ("waiting", "processing") and node["status"] != status):
            update(run, node_id, status=status,
                   started_at=item.started_at if status == "processing" else None,
                   summary="Comfy 대기 · 선행 제출" if status == "waiting" else "이미지 생성 중")
        if node["status"] not in TERMINAL and status in TERMINAL:
            error = str(getattr(item, "error", "") or "")
            fields = {"status": status, "error": error}
            if status in {"failed", "cancelled"}:
                default = "작업 취소" if status == "cancelled" else "작업 실패"
                reason = _failure_reason(error, default)
                fields.update(error=reason, output=_failure_output(node, reason, default))
                print(
                    f"[ILLUST_FLOW] 큐 상태 종료: node={node_id}, status={status}, "
                    f"error={reason}, input={serializable(node.get('input'))}"
                )
            update(run, node_id, **fields)
        if run.get("kind") == "video":
            finish_video(run)
        elif run.get("kind") == "video_input" and root and status in TERMINAL:
            run["_frontier"] = list(
                getattr(item, "_illustration_flow_ends", ()) or (node_id,)
            )
            run["status"] = status
            changed(run)
        elif run.get("_batch_root_node_id"):
            _sync_batch_run(run)
        elif root and status == "cancelled" and run["status"] not in TERMINAL:
            run["status"] = status
            changed(run)


def queue_execution(fn):
    @functools.wraps(fn)
    async def wrapped(self, item):
        binding = getattr(item, "_illustration_flow", None)
        if not binding:
            # Long-lived queue workers may have been spawned by another request.
            # Their inherited context must not attach unrelated work to that run.
            tokens = (_run.set(None), _frontier.set(()), _node.set(None), _reserved.set(None), _branches.set(None))
            try:
                return await fn(self, item)
            finally:
                for var, token in zip((_run, _frontier, _node, _reserved, _branches), tokens):
                    var.reset(token)
        run, node_id, root = binding
        is_review = item.type in BACKGROUND_LLM_TYPES
        tokens = (_run.set(run), _frontier.set((node_id,)), _node.set(node_id if is_review else None), _reserved.set(None), _branches.set(None))
        provider = str((item.params or {}).get("provider") or "comfy").strip().lower()
        executor = "llm" if is_review else ("process" if root and item.type != "regenerate" else ("comfy" if provider == "comfy" else "process"))
        if run.get("kind") == "video":
            executor = "comfy" if item.type in VIDEO_RENDER_TYPES else "process"
        waiting_comfy = getattr(item, "_comfy_submission", None) is not None and item.status == "waiting"
        waiting_llm = is_review
        update(run, node_id, status="waiting" if waiting_comfy or waiting_llm else "processing",
               **({"started_at": None} if waiting_comfy or waiting_llm else {}), ended_at=None,
               summary="생성 대기" if waiting_comfy else "LLM 호출 대기" if waiting_llm else "큐에서 실행 시작", executor=executor)
        if root:
            run["status"] = "processing"
            changed(run)
        elif run.get("_batch_root_node_id"):
            _sync_batch_run(run)
        try:
            result = await fn(self, item)
            node = run["nodes"][node_id]
            image_bytes = getattr(item, "generated_image_bytes", None)
            if isinstance(image_bytes, bytes) and image_bytes:
                if not node.get("_preview_image_from_backup"):
                    node["_preview_image"] = image_bytes
                if not node.get("image_url") or not node.get("_preview_image_from_backup"):
                    update(run, node_id, image_url=f"/api/illustration_flow?run={run['id']}&node={node_id}&image=1&v={time.time_ns()}")
            output = serializable(result)
            failed = isinstance(result, dict) and result.get("success") is False
            cancelled = bool(root and run.get("cancel_requested"))
            if node.get("kind") == "image" and isinstance(node.get("output"), dict) and "generation" in node["output"]:
                output = node["output"] | {"queue": output}
                failed = failed or node["status"] == "failed"
                cancelled = cancelled or node["status"] == "cancelled"
            status = "cancelled" if cancelled else ("failed" if failed else "completed")
            if failed:
                print(f"[ILLUST_FLOW] 큐 결과 실패: node={node_id}, result={result}, error={node.get('error')}")
            update(run, node_id, status=status, output=output,
                   error=(
                       "사용자가 삽화 처리 흐름을 중단했습니다"
                       if cancelled and root
                       else str(node.get("error") or "작업 취소") if cancelled
                       else str((result.get("error") if isinstance(result, dict) else None)
                                or node.get("error") or "작업 실패") if failed else ""
                   ))
            if run.get("kind") == "video":
                finish_video(run)
            elif run.get("kind") == "video_input" and root:
                run["_frontier"] = list(_frontier.get())
                run["status"] = status
                changed(run)
            elif root:
                # Images are delivered independently of the background review.
                delivery_nodes = {
                    key: value for key, value in run["nodes"].items()
                    if value.get("task_key") != "illustration_quality_inspection"
                }
                depended = {d for n in delivery_nodes.values() for d in n["dependencies"]}
                leaves = [n for n in delivery_nodes if n not in depended]
                image_nodes = [key for key, value in delivery_nodes.items()
                               if value.get("image_url") and value.get("kind") != "reference" and value.get("task_key") not in BACKGROUND_LLM_TYPES
                               and value["created_at"] >= node["created_at"]]
                result_node_id = add_node(
                    run, "결과 반환", dependencies=leaves, status=status,
                    ended_at=time.time(), kind="result", executor="process",
                    output=serializable(result), image_nodes=image_nodes)
                if run_workshop(run) == "emotion":
                    final_result = _final_result_payload(run)
                    if final_result:
                        update(run, result_node_id, final_result=final_result)
                run["status"] = status
                changed(run)
            elif run.get("_batch_root_node_id"):
                _sync_batch_run(run)
            return result
        except BaseException as exc:
            if getattr(item, "_comfy_requeue", False):
                print(f"[ILLUST_FLOW] 일시정지로 선행 작업을 대기에 복귀: run={run['id']}, node={node_id}")
                update(run, node_id, status="waiting", ended_at=None, error="", summary="큐 일시정지 · 제출 회수")
                raise
            status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
            reason = _failure_reason(exc, "작업 취소" if status == "cancelled" else "작업 실패")
            print(
                f"[ILLUST_FLOW] 실행 실패: run={run['id']}, node={node_id}, status={status}, "
                f"error={reason}, input={serializable(run['nodes'][node_id].get('input'))}"
            )
            traceback.print_exc()
            update(run, node_id, status=status, error=reason,
                   output=_failure_output(run["nodes"][node_id], reason))
            if run.get("kind") == "video":
                finish_video(run)
            elif run.get("kind") == "video_input" and root:
                run["_frontier"] = list(_frontier.get())
                run["status"] = status
                changed(run)
            elif root:
                run["status"] = status
                changed(run)
            elif run.get("_batch_root_node_id"):
                _sync_batch_run(run)
            raise
        finally:
            item._illustration_flow_ends = list(_frontier.get())
            _branches.reset(tokens[4])
            _reserved.reset(tokens[3])
            _node.reset(tokens[2])
            _frontier.reset(tokens[1])
            _run.reset(tokens[0])
    return wrapped


def llm_call(fn):
    @functools.wraps(fn)
    async def wrapped(call_name, messages, *args, **kwargs):
        run = _run.get()
        if run is None:
            return await fn(call_name, messages, *args, **kwargs)
        node_id = _reserved.get()
        variables = input_variables(messages)
        presentation = {"input_variables": variables} if variables is not None else {}
        if node_id is not None:
            _reserved.set(None)
            update(run, node_id, label=call_name, input=messages, executor="llm", **presentation)
        else:
            node_id = add_node(run, call_name, dependencies=_frontier.get(), kind="llm", executor="llm", input=messages, **presentation)
        token = _node.set(node_id)
        registration = register_active_llm_task()
        try:
            raise_if_cancel_requested(run)
            result = await fn(call_name, messages, *args, **kwargs)
            update(run, node_id, status="completed", output=result, summary=str(result)[:220])
            return result
        except BaseException as exc:
            status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
            reason = _failure_reason(exc, "작업 취소" if status == "cancelled" else "작업 실패")
            print(
                f"[ILLUST_FLOW] LLM 종료: call={call_name}, status={status}, "
                f"error={reason}, input={serializable(messages)}"
            )
            traceback.print_exc()
            update(run, node_id, status=status, error=reason,
                   output=_failure_output(run["nodes"][node_id], reason))
            raise
        finally:
            unregister_active_llm_task(registration)
            _node.reset(token)
            _frontier.set((node_id,))
    return wrapped


def llm_metadata(**fields):
    run, node_id = _run.get(), _node.get()
    warnings = fields.get("validation_warnings")
    if warnings and run is not None:
        # Parsers may run immediately after the LLM wrapper has completed.
        if node_id is None or run["nodes"].get(node_id, {}).get("kind") != "llm":
            node_id = next((value for value in reversed(_frontier.get())
                            if run["nodes"].get(value, {}).get("kind") == "llm"), node_id)
        if node_id is not None:
            existing = list(run["nodes"][node_id].get("validation_warnings") or [])
            for warning in warnings:
                if warning not in existing:
                    existing.append(copy.deepcopy(warning))
            fields["validation_warnings"] = existing
    if run is not None and node_id is not None:
        update(run, node_id, **fields)


def record_call1_state_table(table):
    """Attach server expansion to the OUTFIT that just completed in this branch."""
    record_state_table(table, label="OUTFIT", field="call1_state_table")


def record_state_table(table, *, label, field):
    """Attach an independent filled timeline to its completed LLM node."""
    run = _run.get()
    if run is None:
        print(f"[ILLUST_FLOW:{label}] 작업흐름 기록 없음; 상태표는 생성 결과에 보존")
        return
    for node_id in _frontier.get():
        node = run["nodes"].get(node_id)
        if node and (node["label"] in {label, label + "-REPAIR"} or (label == "OUTFIT" and node["label"] == "CALL1")):
            update(run, node_id, **{field: copy.deepcopy(table)})
            return
    print(f"[ILLUST_FLOW:{label}] 상태표를 연결할 노드 없음: frontier={_frontier.get()!r}")


def llm_attempt(event, model, service, alias=""):
    run, node_id = _run.get(), _node.get()
    if run is None or node_id is None:
        return
    event = {k: str(v) if isinstance(v, BaseException) else v for k, v in event.items()}
    event.update(model=model, service=service, alias=alias)
    node = run["nodes"][node_id]
    node["attempts"] = [*node["attempts"], event]
    timing_keys = ("thinking_started_at", "thinking_ended_at", "response_started_at", "response_ended_at", "tps")
    timing = dict.fromkeys(timing_keys) if event.get("type") == "attempt_start" else {
        key: event[key] for key in timing_keys if key in event
    }
    llm_metadata(model=model, service=service, alias=alias, phase=event.get("phase"),
                 llm_slot=event.get("slot"), attempt=event.get("attempt"),
                 status="waiting" if event.get("type") in {"attempt_start", "attempt_failure"} else node["status"], **timing)


def create_task(coro, *, flow_label=None, **kwargs):
    if _run.get() is None:
        return asyncio.create_task(coro, **kwargs)
    ends = []
    run = _run.get()
    reserved = add_node(run, flow_label, dependencies=_frontier.get(), kind="llm", executor="llm") if flow_label else None
    started = False
    async def tracked():
        nonlocal started
        started = True
        _reserved.set(reserved)
        try:
            return await coro
        finally:
            if reserved and run["nodes"][reserved]["status"] == "waiting":
                print(f"[ILLUST_FLOW] 호출 전 작업 종료: node={reserved}, label={flow_label}")
                reason = "호출 전 작업 종료"
                update(run, reserved, status="cancelled", error=reason,
                       output=_failure_output(run["nodes"][reserved], reason, "작업 취소"))
            ends.extend(_frontier.get())
    task = asyncio.create_task(tracked(), **kwargs)
    task._illustration_flow_ends = ends
    def on_done(done):
        if done.cancelled() and not started and inspect.iscoroutine(coro):
            coro.close()
        if reserved and done.cancelled() and run["nodes"][reserved]["status"] not in TERMINAL:
            print(f"[ILLUST_FLOW] 대기 작업 취소: node={reserved}, label={flow_label}")
            reason = "대기 작업 취소"
            update(run, reserved, status="cancelled", error=reason,
                   output=_failure_output(run["nodes"][reserved], reason, "작업 취소"))
    task.add_done_callback(on_done)
    group = _branches.get()
    if group is not None:
        group.append(task)
    return task


def absorb(tasks):
    ends = tuple(dict.fromkeys(n for task in tasks for n in getattr(task, "_illustration_flow_ends", ())))
    if ends:
        _frontier.set(ends)


def merge(tasks):
    before = _frontier.get()
    absorb(tasks)
    _frontier.set(tuple(dict.fromkeys((*before, *_frontier.get()))))


async def join(task):
    try:
        return await task
    finally:
        absorb([task])


async def gather(*aws, **kwargs):
    if _run.get() is None:
        return await asyncio.gather(*aws, **kwargs)
    tasks = [aw if isinstance(aw, asyncio.Future) else create_task(aw) for aw in aws]
    try:
        return await asyncio.gather(*tasks, **kwargs)
    finally:
        absorb(tasks)


def collect_branches(fn):
    @functools.wraps(fn)
    async def wrapped(*args, **kwargs):
        if _run.get() is None:
            return await fn(*args, **kwargs)
        tasks = []
        token = _branches.set(tasks)
        try:
            return await fn(*args, **kwargs)
        finally:
            absorb(tasks)
            _branches.reset(token)
    return wrapped
