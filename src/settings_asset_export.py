"""Export selected workshop character and background assets through the shared export engine."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import io
import os
from pathlib import Path
import re
import secrets
import threading
import time
import traceback
from typing import Any, Callable
from urllib.parse import quote
import zipfile

from aiohttp import web

from app_paths import SOURCE_DIR
from asset_postprocess import has_active_postprocess
from modes.asset_mode import AssetExportCancelledError, EXPORT_CONVERSION_MAX_WORKERS
from runtime_temp import runtime_temp_root


EXPORT_TTL_SECONDS = 30 * 60
MAX_RETAINED_COMPLETED_JOBS = 8
JOB_ID_RE = re.compile(r"[A-Za-z0-9_-]{8,64}")


def _is_link_or_junction(path: Path) -> bool:
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def _content_disposition_header(filename: str) -> str:
    suffix = Path(filename).suffix or ".zip"
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(filename).stem).strip("._") or "asset_export"
    ascii_fallback = f"{stem}{suffix}"
    return f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{quote(filename)}'


def build_asset_export_plans(mode, body: dict) -> list[tuple[str, dict]]:
    entries = body.get("characters") if isinstance(body, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("내보낼 캐릭터를 하나 이상 선택하세요.")
    available = set(mode.list_characters())
    seen = set()
    filename_owners = {}
    plans = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("캐릭터 내보내기 설정을 확인하세요.")
        character = entry.get("character")
        if not isinstance(character, str) or character not in available:
            raise ValueError(f"내보낼 캐릭터를 찾을 수 없습니다: {character}")
        if character in seen:
            raise ValueError(f"같은 캐릭터가 중복 선택되었습니다: {character}")
        seen.add(character)
        mapping = entry.get("mapping")
        if mapping is not None and not isinstance(mapping, dict):
            raise ValueError(f"{character}: 이름 치환 규칙을 확인하세요.")
        plan = mode.build_character_export_plan(
            character, entry.get("outfits"), entry.get("expressions"), mapping_override=mapping,
        )
        if len(entries) > 1 and plan["success"]:
            for item in plan["files"]:
                filename = item["filename"]
                key = mode._normalize_export_collision_key(filename)
                owner = filename_owners.setdefault(key, character)
                if owner != character:
                    raise ValueError(
                        f"‘{owner}’와 ‘{character}’의 최종 파일명 ‘{filename}’이 겹칩니다. "
                        "이름 설정에서 두 캐릭터의 파일명을 다르게 지정하세요."
                    )
        plans.append((character, plan))
    return plans


def public_asset_export_plans(mode, plans: list[tuple[str, dict]]) -> dict:
    return {
        "success": all(plan["success"] for _, plan in plans),
        "character_count": len(plans),
        "file_count": sum(plan["file_count"] for _, plan in plans),
        "characters": [{"character": character, **mode.public_export_plan(plan)} for character, plan in plans],
    }


def _write_plans_to_zip(
    mode,
    plans: list[tuple[str, dict]],
    archive: zipfile.ZipFile,
    *,
    postprocess_settings: dict | None = None,
    on_progress: Callable[[dict], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> int:
    total_files = sum(plan["file_count"] for _, plan in plans)
    total_items = len(plans)
    completed_files = 0
    completed_items = 0
    used_names: set[str] = set()

    pool_context = (
        ThreadPoolExecutor(
            max_workers=EXPORT_CONVERSION_MAX_WORKERS,
            thread_name_prefix="asset-export-worker",
        )
        if total_files > 1 and EXPORT_CONVERSION_MAX_WORKERS > 1
        else nullcontext(None)
    )
    with pool_context as executor:
        for character, plan in plans:
            if cancel_event is not None and cancel_event.is_set():
                raise AssetExportCancelledError("ZIP 내보내기가 취소되었습니다.")

            def _handle_start(item: dict, action: str, *, _char: str = character) -> None:
                if on_progress is None:
                    return
                percent = min(99, int(completed_files * 100 / total_files)) if total_files > 0 else 0
                on_progress({
                    "phase": "converting",
                    "completed_files": completed_files,
                    "total_files": total_files,
                    "completed_items": completed_items,
                    "total_items": total_items,
                    "current_item": _char,
                    "current_file": item["filename"],
                    "current_action": action,
                    "percent": percent,
                })

            def _handle_done(item: dict, action: str, *, _char: str = character) -> None:
                nonlocal completed_files
                completed_files += 1
                if on_progress is None:
                    return
                percent = min(99, int(completed_files * 100 / total_files)) if total_files > 0 else 99
                on_progress({
                    "phase": "converting",
                    "completed_files": completed_files,
                    "total_files": total_files,
                    "completed_items": completed_items,
                    "total_items": total_items,
                    "current_item": _char,
                    "current_file": item["filename"],
                    "current_action": action,
                    "percent": percent,
                })

            added = mode.write_character_export_entries(
                archive,
                character,
                export_plan=plan,
                postprocess_settings=postprocess_settings,
                used_names=used_names,
                on_file_start=_handle_start,
                on_file_done=_handle_done,
                cancel_event=cancel_event,
                executor=executor,
            )
            if added == 0:
                raise ValueError(f"{character}: 내보낼 대표 이미지가 없습니다.")
            completed_items += 1

    if on_progress is not None:
        on_progress({
            "phase": "finalizing",
            "completed_files": completed_files,
            "total_files": total_files,
            "completed_items": completed_items,
            "total_items": total_items,
            "current_item": "",
            "current_file": "",
            "current_action": "",
            "percent": 99 if total_files > 0 else 0,
        })
    return completed_files


@contextmanager
def open_export_zip(destination: Path, compression: int, cancel_event: threading.Event | None = None):
    """Write a ZIP beside its destination and publish it only when complete."""
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.part")
    try:
        with zipfile.ZipFile(temporary, "w", compression, allowZip64=True) as archive:
            yield archive
        if cancel_event is not None and cancel_event.is_set():
            raise AssetExportCancelledError("ZIP 내보내기가 취소되었습니다.")
        os.replace(temporary, destination)
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_asset_export_zip(
    mode,
    plans: list[tuple[str, dict]],
    destination: Path,
    *,
    postprocess_settings: dict | None = None,
    on_progress: Callable[[dict], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Stream selected export plans directly into a disk-backed ZIP file."""
    with open_export_zip(destination, zipfile.ZIP_DEFLATED, cancel_event) as archive:
        file_count = _write_plans_to_zip(
            mode,
            plans,
            archive,
            postprocess_settings=postprocess_settings,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
    return {"file_count": file_count, "size": Path(destination).stat().st_size}


def export_asset_zip(
    mode,
    plans: list[tuple[str, dict]],
    *,
    postprocess_settings: dict | None = None,
) -> bytes:
    """Build selected export plans into a single in-memory ZIP byte buffer."""
    result = io.BytesIO()
    with zipfile.ZipFile(result, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        _write_plans_to_zip(
            mode,
            plans,
            archive,
            postprocess_settings=postprocess_settings,
        )
    return result.getvalue()


class AssetExportJobManager:
    """Tracks asynchronous asset/background ZIP export jobs and temporary download files."""

    def __init__(self, project_root: Path = SOURCE_DIR, *, folder: str = "asset-export"):
        self.project_root = Path(project_root).resolve()
        self.folder = folder
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}

    def _export_dir(self) -> Path:
        target = runtime_temp_root(self.project_root) / self.folder
        target.mkdir(parents=True, exist_ok=True)
        return target

    @staticmethod
    def _unlink_quiet(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    @staticmethod
    def _public_job(job: dict) -> dict:
        end_time = job["finished_at"] if job["finished_at"] is not None else time.monotonic()
        elapsed_seconds = max(0, int(end_time - job["started_at"]))
        return {
            "job_id": job["job_id"],
            "workspace": job["workspace"],
            "status": job["status"],
            "phase": job["phase"],
            "percent": job["percent"],
            "total_files": job["total_files"],
            "completed_files": job["completed_files"],
            "total_items": job["total_items"],
            "completed_items": job["completed_items"],
            "current_item": job["current_item"],
            "current_file": job["current_file"],
            "current_action": job["current_action"],
            "apply_postprocess": job["apply_postprocess"],
            "filename": job["filename"],
            "size": job["size"],
            "download_id": job["download_id"],
            "error": job["error"],
            "cancel_requested": job["cancel_requested"],
            "elapsed_seconds": elapsed_seconds,
        }

    def sweep(self) -> None:
        cutoff = time.monotonic() - EXPORT_TTL_SECONDS
        to_remove: list[Path] = []
        with self._lock:
            for job_id, job in list(self._jobs.items()):
                if job["status"] in {"completed", "failed", "cancelled"} and job["updated_at"] < cutoff:
                    self._jobs.pop(job_id, None)
                    to_remove.append(job["zip_path"])
                    to_remove.append(job["part_path"])
            completed = [
                (job["updated_at"], job_id, job)
                for job_id, job in self._jobs.items()
                if job["status"] == "completed"
            ]
            if len(completed) > MAX_RETAINED_COMPLETED_JOBS:
                completed.sort(key=lambda item: item[0])
                for _, job_id, job in completed[: len(completed) - MAX_RETAINED_COMPLETED_JOBS]:
                    self._jobs.pop(job_id, None)
                    to_remove.append(job["zip_path"])
                    to_remove.append(job["part_path"])
        for path in to_remove:
            self._unlink_quiet(path)

    def clear_all(self) -> None:
        paths: list[Path] = []
        with self._lock:
            for job in self._jobs.values():
                job["cancel_event"].set()
                paths.append(job["zip_path"])
                paths.append(job["part_path"])
            self._jobs.clear()
        for path in paths:
            self._unlink_quiet(path)

    def start_job(
        self,
        *,
        workspace: str,
        mode,
        plans: list[tuple[str, dict]],
        filename: str,
        postprocess_settings: dict | None,
        apply_postprocess: bool,
        format_error: Callable[[str], str] | None = None,
    ) -> dict:
        return self.start_zip_job(
            workspace=workspace,
            write=lambda zip_path, on_progress, cancel_event: write_asset_export_zip(
                mode, plans, zip_path, postprocess_settings=postprocess_settings,
                on_progress=on_progress, cancel_event=cancel_event,
            ),
            total_files=sum(plan["file_count"] for _, plan in plans),
            total_items=len(plans),
            first_item=plans[0][0] if plans else "",
            filename=filename,
            apply_postprocess=apply_postprocess,
            format_error=format_error,
        )

    def start_zip_job(
        self,
        *,
        workspace: str,
        write: Callable[[Path, Callable[[dict], None], threading.Event], dict],
        total_files: int,
        total_items: int,
        first_item: str,
        filename: str,
        apply_postprocess: bool = False,
        format_error: Callable[[str], str] | None = None,
    ) -> dict:
        """Run any ZIP writer as a tracked job; it returns file_count and size."""
        self.sweep()
        job_id = secrets.token_urlsafe(18)
        export_dir = self._export_dir().resolve()
        zip_path = (export_dir / f"{job_id}.zip").resolve()
        part_path = zip_path.with_name(f"{zip_path.name}.part")
        now = time.monotonic()
        cancel_event = threading.Event()
        job = {
            "job_id": job_id,
            "workspace": workspace,
            "status": "running",
            "phase": "preparing",
            "percent": 0,
            "total_files": total_files,
            "completed_files": 0,
            "total_items": total_items,
            "completed_items": 0,
            "current_item": first_item,
            "current_file": "",
            "current_action": "",
            "apply_postprocess": bool(apply_postprocess),
            "filename": filename,
            "size": 0,
            "download_id": "",
            "error": "",
            "cancel_requested": False,
            "started_at": now,
            "finished_at": None,
            "updated_at": now,
            "zip_path": zip_path,
            "part_path": part_path,
            "allowed_root": export_dir,
            "cancel_event": cancel_event,
        }
        with self._lock:
            self._jobs[job_id] = job
            initial = self._public_job(job)

        def _on_progress(patch: dict) -> None:
            with self._lock:
                current = self._jobs.get(job_id)
                if current is None or current["status"] != "running":
                    return
                current.update(patch)
                current["updated_at"] = time.monotonic()

        def _worker() -> None:
            try:
                written = write(zip_path, _on_progress, cancel_event)
                finished = time.monotonic()
                with self._lock:
                    current = self._jobs.get(job_id)
                    if current is None or cancel_event.is_set():
                        self._unlink_quiet(zip_path)
                        if current is not None:
                            current.update(
                                status="cancelled",
                                phase="cancelled",
                                current_file="",
                                current_action="",
                                finished_at=finished,
                                updated_at=finished,
                            )
                        return
                    current.update(
                        status="completed",
                        phase="completed",
                        percent=100,
                        completed_files=written["file_count"],
                        completed_items=total_items,
                        current_item="",
                        current_file="",
                        current_action="",
                        size=written["size"],
                        download_id=job_id,
                        finished_at=finished,
                        updated_at=finished,
                    )
            except AssetExportCancelledError:
                self._unlink_quiet(zip_path)
                self._unlink_quiet(part_path)
                finished = time.monotonic()
                with self._lock:
                    current = self._jobs.get(job_id)
                    if current is not None:
                        current.update(
                            status="cancelled",
                            phase="cancelled",
                            current_file="",
                            current_action="",
                            finished_at=finished,
                            updated_at=finished,
                        )
            except Exception as exc:
                self._unlink_quiet(zip_path)
                self._unlink_quiet(part_path)
                traceback.print_exc()
                raw_message = str(exc) or "ZIP 파일을 생성하지 못했습니다."
                message = format_error(raw_message) if format_error is not None else raw_message
                finished = time.monotonic()
                with self._lock:
                    current = self._jobs.get(job_id)
                    if current is not None:
                        current.update(
                            status="failed",
                            phase="failed",
                            current_file="",
                            current_action="",
                            error=message,
                            finished_at=finished,
                            updated_at=finished,
                        )

        thread = threading.Thread(target=_worker, name=f"asset-export-{job_id[:8]}", daemon=True)
        thread.start()
        return initial

    def get_job(self, workspace: str, job_id: str) -> dict | None:
        self.sweep()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["workspace"] != workspace:
                return None
            return self._public_job(job)

    def cancel_job(self, workspace: str, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["workspace"] != workspace:
                return None
            if job["status"] == "running":
                job["cancel_requested"] = True
                job["cancel_event"].set()
                job["updated_at"] = time.monotonic()
            return self._public_job(job)

    def get_download(self, workspace: str, job_id: str) -> dict | None:
        self.sweep()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["workspace"] != workspace or job["status"] != "completed":
                return None
            zip_path: Path = job["zip_path"]
            allowed_root: Path = job["allowed_root"]
            if (
                not zip_path.is_file()
                or _is_link_or_junction(zip_path)
                or not zip_path.resolve().is_relative_to(allowed_root)
            ):
                self._jobs.pop(job_id, None)
                return None
            job["updated_at"] = time.monotonic()
            return {
                "path": zip_path,
                "filename": job["filename"],
                "size": job["size"],
            }


def get_export_job_manager(server, project_root: Path = SOURCE_DIR) -> AssetExportJobManager:
    manager = getattr(server, "_asset_export_manager", None)
    if manager is not None:
        return manager
    manager = AssetExportJobManager(project_root)
    server._asset_export_manager = manager

    async def on_shutdown(_app: web.Application) -> None:
        manager.clear_all()

    server.app.on_shutdown.append(on_shutdown)
    return manager


def register_export_routes(
    server,
    *,
    workspace: str,
    prefix: str,
    mode,
    multi_filename: str,
    get_postprocess_store: Callable[[], Any],
    adapt_body: Callable[[dict], dict] | None = None,
    adapt_plan: Callable[[dict], dict] | None = None,
    format_error: Callable[[str], str] | None = None,
    project_root: Path = SOURCE_DIR,
) -> AssetExportJobManager:
    """Register validation, direct ZIP, async job progress, cancel, and download routes."""
    manager = get_export_job_manager(server, project_root)
    no_store = {"Cache-Control": "no-store"}

    def localize(message: str) -> str:
        return format_error(message) if format_error is not None else message

    async def _prepare_request(request: web.Request):
        body = await request.json()
        plan_body = adapt_body(body) if adapt_body is not None else body
        plans = await asyncio.to_thread(build_asset_export_plans, mode, plan_body)
        public = public_asset_export_plans(mode, plans)
        if adapt_plan is not None:
            public = adapt_plan(public)
        return body, plans, public

    async def _read_postprocess(body: Any) -> tuple[dict | None, bool]:
        if isinstance(body, dict) and bool(body.get("apply_postprocess", False)):
            store = get_postprocess_store()
            if store is not None:
                settings = await asyncio.to_thread(store.read)
                active = has_active_postprocess(mode.asset_workspace, settings)
                return settings, active
        return None, False

    async def handle_sync_or_validate(request: web.Request) -> web.Response:
        try:
            body, plans, public = await _prepare_request(request)
            if not public["success"] or request.path.endswith("/validate"):
                return web.json_response(public, status=200 if public["success"] else 409, headers=no_store)
            postprocess_settings, _ = await _read_postprocess(body)
            content = await asyncio.to_thread(
                export_asset_zip,
                mode,
                plans,
                postprocess_settings=postprocess_settings,
            )
            filename = f"{plans[0][0]}.zip" if len(plans) == 1 else multi_filename
            return web.Response(
                body=content,
                content_type="application/zip",
                headers={"Content-Disposition": _content_disposition_header(filename)},
            )
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            return web.json_response({"success": False, "error": localize(str(exc))}, status=400, headers=no_store)

    async def handle_job_create(request: web.Request) -> web.Response:
        try:
            body, plans, public = await _prepare_request(request)
            if not public["success"]:
                return web.json_response(public, status=409, headers=no_store)
            postprocess_settings, postprocess_active = await _read_postprocess(body)
            filename = f"{plans[0][0]}.zip" if len(plans) == 1 else multi_filename
            job = manager.start_job(
                workspace=workspace,
                mode=mode,
                plans=plans,
                filename=filename,
                postprocess_settings=postprocess_settings,
                apply_postprocess=postprocess_active,
                format_error=format_error,
            )
            return web.json_response({"success": True, "job": job}, status=202, headers=no_store)
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            return web.json_response({"success": False, "error": localize(str(exc))}, status=400, headers=no_store)

    async def handle_job_status(request: web.Request) -> web.Response:
        job_id = str(request.match_info.get("job_id") or "").strip()
        if not JOB_ID_RE.fullmatch(job_id):
            return web.json_response({"success": False, "error": "내보내기 작업 정보를 확인하세요."}, status=400, headers=no_store)
        job = manager.get_job(workspace, job_id)
        if job is None:
            return web.json_response(
                {"success": False, "error": "내보내기 작업을 찾을 수 없거나 만료되었습니다. 다시 시도하세요."},
                status=404,
                headers=no_store,
            )
        return web.json_response({"success": True, "job": job}, headers=no_store)

    async def handle_job_cancel(request: web.Request) -> web.Response:
        job_id = str(request.match_info.get("job_id") or "").strip()
        if not JOB_ID_RE.fullmatch(job_id):
            return web.json_response({"success": False, "error": "내보내기 작업 정보를 확인하세요."}, status=400, headers=no_store)
        job = manager.cancel_job(workspace, job_id)
        if job is None:
            return web.json_response(
                {"success": False, "error": "취소할 내보내기 작업을 찾을 수 없습니다."},
                status=404,
                headers=no_store,
            )
        return web.json_response({"success": True, "job": job}, headers=no_store)

    async def handle_download(request: web.Request) -> web.StreamResponse:
        job_id = str(request.match_info.get("job_id") or "").strip()
        if not JOB_ID_RE.fullmatch(job_id):
            return web.json_response({"success": False, "error": "다운로드 요청을 확인하세요."}, status=400, headers=no_store)
        entry = manager.get_download(workspace, job_id)
        if entry is None:
            return web.json_response(
                {"success": False, "error": "다운로드할 ZIP 파일이 만료되었거나 없습니다. 다시 생성하세요."},
                status=404,
                headers=no_store,
            )
        return web.FileResponse(
            entry["path"],
            headers={
                "Content-Type": "application/zip",
                "Content-Disposition": _content_disposition_header(entry["filename"]),
                "Cache-Control": "no-store",
            },
        )

    server.app.router.add_post(f"{prefix}/validate", handle_sync_or_validate)
    server.app.router.add_post(prefix, handle_sync_or_validate)
    server.app.router.add_post(f"{prefix}/jobs", handle_job_create)
    server.app.router.add_get(f"{prefix}/jobs/{{job_id}}", handle_job_status)
    server.app.router.add_post(f"{prefix}/jobs/{{job_id}}/cancel", handle_job_cancel)
    server.app.router.add_get(f"{prefix}/download/{{job_id}}", handle_download)
    return manager


def register_asset_export_runtime(server) -> AssetExportJobManager:
    return register_export_routes(
        server,
        workspace="asset",
        prefix="/api/asset/export",
        mode=server.asset_mode,
        multi_filename="에셋 익스포트.zip",
        get_postprocess_store=lambda: getattr(server, "asset_postprocess_store", None),
    )
