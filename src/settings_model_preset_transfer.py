"""Settings routes and jobs that export and import 그림 모델 설정 presets as ZIP files."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import secrets
import shutil
from threading import Event
import time
import traceback

import aiohttp
from aiohttp import BodyPartReader, web

from app_paths import data_root
from comfy_installer.downloader import DownloadCancelled
from comfy_installer.manifest import ManifestError
from model_preset_transfer import (
    TRANSFER_API, WORKSHOPS, ImportPlan, ModelPresetTransfer, StagedImport, TransferLora, lora_key, require_space,
)
from runtime_temp import RUNTIME_TEMP_RELATIVE_PATH, runtime_temp_root
from settings_asset_export import JOB_ID_RE, AssetExportJobManager, _content_disposition_header
from settings_resources import ResourceLibrary
from transfer_archive import MAX_IMPORT_ZIP_SIZE, receive_zip_part


IMPORT_TTL_SECONDS = 2 * 60 * 60
IMPORT_FOLDER = "model-preset-import"
EXPORT_FOLDER = "model-preset-export"
EXPORT_WORKSPACE = "model-preset"
EXPIRED_IMPORT = "업로드한 ZIP 파일이 만료되었거나 없습니다. ZIP 파일을 다시 선택하세요."
EXPIRED_JOB = "임포트 작업을 찾을 수 없거나 만료되었습니다. ZIP 파일을 다시 선택하세요."


class TransferNotFound(RuntimeError):
    """The uploaded ZIP or its job is unknown or expired."""


class TransferConflict(RuntimeError):
    """Another operation must finish before this one can run."""


@dataclass
class ImportItem:
    lora: TransferLora
    action: str
    status: str = "queued"
    path: str = ""
    error: str = ""
    size: int = 0
    # The downloader updates this mapping from its worker thread.
    progress: dict = field(default_factory=dict)

    def percent(self) -> int:
        if self.status == "completed":
            return 100
        size = self.progress.get("size") or self.size
        return min(99, int(self.progress.get("downloaded", 0) * 100 / size)) if size else 0

    def public(self) -> dict:
        size = self.progress.get("size") or self.size
        return {"key": self.lora.key, "name": self.lora.name, "action": self.action, "status": self.status,
                "percent": self.percent(), "downloaded": size if self.status == "completed" else self.progress.get("downloaded", 0),
                "size": size, "error": self.error}


@dataclass
class ImportJob:
    job_id: str
    import_id: str
    name: str
    items: list[ImportItem]
    status: str = "queued"
    phase: str = "loras"
    preset: dict | None = None
    error: str = ""
    cancel: Event = field(default_factory=Event)
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    touched_at: float = field(default_factory=time.monotonic)
    task: asyncio.Task | None = None

    @property
    def active(self) -> bool:
        return self.status in {"queued", "running"}

    def percent(self) -> int:
        if self.status == "completed":
            return 100
        working = [item for item in self.items if item.action != "unavailable"]
        weights = [max(1, item.progress.get("size") or item.size) for item in working]
        done = sum(weight * item.percent() for weight, item in zip(weights, working))
        return min(99, int(done / sum(weights))) if working else 0

    def public(self) -> dict:
        return {
            "job_id": self.job_id, "import_id": self.import_id, "status": self.status, "phase": self.phase,
            "percent": self.percent(), "items": [item.public() for item in self.items], "preset": self.preset,
            "error": self.error, "cancel_requested": self.cancel.is_set(),
            "elapsed_seconds": max(0, int((self.finished_at or time.monotonic()) - self.started_at)),
        }


class ModelPresetImports:
    """Keeps uploaded preset ZIPs and installs their LoRAs before saving the preset."""

    def __init__(self, transfer: ModelPresetTransfer, *, resource_lock: asyncio.Lock,
                 api_keys: Callable[[], Awaitable[dict]], save_preset: Callable[[str, dict], Awaitable[dict]]):
        self.transfer = transfer
        self.resource_lock = resource_lock
        self.api_keys = api_keys
        self.save_preset = save_preset
        self._staged: dict[str, tuple[StagedImport, float]] = {}
        self._jobs: dict[str, ImportJob] = {}
        self._closing = False

    def folder(self) -> Path:
        return runtime_temp_root(self.transfer.project_root) / IMPORT_FOLDER

    def import_running(self) -> bool:
        return any(job.active for job in self._jobs.values())

    def staged(self, import_id: object) -> StagedImport:
        """Return an uploaded ZIP and keep it available while the dialog uses it."""
        entry = self._staged.get(import_id) if isinstance(import_id, str) else None
        if entry is None or not entry[0].zip_path.is_file():
            raise TransferNotFound(EXPIRED_IMPORT)
        self._staged[import_id] = entry[0], time.monotonic()
        return entry[0]

    def job(self, job_id: str) -> ImportJob:
        job = self._jobs.get(job_id)
        if job is None:
            raise TransferNotFound(EXPIRED_JOB)
        job.touched_at = time.monotonic()
        if job.import_id in self._staged:
            self._staged[job.import_id] = self._staged[job.import_id][0], job.touched_at
        return job

    def _jobs_of(self, import_id: str) -> list[ImportJob]:
        return [job for job in self._jobs.values() if job.import_id == import_id]

    def started(self, import_id: object) -> dict | None:
        """The job that already installs or installed this upload, for a repeated start request."""
        jobs = self._jobs_of(import_id) if isinstance(import_id, str) else []
        job = next((job for job in jobs if job.active or job.status == "completed"), None)
        return self.job(job.job_id).public() if job else None

    async def sweep(self) -> None:
        cutoff = time.monotonic() - IMPORT_TTL_SECONDS
        for import_id, (_, touched_at) in list(self._staged.items()):
            if touched_at < cutoff and not any(job.active for job in self._jobs_of(import_id)):
                await self.discard(import_id)
        for job in list(self._jobs.values()):
            if not job.active and job.touched_at < cutoff:
                self._jobs.pop(job.job_id, None)

    async def discard(self, import_id: object) -> None:
        jobs = self._jobs_of(import_id) if isinstance(import_id, str) else []
        if any(job.active for job in jobs):
            raise TransferConflict("진행 중인 임포트를 취소하거나 완료한 뒤 닫으세요.")
        entry = self._staged.pop(import_id, None) if isinstance(import_id, str) else None
        for job in jobs:
            if job.status != "completed":
                self._jobs.pop(job.job_id, None)
        if entry is not None:
            await asyncio.to_thread(self.transfer.remove_staged, entry[0])

    async def inspect(self, request: web.Request) -> dict:
        await self.sweep()
        if request.content_length and request.content_length > MAX_IMPORT_ZIP_SIZE + 1024 * 1024:
            raise ValueError("ZIP 파일이 너무 큽니다.")
        folder = self.folder()
        await asyncio.to_thread(folder.mkdir, parents=True, exist_ok=True)
        require_space(folder, request.content_length or 0)
        import_id = secrets.token_urlsafe(18)
        directory = folder / import_id
        directory.mkdir()
        try:
            workshop = ""
            received = False
            reader = await request.multipart()
            async for part in reader:
                if isinstance(part, BodyPartReader) and part.name == "workshop" and not workshop:
                    workshop = (await part.read_chunk(256)).decode("utf-8", "replace").strip()
                elif isinstance(part, BodyPartReader) and part.name == "file" and not received:
                    received = True
                    await receive_zip_part(part, directory / "upload.zip")
                else:
                    raise ValueError("업로드 항목을 확인하세요.")
            if workshop not in WORKSHOPS or not received:
                raise ValueError("공방과 ZIP 파일을 확인하세요.")
            staged = await asyncio.to_thread(self.transfer.stage_import, import_id, workshop, directory)
            self._staged[import_id] = staged, time.monotonic()
            return await self.plan(import_id)
        except BaseException:
            self._staged.pop(import_id, None)
            await asyncio.shield(asyncio.to_thread(shutil.rmtree, directory, ignore_errors=True))
            raise

    async def _plan(self, staged: StagedImport, keys: dict):
        async with self.resource_lock:
            return await asyncio.to_thread(self.transfer.plan_import, staged, keys)

    async def plan(self, import_id: object) -> dict:
        staged = self.staged(import_id)
        plan = await self._plan(staged, await self.api_keys())
        return {"import_id": staged.import_id, "plan": plan.public}

    async def _prepare(self, staged: StagedImport, name: object):
        """Check everything that can be refused before any file is installed."""
        name = await asyncio.to_thread(self.transfer.validate_name, staged.document.workshop, name)
        keys = await self.api_keys()
        plan = await self._plan(staged, keys)
        if plan.public["blockers"]:
            raise ValueError(" ".join(plan.public["blockers"]))
        if plan.public["requires_civitai_key"]:
            raise ValueError("Civitai API 키가 입력되지 않았습니다. 기타 API 관리에서 키를 입력하세요.")
        # The images are written again beside the LoRAs and into the STYLE_REF folder.
        require_space(self.transfer.library.root, plan.public["install_size"] + staged.image_bytes)
        if self._closing:
            raise TransferConflict("프로그램을 종료하고 있습니다.")
        return name, keys, plan

    @staticmethod
    def _items(staged: StagedImport, plan: ImportPlan, previous: list[ImportItem] = ()) -> list[ImportItem]:
        """One item per planned LoRA, keeping those an earlier attempt already installed."""
        loras = {lora.key: lora for lora in staged.document.loras}
        installed = {item.lora.key: item for item in previous if item.status == "completed"}
        return [installed.get(entry["key"]) or ImportItem(
            loras[entry["key"]], entry["action"], size=entry["size"],
            status="skipped" if entry["action"] == "unavailable" else "queued") for entry in plan.public["loras"]]

    def _launch(self, job: ImportJob, staged: StagedImport, plan: ImportPlan, keys: dict) -> dict:
        self._jobs[job.job_id] = job
        job.task = asyncio.create_task(self._run(job, staged, plan, keys))
        return job.public()

    async def _already_saved(self, job: ImportJob, staged: StagedImport) -> bool:
        """Complete a stopped job when its preset was saved after all."""
        preset = await asyncio.to_thread(self.transfer.saved_preset, staged)
        if preset is None:
            return False
        await self._complete(job, staged, preset)
        return True

    async def start(self, import_id: object, name: object) -> dict:
        staged = self.staged(import_id)
        stopped = self._jobs_of(staged.import_id)
        for job in stopped:
            if await self._already_saved(job, staged):
                return job.public()
        name, keys, plan = await self._prepare(staged, name)
        for job in stopped:
            self._jobs.pop(job.job_id, None)
        return self._launch(ImportJob(secrets.token_urlsafe(18), staged.import_id, name, self._items(staged, plan)),
                            staged, plan, keys)

    async def retry(self, job_id: str, name: object = None) -> dict:
        job = self.job(job_id)
        if job.status not in {"failed", "cancelled"}:
            raise TransferConflict("실패하거나 취소된 임포트만 다시 시도할 수 있습니다.")
        staged = self.staged(job.import_id)
        if await self._already_saved(job, staged):
            return job.public()
        name, keys, plan = await self._prepare(staged, job.name if name is None else name)
        job.items = self._items(staged, plan, job.items)
        job.name, job.status, job.phase, job.error = name, "queued", "loras", ""
        job.cancel, job.started_at, job.finished_at = Event(), time.monotonic(), None
        return self._launch(job, staged, plan, keys)

    def cancel(self, job_id: str) -> dict:
        job = self.job(job_id)
        if job.active:
            job.cancel.set()
        return job.public()

    async def _run(self, job: ImportJob, staged: StagedImport, plan, keys: dict) -> None:
        job.status = "running"
        try:
            for item in job.items:
                if job.cancel.is_set():
                    break
                if item.action == "unavailable" or item.status == "completed" and (self.transfer.loras_root / item.path).is_file():
                    continue
                item.status = "running"
                try:
                    await self._install(job, staged, plan, item, keys)
                    item.status = "completed"
                except DownloadCancelled:
                    item.status = "queued"
                except Exception as exc:
                    item.status = "failed"
                    item.error = str(exc) if isinstance(exc, ValueError) else "LoRA를 설치하지 못했습니다. 디스크 공간과 폴더 권한을 확인하세요."
                    if not isinstance(exc, ValueError):
                        traceback.print_exc()
            failed = [item for item in job.items if item.status == "failed"]
            if job.cancel.is_set():
                self._finish(job, "cancelled")
            elif failed:
                self._finish(job, "failed", f"LoRA {len(failed)}개를 설치하지 못했습니다.")
            else:
                await self._save(job, staged, plan)
        except asyncio.CancelledError:
            self._finish(job, "cancelled")
            raise
        except Exception:
            traceback.print_exc()
            self._finish(job, "failed", "임포트를 완료하지 못했습니다. 다시 시도하세요.")

    @staticmethod
    def _finish(job: ImportJob, status: str, error: str = "") -> None:
        for item in job.items:
            if item.status in {"queued", "running"}:
                item.status = "skipped"
        job.status = job.phase = status
        job.error = error
        job.finished_at = job.touched_at = time.monotonic()

    async def _install(self, job: ImportJob, staged: StagedImport, plan: ImportPlan, item: ImportItem, keys: dict) -> None:
        # The library may have changed since the plan, so decide again here.
        lora, transfer = item.lora, self.transfer
        async with self.resource_lock:
            installed = await asyncio.to_thread(transfer.find_installed, lora)
        if installed:
            item.action, item.path = "reuse", installed
        elif lora.file:
            item.action = "install"
            item.progress = {"downloaded": 0, "size": lora.file.size}

            def on_chunk(chunk: bytes) -> None:
                if job.cancel.is_set():
                    raise DownloadCancelled
                item.progress["downloaded"] += len(chunk)

            with transfer.staging_directory() as temporary:
                extracted = await asyncio.to_thread(transfer.extract_lora, staged, lora, Path(temporary), on_chunk)
                async with self.resource_lock:
                    item.path = await asyncio.to_thread(transfer.publish_lora, staged, lora, extracted, plan.reserved)
        elif lora.link:
            item.action = "download"
            file = await asyncio.to_thread(transfer.resolve_download, lora, keys)
            async with self.resource_lock:
                installed = "" if lora.sha256 else await asyncio.to_thread(transfer.find_installed, lora, None, file["sha256"] or "")
            if installed:
                item.action, item.path = "reuse", installed
                return
            model = await asyncio.to_thread(transfer.download_lora, staged, lora, file, keys, item.progress, job.cancel)
            async with self.resource_lock:
                item.path = await asyncio.to_thread(transfer.publish_lora, staged, lora, model, plan.reserved)
            await asyncio.to_thread(shutil.rmtree, model.parent, ignore_errors=True)
        else:
            raise ValueError("설치할 LoRA 파일과 다운로드 링크가 없습니다.")

    async def _save(self, job: ImportJob, staged: StagedImport, plan) -> None:
        job.phase = "preset"
        paths = {lora_key(item.lora.lora_path): item.path for item in job.items if item.status == "completed"}
        detail = "저장된 프리셋을 확인하지 못했습니다."
        waits = [0]
        try:
            body = await asyncio.to_thread(self.transfer.import_body, staged, plan, job.name, paths)
            if job.cancel.is_set():
                self._finish(job, "cancelled")
                return
            await self.save_preset(WORKSHOPS[staged.document.workshop].prefix, body)
        except (ValueError, RuntimeError, OSError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
            detail = str(exc) or "작업 서버의 응답을 받지 못했습니다."
            if isinstance(exc, (aiohttp.ClientError, asyncio.TimeoutError)):
                waits = [0, 1, 2]  # The worker may still be saving although its response was lost.
        for wait in waits:
            await asyncio.sleep(wait)
            if await self._already_saved(job, staged):
                return
        self._finish(job, "failed", f"LoRA는 준비했지만 프리셋을 저장하지 못했습니다. {detail}")

    async def _complete(self, job: ImportJob, staged: StagedImport, preset: dict) -> None:
        job.preset = preset
        self._finish(job, "completed")
        self._staged.pop(job.import_id, None)
        await asyncio.to_thread(self.transfer.remove_staged, staged)

    async def close(self) -> None:
        """End every import; nothing may start or reach the worker afterwards."""
        self._closing = True
        for job in self._jobs.values():
            job.cancel.set()
            if job.active and job.phase == "preset" and job.task is not None:
                job.task.cancel()
        await asyncio.gather(*(job.task for job in self._jobs.values() if job.task is not None), return_exceptions=True)
        for import_id in list(self._staged):
            await self.discard(import_id)


def _export_selections(state, value: object) -> dict[str, tuple[bool, bool]]:
    if not isinstance(value, list):
        raise ValueError("익스포트할 LoRA 선택을 확인하세요.")
    selections = {}
    for item in value:
        if (not isinstance(item, dict) or not isinstance(item.get("key"), str) or item["key"] in selections
                or not isinstance(item.get("include_file"), bool) or not isinstance(item.get("include_thumbnail"), bool)):
            raise ValueError("익스포트할 LoRA 선택을 확인하세요.")
        selections[item["key"]] = item["include_file"], item["include_thumbnail"]
    if set(selections) != {lora.key for lora in state.loras}:
        raise ValueError("LoRA 목록이 달라졌습니다. 익스포트 구성을 다시 불러오세요.")
    for lora in state.loras:
        include_file, include_thumbnail = selections[lora.key]
        if include_file and not lora.can_include_file or include_thumbnail and lora.thumbnail is None:
            raise ValueError(f"‘{lora.name}’의 LoRA 파일이나 썸네일을 ZIP에 넣을 수 없습니다. 익스포트 구성을 다시 불러오세요.")
    return selections


def register_model_preset_transfer(
    app: web.Application, project_root: Path, schema: str, *, library: ResourceLibrary, resource_lock: asyncio.Lock,
    installer_lock: asyncio.Lock, api_keys: Callable[[], Awaitable[dict]], save_preset: Callable[[str, dict], Awaitable[dict]],
    installer_status: Callable[[], dict], downloads_status: Callable[[], dict],
) -> ModelPresetImports:
    transfer = ModelPresetTransfer(project_root, library)
    imports = ModelPresetImports(transfer, resource_lock=resource_lock, api_keys=api_keys, save_preset=save_preset)
    exports = AssetExportJobManager(project_root, folder=EXPORT_FOLDER)
    thumbnails: dict[str, Path] = {}
    no_store = {"Cache-Control": "no-store"}

    def failure(message: str, status: int) -> web.Response:
        return web.json_response({"success": False, "error": message}, status=status, headers=no_store)

    def route(handler, *, schema_status: int = 409):
        async def handle(request: web.Request) -> web.StreamResponse:
            if request.headers.get("X-Comfy-Settings") != "1":
                raise web.HTTPForbidden()
            if request.headers.get("X-Comfy-Settings-Schema") != schema:
                return failure("설정 화면이 업데이트되었습니다. 브라우저를 새로고침해 주세요.", schema_status)
            try:
                result = await handler(request)
                return web.json_response({"success": True, **result}, status=202 if request.path.endswith("/jobs") else 200, headers=no_store)
            except TransferNotFound as exc:
                return failure(str(exc), 404)
            except TransferConflict as exc:
                return failure(str(exc), 409)
            except (ValueError, TypeError, KeyError, AssertionError) as exc:
                message = "" if isinstance(exc, (json.JSONDecodeError, UnicodeError, KeyError)) else str(exc)
                return failure(message or "요청 형식을 확인하세요.", 400)
            except (OSError, ManifestError):
                traceback.print_exc()
                return failure("파일을 읽거나 저장하지 못했습니다. 디스크 공간과 폴더 권한을 확인하세요.", 500)
        return handle

    async def json_body(request: web.Request, keys: set[str], *, optional: bool = False) -> dict:
        if optional and not request.can_read_body:
            return {}
        body = await request.json()
        if not isinstance(body, dict) or set(body) - keys:
            raise ValueError("요청 형식을 확인하세요.")
        return body

    async def export_state(body: dict):
        if not isinstance(body.get("workshop"), str) or not isinstance(body.get("preset_id"), str):
            raise ValueError("익스포트할 그림 모델 프리셋을 선택하세요.")
        async with resource_lock:
            return await asyncio.to_thread(transfer.export_state, body["workshop"], body["preset_id"])

    async def export_plan(request: web.Request) -> dict:
        state = await export_state(await json_body(request, {"workshop", "preset_id"}))
        thumbnails.update({lora.thumbnail_key: lora.thumbnail for lora in state.loras if lora.thumbnail})
        return {"plan": state.public()}

    async def export_start(request: web.Request) -> dict:
        body = await json_body(request, {"workshop", "preset_id", "revision", "selections"})
        state = await export_state(body)
        if body.get("revision") != state.revision:
            raise TransferConflict("프리셋이 변경되었습니다. 익스포트 구성을 다시 불러오세요.")
        if state.blockers:
            raise ValueError(" ".join(state.blockers))
        selections = _export_selections(state, body.get("selections"))
        require_space(runtime_temp_root(project_root), sum(lora.size for lora in state.loras if selections[lora.key][0]))
        filename = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", state.name).strip(" .") or "그림 모델 프리셋"
        return {"job": exports.start_zip_job(
            workspace=EXPORT_WORKSPACE, filename=f"{filename}.zip",
            write=lambda path, on_progress, cancel_event: transfer.write_export(state, selections, path, on_progress, cancel_event),
            total_files=sum(sum(pair) for pair in selections.values()) + len(state.style_refs) + 1,
            total_items=len(state.loras), first_item=state.loras[0].name if state.loras else "",
        )}

    def found_export(job: dict | None) -> dict:
        if job is None:
            raise TransferNotFound("익스포트 작업을 찾을 수 없거나 만료되었습니다. 다시 시도하세요.")
        return {"job": job}

    async def export_status(request: web.Request) -> dict:
        return found_export(exports.get_job(EXPORT_WORKSPACE, request.match_info["job_id"]))

    async def export_cancel(request: web.Request) -> dict:
        return found_export(exports.cancel_job(EXPORT_WORKSPACE, request.match_info["job_id"]))

    # Images and browser downloads cannot send the settings headers; the
    # loopback Host/Origin guard still applies.
    async def export_download(request: web.Request) -> web.StreamResponse:
        entry = exports.get_download(EXPORT_WORKSPACE, request.match_info["job_id"])
        if entry is None:
            return failure("다운로드할 ZIP 파일이 만료되었거나 없습니다. 다시 익스포트하세요.", 404)
        return web.FileResponse(entry["path"], headers={
            **no_store, "Content-Type": "application/zip", "Content-Disposition": _content_disposition_header(entry["filename"])})

    def image(path: Path | None) -> web.StreamResponse:
        if path is None or not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers=no_store)

    async def export_thumbnail(request: web.Request) -> web.StreamResponse:
        return image(thumbnails.get(request.match_info["key"]))

    async def import_thumbnail(request: web.Request) -> web.StreamResponse:
        try:
            staged = imports.staged(request.match_info["import_id"])
        except TransferNotFound:
            raise web.HTTPNotFound() from None
        return image(staged.thumbnails.get(request.match_info["key"]))

    async def import_inspect(request: web.Request) -> dict:
        if request.content_type != "multipart/form-data":
            raise ValueError("임포트할 ZIP 파일을 선택하세요.")
        return await imports.inspect(request)

    async def import_plan(request: web.Request) -> dict:
        return await imports.plan((await json_body(request, {"import_id"})).get("import_id"))

    async def require_idle() -> None:
        """Called under installer_lock, which every other installation start also takes."""
        if imports.import_running():
            raise TransferConflict("진행 중인 그림 모델 프리셋 임포트가 끝난 뒤 다시 시도하세요.")
        if (await asyncio.to_thread(installer_status)).get("state") == "running":
            raise TransferConflict("진행 중인 설치가 끝난 뒤 임포트하세요.")
        if downloads_status().get("state") == "running":
            raise TransferConflict("모델·LoRA 다운로드를 일시 정지하거나 완료한 뒤 임포트하세요.")
        blockers = library.installation_blockers()
        if blockers:
            raise TransferConflict(" · ".join(blockers))

    async def import_start(request: web.Request) -> dict:
        body = await json_body(request, {"import_id", "name"})
        import_id = body.get("import_id")
        # A repeated request gets the job of the first one, also when both arrived together.
        if job := imports.started(import_id):
            return {"job": job}
        imports.staged(import_id)
        async with installer_lock:
            if job := imports.started(import_id):
                return {"job": job}
            await require_idle()
            return {"job": await imports.start(body.get("import_id"), body.get("name"))}

    async def import_status(request: web.Request) -> dict:
        return {"job": imports.job(request.match_info["job_id"]).public()}

    async def import_cancel(request: web.Request) -> dict:
        return {"job": imports.cancel(request.match_info["job_id"])}

    async def import_retry(request: web.Request) -> dict:
        body = await json_body(request, {"name"}, optional=True)
        imports.job(request.match_info["job_id"])
        async with installer_lock:
            await require_idle()
            return {"job": await imports.retry(request.match_info["job_id"], body.get("name"))}

    async def import_discard(request: web.Request) -> dict:
        await imports.discard((await json_body(request, {"import_id"})).get("import_id"))
        return {}

    async def startup(_app: web.Application) -> None:
        # Uploads and exports of an earlier session cannot be resumed.
        for folder in (IMPORT_FOLDER, EXPORT_FOLDER):
            path = data_root(project_root) / RUNTIME_TEMP_RELATIVE_PATH / folder
            await asyncio.to_thread(shutil.rmtree, path, ignore_errors=True)
        await asyncio.to_thread(transfer.remove_abandoned_staging)

    async def shutdown(_app: web.Application) -> None:
        exports.clear_all()
        await imports.close()

    job_path = f"{{job_id:{JOB_ID_RE.pattern}}}"
    app.router.add_post(f"{TRANSFER_API}/export/plan", route(export_plan))
    app.router.add_post(f"{TRANSFER_API}/export/jobs", route(export_start, schema_status=400))
    app.router.add_get(f"{TRANSFER_API}/export/jobs/{job_path}", route(export_status))
    app.router.add_post(f"{TRANSFER_API}/export/jobs/{job_path}/cancel", route(export_cancel))
    app.router.add_get(f"{TRANSFER_API}/export/download/{job_path}", export_download)
    app.router.add_get(f"{TRANSFER_API}/export/thumbnail/{{key}}", export_thumbnail)
    app.router.add_post(f"{TRANSFER_API}/import/inspect", route(import_inspect))
    app.router.add_post(f"{TRANSFER_API}/import/plan", route(import_plan))
    app.router.add_get(f"{TRANSFER_API}/import/{{import_id}}/thumbnail/{{key}}", import_thumbnail)
    app.router.add_post(f"{TRANSFER_API}/import/jobs", route(import_start))
    app.router.add_get(f"{TRANSFER_API}/import/jobs/{job_path}", route(import_status))
    app.router.add_post(f"{TRANSFER_API}/import/jobs/{job_path}/cancel", route(import_cancel))
    app.router.add_post(f"{TRANSFER_API}/import/jobs/{job_path}/retry", route(import_retry))
    app.router.add_post(f"{TRANSFER_API}/import/discard", route(import_discard))
    app.on_startup.append(startup)
    app.on_shutdown.append(shutdown)
    return imports
