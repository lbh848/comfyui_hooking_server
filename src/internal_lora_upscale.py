"""Background upscaling API for internal LoRA images (asset, bot, style)."""
from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import subprocess
import traceback
from typing import Any
import uuid

from aiohttp import web

from app_paths import SOURCE_DIR, data_root
from comfy_installer.operations import uv_python_path
from comfy_runtime import COMFY_PORT_CONFIG_KEYS, DEFAULT_COMFY_PORTS
from internal_lora_upscale_worker import (
    DEFAULT_STRIDE,
    DEFAULT_TARGET_MP,
    MAX_TARGET_MP,
    MIN_TARGET_MP,
    compute_target_dimensions,
    needs_upscale,
)
from runtime_temp import runtime_temp_root

PREFERRED_UPSCALE_MODELS = ("2x-AnimeSharpV4_Fast_RCAN_PU.safetensors",)
UPSCALE_MODEL_EXTENSIONS = {".safetensors", ".pth", ".pt", ".ckpt", ".sft", ".bin"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_RECORDED_ERRORS = 20
WORKER_SCRIPT = Path(__file__).resolve().parent / "internal_lora_upscale_worker.py"

__all__ = [
    "DEFAULT_STRIDE",
    "DEFAULT_TARGET_MP",
    "MAX_TARGET_MP",
    "MIN_TARGET_MP",
    "InternalLoraUpscaleManager",
    "comfy_python_path",
    "compute_target_dimensions",
    "discover_upscale_models",
    "needs_upscale",
    "register_internal_lora_upscale",
    "resolve_upscale_targets",
    "upscale_options",
    "validate_target_mp",
]


def validate_target_mp(raw: Any) -> float:
    """Validate target megapixel value from API payload."""
    if isinstance(raw, bool):
        raise ValueError("타겟 스케일링 사이즈(MP)는 숫자로 입력하세요.")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("타겟 스케일링 사이즈(MP)는 숫자로 입력하세요.") from exc
    if not math.isfinite(value) or value < MIN_TARGET_MP or value > MAX_TARGET_MP:
        raise ValueError(
            f"타겟 스케일링 사이즈는 {MIN_TARGET_MP:g} MP 이상 {MAX_TARGET_MP:g} MP 이하로 입력하세요."
        )
    return round(value, 3)


def comfy_python_path(project_root: Path = SOURCE_DIR) -> Path:
    return uv_python_path(data_root(project_root) / "comfy" / ".venv")


def discover_upscale_models(project_root: Path = SOURCE_DIR) -> list[dict[str, Any]]:
    """List installed upscale models inside ``data/comfy/models/upscale_models``."""
    models_root = data_root(project_root) / "comfy" / "models" / "upscale_models"
    if not models_root.is_dir():
        return []
    resolved_root = models_root.resolve()
    preferred = {name.lower(): idx for idx, name in enumerate(PREFERRED_UPSCALE_MODELS)}
    found: list[dict[str, Any]] = []
    for directory, children, filenames in os.walk(models_root, followlinks=False):
        current = Path(directory)
        children[:] = sorted(name for name in children if not name.startswith("."))
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            path = current / name
            if path.suffix.lower() not in UPSCALE_MODEL_EXTENSIONS:
                continue
            try:
                resolved = path.resolve()
                if not resolved.is_relative_to(resolved_root) or not path.is_file():
                    continue
                size = path.stat().st_size
            except OSError:
                continue
            if size <= 0:
                continue
            rel = path.relative_to(models_root).as_posix()
            found.append({"id": rel, "name": path.name, "size": size, "_path": resolved})
    found.sort(key=lambda item: (preferred.get(item["name"].lower(), len(preferred)), item["id"].lower()))
    return found


def upscale_options(project_root: Path = SOURCE_DIR) -> dict[str, Any]:
    python_ready = comfy_python_path(project_root).is_file()
    models = discover_upscale_models(project_root)
    public_models = [
        {"id": item["id"], "name": item["name"], "size": item["size"]}
        for item in models
    ]
    blocker = ""
    if not python_ready:
        blocker = "ComfyUI 실행 환경(Python)이 설치되지 않았습니다. 초기 설치를 먼저 완료하세요."
    elif not public_models:
        blocker = "업스케일 모델이 없습니다. data/comfy/models/upscale_models 폴더에 업스케일 모델을 설치하세요."
    return {
        "success": True,
        "python_ready": python_ready,
        "default_target_mp": DEFAULT_TARGET_MP,
        "min_target_mp": MIN_TARGET_MP,
        "max_target_mp": MAX_TARGET_MP,
        "default_model": public_models[0]["id"] if public_models else "",
        "models": public_models,
        "blocker": blocker,
    }


def _ensure_single_filename(name: Any) -> str:
    if not isinstance(name, str):
        raise ValueError("파일 이름이 올바르지 않습니다.")
    cleaned = name.strip()
    if (
        not cleaned
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or cleaned in {".", ".."}
    ):
        raise ValueError(f"허용되지 않는 파일 이름입니다: {cleaned!r}")
    return cleaned


def _dedupe_filenames(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    seen: set[str] = set()
    result: list[str] = []
    for entry in raw:
        filename = _ensure_single_filename(entry)
        if filename not in seen:
            seen.add(filename)
            result.append(filename)
    return result


def _validate_image_path(path_str: str | None, *, allowed_dir: Path | None = None, label: str = "") -> Path:
    if not path_str:
        raise ValueError(f"이미지 파일을 찾을 수 없습니다: {label}")
    resolved = Path(path_str).resolve()
    if allowed_dir is not None:
        resolved_dir = allowed_dir.resolve()
        if resolved == resolved_dir or not resolved.is_relative_to(resolved_dir):
            raise ValueError(f"허용된 폴더 범위를 벗어난 이미지입니다: {label}")
    if not resolved.is_file():
        raise ValueError(f"이미지 파일을 찾을 수 없습니다: {label}")
    if resolved.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(f"지원하지 않는 이미지 형식입니다: {label}")
    return resolved


def resolve_upscale_targets(body: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    """Resolve requested images across ``asset``, ``style``, and ``bot`` using existing mode helpers."""
    category = str(body.get("category") or "").strip()
    items: list[dict[str, str]] = []
    seen_paths: set[Path] = set()

    if category == "asset":
        from modes import lora_mode

        character = str(body.get("character") or "").strip()
        entry = str(body.get("entry") or "").strip()
        test = bool(body.get("test", False))
        if not character or not entry:
            raise ValueError("에셋 캐릭터와 프로젝트 이름을 확인하세요.")
        filenames = _dedupe_filenames(body.get("filenames"))
        if not filenames:
            raise ValueError("업스케일할 이미지를 선택하세요.")
        allowed_dir = Path(lora_mode._test_dir(character, entry) if test else lora_mode._training_dir(character, entry))
        resolver = lora_mode.get_test_image_path if test else lora_mode.get_training_image_path
        for filename in filenames:
            resolved = _validate_image_path(resolver(character, entry, filename), allowed_dir=allowed_dir, label=filename)
            if resolved not in seen_paths:
                seen_paths.add(resolved)
                items.append({"path": str(resolved), "filename": filename, "label": filename})
        scope_key = f"asset:{character}:{entry}:{'test' if test else 'train'}"
        return scope_key, items

    if category == "style":
        from modes import style_lora_mode

        project = str(body.get("project") or "").strip()
        test = bool(body.get("test", False))
        if not project:
            raise ValueError("그림체 프로젝트 ID를 확인하세요.")
        filenames = _dedupe_filenames(body.get("filenames"))
        if not filenames:
            raise ValueError("업스케일할 이미지를 선택하세요.")
        detail = style_lora_mode.get_project_detail(project, include_prompts=False)
        if not detail.get("success"):
            raise ValueError(detail.get("error") or "프로젝트를 찾을 수 없습니다.")
        registered = set(detail["data"]["test_images" if test else "images"])
        allowed_dir = Path(style_lora_mode._project_dir(project))
        for filename in filenames:
            if filename not in registered:
                raise ValueError(f"프로젝트 목록에 없는 이미지입니다: {filename}")
            resolved = _validate_image_path(
                style_lora_mode.get_image_path(project, filename),
                allowed_dir=allowed_dir,
                label=filename,
            )
            if resolved not in seen_paths:
                seen_paths.add(resolved)
                items.append({"path": str(resolved), "filename": filename, "label": filename})
        scope_key = f"style:{project}:{'test' if test else 'train'}"
        return scope_key, items

    if category == "bot":
        from modes import bot_lora_mode

        bot = str(body.get("bot") or "").strip()
        project = str(body.get("project") or "").strip()
        if not bot or not project:
            raise ValueError("봇 이름과 프로젝트 이름을 확인하세요.")

        raw_targets: list[dict[str, Any]] = []
        if isinstance(body.get("targets"), list):
            for row in body["targets"]:
                if isinstance(row, dict):
                    raw_targets.append(row)
        else:
            character = str(body.get("character") or "").strip()
            visual_card_id = str(body.get("visual_card_id") or "").strip()
            test = bool(body.get("test", False))
            shared = bool(body.get("shared", False))
            for filename in _dedupe_filenames(body.get("filenames")):
                raw_targets.append(
                    {
                        "character": character,
                        "visual_card_id": visual_card_id,
                        "filename": filename,
                        "test": test,
                        "shared": shared,
                    }
                )

        if not raw_targets:
            raise ValueError("업스케일할 이미지를 선택하세요.")

        for target in raw_targets:
            filename = _ensure_single_filename(target.get("filename"))
            test = bool(target.get("test", False))
            shared = bool(target.get("shared", False))
            character = str(target.get("character") or "").strip()
            visual_card_id = str(target.get("visual_card_id") or "").strip()
            if test and shared:
                allowed_dir = Path(bot_lora_mode._bot_test_dir(bot, project))
                path_str = bot_lora_mode.get_bot_test_image_path(bot, project, filename)
                label = filename
            elif test:
                if not character:
                    raise ValueError("봇 캐릭터 이름을 확인하세요.")
                allowed_dir = Path(bot_lora_mode._bot_char_test_dir(bot, project, character, visual_card_id))
                path_str = bot_lora_mode.get_bot_char_test_image_path(
                    bot, project, character, filename, visual_card_id
                )
                label = f"{character} / {filename}"
            else:
                if not character:
                    raise ValueError("봇 캐릭터 이름을 확인하세요.")
                allowed_dir = Path(bot_lora_mode._bot_project_training_dir(bot, project, character, visual_card_id))
                path_str = bot_lora_mode.get_bot_training_image_path(
                    bot, project, character, filename, visual_card_id
                )
                label = f"{character} / {filename}"
            resolved = _validate_image_path(path_str, allowed_dir=allowed_dir, label=label)
            if resolved not in seen_paths:
                seen_paths.add(resolved)
                items.append({"path": str(resolved), "filename": filename, "label": label})

        if not items:
            raise ValueError("업스케일할 유효한 이미지가 없습니다.")
        scope_key = f"bot:{bot}:{project}"
        return scope_key, items

    raise ValueError(f"지원하지 않는 LoRA 분류입니다: {category!r}")


def _cleanup_temp_files(manifest_path: Path | None, items: list[dict[str, str]], pid: int | None) -> None:
    if manifest_path is not None:
        try:
            manifest_path.unlink(missing_ok=True)
        except OSError:
            pass
    if pid is None:
        return
    token = f".upscale-{pid}.tmp"
    seen_dirs: set[Path] = set()
    for item in items:
        parent = Path(item["path"]).parent
        if parent in seen_dirs or not parent.is_dir():
            continue
        seen_dirs.add(parent)
        try:
            for candidate in parent.iterdir():
                if candidate.name.startswith(".") and token in candidate.name and candidate.is_file():
                    candidate.unlink(missing_ok=True)
        except OSError:
            pass


class InternalLoraUpscaleManager:
    """Single-slot background job manager running the ComfyUI Python upscale worker."""

    def __init__(self, project_root: Path = SOURCE_DIR):
        self.project_root = Path(project_root).resolve()
        self._job: dict[str, Any] | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._task: asyncio.Task[None] | None = None
        self._manifest_path: Path | None = None
        self._cancel_requested = False

    def status(self, scope_key: str = "", job_id: str = "") -> dict[str, Any]:
        job = self._job
        busy_other_scope = bool(
            job is not None
            and job.get("status") == "running"
            and scope_key
            and job.get("scope_key") != scope_key
        )
        if (
            job is None
            or (scope_key and job.get("scope_key") != scope_key)
            or (job_id and job.get("id") != job_id)
        ):
            return {
                "success": True,
                "status": "idle",
                "stage": "",
                "total": 0,
                "done": 0,
                "upscaled": 0,
                "skipped": 0,
                "failed": 0,
                "busy_other_scope": busy_other_scope,
            }
        return {"success": True, **dict(job), "busy_other_scope": False}

    def start(self, body: dict[str, Any], comfy_urls: list[str]) -> dict[str, Any]:
        if self._job is not None and self._job.get("status") == "running":
            raise RuntimeError("이미 업스케일링 작업이 실행 중입니다. 완료 또는 중단 후 다시 시도하세요.")

        target_mp = validate_target_mp(body.get("target_mp", DEFAULT_TARGET_MP))
        python_exe = comfy_python_path(self.project_root)
        if not python_exe.is_file():
            raise ValueError("ComfyUI 실행 환경(Python)이 설치되지 않았습니다. 초기 설치를 먼저 완료하세요.")

        models = discover_upscale_models(self.project_root)
        if not models:
            raise ValueError("업스케일 모델이 없습니다. data/comfy/models/upscale_models 폴더에 업스케일 모델을 설치하세요.")

        requested_model = str(body.get("model_id") or "").strip()
        if requested_model:
            model_entry = next((item for item in models if item["id"] == requested_model), None)
            if model_entry is None:
                raise ValueError("선택한 업스케일 모델을 찾을 수 없습니다. 목록을 다시 확인하세요.")
        else:
            model_entry = models[0]

        scope_key, items = resolve_upscale_targets(body)
        if not items:
            raise ValueError("업스케일할 이미지가 없습니다.")

        manifest_dir = runtime_temp_root() / "internal_lora_upscale"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        job_id = f"upscale_{uuid.uuid4().hex[:8]}"
        manifest_path = manifest_dir / f"{job_id}.json"
        manifest_payload = {
            "model_path": str(model_entry["_path"]),
            "target_mp": target_mp,
            "stride": DEFAULT_STRIDE,
            "tile": 512,
            "overlap": 32,
            "comfy_urls": comfy_urls,
            "quiet_seconds": 4.0,
            "items": items,
        }
        manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        self._cancel_requested = False
        self._manifest_path = manifest_path
        self._job = {
            "id": job_id,
            "scope_key": scope_key,
            "status": "running",
            "stage": "starting",
            "total": len(items),
            "done": 0,
            "upscaled": 0,
            "skipped": 0,
            "failed": 0,
            "target_mp": target_mp,
            "model_id": model_entry["id"],
            "current_filename": "",
            "last_item": None,
            "errors": [],
            "error": None,
        }
        self._task = asyncio.create_task(self._run_worker(python_exe, manifest_path, items))
        return {"success": True, "job_id": job_id, **self.status(scope_key, job_id)}

    async def _run_worker(
        self,
        python_exe: Path,
        manifest_path: Path,
        items: list[dict[str, str]],
    ) -> None:
        job = self._job
        assert job is not None
        process: asyncio.subprocess.Process | None = None
        worker_pid: int | None = None
        stderr_tail: list[str] = []
        worker_error = ""
        try:
            env = {
                **os.environ,
                "PYTHONUTF8": "1",
                "PYTHONIOENCODING": "utf-8",
                "PYTHONUNBUFFERED": "1",
            }
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            process = await asyncio.create_subprocess_exec(
                str(python_exe),
                str(WORKER_SCRIPT),
                "--manifest",
                str(manifest_path),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(WORKER_SCRIPT.parent),
                env=env,
                creationflags=creationflags,
            )
            self._process = process
            worker_pid = process.pid

            async def drain_stderr() -> None:
                assert process is not None and process.stderr is not None
                while True:
                    raw_line = await process.stderr.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if line:
                        stderr_tail.append(line)
                        if len(stderr_tail) > 20:
                            del stderr_tail[0]

            stderr_task = asyncio.create_task(drain_stderr())
            assert process.stdout is not None
            while True:
                raw_line = await process.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                kind = event.get("event")
                if kind == "start":
                    job["stage"] = "running"
                elif kind == "yielding":
                    job["stage"] = "yielding"
                    job["current_filename"] = str(event.get("filename") or "")
                elif kind == "progress":
                    job["stage"] = "running"
                    job["done"] = int(event.get("done", job["done"]))
                    filename = str(event.get("filename") or "")
                    action = str(event.get("action") or "")
                    job["current_filename"] = filename
                    if action == "upscaled":
                        job["upscaled"] = int(job["upscaled"]) + 1
                    elif action == "skipped":
                        job["skipped"] = int(job["skipped"]) + 1
                    elif action == "failed":
                        job["failed"] = int(job["failed"]) + 1
                        err_msg = str(event.get("error") or "업스케일 실패")
                        if len(job["errors"]) < MAX_RECORDED_ERRORS:
                            job["errors"].append(f"{filename}: {err_msg}")
                    job["last_item"] = {
                        "filename": filename,
                        "action": action,
                        "before": event.get("before"),
                        "after": event.get("after"),
                    }
                elif kind == "done":
                    job["done"] = int(event.get("total", job["total"]))
                    job["upscaled"] = int(event.get("upscaled", job["upscaled"]))
                    job["skipped"] = int(event.get("skipped", job["skipped"]))
                    job["failed"] = int(event.get("failed", job["failed"]))
                elif kind == "error":
                    worker_error = str(event.get("error") or "알 수 없는 오류")

            exit_code = await process.wait()
            await stderr_task

            if self._cancel_requested:
                job["status"] = "cancelled"
                job["stage"] = "cancelled"
                job["error"] = "사용자가 중단했습니다."
            elif exit_code == 0 and not worker_error:
                job["status"] = "done"
                job["stage"] = "done"
            else:
                detail = worker_error or (stderr_tail[-1] if stderr_tail else f"종료 코드 {exit_code}")
                job["status"] = "error"
                job["stage"] = "error"
                job["error"] = f"업스케일링에 실패했습니다: {detail}"
        except asyncio.CancelledError:
            job["status"] = "cancelled"
            job["stage"] = "cancelled"
            job["error"] = "사용자가 중단했습니다."
            raise
        except Exception as exc:
            traceback.print_exc()
            if self._cancel_requested:
                job["status"] = "cancelled"
                job["stage"] = "cancelled"
                job["error"] = "사용자가 중단했습니다."
            else:
                job["status"] = "error"
                job["stage"] = "error"
                job["error"] = f"업스케일링 실행에 실패했습니다: {type(exc).__name__}: {exc}"
        finally:
            self._process = None
            self._manifest_path = None
            _cleanup_temp_files(manifest_path, items, worker_pid)

    async def cancel(self, scope_key: str = "", job_id: str = "") -> dict[str, Any]:
        job = self._job
        if (
            job is None
            or job.get("status") != "running"
            or (scope_key and job.get("scope_key") != scope_key)
            or (job_id and job.get("id") != job_id)
        ):
            return self.status(scope_key, job_id)
        self._cancel_requested = True
        job["stage"] = "cancelling"
        process = self._process
        if process is not None and process.returncode is None:
            try:
                process.terminate()
                await asyncio.wait_for(process.wait(), timeout=3.0)
            except (ProcessLookupError, OSError):
                pass
            except asyncio.TimeoutError:
                try:
                    process.kill()
                except (ProcessLookupError, OSError):
                    pass
        if self._task is not None and not self._task.done():
            try:
                await asyncio.wait_for(asyncio.shield(self._task), timeout=2.0)
            except asyncio.TimeoutError:
                pass
        return self.status(scope_key, job_id)

    async def shutdown(self) -> None:
        if self._job is not None and self._job.get("status") == "running":
            await self.cancel()
        elif self._manifest_path is not None:
            _cleanup_temp_files(self._manifest_path, [], None)
            self._manifest_path = None


def _local_comfy_urls(server: Any) -> list[str]:
    cfg = getattr(server, "app_config", None) or {}
    ports: list[int] = []
    for instance_id, key in COMFY_PORT_CONFIG_KEYS.items():
        raw = cfg.get(key)
        try:
            port = int(raw) if raw is not None else int(DEFAULT_COMFY_PORTS[instance_id])
        except (TypeError, ValueError):
            continue
        if port > 0 and port not in ports:
            ports.append(port)
    if not ports:
        ports.append(int(DEFAULT_COMFY_PORTS[1]))
    return [f"http://127.0.0.1:{port}" for port in ports]


def register_internal_lora_upscale(server: Any) -> InternalLoraUpscaleManager:
    manager = InternalLoraUpscaleManager(SOURCE_DIR)
    headers = {"Cache-Control": "no-store"}

    async def handle_options(_request: web.Request) -> web.Response:
        return web.json_response(upscale_options(manager.project_root), headers=headers)

    async def handle_start(request: web.Request) -> web.Response:
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("요청 형식이 올바르지 않습니다.")
            result = manager.start(body, _local_comfy_urls(server))
            return web.json_response(result, headers=headers)
        except ValueError as exc:
            return web.json_response({"success": False, "error": str(exc)}, status=400, headers=headers)
        except RuntimeError as exc:
            return web.json_response({"success": False, "error": str(exc)}, status=409, headers=headers)
        except Exception as exc:
            traceback.print_exc()
            return web.json_response(
                {"success": False, "error": f"업스케일링 작업을 시작하지 못했습니다: {exc}"},
                status=500,
                headers=headers,
            )

    async def handle_status(request: web.Request) -> web.Response:
        scope_key = str(request.query.get("scope_key") or "").strip()
        job_id = str(request.query.get("job_id") or "").strip()
        return web.json_response(manager.status(scope_key, job_id), headers=headers)

    async def handle_cancel(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        scope_key = str(body.get("scope_key") or "").strip()
        job_id = str(body.get("job_id") or "").strip()
        result = await manager.cancel(scope_key, job_id)
        return web.json_response(result, headers=headers)

    async def on_shutdown(_app: web.Application) -> None:
        await manager.shutdown()

    server.app.router.add_get("/api/internal-lora/upscale/options", handle_options)
    server.app.router.add_post("/api/internal-lora/upscale/start", handle_start)
    server.app.router.add_get("/api/internal-lora/upscale/status", handle_status)
    server.app.router.add_post("/api/internal-lora/upscale/cancel", handle_cancel)
    server.app.on_shutdown.append(on_shutdown)
    return manager
