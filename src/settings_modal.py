"""Local settings gateway for Modal execution management and Comfy task allocation."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Mapping

import aiohttp
from aiohttp import web

from comfy_allocation import (
    COMFY_TASK_DEFINITIONS,
    DEFAULT_COMFY_TASK_ALLOCATIONS,
    MODAL_SUPPORTED_COMFY_TASK_KEYS,
    VIDEO_ENGINE_SUPPORTED_COMFY_TASK_KEYS,
    normalize_comfy_task_allocations,
    normalize_comfy_task_modal_parallel,
)
from configuration import config_path, read_config
from modal_backend.settings import ModalSettings, normalize_modal_model_source


API_PREFIX = "/api/setting/modal"

MODAL_CONFIG_KEYS: tuple[str, ...] = (
    "modal_enabled",
    "modal_lora_enabled",
    "modal_profile",
    "modal_environment",
    "modal_deployment_name",
    "modal_gpu",
    "modal_worker_gpu",
    "modal_web_gpu",
    "modal_vram_mode",
    "modal_model_source",
    "modal_max_concurrency",
    "modal_monthly_credit_usd",
    "modal_scaledown_window_seconds",
    "modal_status_refresh_seconds",
    "modal_container_start_max_retries",
    "modal_web_fast",
    "comfy_task_allocations",
    "comfy_task_modal_parallel",
)

_ALLOWED_GET_PATHS = frozenset(
    {
        "/api/modal/config",
        "/api/modal/status",
        "/api/modal/worker-status",
        "/api/modal/workflows",
        "/api/modal/workflows/remote",
        "/api/modal/loras",
        "/api/modal/loras/operation",
        "/api/modal/custom-nodes",
        "/api/modal/models",
        "/api/modal/billing",
        "/api/modal/web-url",
        "/api/modal/runtime/logs",
    }
)

_ALLOWED_POST_PATHS = frozenset(
    {
        "/api/modal/config",
        "/api/modal/connect",
        "/api/modal/connect/cancel",
        "/api/modal/disconnect",
        "/api/modal/loras/operation",
        "/api/modal/redeploy",
        "/api/modal/custom-nodes/sync",
        "/api/modal/models/cleanup",
        "/api/modal/install",
        "/api/modal/autoscaler",
        "/api/modal/probe",
        "/api/modal/web/start",
        "/api/modal/web/stop",
    }
)


def allowed_modal_path(path: str, method: str) -> bool:
    if method == "GET":
        return path in _ALLOWED_GET_PATHS
    if method == "POST":
        return path in _ALLOWED_POST_PATHS
    return False


def _task_definitions_payload() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for key, label, description in COMFY_TASK_DEFINITIONS:
        if key == "instance_lora":
            display_label = "그림체 LoRA"
            display_description = "그림체 LoRA 분석 및 학습"
        else:
            display_label = label
            display_description = description
        tasks.append(
            {
                "key": key,
                "label": display_label,
                "description": display_description,
                "modal_supported": key in MODAL_SUPPORTED_COMFY_TASK_KEYS,
                "video_engine_supported": key in VIDEO_ENGINE_SUPPORTED_COMFY_TASK_KEYS,
                "local_instances": [1, 2, 3],
                "default_instance": DEFAULT_COMFY_TASK_ALLOCATIONS[key],
            }
        )
    return tasks


def _modal_config_snapshot(cfg: Mapping[str, Any]) -> dict[str, Any]:
    modal_settings = ModalSettings.from_mapping(cfg)
    allocations = normalize_comfy_task_allocations(
        cfg.get("comfy_task_allocations"),
        legacy_illustration_port=cfg.get("comfyui_port_illustration"),
    )
    modal_parallel = normalize_comfy_task_modal_parallel(
        cfg.get("comfy_task_modal_parallel"),
        allocations=allocations,
    )
    return {
        "settings": modal_settings.public_dict(),
        "comfy_task_allocations": allocations,
        "comfy_task_modal_parallel": modal_parallel,
        "tasks": _task_definitions_payload(),
    }


def register_modal_config(server) -> None:
    """Register GET/POST /api/modal/config inside the shared worker app."""

    async def modal_config(request: web.Request) -> web.Response:
        if request.method == "POST":
            try:
                body = await request.json()
            except (ValueError, UnicodeDecodeError):
                return web.json_response({"ok": False, "error": "요청 JSON 형식을 확인하세요."}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"ok": False, "error": "설정 요청은 JSON 객체여야 합니다."}, status=400)
            unsupported = sorted(set(body) - set(MODAL_CONFIG_KEYS))
            if unsupported:
                return web.json_response(
                    {"ok": False, "error": f"지원하지 않는 Modal 설정 키입니다: {', '.join(unsupported)}"},
                    status=400,
                )
            if body:
                response = await server.handle_api_config(request)
                if response.status >= 400:
                    return response
                cfg = server.app_config
            else:
                cfg = server.load_config()
        else:
            cfg = server.load_config()
        try:
            snapshot = _modal_config_snapshot(cfg)
        except (TypeError, ValueError) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return web.json_response({"ok": True, **snapshot})

    server.app.router.add_get("/api/modal/config", modal_config)
    server.app.router.add_post("/api/modal/config", modal_config)


def register_modal_settings(
    app: web.Application,
    project_root: Path,
    internal_lora,
    schema: str,
) -> None:
    """Register local settings routes that proxy Modal runtime APIs to the worker."""
    cfg_path = config_path(project_root)

    def guard(request: web.Request) -> web.Response | None:
        if request.headers.get("X-Comfy-Settings") != "1":
            raise web.HTTPForbidden()
        if request.headers.get("X-Comfy-Settings-Schema") != schema:
            return web.json_response({"error": "설정 화면을 새로고침해 주세요."}, status=409)
        return None

    async def summary(request: web.Request) -> web.Response:
        blocked = guard(request)
        if blocked is not None:
            return blocked
        headers = {"Cache-Control": "no-store"}
        if not internal_lora.is_ready():
            try:
                cfg = await asyncio.to_thread(read_config, cfg_path)
            except (OSError, ValueError):
                cfg = {}
            enabled = cfg.get("modal_enabled") is True
            if not enabled:
                return web.json_response(
                    {
                        "ok": True,
                        "enabled": False,
                        "lora_enabled": False,
                        "connected": False,
                        "model_source": normalize_modal_model_source(cfg.get("modal_model_source")),
                        "install": {"state": "idle", "logs": []},
                        "deployment": {"state": "idle", "logs": []},
                    },
                    headers=headers,
                )
        try:
            await internal_lora.start()
            assert internal_lora.session is not None
            async with internal_lora.session.get(
                internal_lora.url + "/api/modal/status",
                headers={"X-Internal-Lora": internal_lora.token},
                timeout=aiohttp.ClientTimeout(total=60),
            ) as response:
                data = await response.json()
                if response.status >= 400 or not isinstance(data, dict):
                    error = data.get("error") if isinstance(data, dict) else ""
                    return web.json_response(
                        {"ok": False, "error": error or "Modal 상태를 조회하지 못했습니다."},
                        status=response.status if response.status >= 400 else 502,
                        headers=headers,
                    )
        except (RuntimeError, OSError, aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            return web.json_response(
                {"ok": False, "error": str(exc) or "작업 서버에 연결할 수 없습니다."},
                status=503,
                headers=headers,
            )
        settings_data = data.get("settings") if isinstance(data.get("settings"), dict) else {}
        return web.json_response(
            {
                "ok": True,
                "enabled": bool(settings_data.get("enabled")),
                "lora_enabled": bool(settings_data.get("lora_enabled")),
                "connected": bool(data.get("connected")),
                "model_source": normalize_modal_model_source(settings_data.get("model_source")),
                "worker_gpu": str(settings_data.get("worker_gpu") or "L4"),
                "install": data.get("install") or {"state": "idle", "logs": []},
                "deployment": data.get("deployment") or {"state": "idle", "logs": []},
            },
            headers=headers,
        )

    async def gateway(request: web.Request) -> web.StreamResponse:
        blocked = guard(request)
        if blocked is not None:
            return blocked
        return await internal_lora.request(request, modal=True)

    app.router.add_get(API_PREFIX + "/summary", summary)
    app.router.add_route("GET", API_PREFIX + "/{path:.+}", gateway)
    app.router.add_route("POST", API_PREFIX + "/{path:.+}", gateway)
