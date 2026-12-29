# /// script
# requires-python = ">=3.12.11,<3.13"
# dependencies = [
#   "aiohttp", "httpx", "pydantic", "pillow", "pillow-avif-plugin", "numpy",
#   "packaging", "argon2-cffi", "cryptography", "google-auth", "requests",
#   "psutil", "piexif", "pyyaml", "modal>=1.5.3,<2", "paramiko",
#   "onnxruntime", "huggingface-hub", "opencv-python-headless",
#   "rapidocr>=3.9.0", "fonttools",
# ]
# ///
"""Run the existing illustration and LoRA handlers on a shared local queue."""
from __future__ import annotations

import argparse
import asyncio
import os
import secrets

# Must be set before importing aiohttp: aiohttp.web_fileresponse.NOSENDFILE is
# evaluated at import time, and Python 3.12's BaseEventLoop._sendfile_fallback
# on Windows SelectorEventLoop reuses a single 16KB bytearray across queued
# transport.write(memoryview) calls, corrupting large FileResponse downloads.
os.environ.setdefault("AIOHTTP_NOSENDFILE", "1")

from aiohttp import web
from json_store import json_file_signature
from illustration_model_presets import IllustrationModelPresets

from settings_internal_lora import allowed_path
from settings_illustration import allowed_illustration_path, register_illustration_config
from settings_assets import allowed_asset_path, register_asset_runtime
from settings_bg_assets import allowed_bg_asset_path, register_bg_asset_runtime
from settings_modal import allowed_modal_path, register_modal_config
from settings_illustration_prepare import register_data_preparation
from comfy_runtime import request_comfy_memory_cleanup
from external_connection import allowed_external_path, allowed_external_control, register_external_connection_control


CONFIG_KEYS = (
    "lora_load_path", "bot_lora_load_path", "style_lora_load_path",
    "lora_training_workflow_source_paths", "style_lora_training_workflow_source_paths",
    "tag_analysis_workflow_source_path",
    "use_builtin_tagger", "comfy_input_dir",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    token = os.environ.pop("SOYA_INTERNAL_LORA_TOKEN", "")
    if not token:
        parser.error("This worker must be launched by the settings server.")

    import server

    model_presets = IllustrationModelPresets(server.CONFIG_FILE)
    config_paths = (server.CONFIG_FILE, model_presets.path, model_presets.builtin_file,
                    model_presets.emotion_path, model_presets.emotion_builtin_file)
    config_signature = None

    def refresh_config():
        nonlocal config_signature
        # Polling and image-list requests must not rebuild every generation setting.
        # Other pages and processes still take effect on the next changed-file read.
        signature = tuple(json_file_signature(path) for path in config_paths)
        if signature == config_signature:
            return
        value = server.load_config()
        if value != server.app_config:
            from comfy_runtime import DEFAULT_COMFY_PORTS
            server.app_config = value
            server.REAL_COMFY_PORT = int(value.get("comfyui_port", DEFAULT_COMFY_PORTS[1]))
            server.REAL_COMFY_ILLUST_PORT = value.get("comfyui_port_illustration")
            server.asset_tool.workflow_source_path = value["tag_analysis_workflow_source_path"]
            server.llm_service.update_config({key: value.get(key, default)
                for key, default in server.llm_service.get_config().items() if key in server.DEFAULT_CONFIG})
        # A migration or another process may replace a file during the load.
        if signature == tuple(json_file_signature(path) for path in config_paths):
            config_signature = signature

    @web.middleware
    async def internal_only(request, handler):
        if not secrets.compare_digest(request.headers.get("X-Internal-Lora", ""), token):
            raise web.HTTPForbidden()
        illustration = allowed_illustration_path(request.path, request.method)
        asset = allowed_asset_path(request.path, request.method)
        bg_asset = allowed_bg_asset_path(request.path, request.method)
        modal_api = allowed_modal_path(request.path, request.method)
        external = allowed_external_path(request.path, request.method)
        control = allowed_external_control(request.path, request.method)
        if not allowed_path(request.path) and not illustration and not asset and not bg_asset and not modal_api and not external and not control:
            raise web.HTTPNotFound()
        # Image storage uses only the scoped bot directory and preflight data.
        # Avoid reloading generation settings and API keys for every image.
        image_storage = request.path in {"/api/bot_mode/upload", "/api/bot_mode/upload_preflight"}
        bridge_llm_traffic = request.path.startswith((
            "/api/illustration_context/bridge/llm/",
            "/api/internal/risu_llm_bridge/",
        ))
        if (
            not image_storage
            and not bridge_llm_traffic
            and (
                request.method == "POST"
                or illustration
                or asset
                or bg_asset
                or external
                or (modal_api and request.path in {"/api/modal/config", "/api/modal/status", "/api/modal/install"})
            )
        ):
            refresh_config()
        if request.method == "POST" and not image_storage and not bridge_llm_traffic:
            server._load_llm_keys_into_config()
            if illustration or external:
                server._load_chansub_key()
        from importlib import import_module
        bot_mode_module = import_module("modes.bot_mode")
        scope_token = bot_mode_module.set_bot_scope(
            "emotion" if request.query.get("scope") == "emotion" else "illust"
        )
        try:
            return await handler(request)
        finally:
            bot_mode_module.reset_bot_scope(scope_token)

    async def status(request):
        return web.json_response({"ready": True})

    async def config(request):
        value = server.load_config()
        if request.method == "POST":
            body = await request.json()
            if not isinstance(body, dict) or set(body) - set(CONFIG_KEYS):
                raise web.HTTPBadRequest(text="Unsupported LoRA setting")
            for key, item in body.items():
                if key.endswith("source_paths"):
                    if not isinstance(item, dict) or set(item) - {"anima", "sdxl", "moss"} or not all(isinstance(v, str) for v in item.values()):
                        raise web.HTTPBadRequest(text="Invalid workflow paths")
                elif key == "use_builtin_tagger":
                    if not isinstance(item, bool):
                        raise web.HTTPBadRequest(text="Invalid tagger setting")
                elif not isinstance(item, str):
                    raise web.HTTPBadRequest(text="Invalid LoRA path")
            if body:
                response = await server.handle_api_config(request)
                if response.status >= 400:
                    return response
                value = server.app_config
        return web.json_response({"success": True, "data": {key: value.get(key, server.DEFAULT_CONFIG.get(key, "")) for key in CONFIG_KEYS}})

    async def startup(app):
        server._main_event_loop = asyncio.get_running_loop()
        server.init_queue_manager()
        server.llm_service.update_config({key: server.app_config.get(key, default)
            for key, default in server.llm_service.get_config().items() if key in server.DEFAULT_CONFIG})
        server._load_llm_keys_into_config()
        server._load_chansub_key()

    async def cleanup_preparation_memory(stage_key):
        task_key = {
            "tag_analysis": "tag_analysis",
            "face_tag_analysis": "tag_analysis",
            "data_patch": "utility_debug",
        }.get(stage_key)
        if task_key:
            if server.effective_execution_target(task_key) in server.REMOTE_COMFY_TARGETS:
                return
            instance_id, port = server.resolve_comfy_instance(task_key)
        else:
            # Local LLM workflows use Comfy #1; reuse the button's cleanup call.
            instance_id, port = 1, server.REAL_COMFY_PORT
        await request_comfy_memory_cleanup(instance_id=instance_id, port=port)

    async def preview(request):
        from modes import lora_mode, bot_lora_mode
        category = request.query.get("category")
        character = request.query.get("character", "")
        entry = request.query.get("entry", "")
        if category == "asset":
            info = next((e for e in lora_mode.list_lora_entries(character) if e["name"] == entry), None)
            if info is None:
                return web.json_response({"success": False, "error": "프로젝트를 찾을 수 없습니다."}, status=404)
            cfg = info.get("training_config", {})
            images = lora_mode.list_training_images(character, entry)
            tests = lora_mode.list_test_images(character, entry)
            trigger = info.get("trigger", "")
            save_path = lora_mode.training_save_path(character, entry)
        elif category == "bot":
            bot, project = request.query.get("bot", ""), request.query.get("project", "")
            card = request.query.get("visual_card_id", "")
            detail = bot_lora_mode.get_project_data(bot, project)
            if not detail.get("success"):
                return web.json_response(detail, status=400)
            unit = next((c for c in detail["characters"] if c["name"] == character and c["visual_card_id"] == card), None)
            if unit is None:
                return web.json_response({"success": False, "error": "캐릭터 카드를 선택하세요."}, status=400)
            cfg = detail["training_config"]
            images = unit["training_images"]
            tests = unit["char_test_images"] or detail["test_images"]
            trigger = unit["trigger"]
            save_path = bot_lora_mode.training_save_path(bot, project, character, card, cfg)
        else:
            raise web.HTTPBadRequest()
        from lora_training_steps import prepare_training_images
        images, step, total_steps = prepare_training_images(images, cfg)
        args = (images, trigger, cfg.get("profile", "anima"), step,
                cfg.get("il_rate", .0005), cfg.get("save_per_step", 50), cfg.get("multi_img_folder_name", "soya_lora"))
        kwargs = dict(lora_save_path=save_path, gen_w=cfg.get("gen_w", 1024), gen_h=cfg.get("gen_h", 1024),
                      upscale=cfg.get("upscale", False), resolution=cfg.get("resolution", 1024),
                      test_images=tests, save_after=cfg.get("save_after", 0), dim=cfg.get("dim", 32), alpha=cfg.get("alpha", 16), total_steps=total_steps)
        return web.json_response({"success": True, "positive": server._build_lora_training_text(*args, field="positive", **kwargs),
                                  "negative": server._build_lora_training_text(*args, field="negative", **kwargs)})

    server.app.middlewares.insert(0, internal_only)
    server.app.on_startup.clear()
    server.app.on_startup.append(startup)
    register_illustration_config(server)
    register_asset_runtime(server)
    register_bg_asset_runtime(server)
    register_modal_config(server)
    register_data_preparation(server, memory_cleanup=cleanup_preparation_memory)
    from settings_illustration_regeneration import (
        register_character_image_regeneration,
        register_emotion_bulk_generation,
        register_emotion_image_regeneration,
        register_emotion_outfit_regeneration,
        register_emotion_profile_outfit_generation,
    )
    register_character_image_regeneration(server)
    from settings_illustration_lore_npcs import register_lore_npcs
    register_lore_npcs(server)
    register_emotion_outfit_regeneration(server)
    register_emotion_image_regeneration(server)
    register_emotion_bulk_generation(server)
    register_emotion_profile_outfit_generation(server)
    register_external_connection_control(server)
    from nai_compat import register_nai_compat_routes
    register_nai_compat_routes(server)
    from internal_lora_export import register_internal_lora_export
    register_internal_lora_export(server)
    from internal_lora_upscale import register_internal_lora_upscale
    register_internal_lora_upscale(server)
    server.app.router.add_get("/api/internal-lora/status", status)
    server.app.router.add_get("/api/internal-lora/config", config)
    server.app.router.add_post("/api/internal-lora/config", config)
    server.app.router.add_get("/api/internal-lora/preview", preview)
    web.run_app(server.app, host="127.0.0.1", port=args.port, access_log=None)


if __name__ == "__main__":
    main()
