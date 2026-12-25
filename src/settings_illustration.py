"""Local illustration gateway sharing the existing generation/LoRA worker."""
from __future__ import annotations

import asyncio
import copy
import json
import re
import secrets

import aiohttp

from aiohttp import web

from illustration_image_sizes import llm_image_size_config
from manga_page_sizes import MANGA_PAGE_SIZES

API_PREFIX = "/api/illust"

# Keep the worker's public surface explicit. Never expose /api/config or arbitrary
# server routes (credentials, filesystem actions, and other applications).
READ_PATHS = {
    "bot_mode/lore", "bot_mode/archive", "bot_mode/helper/session",
    "bot_mode/regenerate_image", "bot_mode/regenerate_emotion_outfit", "bot_mode/regenerate_emotion_image",
    "bot_mode/generate_emotion_images", "bot_mode/generate_profile_outfits",
    "backups", "backups/filters", "reschedule", "illustration/config", "asset_mode/tags",
    "illustration_context/bridge/bots", "illustration_context/prompts",
    "illustration_context/toggles", "illustration_context/prompt-structure",
    "illustration_flow", "restore_manual/characters", "queue/status",
    "bot_mode/bots", "bot_mode/distribution", "bot_mode/images", "bot_mode/character_cards",
    "bot_mode/illust_settings", "illustration/generation-presets", "bot_mode/system_prompt", "bot_mode/secondary_settings", "bot_mode/asset_output_instruction", "bot_mode/positive_rules",
    "frontend_ws", "bot_mode/check_patch_files",
    "bot_mode/data_preparation", "bot_mode/patch_settings", "bot_mode/rep_preview", "bot_mode/utility_preview", "bot_mode/tag_filter_profiles",
    "illustration_context/chat-histories", "illustration_context/chat-histories/settings", "illustration_context/chat-histories/by-bot",
    "bot_mode/illust_logs", "bot_mode/lb_extra", "bot_mode/lb_extra_refine_prompt", "bot_mode/auto_face_tag_prompt",
    "bot_mode/emotion_characters", "bot_mode/emotion_profiles", "bot_mode/emotion_outfits",
    "bot_mode/emotion_emotions", "bot_mode/emotion_assets", "bot_mode/emotion_image_prompt",
    "bot_mode/emotion_regeneration_activity",
    "bot_mode/importable_bot_chars", "bot_mode/asset_chars_with_rep", "bot_mode/asset_character_rep_images",
    "bot_mode/word_replacements", "illustration/thinking-connections", "illustration/extra",
    "bot_mode/postprocess_vn", "bot_mode/postprocess_bubble", "bot_mode/postprocess_subtitle", "bot_mode/postprocess_manga_text",
    "postprocess/settings", "postprocess/fonts", "postprocess/face_devices", "illustration/workflow", "illustration/sampling-options", "illustration/presets",
    "illustration/background-presets", "illustration/background-bots", "illustration/background-cards",
    "llm_edit_prompt_template",
    "nai-compat/settings", "nai-compat/generation-presets", "nai-compat/history",
}
WRITE_PATHS = {
    "bot_mode/lore_npcs/analyze", "bot_mode/lore_npcs/create", "illustration/lore_npcs/cancel",
    "bot_mode/lore_npcs/generate", "bot_mode/lore_npcs/register", "bot_mode/lore_npcs/classify_images",
    "bot_mode/character_lore_auto_link",
    "bot_mode/archive",
    "bot_mode/export/preview", "bot_mode/export/prepare",
    "bot_mode/import/inspect", "bot_mode/import/commit", "bot_mode/import/discard",
    "bot_mode/helper/search_cards", "bot_mode/helper/chat", "bot_mode/helper/cancel", "bot_mode/helper/settings",
    "bot_mode/helper/apply", "bot_mode/helper/rollback", "bot_mode/helper/reset",
    "bot_mode/suggest_name_tag",
    "bot_mode/suggest_name_tags_batch",
    "bot_mode/auto_batch",
    "bot_mode/regenerate_image", "bot_mode/regenerate_emotion_outfit", "bot_mode/regenerate_emotion_image",
    "bot_mode/generate_emotion_images", "bot_mode/generate_profile_outfits",
    "illustration/config", "illustration_context/bridge/bots",
    "illustration_context/prompts", "illustration_context/toggles",
    "illustration_context/prompt-structure", "illustration_context/execution-preview",
    "regenerate", "reschedule", "illustration_auto_feedback", "restore_manual_draw", "redraw_recent_sessions", "illustration_flow/cancel",
    "reschedule_with_modified_prompt", "llm_edit_prompt",
    "illustration/prepare",
    "bot_mode/action", "bot_mode/distribution", "bot_mode/upload", "bot_mode/upload_preflight", "bot_mode/delete_image",
    "bot_mode/character_cards", "bot_mode/update_illust_settings", "illustration/generation-presets",
    "bot_mode/character_cards/suggest_metadata", "bot_mode/character_cards/suggest_metadata/cancel", "bot_mode/character_cards/apply_metadata",
    "bot_mode/character_cards/suggest_profile_split", "bot_mode/character_cards/apply_profile_split",
    "bot_mode/system_prompt", "bot_mode/secondary_settings", "bot_mode/asset_output_instruction", "bot_mode/positive_rules",
    "illustration_context/chat-histories/settings", "illustration_context/chat-histories/by-bot", "bot_mode/lb_extra",
    "bot_mode/lb_extra_refine", "bot_mode/lb_extra_refine_prompt",
    "bot_mode/auto_group_prompt", "bot_mode/auto_classify_face_tags", "bot_mode/auto_face_tag_prompt",
    "bot_mode/data_preparation",
    "bot_mode/import_asset_chars", "bot_mode/import_bot_chars",
    "bot_mode/patch_settings", "bot_mode/tag_filter_profile_save", "bot_mode/tag_filter_profile_delete", "bot_mode/tag_filter_preview",
    "bot_mode/word_replacements", "illustration/thinking-check",
    "bot_mode/emotion_profiles", "bot_mode/emotion_outfits", "bot_mode/emotion_emotions",
    "bot_mode/emotion_assets", "bot_mode/emotion_upload",
    "bot_mode/postprocess_vn", "bot_mode/postprocess_bubble", "bot_mode/postprocess_subtitle", "bot_mode/postprocess_manga_text",
    "postprocess/settings", "postprocess/preview", "postprocess/font/upload", "postprocess/font/delete", "illustration/workflow", "illustration/presets",
    "illustration/style-ref/upload", "illustration/style-ref/import",
    "illustration/background-presets", "illustration/background-bots", "illustration/background-cards",
    "llm_edit_prompt_template",
    "nai-compat/settings", "nai-compat/generation-presets", "nai-compat/test-convert", "nai-compat/history/clear",
}
MEDIA_PATTERN = r"/api/(?:backup_(?:image|poster|raw)/[^/]+|bot_mode/image/[^/]+/[^/]+/[^/]+|bot_mode/emotion_image|bot_mode/archive|bot_mode/helper/image|bot_mode/export/download/[A-Za-z0-9_-]+|illustration/background-image|illustration/style-ref/image/[a-f0-9]{24}\.png|nai-compat/history/nai-[a-f0-9]{12}/image)"


def illustration_media_path(path: str) -> bool:
    return bool(re.fullmatch(MEDIA_PATTERN, path))


def allowed_illustration_path(path: str, method: str) -> bool:
    if not path.startswith("/api/"):
        return False
    name = path[5:]
    if name == "bot_mode/system_prompt_presets":
        return method == "DELETE"
    if re.fullmatch(r"illustration_context/chat-histories/[A-Za-z0-9_-]+", name):
        return method in {"GET", "HEAD", "POST", "DELETE"} and (name.rsplit("/", 1)[1] not in {"settings", "by-bot"} or method != "DELETE")
    if method in {"GET", "HEAD"}:
        return name in READ_PATHS or illustration_media_path(path) or bool(
            re.fullmatch(r"(?:backup_prompt/[^/]+|backups/[^/]+/(?:llm_trace|report)|illustration_flow/[A-Za-z0-9_-]+/report|illustration_auto_feedback/[A-Za-z0-9_-]+)", name)
        )
    return method == "POST" and (name in WRITE_PATHS or bool(
        re.fullmatch(r"(?:backup_delete/[^/]+|backups/[^/]+/(?:llm_trace|report)|illustration_flow/[A-Za-z0-9_-]+/report|illustration_auto_feedback/[A-Za-z0-9_-]+/cancel)", name)
    ))


async def illustration_sampling_options(server, task_key="illustration") -> dict:
    """Read the illustration runtime's actual choices, including custom samplers."""
    try:
        port = server.resolve_comfy_port(task_key)
        url = f"http://{server.REAL_COMFY_HOST}:{port}/object_info/KSampler"
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as session:
            async with session.get(url) as response:
                response.raise_for_status()
                info = await response.json()
        required = info["KSampler"]["input"]["required"]
        options = {}
        for field in ("sampler_name", "scheduler"):
            choices = required[field][0]
            if not isinstance(choices, list) or not choices or not all(isinstance(item, str) and item for item in choices):
                raise ValueError("Invalid KSampler choices")
            options[field] = list(dict.fromkeys(choices))
        return {"source": "comfyui", **options}
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError, KeyError, TypeError, IndexError):
        # The UI bundles core choices so editing also works with ComfyUI stopped
        # or an illustration task assigned to an on-demand remote runtime.
        return {"source": "default"}


FORWARDED_EVENTS = frozenset({
    "queue_updated",
    "queue_progress",
    "backup_created",
    "backup_filter_ready",
    "bot_selected_changed",
    "model_presets_changed",
    "illustration_warning",
    "reschedule_changed",
    "reschedule_used",
    "asset_generation_completed",
    "qwen_edit_completed",
    "tag_analysis_progress",
    "nai_compat_activity",
})


def register_illustration(app: web.Application, runtime, schema: str) -> None:
    connections: set[web.WebSocketResponse] = set()
    clients_changed = asyncio.Event()
    relay_task: asyncio.Task | None = None
    shutting_down = False
    last_reschedule: str | None = None
    upstream_events_query = ",".join(sorted(FORWARDED_EVENTS))

    async def broadcast(payload: str) -> None:
        targets = list(connections)
        if not targets:
            return

        async def send_one(socket: web.WebSocketResponse) -> None:
            if socket.closed:
                connections.discard(socket)
                return
            try:
                await asyncio.wait_for(socket.send_str(payload), timeout=5)
            except (ConnectionError, RuntimeError, aiohttp.ClientError, asyncio.TimeoutError):
                connections.discard(socket)
                try:
                    await socket.close()
                except Exception:
                    pass

        await asyncio.gather(*(send_one(socket) for socket in targets), return_exceptions=True)

    async def run_relay() -> None:
        nonlocal last_reschedule
        backoff = 1.0
        while not shutting_down:
            if not connections:
                clients_changed.clear()
                try:
                    await asyncio.wait_for(clients_changed.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    if not connections:
                        last_reschedule = None
                        return
                continue
            upstream = None
            try:
                await runtime.start()
                assert runtime.session is not None
                upstream = await runtime.session.ws_connect(
                    runtime.url + "/api/frontend_ws",
                    params={"events": upstream_events_query},
                    headers={"X-Internal-Lora": runtime.token},
                    heartbeat=30,
                )
                backoff = 1.0
                async for message in upstream:
                    if shutting_down:
                        break
                    if message.type == aiohttp.WSMsgType.TEXT:
                        event = json.loads(message.data)
                        event_type = event.get("type")
                        if event_type == "ping":
                            await upstream.send_json({"type": "pong"})
                        elif event_type in FORWARDED_EVENTS:
                            if event_type == "reschedule_changed":
                                last_reschedule = message.data if (event.get("data") or {}).get("scheduled") else None
                            elif event_type == "reschedule_used":
                                last_reschedule = None
                            if connections:
                                await broadcast(message.data)
                    elif message.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break
            except asyncio.CancelledError:
                raise
            except (RuntimeError, OSError, aiohttp.ClientError, asyncio.TimeoutError, ValueError):
                pass
            finally:
                if upstream is not None and not upstream.closed:
                    try:
                        await upstream.close()
                    except Exception:
                        pass
            if shutting_down or not connections:
                continue
            await asyncio.sleep(backoff)
            backoff = min(backoff * 1.5, 3.0)

    def ensure_relay() -> None:
        nonlocal relay_task
        if shutting_down:
            return
        if relay_task is None or relay_task.done():
            relay_task = asyncio.create_task(run_relay())

    async def events(request: web.Request) -> web.StreamResponse:
        # Browser WebSockets cannot set fetch headers; the app's loopback
        # Host/Origin middleware remains mandatory for this read-only stream.
        if request.query.get("schema") != schema:
            raise web.HTTPConflict(text="삽화 화면을 새로고침해 주세요.")
        try:
            await runtime.start()
        except (RuntimeError, OSError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
            return web.json_response({"error": str(exc)}, status=503)
        socket = web.WebSocketResponse(heartbeat=30)
        await socket.prepare(request)
        connections.add(socket)
        clients_changed.set()
        ensure_relay()
        try:
            if last_reschedule:
                await socket.send_str(last_reschedule)
            async for _ in socket:
                pass
        finally:
            connections.discard(socket)
            clients_changed.set()
            await socket.close()
        return socket

    async def shutdown(_app):
        nonlocal shutting_down
        shutting_down = True
        clients_changed.set()
        if relay_task is not None and not relay_task.done():
            relay_task.cancel()
            await asyncio.gather(relay_task, return_exceptions=True)
        for socket in list(connections):
            await socket.close(code=1001, message=b"Server shutdown")
        connections.clear()

    async def gateway(request: web.Request) -> web.StreamResponse:
        path = "/api/" + request.match_info["path"]
        if path == "/api/frontend_ws" or not allowed_illustration_path(path, request.method):
            raise web.HTTPNotFound()
        if not (request.method == "GET" and illustration_media_path(path)):
            if request.headers.get("X-Comfy-Settings") != "1":
                raise web.HTTPForbidden()
            if request.headers.get("X-Comfy-Settings-Schema") != schema:
                return web.json_response({"error": "삽화 화면을 새로고침해 주세요."}, status=409)
        return await runtime.request(request, illustration=True)

    app.router.add_get(API_PREFIX + "/events", events)
    app.on_shutdown.append(shutdown)
    app.router.add_get(API_PREFIX + "/{path:.+}", gateway)
    app.router.add_post(API_PREFIX + "/{path:.+}", gateway)
    app.router.add_delete(API_PREFIX + "/{path:.+}", gateway)


def register_illustration_config(server, *, model_presets=None, background_preset_builtin_file=None,
                                background_bot_builtin_file=None) -> None:
    """Reuse the normal configuration writer, returning only illustration fields."""
    import workflow_profiles
    from emotion_composition import normalize_composition_settings

    keys = {
        "illustration_workflow_type", "illustration_workflow_source_paths",
        "postprocess_enabled", "chansub_workflow_type", "backup_max_count",
    }

    async def config(request: web.Request) -> web.Response:
        scope = str(request.query.get("scope") or "").strip().lower()
        emotion_scope = scope == "emotion"

        def emotion_values() -> dict:
            return {
                "background_mode": str(server.app_config.get("emotion_background_mode", "manual")),
                "background_world": str(server.app_config.get("emotion_background_world", "")),
                "composition_settings": normalize_composition_settings(server.app_config.get("emotion_composition_settings")),
                "composition_defaults": normalize_composition_settings(),
                "postprocess_enabled": bool(server.app_config.get(
                    "emotion_postprocess_enabled",
                    server.DEFAULT_CONFIG.get("emotion_postprocess_enabled", False),
                )),
                "background_manual_text": str(server.app_config.get(
                    "emotion_background_manual_text",
                    server.DEFAULT_CONFIG.get("emotion_background_manual_text", ""),
                )),
                "background_bg_css": str(server.app_config.get(
                    "emotion_background_manual_bg_css",
                    server.DEFAULT_CONFIG.get("emotion_background_manual_bg_css", ""),
                )),
                "background_fg_css": str(server.app_config.get(
                    "emotion_background_manual_fg_css",
                    server.DEFAULT_CONFIG.get("emotion_background_manual_fg_css", ""),
                )),
                "background_preview_name": str(server.app_config.get(
                    "emotion_background_preview_name",
                    server.DEFAULT_CONFIG.get("emotion_background_preview_name", ""),
                )),
                "background_preview_url": str(server.app_config.get(
                    "emotion_background_preview_url",
                    server.DEFAULT_CONFIG.get("emotion_background_preview_url", ""),
                )),
            }

        if request.method == "POST" and emotion_scope:
            body = await request.json()
            emotion_keys = {
                "background_mode", "background_world", "composition_settings",
                "postprocess_enabled", "background_manual_text",
                "background_bg_css", "background_fg_css",
                "background_preview_name", "background_preview_url",
            }
            if not isinstance(body, dict) or set(body) - emotion_keys:
                return web.json_response({"error": "지원하지 않는 감정 삽화 설정입니다."}, status=400)
            updates = {}
            if "composition_settings" in body:
                if not isinstance(body["composition_settings"], dict):
                    return web.json_response({"error": "합성 설정 형식을 확인하세요."}, status=400)
                try:
                    updates["emotion_composition_settings"] = normalize_composition_settings(body["composition_settings"])
                except ValueError as error:
                    return web.json_response({"error": str(error)}, status=400)
            if "background_mode" in body:
                if body["background_mode"] not in ("manual", "auto"):
                    return web.json_response({"error": "배경 모드를 확인하세요."}, status=400)
                updates["emotion_background_mode"] = body["background_mode"]
            if "postprocess_enabled" in body:
                if not isinstance(body["postprocess_enabled"], bool):
                    return web.json_response({"error": "감정 삽화 후처리 설정 값을 확인하세요."}, status=400)
                updates["emotion_postprocess_enabled"] = body["postprocess_enabled"]
            text_fields = (
                ("background_world", "emotion_background_world", 20000, "세계관 설정"),
                ("background_manual_text", "emotion_background_manual_text", 20000, "배경 설명"),
                ("background_bg_css", "emotion_background_manual_bg_css", 20000, "배경 CSS"),
                ("background_fg_css", "emotion_background_manual_fg_css", 20000, "전면 CSS"),
                ("background_preview_name", "emotion_background_preview_name", 500, "미리보기 이미지 이름"),
            )
            for key, config_key, limit, label in text_fields:
                if key not in body:
                    continue
                value = body[key]
                if not isinstance(value, str) or len(value) > limit:
                    return web.json_response(
                        {"error": f"{label}은 {limit:,}자 이하의 문자열이어야 합니다."}, status=400
                    )
                updates[config_key] = value
            if "background_preview_url" in body:
                value = body["background_preview_url"]
                # 백업 이미지 경로만 허용한다. 빈 문자열은 선택 해제를 뜻한다.
                if (
                    not isinstance(value, str)
                    or len(value) > 1000
                    or (value and not value.startswith("/api/"))
                ):
                    return web.json_response({"error": "미리보기 이미지 경로를 확인하세요."}, status=400)
                updates["emotion_background_preview_url"] = value
            if not body:
                return web.json_response({"error": "저장할 감정 삽화 설정이 없습니다."}, status=400)
            server.app_config.update(updates)
            server.save_config(server.app_config)
            # Return the same key set as GET so the autosave keeps a complete
            # baseline and never resends shared illustration settings.
            config_values = {
                key: server.app_config.get(key, server.DEFAULT_CONFIG.get(key)) for key in keys
            }
            config_values.update(emotion_values())
            return web.json_response(
                {"config": config_values},
                headers={"Cache-Control": "no-store"},
            )
        if request.method == "POST":
            body = await request.json()
            if not isinstance(body, dict) or set(body) - keys:
                return web.json_response({"error": "지원하지 않는 삽화 설정입니다."}, status=400)
            for key, value in body.items():
                if key == "backup_max_count":
                    if type(value) is not int or not 1 <= value <= 10000:
                        return web.json_response({"error": "백업 보관 개수는 1~10,000 사이의 정수여야 합니다."}, status=400)
                    continue
                valid = (
                    key == "illustration_workflow_type" and isinstance(value, str)
                    and value in workflow_profiles.ILLUSTRATION_WORKFLOW_TYPES
                    or key == "postprocess_enabled" and isinstance(value, bool)
                    or key == "chansub_workflow_type" and isinstance(value, str) and value in {"anima", "sdxl"}
                    or key == "illustration_workflow_source_paths" and isinstance(value, dict)
                    and set(value) <= set(workflow_profiles.ILLUSTRATION_LOCAL_PROFILES)
                    and all(isinstance(item, str) for item in value.values())
                )
                if not valid:
                    return web.json_response({"error": "삽화 설정 값을 확인하세요."}, status=400)
            response = await server.handle_api_config(request)
            if response.status >= 400:
                return response
        config_values = {
            key: server.app_config.get(key, server.DEFAULT_CONFIG.get(key)) for key in keys
        }
        if emotion_scope:
            config_values.update(emotion_values())
            # 감정 삽화 공방은 MOSS를 쓰지 않으므로 레퍼런스·디테일러 잠금을 적용하지 않는다.
            workflow_source_path = ""
            model_family = ""
        else:
            workflow_type = server.app_config.get(
                "illustration_workflow_type",
                server.DEFAULT_CONFIG.get("illustration_workflow_type"),
            )
            local_profile = workflow_profiles.illustration_local_profile(workflow_type)
            source_paths = server.app_config.get("illustration_workflow_source_paths") or {}
            workflow_source_path = str(source_paths.get(local_profile) or "") if local_profile else ""
            # 그리기 설정의 MOSS SnapRef 잠금은 활성 프리셋의 그림 모델
            # 선택을 따른다. 선택값이 없는 예전 프리셋만 경로에서 이관한다.
            model_family = str(server.app_config.get("illustration_model_family") or "")
        return web.json_response({
            "config": config_values,
            "workflow_types": workflow_profiles.ILLUSTRATION_PROFILE_LABELS,
            "local_profiles": workflow_profiles.ILLUSTRATION_LOCAL_PROFILES,
            # Manga page sizes the DETAIL-MANGA prompt can offer; the bot's
            # manga settings section renders these as a multi-select.
            "manga_page_sizes": [
                {"value": f"{width}x{height}", "width": width, "height": height,
                 "label": f"{width}×{height}"}
                for width, height in MANGA_PAGE_SIZES
            ],
            "llm_image_size_config": llm_image_size_config(),
            "capabilities": workflow_profiles.illustration_capabilities(
                server.app_config.get("illustration_workflow_type"),
                server.app_config.get("chansub_workflow_type", "anima"),
                workflow_source_path,
                model_family,
            ),
        }, headers={"Cache-Control": "no-store"})

    server.app.router.add_get("/api/illustration/config", config)
    server.app.router.add_post("/api/illustration/config", config)

    # 수동 배경 프리셋은 봇 데이터와 분리된 감정 삽화 공방 공통 저장소에 둔다.
    # 배포 프리셋은 설치본 presets/, 사용자 프리셋은 설정 파일 옆에 저장된다.
    from emotion_background_presets import EmotionBackgroundPresets

    background_preset_store = EmotionBackgroundPresets(
        server.CONFIG_FILE, background_preset_builtin_file
    )
    background_preset_store.migrate(server.app_config.get("emotion_background_presets"))

    async def background_presets(request: web.Request) -> web.Response:
        if str(request.query.get("scope") or "").strip().lower() != "emotion":
            return web.json_response({"error": "감정 삽화 워크숍에서만 사용할 수 있습니다."}, status=400)
        if request.method == "GET":
            try:
                presets = background_preset_store.list()
            except (OSError, ValueError) as error:
                return web.json_response({"error": str(error)}, status=500)
            return web.json_response({"presets": presets}, headers={"Cache-Control": "no-store"})
        body = await request.json()
        if not isinstance(body, dict):
            return web.json_response({"error": "프리셋 요청 형식을 확인하세요."}, status=400)
        action = body.get("action")
        try:
            if action in ("unlock", "lock"):
                return web.json_response(
                    background_preset_store.change_lock(body), headers={"Cache-Control": "no-store"}
                )
            token = body.get("builtin_unlock_token")
            if action == "save":
                presets = background_preset_store.save(
                    body.get("scope", "local"), body.get("name"), body, token
                )
            elif action == "duplicate":
                presets = background_preset_store.duplicate(
                    body.get("name"), body.get("new_name"), body.get("scope", "local"), token
                )
            elif action == "rename":
                presets = background_preset_store.rename(body.get("name"), body.get("new_name"), token)
            elif action == "delete":
                presets = background_preset_store.delete(body.get("name"), token)
            elif action == "scope":
                presets = background_preset_store.move(body.get("name"), body.get("scope"), token)
            else:
                return web.json_response({"error": "지원하지 않는 프리셋 작업입니다."}, status=400)
        except KeyError as error:
            return web.json_response({"error": str(error.args[0] if error.args else "프리셋을 찾을 수 없습니다.")}, status=404)
        except (OSError, ValueError) as error:
            return web.json_response({"error": str(error)}, status=400)
        return web.json_response({"presets": presets}, headers={"Cache-Control": "no-store"})

    server.app.router.add_get("/api/illustration/background-presets", background_presets)
    server.app.router.add_post("/api/illustration/background-presets", background_presets)

    from emotion_background_bots import register_background_bots
    register_background_bots(server, background_bot_builtin_file)

    async def sampling_options(request: web.Request) -> web.Response:
        return web.json_response(await illustration_sampling_options(server), headers={"Cache-Control": "no-store"})

    server.app.router.add_get("/api/illustration/sampling-options", sampling_options)

    from illustration_generation_presets import register_generation_presets
    register_generation_presets(server.app, server.CONFIG_FILE)

    from illustration_model_presets import IllustrationModelPresets, apply_active_model_preset, register_model_preset_runtime
    presets = model_presets or IllustrationModelPresets(server.CONFIG_FILE)

    def sync_active_model_preset():
        before_toggles = copy.deepcopy(server.app_config.get("illustration_context_toggles"))
        apply_active_model_preset(server.app_config, server.CONFIG_FILE, presets.builtin_file)
        if (
            before_toggles != server.app_config.get("illustration_context_toggles")
            and callable(getattr(server, "save_config", None))
        ):
            server.save_config(server.app_config)

    register_model_preset_runtime(server, "illustration", presets,
        sync_active_model_preset,
        workshop="illustration")

    async def prepare(request: web.Request) -> web.Response:
        body = await request.json()
        if not isinstance(body, dict) or set(body) - {"bot_name", "char_name"} or not all(isinstance(value, str) for value in body.values()):
            return web.json_response({"error": "캐릭터를 선택하세요."}, status=400)
        bot_name, char_name = body.get("bot_name", ""), body.get("char_name", "")
        from modes.bot_mode import get_bot_visual_targets
        if not bot_name or not char_name or not get_bot_visual_targets(bot_name, char_name, require_rep_images=True):
            return web.json_response({"error": "캐릭터 카드에 대표 이미지를 저장한 뒤 데이터 패치를 실행하세요."}, status=400)
        response = await server.data_patcher.handle_data_patch(request)
        if response.status >= 400:
            return response
        result = json.loads(response.body)
        items = []
        for target in result.get("visual_targets", []):
            item = await server.queue_manager.add_item("data_patch_utility", f"데이터 패치 · {target['character']}", {
                "bot_name": bot_name, "char_name": target["character"],
                "visual_card_id": target["visual_card_id"], "visual_card_label": target["visual_card_label"],
                "visual_card_index": target["visual_card_index"],
            })
            items.append(item.id)
        return web.json_response({"queued": True, "item_ids": items, "message": result["message"]}, status=202)

    server.app.router.add_post("/api/illustration/prepare", prepare)

    thinking_snapshots = {}

    def thinking_signature(slot, config):
        from llm_settings import SLOT_DEFAULTS

        suffix = "" if slot == "llm1" else slot[3:]
        fields = (*SLOT_DEFAULTS, "service", "url", "api_key", "max_concurrency")
        snapshot = json.dumps({field: config.get(f"llm_{field}{suffix}") for field in fields}, sort_keys=True)
        previous = thinking_snapshots.get(slot)
        if previous is None or previous[0] != snapshot:
            # An opaque revision detects credential changes without exposing them
            # or publishing a credential-derived hash to the browser.
            thinking_snapshots[slot] = (snapshot, secrets.token_hex(16))
        return thinking_snapshots[slot][1]

    async def thinking_connections(request: web.Request) -> web.Response:
        from modes.illustration_quality_inspection import TASK_KEY, CORRECTION_TASK_KEY, SELECTION_TASK_KEY

        routes, slots = {}, {}
        config = server.llm_service.get_config()
        tasks = set(server.illustration_context_pipeline._CALL_TASK_KEYS.values())
        tasks.update((TASK_KEY, CORRECTION_TASK_KEY, SELECTION_TASK_KEY))
        for task in sorted(tasks):
            try:
                primary, fallback = server.llm_service._routing_for(task, config=config)
            except ValueError:
                routes[task] = {"primary": None, "fallback": None}
                continue
            routes[task] = {"primary": primary, "fallback": fallback}
            for slot in (primary, fallback):
                if not slot or slot in slots:
                    continue
                suffix = "" if slot == "llm1" else slot[3:]
                slots[slot] = {"id": slot, "model": config.get(f"llm_model{suffix}", ""),
                               "alias": config.get(f"llm_alias{suffix}", ""),
                               "service": config.get(f"llm_service{suffix}", ""),
                               "signature": thinking_signature(slot, config)}
        return web.json_response({"routes": routes, "slots": slots})

    async def thinking_check(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        if (not isinstance(body, dict) or set(body) - {"target", "thinking_check", "signature"}
                or body.get("thinking_check") is not True
                or body.get("target") not in server.llm_service.LLM_SLOT_IDS):
            return web.json_response({"error": "검사할 LLM 연결을 선택하세요."}, status=400)
        if "signature" in body and body["signature"] != thinking_signature(body["target"], server.llm_service.get_config()):
            return web.json_response({"error": "LLM 연결 설정이 변경되었습니다. 흐름 새로고침 후 다시 확인하세요."}, status=409)
        return await server.handle_api_llm_test_stream(request)

    server.app.router.add_get("/api/illustration/thinking-connections", thinking_connections)
    server.app.router.add_post("/api/illustration/thinking-check", thinking_check)

    async def extra(request: web.Request) -> web.Response:
        bot_name = request.query.get("bot_name", "").strip()
        collected = server._collect_lb_extra_impl(bot_name)
        if collected is None:
            return web.json_response({"error": "봇을 선택하고 캐릭터를 등록하세요."}, status=404)
        return web.json_response({"bot_name": bot_name, "characters": collected["visual_profiles"]})

    server.app.router.add_get("/api/illustration/extra", extra)
