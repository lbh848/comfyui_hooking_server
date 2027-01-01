"""Shared LLM slot settings and lossless import from the original engine."""
from __future__ import annotations

import copy
import json
from pathlib import Path

LLM_SP = json.loads(Path(__file__).with_name("llm_sp.json").read_text(encoding="utf-8"))
LLM_SP_SLOTS = {slot["id"]: slot for slot in LLM_SP["slots"]}
LLM_SP_WORKFLOWS = {item["id"]: item for item in LLM_SP["workflows"]}
LLM_SP_DEFAULT_WORKFLOW = LLM_SP["default_workflow"]
LLM_SP_THINKING_MODES = tuple(item["id"] for item in LLM_SP["thinking_modes"])
LLM_SP_DEFAULT_THINKING_MODE = LLM_SP["default_thinking_mode"]
LLM_SP_REASONING_EFFORTS = tuple(item["id"] for item in LLM_SP["reasoning_efforts"])
LLM_SP_DEFAULT_REASONING_EFFORT = LLM_SP["default_reasoning_effort"]
LLM_SP_VISION_DEVICES = tuple(item["id"] for item in LLM_SP["vision_devices"])
LLM_SP_DEFAULT_VISION_DEVICE = LLM_SP["default_vision_device"]
RETIRED_LLM_SP_SLOTS = frozenset({"llm_sp2"})
LLM_RISU_SLOT = "llm_risu"
LLM_RISU_SERVICE = "risu_bridge"
LLM_RISU_DEFAULT_MODE = "model"
LLM_RISU_MODEL_MODES = ("model", "submodel")
LLM_RISU_MAX_CONCURRENCY = 2
LLM_RISU_SLOTS = {
    "llm_risu": {"id": "llm_risu", "label": "RisuAI 연동 LLM 1", "risu_model_mode": "model"},
    "llm_risu2": {"id": "llm_risu2", "label": "RisuAI 연동 LLM 2", "risu_model_mode": "submodel"},
}
LLM_DECISION_SLOT = "llm_decision"
LLM_DECISION_SERVICE = "systemone"
LLM_DECISION_DEFAULT_URL = "https://ollama.com"
LLM_DECISION_DEFAULT_MODEL = "clef:cloud"
LLM_DECISION_IMAGE_FORMATS = ("auto", "images", "state_image_url", "assets")
LLM_DECISION_DEFAULT_IMAGE_FORMAT = "auto"


def normalize_decision_image_format(value: object) -> str:
    if isinstance(value, str) and value in LLM_DECISION_IMAGE_FORMATS:
        return value
    return LLM_DECISION_DEFAULT_IMAGE_FORMAT


LLM_DECISION_SLOTS = {
    LLM_DECISION_SLOT: {
        "id": LLM_DECISION_SLOT,
        "label": "판단 모델",
        "default_model": LLM_DECISION_DEFAULT_MODEL,
    },
}
SLOT_COUNT = 10  # Numbered slots; named slots are included in SLOT_IDS.
SLOT_IDS = (
    *(f"llm{i}" for i in range(1, SLOT_COUNT + 1)),
    *LLM_SP_SLOTS,
    *LLM_RISU_SLOTS,
    *LLM_DECISION_SLOTS,
)
SLOT_SUFFIXES = tuple("" if slot == "llm1" else slot[3:] for slot in SLOT_IDS)
SLOT_PATTERN = r"llm(?:[1-9]|10|_sp|_risu2?|_decision)"
UNCONFIGURED_SERVICE = "unconfigured"
SLOT_DEFAULTS = {
    "model": "", "alias": "", "risu_model_mode": LLM_RISU_DEFAULT_MODE,
    "local_workflow": LLM_SP_DEFAULT_WORKFLOW,
    "local_thinking_mode": LLM_SP_DEFAULT_THINKING_MODE,
    "local_reasoning_effort": LLM_SP_DEFAULT_REASONING_EFFORT,
    "local_vision_device": LLM_SP_DEFAULT_VISION_DEVICE,
    "stream": True, "vision_compress": False, "gemini_base64": False,
    "pdf_prompt": False, "pdf_prompt_format": "pdf", "max_tokens": 0,
    "pdf_image_media_resolution": "medium",
    "pdf_image_page_width": 1191, "pdf_image_page_height": 1684,
    "pdf_image_margin": 12, "pdf_image_font_size": 16,
    "pdf_image_line_spacing": 1.2,
    "pdf_image_font_family": (
        '"Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", '
        '"Noto Sans CJK KR", sans-serif'
    ),
    "pdf_image_line_break": "character", "pdf_image_color_mode": "grayscale",
    "pdf_image_emoji": "keep", "pdf_image_newline": "actual",
    "pdf_image_preserve_system_prompt": True,
    "context_size": LLM_SP["context_size"],
    "stream_idle_timeout_seconds": 90.0, "reasoning_preset": "custom",
    "reasoning_effort": "", "reasoning_budget_tokens": 0,
    "temperature": 1.0, "custom_body": "", "custom_headers": "",
}
PROVIDERS = [("openai", "OpenAI 호환 URL"), ("gemini", "Gemini AI Studio"),
             ("claude", "Claude"), ("vertex", "Vertex Gemini"),
             (LLM_DECISION_SERVICE, "커스텀 판단모델 URL")]
SERVICE_NAMES = dict(PROVIDERS)
LLM_ROUTING_CATALOG = json.loads(Path(__file__).with_name("llm_routing_catalog.json").read_text(encoding="utf-8"))
RETIRED_LLM_ROUTING_TASKS = {
    "illustration_multi_char_mask", "illustration_visual_correction", "illustration_visual_selection",
    "illustration_original_asset_recovery",
    "classify_face_tags", "refine_lb_extra",
}
# Derived stages share their owning stage's model and retry policy while keeping
# distinct task keys for execution history, queue priority, and flow inspection.
DERIVED_LLM_ROUTING_TASKS = (
    ("illustration_multi_char_mask", "illustration_call2"),
    ("illustration_call2_keyvis", "illustration_call2"),
    ("illustration_original_asset_recovery", "illustration_original_asset"),
    ("classify_face_tags", "tag_classify_refine"),
    ("refine_lb_extra", "tag_classify_refine"),
)


def migrate_reasoning_preset(preset: str, model: str = "", service: str = "") -> str:
    """Retire unverified presets while retaining existing Gemini selection."""
    if preset in ("", "auto"):
        return "gemini" if service in ("gemini", "vertex", "vertex-openai") or "gemini" in model.lower() else "custom"
    if preset in ("none", "gpt", "glm", "deepseek", "kimi", "claude"):
        return "custom"
    return preset


def without_migrated_llm_settings(config: dict) -> dict:
    """Drop only settings now owned by settings.json; retain queue/app options."""
    fields = (*SLOT_DEFAULTS, "service", "url", "api_key", "provider_id", "max_concurrency", "decision_image_format")
    all_suffixes = (*SLOT_SUFFIXES, *(slot_id[3:] for slot_id in RETIRED_LLM_SP_SLOTS))
    migrated = {f"llm_{field}{suffix}" for field in fields for suffix in all_suffixes}
    migrated.update(f"custom_api_url{suffix}" for suffix in all_suffixes)
    migrated.update(f"llm_vram_headroom_mib{slot_id[3:]}" for slot_id in (*LLM_SP_SLOTS, *RETIRED_LLM_SP_SLOTS))
    migrated.add("llm_routing")
    return {key: value for key, value in config.items() if key not in migrated}


def normalize_sp_slot_id(slot_id: str) -> str:
    return LLM_SP["id"] if slot_id in RETIRED_LLM_SP_SLOTS else slot_id


def validate_context_size(context_size: int) -> int:
    if type(context_size) is not int or context_size not in LLM_SP["context_size_options"]:
        raise ValueError("공방-로컬 LLM의 컨텍스트 목록에서 값을 선택하세요.")
    return context_size


def validate_local_workflow(local_workflow: str) -> str:
    if not isinstance(local_workflow, str) or local_workflow not in LLM_SP_WORKFLOWS:
        raise ValueError("공방-로컬 LLM의 워크플로우 목록에서 값을 선택하세요.")
    return local_workflow


def validate_local_thinking_mode(local_thinking_mode: str) -> str:
    if not isinstance(local_thinking_mode, str) or local_thinking_mode not in LLM_SP_THINKING_MODES:
        raise ValueError("공방-로컬 LLM의 추론 모드를 선택하세요.")
    return local_thinking_mode


def validate_local_reasoning_effort(local_reasoning_effort: str) -> str:
    if not isinstance(local_reasoning_effort, str) or local_reasoning_effort not in LLM_SP_REASONING_EFFORTS:
        raise ValueError("공방-로컬 LLM의 추론 강도를 선택하세요.")
    return local_reasoning_effort


def validate_local_vision_device(local_vision_device: str) -> str:
    if not isinstance(local_vision_device, str) or local_vision_device not in LLM_SP_VISION_DEVICES:
        raise ValueError("공방-로컬 LLM의 비전 처리 장치를 선택하세요.")
    return local_vision_device


def local_workflow_spec(local_workflow: str | None = None) -> dict:
    key = local_workflow if isinstance(local_workflow, str) and local_workflow in LLM_SP_WORKFLOWS else LLM_SP_DEFAULT_WORKFLOW
    return LLM_SP_WORKFLOWS[key]


def fixed_sp_slot(slot_id: str = LLM_SP["id"], *, reasoning_budget_tokens: int | None = None,
                  context_size: int = LLM_SP["context_size"],
                  vram_headroom_mib: int = LLM_SP["vram_headroom_mib"],
                  local_workflow: str = LLM_SP_DEFAULT_WORKFLOW,
                  local_thinking_mode: str = LLM_SP_DEFAULT_THINKING_MODE,
                  local_reasoning_effort: str = LLM_SP_DEFAULT_REASONING_EFFORT,
                  local_vision_device: str = LLM_SP_DEFAULT_VISION_DEVICE) -> dict:
    slot_id = normalize_sp_slot_id(slot_id)
    profile = LLM_SP_SLOTS[slot_id]
    workflow_id = validate_local_workflow(local_workflow)
    workflow = LLM_SP_WORKFLOWS[workflow_id]
    thinking_mode = validate_local_thinking_mode(local_thinking_mode)
    reasoning_effort = validate_local_reasoning_effort(local_reasoning_effort)
    vision_device = validate_local_vision_device(local_vision_device)
    budget = profile["reasoning_budget_tokens"]
    if reasoning_budget_tokens not in (None, 0):
        if type(reasoning_budget_tokens) is not int or reasoning_budget_tokens not in LLM_SP["reasoning_budgets"]:
            raise ValueError("Local LLM reasoning budget must be 1024, 2048, or 4096 tokens")
        budget = reasoning_budget_tokens
    return {**SLOT_DEFAULTS, "id": slot_id, "providerId": "",
            "model": workflow["workflow_name"], "max_tokens": 8196, "temperature": 1.0,
            "alias": profile["alias"],
            "local_workflow": workflow_id,
            "local_thinking_mode": thinking_mode,
            "local_reasoning_effort": reasoning_effort,
            "local_vision_device": vision_device,
            "context_size": validate_context_size(context_size),
            "vram_headroom_mib": vram_headroom_mib,
            "reasoning_budget_tokens": budget,
            "stream": True, "stream_idle_timeout_seconds": 0.0}


def risu_slot_display_model(model: str = "", risu_model_mode: str = LLM_RISU_DEFAULT_MODE) -> str:
    clean = str(model or "").strip()
    if clean:
        return clean
    return "Risu 보조 모델" if risu_model_mode == "submodel" else "Risu 메인 모델"


def fixed_risu_slot(
    slot_id: str = LLM_RISU_SLOT,
    *,
    model: str = "",
    alias: str = "",
    risu_model_mode: str | None = None,
    stream: bool = True,
    vision_compress: bool = True,
    stream_idle_timeout_seconds: float = 120.0,
) -> dict:
    profile = LLM_RISU_SLOTS[slot_id]
    default_mode = profile["risu_model_mode"]
    mode = risu_model_mode if risu_model_mode in LLM_RISU_MODEL_MODES else default_mode
    return {
        **SLOT_DEFAULTS,
        "id": slot_id,
        "providerId": "",
        "model": str(model or ""),
        "alias": str(alias or ""),
        "risu_model_mode": mode,
        "stream": bool(stream),
        "vision_compress": bool(vision_compress),
        "stream_idle_timeout_seconds": stream_idle_timeout_seconds,
    }


def default_decision_provider(provider_id: str = LLM_DECISION_SERVICE) -> dict:
    return {
        "id": provider_id,
        "name": SERVICE_NAMES[LLM_DECISION_SERVICE],
        "service": LLM_DECISION_SERVICE,
        "url": LLM_DECISION_DEFAULT_URL,
        "decisionImageFormat": LLM_DECISION_DEFAULT_IMAGE_FORMAT,
        "maxConcurrency": 1,
    }


def fixed_decision_slot(
    slot_id: str = LLM_DECISION_SLOT,
    *,
    provider_id: str = "",
    model: str | None = None,
    alias: str = "",
    vision_compress: bool = False,
    stream_idle_timeout_seconds: float = 90.0,
    custom_headers: str = "",
) -> dict:
    profile = LLM_DECISION_SLOTS[slot_id]
    resolved_model = profile["default_model"] if model is None else str(model)
    return {
        **SLOT_DEFAULTS,
        "id": slot_id,
        "providerId": str(provider_id or ""),
        "model": resolved_model,
        "alias": str(alias or ""),
        "stream": False,
        "vision_compress": bool(vision_compress),
        "stream_idle_timeout_seconds": float(stream_idle_timeout_seconds),
        "custom_headers": str(custom_headers or ""),
    }


def normalize_llm_slot(slot: dict) -> dict:
    if slot.get("id") in LLM_SP_SLOTS:
        return fixed_sp_slot(
            slot["id"],
            reasoning_budget_tokens=slot.get("reasoning_budget_tokens"),
            context_size=slot.get("context_size", LLM_SP["context_size"]),
            vram_headroom_mib=slot.get("vram_headroom_mib", LLM_SP["vram_headroom_mib"]),
            local_workflow=slot.get("local_workflow", LLM_SP_DEFAULT_WORKFLOW),
            local_thinking_mode=slot.get("local_thinking_mode", LLM_SP_DEFAULT_THINKING_MODE),
            local_reasoning_effort=slot.get("local_reasoning_effort", LLM_SP_DEFAULT_REASONING_EFFORT),
            local_vision_device=slot.get("local_vision_device", LLM_SP_DEFAULT_VISION_DEVICE),
        )
    if slot.get("id") in LLM_RISU_SLOTS:
        return fixed_risu_slot(
            slot["id"],
            model=slot.get("model", ""),
            alias=slot.get("alias", ""),
            risu_model_mode=slot.get("risu_model_mode"),
            stream=slot.get("stream", True),
            vision_compress=slot.get("vision_compress", True),
            stream_idle_timeout_seconds=slot.get("stream_idle_timeout_seconds", 120.0),
        )
    if slot.get("id") in LLM_DECISION_SLOTS:
        return fixed_decision_slot(
            slot["id"],
            provider_id=slot.get("providerId", ""),
            model=slot.get("model", LLM_DECISION_SLOTS[slot["id"]]["default_model"]),
            alias=slot.get("alias", ""),
            vision_compress=slot.get("vision_compress", False),
            stream_idle_timeout_seconds=slot.get("stream_idle_timeout_seconds", 90.0),
            custom_headers=slot.get("custom_headers", ""),
        )
    return slot


def default_llm_routing() -> dict:
    return {task["key"]: copy.deepcopy(task["defaults"]) for task in LLM_ROUTING_CATALOG["tasks"]}


def _migrate_lore_npc_route(routing: dict) -> dict:
    routing = dict(routing)
    if "character_lore_npcs" in routing:
        previous = routing.pop("character_lore_npcs")
        routing.setdefault("lore_npc_generation", previous)
    return routing


_TAG_CLASSIFY_REFINE_KEY = "tag_classify_refine"
_TAG_CLASSIFY_REFINE_LEGACY_KEYS = ("classify_face_tags", "refine_lb_extra")
_TAG_CLASSIFY_REFINE_DEFAULTS = next(
    task["defaults"] for task in LLM_ROUTING_CATALOG["tasks"] if task["key"] == _TAG_CLASSIFY_REFINE_KEY
)


def _is_default_route(entry: dict, defaults: dict) -> bool:
    return all(entry.get(field, default) == default for field, default in defaults.items())


def _route_migration_priority(entry: dict, defaults: dict) -> tuple[int, int]:
    has_primary = int(bool(str(entry.get("primary") or "").strip()))
    customized = int(not _is_default_route(entry, defaults))
    return (has_primary, customized)


def migrate_tag_classify_refine_route(routing: dict) -> dict:
    routing = dict(routing)
    legacy_entries = [routing.pop(key, None) for key in _TAG_CLASSIFY_REFINE_LEGACY_KEYS]
    if _TAG_CLASSIFY_REFINE_KEY not in routing:
        candidates = [entry for entry in legacy_entries if isinstance(entry, dict)]
        if candidates:
            selected = max(
                candidates,
                key=lambda entry: _route_migration_priority(entry, _TAG_CLASSIFY_REFINE_DEFAULTS),
            )
            routing[_TAG_CLASSIFY_REFINE_KEY] = copy.deepcopy(selected)
    return routing


def _migrate_routing_targets(routing: dict) -> dict:
    migrated = {}
    for key, entry in migrate_tag_classify_refine_route(_migrate_lore_npc_route(routing)).items():
        if isinstance(entry, dict):
            updated = dict(entry)
            if updated.get("primary") in RETIRED_LLM_SP_SLOTS:
                updated["primary"] = LLM_SP["id"]
            if updated.get("fallback_target") in RETIRED_LLM_SP_SLOTS:
                updated["fallback_target"] = LLM_SP["id"]
            migrated[key] = updated
        else:
            migrated[key] = entry
    return migrated


def import_llm_routing(config: dict) -> dict:
    """Import route settings without connecting them to the request engine."""
    routing = default_llm_routing()
    defaults = {**next(iter(routing.values())), "primary": ""}
    fields = defaults.keys()
    source = config.get("llm_routing", {})
    if not isinstance(source, dict):
        raise ValueError("LLM routing must be an object")
    for key, entry in _migrate_routing_targets(source).items():
        if key in RETIRED_LLM_ROUTING_TASKS:
            continue
        if not isinstance(entry, dict):
            raise ValueError("LLM route must be an object")
        route = {field: entry[field] for field in fields if field in entry}
        # The original engine only uses an explicitly selected fallback slot.
        route.setdefault("fallback_target", "none")
        routing[key] = {**routing.get(key, defaults), **route}
    return routing


# Repair profiles created while legacy engine transports were exposed as choices.
COMPAT_SERVICE_URLS = {
    "ollama-cloud": "https://ollama.com", "ollama": "http://localhost:11434",
    "openrouter": "https://openrouter.ai/api", "lmstudio": "http://localhost:1234",
}


def legacy_service(slot: dict, default: str = "openai") -> str:
    service = slot.get("service") or default
    if service in COMPAT_SERVICE_URLS:
        if not slot.get("url"):
            slot["url"] = COMPAT_SERVICE_URLS[service]
        return "openai"
    return service


def migrate_provider_services(value: dict) -> dict:
    """Move transport ownership to providers; split old mixed-service profiles."""
    value = copy.deepcopy(value)
    draft = value["draft"]
    original = list(draft.get("llmProviders", []))
    ids = {p["id"] for p in original}
    for provider in original:
        members = [s for s in draft["llms"] if s["providerId"] == provider["id"]]
        if "service" in provider:
            if provider["service"] in COMPAT_SERVICE_URLS:
                if "url" in provider:
                    provider["url"] = provider["url"] or COMPAT_SERVICE_URLS[provider["service"]]
                else:
                    for slot in members:
                        if not slot.get("url"):
                            slot["url"] = COMPAT_SERVICE_URLS[provider["service"]]
                provider["service"] = "openai"
            continue
        default = provider["id"] if provider["id"] in SERVICE_NAMES else "openai"
        services = list(dict.fromkeys(legacy_service(s, default) for s in members)) or [default]
        original_name = provider["name"]
        for index, service in enumerate(services):
            target = provider
            if index:
                identity = f"{provider['id']}-{service}"
                while identity in ids:
                    identity += "-2"
                ids.add(identity)
                target = {**provider, "id": identity}
                draft["llmProviders"].append(target)
                value["apiKeys"][identity] = value["apiKeys"].get(provider["id"], "")
                for slot in members:
                    if legacy_service(slot, default) == service:
                        slot["providerId"] = identity
            target["service"] = service
            if index or original_name.lower() in {"ollama.com", "www.ollama.com"}:
                target["name"] = "Ollama" if original_name.lower() in {"ollama.com", "www.ollama.com"} else SERVICE_NAMES.get(service, service)
    for slot in draft["llms"]:
        slot.pop("service", None)
    return value


def migrate_provider_urls(value: dict) -> dict:
    """Preserve distinct legacy slot URLs as separate shared provider profiles."""
    draft = value["draft"]
    ids = {provider["id"] for provider in draft["llmProviders"]}
    for provider in list(draft["llmProviders"]):
        if "url" in provider:
            continue
        members = [slot for slot in draft["llms"] if slot["providerId"] == provider["id"]]
        urls = list(dict.fromkeys(slot.get("url", "") for slot in members)) or [""]
        for index, url in enumerate(urls):
            target = provider
            if index:
                number = index + 1
                identity = f"{provider['id'][:110]}-url-{number}"
                while identity in ids:
                    number += 1
                    identity = f"{provider['id'][:110]}-url-{number}"
                ids.add(identity)
                target = {**provider, "id": identity, "name": f"{provider['name'][:120]} · {index + 1}"}
                draft["llmProviders"].append(target)
                value["apiKeys"][identity] = value["apiKeys"].get(provider["id"], "")
                for slot in members:
                    if slot.get("url", "") == url:
                        slot["providerId"] = identity
            target["url"] = url
    for slot in draft["llms"]:
        slot.pop("url", None)
    return value


def read_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def import_llm_settings(root: Path, old_settings: dict | None = None) -> dict:
    """Never edit the source config/key files or merge distinct credentials."""
    config = read_object(root / "config.json")
    keys = read_object(root / "key" / "llm_keys.json")
    old_settings = old_settings or {}
    old_providers = old_settings.get("draft", {}).get("providers", [])
    old_keys = old_settings.get("apiKeys", {})
    providers = [
        default_decision_provider(identity)
        if identity == LLM_DECISION_SERVICE
        else {"id": identity, "name": name, "service": identity, "url": "", "maxConcurrency": 1}
        for identity, name in PROVIDERS
    ]
    slots, credentials, groups, limits = [], {}, {}, {}
    for number, (slot_id, suffix) in enumerate(zip(SLOT_IDS, SLOT_SUFFIXES), start=1):
        if slot_id in LLM_SP_SLOTS:
            slots.append(fixed_sp_slot(slot_id))
            continue
        if slot_id in LLM_RISU_SLOTS:
            slots.append(fixed_risu_slot(slot_id))
            continue
        if slot_id in LLM_DECISION_SLOTS:
            slots.append(fixed_decision_slot(
                slot_id,
                provider_id=LLM_DECISION_SERVICE,
                model=LLM_DECISION_SLOTS[slot_id]["default_model"],
            ))
            continue
        slot = {key: config.get(f"llm_{key}{suffix}", default)
                for key, default in SLOT_DEFAULTS.items()}
        slot["url"] = config.get(f"llm_url{suffix}", "")
        slot["service"] = config.get(f"llm_service{suffix}") or "openai"
        if slot["service"] in ("custom", "custom_api"):
            slot["service"] = "openai"
            slot["url"] = slot["url"] or config.get(f"custom_api_url{suffix}", "")
        credential = keys.get(f"llm_api_key{suffix}", config.get(f"llm_api_key{suffix}", ""))
        if slot["service"] in ("vertex", "vertex-openai"):
            vertex = read_object(root / "key" / f"vertex{suffix}.json")
            credential = json.dumps(vertex, ensure_ascii=False, indent=2) if vertex else ""
        # Preserve configured entries from the early V6 settings screen as well.
        if not any(f"llm_{key}{suffix}" in config for key in ("service", "url", *SLOT_DEFAULTS)) and number <= len(old_providers):
            old = old_providers[number - 1]
            if old.get("model") or old_keys.get(old["id"]):
                slot.update(service="gemini" if old["id"] == "google" else "openai",
                            model=old.get("model", ""), url=old.get("endpoint", ""))
                credential = old_keys.get(old["id"], "")
        service = legacy_service(slot)
        slot["reasoning_preset"] = migrate_reasoning_preset(
            config.get(f"llm_reasoning_preset{suffix}", "auto"), slot["model"], service)
        group = (service, slot["url"], credential)
        limit = config.get(f"llm_max_concurrency{suffix}", 1)
        limit = limit if type(limit) is int and 1 <= limit <= 20 else 1
        if group not in groups:
            used = set(groups.values())
            provider_id = service if service not in used else f"{service}-{number}"
            provider = next((p for p in providers if p["id"] == provider_id), None)
            if provider is None:
                label = SERVICE_NAMES.get(service, service)
                provider = {"id": provider_id, "name": label if service not in used else f"{label} · {number}", "service": service, "maxConcurrency": limit}
                providers.append(provider)
            provider["maxConcurrency"] = limit
            provider["url"] = slot["url"]
            groups[group] = provider_id
            credentials[provider_id] = credential
        else:
            provider_id = groups[group]
            provider = next(p for p in providers if p["id"] == provider_id)
            provider["maxConcurrency"] = min(provider["maxConcurrency"], limit)
        if slot["model"]:
            limits.setdefault(provider_id, []).append(limit)
        slot.update(id=slot_id, providerId=provider_id)
        slot.pop("service")
        slot.pop("url")
        slots.append(slot)
    for provider in providers:
        if provider["id"] in limits:
            provider["maxConcurrency"] = min(limits[provider["id"]])
    for old in old_providers:
        credential = old_keys.get(old["id"], "")
        if credential and credential not in credentials.values():
            identity = f"legacy-{old['id']}"
            providers.append({"id": identity, "name": old["name"], "service": "gemini" if old["id"] == "google" else "openai", "url": old.get("endpoint", ""), "maxConcurrency": 1})
            credentials[identity] = credential
    return {"llmProviders": providers, "llms": slots, "apiKeys": credentials,
            "llmRouting": import_llm_routing(config)}


def migrate_document(value: dict, root: Path) -> dict:
    if not isinstance(value, dict) or not isinstance(value.get("draft"), dict):
        return value
    value = copy.deepcopy(value)
    # Application settings share the file but are owned by the engine, not the
    # settings form. SettingsStore preserves this section during UI writes.
    value.pop("appConfig", None)
    if "llmRouting" not in value["draft"]:
        value["draft"]["llmRouting"] = import_llm_routing(read_object(root / "config.json"))
    elif isinstance(value["draft"]["llmRouting"], dict):
        value["draft"]["llmRouting"] = {**default_llm_routing(), **_migrate_routing_targets(value["draft"]["llmRouting"])}
    if isinstance(value["draft"].get("llmRouting"), dict):
        for task in RETIRED_LLM_ROUTING_TASKS:
            value["draft"]["llmRouting"].pop(task, None)
        if "illustration_call2" in value["draft"]["llmRouting"] and "illustration_call2_keyvis" in value["draft"]["llmRouting"]:
            value["draft"]["llmRouting"]["illustration_call2_keyvis"] = copy.deepcopy(
                value["draft"]["llmRouting"]["illustration_call2"]
            )
    if "llms" in value["draft"]:
        raw_llms = list(value["draft"]["llms"])
        retired_sp = next((slot for slot in raw_llms if isinstance(slot, dict) and slot.get("id") in RETIRED_LLM_SP_SLOTS), None)
        kept_llms = []
        has_primary_sp = False
        for slot in raw_llms:
            if not isinstance(slot, dict):
                kept_llms.append(slot)
                continue
            if slot.get("id") in RETIRED_LLM_SP_SLOTS:
                continue
            if slot.get("id") in LLM_SP_SLOTS:
                has_primary_sp = True
                # Existing installations upgrading from dual slots (llm_sp + llm_sp2)
                # fall back to non-reasoning ("off") unless an explicit mode is saved.
                if "local_thinking_mode" not in slot:
                    slot = {**slot, "local_thinking_mode": LLM_SP_DEFAULT_THINKING_MODE}
                if slot.get("local_reasoning_effort") not in LLM_SP_REASONING_EFFORTS:
                    slot = {**slot, "local_reasoning_effort": LLM_SP_DEFAULT_REASONING_EFFORT}
                if slot.get("local_vision_device") not in LLM_SP_VISION_DEVICES:
                    slot = {**slot, "local_vision_device": LLM_SP_DEFAULT_VISION_DEVICE}
                if slot.get("local_workflow") not in LLM_SP_WORKFLOWS:
                    slot = {**slot, "local_workflow": LLM_SP_DEFAULT_WORKFLOW}
            kept_llms.append(normalize_llm_slot(slot))
        if not has_primary_sp and retired_sp is not None:
            kept_llms.append(fixed_sp_slot(
                LLM_SP["id"],
                context_size=retired_sp.get("context_size", LLM_SP["context_size"]),
                vram_headroom_mib=retired_sp.get("vram_headroom_mib", LLM_SP["vram_headroom_mib"]),
                local_workflow=retired_sp.get("local_workflow", LLM_SP_DEFAULT_WORKFLOW),
                local_thinking_mode=LLM_SP_DEFAULT_THINKING_MODE,
            ))
        value["draft"]["llms"] = kept_llms
        value = migrate_provider_urls(migrate_provider_services(value))
        providers = {provider["id"]: provider for provider in value["draft"]["llmProviders"]}
        for slot in value["draft"]["llms"]:
            slot.setdefault("risu_model_mode", LLM_RISU_DEFAULT_MODE)
            slot.setdefault("local_workflow", LLM_SP_DEFAULT_WORKFLOW)
            slot.setdefault("local_thinking_mode", LLM_SP_DEFAULT_THINKING_MODE)
            slot.setdefault("local_reasoning_effort", LLM_SP_DEFAULT_REASONING_EFFORT)
            slot.setdefault("local_vision_device", LLM_SP_DEFAULT_VISION_DEVICE)
            slot["reasoning_preset"] = migrate_reasoning_preset(
                slot.get("reasoning_preset", "auto"), slot.get("model", ""),
                providers.get(slot["providerId"], {}).get("service", ""))
        for slot_id in LLM_SP_SLOTS:
            if not any(slot.get("id") == slot_id for slot in value["draft"]["llms"]):
                value["draft"]["llms"].append(fixed_sp_slot(slot_id))
        for slot_id in LLM_RISU_SLOTS:
            if not any(slot.get("id") == slot_id for slot in value["draft"]["llms"]):
                value["draft"]["llms"].append(fixed_risu_slot(slot_id))
        missing_decision_slots = [
            slot_id for slot_id in LLM_DECISION_SLOTS
            if not any(slot.get("id") == slot_id for slot in value["draft"]["llms"])
        ]
        if missing_decision_slots:
            decision_provider = next(
                (provider for provider in value["draft"]["llmProviders"] if provider.get("service") == LLM_DECISION_SERVICE),
                None,
            )
            if decision_provider is None:
                existing_ids = {provider["id"] for provider in value["draft"]["llmProviders"]}
                provider_id = LLM_DECISION_SERVICE
                suffix_num = 2
                while provider_id in existing_ids:
                    provider_id = f"{LLM_DECISION_SERVICE}-{suffix_num}"
                    suffix_num += 1
                decision_provider = default_decision_provider(provider_id)
                value["draft"]["llmProviders"].append(decision_provider)
            for slot_id in missing_decision_slots:
                value["draft"]["llms"].append(fixed_decision_slot(
                    slot_id,
                    provider_id=decision_provider["id"],
                    model=LLM_DECISION_SLOTS[slot_id]["default_model"],
                ))
        for provider in value["draft"].get("llmProviders", []):
            if not isinstance(provider, dict):
                continue
            if provider.get("service") == LLM_DECISION_SERVICE:
                if "decisionImageFormat" not in provider or provider.get("decisionImageFormat") is None:
                    provider["decisionImageFormat"] = LLM_DECISION_DEFAULT_IMAGE_FORMAT
            else:
                provider.pop("decisionImageFormat", None)
        return value
    value = copy.deepcopy(value)
    imported = import_llm_settings(root, value)
    value["draft"].update({key: imported[key] for key in ("llmProviders", "llms")})
    # LLM credentials now belong exclusively to the shared provider collection.
    for old in value["draft"].get("providers", []):
        value["apiKeys"].pop(old["id"], None)
    value["apiKeys"].update(imported["apiKeys"])
    return value


def runtime_config(document: dict) -> dict:
    providers = {p["id"]: p for p in document["draft"]["llmProviders"]}
    result = {}
    if "llmRouting" in document["draft"]:
        routing = {key: copy.deepcopy(route) for key, route in document["draft"]["llmRouting"].items()
                   if key not in RETIRED_LLM_ROUTING_TASKS}
        # Derived stages share their owning stage's model and retry policy.
        # Keep distinct task keys for execution history and flow inspection.
        for task, source_task in DERIVED_LLM_ROUTING_TASKS:
            if source_task in routing:
                routing[task] = copy.deepcopy(routing[source_task])
        result["llm_routing"] = routing
    for slot in document["draft"]["llms"]:
        slot = normalize_llm_slot(slot)
        suffix = "" if slot["id"] == "llm1" else slot["id"][3:]
        for field, default in SLOT_DEFAULTS.items():
            result[f"llm_{field}{suffix}"] = slot.get(field, default)
        provider = providers.get(slot["providerId"])
        result[f"llm_url{suffix}"] = provider["url"] if provider else ""
        result[f"llm_service{suffix}"] = provider["service"] if provider else UNCONFIGURED_SERVICE
        result[f"llm_provider_id{suffix}"] = provider["id"] if provider else ""
        result[f"llm_api_key{suffix}"] = document["apiKeys"].get(provider["id"], "") if provider else ""
        result[f"llm_max_concurrency{suffix}"] = provider["maxConcurrency"] if provider else 1
        result[f"llm_decision_image_format{suffix}"] = (
            normalize_decision_image_format(provider.get("decisionImageFormat"))
            if (provider and provider.get("service") == LLM_DECISION_SERVICE)
            else LLM_DECISION_DEFAULT_IMAGE_FORMAT
        )
        if slot["id"] in LLM_SP_SLOTS:
            result[f"llm_vram_headroom_mib{suffix}"] = slot["vram_headroom_mib"]
            result[f"llm_local_workflow{suffix}"] = slot["local_workflow"]
            result[f"llm_local_thinking_mode{suffix}"] = slot["local_thinking_mode"]
            result[f"llm_local_reasoning_effort{suffix}"] = slot["local_reasoning_effort"]
            result[f"llm_local_vision_device{suffix}"] = slot["local_vision_device"]
            result[f"llm_service{suffix}"] = LLM_SP["service"]
            result[f"llm_provider_id{suffix}"] = LLM_SP["service"]
        elif slot["id"] in LLM_RISU_SLOTS:
            result[f"llm_service{suffix}"] = LLM_RISU_SERVICE
            result[f"llm_provider_id{suffix}"] = LLM_RISU_SERVICE
            result[f"llm_max_concurrency{suffix}"] = LLM_RISU_MAX_CONCURRENCY
    return result


class RuntimeSettingsReader:
    """Reload only after the settings file changes; never write legacy config."""
    def __init__(self, root: Path):
        self.root = root
        self.signature = None
        self.config = {}

    def read(self) -> dict:
        path = self.root / "settings.json"
        try:
            stat = path.stat()
        except FileNotFoundError:
            self.signature, self.config = None, {}
            return self.config
        signature = (stat.st_mtime_ns, stat.st_size)
        if signature != self.signature:
            # Local import keeps the schema and migration rules in one place.
            from settings_store import SettingsDocument
            try:
                value = migrate_document(read_object(path), self.root)
                document = SettingsDocument.model_validate(value).model_dump()
            except (OSError, ValueError, TypeError):
                # Validation errors may contain secret input values.
                raise RuntimeError("LLM settings could not be loaded; check the settings file") from None
            self.config = runtime_config(document)
            self.signature = signature
        return self.config
