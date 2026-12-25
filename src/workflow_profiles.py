"""워크플로우 선택값, 경로, 기능 호환성을 한곳에서 관리한다.

프론트엔드는 같은 식별자를 사용하고, 서버의 모든 생성 진입점은 이 모듈을
통해 레거시 설정값을 정규화한다. 채팅/프롬프트 본문을 키워드로 추측하지 않고
사용자가 선택한 명시적 프로필만을 판단 근거로 삼는다.
"""

from __future__ import annotations

import copy
from typing import Iterable


ILLUST_V3 = "v3"
ILLUST_V3_ANIMA = "v3_anima"
ILLUST_CHANSUB = "chansub"
ILLUST_CHANSUB_V3_ANIMA = "chansub_v3_anima"

# MOSS character image reference uses SnapRef Moss TA attention (no CharRef LoRA / diptych).
MOSS_REFERENCE_ENABLED = True

ILLUSTRATION_WORKFLOW_TYPES = (
    ILLUST_V3,
    ILLUST_V3_ANIMA,
    ILLUST_CHANSUB,
    ILLUST_CHANSUB_V3_ANIMA,
)

ILLUSTRATION_LOCAL_PROFILES = (
    ILLUST_V3,
    ILLUST_V3_ANIMA,
)

ILLUSTRATION_PROFILE_LABELS = {
    ILLUST_V3: "V3 계열 삽화 워크플로우 (ANIMA+ILXL)",
    ILLUST_V3_ANIMA: "V3 계열 삽화 워크플로우 (ONLY ANIMA)",
    ILLUST_CHANSUB: "챈섭",
    ILLUST_CHANSUB_V3_ANIMA: "챈섭 + V3 계열 삽화 워크플로우 (ONLY ANIMA)",
}

ASSET_ILXL = "ilxl"
ASSET_ANIMA_ILXL = "anima_ilxl"
ASSET_ANIMA_ONLY = "anima_only"
ASSET_MOSS = "moss"
ASSET_WORKFLOW_TYPES = (ASSET_ILXL, ASSET_ANIMA_ILXL, ASSET_ANIMA_ONLY, ASSET_MOSS)

ASSET_PROFILE_LABELS = {
    ASSET_ILXL: "ILXL 에셋 생성 워크플로우",
    ASSET_ANIMA_ILXL: "ANIMA+ILXL 에셋 생성 워크플로우",
    ASSET_ANIMA_ONLY: "ONLY ANIMA 에셋 생성 워크플로우",
    ASSET_MOSS: "MOSS 에셋 생성 워크플로우",
}

_LEGACY_ASSET_TYPES = {
    "regular": ASSET_ILXL,
    "anima": ASSET_ANIMA_ILXL,
}

# 파일 내용을 검색해 형식을 추측하지 않는다. 현재 제공되는 복원 프롬프트의
# 명시적 호환 계약이며, 새 파일은 이 표에 등록한 뒤 선택할 수 있다.
RESTORE_PROMPT_COMPATIBILITY = {
    # 같은 V3 RAW 섹션을 만들고 실제 공급자에 따라 로컬 V3 또는 챈섭 빌더가
    # 후속 조립한다. 로컬만 2인 Regional RGB 마스크를 사용한다.
    "restore_workflow_prompt_llm.py": frozenset({"v3", "chansub"}),
    "restore_workflow_prompt_nikke_style_v3.py": frozenset({"v3", "chansub"}),
}

LEGACY_RESTORE_PROMPT_FILES = {
    "restore_workflow_prompt_llm_solo.py": "restore_workflow_prompt_llm.py",
}


def normalize_restore_prompt_file(value) -> str:
    filename = str(value or "").strip()
    migrated = LEGACY_RESTORE_PROMPT_FILES.get(filename, filename)
    if migrated != filename:
        print(
            f"[WORKFLOW_PROFILE] 레거시 복원 프롬프트 이름 이관: "
            f"{filename!r} -> {migrated!r}"
        )
    return migrated


def normalize_illustration_workflow_type(value, *, fallback: str = ILLUST_V3) -> str:
    normalized = str(value or "").strip().lower()
    if normalized in ILLUSTRATION_WORKFLOW_TYPES:
        return normalized
    print(
        f"[WORKFLOW_PROFILE] 지원하지 않는 삽화 워크플로우 타입: "
        f"{value!r}; {fallback!r} 사용"
    )
    return fallback


def normalize_asset_workflow_type(value, *, fallback: str = ASSET_ILXL) -> str:
    normalized = str(value or "").strip().lower()
    normalized = _LEGACY_ASSET_TYPES.get(normalized, normalized)
    if normalized in ASSET_WORKFLOW_TYPES:
        return normalized
    print(
        f"[WORKFLOW_PROFILE] 지원하지 않는 에셋 워크플로우 타입: "
        f"{value!r}; {fallback!r} 사용"
    )
    return fallback


def infer_legacy_illustration_workflow_type(config: dict) -> str:
    """새 선택 키가 없는 기존 config를 공급자/저장 포맷에서 이관한다."""
    provider = str(config.get("illustration_provider") or "comfy").strip().lower()
    if provider == "chansub":
        return ILLUST_CHANSUB
    return ILLUST_V3


def illustration_provider_mode(workflow_type: str) -> str:
    workflow_type = normalize_illustration_workflow_type(workflow_type)
    if workflow_type == ILLUST_CHANSUB:
        return "chansub"
    if workflow_type == ILLUST_CHANSUB_V3_ANIMA:
        return "hybrid"
    return "comfy"


def illustration_prompt_format(workflow_type: str, provider: str | None = None) -> str:
    """선택 프로필과 실제 실행 공급자에 맞는 후속 빌더 형식을 반환한다."""
    workflow_type = normalize_illustration_workflow_type(workflow_type)
    actual_provider = str(provider or illustration_provider_mode(workflow_type)).strip().lower()
    if actual_provider == "chansub":
        return "chansub"
    return "v3"


def illustration_providers(workflow_type: str) -> tuple[str, ...]:
    workflow_type = normalize_illustration_workflow_type(workflow_type)
    if workflow_type == ILLUST_CHANSUB:
        return ("chansub",)
    if workflow_type == ILLUST_CHANSUB_V3_ANIMA:
        return ("comfy", "chansub")
    return ("comfy",)


def illustration_provider_for_slot(workflow_type: str, slot_index: int) -> str:
    """하이브리드에서는 1번 로컬, 2번 챈섭 순으로 장면을 교대 분배한다."""
    providers = illustration_providers(workflow_type)
    try:
        index = max(1, int(slot_index))
    except (TypeError, ValueError) as exc:
        print(
            f"[WORKFLOW_PROFILE] 삽화 슬롯 인덱스 변환 실패: "
            f"value={slot_index!r}, error={exc}; 1 사용"
        )
        index = 1
    return providers[(index - 1) % len(providers)]


def illustration_local_profile(workflow_type: str) -> str | None:
    workflow_type = normalize_illustration_workflow_type(workflow_type)
    if workflow_type in ILLUSTRATION_LOCAL_PROFILES:
        return workflow_type
    if workflow_type == ILLUST_CHANSUB_V3_ANIMA:
        return ILLUST_V3_ANIMA
    return None


def is_moss_workflow_source(workflow_source_path: str) -> bool:
    """MOSS 워크플로우 파일명인지 확인한다(SnapRef Moss 레퍼런스 지원)."""
    name = str(workflow_source_path or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return "moss" in name


MODEL_FAMILIES = ("anima", "moss")


def illustration_model_family(
    workflow_type: str, workflow_source_path: str = "", selected: str = ""
) -> str:
    """그림 모델 선택값을 돌려준다.

    MOSS는 v3_anima 프로필에서만 동작하므로 나머지 프로필(ANIMA+ILXL, 챈섭,
    챈섭+ANIMA)은 항상 ANIMA 계열로 확정한다. v3_anima에서는 사용자가 고른
    계열이 있으면 그 값을 따르고, 선택값이 없는 예전 프리셋만 파일명에서 이관한다.
    """
    if normalize_illustration_workflow_type(workflow_type) != ILLUST_V3_ANIMA:
        return "anima"
    family = str(selected or "").strip().lower()
    if family in MODEL_FAMILIES:
        return family
    return "moss" if is_moss_workflow_source(workflow_source_path) else "anima"


def sync_illustration_toggles_to_model(
    toggles: dict,
    workflow_type: str,
    workflow_source_path: str = "",
    model_family: str = "",
) -> dict:
    """최상위 그림 모델 설정에 맞춰 삽화 프롬프트 토글을 동기화한다.

    그림 모델 설정이 ANIMA 계열이면 프롬프트 설정도 ANIMA로 고정하고,
    MOSS 전용 출력 모드(만화 삽화)가 남아 있으면 일반 삽화로 자동 전환한다.
    """
    family = illustration_model_family(
        workflow_type, workflow_source_path, model_family
    )
    toggles["prompt_format"] = illustration_prompt_format(workflow_type)
    toggles["illustration_model_family"] = family
    if family != "moss" and toggles.get("illustration_output_mode") in (
        "manga", "manga_both", "manga_simple", "manga_secondary_simple"
    ):
        prev_mode = toggles.get("illustration_output_mode")
        was_manga_both = prev_mode == "manga_both"
        toggles["illustration_output_mode"] = (
            "illustration_secondary_simple"
            if prev_mode == "manga_secondary_simple"
            else "illustration_simple"
            if prev_mode == "manga_simple"
            else "illustration"
        )
        toggles["illustration_enabled"] = True
        if was_manga_both and "original_asset_enabled" not in toggles:
            toggles["original_asset_enabled"] = True
    return toggles


def illustration_capabilities(
    workflow_type: str,
    chansub_workflow_type: str = "anima",
    workflow_source_path: str = "",
    model_family: str = "",
) -> dict:
    """UI와 서버 검증이 공유하는 삽화 옵션 기능표."""
    workflow_type = normalize_illustration_workflow_type(workflow_type)
    chansub_family = str(chansub_workflow_type or "anima").strip().lower()
    if chansub_family not in ("anima", "sdxl"):
        print(
            f"[WORKFLOW_PROFILE] 알 수 없는 챈섭 계열: {chansub_workflow_type!r}; "
            "anima 사용"
        )
        chansub_family = "anima"

    if workflow_type == ILLUST_V3:
        capabilities = {
            "anima_presets": True,
            "sdxl_presets": True,
            "ipadapter": True,
            "local_advanced": True,
            "chansub_advanced": False,
            "multi_char_mask": True,
            "v1_limited": False,
        }
    elif workflow_type == ILLUST_V3_ANIMA:
        capabilities = {
            "anima_presets": True,
            "sdxl_presets": False,
            "ipadapter": False,
            "local_advanced": True,
            "chansub_advanced": False,
            "multi_char_mask": True,
            "v1_limited": False,
        }
    elif workflow_type == ILLUST_CHANSUB:
        capabilities = {
            "anima_presets": chansub_family == "anima",
            "sdxl_presets": chansub_family == "sdxl",
            "ipadapter": False,
            "local_advanced": False,
            "chansub_advanced": True,
            "multi_char_mask": False,
            "v1_limited": False,
        }
    else:
        # 하이브리드는 사용자가 승인한 교집합 정책: 챈섭 ANIMA에서 쓸 수 있는
        # 프리셋/이미지 크기만 편집하고 로컬 전용 고급 옵션은 회색 처리한다.
        capabilities = {
            "anima_presets": True,
            "sdxl_presets": False,
            "ipadapter": False,
            "local_advanced": False,
            "chansub_advanced": True,
            "multi_char_mask": False,
            "v1_limited": False,
        }
    # The family follows the selected model, with filename fallback for old presets.
    family = illustration_model_family(workflow_type, workflow_source_path, model_family)
    capabilities["model_family"] = family
    capabilities["moss"] = family == "moss"
    capabilities["moss_reference"] = capabilities["moss"] and MOSS_REFERENCE_ENABLED
    return capabilities


def asset_capabilities(workflow_type: str) -> dict:
    workflow_type = normalize_asset_workflow_type(workflow_type)
    moss = workflow_type == ASSET_MOSS
    moss_reference = moss and MOSS_REFERENCE_ENABLED
    return {
        "ilxl": workflow_type in (ASSET_ILXL, ASSET_ANIMA_ILXL),
        "anima": workflow_type in (ASSET_ANIMA_ILXL, ASSET_ANIMA_ONLY),
        "moss": moss,
        "moss_reference": moss_reference,
        "reference": workflow_type in (ASSET_ANIMA_ILXL, ASSET_ANIMA_ONLY) or moss_reference,
        "dual": workflow_type == ASSET_ANIMA_ILXL,
        "pose": workflow_type == ASSET_ILXL,
        "ipadapter": workflow_type == ASSET_ILXL,
        "face_lora": workflow_type in (ASSET_ANIMA_ILXL, ASSET_ANIMA_ONLY),
        "seed": workflow_type in (ASSET_ANIMA_ILXL, ASSET_ANIMA_ONLY, ASSET_MOSS),
    }


def restore_families(workflow_type: str) -> tuple[str, ...]:
    workflow_type = normalize_illustration_workflow_type(workflow_type)
    if workflow_type == ILLUST_CHANSUB:
        return ("chansub",)
    if workflow_type == ILLUST_CHANSUB_V3_ANIMA:
        # 하이브리드는 실제 빌더가 로컬 V3와 챈섭으로 분리되므로 양쪽에서
        # 유효한 복원 프롬프트만 노출한다.
        return ("v3", "chansub")
    return ("v3",)


def restore_family(workflow_type: str) -> str:
    """API/UI 표시용 복원 계열 문자열을 반환한다."""
    return "+".join(restore_families(workflow_type))


def compatible_restore_prompt_files(workflow_type: str, files: Iterable[str]) -> list[str]:
    required_families = frozenset(restore_families(workflow_type))
    return [
        normalize_restore_prompt_file(filename)
        for filename in files
        if required_families.issubset(
            RESTORE_PROMPT_COMPATIBILITY.get(
                normalize_restore_prompt_file(filename),
                frozenset(),
            )
        )
    ]


def is_restore_prompt_compatible(filename: str, workflow_type: str) -> bool:
    if not str(filename or "").strip():
        return True
    normalized = normalize_restore_prompt_file(filename)
    return normalized in compatible_restore_prompt_files(workflow_type, [normalized])


def _normalize_illustration_source_paths(
    config: dict,
    illustration_type: str,
) -> dict:
    """기존 경로만 정규화하고 배포 파일명을 임의로 만들지 않는다.

    배포 워크플로우의 파일명과 절대경로는 Comfy 워크플로우 라이브러리가
    관리한다. 구 설정의 단일 경로는 현재 선택된 로컬 프로필에만 승계한다.
    """
    raw_paths = config.get("illustration_workflow_source_paths")
    paths = copy.deepcopy(raw_paths) if isinstance(raw_paths, dict) else {}
    normalized = {
        profile: str(paths.get(profile) or "")
        for profile in ILLUSTRATION_LOCAL_PROFILES
    }
    legacy_path = str(config.get("comfy_workflow_source_path") or "").strip()
    local_profile = illustration_local_profile(illustration_type)
    retired = config.get("illustration_workflow_type") == "v1" or (config.get("illustration_context_toggles") or {}).get("prompt_format") == "v1"
    if local_profile and legacy_path and not retired and not normalized[local_profile].strip():
        normalized[local_profile] = legacy_path
    return normalized


def normalize_workflow_config(config: dict) -> dict:
    """설정 dict를 제자리에서 새 프로필 계약으로 정규화한다."""
    raw_type = config.get("illustration_workflow_type")
    if raw_type in (None, ""):
        raw_type = infer_legacy_illustration_workflow_type(config)
    illustration_type = normalize_illustration_workflow_type(raw_type)
    config["illustration_workflow_source_paths"] = _normalize_illustration_source_paths(
        config,
        illustration_type,
    )
    config["illustration_workflow_type"] = illustration_type
    local_source = illustration_local_profile(illustration_type)
    local_source_path = (
        config["illustration_workflow_source_paths"].get(local_source, "")
        if local_source else ""
    )
    config["illustration_model_family"] = illustration_model_family(
        illustration_type,
        local_source_path,
        config.get("illustration_model_family"),
    )
    config["illustration_provider"] = illustration_provider_mode(illustration_type)
    config["restore_prompt_file"] = normalize_restore_prompt_file(
        config.get("restore_prompt_file")
    )

    if illustration_type == ILLUST_CHANSUB_V3_ANIMA:
        config["chansub_workflow_type"] = "anima"
    elif str(config.get("chansub_workflow_type") or "").strip().lower() not in ("anima", "sdxl"):
        print(
            f"[WORKFLOW_PROFILE] 잘못된 chansub_workflow_type: "
            f"{config.get('chansub_workflow_type')!r}; anima 사용"
        )
        config["chansub_workflow_type"] = "anima"

    toggles = config.get("illustration_context_toggles")
    if not isinstance(toggles, dict):
        print(
            f"[WORKFLOW_PROFILE] illustration_context_toggles가 객체가 아님: "
            f"{type(toggles).__name__}; 새 객체 사용"
        )
        toggles = {}
        config["illustration_context_toggles"] = toggles
    sync_illustration_toggles_to_model(
        toggles,
        illustration_type,
        local_source_path,
        config["illustration_model_family"],
    )

    local_profile = illustration_local_profile(illustration_type)
    if local_profile:
        source_path = config["illustration_workflow_source_paths"].get(local_profile, "")
        if source_path:
            config["comfy_workflow_source_path"] = source_path

    config["asset_workflow_type"] = normalize_asset_workflow_type(
        config.get("asset_workflow_type")
    )
    return config


def active_illustration_source_path(config: dict, workflow_type: str | None = None) -> str:
    profile = normalize_illustration_workflow_type(
        workflow_type or config.get("illustration_workflow_type")
    )
    local_profile = illustration_local_profile(profile)
    if not local_profile:
        print(f"[WORKFLOW_PROFILE] 로컬 소스가 없는 삽화 프로필: {profile}")
        return ""
    paths = config.get("illustration_workflow_source_paths") or {}
    if not isinstance(paths, dict):
        print(
            f"[WORKFLOW_PROFILE] illustration_workflow_source_paths가 객체가 아님: "
            f"{type(paths).__name__}"
        )
        return ""
    source_path = str(paths.get(local_profile) or "").strip()
    if not source_path:
        print(f"[WORKFLOW_PROFILE] 삽화 소스 경로가 비어 있음: profile={local_profile}")
    return source_path
