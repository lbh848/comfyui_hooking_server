"""Settings adapter for the existing distribution workflow validation engine."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app_paths import config_root
from json_store import write_json_atomic
from settings_store import SettingsConflict


# Use the original application's explicit workflow bindings, not filename guesses.
CLOUD_INSTALL_UNSUPPORTED_BINDINGS = frozenset({
    "gemma4_workflow_source_path",
    "qwen4_strata_workflow_source_path",
})

WORKFLOW_GROUPS = {
    "illustration_workflow_source_paths.v1": ("삽화", "V1 계열"),
    "illustration_workflow_source_paths.v3": ("삽화", "ANIMA+ILXL"),
    "illustration_workflow_source_paths.v3_anima": ("삽화", "ANIMA"),
    "workflow_pack_extra_paths.illustration_anima_fast": ("삽화", "ANIMA"),
    "workflow_pack_extra_paths.illustration_anima_fast_8gb": ("삽화", "ANIMA"),
    "asset_workflow_source_path": ("에셋", "ILXL"),
    "anima_asset_workflow_source_path": ("에셋", "ANIMA+ILXL"),
    "anima_only_asset_workflow_source_path": ("에셋", "ANIMA"),
    "moss_asset_workflow_source_path": ("에셋", "MOSS"),
    "workflow_pack_extra_paths.anima_rgba_asset": ("에셋", "ANIMA"),
    "workflow_pack_extra_paths.asset_moss_8step": ("에셋", "MOSS"),
    "workflow_pack_extra_paths.asset_moss_4step": ("에셋", "MOSS"),
    "workflow_pack_extra_paths.asset_moss_4step_v1_1": ("에셋", "MOSS"),
    "workflow_pack_extra_paths.asset_moss_4step_rgba": ("에셋", "MOSS"),
    "workflow_pack_extra_paths.asset_moss_4step_rgba_v1_1": ("에셋", "MOSS"),
    "workflow_pack_extra_paths.asset_moss_50step": ("에셋", "MOSS"),
    "bg_anima_only_asset_workflow_source_path": ("배경", "ANIMA"),
    "bg_moss_asset_workflow_source_path": ("배경", "MOSS"),
    "workflow_pack_extra_paths.bg_asset_moss_8step": ("배경", "MOSS"),
    "workflow_pack_extra_paths.bg_asset_moss_4step": ("배경", "MOSS"),
    "workflow_pack_extra_paths.bg_asset_moss_4step_v1_1": ("배경", "MOSS"),
    "workflow_pack_extra_paths.illustration_anima_rgba": ("삽화", "ANIMA"),
    "workflow_pack_extra_paths.illustration_dual_vae": ("삽화", "ANIMA"),
    "workflow_pack_extra_paths.illustration_moss_8step": ("삽화", "MOSS"),
    "workflow_pack_extra_paths.illustration_moss_4step": ("삽화", "MOSS"),
    "workflow_pack_extra_paths.illustration_moss_4step_v1_1": ("삽화", "MOSS"),
    "workflow_pack_extra_paths.illustration_moss_4step_rgba": ("삽화", "MOSS"),
    "workflow_pack_extra_paths.illustration_moss_4step_rgba_v1_1": ("삽화", "MOSS"),
    "anima_inpainting_workflow_source_path": ("이미지 편집", "ANIMA 인페인팅"),
    "lora_training_workflow_source_paths.anima": ("LoRA 학습", "ANIMA"),
    "lora_training_workflow_source_paths.sdxl": ("LoRA 학습", "ILXL"),
    "style_lora_training_workflow_source_paths.anima": ("LoRA 학습", "ANIMA"),
    "style_lora_training_workflow_source_paths.sdxl": ("LoRA 학습", "ILXL"),
    "lora_training_workflow_source_paths.moss": ("LoRA 학습", "MOSS"),
    "workflow_pack_extra_paths.lora_training_moss_v2": ("LoRA 학습", "MOSS"),
    "style_lora_training_workflow_source_paths.moss": ("LoRA 학습", "MOSS"),
    "workflow_pack_extra_paths.lora_training_anima_v2": ("LoRA 학습", "ANIMA"),
    "workflow_pack_extra_paths.lora_training_anima_v2_1": ("LoRA 학습", "ANIMA"),
    "workflow_pack_extra_paths.style_lora_training_anima_v2": ("LoRA 학습", "ANIMA"),
    "workflow_pack_extra_paths.style_lora_training_moss_v2": ("LoRA 학습", "MOSS"),
    "workflow_pack_extra_paths.lora_training_moss_sft_v2": ("LoRA 학습", "MOSS"),
    "workflow_pack_extra_paths.style_lora_training_moss_sft_v2": ("LoRA 학습", "MOSS"),
    "face_extract_workflow_source_path": ("공통", "얼굴 추출"),
    "video_workflow_source_paths.i2v": ("영상", "H3 · I2V"),
    "video_workflow_source_paths.i2v_fast": ("영상", "H3 · I2V"),
    "video_workflow_source_paths.first_last": ("영상", "H3 · FLF2V"),
    "video_workflow_source_paths.first_last_fast": ("영상", "H3 · FLF2V"),
    "video_workflow_source_paths.ref2v": ("영상", "H3 · REF2V"),
    "video_workflow_source_paths.ref2v_fast": ("영상", "H3 · REF2V"),
    "tag_analysis_workflow_source_path": ("공통", "태그 분석"),
    "utility_workflow_source_path": ("공통", "삽화 유틸리티"),
    "debug_workflow_source_path": ("공통", "디버깅"),
    "gemma4_workflow_source_path": ("공통", "Gemma4 이미지 분석"),
    "qwen4_strata_workflow_source_path": ("공통", "Qwen4 35B-A3B (Strata)"),
    "workflow_pack_extra_paths.experimental_seethrough_bf16": ("실험적", "See-through"),
    "workflow_pack_extra_paths.experimental_seethrough_nf4": ("실험적", "See-through"),
}


def default_workflow_groups(items: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[str]] = {}
    for item in items:
        paths = ({("미분류", "사용자 워크플로우")} if item.get("source") == "local" else
                 {WORKFLOW_GROUPS[binding] for binding in item.get("bindings", []) if binding in WORKFLOW_GROUPS})
        if not paths:
            paths = {("삽화", "기본")} if "comfy_workflow_source_path" in item.get("bindings", []) else {("기타", "미분류")}
        for path in sorted(paths):
            grouped.setdefault(path, []).append(item["id"])
    order = {name: index for index, name in enumerate(("삽화", "에셋", "배경", "이미지 편집", "LoRA 학습", "영상", "공통", "실험적", "기타", "미분류"))}
    return [{"id": "default-" + hashlib.sha256((category + "/" + name).encode()).hexdigest()[:16],
             "category": category, "name": name, "itemIds": identities}
            for (category, name), identities in sorted(grouped.items(), key=lambda item: (order[item[0][0]], item[0][1]))]


class WorkflowGroups:
    def __init__(self, project_root: Path):
        self.path = config_root(project_root) / "workflow-groups.json"

    @staticmethod
    def validate(value: dict) -> dict:
        if not isinstance(value, dict) or set(value) != {"groups"} or not isinstance(value["groups"], list) or len(value["groups"]) > 100:
            raise ValueError("워크플로우 그룹 형식을 확인하세요. 그룹은 최대 100개까지 만들 수 있습니다.")
        groups, identities, names = [], set(), set()
        for group in value["groups"]:
            if (not isinstance(group, dict) or not {"id", "name", "itemIds"} <= set(group) <= {"id", "category", "name", "itemIds"}
                    or not isinstance(group["id"], str) or not 1 <= len(group["id"]) <= 100
                    or not isinstance(group["name"], str) or not 1 <= len(group["name"].strip()) <= 80
                    or not isinstance(group["itemIds"], list) or not 1 <= len(group["itemIds"]) <= 1000
                    or not all(isinstance(item, str) and 0 < len(item) <= 200 for item in group["itemIds"])):
                raise ValueError("그룹 이름과 포함할 워크플로우를 확인하세요.")
            category = group.get("category", "사용자 그룹")
            if not isinstance(category, str) or not 1 <= len(category.strip()) <= 80:
                raise ValueError("상위 그룹 이름은 1~80자로 입력하세요.")
            category, name = category.strip(), group["name"].strip()
            group_name = (category.casefold(), name.casefold())
            if group["id"] in identities or group_name in names:
                raise ValueError("같은 상위 그룹 안에 동일한 하위 그룹 이름이 있습니다.")
            identities.add(group["id"])
            names.add(group_name)
            groups.append({"id": group["id"], "category": category, "name": name, "itemIds": list(dict.fromkeys(group["itemIds"]))})
        return {"groups": groups}

    def read(self) -> tuple[dict, str]:
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return {"groups": []}, '"empty"'
        value = self.validate(json.loads(raw))
        return value, '"' + hashlib.sha256(raw).hexdigest() + '"'

    def save(self, value: dict, revision: str) -> tuple[dict, str]:
        value = self.validate(value)
        _, current = self.read()
        if revision != current:
            raise SettingsConflict
        write_json_atomic(self.path, value)
        return self.read()


class WorkflowGroupMoveBlocked(ValueError):
    """A group update attempted to move a distributed workflow."""


def _group_key(group: dict) -> tuple[str, str]:
    aliases = {"이미지 편집": "편집", "LoRA 학습": "학습", "공통": "유틸리티", "에셋 및 수정": "에셋", "배경 에셋": "배경"}
    return aliases.get(group["category"], group["category"]).casefold(), group["name"].casefold()


def effective_workflow_groups(catalog: dict, saved: list[dict]) -> list[dict]:
    """Keep pack classifications authoritative and overlay only local memberships."""
    pack_ids = {item["id"] for item in catalog["items"] if item["source"] == "pack"}
    pack_local_ids = {
        _local_workflow_id(relative)
        for item in catalog["items"]
        if item["source"] == "pack"
        for relative in item.get("localPaths", [])
    }
    result = []
    by_key = {}
    assigned_local = {
        identity for group in saved for identity in group["itemIds"]
        if identity.startswith("local:") and identity not in pack_local_ids
    }
    for group in catalog["defaultGroups"]:
        identities = [identity for identity in group["itemIds"] if identity in pack_ids or identity not in assigned_local]
        if identities:
            value = {**group, "itemIds": identities}
            result.append(value)
            by_key[_group_key(value)] = value
    for group in saved:
        identities = [
            identity for identity in group["itemIds"]
            if identity.startswith("local:") and identity not in pack_local_ids
        ]
        if not identities:
            continue
        target = by_key.get(_group_key(group))
        if target is None:
            # Saved IDs may collide with a now-restored default group.
            identity = group["id"]
            if any(value["id"] == identity for value in result):
                identity = "local-group-" + hashlib.sha256(json.dumps(_group_key(group)).encode()).hexdigest()
            target = {**group, "id": identity, "itemIds": []}
            result.append(target)
            by_key[_group_key(group)] = target
        target["itemIds"] = list(dict.fromkeys([*target["itemIds"], *identities]))
    return result


def validate_workflow_group_move(catalog: dict, value: dict, previous: dict) -> dict:
    value = WorkflowGroups.validate(value)
    def memberships(groups, identity):
        return {_group_key(group) for group in groups if identity in group["itemIds"]}
    for item in catalog["items"]:
        if item["source"] == "pack" and memberships(value["groups"], item["id"]) != memberships(catalog["defaultGroups"], item["id"]):
            raise WorkflowGroupMoveBlocked("배포 워크플로우의 그룹은 변경할 수 없습니다. 사용자 워크플로우만 이동하세요.")
    known = {item["id"] for item in catalog["items"]}
    for group in value["groups"]:
        for identity in group["itemIds"]:
            if identity not in known and (not identity.startswith("local:") or memberships(value["groups"], identity) != memberships(previous["groups"], identity)):
                raise ValueError("이동할 사용자 워크플로우를 찾을 수 없습니다. 목록을 새로고침하세요.")
    return {"groups": effective_workflow_groups(catalog, value["groups"])}


def _latest_release(library: dict) -> dict:
    releases = library.get("releases", [])
    releases = [release for release in releases if isinstance(release.get("release_version"), str)
                and release["release_version"].startswith("v") and release["release_version"][1:].isdigit()]
    return max(releases, key=lambda item: int(item["release_version"][1:])) if releases else {"release_version": "", "items": []}


def _local_workflow_id(relative: str) -> str:
    return "local:" + hashlib.sha256(relative.encode("utf-8")).hexdigest()


def delete_local_workflow(service, *, identity: str, revision: str) -> dict:
    """Delete one catalogued user JSON, without inspecting or changing models."""
    from comfy_installer.workflow_library import WorkflowLibraryError

    if not isinstance(identity, str) or not identity.startswith("local:"):
        raise ValueError("삭제할 사용자 워크플로우를 선택하세요. 배포 워크플로우는 정리를 이용하세요.")
    if not isinstance(revision, str) or not revision:
        raise ValueError("삭제할 워크플로우를 먼저 확인하세요. 목록을 새로고침하세요.")
    library = service.workflow_library_status()
    source = next((file for file in library.get("workflow_files", [])
                   if _local_workflow_id(file["relative_path"]) == identity), None)
    if source is None:
        raise WorkflowLibraryError("삭제할 사용자 워크플로우를 찾을 수 없습니다. 목록을 새로고침하세요.")
    if any(item.get("sha256") == source["sha256"] for item in _latest_release(library).get("items", [])):
        raise WorkflowLibraryError("배포 워크플로우는 삭제할 수 없습니다. 정리를 이용하세요.")
    root = Path(library["user_root"]).resolve()
    target = root / source["relative_path"]
    if (not root.is_relative_to(service.comfy_root.resolve())
            or not target.resolve().is_relative_to(root) or target.suffix.casefold() != ".json"):
        raise WorkflowLibraryError("워크플로우 폴더 밖의 파일은 삭제할 수 없습니다.")
    if source["sha256"] != revision or hashlib.sha256(target.read_bytes()).hexdigest() != revision:
        raise WorkflowLibraryError("워크플로우가 변경되었습니다. 목록을 새로고침한 뒤 다시 확인하세요.")
    target.unlink()
    return {"deleted": identity}


def _local_workflow_models(service, library: dict, relative: str) -> dict:
    """Resolve a user workflow's model dependencies from the project manifest.

    User workflows are not part of the encrypted pack, so they have no
    ``model_ids`` entry. Reading the JSON directly still lets the catalog show
    which bundled models are missing and enables the model install action.
    """
    from comfy_installer.model_installer import missing_models
    from comfy_installer.pack_cli import WorkflowPackError, _workflow_model_ids

    blocked = {
        "modelsInstalled": False, "modelCount": None, "modelBytes": None,
        "missingModelCount": None, "missingModelBytes": None,
        "installBlockedReason": "사용자 워크플로우에는 자동 설치할 필수 모델 목록이 없습니다.",
    }
    manifest = getattr(service, "manifest", None)
    if not isinstance(getattr(manifest, "models", None), list):
        return blocked
    user_root = library.get("user_root") if isinstance(library, dict) else None
    if not isinstance(user_root, (str, Path)):
        return blocked
    try:
        model_ids = _workflow_model_ids(Path(user_root) / relative, service.manifest)
    except (WorkflowPackError, OSError) as exc:
        return {**blocked, "installBlockedReason": str(exc)}
    if not model_ids:
        return {**blocked, "installBlockedReason": "이 워크플로우에서 자동 설치할 모델을 찾지 못했습니다."}
    by_id = {model["id"]: model for model in service.manifest.models}
    models = [by_id[identity] for identity in model_ids if identity in by_id]
    missing = missing_models(models=models, comfy_root=service.comfy_root)
    return {
        "modelsInstalled": not missing,
        "modelCount": len(models),
        "modelBytes": sum(model["size"] for model in models),
        "missingModelCount": len(missing),
        "missingModelBytes": sum(model["size"] for model in missing),
        "installBlockedReason": "",
    }


def workflow_catalog(service) -> dict:
    library = service.workflow_library_status()
    release = _latest_release(library)
    available, skipped, error = {}, {}, ""
    from comfy_installer.service import InstallerServiceError
    if release["release_version"]:
        try:
            catalog = service.e2e_workflow_catalog()
            if catalog["release_version"] != release["release_version"]:
                raise InstallerServiceError("배포 버전이 변경되었습니다. 목록을 새로고침하세요.")
            available = {item["id"]: item for item in catalog["items"]}
            skipped = {item["id"]: item["reason"] for item in catalog.get("skipped", [])}
        except InstallerServiceError as exc:
            error = str(exc)
    items = []
    originals_by_hash = {}
    models_by_id = {}
    model_error = ""
    if any(isinstance(item.get("model_ids"), list) for item in release.get("items", [])):
        from comfy_installer.workflow_library import release_install_manifest, WorkflowLibraryError
        try:
            manifest = release_install_manifest(library_root=service.workflow_library_root, release_version=release["release_version"])
            models_by_id = {model["id"]: model for model in manifest.models}
        except (WorkflowLibraryError, OSError) as exc:
            model_error = str(exc)
    for item in release.get("items", []):
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        identity = item["id"]
        installation = {"modelsInstalled": False, "missingModelCount": None, "missingModelBytes": None,
                        "installBlockedReason": model_error or "필수 모델 목록을 확인할 수 없습니다."}
        model_ids = item.get("model_ids")
        preset_error = "\n".join(item.get("preset_model_errors", []))
        if preset_error:
            installation["installBlockedReason"] = preset_error
        if not model_error and not preset_error and isinstance(model_ids, list) and all(model_id in models_by_id for model_id in model_ids):
            from comfy_installer.strata_runtime import WORKFLOW_BINDING as STRATA_BINDING, is_strata_runtime_installed
            from comfy_installer.model_installer import missing_models
            missing = missing_models(models=[models_by_id[model_id] for model_id in model_ids], comfy_root=service.comfy_root)
            runtime_missing = identity == STRATA_BINDING and not is_strata_runtime_installed(service.comfy_root)
            installation.update(modelsInstalled=not missing and not runtime_missing, missingModelCount=len(missing),
                                missingModelBytes=sum(model["size"] for model in missing), installBlockedReason="")
        items.append({
            **installation,
            "id": identity, "name": item.get("name") or item.get("filename") or identity,
            "filename": item.get("filename", ""), "bindings": item.get("bindings", []),
            "modelCount": item.get("model_count", len(item.get("model_ids", []))),
            "modelBytes": item.get("model_bytes", 0),
            "source": "pack", "localPaths": [], "integrityBlockedReason": "",
            "cloudInstallBlockedReason": (
                "로컬 전용 LLM 워크플로우는 클라우드(Modal) 설치 대상이 아닙니다."
                if identity in CLOUD_INSTALL_UNSUPPORTED_BINDINGS
                else ""
            ),
            "e2eProfiles": available.get(identity, {}).get("e2e_profiles", []),
            "e2eBlockedReason": error or skipped.get(identity, "") or ("" if identity in available else "E2E 검사 방법이 등록되지 않았습니다."),
        })
        if item.get("sha256"):
            originals_by_hash.setdefault(item["sha256"], items[-1])
    for file in library.get("workflow_files", []):
        relative = file["relative_path"]
        original = originals_by_hash.get(file["sha256"])
        if original is not None:
            original["localPaths"].append(relative)
            continue
        local_models = _local_workflow_models(service, library, relative)
        items.append({
            "id": _local_workflow_id(relative),
            "name": file["name"], "filename": relative, "bindings": [],
            "source": "local", "localPaths": [relative], "fileBytes": file["size"], "fileRevision": file["sha256"],
            "e2eProfiles": [],
            "e2eBlockedReason": "사용자 워크플로우는 자동 E2E 검증 대상이 아닙니다.",
            "integrityBlockedReason": "사용자 워크플로우는 비교할 팩 원본이 없어 무결성 검증 대상이 아닙니다.",
            "cloudInstallBlockedReason": (
                "하위 폴더에 있는 사용자 워크플로우는 클라우드(Modal) 설치를 지원하지 않습니다."
                if "/" in relative or "\\" in relative
                else ""
            ),
            **local_models,
        })
    cleanup = None
    cleanup_error = model_error or "필수 모델 목록을 확인할 수 없습니다."
    if models_by_id:
        from comfy_installer.workflow_cleanup import WorkflowModelCleanup
        try:
            cleanup = WorkflowModelCleanup(comfy_root=service.comfy_root, library_root=service.workflow_library_root, library=library)
            cleanup_error = ""
        except (WorkflowLibraryError, OSError, ValueError) as exc:
            cleanup_error = str(exc)
    for item in items:
        item["workflowInstalled"] = bool(item["localPaths"])
        item.update(cleanupFileCount=0, cleanupBytes=0, cleanupBlockedReason=cleanup_error)
        if item["source"] == "local":
            item["cleanupBlockedReason"] = "사용자 워크플로우에는 정리할 필수 모델 목록이 없습니다."
        elif not item["workflowInstalled"]:
            item["cleanupBlockedReason"] = "설치된 워크플로우만 모델을 정리할 수 있습니다."
        elif cleanup is not None:
            try:
                plan = cleanup.plan(release_version=release["release_version"], selected_item_ids=[item["id"]])
                item.update(cleanupFileCount=len(plan["removable"]), cleanupBytes=plan["removableBytes"],
                            cleanupBlockedReason="")
            except (WorkflowLibraryError, OSError) as exc:
                item["cleanupBlockedReason"] = str(exc)
    return {"releaseVersion": release["release_version"], "items": items, "defaultGroups": default_workflow_groups(items), "e2eError": error,
            "workflowFolder": library.get("user_root", ""), "folderError": library.get("workflow_files_error", "")}


def workflow_selection(body: dict, *, allow_local: bool = False) -> tuple[str, list[str]]:
    release, selected = body.get("releaseVersion"), body.get("selectedItemIds")
    if (not isinstance(release, str) or not release
            or not isinstance(selected, list) or not 1 <= len(selected) <= 1000
            or not all(isinstance(value, str) and 0 < len(value) <= 200 for value in selected)):
        raise ValueError("검사할 배포 워크플로우를 하나 이상 선택하세요.")
    local = [identity for identity in selected if identity.startswith("local:")]
    if local and not allow_local:
        raise ValueError("사용자 워크플로우는 팩 검증 대상이 아닙니다. 팩 워크플로우를 선택하세요.")
    if local and len(selected) != 1:
        raise ValueError("사용자 워크플로우는 하나씩 선택하세요.")
    return release, list(dict.fromkeys(selected))


def prepare_workflow_for_cloud_install(service, *, release_version: str, selected_item_ids: list[str]) -> str:
    """Ensure the selected workflow JSON exists in SOYA_USER and return its filename."""
    from comfy_installer.configurator import apply_repaired_workflow_bindings
    from comfy_installer.service import InstallerServiceError
    from comfy_installer.workflow_library import (
        WorkflowLibraryError,
        embedded_workflow_base_dir,
        install_managed_workflows,
        resolve_distribution_selection,
    )

    if len(selected_item_ids) != 1:
        raise ValueError("클라우드 설치할 워크플로우를 하나씩 선택하세요.")
    identity = selected_item_ids[0]
    if identity in CLOUD_INSTALL_UNSUPPORTED_BINDINGS:
        raise InstallerServiceError("로컬 전용 LLM 워크플로우는 클라우드(Modal) 설치 대상이 아닙니다.")
    if identity.startswith("local:"):
        library = service.workflow_library_status()
        source = next(
            (file for file in library.get("workflow_files", []) if _local_workflow_id(file["relative_path"]) == identity),
            None,
        )
        if source is None:
            raise WorkflowLibraryError("설치할 사용자 워크플로우를 찾을 수 없습니다. 목록을 새로고침하세요.")
        relative = str(source["relative_path"])
        if "/" in relative or "\\" in relative or Path(relative).name != relative:
            raise WorkflowLibraryError("하위 폴더에 있는 사용자 워크플로우는 클라우드(Modal) 설치를 지원하지 않습니다.")
        return Path(relative).name

    selection = resolve_distribution_selection(
        library_root=service.workflow_library_root,
        release_version=release_version,
        selected_item_ids=[identity],
    )
    source_path = Path(selection.workflow_files[0])
    target_path = embedded_workflow_base_dir(service.comfy_root) / source_path.name
    expected_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    already_installed = (
        target_path.is_file()
        and hashlib.sha256(target_path.read_bytes()).hexdigest() == expected_sha256
    )
    if not already_installed:
        installed = install_managed_workflows(
            comfy_root=service.comfy_root,
            library_root=service.workflow_library_root,
            release_version=release_version,
            selected_item_ids=[identity],
            allow_missing_models=True,
        )
        apply_repaired_workflow_bindings(
            config_path=service.config_path,
            backup_dir=service.config_backup_dir,
            comfy_root=service.comfy_root,
            workflow_bindings=installed.workflow_bindings,
        )
    return source_path.name


def inspect_workflow_cloud_status(
    service,
    *,
    release_version: str,
    selected_item_ids: list[str],
    remote_workflows_payload: dict,
    remote_models_payload: dict,
) -> dict:
    """Compare one workflow JSON and its required models against Modal remote state."""
    from comfy_installer.pack_cli import WorkflowPackError, _workflow_model_ids
    from comfy_installer.service import InstallerServiceError
    from comfy_installer.workflow_library import (
        WorkflowLibraryError,
        release_install_manifest,
        resolve_distribution_selection,
    )

    if len(selected_item_ids) != 1:
        raise ValueError("클라우드 조회할 워크플로우를 하나씩 선택하세요.")
    identity = selected_item_ids[0]
    if identity in CLOUD_INSTALL_UNSUPPORTED_BINDINGS:
        raise InstallerServiceError("로컬 전용 LLM 워크플로우는 클라우드(Modal) 대상이 아닙니다.")

    library = service.workflow_library_status()
    model_error = ""
    models_by_id: dict[str, dict] = {}
    model_ids: list[str] | None = None

    if identity.startswith("local:"):
        source = next(
            (file for file in library.get("workflow_files", []) if _local_workflow_id(file["relative_path"]) == identity),
            None,
        )
        if source is None:
            raise WorkflowLibraryError("조회할 사용자 워크플로우를 찾을 수 없습니다. 목록을 새로고침하세요.")
        relative = str(source["relative_path"])
        if "/" in relative or "\\" in relative or Path(relative).name != relative:
            raise WorkflowLibraryError("하위 폴더에 있는 사용자 워크플로우는 클라우드(Modal) 조회를 지원하지 않습니다.")
        filename = Path(relative).name
        name = str(source.get("name") or filename)
        expected_sha256 = str(source.get("sha256") or "")
        manifest = getattr(service, "manifest", None)
        if isinstance(getattr(manifest, "models", None), list):
            models_by_id = {str(model["id"]): model for model in manifest.models}
            try:
                resolved_ids = _workflow_model_ids(Path(library["user_root"]) / relative, manifest)
                model_ids = [str(model_id) for model_id in resolved_ids]
            except (WorkflowPackError, OSError) as exc:
                model_error = str(exc)
        else:
            model_error = "필수 모델 목록을 확인할 수 없습니다."
    else:
        selection = resolve_distribution_selection(
            library_root=service.workflow_library_root,
            release_version=release_version,
            selected_item_ids=[identity],
        )
        releases = library.get("releases", [])
        release = next(
            (item for item in releases if item.get("release_version") == release_version),
            None,
        ) or _latest_release(library)
        pack_item = next(
            (item for item in release.get("items", []) if isinstance(item, dict) and item.get("id") == identity),
            None,
        )
        source_path = Path(selection.workflow_files[0])
        filename = source_path.name
        name = str((pack_item or {}).get("name") or filename)
        expected_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
        try:
            manifest = release_install_manifest(
                library_root=service.workflow_library_root,
                release_version=release_version,
            )
            models_by_id = {str(model["id"]): model for model in manifest.models}
        except (WorkflowLibraryError, OSError) as exc:
            model_error = str(exc)
        raw_model_ids = (pack_item or {}).get("model_ids")
        if not model_error and isinstance(raw_model_ids, list):
            model_ids = [str(model_id) for model_id in raw_model_ids]
        elif not model_error:
            model_error = "필수 모델 목록을 확인할 수 없습니다."

    remote_files = remote_workflows_payload.get("remote_files")
    remote_wf = remote_files.get(filename) if isinstance(remote_files, dict) else None
    workflow_error = ""
    if not isinstance(remote_wf, dict):
        workflow_sync_state = "missing"
        workflow_installed = False
    elif remote_wf.get("valid") is not True:
        workflow_sync_state = "invalid"
        workflow_installed = False
        workflow_error = str(remote_wf.get("error") or "원격 JSON 검증 실패")
    elif str(remote_wf.get("sha256") or "") == expected_sha256:
        workflow_sync_state = "synced"
        workflow_installed = True
    else:
        workflow_sync_state = "different"
        workflow_installed = True

    remote_model_items = remote_models_payload.get("items")
    remote_by_id = {
        str(item.get("id") or ""): item
        for item in (remote_model_items if isinstance(remote_model_items, list) else [])
        if isinstance(item, dict) and item.get("id")
    }

    model_entries: list[dict] = []
    model_count: int | None = None
    installed_model_count: int | None = None
    missing_model_count: int | None = None
    missing_model_bytes: int | None = None
    models_installed: bool | None = None

    if model_ids is not None:
        model_count = 0
        installed_model_count = 0
        missing_model_count = 0
        missing_model_bytes = 0
        for mid in dict.fromkeys(model_ids):
            meta = models_by_id.get(mid)
            if meta is None:
                model_error = model_error or f"모델 메타데이터를 찾을 수 없습니다: {mid}"
                continue
            model_count += 1
            expected_size = int(meta.get("size") or 0)
            remote_entry = remote_by_id.get(mid)
            remote_size = int(remote_entry.get("remote_size") or 0) if isinstance(remote_entry, dict) else 0
            if isinstance(remote_entry, dict) and remote_entry.get("state") == "present":
                if remote_entry.get("size_match") is True:
                    status = "present"
                    installed_model_count += 1
                else:
                    status = "size_mismatch"
                    missing_model_count += 1
                    missing_model_bytes += expected_size
            else:
                status = "missing"
                missing_model_count += 1
                missing_model_bytes += expected_size
            model_entries.append(
                {
                    "id": mid,
                    "path": str(meta.get("relative_path") or mid),
                    "size": expected_size,
                    "remoteSize": remote_size,
                    "status": status,
                }
            )
        models_installed = missing_model_count == 0

    if workflow_sync_state == "invalid":
        cloud_state = "invalid"
    elif workflow_sync_state == "synced" and (models_installed is True or model_count in (None, 0)):
        cloud_state = "ready"
    elif workflow_sync_state == "different" and (models_installed is True or model_count in (None, 0)):
        cloud_state = "different"
    elif workflow_installed or (installed_model_count or 0) > 0:
        cloud_state = "partial"
    else:
        cloud_state = "missing"

    return {
        "ok": True,
        "id": identity,
        "name": name,
        "filename": filename,
        "cloudState": cloud_state,
        "workflowSyncState": workflow_sync_state,
        "workflowInstalled": workflow_installed,
        "workflowError": workflow_error,
        "modelsInstalled": models_installed,
        "modelCount": model_count,
        "installedModelCount": installed_model_count,
        "missingModelCount": missing_model_count,
        "missingModelBytes": missing_model_bytes,
        "models": model_entries,
        "modelError": model_error,
        "checkedAt": str(remote_workflows_payload.get("checked_at") or ""),
    }
