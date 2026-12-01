from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import stat
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from app_paths import resolve_install_path

from .crypto import ExtractedWorkflowPack, extract_workflow_pack
from .manifest import InstallManifest, load_install_manifest
from .execution_profile import cpu_workflow_bindings


class WorkflowLibraryError(RuntimeError):
    """배포 워크플로우 보관 또는 관리 워크플로우 설치 실패."""


LogCallback = Callable[[str], None]
_RELEASE_RE = re.compile(r"^v[1-9][0-9]*$")
_STATE_FILENAME = ".soya-pack.json"
USER_WORKFLOW_DIRNAME = "SOYA_USER"
DISTRIBUTION_LIBRARY_DIRNAME = "SOYA_DISTRIBUTION"
LEGACY_USER_WORKFLOW_DIRNAME = "SOYA_개인"
LEGACY_DISTRIBUTION_LIBRARY_DIRNAME = "SOYA_배포"


@dataclass(frozen=True)
class WorkflowSelection:
    release_version: str
    selected_item_ids: tuple[str, ...]
    workflow_bindings: dict[str, str]
    model_ids: tuple[str, ...]
    workflow_files: tuple[str, ...]


def embedded_workflow_base_dir(
    comfy_root: str | os.PathLike[str],
) -> Path:
    """Canonical folder used by embedded Comfy workflow config paths."""
    return (
        Path(comfy_root).resolve()
        / "user"
        / "default"
        / "workflows"
    ).resolve()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_bytes_new(path: Path, payload: bytes) -> None:
    part = path.with_name(f"{path.name}.part-{uuid.uuid4().hex[:8]}")
    original_mode = path.stat().st_mode if path.exists() else None
    try:
        with part.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if original_mode is not None:
            _make_file_writable(path)
        os.replace(part, path)
    except Exception:
        print(
            "[COMFY_INSTALL][WORKFLOW_LIBRARY] 새 파일 저장 실패: "
            f"target={path}, part={part}"
        )
        traceback.print_exc()
        raise
    finally:
        if original_mode is not None and path.exists():
            path.chmod(original_mode)
        if part.exists():
            part.unlink()


def _write_json_new(path: Path, value: dict) -> None:
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2) + os.linesep
    ).encode("utf-8")
    _write_bytes_new(path, payload)


def _files_identical(first: Path, second: Path) -> bool:
    if first.stat().st_size != second.stat().st_size:
        return False
    return _sha256_bytes(first.read_bytes()) == _sha256_bytes(second.read_bytes())


def _mark_distribution_files_read_only(release_root: Path) -> None:
    """Protect immutable distribution originals from accidental edits."""

    current_path: Path | None = None
    try:
        for path in sorted(
            release_root.rglob("*"), key=lambda value: str(value).casefold()
        ):
            current_path = path
            if path.is_symlink():
                raise WorkflowLibraryError(
                    f"배포 원본 폴더에 심볼릭 링크가 있습니다: {path}"
                )
            if not path.is_file():
                continue
            try:
                path.resolve().relative_to(release_root.resolve())
            except ValueError as exc:
                raise WorkflowLibraryError(
                    f"배포 원본 파일이 원본 폴더 밖을 가리킵니다: {path}"
                ) from exc
            writable_bits = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
            path.chmod(path.stat().st_mode & ~writable_bits)
    except Exception as exc:
        print(
            "[COMFY_INSTALL][WORKFLOW_LIBRARY] 배포 원본 읽기 전용 "
            "설정 실패: "
            f"root={release_root}, path={current_path}, error={exc}"
        )
        traceback.print_exc()
        raise WorkflowLibraryError(
            f"배포 원본을 읽기 전용으로 보호하지 못했습니다: {exc}"
        ) from exc


def _is_read_only_file(path: Path) -> bool:
    writable_bits = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    return not bool(path.stat().st_mode & writable_bits)


def _legacy_collision_destination(source: Path, destination: Path) -> Path:
    if not destination.exists() or _files_identical(source, destination):
        return destination
    suffix = 2
    while True:
        candidate = destination.with_name(
            f"{destination.stem}__legacy_{suffix}{destination.suffix}"
        )
        if not candidate.exists() or _files_identical(source, candidate):
            return candidate
        suffix += 1


def _copy_legacy_tree(
    *,
    source_root: Path,
    destination_root: Path,
    label: str,
    log: LogCallback | None,
) -> dict:
    if not source_root.is_dir():
        return {
            "found": False,
            "source": str(source_root),
            "destination": str(destination_root),
            "copied_files": 0,
            "reused_files": 0,
            "renamed_conflicts": 0,
            "path_map": {},
            "legacy_data_preserved": True,
        }

    copied_files = 0
    reused_files = 0
    renamed_conflicts = 0
    path_map: dict[str, str] = {}
    try:
        destination_root.mkdir(parents=True, exist_ok=True)
        for source in sorted(
            source_root.rglob("*"),
            key=lambda path: str(path).casefold(),
        ):
            relative = source.relative_to(source_root)
            desired = destination_root / relative
            if source.is_symlink():
                raise WorkflowLibraryError(
                    f"{label} 레거시 폴더의 심볼릭 링크는 자동 복사하지 않습니다: "
                    f"{source}"
                )
            if source.is_dir():
                desired.mkdir(parents=True, exist_ok=True)
                continue
            if not source.is_file():
                print(
                    "[COMFY_INSTALL][WORKFLOW_LIBRARY][ASCII_MIGRATE] "
                    f"일반 파일이 아닌 항목 건너뜀: label={label}, path={source}"
                )
                continue

            desired.parent.mkdir(parents=True, exist_ok=True)
            destination = _legacy_collision_destination(source, desired)
            if destination.exists():
                reused_files += 1
            else:
                _write_bytes_new(destination, source.read_bytes())
                copied_files += 1
                if destination != desired:
                    renamed_conflicts += 1
            path_map[str(source.resolve())] = str(destination.resolve())

        message = (
            f"[워크플로우 경로 마이그레이션] {label}: "
            f"copied={copied_files}, reused={reused_files}, "
            f"conflicts={renamed_conflicts}, legacy_preserved={source_root}"
        )
        if log:
            log(message)
        else:
            print(f"[COMFY_INSTALL][WORKFLOW_LIBRARY][ASCII_MIGRATE] {message}")
        return {
            "found": True,
            "source": str(source_root),
            "destination": str(destination_root),
            "copied_files": copied_files,
            "reused_files": reused_files,
            "renamed_conflicts": renamed_conflicts,
            "path_map": path_map,
            "legacy_data_preserved": True,
        }
    except Exception as exc:
        print(
            "[COMFY_INSTALL][WORKFLOW_LIBRARY][ASCII_MIGRATE] "
            f"{label} 마이그레이션 실패: source={source_root}, "
            f"destination={destination_root}, error={exc}"
        )
        traceback.print_exc()
        if isinstance(exc, WorkflowLibraryError):
            raise
        raise WorkflowLibraryError(
            f"{label} ASCII 폴더 마이그레이션 실패: {exc}"
        ) from exc


def _archive_legacy_tree(
    *,
    source_root: Path,
    expected_parent: Path,
    archive_root: Path,
    archive_name: str,
    label: str,
    log: LogCallback | None,
) -> dict:
    if not source_root.exists():
        return {
            "archived": False,
            "source": str(source_root),
            "backup": None,
        }
    try:
        resolved_source = source_root.resolve()
        resolved_parent = expected_parent.resolve()
        if resolved_source.parent != resolved_parent:
            raise WorkflowLibraryError(
                f"{label} 레거시 폴더의 부모 경로가 예상과 다릅니다: "
                f"source={resolved_source}, expected_parent={resolved_parent}"
            )
        archive_base = archive_root.resolve()
        archive_base.mkdir(parents=True, exist_ok=True)
        destination = (archive_base / archive_name).resolve()
        try:
            destination.relative_to(archive_base)
        except ValueError as exc:
            raise WorkflowLibraryError(
                f"{label} 백업 경로가 백업 루트 밖입니다: {destination}"
            ) from exc
        if destination.exists():
            raise WorkflowLibraryError(
                f"{label} 백업 대상이 이미 존재합니다: {destination}"
            )
        os.replace(resolved_source, destination)
        message = (
            f"[워크플로우 경로 마이그레이션] {label} 레거시 폴더 백업 이동: "
            f"{destination}"
        )
        if log:
            log(message)
        else:
            print(
                "[COMFY_INSTALL][WORKFLOW_LIBRARY][ASCII_MIGRATE] "
                f"{message}"
            )
        return {
            "archived": True,
            "source": str(resolved_source),
            "backup": str(destination),
        }
    except Exception as exc:
        print(
            "[COMFY_INSTALL][WORKFLOW_LIBRARY][ASCII_MIGRATE] "
            f"{label} 레거시 폴더 백업 이동 실패; 원본을 유지합니다: "
            f"source={source_root}, archive_root={archive_root}, error={exc}"
        )
        traceback.print_exc()
        return {
            "archived": False,
            "source": str(source_root),
            "backup": None,
            "error": str(exc),
        }


def migrate_legacy_workflow_layout(
    *,
    comfy_root: str | os.PathLike[str],
    library_root: str | os.PathLike[str],
    config_path: str | os.PathLike[str],
    backup_dir: str | os.PathLike[str],
    log: LogCallback | None = None,
) -> dict:
    """한글 레거시 폴더를 ASCII 폴더로 비파괴 복사하고 설정을 전환한다."""
    comfy = Path(comfy_root).resolve()
    library = Path(library_root).resolve()
    workflows_root = comfy / "user" / "default" / "workflows"
    legacy_user_root = workflows_root / LEGACY_USER_WORKFLOW_DIRNAME
    user_root = workflows_root / USER_WORKFLOW_DIRNAME
    legacy_distribution_root = (
        library / LEGACY_DISTRIBUTION_LIBRARY_DIRNAME
    )
    distribution_root = library / DISTRIBUTION_LIBRARY_DIRNAME
    try:
        distribution = _copy_legacy_tree(
            source_root=legacy_distribution_root,
            destination_root=distribution_root,
            label="배포 라이브러리",
            log=log,
        )
        user = _copy_legacy_tree(
            source_root=legacy_user_root,
            destination_root=user_root,
            label="사용자 워크플로우",
            log=log,
        )

        from .configurator import retarget_legacy_workflow_paths

        config = retarget_legacy_workflow_paths(
            config_path=config_path,
            backup_dir=backup_dir,
            legacy_user_root=legacy_user_root,
            user_root=user_root,
            path_map=user["path_map"],
        )
        archive_root = (
            Path(backup_dir).resolve()
            / "workflow_ascii_migration"
            / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
        user_archive = (
            _archive_legacy_tree(
                source_root=legacy_user_root,
                expected_parent=workflows_root,
                archive_root=archive_root,
                archive_name="LEGACY_SOYA_USER",
                label="사용자 워크플로우",
                log=log,
            )
            if user["found"]
            else {
                "archived": False,
                "source": str(legacy_user_root),
                "backup": None,
            }
        )
        distribution_archive = (
            _archive_legacy_tree(
                source_root=legacy_distribution_root,
                expected_parent=library,
                archive_root=archive_root,
                archive_name="LEGACY_SOYA_DISTRIBUTION",
                label="배포 라이브러리",
                log=log,
            )
            if distribution["found"]
            else {
                "archived": False,
                "source": str(legacy_distribution_root),
                "backup": None,
            }
        )
        return {
            "user": {
                **{key: value for key, value in user.items() if key != "path_map"},
                "legacy_archive": user_archive,
            },
            "distribution": {
                **{
                    key: value
                    for key, value in distribution.items()
                    if key != "path_map"
                },
                "legacy_archive": distribution_archive,
            },
            "config": config,
        }
    except Exception as exc:
        print(
            "[COMFY_INSTALL][WORKFLOW_LIBRARY][ASCII_MIGRATE] "
            f"워크플로우 레이아웃 마이그레이션 실패: {exc}"
        )
        traceback.print_exc()
        if isinstance(exc, WorkflowLibraryError):
            raise
        raise WorkflowLibraryError(
            f"워크플로우 ASCII 레이아웃 마이그레이션 실패: {exc}"
        ) from exc


def _read_json_object(path: Path, label: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(
            f"[COMFY_INSTALL][WORKFLOW_LIBRARY] {label} 읽기 실패: "
            f"path={path}, error={exc}"
        )
        traceback.print_exc()
        raise WorkflowLibraryError(f"{label}을 읽을 수 없습니다: {path}") from exc
    if not isinstance(value, dict):
        raise WorkflowLibraryError(f"{label} 최상위 값이 객체가 아닙니다: {path}")
    return value


def _catalog_for_extracted(
    extracted: ExtractedWorkflowPack,
    manifest: InstallManifest,
) -> list[dict]:
    models_by_id = {str(model["id"]): model for model in manifest.models}
    catalog: list[dict] = []
    for item in extracted.workflow_items:
        item_id = str(item["id"])
        item_bindings = sorted(str(value) for value in item["bindings"])
        model_ids = tuple(
            sorted(str(value) for value in item.get("model_ids", []))
        )
        unknown_models = [
            model_id for model_id in model_ids if model_id not in models_by_id
        ]
        if unknown_models:
            raise WorkflowLibraryError(
                "프로젝트 설치 명세에 없는 고정 모델 ID가 있습니다: "
                f"item={item_id}, models={unknown_models}"
            )
        archive_name = str(item["archive_name"])
        source_path = extracted.target_dir / Path(archive_name).name
        if not source_path.is_file():
            raise WorkflowLibraryError(
                f"복호화한 워크플로우 파일이 없습니다: {source_path}"
            )
        model_bytes = sum(
            int(models_by_id[model_id]["size"]) for model_id in model_ids
        )
        catalog.append(
            {
                "id": item_id,
                "name": str(item["name"]),
                "filename": source_path.name,
                "bindings": item_bindings,
                "sha256": extracted.workflow_hashes[str(source_path)],
                "model_ids": list(model_ids),
                "model_sizes": {
                    model_id: int(models_by_id[model_id]["size"])
                    for model_id in model_ids
                },
                "model_count": len(model_ids),
                "model_bytes": model_bytes,
            }
        )
    return sorted(catalog, key=lambda item: item["name"].casefold())


def _safe_remove_stage(stage: Path, work_root: Path) -> None:
    resolved = stage.resolve()
    root = work_root.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise WorkflowLibraryError(
            f"워크플로우 스테이징 경로가 작업 루트 밖입니다: {resolved}"
        ) from exc
    if resolved == root:
        raise WorkflowLibraryError("워크플로우 작업 루트 자체는 제거할 수 없습니다.")
    if resolved.exists():
        shutil.rmtree(resolved)


def _make_file_writable(path: Path) -> None:
    path.chmod(path.stat().st_mode | stat.S_IWUSR)


def _remove_path_force_writable(path: Path) -> None:
    from .runtime_state import _remove_tree_force_writable

    if not os.path.lexists(path):
        return
    if path.is_symlink() or not path.is_dir():
        if not path.is_symlink():
            _make_file_writable(path)
        path.unlink()
        return
    _remove_tree_force_writable(path)


def workflow_pack_needs_sync(
    *,
    pack_path: str | os.PathLike[str],
    library_root: str | os.PathLike[str],
    manifest: InstallManifest | None = None,
    comfy_root: str | os.PathLike[str] | None = None,
) -> bool:
    """Return True when the unpacked pack or read-only managed workflows are out of sync."""
    bundled = Path(pack_path)
    if not bundled.is_file():
        return False
    project_manifest = manifest or load_install_manifest()
    release = project_manifest.latest_workflow_release
    release_root = (
        Path(library_root).resolve() / DISTRIBUTION_LIBRARY_DIRNAME / release
    )
    state_path = release_root / _STATE_FILENAME
    if not state_path.is_file():
        return True
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    if not isinstance(state, dict):
        return True
    if state.get("release_version") != release:
        return True
    try:
        expected_pack_sha256 = _sha256_bytes(bundled.read_bytes())
    except OSError:
        return False
    if state.get("pack_sha256") != expected_pack_sha256:
        return True
    items = state.get("items")
    if not isinstance(items, list) or not items:
        return True
    known_models = {str(model["id"]) for model in project_manifest.models}
    pack_hashes: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            return True
        filename = Path(str(item.get("filename", ""))).name
        if not filename or not (release_root / filename).is_file():
            return True
        fixed_ids = item.get("fixed_model_ids", item.get("model_ids", []))
        if not isinstance(fixed_ids, list) or any(
            str(model_id) not in known_models for model_id in fixed_ids
        ):
            return True
        if item.get("sha256"):
            pack_hashes.add(str(item["sha256"]))
    if comfy_root is not None:
        comfy = Path(comfy_root).resolve()
        root = embedded_workflow_base_dir(comfy)
        if root.is_dir() and root.is_relative_to(comfy):
            for path in root.iterdir():
                if path.is_symlink() or not path.is_file() or path.suffix.casefold() != ".json":
                    continue
                if not _is_read_only_file(path):
                    continue
                try:
                    if _sha256_bytes(path.read_bytes()) not in pack_hashes:
                        return True
                except OSError:
                    return True
    return False


def unpack_to_library(
    *,
    pack_path: str | os.PathLike[str],
    passphrase: str,
    library_root: str | os.PathLike[str],
    work_root: str | os.PathLike[str],
    manifest: InstallManifest | None = None,
    log: LogCallback | None = None,
) -> dict:
    work = Path(work_root).resolve() / "workflow-unpack"
    stage = work / f"stage-{uuid.uuid4().hex}"
    distributed_root = (
        Path(library_root).resolve() / DISTRIBUTION_LIBRARY_DIRNAME
    ).resolve()
    try:
        work.mkdir(parents=True, exist_ok=True)
        extracted = extract_workflow_pack(pack_path, stage, passphrase)
        project_manifest = manifest or load_install_manifest()
        release = extracted.release_version
        if not _RELEASE_RE.fullmatch(release):
            raise WorkflowLibraryError(f"잘못된 워크플로우 배포 버전입니다: {release}")
        catalog = _catalog_for_extracted(extracted, project_manifest)
        state = {
            "schema_version": 4,
            "release_version": release,
            "pack_sha256": extracted.pack_sha256,
            "workflow_count": len(catalog),
            "binding_count": len(extracted.workflow_bindings),
            "items": catalog,
        }
        _write_json_new(stage / _STATE_FILENAME, state)
        destination = distributed_root / release
        distributed_root.mkdir(parents=True, exist_ok=True)
        if destination.is_symlink():
            raise WorkflowLibraryError(
                f"워크플로우 배포 버전 경로가 심볼릭 링크입니다: {destination}"
            )
        previous: Path | None = None
        if os.path.lexists(destination):
            previous = distributed_root / f".replacing-{release}-{uuid.uuid4().hex[:8]}"
            os.replace(destination, previous)
        try:
            os.replace(stage, destination)
        except Exception:
            if previous is not None and os.path.lexists(previous) and not os.path.lexists(destination):
                os.replace(previous, destination)
            raise
        if previous is not None and os.path.lexists(previous):
            _remove_path_force_writable(previous)
        _mark_distribution_files_read_only(destination)
        if log:
            log(
                f"[워크플로우] 배포 원본 교체 완료: {release}, {len(catalog)}개"
            )
        public_state = {
            key: value
            for key, value in state.items()
            if key != "install_manifest"
        }
        return {
            **public_state,
            "directory": str(destination),
            "read_only": True,
        }
    except WorkflowLibraryError as exc:
        if stage.exists():
            _safe_remove_stage(stage, work)
        print(
            "[COMFY_INSTALL][WORKFLOW_LIBRARY] 팩 풀기 거부: "
            f"pack={pack_path}, error={exc}"
        )
        traceback.print_exc()
        raise
    except Exception as exc:
        if stage.exists():
            _safe_remove_stage(stage, work)
        print(
            "[COMFY_INSTALL][WORKFLOW_LIBRARY] 팩 풀기 실패: "
            f"pack={pack_path}, error={exc}"
        )
        traceback.print_exc()
        raise WorkflowLibraryError(f"워크플로우 팩 풀기 실패: {exc}") from exc


def _load_release(
    library_root: Path,
    release_version: str,
    *,
    manifest: InstallManifest | None = None,
) -> tuple[Path, dict]:
    if not _RELEASE_RE.fullmatch(release_version):
        raise WorkflowLibraryError(
            f"워크플로우 배포 버전 형식이 잘못되었습니다: {release_version!r}"
        )
    root = (
        library_root / DISTRIBUTION_LIBRARY_DIRNAME / release_version
    ).resolve()
    state_path = root / _STATE_FILENAME
    if not state_path.is_file():
        raise WorkflowLibraryError(
            f"먼저 워크플로우 팩을 풀어야 합니다: {release_version}"
        )
    state = _read_json_object(state_path, "워크플로우 팩 상태")
    if state.get("release_version") != release_version:
        raise WorkflowLibraryError(
            f"워크플로우 팩 폴더와 상태 버전이 다릅니다: {root}"
        )
    return root, _resolve_model_metadata(state, manifest or load_install_manifest(), workflow_root=root)


def _resolve_model_metadata(state: dict, manifest: InstallManifest, *, workflow_root: Path | None = None) -> dict:
    """Add current preset requirements in memory; keep pack dependencies fixed."""
    from .preset_models import distribution_preset_models
    result = {key: value for key, value in state.items()
              if key not in {"install_manifest", "install_manifest_sha256"}}
    models = {str(model["id"]): model for model in manifest.models}
    preset_models = distribution_preset_models(manifest, state.get("items", []), workflow_root=workflow_root)
    items = []
    for item in state.get("items", []):
        fixed_ids = item.get("fixed_model_ids", item.get("model_ids", []))
        requirements = preset_models[item["id"]]
        unknown = sorted(set(fixed_ids) - models.keys())
        known_fixed_ids = [identity for identity in fixed_ids if identity in models]
        model_ids = sorted(set(known_fixed_ids) | requirements["ids"])
        errors = list(requirements["errors"])
        if unknown:
            errors.append(
                f"워크플로우 팩 업데이트가 필요합니다. 현재 설치 명세에 없는 모델: {', '.join(unknown)}"
            )
        sizes = {identity: int(models[identity]["size"]) for identity in model_ids}
        items.append({**item, "model_ids": model_ids, "fixed_model_ids": known_fixed_ids,
                      "preset_model_ids": sorted(requirements["ids"]), "preset_model_errors": errors,
                      "model_sizes": sizes, "model_count": len(sizes),
                      "model_bytes": sum(sizes.values())})
    result["items"] = items
    return result


def release_install_manifest(
    *,
    library_root: str | os.PathLike[str],
    release_version: str,
) -> InstallManifest:
    """Use one model catalog with the selected pack's fixed workflow requirements."""
    _, state = _load_release(Path(library_root).resolve(), release_version)
    project = load_install_manifest()
    workflows = dict(project.workflows)
    workflows.pop("release_dependencies", None)
    workflows.update(
        release_version=release_version,
        items=[{key: item[key] for key in ("id", "bindings", "model_ids")}
               for item in state["items"]],
    )
    return InstallManifest(
        source_path=project.source_path,
        data={**project.data, "workflows": workflows},
        sha256=project.sha256,
    )


def distribution_e2e_catalog(
    *,
    library_root: str | os.PathLike[str],
    release_version: str,
    profile_by_binding: Mapping[str, str],
    excluded_filenames: Iterable[str] = (),
) -> dict:
    """List intact distribution originals with an explicit E2E method."""

    release_root, state = _load_release(
        Path(library_root).resolve(), release_version
    )
    _mark_distribution_files_read_only(release_root)
    items = state.get("items")
    if not isinstance(items, list):
        print(
            "[COMFY_INSTALL][WORKFLOW_LIBRARY] E2E 원본 목록 조회 실패: "
            f"release={release_version}, items 형식 오류"
        )
        raise WorkflowLibraryError("워크플로우 팩 항목 목록이 손상되었습니다.")

    excluded = {str(value).casefold() for value in excluded_filenames}
    available: list[dict] = []
    skipped: list[dict[str, str]] = []
    for raw_item in items:
        item_id = (
            str(raw_item.get("id", ""))
            if isinstance(raw_item, dict)
            else ""
        )
        reason = ""
        source: Path | None = None
        profiles: list[str] = []
        bindings: list[str] = []
        try:
            if not isinstance(raw_item, dict) or not item_id:
                reason = "배포 메타데이터 형식이 올바르지 않습니다."
            else:
                raw_filename = str(raw_item.get("filename", ""))
                filename = Path(raw_filename).name
                raw_bindings = raw_item.get("bindings")
                if not filename or raw_filename != filename:
                    reason = "배포 원본 파일명이 올바르지 않습니다."
                elif filename.casefold() in excluded:
                    reason = "E2E 제외 워크플로우입니다."
                elif not isinstance(raw_bindings, list) or not raw_bindings:
                    reason = "배포 바인딩 정보가 없습니다."
                elif not all(
                    isinstance(value, str) and value for value in raw_bindings
                ):
                    reason = "배포 바인딩 형식이 올바르지 않습니다."
                else:
                    bindings = [str(value) for value in raw_bindings]
                    unsupported = [
                        value
                        for value in bindings
                        if value not in profile_by_binding
                    ]
                    if unsupported:
                        reason = (
                            "등록된 E2E 검사 방법이 없는 바인딩입니다: "
                            + ", ".join(unsupported)
                        )
                    else:
                        profiles = list(
                            dict.fromkeys(
                                str(profile_by_binding[value])
                                for value in bindings
                            )
                        )
                        source = release_root / filename
                        if source.is_symlink() or not source.is_file():
                            reason = "배포 원본 파일이 실제로 존재하지 않습니다."
                        else:
                            expected_hash = str(raw_item.get("sha256", ""))
                            if not expected_hash:
                                reason = "배포 원본 SHA-256 기록이 없습니다."
                            elif _sha256_bytes(source.read_bytes()) != expected_hash:
                                reason = "배포 원본 SHA-256이 일치하지 않습니다."
            if reason:
                print(
                    "[COMFY_INSTALL][WORKFLOW_LIBRARY] E2E 대상 제외: "
                    f"release={release_version}, item={item_id or '<unknown>'}, "
                    f"reason={reason}"
                )
                skipped.append({"id": item_id, "reason": reason})
                continue

            assert isinstance(raw_item, dict)
            assert source is not None
            model_ids = raw_item.get("model_ids", [])
            available.append(
                {
                    "id": item_id,
                    "name": str(
                        raw_item.get("name")
                        or raw_item.get("filename")
                        or item_id
                    ),
                    "filename": source.name,
                    "bindings": bindings,
                    "e2e_profiles": profiles,
                    "model_count": int(
                        raw_item.get("model_count")
                        or (
                            len(model_ids)
                            if isinstance(model_ids, list)
                            else 0
                        )
                    ),
                    "model_bytes": int(raw_item.get("model_bytes") or 0),
                    "read_only": _is_read_only_file(source),
                }
            )
        except Exception as exc:
            print(
                "[COMFY_INSTALL][WORKFLOW_LIBRARY] E2E 원본 항목 검사 실패: "
                f"release={release_version}, item={item_id or '<unknown>'}, "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            skipped.append(
                {
                    "id": item_id,
                    "reason": f"원본 검사 오류: {exc}",
                }
            )

    return {
        "release_version": release_version,
        "directory": str(release_root),
        "source_kind": "read_only_distribution_original",
        "items": available,
        "available_count": len(available),
        "skipped": skipped,
        "skipped_count": len(skipped),
    }


def latest_release_version(
    library_root: str | os.PathLike[str],
) -> str:
    """Return the newest unpacked workflow-library release."""
    distributed_root = (
        Path(library_root).resolve() / DISTRIBUTION_LIBRARY_DIRNAME
    )
    candidates: list[tuple[int, str]] = []
    try:
        if not distributed_root.is_dir():
            print(
                "[COMFY_INSTALL][WORKFLOW_LIBRARY] 기본 워크플로우 배포 "
                f"폴더가 없습니다: {distributed_root}"
            )
            raise WorkflowLibraryError(
                "기본 경로를 설정할 워크플로우 팩이 없습니다. "
                "먼저 워크플로우 팩을 풀어주세요."
            )
        for child in distributed_root.iterdir():
            if (
                child.is_dir()
                and _RELEASE_RE.fullmatch(child.name)
                and (child / _STATE_FILENAME).is_file()
            ):
                candidates.append((int(child.name[1:]), child.name))
        if not candidates:
            print(
                "[COMFY_INSTALL][WORKFLOW_LIBRARY] 사용할 수 있는 기본 "
                f"워크플로우 배포 버전이 없습니다: {distributed_root}"
            )
            raise WorkflowLibraryError(
                "기본 경로를 설정할 워크플로우 배포 버전이 없습니다."
            )
        return max(candidates)[1]
    except WorkflowLibraryError:
        raise
    except Exception as exc:
        print(
            "[COMFY_INSTALL][WORKFLOW_LIBRARY] 최신 기본 워크플로우 "
            f"버전 확인 실패: root={distributed_root}, error={exc}"
        )
        traceback.print_exc()
        raise WorkflowLibraryError(
            f"최신 기본 워크플로우 버전 확인 실패: {exc}"
        ) from exc


def _get_dotted_config_value(config: Mapping[str, Any], dotted_key: str) -> Any:
    current: Any = config
    for part in dotted_key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def configured_workflow_integrity(
    *,
    config_path: str | os.PathLike[str],
    library_root: str | os.PathLike[str],
    release_version: str | None = None,
    selected_item_ids: Iterable[str] | None = None,
) -> dict:
    """Compare configured workflow files with one immutable pack release.

    Empty bindings are reported as unconfigured rather than damaged.  Once an
    item has at least one configured binding, every binding declared by that
    pack item must point to bytes matching the distribution original.
    """

    config_file = Path(config_path).resolve()
    release = release_version or latest_release_version(library_root)
    try:
        from configuration import read_config
        config = read_config(config_file)
        release_root, state = _load_release(
            Path(library_root).resolve(), release
        )
        raw_items = state.get("items")
        if not isinstance(raw_items, list):
            raise WorkflowLibraryError(
                f"워크플로우 팩 항목 목록이 손상되었습니다: {release}"
            )

        if selected_item_ids is not None:
            requested = set(selected_item_ids)
            available = {item.get("id") for item in raw_items if isinstance(item, dict)}
            if not requested or not requested.issubset(available):
                raise WorkflowLibraryError("검사할 배포 워크플로우를 다시 선택하세요.")
            raw_items = [item for item in raw_items if isinstance(item, dict) and item.get("id") in requested]

        results: list[dict] = []
        for raw_item in raw_items:
            if not isinstance(raw_item, dict):
                raise WorkflowLibraryError(
                    f"워크플로우 팩 항목 형식이 잘못되었습니다: {raw_item!r}"
                )
            item_id = str(raw_item.get("id") or "").strip()
            raw_filename = str(raw_item.get("filename") or "")
            filename = Path(raw_filename).name
            expected_hash = str(raw_item.get("sha256") or "").strip()
            raw_bindings = raw_item.get("bindings")
            if (
                not item_id
                or not filename
                or filename != raw_filename
                or not expected_hash
                or not isinstance(raw_bindings, list)
                or not raw_bindings
            ):
                raise WorkflowLibraryError(
                    "워크플로우 팩 무결성 메타데이터가 잘못되었습니다: "
                    f"release={release}, item={item_id or '<unknown>'}"
                )

            source = release_root / filename
            distribution_status = "clean"
            distribution_reason = "팩 원본 SHA-256 일치"
            try:
                if source.is_symlink() or not source.is_file():
                    distribution_status = "missing"
                    distribution_reason = "팩 원본 파일이 없습니다."
                elif _sha256_bytes(source.read_bytes()) != expected_hash:
                    distribution_status = "modified"
                    distribution_reason = "팩 원본 SHA-256이 배포 기록과 다릅니다."
            except Exception as exc:
                distribution_status = "unreadable"
                distribution_reason = f"팩 원본을 읽지 못했습니다: {exc}"
                print(
                    "[COMFY_INSTALL][WORKFLOW_LIBRARY] 무결성 검사 중 팩 "
                    f"원본 읽기 실패: release={release}, item={item_id}, "
                    f"path={source}, error={exc}"
                )
                traceback.print_exc()
            if distribution_status != "clean":
                print(
                    "[COMFY_INSTALL][WORKFLOW_LIBRARY] 팩 원본 무결성 실패: "
                    f"release={release}, item={item_id}, path={source}, "
                    f"status={distribution_status}, reason={distribution_reason}"
                )

            bindings: list[dict] = []
            configured_count = 0
            for raw_binding in raw_bindings:
                binding = str(raw_binding).strip()
                if not binding:
                    raise WorkflowLibraryError(
                        "워크플로우 팩에 빈 바인딩 키가 있습니다: "
                        f"release={release}, item={item_id}"
                    )
                raw_value = _get_dotted_config_value(config, binding)
                if not isinstance(raw_value, str) or not raw_value.strip():
                    print(
                        "[COMFY_INSTALL][WORKFLOW_LIBRARY] 무결성 검사 바인딩 "
                        "생략: 설정되지 않음: "
                        f"release={release}, item={item_id}, binding={binding}, "
                        f"value={raw_value!r}"
                    )
                    bindings.append(
                        {
                            "key": binding,
                            "path": "",
                            "status": "unconfigured",
                            "reason": "현재 설정에서 사용하지 않는 경로입니다.",
                        }
                    )
                    continue

                configured_count += 1
                configured_path = raw_value.strip()
                status = "clean"
                reason = "팩 원본과 일치"
                actual_hash: str | None = None
                try:
                    resolved = resolve_install_path(configured_path, config_file.parent.parent).resolve()
                    configured_path = str(resolved)
                    if resolved.is_symlink() or not resolved.is_file():
                        status = "missing"
                        reason = "설정된 워크플로우 파일이 없습니다."
                    else:
                        actual_hash = _sha256_bytes(resolved.read_bytes())
                        if actual_hash != expected_hash:
                            status = "modified"
                            reason = (
                                "팩 원본과 내용이 다릅니다. ComfyUI 저장 또는 "
                                "사용자 편집으로 변경됐을 수 있습니다."
                            )
                except Exception as exc:
                    status = "unreadable"
                    reason = f"설정된 워크플로우를 읽지 못했습니다: {exc}"
                    print(
                        "[COMFY_INSTALL][WORKFLOW_LIBRARY] 설정 워크플로우 "
                        f"무결성 검사 실패: release={release}, item={item_id}, "
                        f"binding={binding}, path={configured_path}, error={exc}"
                    )
                    traceback.print_exc()
                if status != "clean":
                    print(
                        "[COMFY_INSTALL][WORKFLOW_LIBRARY] 설정 워크플로우 "
                        "무결성 불일치: "
                        f"release={release}, item={item_id}, binding={binding}, "
                        f"path={configured_path}, status={status}, reason={reason}"
                    )
                bindings.append(
                    {
                        "key": binding,
                        "path": configured_path,
                        "status": status,
                        "reason": reason,
                        "actual_sha256": actual_hash,
                    }
                )

            if distribution_status != "clean":
                status = "distribution_error"
            elif configured_count == 0:
                status = "unconfigured"
            elif all(entry["status"] == "clean" for entry in bindings):
                status = "clean"
            else:
                status = "needs_repair"
            results.append(
                {
                    "id": item_id,
                    "name": str(raw_item.get("name") or filename),
                    "filename": filename,
                    "status": status,
                    "repairable": status == "needs_repair",
                    "expected_sha256": expected_hash,
                    "distribution": {
                        "path": str(source),
                        "status": distribution_status,
                        "reason": distribution_reason,
                    },
                    "bindings": bindings,
                }
            )

        counts = {
            name: sum(1 for item in results if item["status"] == name)
            for name in (
                "clean",
                "needs_repair",
                "unconfigured",
                "distribution_error",
            )
        }
        return {
            "release_version": release,
            "source_kind": "configured_files_against_distribution_original",
            "items": results,
            "counts": counts,
            "configured_count": len(results) - counts["unconfigured"],
            "repairable_count": counts["needs_repair"],
            "clean": (
                counts["needs_repair"] == 0
                and counts["distribution_error"] == 0
            ),
        }
    except WorkflowLibraryError as exc:
        print(
            "[COMFY_INSTALL][WORKFLOW_LIBRARY] 워크플로우 무결성 검사 거부: "
            f"release={release}, config={config_file}, error={exc}"
        )
        traceback.print_exc()
        raise
    except Exception as exc:
        print(
            "[COMFY_INSTALL][WORKFLOW_LIBRARY] 워크플로우 무결성 검사 실패: "
            f"release={release}, config={config_file}, error={exc}"
        )
        traceback.print_exc()
        raise WorkflowLibraryError(
            f"워크플로우 무결성 검사 실패: {exc}"
        ) from exc


def managed_workflow_paths(comfy_root: str | os.PathLike[str]) -> tuple[Path, ...]:
    root = embedded_workflow_base_dir(comfy_root)
    state_path = Path(comfy_root).resolve() / ".installer-state" / "managed-workflows.json"
    if not state_path.exists():
        return ()
    state = _read_json_object(state_path, "관리 워크플로우 상태")
    paths = []
    for name in state.get("files", {}):
        path = root / name
        if Path(name).name != name or path.is_symlink() or path.resolve().parent != root:
            raise WorkflowLibraryError("관리 워크플로우 경로가 올바르지 않습니다.")
        paths.append(path)
    return tuple(paths)


def install_managed_workflows(
    *,
    comfy_root: str | os.PathLike[str],
    library_root: str | os.PathLike[str],
    release_version: str,
    selected_item_ids: Iterable[str],
    log: LogCallback | None = None,
    allow_missing_models: bool = False,
    backup_dir: Path | None = None,
    retired_item_ids: Iterable[str] = (),
) -> WorkflowSelection:
    """Replace selected workflows, optionally preserving replaced files."""
    selection = resolve_distribution_selection(
        library_root=library_root, release_version=release_version,
        selected_item_ids=selected_item_ids,
    )
    if not allow_missing_models:
        from .model_installer import missing_models
        manifest = release_install_manifest(library_root=library_root, release_version=release_version)
        by_id = {model["id"]: model for model in manifest.models}
        if missing_models(models=[by_id[identity] for identity in selection.model_ids], comfy_root=Path(comfy_root)):
            raise WorkflowLibraryError("필수 모델 설치가 완료된 뒤 워크플로우 파일을 추가할 수 있습니다.")
    comfy = Path(comfy_root).resolve()
    root = embedded_workflow_base_dir(comfy)
    if not root.is_relative_to(comfy):
        raise WorkflowLibraryError("워크플로우 폴더가 ComfyUI 폴더 밖을 가리킵니다.")
    root.mkdir(parents=True, exist_ok=True)
    state_path = comfy / ".installer-state" / "managed-workflows.json"
    if state_path.is_symlink():
        raise WorkflowLibraryError("관리 워크플로우 상태 파일이 심볼릭 링크입니다.")
    state = _read_json_object(state_path, "관리 워크플로우 상태") if state_path.exists() else {"version": 1, "files": {}}
    previous_paths = managed_workflow_paths(comfy)
    previous_files = dict(state["files"])
    retired = set(retired_item_ids)
    planned = []
    names = set()
    bindings = {}
    for item_id, source_name in zip(selection.selected_item_ids, selection.workflow_files):
        source = Path(source_name)
        destination = root / source.name
        if source.name.casefold() in names:
            raise WorkflowLibraryError(f"워크플로우 파일명이 중복됩니다: {source.name}")
        names.add(source.name.casefold())
        if destination.is_symlink() or destination.resolve().parent != root or (destination.exists() and not destination.is_file()):
            raise WorkflowLibraryError(f"안전하지 않은 워크플로우 경로입니다: {destination}")
        item_bindings = [key for key, value in selection.workflow_bindings.items() if value == source_name]
        bindings.update({key: str(destination) for key in item_bindings})
        payload = source.read_bytes()
        planned.append((destination, payload))
        previous_entry = previous_files.get(source.name, {})
        models_cleaned = (
            bool(previous_entry.get("models_cleaned"))
            if allow_missing_models and isinstance(previous_entry, dict)
            else False
        )
        state["files"][source.name] = {
            "item_id": item_id, "release_version": release_version,
            "sha256": _sha256_bytes(payload), "bindings": item_bindings,
            "allow_missing_models": allow_missing_models,
            "models_cleaned": models_cleaned,
        }
    state_path.parent.mkdir(parents=True, exist_ok=True)
    def backup_replaced_workflow(path: Path) -> None:
        expected_hash = previous_files.get(path.name, {}).get("sha256")
        if backup_dir is not None and path.is_file() and _sha256_bytes(path.read_bytes()) != expected_hash:
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup_dir / path.name)

    # Item IDs stay stable when a pack renames files. Remove only that item's
    # previously managed name; unrelated user workflows are never inferred.
    for previous in previous_paths:
        if (
            (previous_files[previous.name].get("item_id") in selection.selected_item_ids
             or previous_files[previous.name].get("item_id") in retired)
            and previous.name.casefold() not in names
        ):
            if previous.exists():
                if not previous.is_file():
                    raise WorkflowLibraryError(f"관리 워크플로우가 일반 파일이 아닙니다: {previous}")
                _make_file_writable(previous)
                backup_replaced_workflow(previous)
                previous.unlink()
            del state["files"][previous.name]
    changed = [path for path, payload in planned if not path.exists() or path.read_bytes() != payload]
    for destination, payload in planned:
        try:
            if destination in changed:
                if destination.exists():
                    backup_replaced_workflow(destination)
                    _make_file_writable(destination)
                    destination.unlink()
                _write_bytes_new(destination, payload)
        finally:
            if destination.is_file():
                destination.chmod(destination.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    _write_json_new(state_path, state)
    if log:
        log(f"[워크플로우] 읽기 전용 설치 완료: {len(planned)}개, 폴더={root}")
    return WorkflowSelection(
        release_version=release_version, selected_item_ids=selection.selected_item_ids,
        workflow_bindings=bindings, model_ids=selection.model_ids,
        workflow_files=tuple(str(path) for path, _ in planned),
    )


def sync_managed_workflows_from_pack(
    *,
    comfy_root: str | os.PathLike[str],
    library_root: str | os.PathLike[str],
    pack_path: str | os.PathLike[str],
    passphrase: str,
    work_root: str | os.PathLike[str],
    manifest: InstallManifest | None = None,
    log: LogCallback | None = None,
) -> WorkflowSelection:
    """Replace the unpacked pack and silently refresh all read-only managed workflows."""
    project_manifest = manifest or load_install_manifest()
    library = Path(library_root).resolve()
    release_hint = project_manifest.latest_workflow_release
    old_id_by_filename: dict[str, str] = {}
    old_id_by_sha256: dict[str, str] = {}
    old_state_path = library / DISTRIBUTION_LIBRARY_DIRNAME / release_hint / _STATE_FILENAME
    if old_state_path.is_file():
        try:
            old_state = json.loads(old_state_path.read_text(encoding="utf-8"))
            for item in old_state.get("items", []) if isinstance(old_state, dict) else []:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                item_id = str(item["id"])
                if item.get("filename"):
                    old_id_by_filename[Path(str(item["filename"])).name.casefold()] = item_id
                if item.get("sha256"):
                    old_id_by_sha256[str(item["sha256"])] = item_id
        except (OSError, ValueError):
            pass

    unpacked = unpack_to_library(
        pack_path=pack_path,
        passphrase=passphrase,
        library_root=library,
        work_root=work_root,
        manifest=project_manifest,
        log=log,
    )
    release = str(unpacked["release_version"])
    new_items = unpacked.get("items", [])
    available_ids = {
        str(item["id"])
        for item in new_items
        if isinstance(item, dict) and item.get("id")
    }
    new_id_by_filename = {
        Path(str(item["filename"])).name.casefold(): str(item["id"])
        for item in new_items
        if isinstance(item, dict) and item.get("id") and item.get("filename")
    }

    comfy = Path(comfy_root).resolve()
    root = embedded_workflow_base_dir(comfy)
    state_path = comfy / ".installer-state" / "managed-workflows.json"
    managed_ids: set[str] = set()
    if state_path.is_file() and not state_path.is_symlink():
        try:
            managed = json.loads(state_path.read_text(encoding="utf-8"))
            for entry in (managed.get("files", {}) if isinstance(managed, dict) else {}).values():
                if isinstance(entry, dict) and isinstance(entry.get("item_id"), str) and entry["item_id"]:
                    managed_ids.add(entry["item_id"])
        except (OSError, ValueError):
            _make_file_writable(state_path)
            state_path.unlink()

    read_only_files: list[Path] = []
    selected: set[str] = set(managed_ids & available_ids)
    if root.is_dir() and root.is_relative_to(comfy):
        for path in sorted(root.iterdir(), key=lambda value: value.name.casefold()):
            if path.is_symlink() or not path.is_file() or path.suffix.casefold() != ".json":
                continue
            if not _is_read_only_file(path):
                continue
            read_only_files.append(path)
            folded = path.name.casefold()
            matched_id = new_id_by_filename.get(folded) or old_id_by_filename.get(folded)
            if matched_id is None:
                try:
                    matched_id = old_id_by_sha256.get(_sha256_bytes(path.read_bytes()))
                except OSError:
                    matched_id = None
            if matched_id in available_ids:
                selected.add(matched_id)

    retired_item_ids = managed_ids - available_ids
    selected_list = sorted(selected) or basic_workflow_item_ids(library, release)
    selection = install_managed_workflows(
        comfy_root=comfy,
        library_root=library,
        release_version=release,
        selected_item_ids=selected_list,
        log=log,
        allow_missing_models=True,
        backup_dir=None,
        retired_item_ids=retired_item_ids,
    )

    installed_names = {Path(path).name.casefold() for path in selection.workflow_files}
    removed_read_only = 0
    for path in read_only_files:
        if path.name.casefold() in installed_names or not path.exists():
            continue
        _make_file_writable(path)
        path.unlink()
        removed_read_only += 1
    if removed_read_only and log:
        log(f"[워크플로우] 구버전 읽기 전용 워크플로우 {removed_read_only}개 정리 완료")
    return selection


def hide_unready_workflows(
    *, comfy_root: Path, library_root: Path, library: dict | None = None,
    log: LogCallback | None = None,
) -> list[str]:
    """Archive unchanged distribution copies until their local models are ready."""
    from .model_installer import missing_models
    comfy = Path(comfy_root).resolve()
    root = embedded_workflow_base_dir(comfy)
    inventory = library if library is not None else library_status(comfy, library_root)
    state_path = comfy / ".installer-state" / "managed-workflows.json"
    if state_path.is_symlink() or not state_path.resolve().is_relative_to(comfy):
        raise WorkflowLibraryError("관리 워크플로우 상태 경로가 올바르지 않습니다.")
    state = _read_json_object(state_path, "관리 워크플로우 상태") if state_path.exists() else {"version": 1, "files": {}}
    originals = {}
    manifests = {}
    for release in inventory.get("releases", []):
        for item in release.get("items", []):
            if item.get("sha256") and isinstance(item.get("model_ids"), list):
                originals.setdefault((item["filename"], item["sha256"]), []).append((release["release_version"], item))
    hidden = []
    try:
        for file in inventory.get("workflow_files", []):
            # Only original copies at the managed top level may be archived.
            # Edited files and personal copies in subfolders stay untouched.
            source = Path(file["path"])
            candidates = originals.get((source.name, file["sha256"]), [])
            if not candidates or source.parent != root or source.is_symlink() or source.resolve().parent != root:
                continue
            if state.get("files", {}).get(source.name, {}).get("allow_missing_models"):
                continue  # Explicit cloud installations may keep models remotely.
            ready = False
            for version, item in candidates:
                if version not in manifests:
                    manifests[version] = release_install_manifest(library_root=library_root, release_version=version)
                by_id = {model["id"]: model for model in manifests[version].models}
                # Preset edits affect installation readiness, not whether an
                # existing workflow is automatically moved out of its folder.
                fixed_ids = item.get("fixed_model_ids", item["model_ids"])
                if not missing_models(models=[by_id[identity] for identity in fixed_ids], comfy_root=comfy):
                    ready = True
                    break
            if ready:
                continue
            payload = source.read_bytes()
            if _sha256_bytes(payload) != file["sha256"]:
                continue
            archive = comfy / ".installer-state" / "uninstalled-workflows" / file["sha256"] / source.name
            if not archive.resolve().is_relative_to(comfy / ".installer-state") or archive.is_symlink():
                raise WorkflowLibraryError("미설치 워크플로우 보관 경로가 올바르지 않습니다.")
            archive.parent.mkdir(parents=True, exist_ok=True)
            if archive.exists():
                if archive.read_bytes() != payload:
                    raise WorkflowLibraryError("보관된 워크플로우가 변경되어 폴더 정리를 중단했습니다.")
            else:
                _write_bytes_new(archive, payload)
            _make_file_writable(source)
            source.unlink()
            state.get("files", {}).pop(source.name, None)
            hidden.append(str(source))
            if log:
                log(f"[워크플로우] 설치 대기 보관: {source.name}")
    finally:
        if hidden and state_path.exists():
            _write_json_new(state_path, state)
    return hidden


def resolve_distribution_selection(
    *,
    library_root: str | os.PathLike[str],
    release_version: str,
    selected_item_ids: Iterable[str],
) -> WorkflowSelection:
    """Resolve immutable distribution originals without installing workflows."""
    try:
        release_root, state = _load_release(
            Path(library_root).resolve(), release_version
        )
        requested = tuple(
            dict.fromkeys(str(value) for value in selected_item_ids)
        )
        if not requested:
            raise WorkflowLibraryError(
                "E2E 검사할 배포 워크플로우를 하나 이상 선택하세요."
            )
        items = state.get("items")
        if not isinstance(items, list):
            raise WorkflowLibraryError(
                "워크플로우 팩 항목 목록이 손상되었습니다."
            )
        items_by_id = {
            str(item.get("id")): item
            for item in items
            if isinstance(item, dict)
        }
        missing = [
            item_id for item_id in requested if item_id not in items_by_id
        ]
        if missing:
            raise WorkflowLibraryError(
                "선택한 E2E 워크플로우가 배포 팩에 없습니다: "
                + ", ".join(missing)
            )

        bindings: dict[str, str] = {}
        model_ids: set[str] = set()
        source_files: list[str] = []
        for item_id in requested:
            item = items_by_id[item_id]
            if item.get("preset_model_errors"):
                raise WorkflowLibraryError("\n".join(item["preset_model_errors"]))
            filename = Path(str(item.get("filename", ""))).name
            source = release_root / filename
            if not source.is_file():
                raise WorkflowLibraryError(
                    f"E2E 배포 워크플로우 원본이 없습니다: {source}"
                )
            payload = source.read_bytes()
            expected_hash = str(item.get("sha256", ""))
            if _sha256_bytes(payload) != expected_hash:
                raise WorkflowLibraryError(
                    f"E2E 배포 워크플로우 원본 해시가 손상되었습니다: {source}"
                )
            raw_bindings = item.get("bindings")
            if not isinstance(raw_bindings, list) or not raw_bindings:
                raise WorkflowLibraryError(
                    "E2E 배포 워크플로우 바인딩이 비어 있습니다: "
                    f"{item_id}"
                )
            for binding_key in raw_bindings:
                bindings[str(binding_key)] = str(source)
            model_ids.update(str(value) for value in item.get("model_ids", []))
            source_files.append(str(source))
        return WorkflowSelection(
            release_version=release_version,
            selected_item_ids=requested,
            workflow_bindings=bindings,
            model_ids=tuple(sorted(model_ids)),
            workflow_files=tuple(source_files),
        )
    except WorkflowLibraryError as exc:
        print(
            "[COMFY_INSTALL][WORKFLOW_LIBRARY] E2E 배포 원본 선택 실패: "
            f"release={release_version!r}, selected={list(selected_item_ids)!r}, "
            f"error={exc}"
        )
        raise
    except Exception as exc:
        print(
            "[COMFY_INSTALL][WORKFLOW_LIBRARY] E2E 배포 원본 선택 중 "
            "예상하지 못한 실패: "
            f"release={release_version!r}, error={exc}"
        )
        traceback.print_exc()
        raise WorkflowLibraryError(
            f"E2E 배포 워크플로우 선택 실패: {exc}"
        ) from exc


def basic_workflow_item_ids(
    library_root: str | os.PathLike[str], release_version: str,
) -> list[str]:
    """Select the shared analysis, face extraction and utility task bindings."""
    _, state = _load_release(Path(library_root).resolve(), release_version)
    required = cpu_workflow_bindings()
    selected = []
    found = set()
    for item in state.get("items", []):
        bindings = set(item.get("bindings", []))
        if bindings & required:
            if not bindings <= required:
                raise WorkflowLibraryError("기본 워크플로우에 생성 작업이 함께 묶여 있습니다.")
            selected.append(str(item["id"]))
            found.update(bindings)
    if found != required:
        raise WorkflowLibraryError("기본 워크플로우가 팩에 없습니다: " + ", ".join(sorted(required - found)))
    return selected


def install_default_workflows(
    *,
    comfy_root: str | os.PathLike[str],
    library_root: str | os.PathLike[str],
    release_version: str | None = None,
    log: LogCallback | None = None,
) -> WorkflowSelection:
    release = release_version or latest_release_version(library_root)
    return install_managed_workflows(
        comfy_root=comfy_root, library_root=library_root,
        release_version=release,
        selected_item_ids=basic_workflow_item_ids(library_root, release), log=log,
    )


def selection_requirements(
    *,
    library_root: str | os.PathLike[str],
    release_version: str,
    selected_item_ids: Iterable[str],
) -> dict:
    _, state = _load_release(Path(library_root).resolve(), release_version)
    requested = tuple(dict.fromkeys(str(value) for value in selected_item_ids))
    if not requested:
        raise WorkflowLibraryError("가져올 워크플로우를 하나 이상 선택하세요.")
    items = state.get("items")
    if not isinstance(items, list):
        raise WorkflowLibraryError("워크플로우 팩 항목 목록이 손상되었습니다.")
    items_by_id = {
        str(item.get("id")): item for item in items if isinstance(item, dict)
    }
    missing = [item_id for item_id in requested if item_id not in items_by_id]
    if missing:
        raise WorkflowLibraryError(
            "선택한 워크플로우가 팩에 없습니다: " + ", ".join(missing)
        )
    model_sizes: dict[str, int] = {}
    for item_id in requested:
        item = items_by_id[item_id]
        if item.get("preset_model_errors"):
            raise WorkflowLibraryError("\n".join(item["preset_model_errors"]))
        raw_sizes = item.get("model_sizes", {})
        if isinstance(raw_sizes, dict):
            for model_id, size in raw_sizes.items():
                model_sizes[str(model_id)] = int(size)
        else:
            print(
                "[COMFY_INSTALL][WORKFLOW_LIBRARY] model_sizes 형식 오류: "
                f"release={release_version}, item={item_id}"
            )
    return {
        "release_version": release_version,
        "selected_item_ids": list(requested),
        "model_ids": sorted(model_sizes),
        "model_bytes": sum(model_sizes.values()),
    }


def mark_managed_workflows_cleaned(
    comfy_root: str | os.PathLike[str],
    item_ids: Iterable[str],
) -> None:
    """Remember workflows whose exclusive models the user explicitly cleaned up."""
    targets = {str(item_id) for item_id in item_ids if item_id}
    if not targets:
        return
    comfy = Path(comfy_root).resolve()
    state_path = comfy / ".installer-state" / "managed-workflows.json"
    if not state_path.is_file() or state_path.is_symlink():
        return
    if not state_path.resolve().is_relative_to(comfy):
        raise WorkflowLibraryError("관리 워크플로우 상태 경로가 올바르지 않습니다.")
    state = _read_json_object(state_path, "관리 워크플로우 상태")
    files = state.get("files")
    if not isinstance(files, dict):
        return
    changed = False
    for entry in files.values():
        if isinstance(entry, dict) and entry.get("item_id") in targets and not entry.get("models_cleaned"):
            entry["models_cleaned"] = True
            changed = True
    if changed:
        _write_json_new(state_path, state)


def installed_workflow_model_ids(
    *,
    comfy_root: str | os.PathLike[str],
    library_root: str | os.PathLike[str],
    manifest: InstallManifest | None = None,
) -> frozenset[str]:
    """Return required model IDs for installed distribution workflows not cleaned by the user."""
    comfy = Path(comfy_root).resolve()
    library = library_status(comfy, library_root, manifest=manifest)
    releases = [
        release for release in library.get("releases", [])
        if isinstance(release.get("release_version"), str)
        and _RELEASE_RE.fullmatch(release["release_version"])
    ]
    if not releases:
        return frozenset()
    latest = max(releases, key=lambda release: int(release["release_version"][1:]))
    installed_hashes = {
        str(entry["sha256"])
        for entry in library.get("workflow_files", [])
        if isinstance(entry, dict) and entry.get("sha256")
    }
    if not installed_hashes:
        return frozenset()
    cleaned_ids: set[str] = set()
    state_path = comfy / ".installer-state" / "managed-workflows.json"
    if state_path.is_file() and not state_path.is_symlink():
        try:
            managed = _read_json_object(state_path, "관리 워크플로우 상태")
            for entry in (managed.get("files", {}) if isinstance(managed, dict) else {}).values():
                if isinstance(entry, dict) and entry.get("models_cleaned") and isinstance(entry.get("item_id"), str):
                    cleaned_ids.add(entry["item_id"])
        except WorkflowLibraryError:
            pass
    model_ids: set[str] = set()
    for item in latest.get("items", []):
        if not isinstance(item, dict):
            continue
        if str(item.get("sha256") or "") not in installed_hashes:
            continue
        if str(item.get("id") or "") in cleaned_ids:
            continue
        for model_id in item.get("model_ids", []):
            if isinstance(model_id, str) and model_id:
                model_ids.add(model_id)
    return frozenset(model_ids)


def library_status(
    comfy_root: str | os.PathLike[str],
    library_root: str | os.PathLike[str],
    *,
    manifest: InstallManifest | None = None,
) -> dict:
    comfy = Path(comfy_root).resolve()
    distributed_root = (
        Path(library_root).resolve() / DISTRIBUTION_LIBRARY_DIRNAME
    )
    user_root = embedded_workflow_base_dir(comfy)
    releases: list[dict] = []
    if distributed_root.is_dir():
        for child in sorted(
            distributed_root.iterdir(), key=lambda path: path.name.casefold()
        ):
            state_path = child / _STATE_FILENAME
            if not child.is_dir() or not state_path.is_file():
                continue
            try:
                _, state = _load_release(Path(library_root).resolve(), child.name, manifest=manifest)
                public_state = {
                    key: value
                    for key, value in state.items()
                    if key != "install_manifest"
                }
                releases.append({**public_state, "directory": str(child)})
            except WorkflowLibraryError as exc:
                print(
                    "[COMFY_INSTALL][WORKFLOW_LIBRARY] 손상된 배포 버전 제외: "
                    f"path={child}, error={exc}"
                )
                traceback.print_exc()
    latest = max(releases, key=lambda release: int(release["release_version"][1:]), default={})
    distribution_hashes = {item["sha256"] for item in latest.get("items", []) if item.get("sha256")}
    workflow_files = []
    workflow_files_error = ""
    visited: set[Path] = set()
    seen: set[Path] = set()

    def walk_error(error: OSError) -> None:
        raise error

    try:
        if not user_root.is_relative_to(comfy):
            raise OSError("Workflow folder is outside embedded ComfyUI")
        for directory, children, filenames in os.walk(user_root, followlinks=False, onerror=walk_error) if user_root.is_dir() else []:
            current = Path(directory)
            resolved = current.resolve()
            if resolved in visited or not resolved.is_relative_to(user_root):
                children[:] = []
                continue
            visited.add(resolved)
            children[:] = sorted(name for name in children if not name.startswith(".") and (current / name).resolve().is_relative_to(user_root))
            for name in sorted(filenames, key=str.casefold):
                path = current / name
                if name.startswith(".") or path.suffix.casefold() != ".json":
                    continue
                resolved_file = path.resolve()
                if not resolved_file.is_relative_to(user_root) or resolved_file in seen or not path.is_file():
                    continue
                try:
                    payload = path.read_bytes()
                    workflow = json.loads(payload)
                except (ValueError, UnicodeError):
                    continue  # A broken JSON file or a sidecar is not a workflow.
                except FileNotFoundError:
                    continue  # The user may remove a workflow during refresh.
                except OSError:
                    workflow_files_error = "일부 워크플로우 파일을 읽지 못했습니다. 폴더와 파일 권한을 확인하세요."
                    continue
                if not isinstance(workflow, dict) or not (
                    isinstance(workflow.get("nodes"), list)
                    or (workflow and all(isinstance(node, dict) and isinstance(node.get("class_type"), str)
                                         and isinstance(node.get("inputs"), dict) for node in workflow.values()))
                ):
                    continue
                seen.add(resolved_file)
                digest = _sha256_bytes(payload)
                # Exact pack copies remain distribution files even if renamed.
                # Repair lost file attributes without touching edited user JSON.
                if digest in distribution_hashes and not _is_read_only_file(path):
                    try:
                        path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
                    except OSError:
                        workflow_files_error = "일부 배포 워크플로우의 읽기 전용 설정에 실패했습니다. 파일 권한을 확인하세요."
                workflow_files.append({
                    "name": path.name, "path": str(path), "size": len(payload),
                    "relative_path": path.relative_to(user_root).as_posix(),
                    "sha256": digest,
                })
    except (OSError, RuntimeError):
        workflow_files_error = "워크플로우 폴더를 읽지 못했습니다. 폴더 위치와 접근 권한을 확인하세요."
    workflow_files.sort(key=lambda item: item["relative_path"].casefold())
    return {
        "releases": releases,
        "workflow_files": workflow_files,
        "workflow_files_error": workflow_files_error,
        "distributed_root": str(distributed_root),
        "user_root": str(user_root),
    }
