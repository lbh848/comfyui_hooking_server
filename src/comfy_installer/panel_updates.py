"""Update-panel orchestration using the installer's existing recovery flow.

Original-project fixes retained here:
* 778c4cd / b76c870: preserve untracked files and verified tracked-change backups.
* 7aeebb5 / 0ac7e4d: receipt-based updates and transactional runtime rollback.
* 39cd99f: accept workflow hotfixes without incrementing the pack release.
* 801ea1e: retain bounded cleanup of old transaction environments.
* d8a57d4: keep workflow generation tests separate from ordinary updates.

Distribution presets and bundled workflows now follow application releases.
The sequential and individual actions share the main release branch, conflict backups,
and update routines for the Soya repositories and the application's pinned Comfy runtime.
"""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
from pathlib import Path

from app_paths import data_root, install_root
from json_store import write_json_atomic
from .manifest import InstallManifest, default_install_model_ids, load_install_manifest
from .model_installer import missing_models
from .configurator import apply_repaired_workflow_bindings
from .execution_profile import custom_nodes_for_profile
from .operations import run_command, uv_python_path
from .runtime_state import (
    _tree_logical_file_bytes, _remove_tree_force_writable, git_head,
    collect_custom_node_state, desired_python_signature, load_runtime_receipt,
)
from .updater import (
    HOOKING_BRANCH, HOOKING_REPOSITORY, HookingServerUpdateError,
    _REPLACED_EXECUTABLES_DIR_NAME, _cleanup_replaced_executables,
    _normalize_repository, _run_git_capture,
    _prepare_untracked_quarantine, _restore_untracked_quarantine,
    fetch_hooking_commit, update_hooking_server,
)
from .workflow_library import (
    installed_workflow_model_ids, sync_managed_workflows_from_pack,
    workflow_pack_needs_sync,
)


SOYA_NODE_NAMES = (
    "comfyui-instant-lora_v_soya", "comfyui-soya-custom-nodes",
    "comfyui-workflow-to-api-converter-endpoint",
)
UPDATE_CHECK = Path("update_cache") / "checked.json"


def read_update_check(project_root: Path) -> dict:
    path = data_root(project_root) / UPDATE_CHECK
    checked = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if not isinstance(checked, dict):
        raise ValueError("저장된 업데이트 확인 정보를 읽을 수 없습니다.")
    return checked if checked.get("branch", HOOKING_BRANCH) == HOOKING_BRANCH else {}


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


class WorkshopUpdates:
    def __init__(self, service, *, stop_comfy):
        self.service = service
        self.stop_comfy = stop_comfy
        self.root = install_root(service.project_root)
        self.backup_root = data_root(self.root) / "update_backup"
        self.state_path = data_root(self.root) / UPDATE_CHECK
        self.cache_root = self.state_path.parent
        self.checked = read_update_check(self.root)

    @staticmethod
    def _head(path: Path) -> str | None:
        return git_head(path) if (path / ".git").is_dir() else None

    def _git(self, path: Path, *args: str) -> str:
        return _run_git_capture(
            path,
            *args,
            error_message=f"Git 정보를 확인하지 못했습니다: {path}",
        ).decode("utf-8").strip()

    def _require_git_repository(self, path: Path) -> None:
        if (path / ".git").is_dir():
            return
        if path.resolve() == self.root.resolve():
            raise ValueError(
                f"이 폴더는 Git 설치(.git 폴더)가 없어 자동 업데이트를 사용할 수 없습니다: {path}. "
                "공방을 종료한 뒤 설치 폴더의 repair_git_update.bat를 실행해 Git 연결을 복구하세요."
            )
        raise ValueError(f"Git 저장소(.git 폴더)가 없어 업데이트할 수 없습니다: {path}")

    def _verify_origin(self, path: Path, repository: str) -> None:
        self._require_git_repository(path)
        if _normalize_repository(self._git(path, "remote", "get-url", "origin")) != _normalize_repository(repository):
            raise ValueError(f"업데이트 저장소 주소가 다릅니다: {path.name}")

    def _save(self) -> None:
        write_json_atomic(self.state_path, self.checked)

    def backup_status(self) -> dict:
        # Never traverse a user-created junction outside this installation.
        if self.backup_root.is_symlink() or self.backup_root.is_junction() or self.backup_root.resolve() != self.root / "data" / "update_backup":
            raise ValueError("BACKUP 경로를 확인하세요.")
        return {"path": str(self.backup_root), "bytes": _tree_logical_file_bytes(self.backup_root) if self.backup_root.is_dir() else 0}

    def _bundled_workflow_pack_path(self) -> Path:
        candidate = self.service.manifest.source_path.parent / "workflows.soyawfp"
        if candidate.is_file():
            return candidate
        return Path(__file__).resolve().parent / "resources" / "workflows.soyawfp"

    def _workflow_pack_needs_sync(self, manifest: InstallManifest) -> bool:
        if not self.service.comfy_root.is_dir():
            return False
        return workflow_pack_needs_sync(
            pack_path=self._bundled_workflow_pack_path(),
            library_root=self.service.workflow_library_root,
            manifest=manifest,
            comfy_root=self.service.comfy_root,
        )

    def _missing_update_models(self, manifest: InstallManifest) -> list[dict] | None:
        comfy_root = self.service.comfy_root
        if not (comfy_root / "main.py").is_file() or not uv_python_path(comfy_root / ".venv").is_file():
            return None
        required_ids = set(default_install_model_ids(manifest.models))
        required_ids.update(
            installed_workflow_model_ids(
                comfy_root=comfy_root,
                library_root=self.service.workflow_library_root,
                manifest=manifest,
            )
        )
        return missing_models(models=[model for model in manifest.models if model["id"] in required_ids], comfy_root=comfy_root)

    def status(self) -> dict:
        current = self._head(self.root)
        checked = self.checked if current else {}
        target = checked.get("application")
        ahead = behind = 0
        if target and current:
            try:
                ahead, behind = map(int, self._git(self.root, "rev-list", "--left-right", "--count", f"{current}...{target}").split())
            except (HookingServerUpdateError, ValueError):
                # Discard stale checked.json cache if the previously fetched commit no longer exists locally.
                self.checked = {}
                checked = {}
                target = None
                ahead = behind = 0
        manifest = load_install_manifest(self.service.manifest.source_path)
        missing = self._missing_update_models(manifest)
        desired = checked.get("comfy", manifest.comfy)
        nodes = []
        for name in SOYA_NODE_NAMES:
            node = next(node for node in manifest.custom_nodes if node["name"] == name)
            head = self._head(self.service.comfy_root / "custom_nodes" / name)
            node_target = checked.get("nodes", {}).get(name)
            nodes.append({"name": name, "current": head, "target": node_target,
                          "required_ref": node.get("ref"), "update_needed": bool(node_target and head != node_target)})
        comfy_head = self._head(self.service.comfy_root)
        desired_data = checked.get("manifest", manifest.data)
        desired_manifest = InstallManifest(manifest.source_path, desired_data, manifest.sha256)
        changes = []
        if comfy_head and comfy_head != desired["ref"]:
            changes.append("ComfyUI 버전")
        if comfy_head:
            receipt = load_runtime_receipt(self.service.comfy_root) or {}
            python = receipt.get("python", {})
            profile_id = python.get("profile_id")
            if not profile_id or python.get("signature") != desired_python_signature(
                desired_manifest, profile_id=profile_id, install_mode=self.service._installed_install_mode(),
            ):
                changes.append("Python 실행 환경")
            dependency_nodes = custom_nodes_for_profile(
                [node for node in desired_manifest.custom_nodes if node["name"] not in SOYA_NODE_NAMES],
                cpu_only=python.get("profile_kind") == "cpu",
            )
            states = collect_custom_node_state(self.service.comfy_root, dependency_nodes)
            for node in dependency_nodes:
                actual = states[node["name"]]
                if (not actual.get("exists")
                    or node.get("source_type") == "git" and node.get("existing_policy") != "reuse_if_same_origin" and node.get("ref") and actual.get("head") != node["ref"]
                    or node.get("source_type") == "archive" and actual.get("archive_sha256") != node["sha256"]):
                    changes.append("의존 커스텀 노드")
                    break
        restart_required = bool(current and self.service._startup_project_head and current != self.service._startup_project_head)
        workflow_sync_needed = self._workflow_pack_needs_sync(manifest)
        return {
            "checked_at": checked.get("checked_at"), "job": self.service.status(),
            "application": {"current": current, "target": target, "ahead": ahead, "behind": behind,
                            "update_needed": bool(behind or checked.get("workflows_pending") or workflow_sync_needed),
                            "commits": checked.get("commits", []), "restart_required": restart_required},
            "nodes": nodes,
            "missing_models": None if missing is None else [
                {"path": model["relative_path"], "size": model["size"]} for model in missing
            ],
            "comfy": {"current": comfy_head, "version": desired["version"], "target": desired["ref"],
                      "required_version": manifest.comfy["version"], "required_ref": manifest.comfy["ref"],
                      "update_needed": bool(changes), "changes": changes},
            "backup": self.backup_status(),
        }

    def clear_backups(self) -> dict:
        with self.service._lock:
            if self.service._thread is not None and self.service._thread.is_alive():
                raise ValueError("진행 중인 작업이 끝난 뒤 BACKUP을 비우세요.")
            self.backup_status()
            if self.backup_root.exists():
                _cleanup_replaced_executables(self.backup_root)
                for child in list(self.backup_root.iterdir()):
                    if child.name == _REPLACED_EXECUTABLES_DIR_NAME:
                        continue
                    if child.is_dir() and not child.is_symlink():
                        _remove_tree_force_writable(child)
                    else:
                        child.unlink(missing_ok=True)
                try:
                    self.backup_root.rmdir()
                except OSError:
                    pass
        return self.status()

    def start_missing_models(self, civitai_key: str) -> dict:
        missing = self._missing_update_models(load_install_manifest(self.service.manifest.source_path))
        if missing is None:
            raise ValueError("내장 ComfyUI를 먼저 설치하세요.")
        if not missing:
            return self.status()
        self.service.start_missing_models(models=missing, civitai_key=civitai_key, operation="panel_missing-models")
        return self.status()

    def _validate_action(self, action: str, state: dict, workflow_key: str) -> None:
        if not state["checked_at"]:
            raise ValueError("먼저 커밋 가져오기를 실행하세요.")
        if state["application"]["restart_required"]:
            raise ValueError("공방을 다시 실행한 뒤 업데이트를 계속하세요.")
        if action != "application":
            if state["application"]["update_needed"]:
                raise ValueError("공방 업데이트를 먼저 실행하세요.")
            if not uv_python_path(self.service.comfy_root / ".venv").is_file():
                raise ValueError("내장 ComfyUI를 먼저 설치하세요.")
        elif self.service.comfy_root.is_dir() and not workflow_key:
            raise ValueError("초기 설치에 사용할 암호키를 입력하고 저장하세요.")
        if action == "application" and state["application"]["ahead"] and state["application"]["behind"]:
            raise ValueError("로컬과 원격의 커밋 이력이 갈라져 있습니다. 저장소 이력을 확인하세요.")

    def start(self, action: str, *, workflow_key: str = "", civitai_key: str = "", resume: bool = False) -> dict:
        from .service import _UPDATE_PHASES
        with self.service._lock:
            if self.service._thread is not None and self.service._thread.is_alive():
                raise ValueError("이미 설치 또는 업데이트 작업이 진행 중입니다.")
            if action in {"fetch", "sequential"}:
                self._require_git_repository(self.root)
            else:
                self._validate_action(action, self.status(), workflow_key)
            base_phases = (("fetch", "커밋 가져오기"), ("application", "공방과 내장 워크플로우 업데이트"))
            if action == "sequential":
                phases = (*base_phases, *_UPDATE_PHASES[:-1], ("models", "누락 모델 다운로드"), _UPDATE_PHASES[-1])
            elif action in {"comfy", "soya"}:
                phases = _UPDATE_PHASES
            else:
                phases = tuple(phase for phase in base_phases if phase[0] == action)
            self.service._start_operation(
                operation=f"panel_{action}", phases=phases, target=self._run,
                kwargs={"action": action, "workflow_key": workflow_key, "civitai_key": civitai_key, "resume": resume},
            )
        return self.status()

    def _fetch(self) -> dict:
        self._verify_origin(self.root, HOOKING_REPOSITORY)
        target = fetch_hooking_commit(self.root, cancel_event=self.service._cancel, log=self.service._log)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        manifest_path = self.cache_root / "install_manifest.json"
        manifest_path.write_bytes(
            _run_git_capture(
                self.root,
                "show",
                f"{target}:src/comfy_installer/resources/install_manifest.json",
                error_message=f"원격 설치 매니페스트를 읽지 못했습니다: {self.root}",
            )
        )
        manifest = load_install_manifest(manifest_path)
        nodes = {}
        for name in SOYA_NODE_NAMES:
            node = next(node for node in manifest.custom_nodes if node["name"] == name)
            path = self.service.comfy_root / "custom_nodes" / name
            if not (path / ".git").is_dir():
                path = self.cache_root / name
                if not (path / ".git").is_dir():
                    path.mkdir(parents=True, exist_ok=True)
                    run_command(["git", "init"], cwd=path)
                run_command(["git", "config", "remote.origin.url", node["repository"]], cwd=path)
            self._verify_origin(path, node["repository"])
            run_command(["git", "fetch", "origin", node.get("tracking_branch", "main")], cwd=path, cancel_event=self.service._cancel, log=self.service._log, timeout=900)
            nodes[name] = self._git(path, "rev-parse", "FETCH_HEAD")
        commits = self._git(self.root, "log", "-20", "--format=%h%x09%s", f"HEAD..{target}").splitlines()
        previous = self.checked
        self.checked = {"checked_at": _now(), "branch": HOOKING_BRANCH, "application": target, "comfy": manifest.comfy, "manifest": manifest.data,
                        "nodes": nodes, "commits": commits,
                        "workflows_pending": previous.get("workflows_pending", False),
                        "resume_sequential": previous.get("resume_sequential", False)}
        self._save()
        return {"message": "커밋을 가져왔습니다."}

    def _update_application(self, workflow_key: str) -> dict:
        self.checked["workflows_pending"] = True
        self._save()
        target = self.checked["application"]
        state = self.status()["application"]
        result = {"changed": False, "restart_required": False}
        if state["behind"]:
            result = update_hooking_server(
                project_root=self.service.project_root, config_path=self.service.config_path,
                backup_dir=self.backup_root / "config", cancel_event=self.service._cancel,
                log=self.service._log, target_ref=target,
            )
            # The newly fetched release can require a newer pack reader. Resume
            # the bundled-workflow phase after the new application has started.
            if result.get("restart_required"):
                return {**result, "workflow_pending": True,
                        "message": "공방을 다시 실행한 뒤 공방 업데이트를 눌러 내장 워크플로우 적용을 완료하세요."}
        if self.service.comfy_root.is_dir():
            manifest = load_install_manifest(self.service.manifest.source_path)
            if self.service._cancel.is_set():
                raise ValueError("공방 업데이트를 중단했습니다.")
            selection = sync_managed_workflows_from_pack(
                comfy_root=self.service.comfy_root,
                library_root=self.service.workflow_library_root,
                pack_path=self._bundled_workflow_pack_path(),
                passphrase=workflow_key,
                work_root=self.service.work_root,
                manifest=manifest,
                log=self.service._log,
            )
            if selection.workflow_bindings:
                apply_repaired_workflow_bindings(
                    config_path=self.service.config_path, backup_dir=self.backup_root / "config",
                    comfy_root=self.service.comfy_root, workflow_bindings=selection.workflow_bindings,
                )
        self.checked["workflows_pending"] = False
        self._save()
        return {**result, "message": "공방 업데이트를 완료했습니다.", "workflow": True}

    def _update_runtime(self, action: str) -> dict | None:
        quarantines = []
        try:
            manifest = load_install_manifest(self.service.manifest.source_path)
            data = copy.deepcopy(manifest.data)
            for node in data["custom_nodes"]:
                if node["name"] in SOYA_NODE_NAMES:
                    node.pop("tracking_branch", None)
                    node["ref"] = (self.checked["nodes"][node["name"]] if action == "soya"
                                   else self._head(self.service.comfy_root / "custom_nodes" / node["name"]) or node.get("ref") or self.checked["nodes"][node["name"]])
            if action == "soya":
                data["comfy"]["ref"] = self._head(self.service.comfy_root)
            active = InstallManifest(manifest.source_path, data, hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest())
            paths = ([self.service.comfy_root] if action == "comfy" else []) + [
                self.service.comfy_root / "custom_nodes" / node["name"] for node in data["custom_nodes"]
                if node["source_type"] == "git" and ((node["name"] in SOYA_NODE_NAMES) == (action == "soya"))
            ]
            for path in paths:
                if (path / ".git").is_dir():
                    node = next((node for node in data["custom_nodes"] if node["name"] == path.name), None)
                    target = node["ref"] if node is not None else data["comfy"]["ref"]
                    repository = node["repository"] if node is not None else data["comfy"]["repository"]
                    self._verify_origin(path, repository)
                    if self._head(path) != target:
                        run_command(["git", "fetch", "origin", target], cwd=path, cancel_event=self.service._cancel, log=self.service._log, timeout=900)
                    quarantines.append((path, _prepare_untracked_quarantine(path, log=self.service._log, backup_root=self.backup_root / "untracked" / path.name, target_ref=target)))
            return self.service._apply_update(install_mode=self.service._installed_install_mode(), component=action, manifest_override=active)
        finally:
            restore_errors = []
            for path, quarantine in reversed(quarantines):
                try:
                    _restore_untracked_quarantine(path, quarantine, log=self.service._log, keep_conflicts=True)
                except Exception as exc:
                    self.service._log(str(exc), "error")
                    restore_errors.append(str(exc))
            if restore_errors:
                raise RuntimeError("\n".join(restore_errors))

    def _check_cancelled(self) -> None:
        if self.service._cancel.is_set():
            raise ValueError("업데이트를 중단했습니다.")

    def _stop_comfy(self) -> None:
        self.service._log("업데이트를 준비합니다. 공방에서 실행한 Comfy를 종료합니다.")
        self.stop_comfy()
        self._check_cancelled()
        self.service._require_comfy_not_in_use()

    def _run_sequential(self, workflow_key: str, civitai_key: str, resume: bool) -> dict | None:
        if resume:
            self.checked.pop("resume_sequential", None)
            self._save()
            self.service._log("재실행 전 가져온 버전으로 순차적 업데이트를 계속합니다.")
        else:
            self.service._set_phase("fetch")
            self._fetch()
        self._check_cancelled()
        state = self.status()
        application = state["application"]
        if not state["checked_at"]:
            raise ValueError("업데이트 대상 브랜치가 변경되었습니다. 순차적 업데이트를 다시 실행하세요.")
        if application["restart_required"]:
            return self._wait_for_restart()
        change_application = application["update_needed"]
        installed = state["missing_models"] is not None
        change_nodes = installed and any(node["update_needed"] for node in state["nodes"])
        change_comfy = installed and state["comfy"]["update_needed"]
        if change_application:
            self._validate_action("application", state, workflow_key)
        if change_application or change_nodes or change_comfy:
            self._stop_comfy()
        if change_application:
            self.service._set_phase("application")
            result = self._update_application(workflow_key)
            if result.get("restart_required"):
                return self._wait_for_restart()
        for action, needed, label in (("soya", change_nodes, "Soya 커스텀 노드"), ("comfy", change_comfy, "Comfy")):
            self._check_cancelled()
            if needed:
                self.service._log(f"{label} 업데이트를 시작합니다.")
                if self._update_runtime(action) is None:
                    return None  # The installer recorded the failure and its rollback result.
        self._check_cancelled()
        downloaded_models = False
        if installed:
            manifest = load_install_manifest(self.service.manifest.source_path)
            models = self._missing_update_models(manifest)
            if models is None:
                raise ValueError("누락 모델을 설치할 내장 ComfyUI를 찾을 수 없습니다.")
            if models:
                self.service._install_missing_models(models, civitai_key)
                downloaded_models = True
        else:
            self.service._log("내장 ComfyUI가 설치되지 않아 런타임과 모델 업데이트를 건너뜁니다.")
        changed = bool(change_application or change_nodes or change_comfy or downloaded_models)
        return {"message": "순차적 업데이트를 완료했습니다." if changed else "업데이트할 항목이 없습니다.",
                "changed": changed}

    def _wait_for_restart(self) -> dict:
        self.checked["resume_sequential"] = True
        self._save()
        return {"message": "공방을 다시 실행하면 남은 업데이트를 자동으로 계속합니다.", "restart_required": True}

    def _run(self, *, action: str, workflow_key: str, civitai_key: str, resume: bool) -> None:
        try:
            if action == "sequential":
                result = self._run_sequential(workflow_key, civitai_key, resume)
            elif action == "fetch":
                self.service._set_phase(action)
                result = self._fetch()
            else:
                self._stop_comfy()
                if action == "application":
                    self.service._set_phase(action)
                    result = self._update_application(workflow_key)
                else:
                    result = self._update_runtime(action)
            if result is not None:
                if result.get("message"):
                    self.service._log(result["message"])
                self.service._finish_update(result)
        except Exception as exc:
            self.service._log(str(exc), "error")
            with self.service._lock:
                self.service._state.update(state="cancelled" if self.service._cancel.is_set() else "failed", finished_at=_now(), error=str(exc))
