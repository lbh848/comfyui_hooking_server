"""VastService — 인스턴스 라이프사이클/모델 준비/원격 ComfyUI 실행 총괄.

준비 흐름(마법사 ④단계):
  1. 인스턴스 생성 (이미지: Modal과 동일한 bh848/soya-comfy-runtime, onstart 대기 스크립트)
  2. SSH 키 부착 → paramiko 접속
  3. 실제 SSH 인증 확인
  4. 병렬 A: sftp 업로드 — 로컬 노드 전송·설치 + 선택 LoRA/'upload' 배정 모델 병렬 스트림
     병렬 B: 원격 다운로드 스크립트 — HF/Civitai/URL 모델
     실제 파일의 누적 전송량으로 남은 전송 ETA를 계속 갱신
  5. SSH 로컬 터널 생성 + /tmp/soya_ready 터치 → ComfyUI(8188) 기동
  6. 로컬 터널 헬스체크 → 'ready'
"""
from __future__ import annotations

from app_paths import config_root, data_root
from comfy_runtime import cancel_comfy_prompt
from lora_paths import lora_artifact_destination

import asyncio
import base64
import contextvars
import errno
import hashlib
import json
import os
import posixpath
import queue
import shlex
import shutil
import stat
import tempfile
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import aiohttp

from runtime_temp import runtime_temp_root

from .client import VastApiError, VastClient
from .favorites import VastMachineFavorites
from .image_pull_progress import build_pull_progress, parse_daemon_pull_states
from .model_sources import (
    build_download_plan,
    defaults_from_manifest,
    load_mapping,
)
from .preflight import (
    actual_transfer_result,
    calculate_actual_transfer_estimate,
    calculate_transfer_totals,
    empty_preflight_state,
    failed_result,
    informational_result,
)
from .settings import VastSettings, load_key_files
from remote_comfy_vram import (
    DEFAULT_REMOTE_COMFY_VRAM_MODE,
    remote_comfy_vram_arguments,
)
from .ssh_tunnel import ComfySshTunnel

COMFY_ROOT_REMOTE = "/root/ComfyUI"
COMFY_INPUT_REMOTE = f"{COMFY_ROOT_REMOTE}/input"
COMFY_OUTPUT_REMOTE = f"{COMFY_ROOT_REMOTE}/output"
COMFY_LORA_OUTPUT_REMOTE = f"{COMFY_ROOT_REMOTE}/models/loras/SOYA_CHAR_LORA"
READY_FLAG = "/tmp/soya_ready"
MODELS_DONE_FLAG = "/tmp/soya_models_done"
BUILD_COMPLETE_FLAG = "/tmp/soya_build_complete"
# 비용 보호 기본값. 시간 제한은 없고 예상 빌드비 상한만 존재한다.
MAX_BUILD_COST_USD = 0.25
NO_PROGRESS_WARNING_SECONDS = 180
WATCHDOG_POLL_SECONDS = 10
SSH_CONNECT_TIMEOUT_SECONDS = 60
SSH_STATUS_POLL_SECONDS = 10
SSH_CONNECT_ATTEMPTS = 10
SSH_INITIAL_AUTH_ATTEMPTS = 4
SSH_KEY_REATTACH_SETTLE_SECONDS = 5
WATCHDOG_STATUS_MAX_AGE_SECONDS = 25
RECOVERY_HEALTH_ATTEMPTS = 12
RECOVERY_HEALTH_POLL_SECONDS = 5
# 계정/잔액은 작업 진행 상태가 아니므로 자주 조회하지 않는다. 화면의 5초 갱신은
# 이 캐시를 읽고, 실제 /users/current/ 호출은 정상일 때 5분에 한 번만 수행한다.
ACCOUNT_STATUS_CACHE_SECONDS = 300
ACCOUNT_STATUS_ERROR_BACKOFF_SECONDS = (60, 120, 300)
IMAGE_PULL_POLL_SECONDS = 20
IMAGE_PULL_LOG_TAIL = 1000
ACTUAL_TRANSFER_WINDOW_SECONDS = 30
ACTUAL_TRANSFER_PUBLISH_SECONDS = 1
# LoRA/'upload' 모델 동시 sftp 스트림 수. 단일 paramiko 스트림은 RTT/창 크기에
# 묶여 속도 상한이 낮아, Modal batch_upload처럼 병렬로 올려야 업링크를 채운다.
UPLOAD_PARALLEL_STREAMS = 8
LORA_DELETE_OUTBOX_VERSION = 1
LORA_DELETE_RETRY_MIN_SECONDS = 5
LORA_DELETE_RETRY_MAX_SECONDS = 60
# 고정 런타임 이미지는 CUDA 12.8 바이너리를 사용한다. 오퍼 검색에서 이보다
# 낮은 cuda_max_good 머신을 제외해 호환성 문제로 유료 빌드가 실패하지 않게 한다.
MIN_RUNTIME_CUDA_VERSION = 12.8
SERVICE_LABEL_PREFIX = "soya-vast-"
_LAUNCH_CONTEXT: contextvars.ContextVar[str] = contextvars.ContextVar(
    "vast_launch_id", default=""
)


class LaunchCancelled(RuntimeError):
    """사용자 파괴/서버 종료로 중단된 launch 작업."""


class SshAuthenticationError(VastApiError):
    """SSH 서버에는 도달했지만 지정한 공개키 인증이 거부된 상태."""


def _log(message: str) -> None:
    print(f"[VAST] {message}")


def _format_transfer_bytes(value: int) -> str:
    size = max(0, int(value))
    if size >= 1024**3:
        return f"{size / 1024**3:.2f}GiB"
    if size >= 1024**2:
        return f"{size / 1024**2:.1f}MiB"
    if size >= 1024:
        return f"{size / 1024:.1f}KiB"
    return f"{size}B"


class VastService:
    def __init__(self, project_root: str | Path, get_config: Callable[[], dict]) -> None:
        self.project_root = Path(project_root).resolve()
        self._get_config = get_config
        self._client: VastClient | None = None
        self._comfy_tunnel: ComfySshTunnel | None = None
        self._launch_task: asyncio.Task | None = None
        self._recovery_task: asyncio.Task | None = None
        self._watchdog_task: asyncio.Task | None = None
        self._watchdog_launch_id = ""
        self._launch_lock = asyncio.Lock()
        self._destroy_lock = asyncio.Lock()
        self._instance_status_lock = asyncio.Lock()
        self._instance_status_cache: dict[
            int, tuple[float, dict[str, Any]]
        ] = {}
        self._account_status_lock = asyncio.Lock()
        self._account_status_cache: tuple[float, dict[str, Any]] | None = None
        self._account_status_failure_count = 0
        self._image_pull_lock = asyncio.Lock()
        self._image_pull_last_poll_monotonic = 0.0
        self._image_manifest_cache: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._log_secrets: set[str] = set()
        self._state_lock = threading.RLock()
        self._actual_transfer_runtime: dict[str, dict[str, Any]] = {}
        self._guard_write_lock = threading.Lock()
        self._guard_path = data_root(self.project_root) / "runtime" / "vast_launch_guard.json"
        self._lora_delete_outbox_path = (
            data_root(self.project_root) / "runtime" / "vast_lora_delete_outbox.json"
        )
        self._lora_delete_outbox_lock = threading.Lock()
        self._lora_delete_flush_task: asyncio.Task | None = None
        self._lora_download_lock = asyncio.Lock()
        # 빌드 완료 후 LoRA 동기화(업로드) 작업 상태 — Modal start_lora_operation과 동일 형태.
        self._lora_operation_state: dict[str, Any] = {"state": "idle"}
        self._lora_operation_state_lock = threading.Lock()
        self._lora_operation_task: asyncio.Task | None = None
        self._lora_operation_lock = asyncio.Lock()
        self.favorites = VastMachineFavorites(self.project_root)
        self._favorite_lock = asyncio.Lock()
        self._workflow_lock = asyncio.Lock()
        self._active_ssh_endpoint: tuple[str, int, str] | None = None
        self._availability_callback: Callable[[], Any] | None = None
        # 생성 진행 상태(단일 인스턴스 운영 가정 — 파괴 후 재생성)
        self.launch: dict[str, Any] = self._new_launch_state()

    def set_availability_callback(self, callback: Callable[[], Any] | None) -> None:
        self._availability_callback = callback

    def _notify_availability_changed(self) -> None:
        callback = self._availability_callback
        if callback is None:
            return
        try:
            result = callback()
            if asyncio.iscoroutine(result):
                asyncio.create_task(result)
        except Exception as exc:
            print(
                "[VAST][QUEUE][ERROR] 가용 상태 변경 알림 실패: "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()

    def ready_for_queue(self) -> bool:
        return bool(
            self.settings().enabled
            and self.launch.get("state") == "ready"
            and self.launch.get("comfy_base_url")
            and self._comfy_tunnel is not None
            and self._active_ssh_endpoint is not None
        )

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _new_launch_state(
        self,
        *,
        state: str = "idle",
        launch_id: str = "",
        label: str = "",
        hourly_price_usd: float = 0.0,
    ) -> dict[str, Any]:
        now = time.time()
        return {
            "state": state,
            "launch_id": launch_id,
            "label": label,
            "instance_id": None,
            "machine_id": None,
            "destroyed_instance_id": None,
            "error": "",
            "steps": [],
            "current_step": "",
            "comfy_base_url": "",
            "started_at": self._utc_now() if state != "idle" else "",
            "started_at_epoch": now if state != "idle" else 0.0,
            "contract_started_at_epoch": 0.0,
            "updated_at": self._utc_now(),
            "last_progress_at_epoch": now if state != "idle" else 0.0,
            "instance_status": "",
            "instance_status_msg": "",
            "image_pull": {
                "available": False,
                "exact_progress_available": False,
                "phase": "waiting",
                "image": "",
                "total_bytes": 0,
                "confirmed_bytes": 0,
                "pending_bytes": 0,
                "minimum_percent": 0.0,
                "total_layers": 0,
                "confirmed_layers": 0,
                "pending_layers": [],
                "observed_layers": 0,
                "complete": False,
                "last_checked_at": "",
                "last_observed_progress_at_epoch": 0.0,
                "error": "",
                "_signature": "",
            },
            "preflight": empty_preflight_state(),
            "hourly_price_usd": max(0.0, float(hourly_price_usd or 0.0)),
            "status_history": [],
            "events": [],
            "last_watchdog_log_at_epoch": 0.0,
            "orphan_instance_ids": [],
            "recovered_was_ready": False,
            "instance_running_at_epoch": 0.0,
            "ssh_ready_at_epoch": 0.0,
            "protection_state": "armed" if state != "idle" else "off",
            "protection_reason": "",
            "destroy_reason": "",
            "destroy_automatic": False,
            "limits": {
                "max_build_cost_usd": MAX_BUILD_COST_USD,
                "no_progress_warning_seconds": NO_PROGRESS_WARNING_SECONDS,
            },
        }

    # ── 설정/클라이언트 ─────────────────────────────────────

    def settings(self) -> VastSettings:
        return VastSettings.from_mapping(
            self._get_config(), **load_key_files(self.project_root)
        )

    def _client_or_raise(self) -> VastClient:
        config = self.settings()
        if not config.api_key:
            raise VastApiError(
                "Vast API 키가 설정되지 않았습니다. 설정에서 API 키를 먼저 입력하세요."
            )
        self._log_secrets.update(
            value
            for value in (config.api_key, config.civitai_api_key)
            if value
        )
        if self._client is None:
            self._client = VastClient(config.api_key)
        return self._client

    def _load_guard_state(self) -> dict[str, Any]:
        if not self._guard_path.is_file():
            print(f"[VAST_GUARD] 복구 상태 파일 없음: {self._guard_path}")
            return {}
        try:
            data = json.loads(self._guard_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(
                    f"복구 상태 최상위 값은 객체여야 합니다: {type(data).__name__}"
                )
            return data
        except (OSError, ValueError) as exc:
            print(
                "[VAST_GUARD][ERROR] 복구 상태 읽기 실패: "
                f"path={self._guard_path}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            return {}

    @staticmethod
    def _saved_launch_ready_hint(saved: dict[str, Any]) -> bool:
        """구버전 guard까지 포함해 원격 빌드 완료 상태였는지 판별한다."""
        if str(saved.get("state") or "") == "ready":
            return True
        if bool(saved.get("recovered_was_ready")):
            return True
        if str(saved.get("protection_state") or "") == "ready":
            return True
        return any(
            str(step.get("key") or "") == "comfy"
            and str(step.get("state") or "") == "done"
            for step in saved.get("steps") or []
            if isinstance(step, dict)
        )

    def _persist_guard_state(self) -> None:
        """재시작 복구에 필요한 launch 상태를 UTF-8/원자 교체로 저장한다."""
        snapshot = dict(self.launch)
        try:
            with self._guard_write_lock:
                self._guard_path.parent.mkdir(parents=True, exist_ok=True)
                if self._guard_path.is_file():
                    backup_dir = data_root(self.project_root) / "backups" / "vast_launch_guard"
                    backup_dir.mkdir(parents=True, exist_ok=True)
                    backup_path = backup_dir / f"vast_launch_guard_{time.time_ns()}.json"
                    shutil.copy2(self._guard_path, backup_path)
                    backups = sorted(
                        backup_dir.glob("vast_launch_guard_*.json"),
                        key=lambda path: path.stat().st_mtime,
                    )
                    for old in backups[:-5]:
                        try:
                            old.unlink()
                        except OSError as exc:
                            print(
                                "[VAST_GUARD][ERROR] 오래된 백업 정리 실패: "
                                f"path={old}, error={type(exc).__name__}: {exc}"
                            )
                            traceback.print_exc()
                temp_path = self._guard_path.with_suffix(".json.tmp")
                temp_path.write_text(
                    json.dumps(snapshot, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                os.replace(temp_path, self._guard_path)
        except (OSError, TypeError, ValueError) as exc:
            print(
                "[VAST_GUARD][ERROR] 복구 상태 저장 실패(재시작 보호 약화): "
                f"path={self._guard_path}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()

    def _load_lora_delete_outbox_unlocked(self) -> list[dict[str, Any]]:
        path = self._lora_delete_outbox_path
        if not path.is_file():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            raw_items = payload.get("items") if isinstance(payload, dict) else payload
            if not isinstance(raw_items, list):
                raise ValueError(
                    "Vast LoRA 삭제 outbox items는 배열이어야 합니다: "
                    f"type={type(raw_items).__name__}"
                )
            items: list[dict[str, Any]] = []
            for raw in raw_items:
                if not isinstance(raw, dict):
                    print(
                        "[VAST_CLEANUP][ERROR] 객체가 아닌 outbox 항목 무시: "
                        f"value={raw!r}"
                    )
                    continue
                try:
                    instance_id = int(raw.get("instance_id") or 0)
                    remote_path = posixpath.normpath(
                        str(raw.get("remote_path") or "").replace("\\", "/")
                    )
                    size = int(raw.get("size") or 0)
                    mtime = int(raw.get("mtime") or 0)
                    sha256 = str(raw.get("sha256") or "").strip().lower()
                    attempts = max(0, int(raw.get("attempts") or 0))
                    if (
                        instance_id <= 0
                        or not remote_path.startswith(COMFY_LORA_OUTPUT_REMOTE + "/")
                        or size < 0
                        or mtime < 0
                        or len(sha256) != 64
                        or any(character not in "0123456789abcdef" for character in sha256)
                    ):
                        raise ValueError("필수 식별 정보가 안전하지 않거나 누락됨")
                    items.append(
                        {
                            "instance_id": instance_id,
                            "launch_id": str(raw.get("launch_id") or ""),
                            "remote_path": remote_path,
                            "relative_path": str(raw.get("relative_path") or ""),
                            "size": size,
                            "mtime": mtime,
                            "sha256": sha256,
                            "created_at": str(raw.get("created_at") or self._utc_now()),
                            "attempts": attempts,
                            "last_error": str(raw.get("last_error") or ""),
                        }
                    )
                except (TypeError, ValueError) as exc:
                    print(
                        "[VAST_CLEANUP][ERROR] 잘못된 outbox 항목 무시: "
                        f"item={raw!r}, error={exc}"
                    )
                    traceback.print_exc()
            return items
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            print(
                "[VAST_CLEANUP][ERROR] LoRA 삭제 outbox 읽기 실패: "
                f"path={path}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            return []

    def _save_lora_delete_outbox_unlocked(
        self,
        items: list[dict[str, Any]],
    ) -> None:
        target = self._lora_delete_outbox_path
        temp_path = target.with_suffix(".json.tmp")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file():
                backup_dir = data_root(self.project_root) / "backups" / "vast_lora_delete_outbox"
                backup_dir.mkdir(parents=True, exist_ok=True)
                backup = backup_dir / f"vast_lora_delete_outbox_{time.time_ns()}.json"
                shutil.copy2(target, backup)
                backups = sorted(
                    backup_dir.glob("vast_lora_delete_outbox_*.json"),
                    key=lambda path: path.stat().st_mtime,
                )
                for old in backups[:-5]:
                    try:
                        old.unlink()
                    except OSError as exc:
                        print(
                            "[VAST_CLEANUP][ERROR] 오래된 outbox 백업 정리 실패: "
                            f"path={old}, error={type(exc).__name__}: {exc}"
                        )
                        traceback.print_exc()
            payload = {
                "version": LORA_DELETE_OUTBOX_VERSION,
                "items": items,
            }
            temp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temp_path, target)
        except Exception as exc:
            print(
                "[VAST_CLEANUP][ERROR] LoRA 삭제 outbox 저장 실패: "
                f"path={target}, items={len(items)}, "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            try:
                temp_path.unlink(missing_ok=True)
            except Exception as cleanup_exc:
                print(
                    "[VAST_CLEANUP][ERROR] 실패한 outbox 임시 파일 정리 실패: "
                    f"path={temp_path}, error={type(cleanup_exc).__name__}: {cleanup_exc}"
                )
                traceback.print_exc()
            raise

    def lora_cleanup_status(self) -> dict[str, Any]:
        with self._lora_delete_outbox_lock:
            items = self._load_lora_delete_outbox_unlocked()
        current_instance = int(self.launch.get("instance_id") or 0)
        current_items = [
            item for item in items if int(item.get("instance_id") or 0) == current_instance
        ]
        return {
            "pending_count": len(current_items),
            "pending_bytes": sum(max(0, int(item.get("size") or 0)) for item in current_items),
            "total_pending_count": len(items),
            "instance_id": current_instance or None,
            "flush_active": bool(
                self._lora_delete_flush_task
                and not self._lora_delete_flush_task.done()
            ),
        }

    def _enqueue_lora_delete_retry_sync(
        self,
        artifact: dict[str, Any],
        *,
        error: Exception,
    ) -> None:
        instance_id = int(self.launch.get("instance_id") or 0)
        if instance_id <= 0:
            print(
                "[VAST_CLEANUP][ERROR] 인스턴스 ID가 없어 원격 삭제 재시도 예약 실패: "
                f"artifact={artifact!r}, error={type(error).__name__}: {error}"
            )
            return
        queued = {
            "instance_id": instance_id,
            "launch_id": str(self.launch.get("launch_id") or ""),
            "remote_path": str(artifact["remote_path"]),
            "relative_path": str(artifact.get("relative_path") or ""),
            "size": max(0, int(artifact.get("size") or 0)),
            "mtime": max(0, int(artifact.get("mtime") or 0)),
            "sha256": str(artifact["sha256"]).lower(),
            "created_at": self._utc_now(),
            "attempts": 0,
            "last_error": f"{type(error).__name__}: {error}",
        }
        key = (
            queued["instance_id"],
            queued["remote_path"],
            queued["sha256"],
        )
        with self._lora_delete_outbox_lock:
            items = self._load_lora_delete_outbox_unlocked()
            existing = {
                (
                    int(item.get("instance_id") or 0),
                    str(item.get("remote_path") or ""),
                    str(item.get("sha256") or ""),
                )
                for item in items
            }
            if key not in existing:
                items.append(queued)
                self._save_lora_delete_outbox_unlocked(items)
                print(
                    "[VAST_CLEANUP] 원격 LoRA 삭제 재시도 예약: "
                    f"instance={instance_id}, remote={queued['remote_path']!r}, "
                    f"size={queued['size']}"
                )
            else:
                print(
                    "[VAST_CLEANUP] 원격 LoRA 삭제가 이미 예약됨: "
                    f"instance={instance_id}, remote={queued['remote_path']!r}"
                )

    @staticmethod
    def _is_remote_missing_error(exc: Exception) -> bool:
        return isinstance(exc, FileNotFoundError) or getattr(exc, "errno", None) == errno.ENOENT

    @staticmethod
    def _remote_sha256_sync(ssh: Any, remote_path: str) -> str:
        command = f"sha256sum -- {shlex.quote(remote_path)}"
        _stdin, stdout, stderr = ssh.exec_command(command, timeout=300)
        exit_code = stdout.channel.recv_exit_status()
        output = stdout.read().decode("utf-8", "replace").strip()
        error = stderr.read().decode("utf-8", "replace").strip()
        if exit_code != 0 or not output:
            raise RuntimeError(
                "원격 SHA-256 계산 실패: "
                f"exit={exit_code}, remote={remote_path!r}, stderr={error[-500:]}"
            )
        digest = output.split()[0].strip().lower()
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise RuntimeError(
                f"원격 SHA-256 응답 형식 오류: remote={remote_path!r}, value={digest!r}"
            )
        return digest

    def _delete_remote_lora_outbox_item_sync(self, item: dict[str, Any]) -> str:
        current_instance = int(self.launch.get("instance_id") or 0)
        item_instance = int(item.get("instance_id") or 0)
        if not current_instance or current_instance != item_instance:
            raise RuntimeError(
                "삭제 outbox 인스턴스가 현재 Vast 인스턴스와 다릅니다: "
                f"queued={item_instance}, current={current_instance}"
            )
        remote_path = posixpath.normpath(
            str(item.get("remote_path") or "").replace("\\", "/")
        )
        if not remote_path.startswith(COMFY_LORA_OUTPUT_REMOTE + "/"):
            raise ValueError(f"안전하지 않은 Vast LoRA 삭제 경로: {remote_path!r}")
        host, port, private_key_path = self._require_ssh_endpoint()
        ssh = self._ssh_connect(host, port, private_key_path)
        try:
            sftp = ssh.open_sftp()
            try:
                try:
                    remote_stat = sftp.stat(remote_path)
                except Exception as exc:
                    if self._is_remote_missing_error(exc):
                        print(
                            "[VAST_CLEANUP] 원격 LoRA가 이미 없어 정리 완료 처리: "
                            f"remote={remote_path!r}"
                        )
                        return "missing"
                    raise
                expected_size = int(item.get("size") or 0)
                expected_mtime = int(item.get("mtime") or 0)
                actual_size = int(getattr(remote_stat, "st_size", 0) or 0)
                actual_mtime = int(getattr(remote_stat, "st_mtime", 0) or 0)
                actual_sha256 = self._remote_sha256_sync(ssh, remote_path)
                if (
                    actual_size != expected_size
                    or (expected_mtime and actual_mtime != expected_mtime)
                    or actual_sha256 != str(item.get("sha256") or "").lower()
                ):
                    print(
                        "[VAST_CLEANUP][CRITICAL] 원격 파일이 다운로드 이후 변경되어 "
                        "삭제하지 않습니다: "
                        f"remote={remote_path!r}, expected_size={expected_size}, "
                        f"actual_size={actual_size}, expected_mtime={expected_mtime}, "
                        f"actual_mtime={actual_mtime}, actual_sha256={actual_sha256}"
                    )
                    return "changed"
                sftp.remove(remote_path)
                try:
                    sftp.stat(remote_path)
                except Exception as exc:
                    if self._is_remote_missing_error(exc):
                        print(
                            "[VAST_CLEANUP] 원격 LoRA 삭제 및 부재 확인 완료: "
                            f"remote={remote_path!r}, bytes={expected_size}"
                        )
                        return "deleted"
                    raise
                raise RuntimeError(
                    f"Vast LoRA 삭제 후에도 원격 파일이 존재합니다: {remote_path}"
                )
            finally:
                sftp.close()
        finally:
            ssh.close()

    def _remove_lora_delete_outbox_item_sync(self, target: dict[str, Any]) -> None:
        target_key = (
            int(target.get("instance_id") or 0),
            str(target.get("remote_path") or ""),
            str(target.get("sha256") or ""),
        )
        with self._lora_delete_outbox_lock:
            items = self._load_lora_delete_outbox_unlocked()
            remaining = [
                item
                for item in items
                if (
                    int(item.get("instance_id") or 0),
                    str(item.get("remote_path") or ""),
                    str(item.get("sha256") or ""),
                )
                != target_key
            ]
            self._save_lora_delete_outbox_unlocked(remaining)

    def _record_lora_delete_retry_error_sync(
        self,
        target: dict[str, Any],
        error: Exception,
    ) -> int:
        target_key = (
            int(target.get("instance_id") or 0),
            str(target.get("remote_path") or ""),
            str(target.get("sha256") or ""),
        )
        attempts = int(target.get("attempts") or 0) + 1
        with self._lora_delete_outbox_lock:
            items = self._load_lora_delete_outbox_unlocked()
            for item in items:
                key = (
                    int(item.get("instance_id") or 0),
                    str(item.get("remote_path") or ""),
                    str(item.get("sha256") or ""),
                )
                if key == target_key:
                    item["attempts"] = attempts
                    item["last_error"] = f"{type(error).__name__}: {error}"
                    break
            self._save_lora_delete_outbox_unlocked(items)
        return attempts

    async def _flush_lora_delete_outbox(self) -> None:
        while self.ready_for_queue():
            current_instance = int(self.launch.get("instance_id") or 0)
            with self._lora_delete_outbox_lock:
                items = self._load_lora_delete_outbox_unlocked()
            target = next(
                (
                    item
                    for item in items
                    if int(item.get("instance_id") or 0) == current_instance
                ),
                None,
            )
            if target is None:
                return
            try:
                result = await asyncio.to_thread(
                    self._delete_remote_lora_outbox_item_sync,
                    target,
                )
                await asyncio.to_thread(
                    self._remove_lora_delete_outbox_item_sync,
                    target,
                )
                print(
                    "[VAST_CLEANUP] LoRA 삭제 outbox 처리 완료: "
                    f"result={result}, remote={target.get('remote_path')!r}"
                )
            except asyncio.CancelledError:
                print("[VAST_CLEANUP] LoRA 삭제 outbox 처리 취소")
                raise
            except Exception as exc:
                attempts = await asyncio.to_thread(
                    self._record_lora_delete_retry_error_sync,
                    target,
                    exc,
                )
                delay = min(
                    LORA_DELETE_RETRY_MAX_SECONDS,
                    LORA_DELETE_RETRY_MIN_SECONDS * (2 ** min(attempts - 1, 4)),
                )
                print(
                    "[VAST_CLEANUP][ERROR] 원격 LoRA 삭제 재시도 실패: "
                    f"remote={target.get('remote_path')!r}, attempts={attempts}, "
                    f"retry_after={delay}s, error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()
                await asyncio.sleep(delay)

    def _schedule_lora_delete_flush(self) -> None:
        if not self.ready_for_queue():
            print(
                "[VAST_CLEANUP] Vast SSH가 준비되지 않아 LoRA 삭제 outbox 처리를 보류합니다."
            )
            return
        if self._lora_delete_flush_task and not self._lora_delete_flush_task.done():
            return
        self._lora_delete_flush_task = asyncio.create_task(
            self._flush_lora_delete_outbox(),
            name="vast-lora-delete-outbox",
        )

    def _discard_lora_delete_outbox_for_instance_sync(self, instance_id: int) -> None:
        with self._lora_delete_outbox_lock:
            items = self._load_lora_delete_outbox_unlocked()
            remaining = [
                item
                for item in items
                if int(item.get("instance_id") or 0) != int(instance_id)
            ]
            if len(remaining) != len(items):
                self._save_lora_delete_outbox_unlocked(remaining)
                print(
                    "[VAST_CLEANUP] 소멸 확인된 인스턴스의 삭제 outbox 폐기: "
                    f"instance={instance_id}, removed={len(items) - len(remaining)}"
                )

    async def startup(self) -> None:
        """서버 재시작 뒤 서비스 소유 인스턴스를 찾아 비용 감시를 복구한다."""
        try:
            cfg = self.settings()
            if not cfg.enabled:
                print("[VAST_GUARD] Vast 기능이 꺼져 있어 시작 복구를 건너뜁니다.")
                return
            if not cfg.api_key:
                print("[VAST_GUARD][ERROR] API 키가 없어 시작 복구를 수행할 수 없습니다.")
                return
            client = self._client_or_raise()
            rows = await client.list_instances()
            owned = [
                row
                for row in rows
                if str(row.get("label") or "").startswith(SERVICE_LABEL_PREFIX)
                or str(row.get("label") or "") == "soya-vast"
            ]
            saved = self._load_guard_state()
            saved_id = int(saved.get("instance_id") or 0)
            target = next(
                (row for row in owned if int(row.get("id") or 0) == saved_id),
                None,
            )
            if target is None and owned:
                target = max(
                    owned,
                    key=lambda row: float(row.get("start_date") or 0.0),
                )
            if target is None:
                print("[VAST_GUARD] 복구할 서비스 소유 인스턴스가 없습니다.")
                if saved_id:
                    self.launch = self._new_launch_state(state="destroyed")
                    self.launch["destroyed_instance_id"] = saved_id
                    self.launch["destroy_reason"] = "서버 시작 시 Vast 목록에서 이미 소멸 확인"
                    self.launch["protection_state"] = "complete"
                    self._persist_guard_state()
                return

            instance_id = int(target.get("id") or 0)
            label = str(target.get("label") or f"{SERVICE_LABEL_PREFIX}recovered")
            launch_id = str(saved.get("launch_id") or label.removeprefix(SERVICE_LABEL_PREFIX))
            has_saved_match = saved_id == instance_id
            # 복구 파일과 연결되지 않는 과거 인스턴스는 자동 파괴하지 않는다.
            # UI/CMD에 경고하고 사용자가 직접 확인·파괴하게 한다.
            saved_was_ready = self._saved_launch_ready_hint(saved)
            was_ready = not has_saved_match or saved_was_ready
            self.launch = self._new_launch_state(
                state="recovered",
                launch_id=launch_id,
                label=label,
                hourly_price_usd=float(
                    target.get("dph_total") or saved.get("hourly_price_usd") or 0.0
                ),
            )
            self.launch["instance_id"] = instance_id
            self.launch["contract_started_at_epoch"] = float(
                target.get("start_date")
                or saved.get("contract_started_at_epoch")
                or time.time()
            )
            self.launch["started_at_epoch"] = float(
                saved.get("started_at_epoch")
                or self.launch["contract_started_at_epoch"]
            )
            self.launch["started_at"] = str(saved.get("started_at") or self._utc_now())
            self.launch["steps"] = list(saved.get("steps") or [])
            self.launch["events"] = list(saved.get("events") or [])[-200:]
            self.launch["current_step"] = "recovered"
            self.launch["recovered_was_ready"] = bool(was_ready)
            self.launch["orphan_instance_ids"] = [
                int(row.get("id") or 0)
                for row in owned
                if int(row.get("id") or 0) != instance_id
            ]
            self._update_instance_status(target)
            reconnect_ready_instance = bool(has_saved_match and saved_was_ready)
            recovery_detail = (
                "서버 재시작 후 SSH 터널 자동 재연결 중"
                if reconnect_ready_instance
                else "서버 재시작 후 인스턴스 감시 복구 — 필요하면 즉시 파괴하세요"
            )
            self._set_step_unchecked("recovered", "running", recovery_detail)
            if reconnect_ready_instance:
                self.launch["protection_state"] = "recovering"
                self.launch["protection_reason"] = (
                    "준비 완료 인스턴스 확인 · SSH 터널 자동 재연결 중"
                )
            elif was_ready:
                self.launch["protection_state"] = "manual_required"
                self.launch["protection_reason"] = (
                    "준비 완료 인스턴스였지만 SSH 터널이 끊겨 수동 파괴 또는 재빌드가 필요합니다."
                )
            self._cancel_events[launch_id] = threading.Event()
            self._persist_guard_state()
            self._ensure_watchdog(launch_id)
            if reconnect_ready_instance:
                self._schedule_ready_instance_recovery(instance_id, launch_id)
            print(
                "[VAST_GUARD] 인스턴스 감시 복구 완료: "
                f"instance={instance_id}, label={label}, was_ready={was_ready}, "
                f"other_owned={self.launch['orphan_instance_ids']}"
            )
        except Exception as exc:
            print(
                "[VAST_GUARD][ERROR] 시작 복구 실패: "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()

    def _schedule_ready_instance_recovery(
        self,
        instance_id: int,
        launch_id: str,
    ) -> None:
        existing = self._recovery_task
        if existing is not None and not existing.done():
            print(
                "[VAST_GUARD] 기존 자동 재연결 작업이 실행 중이라 중복 시작하지 않습니다: "
                f"task={existing.get_name()}, instance={instance_id}"
            )
            return
        self._recovery_task = asyncio.create_task(
            self._recover_ready_instance(instance_id, launch_id),
            name=f"vast-reconnect-{launch_id}",
        )

    def _assert_remote_build_complete(
        self,
        host: str,
        port: int,
        private_key_path: str,
        *,
        authentication_attempt_limit: int | None = None,
    ) -> None:
        """SSH 인증과 원격 빌드 완료 플래그를 함께 검증한다."""
        ssh = self._ssh_connect(
            host,
            port,
            private_key_path,
            authentication_attempt_limit=authentication_attempt_limit,
        )
        try:
            command = (
                f"test -f {shlex.quote(BUILD_COMPLETE_FLAG)} "
                "&& printf '__SOYA_BUILD_COMPLETE__'"
            )
            _stdin, stdout, stderr = ssh.exec_command(command, timeout=30)
            exit_code = stdout.channel.recv_exit_status()
            output = stdout.read().decode("utf-8", "replace").strip()
            error = stderr.read().decode("utf-8", "replace").strip()
            if exit_code != 0 or output != "__SOYA_BUILD_COMPLETE__":
                print(
                    "[VAST_GUARD][ERROR] 원격 빌드 완료 플래그 확인 실패: "
                    f"endpoint={host}:{port}, exit={exit_code}, "
                    f"output={output!r}, stderr={error[-500:]!r}"
                )
                raise VastApiError(
                    "원격 ComfyUI 빌드 완료 플래그를 확인하지 못했습니다: "
                    f"{BUILD_COMPLETE_FLAG}"
                )
        except Exception as exc:
            print(
                "[VAST_GUARD][ERROR] 원격 빌드 완료 상태 검증 실패: "
                f"endpoint={host}:{port}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            raise
        finally:
            try:
                ssh.close()
            except Exception as exc:
                print(
                    "[VAST_GUARD][ERROR] 원격 완료 확인 SSH 종료 실패: "
                    f"endpoint={host}:{port}, error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()

    async def _wait_recovered_comfy_health(self, comfy_url: str) -> None:
        """복원한 로컬 터널로 원격 ComfyUI가 실제 응답하는지 확인한다."""
        last_error = "응답 없음"
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for attempt in range(1, RECOVERY_HEALTH_ATTEMPTS + 1):
                self._check_cancelled()
                try:
                    async with session.get(f"{comfy_url}/system_stats") as response:
                        if response.status == 200:
                            self._event(
                                "recovery",
                                f"재연결 ComfyUI health HTTP 200: {comfy_url}",
                            )
                            return
                        last_error = f"HTTP {response.status}"
                        print(
                            "[VAST_GUARD][ERROR] 재연결 ComfyUI health 응답 실패: "
                            f"url={comfy_url}, attempt={attempt}/"
                            f"{RECOVERY_HEALTH_ATTEMPTS}, status={response.status}"
                        )
                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    print(
                        "[VAST_GUARD][ERROR] 재연결 ComfyUI health 요청 실패: "
                        f"url={comfy_url}, attempt={attempt}/"
                        f"{RECOVERY_HEALTH_ATTEMPTS}, error={last_error}"
                    )
                    traceback.print_exc()
                if attempt < RECOVERY_HEALTH_ATTEMPTS:
                    await asyncio.sleep(RECOVERY_HEALTH_POLL_SECONDS)
        raise VastApiError(
            "복원한 SSH 터널에서 ComfyUI 응답을 확인하지 못했습니다: "
            f"url={comfy_url}, last={last_error}"
        )

    async def _recover_ready_instance(
        self,
        instance_id: int,
        launch_id: str,
    ) -> None:
        """완료된 기존 인스턴스의 SSH 터널과 큐 가용 상태를 자동 복원한다."""
        context_token = _LAUNCH_CONTEXT.set(launch_id)
        try:
            self._check_cancelled()
            client = self._client_or_raise()
            private_key_path, public_key = await asyncio.to_thread(
                self.ensure_ssh_keypair
            )
            self._set_step("recovered", "running", "SSH 접속 정보 확인 중")
            ssh_host, ssh_port = await self._wait_ssh(instance_id)
            self._set_step(
                "recovered",
                "running",
                f"{ssh_host}:{ssh_port} · 원격 완료 상태 확인 중",
            )
            try:
                await asyncio.to_thread(
                    self._assert_remote_build_complete,
                    ssh_host,
                    ssh_port,
                    private_key_path,
                    authentication_attempt_limit=SSH_INITIAL_AUTH_ATTEMPTS,
                )
            except SshAuthenticationError as exc:
                print(
                    "[VAST_GUARD] 자동 재연결 SSH 인증 거부 · 키 재부착 시작: "
                    f"instance={instance_id}, endpoint={ssh_host}:{ssh_port}, "
                    f"error={exc}"
                )
                traceback.print_exc()
                self._event(
                    "recovery",
                    f"자동 재연결 SSH 키 복구 시작: instance={instance_id}",
                )
                ssh_host, ssh_port = await self._recover_instance_ssh_key(
                    client,
                    instance_id,
                    public_key,
                )
                await asyncio.to_thread(
                    self._assert_remote_build_complete,
                    ssh_host,
                    ssh_port,
                    private_key_path,
                )

            self._check_cancelled()
            self._active_ssh_endpoint = (
                ssh_host,
                ssh_port,
                private_key_path,
            )
            self._set_step("recovered", "running", "SSH 로컬 터널 재생성 중")
            comfy_url = await asyncio.to_thread(
                self._open_comfy_tunnel,
                ssh_host,
                ssh_port,
                private_key_path,
            )
            self._set_step(
                "recovered",
                "running",
                f"{comfy_url} · ComfyUI 응답 확인 중",
            )
            await self._wait_recovered_comfy_health(comfy_url)
            self._check_cancelled()

            self.launch["comfy_base_url"] = comfy_url
            self.launch["state"] = "ready"
            self.launch["recovered_was_ready"] = True
            self.launch["protection_state"] = "ready"
            self.launch["protection_reason"] = "서버 재시작 후 SSH 터널 자동 재연결 완료"
            self.launch["error"] = ""
            self._set_step("recovered", "done", comfy_url)
            self._persist_guard_state()
            self._event(
                "recovery",
                f"인스턴스 #{instance_id} 자동 재연결 완료: {comfy_url}",
            )
            self._notify_availability_changed()
            self._schedule_lora_delete_flush()
        except asyncio.CancelledError:
            print(
                "[VAST_GUARD] 자동 재연결 작업 취소: "
                f"instance={instance_id}, launch={launch_id}"
            )
            raise
        except LaunchCancelled as exc:
            print(
                "[VAST_GUARD] 자동 재연결 협력 취소: "
                f"instance={instance_id}, launch={launch_id}, error={exc}"
            )
        except Exception as exc:
            print(
                "[VAST_GUARD][ERROR] 준비 완료 인스턴스 자동 재연결 실패: "
                f"instance={instance_id}, launch={launch_id}, "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            self._close_comfy_tunnel()
            self._active_ssh_endpoint = None
            if (
                launch_id == str(self.launch.get("launch_id") or "")
                and self.launch.get("state") not in {"destroying", "destroyed"}
            ):
                self.launch["state"] = "recovered"
                self.launch["comfy_base_url"] = ""
                self.launch["recovered_was_ready"] = True
                self.launch["protection_state"] = "manual_required"
                self.launch["protection_reason"] = (
                    "SSH 터널 자동 재연결 실패 — 인스턴스를 확인하거나 즉시 파괴하세요: "
                    f"{type(exc).__name__}: {exc}"
                )
                self._set_step_unchecked(
                    "recovered",
                    "error",
                    f"자동 재연결 실패: {type(exc).__name__}: {exc}",
                )
                self._persist_guard_state()
                self._notify_availability_changed()
        finally:
            _LAUNCH_CONTEXT.reset(context_token)

    async def close(self) -> None:
        launch_id = str(self.launch.get("launch_id") or "")
        cancel_event = self._cancel_events.get(launch_id)
        if cancel_event is not None:
            cancel_event.set()
        tasks = [
            task
            for task in (
                self._launch_task,
                self._recovery_task,
                self._watchdog_task,
                self._lora_delete_flush_task,
            )
            if task is not None and not task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._close_comfy_tunnel()
        self._active_ssh_endpoint = None
        self._notify_availability_changed()
        if self._client:
            await self._client.close()
            self._client = None

    def _current_cancel_event(self) -> threading.Event | None:
        launch_id = _LAUNCH_CONTEXT.get()
        return self._cancel_events.get(launch_id) if launch_id else None

    def _check_cancelled(self) -> None:
        launch_id = _LAUNCH_CONTEXT.get()
        if not launch_id:
            return
        cancel_event = self._cancel_events.get(launch_id)
        if (
            launch_id != str(self.launch.get("launch_id") or "")
            or cancel_event is None
            or cancel_event.is_set()
        ):
            raise LaunchCancelled(f"Vast launch 작업 취소됨: launch_id={launch_id}")

    def _wait_sync(self, seconds: float) -> None:
        cancel_event = self._current_cancel_event()
        if cancel_event is not None and cancel_event.wait(seconds):
            self._check_cancelled()
        elif cancel_event is None:
            time.sleep(seconds)

    def _set_step_unchecked(self, key: str, state: str, detail: str = "") -> None:
        with self._state_lock:
            now = time.time()
            steps = {s["key"]: s for s in self.launch["steps"]}
            previous = steps.get(key) or {}
            changed = previous.get("state") != state or previous.get("detail") != detail
            steps[key] = {
                "key": key,
                "state": state,
                "detail": detail,
                "updated_at": self._utc_now(),
            }
            self.launch["steps"] = list(steps.values())
            if state == "running":
                self.launch["current_step"] = key
            if changed:
                self.launch["last_progress_at_epoch"] = now
                self.launch["updated_at"] = self._utc_now()
                self._event("step", f"{key}: {state} — {detail or '(상세 없음)'}")

    def _event(self, level: str, message: str) -> None:
        """서버 CMD와 UI 터미널에 동일한 빌드 이벤트를 남긴다."""
        with self._state_lock:
            safe_message = "".join(
                char
                for char in str(message)
                if char in {"\n", "\t"} or ord(char) >= 32
            )[-4000:]
            for secret in tuple(self._log_secrets):
                safe_message = safe_message.replace(secret, "<redacted>")
            now_iso = self._utc_now()
            events = list(self.launch.get("events") or [])
            events.append({"at": now_iso, "level": str(level), "message": safe_message})
            self.launch["events"] = events[-200:]
            print(f"[VAST][BUILD][{str(level).upper()}] {safe_message}")

    def _update_instance_status(self, info: dict[str, Any]) -> None:
        status = str(info.get("actual_status") or "").lower()
        status_msg = str(info.get("status_msg") or "")
        previous = (
            str(self.launch.get("instance_status") or ""),
            str(self.launch.get("instance_status_msg") or ""),
        )
        current = (status, status_msg)
        self.launch["instance_status"] = status
        self.launch["instance_status_msg"] = status_msg
        try:
            machine_id = int(info.get("machine_id") or 0)
        except (TypeError, ValueError, OverflowError):
            machine_id = 0
        if machine_id > 0:
            self.launch["machine_id"] = machine_id
        try:
            price = float(info.get("dph_total") or 0.0)
        except (TypeError, ValueError):
            price = 0.0
        if price > 0:
            self.launch["hourly_price_usd"] = price
        try:
            start_date = float(info.get("start_date") or 0.0)
        except (TypeError, ValueError):
            start_date = 0.0
        current_contract_at = float(
            self.launch.get("contract_started_at_epoch") or 0.0
        )
        if start_date > 0 and (
            current_contract_at <= 0 or start_date < current_contract_at
        ):
            self.launch["contract_started_at_epoch"] = start_date
        if current != previous:
            now = time.time()
            self.launch["last_progress_at_epoch"] = now
            self.launch["updated_at"] = self._utc_now()
            history = list(self.launch.get("status_history") or [])
            history.append(
                {
                    "at": self._utc_now(),
                    "status": status,
                    "message": status_msg,
                }
            )
            self.launch["status_history"] = history[-20:]
            self._event(
                "vast",
                f"instance={self.launch.get('instance_id')}, "
                f"status={status or '(없음)'}, message={status_msg or '(없음)'}"
            )

    async def _get_instance_status(
        self,
        instance_id: int,
        *,
        max_age_seconds: float,
    ) -> tuple[dict[str, Any], bool]:
        """단일 Vast 상태 조회 경로.

        SSH 대기와 비용 watchdog가 같은 캐시와 lock을 공유한다. 반환값의 두 번째
        항목은 이번 호출이 실제 Vast API를 갱신했는지를 나타낸다.
        """
        target = int(instance_id)
        if target <= 0:
            print(f"[VAST_STATUS][ERROR] 잘못된 인스턴스 ID: {instance_id!r}")
            raise VastApiError(f"잘못된 Vast 인스턴스 ID: {instance_id!r}")

        def cached_status() -> dict[str, Any] | None:
            cached = self._instance_status_cache.get(target)
            if cached is None:
                return None
            fetched_at, info = cached
            age = max(0.0, time.monotonic() - fetched_at)
            if age >= max(0.0, float(max_age_seconds)):
                return None
            return dict(info)

        cached = cached_status()
        if cached is not None:
            return cached, False

        async with self._instance_status_lock:
            cached = cached_status()
            if cached is not None:
                return cached, False
            info = await self._client_or_raise().get_instance(target)
            snapshot = dict(info) if isinstance(info, dict) else {}
            self._instance_status_cache[target] = (time.monotonic(), snapshot)
            if int(self.launch.get("instance_id") or 0) == target:
                self._update_instance_status(snapshot)
            return dict(snapshot), True

    async def _refresh_image_pull_progress(
        self, instance_id: int, info: dict[str, Any]
    ) -> None:
        """loading 동안 daemon log와 manifest를 결합해 최소 완료량을 갱신한다."""
        target = int(instance_id)
        if target <= 0:
            print(f"[VAST_PULL][ERROR] 잘못된 인스턴스 ID: {instance_id!r}")
            return
        status = str(info.get("actual_status") or "").lower()
        current = dict(self.launch.get("image_pull") or {})
        if status != "loading":
            if status == "running" and current.get("available") and not current.get("complete"):
                now = time.time()
                current.update(
                    phase="complete",
                    complete=True,
                    confirmed_bytes=int(current.get("total_bytes") or 0),
                    pending_bytes=0,
                    minimum_percent=100.0,
                    confirmed_layers=int(current.get("total_layers") or 0),
                    pending_layers=[],
                    last_checked_at=self._utc_now(),
                    last_observed_progress_at_epoch=now,
                    error="",
                )
                self.launch["image_pull"] = current
                self.launch["last_progress_at_epoch"] = now
                self.launch["updated_at"] = self._utc_now()
            return

        now_monotonic = time.monotonic()
        if (
            now_monotonic - self._image_pull_last_poll_monotonic
            < IMAGE_PULL_POLL_SECONDS
        ):
            return

        async with self._image_pull_lock:
            now_monotonic = time.monotonic()
            if (
                now_monotonic - self._image_pull_last_poll_monotonic
                < IMAGE_PULL_POLL_SECONDS
            ):
                return
            self._image_pull_last_poll_monotonic = now_monotonic
            image_reference = str(
                info.get("image_uuid") or self.settings().runtime_image or ""
            ).strip()
            architecture = str(info.get("cpu_arch") or "amd64").strip().lower()
            if not image_reference:
                print(
                    "[VAST_PULL][ERROR] 이미지 pull 진행률을 계산할 이미지 참조 없음: "
                    f"instance={target}"
                )
                current.update(
                    phase="unavailable",
                    last_checked_at=self._utc_now(),
                    error="인스턴스 응답에 이미지 참조가 없습니다.",
                )
                self.launch["image_pull"] = current
                return
            try:
                client = self._client_or_raise()
                daemon_log = await client.get_instance_logs(
                    target, daemon_logs=True, tail=IMAGE_PULL_LOG_TAIL
                )
                manifest_key = f"{image_reference}|{architecture}"
                manifest = self._image_manifest_cache.get(manifest_key)
                if manifest is None:
                    manifest = await client.get_docker_hub_manifest_layers(
                        image_reference, architecture=architecture, os_name="linux"
                    )
                    self._image_manifest_cache[manifest_key] = dict(manifest)
                layer_states = parse_daemon_pull_states(daemon_log)
                progress = build_pull_progress(
                    list(manifest.get("layers") or []), layer_states
                )
            except Exception as exc:
                print(
                    "[VAST_PULL][ERROR] 이미지 pull 관측 갱신 실패: "
                    f"instance={target}, image={image_reference}, "
                    f"error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()
                current.update(
                    phase="unavailable" if not current.get("available") else current.get("phase", "tracking"),
                    image=image_reference,
                    last_checked_at=self._utc_now(),
                    error=str(exc),
                )
                self.launch["image_pull"] = current
                return

            if int(self.launch.get("instance_id") or 0) != target:
                print(
                    "[VAST_PULL] 관측 중 대상 인스턴스가 변경되어 결과를 폐기합니다: "
                    f"observed={target}, current={self.launch.get('instance_id')}"
                )
                return

            now = time.time()
            previous_signature = str(current.get("_signature") or "")
            signature = str(progress.get("_signature") or "")
            observed_progress = bool(signature and signature != previous_signature)
            last_observed = float(
                current.get("last_observed_progress_at_epoch") or 0.0
            )
            if observed_progress:
                last_observed = now
                self.launch["last_progress_at_epoch"] = now
                self.launch["updated_at"] = self._utc_now()

            progress.update(
                phase="complete" if progress.get("complete") else "tracking",
                image=image_reference,
                last_checked_at=self._utc_now(),
                last_observed_progress_at_epoch=last_observed,
                error="",
            )
            self.launch["image_pull"] = progress
            if observed_progress:
                self._event(
                    "pull",
                    f"#{target} Docker 이미지 최소 진행률 "
                    f"{float(progress.get('minimum_percent') or 0.0):.1f}% "
                    f"({int(progress.get('confirmed_layers') or 0)}/"
                    f"{int(progress.get('total_layers') or 0)} layers, "
                    f"confirmed={int(progress.get('confirmed_bytes') or 0)} bytes)",
                )

    def _ensure_watchdog(self, launch_id: str) -> None:
        if self._watchdog_task is not None and not self._watchdog_task.done():
            if self._watchdog_launch_id == launch_id:
                return
            self._watchdog_task.cancel()
        self._watchdog_launch_id = launch_id
        self._watchdog_task = asyncio.create_task(
            self._watchdog_loop(launch_id), name=f"vast-watchdog-{launch_id}"
        )

    async def _watchdog_loop(self, launch_id: str) -> None:
        missing_count = 0
        while launch_id == str(self.launch.get("launch_id") or ""):
            state = str(self.launch.get("state") or "")
            if state in {"idle", "destroyed"}:
                return
            instance_id = int(self.launch.get("instance_id") or 0)
            if instance_id:
                try:
                    info, refreshed = await self._get_instance_status(
                        instance_id,
                        max_age_seconds=WATCHDOG_STATUS_MAX_AGE_SECONDS,
                    )
                    if info.get("id"):
                        missing_count = 0
                        await self._refresh_image_pull_progress(instance_id, info)
                    elif refreshed:
                        missing_count += 1
                        print(
                            "[VAST_GUARD] 단일 상태 응답에 인스턴스가 없음: "
                            f"instance={instance_id}, count={missing_count}"
                        )
                    if missing_count >= 2:
                        rows = await self._client_or_raise().list_instances()
                        if not any(int(row.get("id") or 0) == instance_id for row in rows):
                            self.launch["state"] = "destroyed"
                            self.launch["destroyed_instance_id"] = instance_id
                            self.launch["instance_id"] = None
                            self.launch["destroy_reason"] = "Vast 목록에서 인스턴스 소멸 확인"
                            self.launch["protection_state"] = "complete"
                            self._persist_guard_state()
                            print(
                                "[VAST_GUARD] 외부 파괴 확인: "
                                f"instance={instance_id}"
                            )
                            return
                        missing_count = 0
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    print(
                        "[VAST_GUARD][ERROR] 인스턴스 감시 조회 실패: "
                        f"instance={instance_id}, error={type(exc).__name__}: {exc}"
                    )
                    traceback.print_exc()

                if str(self.launch.get("state") or "") in {
                    "destroying",
                    "destroyed",
                }:
                    return
                status = str(self.launch.get("instance_status") or "").lower()
                if status in {"exited", "unknown", "offline"}:
                    try:
                        await self.destroy(
                            instance_id,
                            reason=f"Vast 비정상 상태 자동 정리: {status}",
                            automatic=True,
                        )
                    except Exception as exc:
                        print(
                            "[VAST_GUARD][ERROR] 비정상 상태 자동 파괴 실패: "
                            f"instance={instance_id}, error={type(exc).__name__}: {exc}"
                        )
                        traceback.print_exc()
                    return

                if state in {"creating", "preparing", "recovered"} and not bool(
                    self.launch.get("recovered_was_ready")
                ):
                    now = time.time()
                    contract_at = float(
                        self.launch.get("contract_started_at_epoch") or now
                    )
                    elapsed = max(0.0, now - contract_at)
                    reason = ""
                    hourly = float(self.launch.get("hourly_price_usd") or 0.0)
                    estimated = hourly * elapsed / 3600 if hourly > 0 else 0.0
                    if estimated >= MAX_BUILD_COST_USD:
                        reason = (
                            f"예상 빌드비 ${estimated:.3f}가 "
                            f"상한 ${MAX_BUILD_COST_USD:.2f}에 도달"
                        )
                    if reason:
                        print(
                            "[VAST_GUARD] 비용 보호 자동 파괴 시작: "
                            f"instance={instance_id}, reason={reason}"
                        )
                        try:
                            await self.destroy(
                                instance_id, reason=reason, automatic=True
                            )
                        except Exception as exc:
                            print(
                                "[VAST_GUARD][ERROR] 비용 보호 자동 파괴 실패: "
                                f"instance={instance_id}, error={type(exc).__name__}: {exc}"
                            )
                            traceback.print_exc()
                        return
                now = time.time()
                last_log = float(self.launch.get("last_watchdog_log_at_epoch") or 0.0)
                if now - last_log >= 30:
                    contract_at = float(
                        self.launch.get("contract_started_at_epoch") or now
                    )
                    elapsed = max(0.0, now - contract_at)
                    hourly = float(self.launch.get("hourly_price_usd") or 0.0)
                    estimated = hourly * elapsed / 3600 if hourly > 0 else 0.0
                    self.launch["last_watchdog_log_at_epoch"] = now
                    self._event(
                        "watch",
                        f"#{instance_id} step={self.launch.get('current_step') or '-'} "
                        f"vast={self.launch.get('instance_status') or '-'} "
                        f"elapsed={int(elapsed)}s estimated=${estimated:.4f} "
                        f"cost_limit_left=${max(0.0, MAX_BUILD_COST_USD - estimated):.4f} "
                        f"status_msg={str(self.launch.get('instance_status_msg') or '(없음)')[-600:]}",
                    )
            await asyncio.sleep(WATCHDOG_POLL_SECONDS)

    def reset_client(self) -> None:
        """API 키 변경 후 다음 조회에서 새 키로 클라이언트를 재생성하도록 캐시를 비운다."""
        if self._client is not None:
            try:
                asyncio.get_running_loop().create_task(self._client.close())
            except RuntimeError:
                # 실행 중인 이벤트 루프가 없으면 동기적으로 닫을 수 없다 — GC에 맡긴다.
                pass
        self._client = None
        self._instance_status_cache.clear()
        self._account_status_cache = None
        self._account_status_failure_count = 0
        self._image_manifest_cache.clear()
        self._image_pull_last_poll_monotonic = 0.0

    def _close_comfy_tunnel(self) -> None:
        tunnel = self._comfy_tunnel
        self._comfy_tunnel = None
        if tunnel is None:
            return
        try:
            tunnel.close()
        except Exception as exc:
            print(
                "[VAST][TUNNEL][ERROR] 서비스 터널 종료 실패: "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()

    def _open_comfy_tunnel(
        self, host: str, port: int, private_key_path: str
    ) -> str:
        self._close_comfy_tunnel()
        ssh = self._ssh_connect(host, port, private_key_path)
        tunnel = ComfySshTunnel(ssh, remote_port=8188)
        try:
            url = tunnel.start()
        except Exception:
            try:
                ssh.close()
            except Exception as close_exc:
                print(
                    "[VAST][TUNNEL][ERROR] 시작 실패 후 SSH 닫기 실패: "
                    f"error={type(close_exc).__name__}: {close_exc}"
                )
                traceback.print_exc()
            raise
        self._comfy_tunnel = tunnel
        return url

    # ── 계정/오퍼 ───────────────────────────────────────────

    async def account_status(self) -> dict[str, Any]:
        def cached_status() -> dict[str, Any] | None:
            cached = self._account_status_cache
            if cached is None:
                return None
            expires_at, payload = cached
            if time.monotonic() >= expires_at:
                return None
            return dict(payload)

        cached = cached_status()
        if cached is not None:
            return cached

        async with self._account_status_lock:
            cached = cached_status()
            if cached is not None:
                return cached
            try:
                client = self._client_or_raise()
                data = await client.account()
                result = {
                    "ok": True,
                    "username": data.get("username"),
                    # 잔액 필드는 credit이다 (balance는 별도 의미).
                    "balance_usd": data.get("credit") or 0.0,
                    "api_key_valid": True,
                }
                self._account_status_failure_count = 0
                ttl = ACCOUNT_STATUS_CACHE_SECONDS
            except VastApiError as exc:
                _log(f"계정 확인 실패: {exc}")
                traceback.print_exc()
                self._account_status_failure_count += 1
                backoff_index = min(
                    self._account_status_failure_count - 1,
                    len(ACCOUNT_STATUS_ERROR_BACKOFF_SECONDS) - 1,
                )
                ttl = ACCOUNT_STATUS_ERROR_BACKOFF_SECONDS[backoff_index]
                transient_gateway_rejection = exc.is_transient_gateway_rejection
                if transient_gateway_rejection:
                    error_message = (
                        "Vast 게이트웨이가 계정 조회를 일시적으로 거부했습니다. "
                        f"{ttl}초 후 다시 확인합니다."
                    )
                else:
                    error_message = str(exc)
                result = {
                    "ok": False,
                    "error": error_message,
                    # HTML 403은 Vast 인증 애플리케이션에 도달하기 전 응답이므로
                    # 저장된 API 키가 잘못되었다는 근거로 사용하지 않는다.
                    "api_key_valid": None if transient_gateway_rejection else False,
                }
                _log(
                    "계정 확인 재시도 예약: "
                    f"failure_count={self._account_status_failure_count}, "
                    f"delay={ttl}s, transient_gateway={transient_gateway_rejection}"
                )
            self._account_status_cache = (time.monotonic() + ttl, result)
            return dict(result)

    async def offers(
        self,
        *,
        gpu_names: list[str] | None = None,
        min_cpu_ram_gb: int | None = None,
        min_disk_gb: int = 0,
        max_price_usd_hr: float | None = None,
        verified_only: bool | None = None,
        on_demand: bool | None = None,
        min_gpu_ram_gb: int | None = None,
        inet_down_min_mbps: int | None = None,
        inet_up_min_mbps: float | None = None,
        min_direct_port_count: int | None = None,
        min_reliability: float | None = None,
        min_cuda_version: float | None = None,
        limit: int = 60,
    ) -> dict[str, Any]:
        cfg = self.settings()
        client = self._client_or_raise()
        requested_min_cuda = (
            float(min_cuda_version) if min_cuda_version is not None else 0.0
        )
        applied_min_cuda = max(MIN_RUNTIME_CUDA_VERSION, requested_min_cuda)
        offers = await client.search_offers(
            gpu_names=gpu_names,
            min_cpu_ram_gb=cfg.min_cpu_ram_gb if min_cpu_ram_gb is None else min_cpu_ram_gb,
            min_disk_gb=min_disk_gb,
            max_price_usd_hr=cfg.max_price_usd_hr if max_price_usd_hr is None else max_price_usd_hr,
            verified_only=cfg.verified_only if verified_only is None else verified_only,
            on_demand=cfg.on_demand if on_demand is None else on_demand,
            min_gpu_ram_gb=min_gpu_ram_gb if min_gpu_ram_gb is not None else 0,
            inet_down_min_mbps=inet_down_min_mbps if inet_down_min_mbps is not None else 1000,
            inet_up_min_mbps=inet_up_min_mbps if inet_up_min_mbps is not None else 0,
            min_direct_port_count=min_direct_port_count if min_direct_port_count is not None else 0,
            min_reliability=min_reliability if min_reliability is not None else 0.0,
            min_cuda_version=applied_min_cuda,
            limit=limit,
        )
        favorite_ids = self.favorites.machine_ids()
        public_offers = [
            {
                "id": o.get("id"),
                "machine_id": o.get("machine_id"),
                "host_id": o.get("host_id"),
                "favorite": int(o.get("machine_id") or 0) in favorite_ids,
                "gpu_name": o.get("gpu_name"),
                "num_gpus": o.get("num_gpus"),
                "cpu_ram_gb": round(float(o.get("cpu_ram") or 0) / 1024, 1),
                "gpu_ram_gb": round(float(o.get("gpu_ram") or 0) / 1024, 1),
                "disk_gb": round(float(o.get("disk_space") or 0), 1),
                # disk_name은 nvme/ssd 종류 또는 브랜드명(GLOWAY 등)이 온다.
                # 추측 매핑 없이 원본 문자열 그대로 노출한다.
                "disk_name": str(o.get("disk_name") or "").strip() or None,
                "disk_bw_mb_s": round(float(o.get("disk_bw") or 0), 1),
                "dph_total": float(o.get("dph_total") or 0),
                # dph_total은 Vast 기본 디스크 할당 기준이다.
                "dph_base": float(o.get("dph_base") or 0),
                "storage_cost_usd_per_gb_month": float(o.get("storage_cost") or 0),
                "inet_cost_usd_per_tb_down": float(o.get("internet_down_cost_per_tb") or 0),
                "inet_cost_usd_per_tb_up": float(o.get("internet_up_cost_per_tb") or 0),
                "inet_down_mbps": float(o.get("inet_down") or 0),
                "inet_up_mbps": float(o.get("inet_up") or 0),
                "direct_port_count": int(o.get("direct_port_count") or 0),
                "reliability": float(o.get("reliability2") or o.get("reliability") or 0),
                "cuda_max_good": o.get("cuda_max_good"),
                "geolocation": o.get("geolocation"),
                "verified": str(o.get("verification") or "").lower() == "verified",
            }
            for o in offers
        ]
        public_offers.sort(
            key=lambda item: (
                0 if item["favorite"] else 1,
                float(item.get("dph_total") or 0),
                int(item.get("id") or 0),
            )
        )
        return {
            "ok": True,
            "min_cuda_version": applied_min_cuda,
            "offers": public_offers,
        }

    # ── 마법사 계획 (②단계) ─────────────────────────────────

    @staticmethod
    def _normalize_lora_upload_remote_path(value: Any) -> str:
        """Vast models/loras 아래에서 사용할 관리 LoRA 상대 경로를 검증한다."""
        raw = str(value or "").strip().replace("\\", "/")
        path = PurePosixPath(raw)
        raw_parts = raw.split("/")
        if (
            not raw
            or path.is_absolute()
            or len(path.parts) < 2
            or path.parts[0] != "SOYA_CHAR_LORA"
            or any(part in {"", ".", ".."} for part in raw_parts)
            or any(ord(character) < 32 for character in raw)
        ):
            print(
                "[VAST_LORA][ERROR] 안전하지 않은 LoRA 원격 경로 거부: "
                f"remote_path={value!r}"
            )
            raise ValueError(
                "Vast LoRA 원격 경로는 SOYA_CHAR_LORA 하위의 "
                f"안전한 상대 경로여야 합니다: {value!r}"
            )
        return path.as_posix()

    async def resolve_lora_item_keys(
        self, item_keys: list[str] | None
    ) -> list[dict[str, Any]]:
        """선택한 LoRA 카탈로그 키를 업로드용 로컬 파일 목록으로 해석한다.

        공개 LoRA 카탈로그(/api/modal/loras)는 로컬 절대 경로(source_path)를
        제공하지 않으므로, 프론트는 키만 보내고 서버가 여기서 직접 해석한다.
        Modal 관리작업(start_lora_operation)과 동일한 키 기반 패턴.
        """
        from modal_backend.lora_inventory import build_local_lora_catalog

        normalized = list(
            dict.fromkeys(
                str(key).strip() for key in item_keys or [] if str(key).strip()
            )
        )
        if not normalized:
            return []
        if len(normalized) > 500:
            print(f"[VAST_LORA] 빌드 선택 LoRA 항목 수 초과: count={len(normalized)}")
            raise ValueError("한 번에 빌드할 수 있는 LoRA 항목은 최대 500개입니다.")
        payload = await asyncio.to_thread(
            build_local_lora_catalog,
            self._get_config(),
            include_hashes=False,
            item_keys=normalized,
            allow_missing_item_keys=False,
        )
        files: list[dict[str, Any]] = []
        for item in payload.get("items") or []:
            for spec in item.get("files") or []:
                size_bytes = int(spec.get("size") or 0)
                remote_path = self._normalize_lora_upload_remote_path(
                    spec.get("remote_path")
                )
                files.append(
                    {
                        "name": str(spec.get("name") or ""),
                        "path": str(spec.get("source_path") or ""),
                        "remote_path": remote_path,
                        "size": size_bytes,
                        "size_bytes": size_bytes,
                        "category": str(item.get("category") or ""),
                    }
                )
        if not files:
            print(f"[VAST_LORA] 빌드 선택 LoRA에 업로드 파일 없음: keys={normalized}")
            raise ValueError("선택한 LoRA 항목에 업로드할 로컬 파일이 없습니다.")
        print(
            "[VAST_LORA] 빌드 선택 LoRA 해석 완료: "
            f"items={len(payload.get('items') or [])}, files={len(files)}, "
            f"bytes={sum(f['size_bytes'] for f in files)}"
        )
        return files

    # ─── 빌드 완료 후 LoRA 동기화 — Modal LoRA 동기화 UI를 VAST 타깃으로 재사용 ───
    # 카탈로그/작업 상태 응답 형태를 modal_backend(lora_catalog·start_lora_operation)와
    # 동일하게 맞춘다. 원격 비교는 sha256 없이 경로+용량 일치 여부로 판정한다.

    def _scan_remote_managed_loras_sync(self) -> tuple[dict[str, int], int]:
        """원격 관리 LoRA 현황을 한 번의 SSH 세션으로 조사한다.

        반환: (원격 파일 map {models/loras 기준 상대경로: 크기}, loras 경로 여유 바이트)
        """
        from modal_backend.lora_inventory import MANAGED_LORA_ROOT

        loras_root = posixpath.join(COMFY_ROOT_REMOTE, "models", "loras")
        host, port, private_key_path = self._require_ssh_endpoint()
        ssh = self._ssh_connect(host, port, private_key_path)
        try:
            sftp = ssh.open_sftp()
            try:
                snapshot = self._walk_sftp_files(
                    sftp,
                    posixpath.join(loras_root, MANAGED_LORA_ROOT),
                    relative_to=loras_root,
                )
            finally:
                sftp.close()
            free_bytes = self._remote_free_bytes_sync(ssh, loras_root)
        finally:
            ssh.close()
        files = {relative: size for relative, (_mtime, size) in snapshot.items()}
        print(
            "[VAST_LORA] 원격 관리 LoRA 스캔 완료: "
            f"files={len(files)}, bytes={sum(files.values())}, "
            f"free={_format_transfer_bytes(max(0, free_bytes))}"
        )
        return files, free_bytes

    @staticmethod
    def _remote_free_bytes_sync(ssh: Any, remote_path: str) -> int:
        command = f"df -B1 --output=avail -- {shlex.quote(remote_path)}"
        _stdin, stdout, stderr = ssh.exec_command(command, timeout=60)
        exit_code = stdout.channel.recv_exit_status()
        output = stdout.read().decode("utf-8", "replace").strip()
        error = stderr.read().decode("utf-8", "replace").strip()
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        if exit_code != 0 or len(lines) < 2 or not lines[-1].isdigit():
            print(
                "[VAST_LORA][ERROR] 원격 디스크 여유 확인 실패: "
                f"exit={exit_code}, output={output[-500:]!r}, stderr={error[-500:]}"
            )
            raise RuntimeError(
                "Vast 원격 디스크 여유 확인 실패: "
                f"exit={exit_code}, stderr={error[-300:]}"
            )
        return int(lines[-1])

    async def lora_catalog(
        self,
        *,
        include_remote: bool = False,
        item_keys: list[str] | None = None,
    ) -> dict[str, Any]:
        """로컬 현재 사용본 + (선택) 원격 인스턴스 실제 파일을 병합한 LoRA 카탈로그."""
        from modal_backend.lora_inventory import (
            build_local_lora_catalog,
            merge_remote_lora_catalog,
            public_lora_catalog,
        )

        normalized_keys = list(
            dict.fromkeys(
                str(key).strip() for key in item_keys or [] if str(key).strip()
            )
        )
        if len(normalized_keys) > 500:
            print(f"[VAST_LORA] 상태 조회 선택 항목 수 초과: count={len(normalized_keys)}")
            raise ValueError("한 번에 조회할 수 있는 LoRA 항목은 최대 500개입니다.")

        config = self._get_config()
        # 경로+용량 기준 스킵 정책 — 원격 sha256 계산 비용이 커서 해시는 사용하지 않는다.
        local_payload = await asyncio.to_thread(
            build_local_lora_catalog,
            config,
            include_hashes=False,
            item_keys=normalized_keys or None,
            allow_missing_item_keys=bool(normalized_keys),
        )
        payload: dict[str, Any] = dict(local_payload)
        checked_at = ""
        if include_remote:
            remote_files, _free_bytes = await asyncio.to_thread(
                self._scan_remote_managed_loras_sync
            )
            remote_payload = {
                "files": [
                    {"path": path, "size": size, "manifest_size": size}
                    for path, size in sorted(remote_files.items())
                ],
                "errors": [],
            }
            payload = merge_remote_lora_catalog(
                local_payload,
                remote_payload,
                item_keys=normalized_keys or None,
            )
            if normalized_keys:
                returned_keys = {
                    str(item.get("key") or "") for item in payload.get("items") or []
                }
                missing_keys = [
                    key for key in normalized_keys if key not in returned_keys
                ]
                if missing_keys:
                    print(
                        "[VAST_LORA] 선택 상태 조회 항목이 로컬과 원격에 없습니다: "
                        f"keys={missing_keys}"
                    )
                    raise ValueError("선택한 LoRA 항목이 최신 목록에 없습니다.")
            checked_at = self._utc_now()
            print(
                "[VAST_LORA] 로컬/원격 상태 조회 완료: "
                f"scope={'selected' if normalized_keys else 'all'}, "
                f"items={len(payload.get('items') or [])}, counts={payload.get('counts')}"
            )
        public = public_lora_catalog(payload)
        return {
            "ok": True,
            **public,
            "checked_at": checked_at,
            "partial": bool(normalized_keys),
            "queried_item_keys": normalized_keys,
        }

    def _lora_operation_running(self) -> bool:
        return bool(
            self._lora_operation_task and not self._lora_operation_task.done()
        )

    def _append_lora_operation_log(self, source: str, line: str) -> None:
        cleaned = " ".join(str(line).replace("\x00", "").split())
        if not cleaned:
            return
        if len(cleaned) > 1000:
            cleaned = cleaned[:999] + "…"
        with self._lora_operation_state_lock:
            logs = self._lora_operation_state.get("logs")
            if not isinstance(logs, list):
                logs = []
                self._lora_operation_state["logs"] = logs
            logs.append(
                {
                    "time": time.time(),
                    "source": str(source or "system"),
                    "message": cleaned,
                }
            )
            if len(logs) > 300:
                del logs[: len(logs) - 300]
            self._lora_operation_state["updated_at"] = time.time()

    def _lora_operation_progress(self) -> dict[str, Any]:
        with self._lora_operation_state_lock:
            progress = self._lora_operation_state.get("progress")
            return dict(progress) if isinstance(progress, dict) else {}

    def _advance_lora_operation_counters(
        self, *, files: int = 0, uploaded: int = 0, bytes_delta: int = 0
    ) -> None:
        with self._lora_operation_state_lock:
            progress = self._lora_operation_state.get("progress")
            if isinstance(progress, dict):
                if files:
                    progress["completed_files"] = (
                        int(progress.get("completed_files") or 0) + files
                    )
                if uploaded:
                    progress["uploaded_files"] = (
                        int(progress.get("uploaded_files") or 0) + uploaded
                    )
                if bytes_delta > 0:
                    progress["completed_bytes"] = (
                        int(progress.get("completed_bytes") or 0) + bytes_delta
                    )
            self._lora_operation_state["updated_at"] = time.time()

    def _set_lora_operation_message(self, message: str | None = None) -> None:
        with self._lora_operation_state_lock:
            progress = self._lora_operation_state.get("progress")
            if message is None:
                if not isinstance(progress, dict):
                    return
                label = str(self._lora_operation_state.get("action_label") or "동기화")
                message = (
                    f"LoRA {label} 진행 중 · "
                    f"{int(progress.get('completed_files') or 0)}/"
                    f"{int(progress.get('total_files') or 0)}개 · "
                    f"{_format_transfer_bytes(int(progress.get('completed_bytes') or 0))}/"
                    f"{_format_transfer_bytes(int(progress.get('total_bytes') or 0))}"
                )
            self._lora_operation_state["message"] = str(message)
            if isinstance(progress, dict):
                progress["current_item"] = ""
            self._lora_operation_state["updated_at"] = time.time()

    def lora_operation_status(self) -> dict[str, Any]:
        with self._lora_operation_state_lock:
            snapshot = dict(self._lora_operation_state)
            snapshot["logs"] = [
                dict(item)
                for item in self._lora_operation_state.get("logs") or []
            ]
            progress = self._lora_operation_state.get("progress")
            if isinstance(progress, dict):
                snapshot["progress"] = dict(progress)
        started_at = float(snapshot.get("started_at") or 0.0)
        if started_at > 0:
            finished_at = float(snapshot.get("finished_at") or 0.0)
            snapshot["elapsed_seconds"] = round(
                max(0.0, (finished_at or time.time()) - started_at),
                1,
            )
        return snapshot

    async def start_lora_operation(
        self,
        action: str,
        item_keys: list[str],
    ) -> dict[str, Any]:
        """빌드 완료 인스턴스에 선택 LoRA를 업로드/동기화한다(경로+용량 동일 시 생략)."""
        normalized_action = str(action or "").strip().lower()
        if normalized_action not in {"upload", "sync"}:
            print(f"[VAST_LORA] 지원하지 않는 작업 요청: action={action!r}")
            raise ValueError(
                f"VAST 빌드 후 LoRA 작업은 업로드/동기화만 지원합니다: {action!r}"
            )
        normalized_keys = list(
            dict.fromkeys(
                str(key).strip() for key in item_keys or [] if str(key).strip()
            )
        )
        if not normalized_keys:
            print("[VAST_LORA] 선택 항목이 없는 작업 요청 거부")
            raise ValueError("LoRA 항목을 하나 이상 선택하세요.")
        if len(normalized_keys) > 500:
            print(f"[VAST_LORA] 작업 선택 항목 수 초과: count={len(normalized_keys)}")
            raise ValueError("한 번에 관리할 수 있는 LoRA 항목은 최대 500개입니다.")

        async with self._lora_operation_lock:
            if self._lora_operation_running():
                raise RuntimeError("다른 LoRA 관리 작업이 이미 진행 중입니다.")
            self._require_ready()
            if self._launch_task and not self._launch_task.done():
                raise RuntimeError(
                    "Vast 인스턴스 생성/재연결이 진행 중입니다. 완료 후 다시 시도하세요."
                )
            if (
                self._lora_delete_flush_task
                and not self._lora_delete_flush_task.done()
            ):
                raise RuntimeError(
                    "원격 LoRA 삭제 정리가 진행 중입니다. 잠시 후 다시 시도하세요."
                )

            # 로컬 파일 해석 — resolve_lora_item_keys 재사사(원격 경로 검증 포함).
            files = await self.resolve_lora_item_keys(normalized_keys)
            remote_files, free_bytes = await asyncio.to_thread(
                self._scan_remote_managed_loras_sync
            )

            jobs: list[dict[str, Any]] = []
            skipped: list[dict[str, Any]] = []
            for item in files:
                remote_path = str(item["remote_path"])
                size = max(0, int(item.get("size_bytes") or 0))
                if int(remote_files.get(remote_path, -1)) == size:
                    skipped.append(item)
                    continue
                jobs.append(
                    {
                        "name": str(item["name"]),
                        "local": str(item["path"]),
                        "remote": posixpath.join(
                            COMFY_ROOT_REMOTE, "models", "loras", remote_path
                        ),
                        "size": size,
                    }
                )
            upload_bytes = sum(int(job["size"]) for job in jobs)
            skipped_bytes = sum(
                max(0, int(item.get("size_bytes") or 0)) for item in skipped
            )
            # 인스턴스 디스크는 생성 시 고정 — 업로드 후에도 512MiB 여유를 남긴다.
            if jobs and upload_bytes + 512 * 1024**2 > max(0, free_bytes):
                raise RuntimeError(
                    "Vast 인스턴스 디스크 여유가 부족합니다: "
                    f"업로드 필요={_format_transfer_bytes(upload_bytes)}, "
                    f"현재 여유={_format_transfer_bytes(max(0, free_bytes))}. "
                    "불필요한 원격 LoRA 삭제 후 다시 시도하세요."
                )

            action_labels = {"upload": "업로드", "sync": "동기화"}
            action_label = action_labels[normalized_action]
            started_at = time.time()
            with self._lora_operation_state_lock:
                self._lora_operation_state = {
                    "state": "running",
                    "action": normalized_action,
                    "action_label": action_label,
                    "message": (
                        f"선택한 LoRA {len(normalized_keys)}개 항목의 "
                        f"{action_label}를 준비하고 있습니다."
                    ),
                    "item_keys": normalized_keys,
                    "started_at": started_at,
                    "updated_at": started_at,
                    "progress": {
                        "completed_files": len(skipped),
                        "total_files": len(jobs) + len(skipped),
                        "completed_bytes": skipped_bytes,
                        "total_bytes": upload_bytes + skipped_bytes,
                        "uploaded_files": 0,
                        "skipped_files": len(skipped),
                        "deleted_files": 0,
                        "current_item": "",
                    },
                    "logs": [],
                }
            self._append_lora_operation_log(
                "system",
                f"{action_label} 시작: 항목 {len(normalized_keys)}개 · "
                f"업로드 대상 {len(jobs)}개 · 동일 생략 {len(skipped)}개 · "
                f"{upload_bytes / 1024**3:.2f} GiB 전송 예정",
            )
            for item in skipped:
                self._append_lora_operation_log(
                    "system",
                    f"동일 파일 생략: {item['name']} "
                    f"({_format_transfer_bytes(int(item.get('size_bytes') or 0))})",
                )
            print(
                "[VAST_LORA] 빌드 후 LoRA 작업 시작: "
                f"action={normalized_action}, items={len(normalized_keys)}, "
                f"jobs={len(jobs)}, skipped={len(skipped)}, "
                f"bytes={upload_bytes}, instance={self.launch.get('instance_id')}"
            )
            self._lora_operation_task = asyncio.create_task(
                self._run_lora_operation(action_label, jobs)
            )
            return self.lora_operation_status()

    async def _run_lora_operation(
        self,
        action_label: str,
        jobs: list[dict[str, Any]],
    ) -> None:
        try:
            if jobs:
                endpoint = self._require_ssh_endpoint()
                await asyncio.to_thread(
                    self._upload_lora_operation_files_sync, endpoint, jobs
                )
            finished_at = time.time()
            progress = self._lora_operation_progress()
            uploaded = int(progress.get("uploaded_files") or 0)
            skipped = int(progress.get("skipped_files") or 0)
            message = (
                f"LoRA {action_label} 완료 · 업로드 {uploaded}개 · 동일 생략 {skipped}개 · "
                "ComfyUI는 재시작 없이 자동 인식합니다"
            )
            with self._lora_operation_state_lock:
                progress_state = self._lora_operation_state.get("progress")
                if isinstance(progress_state, dict):
                    progress_state["completed_files"] = int(
                        progress_state.get("total_files") or 0
                    )
                    progress_state["completed_bytes"] = int(
                        progress_state.get("total_bytes") or 0
                    )
                    progress_state["current_item"] = ""
                self._lora_operation_state.update(
                    state="completed",
                    message=message,
                    finished_at=finished_at,
                    updated_at=finished_at,
                )
            self._append_lora_operation_log("system", message)
            print(
                "[VAST_LORA] 빌드 후 LoRA 작업 완료: "
                f"action_label={action_label}, uploaded={uploaded}, skipped={skipped}"
            )
        except Exception as exc:
            print(
                "[VAST_LORA][ERROR] 빌드 후 LoRA 작업 실패: "
                f"action_label={action_label}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            finished_at = time.time()
            with self._lora_operation_state_lock:
                self._lora_operation_state.update(
                    state="failed",
                    message=f"LoRA 작업 실패: {type(exc).__name__}: {exc}",
                    error=f"{type(exc).__name__}: {exc}",
                    finished_at=finished_at,
                    updated_at=finished_at,
                )
            self._append_lora_operation_log(
                "error", f"{type(exc).__name__}: {exc}"
            )

    def _upload_lora_operation_files_sync(
        self,
        endpoint: tuple[str, int, str],
        jobs: list[dict[str, Any]],
    ) -> None:
        """LoRA 작업 업로드 — 빌드 시 sftp와 동일한 병렬 스트림 방식(진행률은 작업 상태로)."""
        host, port, private_key_path = endpoint
        ssh = self._ssh_connect(host, port, private_key_path)
        try:
            self._ensure_remote_upload_directories(ssh, jobs)
        finally:
            ssh.close()

        work: queue.Queue[dict[str, Any]] = queue.Queue()
        for job in jobs:
            work.put(job)
        streams = max(1, min(UPLOAD_PARALLEL_STREAMS, len(jobs)))
        lock = threading.Lock()
        state: dict[str, Any] = {"stop": False}
        errors: list[BaseException] = []

        def _put_job(sftp: Any, job: dict[str, Any]) -> None:
            local = str(job["local"])
            if not local or not Path(local).is_file():
                raise FileNotFoundError(
                    f"업로드할 로컬 파일이 없습니다: {local} ({job['name']})"
                )
            counted = 0

            def cb(transferred: int, _total: int) -> None:
                nonlocal counted
                delta = int(transferred) - counted
                if delta <= 0:
                    return
                counted = int(transferred)
                self._advance_lora_operation_counters(bytes_delta=delta)

            with self._lora_operation_state_lock:
                progress = self._lora_operation_state.get("progress")
                if isinstance(progress, dict):
                    progress["current_item"] = str(job["name"])
            sftp.put(local, str(job["remote"]), callback=cb)
            self._advance_lora_operation_counters(files=1, uploaded=1)
            self._append_lora_operation_log(
                "upload",
                f"{job['name']} 업로드 완료 · "
                f"{_format_transfer_bytes(int(job['size']))}",
            )
            self._set_lora_operation_message()

        def _worker() -> None:
            ssh = None
            try:
                ssh = self._ssh_connect(host, port, private_key_path)
                sftp = ssh.open_sftp()
                while True:
                    with lock:
                        if state["stop"]:
                            return
                    try:
                        job = work.get_nowait()
                    except queue.Empty:
                        return
                    _put_job(sftp, job)
            except BaseException as exc:  # 워커 예외를 본 스레드로 전파한다.
                with lock:
                    state["stop"] = True
                    if not errors:
                        errors.append(exc)
            finally:
                if ssh is not None:
                    ssh.close()

        threads = [
            threading.Thread(
                target=_worker, name=f"vast-lora-op-upload-{index + 1}", daemon=True
            )
            for index in range(streams)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]

    def wizard_plan(
        self,
        *,
        workflow_files: list[dict[str, Any]],
        lora_files: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """선택 워크플로우의 모델 참조 + LoRA 체크 목록으로 준비 계획을 만든다."""
        import json as _json

        from modal_backend.workflow_assets import (
            build_local_model_index,
            resolve_workflow_model_files,
        )

        config = self._get_config()
        settings = self.settings()
        mapping = load_mapping(self.project_root)
        defaults = defaults_from_manifest(self.project_root)
        workflows: list[dict[str, Any]] = []
        for wf in workflow_files:
            path = Path(str(wf.get("path") or ""))
            if not path.is_file():
                print(f"[VAST] 워크플로우 파일 없음(건너뜀): {path}")
                continue
            try:
                workflows.append(_json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError) as exc:
                print(f"[VAST] 워크플로우 해석 실패(건너뜀): {path}, error={exc}")
        model_files: list[dict[str, Any]] = []
        if workflows:
            model_index = build_local_model_index(data_root(self.project_root) / "comfy")
            resolved = resolve_workflow_model_files(
                workflows, model_index, include_hashes=False
            )
            for item in resolved.get("model_files") or []:
                kind, _, filename = str(item.get("remote_path") or "").partition("/")
                if not kind or not filename:
                    print(
                        "[VAST][PLAN][ERROR] 일반 모델 원격 경로 형식 오류: "
                        f"item={item!r}"
                    )
                    raise ValueError(
                        f"Vast 일반 모델 원격 경로 형식이 잘못되었습니다: {item!r}"
                    )
                model_files.append(
                    {
                        "kind": kind,
                        "filename": filename,
                        "size_bytes": item.get("size") or 0,
                        "source_path": item.get("source_path") or "",
                    }
                )
            for item in resolved.get("lora_files") or []:
                filename = str(item.get("remote_path") or "").strip().replace("\\", "/")
                if not filename:
                    print(
                        "[VAST][PLAN][ERROR] 워크플로 고정 LoRA 원격 경로 누락: "
                        f"item={item!r}"
                    )
                    raise ValueError(
                        f"Vast 워크플로 고정 LoRA 원격 경로가 비어 있습니다: {item!r}"
                    )
                model_files.append(
                    {
                        "kind": "loras",
                        "filename": filename,
                        "size_bytes": item.get("size") or 0,
                        "source_path": item.get("source_path") or "",
                    }
                )
        plan = build_download_plan(
            model_files,
            mapping,
            manifest_defaults=defaults,
            civitai_api_key=settings.civitai_api_key,
        )
        lora_gb = sum(
            int(f.get("size_bytes") or f.get("size") or 0) for f in lora_files
        ) / 1024**3
        includes_video = any("영상" in str(wf.get("name", "")) for wf in workflow_files)
        return {
            "ok": True,
            "models": plan["items"],
            "totals": {
                **plan["totals"],
                "lora_upload_gb": round(lora_gb, 2),
                "recommended_disk_gb": settings.recommend_disk_gb(
                    model_gb=plan["totals"]["download_gb"] + plan["totals"]["upload_gb"],
                    lora_gb=lora_gb,
                    includes_video=includes_video,
                ),
            },
        }

    # ── SSH 키 관리 ─────────────────────────────────────────

    def _ssh_key_paths(self) -> tuple[Path, Path]:
        private = config_root(self.project_root) / "key" / "vast_ssh_key"
        return private, Path(str(private) + ".pub")

    def ensure_ssh_keypair(self) -> tuple[str, str]:
        """로컬 키페어(없으면 생성). 반환: (개인키 경로, 공개키 문자열)."""
        import paramiko

        private_path, public_path = self._ssh_key_paths()
        if not private_path.exists():
            if public_path.exists():
                message = (
                    "Vast SSH 공개키만 있고 개인키가 없습니다. 기존 공개키를 "
                    f"덮어쓰지 않습니다: public={public_path}, private={private_path}"
                )
                print(f"[VAST][SSH_KEY][ERROR] {message}")
                raise VastApiError(message)
            try:
                private_path.parent.mkdir(parents=True, exist_ok=True)
                _log(f"SSH 키페어 생성: {private_path}")
                key = paramiko.RSAKey.generate(2048)
                key.write_private_key_file(str(private_path))
                with open(str(public_path), "w", encoding="utf-8") as fh:
                    fh.write(f"{key.get_name()} {key.get_base64()} soya-vast\n")
            except Exception as exc:
                print(
                    "[VAST][SSH_KEY][ERROR] SSH 키페어 생성 실패: "
                    f"private={private_path}, public={public_path}, "
                    f"error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()
                raise VastApiError(f"Vast SSH 키페어를 생성할 수 없습니다: {exc}") from exc
        try:
            key = paramiko.RSAKey.from_private_key_file(str(private_path))
            expected = f"{key.get_name()} {key.get_base64()} soya-vast"
            if not public_path.exists():
                print(f"[VAST][SSH_KEY] 누락된 공개키 복구: {public_path}")
                public_path.write_text(expected + "\n", encoding="utf-8")
            public = public_path.read_text(encoding="utf-8").strip()
            fields = public.split()
            if len(fields) < 2 or fields[0] != key.get_name() or fields[1] != key.get_base64():
                message = (
                    "Vast SSH 개인키와 공개키가 서로 일치하지 않습니다. "
                    f"private={private_path}, public={public_path}"
                )
                print(f"[VAST][SSH_KEY][ERROR] {message}")
                raise VastApiError(message)
        except VastApiError:
            raise
        except (OSError, paramiko.SSHException, ValueError) as exc:
            print(
                "[VAST][SSH_KEY][ERROR] SSH 키페어 검증 실패: "
                f"private={private_path}, public={public_path}, "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            raise VastApiError(f"Vast SSH 키페어를 읽을 수 없습니다: {exc}") from exc
        return str(private_path), public

    # ── 생성 (④단계, 백그라운드) ────────────────────────────

    def _set_step(self, key: str, state: str, detail: str = "") -> None:
        self._check_cancelled()
        self._set_step_unchecked(key, state, detail)

    def _build_onstart(
        self,
        vram_mode: str = DEFAULT_REMOTE_COMFY_VRAM_MODE,
    ) -> str:
        """ComfyUI 시작 스크립트. 빌드 시간 제한은 없다(비용 상한은 서버 watchdog이 담당)."""
        vram_arguments = remote_comfy_vram_arguments(vram_mode)
        vram_suffix = f" {' '.join(vram_arguments)}" if vram_arguments else ""
        return (
            "#!/bin/bash\n"
            "echo '[onstart] 빌드 완료 신호 대기 중' >> /tmp/soya_onstart.log\n"
            f"while [ ! -f {READY_FLAG} ]; do sleep 2; done\n"
            f"cd {COMFY_ROOT_REMOTE}\n"
            f"exec python main.py --listen 0.0.0.0 --port 8188{vram_suffix}"
        )

    async def start_launch(
        self,
        *,
        ask_id: int,
        disk_gb: int,
        model_plan: dict[str, Any],
        lora_files: list[dict[str, Any]],
        install_payload: dict[str, Any],
        adopt_instance_id: int | None = None,
        hourly_price_usd: float = 0.0,
    ) -> dict[str, Any]:
        async with self._launch_lock:
            return await self._start_launch_locked(
                ask_id=ask_id,
                disk_gb=disk_gb,
                model_plan=model_plan,
                lora_files=lora_files,
                install_payload=install_payload,
                adopt_instance_id=adopt_instance_id,
                hourly_price_usd=hourly_price_usd,
            )

    async def _start_launch_locked(
        self,
        *,
        ask_id: int,
        disk_gb: int,
        model_plan: dict[str, Any],
        lora_files: list[dict[str, Any]],
        install_payload: dict[str, Any],
        adopt_instance_id: int | None = None,
        hourly_price_usd: float = 0.0,
    ) -> dict[str, Any]:
        """인스턴스를 생성(또는 adopt_instance_id로 기존 인스턴스 재활용)해 준비한다."""
        if self.launch["state"] in {"creating", "preparing", "destroying"}:
            raise VastApiError(
                f"이미 생성/준비 진행 중입니다(instance_id={self.launch['instance_id']})."
            )
        client = self._client_or_raise()
        if not adopt_instance_id:
            rows = await client.list_instances()
            owned_ids = [
                int(row.get("id") or 0)
                for row in rows
                if str(row.get("label") or "").startswith(SERVICE_LABEL_PREFIX)
                or str(row.get("label") or "") == "soya-vast"
            ]
            if owned_ids:
                print(
                    "[VAST_GUARD] 중복 생성 차단 — 기존 서비스 인스턴스 존재: "
                    f"ids={owned_ids}"
                )
                raise VastApiError(
                    "기존 Soya Vast 인스턴스가 남아 있습니다. "
                    f"먼저 파괴하거나 확인하세요: {owned_ids}"
                )
        model_plan = self._remove_explicit_lora_duplicates(model_plan, lora_files)
        self._close_comfy_tunnel()
        self._instance_status_cache.clear()
        self._image_pull_last_poll_monotonic = 0.0
        launch_id = uuid.uuid4().hex[:12]
        label = f"{SERVICE_LABEL_PREFIX}{launch_id}"
        self.launch = self._new_launch_state(
            state="creating",
            launch_id=launch_id,
            label=label,
            hourly_price_usd=hourly_price_usd,
        )
        self._actual_transfer_runtime = {}
        self._event(
            "start",
            f"launch={launch_id} ask={ask_id} disk={disk_gb}GB "
            f"rate=${float(hourly_price_usd or 0.0):.4f}/hr, "
            f"limits=cost:${MAX_BUILD_COST_USD:.2f}",
        )
        self._cancel_events[launch_id] = threading.Event()
        task = asyncio.create_task(
            self._launch(
                ask_id,
                disk_gb,
                model_plan,
                lora_files,
                install_payload,
                adopt_instance_id=adopt_instance_id,
                launch_id=launch_id,
                label=label,
            ),
            name=f"vast-launch-{launch_id}",
        )
        self._launch_task = task
        task.add_done_callback(self._launch_done)
        self._ensure_watchdog(launch_id)
        return self.launch_status()

    @staticmethod
    def _remove_explicit_lora_duplicates(
        model_plan: dict[str, Any], lora_files: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """별도 선택 LoRA가 같은 원격 파일을 올리면 고정 계획의 중복 전송을 제거한다."""
        explicit_keys: set[str] = set()
        for item in lora_files:
            remote_path = VastService._normalize_lora_upload_remote_path(
                item.get("remote_path")
            )
            explicit_keys.add(f"loras/{remote_path}".casefold())

        if not explicit_keys:
            return model_plan

        kept: list[Any] = []
        removed: list[str] = []
        for item in model_plan.get("models") or []:
            if not isinstance(item, dict):
                kept.append(item)
                continue
            key = str(item.get("key") or "").replace("\\", "/").strip("/")
            if key.casefold() in explicit_keys:
                removed.append(key)
                continue
            kept.append(item)

        if not removed:
            return model_plan
        print(
            "[VAST][PLAN] 별도 선택 LoRA와 겹치는 워크플로 모델 계획 제거: "
            f"keys={removed}"
        )
        result = dict(model_plan)
        result["models"] = kept
        return result

    def _launch_done(self, task: asyncio.Task) -> None:
        if task.cancelled():
            print(f"[VAST] 생성 태스크 취소 완료: task={task.get_name()}")
            return
        exc = task.exception()
        if isinstance(exc, LaunchCancelled):
            print(f"[VAST] 생성 태스크 협력 취소 완료: {exc}")
            return
        if exc is not None:
            _log(f"생성 태스크 실패: {type(exc).__name__}: {exc}")
            traceback.print_exception(type(exc), exc, exc.__traceback__)
            self._close_comfy_tunnel()
            if self.launch.get("state") in {"destroying", "destroyed"}:
                return
            self.launch["state"] = "error"
            self.launch["error"] = str(exc)
            self.launch["protection_state"] = "triggered"
            self.launch["protection_reason"] = f"빌드 실패 자동 정리: {exc}"
            self._persist_guard_state()
            self._active_ssh_endpoint = None
            self._notify_availability_changed()
            # 실패 시 남은 인스턴스는 그대로 과금되므로 즉시 파괴한다.
            instance_id = self.launch.get("instance_id")
            if instance_id:
                asyncio.create_task(
                    self._destroy_quietly(
                        int(instance_id), reason=f"빌드 실패 자동 정리: {exc}"
                    )
                )

    async def _destroy_quietly(self, instance_id: int, *, reason: str) -> None:
        try:
            await self.destroy(instance_id, reason=reason, automatic=True)
        except Exception as exc:
            _log(
                f"실패 정리용 인스턴스 파괴 실패(수동 확인 필요): "
                f"id={instance_id}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()

    async def _create_instance_direct_first(
        self,
        client: VastClient,
        *,
        ask_id: int,
        image: str,
        disk_gb: int,
        label: str,
        vram_mode: str = DEFAULT_REMOTE_COMFY_VRAM_MODE,
    ) -> dict[str, Any]:
        """다이렉트 SSH(프록시 미경유) 생성을 시도하고 실패 시 프록시로 재시도한다.

        Vast 프록시(ssh*.vast.ai) 릴레이는 업로드 대역을 크게 제한한다(실측
        ~10Mbps). 머신이 다이렉트 포트를 제공하면 runtype ssh_direct로 인스턴스에
        22번 포트를 직접 열어 우회한다. 다이렉트 불가 머신은 프록시로 빠진다.
        """
        self._set_step("instance", "running", "인스턴스 생성 요청(다이렉트 SSH)")
        try:
            created = await client.create_instance(
                ask_id=ask_id,
                image=image,
                disk_gb=disk_gb,
                onstart_cmd=self._build_onstart(vram_mode),
                label=label,
                runtype="ssh_direct",
            )
            self._event("instance", "다이렉트 SSH 인스턴스 생성(프록시 미경유)")
            return created
        except VastApiError as exc:
            print(
                "[VAST] 다이렉트 SSH 생성 실패 — 프록시 runtype으로 재시도: "
                f"ask={ask_id}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            self._event("instance", f"다이렉트 SSH 생성 실패, 프록시로 재시도: {exc}")
            self._set_step("instance", "running", "인스턴스 생성 요청(프록시 SSH)")
            return await client.create_instance(
                ask_id=ask_id,
                image=image,
                disk_gb=disk_gb,
                onstart_cmd=self._build_onstart(vram_mode),
                label=label,
                runtype="ssh_proxy",
            )

    async def _launch(
        self,
        ask_id: int,
        disk_gb: int,
        model_plan: dict[str, Any],
        lora_files: list[dict[str, Any]],
        install_payload: dict[str, Any],
        *,
        adopt_instance_id: int | None = None,
        launch_id: str,
        label: str,
    ) -> None:
        context_token = _LAUNCH_CONTEXT.set(launch_id)
        try:
            await self._launch_inner(
                ask_id,
                disk_gb,
                model_plan,
                lora_files,
                install_payload,
                adopt_instance_id=adopt_instance_id,
                label=label,
            )
        finally:
            _LAUNCH_CONTEXT.reset(context_token)

    async def _launch_inner(
        self,
        ask_id: int,
        disk_gb: int,
        model_plan: dict[str, Any],
        lora_files: list[dict[str, Any]],
        install_payload: dict[str, Any],
        *,
        adopt_instance_id: int | None,
        label: str,
    ) -> None:
        self._check_cancelled()
        cfg = self.settings()
        client = self._client_or_raise()
        private_key_path, public_key = self.ensure_ssh_keypair()

        if adopt_instance_id:
            instance_id = int(adopt_instance_id)
            self.launch["instance_id"] = instance_id
            self.launch["state"] = "preparing"
            self.launch["contract_started_at_epoch"] = time.time()
            self._set_step("instance", "done", f"기존 인스턴스 재활용: {instance_id}")
            self._persist_guard_state()
        else:
            # 계정 수준 키 등록(실패해도 진행) — 생성되는 인스턴스에 자동 적용.
            try:
                await client.register_account_ssh_key(public_key)
                self._event("ssh", "계정 SSH 공개키 등록 완료")
            except VastApiError as exc:
                if "already" in str(exc).lower():
                    self._event("ssh", "계정 SSH 공개키가 이미 등록되어 있음")
                else:
                    print(
                        "[VAST] 계정 SSH 키 등록 실패(인스턴스 부착으로 대체): "
                        f"{exc}"
                    )
            self._set_step("instance", "running", "인스턴스 생성 요청")
            created = await self._create_instance_direct_first(
                client,
                ask_id=ask_id,
                image=cfg.runtime_image,
                disk_gb=disk_gb,
                label=label,
                vram_mode=cfg.vram_mode,
            )
            instance_id = int(created["new_contract"])
            self.launch["instance_id"] = instance_id
            self.launch["state"] = "preparing"
            self.launch["contract_started_at_epoch"] = time.time()
            self._set_step("instance", "done", f"인스턴스 #{instance_id} 생성 완료")
            self._persist_guard_state()

        self._set_step("ssh", "running", "SSH 대기")
        ssh_host, ssh_port = await self._wait_ssh(instance_id)
        self._active_ssh_endpoint = (ssh_host, ssh_port, private_key_path)
        self.launch["instance_running_at_epoch"] = time.time()
        # 생성 요청의 ssh_key 필드는 무시되므로(검증됨) running 후 부착 API로 등록한다.
        await self._attach_key_with_retry(client, instance_id, public_key)
        self._set_step("ssh", "running", "SSH 키 부착 완료 · 실제 인증 확인 중")

        # 주소 노출만으로 준비 완료를 판단하지 않고 실제 인증과 명령 실행을 확인한다.
        # Vast의 연결 레코드와 실제 authorized_keys 반영이 어긋난 경우에만 키를
        # 한 번 분리·재부착한 뒤 인증을 다시 확인한다.
        ssh_host, ssh_port = await self._run_preflight_with_ssh_recovery(
            client,
            instance_id,
            ssh_host,
            ssh_port,
            private_key_path,
            public_key,
            model_plan,
            lora_files,
        )
        self._active_ssh_endpoint = (ssh_host, ssh_port, private_key_path)
        self._set_step("ssh", "done", f"{ssh_host}:{ssh_port} · 인증 확인 완료")
        self._initialize_actual_transfer_tracking(model_plan, lora_files)

        upload_task = asyncio.to_thread(
            self._upload_all,
            ssh_host, ssh_port, private_key_path, install_payload, lora_files, model_plan,
        )
        download_task = asyncio.to_thread(
            self._run_remote_downloads, ssh_host, ssh_port, private_key_path, model_plan
        )
        await asyncio.gather(upload_task, download_task)

        self._set_step("tunnel", "running", "SSH 로컬 포워더 생성")
        comfy_url = await asyncio.to_thread(
            self._open_comfy_tunnel, ssh_host, ssh_port, private_key_path
        )
        self._set_step("tunnel", "done", comfy_url)
        self._set_step("comfy", "running", "ComfyUI 기동 대기")
        await self._start_comfy_and_wait(ssh_host, ssh_port, private_key_path, comfy_url)
        self.launch["comfy_base_url"] = comfy_url
        self.launch["state"] = "ready"
        self.launch["protection_state"] = "ready"
        self.launch["protection_reason"] = "빌드 완료 — 비용 보호 해제"
        self._set_step("comfy", "done", comfy_url)
        self._persist_guard_state()
        self._notify_availability_changed()
        self._schedule_lora_delete_flush()

    async def _wait_ssh(self, instance_id: int) -> tuple[str, int]:
        # 시간 제한 없이 running+SSH 정보를 기다린다. 비용 상한은 watchdog이 담당.
        last_status = ""
        while True:
            self._check_cancelled()
            info, _refreshed = await self._get_instance_status(
                instance_id,
                max_age_seconds=max(1.0, SSH_STATUS_POLL_SECONDS - 1.0),
            )
            status = str(info.get("actual_status") or "").lower()
            status_msg = str(info.get("status_msg") or "")
            status_signature = f"{status}|{status_msg}"
            if status_signature != last_status:
                print(
                    f"[VAST] 인스턴스 준비 상태: instance={instance_id}, "
                    f"status={status or '(없음)'}, message={status_msg or '(없음)'}"
                )
                last_status = status_signature
            if status in {"exited", "unknown", "offline"}:
                raise VastApiError(
                    "Vast 인스턴스가 SSH 준비 전에 종료 상태가 되었습니다: "
                    f"instance={instance_id}, status={status}, message={status_msg}"
                )
            ssh_host = str(info.get("ssh_host") or "").split("@")[-1]
            try:
                ssh_port = int(info.get("ssh_port") or 0)
            except (TypeError, ValueError):
                ssh_port = 0
            if status == "running" and ssh_host and ssh_port:
                return self._prefer_direct_ssh(info, ssh_host, ssh_port)
            await asyncio.sleep(SSH_STATUS_POLL_SECONDS)

    @staticmethod
    def _direct_ssh_endpoint(info: dict[str, Any]) -> tuple[str, int] | None:
        """ssh_direct 인스턴스의 직접 SSH 종단(머신 공인 IP + 22/tcp 매핑 포트).

        Vast API의 ssh_host/ssh_port 필드는 다이렉트 생성 여부와 무관하게
        프록시(ssh*.vast.ai)를 가리킨다. 다이렉트 포트는 ports["22/tcp"]에 있다.
        """
        ip = str(info.get("public_ipaddr") or "").strip()
        mappings = (info.get("ports") or {}).get("22/tcp") or []
        for mapping in mappings:
            if not isinstance(mapping, dict):
                continue
            try:
                host_port = int(mapping.get("HostPort") or 0)
            except (TypeError, ValueError):
                continue
            if ip and host_port > 0:
                return ip, host_port
        return None

    @staticmethod
    def _tcp_reachable(host: str, port: int, timeout: float = 3.0) -> bool:
        import socket as socket_module

        try:
            with socket_module.create_connection((host, port), timeout=timeout):
                return True
        except OSError as exc:
            print(
                f"[VAST][SSH] 다이렉트 포트 도달 불가(프록시로 연결): "
                f"{host}:{port}, error={type(exc).__name__}: {exc}"
            )
            return False

    def _prefer_direct_ssh(
        self, info: dict[str, Any], ssh_host: str, ssh_port: int
    ) -> tuple[str, int]:
        """가능하면 프록시 대신 머신 직접 포트를 연결 종단으로 반환한다."""
        direct = self._direct_ssh_endpoint(info)
        if direct and direct != (ssh_host, ssh_port) and self._tcp_reachable(*direct):
            print(
                f"[VAST] 다이렉트 SSH 사용: {direct[0]}:{direct[1]} "
                f"(프록시 {ssh_host}:{ssh_port} 미경유)"
            )
            return direct
        return ssh_host, ssh_port

    async def _attach_key_with_retry(
        self,
        client: VastClient,
        instance_id: int,
        public_key: str,
        *,
        accept_already_associated: bool = True,
    ) -> None:
        """running 직후 부착 API는 일시적 서버 오류를 낼 수 있어 재시도한다."""
        last_error: Exception | None = None
        for attempt in range(6):
            try:
                await client.attach_ssh_key(instance_id, public_key)
                self._event(
                    "ssh",
                    f"SSH 키 부착 성공(시도 {attempt + 1}): instance={instance_id}",
                )
                return
            except VastApiError as exc:
                if "already associated" in str(exc).lower():
                    if accept_already_associated:
                        self._event(
                            "ssh", f"SSH 키 이미 등록됨(성공으로 간주): {instance_id}"
                        )
                        return
                    print(
                        "[VAST][SSH_RECOVERY][ERROR] 키 분리 후에도 이미 연결된 상태: "
                        f"instance={instance_id}, error={exc}"
                    )
                    traceback.print_exc()
                    raise VastApiError(
                        "Vast SSH 키 복구 중 기존 키 연결이 제거되지 않았습니다: "
                        f"instance={instance_id}"
                    ) from exc
                last_error = exc
                print(
                    f"[VAST] SSH 키 부착 재시도({attempt + 1}/6): "
                    f"instance={instance_id}, error={exc}"
                )
                self._event(
                    "ssh-retry",
                    f"SSH 키 부착 재시도 {attempt + 1}/6: "
                    f"instance={instance_id}, error={exc}",
                )
                await asyncio.sleep(10)
        raise VastApiError(
            f"SSH 키 부착 실패: instance={instance_id}, last={last_error}"
        )

    @staticmethod
    def _ssh_key_identity(public_key: str) -> tuple[str, str]:
        fields = str(public_key or "").strip().split()
        return (fields[0], fields[1]) if len(fields) >= 2 else ("", "")

    @classmethod
    def _ssh_key_fingerprint(cls, public_key: str) -> str:
        key_type, encoded = cls._ssh_key_identity(public_key)
        if not key_type or not encoded:
            print("[VAST][SSH_KEY][ERROR] 지문을 계산할 공개키 형식이 올바르지 않습니다.")
            return "invalid"
        try:
            padded = encoded + ("=" * (-len(encoded) % 4))
            digest = hashlib.sha256(base64.b64decode(padded, validate=True)).digest()
            return "SHA256:" + base64.b64encode(digest).decode("ascii").rstrip("=")
        except Exception as exc:
            print(
                "[VAST][SSH_KEY][ERROR] 공개키 지문 계산 실패: "
                f"key_type={key_type}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            return "invalid"

    async def _recover_instance_ssh_key(
        self,
        client: VastClient,
        instance_id: int,
        public_key: str,
    ) -> tuple[str, int]:
        """인증 거부 시 해당 인스턴스의 키 연결만 한 번 재생성한다."""
        self._check_cancelled()
        expected_identity = self._ssh_key_identity(public_key)
        fingerprint = self._ssh_key_fingerprint(public_key)
        account_keys = await client.list_account_ssh_keys()
        matching = next(
            (
                item
                for item in account_keys
                if self._ssh_key_identity(str(item.get("public_key") or ""))
                == expected_identity
            ),
            None,
        )
        try:
            ssh_key_id = int((matching or {}).get("id") or 0)
        except (TypeError, ValueError) as exc:
            print(
                "[VAST][SSH_RECOVERY][ERROR] 계정 SSH 키 ID 해석 실패: "
                f"instance={instance_id}, fingerprint={fingerprint}, "
                f"value={(matching or {}).get('id')!r}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            raise VastApiError("Vast 계정 SSH 키 ID를 해석할 수 없습니다.") from exc
        if ssh_key_id <= 0:
            print(
                "[VAST][SSH_RECOVERY][ERROR] 로컬 공개키와 일치하는 계정 키 없음: "
                f"instance={instance_id}, fingerprint={fingerprint}, "
                f"account_key_count={len(account_keys)}"
            )
            raise VastApiError(
                "SSH 인증 복구에 필요한 Vast 계정 공개키를 찾을 수 없습니다."
            )

        info, _refreshed = await self._get_instance_status(
            instance_id, max_age_seconds=0
        )
        machine_id = info.get("machine_id")
        host_id = info.get("host_id")
        recovery_detail = (
            f"instance={instance_id}, machine={machine_id or '(없음)'}, "
            f"host={host_id or '(없음)'}, key_id={ssh_key_id}, "
            f"fingerprint={fingerprint}"
        )
        print(f"[VAST][SSH_RECOVERY] 키 연결 재생성 시작: {recovery_detail}")
        self._event("ssh-recovery", f"SSH 키 연결 재생성 시작: {recovery_detail}")

        detached = False
        try:
            await client.detach_ssh_key(instance_id, ssh_key_id)
            detached = True
            self._event(
                "ssh-recovery",
                f"SSH 키 분리 완료: instance={instance_id}, key_id={ssh_key_id}",
            )
        except VastApiError as exc:
            print(
                "[VAST][SSH_RECOVERY][ERROR] SSH 키 분리 실패 · 재부착은 계속 시도: "
                f"instance={instance_id}, key_id={ssh_key_id}, "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            self._event(
                "ssh-recovery",
                f"SSH 키 분리 실패 · 재부착 계속: instance={instance_id}, "
                f"key_id={ssh_key_id}, error={exc}",
            )

        if detached:
            await asyncio.sleep(SSH_KEY_REATTACH_SETTLE_SECONDS)
        await self._attach_key_with_retry(
            client,
            instance_id,
            public_key,
            accept_already_associated=False,
        )
        await asyncio.sleep(SSH_KEY_REATTACH_SETTLE_SECONDS)
        self._instance_status_cache.pop(int(instance_id), None)
        ssh_host, ssh_port = await self._wait_ssh(instance_id)
        self._event(
            "ssh-recovery",
            f"SSH 키 재부착 완료 · 인증 재시도: {ssh_host}:{ssh_port}",
        )
        return ssh_host, ssh_port

    async def _run_preflight_with_ssh_recovery(
        self,
        client: VastClient,
        instance_id: int,
        host: str,
        port: int,
        private_key_path: str,
        public_key: str,
        model_plan: dict[str, Any],
        lora_files: list[dict[str, Any]],
    ) -> tuple[str, int]:
        """초기 인증 거부에 한해서만 키 연결을 한 번 복구하고 재검사한다."""
        try:
            await asyncio.to_thread(
                self._run_preflight,
                host,
                port,
                private_key_path,
                model_plan,
                lora_files,
                authentication_attempt_limit=SSH_INITIAL_AUTH_ATTEMPTS,
                defer_auth_failure=True,
            )
            return host, port
        except SshAuthenticationError as exc:
            print(
                "[VAST][SSH_RECOVERY] 초기 SSH 인증 거부 · 키 재부착 복구 시작: "
                f"instance={instance_id}, endpoint={host}:{port}, error={exc}"
            )
            self._set_step("ssh", "running", "SSH 인증 거부 · 키 재부착 복구 중")
            self._event(
                "ssh-recovery",
                f"초기 인증 거부 · 키 재부착 복구 시작: instance={instance_id}, "
                f"endpoint={host}:{port}",
            )

        recovered_host, recovered_port = await self._recover_instance_ssh_key(
            client, instance_id, public_key
        )
        self._active_ssh_endpoint = (
            recovered_host,
            recovered_port,
            private_key_path,
        )
        self._set_step("ssh", "running", "SSH 키 재부착 완료 · 실제 인증 재확인 중")
        await asyncio.to_thread(
            self._run_preflight,
            recovered_host,
            recovered_port,
            private_key_path,
            model_plan,
            lora_files,
        )
        self._event(
            "ssh-recovery",
            f"SSH 키 자동 복구 성공: instance={instance_id}, "
            f"endpoint={recovered_host}:{recovered_port}",
        )
        return recovered_host, recovered_port

    # RTT가 큰 원격 머신에서 Windows 기본 송신 버퍼(64KB)가 대역-지연 곱에
    # 묶여 스트림당 ~0.2MiB/s(64KB/0.28s)로 못박히는 것을 피하기 위한 버퍼.
    # 실측: 4MB 튜닝만으로 단일 스트림 0.2 → 1.9MiB/s, 4스트림 합계 7~15MiB/s.
    SSH_SOCKET_BUFFER_BYTES = 4 * 1024 * 1024

    def _open_ssh_socket(self, host: str, port: int):
        """송신 버퍼를 키운 소켓을 만들어 연결하고 paramiko에 넘긴다."""
        import socket as socket_module

        sock = socket_module.create_connection(
            (host, int(port)), timeout=SSH_CONNECT_TIMEOUT_SECONDS
        )
        try:
            sock.setsockopt(socket_module.IPPROTO_TCP, socket_module.TCP_NODELAY, 1)
            for option in (socket_module.SO_SNDBUF, socket_module.SO_RCVBUF):
                try:
                    sock.setsockopt(
                        socket_module.SOL_SOCKET, option, self.SSH_SOCKET_BUFFER_BYTES
                    )
                except OSError as exc:
                    print(
                        f"[VAST][SSH] 소켓 버퍼 설정 실패(기본값으로 진행): "
                        f"option={option}, error={type(exc).__name__}: {exc}"
                    )
        except Exception:
            sock.close()
            raise
        return sock

    def _ssh_connect(
        self,
        host: str,
        port: int,
        private_key_path: str,
        *,
        authentication_attempt_limit: int | None = None,
    ):
        """SSH 접속 — 키 부착 직후 데몬 재시작으로 일시 거부될 수 있어 재시도한다."""
        import paramiko

        last_error: Exception | None = None
        authentication_failures = 0
        auth_limit = (
            max(1, int(authentication_attempt_limit))
            if authentication_attempt_limit is not None
            else None
        )
        for attempt in range(SSH_CONNECT_ATTEMPTS):
            self._check_cancelled()
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            sock = None
            try:
                sock = self._open_ssh_socket(host, port)
                client.connect(
                    host,
                    port=port,
                    sock=sock,
                    username="root",
                    key_filename=private_key_path,
                    timeout=SSH_CONNECT_TIMEOUT_SECONDS,
                    banner_timeout=SSH_CONNECT_TIMEOUT_SECONDS,
                    auth_timeout=SSH_CONNECT_TIMEOUT_SECONDS,
                    allow_agent=False,
                    look_for_keys=False,
                )
                if attempt:
                    self._event(
                        "ssh", f"SSH 접속 성공(시도 {attempt + 1}): {host}:{port}"
                    )
                return client
            except (paramiko.ssh_exception.SSHException, OSError) as exc:
                last_error = exc
                is_auth_failure = isinstance(
                    exc, paramiko.ssh_exception.AuthenticationException
                )
                authentication_failures = (
                    authentication_failures + 1 if is_auth_failure else 0
                )
                print(
                    f"[VAST] SSH 접속 재시도({attempt + 1}/{SSH_CONNECT_ATTEMPTS}): "
                    f"{host}:{port}, error={type(exc).__name__}: {exc}, "
                    f"auth_failures={authentication_failures}"
                )
                self._event(
                    "ssh-retry",
                    f"SSH 접속 재시도 {attempt + 1}/{SSH_CONNECT_ATTEMPTS}: "
                    f"{host}:{port} — "
                    f"{type(exc).__name__}: {exc}",
                )
                try:
                    client.close()
                except Exception:
                    pass
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
                if (
                    is_auth_failure
                    and auth_limit is not None
                    and authentication_failures >= auth_limit
                ):
                    raise SshAuthenticationError(
                        f"SSH 공개키 인증이 {authentication_failures}회 연속 거부됨: "
                        f"{host}:{port}, last={type(exc).__name__}: {exc}"
                    ) from exc
                if attempt + 1 >= SSH_CONNECT_ATTEMPTS:
                    break
                self._wait_sync(10)
        error_type = (
            SshAuthenticationError
            if isinstance(last_error, paramiko.ssh_exception.AuthenticationException)
            else VastApiError
        )
        raise error_type(
            f"SSH 접속 실패: {host}:{port}, last={type(last_error).__name__}: {last_error}"
        )

    def _store_preflight(self, **updates: Any) -> None:
        with self._state_lock:
            current = dict(self.launch.get("preflight") or empty_preflight_state())
            current.update(updates)
            self.launch["preflight"] = current
            self.launch["last_progress_at_epoch"] = time.time()
            self.launch["updated_at"] = self._utc_now()

    def _record_preflight_test(self, result: dict[str, Any]) -> None:
        key = str(result.get("key") or "")
        with self._state_lock:
            current = dict(self.launch.get("preflight") or empty_preflight_state())
            tests_by_key = {
                str(item.get("key") or ""): dict(item)
                for item in current.get("tests") or []
                if isinstance(item, dict)
            }
            tests_by_key[key] = dict(result)
            order = ("docker", "ssh", "download", "upload")
            current["tests"] = [
                tests_by_key[item_key]
                for item_key in order
                if item_key in tests_by_key
            ] + [
                value
                for item_key, value in tests_by_key.items()
                if item_key not in order
            ]
            self.launch["preflight"] = current
            self.launch["last_progress_at_epoch"] = time.time()
            self.launch["updated_at"] = self._utc_now()
        speed = float(result.get("mbps") or 0.0)
        speed_text = f"{speed:.1f} Mbps" if speed > 0 else str(result.get("detail") or "-")
        self._event(
            "preflight",
            f"{result.get('label') or key}: {result.get('status') or '?'} — {speed_text}",
        )

    def _docker_preflight_result(self) -> dict[str, Any]:
        contract_at = float(self.launch.get("contract_started_at_epoch") or 0.0)
        running_at = float(self.launch.get("instance_running_at_epoch") or time.time())
        pull_started_at = contract_at
        for item in self.launch.get("status_history") or []:
            if str(item.get("status") or "").lower() != "loading":
                continue
            try:
                observed_at = datetime.fromisoformat(str(item.get("at") or "")).timestamp()
            except (TypeError, ValueError):
                print(
                    "[VAST][PREFLIGHT][ERROR] Docker loading 시각 해석 실패: "
                    f"item={item!r}"
                )
                traceback.print_exc()
                continue
            if observed_at > 0:
                pull_started_at = observed_at
                break
        seconds = max(0.0, running_at - pull_started_at) if pull_started_at else 0.0
        pull = self.launch.get("image_pull") or {}
        try:
            total_bytes = max(0, int(pull.get("total_bytes") or 0))
        except (TypeError, ValueError):
            print(
                "[VAST][PREFLIGHT][ERROR] Docker pull 수치 해석 실패: "
                f"total={pull.get('total_bytes')!r}"
            )
            traceback.print_exc()
            total_bytes = 0
        size_detail = (
            f" · 이미지 manifest {total_bytes / 1024**3:.2f} GiB"
            if total_bytes > 0
            else ""
        )
        return informational_result(
            key="docker",
            label="Docker 준비",
            seconds=seconds,
            detail=(
                f"Vast loading→running {seconds:.1f}초{size_detail} · "
                "호스트 캐시 여부를 알 수 없어 속도 계산에서 제외"
            ),
        )

    def _initialize_actual_transfer_tracking(
        self,
        model_plan: dict[str, Any],
        lora_files: list[dict[str, Any]],
    ) -> None:
        tracking_plan = dict(model_plan)
        tracking_models: list[Any] = []
        for item in model_plan.get("models") or []:
            if not isinstance(item, dict):
                tracking_models.append(item)
                continue
            tracked = dict(item)
            source = item.get("source") or {}
            if (
                isinstance(source, dict)
                and str(source.get("source_type") or "upload") == "upload"
            ):
                source_path = Path(str(item.get("source_path") or ""))
                if source_path.is_file():
                    try:
                        tracked["size_bytes"] = source_path.stat().st_size
                    except OSError as exc:
                        print(
                            "[VAST][TRANSFER][ERROR] 업로드 모델 실제 크기 확인 실패: "
                            f"path={source_path}, error={type(exc).__name__}: {exc}"
                        )
                        traceback.print_exc()
            tracking_models.append(tracked)
        tracking_plan["models"] = tracking_models
        tracking_loras: list[Any] = []
        for item in lora_files:
            if not isinstance(item, dict):
                tracking_loras.append(item)
                continue
            tracked = dict(item)
            source_path = Path(str(item.get("path") or ""))
            if source_path.is_file():
                try:
                    tracked["size_bytes"] = source_path.stat().st_size
                except OSError as exc:
                    print(
                        "[VAST][TRANSFER][ERROR] LoRA 실제 크기 확인 실패: "
                        f"path={source_path}, error={type(exc).__name__}: {exc}"
                    )
                    traceback.print_exc()
            tracking_loras.append(tracked)
        totals = calculate_transfer_totals(tracking_plan, tracking_loras)
        labels = {"download": "실제 모델 다운로드", "upload": "실제 로컬→Vast"}
        with self._state_lock:
            current = dict(self.launch.get("preflight") or empty_preflight_state())
            tests_by_key = {
                str(item.get("key") or ""): dict(item)
                for item in current.get("tests") or []
                if isinstance(item, dict)
            }
            runtime: dict[str, dict[str, Any]] = {}
            for key in ("download", "upload"):
                total = max(0, int(totals.get(f"{key}_bytes") or 0))
                total_known = bool(totals.get(f"{key}_total_known", True))
                status = "skipped" if total == 0 and total_known else "waiting"
                runtime[key] = {
                    "total_bytes": total,
                    "total_known": total_known,
                    "started_at": 0.0,
                    "samples": [],
                    "last_publish_at": 0.0,
                    "completed_bytes": 0,
                    "status": status,
                }
                tests_by_key[key] = actual_transfer_result(
                    key=key,
                    label=labels[key],
                    status=status,
                    completed_bytes=0,
                    total_bytes=total,
                    total_known=total_known,
                    seconds=0.0,
                    bytes_per_second=0.0,
                    detail="전송 대상 없음" if status == "skipped" else "실제 파일 전송 시작 대기",
                )
            self._actual_transfer_runtime = runtime
            order = ("docker", "ssh", "download", "upload")
            tests = [tests_by_key[key] for key in order if key in tests_by_key]
            estimate = calculate_actual_transfer_estimate(tests)
            active = any(runtime[key]["status"] == "waiting" for key in runtime)
            current.update(
                state="transferring" if active else "complete",
                completed_at="" if active else self._utc_now(),
                tests=tests,
                estimate=estimate,
                error="",
            )
            self.launch["preflight"] = current
            self.launch["last_progress_at_epoch"] = time.time()
            self.launch["updated_at"] = self._utc_now()

    def _update_actual_transfer_progress(
        self,
        key: str,
        completed_bytes: int,
        *,
        status: str = "running",
        error: str = "",
    ) -> None:
        branch = str(key)
        if branch not in {"download", "upload"}:
            print(f"[VAST][TRANSFER][ERROR] 알 수 없는 전송 경로: key={branch!r}")
            return
        now_monotonic = time.monotonic()
        completed = max(0, int(completed_bytes))
        publish_event = ""
        with self._state_lock:
            runtime = self._actual_transfer_runtime.get(branch)
            if runtime is None:
                print(
                    "[VAST][TRANSFER][ERROR] 실제 전송 추적 상태가 초기화되지 않았습니다: "
                    f"key={branch}, completed={completed}, status={status}"
                )
                return
            total = max(0, int(runtime.get("total_bytes") or 0))
            total_known = bool(runtime.get("total_known", True))
            previous_completed = max(0, int(runtime.get("completed_bytes") or 0))
            completed = max(previous_completed, completed)
            if total_known and completed > total:
                print(
                    "[VAST][TRANSFER][ERROR] 실제 전송량이 계획 크기를 초과했습니다. "
                    "ETA를 확정하지 않습니다: "
                    f"key={branch}, completed={completed}, planned={total}"
                )
                total_known = False
                runtime["total_known"] = False
            if status in {"done", "skipped"}:
                total = max(total, completed)
                runtime["total_bytes"] = total

            started_at = float(runtime.get("started_at") or 0.0)
            if started_at <= 0 and status == "running":
                started_at = now_monotonic
                runtime["started_at"] = started_at
                runtime["samples"] = [(now_monotonic, completed)]

            last_publish_at = float(runtime.get("last_publish_at") or 0.0)
            if (
                status == "running"
                and last_publish_at > 0
                and now_monotonic - last_publish_at < ACTUAL_TRANSFER_PUBLISH_SECONDS
            ):
                runtime["completed_bytes"] = completed
                return

            samples = list(runtime.get("samples") or [])
            if not samples:
                samples.append((now_monotonic, completed))
            elif samples[-1][0] != now_monotonic:
                samples.append((now_monotonic, completed))
            cutoff = now_monotonic - ACTUAL_TRANSFER_WINDOW_SECONDS
            while len(samples) > 2 and samples[1][0] < cutoff:
                samples.pop(0)
            runtime["samples"] = samples
            runtime["last_publish_at"] = now_monotonic
            runtime["completed_bytes"] = completed
            runtime["status"] = status

            speed = 0.0
            if len(samples) >= 2:
                sample_seconds = max(0.0, samples[-1][0] - samples[0][0])
                sample_bytes = max(0, int(samples[-1][1]) - int(samples[0][1]))
                if sample_seconds > 0 and sample_bytes > 0:
                    speed = sample_bytes / sample_seconds
            elapsed = max(0.0, now_monotonic - started_at) if started_at > 0 else 0.0
            labels = {"download": "실제 모델 다운로드", "upload": "실제 로컬→Vast"}
            if status == "error":
                detail = error or "실제 파일 전송 실패"
                publish_event = f"{labels[branch]} 실패: {detail}"
            elif status in {"done", "skipped"}:
                detail = "실제 파일 전송 완료" if status == "done" else "전송 대상 없음"
                publish_event = f"{labels[branch]} 완료"
            elif speed > 0:
                detail = f"최근 {ACTUAL_TRANSFER_WINDOW_SECONDS}초 이내 실제 누적 전송 속도"
            else:
                detail = "실제 전송 속도 표본 수집 중"
            test = actual_transfer_result(
                key=branch,
                label=labels[branch],
                status=status,
                completed_bytes=completed,
                total_bytes=total,
                total_known=total_known,
                seconds=elapsed,
                bytes_per_second=speed,
                detail=detail,
            )

            current = dict(self.launch.get("preflight") or empty_preflight_state())
            tests_by_key = {
                str(item.get("key") or ""): dict(item)
                for item in current.get("tests") or []
                if isinstance(item, dict)
            }
            tests_by_key[branch] = test
            order = ("docker", "ssh", "download", "upload")
            tests = [tests_by_key[item_key] for item_key in order if item_key in tests_by_key]
            estimate = calculate_actual_transfer_estimate(tests)
            transfer_states = {
                key_name: str(value.get("status") or "waiting")
                for key_name, value in self._actual_transfer_runtime.items()
            }
            has_error = any(value == "error" for value in transfer_states.values())
            all_done = all(value in {"done", "skipped"} for value in transfer_states.values())
            state_error = ""
            if has_error:
                state_error = error or str(current.get("error") or "")
            current.update(
                state="failed" if has_error else ("complete" if all_done else "transferring"),
                completed_at=self._utc_now() if has_error or all_done else "",
                tests=tests,
                estimate=estimate,
                error=state_error,
            )
            self.launch["preflight"] = current
            self.launch["last_progress_at_epoch"] = time.time()
            self.launch["updated_at"] = self._utc_now()
        if publish_event:
            self._event("transfer" if status != "error" else "transfer-error", publish_event)

    def _mark_actual_transfer_error(self, key: str, exc: Exception) -> None:
        runtime = self._actual_transfer_runtime.get(str(key)) or {}
        if str(runtime.get("status") or "") == "skipped":
            return
        completed = max(0, int(runtime.get("completed_bytes") or 0))
        self._update_actual_transfer_progress(
            key,
            completed,
            status="error",
            error=f"{type(exc).__name__}: {str(exc)[:240]}",
        )

    def _run_preflight(
        self,
        host: str,
        port: int,
        private_key_path: str,
        model_plan: dict[str, Any],
        lora_files: list[dict[str, Any]],
        *,
        authentication_attempt_limit: int | None = None,
        defer_auth_failure: bool = False,
    ) -> None:
        started_at_epoch = time.time()
        state = empty_preflight_state()
        state.update(state="running", started_at=self._utc_now())
        self._store_preflight(**state)
        self._set_step("preflight", "running", "Docker 준비 상태 · SSH 인증 확인")
        self._event(
            "preflight",
            f"준비 확인 시작: ssh={host}:{port} · 별도 속도 샘플 전송 없음",
        )

        ssh = None
        tests: list[dict[str, Any]] = []

        try:
            docker_result = self._docker_preflight_result()
            tests.append(docker_result)
            self._record_preflight_test(docker_result)
            auth_started = time.perf_counter()
            if authentication_attempt_limit is None:
                ssh = self._ssh_connect(host, port, private_key_path)
            else:
                ssh = self._ssh_connect(
                    host,
                    port,
                    private_key_path,
                    authentication_attempt_limit=authentication_attempt_limit,
                )
            _stdin, stdout, stderr = ssh.exec_command("printf '__SOYA_SSH_READY__'")
            stdout_text = stdout.read().decode("utf-8", "replace")
            stderr_text = stderr.read().decode("utf-8", "replace").strip()
            exit_code = stdout.channel.recv_exit_status()
            if exit_code != 0 or "__SOYA_SSH_READY__" not in stdout_text:
                print(
                    "[VAST][PREFLIGHT][ERROR] SSH 인증 후 준비 명령 실패: "
                    f"host={host}, port={port}, exit={exit_code}, "
                    f"stdout={stdout_text[-300:]!r}, stderr={stderr_text[-500:]!r}"
                )
                raise VastApiError(
                    f"SSH 인증 확인 명령 실패: exit={exit_code}, stderr={stderr_text[-240:]}"
                )
            auth_seconds = max(0.0, time.perf_counter() - auth_started)
            self.launch["ssh_ready_at_epoch"] = time.time()
            ssh_result = informational_result(
                key="ssh",
                label="SSH 인증",
                seconds=auth_seconds,
                detail=f"root 공개키 인증 및 원격 명령 실행 확인 · {host}:{port}",
            )
            tests.append(ssh_result)
            self._record_preflight_test(ssh_result)
            elapsed = max(0.0, time.time() - started_at_epoch)
            self._store_preflight(
                state="ready",
                completed_at=self._utc_now(),
                elapsed_seconds=round(elapsed, 1),
                tests=tests,
                estimate=empty_preflight_state()["estimate"],
                error="",
            )
            step_detail = "SSH 인증 확인 완료 · 실제 파일 전송으로 ETA 계산"
            self._set_step("preflight", "done", step_detail)
            self._event("preflight", step_detail)
        except LaunchCancelled:
            self._store_preflight(
                state="cancelled",
                completed_at=self._utc_now(),
                elapsed_seconds=round(max(0.0, time.time() - started_at_epoch), 1),
                error="사용자 요청으로 취소됨",
            )
            raise
        except Exception as exc:
            auth_recovery_pending = bool(
                defer_auth_failure and isinstance(exc, SshAuthenticationError)
            )
            print(
                "[VAST][PREFLIGHT][ERROR] SSH 준비 확인 실패: "
                f"host={host}, port={port}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            if not any(str(item.get("key") or "") == "ssh" for item in tests):
                ssh_result = failed_result(
                    key="ssh",
                    label="SSH 인증",
                    detail=f"{type(exc).__name__}: {str(exc)[:240]}",
                )
                tests.append(ssh_result)
                self._record_preflight_test(ssh_result)
            self._store_preflight(
                state="running" if auth_recovery_pending else "failed",
                completed_at=self._utc_now(),
                elapsed_seconds=round(max(0.0, time.time() - started_at_epoch), 1),
                tests=tests,
                estimate=empty_preflight_state()["estimate"],
                error=f"{type(exc).__name__}: {str(exc)[:500]}",
            )
            if auth_recovery_pending:
                self._set_step("preflight", "running", "SSH 인증 거부 · 키 자동 복구 대기")
                self._event(
                    "ssh-recovery",
                    f"SSH 인증 거부 감지 · 키 자동 복구 대기: {exc}",
                )
            else:
                self._set_step("preflight", "error", "SSH 인증 확인 실패")
                self._event("preflight-error", f"SSH 인증 확인 실패: {exc}")
            raise
        finally:
            if ssh is not None:
                try:
                    ssh.close()
                except Exception as exc:
                    print(
                        "[VAST][PREFLIGHT][ERROR] SSH 준비 확인 연결 종료 실패: "
                        f"host={host}, port={port}, error={type(exc).__name__}: {exc}"
                    )
                    traceback.print_exc()

    @staticmethod
    def _ensure_remote_upload_directories(
        ssh: Any, jobs: list[dict[str, str]]
    ) -> None:
        directories = sorted(
            {
                posixpath.dirname(str(job.get("remote") or ""))
                for job in jobs
                if posixpath.dirname(str(job.get("remote") or ""))
            }
        )
        if not directories:
            return
        command = "mkdir -p -- " + " ".join(
            shlex.quote(directory) for directory in directories
        )
        try:
            _stdin, stdout, stderr = ssh.exec_command(command, timeout=60)
            exit_code = stdout.channel.recv_exit_status()
            error = stderr.read().decode("utf-8", "replace").strip()
            if exit_code != 0:
                raise RuntimeError(
                    "Vast 업로드 폴더 생성 실패: "
                    f"exit={exit_code}, directories={directories!r}, "
                    f"stderr={error[-1000:]}"
                )
        except Exception as exc:
            print(
                "[VAST][UPLOAD][ERROR] 원격 업로드 폴더 준비 실패: "
                f"directories={directories!r}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            raise

    def _upload_all(
        self,
        host: str,
        port: int,
        private_key_path: str,
        install_payload: dict[str, Any],
        lora_files: list[dict[str, Any]],
        model_plan: dict[str, Any],
    ) -> None:
        """병렬 A: 노드 설치(Modal image_install 방식) + LoRA/'upload' 모델 병렬 sftp."""
        self._set_step("upload", "running", "sftp 연결")
        ssh = None
        try:
            ssh = self._ssh_connect(host, port, private_key_path)
            self._check_cancelled()
            sftp = ssh.open_sftp()

            # Modal이 이미지 빌드에서 하던 노드 설치를 그대로 실행.
            self._set_step("upload", "running", "로컬 노드 전송·설치")
            self._upload_local_nodes(sftp, ssh, install_payload)
            self._run_image_install(ssh, install_payload)

            jobs: list[dict[str, str]] = []
            for item in lora_files:
                remote_path = self._normalize_lora_upload_remote_path(
                    item.get("remote_path")
                )
                jobs.append(
                    {
                        "step_key": "upload_loras",
                        "name": str(item["name"]),
                        "local": str(item["path"]),
                        "remote": f"{COMFY_ROOT_REMOTE}/models/loras/{remote_path}",
                    }
                )
            for m in model_plan.get("models") or []:
                if (m.get("source") or {}).get("source_type") != "upload":
                    continue
                jobs.append(
                    {
                        "step_key": "upload_models",
                        "name": str(m.get("filename") or ""),
                        "local": str(m.get("source_path") or ""),
                        "remote": f"{COMFY_ROOT_REMOTE}/models/{m['key']}",
                    }
                )
            if jobs:
                self._ensure_remote_upload_directories(ssh, jobs)
                transferred = self._run_parallel_sftp_uploads(
                    host, port, private_key_path, jobs
                )
                self._update_actual_transfer_progress(
                    "upload", transferred, status="done"
                )
            self._set_step("upload", "done", f"{len(jobs)}개 전송 완료")
        except LaunchCancelled:
            raise
        except Exception as exc:
            print(
                "[VAST][UPLOAD][ERROR] 실제 업로드 경로 실패: "
                f"host={host}, port={port}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            self._mark_actual_transfer_error("upload", exc)
            raise
        finally:
            if ssh is not None:
                ssh.close()

    def _run_parallel_sftp_uploads(
        self,
        host: str,
        port: int,
        private_key_path: str,
        jobs: list[dict[str, str]],
    ) -> int:
        """LoRA/'upload' 모델을 여러 SSH 스트림으로 동시에 올리고 집계 진행률을 표시한다.

        단일 paramiko sftp 스트림은 RTT/창 크기에 묶여 속도 상한이 낮다.
        Modal batch_upload처럼 파일별 스트림을 병렬로 열어 업로드 대역을 채운다.
        스텝 라벨은 파일 단위가 아니라 집계(개수·바이트·속도)로 갱신한다.
        """
        work: queue.Queue[dict[str, str]] = queue.Queue()
        for job in jobs:
            work.put(job)

        step_keys = ("upload_loras", "upload_models")
        counts = {key: 0 for key in step_keys}
        totals = {key: 0 for key in step_keys}
        for job in jobs:
            counts[job["step_key"]] += 1
            path = Path(job["local"])
            try:
                if path.is_file():
                    totals[job["step_key"]] += path.stat().st_size
            except OSError as exc:
                print(
                    f"[VAST][UPLOAD] 업로드 파일 크기 확인 실패(무시): path={path}, "
                    f"error={type(exc).__name__}: {exc}"
                )

        streams = max(1, min(UPLOAD_PARALLEL_STREAMS, len(jobs)))
        state: dict[str, Any] = {
            "transferred": 0,
            "done": {key: 0 for key in step_keys},
            "bytes": {key: 0 for key in step_keys},
            "speed": 0.0,
            "speed_window_start": 0.0,
            "speed_window_bytes": 0,
            "last_label_at": 0.0,
            "stop": False,
        }
        lock = threading.Lock()
        errors: list[BaseException] = []

        def _refresh_speed(now: float) -> None:
            window = now - float(state["speed_window_start"])
            if float(state["speed_window_start"]) <= 0 or window >= 3.0:
                if float(state["speed_window_start"]) > 0 and window > 0:
                    state["speed"] = (
                        int(state["transferred"]) - int(state["speed_window_bytes"])
                    ) / window
                state["speed_window_start"] = now
                state["speed_window_bytes"] = state["transferred"]

        def _publish_labels(now: float, *, force: bool = False) -> None:
            if not force and now - float(state["last_label_at"]) < 1.0:
                return
            state["last_label_at"] = now
            speed = float(state["speed"])
            speed_text = f" · {speed / 1024**2:.1f}MiB/s" if speed > 0 else ""
            for key in step_keys:
                if counts[key] <= 0:
                    continue
                self._set_step(
                    key,
                    "running",
                    f"{state['done'][key]}/{counts[key]}개 · "
                    f"{_format_transfer_bytes(state['bytes'][key])}/"
                    f"{_format_transfer_bytes(totals[key])}{speed_text}",
                )
            self._set_step(
                "upload",
                "running",
                f"LoRA·모델 {streams}스트림 · "
                f"{_format_transfer_bytes(state['transferred'])}/"
                f"{_format_transfer_bytes(sum(totals.values()))}{speed_text}",
            )

        def _put_job(sftp, job: dict[str, str]) -> None:
            local = str(job["local"])
            if not local or not Path(local).is_file():
                print(
                    f"[VAST] 업로드 로컬 파일 없음({job['step_key']}): "
                    f"{local} ({job['name']})"
                )
                raise FileNotFoundError(f"업로드할 로컬 파일이 없습니다: {local}")
            counted = 0

            def cb(transferred: int, _total: int) -> None:
                nonlocal counted
                self._check_cancelled()
                delta = int(transferred) - counted
                if delta <= 0:
                    return
                counted = int(transferred)
                with lock:
                    state["transferred"] = int(state["transferred"]) + delta
                    state["bytes"][job["step_key"]] += delta
                    self._update_actual_transfer_progress(
                        "upload", int(state["transferred"]), status="running"
                    )
                    now = time.monotonic()
                    _refresh_speed(now)
                    _publish_labels(now)

            sftp.put(local, job["remote"], callback=cb)
            with lock:
                state["done"][job["step_key"]] += 1
                _publish_labels(time.monotonic(), force=True)

        def _worker() -> None:
            ssh = None
            try:
                ssh = self._ssh_connect(host, port, private_key_path)
                sftp = ssh.open_sftp()
                while True:
                    with lock:
                        if state["stop"]:
                            return
                    try:
                        job = work.get_nowait()
                    except queue.Empty:
                        return
                    self._check_cancelled()
                    _put_job(sftp, job)
            except BaseException as exc:  # 워커 예외를 본 스레드로 전파한다.
                with lock:
                    state["stop"] = True
                    if not errors:
                        errors.append(exc)
            finally:
                if ssh is not None:
                    ssh.close()

        with lock:
            _publish_labels(time.monotonic(), force=True)
        threads = [
            threading.Thread(
                target=_worker, name=f"vast-sftp-upload-{index + 1}", daemon=True
            )
            for index in range(streams)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]

        for key in step_keys:
            if counts[key] > 0:
                self._set_step(
                    key,
                    "done",
                    f"{counts[key]}/{counts[key]}개 · "
                    f"{_format_transfer_bytes(totals[key])} 전송 완료",
                )
        print(
            f"[VAST][UPLOAD] 병렬 sftp 완료: files={len(jobs)}, streams={streams}, "
            f"bytes={state['transferred']}"
        )
        return int(state["transferred"])

    def _run_remote_downloads(
        self, host: str, port: int, private_key_path: str, model_plan: dict[str, Any]
    ) -> None:
        """병렬 B: HF/Civitai/URL 모델을 인스턴스에서 직접 다운로드."""
        import shlex

        downloads = [
            m
            for m in model_plan.get("models") or []
            if m["source"]["source_type"] in {"hf", "civitai", "url"}
        ]
        if not downloads:
            self._set_step("download", "done", "원격 다운로드 대상 없음")
            return
        expected_total = sum(max(0, int(item.get("size_bytes") or 0)) for item in downloads)
        self._set_step("download", "running", f"{len(downloads)}개 스크립트 생성")
        lines = [
            "#!/bin/bash",
            "set -u",
            f"rm -f {shlex.quote(MODELS_DONE_FLAG)} {shlex.quote(MODELS_DONE_FLAG + '.fail')}",
            f"echo start > {shlex.quote(MODELS_DONE_FLAG + '.log')}",
        ]
        for m in downloads:
            src = m["source"]
            if src["source_type"] == "hf":
                url = (
                    f"https://huggingface.co/{src['repo_id']}"
                    f"/resolve/main/{src['hf_filename']}"
                )
            else:
                url = str(src.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                print(
                    "[VAST][DOWNLOAD][ERROR] 모델 다운로드 URL이 없습니다: "
                    f"key={m.get('key')!r}, source_type={src.get('source_type')!r}"
                )
                exc = VastApiError(
                    f"모델 다운로드 URL이 없습니다: {m.get('key')} "
                    f"({src.get('source_type')})"
                )
                self._mark_actual_transfer_error("download", exc)
                raise exc
            dest = f"{COMFY_ROOT_REMOTE}/models/{m['key']}"
            part = f"{dest}.part"
            expected = int(m.get("size_bytes") or 0)
            q_url = shlex.quote(url)
            q_dest = shlex.quote(dest)
            q_part = shlex.quote(part)
            q_dir = shlex.quote(str(Path(dest).parent).replace("\\", "/"))
            q_key = shlex.quote(str(m.get("key") or "(unknown)"))
            q_curl_error = shlex.quote(f"FAIL {m.get('key')}: curl")
            lines.append(f"mkdir -p {q_dir}")
            if expected > 0:
                lines.append(
                    f"if [ -f {q_dest} ] && "
                    f"[ \"$(stat -c%s {q_dest} 2>/dev/null || echo 0)\" = \"{expected}\" ]; "
                    f"then echo SKIP {q_key}; else"
                )
            else:
                lines.append(f"if false; then :; else")
            lines.extend(
                [
                    f"  if [ -f {q_dest} ] && [ ! -f {q_part} ]; then mv -f {q_dest} {q_part}; fi",
                    "  if ! curl --location --fail --show-error --retry 5 "
                    "--retry-delay 5 --retry-all-errors --continue-at - "
                    f"--output {q_part} {q_url}; then",
                    f"    printf '%s\\n' {q_curl_error} >> {shlex.quote(MODELS_DONE_FLAG + '.fail')}",
                    "  else",
                ]
            )
            if expected > 0:
                q_size_error = shlex.quote(
                    f"FAIL {m.get('key')}: expected_size={expected}"
                )
                lines.extend(
                    [
                        f"    actual_size=$(stat -c%s {q_part} 2>/dev/null || echo 0)",
                        f"    if [ \"$actual_size\" != \"{expected}\" ]; then",
                        f"      printf '%s actual_size=%s\\n' {q_size_error} \"$actual_size\" >> {shlex.quote(MODELS_DONE_FLAG + '.fail')}",
                        "    else",
                        f"      mv -f {q_part} {q_dest}",
                        "    fi",
                    ]
                )
            else:
                lines.append(f"    mv -f {q_part} {q_dest}")
            lines.extend(["  fi", "fi"])
        lines.extend(
            [
                f"if [ -s {shlex.quote(MODELS_DONE_FLAG + '.fail')} ]; then exit 1; fi",
                f"date > {shlex.quote(MODELS_DONE_FLAG)}",
            ]
        )
        script = "\n".join(lines) + "\n"

        ssh = None
        try:
            ssh = self._ssh_connect(host, port, private_key_path)
            sftp = ssh.open_sftp()
            with sftp.open("/tmp/soya_download.sh", "w") as fh:
                fh.write(script)
            # setsid+리다이렉트로 SSH 채널 종료와 프로세스 생명주기를 분리한다.
            _stdin, launch_stdout, launch_stderr = ssh.exec_command(
                "chmod +x /tmp/soya_download.sh && "
                "setsid nohup /tmp/soya_download.sh "
                "> /tmp/soya_download.log 2>&1 < /dev/null &"
            )
            launch_code = launch_stdout.channel.recv_exit_status()
            if launch_code != 0:
                launch_error = launch_stderr.read().decode("utf-8", "replace")[-1000:]
                print(
                    "[VAST][DOWNLOAD][ERROR] 다운로드 프로세스 시작 실패: "
                    f"exit={launch_code}, stderr={launch_error}"
                )
                raise VastApiError(
                    f"원격 모델 다운로드 프로세스 시작 실패: exit={launch_code}"
                )
            # 시간 제한 없이 다운로드 완료를 기다린다. 비용 상한은 watchdog이 담당.
            download_paths = [
                path
                for item in downloads
                for path in (
                    f"{COMFY_ROOT_REMOTE}/models/{item['key']}",
                    f"{COMFY_ROOT_REMOTE}/models/{item['key']}.part",
                )
            ]
            quoted_paths = " ".join(shlex.quote(path) for path in download_paths)
            last_downloaded_bytes = -1
            while True:
                self._check_cancelled()
                _stdin, stdout, stderr = ssh.exec_command(
                    f"if [ -s {MODELS_DONE_FLAG}.fail ]; then "
                    f"echo __FAIL__; cat {MODELS_DONE_FLAG}.fail; "
                    f"elif [ -f {MODELS_DONE_FLAG} ]; then echo __DONE__; "
                    "elif pgrep -f '[s]oya_download.sh' >/dev/null; then "
                    f"echo __RUNNING__; total=0; for f in {quoted_paths}; do "
                    "n=$(stat -c%s \"$f\" 2>/dev/null || echo 0); total=$((total+n)); "
                    "done; echo __BYTES__:$total; "
                    "tail -c 400 /tmp/soya_download.log 2>/dev/null | tr '\\r' '\\n' | tail -n 3; "
                    "else echo __STOPPED__; tail -n 30 /tmp/soya_download.log 2>/dev/null; fi"
                )
                out = stdout.read().decode("utf-8", "replace")
                err = stderr.read().decode("utf-8", "replace").strip()
                if err:
                    print(f"[VAST][DOWNLOAD] 상태 조회 stderr: {err[-1000:]}")
                if "__FAIL__" in out:
                    failed = [ln for ln in out.splitlines() if ln.startswith("FAIL")]
                    self._set_step("download", "error", f"실패: {failed}")
                    raise VastApiError(f"원격 모델 다운로드 실패: {failed}")
                if "__DONE__" in out:
                    self._update_actual_transfer_progress(
                        "download", expected_total, status="done"
                    )
                    self._set_step("download", "done", f"{len(downloads)}개 완료")
                    return
                if "__STOPPED__" in out:
                    detail = out.split("__STOPPED__", 1)[1].strip()[-1500:]
                    print(
                        "[VAST][DOWNLOAD][ERROR] 완료 표시 없이 다운로드 프로세스 종료: "
                        f"{detail}"
                    )
                    self._set_step("download", "error", "프로세스 비정상 종료")
                    raise VastApiError(
                        "원격 모델 다운로드 프로세스가 완료 표시 없이 종료되었습니다: "
                        f"{detail[-500:]}"
                    )
                for line in out.splitlines():
                    if line.startswith("__BYTES__:"):
                        try:
                            downloaded_bytes = int(line.split(":", 1)[1])
                        except ValueError:
                            print(
                                "[VAST][DOWNLOAD][ERROR] 다운로드 바이트 해석 실패: "
                                f"line={line!r}"
                            )
                            traceback.print_exc()
                            continue
                        self._update_actual_transfer_progress(
                            "download", downloaded_bytes, status="running"
                        )
                        if downloaded_bytes != last_downloaded_bytes:
                            last_downloaded_bytes = downloaded_bytes
                            detail = f"{downloaded_bytes / 1024**3:.2f}GB"
                            if expected_total > 0:
                                detail += f"/{expected_total / 1024**3:.2f}GB"
                            self._set_step("download", "running", detail)
                visible_tail = [
                    line.strip()
                    for line in out.splitlines()
                    if line.strip() and not line.startswith("__")
                ]
                if visible_tail:
                    self._event("remote", "download: " + " | ".join(visible_tail[-3:])[-1000:])
                self._wait_sync(10)
        except LaunchCancelled:
            raise
        except Exception as exc:
            print(
                "[VAST][DOWNLOAD][ERROR] 실제 다운로드 경로 실패: "
                f"host={host}, port={port}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            self._mark_actual_transfer_error("download", exc)
            raise
        finally:
            if ssh is not None:
                ssh.close()

    async def _start_comfy_and_wait(
        self, host: str, port: int, private_key_path: str, comfy_url: str
    ) -> None:
        import time

        if not comfy_url:
            print(
                "[VAST][COMFY][ERROR] SSH 로컬 터널 URL이 없어 ComfyUI 상태를 확인할 수 "
                f"없습니다: ssh={host}:{port}"
            )
            raise VastApiError(
                "ComfyUI SSH 로컬 터널을 만들지 못했습니다. "
                "Vast SSH 상태와 로컬 터널 로그를 확인하세요."
            )
        def touch_ready() -> None:
            self._check_cancelled()
            ssh = self._ssh_connect(host, port, private_key_path)
            try:
                ssh.exec_command(f"touch {READY_FLAG}")
            finally:
                ssh.close()

        def mark_build_complete() -> None:
            self._check_cancelled()
            ssh = self._ssh_connect(host, port, private_key_path)
            try:
                _stdin, stdout, stderr = ssh.exec_command(f"touch {BUILD_COMPLETE_FLAG}")
                code = stdout.channel.recv_exit_status()
                if code != 0:
                    error_text = stderr.read().decode("utf-8", "replace")[-500:]
                    print(
                        "[VAST][COMFY][ERROR] 빌드 완료 플래그 기록 실패: "
                        f"exit={code}, stderr={error_text}"
                    )
                    raise VastApiError(
                        f"컨테이너 빌드 완료 플래그 기록 실패: exit={code}"
                    )
            finally:
                ssh.close()

        await asyncio.to_thread(touch_ready)
        self._event("remote", f"{READY_FLAG} 생성 — ComfyUI 시작 요청")
        # 시간 제한 없이 ComfyUI 기동을 기다린다. 비용 상한은 watchdog이 담당.
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=10)
        ) as session:
            last_error = ""
            last_log_at = 0.0
            while True:
                self._check_cancelled()
                try:
                    async with session.get(f"{comfy_url}/system_stats") as resp:
                        if resp.status == 200:
                            self._event("health", f"ComfyUI health HTTP 200: {comfy_url}")
                            await asyncio.to_thread(mark_build_complete)
                            return
                        last_error = f"HTTP {resp.status}"
                except aiohttp.ClientError as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                now = time.time()
                if now - last_log_at >= 60:
                    print(
                        "[VAST][COMFY] 기동 대기 중: "
                        f"url={comfy_url}, last={last_error or '(응답 없음)'}"
                    )
                    self._event(
                        "health",
                        f"ComfyUI 기동 대기: {comfy_url}, "
                        f"last={last_error or '(응답 없음)'}",
                    )
                    last_log_at = now
                await asyncio.sleep(5)

    # ── 상태/제어 ───────────────────────────────────────────

    def launch_status(self) -> dict[str, Any]:
        result = dict(self.launch)
        result["lora_cleanup"] = self.lora_cleanup_status()
        result["steps"] = [dict(step) for step in self.launch.get("steps") or []]
        result["events"] = [dict(event) for event in self.launch.get("events") or []]
        result["status_history"] = [
            dict(item) for item in self.launch.get("status_history") or []
        ]
        image_pull = dict(self.launch.get("image_pull") or {})
        image_pull["pending_layers"] = [
            dict(layer) for layer in image_pull.get("pending_layers") or []
        ]
        image_pull.pop("_signature", None)
        result["image_pull"] = image_pull
        preflight = dict(self.launch.get("preflight") or empty_preflight_state())
        preflight["tests"] = [
            dict(item) for item in preflight.get("tests") or [] if isinstance(item, dict)
        ]
        preflight["estimate"] = dict(preflight.get("estimate") or {})
        result["preflight"] = preflight
        now = time.time()
        contract_at = float(self.launch.get("contract_started_at_epoch") or 0.0)
        elapsed = max(0.0, now - contract_at) if contract_at else 0.0
        hourly = float(self.launch.get("hourly_price_usd") or 0.0)
        result["elapsed_seconds"] = int(elapsed)
        result["estimated_cost_usd"] = round(
            hourly * elapsed / 3600 if hourly > 0 else 0.0, 6
        )
        last_progress = float(self.launch.get("last_progress_at_epoch") or 0.0)
        stale_seconds = max(0.0, now - last_progress) if last_progress else 0.0
        result["progress_stale_seconds"] = int(stale_seconds)
        active_build = result.get("state") in {"creating", "preparing", "recovered"}
        active_build = active_build and not bool(result.get("recovered_was_ready"))
        pull_last_observed = float(
            image_pull.get("last_observed_progress_at_epoch") or contract_at or 0.0
        )
        pull_stale_seconds = (
            max(0.0, now - pull_last_observed) if pull_last_observed else 0.0
        )
        pull_active = active_build and str(result.get("instance_status") or "").lower() == "loading"
        pull_unobserved = bool(
            pull_active and pull_stale_seconds >= NO_PROGRESS_WARNING_SECONDS
        )
        image_pull["activity_stale_seconds"] = int(pull_stale_seconds)
        image_pull["activity_unobserved"] = pull_unobserved
        if image_pull.get("complete"):
            image_pull["activity_state"] = "complete"
        elif image_pull.get("error") and not image_pull.get("available"):
            image_pull["activity_state"] = "unavailable"
        elif pull_unobserved:
            image_pull["activity_state"] = "unobserved"
        elif image_pull.get("available"):
            image_pull["activity_state"] = "observed"
        else:
            image_pull["activity_state"] = "waiting"

        general_unobserved = bool(
            active_build
            and not pull_active
            and stale_seconds >= NO_PROGRESS_WARNING_SECONDS
        )
        result["activity_unobserved"] = pull_unobserved or general_unobserved
        result["activity_unobserved_reason"] = (
            f"관찰 가능한 진행 신호가 {int(pull_stale_seconds)}초 동안 없습니다. "
            "Vast가 현재 레이어의 수신 바이트를 제공하지 않아 다운로드 중인지 "
            "정지했는지는 판별할 수 없습니다."
            if pull_unobserved
            else (
                f"관찰 가능한 진행 신호가 {int(stale_seconds)}초 동안 없습니다. "
                "현재 단계의 상세 상태를 확인하세요."
                if general_unobserved
                else ""
            )
        )
        # 과거 API 필드는 호환을 위해 남기되 관측 공백을 실제 정지로 단정하지 않는다.
        result["stuck"] = False
        result["stuck_reason"] = ""
        deadlines: list[tuple[str, float]] = []
        if active_build and contract_at and hourly > 0:
            deadlines.append(
                (
                    "예상 빌드비 상한",
                    contract_at + (MAX_BUILD_COST_USD / hourly * 3600),
                )
            )
        if deadlines:
            deadline_name, deadline_at = min(deadlines, key=lambda item: item[1])
            result["auto_destroy_deadline"] = datetime.fromtimestamp(
                deadline_at, timezone.utc
            ).isoformat()
            result["auto_destroy_remaining_seconds"] = max(
                0, int(deadline_at - now)
            )
            result["auto_destroy_limit_name"] = deadline_name
        else:
            result["auto_destroy_deadline"] = ""
            result["auto_destroy_remaining_seconds"] = None
            result["auto_destroy_limit_name"] = ""
        try:
            launch_machine_id = int(result.get("machine_id") or 0)
        except (TypeError, ValueError, OverflowError):
            launch_machine_id = 0
        if launch_machine_id > 0:
            try:
                result["favorite"] = (
                    launch_machine_id in self.favorites.machine_ids()
                )
            except Exception as exc:
                print(
                    "[VAST_FAVORITE][ERROR] launch 상태 즐겨찾기 판별 실패: "
                    f"machine_id={launch_machine_id}, "
                    f"error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()
                result["favorite"] = None
        else:
            result["favorite"] = None
        return result

    async def instances(self) -> dict[str, Any]:
        client = self._client_or_raise()
        rows = await client.list_instances()
        favorite_ids = self.favorites.machine_ids()
        return {
            "ok": True,
            "instances": [
                {
                    "id": i.get("id"),
                    "machine_id": i.get("machine_id"),
                    "host_id": i.get("host_id"),
                    "favorite": int(i.get("machine_id") or 0) in favorite_ids,
                    "label": i.get("label"),
                    "actual_status": i.get("actual_status"),
                    "gpu_name": i.get("gpu_name"),
                    "dph_total": float(i.get("dph_total") or 0),
                    "cur_state": i.get("cur_state"),
                    "status_msg": i.get("status_msg"),
                    "start_date": i.get("start_date"),
                }
                for i in rows
            ],
        }

    async def favorite_instance(self, instance_id: int) -> dict[str, Any]:
        target = int(instance_id)
        if target <= 0:
            print(
                "[VAST_FAVORITE][ERROR] 즐겨찾기에 등록할 인스턴스 ID 오류: "
                f"value={instance_id!r}"
            )
            raise ValueError("즐겨찾기에 등록할 Vast 인스턴스 ID가 올바르지 않습니다.")
        async with self._favorite_lock:
            rows = await self._client_or_raise().list_instances()
            instance = next(
                (row for row in rows if int(row.get("id") or 0) == target),
                None,
            )
            if instance is None:
                print(
                    "[VAST_FAVORITE][ERROR] 즐겨찾기 대상 인스턴스를 찾지 못함: "
                    f"instance_id={target}, visible_ids="
                    f"{[int(row.get('id') or 0) for row in rows]}"
                )
                raise ValueError(f"Vast 인스턴스 #{target}를 찾을 수 없습니다.")
            result = await asyncio.to_thread(self.favorites.add_instance, instance)
            return {
                "ok": True,
                **result,
                "favorites": self.favorites.load()["machines"],
            }

    async def remove_favorite(self, machine_id: int) -> dict[str, Any]:
        async with self._favorite_lock:
            result = await asyncio.to_thread(self.favorites.remove, int(machine_id))
            return {
                "ok": True,
                **result,
                "favorites": self.favorites.load()["machines"],
            }

    def favorite_status(self) -> dict[str, Any]:
        payload = self.favorites.load()
        return {"ok": True, "favorites": payload["machines"]}

    async def destroy(
        self,
        instance_id: int | None = None,
        *,
        reason: str = "사용자 즉시 파괴 요청",
        automatic: bool = False,
    ) -> dict[str, Any]:
        async with self._destroy_lock:
            client = self._client_or_raise()
            target = int(instance_id or self.launch.get("instance_id") or 0)
            if not target:
                print("[VAST_DESTROY][ERROR] 파괴할 인스턴스 ID가 없습니다.")
                raise VastApiError("파괴할 인스턴스 ID가 없습니다.")
            owns_current = int(self.launch.get("instance_id") or 0) == target
            if owns_current:
                launch_id = str(self.launch.get("launch_id") or "")
                cancel_event = self._cancel_events.get(launch_id)
                if cancel_event is not None:
                    cancel_event.set()
                self.launch["state"] = "destroying"
                self.launch["destroy_reason"] = reason
                self.launch["destroy_automatic"] = bool(automatic)
                self.launch["protection_state"] = "destroying"
                self.launch["protection_reason"] = reason
                self._event(
                    "destroy",
                    f"#{target} {'자동' if automatic else '사용자'} 파괴 시작 — {reason}",
                )
                self._close_comfy_tunnel()
                self._active_ssh_endpoint = None
                self._notify_availability_changed()
                launch_task = self._launch_task
                if (
                    launch_task is not None
                    and not launch_task.done()
                    and launch_task is not asyncio.current_task()
                ):
                    launch_task.cancel()
                recovery_task = self._recovery_task
                if (
                    recovery_task is not None
                    and not recovery_task.done()
                    and recovery_task is not asyncio.current_task()
                ):
                    recovery_task.cancel()

            verified = False
            last_error: Exception | None = None
            for attempt in range(1, 4):
                try:
                    if owns_current:
                        self._event(
                            "destroy", f"#{target} Vast DELETE 요청 {attempt}/3"
                        )
                    else:
                        print(f"[VAST_DESTROY] #{target} DELETE 요청 {attempt}/3")
                    await client.destroy_instance(target)
                    last_error = None
                except Exception as exc:
                    last_error = exc
                    print(
                        "[VAST_DESTROY][ERROR] DELETE 요청 실패: "
                        f"instance={target}, attempt={attempt}/3, "
                        f"error={type(exc).__name__}: {exc}"
                    )
                    traceback.print_exc()

                for verify_attempt in range(1, 5):
                    try:
                        rows = await client.list_instances()
                        still_exists = any(
                            int(row.get("id") or 0) == target for row in rows
                        )
                        if owns_current:
                            self._event(
                                "verify",
                                f"#{target} 소멸 확인 {verify_attempt}/4 — "
                                f"{'아직 존재' if still_exists else '목록에서 제거됨'}",
                            )
                        if not still_exists:
                            verified = True
                            break
                    except Exception as exc:
                        last_error = exc
                        print(
                            "[VAST_DESTROY][ERROR] 소멸 확인 조회 실패: "
                            f"instance={target}, verify={verify_attempt}/4, "
                            f"error={type(exc).__name__}: {exc}"
                        )
                        traceback.print_exc()
                    if verify_attempt < 4:
                        await asyncio.sleep(1)
                if verified:
                    break
                if attempt < 3:
                    await asyncio.sleep(2)

            if not verified:
                message = (
                    f"Vast 인스턴스 #{target} 파괴를 확인하지 못했습니다. "
                    "과금이 계속될 수 있으므로 UI에서 재시도하거나 Vast 콘솔을 확인하세요."
                )
                if last_error is not None:
                    message += f" 마지막 오류: {type(last_error).__name__}: {last_error}"
                print(f"[VAST_DESTROY][CRITICAL] {message}")
                if owns_current:
                    self.launch["state"] = "destroy_failed"
                    self.launch["error"] = message
                    self.launch["protection_state"] = "critical"
                    self.launch["protection_reason"] = message
                    self._event("critical", message)
                    self._persist_guard_state()
                raise VastApiError(message)

            if owns_current and int(self.launch.get("instance_id") or 0) == target:
                self._event("destroy", f"#{target} 소멸 확인 완료 — 과금 차단")
                self.launch["state"] = "destroyed"
                self.launch["destroyed_instance_id"] = target
                self.launch["instance_id"] = None
                self.launch["comfy_base_url"] = ""
                self.launch["current_step"] = ""
                self.launch["protection_state"] = "complete"
                self.launch["protection_reason"] = reason
                self.launch["updated_at"] = self._utc_now()
                self._persist_guard_state()
                await asyncio.to_thread(
                    self._discard_lora_delete_outbox_for_instance_sync,
                    target,
                )
                watchdog_task = self._watchdog_task
                if (
                    watchdog_task is not None
                    and not watchdog_task.done()
                    and watchdog_task is not asyncio.current_task()
                ):
                    watchdog_task.cancel()
            self._instance_status_cache.pop(target, None)
            _log(f"인스턴스 파괴 및 소멸 확인 완료: {target}")
            return {
                "ok": True,
                "destroyed": target,
                "verified": True,
                "launch": self.launch_status() if owns_current else None,
            }

    # ── custom node 설치 (Modal image_install 메커니즘 그대로) ──

    def prepare_install_payload(self) -> dict[str, Any]:
        """Modal이 이미지 빌드에 쓰는 재료를 그대로 준비한다.

        - install_manifest.json + image_install.py → 인스턴스 /opt/soya/ 로 업로드
        - 공개 노드: manifest의 CDN 아카이브(git ref + sha256 고정)에서 설치
        - 로컬 soya 노드: sftp로 /opt/soya/local_custom_nodes/ 에 전송 후
          image_install.py가 bundled_path로 복사 (Modal과 동일한 env 계약)
        """
        from modal_backend.custom_nodes import (
            deploy_custom_nodes_json,
            inventory_custom_nodes,
        )

        inventory = inventory_custom_nodes(self.project_root)
        env_json = deploy_custom_nodes_json(inventory)
        local_nodes: list[dict[str, Any]] = []
        for node in inventory.get("build_nodes") or []:
            if str(node.get("source_type")) != "local":
                continue
            local_nodes.append(
                {
                    "name": str(node.get("name") or ""),
                    "source_path": str(node.get("source_path") or ""),
                    "copy_rule": str(node.get("copy_rule") or ""),
                }
            )
        manifest_path = (
            self.project_root / "comfy_installer" / "resources" / "install_manifest.json"
        )
        script_path = self.project_root / "modal_backend" / "image_install.py"
        for path, label in ((manifest_path, "install_manifest"), (script_path, "image_install")):
            if not path.is_file():
                print(f"[VAST] {label} 파일 없음: {path}")
                raise FileNotFoundError(f"Vast 노드 설치에 필요한 파일이 없습니다: {path}")
        return {
            "manifest_bytes": manifest_path.read_bytes(),
            "script_bytes": script_path.read_bytes(),
            "env_json": env_json,
            "local_nodes": local_nodes,
        }

    _NODE_IGNORE_DIRS = {"__pycache__", ".git", ".mypy_cache", ".pytest_cache", ".venv", "venv", "node_modules", "runtime"}
    _NODE_IGNORE_EXT = {".pyc", ".pyo", ".dll", ".pyd", ".whl", ".safetensors", ".ckpt", ".pt", ".bin", ".onnx", ".gguf", ".exe"}

    def _local_node_upload_files(self, src: Path, copy_rule: str = "") -> list[tuple[Path, str]]:
        """로컬 노드에서 업로드할 (파일, 상대 경로) 목록.

        git_worktree 노드는 Modal 업로드와 같은 선택 규칙(.gitignore 제외)을 쓴다.
        그 외 노드나 Git 목록을 쓸 수 없을 때는 기존 Vast 제외 규칙을 쓴다.
        """
        from modal_backend.custom_nodes import _local_copy_selection

        selected, warnings = _local_copy_selection(src, copy_rule)
        for warning in warnings:
            print(f"[VAST] 로컬 노드 {src.name}: {warning}")
        if selected is not None:
            return [
                (src / relative, Path(relative).as_posix())
                for relative in sorted(selected)
            ]
        files: list[tuple[Path, str]] = []
        for file in sorted(src.rglob("*")):
            self._check_cancelled()
            if not file.is_file():
                continue
            rel = file.relative_to(src)
            if any(part in self._NODE_IGNORE_DIRS for part in rel.parts[:-1]):
                continue
            if file.suffix.lower() in self._NODE_IGNORE_EXT or file.stat().st_size > 100 * 1024 * 1024:
                continue
            files.append((file, rel.as_posix()))
        return files

    def _upload_local_nodes(self, sftp, ssh, payload: dict[str, Any]) -> None:
        """로컬 soya 노드를 코드만 골라 sftp 업로드한다.

        runtime/(Windows venv·아티팩트)는 Linux에서 재구성되므로 제외한다.
        """
        self._set_step("nodes", "running", f"로컬 노드 {len(payload['local_nodes'])}개")
        ssh.exec_command("mkdir -p /opt/soya/local_custom_nodes")
        total = 0
        for node in payload["local_nodes"]:
            self._check_cancelled()
            src = Path(node["source_path"])
            if not src.is_dir():
                print(f"[VAST] 로컬 노드 원본 없음(건너뜀): {node['name']} -> {src}")
                raise FileNotFoundError(f"로컬 custom node 폴더가 없습니다: {src}")
            count = 0
            for file, rel in self._local_node_upload_files(src, str(node.get("copy_rule") or "")):
                self._check_cancelled()
                remote = f"/opt/soya/local_custom_nodes/{node['name']}/{rel}"
                ssh.exec_command(f'mkdir -p "$(dirname "{remote}")"')
                sftp.put(str(file), remote)
                count += 1
                total += 1
            self._set_step("nodes", "running", f"{node['name']} {count}파일")
        self._set_step("nodes", "done", f"총 {total}파일 전송")

    def _run_image_install(self, ssh, payload: dict[str, Any]) -> None:
        """/opt/soya/image_install.py 실행 (Modal 이미지 빌드 단계 재현)."""
        self._set_step("nodes_install", "running", "공개 노드 CDN 설치 + pip")
        ssh.exec_command("mkdir -p /opt/soya")
        sftp = ssh.open_sftp()
        with sftp.open("/opt/soya/install_manifest.json", "w") as fh:
            fh.write(payload["manifest_bytes"].decode("utf-8"))
        with sftp.open("/opt/soya/image_install.py", "w") as fh:
            fh.write(payload["script_bytes"].decode("utf-8"))
        with sftp.open("/opt/soya/extra_nodes.json", "w") as fh:
            fh.write(payload["env_json"])
        stdin, stdout, stderr = ssh.exec_command(
            'SOYA_MODAL_IMAGE_CUSTOM_NODES="$(cat /opt/soya/extra_nodes.json)" '
            "python /opt/soya/image_install.py"
        )
        channel = stdout.channel
        stderr_chunks: list[str] = []
        if all(
            hasattr(channel, name)
            for name in (
                "exit_status_ready",
                "recv_ready",
                "recv",
                "recv_stderr_ready",
                "recv_stderr",
            )
        ):
            while not channel.exit_status_ready():
                self._check_cancelled()
                emitted = False
                while channel.recv_ready():
                    emitted = True
                    text = channel.recv(65536).decode("utf-8", "replace")
                    for line in text.replace("\r", "\n").splitlines():
                        if line.strip():
                            self._event("remote", f"image_install: {line.strip()[-1500:]}")
                while channel.recv_stderr_ready():
                    emitted = True
                    text = channel.recv_stderr(65536).decode("utf-8", "replace")
                    stderr_chunks.append(text)
                    for line in text.replace("\r", "\n").splitlines():
                        if line.strip():
                            self._event("remote-error", f"image_install: {line.strip()[-1500:]}")
                if not emitted:
                    self._wait_sync(0.25)
        code = channel.recv_exit_status()
        remaining_out = stdout.read().decode("utf-8", "replace")
        remaining_err = stderr.read().decode("utf-8", "replace")
        for line in remaining_out.replace("\r", "\n").splitlines():
            if line.strip():
                self._event("remote", f"image_install: {line.strip()[-1500:]}")
        if remaining_err:
            stderr_chunks.append(remaining_err)
        err_text = "".join(stderr_chunks)[-2000:]
        if code != 0:
            print(f"[VAST] image_install 실패: exit={code} stderr={err_text[-800:]}")
            raise VastApiError(f"custom node 설치 실패(원격): exit={code} {err_text[-400:]}")
        self._set_step("nodes_install", "done", "노드 설치 완료")

    # ── 원격 ComfyUI 실행 ───────────────────────────────────

    def _require_ready(self) -> str:
        base = str(self.launch.get("comfy_base_url") or "")
        if self.launch.get("state") != "ready" or not base:
            raise VastApiError(
                "Vast 인스턴스가 준비되지 않았습니다. 먼저 생성 마법사를 완료하세요."
            )
        return base

    def _require_ssh_endpoint(self) -> tuple[str, int, str]:
        self._require_ready()
        endpoint = self._active_ssh_endpoint
        if endpoint is None:
            print("[VAST:WORKFLOW][ERROR] 준비된 SSH 연결 정보가 없습니다.")
            raise VastApiError(
                "Vast SSH 연결 정보가 없습니다. 인스턴스를 다시 준비해 주세요."
            )
        return endpoint

    @staticmethod
    def _safe_remote_relative(raw: str, label: str) -> str:
        original = str(raw or "").strip().replace("\\", "/")
        if original.startswith("/"):
            print(
                "[VAST:WORKFLOW][ERROR] 절대 원격 경로 거부: "
                f"label={label}, value={raw!r}"
            )
            raise ValueError(f"{label} 경로는 상대 경로여야 합니다: {raw!r}")
        value = original.strip("/")
        parts = tuple(part for part in value.split("/") if part)
        if (
            not parts
            or any(part in {".", ".."} for part in parts)
            or ":" in parts[0]
        ):
            print(
                "[VAST:WORKFLOW][ERROR] 안전하지 않은 원격 상대 경로: "
                f"label={label}, value={raw!r}"
            )
            raise ValueError(f"안전하지 않은 {label} 상대 경로입니다: {raw!r}")
        return "/".join(parts)

    @staticmethod
    def _sftp_mkdirs(sftp: Any, remote_dir: str) -> None:
        current = "/"
        for part in remote_dir.strip("/").split("/"):
            if not part:
                continue
            current = posixpath.join(current, part)
            try:
                sftp.stat(current)
            except OSError:
                sftp.mkdir(current)

    def _upload_workflow_inputs_sync(
        self,
        workflow: dict[str, Any],
        input_paths: list[str] | tuple[str, ...] | None,
    ) -> list[dict[str, Any]]:
        from modal_backend.workflow_assets import (
            resolve_explicit_input_files,
            resolve_input_files,
        )

        config = self._get_config()
        automatic = resolve_input_files(workflow, config)
        explicit = (
            resolve_explicit_input_files(input_paths, config)
            if input_paths
            else []
        )
        merged = {
            str(item["remote_name"]): dict(item)
            for item in [*automatic, *explicit]
        }
        if not merged:
            return []
        host, port, private_key_path = self._require_ssh_endpoint()
        ssh = self._ssh_connect(host, port, private_key_path)
        uploaded: list[dict[str, Any]] = []
        try:
            sftp = ssh.open_sftp()
            try:
                for raw_remote_name, item in merged.items():
                    remote_name = self._safe_remote_relative(
                        raw_remote_name, "Comfy input"
                    )
                    source = Path(str(item.get("source_path") or "")).resolve()
                    if not source.is_file():
                        print(
                            "[VAST:WORKFLOW][ERROR] 업로드 입력 파일 없음: "
                            f"source={source}, remote={remote_name!r}"
                        )
                        raise FileNotFoundError(
                            f"Vast에 전송할 입력 파일이 없습니다: {source}"
                        )
                    remote_path = posixpath.join(COMFY_INPUT_REMOTE, remote_name)
                    self._sftp_mkdirs(sftp, posixpath.dirname(remote_path))
                    temp_path = f"{remote_path}.soya-{uuid.uuid4().hex}.tmp"
                    try:
                        sftp.put(str(source), temp_path)
                        if callable(getattr(sftp, "posix_rename", None)):
                            sftp.posix_rename(temp_path, remote_path)
                        else:
                            try:
                                sftp.remove(remote_path)
                            except OSError:
                                pass
                            sftp.rename(temp_path, remote_path)
                    except Exception:
                        try:
                            sftp.remove(temp_path)
                        except Exception as cleanup_exc:
                            print(
                                "[VAST:WORKFLOW][ERROR] 입력 임시 파일 정리 실패: "
                                f"remote={temp_path}, error={type(cleanup_exc).__name__}: "
                                f"{cleanup_exc}"
                            )
                            traceback.print_exc()
                        raise
                    uploaded.append(
                        {
                            "source_path": str(source),
                            "remote_name": remote_name,
                            "size": source.stat().st_size,
                        }
                    )
            finally:
                sftp.close()
        finally:
            ssh.close()
        return uploaded

    @staticmethod
    def _walk_sftp_files(
        sftp: Any, remote_root: str, *, relative_to: str | None = None
    ) -> dict[str, tuple[int, int]]:
        base = relative_to or COMFY_LORA_OUTPUT_REMOTE
        files: dict[str, tuple[int, int]] = {}

        def visit(current: str) -> None:
            try:
                entries = sftp.listdir_attr(current)
            except FileNotFoundError:
                return
            except OSError as exc:
                # Paramiko 서버 구현에 따라 ENOENT가 일반 OSError로 전달된다.
                try:
                    sftp.stat(current)
                except OSError:
                    return
                print(
                    "[VAST:WORKFLOW][ERROR] 원격 결과 폴더 조회 실패: "
                    f"path={current}, error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()
                raise
            for entry in entries:
                remote_path = posixpath.join(current, entry.filename)
                if stat.S_ISDIR(entry.st_mode):
                    visit(remote_path)
                elif stat.S_ISREG(entry.st_mode):
                    relative = posixpath.relpath(remote_path, base)
                    files[relative] = (
                        int(getattr(entry, "st_mtime", 0) or 0),
                        int(getattr(entry, "st_size", 0) or 0),
                    )

        visit(remote_root)
        return files

    def _snapshot_lora_artifacts_sync(
        self,
        artifact_prefixes: list[str] | tuple[str, ...] | None,
    ) -> dict[str, tuple[int, int]]:
        prefixes = [
            self._safe_remote_relative(prefix, "LoRA 결과 prefix")
            for prefix in (artifact_prefixes or [])
        ]
        if not prefixes:
            return {}
        host, port, private_key_path = self._require_ssh_endpoint()
        ssh = self._ssh_connect(host, port, private_key_path)
        try:
            sftp = ssh.open_sftp()
            try:
                snapshot: dict[str, tuple[int, int]] = {}
                for prefix in prefixes:
                    snapshot.update(
                        self._walk_sftp_files(
                            sftp,
                            posixpath.join(COMFY_LORA_OUTPUT_REMOTE, prefix),
                        )
                    )
                return snapshot
            finally:
                sftp.close()
        finally:
            ssh.close()

    def _collect_lora_artifacts_sync(
        self,
        artifact_prefixes: list[str] | tuple[str, ...] | None,
        before: dict[str, tuple[int, int]],
    ) -> list[dict[str, Any]]:
        after = self._snapshot_lora_artifacts_sync(artifact_prefixes)
        artifacts = []
        for relative, metadata in sorted(after.items()):
            if before.get(relative) == metadata:
                continue
            artifacts.append(
                {
                    "relative_path": relative,
                    "remote_path": posixpath.join(
                        COMFY_LORA_OUTPUT_REMOTE, relative
                    ),
                    "size": metadata[1],
                    "mtime": metadata[0],
                }
            )
        return artifacts

    @staticmethod
    def _history_text_outputs(
        workflow: dict[str, Any], outputs: dict[str, Any]
    ) -> list[dict[str, str]]:
        result: list[dict[str, str]] = []

        def strings(value: Any):
            if isinstance(value, str):
                if value.strip():
                    yield value
            elif isinstance(value, dict):
                for key, child in value.items():
                    if str(key) not in {"images", "videos", "gifs"}:
                        yield from strings(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    yield from strings(child)

        for node_id, output in outputs.items():
            if not isinstance(output, dict):
                continue
            node = workflow.get(str(node_id)) or {}
            title = str((node.get("_meta") or {}).get("title") or "")
            for text in strings(output):
                result.append(
                    {"node_id": str(node_id), "node_title": title, "text": text}
                )
        return result

    async def convert_workflow(self, workflow: dict[str, Any]) -> dict[str, Any]:
        base = self._require_ready()
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=120)
            ) as session:
                async with session.post(
                    f"{base}/workflow/convert", json=workflow
                ) as response:
                    text = await response.text()
                    if response.status != 200:
                        print(
                            "[VAST:WORKFLOW][ERROR] 워크플로우 변환 실패: "
                            f"http={response.status}, body={text[:500]}"
                        )
                        raise VastApiError(
                            f"Vast 워크플로우 변환 실패: HTTP {response.status}"
                        )
                    parsed = json.loads(text)
                    if not isinstance(parsed, dict) or not parsed:
                        raise VastApiError("Vast 워크플로우 변환 결과가 비어 있습니다.")
                    return parsed
        except Exception as exc:
            print(
                "[VAST:WORKFLOW][ERROR] 워크플로우 변환 예외: "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            raise

    async def run_workflow(
        self,
        workflow_api: dict[str, Any],
        *,
        timeout_seconds: int = 3_300,
        input_paths: list[str] | tuple[str, ...] | None = None,
        artifact_prefixes: list[str] | tuple[str, ...] | None = None,
        require_images: bool = True,
        video_job_id: str | None = None,
        progress_callback: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        """입력 동기화부터 결과 다운로드까지 Vast ComfyUI 작업 하나를 실행한다."""
        if not isinstance(workflow_api, dict) or not workflow_api:
            print(f"[VAST:WORKFLOW][ERROR] 비어 있는 워크플로우: {workflow_api!r}")
            raise ValueError("Vast에 실행할 워크플로우가 비어 있습니다.")
        base = self._require_ready()
        timeout_seconds = max(30, min(int(timeout_seconds), 3_300))
        async with self._workflow_lock:
            try:
                uploaded = await asyncio.to_thread(
                    self._upload_workflow_inputs_sync,
                    workflow_api,
                    input_paths,
                )
                before = await asyncio.to_thread(
                    self._snapshot_lora_artifacts_sync,
                    artifact_prefixes,
                )
                client_id = f"vast_{uuid.uuid4().hex}"
                ws_base = base.replace("http://", "ws://", 1).replace(
                    "https://", "wss://", 1
                )
                prompt_id = ""
                completed = False
                async with aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=timeout_seconds + 60)
                ) as session:
                    async with session.ws_connect(
                        f"{ws_base}/ws?clientId={client_id}", heartbeat=30
                    ) as ws:
                        async with session.post(
                            f"{base}/prompt",
                            json={"prompt": workflow_api, "client_id": client_id},
                        ) as response:
                            text = await response.text()
                            if response.status != 200:
                                print(
                                    "[VAST:WORKFLOW][ERROR] 프롬프트 전송 실패: "
                                    f"http={response.status}, body={text[:500]}"
                                )
                                raise VastApiError(
                                    "Vast ComfyUI 프롬프트 전송 실패: "
                                    f"HTTP {response.status} {text[:200]}"
                                )
                            payload = json.loads(text)
                            prompt_id = str(payload.get("prompt_id") or "")
                            if not prompt_id:
                                raise VastApiError(
                                    f"Vast ComfyUI 프롬프트 ID 없음: {text[:200]}"
                                )

                        deadline = time.monotonic() + timeout_seconds
                        while time.monotonic() < deadline:
                            remaining = max(0.1, deadline - time.monotonic())
                            try:
                                message = await asyncio.wait_for(
                                    ws.receive(), timeout=min(30.0, remaining)
                                )
                            except asyncio.TimeoutError:
                                continue
                            if message.type == aiohttp.WSMsgType.TEXT:
                                event = json.loads(message.data)
                                event_type = str(event.get("type") or "")
                                data = event.get("data") or {}
                                event_prompt = str(data.get("prompt_id") or "")
                                if event_prompt and event_prompt != prompt_id:
                                    continue
                                if event_type == "execution_error":
                                    print(
                                        "[VAST:WORKFLOW][ERROR] Comfy 실행 오류: "
                                        f"prompt={prompt_id}, data={data!r}"
                                    )
                                    raise RuntimeError(
                                        "Vast ComfyUI 실행 오류: "
                                        f"{data.get('exception_message') or data}"
                                    )
                                if event_type == "execution_interrupted":
                                    print(
                                        "[VAST:WORKFLOW] Comfy 실행 중단: "
                                        f"prompt={prompt_id}, data={data!r}"
                                    )
                                    raise asyncio.CancelledError(
                                        "Vast ComfyUI에서 작업이 중단되었습니다."
                                    )
                                progress_event: dict[str, Any] | None = None
                                if event_type == "md_soya_progress":
                                    progress_event = dict(data)
                                elif event_type in ("progress", "progress_state"):
                                    progress_event = {
                                        "phase": "vast_running",
                                        "value": data.get("value"),
                                        "max": data.get("max"),
                                        "node": data.get("node"),
                                    }
                                if progress_event is not None and progress_callback:
                                    callback_result = progress_callback(progress_event)
                                    if asyncio.iscoroutine(callback_result):
                                        await callback_result
                                if (
                                    event_type == "executing"
                                    and data.get("node") is None
                                    and (not event_prompt or event_prompt == prompt_id)
                                ):
                                    completed = True
                                    break
                            elif message.type in {
                                aiohttp.WSMsgType.CLOSED,
                                aiohttp.WSMsgType.CLOSE,
                                aiohttp.WSMsgType.ERROR,
                            }:
                                break

                    async with session.get(f"{base}/history/{prompt_id}") as response:
                        text = await response.text()
                        if response.status != 200:
                            print(
                                "[VAST:WORKFLOW][ERROR] history 조회 실패: "
                                f"prompt={prompt_id}, http={response.status}, "
                                f"body={text[:500]}"
                            )
                            raise VastApiError(
                                f"Vast ComfyUI history 조회 실패: HTTP {response.status}"
                            )
                        history = json.loads(text)
                    entry = history.get(prompt_id) or {}
                    status_info = entry.get("status") or {}
                    if status_info.get("status_str") == "error":
                        print(
                            "[VAST:WORKFLOW][ERROR] history 실행 실패: "
                            f"prompt={prompt_id}, status={status_info!r}"
                        )
                        raise RuntimeError(f"Vast ComfyUI 실행 실패: {status_info}")
                    outputs = entry.get("outputs") or {}
                    if not completed and not outputs:
                        print(
                            "[VAST:WORKFLOW][ERROR] 실행 완료 확인 실패: "
                            f"prompt={prompt_id}, status={status_info!r}"
                        )
                        raise TimeoutError(
                            "Vast ComfyUI 작업 완료 신호와 출력 결과가 없습니다."
                        )

                    images: list[dict[str, Any]] = []
                    videos: list[dict[str, Any]] = []
                    mask_url = ""
                    for node_id, output in outputs.items():
                        if not isinstance(output, dict):
                            continue
                        if output.get("soya_dynamic_mask"):
                            reference = output["soya_dynamic_mask"][-1]
                            try:
                                async with session.get(f"{base}/view", params={
                                    "filename": reference["filename"],
                                    "subfolder": reference.get("subfolder", ""),
                                    "type": reference.get("type", "temp"),
                                }) as response:
                                    response.raise_for_status()
                                    content = await response.read()
                                    if content:
                                        mask_url = "data:image/png;base64," + base64.b64encode(content).decode("ascii")
                                    else:
                                        print(f"[VAST:MASK] Final mask empty: prompt={prompt_id}, ref={reference}")
                            except Exception as exc:
                                print(f"[VAST:MASK] Final mask unavailable: prompt={prompt_id}, ref={reference}, error={exc}")
                                traceback.print_exc()
                        for output_key in ("images", "videos", "gifs"):
                            references = output.get(output_key)
                            if not isinstance(references, list):
                                continue
                            for reference in references:
                                if not isinstance(reference, dict):
                                    continue
                                filename = str(reference.get("filename") or "")
                                if not filename:
                                    continue
                                async with session.get(
                                    f"{base}/view",
                                    params={
                                        "filename": filename,
                                        "subfolder": str(
                                            reference.get("subfolder") or ""
                                        ),
                                        "type": str(reference.get("type") or "output"),
                                    },
                                ) as response:
                                    content = await response.read()
                                    if response.status != 200 or not content:
                                        print(
                                            "[VAST:WORKFLOW][ERROR] 출력 다운로드 실패: "
                                            f"prompt={prompt_id}, filename={filename!r}, "
                                            f"http={response.status}, bytes={len(content)}"
                                        )
                                        raise VastApiError(
                                            f"Vast 출력 다운로드 실패: {filename}"
                                        )
                                    descriptor = {
                                        **reference,
                                        "bytes": content,
                                        "filename": filename,
                                        "content_type": response.headers.get(
                                            "Content-Type", "application/octet-stream"
                                        ),
                                        "node_id": str(node_id),
                                        "output_key": output_key,
                                    }
                                    if filename.lower().endswith(".mp4"):
                                        videos.append(descriptor)
                                    else:
                                        images.append(descriptor)

                artifacts = await asyncio.to_thread(
                    self._collect_lora_artifacts_sync,
                    artifact_prefixes,
                    before,
                )
                if require_images and not images:
                    print(
                        "[VAST:WORKFLOW][ERROR] 이미지 결과 없음: "
                        f"prompt={prompt_id}, outputs={list(outputs)}"
                    )
                    raise RuntimeError("Vast 원격 생성 결과 이미지가 없습니다.")
                if video_job_id and len(videos) != 1:
                    print(
                        "[VAST:VIDEO][ERROR] MP4 결과 수 검증 실패: "
                        f"prompt={prompt_id}, job={video_job_id}, count={len(videos)}"
                    )
                    raise RuntimeError(
                        "Vast 영상 생성 결과 MP4가 정확히 하나가 아닙니다."
                    )
                print(
                    "[VAST:WORKFLOW] 완료: "
                    f"prompt={prompt_id}, inputs={len(uploaded)}, "
                    f"images={len(images)}, videos={len(videos)}, "
                    f"artifacts={len(artifacts)}"
                )
                moss_mask_chars = next(
                    (list(output["soya_moss_mask_chars"])
                     for output in outputs.values()
                     if isinstance(output, dict)
                     and isinstance(output.get("soya_moss_mask_chars"), list)
                     and output["soya_moss_mask_chars"]),
                    [],
                )
                moss_mask_entries = next(
                    (list(output["soya_moss_mask_entries"])
                     for output in outputs.values()
                     if isinstance(output, dict)
                     and isinstance(output.get("soya_moss_mask_entries"), list)
                     and output["soya_moss_mask_entries"]),
                    [],
                )
                return {
                    "prompt_id": prompt_id,
                    "model_sync": {},
                    "lora_sync": {},
                    "images": images,
                    "face_positions": [position for output in outputs.values()
                                       for position in output.get("soya_face_positions", [])],
                    "text_positions": [position for output in outputs.values()
                                       for position in output.get("soya_text_positions", [])],
                    "mask_url": mask_url,
                    "moss_mask_chars": moss_mask_chars,
                    "moss_mask_entries": moss_mask_entries,
                    "artifacts": [],
                    "deferred_artifacts": artifacts,
                    "video_artifacts": videos,
                    "text_outputs": self._history_text_outputs(
                        workflow_api, outputs
                    ),
                }
            except asyncio.CancelledError:
                print(
                    "[VAST:WORKFLOW] 원격 실행 취소 요청: "
                    f"prompt={prompt_id}"
                )
                if prompt_id:
                    await cancel_comfy_prompt(
                        base,
                        prompt_id,
                        wait_until_stopped=True,
                        timeout_seconds=20.0,
                    )
                raise
            except Exception as exc:
                print(
                    "[VAST:WORKFLOW][ERROR] 원격 실행 실패: "
                    f"error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()
                raise

    async def generate(
        self,
        workflow: dict[str, Any],
        *,
        timeout_seconds: int = 3_300,
        input_paths: list[str] | tuple[str, ...] | None = None,
        progress_callback: Callable[[dict[str, Any]], Any] | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        result = await self.run_workflow(
            workflow,
            timeout_seconds=timeout_seconds,
            input_paths=input_paths,
            require_images=True,
            progress_callback=progress_callback,
        )
        first = result["images"][0]
        return first["bytes"], {
            "prompt_id": result.get("prompt_id"),
            "model_sync": {},
            "lora_sync": {},
            "content_type": first.get("content_type"),
            "face_positions": list(result.get("face_positions") or []),
            "text_positions": list(result.get("text_positions") or []),
            "mask_url": result.get("mask_url") or "",
            "moss_mask_chars": list(result.get("moss_mask_chars") or []),
            "moss_mask_entries": list(result.get("moss_mask_entries") or []),
        }

    async def generate_video(
        self,
        workflow: dict[str, Any],
        *,
        timeout_seconds: int = 3_300,
        input_paths: list[str] | tuple[str, ...] | None = None,
        progress_callback: Callable[[dict[str, Any]], Any] | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        job_id = f"video_{uuid.uuid4().hex}"
        result = await self.run_workflow(
            workflow,
            timeout_seconds=timeout_seconds,
            input_paths=input_paths,
            require_images=False,
            video_job_id=job_id,
            progress_callback=progress_callback,
        )
        video = result["video_artifacts"][0]
        artifact = {
            key: value
            for key, value in video.items()
            if key != "bytes"
        }
        artifact["remote_path"] = posixpath.join(
            COMFY_OUTPUT_REMOTE,
            str(video.get("subfolder") or "").replace("\\", "/"),
            str(video.get("filename") or ""),
        )
        return video["bytes"], {
            "execution_source": "vast",
            "prompt_id": result.get("prompt_id"),
            "model_sync": {},
            "lora_sync": {},
            "artifact": artifact,
            "filename": video.get("filename"),
            "type": "output",
        }

    async def delete_video_artifacts_after_spool(
        self, artifacts: list[dict[str, Any]]
    ) -> bool:
        if not artifacts:
            print("[VAST:VIDEO][ERROR] 삭제할 MP4 artifact가 없습니다.")
            return False

        def delete_sync() -> bool:
            host, port, private_key_path = self._require_ssh_endpoint()
            ssh = self._ssh_connect(host, port, private_key_path)
            try:
                sftp = ssh.open_sftp()
                try:
                    for artifact in artifacts:
                        remote_path = posixpath.normpath(
                            str(artifact.get("remote_path") or "").replace("\\", "/")
                        )
                        if (
                            not remote_path.startswith(COMFY_OUTPUT_REMOTE + "/")
                            or not remote_path.lower().endswith(".mp4")
                        ):
                            print(
                                "[VAST:VIDEO][ERROR] 안전하지 않은 MP4 삭제 거부: "
                                f"remote={remote_path!r}"
                            )
                            return False
                        sftp.remove(remote_path)
                    return True
                finally:
                    sftp.close()
            finally:
                ssh.close()

        try:
            return await asyncio.to_thread(delete_sync)
        except Exception as exc:
            print(
                "[VAST:VIDEO][ERROR] 원격 MP4 삭제 실패: "
                f"error={type(exc).__name__}: {exc}, artifacts={artifacts!r}"
            )
            traceback.print_exc()
            return False

    async def download_lora_artifacts(
        self,
        artifacts: list[dict[str, Any]],
        *,
        progress_callback: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        if not artifacts:
            print("[VAST_DOWNLOAD][ERROR] 다운로드할 LoRA artifact가 없습니다.")
            raise ValueError("다운로드할 Vast LoRA artifact가 없습니다.")
        config = self._get_config()
        stored: list[dict[str, Any]] = []
        remote_delete_queued: list[str] = []

        def sha256(path: Path) -> str:
            import hashlib

            digest = hashlib.sha256()
            with path.open("rb") as handle:
                while chunk := handle.read(8 * 1024 * 1024):
                    digest.update(chunk)
            return digest.hexdigest()

        def download_one(
            artifact: dict[str, Any],
        ) -> tuple[dict[str, Any], str | None, int]:
            relative_raw = self._safe_remote_relative(
                str(artifact.get("relative_path") or ""), "LoRA artifact"
            )
            relative = Path(*relative_raw.split("/"))
            target = lora_artifact_destination(config, relative.as_posix())
            remote_path = posixpath.normpath(
                str(artifact.get("remote_path") or "").replace("\\", "/")
            )
            if not remote_path.startswith(COMFY_LORA_OUTPUT_REMOTE + "/"):
                raise ValueError(f"안전하지 않은 Vast LoRA 원격 경로: {remote_path}")
            host, port, private_key_path = self._require_ssh_endpoint()
            ssh = self._ssh_connect(host, port, private_key_path)
            temp_dir = Path(
                tempfile.mkdtemp(
                    prefix="soya-vast-lora-",
                    dir=runtime_temp_root(self.project_root),
                )
            )
            temp_file = temp_dir / relative.name
            try:
                sftp = ssh.open_sftp()
                try:
                    before_stat = sftp.stat(remote_path)
                    remote_size = int(getattr(before_stat, "st_size", 0) or 0)
                    remote_mtime = int(getattr(before_stat, "st_mtime", 0) or 0)
                    declared_size = int(artifact.get("size") or 0)
                    declared_mtime = int(artifact.get("mtime") or 0)
                    if declared_size and remote_size != declared_size:
                        raise RuntimeError(
                            "Vast LoRA가 artifact 수집 이후 변경되었습니다: "
                            f"remote={remote_path!r}, declared_size={declared_size}, "
                            f"remote_size={remote_size}"
                        )
                    if declared_mtime and remote_mtime != declared_mtime:
                        raise RuntimeError(
                            "Vast LoRA 수정 시간이 artifact 수집 이후 변경되었습니다: "
                            f"remote={remote_path!r}, declared_mtime={declared_mtime}, "
                            f"remote_mtime={remote_mtime}"
                        )
                    sftp.get(remote_path, str(temp_file))
                    actual_size = temp_file.stat().st_size
                    if actual_size != remote_size:
                        raise RuntimeError(
                            "Vast LoRA 다운로드 크기가 일치하지 않습니다: "
                            f"expected={remote_size}, actual={actual_size}"
                        )
                    downloaded_sha256 = sha256(temp_file)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    status = "stored"
                    final_target = target
                    if target.is_file():
                        if sha256(target) == downloaded_sha256:
                            status = "identical"
                        else:
                            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                            final_target = target.with_name(
                                f"{target.stem}.vast-{stamp}{target.suffix}"
                            )
                    if status != "identical":
                        try:
                            os.replace(temp_file, final_target)
                        except OSError as exc:
                            is_cross_device = (
                                exc.errno == errno.EXDEV
                                or getattr(exc, "winerror", None) == 17
                            )
                            if not is_cross_device:
                                raise
                            staged_target = final_target.with_name(
                                f".{final_target.name}.{os.getpid()}."
                                f"{uuid.uuid4().hex[:8]}.tmp"
                            )
                            print(
                                "[VAST_DOWNLOAD] 프로젝트 임시 폴더와 LoRA 저장소가 "
                                "서로 다른 드라이브라 대상 드라이브에서 최종 복사를 "
                                "수행합니다: "
                                f"source={temp_file}, staged={staged_target}, "
                                f"target={final_target}"
                            )
                            try:
                                shutil.copy2(temp_file, staged_target)
                                os.replace(staged_target, final_target)
                            except Exception as copy_exc:
                                print(
                                    "[VAST_DOWNLOAD][ERROR] 교차 드라이브 LoRA 저장 실패: "
                                    f"source={temp_file}, target={final_target}, "
                                    f"error={type(copy_exc).__name__}: {copy_exc}"
                                )
                                traceback.print_exc()
                                try:
                                    staged_target.unlink(missing_ok=True)
                                except Exception as cleanup_exc:
                                    print(
                                        "[VAST_DOWNLOAD][ERROR] 실패한 대상 임시 파일 정리 실패: "
                                        f"path={staged_target}, "
                                        f"error={type(cleanup_exc).__name__}: {cleanup_exc}"
                                    )
                                    traceback.print_exc()
                                raise
                    cleanup_artifact = {
                        "relative_path": relative.as_posix(),
                        "remote_path": remote_path,
                        "size": remote_size,
                        "mtime": remote_mtime,
                        "sha256": downloaded_sha256,
                    }
                    cleanup_queued: str | None = None
                    try:
                        after_stat = sftp.stat(remote_path)
                        after_size = int(getattr(after_stat, "st_size", 0) or 0)
                        after_mtime = int(getattr(after_stat, "st_mtime", 0) or 0)
                        if after_size != remote_size or after_mtime != remote_mtime:
                            raise RuntimeError(
                                "Vast LoRA가 다운로드 중 변경되어 즉시 삭제하지 않습니다: "
                                f"remote={remote_path!r}, before=({remote_size},{remote_mtime}), "
                                f"after=({after_size},{after_mtime})"
                            )
                        remote_sha256 = self._remote_sha256_sync(ssh, remote_path)
                        if remote_sha256 != downloaded_sha256:
                            raise RuntimeError(
                                "Vast LoRA 원격/로컬 SHA-256이 일치하지 않아 삭제하지 않습니다: "
                                f"remote={remote_path!r}, remote_sha256={remote_sha256}, "
                                f"local_sha256={downloaded_sha256}"
                            )
                        sftp.remove(remote_path)
                        try:
                            sftp.stat(remote_path)
                        except Exception as verify_exc:
                            if not self._is_remote_missing_error(verify_exc):
                                raise
                        else:
                            raise RuntimeError(
                                "Vast LoRA 삭제 후에도 원격 파일이 존재합니다: "
                                f"{remote_path}"
                            )
                        print(
                            "[VAST_DOWNLOAD] 로컬 검증·저장 후 원격 LoRA 즉시 삭제 확인: "
                            f"remote={remote_path!r}, local={str(final_target)!r}, "
                            f"bytes={remote_size}, sha256={downloaded_sha256}"
                        )
                    except Exception as cleanup_exc:
                        print(
                            "[VAST_DOWNLOAD][ERROR] 로컬 저장은 완료했지만 원격 LoRA "
                            "즉시 삭제 확인 실패, outbox 예약: "
                            f"remote={remote_path!r}, local={str(final_target)!r}, "
                            f"error={type(cleanup_exc).__name__}: {cleanup_exc}"
                        )
                        traceback.print_exc()
                        self._enqueue_lora_delete_retry_sync(
                            cleanup_artifact,
                            error=cleanup_exc,
                        )
                        cleanup_queued = remote_path
                    return (
                        {
                            "relative_path": relative.as_posix(),
                            "local_path": str(final_target),
                            "status": status,
                        },
                        cleanup_queued,
                        remote_size,
                    )
                finally:
                    sftp.close()
            finally:
                ssh.close()
                shutil.rmtree(temp_dir, ignore_errors=True)

        total = len(artifacts)
        total_bytes = sum(
            max(0, int(artifact.get("size") or 0))
            for artifact in artifacts
            if isinstance(artifact, dict)
        )
        downloaded_bytes = 0
        async with self._lora_download_lock:
            for index, artifact in enumerate(artifacts, start=1):
                last_error: Exception | None = None
                downloaded: tuple[dict[str, Any], str | None, int] | None = None
                for attempt in range(1, 4):
                    try:
                        downloaded = await asyncio.to_thread(download_one, artifact)
                        last_error = None
                        break
                    except Exception as exc:
                        last_error = exc
                        print(
                            "[VAST_DOWNLOAD][ERROR] LoRA 다운로드 시도 실패: "
                            f"index={index}/{total}, attempt={attempt}/3, "
                            f"artifact={artifact!r}, error={type(exc).__name__}: {exc}"
                        )
                        traceback.print_exc()
                        if attempt < 3:
                            await asyncio.sleep(attempt)
                if downloaded is None:
                    assert last_error is not None
                    print(
                        "[VAST_DOWNLOAD][ERROR] LoRA 다운로드 재시도 소진: "
                        f"index={index}/{total}, artifact={artifact!r}, "
                        f"error={type(last_error).__name__}: {last_error}"
                    )
                    raise last_error
                stored_item, cleanup_queued, file_size = downloaded
                stored.append(stored_item)
                downloaded_bytes += file_size
                if cleanup_queued:
                    remote_delete_queued.append(cleanup_queued)
                if progress_callback:
                    try:
                        event = {
                            "phase": "vast_downloading",
                            "percentage": index / total * 100.0,
                            "index": index,
                            "total_files": total,
                            "downloaded_bytes": downloaded_bytes,
                            "total_bytes": total_bytes,
                            "remaining_bytes": max(0, total_bytes - downloaded_bytes),
                            "remote_delete_queued": len(remote_delete_queued),
                        }
                        result = progress_callback(event)
                        if asyncio.iscoroutine(result):
                            await result
                    except Exception as exc:
                        print(
                            "[VAST_DOWNLOAD][ERROR] 진행 콜백 실패: "
                            f"event={event!r}, error={type(exc).__name__}: {exc}"
                        )
                        traceback.print_exc()
        if remote_delete_queued or self.lora_cleanup_status()["pending_count"]:
            self._schedule_lora_delete_flush()
        return {
            "artifacts": stored,
            "remote_delete_queued": remote_delete_queued,
        }
