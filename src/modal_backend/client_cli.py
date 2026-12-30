"""Modal SDK 동작을 별도 프로세스에서 실행한다.

프로필 선택은 MODAL_PROFILE 환경변수에만 적용되어 메인 서버 프로세스나 다른
사용자의 활성 프로필을 바꾸지 않는다. 입력에는 API 키가 포함될 수 있으므로 stdin만
사용하고 명령행이나 파일에 남기지 않는다.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import io
import os
from pathlib import Path, PurePosixPath
import re
import sys
import time
import traceback
from typing import Any, Mapping

import modal
from modal._logs import LogsFilters, tail_logs
from modal._utils.async_utils import synchronize_api
from modal._server import _Server
from modal.client import _Client
from modal_proto import api_pb2

from modal_backend.settings import normalize_modal_gpu
from remote_comfy_vram import normalize_remote_comfy_vram_mode


MODEL_SYNC_MANIFEST_PATH = "/.soya-local-model-sync-manifest.json"
# 기존 사용자 LoRA Volume의 동기화 기록을 그대로 이어받는다.
LORA_SYNC_MANIFEST_PATH = "/.soya-sync-manifest.json"
# 검증 삭제 1회 호출의 시간 예산. 서비스의 명령 제한(120초) 안에 응답해야 하므로 해시
# 확인은 50초, 삭제는 시작부터 85초까지만 하고 남은 파일은 pending으로 다음 호출에 넘긴다.
LORA_DELETE_VERIFY_BUDGET_SECONDS = 50.0
LORA_DELETE_TOTAL_BUDGET_SECONDS = 85.0
LORA_DELETE_CHUNK_FILES = 20
LORA_MANAGER_METADATA_SUFFIX = ".metadata.json"
INSTALL_PROGRESS_PREFIX = "@@SOYA_MODAL_PROGRESS@@"
CALL_STARTED_LOG_PREFIX = "@@SOYA_MODAL_CALL_STARTED@@"
CALL_ID_PREFIX = "@@SOYA_MODAL_CALL_ID@@"
WORKFLOW_PROGRESS_PREFIX = "@@SOYA_MODAL_WORKFLOW_PROGRESS@@"
DOWNLOAD_PROGRESS_PREFIX = "@@SOYA_MODAL_DOWNLOAD_PROGRESS@@"
CALL_START_POLL_SECONDS = 3.0
CALL_START_LOG_TAIL_ENTRIES = 1000
# import 단계에서 죽은 컨테이너 로그는 호출 로그에 붙지 않을 수 있어, 원격 메서드
# 진입 전에는 배포 App 로그도 주기적으로 확인한다.
STARTUP_APP_LOG_CHECK_SECONDS = 12.0
STARTUP_APP_LOG_TIMEOUT_SECONDS = 8.0
STARTUP_APP_LOG_CLOCK_SKEW_SECONDS = 30.0


class ModalContainerStartRetryLimitError(RuntimeError):
    """배포 App의 컨테이너 시작 반복이 사용자 설정 한도를 넘었다."""


class ModalContainerStartupFailedError(ModalContainerStartRetryLimitError):
    """컨테이너가 원격 메서드 진입 전 시작 단계에서 반복해서 실패했다."""


class ModalCallWaitTimeoutError(TimeoutError):
    """로컬 결과 대기 시간이 끝나 원격 호출을 포기했다."""


# Modal이 컨테이너 시작(import) 단계 실패를 system 로그로 남기는 문구(2026-12-29
# 실제 장애 로그 기준). 컨테이너 하나가 "failed during startup"(task id 없음)과
# "Runner failed with exception"(task id 있음)을 함께 남기므로 종류별로 세고
# 가장 많은 종류를 실패 횟수로 본다.
STARTUP_FAILURE_LOG_SOURCE = "system"
STARTUP_FAILURE_LOG_MARKERS = (
    ("failed_during_startup", re.compile(r"^Function \S+ failed during startup\.?$")),
    ("runner_failed", re.compile(r"^Runner failed with exception: ")),
    ("crash_loop", re.compile(r"^Function \S+ is crash-looping\b")),
)
STARTUP_EXCEPTION_LINE_PATTERN = re.compile(
    r"^(?:[A-Za-z_][\w]*\.)*[A-Za-z_]\w*(?:Error|Exception|Exit|Interrupt):\s.*$"
)
RUNNER_FAILED_EXCEPTION_PATTERN = re.compile(r"^Runner failed with exception:\s*(.+)$")


@dataclass
class CallLogObservations:
    started: bool = False
    container_ids: set[str] = field(default_factory=set)
    progress_events: list[dict] = field(default_factory=list)
    # 종류 -> {(timestamp, 정규화 메시지): container/task id 또는 ""}
    startup_failures: dict[str, dict[tuple, str]] = field(default_factory=dict)
    # container/task id("" = 알 수 없음) -> 마지막 예외 줄
    startup_exceptions: dict[str, str] = field(default_factory=dict)
    runner_exception: str = ""


def _container_start_max_retries(payload: dict) -> int:
    raw_value = payload.get("container_start_max_retries", 2)
    if isinstance(raw_value, bool):
        raise ValueError("Modal 컨테이너 시작 재시도 횟수는 0~10 사이의 정수여야 합니다.")
    retries = int(raw_value)
    if retries != float(raw_value) or not 0 <= retries <= 10:
        raise ValueError("Modal 컨테이너 시작 재시도 횟수는 0~10 사이의 정수여야 합니다.")
    return retries


def _log_timestamp_seconds(value) -> float:
    if isinstance(value, datetime):
        return value.timestamp()
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _record_startup_failure_log(
    observations: CallLogObservations,
    *,
    timestamp: float,
    message: str,
    source: str,
    container_id: str,
) -> None:
    """호출 로그와 App 로그가 함께 쓰는 컨테이너 시작 실패 파서.

    매 폴링마다 같은 로그 꼬리를 다시 읽고 같은 줄이 두 출처에 함께 나올 수
    있으므로, 정규화한 (timestamp, 메시지)를 키로 쓰고 container/task id가 있으면
    컨테이너 단위로 센다.
    """
    message = str(message or "").replace("\x00", "").rstrip()
    container_id = str(container_id or "").strip()
    for line in message.splitlines():
        line = line.strip()
        if STARTUP_EXCEPTION_LINE_PATTERN.match(line):
            observations.startup_exceptions[container_id] = line
    if source != STARTUP_FAILURE_LOG_SOURCE:
        return
    entry_key = (round(float(timestamp or 0.0), 6), message)
    for kind, pattern in STARTUP_FAILURE_LOG_MARKERS:
        if pattern.match(message):
            failures = observations.startup_failures.setdefault(kind, {})
            failures[entry_key] = failures.get(entry_key) or container_id
    runner_match = RUNNER_FAILED_EXCEPTION_PATTERN.match(message)
    if runner_match:
        observations.runner_exception = runner_match.group(1).strip()


def _merge_startup_failures(
    target: CallLogObservations,
    source: CallLogObservations,
) -> None:
    for kind, failures in source.startup_failures.items():
        merged = target.startup_failures.setdefault(kind, {})
        for entry_key, container_id in failures.items():
            merged[entry_key] = merged.get(entry_key) or container_id
    target.startup_exceptions.update(source.startup_exceptions)
    if source.runner_exception:
        target.runner_exception = source.runner_exception


def _startup_failure_count(observations: CallLogObservations) -> int:
    """종류별로 서로 다른 컨테이너(id 없는 줄은 줄 단위) 수를 세어 최댓값을 쓴다."""
    counts = []
    for failures in observations.startup_failures.values():
        containers = {container_id for container_id in failures.values() if container_id}
        unattributed = sum(1 for container_id in failures.values() if not container_id)
        counts.append(len(containers) + unattributed)
    return max(counts, default=0)


def _startup_failure_exception(observations: CallLogObservations) -> str:
    """시작에 실패한 컨테이너의 예외 줄을 우선하고, 없으면 Runner 실패 문구를 쓴다."""
    failed_containers = {
        container_id
        for failures in observations.startup_failures.values()
        for container_id in failures.values()
        if container_id
    }
    for container_id, line in reversed(observations.startup_exceptions.items()):
        if container_id in failed_containers:
            return line
    return observations.runner_exception


def _call_log_observations(call) -> CallLogObservations:
    """FunctionCall 로그에서 시작 완료, 컨테이너, 진행 이벤트, 시작 실패를 함께 읽는다."""
    observations = CallLogObservations()
    for entry in call.logs.tail(entries=CALL_START_LOG_TAIL_ENTRIES):
        message = str(getattr(entry, "message", "") or "")
        context_ids = list(getattr(entry, "context_ids", None) or [])
        if message.startswith(CALL_STARTED_LOG_PREFIX):
            observations.started = True
        if message.startswith(WORKFLOW_PROGRESS_PREFIX):
            raw_event = message[len(WORKFLOW_PROGRESS_PREFIX) :].strip()
            try:
                event = json.loads(raw_event)
                if not isinstance(event, dict):
                    raise TypeError("Modal 워크플로우 진행 이벤트는 객체여야 합니다.")
                observations.progress_events.append(event)
            except Exception as exc:
                print(
                    "[MODAL_CLIENT] 워크플로우 진행 로그 파싱 실패: "
                    f"error={type(exc).__name__}: {exc}, payload={raw_event[:500]!r}",
                    file=sys.stderr,
                )
                traceback.print_exc(file=sys.stderr)
        # Modal 1.5 FunctionCall 로그 컨텍스트는 [input_id, container_id]다.
        # container_id가 없는 레코드에서 input_id를 컨테이너로 오인하지 않는다.
        container_id = str(context_ids[-1] or "").strip() if len(context_ids) >= 2 else ""
        # 컨테이너 시작 실패는 context_ids가 비어 있어도 센다.
        _record_startup_failure_log(
            observations,
            timestamp=_log_timestamp_seconds(getattr(entry, "timestamp", None)),
            message=message,
            source=str(getattr(entry, "source", "") or ""),
            container_id=container_id,
        )
        if container_id:
            observations.container_ids.add(container_id)
    return observations


def _cancel_function_call(
    call,
    *,
    operation: str,
    terminate_containers: bool,
) -> None:
    try:
        call.cancel(terminate_containers=terminate_containers)
    except Exception as cancel_exc:
        print(
            f"[MODAL_CLIENT] {operation} 호출 취소 실패: "
            f"terminate_containers={terminate_containers}, "
            f"error={type(cancel_exc).__name__}: {cancel_exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)


def _wait_for_call_with_start_retry_limit(
    call,
    *,
    timeout_seconds: int,
    max_retries: int,
    operation: str,
    stream_progress: bool = False,
    app_log_scope: Mapping[str, Any] | None = None,
):
    """컨테이너 시작 반복을 감시하다 원격 메서드 진입 후 일반 대기로 전환한다.

    ``app_log_scope``가 있으면 원격 메서드 진입 전까지 배포 App 로그에서 같은
    함수의 시작 실패도 함께 센다. 키: app_name, environment, function_names,
    function_ids.
    """
    allowed_attempts = max_retries + 1
    deadline = time.monotonic() + max(1, int(timeout_seconds))
    app_log_since = time.time() - STARTUP_APP_LOG_CLOCK_SKEW_SECONDS
    next_app_log_check = time.monotonic() + STARTUP_APP_LOG_CHECK_SECONDS
    observed_container_ids: set[str] = set()
    observed_startup = CallLogObservations()
    monitoring_start = True
    last_progress_sequence = 0

    def app_log_startup_observations() -> CallLogObservations | None:
        """App 로그 보조 감시. 실패해도 호출을 실패시키지 않고 계속 기다린다."""
        nonlocal next_app_log_check
        if not app_log_scope or time.monotonic() < next_app_log_check:
            return None
        next_app_log_check = time.monotonic() + STARTUP_APP_LOG_CHECK_SECONDS
        try:
            return _startup_app_log_observations(
                str(app_log_scope["app_name"]),
                str(app_log_scope["environment"]),
                tuple(str(name) for name in app_log_scope.get("function_names") or ()),
                tuple(str(value) for value in app_log_scope.get("function_ids") or () if value),
                app_log_since,
            )
        except Exception as exc:
            print(
                f"[MODAL_CLIENT] {operation} App 로그 시작 실패 확인 생략: "
                f"error={type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return None

    def startup_failure_count() -> int:
        return _startup_failure_count(observed_startup)

    def startup_failure_detail() -> str:
        exception = _startup_failure_exception(observed_startup)
        if exception:
            return f" 로그에 기록된 오류: {exception}"
        return " 자세한 오류는 Modal 로그를 확인하세요."

    def observe_call_logs(*, check_startup_failures: bool = True) -> bool:
        nonlocal last_progress_sequence
        observations = _call_log_observations(call)
        started = observations.started
        container_ids = observations.container_ids
        progress_events = observations.progress_events if stream_progress else []
        previous_failures = startup_failure_count()
        _merge_startup_failures(observed_startup, observations)
        if check_startup_failures and monitoring_start and not started:
            app_observations = app_log_startup_observations()
            if app_observations is not None:
                _merge_startup_failures(observed_startup, app_observations)
        failed_starts = startup_failure_count()
        if failed_starts != previous_failures:
            print(
                f"[MODAL_CLIENT] {operation} 컨테이너 시작 실패 감지: "
                f"failed_starts={failed_starts}/{allowed_attempts}, "
                f"max_retries={max_retries}, "
                f"exception={_startup_failure_exception(observed_startup) or '-'}",
                file=sys.stderr,
            )
        # 원격 메서드 진입이 확인되면 앞선 실패는 재시도로 극복된 것이다.
        if (
            check_startup_failures
            and monitoring_start
            and not started
            and failed_starts > max_retries
        ):
            print(
                f"[MODAL_CLIENT] {operation} 컨테이너 시작 실패 한도 초과: "
                f"failed_starts={failed_starts}, max_retries={max_retries}, "
                "원격 호출과 실행 컨테이너를 취소합니다.",
                file=sys.stderr,
            )
            _cancel_function_call(
                call,
                operation=operation,
                terminate_containers=True,
            )
            raise ModalContainerStartupFailedError(
                f"Modal {operation} 컨테이너가 시작 단계에서 실패해 취소되었습니다 "
                f"(시작 실패 {failed_starts}회, 허용 추가 재시도 {max_retries}회)."
                + startup_failure_detail()
            )
        previous_count = len(observed_container_ids)
        observed_container_ids.update(container_ids)
        observed_count = len(observed_container_ids)
        if observed_count != previous_count:
            print(
                f"[MODAL_CLIENT] {operation} 컨테이너 시작 감지: "
                f"attempt={observed_count}/{allowed_attempts}, "
                f"max_retries={max_retries}",
                file=sys.stderr,
            )
        if observed_count > allowed_attempts:
            print(
                f"[MODAL_CLIENT] {operation} 컨테이너 시작 재시도 한도 초과: "
                f"observed={observed_count}, allowed={allowed_attempts}, "
                "원격 호출과 실행 컨테이너를 취소합니다.",
                file=sys.stderr,
            )
            _cancel_function_call(
                call,
                operation=operation,
                terminate_containers=True,
            )
            raise ModalContainerStartRetryLimitError(
                f"Modal {operation} 컨테이너 시작이 최초 1회와 추가 재시도 "
                f"{max_retries}회를 초과해 취소되었습니다."
            )
        if stream_progress:
            progress_events.sort(key=lambda event: int(event.get("sequence") or 0))
            for event in progress_events:
                sequence = int(event.get("sequence") or 0)
                if sequence <= last_progress_sequence:
                    continue
                data = event.get("data")
                if not isinstance(data, dict):
                    print(
                        "[MODAL_CLIENT] 워크플로우 진행 이벤트 data 형식 오류: "
                        f"event={event!r}",
                        file=sys.stderr,
                    )
                    continue
                print(
                    WORKFLOW_PROGRESS_PREFIX
                    + json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                    file=sys.stderr,
                    flush=True,
                )
                last_progress_sequence = sequence
        return started

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(
                f"[MODAL_CLIENT] {operation} 결과 대기 시간 초과: "
                f"timeout_seconds={timeout_seconds}, "
                f"observed_container_starts={len(observed_container_ids)}, "
                f"failed_starts={startup_failure_count()}",
                file=sys.stderr,
            )
            message = f"Modal {operation} 결과가 {timeout_seconds}초 안에 도착하지 않았습니다."
            if startup_failure_count():
                message += (
                    f" 대기 중 컨테이너 시작 실패가 {startup_failure_count()}회 기록되었습니다."
                    + startup_failure_detail()
                )
            # 결과를 더 기다리지 않고 호출을 포기하므로 실행 컨테이너까지 정리한다.
            _cancel_function_call(
                call,
                operation=operation,
                terminate_containers=True,
            )
            raise ModalCallWaitTimeoutError(message)

        wait_seconds = (
            min(CALL_START_POLL_SECONDS, remaining)
            if monitoring_start or stream_progress
            else remaining
        )
        try:
            result = call.get(timeout=wait_seconds)
            if stream_progress:
                try:
                    # 결과가 이미 도착했으므로 앞선 시작 실패로 성공 결과를 버리지 않는다.
                    observe_call_logs(check_startup_failures=False)
                except ModalContainerStartRetryLimitError:
                    raise
                except Exception as monitor_exc:
                    print(
                        f"[MODAL_CLIENT] {operation} 최종 진행 로그 확인 실패: "
                        f"error={type(monitor_exc).__name__}: {monitor_exc}",
                        file=sys.stderr,
                    )
                    traceback.print_exc(file=sys.stderr)
            return result
        # Modal 1.5의 FunctionCall.get(timeout=...) 폴링은 내장 TimeoutError를
        # 사용하지만 일부 SDK 경로는 modal.exception.TimeoutError를 사용한다.
        except (TimeoutError, modal.exception.TimeoutError):
            if not monitoring_start and not stream_progress:
                continue
        except Exception:
            raise

        try:
            started = observe_call_logs()
        except ModalContainerStartRetryLimitError:
            raise
        except Exception as monitor_exc:
            print(
                f"[MODAL_CLIENT] {operation} 컨테이너 시작 감시 실패로 호출 취소: "
                f"error={type(monitor_exc).__name__}: {monitor_exc}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            _cancel_function_call(
                call,
                operation=operation,
                terminate_containers=True,
            )
            raise RuntimeError(
                f"Modal {operation} 컨테이너 시작 횟수를 확인하지 못해 안전을 위해 취소했습니다."
            ) from monitor_exc

        observed_count = len(observed_container_ids)
        if started:
            print(
                f"[MODAL_CLIENT] {operation} 원격 메서드 진입 확인: "
                f"container_starts={observed_count}, 시작 재시도 감시 종료",
                file=sys.stderr,
            )
            monitoring_start = False


def _emit_install_progress(event: str, **payload) -> None:
    """설치 subprocess의 stderr로만 전달하는 기계 판독용 진행 이벤트."""
    print(
        INSTALL_PROGRESS_PREFIX
        + json.dumps({"event": event, **payload}, ensure_ascii=False),
        file=sys.stderr,
        flush=True,
    )


def _emit_download_progress(event: str, **payload) -> None:
    """LoRA Volume 다운로드 진행을 부모 서버에 구조화해 전달한다."""
    print(
        DOWNLOAD_PROGRESS_PREFIX
        + json.dumps({"event": event, **payload}, ensure_ascii=False),
        file=sys.stderr,
        flush=True,
    )


class LoraVolumeMissingError(RuntimeError):
    """삭제 대상 LoRA Volume이나 그 환경이 없다. 재시도해도 달라지지 않는다."""


def _error_reason(exc: Exception) -> str:
    """Map concrete SDK failures to stable reasons consumed by the UI."""
    if isinstance(exc, LoraVolumeMissingError):
        return "volume_missing"
    if isinstance(exc, modal.exception.NotFoundError):
        return "app_not_deployed"
    if isinstance(
        exc,
        (
            modal.exception.ConnectionError,
            modal.exception.ServiceError,
            modal.exception.TimeoutError,
            ConnectionError,
            TimeoutError,
        ),
    ):
        return "network_unavailable"
    return "runtime_unavailable"


def _remote_function(payload: dict, function_name: str) -> modal.Function:
    return modal.Function.from_name(
        str(payload["app_name"]),
        function_name,
        environment_name=str(payload["environment"]),
    )


def _worker_gpu(payload: dict) -> str:
    return normalize_modal_gpu(
        payload.get("worker_gpu"),
        "Modal 동적 작업 워커 GPU",
    )


def _worker_environment(payload: dict) -> dict[str, str]:
    return {
        "SOYA_MODAL_VRAM_MODE": normalize_remote_comfy_vram_mode(
            payload.get("vram_mode"),
            "Modal 동적 작업 워커 VRAM 모드",
        )
    }


def _worker_cls(payload: dict) -> modal.Cls:
    worker_cls = modal.Cls.from_name(
        str(payload["app_name"]),
        "ComfyWorker",
        environment_name=str(payload["environment"]),
    )
    return worker_cls.with_options(
        gpu=_worker_gpu(payload),
        env=_worker_environment(payload),
    )


def _dynamic_worker_function(payload: dict, function_name: str) -> modal.Function:
    return _remote_function(payload, function_name).with_options(
        gpu=_worker_gpu(payload),
        env=_worker_environment(payload),
    )


def _startup_app_log_scope(
    payload: dict,
    function_name: str,
    function: Any = None,
) -> dict:
    """시작 실패 App 로그 보조 감시 범위. runtime_logs와 같은 App/환경/프로필을 쓴다."""
    function_ids: list[str] = []
    if function is not None:
        try:
            object_id = str(getattr(function, "object_id", "") or "")
        except Exception as exc:
            print(
                f"[MODAL_CLIENT] {function_name} function_id 확인 생략: "
                f"error={type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            object_id = ""
        if object_id:
            function_ids.append(object_id)
    return {
        "app_name": str(payload["app_name"]),
        "environment": str(payload["environment"]),
        "function_names": (function_name,),
        "function_ids": tuple(function_ids),
    }


def _web_app_name(payload: dict) -> str:
    configured = str(payload.get("web_app_name") or "").strip()
    return configured or f"{str(payload['app_name'])}-web"


def _web_server(payload: dict) -> modal.Server:
    return modal.Server.from_name(
        _web_app_name(payload),
        "comfy_web_server",
        environment_name=str(payload["environment"]),
    )


def _read_payload() -> dict:
    payload = json.load(sys.stdin)
    if not isinstance(payload, dict):
        raise ValueError("Modal 클라이언트 입력은 JSON 객체여야 합니다.")
    return payload


def sync_models_direct(payload: dict) -> dict:
    """워커의 sync_models_from_source 를 호출해 저장소→Volume 직접 동기화를 시킨다.

    로컬 파일을 올리지 않으므로 batch_upload 경로를 타지 않는다. 인증 토큰은
    워커의 Modal Secret 에서 읽으므로 여기서 넘기지 않는다.
    """

    model_ids = payload.get("model_ids") or []
    if not isinstance(model_ids, list) or not all(isinstance(x, str) for x in model_ids):
        raise ValueError("model_ids는 문자열 배열이어야 합니다.")
    _emit_install_progress(
        "phase",
        label=f"저장소에서 모델 {len(model_ids)}개 직접 다운로드",
    )
    fn = _remote_function(payload, "sync_models_from_source")
    entries = payload.get("model_entries")
    auth_tokens = payload.get("auth_tokens")
    remote_kwargs: dict = {}
    if entries is not None:
        remote_kwargs["model_entries"] = entries
    if isinstance(auth_tokens, dict) and auth_tokens:
        remote_kwargs["auth_tokens"] = auth_tokens
    result = fn.remote(model_ids, **remote_kwargs)
    for item in (result or {}).get("results", []):
        _emit_install_progress(
            "item",
            name=str(item.get("path") or item.get("id") or ""),
            state=str(item.get("state") or ""),
        )
    return result


def sync_civitai_secret(payload: dict) -> dict:
    """Create or update the Modal secret used by cloud_direct model downloads."""
    token = str(payload.get("civitai_token") or "").strip()
    if not token:
        return {"synced": False}
    environment = str(payload.get("environment") or "main")
    modal.Secret.objects.create(
        "soya-civitai",
        {"CIVITAI_TOKEN": token},
        allow_existing=True,
        environment_name=environment,
    )
    return {"synced": True}


def install(payload: dict) -> dict:
    app_name = str(payload["app_name"])
    environment = str(payload["environment"])
    workflow_volume = modal.Volume.from_name(
        f"{app_name}-workflows",
        environment_name=environment,
        create_if_missing=True,
    )
    workflow_files = payload.get("workflow_files") or []
    workflow_bytes = sum(
        Path(str(item["source_path"])).stat().st_size for item in workflow_files
    )
    _emit_install_progress(
        "batch_start",
        label="워크플로우",
        total_files=len(workflow_files),
        total_bytes=workflow_bytes,
    )
    with workflow_volume.batch_upload(force=True) as batch:
        for item in workflow_files:
            batch.put_file(item["source_path"], f"/{item['remote_name']}")
            _emit_install_progress(
                "file_queued",
                label="워크플로우",
                name=str(item["remote_name"]),
            )
    _emit_install_progress(
        "batch_complete",
        label="워크플로우",
        processed_files=len(workflow_files),
        processed_bytes=workflow_bytes,
        uploaded_files=len(workflow_files),
        skipped_files=0,
    )
    sync = _sync_environment(payload)
    return {
        "uploaded_workflows": len(workflow_files),
        **sync,
    }


def _read_sync_manifest(
    volume: modal.Volume,
    manifest_path: str,
    label: str,
) -> dict:
    try:
        raw = b"".join(volume.read_file(manifest_path))
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, modal.exception.NotFoundError):
        return {}
    except Exception as exc:
        print(
            f"[MODAL_CLIENT] {label} 동기화 명세 읽기 실패: "
            f"path={manifest_path}, error={type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        return {}


def _safe_remote_path(value: str) -> str:
    path = PurePosixPath(str(value).replace("\\", "/"))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        print(f"[MODAL_CLIENT] 안전하지 않은 Volume 경로 거부: {value!r}", file=sys.stderr)
        raise ValueError(f"안전하지 않은 Modal Volume 경로입니다: {value!r}")
    return path.as_posix()


def _safe_managed_lora_path(value: str) -> str:
    path = _safe_remote_path(value).rstrip("/")
    if path != "SOYA_CHAR_LORA" and not path.startswith("SOYA_CHAR_LORA/"):
        print(
            f"[MODAL_CLIENT] 관리 대상 밖의 LoRA 경로 거부: {value!r}",
            file=sys.stderr,
        )
        raise ValueError(f"SOYA_CHAR_LORA 밖의 원격 LoRA는 관리할 수 없습니다: {value!r}")
    return path


def _safe_managed_video_path(value: str) -> str:
    path = _safe_remote_path(value).rstrip("/")
    if not path.startswith("SOYA_VIDEO_OUTPUT/"):
        print(
            f"[MODAL_CLIENT] 관리 대상 밖의 영상 경로 거부: {value!r}",
            file=sys.stderr,
        )
        raise ValueError(
            f"SOYA_VIDEO_OUTPUT 밖의 원격 영상은 관리할 수 없습니다: {value!r}"
        )
    if not path.casefold().endswith(".mp4"):
        print(
            f"[MODAL_CLIENT] MP4가 아닌 영상 artifact 경로 거부: {value!r}",
            file=sys.stderr,
        )
        raise ValueError(f"원격 영상 artifact는 MP4여야 합니다: {value!r}")
    return path


def _safe_workflow_name(value: str) -> str:
    raw = str(value or "").strip()
    path = PurePosixPath(raw.replace("\\", "/"))
    if (
        not raw
        or path.is_absolute()
        or len(path.parts) != 1
        or path.name != raw
        or path.suffix.casefold() != ".json"
    ):
        print(
            f"[MODAL_CLIENT] 안전하지 않은 원격 워크플로우 이름 거부: {value!r}",
            file=sys.stderr,
        )
        raise ValueError(f"원격 워크플로우 이름은 .json 파일명만 허용합니다: {value!r}")
    return path.name


def list_workflows(payload: dict) -> dict:
    app_name = str(payload["app_name"])
    environment = str(payload["environment"])
    volume = modal.Volume.from_name(
        f"{app_name}-workflows",
        environment_name=environment,
    )
    try:
        entries = volume.listdir("/", recursive=False)
    except (FileNotFoundError, modal.exception.NotFoundError):
        return {"workflows": [], "errors": []}
    except Exception as exc:
        print(
            "[MODAL_CLIENT] 원격 워크플로우 목록 조회 실패: "
            f"app={app_name}, environment={environment}, "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        raise

    workflows: list[dict] = []
    errors: list[dict[str, str]] = []
    for entry in entries:
        entry_type = getattr(getattr(entry, "type", None), "name", "")
        if entry_type and entry_type != "FILE":
            continue
        relative = str(getattr(entry, "path", "") or "").replace("\\", "/").lstrip("/")
        path = PurePosixPath(relative)
        if len(path.parts) != 1 or path.suffix.casefold() != ".json":
            continue
        name = path.name
        record = {
            "name": name,
            "size": max(0, int(getattr(entry, "size", 0) or 0)),
            "mtime": int(getattr(entry, "mtime", 0) or 0),
            "valid": False,
        }
        try:
            raw = b"".join(volume.read_file(f"/{name}"))
            workflow = json.loads(raw.decode("utf-8"))
            if not isinstance(workflow, dict) or not workflow:
                raise ValueError("워크플로우 JSON 객체가 비어 있거나 객체가 아닙니다.")
            record.update(
                size=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
                valid=True,
            )
        except Exception as exc:
            print(
                "[MODAL_CLIENT] 원격 워크플로우 파일 검사 실패: "
                f"name={name}, error={type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            record["error"] = f"{type(exc).__name__}: {exc}"
            errors.append({"name": name, "error": record["error"]})
        workflows.append(record)
    workflows.sort(key=lambda item: str(item["name"]).casefold())
    return {"workflows": workflows, "errors": errors}


def read_workflow(payload: dict) -> dict:
    app_name = str(payload["app_name"])
    environment = str(payload["environment"])
    name = _safe_workflow_name(str(payload.get("workflow_name") or ""))
    volume = modal.Volume.from_name(
        f"{app_name}-workflows",
        environment_name=environment,
    )
    try:
        raw = b"".join(volume.read_file(f"/{name}"))
        workflow = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        print(
            "[MODAL_CLIENT] 원격 워크플로우 읽기 실패: "
            f"name={name}, error={type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        raise
    if not isinstance(workflow, dict) or not workflow:
        print(
            "[MODAL_CLIENT] 원격 워크플로우 JSON 객체가 비어 있습니다: "
            f"name={name}, type={type(workflow).__name__}",
            file=sys.stderr,
        )
        raise ValueError(f"원격 워크플로우 JSON 객체가 비어 있습니다: {name}")
    return {
        "name": name,
        "size": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "workflow": workflow,
    }


def _sync_files(
    volume: modal.Volume,
    files: list[dict],
    *,
    manifest_path: str,
    label: str,
) -> dict:
    manifest = _read_sync_manifest(volume, manifest_path, label)
    uploads = []
    skipped = 0
    processed_bytes = 0
    for item in files:
        source_path = Path(str(item.get("source_path") or ""))
        remote_path = _safe_remote_path(str(item.get("remote_path") or ""))
        sha256 = str(item.get("sha256") or "").strip().lower()
        size = int(item.get("size") or 0)
        if not source_path.is_file():
            print(
                f"[MODAL_CLIENT] {label} 로컬 원본 파일 없음: {source_path}",
                file=sys.stderr,
            )
            raise FileNotFoundError(f"Modal에 올릴 로컬 파일이 없습니다: {source_path}")
        actual_size = source_path.stat().st_size
        if not sha256 or size < 0 or actual_size != size:
            print(
                f"[MODAL_CLIENT] {label} 로컬 파일 명세 오류: source={source_path}, "
                f"sha256={sha256!r}, expected_size={size}, actual_size={actual_size}",
                file=sys.stderr,
            )
            raise ValueError(f"Modal에 올릴 로컬 파일의 검증 정보가 올바르지 않습니다: {source_path}")
        processed_bytes += actual_size
        expected = {"sha256": sha256, "size": size}
        if manifest.get(remote_path) == expected:
            skipped += 1
            continue
        uploads.append((item, remote_path, expected))
    _emit_install_progress(
        "batch_start",
        label=label,
        total_files=len(files),
        total_bytes=processed_bytes,
    )
    if uploads:
        try:
            with volume.batch_upload(force=True) as batch:
                for item, remote_path, expected in uploads:
                    batch.put_file(item["source_path"], f"/{remote_path}")
                    _emit_install_progress(
                        "file_queued",
                        label=label,
                        name=remote_path,
                    )
                    manifest[remote_path] = expected
                encoded = (
                    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
                ).encode("utf-8")
                batch.put_file(io.BytesIO(encoded), manifest_path)
        except Exception as exc:
            print(
                f"[MODAL_CLIENT] {label} 로컬 파일 업로드 실패: "
                f"uploads={len(uploads)}, error={type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            raise
    _emit_install_progress(
        "batch_complete",
        label=label,
        processed_files=len(files),
        processed_bytes=processed_bytes,
        uploaded_files=len(uploads),
        skipped_files=skipped,
    )
    return {"uploaded": len(uploads), "skipped": skipped}


def _list_volume_files(
    volume: modal.Volume,
    *,
    label: str,
    skip_paths: frozenset[str],
) -> list[dict]:
    """볼륨의 파일을 (경로, 크기, mtime)으로 나열한다.

    cloud_direct 에서는 로컬에 사본이 없어 사용자가 볼륨 내용을 확인할 방법이
    없다. 인페인팅에서 겪은 ``lllite_name: '...' not in []`` 류를 진단하려면
    "무엇이 볼륨에 있나"를 볼 수 있어야 한다.
    """

    try:
        entries = volume.listdir("/", recursive=True)
    except (FileNotFoundError, modal.exception.NotFoundError):
        return []
    except Exception as exc:
        print(
            f"[MODAL_CLIENT] 원격 {label} 목록 조회 실패: "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        raise

    files: list[dict] = []
    metadata_count = 0
    for entry in entries:
        entry_type = str(getattr(getattr(entry, "type", None), "name", "") or "")
        if entry_type and entry_type != "FILE":
            continue
        relative = str(getattr(entry, "path", "") or "").replace("\\", "/").lstrip("/")
        if not relative or f"/{relative}" in skip_paths:
            continue
        try:
            safe_path = _safe_remote_path(relative)
        except ValueError as exc:
            print(
                f"[MODAL_CLIENT] 안전하지 않은 원격 {label} 항목 제외: "
                f"path={relative!r}, error={exc}",
                file=sys.stderr,
            )
            continue
        # LoRA Manager 가 모델 옆에 두는 메타데이터다. 매니페스트에 없는 게
        # 정상이므로 '고아'로 세면 진단 화면이 잡음으로 덮인다(실측 6건 중 5건).
        if _is_lora_manager_metadata(safe_path):
            metadata_count += 1
            continue
        files.append(
            {
                "path": safe_path,
                "size": max(0, int(getattr(entry, "size", 0) or 0)),
                "mtime": int(getattr(entry, "mtime", 0) or 0),
            }
        )
    if metadata_count:
        # stdout 은 JSON 결과 전용 채널이다. 진단은 반드시 stderr 로 보낸다.
        print(
            f"[MODAL_CLIENT] 원격 {label} 메타데이터 {metadata_count}개는 "
            "목록에서 제외했습니다(LoRA Manager 부속 파일).",
            file=sys.stderr,
        )
    files.sort(key=lambda item: item["path"].casefold())
    return files


def list_models(payload: dict) -> dict:
    """models·loras 볼륨의 파일 목록 (원격 인벤토리).

    두 볼륨을 함께 본다 — 이 앱은 LoRA 를 별도 볼륨에 두고, 그 라우팅을 틀리면
    업로드는 성공하는데 ComfyUI 목록에는 안 뜨는 조용한 실패가 된다.
    """

    app_name = str(payload["app_name"])
    environment = str(payload["environment"])
    models_volume = modal.Volume.from_name(
        f"{app_name}-models",
        environment_name=environment,
        create_if_missing=False,
    )
    loras_volume = modal.Volume.from_name(
        f"{app_name}-loras",
        environment_name=environment,
        create_if_missing=False,
    )
    models = _list_volume_files(
        models_volume,
        label="모델",
        skip_paths=frozenset({MODEL_SYNC_MANIFEST_PATH}),
    )
    loras = _list_volume_files(
        loras_volume,
        label="LoRA",
        skip_paths=frozenset({LORA_SYNC_MANIFEST_PATH}),
    )
    return {
        "models": models,
        "loras": loras,
        "model_bytes": sum(int(item["size"]) for item in models),
        "lora_bytes": sum(int(item["size"]) for item in loras),
    }


def delete_model_paths(payload: dict) -> dict:
    """지정한 원격 모델/LoRA 파일을 볼륨에서 지운다.

    무엇을 지울지는 **호출자가 정한다.** 이 함수는 경로 안전성만 강제한다.
    '고아를 알아서 지우는' 동작을 여기에 두지 않는 이유는, 매니페스트 밖 파일에
    사용자의 개인 LoRA 가 섞여 있기 때문이다(MODEL_SYNC_DIRECTION.md §4.7 C3).
    """

    raw_models = payload.get("model_paths") or []
    raw_loras = payload.get("lora_paths") or []
    if not isinstance(raw_models, list) or not isinstance(raw_loras, list):
        raise TypeError("삭제 대상 경로는 배열이어야 합니다.")
    if not raw_models and not raw_loras:
        print("[MODAL_CLIENT] 삭제할 원격 모델 목록이 비어 있습니다.", file=sys.stderr)
        raise ValueError("삭제할 원격 모델이 없습니다.")

    app_name = str(payload["app_name"])
    environment = str(payload["environment"])
    results: dict[str, list[str]] = {"deleted_models": [], "deleted_loras": []}

    def _purge(volume: modal.Volume, paths: list, label: str, bucket: str) -> None:
        for raw in dict.fromkeys(str(value) for value in paths):
            safe = _safe_remote_path(raw)
            try:
                volume.remove_file(f"/{safe}", recursive=False)
                results[bucket].append(safe)
            except (FileNotFoundError, modal.exception.NotFoundError):
                print(f"[MODAL_CLIENT] 원격 {label} 삭제 대상 없음: {safe}", file=sys.stderr)
            except Exception as exc:
                print(
                    f"[MODAL_CLIENT] 원격 {label} 삭제 실패: path={safe}, "
                    f"error={type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                traceback.print_exc(file=sys.stderr)
                raise

    if raw_models:
        _purge(
            modal.Volume.from_name(
                f"{app_name}-models",
                environment_name=environment,
                create_if_missing=False,
            ),
            raw_models,
            "모델",
            "deleted_models",
        )
    if raw_loras:
        _purge(
            modal.Volume.from_name(
                f"{app_name}-loras",
                environment_name=environment,
                create_if_missing=False,
            ),
            raw_loras,
            "LoRA",
            "deleted_loras",
        )
    return {
        **results,
        "deleted": len(results["deleted_models"]) + len(results["deleted_loras"]),
    }


def _sync_environment(payload: dict) -> dict:
    app_name = str(payload["app_name"])
    environment = str(payload["environment"])
    models_volume = modal.Volume.from_name(
        f"{app_name}-models",
        environment_name=environment,
        create_if_missing=True,
    )
    loras_volume = modal.Volume.from_name(
        f"{app_name}-loras",
        environment_name=environment,
        create_if_missing=True,
    )
    model_sync = _sync_files(
        models_volume,
        list(payload.get("model_files") or []),
        manifest_path=MODEL_SYNC_MANIFEST_PATH,
        label="모델",
    )
    lora_sync = _sync_files(
        loras_volume,
        list(payload.get("lora_files") or []),
        manifest_path=LORA_SYNC_MANIFEST_PATH,
        label="LoRA",
    )
    return {"model_sync": model_sync, "lora_sync": lora_sync}


def _write_sync_manifest(
    volume: modal.Volume,
    manifest_path: str,
    manifest: dict,
) -> None:
    encoded = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    try:
        with volume.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(encoded), manifest_path)
    except Exception as exc:
        print(
            f"[MODAL_CLIENT] LoRA 동기화 명세 저장 실패: path={manifest_path}, "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        raise


def _lora_volume(payload: dict, *, create_if_missing: bool) -> modal.Volume:
    return modal.Volume.from_name(
        f"{str(payload['app_name'])}-loras",
        environment_name=str(payload["environment"]),
        create_if_missing=create_if_missing,
    )


def _existing_lora_volume(payload: dict) -> modal.Volume:
    """삭제용 LoRA Volume. 없는 Volume·환경의 목록 조회는 '파일 없음'과 구별되지 않으므로 먼저 확인한다."""
    volume = _lora_volume(payload, create_if_missing=False)
    try:
        volume.hydrate()
    except modal.exception.NotFoundError as exc:
        # Volume이 없을 때와 환경 자체가 없을 때 모두 NotFoundError다.
        print(
            "[MODAL_CLIENT] 원격 LoRA Volume 없음: "
            f"volume={payload['app_name']}-loras, environment={payload['environment']}, "
            f"error={exc}",
            file=sys.stderr,
        )
        raise LoraVolumeMissingError(
            f"원격 LoRA Volume이 없습니다: {payload['app_name']}-loras "
            f"(environment={payload['environment']})"
        ) from exc
    return volume


def _video_volume(payload: dict, *, create_if_missing: bool) -> modal.Volume:
    return modal.Volume.from_name(
        f"{str(payload['app_name'])}-videos",
        environment_name=str(payload["environment"]),
        create_if_missing=create_if_missing,
    )


def _is_lora_manager_metadata(path: str) -> bool:
    return str(path).casefold().endswith(LORA_MANAGER_METADATA_SUFFIX)


def _list_lora_volume(volume: modal.Volume) -> dict:
    manifest = _read_sync_manifest(volume, LORA_SYNC_MANIFEST_PATH, "LoRA")
    try:
        entries = volume.listdir("/", recursive=True)
    except (FileNotFoundError, modal.exception.NotFoundError):
        entries = []
    except Exception as exc:
        print(
            f"[MODAL_CLIENT] 원격 LoRA 파일 목록 조회 실패: "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        raise

    files: list[dict] = []
    actual_paths: set[str] = set()
    ignored_metadata_count = 0
    ignored_metadata_bytes = 0
    for entry in entries:
        entry_type = str(getattr(getattr(entry, "type", None), "name", "") or "")
        if entry_type and entry_type != "FILE":
            continue
        relative = str(getattr(entry, "path", "") or "").replace("\\", "/").lstrip("/")
        if not relative or f"/{relative}" == LORA_SYNC_MANIFEST_PATH:
            continue
        try:
            safe_path = _safe_remote_path(relative)
        except ValueError as exc:
            print(
                f"[MODAL_CLIENT] 안전하지 않은 원격 LoRA 항목 제외: "
                f"path={relative!r}, error={exc}",
                file=sys.stderr,
            )
            continue
        if _is_lora_manager_metadata(safe_path):
            ignored_metadata_count += 1
            ignored_metadata_bytes += max(0, int(getattr(entry, "size", 0) or 0))
            continue
        actual_paths.add(safe_path)
        manifest_entry = manifest.get(safe_path)
        if not isinstance(manifest_entry, dict):
            manifest_entry = {}
        files.append(
            {
                "path": safe_path,
                "size": max(0, int(getattr(entry, "size", 0) or 0)),
                "mtime": int(getattr(entry, "mtime", 0) or 0),
                "sha256": str(manifest_entry.get("sha256") or ""),
                "manifest_size": int(manifest_entry.get("size") or -1),
                "tracked": bool(manifest_entry),
            }
        )
    errors = [
        {
            "path": str(path),
            "error": "동기화 명세에는 있으나 실제 원격 파일이 없습니다.",
        }
        for path in manifest
        if path not in actual_paths and not _is_lora_manager_metadata(path)
    ]
    if ignored_metadata_count:
        print(
            "[MODAL_CLIENT] LoRA Manager 메타데이터를 원격 LoRA 목록에서 제외: "
            f"count={ignored_metadata_count}, bytes={ignored_metadata_bytes}",
            file=sys.stderr,
        )
    files.sort(key=lambda item: str(item["path"]).casefold())
    return {
        "files": files,
        "errors": errors,
        "file_count": len(files),
        "tracked_count": sum(1 for item in files if item["tracked"]),
    }


def list_loras(payload: dict) -> dict:
    return _list_lora_volume(_lora_volume(payload, create_if_missing=True))


def _path_in_scopes(path: str, scopes: list[str]) -> bool:
    return any(path == scope or path.startswith(scope + "/") for scope in scopes)


def _lora_delete_target_exists(
    volume: modal.Volume,
    path: str,
    *,
    recursive: bool,
) -> bool:
    """삭제 오류 뒤 Volume을 조회해 대상 또는 하위 항목이 남았는지 확인한다."""
    try:
        entries = volume.listdir("/", recursive=True)
    except Exception as exc:
        print(
            "[MODAL_CLIENT] 원격 LoRA 삭제 대상 재확인 실패: "
            f"path={path}, recursive={recursive}, "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        raise

    for entry in entries:
        remote_path = (
            str(getattr(entry, "path", "") or "")
            .replace("\\", "/")
            .lstrip("/")
            .rstrip("/")
        )
        if remote_path == path or (
            recursive and remote_path.startswith(path + "/")
        ):
            return True
    return False


def _lora_file_metadata(volume: modal.Volume, remote_paths: list[str]) -> dict[str, tuple[int, int]]:
    """원격 LoRA 파일의 (크기, mtime)을 부모 폴더별 목록 한 번으로 얻는다. 없는 파일은 빠진다."""
    metadata: dict[str, tuple[int, int]] = {}
    for parent in sorted({path.rpartition("/")[0] for path in remote_paths}):
        try:
            entries = volume.listdir(f"/{parent}", recursive=False)
        except (FileNotFoundError, modal.exception.NotFoundError):
            continue
        for entry in entries:
            if str(getattr(getattr(entry, "type", None), "name", "") or "") != "FILE":
                continue
            path = str(getattr(entry, "path", "") or "").replace("\\", "/").lstrip("/")
            metadata[path] = (
                max(0, int(getattr(entry, "size", 0) or 0)),
                int(getattr(entry, "mtime", 0) or 0),
            )
    return metadata


def _delete_lora_paths(
    volume: modal.Volume,
    paths: list[str],
    *,
    recursive: bool,
) -> dict:
    normalized = list(dict.fromkeys(_safe_managed_lora_path(path) for path in paths))
    deleted: list[str] = []
    for path in normalized:
        try:
            volume.remove_file(f"/{path}", recursive=recursive)
            deleted.append(path)
        except (FileNotFoundError, modal.exception.NotFoundError):
            print(f"[MODAL_CLIENT] 원격 LoRA 삭제 대상 없음: {path}", file=sys.stderr)
        except modal.exception.InvalidError as exc:
            if not _lora_delete_target_exists(
                volume,
                path,
                recursive=recursive,
            ):
                print(
                    "[MODAL_CLIENT] 원격 LoRA 삭제 오류 후 대상이 이미 없는 것을 확인: "
                    f"path={path}, recursive={recursive}, "
                    f"error={type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                continue
            print(
                "[MODAL_CLIENT] 원격 LoRA 삭제 오류 후에도 대상이 남아 있음: "
                f"path={path}, recursive={recursive}, "
                f"error={type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            raise
        except Exception as exc:
            print(
                f"[MODAL_CLIENT] 원격 LoRA 삭제 실패: path={path}, "
                f"recursive={recursive}, error={type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            raise

    manifest = _read_sync_manifest(volume, LORA_SYNC_MANIFEST_PATH, "LoRA")
    filtered = {
        path: value
        for path, value in manifest.items()
        if not any(path == target or (recursive and path.startswith(target + "/")) for target in normalized)
    }
    if filtered != manifest:
        _write_sync_manifest(volume, LORA_SYNC_MANIFEST_PATH, filtered)
    return {"deleted": deleted, "deleted_count": len(deleted)}


def manage_loras(payload: dict) -> dict:
    mode = str(payload.get("mode") or "").strip().lower()
    if mode not in {"upload", "sync", "delete"}:
        print(f"[MODAL_CLIENT] 지원하지 않는 LoRA 관리 모드: {mode!r}", file=sys.stderr)
        raise ValueError(f"지원하지 않는 LoRA 관리 모드입니다: {mode!r}")
    scopes = list(
        dict.fromkeys(
            _safe_managed_lora_path(str(scope))
            for scope in (payload.get("scopes") or [])
        )
    )
    if not scopes:
        print("[MODAL_CLIENT] LoRA 관리 범위가 비어 있습니다.", file=sys.stderr)
        raise ValueError("원격 LoRA 관리 범위가 비어 있습니다.")

    volume = _lora_volume(payload, create_if_missing=True)
    if mode == "delete":
        current = _list_lora_volume(volume)
        deleted_file_count = sum(
            1
            for item in current["files"]
            if _path_in_scopes(str(item["path"]), scopes)
        )
        deleted = _delete_lora_paths(volume, scopes, recursive=True)
        deleted["deleted_scopes"] = int(deleted.get("deleted_count") or 0)
        deleted["deleted_count"] = deleted_file_count
        return {"mode": mode, "uploaded": 0, "skipped": 0, **deleted}

    files = list(payload.get("lora_files") or [])
    if not files:
        print(f"[MODAL_CLIENT] {mode}할 현재 사용 LoRA 파일이 없습니다.", file=sys.stderr)
        raise ValueError("업로드할 현재 사용 LoRA 파일이 없습니다.")
    for item in files:
        remote_path = _safe_managed_lora_path(str(item.get("remote_path") or ""))
        if not _path_in_scopes(remote_path, scopes):
            print(
                f"[MODAL_CLIENT] 선택 범위 밖의 LoRA 업로드 거부: "
                f"remote={remote_path}, scopes={scopes}",
                file=sys.stderr,
            )
            raise ValueError(f"선택한 관리 범위 밖의 LoRA 파일입니다: {remote_path}")
    sync_result = _sync_files(
        volume,
        files,
        manifest_path=LORA_SYNC_MANIFEST_PATH,
        label="LoRA",
    )
    deleted = {"deleted": [], "deleted_count": 0}
    if mode == "sync":
        desired = {
            _safe_managed_lora_path(str(item.get("remote_path") or ""))
            for item in files
        }
        current = _list_lora_volume(volume)
        extras = [
            str(item["path"])
            for item in current["files"]
            if _path_in_scopes(str(item["path"]), scopes)
            and str(item["path"]) not in desired
        ]
        deleted = _delete_lora_paths(volume, extras, recursive=False) if extras else deleted
    return {"mode": mode, **sync_result, **deleted}


def generate(payload: dict) -> dict:
    # 모델/LoRA 동기화는 수동 install 액션에서만 수행한다. 실행 경로에서는
    # 원격 볼륨을 조회·업로드하지 않고 곧바로 워크플로우를 실행한다.
    input_files = {
        item["remote_name"]: Path(item["source_path"]).read_bytes()
        for item in (payload.get("input_files") or [])
    }
    worker_cls = _worker_cls(payload)
    call = worker_cls().generate.spawn(
        payload["workflow"],
        input_files,
        int(payload.get("timeout_seconds") or 3300),
        list(payload.get("artifact_prefixes") or []),
        bool(payload.get("require_images", True)),
        bool(payload.get("defer_artifacts", False)),
        payload.get("video_job_id"),
        list(payload.get("capture_input_paths") or []),
    )
    call_id = str(getattr(call, "object_id", "") or "").strip()
    if call_id:
        print(
            CALL_ID_PREFIX
            + json.dumps({"call_id": call_id}, ensure_ascii=False, separators=(",", ":")),
            file=sys.stderr,
            flush=True,
        )
    try:
        remote_result = _wait_for_call_with_start_retry_limit(
            call,
            timeout_seconds=int(payload.get("timeout_seconds") or 3300) + 120,
            max_retries=_container_start_max_retries(payload),
            operation="generate",
            stream_progress=True,
            app_log_scope=_startup_app_log_scope(payload, "ComfyWorker"),
        )
    except (ModalContainerStartRetryLimitError, ModalCallWaitTimeoutError):
        # 대기 helper가 이미 terminate_containers=True로 취소했다.
        raise
    except Exception:
        _cancel_function_call(
            call,
            operation="generate",
            terminate_containers=False,
        )
        raise

    output_dir = Path(payload["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for index, image in enumerate(remote_result.get("images") or []):
        target = output_dir / f"{index:03d}-{Path(image['filename']).name}"
        target.write_bytes(image["bytes"])
        outputs.append(
            {
                "path": str(target),
                "filename": image["filename"],
                "content_type": image.get("content_type", "application/octet-stream"),
                "node_id": image.get("node_id", ""),
            }
        )
    if bool(payload.get("require_images", True)) and not outputs:
        raise RuntimeError("Modal ComfyUI가 출력 이미지를 반환하지 않았습니다.")
    # 워커가 Comfy input 폴더에서 회수해 온 파일을 디스크로 내린다.
    captured = []
    captured_root = output_dir / "captured"
    for item in remote_result.get("captured_inputs") or []:
        relative = Path(str(item.get("remote_name") or ""))
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise ValueError(
                f"Modal이 안전하지 않은 회수 경로를 반환했습니다: {relative!s}"
            )
        target = captured_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(item["bytes"])
        captured.append(
            {
                "path": str(target),
                "remote_name": relative.as_posix(),
                "size": int(item.get("size") or target.stat().st_size),
                "sha256": str(item.get("sha256") or ""),
            }
        )
    artifacts = []
    artifact_root = output_dir / "artifacts"
    for artifact in remote_result.get("artifacts") or []:
        relative = Path(str(artifact.get("relative_path") or ""))
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise ValueError(
                f"Modal이 안전하지 않은 LoRA 결과 경로를 반환했습니다: {relative!s}"
            )
        remote_path = _safe_managed_lora_path(
            str(artifact.get("remote_path") or f"SOYA_CHAR_LORA/{relative.as_posix()}")
        )
        expected_size = max(0, int(artifact.get("size") or 0))
        if bool(payload.get("defer_artifacts", False)):
            artifacts.append(
                {
                    "relative_path": relative.as_posix(),
                    "remote_path": remote_path,
                    "size": expected_size,
                }
            )
            continue
        target = artifact_root.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(artifact["bytes"])
        artifacts.append(
            {
                "path": str(target),
                "relative_path": relative.as_posix(),
                "remote_path": remote_path,
                "size": target.stat().st_size,
            }
        )
    video_artifacts = []
    for artifact in remote_result.get("video_artifacts") or []:
        if not isinstance(artifact, dict):
            print(
                "[MODAL_CLIENT:VIDEO] 원격 영상 artifact 형식 오류: "
                f"type={type(artifact).__name__}, value={artifact!r}",
                file=sys.stderr,
            )
            raise TypeError("Modal 영상 artifact는 객체여야 합니다.")
        remote_path = _safe_managed_video_path(
            str(artifact.get("remote_path") or "")
        )
        filename = Path(str(artifact.get("filename") or "")).name
        sha256 = str(artifact.get("sha256") or "").strip().lower()
        try:
            size = int(artifact.get("size"))
        except (TypeError, ValueError) as exc:
            print(
                "[MODAL_CLIENT:VIDEO] 원격 영상 artifact 크기 형식 오류: "
                f"remote={remote_path!r}, size={artifact.get('size')!r}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            raise ValueError("Modal 영상 artifact 크기가 올바르지 않습니다.") from exc
        if (
            not filename
            or not filename.casefold().endswith(".mp4")
            or len(sha256) != 64
            or any(character not in "0123456789abcdef" for character in sha256)
            or size <= 0
        ):
            print(
                "[MODAL_CLIENT:VIDEO] 원격 영상 artifact 메타데이터 오류: "
                f"remote={remote_path!r}, filename={filename!r}, "
                f"size={size}, sha256={sha256!r}",
                file=sys.stderr,
            )
            raise ValueError("Modal 영상 artifact 메타데이터가 올바르지 않습니다.")
        video_artifacts.append(
            {
                "remote_path": remote_path,
                "filename": filename,
                "size": size,
                "sha256": sha256,
                "node_id": str(artifact.get("node_id") or ""),
            }
        )
    if payload.get("video_job_id") and len(video_artifacts) != 1:
        print(
            "[MODAL_CLIENT:VIDEO] 원격 영상 artifact 수 검증 실패: "
            f"job={payload.get('video_job_id')!r}, count={len(video_artifacts)}",
            file=sys.stderr,
        )
        raise RuntimeError("Modal 영상 생성 결과 MP4 artifact가 정확히 하나가 아닙니다.")
    return {
        "prompt_id": remote_result.get("prompt_id"),
        "outputs": outputs,
        "face_positions": list(remote_result.get("face_positions") or []),
        "text_positions": list(remote_result.get("text_positions") or []),
        "mask_url": remote_result.get("mask_url") or "",
        "moss_mask_chars": list(remote_result.get("moss_mask_chars") or []),
        "moss_mask_entries": list(remote_result.get("moss_mask_entries") or []),
        "artifacts": artifacts,
        "video_artifacts": video_artifacts,
        "text_outputs": list(remote_result.get("text_outputs") or []),
        "captured_inputs": captured,
    }


def download_lora_artifacts(payload: dict) -> dict:
    artifacts = payload.get("artifacts") or []
    if not isinstance(artifacts, list) or not artifacts:
        print("[MODAL_CLIENT] 다운로드할 LoRA artifact 목록이 비어 있습니다.", file=sys.stderr)
        raise ValueError("다운로드할 Modal LoRA artifact가 없습니다.")
    output_dir_raw = str(payload.get("output_dir") or "").strip()
    if not output_dir_raw:
        print("[MODAL_CLIENT] LoRA 다운로드 output_dir가 비어 있습니다.", file=sys.stderr)
        raise ValueError("Modal LoRA 다운로드 폴더가 비어 있습니다.")
    output_dir = Path(output_dir_raw)
    output_dir.mkdir(parents=True, exist_ok=True)
    volume = _lora_volume(payload, create_if_missing=False)

    normalized: list[dict] = []
    total_bytes = 0
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            print(
                "[MODAL_CLIENT] LoRA 다운로드 artifact 형식 오류: "
                f"type={type(artifact).__name__}, value={artifact!r}",
                file=sys.stderr,
            )
            raise TypeError("Modal LoRA 다운로드 artifact는 객체여야 합니다.")
        remote_path = _safe_managed_lora_path(str(artifact.get("remote_path") or ""))
        relative_path = _safe_remote_path(str(artifact.get("relative_path") or ""))
        expected_size = max(0, int(artifact.get("size") or 0))
        normalized.append(
            {
                "remote_path": remote_path,
                "relative_path": relative_path,
                "size": expected_size,
            }
        )
        total_bytes += expected_size

    # 읽기 전에 (크기, mtime)을 기록한다. 다운로드 중이나 뒤에 다시 쓰인 파일은 mtime이
    # 달라져 검증 삭제 대상에서 빠진다.
    remote_metadata = _lora_file_metadata(volume, [item["remote_path"] for item in normalized])
    _emit_download_progress(
        "batch_start",
        total_files=len(normalized),
        total_bytes=total_bytes,
    )
    downloaded_bytes = 0
    downloaded: list[dict] = []
    for index, artifact in enumerate(normalized, start=1):
        relative = Path(artifact["relative_path"])
        target = output_dir.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        part_path = target.with_name(f".{target.name}.part")
        part_path.unlink(missing_ok=True)
        file_bytes = 0
        file_digest = hashlib.sha256()
        _emit_download_progress(
            "file_start",
            index=index,
            total_files=len(normalized),
            name=artifact["relative_path"],
            file_bytes=0,
            file_size=artifact["size"],
            downloaded_bytes=downloaded_bytes,
            total_bytes=total_bytes,
        )
        try:
            with part_path.open("wb") as handle:
                for chunk in volume.read_file(f"/{artifact['remote_path']}"):
                    if not isinstance(chunk, bytes):
                        raise TypeError(
                            f"Modal Volume 다운로드 chunk가 bytes가 아닙니다: "
                            f"type={type(chunk).__name__}"
                        )
                    handle.write(chunk)
                    file_digest.update(chunk)
                    chunk_size = len(chunk)
                    file_bytes += chunk_size
                    downloaded_bytes += chunk_size
                    _emit_download_progress(
                        "chunk",
                        index=index,
                        total_files=len(normalized),
                        name=artifact["relative_path"],
                        file_bytes=file_bytes,
                        file_size=artifact["size"],
                        downloaded_bytes=downloaded_bytes,
                        total_bytes=total_bytes,
                    )
            if file_bytes != artifact["size"]:
                print(
                    "[MODAL_CLIENT] LoRA 다운로드 크기 검증 실패: "
                    f"remote={artifact['remote_path']}, expected={artifact['size']}, "
                    f"actual={file_bytes}",
                    file=sys.stderr,
                )
                raise RuntimeError(
                    f"Modal LoRA 다운로드 크기가 다릅니다: {artifact['relative_path']}"
                )
            part_path.replace(target)
        except Exception as exc:
            part_path.unlink(missing_ok=True)
            print(
                "[MODAL_CLIENT] LoRA artifact 다운로드 실패: "
                f"remote={artifact['remote_path']}, target={target}, "
                f"error={type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            raise
        listed_size, listed_mtime = remote_metadata.get(artifact["remote_path"], (-1, 0))
        downloaded.append(
            {
                **artifact,
                "path": str(target),
                "sha256": file_digest.hexdigest(),
                "mtime": listed_mtime if listed_size == artifact["size"] else 0,
            }
        )
        _emit_download_progress(
            "file_complete",
            index=index,
            total_files=len(normalized),
            name=artifact["relative_path"],
            file_bytes=file_bytes,
            file_size=artifact["size"],
            downloaded_bytes=downloaded_bytes,
            total_bytes=total_bytes,
        )
    _emit_download_progress(
        "batch_complete",
        total_files=len(normalized),
        total_bytes=total_bytes,
        downloaded_bytes=downloaded_bytes,
    )
    return {"artifacts": downloaded}


def download_video_artifact(payload: dict) -> dict:
    artifact = payload.get("artifact")
    if not isinstance(artifact, dict):
        print(
            "[MODAL_CLIENT:VIDEO] 다운로드할 영상 artifact 형식 오류: "
            f"type={type(artifact).__name__}, value={artifact!r}",
            file=sys.stderr,
        )
        raise TypeError("다운로드할 Modal 영상 artifact가 올바르지 않습니다.")
    output_dir_raw = str(payload.get("output_dir") or "").strip()
    if not output_dir_raw:
        print("[MODAL_CLIENT:VIDEO] 영상 다운로드 output_dir가 비어 있습니다.", file=sys.stderr)
        raise ValueError("Modal 영상 다운로드 폴더가 비어 있습니다.")
    remote_path = _safe_managed_video_path(str(artifact.get("remote_path") or ""))
    filename = Path(str(artifact.get("filename") or "")).name
    expected_sha256 = str(artifact.get("sha256") or "").strip().lower()
    try:
        expected_size = int(artifact.get("size"))
    except (TypeError, ValueError) as exc:
        print(
            "[MODAL_CLIENT:VIDEO] 영상 다운로드 크기 형식 오류: "
            f"remote={remote_path!r}, size={artifact.get('size')!r}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        raise ValueError("Modal 영상 artifact 크기가 올바르지 않습니다.") from exc
    if (
        not filename
        or not filename.casefold().endswith(".mp4")
        or len(expected_sha256) != 64
        or any(character not in "0123456789abcdef" for character in expected_sha256)
        or expected_size <= 0
    ):
        print(
            "[MODAL_CLIENT:VIDEO] 영상 다운로드 메타데이터 오류: "
            f"remote={remote_path!r}, filename={filename!r}, "
            f"size={expected_size}, sha256={expected_sha256!r}",
            file=sys.stderr,
        )
        raise ValueError("Modal 영상 artifact 메타데이터가 올바르지 않습니다.")

    output_dir = Path(output_dir_raw).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / filename
    part_path = target.with_name(f".{target.name}.part")
    part_path.unlink(missing_ok=True)
    volume = _video_volume(payload, create_if_missing=False)
    digest = hashlib.sha256()
    downloaded_size = 0
    try:
        with part_path.open("xb") as handle:
            for chunk in volume.read_file(f"/{remote_path}"):
                if not isinstance(chunk, bytes):
                    raise TypeError(
                        "Modal Video Volume 다운로드 chunk가 bytes가 아닙니다: "
                        f"type={type(chunk).__name__}"
                    )
                handle.write(chunk)
                digest.update(chunk)
                downloaded_size += len(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        actual_sha256 = digest.hexdigest()
        if downloaded_size != expected_size or actual_sha256 != expected_sha256:
            print(
                "[MODAL_CLIENT:VIDEO] MP4 다운로드 검증 실패: "
                f"remote={remote_path!r}, expected_size={expected_size}, "
                f"actual_size={downloaded_size}, expected_sha256={expected_sha256}, "
                f"actual_sha256={actual_sha256}",
                file=sys.stderr,
            )
            raise RuntimeError("Modal MP4 다운로드의 크기 또는 SHA256이 일치하지 않습니다.")
        part_path.replace(target)
    except Exception as exc:
        part_path.unlink(missing_ok=True)
        print(
            "[MODAL_CLIENT:VIDEO] MP4 artifact 다운로드 실패: "
            f"remote={remote_path!r}, target={target}, "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        raise
    print(
        "[MODAL_CLIENT:VIDEO] MP4 다운로드 및 검증 완료: "
        f"remote={remote_path!r}, bytes={downloaded_size}, sha256={expected_sha256}",
        file=sys.stderr,
    )
    return {
        "artifact": {
            "path": str(target),
            "remote_path": remote_path,
            "filename": filename,
            "size": downloaded_size,
            "sha256": expected_sha256,
            "node_id": str(artifact.get("node_id") or ""),
        }
    }


def cancel_call(payload: dict) -> dict:
    call_id = str(payload.get("call_id") or "").strip()
    if not call_id:
        raise ValueError("취소할 Modal 호출 ID가 필요합니다.")
    terminate_containers = bool(payload.get("terminate_containers", True))
    call = modal.FunctionCall.from_id(call_id)
    call.cancel(terminate_containers=terminate_containers)
    return {
        "cancelled": True,
        "call_id": call_id,
        "terminate_containers": terminate_containers,
    }


def convert_workflow(payload: dict) -> dict:
    # 변환은 동기화 없이 원격 ComfyUI에 바로 맡긴다. 모델 동기화는 수동 install 경로에서만.
    worker_cls = _worker_cls(payload)
    timeout_seconds = max(30, min(int(payload.get("timeout_seconds") or 600), 900))
    call = worker_cls().convert.spawn(payload["workflow"])
    try:
        return _wait_for_call_with_start_retry_limit(
            call,
            timeout_seconds=timeout_seconds,
            max_retries=_container_start_max_retries(payload),
            operation="convert_workflow",
            app_log_scope=_startup_app_log_scope(payload, "ComfyWorker"),
        )
    except (ModalContainerStartRetryLimitError, ModalCallWaitTimeoutError):
        # 대기 helper가 이미 terminate_containers=True로 취소했다.
        raise
    except Exception:
        _cancel_function_call(
            call,
            operation="convert_workflow",
            terminate_containers=False,
        )
        raise


def update_autoscaler(payload: dict) -> dict:
    max_containers = int(payload["max_containers"])
    scaledown_window = int(payload["scaledown_window_seconds"])
    raw_worker_min = payload.get("worker_min_containers", 0)
    if isinstance(raw_worker_min, bool):
        raise ValueError("Modal 작업 워커 최소 컨테이너 수는 정수여야 합니다.")
    try:
        worker_min_containers = int(raw_worker_min)
        if isinstance(raw_worker_min, float) and not raw_worker_min.is_integer():
            raise ValueError("정수가 아닌 실수는 허용되지 않습니다.")
        if (
            isinstance(raw_worker_min, str)
            and raw_worker_min.strip() != str(worker_min_containers)
        ):
            raise ValueError("정수 문자열 형식이 아닙니다.")
    except (TypeError, ValueError, OverflowError) as exc:
        print(
            "[MODAL_CLIENT] 작업 워커 최소 컨테이너 수 검증 실패: "
            f"value={raw_worker_min!r}, error={exc}",
            file=sys.stderr,
        )
        traceback.print_exc()
        raise ValueError("Modal 작업 워커 최소 컨테이너 수는 정수여야 합니다.") from exc
    if not 1 <= max_containers <= 10:
        raise ValueError("Modal 최대 컨테이너 수는 1~10 사이여야 합니다.")
    if not 0 <= worker_min_containers <= max_containers:
        raise ValueError(
            "Modal 작업 워커 최소 컨테이너 수는 0 이상이며 최대 컨테이너 수 이하여야 합니다."
        )
    if not 2 <= scaledown_window <= 1200:
        raise ValueError("Modal 유휴 종료 시간은 2~1200초 사이여야 합니다.")
    probe_autoscaler_options = {
        "min_containers": 0,
        "max_containers": max_containers,
        "scaledown_window": scaledown_window,
    }
    probe = _dynamic_worker_function(payload, "gpu_probe")
    probe.update_autoscaler(**probe_autoscaler_options)

    worker = _worker_cls(payload)()
    worker.update_autoscaler(
        min_containers=worker_min_containers,
        max_containers=max_containers,
        scaledown_window=scaledown_window,
    )
    return {
        "updated": ["gpu_probe", "ComfyWorker"],
        "min_containers": worker_min_containers,
        "max_containers": max_containers,
        "scaledown_window_seconds": scaledown_window,
    }


def _deploy_meta_dict(payload: dict, *, create_if_missing: bool) -> modal.Dict:
    return modal.Dict.from_name(
        f"{payload['app_name']}-deploy-meta",
        environment_name=str(payload["environment"]),
        create_if_missing=create_if_missing,
    )


def write_deploy_meta(payload: dict) -> dict:
    meta = payload.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("배포 메타데이터(meta)는 객체여야 합니다.")
    _deploy_meta_dict(payload, create_if_missing=True).put("worker", meta)
    return {"written": True}


def runtime_stats(payload: dict) -> dict:
    worker_cls = _worker_cls(payload)
    stats = worker_cls().generate.get_current_stats()
    deploy_meta = None
    try:
        raw_meta = _deploy_meta_dict(payload, create_if_missing=False).get("worker")
        if isinstance(raw_meta, dict):
            deploy_meta = raw_meta
    except (FileNotFoundError, KeyError, modal.exception.NotFoundError):
        deploy_meta = None
    except Exception as exc:
        print(
            "[MODAL_CLIENT] 배포 메타데이터 조회 실패(무시): "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        deploy_meta = None
    return {
        "backlog": int(stats.backlog),
        "num_total_runners": int(stats.num_total_runners),
        "num_running_inputs": int(stats.num_running_inputs),
        "input_headroom": int(stats.input_headroom),
        "deploy_meta": deploy_meta,
    }


def gpu_probe(payload: dict) -> dict:
    probe = _dynamic_worker_function(payload, "gpu_probe")
    call = probe.spawn()
    try:
        return _wait_for_call_with_start_retry_limit(
            call,
            timeout_seconds=900,
            max_retries=_container_start_max_retries(payload),
            operation="gpu_probe",
            app_log_scope=_startup_app_log_scope(payload, "gpu_probe", probe),
        )
    except (ModalContainerStartRetryLimitError, ModalCallWaitTimeoutError):
        # 대기 helper가 이미 terminate_containers=True로 취소했다.
        raise
    except Exception:
        _cancel_function_call(
            call,
            operation="gpu_probe",
            terminate_containers=False,
        )
        raise


def web_url(payload: dict) -> dict:
    """ComfyUI 웹 UI 공개 URL을 Modal에서 조회한다.

    comfy_web_server가 아직 배포되지 않았거나 Server 엔드포인트가 아니면
    get_url()이 None 을 반환하거나 NotFoundError 를 일으킨다(후자는
    _error_reason 이 app_not_deployed 로 매핑).
    """
    server = _web_server(payload)
    return {"url": server.get_url()}


async def _try_app_list_runners(
    client: "_Client",
    app_name: str,
    environment: str,
) -> int | None:
    """best-effort AppList probe. 성공 시 n_running_tasks, 실패/미조회 시 None.

    IMPORTANT: ``n_running_tasks``는 APP-level 통계이지 comfy_web_server 특정
    값이 아니다. 이 값이 WebUI 실행 여부를 의미하려면 SOYA_MODAL_WEB_APP_NAME가
    WebUI 전용 App이어야 한다(나중에 다른 작업을 같은 App에 넣으면 오판한다).

    Modal은 공개 Python API로 Server의 현재 replica 수를 제공하지 않는다
    (``modal.Server`` 공개 API는 get_url/autoscaler/logs 정도). 따라서 공식
    CLI(``modal app list``)가 내부적으로 쓰는 동일한 AppList gRPC를 직접
    호출한다. 이 경로는 공개·안정 API가 아니므로 Modal SDK 버전업 시 깨질 수
    있고, 그 경우 이 probe만 None 처리해 호출자가 안전 퇴각하도록 격리했다.
    향후 Modal이 Server용 공개 stats API를 제공하면 이 함수만 교체하면 된다.
    """
    try:
        response = await client.stub.AppList(
            api_pb2.AppListRequest(environment_name=environment)
        )
    except Exception as exc:
        print(
            f"[MODAL_CLIENT] AppList 호출 실패(runner probe 사용 불가): "
            f"app={app_name}, error={type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        return None
    for app_stats in response.apps:
        if (
            str(app_stats.description) == app_name
            and int(app_stats.state) == api_pb2.APP_STATE_DEPLOYED
        ):
            return int(app_stats.n_running_tasks)
    print(
        f"[MODAL_CLIENT] 배포된 웹 Server App 통계 누락(미추적): "
        f"app={app_name}, environment={environment}",
        file=sys.stderr,
    )
    return None


async def _web_server_status_async(payload: dict) -> dict:
    """한 Modal 클라이언트에서 Server URL(필수)과 컨테이너 수(best-effort)를 읽는다.

    공개 ``modal.Server.get_url()``을 진실의 기본값으로 먼저 조회해 url/deployed를
    확정한다. 그 뒤 AppList probe로 running 컨테이너 수를 보강하되, probe는
    best-effort라 실패해도 url/deployed를 버리지 않고 runners=None으로 돌려준다.
    """
    app_name = _web_app_name(payload)
    environment = str(payload["environment"])
    client = await _Client.from_env()
    # 공개 ``modal.Server``는 동기 래퍼라 같은 프로세스에서 별도 asyncio.run과
    # 섞으면 SDK 실행 루프가 교착될 수 있다. 이미 생성한 비동기 클라이언트를
    # 내부 Server 객체에도 전달해 URL과 App 통계를 단일 루프에서 조회한다.
    server = _Server.from_name(
        app_name,
        "comfy_web_server",
        environment_name=environment,
        client=client,
    )
    # 1. get_url (공개 API, 필수) — 미배포면 None 또는 NotFoundError.
    try:
        url = await server.get_url()
    except modal.exception.NotFoundError as exc:
        # 웹 App은 사용자가 명시적으로 시작하기 전이나 종료한 뒤에는 존재하지
        # 않는 것이 정상 상태다. subprocess 자체를 실패시키면 짧은 상태 폴링마다
        # 같은 traceback이 상위 서버 로그에 반복 노출되므로 조용히 stopped로 돌려준다.
        print(
            f"[MODAL_CLIENT] 웹 App 미배포: app={app_name}, "
            f"environment={environment}, error={type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return {
            "url": None,
            "deployed": False,
            "runners": None,
            "app_name": app_name,
        }
    if not url:
        # get_url이 None을 반환하는 미배포 케이스.
        return {
            "url": None,
            "deployed": False,
            "runners": None,
            "app_name": app_name,
        }
    # 2. AppList best-effort probe — 실패해도 url/deployed는 살린다.
    runners = await _try_app_list_runners(client, app_name, environment)
    return {
        "url": url,
        "deployed": True,
        "runners": runners,
        "app_name": app_name,
    }


def _web_server_status(payload: dict) -> dict:
    return asyncio.run(_web_server_status_async(payload))


def web_status(payload: dict) -> dict:
    """웹 전용 App을 기동하지 않고 URL과 현재 Server task 수를 조회한다.

    ``deployed``/``runners``(int|None)가 새 필드이고, ``num_total_runners`` 등
    레거시 필드는 기존 _remote_web_status 호환을 위해 runners 기반으로 채운다.
    runners가 None이면 레거시 통계는 0으로 내려주되, 새 필드로 None임을 구분한다.
    """
    app_name = _web_app_name(payload)
    # Modal Server의 내부 Function에는 get_current_stats()가 노출되어 있어도
    # 호출하면 ConflictError가 난다. App task 수로 GPU 컨테이너 상태를 읽는다.
    stats = _web_server_status(payload)
    url = stats.get("url")
    deployed = bool(stats.get("deployed"))
    runners = stats.get("runners")
    runners_value = int(runners) if runners is not None else 0
    return {
        "url": url,
        "deployed": deployed,
        "runners": runners,
        "app_name": app_name,
        # 레거시 필드(_remote_web_status 호환). Server는 Function input 큐를
        # 쓰지 않으므로 running_inputs/backlog는 항상 0이다.
        "backlog": 0,
        "num_total_runners": runners_value,
        "num_running_inputs": 0,
    }


def _log_source(file_descriptor: int) -> str:
    if file_descriptor == api_pb2.FILE_DESCRIPTOR_STDOUT:
        return "stdout"
    if file_descriptor == api_pb2.FILE_DESCRIPTOR_STDERR:
        return "stderr"
    return "system"


async def _tail_deployed_app_logs(
    client: _Client,
    *,
    app_name: str,
    environment: str,
    app_role: str,
    entries: int,
    since: datetime | None = None,
) -> list[dict]:
    deployed = await client.stub.AppGetByDeploymentName(
        api_pb2.AppGetByDeploymentNameRequest(
            name=app_name,
            environment_name=environment,
        )
    )
    app_id = str(deployed.app_id or "")
    if not app_id:
        raise modal.exception.NotFoundError(
            f"Modal App이 배포되어 있지 않습니다: app={app_name}"
        )
    return await _app_log_records(
        client,
        app_id=app_id,
        app_name=app_name,
        app_role=app_role,
        entries=entries,
        since=since,
    )


async def _app_log_records(
    client: _Client,
    *,
    app_id: str,
    app_name: str,
    app_role: str,
    entries: int,
    since: datetime | None = None,
    until: datetime | None = None,
) -> list[dict]:
    """App 로그를 화면/감시용 레코드로 바꾼다. since가 있으면 한 번만 조회한다."""
    function_names: dict[str, str] = {}
    try:
        layout = await client.stub.AppGetLayout(
            api_pb2.AppGetLayoutRequest(app_id=app_id)
        )
        function_names = {
            str(function_id): str(name)
            for name, function_id in layout.app_layout.function_ids.items()
        }
    except Exception as exc:
        print(
            f"[MODAL_CLIENT] 로그 함수 이름 조회 실패: app={app_name}, "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)

    records: list[dict] = []
    async for batch in tail_logs(
        client,
        app_id,
        entries,
        since=since,
        until=until,
        filters=LogsFilters(),
    ):
        function_id = str(batch.function_id or batch.root_function_id or "")
        root_function_id = str(batch.root_function_id or "")
        # with_options로 만든 동적 함수는 별도 function_id를 쓰므로 원본 함수 id로도 찾는다.
        function_name = function_names.get(function_id, "") or function_names.get(
            root_function_id, ""
        )
        for item in batch.items:
            message = str(item.data or "").replace("\x00", "").rstrip("\r\n")
            if not message:
                continue
            timestamp = (
                float(item.timestamp_ns) / 1_000_000_000
                if item.timestamp_ns
                else float(item.timestamp or 0.0)
            )
            source = _log_source(int(item.file_descriptor))
            if app_role == "web" or function_name == "comfy_web_server":
                category = "web"
            elif function_name == "gpu_probe":
                category = "diagnostic"
            elif not function_id and source == "system":
                category = "deployment"
            else:
                category = "jobs"
            records.append(
                {
                    "time": timestamp,
                    "timestamp": datetime.fromtimestamp(
                        timestamp or 0.0,
                        timezone.utc,
                    ).isoformat(),
                    "source": source,
                    "category": category,
                    "app_role": app_role,
                    "app_name": app_name,
                    "app_id": app_id,
                    "function_id": function_id,
                    "root_function_id": root_function_id,
                    "function_name": function_name,
                    "container_id": str(item.container_id or batch.task_id or ""),
                    "function_call_id": str(item.function_call_id or ""),
                    "message": message,
                }
            )
    return records


def _app_log_record_matches_function(
    record: Mapping[str, Any],
    function_names: tuple[str, ...],
    function_ids: tuple[str, ...],
) -> bool:
    """App 로그 레코드가 감시 중인 함수(클래스면 그 메서드 포함)의 것인지 판정한다."""
    record_ids = {
        str(record.get("function_id") or ""),
        str(record.get("root_function_id") or ""),
    } - {""}
    if record_ids.intersection(function_ids):
        return True
    record_name = str(record.get("function_name") or "")
    return any(
        record_name == name or record_name.startswith(f"{name}.")
        for name in function_names
        if name
    )


async def _startup_app_log_observations_async(
    app_name: str,
    environment: str,
    function_names: tuple[str, ...],
    function_ids: tuple[str, ...],
    since_timestamp: float,
) -> CallLogObservations:
    async def read_records() -> list[dict]:
        client = await _Client.from_env()
        return await _tail_deployed_app_logs(
            client,
            app_name=app_name,
            environment=environment,
            app_role="worker",
            entries=CALL_START_LOG_TAIL_ENTRIES,
            # 시작 시각을 하한으로 주면 tail_logs가 창을 넓혀 가며 여러 번 조회하지 않는다.
            since=datetime.fromtimestamp(since_timestamp, timezone.utc),
        )

    records = await asyncio.wait_for(
        read_records(),
        timeout=STARTUP_APP_LOG_TIMEOUT_SECONDS,
    )
    return _startup_observations_from_app_records(
        records,
        function_names,
        function_ids,
        since_timestamp,
    )


def _startup_observations_from_app_records(
    records: list[dict],
    function_names: tuple[str, ...],
    function_ids: tuple[str, ...],
    since_timestamp: float,
) -> CallLogObservations:
    observations = CallLogObservations()
    for record in records:
        timestamp = _log_timestamp_seconds(record.get("time"))
        if timestamp < since_timestamp:
            continue
        if not _app_log_record_matches_function(record, function_names, function_ids):
            continue
        _record_startup_failure_log(
            observations,
            timestamp=timestamp,
            message=str(record.get("message") or ""),
            source=str(record.get("source") or ""),
            container_id=str(record.get("container_id") or ""),
        )
    return observations


# 동기 Modal API(FunctionCall.get 등)가 이미 쓰는 SDK 이벤트 루프와 클라이언트에서
# 실행해야 별도 asyncio.run 루프와 섞여 교착되지 않는다.
_startup_app_log_observations = synchronize_api(_startup_app_log_observations_async)


async def _runtime_logs_async(payload: dict) -> dict:
    environment = str(payload["environment"])
    requested = max(20, min(int(payload.get("entries") or 300), 1000))
    client = await _Client.from_env()
    app_specs = (
        (str(payload["app_name"]), "worker"),
        (_web_app_name(payload), "web"),
    )
    logs: list[dict] = []
    errors: list[dict] = []
    for app_name, app_role in app_specs:
        try:
            logs.extend(
                await _tail_deployed_app_logs(
                    client,
                    app_name=app_name,
                    environment=environment,
                    app_role=app_role,
                    entries=requested,
                )
            )
        except modal.exception.NotFoundError as exc:
            errors.append(
                {
                    "app_name": app_name,
                    "app_role": app_role,
                    "reason": "app_not_deployed",
                    "error": str(exc),
                }
            )
        except Exception as exc:
            print(
                f"[MODAL_CLIENT] App 로그 조회 실패: app={app_name}, "
                f"error={type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            errors.append(
                {
                    "app_name": app_name,
                    "app_role": app_role,
                    "reason": _error_reason(exc),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    logs.sort(key=lambda item: (float(item.get("time") or 0.0), item.get("app_name", "")))
    if len(logs) > requested:
        logs = logs[-requested:]
    return {"logs": logs, "errors": errors, "limit": requested}


def runtime_logs(payload: dict) -> dict:
    return asyncio.run(_runtime_logs_async(payload))


def delete_lora_prefix(payload: dict) -> dict:
    prefix = _safe_managed_lora_path(payload["remote_prefix"])
    volume = _existing_lora_volume(payload)
    _delete_lora_paths(volume, [prefix], recursive=True)
    return {"deleted_prefix": prefix}


def delete_lora_paths(payload: dict) -> dict:
    raw_paths = payload.get("remote_paths") or []
    if not isinstance(raw_paths, list) or not raw_paths:
        print("[MODAL_CLIENT] 삭제할 원격 LoRA 파일 목록이 비어 있습니다.", file=sys.stderr)
        raise ValueError("삭제할 원격 LoRA 파일이 없습니다.")
    paths = [_safe_managed_lora_path(str(path)) for path in raw_paths]
    volume = _existing_lora_volume(payload)
    return _delete_lora_paths(volume, paths, recursive=False)


def delete_lora_artifacts(payload: dict) -> dict:
    """다운로드한 내용과 현재 원격 파일이 같을 때만 정확한 파일을 삭제한다.

    다운로드 때 기록한 (크기, mtime)이 현재 폴더 목록과 같으면 내용을 다시 읽지 않는다.
    mtime 기록이 없는 항목만 해시로 확인한다. 시간 예산을 넘긴 파일은 pending으로
    돌려주고, 이미 지운 파일은 다음 호출의 목록에서 빠지므로 진행이 호출 사이에 이어진다.
    partial_ok가 없으면(이전 서비스) pending을 실패로 알려 outbox가 항목을 유지하게 한다.
    """
    raw_artifacts = payload.get("remote_artifacts") or []
    if not isinstance(raw_artifacts, list) or not raw_artifacts:
        print("[MODAL_CLIENT] 검증 삭제할 원격 LoRA 목록이 비어 있습니다.", file=sys.stderr)
        raise ValueError("검증 삭제할 원격 LoRA 목록이 없습니다.")
    started = time.monotonic()
    deadline = started + LORA_DELETE_VERIFY_BUDGET_SECONDS
    delete_deadline = started + LORA_DELETE_TOTAL_BUDGET_SECONDS
    volume = _existing_lora_volume(payload)
    remote_metadata = _lora_file_metadata(
        volume,
        [
            _safe_managed_lora_path(str(artifact.get("remote_path") or ""))
            for artifact in raw_artifacts
            if isinstance(artifact, dict)
        ],
    )
    batch: list[str] = []
    deleted: list[str] = []
    skipped_changed: list[str] = []
    already_missing: list[str] = []
    pending: list[str] = []

    def delete_batch() -> None:
        # 확인을 마친 묶음은 차는 대로 지워, 예산 끝의 느린 파일 하나가 이번 호출의
        # 진행을 되돌리지 않게 한다. 첫 묶음은 항상 지워 호출마다 진행이 남는다.
        if not batch:
            return
        if deleted and time.monotonic() >= delete_deadline:
            pending.extend(batch)
        else:
            removed = set(_delete_lora_paths(volume, batch, recursive=False)["deleted"])
            deleted.extend(path for path in batch if path in removed)
            # 확인 뒤 삭제 전에 사라진 파일은 이미 없는 것으로 센다.
            already_missing.extend(path for path in batch if path not in removed)
        batch.clear()

    for artifact in raw_artifacts:
        if not isinstance(artifact, dict):
            print(
                "[MODAL_CLIENT] 검증 삭제 artifact 형식 오류: "
                f"type={type(artifact).__name__}, value={artifact!r}",
                file=sys.stderr,
            )
            raise TypeError("검증 삭제할 원격 LoRA artifact는 객체여야 합니다.")
        remote_path = _safe_managed_lora_path(str(artifact.get("remote_path") or ""))
        expected_sha256 = str(artifact.get("sha256") or "").strip().lower()
        expected_size = int(artifact.get("size") or 0)
        if len(expected_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in expected_sha256
        ) or expected_size < 0:
            print(
                "[MODAL_CLIENT] 검증 삭제 메타데이터 형식 오류: "
                f"path={remote_path}, sha256={expected_sha256!r}, "
                f"size={expected_size}",
                file=sys.stderr,
            )
            raise ValueError(f"원격 LoRA 삭제 검증 정보가 올바르지 않습니다: {remote_path}")
        expected_mtime = int(artifact.get("mtime") or 0)
        listed = remote_metadata.get(remote_path)
        if listed is None:
            print(
                f"[MODAL_CLIENT] 원격 LoRA 검증 삭제 대상이 이미 없음: {remote_path}",
                file=sys.stderr,
            )
            already_missing.append(remote_path)
            continue
        if listed[0] != expected_size or (expected_mtime and listed[1] != expected_mtime):
            print(
                "[MODAL_CLIENT] 원격 LoRA가 다운로드 뒤 변경되어 삭제 생략: "
                f"path={remote_path}, expected_size={expected_size}, "
                f"listed_size={listed[0]}, expected_mtime={expected_mtime}, "
                f"listed_mtime={listed[1]}",
                file=sys.stderr,
            )
            skipped_changed.append(remote_path)
            continue
        if expected_mtime:
            batch.append(remote_path)
            if len(batch) >= LORA_DELETE_CHUNK_FILES:
                delete_batch()
            continue
        if time.monotonic() >= deadline:
            pending.append(remote_path)
            continue
        digest = hashlib.sha256()
        actual_size = 0
        try:
            for chunk in volume.read_file(f"/{remote_path}"):
                if not isinstance(chunk, bytes):
                    raise TypeError(
                        f"Modal Volume 검증 chunk가 bytes가 아닙니다: "
                        f"type={type(chunk).__name__}"
                    )
                digest.update(chunk)
                actual_size += len(chunk)
        except (FileNotFoundError, modal.exception.NotFoundError):
            print(
                f"[MODAL_CLIENT] 원격 LoRA 검증 삭제 대상이 이미 없음: {remote_path}",
                file=sys.stderr,
            )
            already_missing.append(remote_path)
            continue
        except Exception as exc:
            print(
                "[MODAL_CLIENT] 원격 LoRA 삭제 전 검증 실패: "
                f"path={remote_path}, error={type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            raise
        actual_sha256 = digest.hexdigest()
        if actual_size != expected_size or actual_sha256 != expected_sha256:
            print(
                "[MODAL_CLIENT] 원격 LoRA가 다음 학습에서 변경되어 삭제 생략: "
                f"path={remote_path}, expected_size={expected_size}, "
                f"actual_size={actual_size}, expected_sha256={expected_sha256}, "
                f"actual_sha256={actual_sha256}",
                file=sys.stderr,
            )
            skipped_changed.append(remote_path)
            continue
        batch.append(remote_path)
        if len(batch) >= LORA_DELETE_CHUNK_FILES:
            delete_batch()
    delete_batch()
    if pending and not payload.get("partial_ok"):
        print(
            "[MODAL_CLIENT] 원격 LoRA 검증 삭제 시간 예산 초과: "
            f"deleted={len(deleted)}, pending={len(pending)}",
            file=sys.stderr,
        )
        raise TimeoutError(
            f"원격 LoRA 검증 삭제를 나눠 진행 중입니다: 이번 호출 삭제 {len(deleted)}개, "
            f"남은 파일 {len(pending)}개는 다음 시도에서 확인합니다."
        )
    return {
        "deleted": deleted,
        "deleted_count": len(deleted),
        "skipped_changed": skipped_changed,
        "already_missing": already_missing,
        "pending": pending,
    }


def delete_video_artifacts(payload: dict) -> dict:
    """로컬 다운로드와 동일한 원격 MP4만 Video Volume에서 삭제한다."""

    raw_artifacts = payload.get("remote_artifacts") or []
    if not isinstance(raw_artifacts, list) or not raw_artifacts:
        print(
            "[MODAL_CLIENT:VIDEO] 검증 삭제할 원격 영상 목록이 비어 있습니다.",
            file=sys.stderr,
        )
        raise ValueError("검증 삭제할 원격 영상 artifact가 없습니다.")
    volume = _video_volume(payload, create_if_missing=False)
    deleted: list[str] = []
    skipped_changed: list[str] = []
    already_missing: list[str] = []
    for artifact in raw_artifacts:
        if not isinstance(artifact, dict):
            print(
                "[MODAL_CLIENT:VIDEO] 검증 삭제 artifact 형식 오류: "
                f"type={type(artifact).__name__}, value={artifact!r}",
                file=sys.stderr,
            )
            raise TypeError("검증 삭제할 원격 영상 artifact는 객체여야 합니다.")
        remote_path = _safe_managed_video_path(
            str(artifact.get("remote_path") or "")
        )
        expected_sha256 = str(artifact.get("sha256") or "").strip().lower()
        try:
            expected_size = int(artifact.get("size"))
        except (TypeError, ValueError) as exc:
            print(
                "[MODAL_CLIENT:VIDEO] 검증 삭제 크기 형식 오류: "
                f"path={remote_path!r}, size={artifact.get('size')!r}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            raise ValueError("원격 영상 삭제 검증 크기가 올바르지 않습니다.") from exc
        if (
            len(expected_sha256) != 64
            or any(character not in "0123456789abcdef" for character in expected_sha256)
            or expected_size <= 0
        ):
            print(
                "[MODAL_CLIENT:VIDEO] 검증 삭제 메타데이터 오류: "
                f"path={remote_path!r}, size={expected_size}, "
                f"sha256={expected_sha256!r}",
                file=sys.stderr,
            )
            raise ValueError("원격 영상 삭제 검증 정보가 올바르지 않습니다.")
        digest = hashlib.sha256()
        actual_size = 0
        try:
            for chunk in volume.read_file(f"/{remote_path}"):
                if not isinstance(chunk, bytes):
                    raise TypeError(
                        "Modal Video Volume 검증 chunk가 bytes가 아닙니다: "
                        f"type={type(chunk).__name__}"
                    )
                digest.update(chunk)
                actual_size += len(chunk)
        except (FileNotFoundError, modal.exception.NotFoundError):
            print(
                "[MODAL_CLIENT:VIDEO] 원격 영상 검증 삭제 대상이 이미 없음: "
                f"{remote_path}",
                file=sys.stderr,
            )
            already_missing.append(remote_path)
            continue
        except Exception as exc:
            print(
                "[MODAL_CLIENT:VIDEO] 원격 영상 삭제 전 검증 실패: "
                f"path={remote_path}, error={type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            raise
        actual_sha256 = digest.hexdigest()
        if actual_size != expected_size or actual_sha256 != expected_sha256:
            print(
                "[MODAL_CLIENT:VIDEO] 원격 MP4가 다운로드본과 달라 삭제 생략: "
                f"path={remote_path}, expected_size={expected_size}, "
                f"actual_size={actual_size}, expected_sha256={expected_sha256}, "
                f"actual_sha256={actual_sha256}",
                file=sys.stderr,
            )
            skipped_changed.append(remote_path)
            continue
        try:
            volume.remove_file(f"/{remote_path}", recursive=False)
            deleted.append(remote_path)
        except (FileNotFoundError, modal.exception.NotFoundError):
            print(
                "[MODAL_CLIENT:VIDEO] 검증 후 원격 영상이 이미 삭제됨: "
                f"{remote_path}",
                file=sys.stderr,
            )
            already_missing.append(remote_path)
        except Exception as exc:
            print(
                "[MODAL_CLIENT:VIDEO] 검증된 원격 영상 삭제 실패: "
                f"path={remote_path}, error={type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            raise
    return {
        "deleted": deleted,
        "deleted_count": len(deleted),
        "skipped_changed": skipped_changed,
        "already_missing": already_missing,
    }


def main() -> int:
    try:
        payload = _read_payload()
        action = str(payload.get("action") or "")
        if action == "sync_models_direct":
            result = sync_models_direct(payload)
        elif action == "sync_civitai_secret":
            result = sync_civitai_secret(payload)
        elif action == "install":
            result = install(payload)
        elif action == "list_workflows":
            result = list_workflows(payload)
        elif action == "list_models":
            result = list_models(payload)
        elif action == "delete_model_paths":
            result = delete_model_paths(payload)
        elif action == "read_workflow":
            result = read_workflow(payload)
        elif action == "generate":
            result = generate(payload)
        elif action == "cancel_call":
            result = cancel_call(payload)
        elif action == "download_lora_artifacts":
            result = download_lora_artifacts(payload)
        elif action == "download_video_artifact":
            result = download_video_artifact(payload)
        elif action == "convert_workflow":
            result = convert_workflow(payload)
        elif action == "update_autoscaler":
            result = update_autoscaler(payload)
        elif action == "runtime_stats":
            result = runtime_stats(payload)
        elif action == "write_deploy_meta":
            result = write_deploy_meta(payload)
        elif action == "gpu_probe":
            result = gpu_probe(payload)
        elif action == "web_url":
            result = web_url(payload)
        elif action == "web_status":
            result = web_status(payload)
        elif action == "runtime_logs":
            result = runtime_logs(payload)
        elif action == "list_loras":
            result = list_loras(payload)
        elif action == "manage_loras":
            result = manage_loras(payload)
        elif action == "delete_lora_prefix":
            result = delete_lora_prefix(payload)
        elif action == "delete_lora_paths":
            result = delete_lora_paths(payload)
        elif action == "delete_lora_artifacts":
            result = delete_lora_artifacts(payload)
        elif action == "delete_video_artifacts":
            result = delete_video_artifacts(payload)
        else:
            raise ValueError(f"지원하지 않는 Modal 클라이언트 동작입니다: {action}")
        print(json.dumps({"ok": True, "result": result}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "reason": _error_reason(exc),
                    "error_type": type(exc).__name__,
                    "error": f"{type(exc).__name__}: {exc}",
                },
                ensure_ascii=False,
            )
        )
        traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
