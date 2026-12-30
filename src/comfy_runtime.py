from __future__ import annotations

from app_paths import data_root

import asyncio
import codecs
import copy
import datetime
import os
import shlex
import signal
import socket
import subprocess
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from aiohttp import ClientError, ClientSession, ClientTimeout, web

from comfy_installer.python_runtime import (
    ManagedPythonError,
    repair_relocated_managed_venv,
)
from comfy_installer.execution_profile import (
    comfy_launch_env,
    cpu_launch_args,
    installed_cpu_runtime,
)
from comfy_installer.dependency_installer import install_node_dependencies
from comfy_installer.manifest import load_install_manifest
from comfy_installer.runtime_state import load_runtime_receipt


VALID_VRAM_MODES = {"auto", "highvram", "lowvram", "novram"}
VALID_VRAM_MANAGEMENT_MODES = ("dynamic", "disabled", "workshop_beta")
SOYA_VRAM_MANAGER_ENV_KEY = "SOYA_VRAM_MANAGER"
COMFY_FREE_RESEND_SECONDS = 10.0
COMFY_INSTANCE_IDS = (1, 2, 3)
DEFAULT_COMFY_PORTS: dict[int, int] = {
    1: 28211,
    2: 28212,
    3: 28213,
}
LEGACY_DEFAULT_COMFY_PORTS: dict[int, tuple[int, ...]] = {
    1: (8188, 8211),
    2: (8187, 8212),
    3: (8186, 8213),
}
COMFY_PORT_CONFIG_KEYS: dict[int, str] = {
    1: "comfyui_port",
    2: "comfyui_port_2",
    3: "comfyui_port_3",
}
COMFY_LAUNCH_PORT_DEFAULTS_MIGRATED_KEY = "comfy_launch_port_defaults_migrated"
COMFY_LAUNCH_PORT_DEFAULTS_MIGRATION_VERSION = 2
MANAGED_COMFY_ARGUMENTS = frozenset(
    {
        "--auto-launch",
        "--cuda-device",
        "--disable-auto-launch",
        "--disable-dynamic-vram",
        "--enable-cors-header",
        "--enable-dynamic-vram",
        "--enable-manager",
        "--fast",
        "--highvram",
        "--listen",
        "--lowvram",
        "--novram",
        "--port",
    }
)
COMFY_LAUNCH_NETWORK_DEFAULTS_MIGRATED_KEY = "comfy_launch_network_defaults_migrated"
DEFAULT_COMFY_LAUNCH_PROFILE: dict[str, Any] = {
    "auto_start": False,
    "enable_cors": False,
    "listen_all": False,
    "fast": False,
    "disable_dynamic_vram": False,
    "vram_management_mode": "dynamic",
    "vram_mode": "auto",
    "cuda_device": None,
    "extra_args": "",
}
DEFAULT_COMFY_LAUNCH_PROFILES: dict[str, dict[str, Any]] = {
    str(instance_id): copy.deepcopy(DEFAULT_COMFY_LAUNCH_PROFILE)
    for instance_id in COMFY_INSTANCE_IDS
}


class ComfyRuntimeError(RuntimeError):
    """ComfyUI 실행 관리 실패."""


class ComfyRuntimeValidationError(ComfyRuntimeError):
    """ComfyUI 실행 요청 검증 실패."""


class ComfyRuntimeApiError(ComfyRuntimeError):
    """실행 중인 ComfyUI API 호출 실패."""


def compile_cache_env(project_root: str | Path) -> dict[str, str]:
    """Keep ComfyUI's TorchInductor and Triton caches at a short in-project path."""

    cache_root = data_root(project_root) / "cache"
    compile_dir = cache_root / "cc"
    triton_dir = cache_root / "ct"
    compile_dir.mkdir(parents=True, exist_ok=True)
    triton_dir.mkdir(parents=True, exist_ok=True)
    return {
        "TORCHINDUCTOR_CACHE_DIR": str(compile_dir),
        "TRITON_CACHE_DIR": str(triton_dir),
        "TORCHINDUCTOR_UNIQUE_KERNEL_NAMES": "0",
    }


def _split_windows_command_line(value: str) -> tuple[str, ...]:
    """Split user-entered arguments using Windows command-line quoting rules."""

    arguments: list[str] = []
    length = len(value)
    index = 0
    while index < length:
        while index < length and value[index].isspace():
            index += 1
        if index >= length:
            break

        argument: list[str] = []
        in_quotes = False
        while index < length:
            character = value[index]
            if character.isspace() and not in_quotes:
                break
            if character == "\\":
                slash_start = index
                while index < length and value[index] == "\\":
                    index += 1
                slash_count = index - slash_start
                if index < length and value[index] == '"':
                    argument.extend("\\" * (slash_count // 2))
                    if slash_count % 2:
                        argument.append('"')
                        index += 1
                    elif in_quotes and index + 1 < length and value[index + 1] == '"':
                        argument.append('"')
                        index += 2
                    else:
                        in_quotes = not in_quotes
                        index += 1
                else:
                    argument.extend("\\" * slash_count)
                continue
            if character == '"':
                if in_quotes and index + 1 < length and value[index + 1] == '"':
                    argument.append('"')
                    index += 2
                else:
                    in_quotes = not in_quotes
                    index += 1
                continue
            argument.append(character)
            index += 1

        if in_quotes:
            raise ComfyRuntimeValidationError(
                "ComfyUI 추가 실행 인자의 큰따옴표가 닫히지 않았습니다."
            )
        arguments.append("".join(argument))

    return tuple(arguments)


def parse_comfy_extra_args(value: str) -> tuple[str, ...]:
    """Parse free-form Comfy arguments while protecting manager-owned options."""

    if not value.strip():
        return ()
    if "\x00" in value:
        raise ComfyRuntimeValidationError(
            "ComfyUI 추가 실행 인자에는 NUL 문자를 사용할 수 없습니다."
        )
    try:
        if os.name == "nt":
            arguments = _split_windows_command_line(value)
        else:
            arguments = tuple(shlex.split(value, posix=True))
    except ComfyRuntimeValidationError:
        raise
    except ValueError as exc:
        raise ComfyRuntimeValidationError(
            f"ComfyUI 추가 실행 인자를 해석할 수 없습니다: {exc}"
        ) from exc

    conflicts = sorted(
        {
            argument.partition("=")[0]
            for argument in arguments
            if argument.partition("=")[0] in MANAGED_COMFY_ARGUMENTS
        }
    )
    if conflicts:
        raise ComfyRuntimeValidationError(
            "추가 실행 인자에는 매니저가 관리하는 옵션을 사용할 수 없습니다: "
            + ", ".join(conflicts)
        )
    return arguments


def normalize_comfy_launch_profile(value: Any) -> dict[str, Any]:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ComfyRuntimeValidationError("ComfyUI 실행 옵션은 객체여야 합니다.")

    profile = copy.deepcopy(DEFAULT_COMFY_LAUNCH_PROFILE)
    for key in (
        "auto_start",
        "enable_cors",
        "listen_all",
        "fast",
        "disable_dynamic_vram",
    ):
        if key not in value:
            continue
        if not isinstance(value[key], bool):
            raise ComfyRuntimeValidationError(f"{key} 값은 true/false여야 합니다.")
        profile[key] = value[key]

    if "vram_management_mode" in value:
        mode = value["vram_management_mode"]
        if not isinstance(mode, str) or mode not in VALID_VRAM_MANAGEMENT_MODES:
            raise ComfyRuntimeValidationError(
                "VRAM 관리 방식은 dynamic/disabled/workshop_beta 중 하나여야 합니다."
            )
        profile["vram_management_mode"] = mode
        profile["disable_dynamic_vram"] = mode != "dynamic"
    else:
        profile["vram_management_mode"] = (
            "disabled" if profile["disable_dynamic_vram"] else "dynamic"
        )

    vram_mode = value.get("vram_mode", profile["vram_mode"])
    if vram_mode == "normalvram":
        vram_mode = "auto"
    if not isinstance(vram_mode, str) or vram_mode not in VALID_VRAM_MODES:
        raise ComfyRuntimeValidationError(
            "VRAM 모드는 auto/highvram/lowvram/novram 중 하나여야 합니다."
        )
    profile["vram_mode"] = vram_mode

    cuda_device = value.get("cuda_device", profile["cuda_device"])
    if cuda_device in (None, ""):
        profile["cuda_device"] = None
    else:
        try:
            if isinstance(cuda_device, bool):
                raise TypeError("bool은 허용되지 않음")
            parsed_device = int(cuda_device)
        except (TypeError, ValueError) as exc:
            raise ComfyRuntimeValidationError(
                "GPU 번호는 비워두거나 0 이상의 정수여야 합니다."
            ) from exc
        if parsed_device < 0:
            raise ComfyRuntimeValidationError(
                "GPU 번호는 비워두거나 0 이상의 정수여야 합니다."
            )
        profile["cuda_device"] = parsed_device

    extra_args = value.get("extra_args", profile["extra_args"])
    if not isinstance(extra_args, str):
        raise ComfyRuntimeValidationError("추가 실행 인자는 문자열이어야 합니다.")
    extra_args = extra_args.strip()
    parse_comfy_extra_args(extra_args)
    profile["extra_args"] = extra_args

    return profile


def normalize_comfy_launch_profiles(value: Any) -> dict[str, dict[str, Any]]:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ComfyRuntimeValidationError("ComfyUI 실행 프로필은 객체여야 합니다.")
    return {
        instance_id: normalize_comfy_launch_profile(value.get(instance_id))
        for instance_id in (str(value) for value in COMFY_INSTANCE_IDS)
    }


def apply_comfy_launch_network_migration(
    config: dict[str, Any],
) -> tuple[dict[str, Any], bool, tuple[int, ...]]:
    """Disable legacy listen_all/enable_cors defaults once for existing configs."""

    if config.get(COMFY_LAUNCH_NETWORK_DEFAULTS_MIGRATED_KEY) is True:
        return config, False, ()
    if "comfy_launch_profiles" not in config:
        return config, False, ()
    try:
        profiles = normalize_comfy_launch_profiles(config.get("comfy_launch_profiles"))
    except ComfyRuntimeValidationError:
        return config, False, ()

    hardened: list[int] = []
    for instance_id in COMFY_INSTANCE_IDS:
        profile = profiles[str(instance_id)]
        if profile["listen_all"] or profile["enable_cors"]:
            profile["listen_all"] = False
            profile["enable_cors"] = False
            hardened.append(instance_id)

    updated = dict(config)
    updated["comfy_launch_profiles"] = profiles
    updated[COMFY_LAUNCH_NETWORK_DEFAULTS_MIGRATED_KEY] = True
    return updated, True, tuple(hardened)


def comfy_launch_port_migration_completed(config: dict[str, Any]) -> bool:
    """Return True when the current safe default-port migration has already run."""

    value = config.get(COMFY_LAUNCH_PORT_DEFAULTS_MIGRATED_KEY)
    return type(value) is int and value >= COMFY_LAUNCH_PORT_DEFAULTS_MIGRATION_VERSION


def apply_comfy_launch_port_migration(
    config: dict[str, Any],
) -> tuple[dict[str, Any], bool, tuple[tuple[int, int, int], ...]]:
    """Migrate legacy 8188/8187/8186 and 8211/8212/8213 default ports once to 28211/28212/28213."""

    if comfy_launch_port_migration_completed(config):
        return config, False, ()
    if not any(key in config for key in COMFY_PORT_CONFIG_KEYS.values()):
        return config, False, ()

    candidates: list[tuple[int, str, int, int]] = []
    reserved_ports: set[int] = set()
    for instance_id in COMFY_INSTANCE_IDS:
        key = COMFY_PORT_CONFIG_KEYS[instance_id]
        raw_value = config.get(key)
        legacy_ports = LEGACY_DEFAULT_COMFY_PORTS[instance_id]
        new_port = DEFAULT_COMFY_PORTS[instance_id]
        if key in config and type(raw_value) is int and raw_value in legacy_ports:
            candidates.append((instance_id, key, raw_value, new_port))
        else:
            effective = raw_value if type(raw_value) is int else new_port
            reserved_ports.add(effective)

    updated = dict(config)
    migrated: list[tuple[int, int, int]] = []
    port_map: dict[int, int] = {}
    for instance_id, key, old_port, new_port in candidates:
        if new_port in reserved_ports:
            reserved_ports.add(old_port)
            continue
        updated[key] = new_port
        reserved_ports.add(new_port)
        migrated.append((instance_id, old_port, new_port))
        port_map[old_port] = new_port

    legacy_illust_port = updated.get("comfyui_port_illustration")
    if type(legacy_illust_port) is int and legacy_illust_port in port_map:
        updated["comfyui_port_illustration"] = port_map[legacy_illust_port]

    updated[COMFY_LAUNCH_PORT_DEFAULTS_MIGRATED_KEY] = COMFY_LAUNCH_PORT_DEFAULTS_MIGRATION_VERSION
    return updated, True, tuple(migrated)


def read_and_harden_comfy_launch_config(path: str | Path) -> dict[str, Any]:
    """Read appConfig and run the one-time Comfy network/port hardening migrations."""

    from configuration import read_config, settings_lock, write_config

    target = Path(path)
    if not target.is_file() and not target.with_name("config.json").is_file():
        return {}
    config = read_config(target)
    needs_network = (
        config.get(COMFY_LAUNCH_NETWORK_DEFAULTS_MIGRATED_KEY) is not True
        and "comfy_launch_profiles" in config
    )
    needs_ports = (
        not comfy_launch_port_migration_completed(config)
        and any(key in config for key in COMFY_PORT_CONFIG_KEYS.values())
    )
    if not needs_network and not needs_ports:
        return config
    with settings_lock(target):
        config = read_config(target)
        updated, network_changed, hardened = apply_comfy_launch_network_migration(config)
        updated, ports_changed, migrated_ports = apply_comfy_launch_port_migration(updated)
        if not network_changed and not ports_changed:
            return config
        write_config(target, updated)
        if hardened:
            labels = ", ".join(f"Comfy #{instance_id}" for instance_id in hardened)
            print(
                "[COMFY_RUNTIME] 보안 기본값 1회 마이그레이션: "
                f"{labels}의 외부 접속 허용/CORS 전체 허용을 로컬 전용(OFF)으로 전환했습니다."
            )
        if migrated_ports:
            port_summary = ", ".join(
                f"Comfy #{instance_id} ({old_port}→{new_port})"
                for instance_id, old_port, new_port in migrated_ports
            )
            print(
                "[COMFY_RUNTIME] 보안 기본 포트 1회 마이그레이션: "
                f"{port_summary}로 변경했습니다."
            )
        return updated


def comfy_launch_profile_extra_args(value: Any) -> tuple[str, ...]:
    """Return profile-specific Comfy arguments without port/network flags."""

    profile = normalize_comfy_launch_profile(value)
    arguments: list[str] = []
    if profile["cuda_device"] is not None:
        arguments.extend(("--cuda-device", str(profile["cuda_device"])))
    if profile["vram_mode"] != "auto":
        arguments.append(f"--{profile['vram_mode']}")
    if profile["vram_management_mode"] != "dynamic":
        arguments.append("--disable-dynamic-vram")
    if profile["fast"]:
        arguments.append("--fast")
    arguments.extend(parse_comfy_extra_args(profile["extra_args"]))
    return tuple(arguments)


def comfy_launch_profile_env(
    value: Any, *, cpu_only: bool = False
) -> dict[str, str]:
    """Return profile-specific environment variables for launching ComfyUI."""

    profile = normalize_comfy_launch_profile(value)
    if profile["vram_management_mode"] == "workshop_beta" and not cpu_only:
        return {SOYA_VRAM_MANAGER_ENV_KEY: "workshop_beta"}
    return {}


@dataclass
class _RuntimeState:
    instance_id: int
    lock: threading.RLock = field(default_factory=threading.RLock)
    process: subprocess.Popen[bytes] | None = None
    reader_thread: threading.Thread | None = None
    job_handle: int | None = None
    state: str = "stopped"
    started_at: str | None = None
    stopped_at: str | None = None
    exit_code: int | None = None
    command: list[str] = field(default_factory=list)
    port: int | None = None
    profile: dict[str, Any] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_COMFY_LAUNCH_PROFILE)
    )
    log_seq: int = 0
    logs: deque[tuple[int, str]] = field(default_factory=lambda: deque(maxlen=4000))

    def reset_for_start(
        self,
        *,
        command: list[str],
        port: int,
        profile: dict[str, Any],
    ) -> None:
        self.process = None
        self.reader_thread = None
        self.job_handle = None
        self.state = "starting"
        self.started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.stopped_at = None
        self.exit_code = None
        self.command = list(command)
        self.port = port
        self.profile = copy.deepcopy(profile)
        self.log_seq = 0
        self.logs.clear()

    def append_log(self, text: str) -> None:
        if not text:
            return
        with self.lock:
            self.log_seq += 1
            self.logs.append((self.log_seq, text))


class ComfyRuntimeManager:
    def __init__(
        self,
        project_root: str | Path,
        *,
        popen_factory: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.comfy_root = data_root(self.project_root) / "comfy"
        self.python_path = self._resolve_python_path()
        self.main_path = self.comfy_root / "main.py"
        self._popen_factory = popen_factory
        self._manager_lock = threading.RLock()
        self._onnxruntime_prepared = False
        self._states = {
            index: _RuntimeState(index) for index in COMFY_INSTANCE_IDS
        }

    def _resolve_python_path(self) -> Path:
        if os.name == "nt":
            return self.comfy_root / ".venv" / "Scripts" / "python.exe"
        return self.comfy_root / ".venv" / "bin" / "python"

    @staticmethod
    def _validate_instance_id(value: Any) -> int:
        try:
            if isinstance(value, bool):
                raise TypeError("bool은 허용되지 않음")
            instance_id = int(value)
        except (TypeError, ValueError) as exc:
            raise ComfyRuntimeValidationError("Comfy 번호는 1, 2, 3 중 하나여야 합니다.") from exc
        if instance_id not in COMFY_INSTANCE_IDS:
            raise ComfyRuntimeValidationError("Comfy 번호는 1, 2, 3 중 하나여야 합니다.")
        return instance_id

    @staticmethod
    def _validate_port(value: Any) -> int:
        try:
            if isinstance(value, bool):
                raise TypeError("bool은 허용되지 않음")
            port = int(value)
        except (TypeError, ValueError) as exc:
            raise ComfyRuntimeValidationError("포트는 1~65535 사이의 정수여야 합니다.") from exc
        if not 1 <= port <= 65535:
            raise ComfyRuntimeValidationError("포트는 1~65535 사이의 정수여야 합니다.")
        return port

    def build_command(
        self,
        *,
        port: Any,
        profile: Any,
    ) -> tuple[list[str], int, dict[str, Any]]:
        parsed_port = self._validate_port(port)
        normalized_profile = normalize_comfy_launch_profile(profile)
        command = [
            str(self.python_path),
            "-u",
            str(self.main_path),
            "--port",
            str(parsed_port),
            "--disable-auto-launch",
            "--enable-manager",
        ]
        if normalized_profile["listen_all"]:
            command.extend(("--listen", "0.0.0.0"))
        else:
            command.extend(("--listen", "127.0.0.1"))
        if normalized_profile["enable_cors"]:
            command.extend(("--enable-cors-header", "*"))
        command.extend(cpu_launch_args(
            comfy_launch_profile_extra_args(normalized_profile),
            cpu_only=installed_cpu_runtime(self.comfy_root),
            comfy_root=self.comfy_root,
        ))
        return command, parsed_port, normalized_profile

    @staticmethod
    def _port_is_in_use(port: int) -> bool:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.25)
                return probe.connect_ex(("127.0.0.1", port)) == 0
        except OSError as exc:
            print(
                f"[COMFY_RUNTIME] 포트 검사 실패: port={port}, "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            raise ComfyRuntimeError(f"포트 {port} 사용 여부를 확인하지 못했습니다.") from exc

    @staticmethod
    def _create_windows_job(process: subprocess.Popen[bytes]) -> int | None:
        if os.name != "nt":
            return None
        import ctypes
        from ctypes import wintypes

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = (
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        )
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = 0x00002000
            if not kernel32.SetInformationJobObject(
                job, 9, ctypes.byref(info), ctypes.sizeof(info)
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            if not kernel32.AssignProcessToJobObject(job, wintypes.HANDLE(process._handle)):
                raise ctypes.WinError(ctypes.get_last_error())
            return int(job)
        except Exception:
            kernel32.CloseHandle(job)
            raise

    @staticmethod
    def _terminate_windows_job(job_handle: int) -> None:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
        kernel32.TerminateJobObject.restype = wintypes.BOOL
        if not kernel32.TerminateJobObject(wintypes.HANDLE(job_handle), 1):
            raise ctypes.WinError(ctypes.get_last_error())

    @staticmethod
    def _close_windows_job(job_handle: int) -> None:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.CloseHandle.restype = wintypes.BOOL
        if not kernel32.CloseHandle(wintypes.HANDLE(job_handle)):
            raise ctypes.WinError(ctypes.get_last_error())

    def _reader_loop(self, state: _RuntimeState, process: subprocess.Popen[bytes]) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            stream = process.stdout
            if stream is None:
                raise ComfyRuntimeError("ComfyUI stdout 파이프가 생성되지 않았습니다.")
            while True:
                reader = getattr(stream, "read1", stream.read)
                chunk = reader(4096)
                if not chunk:
                    break
                state.append_log(decoder.decode(chunk))
            tail = decoder.decode(b"", final=True)
            if tail:
                state.append_log(tail)
        except Exception as exc:
            message = (
                f"[COMFY_RUNTIME] Comfy #{state.instance_id} 출력 읽기 실패: "
                f"error={type(exc).__name__}: {exc}"
            )
            print(message)
            traceback.print_exc()
            state.append_log(f"\n{message}\n")
        finally:
            try:
                exit_code = process.wait()
            except Exception as exc:
                print(
                    f"[COMFY_RUNTIME] Comfy #{state.instance_id} 종료 코드 확인 실패: "
                    f"error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()
                exit_code = process.poll()
            with state.lock:
                if state.process is process:
                    state.exit_code = exit_code
                    state.stopped_at = datetime.datetime.now(
                        datetime.timezone.utc
                    ).isoformat()
                    state.state = "stopped" if state.state == "stopping" else "exited"
                job_handle = state.job_handle
                state.job_handle = None
            if job_handle is not None:
                try:
                    self._close_windows_job(job_handle)
                except Exception as exc:
                    print(
                        f"[COMFY_RUNTIME] Comfy #{state.instance_id} Job Object 정리 실패: "
                        f"error={type(exc).__name__}: {exc}"
                    )
                    traceback.print_exc()
            print(
                f"[COMFY_RUNTIME] Comfy #{state.instance_id} 프로세스 종료: "
                f"pid={process.pid}, exit_code={exit_code}"
            )

    def start(self, *, instance_id: Any, port: Any, profile: Any) -> dict[str, Any]:
        parsed_instance = self._validate_instance_id(instance_id)
        command, parsed_port, normalized_profile = self.build_command(
            port=port, profile=profile
        )
        state = self._states[parsed_instance]

        with self._manager_lock:
            try:
                repaired = repair_relocated_managed_venv(
                    comfy_root=self.comfy_root,
                    requirements_dir=(
                        self.comfy_root
                        / ".installer-state"
                        / "backups"
                        / "runtime"
                    ),
                )
                if repaired:
                    print(
                        "[COMFY_RUNTIME] 프로젝트 이동 후 내부 Python 경로를 "
                        f"자동 복구했습니다: {self.comfy_root}"
                    )
            except ManagedPythonError as exc:
                print(
                    "[COMFY_RUNTIME] 프로젝트 내부 Python 경로 복구 실패: "
                    f"comfy_root={self.comfy_root}, error={exc}"
                )
                traceback.print_exc()
                raise ComfyRuntimeError(
                    f"ComfyUI 전용 Python 경로를 복구하지 못했습니다: {exc}"
                ) from exc
            with state.lock:
                if state.process is not None and state.process.poll() is None:
                    message = (
                        f"Comfy #{parsed_instance}가 이미 실행 중입니다. "
                        f"pid={state.process.pid}, port={state.port}"
                    )
                    print(f"[COMFY_RUNTIME] 실행 건너뜀: {message}")
                    raise ComfyRuntimeError(message)
            for other_id, other_state in self._states.items():
                if other_id == parsed_instance:
                    continue
                with other_state.lock:
                    if (
                        other_state.process is not None
                        and other_state.process.poll() is None
                        and other_state.port == parsed_port
                    ):
                        message = f"포트 {parsed_port}는 Comfy #{other_id}가 사용 중입니다."
                        print(f"[COMFY_RUNTIME] 실행 거부: {message}")
                        raise ComfyRuntimeError(message)

            if not self.python_path.is_file():
                message = f"ComfyUI 전용 Python이 없습니다: {self.python_path}"
                print(f"[COMFY_RUNTIME] 실행 거부: {message}")
                raise ComfyRuntimeError(message)
            if not self.main_path.is_file():
                message = f"ComfyUI main.py가 없습니다: {self.main_path}"
                print(f"[COMFY_RUNTIME] 실행 거부: {message}")
                raise ComfyRuntimeError(message)
            if self._port_is_in_use(parsed_port):
                message = f"포트 {parsed_port}가 이미 다른 프로세스에서 사용 중입니다."
                print(f"[COMFY_RUNTIME] 실행 거부: {message}")
                raise ComfyRuntimeError(message)

            from comfy_installer.credentials import CredentialStoreError, configure_lora_manager, load_civitai_key
            try:
                configure_lora_manager(self.comfy_root, civitai_key=load_civitai_key(self.project_root))
            except CredentialStoreError as exc:
                raise ComfyRuntimeError(f"LoRA Manager 전용 설정을 준비하지 못했습니다: {exc}") from exc

            with state.lock:
                state.reset_for_start(
                    command=command, port=parsed_port, profile=normalized_profile
                )

            if not self._onnxruntime_prepared and "--cpu" not in command:
                manifest_path = (
                    self.project_root / "comfy_installer" / "resources" / "install_manifest.json"
                )
                try:
                    # All managed instances share one venv. Prepare it before the
                    # first launch, never while another instance is using its DLLs.
                    another_running = any(
                        item.process is not None and item.process.poll() is None
                        for item in self._states.values()
                    )
                    if another_running:
                        print("[COMFY_RUNTIME] ONNX 보완 생략: 다른 ComfyUI 인스턴스가 실행 중입니다.")
                    elif manifest_path.is_file():
                        receipt = load_runtime_receipt(self.comfy_root) or {}
                        installed_profile = receipt.get("python", {}).get("profile_id")
                        manifest = load_install_manifest(manifest_path)
                        gpu_profile = next(
                            (item for item in manifest.python["gpu_profiles"]
                             if item.get("id") == installed_profile),
                            None,
                        )
                        if gpu_profile and gpu_profile.get("kind") == "nvidia" and gpu_profile.get("onnxruntime_package"):
                            self._onnxruntime_prepared = True
                            state.append_log("[Python] 태깅 GPU 실행 환경을 확인합니다.\n")
                            install_node_dependencies(
                                comfy_root=self.comfy_root,
                                python=self.python_path,
                                node_paths=[],
                                compatibility_packages=[],
                                gpu_profile=gpu_profile,
                                onnxruntime_only=True,
                                cancel_event=threading.Event(),
                                log=lambda message: state.append_log(message + "\n"),
                            )
                        else:
                            print(f"[COMFY_RUNTIME] ONNX GPU 보완 생략: 설치 프로필에 GPU 패키지가 없습니다: {installed_profile}")
                    else:
                        print(f"[COMFY_RUNTIME] ONNX GPU 보완 생략: 설치 매니페스트 없음: {manifest_path}")
                except Exception as exc:
                    self._onnxruntime_prepared = True
                    print(f"[COMFY_RUNTIME] ONNX GPU 보완 실패, 기존 CPU 실행 환경으로 시작합니다: {exc}")
                    traceback.print_exc()
                    state.append_log(f"[Python] GPU 준비 실패로 CPU를 사용합니다: {exc}\n")

            from console_encoding import utf8_subprocess_env
            env = comfy_launch_env(utf8_subprocess_env())
            env.pop(SOYA_VRAM_MANAGER_ENV_KEY, None)
            env.update(
                comfy_launch_profile_env(
                    normalized_profile,
                    cpu_only=installed_cpu_runtime(self.comfy_root),
                )
            )
            env["PYTHONUNBUFFERED"] = "1"
            env["LORA_MANAGER_PORTABLE"] = "1"
            env["LORA_MANAGER_STANDALONE"] = "0"
            env.update(compile_cache_env(self.project_root))
            # Never inherit another installation's explicit cache database paths.
            for key in ("LORA_MANAGER_CACHE_DB", "LORA_MANAGER_MODEL_UPDATE_DB", "LORA_MANAGER_RECIPE_CACHE_DB", "LORA_MANAGER_RECIPE_FTS_DB", "LORA_MANAGER_TAG_FTS_DB"):
                env.pop(key, None)
            popen_kwargs: dict[str, Any] = {
                "cwd": str(self.comfy_root),
                "env": env,
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "bufsize": 0,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                popen_kwargs["start_new_session"] = True

            try:
                process = self._popen_factory(command, **popen_kwargs)
                job_handle = self._create_windows_job(process)
            except Exception as exc:
                print(
                    f"[COMFY_RUNTIME] Comfy #{parsed_instance} 프로세스 시작 실패: "
                    f"port={parsed_port}, command={subprocess.list2cmdline(command)}, "
                    f"error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()
                if "process" in locals() and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except Exception as cleanup_exc:
                        print(
                            f"[COMFY_RUNTIME] 시작 실패 프로세스 정리 실패: "
                            f"pid={process.pid}, error={type(cleanup_exc).__name__}: {cleanup_exc}"
                        )
                        traceback.print_exc()
                with state.lock:
                    state.state = "exited"
                    state.exit_code = process.poll() if "process" in locals() else None
                raise ComfyRuntimeError(f"Comfy #{parsed_instance}를 시작하지 못했습니다: {exc}") from exc

            with state.lock:
                state.process = process
                state.job_handle = job_handle
                state.state = "running"
                reader = threading.Thread(
                    target=self._reader_loop,
                    args=(state, process),
                    name=f"comfy-runtime-{parsed_instance}-output",
                    daemon=True,
                )
                state.reader_thread = reader
                reader.start()
            print(
                f"[COMFY_RUNTIME] Comfy #{parsed_instance} 시작: pid={process.pid}, "
                f"port={parsed_port}, command={subprocess.list2cmdline(command)}"
            )
            return self.status(instance_id=parsed_instance, after=0)

    def _force_stop(self, state: _RuntimeState, process: subprocess.Popen[bytes]) -> None:
        with state.lock:
            job_handle = state.job_handle
        if os.name == "nt" and job_handle is not None:
            self._terminate_windows_job(job_handle)
            return
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGKILL)
            return
        process.kill()

    def stop(self, *, instance_id: Any, timeout: float = 8.0) -> dict[str, Any]:
        parsed_instance = self._validate_instance_id(instance_id)
        state = self._states[parsed_instance]
        with self._manager_lock:
            with state.lock:
                process = state.process
                if process is None or process.poll() is not None:
                    message = f"Comfy #{parsed_instance}는 실행 중이 아닙니다."
                    print(f"[COMFY_RUNTIME] 종료 건너뜀: {message}")
                    raise ComfyRuntimeError(message)
                state.state = "stopping"
                pid = process.pid

            graceful_signal_sent = False
            try:
                if os.name == "nt":
                    process.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    os.killpg(process.pid, signal.SIGINT)
                graceful_signal_sent = True
            except Exception as exc:
                print(
                    f"[COMFY_RUNTIME] Comfy #{parsed_instance} 정상 종료 신호 실패: "
                    f"pid={pid}, error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()

            try:
                if not graceful_signal_sent:
                    self._force_stop(state, process)
                    process.wait(timeout=5)
                else:
                    process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                print(
                    f"[COMFY_RUNTIME] Comfy #{parsed_instance} 정상 종료 시간 초과: "
                    f"pid={pid}, timeout={timeout}; 강제 종료합니다."
                )
                try:
                    self._force_stop(state, process)
                    process.wait(timeout=5)
                except Exception as exc:
                    print(
                        f"[COMFY_RUNTIME] Comfy #{parsed_instance} 강제 종료 실패: "
                        f"pid={pid}, error={type(exc).__name__}: {exc}"
                    )
                    traceback.print_exc()
                    with state.lock:
                        state.state = "running"
                    raise ComfyRuntimeError(
                        f"Comfy #{parsed_instance} 프로세스를 종료하지 못했습니다."
                    ) from exc
            except Exception as exc:
                print(
                    f"[COMFY_RUNTIME] Comfy #{parsed_instance} 종료 대기 실패: "
                    f"pid={pid}, error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()
                raise ComfyRuntimeError(
                    f"Comfy #{parsed_instance} 종료 상태를 확인하지 못했습니다."
                ) from exc

            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                with state.lock:
                    if state.state in {"stopped", "exited"}:
                        break
                time.sleep(0.02)
            with state.lock:
                state.state = "stopped"
                state.exit_code = process.poll()
                state.stopped_at = datetime.datetime.now(
                    datetime.timezone.utc
                ).isoformat()
            print(
                f"[COMFY_RUNTIME] Comfy #{parsed_instance} 종료 완료: "
                f"pid={pid}, exit_code={process.poll()}"
            )
            return self.status(instance_id=parsed_instance, after=0)

    def stop_all(self) -> None:
        for instance_id in COMFY_INSTANCE_IDS:
            try:
                self.stop(instance_id=instance_id)
            except ComfyRuntimeError as exc:
                state = self._states[instance_id]
                with state.lock:
                    running = state.process is not None and state.process.poll() is None
                if running:
                    print(
                        f"[COMFY_RUNTIME] 서버 종료 중 Comfy #{instance_id} 정리 실패: {exc}"
                    )
                    traceback.print_exc()

    def status(self, *, instance_id: Any, after: Any = 0) -> dict[str, Any]:
        parsed_instance = self._validate_instance_id(instance_id)
        try:
            if isinstance(after, bool):
                raise TypeError("bool은 허용되지 않음")
            after_seq = max(0, int(after))
        except (TypeError, ValueError) as exc:
            raise ComfyRuntimeValidationError("로그 위치는 0 이상의 정수여야 합니다.") from exc

        state = self._states[parsed_instance]
        with state.lock:
            process = state.process
            if process is not None:
                exit_code = process.poll()
                if exit_code is not None and state.state in {"starting", "running"}:
                    state.state = "exited"
                    state.exit_code = exit_code
                    state.stopped_at = state.stopped_at or datetime.datetime.now(
                        datetime.timezone.utc
                    ).isoformat()
            running = process is not None and process.poll() is None
            oldest_seq = state.logs[0][0] if state.logs else state.log_seq + 1
            reset = after_seq < oldest_seq - 1
            log_items = [
                {"seq": seq, "text": text}
                for seq, text in state.logs
                if reset or seq > after_seq
            ]
            return {
                "ok": True,
                "instance_id": parsed_instance,
                "state": state.state,
                "running": running,
                "pid": process.pid if running and process is not None else None,
                "port": state.port,
                "profile": copy.deepcopy(state.profile),
                "started_at": state.started_at,
                "stopped_at": state.stopped_at,
                "exit_code": state.exit_code,
                "command": list(state.command),
                "logs": log_items,
                "log_seq": state.log_seq,
                "log_reset": reset,
            }

    def is_running(self, *, instance_id: Any) -> bool:
        """로그 스냅샷을 만들지 않고 관리 중인 인스턴스 실행 여부만 반환한다."""

        parsed_instance = self._validate_instance_id(instance_id)
        state = self._states[parsed_instance]
        with state.lock:
            return state.process is not None and state.process.poll() is None

    def running_port(self, *, instance_id: Any) -> tuple[int, int]:
        """관리자가 실행 중인 로컬 Comfy 인스턴스와 포트를 반환한다."""

        parsed_instance = self._validate_instance_id(instance_id)
        state = self._states[parsed_instance]
        with state.lock:
            process = state.process
            if process is None or process.poll() is not None:
                message = f"Comfy #{parsed_instance}는 실행 중이 아닙니다."
                print(f"[COMFY_RUNTIME] VRAM/RAM 정리 거부: {message}")
                raise ComfyRuntimeError(message)
            if state.port is None:
                message = f"Comfy #{parsed_instance}의 실행 포트를 확인할 수 없습니다."
                print(f"[COMFY_RUNTIME] VRAM/RAM 정리 거부: {message}")
                raise ComfyRuntimeError(message)
            return parsed_instance, self._validate_port(state.port)


async def request_comfy_memory_cleanup(
    *,
    instance_id: int,
    port: int,
    host: str = "127.0.0.1",
) -> dict[str, Any]:
    """Request native cleanup and report WD14 cache release from the same API."""

    url = f"http://{host}:{port}/free"
    request_body = {"unload_models": True, "free_memory": True}
    released_tag_models = None
    print(
        f"[COMFY_RUNTIME] Comfy #{instance_id} VRAM/RAM 정리 요청: "
        f"url={url}, body={request_body}"
    )
    try:
        async with ClientSession(timeout=ClientTimeout(total=5)) as session:
            async with session.post(url, json=request_body) as response:
                response_text = await response.text()
                released = response.headers.get("X-Soya-WD14-Released-Models")
                if released is not None:
                    released_tag_models = int(released)
                if not 200 <= response.status < 300:
                    print(
                        f"[COMFY_RUNTIME] Comfy #{instance_id} VRAM/RAM 정리 응답 실패: "
                        f"url={url}, status={response.status}, "
                        f"response={response_text[:500]!r}"
                    )
                    raise ComfyRuntimeApiError(
                        f"Comfy #{instance_id} VRAM/RAM 정리 요청이 실패했습니다. "
                        f"(HTTP {response.status})"
                    )
    except ComfyRuntimeApiError:
        raise
    except Exception as exc:
        print(
            f"[COMFY_RUNTIME] Comfy #{instance_id} VRAM/RAM 정리 연결 실패: "
            f"url={url}, error={type(exc).__name__}: {exc}"
        )
        traceback.print_exc()
        raise ComfyRuntimeApiError(
            f"Comfy #{instance_id}의 VRAM/RAM 정리 API에 연결하지 못했습니다."
        ) from exc

    print(
        f"[COMFY_RUNTIME] Comfy #{instance_id} VRAM/RAM 정리 요청 접수: "
        f"url={url}"
    )
    if released_tag_models is not None:
        print(f"[COMFY_RUNTIME] Comfy #{instance_id} 태그 분석 모델 해제 확인: {released_tag_models}개")
    return {
        "ok": True,
        "instance_id": instance_id,
        "port": port,
        "requested": True,
        "released_tag_models": released_tag_models,
        "message": (
            (f"태그 분석 모델 {released_tag_models}개를 해제했습니다. " if released_tag_models else "") +
            f"Comfy #{instance_id}에 VRAM/RAM 정리를 요청했습니다. "
            "실행 중인 작업이 있으면 완료 후 적용됩니다."
        ),
    }


async def read_comfy_memory_status(
    session: ClientSession, base_url: str
) -> dict[str, Any] | None:
    """Return live model and queue state, or None when it can't be read right now.

    Raises ComfyRuntimeApiError when this ComfyUI doesn't serve the route.
    """

    try:
        async with session.get(
            f"{base_url}/soya/local_llm/status",
            timeout=ClientTimeout(total=3, connect=2),
        ) as response:
            if response.status == 404:
                raise ComfyRuntimeApiError(
                    "ComfyUI에 메모리 상태 API가 없습니다. (HTTP 404)"
                )
            if response.status != 200:
                return None
            status = await response.json()
    except (ClientError, TimeoutError, ValueError):
        return None
    return status if isinstance(status, dict) else None


async def post_comfy_free(session: ClientSession, base_url: str) -> None:
    """Set the /free flags that the prompt worker applies between prompts."""

    async with session.post(
        f"{base_url}/free",
        json={"unload_models": True, "free_memory": True},
        timeout=ClientTimeout(total=5, connect=2),
    ) as response:
        response.raise_for_status()


def _prompt_in_queue_entries(entries: Any, prompt_id: str) -> bool:
    return isinstance(entries, list) and any(
        isinstance(entry, list) and len(entry) > 1 and entry[1] == prompt_id
        for entry in entries
    )


async def cancel_comfy_prompt(
    base_url: str,
    prompt_id: str,
    *,
    wait_until_stopped: bool = False,
    timeout_seconds: float = 25.0,
) -> bool:
    """Best-effort dequeue or targeted interrupt for a single ComfyUI prompt."""
    if not prompt_id:
        return True
    normalized_url = base_url.rstrip("/")
    try:
        async with ClientSession(timeout=ClientTimeout(total=5, connect=2)) as session:
            async with session.post(f"{normalized_url}/queue", json={"delete": [prompt_id]}):
                pass
            state: dict[str, Any] | None = None
            async with session.get(f"{normalized_url}/queue") as response:
                if response.status == 200:
                    payload = await response.json()
                    if isinstance(payload, dict):
                        state = payload
            running = state.get("queue_running") if state is not None else None
            pending = state.get("queue_pending") if state is not None else None
            if _prompt_in_queue_entries(running, prompt_id):
                async with session.post(f"{normalized_url}/interrupt", json={"prompt_id": prompt_id}):
                    pass
            if not wait_until_stopped:
                return True
            deadline = time.monotonic() + timeout_seconds
            last_interrupt_at = time.monotonic()
            while time.monotonic() < deadline:
                if not _prompt_in_queue_entries(running, prompt_id) and not _prompt_in_queue_entries(pending, prompt_id):
                    return True
                await asyncio.sleep(0.35)
                try:
                    async with session.get(f"{normalized_url}/queue") as response:
                        if response.status != 200:
                            continue
                        payload = await response.json()
                        if not isinstance(payload, dict):
                            continue
                        running = payload.get("queue_running")
                        pending = payload.get("queue_pending")
                except (ClientError, TimeoutError, ValueError) as exc:
                    print(
                        "[COMFY_RUNTIME] 중단 대기 중 큐 조회 실패(연결 불가로 중단 대기 종료): "
                        f"url={normalized_url}, prompt_id={prompt_id}, error={type(exc).__name__}: {exc}"
                    )
                    return True
                if _prompt_in_queue_entries(pending, prompt_id):
                    async with session.post(f"{normalized_url}/queue", json={"delete": [prompt_id]}):
                        pass
                if _prompt_in_queue_entries(running, prompt_id) and time.monotonic() - last_interrupt_at >= 2.0:
                    async with session.post(f"{normalized_url}/interrupt", json={"prompt_id": prompt_id}):
                        pass
                    last_interrupt_at = time.monotonic()
            if not _prompt_in_queue_entries(running, prompt_id) and not _prompt_in_queue_entries(pending, prompt_id):
                return True
            print(
                "[COMFY_RUNTIME] 경고: 제한 시간 안에 ComfyUI 작업 중지를 확인하지 못했습니다: "
                f"url={normalized_url}, prompt_id={prompt_id}, timeout={timeout_seconds}s"
            )
            return False
    except (ClientError, TimeoutError, ValueError) as exc:
        print(
            "[COMFY_RUNTIME] ComfyUI 중단 요청 실패: "
            f"url={normalized_url}, prompt_id={prompt_id}, error={type(exc).__name__}: {exc}"
        )
        return False


async def wait_for_comfy_memory_cleanup(
    session: ClientSession, base_url: str, *, timeout_seconds: float = 15.0
) -> tuple[bool, dict[str, Any] | None]:
    """Poll until a requested /free is applied; return (confirmed, last status)."""

    last_status = None
    requested_at = time.monotonic()
    try:
        async with asyncio.timeout(timeout_seconds):
            while True:
                await asyncio.sleep(0.15)
                status = await read_comfy_memory_status(session, base_url)
                if status is None:
                    continue
                last_status = status
                if (
                    not status.get("free_flags_pending")
                    and int(status.get("comfy_loaded_models") or 0) == 0
                    and int(status.get("workshop_vram_live_states") or 0) == 0
                ):
                    return True, status
                # A /free that arrives while the idle worker is still in its
                # post-prompt GC doesn't wake it, so its flags stay pending.
                # They also stay pending while a release runs, which only
                # workshop_vram_busy shows, so the interval outlasts the rest.
                if status.get("workshop_vram_busy"):
                    requested_at = time.monotonic()
                elif (
                    status.get("free_flags_pending")
                    and int(status.get("queue_running") or 0) == 0
                    and int(status.get("queue_pending") or 0) == 0
                    and time.monotonic() - requested_at >= COMFY_FREE_RESEND_SECONDS
                ):
                    requested_at = time.monotonic()
                    try:
                        await post_comfy_free(session, base_url)
                    except (ClientError, TimeoutError) as exc:
                        print(
                            "[COMFY_RUNTIME] VRAM/RAM 정리 재요청 실패: "
                            f"url={base_url}/free, error={type(exc).__name__}: {exc}"
                        )
    except TimeoutError:
        return False, last_status


def autostart_comfy_instances(
    manager: ComfyRuntimeManager,
    *,
    profiles: Any,
    ports: dict[int, Any],
) -> dict[int, dict[str, Any]]:
    """설정에서 자동 시작이 켜진 Comfy 인스턴스를 서로 독립적으로 시작한다."""

    normalized_profiles = normalize_comfy_launch_profiles(profiles)
    started: dict[int, dict[str, Any]] = {}
    for instance_id in COMFY_INSTANCE_IDS:
        profile = normalized_profiles[str(instance_id)]
        if not profile["auto_start"]:
            print(
                f"[COMFY_RUNTIME_AUTOSTART] Comfy #{instance_id} 자동 시작 OFF: "
                "실행을 건너뜁니다."
            )
            continue
        port = ports.get(instance_id)
        try:
            print(
                f"[COMFY_RUNTIME_AUTOSTART] Comfy #{instance_id} 자동 시작 시도: "
                f"port={port}"
            )
            started[instance_id] = manager.start(
                instance_id=instance_id,
                port=port,
                profile=profile,
            )
        except Exception as exc:
            print(
                f"[COMFY_RUNTIME_AUTOSTART] Comfy #{instance_id} 자동 시작 실패: "
                f"port={port}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
    return started


def register_comfy_runtime_routes(
    app: web.Application,
    *,
    project_root: str | Path,
    authorize: Callable[[web.Request], bool] | None = None,
) -> ComfyRuntimeManager:
    manager = ComfyRuntimeManager(project_root)

    def require_authorized(request: web.Request) -> web.Response | None:
        if authorize is None:
            return None
        try:
            allowed = bool(authorize(request))
        except Exception as exc:
            print(
                f"[COMFY_RUNTIME_API] 인증 확인 예외: method={request.method}, "
                f"path={request.path}, remote={request.remote}, "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            return web.json_response(
                {"ok": False, "error": "실행 관리 인증을 확인하지 못했습니다."},
                status=500,
            )
        if allowed:
            return None
        print(
            f"[COMFY_RUNTIME_API] 인증되지 않은 요청 거부: method={request.method}, "
            f"path={request.path}, remote={request.remote}"
        )
        return web.json_response(
            {"ok": False, "error": "대시보드 로그인이 필요합니다."}, status=401
        )

    async def handle_status(request: web.Request) -> web.Response:
        denied = require_authorized(request)
        if denied is not None:
            return denied
        try:
            payload = manager.status(
                instance_id=request.query.get("instance", "1"),
                after=request.query.get("after", "0"),
            )
            return web.json_response(payload)
        except ComfyRuntimeValidationError as exc:
            print(
                f"[COMFY_RUNTIME_API] 상태 요청 검증 실패: query={dict(request.query)}, "
                f"error={exc}"
            )
            traceback.print_exc()
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            print(
                f"[COMFY_RUNTIME_API] 상태 조회 실패: query={dict(request.query)}, "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def handle_start(request: web.Request) -> web.Response:
        denied = require_authorized(request)
        if denied is not None:
            return denied
        body: Any = None
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ComfyRuntimeValidationError("실행 요청 본문은 객체여야 합니다.")
            payload = await asyncio.to_thread(
                manager.start,
                instance_id=body.get("instance_id"),
                port=body.get("port"),
                profile=body.get("profile"),
            )
            return web.json_response(payload)
        except ComfyRuntimeValidationError as exc:
            print(f"[COMFY_RUNTIME_API] 실행 요청 검증 실패: body={body!r}, error={exc}")
            traceback.print_exc()
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except ComfyRuntimeError as exc:
            print(f"[COMFY_RUNTIME_API] 실행 요청 실패: body={body!r}, error={exc}")
            traceback.print_exc()
            return web.json_response({"ok": False, "error": str(exc)}, status=409)
        except Exception as exc:
            print(
                f"[COMFY_RUNTIME_API] 실행 처리 예외: body={body!r}, "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def handle_stop(request: web.Request) -> web.Response:
        denied = require_authorized(request)
        if denied is not None:
            return denied
        body: Any = None
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ComfyRuntimeValidationError("종료 요청 본문은 객체여야 합니다.")
            payload = await asyncio.to_thread(
                manager.stop,
                instance_id=body.get("instance_id"),
            )
            return web.json_response(payload)
        except ComfyRuntimeValidationError as exc:
            print(f"[COMFY_RUNTIME_API] 종료 요청 검증 실패: body={body!r}, error={exc}")
            traceback.print_exc()
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except ComfyRuntimeError as exc:
            print(f"[COMFY_RUNTIME_API] 종료 요청 실패: body={body!r}, error={exc}")
            traceback.print_exc()
            return web.json_response({"ok": False, "error": str(exc)}, status=409)
        except Exception as exc:
            print(
                f"[COMFY_RUNTIME_API] 종료 처리 예외: body={body!r}, "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def handle_free_memory(request: web.Request) -> web.Response:
        denied = require_authorized(request)
        if denied is not None:
            return denied
        body: Any = None
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ComfyRuntimeValidationError(
                    "VRAM/RAM 정리 요청 본문은 객체여야 합니다."
                )
            instance_id, port = manager.running_port(
                instance_id=body.get("instance_id")
            )
            payload = await request_comfy_memory_cleanup(
                instance_id=instance_id,
                port=port,
            )
            return web.json_response(payload)
        except ComfyRuntimeValidationError as exc:
            print(
                f"[COMFY_RUNTIME_API] VRAM/RAM 정리 요청 검증 실패: "
                f"body={body!r}, error={exc}"
            )
            traceback.print_exc()
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except ComfyRuntimeApiError as exc:
            print(
                f"[COMFY_RUNTIME_API] VRAM/RAM 정리 API 호출 실패: "
                f"body={body!r}, error={exc}"
            )
            traceback.print_exc()
            return web.json_response({"ok": False, "error": str(exc)}, status=502)
        except ComfyRuntimeError as exc:
            print(
                f"[COMFY_RUNTIME_API] VRAM/RAM 정리 요청 실패: "
                f"body={body!r}, error={exc}"
            )
            traceback.print_exc()
            return web.json_response({"ok": False, "error": str(exc)}, status=409)
        except Exception as exc:
            print(
                f"[COMFY_RUNTIME_API] VRAM/RAM 정리 처리 예외: body={body!r}, "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def cleanup_runtime(_app: web.Application) -> None:
        try:
            await asyncio.to_thread(manager.stop_all)
        except Exception as exc:
            print(
                f"[COMFY_RUNTIME] 서버 종료 정리 예외: "
                f"error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()

    app.router.add_get("/api/comfy-runtime/status", handle_status)
    app.router.add_post("/api/comfy-runtime/start", handle_start)
    app.router.add_post("/api/comfy-runtime/stop", handle_stop)
    app.router.add_post("/api/comfy-runtime/free-memory", handle_free_memory)
    app.on_cleanup.append(cleanup_runtime)
    return manager
