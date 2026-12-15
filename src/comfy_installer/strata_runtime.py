"""Shared installation and one-time GGUF preparation of the pinned Strata runtime for Qwen4 workflows."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import uuid
import zipfile

RESOURCES = Path(__file__).parent / "resources" / "strata_runtime"
DEPENDENCIES = json.loads((RESOURCES / "dependencies.json").read_text(encoding="utf-8"))
WORKFLOW_BINDING = "qwen4_strata_workflow_source_path"
_SHARD1_MODEL_ID = "qwen4-35b-a3b-abliterated-ud-iq4-xs-shard1"
_PREPARED_SUBDIR = ".strata-prepared"
_PREPARED_SCHEMA_VERSION = 1
_REQUIRED_FILES = (
    "control/python/python.exe",
    "control/serve/server.py",
    "control/tools/qwen4_split_gguf.py",
    "control/tools/iq_pack.py",
    "control/tools/qwen4_mtp_rt.py",
    "engine/strata.exe",
    "engine/strata-vision.exe",
)


def strata_models() -> list[dict]:
    from .manifest import load_install_manifest

    manifest = load_install_manifest()
    item = next(
        (entry for entry in manifest.workflow_items if WORKFLOW_BINDING in entry.get("bindings", [])),
        None,
    )
    if item is None:
        return []
    model_ids = set(item["model_ids"])
    return [dict(model) for model in manifest.models if model["id"] in model_ids]


def _parse_version_tuple(raw: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in str(raw or "").strip().split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _detect_nvidia_driver_version() -> tuple[int, ...] | None:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode == 0 and completed.stdout.strip():
            first_line = completed.stdout.strip().splitlines()[0]
            parsed = _parse_version_tuple(first_line)
            if parsed:
                return parsed
    except Exception:
        pass
    return None


def _select_engine_archive() -> dict:
    cuda13 = DEPENDENCIES["windows_engine_cuda13"]
    cuda12 = DEPENDENCIES["windows_engine_cuda12"]
    driver = _detect_nvidia_driver_version()
    min_cuda13 = _parse_version_tuple(str(cuda13.get("min_driver") or "580.65"))
    if driver is not None and driver >= min_cuda13:
        return cuda13
    return cuda12


def _extract_tar_gz_safely(archive_path: Path, destination: Path) -> None:
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive.getmembers():
            raw_name = member.name.replace("\\", "/")
            if not raw_name or raw_name.startswith("/") or ".." in Path(raw_name).parts:
                raise RuntimeError(f"Unsafe archive entry in Strata runtime: {member.name}")
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise RuntimeError(f"Unsupported archive entry in Strata runtime: {member.name}")
            target = (destination / raw_name).resolve()
            if not target.is_relative_to(destination):
                raise RuntimeError(f"Archive path escapes Strata runtime root: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                continue
            with source, target.open("wb") as out:
                shutil.copyfileobj(source, out)


def _extract_zip_safely(archive_path: Path, destination: Path) -> None:
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, mode="r") as archive:
        for info in archive.infolist():
            raw_name = info.filename.replace("\\", "/")
            if not raw_name or raw_name.startswith("/") or ".." in Path(raw_name).parts:
                raise RuntimeError(f"Unsafe zip entry in Strata control: {info.filename}")
            target = (destination / raw_name).resolve()
            if not target.is_relative_to(destination):
                raise RuntimeError(f"Zip path escapes Strata control root: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info, "r") as source, target.open("wb") as out:
                shutil.copyfileobj(source, out)


def strata_runtime_root(comfy_root: Path | str) -> Path:
    version = str(DEPENDENCIES["release_version"])
    return Path(comfy_root) / "strata" / version


def is_strata_runtime_installed(comfy_root: Path | str) -> bool:
    if os.name != "nt":
        return True
    runtime_root = strata_runtime_root(comfy_root)
    return all((runtime_root / rel).is_file() for rel in _REQUIRED_FILES)


def install_strata_runtime(*, comfy_root, downloader, cancel_event, log=None, progress=None):
    comfy_root = Path(comfy_root)
    if os.name != "nt":
        if log:
            log("[Strata] Provide a compatible Strata runtime under data/comfy/strata for this platform.")
        return None
    version = str(DEPENDENCIES["release_version"])
    runtime_root = strata_runtime_root(comfy_root)
    control_dir = runtime_root / "control"
    engine_dir = runtime_root / "engine"
    if is_strata_runtime_installed(comfy_root):
        return engine_dir / "strata.exe"

    control_pkg = DEPENDENCIES["windows_control"]
    engine_pkg = _select_engine_archive()
    cache_dir = comfy_root / ".installer-cache" / "strata_runtime"

    if not (control_dir / "python" / "python.exe").is_file() or not (control_dir / "serve" / "server.py").is_file():
        if log:
            log(f"[Strata] Control: {control_pkg['filename']} ({version})")
        control_dl = downloader.download(
            url=str(control_pkg["url"]),
            target=cache_dir / str(control_pkg["filename"]),
            expected_size=int(control_pkg["size"]),
            expected_sha256=str(control_pkg["sha256"]),
            cancel_event=cancel_event,
            progress=progress,
        )
        _extract_zip_safely(control_dl.path, control_dir)

    if not (engine_dir / "strata.exe").is_file() or not (engine_dir / "strata-vision.exe").is_file():
        if log:
            log(f"[Strata] Engine ({engine_pkg['variant']}): {engine_pkg['filename']} ({version})")
        engine_dl = downloader.download(
            url=str(engine_pkg["url"]),
            target=cache_dir / str(engine_pkg["filename"]),
            expected_size=int(engine_pkg["size"]),
            expected_sha256=str(engine_pkg["sha256"]),
            cancel_event=cancel_event,
            progress=progress,
        )
        _extract_tar_gz_safely(engine_dl.path, engine_dir)

    if not is_strata_runtime_installed(comfy_root):
        raise RuntimeError(f"Strata runtime files are incomplete: {runtime_root}")
    return engine_dir / "strata.exe"


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def prepare_strata_qwen4_model(*, comfy_root: Path | str, cancel_event=None, log=None) -> Path | None:
    """Run Strata's one-time GGUF trunk/pack/MTP preparation right after model install."""
    comfy_root = Path(comfy_root)
    if os.name != "nt" or not is_strata_runtime_installed(comfy_root):
        return None
    shard1_entry = next((m for m in strata_models() if m["id"] == _SHARD1_MODEL_ID), None)
    if shard1_entry is None:
        return None
    shard1 = (comfy_root / str(shard1_entry["relative_path"])).resolve()
    if not shard1.is_file():
        return None

    prepared = shard1.parent / _PREPARED_SUBDIR
    stamp_path = prepared / "prepared.json"
    trunk = prepared / "trunk40.gguf"
    pack = prepared / "pack"
    mtp_rt = prepared / "mtp-rt-blk40"
    profile = prepared / "expert-profile.bin"

    stat = shard1.stat()
    expected_stamp = {
        "schema_version": _PREPARED_SCHEMA_VERSION,
        "shard1_name": shard1.name,
        "shard1_size": int(stat.st_size),
        "shard1_mtime_ns": int(stat.st_mtime_ns),
    }
    if stamp_path.is_file():
        try:
            existing = json.loads(stamp_path.read_text(encoding="utf-8"))
            if (
                existing == expected_stamp
                and trunk.is_file()
                and (pack / "index.txt").is_file()
                and (pack / "tokenizer" / "vocab.json").is_file()
                and profile.is_file()
            ):
                return prepared
        except Exception:
            pass

    if cancel_event is not None and cancel_event.is_set():
        return None

    control_dir = strata_runtime_root(comfy_root) / "control"
    py_exe = control_dir / "python" / "python.exe"
    if log:
        log("[Strata] Qwen4 GGUF 최초 1회 최적화 변환 중 (약 2분 소요)...")
    if prepared.exists():
        shutil.rmtree(prepared, ignore_errors=True)
    prepared.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(control_dir)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def run_step(label: str, cmd: list[str], *, required: bool = True) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Strata 모델 준비가 중단되었습니다.")
        completed = subprocess.run(
            cmd,
            cwd=str(control_dir),
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=900,
            check=False,
            creationflags=flags,
        )
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "").strip()[-600:]
            if required:
                raise RuntimeError(f"Strata 모델 준비({label}) 실패 (exit {completed.returncode}): {tail}")
            if log:
                log(f"[Strata] 선택 단계({label}) 건너뜀: {tail}", "warning")

    run_step("trunk40", [str(py_exe), str(control_dir / "tools" / "qwen4_split_gguf.py"), "--gguf", str(shard1), "--out", str(trunk)])
    run_step("iq_pack", [str(py_exe), str(control_dir / "tools" / "iq_pack.py"), "--gguf", str(trunk), "--out", str(pack), "--compat-bf16"])
    run_step("mtp_rt", [str(py_exe), str(control_dir / "tools" / "qwen4_mtp_rt.py"), "--gguf", str(shard1), "--out", str(mtp_rt), "--experts", "native"], required=False)
    run_step(
        "expert_profile",
        [
            str(py_exe),
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from strata_control import qwen4_family; qwen4_family.write_uniform_profile(sys.argv[2])",
            str(control_dir),
            str(profile),
        ],
    )
    _write_json_atomic(stamp_path, expected_stamp)
    if log:
        log("[Strata] Qwen4 GGUF 최적화 변환 완료")
    return prepared


def cleanup_strata_prepared(comfy_root: Path | str, deleted_items: list[dict]) -> None:
    """Remove derived .strata-prepared cache if Qwen4 shard 1 was removed by workflow cleanup."""
    comfy_root = Path(comfy_root).resolve()
    for item in deleted_items:
        if item.get("id") != _SHARD1_MODEL_ID:
            continue
        rel = str(item.get("path") or "").strip()
        if not rel:
            continue
        prepared = (comfy_root / rel).resolve().parent / _PREPARED_SUBDIR
        if prepared.is_dir() and prepared.is_relative_to(comfy_root / "models"):
            shutil.rmtree(prepared, ignore_errors=True)
