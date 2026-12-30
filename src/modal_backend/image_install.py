"""Modal Image 빌드 중 고정 ComfyUI custom node를 설치한다."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import traceback
import urllib.request
import zipfile
from pathlib import Path


COMFY_ROOT = Path("/root/ComfyUI")
MANIFEST_PATH = Path("/opt/soya/install_manifest.json")
# Modal(add_local_dir)과 Vast(sftp)가 로컬 custom node 사본을 올려 두는 위치.
LOCAL_CUSTOM_NODES_ROOT = "/opt/soya/local_custom_nodes"
# 이미지 빌드 때 노드 자신의 install.py로 고정 학습 엔진(runtime/)을 미리 받는 노드.
# 컨테이너 시작 때 같은 install.py가 기존 엔진을 재사용해 ComfyUI 준비 시간을 넘기지 않는다.
# 다른 노드의 install.py(예: soya-custom-nodes의 제약 없는 pip install)는 실행하지 않는다.
BUILD_ENGINE_PREFETCH_NODE_NAMES = ("comfyui-instant-lora_v_soya",)


def _run(args: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[MODAL_IMAGE] 실행: {' '.join(args[:3])}")
    subprocess.run(args, cwd=cwd, env=env, check=True)


def _download(node: dict, target: Path) -> None:
    digest = hashlib.sha256()
    size = 0
    request = urllib.request.Request(
        str(node["url"]),
        headers={"User-Agent": "soya-comfy-modal-image/1.0"},
    )
    with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as output:
        while True:
            chunk = response.read(4 * 1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    expected_size = int(node.get("size") or 0)
    expected_sha = str(node.get("sha256") or "").lower()
    if expected_size and size != expected_size:
        raise RuntimeError(
            f"{node['name']} 아카이브 용량 불일치: expected={expected_size}, actual={size}"
        )
    if expected_sha and digest.hexdigest() != expected_sha:
        raise RuntimeError(
            f"{node['name']} 아카이브 SHA-256 불일치: "
            f"expected={expected_sha}, actual={digest.hexdigest()}"
        )


_PROTECTED_PACKAGES = ("torch", "torchvision", "torchaudio", "sageattention")

# MOSS V2 학습 엔진은 flash_attn이 없으면 SDPA로 내려가고, compile된 블록에
# 토큰 길이 % 8 guard가 생겨 LoKr/LoRA 학습의 동적 토큰 범위와 충돌한다.
# 런타임 이미지(torch 2.11.0+cu128, Python 3.12)에 맞는 로컬과 같은 2.8.3 빌드.
FLASH_ATTN_WHEEL = {
    "name": "flash_attn-2.8.3+cu128torch2.11-cp312-cp312-linux_x86_64.whl",
    "url": (
        "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/"
        "v0.9.4/flash_attn-2.8.3%2Bcu128torch2.11-cp312-cp312-linux_x86_64.whl"
    ),
    "size": 253571348,
    "sha256": "a16162f436286cc03ebbfb174c0853343ed98ae13c37abf1042947668ec40549",
}


def _write_runtime_constraints(temp_dir: Path) -> Path:
    lines: list[str] = []
    for package_name in _PROTECTED_PACKAGES:
        try:
            version = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            continue
        lines.append(f"{package_name}=={version}")
    constraints_path = temp_dir / "constraints.txt"
    constraints_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return constraints_path


def _pip_install_requirements(requirements: Path, constraints: Path) -> None:
    if shutil.which("uv"):
        _run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                sys.executable,
                "-c",
                str(constraints),
                "-r",
                str(requirements),
            ]
        )
        return
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "-c",
            str(constraints),
            "-r",
            str(requirements),
        ]
    )


def _sync_comfyui(manifest: dict, constraints: Path) -> None:
    comfy = manifest.get("comfy")
    if not isinstance(comfy, dict):
        return
    target_ref = str(comfy.get("ref") or "").strip()
    repository = str(comfy.get("repository") or "").strip()
    if not target_ref or not (COMFY_ROOT / ".git").exists():
        return
    current = subprocess.run(
        ["git", "-C", str(COMFY_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    ).stdout.strip()
    if current == target_ref:
        print(f"[MODAL_IMAGE] ComfyUI 버전 일치: {target_ref}")
        return
    print(f"[MODAL_IMAGE] ComfyUI 업데이트: {current} -> {target_ref}")
    if repository:
        existing_remote = subprocess.run(
            ["git", "-C", str(COMFY_ROOT), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if existing_remote.returncode == 0:
            if existing_remote.stdout.strip() != repository:
                _run(["git", "-C", str(COMFY_ROOT), "remote", "set-url", "origin", repository])
        else:
            _run(["git", "-C", str(COMFY_ROOT), "remote", "add", "origin", repository])
    _run(["git", "-C", str(COMFY_ROOT), "fetch", "--depth", "1", "origin", target_ref])
    _run(["git", "-C", str(COMFY_ROOT), "checkout", "--detach", "FETCH_HEAD"])
    comfy_requirements = COMFY_ROOT / "requirements.txt"
    if comfy_requirements.is_file():
        print("[MODAL_IMAGE] ComfyUI 의존성 동기화")
        _pip_install_requirements(comfy_requirements, constraints)


def _install_flash_attn() -> None:
    try:
        print(f"[MODAL_IMAGE] flash_attn 설치됨: {importlib.metadata.version('flash_attn')}")
        return
    except importlib.metadata.PackageNotFoundError:
        pass
    print(f"[MODAL_IMAGE] flash_attn 설치: {FLASH_ATTN_WHEEL['name']}")
    with tempfile.TemporaryDirectory(prefix="soya-modal-flash-attn-") as temp_dir:
        wheel = Path(temp_dir) / FLASH_ATTN_WHEEL["name"]
        _download(FLASH_ATTN_WHEEL, wheel)
        # 의존성(torch, einops)은 이미 고정 설치되어 있다. 해석 단계에서 torch를 건드리지 않는다.
        if shutil.which("uv"):
            _run(["uv", "pip", "install", "--python", sys.executable, "--no-deps", str(wheel)])
        else:
            _run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps", str(wheel)])
    _run([sys.executable, "-c", "import flash_attn, flash_attn_2_cuda; print('[MODAL_IMAGE] flash_attn:', flash_attn.__version__)"])


def _install_archive(node: dict, destination: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="soya-modal-node-") as temp_dir:
        suffix = ".tar.gz" if str(node.get("url") or "").lower().endswith((".tar.gz", ".tgz")) else ".zip"
        archive_path = Path(temp_dir) / f"node{suffix}"
        _download(node, archive_path)
        destination.mkdir(parents=True, exist_ok=False)
        root = destination.resolve()
        if zipfile.is_zipfile(archive_path):
            with zipfile.ZipFile(archive_path, "r") as archive:
                for info in archive.infolist():
                    target = (destination / info.filename).resolve()
                    if target != root and root not in target.parents:
                        raise RuntimeError(
                            f"{node['name']} 아카이브에 안전하지 않은 경로가 있습니다: {info.filename}"
                        )
                archive.extractall(destination)
        elif tarfile.is_tarfile(archive_path):
            with tarfile.open(archive_path, "r:*") as archive:
                members = archive.getmembers()
                for member in members:
                    if member.issym() or member.islnk() or member.isdev():
                        raise RuntimeError(
                            f"{node['name']} 아카이브에 허용되지 않는 항목이 있습니다: {member.name}"
                        )
                    member_path = Path(member.name)
                    if member_path.is_absolute() or ".." in member_path.parts:
                        raise RuntimeError(
                            f"{node['name']} 아카이브에 안전하지 않은 경로가 있습니다: {member.name}"
                        )
                    target = (destination / member.name).resolve()
                    if target != root and root not in target.parents:
                        raise RuntimeError(
                            f"{node['name']} 아카이브에 안전하지 않은 경로가 있습니다: {member.name}"
                        )
                try:
                    archive.extractall(destination, members=members, filter="data")
                except TypeError:
                    archive.extractall(destination, members=members)
        else:
            raise RuntimeError(f"{node['name']} 아카이브 형식을 인식할 수 없습니다.")


def _install_git(node: dict, destination: Path) -> None:
    target = str(node.get("tracking_branch") or node.get("ref") or "main")
    _run(["git", "init", str(destination)])
    _run(["git", "remote", "add", "origin", str(node["repository"])], destination)
    _run(["git", "fetch", "--depth", "1", "origin", target], destination)
    _run(["git", "checkout", "--detach", "FETCH_HEAD"], destination)


def _install_local(node: dict, destination: Path) -> None:
    # Vast 인벤토리 env에는 bundled_path가 없다. 빈 값이 Path(".")가 되어
    # 현재 폴더를 복사하지 않도록 공통 업로드 위치를 기본값으로 쓴다.
    raw_bundled_path = str(node.get("bundled_path") or "").strip()
    bundled_path = Path(raw_bundled_path or f"{LOCAL_CUSTOM_NODES_ROOT}/{node['name']}")
    if not bundled_path.is_dir():
        raise FileNotFoundError(
            f"{node['name']}의 패키징된 로컬 소스가 없습니다: {bundled_path}"
        )
    shutil.copytree(bundled_path, destination)


def _extra_nodes() -> list[dict]:
    raw = os.environ.get("SOYA_MODAL_IMAGE_CUSTOM_NODES", "[]")
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise TypeError("추가 custom node 인벤토리는 배열이어야 합니다.")
    result: list[dict] = []
    for node in parsed:
        if not isinstance(node, dict):
            raise TypeError("추가 custom node 항목은 객체여야 합니다.")
        name = str(node.get("name") or "")
        if not name or name in {".", ".."} or Path(name).name != name:
            raise ValueError(f"안전하지 않은 custom node 이름입니다: {name!r}")
        result.append(node)
    return result


def install() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="soya-modal-constraints-") as temp_dir:
        constraints = _write_runtime_constraints(Path(temp_dir))
        _sync_comfyui(manifest, constraints)
        _install_flash_attn()
        custom_root = COMFY_ROOT / "custom_nodes"
        custom_root.mkdir(parents=True, exist_ok=True)
        nodes = list(manifest.get("custom_nodes", []))
        known_names = {
            str(node.get("name") or "").casefold(): index
            for index, node in enumerate(nodes)
        }
        for node in _extra_nodes():
            normalized = str(node.get("name") or "").casefold()
            if normalized in known_names:
                if node.get("source_type") == "local":
                    # 로컬 사본(사용자 관리 soya 노드)은 manifest Git 설치를 대체한다.
                    print(f"[MODAL_IMAGE] manifest 노드를 로컬 사본으로 대체: {node.get('name')}")
                    nodes[known_names[normalized]] = node
                    continue
                print(f"[MODAL_IMAGE] manifest 중복 추가 노드 제외: {node.get('name')}")
                continue
            known_names[normalized] = len(nodes)
            nodes.append(node)
        for node in nodes:
            destination = custom_root / str(node["name"])
            if destination.exists():
                print(f"[MODAL_IMAGE] 기존 노드 재사용: {node['name']}")
                continue
            print(f"[MODAL_IMAGE] 노드 설치: {node['name']}")
            if node.get("source_type") == "archive":
                _install_archive(node, destination)
            elif node.get("source_type") == "git":
                _install_git(node, destination)
            elif node.get("source_type") == "local":
                _install_local(node, destination)
            else:
                raise RuntimeError(
                    f"지원하지 않는 custom node 소스입니다: {node.get('source_type')!r}"
                )

        requirement_files = sorted(custom_root.glob("*/requirements.txt"))
        for requirements in requirement_files:
            print(f"[MODAL_IMAGE] 의존성 설치: {requirements.parent.name}")
            _pip_install_requirements(requirements, constraints)

        for name in BUILD_ENGINE_PREFETCH_NODE_NAMES:
            _prefetch_node_engines(custom_root / name, constraints)


def _prefetch_node_engines(node_root: Path, constraints: Path) -> None:
    installer = node_root / "install.py"
    if not installer.is_file():
        print(f"[MODAL_IMAGE] 학습 엔진 사전 준비 생략(install.py 없음): {node_root.name}")
        return
    # ComfyUI도 같은 PATH의 python으로 실행되므로 install.py의 준비 표식 서명
    # (sys.executable, Python, torch 버전)이 컨테이너 시작 때와 일치한다.
    print(f"[MODAL_IMAGE] 학습 엔진 사전 준비: {node_root.name}, python={sys.executable}")
    # install.py 안의 uv/pip 설치가 torch·sageattention 고정 버전을 바꾸지 못하게 한다.
    env = {
        **os.environ,
        "UV_CONSTRAINT": str(constraints),
        "PIP_CONSTRAINT": str(constraints),
    }
    try:
        _run([sys.executable, str(installer)], node_root, env)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"{node_root.name} 학습 엔진 사전 준비(install.py)가 실패했습니다: "
            f"exit_code={exc.returncode}"
        ) from exc


if __name__ == "__main__":
    try:
        install()
    except Exception as exc:
        print(f"[MODAL_IMAGE] custom node 설치 실패: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise
