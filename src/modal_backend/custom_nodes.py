from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import traceback
from typing import Any, Mapping
from urllib.parse import urlsplit

from .manifest import load_manifest


# 사용자 관리 soya 노드는 매일 push하지 않으므로 로컬 사본을 Git 작업 트리 기준으로 올린다.
COPY_RULE_GIT_WORKTREE = "git_worktree"
LOCAL_NODE_MAX_BYTES = 256 * 1024 * 1024
LOCAL_NODES_TOTAL_MAX_BYTES = 512 * 1024 * 1024
LOCAL_COPY_IGNORE_NAMES = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "node_modules",
        "venv",
    }
)
LOCAL_COPY_IGNORE_SUFFIXES = frozenset({".pyc", ".pyo"})
LOCAL_COPY_IGNORE_PATTERNS = (
    ".git",
    ".git/**",
    "**/.git/**",
    ".mypy_cache",
    ".mypy_cache/**",
    "**/.mypy_cache/**",
    ".pytest_cache",
    ".pytest_cache/**",
    "**/.pytest_cache/**",
    ".ruff_cache",
    ".ruff_cache/**",
    "**/.ruff_cache/**",
    ".venv",
    ".venv/**",
    "**/.venv/**",
    "venv",
    "venv/**",
    "**/venv/**",
    "__pycache__",
    "__pycache__/**",
    "**/__pycache__/**",
    "node_modules",
    "node_modules/**",
    "**/node_modules/**",
    "**/*.pyc",
    "**/*.pyo",
)


def _is_safe_node_name(name: str) -> bool:
    raw = str(name or "")
    return bool(raw and raw not in {".", ".."} and Path(raw).name == raw)


def _manifest_node_names(project_root: Path) -> tuple[list[str], set[str]]:
    manifest = load_manifest(project_root)
    names: list[str] = []
    normalized: set[str] = set()
    for raw in manifest.get("custom_nodes", []):
        if not isinstance(raw, Mapping):
            print(
                "[MODAL_CUSTOM_NODES] manifest custom node 형식 오류: "
                f"type={type(raw).__name__}, value={raw!r}"
            )
            continue
        name = str(raw.get("name") or "").strip()
        if not _is_safe_node_name(name):
            print(
                "[MODAL_CUSTOM_NODES] manifest custom node 이름 제외: "
                f"name={name!r}"
            )
            continue
        names.append(name)
        normalized.add(name.casefold())
    return names, normalized


def _git_output(path: Path, *args: str, strip: bool = True) -> str:
    completed = subprocess.run(
        ["git", "-C", str(path), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    if completed.returncode != 0:
        error = (completed.stderr or completed.stdout).strip()
        print(
            "[MODAL_CUSTOM_NODES] Git 정보 조회 실패: "
            f"path={path}, args={args!r}, exit_code={completed.returncode}, "
            f"error={error[-1000:]}"
        )
        raise RuntimeError(error or f"git exit code {completed.returncode}")
    return completed.stdout.strip() if strip else completed.stdout


def _public_git_remote(remote: str) -> bool:
    raw = str(remote or "").strip()
    if not raw:
        return False
    try:
        parsed = urlsplit(raw)
    except ValueError as exc:
        print(
            "[MODAL_CUSTOM_NODES] Git remote URL 파싱 실패: "
            f"remote={raw!r}, error={type(exc).__name__}: {exc}"
        )
        traceback.print_exc()
        return False
    return (
        parsed.scheme in {"http", "https", "git"}
        and bool(parsed.netloc)
        and parsed.username is None
        and parsed.password is None
    )


def _local_tree_size(path: Path) -> tuple[int, int, list[str]]:
    total_bytes = 0
    total_files = 0
    warnings: list[str] = []
    try:
        walker = os.walk(path, topdown=True, followlinks=False)
        for current, directories, files in walker:
            current_path = Path(current)
            kept_directories: list[str] = []
            for name in directories:
                candidate = current_path / name
                if name in LOCAL_COPY_IGNORE_NAMES:
                    continue
                if candidate.is_symlink():
                    print(
                        "[MODAL_CUSTOM_NODES] 로컬 노드 심볼릭 링크 폴더 제외: "
                        f"node={path.name}, path={candidate}"
                    )
                    warnings.append(f"심볼릭 링크 폴더 제외: {candidate.relative_to(path)}")
                    continue
                kept_directories.append(name)
            directories[:] = kept_directories
            for name in files:
                candidate = current_path / name
                if candidate.suffix.casefold() in LOCAL_COPY_IGNORE_SUFFIXES:
                    continue
                if candidate.is_symlink():
                    print(
                        "[MODAL_CUSTOM_NODES] 로컬 노드 심볼릭 링크 파일 제외: "
                        f"node={path.name}, path={candidate}"
                    )
                    warnings.append(f"심볼릭 링크 파일 제외: {candidate.relative_to(path)}")
                    continue
                try:
                    size = candidate.stat().st_size
                except OSError as exc:
                    print(
                        "[MODAL_CUSTOM_NODES] 로컬 노드 파일 크기 조회 실패: "
                        f"path={candidate}, error={type(exc).__name__}: {exc}"
                    )
                    traceback.print_exc()
                    warnings.append(
                        f"읽을 수 없는 파일 제외: {candidate.relative_to(path)}"
                    )
                    continue
                total_bytes += max(0, int(size))
                total_files += 1
    except OSError as exc:
        print(
            "[MODAL_CUSTOM_NODES] 로컬 노드 탐색 실패: "
            f"path={path}, error={type(exc).__name__}: {exc}"
        )
        traceback.print_exc()
        raise
    return total_bytes, total_files, warnings


class LocalNodeCopyError(RuntimeError):
    """Git 작업 트리 기준으로 올릴 노드의 파일 목록을 만들 수 없다."""


def _git_worktree_files(path: Path) -> tuple[list[str], list[str]]:
    """Git이 작업 트리에서 보는 파일을 반환한다.

    추적 파일(미커밋 수정 포함)과 무시되지 않은 미추적 파일만 포함하고
    .gitignore 대상과 .git은 제외한다. 목록을 만들 수 없으면 다른 규칙으로
    대신 올리지 않고 LocalNodeCopyError를 낸다.
    """
    if not (path / ".git").exists():
        raise LocalNodeCopyError(
            f"{path.name} 폴더가 Git 저장소가 아니라(.git 없음) 올릴 파일을 정할 수 없습니다: {path}"
        )
    try:
        raw = _git_output(
            path,
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
            strip=False,
        )
    except subprocess.TimeoutExpired as exc:
        print(f"[MODAL_CUSTOM_NODES] Git 파일 목록 조회 시간 초과: path={path}")
        traceback.print_exc()
        raise LocalNodeCopyError(
            f"{path.name}의 Git 파일 목록 조회(git ls-files)가 {exc.timeout:.0f}초 안에 끝나지 않았습니다."
        ) from exc
    except Exception as exc:
        print(
            "[MODAL_CUSTOM_NODES] Git 파일 목록 조회 실패: "
            f"path={path}, error={type(exc).__name__}: {exc}"
        )
        traceback.print_exc()
        raise LocalNodeCopyError(
            f"{path.name}의 Git 파일 목록 조회(git ls-files)에 실패했습니다: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    files: list[str] = []
    warnings: list[str] = []
    for relative in dict.fromkeys(item for item in raw.split("\0") if item):
        candidate = path / relative
        if candidate.is_symlink():
            print(
                "[MODAL_CUSTOM_NODES] 로컬 노드 심볼릭 링크 파일 제외: "
                f"node={path.name}, path={candidate}"
            )
            warnings.append(f"심볼릭 링크 파일 제외: {relative}")
            continue
        if candidate.is_dir():
            # 서브모듈(gitlink)과 미추적 하위 저장소는 폴더 이름만 나오고 내용은 목록에 없다.
            nested = relative.rstrip("/")
            print(
                "[MODAL_CUSTOM_NODES] 하위 Git 저장소 내용 제외: "
                f"node={path.name}, path={nested}"
            )
            warnings.append(f"하위 Git 저장소/서브모듈 {nested}의 내용은 업로드되지 않습니다.")
            continue
        # 작업 트리에서 삭제된 추적 파일은 올릴 파일이 없다.
        if not candidate.is_file():
            continue
        files.append(relative)
    return files, warnings


def _local_copy_selection(
    path: Path,
    copy_rule: str,
) -> tuple[list[str] | None, list[str]]:
    """로컬 복사 대상 파일 목록. None이면 LOCAL_COPY_IGNORE_PATTERNS 규칙을 쓴다.

    git_worktree 규칙은 항상 목록을 돌려주거나 LocalNodeCopyError를 낸다.
    """
    if copy_rule != COPY_RULE_GIT_WORKTREE:
        return None, []
    return _git_worktree_files(path)


def _copy_match_key(relative: str) -> str:
    key = str(relative).replace("\\", "/")
    # Windows 파일 시스템은 대소문자를 구분하지 않으므로 Git 경로와 같은 기준으로 비교한다.
    return key.casefold() if os.name == "nt" else key


def local_copy_ignore(source_path: str | Path, copy_rule: str = ""):
    """Modal add_local_dir의 ignore 인자. 크기 계산과 같은 선택 규칙을 쓴다.

    배포 시 로컬에서만 호출된다. 파일 목록을 환경 변수로 넘기지 않고
    배포 프로세스가 노드 폴더에서 직접 다시 계산한다. git_worktree 목록을 만들 수
    없으면 LocalNodeCopyError가 그대로 올라가 배포가 중단된다.
    """
    files, warnings = _local_copy_selection(Path(source_path), copy_rule)
    for warning in warnings:
        print(f"[MODAL_CUSTOM_NODES] {Path(source_path).name}: {warning}")
    if files is None:
        return LOCAL_COPY_IGNORE_PATTERNS
    included = frozenset(_copy_match_key(relative) for relative in files)

    def ignore(relative: Path) -> bool:
        return _copy_match_key(Path(relative).as_posix()) not in included

    return ignore


def _local_build_node(
    path: Path,
    name: str,
    copy_rule: str = "",
) -> tuple[dict[str, Any], list[str]]:
    files, warnings = _local_copy_selection(path, copy_rule)
    if files is None:
        size_bytes, file_count, tree_warnings = _local_tree_size(path)
        warnings = [*warnings, *tree_warnings]
    else:
        size_bytes = 0
        for relative in files:
            size_bytes += max(0, int((path / relative).stat().st_size))
        file_count = len(files)
    node = {
        "name": name,
        "source_type": "local",
        "source_path": str(path.resolve()),
        "size_bytes": size_bytes,
        "file_count": file_count,
    }
    if copy_rule:
        node["copy_rule"] = copy_rule
    return node, warnings


def _ignored_relative_path(value: str) -> bool:
    path = Path(str(value or "").replace("\\", "/"))
    return any(part in LOCAL_COPY_IGNORE_NAMES for part in path.parts) or (
        path.suffix.casefold() in LOCAL_COPY_IGNORE_SUFFIXES
    )


def _git_has_local_changes(path: Path) -> bool:
    tracked = _git_output(path, "status", "--porcelain", "--untracked-files=no")
    if tracked:
        return True
    untracked = _git_output(path, "ls-files", "--others", "--exclude-standard")
    return any(
        not _ignored_relative_path(item)
        for item in untracked.splitlines()
        if item.strip()
    )


def inventory_custom_nodes(project_root: str | Path) -> dict[str, Any]:
    # modal_app imports this module inside the Modal container, which does not ship
    # app_paths. Only this local-side inventory needs it, so import it lazily.
    from app_paths import data_root
    from comfy_installer.panel_updates import SOYA_NODE_NAMES

    root = Path(project_root).resolve()
    custom_root = data_root(root) / "comfy" / "custom_nodes"
    manifest_names, manifest_normalized = _manifest_node_names(root)
    soya_normalized = {name.casefold() for name in SOYA_NODE_NAMES}
    found_soya: set[str] = set()
    build_nodes: list[dict[str, Any]] = []
    warnings: list[str] = []
    errors: list[str] = []
    skipped: list[dict[str, str]] = []
    local_total_bytes = 0

    def warn_missing_soya_nodes() -> None:
        for soya_name in SOYA_NODE_NAMES:
            if soya_name.casefold() in found_soya:
                continue
            fallback = (
                "manifest의 Git main 설치를 사용합니다."
                if soya_name.casefold() in manifest_normalized
                else "manifest에도 없어 설치되지 않습니다."
            )
            message = f"{soya_name}: 로컬 폴더가 없어 {fallback}"
            print(f"[MODAL_CUSTOM_NODES] 관리 soya 노드 로컬 사본 없음: {message}")
            warnings.append(message)

    def summary() -> dict[str, int]:
        return {
            "manifest": len(manifest_names),
            "git": sum(1 for item in build_nodes if item["source_type"] == "git"),
            "local": sum(1 for item in build_nodes if item["source_type"] == "local"),
            "skipped": len(skipped),
            "warning": len(warnings),
            "error": len(errors),
            "local_bytes": local_total_bytes,
        }

    if not custom_root.is_dir():
        message = f"로컬 custom_nodes 폴더가 없습니다: {custom_root}"
        print(f"[MODAL_CUSTOM_NODES] 인벤토리 조회 생략: {message}")
        warnings.append(message)
        warn_missing_soya_nodes()
        return {
            "manifest_nodes": manifest_names,
            "build_nodes": [],
            "skipped": skipped,
            "warnings": warnings,
            "errors": errors,
            "summary": summary(),
        }

    # 관리 soya 노드를 먼저 처리해 전체 크기 한도를 우선 배정한다.
    for path in sorted(
        custom_root.iterdir(),
        key=lambda item: (item.name.casefold() not in soya_normalized, item.name.casefold()),
    ):
        if not path.is_dir() or path.is_symlink():
            if path.is_symlink():
                reason = "최상위 심볼릭 링크 custom node는 동기화하지 않습니다."
                print(
                    "[MODAL_CUSTOM_NODES] 심볼릭 링크 노드 제외: "
                    f"path={path}, reason={reason}"
                )
                skipped.append({"name": path.name, "reason": reason})
                if path.name.casefold() in soya_normalized:
                    # Git main으로 조용히 대체하지 않고 배포를 막는다.
                    found_soya.add(path.name.casefold())
                    errors.append(
                        f"관리 soya 노드 {path.name}를 Modal 이미지에 포함할 수 없습니다: "
                        f"{reason} 실제 폴더로 두세요: {path}"
                    )
            continue
        name = path.name
        if name in LOCAL_COPY_IGNORE_NAMES or name.startswith("."):
            continue
        if not _is_safe_node_name(name):
            reason = "안전하지 않은 custom node 폴더 이름입니다."
            print(
                "[MODAL_CUSTOM_NODES] custom node 이름 제외: "
                f"name={name!r}, path={path}"
            )
            skipped.append({"name": name, "reason": reason})
            continue
        is_soya = name.casefold() in soya_normalized
        if is_soya:
            found_soya.add(name.casefold())
        elif name.casefold() in manifest_normalized:
            continue

        git_marker = path / ".git"
        if not is_soya and git_marker.exists():
            try:
                remote = _git_output(path, "remote", "get-url", "origin")
                commit = _git_output(path, "rev-parse", "HEAD")
                dirty = _git_has_local_changes(path)
                if _public_git_remote(remote) and not dirty:
                    build_nodes.append(
                        {
                            "name": name,
                            "source_type": "git",
                            "repository": remote,
                            "ref": commit,
                        }
                    )
                    continue
                fallback_reason = (
                    "로컬 변경 사항이 있어 현재 파일을 복사합니다."
                    if dirty
                    else "Modal에서 직접 접근할 수 없는 Git remote라 현재 파일을 복사합니다."
                )
                print(
                    "[MODAL_CUSTOM_NODES] Git 노드를 로컬 복사로 전환: "
                    f"name={name}, remote={remote!r}, reason={fallback_reason}"
                )
                warnings.append(f"{name}: {fallback_reason}")
            except Exception as exc:
                print(
                    "[MODAL_CUSTOM_NODES] Git 노드 분석 실패 후 로컬 복사 시도: "
                    f"name={name}, path={path}, error={type(exc).__name__}: {exc}"
                )
                traceback.print_exc()
                warnings.append(
                    f"{name}: Git 정보를 읽지 못해 현재 파일 복사를 시도합니다."
                )

        def reject(reason: str) -> None:
            skipped.append({"name": name, "reason": reason})
            if is_soya:
                # soya 노드 없이 배포하면 워커가 쓸모없으므로 배포를 막는다.
                errors.append(
                    f"관리 soya 노드 {name}를 Modal 이미지에 포함할 수 없습니다: {reason}"
                )

        try:
            node, node_warnings = _local_build_node(
                path,
                name,
                COPY_RULE_GIT_WORKTREE if is_soya else "",
            )
        except LocalNodeCopyError as exc:
            reject(str(exc))
            continue
        except OSError as exc:
            print(
                "[MODAL_CUSTOM_NODES] 로컬 노드 파일 읽기 실패: "
                f"name={name}, path={path}, error={type(exc).__name__}: {exc}"
            )
            traceback.print_exc()
            reject(f"로컬 파일을 읽지 못했습니다: {type(exc).__name__}: {exc}")
            continue
        size_bytes = int(node["size_bytes"])
        for warning in node_warnings:
            warnings.append(f"{name}: {warning}")
        if size_bytes > LOCAL_NODE_MAX_BYTES:
            reason = (
                f"로컬 복사 크기 제한 초과: {size_bytes / 1024 ** 2:.1f} MiB > "
                f"{LOCAL_NODE_MAX_BYTES / 1024 ** 2:.0f} MiB"
            )
            print(
                "[MODAL_CUSTOM_NODES] 대용량 로컬 노드 제외: "
                f"name={name}, size_bytes={size_bytes}, limit={LOCAL_NODE_MAX_BYTES}"
            )
            reject(reason)
            continue
        if local_total_bytes + size_bytes > LOCAL_NODES_TOTAL_MAX_BYTES:
            reason = (
                "로컬 custom node 전체 복사 크기 제한을 초과합니다: "
                f"{(local_total_bytes + size_bytes) / 1024 ** 2:.1f} MiB > "
                f"{LOCAL_NODES_TOTAL_MAX_BYTES / 1024 ** 2:.0f} MiB"
            )
            print(
                "[MODAL_CUSTOM_NODES] 로컬 노드 전체 크기 제한으로 제외: "
                f"name={name}, accumulated_bytes={local_total_bytes}, "
                f"node_bytes={size_bytes}, limit={LOCAL_NODES_TOTAL_MAX_BYTES}"
            )
            reject(reason)
            continue
        local_total_bytes += size_bytes
        build_nodes.append(node)

    warn_missing_soya_nodes()
    return {
        "manifest_nodes": manifest_names,
        "build_nodes": build_nodes,
        "skipped": skipped,
        "warnings": warnings,
        "errors": errors,
        "summary": summary(),
    }


def public_custom_node_inventory(inventory: Mapping[str, Any]) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = []
    for raw in inventory.get("build_nodes", []):
        if not isinstance(raw, Mapping):
            continue
        item = {
            "name": str(raw.get("name") or ""),
            "source_type": str(raw.get("source_type") or ""),
        }
        if item["source_type"] == "git":
            item["repository"] = str(raw.get("repository") or "")
            item["ref"] = str(raw.get("ref") or "")
        else:
            item["size_bytes"] = max(0, int(raw.get("size_bytes") or 0))
            item["file_count"] = max(0, int(raw.get("file_count") or 0))
        nodes.append(item)
    return {
        "manifest_nodes": [str(name) for name in inventory.get("manifest_nodes", [])],
        "discovered_nodes": nodes,
        "skipped": [
            {
                "name": str(item.get("name") or ""),
                "reason": str(item.get("reason") or ""),
            }
            for item in inventory.get("skipped", [])
            if isinstance(item, Mapping)
        ],
        "warnings": [str(item) for item in inventory.get("warnings", [])],
        "errors": [str(item) for item in inventory.get("errors", [])],
        "summary": dict(inventory.get("summary") or {}),
    }


def deploy_custom_nodes_json(inventory: Mapping[str, Any]) -> str:
    errors = [str(item) for item in inventory.get("errors", []) if str(item)]
    if errors:
        print(f"[MODAL_CUSTOM_NODES] 배포 중단: errors={errors!r}")
        raise ValueError(" / ".join(errors))
    result: list[dict[str, Any]] = []
    for raw in inventory.get("build_nodes", []):
        if not isinstance(raw, Mapping):
            continue
        name = str(raw.get("name") or "")
        source_type = str(raw.get("source_type") or "")
        if not _is_safe_node_name(name) or source_type not in {"git", "local"}:
            print(
                "[MODAL_CUSTOM_NODES] 배포 인벤토리 항목 제외: "
                f"name={name!r}, source_type={source_type!r}"
            )
            continue
        if source_type == "git":
            result.append(
                {
                    "name": name,
                    "source_type": "git",
                    "repository": str(raw.get("repository") or ""),
                    "ref": str(raw.get("ref") or ""),
                }
            )
        else:
            item = {
                "name": name,
                "source_type": "local",
                "source_path": str(raw.get("source_path") or ""),
            }
            copy_rule = str(raw.get("copy_rule") or "")
            if copy_rule:
                item["copy_rule"] = copy_rule
            result.append(item)
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
