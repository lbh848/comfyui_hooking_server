"""The app's own cloudflared copy, kept at the latest official release.

Copies live in data/cloudflared under versioned names, because Windows cannot
replace a running executable. A cloudflared installed on the system is only
ever run as a last resort; it is never changed. The settings server and the
worker share the folder, so checking and downloading happen under a file lock.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import platform
import re
import shutil
import ssl
import subprocess
import tarfile
import tempfile
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Callable

from app_paths import SOURCE_DIR, data_root, install_root
from configuration import settings_lock

LATEST_RELEASE_URL = "https://api.github.com/repos/cloudflare/cloudflared/releases/latest"
RELEASES_PAGE = "https://github.com/cloudflare/cloudflared/releases"
DOWNLOAD_URL = "https://github.com/cloudflare/cloudflared/releases/download/{version}/{asset}"
CHECK_TIMEOUT = 8.0
CHECK_VALID_SECONDS = 600.0
CHECK_RETRY_SECONDS = 30.0
DOWNLOAD_TIMEOUT = 900.0
# The connection request is limited to 180 s and starting the tunnel needs its own time.
ISSUE_WAIT_LIMIT = 100.0
VERSION_TIMEOUT = 20.0
SIZE_LIMIT = 200 * 1024 * 1024
# Longer than any connection request, so a copy that was just chosen is never removed.
RECENT_USE_SECONDS = 600.0
# Delay before the background refresh after an app update tries again; doubles per failure.
BACKGROUND_RETRY_SECONDS = 600.0
BACKGROUND_RETRY_LIMIT = 6 * 60 * 60.0
_VERSION_RE = re.compile(r"\d{4}\.\d{1,2}\.\d{1,3}")


class CloudflaredError(RuntimeError):
    """str() is shown to the user; detail is only logged."""

    def __init__(self, message: str, detail: str = "") -> None:
        super().__init__(message)
        self.detail = detail


def _error_message(exc: Exception) -> str:
    """Plain Korean reason for a failed check or download."""
    import httpx

    if isinstance(exc, CloudflaredError):
        return str(exc)
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "응답이 늦어 중단했습니다. 인터넷 연결을 확인한 뒤 다시 시도하세요."
    if isinstance(exc, httpx.HTTPStatusError):
        return f"GitHub가 오류({exc.response.status_code})로 응답했습니다. 잠시 후 다시 시도하세요."
    if isinstance(exc, httpx.HTTPError):
        return "GitHub에 연결하지 못했습니다. 인터넷 연결과 보안 프로그램을 확인한 뒤 다시 시도하세요."
    if isinstance(exc, OSError):
        return "파일을 저장하지 못했습니다. 디스크 공간과 폴더 권한을 확인한 뒤 다시 시도하세요."
    return "잠시 후 다시 시도하세요."


def _rate_limit_message(response) -> str | None:
    """User message when GitHub refused the request because of its request limit."""
    headers = response.headers
    limited = response.status_code == 429 or response.status_code == 403 and (
        headers.get("x-ratelimit-remaining") == "0" or "retry-after" in headers
    )
    if not limited:
        return None
    seconds = 0.0
    with suppress(ValueError):
        if "retry-after" in headers:
            seconds = float(headers["retry-after"])
        elif "x-ratelimit-reset" in headers:
            seconds = float(headers["x-ratelimit-reset"]) - time.time()
    when = f"약 {math.ceil(seconds / 60)}분 후" if 0 < seconds <= 24 * 60 * 60 else "잠시 후"
    return f"GitHub의 요청 한도에 도달했습니다. {when} 다시 시도하세요."


def _try_lock(stream) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except (BlockingIOError, PermissionError):
        return False


def _unlock(stream) -> None:
    if os.name == "nt":
        import msvcrt
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _cloudflared_asset(system: str, machine: str) -> tuple[str, str]:
    """(릴리스 자산 이름, 실행 파일 확장자).

    macOS 자산만 tgz 아카이브다. Windows 는 arm64 자산이 없어 amd64 를 쓴다.
    """
    name = machine.lower()
    arch = "arm64" if name in ("arm64", "aarch64") else (
        "arm" if name.startswith("arm") else "amd64"
    )
    if system == "Windows":
        return "cloudflared-windows-amd64.exe", ".exe"
    if system == "Darwin":
        return f"cloudflared-darwin-{arch}.tgz", ""
    return f"cloudflared-linux-{arch}", ""


def _is_ssl_error(exc: BaseException) -> bool:
    """예외 체인에 SSL 오류가 포함되어 있는지 확인한다."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ssl.SSLError):
            return True
        current = current.__cause__ or current.__context__
    return False


def build_cloudflared_ssl_contexts() -> list[tuple[str, Any]]:
    """OS 인증서 저장소와 certifi CA 번들을 활용한 SSL 컨텍스트 목록을 만든다."""
    ca_bundle: str | None = None
    try:
        import certifi

        candidate = certifi.where()
        if candidate and os.path.isfile(candidate):
            ca_bundle = candidate
    except ImportError:
        ca_bundle = None

    contexts: list[tuple[str, Any]] = []
    try:
        combined = ssl.create_default_context()
        if ca_bundle:
            combined.load_verify_locations(cafile=ca_bundle)
            contexts.append(("system+certifi", combined))
        else:
            contexts.append(("system", combined))
    except ssl.SSLError as exc:
        print(
            "[TUNNEL] OS 기본 SSL 컨텍스트 생성 실패; certifi 번들로 대체합니다: "
            f"{exc}"
        )

    if ca_bundle:
        contexts.append(("certifi", ssl.create_default_context(cafile=ca_bundle)))

    if not contexts:
        contexts.append(("system", ssl.create_default_context()))
    return contexts


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _binary_version(path: Path) -> str | None:
    """Version reported by the binary, or None when it cannot be run."""
    try:
        result = subprocess.run(
            [str(path), "--version"], capture_output=True, stdin=subprocess.DEVNULL, timeout=VERSION_TIMEOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"[TUNNEL] cloudflared 실행 확인 실패: path={path}, error={type(exc).__name__}: {exc}")
        return None
    match = _VERSION_RE.search(result.stdout.decode("utf-8", errors="replace"))
    if result.returncode or not match:
        print(f"[TUNNEL] cloudflared 실행 확인 실패: path={path}, returncode={result.returncode}")
        return None
    return match.group()


def _app_revision(project_root: Path) -> str | None:
    """Identify the installed app: the Git commit, or the macOS bundle's file inventory."""
    root = install_root(project_root)
    if (root / ".git").exists():
        try:
            result = subprocess.run(
                ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"], cwd=root,
                capture_output=True, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return None if result.returncode else result.stdout.decode("ascii", errors="replace").strip()
    try:
        return hashlib.sha256((root / ".soya-app-files.json").read_bytes()).hexdigest()
    except OSError:
        return None


class CloudflaredBinary:
    """Finds, downloads and refreshes the managed copy; one refresh runs at a time."""

    def __init__(self, project_root: str | Path = SOURCE_DIR,
                 running_path: Callable[[], str | None] = lambda: None) -> None:
        self.project_root = Path(project_root)
        self.directory = data_root(project_root) / "cloudflared"
        self.state_path = self.directory / "state.json"
        self.asset, self.suffix = _cloudflared_asset(platform.system(), platform.machine())
        # Downloaded by earlier app versions, which never refreshed it.
        self.legacy_path = self.project_root / ".bin" / f"cloudflared{self.suffix}"
        self._running_path = running_path
        self._startup_task: asyncio.Task | None = None
        self._task: asyncio.Task | None = None
        self._check_valid_until = 0.0
        self._error = ""
        # Path -> version of copies chosen without confirming that they are the latest.
        self.unconfirmed: dict[str, str] = {}

    def managed_copies(self) -> list[tuple[str, Path]]:
        """(version, path) of every managed copy, newest first."""
        copies = []
        for path in self.directory.glob(f"cloudflared-*{self.suffix}"):
            version = path.name.removeprefix("cloudflared-").removesuffix(self.suffix)
            if _VERSION_RE.fullmatch(version) and path.is_file():
                copies.append((version, path))
        return sorted(copies, key=lambda item: _version_key(item[0]), reverse=True)

    def _usable_managed_copy(self) -> tuple[str, Path] | None:
        for version, path in self.managed_copies():
            if _binary_version(path) == version:
                return version, path
        return None

    def app_updated(self) -> bool | None:
        """Whether the app changed since the last completed refresh; None when that is unknown."""
        revision = _app_revision(self.project_root)
        if revision is None:
            return None
        return revision != self._read_state().get("app_revision")

    def _read_state(self) -> dict:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return state if isinstance(state, dict) else {}

    def _write_state(self, state: dict) -> None:
        temporary = self.state_path.with_name(f"{self.state_path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(state), encoding="utf-8")
        os.replace(temporary, self.state_path)

    @staticmethod
    def _state_number(state: dict, key: str) -> float:
        """Number stored under key; anything else counts as missing."""
        value = state.get(key)
        return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else 0.0

    def _record_refresh(self, version: str, checked_at: float) -> None:
        self._write_state({"app_revision": _app_revision(self.project_root), "version": version,
                           "checked_at": checked_at})

    def _background_failures(self, state: dict) -> int:
        """Failed background refreshes for the installed app revision."""
        same = state.get("failed_revision") == _app_revision(self.project_root)
        return int(self._state_number(state, "failures")) if same else 0

    async def _record_background_failure(self) -> None:
        async with self._refresh_lock():
            state = self._read_state()
            failures = await asyncio.to_thread(self._background_failures, state)
            revision = await asyncio.to_thread(_app_revision, self.project_root)
            self._write_state({**state, "failures": failures + 1, "failed_at": time.time(),
                               "failed_revision": revision})

    def _background_delay(self) -> float:
        """Seconds until the refresh after an app update may be tried again, also across restarts."""
        state = self._read_state()
        failures = self._background_failures(state)
        if not failures:
            return 0.0
        delay = min(BACKGROUND_RETRY_LIMIT, BACKGROUND_RETRY_SECONDS * 2 ** min(failures - 1, 10))
        return min(delay, self._state_number(state, "failed_at") + delay - time.time())

    @asynccontextmanager
    async def _refresh_lock(self):
        """Only one process checks and downloads; the system frees the lock if it dies."""
        with (self.directory / ".refresh.lock").open("a+b") as stream:
            while not _try_lock(stream):
                await asyncio.sleep(0.25)
            try:
                yield
            finally:
                _unlock(stream)

    def _remove_unused(self) -> None:
        """Remove copies older than a working one. A running or just chosen copy stays."""
        usable = self._usable_managed_copy()
        running = self._running_path()
        old = []
        if usable is not None:
            old = [path for version, path in self.managed_copies() if _version_key(version) < _version_key(usable[0])]
            old.append(self.legacy_path)
        for path in old:
            if running is not None and Path(running) == path:
                continue
            try:
                with settings_lock(self.directory / "copies"):
                    if path.is_file() and time.time() - path.stat().st_mtime > RECENT_USE_SECONDS:
                        path.unlink()
            except OSError as exc:
                print(f"[TUNNEL] 사용 중인 이전 cloudflared는 나중에 정리합니다: path={path}, error={exc}")
        # The refresh lock is held, so these belong to a download that was cut off.
        for path in self.directory.glob("download-*"):
            shutil.rmtree(path, ignore_errors=True)

    async def _request(self, handle: Callable[[Any], Any]) -> Any:
        """Run handle(client), retrying with the other certificate store on TLS errors."""
        import httpx

        contexts = await asyncio.to_thread(build_cloudflared_ssl_contexts)
        for index, (label, ssl_context) in enumerate(contexts):
            try:
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(30.0, connect=10.0), follow_redirects=True,
                    headers={"User-Agent": "comfyui-hooking-server/1.0"}, verify=ssl_context,
                ) as client:
                    return await handle(client)
            except (httpx.HTTPError, ssl.SSLError, OSError) as exc:
                if not _is_ssl_error(exc):
                    raise
                if index + 1 < len(contexts):
                    print(
                        "[TUNNEL] cloudflared 다운로드 SSL 검증 실패; "
                        f"다른 인증서 저장소로 재시도합니다 ({label} -> {contexts[index + 1][0]}): {exc}"
                    )
                    continue
                raise CloudflaredError(
                    "보안 연결을 확인하지 못했습니다. 백신의 HTTPS 검사나 프록시 설정을 확인한 뒤 다시 시도하세요.",
                    str(exc),
                ) from exc

    async def _latest_release(self) -> tuple[str, int | None, str]:
        """(version, size, SHA-256) of this platform's asset in the latest release."""
        import httpx

        try:
            return await self._latest_release_from_api()
        except httpx.HTTPStatusError as exc:
            message = _rate_limit_message(exc.response)
            if message is None:
                raise
            print(f"[TUNNEL] GitHub API 요청 한도 초과; 릴리스 페이지를 확인합니다: status={exc.response.status_code}")
            try:
                return await self._latest_release_from_page()
            except Exception as page_exc:
                raise CloudflaredError(message, f"{type(page_exc).__name__}: {page_exc}") from exc

    async def _latest_release_from_page(self) -> tuple[str, None, str]:
        """The same digest, read from the release page, which the API request limit does not cover."""
        async def handle(client):
            latest = await client.get(f"{RELEASES_PAGE}/latest", follow_redirects=False)
            prefix = f"{RELEASES_PAGE}/tag/"
            location = latest.headers.get("location", "")
            version = location.removeprefix(prefix)
            if not location.startswith(prefix) or not _VERSION_RE.fullmatch(version):
                raise RuntimeError(f"unexpected latest release: status={latest.status_code}")
            page = await client.get(f"{RELEASES_PAGE}/expanded_assets/{version}", follow_redirects=False)
            page.raise_for_status()
            digests = set(re.findall(
                r'id="clipboard-button-sha256:([0-9a-f]{64})" '
                rf'aria-label="Copy to clipboard digest for {re.escape(self.asset)}"', page.text,
            ))
            if len(digests) != 1:
                raise RuntimeError(f"release page digests={len(digests)}")
            return version, None, digests.pop()

        return await asyncio.wait_for(self._request(handle), CHECK_TIMEOUT)

    async def _latest_release_from_api(self) -> tuple[str, int, str]:
        async def handle(client):
            response = await client.get(LATEST_RELEASE_URL, headers={"Accept": "application/vnd.github+json"})
            response.raise_for_status()
            return response.json()

        release = await asyncio.wait_for(self._request(handle), CHECK_TIMEOUT)
        version = str(release.get("tag_name") or "")
        asset = next((item for item in release.get("assets") or [] if item.get("name") == self.asset), None)
        if not _VERSION_RE.fullmatch(version) or asset is None:
            raise CloudflaredError("최신 버전 정보를 확인하지 못했습니다. 잠시 후 다시 시도하세요.",
                                   f"version={version!r}, asset={self.asset}")
        size = asset.get("size")
        # The checksums in the release text do not match the macOS archives; the asset digest does.
        digest = re.fullmatch(r"sha256:([0-9a-f]{64})", str(asset.get("digest") or ""))
        if digest is None or not isinstance(size, int) or not 0 < size <= SIZE_LIMIT:
            raise CloudflaredError("최신 버전 정보를 확인하지 못했습니다. 잠시 후 다시 시도하세요.",
                                   f"version={version}, size={size!r}, digest={asset.get('digest')!r}")
        return version, size, digest.group(1)

    async def _download(self, url: str, target: Path, size: int | None, sha256: str) -> None:
        async def handle(client):
            digest, written = hashlib.sha256(), 0
            async with client.stream("GET", url) as response:
                response.raise_for_status()
                if response.url.scheme != "https":
                    raise RuntimeError(f"redirected to a non-HTTPS address: {response.url.host}")
                with target.open("wb") as output:
                    async for chunk in response.aiter_bytes(256 * 1024):
                        written += len(chunk)
                        if written > (size or SIZE_LIMIT):
                            break
                        output.write(chunk)
                        digest.update(chunk)
            if size is not None and written != size or digest.hexdigest() != sha256:
                raise CloudflaredError(
                    "내려받은 파일이 올바르지 않습니다. 잠시 후 다시 시도하세요.",
                    f"size={written}/{size}, sha256={digest.hexdigest()}, expected={sha256}",
                )

        await asyncio.wait_for(self._request(handle), DOWNLOAD_TIMEOUT)

    def _install(self, downloaded: Path, version: str) -> Path:
        """Unpack, run once and switch; the final name only ever holds a working copy."""
        staged = downloaded
        if self.asset.endswith(".tgz"):
            staged = downloaded.with_name(f"cloudflared{self.suffix}")
            with tarfile.open(downloaded, "r:gz") as archive:
                member = next((item for item in archive if item.isfile()
                               and os.path.basename(item.name) == "cloudflared"), None)
                extracted = archive.extractfile(member) if member is not None and member.size <= SIZE_LIMIT else None
                if extracted is None:
                    raise CloudflaredError("내려받은 파일이 올바르지 않습니다. 잠시 후 다시 시도하세요.",
                                           "no executable in the archive")
                with extracted, staged.open("wb") as output:
                    shutil.copyfileobj(extracted, output)
        os.chmod(staged, 0o755)
        reported = _binary_version(staged)
        if reported != version:
            raise CloudflaredError(
                "내려받은 파일을 실행하지 못했습니다. 보안 프로그램을 확인한 뒤 다시 시도하세요.",
                f"expected={version}, actual={reported}",
            )
        target = self.directory / f"cloudflared-{version}{self.suffix}"
        for attempt in range(5):
            try:
                os.replace(staged, target)
                break
            except PermissionError:
                # Antivirus software can briefly hold a new executable open.
                if attempt == 4:
                    raise
                time.sleep(0.5)
        return target

    async def _refresh(self) -> float:
        """Return how long the result stays valid."""
        await asyncio.to_thread(self.directory.mkdir, parents=True, exist_ok=True)
        async with self._refresh_lock():
            return await self._refresh_locked()

    async def _refresh_locked(self) -> float:
        await asyncio.to_thread(self._remove_unused)
        current = await asyncio.to_thread(self._usable_managed_copy)
        state = self._read_state()
        checked_at = self._state_number(state, "checked_at")
        valid_for = CHECK_VALID_SECONDS - (time.time() - checked_at)
        if current is not None and state.get("version") == current[0] and 0 < valid_for <= CHECK_VALID_SECONDS:
            # The other process has just finished the same check.
            await asyncio.to_thread(self._record_refresh, current[0], checked_at)
            return valid_for
        version, size, sha256 = await self._latest_release()
        if current is None or _version_key(version) > _version_key(current[0]):
            print(f"[TUNNEL] cloudflared {version} 다운로드 중 (현재 {current[0] if current else '없음'})")
            with tempfile.TemporaryDirectory(
                dir=self.directory, prefix="download-", ignore_cleanup_errors=True,
            ) as temporary:
                downloaded = Path(temporary) / self.asset
                await self._download(DOWNLOAD_URL.format(version=version, asset=self.asset), downloaded, size, sha256)
                target = await asyncio.to_thread(self._install, downloaded, version)
            print(f"[TUNNEL] cloudflared {version} 준비 완료: {target}")
        else:
            version = current[0]
        await asyncio.to_thread(self._record_refresh, version, time.time())
        return CHECK_VALID_SECONDS

    async def _run_refresh(self) -> None:
        try:
            valid_for = await self._refresh()
            self._error = ""
        except Exception as exc:
            valid_for = CHECK_RETRY_SECONDS
            self._error = _error_message(exc)
            print("[TUNNEL] cloudflared 최신 버전 확인·다운로드 실패: "
                  f"{type(exc).__name__}: {exc} {getattr(exc, 'detail', '')}")
        self._check_valid_until = time.monotonic() + valid_for

    def start_refresh(self) -> asyncio.Task | None:
        """Join the running refresh or start one; None while the last check is still valid."""
        if self._task is None or self._task.done():
            if time.monotonic() < self._check_valid_until:
                return None
            self._task = asyncio.create_task(self._run_refresh())
        return self._task

    async def refresh_after_update(self, _app=None) -> None:
        """Startup hook: refresh once in the background when the app revision changed."""
        async def run():
            while await asyncio.to_thread(self.app_updated):
                delay = await asyncio.to_thread(self._background_delay)
                if delay <= 0:
                    task = self.start_refresh()
                    if task is not None:
                        await asyncio.wait({task})
                    if not self._error:
                        return
                    with suppress(OSError):
                        await self._record_background_failure()
                    delay = BACKGROUND_RETRY_SECONDS
                await asyncio.sleep(delay)

        self._startup_task = asyncio.create_task(run())

    async def close(self, _app=None) -> None:
        tasks = [task for task in (self._startup_task, self._task) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _select(self) -> tuple[str, Path, str] | None:
        """(version, path, source) of the best copy that runs."""
        managed = self._usable_managed_copy()
        if managed is not None:
            return *managed, "공방 관리 사본"
        system = shutil.which("cloudflared")
        for path, source in ((self.legacy_path, "이전 공방 사본"), (system and Path(system), "PC에 설치된 사본")):
            if path and path.is_file() and (version := _binary_version(path)):
                return version, path, source
        return None

    def _choose(self) -> tuple[str, Path, str] | None:
        """Select a copy and mark it as just used, so no process removes it before it starts."""
        for _ in range(3):
            selected = self._select()
            if selected is None or selected[2] == "PC에 설치된 사본":
                return selected
            try:
                with settings_lock(self.directory / "copies"):
                    if selected[1].is_file():
                        with suppress(OSError):  # A running copy can refuse this; it cannot be removed either.
                            os.utime(selected[1])
                        return selected
            except OSError as exc:
                # Without write access nothing can be removed here, so the copy is safe to start.
                print(f"[TUNNEL] cloudflared 폴더를 잠글 수 없습니다: {type(exc).__name__}: {exc}")
                return selected
        return None

    async def ensure(self) -> str:
        """Path to run for a new address: the latest version, or the best copy available."""
        if not self._error and await asyncio.to_thread(self._usable_managed_copy) is None:
            self._check_valid_until = 0.0  # The checked copy is missing or damaged.
        task = self.start_refresh()
        if task is not None:
            # A slow download keeps running in the background for the next address.
            await asyncio.wait({task}, timeout=ISSUE_WAIT_LIMIT)
        downloading = task is not None and not task.done()
        selected = await asyncio.to_thread(self._choose)
        if selected is None:
            if downloading:
                raise CloudflaredError("cloudflared를 아직 내려받고 있습니다. 잠시 후 「주소 발급」을 다시 누르세요.")
            self._check_valid_until = 0.0
            raise CloudflaredError(
                "cloudflared를 내려받지 못해 랜덤 주소를 발급할 수 없습니다. "
                + (self._error or "보안 프로그램을 확인한 뒤 다시 시도하세요.")
            )
        version, path, source = selected
        reason = ("다운로드가 아직 끝나지 않음" if downloading
                  else f"최신 버전 확인·다운로드 실패: {self._error}" if self._error else "최신 버전 확인됨")
        print(f"[TUNNEL] cloudflared {version} 사용: {source}, {reason}, path={path}")
        self.unconfirmed.pop(str(path), None)
        if downloading or self._error or source != "공방 관리 사본":
            self.unconfirmed[str(path)] = version
        return str(path)
