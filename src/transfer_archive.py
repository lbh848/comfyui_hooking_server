"""Untrusted-ZIP validation and streaming shared by the bot and model preset transfers."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
from urllib.parse import unquote, urlsplit
import zipfile
import zlib

from comfy_installer.downloader import DownloadCancelled
from comfy_installer.model_previews import PREVIEW_EXTENSIONS, preview_path


MAX_IMPORT_ZIP_SIZE_GB = 20
MAX_IMPORT_ZIP_SIZE = MAX_IMPORT_ZIP_SIZE_GB * 1024 * 1024 * 1024
MAX_MANIFEST_JSON_BYTES = 64 * 1024 * 1024
STREAM_CHUNK_SIZE = 1024 * 1024
_WINDOWS_RESERVED_STEMS = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}
_ILLEGAL_PART_RE = re.compile(r'[<>:"|?*\x00-\x1f]')


def safe_relative_posix(value: str, *, single_segment: bool = False) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"허용되지 않는 상대 경로입니다: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts:
        raise ValueError(f"허용되지 않는 상대 경로입니다: {value!r}")
    if single_segment and len(path.parts) != 1:
        raise ValueError(f"파일 이름 형식을 확인하세요: {value!r}")
    for part in path.parts:
        if (
            not part
            or part in {".", ".."}
            or part.endswith((".", " "))
            or _ILLEGAL_PART_RE.search(part)
            or part.split(".", 1)[0].upper() in _WINDOWS_RESERVED_STEMS
        ):
            raise ValueError(f"허용되지 않는 경로 이름입니다: {value!r}")
    return path


def is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    return mode == stat.S_IFLNK


def is_link_or_junction(path: Path) -> bool:
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def ensure_inside(root: Path, candidate: Path) -> Path:
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    if resolved_candidate == resolved_root or not resolved_candidate.is_relative_to(resolved_root):
        raise ValueError(f"허용된 폴더 범위를 벗어난 경로입니다: {candidate}")
    return resolved_candidate


def copy_stream_with_sha256(
    source: Path, writer, *, on_chunk: Callable[[bytes], None] | None = None,
) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    with source.open("rb") as reader:
        while chunk := reader.read(STREAM_CHUNK_SIZE):
            if on_chunk is not None:
                on_chunk(chunk)
            writer.write(chunk)
            digest.update(chunk)
            total += len(chunk)
    return total, digest.hexdigest()


def find_lora_preview(lora_file: Path, entry: dict, read_root: Path) -> Path | None:
    raw_preview_url = str(entry.get("preview_url") or "").strip()
    if raw_preview_url:
        try:
            name = unquote(urlsplit(raw_preview_url).path.rsplit("/", 1)[-1])
            if name:
                safe_name = safe_relative_posix(name, single_segment=True).as_posix()
                if Path(safe_name).suffix.lower() in PREVIEW_EXTENSIONS:
                    candidate = lora_file.parent / safe_name
                    if (
                        candidate.is_file()
                        and not is_link_or_junction(candidate)
                        and candidate.resolve().is_relative_to(read_root.resolve())
                    ):
                        return candidate
        except ValueError:
            pass

    found = preview_path(lora_file, read_root)
    if found is not None and found.is_file():
        return found

    for ext in PREVIEW_EXTENSIONS:
        candidate = lora_file.parent / f"{lora_file.stem}-1{ext}"
        if (
            candidate.is_file()
            and not is_link_or_junction(candidate)
            and candidate.resolve().is_relative_to(read_root.resolve())
        ):
            return candidate
    return None


def read_zip_json(archive: zipfile.ZipFile, name: str):
    try:
        info = archive.getinfo(name)
    except KeyError as exc:
        raise ValueError(f"봇 익스포트 파일에 '{name}'이 없습니다.") from exc
    if is_zip_symlink(info):
        raise ValueError(f"안전하지 않은 링크 항목이 포함되어 있습니다: {name}")
    if info.file_size > MAX_MANIFEST_JSON_BYTES:
        raise ValueError(f"메타데이터 파일 크기가 너무 큽니다: {name}")
    try:
        raw = archive.read(info)
    except RuntimeError as exc:
        detail = str(exc).lower()
        if "encrypted" in detail or "password" in detail:
            raise ValueError("암호가 설정된 ZIP 파일은 가져올 수 없습니다.") from None
        raise ValueError(f"ZIP 파일 내부 '{name}'을(를) 읽지 못했습니다. 파일이 손상되었는지 확인하세요.") from None
    except NotImplementedError:
        raise ValueError("지원하지 않는 압축 방식의 ZIP 파일입니다.") from None
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, EOFError):
        raise ValueError(
            f"ZIP 파일이 손상되어 '{name}'을(를) 읽을 수 없습니다. 파일을 다시 익스포트하거나 다운로드한 뒤 시도하세요."
        ) from None
    try:
        return json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"'{name}' JSON 형식을 읽을 수 없습니다.") from exc


def validate_archive_entries(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    entries: dict[str, zipfile.ZipInfo] = {}
    for info in archive.infolist():
        if info.is_dir():
            continue
        if is_zip_symlink(info):
            raise ValueError(f"심볼릭 링크가 포함된 ZIP 파일은 가져올 수 없습니다: {info.filename}")
        normalized = safe_relative_posix(info.filename).as_posix()
        if normalized in entries:
            raise ValueError(f"중복된 파일 경로가 포함되어 있습니다: {normalized}")
        entries[normalized] = info
    return entries


@contextmanager
def open_zip_entry(archive: zipfile.ZipFile, info: zipfile.ZipInfo):
    """Open one ZIP entry for reading, turning every archive failure into a clear ValueError."""
    name = Path(info.filename).name
    try:
        with archive.open(info, "r") as reader:
            yield reader
    except DownloadCancelled:
        raise  # A cancelled transfer does not mean the file is damaged.
    except NotImplementedError:  # A RuntimeError subclass, so it is checked first.
        raise ValueError("지원하지 않는 압축 방식의 ZIP 파일입니다.") from None
    except RuntimeError as exc:
        detail = str(exc).lower()
        if "encrypted" in detail or "password" in detail:
            raise ValueError("암호가 설정된 ZIP 파일은 가져올 수 없습니다.") from None
        raise ValueError(f"ZIP 파일 내부 '{name}'을(를) 추출하지 못했습니다. 파일이 손상되었는지 확인하세요.") from None
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, EOFError):
        raise ValueError(
            f"ZIP 파일이 손상되어 '{name}'을(를) 추출할 수 없습니다. "
            "파일을 다시 익스포트하거나 다운로드한 뒤 시도하세요."
        ) from None


def extract_zip_entry(
    archive: zipfile.ZipFile, info: zipfile.ZipInfo, destination: Path,
    *, on_chunk: Callable[[bytes], None] | None = None,
) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open_zip_entry(archive, info) as reader, destination.open("wb") as writer:
        while chunk := reader.read(STREAM_CHUNK_SIZE):
            if on_chunk is not None:
                on_chunk(chunk)
            writer.write(chunk)
            written += len(chunk)
    return written


async def receive_zip_part(part, destination: Path) -> int:
    """Stream one multipart ZIP field to disk without buffering it in memory."""
    size = 0
    with destination.open("wb") as stream:
        while chunk := await part.read_chunk(size=STREAM_CHUNK_SIZE):
            size += len(chunk)
            if size > MAX_IMPORT_ZIP_SIZE:
                raise ValueError(f"ZIP 파일은 {MAX_IMPORT_ZIP_SIZE_GB}GB 이하만 가져올 수 있습니다.")
            writing = asyncio.create_task(asyncio.to_thread(stream.write, chunk))
            try:
                await asyncio.shield(writing)
            except asyncio.CancelledError:
                await asyncio.gather(writing, return_exceptions=True)
                raise
    if size == 0:
        raise ValueError("선택한 ZIP 파일이 비어 있습니다.")
    return size
