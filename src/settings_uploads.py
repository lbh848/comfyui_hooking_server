"""Stream local model uploads and publish complete files into the library."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path, PurePosixPath
import stat
import tempfile
import zipfile
import zlib

from aiohttp import BodyPartReader, web
from PIL import Image, UnidentifiedImageError

from comfy_installer.model_metadata import METADATA_MAX_SIZE, complete_model_metadata, metadata_details, read_model_metadata
from settings_resources import METADATA_SUFFIXES, MODEL_EXTENSIONS, PREVIEW_EXTENSIONS, ResourceLibrary, safe_relative


PREVIEW_MAX_SIZE = 10 * 1024 * 1024
UPLOAD_CHUNK_SIZE = 1024 * 1024
MAX_WORKSHOP_PACK_ENTRIES = 256
FIELD_LIMITS = {"kind": 16, "mode": 16, "folder": 64, "subfolder": 240, "family": 80, "trigger": 16384, "size": 24}


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    return mode == stat.S_IFLNK


def _validate_preview_image(preview: Path) -> str:
    try:
        with Image.open(preview) as image:
            extension = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}.get(image.format)
            if not extension:
                raise ValueError("미리보기는 PNG, JPEG, WebP 이미지를 선택하세요.")
            image.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise ValueError("미리보기 이미지 파일을 확인하세요.") from None
    return extension


def _occupied_paths(target: Path) -> list[Path]:
    # Sidecars are shared by files with the same stem, even across model formats.
    return [
        target,
        target.with_name(target.name + ".part"),
        *(
            target.with_suffix(suffix)
            for suffix in (
                *MODEL_EXTENSIONS,
                *METADATA_SUFFIXES,
                *(prefix + extension for prefix in (".preview", "") for extension in PREVIEW_EXTENSIONS),
            )
        ),
    ]


def _publish_atomic_files(library: ResourceLibrary, target: Path, destinations: list[tuple[Path, Path]]) -> None:
    created: list[Path] = []
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        for source, destination in destinations:
            if not library._inside(destination):
                raise ValueError("프로젝트 외부로 연결된 모델 경로에는 업로드할 수 없습니다.")
            # Same-volume hard links are atomic, avoid a second multi-GB copy,
            # and fail if another writer has already created the destination.
            os.link(source, destination)
            created.append(destination)
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise


def _extract_zip_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, destination: Path, *, max_bytes: int | None = None) -> int:
    total = 0
    try:
        with archive.open(info, "r") as reader, destination.open("xb") as writer:
            while chunk := reader.read(UPLOAD_CHUNK_SIZE):
                total += len(chunk)
                if max_bytes is not None and total > max_bytes:
                    raise ValueError("공방팩 내부 파일 크기가 허용 범위를 초과했습니다.")
                writer.write(chunk)
    except RuntimeError as exc:
        detail = str(exc).lower()
        if "encrypted" in detail or "password" in detail:
            raise ValueError("암호가 설정된 ZIP 파일은 공방팩으로 업로드할 수 없습니다.") from None
        raise ValueError("공방팩 ZIP 내부 파일을 추출하지 못했습니다. 파일이 손상되었는지 확인하세요.") from None
    except NotImplementedError:
        raise ValueError("지원하지 않는 압축 방식의 ZIP 파일입니다. 표준 ZIP 형식의 공방팩 파일을 사용하세요.") from None
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, EOFError):
        raise ValueError(
            f"공방팩 ZIP 파일이 손상되어 '{Path(info.filename).name}'을(를) 추출할 수 없습니다. "
            "파일을 다시 익스포트하거나 다운로드한 뒤 시도하세요."
        ) from None
    return total


def publish_workshop_pack_upload(library: ResourceLibrary, fields: dict[str, str], files: dict[str, tuple[Path, str, int]]) -> dict:
    if fields.get("kind") != "loras":
        raise ValueError("공방팩 업로드는 외부 LoRA 관리에서만 사용할 수 있습니다.")
    if "file" not in files:
        raise ValueError("업로드할 공방팩(.zip) 파일을 선택하세요.")
    if "preview" in files:
        raise ValueError("공방팩 업로드에서는 별도 미리보기 이미지를 지정하지 않습니다.")
    archive_path, archive_name, archive_size = files["file"]
    if not fields.get("size", "").isdecimal() or int(fields["size"]) != archive_size:
        raise ValueError("파일이 모두 전송되지 않았습니다. 다시 업로드하세요.")
    if Path(archive_name).suffix.lower() != ".zip":
        raise ValueError("확장자가 .zip인 공방팩 파일을 선택하세요.")
    folder = fields.get("folder") or "loras"
    if folder != "loras":
        raise ValueError("공방팩은 외부 LoRA 폴더(loras)에만 업로드할 수 있습니다.")
    subfolder = fields.get("subfolder", "")
    if any(part.startswith(".") for part in Path(subfolder).parts):
        raise ValueError("숨김 폴더에는 업로드할 수 없습니다. 다른 하위 폴더를 입력하세요.")

    extract_dir = archive_path.parent / "pack"
    extract_dir.mkdir(exist_ok=True)

    try:
        archive_ctx = zipfile.ZipFile(archive_path, "r")
    except (zipfile.BadZipFile, zipfile.LargeZipFile):
        raise ValueError("올바른 ZIP 형식의 공방팩 파일이 아닙니다.") from None

    with archive_ctx as archive:
        entries = archive.infolist()
        if not entries:
            raise ValueError("공방팩 ZIP 파일이 비어 있습니다.")
        if len(entries) > MAX_WORKSHOP_PACK_ENTRIES:
            raise ValueError("공방팩 ZIP에 포함된 항목이 너무 많습니다.")

        all_files: list[tuple[PurePosixPath, zipfile.ZipInfo]] = []
        for info in entries:
            if info.is_dir():
                continue
            if _is_zip_symlink(info):
                raise ValueError("공방팩 ZIP에 허용되지 않는 링크 항목이 포함되어 있습니다.")
            normalized = info.filename.replace("\\", "/")
            posix = PurePosixPath(normalized)
            if posix.is_absolute() or ".." in posix.parts or not posix.parts:
                raise ValueError("공방팩 ZIP에 허용되지 않는 경로가 포함되어 있습니다.")
            all_files.append((posix, info))

        root_entries: list[tuple[str, zipfile.ZipInfo]] = [
            (safe_relative(posix.parts[0], filename=True), info)
            for posix, info in all_files
            if len(posix.parts) == 1
        ]
        # Also tolerate a single top-level wrapper folder (e.g. re-zipped extracted folder).
        if not root_entries and all_files:
            top_dirs = {posix.parts[0] for posix, _ in all_files if len(posix.parts) >= 2}
            if len(top_dirs) == 1:
                root_entries = [
                    (safe_relative(posix.parts[1], filename=True), info)
                    for posix, info in all_files
                    if len(posix.parts) == 2
                ]

        lora_entries = [
            (name, info)
            for name, info in root_entries
            if Path(name).suffix.lower() in MODEL_EXTENSIONS
        ]
        if not lora_entries:
            raise ValueError("공방팩 ZIP 안에 LoRA 파일(.safetensors 등)이 없습니다.")
        if len(lora_entries) > 1:
            raise ValueError("공방팩 ZIP에는 하나의 LoRA 파일만 포함되어야 합니다.")

        lora_filename, lora_info = lora_entries[0]
        target = library.target("loras", subfolder, lora_filename)
        if any(path.exists() or path.is_symlink() for path in _occupied_paths(target)):
            raise FileExistsError(
                f"같은 이름의 LoRA({target.name}) 또는 미리보기·메타데이터가 이미 있습니다. "
                "기존 항목을 이동하거나 삭제한 뒤 다시 업로드하세요."
            )

        extracted_model = extract_dir / lora_filename
        model_size = _extract_zip_member(archive, lora_info, extracted_model)
        if not model_size:
            raise ValueError("공방팩 안의 LoRA 파일이 비어 있습니다.")

        stem_cf = Path(lora_filename).stem.casefold()
        root_by_cf = {name.casefold(): (name, info) for name, info in root_entries}

        # Find matching preview/thumbnail sidecar ({stem}.preview.{ext} preferred over {stem}.{ext}).
        preview_info: zipfile.ZipInfo | None = None
        for prefix in (".preview", ""):
            for ext in PREVIEW_EXTENSIONS:
                match = root_by_cf.get(f"{stem_cf}{prefix}{ext}")
                if match is not None:
                    preview_info = match[1]
                    break
            if preview_info is not None:
                break

        # Find matching metadata sidecar ({stem}.metadata.json preferred).
        metadata_info: zipfile.ZipInfo | None = None
        for suffix in METADATA_SUFFIXES:
            for candidate_key in (f"{stem_cf}{suffix}", f"{lora_filename.casefold()}{suffix}"):
                match = root_by_cf.get(candidate_key)
                if match is not None:
                    metadata_info = match[1]
                    break
            if metadata_info is not None:
                break

        destinations: list[tuple[Path, Path]] = [(extracted_model, target)]
        final_preview_path: Path | None = None
        if preview_info is not None:
            extracted_preview = extract_dir / "preview_raw"
            preview_size = _extract_zip_member(archive, preview_info, extracted_preview, max_bytes=PREVIEW_MAX_SIZE)
            if preview_size:
                preview_ext = _validate_preview_image(extracted_preview)
                final_preview_path = target.with_suffix(".preview" + preview_ext)
                destinations.append((extracted_preview, final_preview_path))

        raw_metadata: dict = {}
        if metadata_info is not None:
            extracted_meta = extract_dir / "incoming_meta.json"
            _extract_zip_member(archive, metadata_info, extracted_meta, max_bytes=METADATA_MAX_SIZE)
            try:
                parsed = json.loads(extracted_meta.read_text(encoding="utf-8-sig"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise ValueError("공방팩의 메타데이터(.metadata.json)를 읽을 수 없습니다.") from exc
            if not isinstance(parsed, dict):
                raise ValueError("공방팩의 메타데이터 형식을 확인하세요.")
            raw_metadata = dict(parsed)
            # Strip sender-local paths so complete_model_metadata binds this install's real paths.
            raw_metadata.pop("file_path", None)
            raw_metadata.pop("preview_url", None)

    embedded = read_model_metadata(extracted_model, extract_dir)
    details = metadata_details(raw_metadata, embedded)
    merged_metadata = {
        "source": raw_metadata.get("source") or "comfy-workshop",
        "source_filename": lora_filename,
        "size": model_size,
        **raw_metadata,
        "base_model": details.get("base_model") or raw_metadata.get("base_model") or "미확인",
        "trigger": details.get("trigger") or raw_metadata.get("trigger") or "",
    }
    completed = complete_model_metadata(
        target,
        merged_metadata,
        source=extracted_model,
        preview=final_preview_path,
    )
    if len(json.dumps(completed, ensure_ascii=False, indent=2).encode("utf-8")) > METADATA_MAX_SIZE:
        raise ValueError("메타데이터 크기가 너무 커서 저장할 수 없습니다.")

    staged_metadata = extract_dir / "metadata.json"
    staged_metadata.write_text(json.dumps(completed, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata_target = target.with_suffix(".metadata.json")
    # Publish metadata and preview before the model so inventory scans only see complete entries.
    ordered_destinations = [(staged_metadata, metadata_target), *destinations[1:], destinations[0]]
    _publish_atomic_files(library, target, ordered_destinations)
    return {
        "name": lora_filename,
        "path": target.relative_to(library.root).as_posix(),
        "size": model_size,
        "has_preview": final_preview_path is not None,
        "trigger": completed.get("trigger") or ", ".join(completed.get("trainedWords") or []),
        "base_model": completed.get("base_model") or "미확인",
    }


def publish_upload(library: ResourceLibrary, fields: dict[str, str], files: dict[str, tuple[Path, str, int]]) -> dict:
    mode = fields.get("mode") or "native"
    if mode == "workshop_pack":
        return publish_workshop_pack_upload(library, fields, files)
    if mode != "native":
        raise ValueError("업로드 방식을 확인하세요.")
    if fields.get("kind") not in {"models", "loras"}:
        raise ValueError("모델 또는 LoRA 업로드를 선택하세요.")
    if "file" not in files:
        raise ValueError("업로드할 파일을 선택하세요.")
    model, filename, size = files["file"]
    if Path(filename).suffix.lower() not in MODEL_EXTENSIONS:
        raise ValueError("지원하지 않는 파일 형식입니다.")
    if not fields.get("size", "").isdecimal() or int(fields["size"]) != size:
        raise ValueError("파일이 모두 전송되지 않았습니다. 다시 업로드하세요.")
    folder = fields.get("folder", "")
    if (fields["kind"] == "loras") != (folder == "loras"):
        raise ValueError("LoRA는 외부 LoRA 관리에서, 나머지 모델은 모델 관리에서 업로드하세요.")
    subfolder = fields.get("subfolder", "")
    if any(part.startswith(".") for part in Path(subfolder).parts):
        raise ValueError("숨김 폴더에는 업로드할 수 없습니다. 다른 하위 폴더를 입력하세요.")
    target = library.target(folder, subfolder, filename)
    metadata = target.with_suffix(".metadata.json")
    destinations = [(model, target)]
    if "preview" in files:
        preview, _, _ = files["preview"]
        extension = _validate_preview_image(preview)
        destinations.append((preview, target.with_suffix(".preview" + extension)))
    if any(path.exists() or path.is_symlink() for path in _occupied_paths(target)):
        raise FileExistsError("같은 이름의 파일 또는 미리보기·메타데이터가 이미 있습니다. 다른 하위 폴더를 지정하세요.")
    staged_metadata = model.parent / "metadata.json"
    staged_metadata.write_text(json.dumps(complete_model_metadata(target, {
        "source": "upload", "source_filename": filename, "size": size,
        "base_model": fields.get("family") or "미확인", "trigger": fields.get("trigger", ""),
    }, source=model, preview=destinations[1][1] if len(destinations) > 1 else None),
        ensure_ascii=False, indent=2), encoding="utf-8")
    # Publish the model last so inventory scans only see complete entries.
    ordered_destinations = [(staged_metadata, metadata), *destinations[1:], destinations[0]]
    _publish_atomic_files(library, target, ordered_destinations)
    return {"name": filename, "path": target.relative_to(library.root).as_posix(), "size": size}


async def receive_upload(request: web.Request, library: ResourceLibrary, resource_lock: asyncio.Lock) -> dict:
    # Multipart chunks bypass aiohttp's small JSON-body limit without buffering
    # an entire model in memory. Temporary directories are hidden from inventory.
    library.target("loras", "", "upload.safetensors")
    library.root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".upload-", dir=library.root) as temporary:
        fields: dict[str, str] = {}
        files: dict[str, tuple[Path, str, int]] = {}
        reader = await request.multipart()
        async for part in reader:
            if not isinstance(part, BodyPartReader):
                raise ValueError("업로드 형식을 확인하세요.")
            name = part.name
            if name in fields or name in files:
                raise ValueError("파일과 입력 항목은 하나씩 전송하세요.")
            if name in {"file", "preview"}:
                filename = safe_relative(part.filename or "", filename=True)
                extensions = (MODEL_EXTENSIONS | {".zip"}) if name == "file" else PREVIEW_EXTENSIONS
                if Path(filename).suffix.lower() not in extensions:
                    raise ValueError("지원하지 않는 파일 형식입니다." if name == "file" else "미리보기는 PNG, JPEG, WebP 이미지를 선택하세요.")
                path = Path(temporary) / name
                size = 0
                with path.open("xb") as output:
                    while chunk := await part.read_chunk(UPLOAD_CHUNK_SIZE):
                        size += len(chunk)
                        if name == "preview" and size > PREVIEW_MAX_SIZE:
                            raise ValueError("미리보기 이미지는 10 MB 이하로 선택하세요.")
                        await asyncio.to_thread(output.write, chunk)
                if not size:
                    raise ValueError("빈 파일은 업로드할 수 없습니다.")
                files[name] = (path, filename, size)
            elif name in FIELD_LIMITS and part.filename is None:
                content = bytearray()
                while chunk := await part.read_chunk():
                    content.extend(chunk)
                    if len(content) > FIELD_LIMITS[name] * 4:
                        raise ValueError("업로드 입력 항목이 너무 깁니다.")
                value = content.decode("utf-8").strip()
                if len(value) > FIELD_LIMITS[name]:
                    raise ValueError("업로드 입력 항목이 너무 깁니다.")
                fields[name] = value
            else:
                raise ValueError("업로드 입력 항목을 확인하세요.")
        async with resource_lock:
            return await asyncio.to_thread(publish_upload, library, fields, files)
