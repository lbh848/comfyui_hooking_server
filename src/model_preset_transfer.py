"""Export and import 그림 모델 설정 presets together with the LoRA files they use."""
from __future__ import annotations

from collections.abc import Callable
import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from io import BytesIO
from itertools import count
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from threading import Event, Lock
from urllib.parse import parse_qs, quote, urlsplit
import uuid
import zipfile

from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app_paths import WORKFLOW_DIR, WORKFLOW_FILENAMES, data_root, install_root
from asset_model_presets import AssetModelPresets, BgAssetModelPresets
from comfy_installer.manifest import load_install_manifest
from comfy_installer.model_metadata import complete_model_metadata, metadata_details, save_model_metadata
from comfy_installer.preset_models import PRESET_MODEL_FIELDS, manifest_model_paths, resolve_manifest_model
from configuration import config_path
from illustration_json import _is_lora_data_key, workflow_json_defaults
from illustration_model_presets import IllustrationModelPresets, read_workflow, revision
from lora_paths import MANAGED_LORA_ROOT
from modes.asset_mode import AssetExportCancelledError
from preset_locations import PRESET_LOCATIONS
from settings_asset_export import open_export_zip
from settings_downloads import ResourceDownloadService, link_source
from settings_resource_details import metadata_url, resource_source_url
from settings_resources import ResourceLibrary, model_download_url, public_download_url
from settings_uploads import PREVIEW_MAX_SIZE, _occupied_paths, _publish_atomic_files, _validate_preview_image
from style_ref_storage import MAX_STYLE_REF_IMAGES, STYLE_REF_KEY, save_style_ref_image, style_ref_image_path
from transfer_archive import (
    MAX_IMPORT_ZIP_SIZE, copy_stream_with_sha256, extract_zip_entry, find_lora_preview,
    open_zip_entry, read_zip_json, safe_relative_posix, validate_archive_entries,
)


PRESET_EXPORT_FORMAT = "soya-model-preset"
PRESET_EXPORT_VERSION = 1
MANIFEST_NAME = "manifest.json"
TRANSFER_API = "/api/setting/model-preset-transfer"
LORA_EXTENSIONS = (".safetensors", ".sft")
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
MAX_STYLE_REF_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_IMAGE_BYTES = 1024 * 1024 * 1024
MAX_ARCHIVE_ENTRIES = 2000
MAX_MANIFEST_DEPTH = 100
FREE_SPACE_MARGIN = 256 * 1024 * 1024
# Hidden folders in the library, so scans skip them and publishing can hard-link.
STAGING_PREFIX = ".preset-import-"
MAX_PRESET_NAME_LENGTH = 80
DISTRIBUTION_WORKFLOWS = frozenset(WORKFLOW_FILENAMES.values())
_SESSION_RE = re.compile(r"\d{8}-\d{6}")
_STEP_RE = re.compile(r"(?:-step|_s)0*(\d+)$")


@dataclass(frozen=True)
class Workshop:
    title: str
    store: type[IllustrationModelPresets]
    location: str
    prefix: str
    scope: str | None = None


# prefix is the worker's preset route; scope selects the illustration store's file.
WORKSHOPS = {
    "illustration": Workshop("삽화", IllustrationModelPresets, "illustration_model", "illustration", "illustration"),
    "emotion": Workshop("감정 삽화", IllustrationModelPresets, "illustration_model", "illustration", "emotion"),
    "asset": Workshop("에셋", AssetModelPresets, "asset_model", "asset"),
    "bg_asset": Workshop("배경 에셋", BgAssetModelPresets, "bg_asset_model", "bg-asset/model"),
}


class _Document(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TransferWorkflow(_Document):
    workflow: str = Field(min_length=1, max_length=255)
    fields: dict


class TransferPreset(_Document):
    name: str = Field(min_length=1, max_length=MAX_PRESET_NAME_LENGTH)
    config: dict
    workflows: dict[str, TransferWorkflow]


class TransferFile(_Document):
    path: str
    size: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class TransferLora(_Document):
    key: str = Field(pattern=r"^[0-9a-f]{24}$")
    name: str = Field(min_length=1, max_length=255)
    lora_path: str = Field(min_length=1, max_length=1024)
    target_path: str = Field(min_length=1, max_length=1024)
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^(?:[0-9a-f]{64})?$")
    link: str = Field(max_length=4096)
    source_url: str = Field(max_length=4096)
    base_model: str = Field(max_length=80)
    trigger: str = Field(max_length=16384)
    file: TransferFile | None
    thumbnail: TransferFile | None

    @property
    def source(self) -> str:
        return link_source(self.link) if self.link else ""


class TransferStyleRef(TransferFile):
    id: str = Field(pattern=r"^[a-f0-9]{24}\.png$")


class TransferDocument(_Document):
    format: str
    version: int
    exported_at: str
    workshop: str
    preset: TransferPreset
    loras: list[TransferLora]
    style_ref_images: list[TransferStyleRef]


def _document_images(document: TransferDocument) -> list[TransferFile]:
    return [*(lora.thumbnail for lora in document.loras if lora.thumbnail), *document.style_ref_images]


def normalized_lora_path(value: str) -> str:
    return value.replace("\\", "/")


def lora_key(value: str) -> str:
    return hashlib.sha256(normalized_lora_path(value).casefold().encode("utf-8")).hexdigest()[:24]


def _path_identity(value: str) -> str:
    """Compare LoRA paths as Windows does, ignoring case and redundant separators."""
    return PurePosixPath(normalized_lora_path(value)).as_posix().casefold()


def _nested_deeper_than(value: object, limit: int) -> bool:
    level = [value]
    for _ in range(limit):
        level = [child for item in level if isinstance(item, (dict, list))
                 for child in (item.values() if isinstance(item, dict) else item)]
        if not level:
            return False
    return True


def _lora_entries(workflows: dict[str, dict]):
    """Every LoRA entry in every LoRA list of every profile's fields."""
    for fields in workflows.values():
        for name, value in fields.items():
            if _is_lora_data_key(name) and isinstance(value, dict) and isinstance(value.get("list"), list):
                yield from (item for item in value["list"] if isinstance(item, dict) and isinstance(item.get("lora_path"), str))


def _style_ref_entries(workflows: dict[str, dict]):
    for fields in workflows.values():
        value = fields.get(STYLE_REF_KEY)
        if isinstance(value, dict) and isinstance(value.get("images"), list):
            yield from (item for item in value["images"] if isinstance(item, dict) and isinstance(item.get("id"), str))


def usable_link(value: object) -> str:
    """Return a public link only when the existing downloader can resolve one LoRA version from it."""
    url = public_download_url(value)
    source = link_source(url) if url else ""
    parsed = urlsplit(url)
    if source == "huggingface":
        parts = parsed.path.strip("/").split("/")
        return url if len(parts) >= 2 and all(parts[:2]) and parts[0] not in {"api", "datasets", "spaces"} else ""
    versioned = parse_qs(parsed.query).get("modelVersionId", [""])[0].isdecimal()
    if source == "civitai" and re.match(r"^/(?:api/v1/model-versions|api/download/models)/\d+(?:/|$)", parsed.path):
        return url
    return url if source and versioned and re.match(r"^/models/\d+(?:/|$)", parsed.path) else ""


def _link_target(url: str) -> tuple[str, str]:
    """The model or repository an address names, and its version when it has one."""
    parsed = urlsplit(url)
    if link_source(url) == "huggingface":
        return "/".join(parsed.path.strip("/").split("/")[:2]).casefold(), ""
    model = re.match(r"^/models/(\d+)(?:/|$)", parsed.path)
    version = re.match(r"^/(?:api/v1/model-versions|api/download/models)/(\d+)(?:/|$)", parsed.path)
    return model[1] if model else "", version[1] if version else parse_qs(parsed.query).get("modelVersionId", [""])[0]


def source_page(link: str, source_url: str) -> str:
    """Keep a source page only for the model its download link names; otherwise derive it from the link."""
    if not link:
        return ""
    url = metadata_url(source_url)
    if link_source(url) == link_source(link):
        model, version = _link_target(link)
        page_model, page_version = _link_target(url)
        # Direct download links name only a version, so that has to match instead.
        if page_model and (page_model == model if model else version and page_version == version):
            return resource_source_url({}, url)
    return resource_source_url({}, link)


def require_space(folder: Path, size: int) -> None:
    while not folder.exists():
        folder = folder.parent
    if shutil.disk_usage(folder).free < size + FREE_SPACE_MARGIN:
        raise ValueError("디스크 여유 공간이 부족합니다. 공간을 확보한 뒤 다시 시도하세요.")


def _image_without_metadata(path: Path, max_size: int = 0) -> tuple[bytes, str]:
    """Encode an image again from its pixels, leaving prompts, workflows, EXIF and comments behind."""
    extension = _validate_preview_image(path)
    try:
        with Image.open(path) as opened:
            icc_profile = opened.info.get("icc_profile") if opened.mode in {"RGB", "RGBA", "P"} else None
            transparent = opened.has_transparency_data
            image = ImageOps.exif_transpose(opened).convert("RGBA" if transparent else "RGB")
        image.info = {}

        def encode() -> bytes:
            buffer = BytesIO()
            image.save(buffer, {".png": "PNG", ".jpg": "JPEG", ".webp": "WEBP"}[extension],
                       quality=95, icc_profile=icc_profile)
            return buffer.getvalue()

        content = encode()
        if max_size and len(content) > max_size:
            image.thumbnail((1024, 1024))
            content = encode()
    except (OSError, SyntaxError, Image.DecompressionBombError):
        raise ValueError("이미지 파일을 읽을 수 없습니다.") from None
    return content, extension


def check_safetensors(stream, size: int) -> None:
    """Check the safetensors structure without reading any weights."""
    error = ValueError("올바른 safetensors LoRA 파일이 아닙니다.")
    length = int.from_bytes(stream.read(8), "little")
    if not 2 <= length <= min(MAX_SAFETENSORS_HEADER_BYTES, size - 8):
        raise error
    try:
        header = json.loads(stream.read(length).decode("utf-8"))
    except (ValueError, RecursionError):
        raise error from None
    if not isinstance(header, dict):
        raise error
    end = 0
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        offsets = tensor.get("data_offsets") if isinstance(tensor, dict) else None
        if (not isinstance(offsets, list) or len(offsets) != 2 or not all(type(value) is int for value in offsets)
                or not 0 <= offsets[0] <= offsets[1] <= size - 8 - length
                or not isinstance(tensor.get("dtype"), str) or not isinstance(tensor.get("shape"), list)):
            raise error
        end = max(end, offsets[1])
    if not end or end != size - 8 - length:
        raise error


def _readable_internal_name(relative: PurePosixPath) -> str:
    """Name a workshop-trained LoRA after its project instead of its run ID."""
    from internal_lora_export import suggest_export_name

    parts = relative.parts
    session = next((index for index, part in enumerate(parts) if _SESSION_RE.fullmatch(part)), 0)
    project = re.sub(r"-[0-9a-f]{6}$", "", parts[session - 1]) if session else relative.stem
    step = _STEP_RE.search(relative.stem) if session else None
    return suggest_export_name(f"{project}_{step[1]}" if step else project) + relative.suffix


def _numbered(path: str, index: int) -> str:
    value = PurePosixPath(path)
    return path if index == 1 else value.with_name(f"{value.stem} ({index}){value.suffix}").as_posix()


@dataclass
class ExportLora:
    lora_path: str
    target_path: str
    internal: bool
    model: Path | None = None
    size: int = 0
    sha256: str = ""
    link: str = ""
    # False when nothing recorded says that the link still serves this file.
    link_verified: bool = True
    source_url: str = ""
    link_note: str = ""
    base_model: str = ""
    trigger: str = ""
    thumbnail: Path | None = None
    can_include_file: bool = False

    @property
    def name(self) -> str:
        return PurePosixPath(self.target_path).name

    @property
    def exported_path(self) -> str:
        """The path written to the ZIP, without a trained LoRA's bot, project and session folders."""
        return self.target_path if self.internal else self.lora_path

    @property
    def key(self) -> str:
        return lora_key(self.exported_path)

    @property
    def thumbnail_key(self) -> str:
        # Two presets can give different trained LoRAs the same exported name.
        return lora_key(self.lora_path)

    def public(self) -> dict:
        return {
            "key": self.key, "name": self.name, "lora_path": self.lora_path, "size": self.size,
            "file_exists": self.model is not None, "has_link": bool(self.link),
            "source": link_source(self.link) if self.link else "", "source_url": self.source_url,
            "link_note": self.link_note, "internal": self.internal, "has_thumbnail": self.thumbnail is not None,
            "thumbnail_url": f"{TRANSFER_API}/export/thumbnail/{self.thumbnail_key}" if self.thumbnail else "",
            "can_include_file": self.can_include_file,
            "include_file": self.can_include_file and not (self.link and self.link_verified),
            "include_thumbnail": self.thumbnail is not None,
        }


@dataclass
class ExportState:
    workshop: str
    preset_id: str
    name: str
    config: dict
    workflows: dict[str, dict]
    workflow_name: str = ""
    blockers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    loras: list[ExportLora] = field(default_factory=list)
    style_refs: dict[str, Path] = field(default_factory=dict)

    @property
    def revision(self) -> str:
        return revision([self.workshop, self.name, self.config, self.workflows])

    def public(self) -> dict:
        return {
            "preset": {"id": self.preset_id, "name": self.name}, "workshop": self.workshop, "revision": self.revision,
            "workflow": {"name": self.workflow_name}, "blockers": self.blockers, "warnings": self.warnings,
            "loras": [lora.public() for lora in self.loras], "style_ref_image_count": len(self.style_refs),
        }


@dataclass
class StagedImport:
    import_id: str
    workshop: str
    directory: Path
    document: TransferDocument
    thumbnails: dict[str, Path]
    # One ID per upload, so repeating a save whose response was lost adds no second preset.
    preset_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    @property
    def zip_path(self) -> Path:
        return self.directory / "upload.zip"

    @property
    def image_bytes(self) -> int:
        return sum(file.size for file in _document_images(self.document))


@dataclass
class ImportPlan:
    public: dict
    config: dict
    workflows: dict[str, dict]
    # Paths of the LoRA entries that get no new file; see plan_import.
    reserved: set[str]


class ModelPresetTransfer:
    def __init__(self, project_root: Path, library: ResourceLibrary, *, client_factory=None, downloader=None):
        self.project_root = Path(project_root)
        self.library = library
        self.loras_root = library.root / "loras"
        self.workflow_root = install_root(project_root) / WORKFLOW_DIR
        self.style_ref_root = data_root(project_root) / "style_ref_images"
        # Separate from the download page's service, so its list stays untouched.
        self.downloads = ResourceDownloadService(project_root, client_factory=client_factory, downloader=downloader)
        self._hashes: dict[tuple[str, int, int], str] = {}
        self._hash_lock = Lock()

    def store(self, workshop: str) -> IllustrationModelPresets:
        spec = WORKSHOPS.get(workshop)
        if spec is None:
            raise ValueError("그림 모델 프리셋의 공방을 확인하세요.")
        return spec.store(config_path(self.project_root), PRESET_LOCATIONS[spec.location].builtin_path(self.project_root))

    def _sha256(self, path: Path) -> str:
        stat = path.stat()
        identity = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
        with self._hash_lock:
            cached = self._hashes.get(identity)
        if cached is None:
            with path.open("rb") as stream:
                cached = hashlib.file_digest(stream, "sha256").hexdigest()
            with self._hash_lock:
                self._hashes[identity] = cached
        return cached

    def _library_file(self, relative: str) -> Path | None:
        """Resolve a preset's LoRA path only to a real file of this installation or its LINKED folders."""
        try:
            model = self.loras_root / safe_relative_posix(relative)
        except ValueError:
            return None
        return model if self.library._read_root(model) is not None and model.is_file() and model.stat().st_size else None

    # Export

    def export_state(self, workshop: str, preset_id: str) -> ExportState:
        store = self.store(workshop)
        document = store.read(workshop=WORKSHOPS[workshop].scope)
        preset = next((item for item in document["presets"] if item["id"] == preset_id), None)
        if preset is None:
            raise ValueError("그림 모델 프리셋을 찾을 수 없습니다. 목록을 새로고침하세요.")
        preset = {**copy.deepcopy(preset), "config": store.resolved_config(preset["config"])}
        config = {key: value for key, value in preset["config"].items() if key in store.config_keys}
        sources = config[store.paths_key]
        config[store.paths_key] = {}
        state = ExportState(workshop, preset["id"], preset["name"], config, {})
        selected = store.local_profile(config[store.type_key])
        if not selected:
            state.blockers.append("로컬 워크플로우를 사용하지 않는 그림 모델의 프리셋은 익스포트할 수 없습니다.")
        for profile in store.local_profiles:
            source = str(sources.get(profile) or "")
            filename = PurePosixPath(source.replace("\\", "/")).name
            config[store.paths_key][profile] = ""
            if profile == selected:
                state.workflow_name = filename
            if not source:
                if profile == selected:
                    state.blockers.append("그림 모델의 워크플로우를 먼저 선택하세요.")
                continue
            problem = ""
            if filename not in DISTRIBUTION_WORKFLOWS:
                problem = f"‘{filename}’은(는) 배포 워크플로우가 아니어서 익스포트할 수 없습니다."
            elif profile == selected or (preset["workflows"].get(profile) or {}).get("fields"):
                try:
                    state.workflows[profile] = store.effective_fields(
                        {**preset, "config": {**config, store.paths_key: sources}}, profile)[2]
                except FileNotFoundError:
                    problem = f"‘{filename}’ 워크플로우 파일이 없습니다. 워크플로우 관리에서 설치하세요."
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    problem = f"‘{filename}’ 설정을 확인하세요. {exc}"
            if problem and profile == selected:
                state.blockers.append(problem)
            elif problem:
                state.warnings.append(f"선택하지 않은 그림 모델의 설정은 제외됩니다. {problem}")
            else:
                config[store.paths_key][profile] = filename
        manifest = load_install_manifest()
        model_paths = manifest_model_paths(manifest.models)
        fields = state.workflows.get(selected, {})
        for name, folders in PRESET_MODEL_FIELDS:
            if fields.get(name) and not resolve_manifest_model(model_paths, str(fields[name]), folders):
                state.blockers.append(f"모델 ‘{fields[name]}’은(는) 배포 모델이 아니어서 익스포트할 수 없습니다. 배포 모델을 선택하세요.")
        self._collect_loras(state)
        for item in _style_ref_entries(state.workflows):
            path = style_ref_image_path(item["id"], self.style_ref_root)
            if path.is_file():
                state.style_refs[item["id"]] = path
            else:
                state.warnings.append(f"STYLE_REF 이미지 파일이 없어 제외됩니다: {item.get('name') or item['id']}")
        return state

    def _collect_loras(self, state: ExportState) -> None:
        links = self.library.links.read()
        manifest_models = self.library.manifest_models()
        found: dict[str, ExportLora] = {}
        targets: set[str] = set()
        used = {lora_key(item["lora_path"]) for item in _lora_entries(state.workflows)}
        for item in _lora_entries(state.workflows):
            original = lora_key(item["lora_path"])
            if original in found:
                continue
            lora = found[original] = self._export_lora(item["lora_path"], links, manifest_models)
            base = lora.target_path
            # A trained LoRA's target also becomes its path in the preset, so it
            # must not coincide with the path of another LoRA there.
            lora.target_path = next(path for path in (_numbered(base, index) for index in count(1))
                                    if path.casefold() not in targets and not (lora.internal and lora_key(path) in used))
            targets.add(lora.target_path.casefold())
            if lora.model is None and not lora.link:
                state.warnings.append(f"‘{lora.name}’: LoRA 파일과 다운로드 링크가 모두 없어 받는 PC에서 적용되지 않습니다.")
            elif not lora.can_include_file and not lora.link:
                state.warnings.append(f"‘{lora.name}’: 올바른 safetensors 파일이 아니어서 ZIP이나 링크로 전달할 수 없습니다.")
        state.loras = list(found.values())

    def _export_lora(self, lora_path: str, links: list[dict], manifest_models: dict[Path, dict]) -> ExportLora:
        relative = PurePosixPath(normalized_lora_path(lora_path))
        internal = bool(relative.parts) and relative.parts[0].casefold() == MANAGED_LORA_ROOT.casefold()
        lora = ExportLora(lora_path, _readable_internal_name(relative) if internal else relative.as_posix(), internal)
        try:
            path = self.loras_root / safe_relative_posix(relative.as_posix())
        except ValueError:
            if not internal:
                lora.target_path = relative.name
            return lora
        root = self.library._read_root(path, links)
        if root is None:
            return lora
        if not internal and self.library.links.match(path, links):
            lora.target_path = relative.name
        lora.model = self._library_file(relative.as_posix())
        metadata = self.library._metadata(path, links)
        manifest_model = manifest_models.get(path.resolve(), {})
        if lora.model is not None:
            lora.size = lora.model.stat().st_size
            lora.sha256 = self._sha256(lora.model)
            if path.suffix.lower() in LORA_EXTENSIONS:
                try:
                    with lora.model.open("rb") as stream:
                        check_safetensors(stream, lora.size)
                    lora.can_include_file = True
                except ValueError:
                    pass
            preview = find_lora_preview(lora.model, metadata, root)
            if preview is not None and preview.stat().st_size <= PREVIEW_MAX_SIZE:
                try:
                    _validate_preview_image(preview)
                    lora.thumbnail = preview
                except ValueError:
                    pass
        # The receiver installs only safetensors files, from a link as well.
        if path.suffix.lower() in LORA_EXTENSIONS and (lora.model is None or lora.can_include_file):
            self._select_link(lora, metadata, manifest_model)
        details = metadata_details(metadata)
        lora.base_model = details.get("base_model", "")
        lora.trigger = details.get("trigger", "")
        return lora

    @staticmethod
    def _select_link(lora: ExportLora, metadata: dict, manifest_model: dict) -> None:
        """Keep a link only when nothing known about its file contradicts the local file."""
        civitai = metadata.get("civitai") if isinstance(metadata.get("civitai"), dict) else {}
        recorded = str(metadata.get("sha256") or "").lower()
        files = [item for item in civitai.get("files") or [] if isinstance(item, dict)]
        hashes = {str((item.get("hashes") or {}).get("SHA256") or item.get("sha256") or "").lower() for item in files}
        known = {value for value in (hashes - {""} or {recorded}) if re.fullmatch(r"[0-9a-f]{64}", value)}
        candidates = []
        if manifest_model:
            candidates.append((manifest_model["url"], {manifest_model["sha256"].lower()}, manifest_model["size"]))
        model_id = (civitai.get("model") or {}).get("id") or civitai.get("modelId")
        if metadata.get("source") == "civarchive" and str(model_id).isdecimal() and str(civitai.get("id")).isdecimal():
            candidates.append((f"https://civarchive.com/models/{model_id}?modelVersionId={civitai['id']}", known, 0))
        candidates.append((model_download_url(metadata), known, 0))
        for value, linked_hashes, size in candidates:
            if not value:
                continue
            link = usable_link(value)
            if not link:
                lora.link_note = "저장된 주소는 자동 다운로드를 지원하지 않아 링크로 사용하지 않습니다."
            elif lora.sha256 and linked_hashes and lora.sha256 not in linked_hashes:
                lora.link_note = "링크의 파일과 이 PC의 파일 내용이 달라 링크를 사용하지 않습니다."
            else:
                lora.link, lora.link_note = link, ""
                lora.source_url = source_page(link, resource_source_url(metadata, link))
                lora.link_verified = bool(linked_hashes)
                if lora.can_include_file and not lora.link_verified:
                    lora.link_note = "링크의 파일이 이 PC의 파일과 같은지 확인할 수 없어 LoRA 파일을 기본으로 포함합니다."
                if lora.model is None:
                    lora.sha256 = next(iter(linked_hashes)) if len(linked_hashes) == 1 else ""
                    lora.size = size
                return

    def write_export(self, state: ExportState, selections: dict[str, tuple[bool, bool]], destination: Path,
                     on_progress: Callable[[dict], None], cancel_event: Event) -> dict:
        jobs = []
        for lora in state.loras:
            include_file, include_thumbnail = selections[lora.key]
            if include_file:
                jobs.append((lora, "file", lora.model))
            if include_thumbnail:
                jobs.append((lora, "thumbnail", lora.thumbnail))
        jobs.extend((None, identity, path) for identity, path in state.style_refs.items())
        total_bytes = sum(path.stat().st_size for _, _, path in jobs) or 1
        written_bytes = 0
        completed_files = 0
        progress = {"phase": "converting", "current_action": "copy"}

        def on_chunk(chunk: bytes) -> None:
            nonlocal written_bytes
            if cancel_event.is_set():
                raise AssetExportCancelledError("ZIP 익스포트가 취소되었습니다.")
            written_bytes += len(chunk)
            on_progress({"percent": min(99, int(written_bytes * 100 / total_bytes))})

        files: dict[tuple[str, str], dict] = {}
        style_refs = []
        with open_export_zip(destination, zipfile.ZIP_DEFLATED, cancel_event) as archive:
            for lora, role, path in jobs:
                on_progress({**progress, "current_item": lora.name if lora else "STYLE_REF 이미지", "current_file": path.name,
                             "completed_files": completed_files,
                             "completed_items": state.loras.index(lora) if lora else len(state.loras)})
                if role == "file":
                    info = zipfile.ZipInfo(f"loras/{lora.key}{path.suffix.lower()}")
                    info.compress_type = zipfile.ZIP_STORED
                    with archive.open(info, "w", force_zip64=path.stat().st_size >= 1 << 30) as writer:
                        size, digest = copy_stream_with_sha256(path, writer, on_chunk=on_chunk)
                    if (size, digest) != (lora.size, lora.sha256):
                        raise ValueError(f"익스포트하는 동안 ‘{lora.name}’ 파일이 변경되었습니다. 다시 시도하세요.")
                else:
                    try:
                        content, extension = _image_without_metadata(path, PREVIEW_MAX_SIZE if lora else 0)
                    except ValueError:
                        raise ValueError(f"‘{lora.name}’의 썸네일을 읽을 수 없습니다. 썸네일 포함을 끄고 다시 시도하세요." if lora
                                         else f"STYLE_REF 이미지를 읽을 수 없습니다: {path.name}") from None
                    info = zipfile.ZipInfo(f"thumbnails/{lora.key}{extension}" if lora else f"style_ref/{role}")
                    info.compress_type = zipfile.ZIP_STORED
                    on_chunk(content)
                    archive.writestr(info, content)
                    size, digest = len(content), hashlib.sha256(content).hexdigest()
                entry = {"path": info.filename, "size": size, "sha256": digest}
                if lora:
                    files[lora.key, role] = entry
                else:
                    style_refs.append({**entry, "id": role})
                completed_files += 1
            workflows = copy.deepcopy(state.workflows)
            exported_paths = {lora_key(lora.lora_path): lora.exported_path for lora in state.loras if lora.internal}
            for item in _lora_entries(workflows):
                item["lora_path"] = exported_paths.get(lora_key(item["lora_path"]), item["lora_path"])
            document = {
                "format": PRESET_EXPORT_FORMAT, "version": PRESET_EXPORT_VERSION,
                "exported_at": datetime.now(timezone.utc).isoformat(), "workshop": state.workshop,
                "preset": {"name": state.name, "config": state.config, "workflows": {
                    profile: {"workflow": state.config[self.store(state.workshop).paths_key][profile], "fields": fields}
                    for profile, fields in workflows.items()}},
                "loras": [{
                    "key": lora.key, "name": lora.name, "lora_path": lora.exported_path, "target_path": lora.target_path,
                    "size": lora.size, "sha256": lora.sha256, "link": lora.link, "source_url": lora.source_url,
                    "base_model": lora.base_model, "trigger": lora.trigger,
                    "file": files.get((lora.key, "file")), "thumbnail": files.get((lora.key, "thumbnail")),
                } for lora in state.loras],
                "style_ref_images": style_refs,
            }
            on_progress({"phase": "finalizing", "current_item": "", "current_file": "", "current_action": "",
                         "completed_files": completed_files, "completed_items": len(state.loras), "percent": 99})
            archive.writestr(MANIFEST_NAME, json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False))
        return {"file_count": completed_files + 1, "size": Path(destination).stat().st_size}

    # Import

    def stage_import(self, import_id: str, workshop: str, directory: Path) -> StagedImport:
        """Validate an uploaded ZIP and extract only its verified images."""
        staged_thumbnails: dict[str, Path] = {}
        try:
            archive = zipfile.ZipFile(directory / "upload.zip")
        except NotImplementedError:
            raise ValueError("지원하지 않는 버전의 ZIP 파일입니다. 파일을 다시 익스포트하거나 다운로드하세요.") from None
        except (zipfile.BadZipFile, zipfile.LargeZipFile, ValueError):
            raise ValueError("올바른 ZIP 파일이 아닙니다. 익스포트한 그림 모델 프리셋 ZIP 파일을 선택하세요.") from None
        with archive:
            if len(archive.infolist()) > MAX_ARCHIVE_ENTRIES:
                raise ValueError("ZIP에 포함된 파일이 너무 많습니다.")
            entries = validate_archive_entries(archive)
            if len({name.casefold() for name in entries}) != len(entries):
                raise ValueError("ZIP에 이름이 겹치는 파일이 있습니다.")
            if any(info.flag_bits & 0x1 for info in entries.values()):
                raise ValueError("암호가 설정된 ZIP 파일은 가져올 수 없습니다.")
            if sum(info.file_size for info in entries.values()) > MAX_IMPORT_ZIP_SIZE:
                raise ValueError("ZIP의 압축을 푼 크기가 너무 큽니다.")
            if MANIFEST_NAME not in entries:
                raise ValueError("그림 모델 프리셋 ZIP 파일이 아닙니다.")
            document = self._read_document(read_zip_json(archive, MANIFEST_NAME))
            images = _document_images(document)
            declared = [*(lora.file for lora in document.loras if lora.file), *images]
            names = [file.path for file in declared]
            if len(set(names)) != len(names) or set(entries) != {MANIFEST_NAME, *names}:
                raise ValueError("ZIP의 파일 목록이 프리셋 정보와 다릅니다. 파일을 다시 익스포트하세요.")
            if any(entries[file.path].file_size != file.size for file in declared):
                raise ValueError("ZIP에 포함된 파일의 크기가 기록과 다릅니다.")
            image_bytes = sum(file.size for file in images)
            if image_bytes > MAX_ARCHIVE_IMAGE_BYTES:
                raise ValueError("ZIP에 포함된 이미지의 전체 크기가 너무 큽니다.")
            require_space(directory, image_bytes)
            for lora in document.loras:
                if lora.file:
                    with open_zip_entry(archive, entries[lora.file.path]) as stream:
                        check_safetensors(stream, lora.file.size)
                if lora.thumbnail:
                    staged_thumbnails[lora.key] = self._extract_image(archive, entries, lora.thumbnail, directory, PREVIEW_MAX_SIZE)
            for image in document.style_ref_images:
                self._extract_image(archive, entries, image, directory, MAX_STYLE_REF_BYTES)
        return StagedImport(import_id, workshop, directory, document, staged_thumbnails)

    @staticmethod
    def _read_document(raw) -> TransferDocument:
        if not isinstance(raw, dict) or raw.get("format") != PRESET_EXPORT_FORMAT:
            raise ValueError("그림 모델 프리셋 ZIP 파일이 아닙니다.")
        if raw.get("version") != PRESET_EXPORT_VERSION:
            raise ValueError("이 버전의 앱에서 지원하지 않는 프리셋 ZIP입니다. 앱을 업데이트하세요.")
        # JSON parses deeper than the settings can later be copied.
        if _nested_deeper_than(raw, MAX_MANIFEST_DEPTH):
            raise ValueError("ZIP의 프리셋 정보를 읽을 수 없습니다. 파일을 다시 익스포트하세요.")
        try:
            document = TransferDocument.model_validate(raw)
        except (ValidationError, RecursionError):
            raise ValueError("ZIP의 프리셋 정보를 읽을 수 없습니다. 파일을 다시 익스포트하세요.") from None
        if document.workshop not in WORKSHOPS:
            raise ValueError("ZIP에 기록된 공방을 확인할 수 없습니다.")
        workflows = {profile: entry.fields for profile, entry in document.preset.workflows.items()}
        used = {lora_key(item["lora_path"]) for item in _lora_entries(workflows)}
        for lora in document.loras:
            suffix = PurePosixPath(lora.target_path).suffix.lower()
            safe_relative_posix(lora.target_path)
            # Links come from someone else; only addresses the downloader resolves survive.
            lora.link = usable_link(lora.link)
            lora.source_url = source_page(lora.link, lora.source_url)
            if (lora.key != lora_key(lora.lora_path) or lora.name != PurePosixPath(lora.target_path).name
                    or (lora.file or lora.link) and suffix not in LORA_EXTENSIONS
                    or lora.file and (lora.file.path != f"loras/{lora.key}{suffix}"
                                      or (lora.file.size, lora.file.sha256) != (lora.size, lora.sha256))
                    or lora.thumbnail and not re.fullmatch(rf"thumbnails/{lora.key}\.(?:png|jpe?g|webp)", lora.thumbnail.path)):
                raise ValueError("ZIP의 LoRA 정보를 확인할 수 없습니다. 파일을 다시 익스포트하세요.")
        if len(document.loras) != len(used) or {lora.key for lora in document.loras} != used:
            raise ValueError("ZIP의 LoRA 목록이 프리셋 설정과 다릅니다. 파일을 다시 익스포트하세요.")
        if (len(document.style_ref_images) > MAX_STYLE_REF_IMAGES * max(1, len(workflows))
                or any(image.path != f"style_ref/{image.id}" for image in document.style_ref_images)):
            raise ValueError("ZIP의 STYLE_REF 이미지 정보를 확인할 수 없습니다.")
        return document

    @staticmethod
    def _extract_verified(archive: zipfile.ZipFile, info: zipfile.ZipInfo, file: TransferFile, destination: Path,
                          on_chunk: Callable[[bytes], None] | None = None) -> Path:
        digest = hashlib.sha256()

        def update(chunk: bytes) -> None:
            digest.update(chunk)
            if on_chunk is not None:
                on_chunk(chunk)

        size = extract_zip_entry(archive, info, destination, on_chunk=update)
        if size != file.size or digest.hexdigest() != file.sha256:
            raise ValueError("ZIP에 포함된 파일이 손상되었습니다. 파일을 다시 익스포트하거나 다운로드하세요.")
        return destination

    def _extract_image(self, archive: zipfile.ZipFile, entries: dict, file: TransferFile, directory: Path, limit: int) -> Path:
        if file.size > limit:
            raise ValueError("ZIP에 포함된 이미지가 너무 큽니다.")
        path = self._extract_verified(archive, entries[file.path], file, directory / file.path)
        _validate_preview_image(path)
        return path

    def plan_import(self, staged: StagedImport, keys: dict) -> ImportPlan:
        document = staged.document
        blockers, warnings = [], []
        if document.workshop != staged.workshop:
            blockers.append(f"이 ZIP은 {WORKSHOPS[document.workshop].title} 프리셋입니다. "
                            f"{WORKSHOPS[document.workshop].title}의 ‘그림 모델 설정’에서 임포트하세요.")
        store = self.store(document.workshop)
        config, workflows, workflow_name = self._map_workflows(store, document, blockers, warnings)
        inventory = self.lora_inventory()
        loras = []
        requires_civitai_key = False
        # Only what the kept workflows use; a dropped profile must not fail the import.
        used = {lora_key(item["lora_path"]) for item in _lora_entries(workflows)}
        planned = []
        for lora in document.loras:
            if lora.key in used:
                target = self.find_installed(lora, inventory)
                planned.append((lora, target, "reuse" if target else "install" if lora.file
                                else "download" if lora.link else "unavailable"))
        # Entries that get no new file apply whatever is at these paths, so no other
        # LoRA may be installed there. A reused one can become unavailable on a retry.
        reserved = {_path_identity(path) for lora, target, action in planned if action in {"reuse", "unavailable"}
                    for path in (lora.lora_path, target) if path}
        targets = set(reserved)
        for lora, target, action in planned:
            if action in {"install", "download"}:
                target = self.free_target(lora, targets)
                targets.add(_path_identity(target))
            if action == "download" and lora.source == "civitai" and not str(keys.get("other-civitai", "")).strip():
                requires_civitai_key = True
            if action == "unavailable":
                warning = f"‘{lora.name}’: ZIP에 LoRA 파일과 다운로드 링크가 없어 설치되지 않습니다. 프리셋 항목은 그대로 유지됩니다."
                if self._library_file(normalized_lora_path(lora.lora_path)) is not None:
                    warning += (f" 이 PC의 같은 경로에 있는 ‘{lora.lora_path}’ 파일이 대신 적용됩니다. "
                                + ("보낸 사람의 LoRA와 내용이 다른 파일입니다." if lora.sha256 else "보낸 사람의 LoRA와 같은 파일인지 확인할 수 없습니다."))
                warnings.append(warning)
            loras.append({
                "key": lora.key, "name": lora.name, "size": lora.size, "action": action, "source": lora.source,
                "source_url": lora.source_url, "target_path": target or lora.lora_path,
                "renamed": action in {"install", "download"} and PurePosixPath(target).name != lora.name,
                "thumbnail_url": f"{TRANSFER_API}/import/{quote(staged.import_id)}/thumbnail/{lora.key}" if lora.key in staged.thumbnails else "",
            })
        sizes = {action: sum(item["size"] for item in loras if item["action"] == action) for action in ("install", "download")}
        return ImportPlan({
            "workshop": document.workshop, "preset_name": document.preset.name,
            "suggested_name": self.suggested_name(document.workshop, document.preset.name),
            "workflow": {"name": workflow_name}, "blockers": blockers, "warnings": warnings,
            "requires_civitai_key": requires_civitai_key, "download_size": sizes["download"],
            "install_size": sizes["install"] + sizes["download"], "loras": loras,
            "style_ref_image_count": len(self._used_style_refs(document, workflows)),
        }, config, workflows, reserved)

    @staticmethod
    def _used_style_refs(document: TransferDocument, workflows: dict[str, dict]) -> list[TransferStyleRef]:
        used = {item["id"] for item in _style_ref_entries(workflows)}
        return [image for image in document.style_ref_images if image.id in used]

    def _map_workflows(self, store: IllustrationModelPresets, document: TransferDocument,
                       blockers: list[str], warnings: list[str]) -> tuple[dict, dict, str]:
        """Point every profile at this installation's workflow with the same file name."""
        config = copy.deepcopy(document.preset.config)
        filenames = config.get(store.paths_key)
        if (set(config) - set(store.config_keys) or not isinstance(config.get(store.type_key), str)
                or not isinstance(filenames, dict) or not all(isinstance(value, str) for value in filenames.values())):
            blockers.append("ZIP의 그림 모델 설정 항목을 확인할 수 없습니다.")
            return config, {}, ""
        selected = store.local_profile(config[store.type_key])
        if selected not in document.preset.workflows:
            blockers.append("ZIP에 선택한 그림 모델의 워크플로우 설정이 없습니다.")
        config[store.paths_key] = dict.fromkeys(store.local_profiles, "")
        workflows = {}
        for profile in dict.fromkeys([*filenames, *document.preset.workflows]):
            entry = document.preset.workflows.get(profile)
            filename = entry.workflow if entry else filenames[profile]
            if not filename:
                continue
            path = self.workflow_root / filename
            problem = ""
            missing: list[str] = []
            if profile not in store.local_profiles or filename not in DISTRIBUTION_WORKFLOWS:
                problem = f"이 앱에서 지원하지 않는 워크플로우입니다: {filename}"
            elif not path.is_file():
                problem = f"‘{filename}’ 워크플로우가 설치되어 있지 않습니다. 워크플로우 관리에서 설치한 뒤 다시 확인하세요."
            elif entry:
                try:
                    defaults = workflow_json_defaults(read_workflow(str(path))[0])
                    unknown = sorted(set(entry.fields) - set(defaults))
                    missing = sorted(set(defaults) - set(entry.fields))
                    if unknown:
                        raise ValueError(f"설치된 워크플로우에 없는 설정입니다: {', '.join(unknown)}")
                    store.imported_preset({**config, store.paths_key: {**config[store.paths_key], profile: str(path)}},
                                          {profile: entry.fields}, WORKSHOPS[document.workshop].scope)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    problem = f"‘{filename}’ 워크플로우와 ZIP의 설정이 맞지 않습니다. 앱과 워크플로우 버전을 확인하세요. {exc}"
            if problem and profile == selected:
                blockers.append(problem)
                if entry:
                    # Still list its LoRAs while the plan is blocked.
                    workflows[profile] = copy.deepcopy(entry.fields)
            elif problem:
                warnings.append(f"선택하지 않은 그림 모델의 설정은 제외됩니다. {problem}")
            else:
                config[store.paths_key][profile] = str(path)
                if entry:
                    workflows[profile] = copy.deepcopy(entry.fields)
                if missing:
                    warnings.append(f"ZIP에 없는 설정은 설치된 워크플로우의 기본값을 사용합니다: {', '.join(missing)}")
        if not blockers:
            try:
                store.imported_preset(config, workflows, WORKSHOPS[document.workshop].scope)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                blockers.append(str(exc))
        return config, workflows, document.preset.workflows[selected].workflow if selected in document.preset.workflows else ""

    def suggested_name(self, workshop: str, name: str) -> str:
        used = self.preset_names(workshop)
        for index in count(1):
            suffix = "" if index == 1 else f" ({index})"
            candidate = name.strip()[:MAX_PRESET_NAME_LENGTH - len(suffix)].rstrip() + suffix
            if candidate.casefold() not in used:
                return candidate

    def preset_names(self, workshop: str) -> set[str]:
        document = self.store(workshop).read(workshop=WORKSHOPS[workshop].scope)
        return {item["name"].casefold() for item in document["presets"]}

    def validate_name(self, workshop: str, name: object) -> str:
        # The preset store checks this again; failing here avoids downloading first.
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > MAX_PRESET_NAME_LENGTH:
            raise ValueError("프리셋 이름을 1~80자로 입력하세요.")
        if name.strip().casefold() in self.preset_names(workshop):
            raise ValueError("같은 이름의 프리셋이 있습니다.")
        return name.strip()

    def saved_preset(self, staged: StagedImport) -> dict | None:
        """The preset this upload already added, when a save finished without its response arriving."""
        workshop = staged.document.workshop
        document = self.store(workshop).read(workshop=WORKSHOPS[workshop].scope)
        return next(({"id": item["id"], "name": item["name"]} for item in document["presets"]
                     if item["scope"] == "local" and item["id"] == staged.preset_id
                     and item.get("import_id") == staged.import_id), None)

    def lora_inventory(self) -> list[tuple[str, int]]:
        """Installed LoRAs by path and size, including the trained ones that library scans leave out."""
        files = [(item["path"].removeprefix("loras/"), int(item["size"])) for item in self.library.scan()["loras"]]
        for path in sorted((self.loras_root / MANAGED_LORA_ROOT).rglob("*")):
            if path.suffix.lower() in LORA_EXTENSIONS and path.is_file():
                files.append((path.relative_to(self.loras_root).as_posix(), path.stat().st_size))
        return files

    def find_installed(self, lora: TransferLora, inventory: list[tuple[str, int]] | None = None, sha256: str = "") -> str:
        """Find a library file with the recorded content, preferring the original path."""
        expected = sha256 or lora.sha256
        if not expected:
            return ""
        original = normalized_lora_path(lora.lora_path)
        model = self._library_file(original)
        if model is not None and (not lora.size or model.stat().st_size == lora.size) and self._sha256(model) == expected:
            return lora.lora_path
        for relative, size in self.lora_inventory() if inventory is None else inventory:
            if not lora.size or size == lora.size:
                model = self._library_file(relative)
                if model is not None and self._sha256(model) == expected:
                    return relative
        return ""

    def free_target(self, lora: TransferLora, reserved: set[str]) -> str:
        """Choose a path that never replaces another model or its sidecars."""
        target = PurePosixPath(lora.target_path)
        folder = target.parent.as_posix() if len(target.parts) > 1 else ""
        # Trained LoRAs, hidden folders and LINKED folders are not install destinations.
        if (folder.split("/")[0].casefold() == MANAGED_LORA_ROOT.casefold() or any(part.startswith(".") for part in target.parts[:-1])
                or not self.library._inside(self.loras_root / folder)):
            folder = ""
        managed = self.library.manifest_models()
        for index in count(1):
            relative = _numbered(f"{folder}/{target.name}" if folder else target.name, index)
            path = self.library.target("loras", folder, PurePosixPath(relative).name)
            occupied = {item.name.casefold() for item in _occupied_paths(path)}
            manifest_model = managed.get(path.resolve())
            if (_path_identity(relative) in reserved
                    or path.parent.is_dir() and any(item.name.casefold() in occupied for item in path.parent.iterdir())
                    or manifest_model and manifest_model["sha256"].lower() != lora.sha256):
                continue
            return relative

    def extract_lora(self, staged: StagedImport, lora: TransferLora, directory: Path, on_chunk: Callable[[bytes], None]) -> Path:
        with zipfile.ZipFile(staged.zip_path) as archive:
            path = self._extract_verified(archive, archive.getinfo(lora.file.path), lora.file, directory / "model", on_chunk)
        with path.open("rb") as stream:
            check_safetensors(stream, lora.file.size)
        return path

    def staging_directory(self) -> tempfile.TemporaryDirectory:
        self.library.root.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(prefix=STAGING_PREFIX, dir=self.library.root)

    def _download_folder(self, staged: StagedImport) -> Path:
        # Kept until the import ends, so a retry resumes a partial download.
        return self.library.root / f"{STAGING_PREFIX}{staged.import_id[:8]}"

    def remove_staged(self, staged: StagedImport) -> None:
        for folder in (staged.directory, self._download_folder(staged)):
            shutil.rmtree(folder, ignore_errors=True)

    def remove_abandoned_staging(self) -> None:
        """Remove what imports of a crashed session left in the library."""
        for folder in self.library.root.glob(f"{STAGING_PREFIX}*"):
            shutil.rmtree(folder, ignore_errors=True)

    def publish_lora(self, staged: StagedImport, lora: TransferLora, model: Path, reserved: set[str]) -> str:
        """Move a checked LoRA from its staging folder into the library with its thumbnail, link and trigger."""
        relative = self.free_target(lora, reserved)
        target = self.loras_root / relative
        destinations = []
        preview = None
        # A thumbnail in the ZIP was chosen by the sender, so it replaces the source's preview.
        thumbnail = staged.thumbnails.get(lora.key)
        local = self.library.preview_path(model)
        if thumbnail is not None:
            local = model.with_name("thumbnail")
            local.write_bytes(thumbnail.read_bytes())
        if local is not None:
            preview = target.with_suffix(".preview" + _validate_preview_image(local))
            destinations.append((local, preview))
        metadata = {
            "source": lora.source or "comfy-workshop", "source_filename": lora.name, "sha256": lora.sha256,
            **({"download_url": lora.link} if lora.link else {}), **self._recorded_details(lora),
        }
        page = re.fullmatch(r"https://civitai\.com/models/(\d+)\?modelVersionId=(\d+)", lora.source_url)
        if page:
            metadata.update(version_id=int(page[2]), civitai={"id": int(page[2]), "modelId": int(page[1])})
        # A download saved the source's own details beside the staged file.
        metadata.update({key: value for key, value in self.library._metadata(model).items()
                         if value not in ("", None) and key != "preview_url"})
        sidecar = model.with_name("metadata.json")
        sidecar.write_text(json.dumps(complete_model_metadata(target, metadata, source=model, preview=preview),
                                      ensure_ascii=False, indent=2), encoding="utf-8")
        # Publish the model last so inventory scans only see complete entries.
        _publish_atomic_files(self.library, target, [
            (sidecar, target.with_suffix(".metadata.json")), *destinations, (model, target)])
        return relative

    @staticmethod
    def _recorded_details(lora: TransferLora) -> dict:
        return {key: value for key, value in (("base_model", lora.base_model), ("trigger", lora.trigger)) if value}

    def resolve_download(self, lora: TransferLora, keys: dict) -> dict:
        file = self.downloads.resolve_recorded_lora(lora.link, keys, name=lora.name, size=lora.size, sha256=lora.sha256)
        if Path(file["name"]).suffix.lower() not in LORA_EXTENSIONS:
            raise ValueError("링크의 파일이 safetensors 형식이 아니어서 설치할 수 없습니다.")
        return file

    def download_lora(self, staged: StagedImport, lora: TransferLora, file: dict, keys: dict,
                      progress: dict, cancel_event: Event) -> Path:
        """Download into a hidden folder, so partial or invalid files never reach loras/."""
        folder = self._download_folder(staged) / str(staged.document.loras.index(lora))
        model = folder / lora.name
        if not file["sha256"]:
            # Without a hash, a finished file left by an earlier attempt cannot be trusted.
            model.unlink(missing_ok=True)
        if lora.key in staged.thumbnails:
            file = {**file, "preview_urls": []}
        progress["expected_size"] = lora.size if lora.sha256 else 0
        self.downloads.download_file(file, model, keys, progress, cancel_event)
        try:
            with model.open("rb") as stream:
                check_safetensors(stream, model.stat().st_size)
        except ValueError:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        try:
            save_model_metadata(model, self._recorded_details(lora), self.library.root)
        except (OSError, ValueError):
            pass  # Publishing still records the link and trigger from the ZIP.
        return model

    def import_body(self, staged: StagedImport, plan: ImportPlan, name: str, paths: dict[str, str]) -> dict:
        """Build the preset request, changing only LoRA paths and STYLE_REF image IDs."""
        workflows = copy.deepcopy(plan.workflows)
        for item in _lora_entries(workflows):
            path = paths.get(lora_key(item["lora_path"]))
            if path and normalized_lora_path(path) != normalized_lora_path(item["lora_path"]):
                item["lora_path"] = path
        images = {image.id: save_style_ref_image((staged.directory / image.path).read_bytes(), image.id, self.style_ref_root)["id"]
                  for image in self._used_style_refs(staged.document, workflows)}
        for item in _style_ref_entries(workflows):
            item["id"] = images.get(item["id"], item["id"])
        scope = WORKSHOPS[staged.document.workshop].scope
        return {"action": "import", "preset_id": staged.preset_id, "import_id": staged.import_id,
                "name": name, "config": plan.config, "workflows": workflows,
                **({"workshop": scope} if scope else {})}
