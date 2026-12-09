"""Experimental Comfy공방 Live2D (See-through + 2.5D Rigging) backend routes."""
from __future__ import annotations

import asyncio
import base64
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import traceback
import urllib.parse
import uuid
import zipfile
from collections import deque
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
from PIL import Image

from app_paths import data_root
from comfy_installer.manifest import load_install_manifest
from comfy_installer.model_installer import missing_models
from ensure_video_tools import FFMPEG_EXE, ensure_ffmpeg
from json_store import write_json_atomic

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9가-힣._ -]+")
_IMAGE_EXTS = {".png", ".webp", ".jpg", ".jpeg", ".avif"}
SEETHROUGH_SCHEMA = "soya.seethrough.v1"

PRECISION_SPECS = {
    "bf16": {
        "binding": "workflow_pack_extra_paths.experimental_seethrough_bf16",
        "filename": "배포_공방_실험적_SeeThrough_BF16_V1.json",
        "layerdiff_dir": "seethroughv0.0.2_layerdiff3d",
        "depth_dir": "seethroughv0.0.1_marigold",
        "label": "BF16 (고품질 · 약 12.5GB)",
    },
    "nf4": {
        "binding": "workflow_pack_extra_paths.experimental_seethrough_nf4",
        "filename": "배포_공방_실험적_SeeThrough_NF4_V1.json",
        "layerdiff_dir": "seethroughv0.0.2_layerdiff3d_nf4",
        "depth_dir": "seethroughv0.0.1_marigold_nf4",
        "label": "NF4 양자화 (저VRAM · 약 5.3GB)",
    },
}


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _safe_filename_stem(value: str, fallback: str = "live2d") -> str:
    cleaned = _SAFE_NAME_RE.sub("_", str(value or "").strip()).strip(" ._-")
    return cleaned[:80] if cleaned else fallback


def _validate_id(value: str, label: str = "프로젝트 ID") -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value):
        raise ValueError(f"유효하지 않은 {label}입니다.")
    return value


def _safe_subpath(root: Path, relative: str) -> Path:
    root_resolved = root.resolve()
    target = (root_resolved / Path(relative.replace("\\", "/"))).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError("허용된 폴더 밖의 경로에는 접근할 수 없습니다.") from exc
    return target


def _parse_psd_header(raw: bytes) -> tuple[int, int]:
    if len(raw) < 26:
        raise ValueError("PSD 파일이 너무 짧거나 손상되었습니다.")
    if raw[:4] != b"8BPS":
        raise ValueError("올바른 PSD 파일이 아닙니다 (8BPS 시그니처 없음).")
    version = struct.unpack(">H", raw[4:6])[0]
    if version != 1:
        raise ValueError("PSB(대용량 문서)는 지원하지 않습니다. 표준 PSD로 저장해 주세요.")
    height, width = struct.unpack(">II", raw[14:22])
    depth, color_mode = struct.unpack(">HH", raw[22:26])
    if width < 2 or height < 2 or width * height > 24_000_000:
        raise ValueError(f"지원하지 않는 PSD 크기입니다 ({width}x{height}).")
    if depth != 8 or color_mode != 3:
        raise ValueError("PSD는 RGB 8bit/채널 형식이어야 합니다.")
    return int(width), int(height)


def _is_animated_image(path: Path) -> bool:
    if path.suffix.lower() not in {".webp", ".gif"}:
        return False
    try:
        with Image.open(path) as img:
            return bool(getattr(img, "is_animated", False) and getattr(img, "n_frames", 1) > 1)
    except Exception:
        return False


class Live2dLabService:
    def __init__(self, project_root: Path, runtime) -> None:
        self.project_root = Path(project_root).resolve()
        self.data_root = data_root(self.project_root)
        self.comfy_root = self.data_root / "comfy"
        self.projects_root = self.data_root / "live2d_lab" / "projects"
        self.projects_root.mkdir(parents=True, exist_ok=True)
        self.runtime = runtime

        self._job_lock = threading.RLock()
        self._job: dict[str, Any] = {
            "state": "idle",
            "job_id": "",
            "project_id": "",
            "precision": "bf16",
            "phase": "",
            "progress": 0,
            "total": 5,
            "error": "",
            "cancel_requested": False,
            "prompt_id": "",
            "comfy_url": "",
            "started_at": "",
            "finished_at": "",
            "logs": [],
        }
        self._log_seq = 0
        self._logs: deque[dict[str, Any]] = deque(maxlen=200)
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None

    def _append_log(self, message: str, level: str = "info") -> None:
        with self._job_lock:
            self._log_seq += 1
            self._logs.append({"seq": self._log_seq, "level": level, "message": str(message)})
            self._job["logs"] = list(self._logs)

    def _update_job(self, **fields: Any) -> None:
        with self._job_lock:
            self._job.update(fields)
            self._job["logs"] = list(self._logs)

    def job_snapshot(self) -> dict[str, Any]:
        with self._job_lock:
            return {**self._job, "logs": list(self._logs)}

    def precision_readiness(self) -> dict[str, dict[str, Any]]:
        manifest = load_install_manifest()
        models_by_id = {str(m["id"]): m for m in manifest.models}
        items_by_id = {str(item["id"]): item for item in manifest.workflow_items}
        wf_dir = self.comfy_root / "user" / "default" / "workflows"

        result: dict[str, dict[str, Any]] = {}
        for precision, spec in PRECISION_SPECS.items():
            item = items_by_id.get(spec["binding"])
            model_ids = list(item.get("model_ids", [])) if isinstance(item, dict) else []
            models = [models_by_id[mid] for mid in model_ids if mid in models_by_id]
            missing = missing_models(models=models, comfy_root=self.comfy_root) if models else []
            total_bytes = sum(int(m["size"]) for m in models)
            missing_bytes = sum(int(m["size"]) for m in missing)
            wf_installed = (wf_dir / spec["filename"]).is_file()
            ld_ready = (self.comfy_root / "models" / "SeeThrough" / spec["layerdiff_dir"] / "model_index.json").is_file()
            dp_ready = (self.comfy_root / "models" / "SeeThrough" / spec["depth_dir"] / "model_index.json").is_file()
            models_installed = bool(models) and len(missing) == 0 and ld_ready and dp_ready
            result[precision] = {
                "precision": precision,
                "label": spec["label"],
                "binding": spec["binding"],
                "workflow_filename": spec["filename"],
                "workflow_installed": wf_installed,
                "models_installed": models_installed,
                "ready": models_installed,
                "model_count": len(models),
                "total_bytes": total_bytes,
                "missing_count": len(missing),
                "missing_bytes": missing_bytes,
            }
        return result

    def _find_running_comfy_url(self) -> tuple[str | None, int | None]:
        status = self.runtime.status()
        for inst in status.get("instances", []):
            if inst.get("running"):
                port = inst.get("port") or inst.get("configuration", {}).get("port")
                if port:
                    return f"http://127.0.0.1:{int(port)}", int(inst.get("instance_id", 1))
        # Fallback: check if configured port is already responding (external ComfyUI)
        for inst in status.get("instances", []):
            if inst.get("port_in_use"):
                port = inst.get("configuration", {}).get("port")
                if port:
                    return f"http://127.0.0.1:{int(port)}", int(inst.get("instance_id", 1))
        return None, None

    async def status_payload(self) -> dict[str, Any]:
        precisions = await asyncio.to_thread(self.precision_readiness)
        comfy_url, instance_id = await asyncio.to_thread(self._find_running_comfy_url)
        node_available = False
        comfy_reachable = False
        if comfy_url:
            try:
                timeout = aiohttp.ClientTimeout(total=2.5)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.get(f"{comfy_url}/object_info/SoyaSeeThroughDecompose_mdsoya") as resp:
                        if resp.status == 200:
                            comfy_reachable = True
                            data = await resp.json()
                            node_available = "SoyaSeeThroughDecompose_mdsoya" in data
                        else:
                            async with session.get(f"{comfy_url}/system_stats") as sresp:
                                comfy_reachable = sresp.status == 200
            except Exception:
                comfy_reachable = False
        ffmpeg_ready = FFMPEG_EXE.is_file() or bool(shutil.which("ffmpeg"))
        return {
            "precisions": precisions,
            "comfy": {
                "running": bool(comfy_url and comfy_reachable),
                "url": comfy_url or "",
                "instance_id": instance_id,
                "node_available": node_available,
            },
            "ffmpeg_ready": ffmpeg_ready,
            "job": self.job_snapshot(),
        }

    def list_projects(self) -> list[dict[str, Any]]:
        self.projects_root.mkdir(parents=True, exist_ok=True)
        items: list[dict[str, Any]] = []
        for entry in self.projects_root.iterdir():
            if not entry.is_dir():
                continue
            meta_path = entry / "project.json"
            if not meta_path.is_file():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    continue
                items.append(
                    {
                        "id": meta.get("id", entry.name),
                        "name": meta.get("name", entry.name),
                        "source_type": meta.get("source_type", "upload"),
                        "precision": meta.get("precision", ""),
                        "width": int(meta.get("width", 0)),
                        "height": int(meta.get("height", 0)),
                        "layer_count": len(meta.get("layers", [])),
                        "has_psd": (entry / "result.psd").is_file(),
                        "has_preview": (entry / "preview.png").is_file(),
                        "has_source": (entry / "source.png").is_file(),
                        "created_at": meta.get("created_at", ""),
                        "updated_at": meta.get("updated_at", ""),
                    }
                )
            except Exception:
                continue
        items.sort(key=lambda item: item.get("updated_at") or item.get("created_at") or "", reverse=True)
        return items

    def get_project(self, project_id: str) -> dict[str, Any]:
        pid = _validate_id(project_id)
        proj_dir = _safe_subpath(self.projects_root, pid)
        meta_path = proj_dir / "project.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"프로젝트를 찾을 수 없습니다: {pid}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["has_psd"] = (proj_dir / "result.psd").is_file()
        meta["has_preview"] = (proj_dir / "preview.png").is_file()
        meta["has_source"] = (proj_dir / "source.png").is_file()
        return meta

    def save_rig_settings(self, project_id: str, rig_settings: dict[str, Any]) -> dict[str, Any]:
        pid = _validate_id(project_id)
        if not isinstance(rig_settings, dict):
            raise ValueError("리깅 설정 형식이 올바르지 않습니다.")
        proj_dir = _safe_subpath(self.projects_root, pid)
        meta_path = proj_dir / "project.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"프로젝트를 찾을 수 없습니다: {pid}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["rig_settings"] = rig_settings
        meta["updated_at"] = _now_iso()
        write_json_atomic(meta_path, meta)
        return meta

    def delete_project(self, project_id: str) -> None:
        pid = _validate_id(project_id)
        proj_dir = _safe_subpath(self.projects_root, pid)
        if not proj_dir.is_dir():
            raise FileNotFoundError(f"프로젝트를 찾을 수 없습니다: {pid}")
        shutil.rmtree(proj_dir)

    def import_psd(self, filename: str, raw: bytes) -> dict[str, Any]:
        if len(raw) > 128 * 1024 * 1024:
            raise ValueError("PSD 파일은 128MB 이하여야 합니다.")
        width, height = _parse_psd_header(raw)
        stem = _safe_filename_stem(Path(filename or "imported.psd").stem, "imported")
        pid = f"psd_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        proj_dir = _safe_subpath(self.projects_root, pid)
        proj_dir.mkdir(parents=True, exist_ok=True)
        (proj_dir / "result.psd").write_bytes(raw)
        now = _now_iso()
        meta = {
            "id": pid,
            "name": stem,
            "source_type": "psd",
            "precision": "psd",
            "width": width,
            "height": height,
            "settings": {},
            "layers": [],
            "rig_settings": None,
            "created_at": now,
            "updated_at": now,
        }
        write_json_atomic(proj_dir / "project.json", meta)
        return self.get_project(pid)

    def list_asset_images(self) -> list[dict[str, Any]]:
        asset_root = (self.data_root / "asset").resolve()
        if not asset_root.is_dir():
            return []
        characters: list[dict[str, Any]] = []
        for char_dir in sorted(asset_root.iterdir(), key=lambda p: p.name.casefold()):
            if not char_dir.is_dir() or char_dir.name.startswith("."):
                continue
            rep_map: dict[str, str] = {}
            rep_file = char_dir / "representatives.json"
            if rep_file.is_file():
                try:
                    loaded = json.loads(rep_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        rep_map = {str(k): str(v) for k, v in loaded.items()}
                except Exception:
                    pass
            items: list[dict[str, Any]] = []
            for outfit_dir in sorted(char_dir.iterdir(), key=lambda p: p.name.casefold()):
                if not outfit_dir.is_dir() or outfit_dir.name.startswith("."):
                    continue
                for expr_dir in sorted(outfit_dir.iterdir(), key=lambda p: p.name.casefold()):
                    if not expr_dir.is_dir() or expr_dir.name.startswith("."):
                        continue
                    imgs = [
                        p
                        for p in sorted(expr_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
                        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS and not _is_animated_image(p)
                    ]
                    if not imgs:
                        continue
                    rep_key = f"{outfit_dir.name}/{expr_dir.name}"
                    rep_name = rep_map.get(rep_key, "")
                    chosen = next((p for p in imgs if p.name == rep_name), imgs[0])
                    rel = chosen.resolve().relative_to(asset_root).as_posix()
                    items.append(
                        {
                            "outfit": outfit_dir.name,
                            "expression": expr_dir.name,
                            "filename": chosen.name,
                            "relative_path": rel,
                        }
                    )
            if items:
                characters.append({"character": char_dir.name, "items": items})
        return characters

    def start_decompose(
        self,
        *,
        image_bytes: bytes,
        name: str,
        source_type: str,
        precision: str,
        memory_mode: str,
        resolution: int,
        depth_resolution: int,
        steps: int,
        seed: int,
        tblr_split: bool,
        garment_fb_split: bool = False,
    ) -> dict[str, Any]:
        precision = "nf4" if str(precision).lower() == "nf4" else "bf16"
        if memory_mode not in {"auto", "standard", "block_swap", "group_offload"}:
            memory_mode = "auto"
        resolution = max(512, min(2048, int(resolution) // 64 * 64))
        depth_resolution = max(384, min(1280, int(depth_resolution) // 64 * 64))
        steps = max(10, min(50, int(steps)))
        seed = max(0, min(2_147_483_647, int(seed)))

        readiness = self.precision_readiness()[precision]
        if not readiness["ready"]:
            raise ValueError(
                f"See-through {precision.upper()} 모델이 설치되어 있지 않습니다. "
                "설정 → 워크플로우 관리 → 실험적 탭에서 먼저 설치해 주세요."
            )

        comfy_url, _ = self._find_running_comfy_url()
        if not comfy_url:
            raise ValueError(
                "실행 중인 ComfyUI 인스턴스가 없습니다. 설정 → Comfy 실행 관리에서 Comfy#1을 먼저 시작해 주세요."
            )

        # Normalize input image to PNG RGBA bytes
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                rgba = img.convert("RGBA")
                buf = io.BytesIO()
                rgba.save(buf, format="PNG")
                png_bytes = buf.getvalue()
        except Exception as exc:
            raise ValueError(f"입력 이미지를 읽을 수 없습니다: {exc}") from exc

        with self._job_lock:
            if self._job["state"] == "running":
                raise ValueError("이미 See-through 분해 작업이 실행 중입니다.")
            job_id = f"st_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            project_id = job_id
            self._cancel_event.clear()
            self._logs.clear()
            self._log_seq = 0
            self._job = {
                "state": "running",
                "job_id": job_id,
                "project_id": project_id,
                "precision": precision,
                "phase": "ComfyUI 연결 및 노드 확인 중…",
                "progress": 0,
                "total": 5,
                "error": "",
                "cancel_requested": False,
                "prompt_id": "",
                "comfy_url": comfy_url,
                "started_at": _now_iso(),
                "finished_at": "",
                "logs": [],
            }

        self._append_log(
            f"See-through 분해 시작 ({precision.upper()}, {memory_mode}, {resolution}px, depth {depth_resolution}px, {steps} steps"
            f"{', 의상 앞/뒤 분리' if garment_fb_split else ''})"
        )

        worker = threading.Thread(
            target=self._run_decompose_worker,
            kwargs={
                "job_id": job_id,
                "project_id": project_id,
                "png_bytes": png_bytes,
                "name": _safe_filename_stem(name, "character"),
                "source_type": source_type,
                "precision": precision,
                "memory_mode": memory_mode,
                "resolution": resolution,
                "depth_resolution": depth_resolution,
                "steps": steps,
                "seed": seed,
                "tblr_split": bool(tblr_split),
                "garment_fb_split": bool(garment_fb_split),
                "comfy_url": comfy_url,
            },
            daemon=True,
            name=f"live2d-seethrough-{job_id}",
        )
        self._worker = worker
        worker.start()
        return self.job_snapshot()

    def cancel_decompose(self) -> dict[str, Any]:
        with self._job_lock:
            if self._job["state"] != "running":
                return self.job_snapshot()
            self._job["cancel_requested"] = True
            comfy_url = self._job.get("comfy_url", "")
        self._cancel_event.set()
        self._append_log("작업 중단을 요청했습니다…", level="warn")
        if comfy_url:
            try:
                import urllib.request

                req = urllib.request.Request(f"{comfy_url}/interrupt", data=b"", method="POST")
                urllib.request.urlopen(req, timeout=5)
            except Exception:
                pass
        return self.job_snapshot()

    def _run_decompose_worker(
        self,
        *,
        job_id: str,
        project_id: str,
        png_bytes: bytes,
        name: str,
        source_type: str,
        precision: str,
        memory_mode: str,
        resolution: int,
        depth_resolution: int,
        steps: int,
        seed: int,
        tblr_split: bool,
        garment_fb_split: bool,
        comfy_url: str,
    ) -> None:
        try:
            asyncio.run(
                self._decompose_async(
                    job_id=job_id,
                    project_id=project_id,
                    png_bytes=png_bytes,
                    name=name,
                    source_type=source_type,
                    precision=precision,
                    memory_mode=memory_mode,
                    resolution=resolution,
                    depth_resolution=depth_resolution,
                    steps=steps,
                    seed=seed,
                    tblr_split=tblr_split,
                    garment_fb_split=garment_fb_split,
                    comfy_url=comfy_url,
                )
            )
        except Exception as exc:
            if self._cancel_event.is_set():
                self._update_job(
                    state="cancelled",
                    phase="사용자가 작업을 중단했습니다.",
                    finished_at=_now_iso(),
                )
                self._append_log("작업이 중단되었습니다.", level="warn")
            else:
                traceback.print_exc()
                self._update_job(
                    state="failed",
                    phase="분해 실패",
                    error=str(exc),
                    finished_at=_now_iso(),
                )
                self._append_log(f"오류: {exc}", level="error")

    async def _decompose_async(
        self,
        *,
        job_id: str,
        project_id: str,
        png_bytes: bytes,
        name: str,
        source_type: str,
        precision: str,
        memory_mode: str,
        resolution: int,
        depth_resolution: int,
        steps: int,
        seed: int,
        tblr_split: bool,
        garment_fb_split: bool,
        comfy_url: str,
    ) -> None:
        spec = PRECISION_SPECS[precision]
        timeout = aiohttp.ClientTimeout(total=3600, connect=15)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            # 1. Verify ComfyUI has updated SoyaSeeThroughDecompose_mdsoya (prompt_json) loaded
            supports_garment_fb_split = False
            async with session.get(f"{comfy_url}/object_info/SoyaSeeThroughDecompose_mdsoya") as resp:
                if resp.status != 200:
                    raise RuntimeError(f"ComfyUI 응답 오류 (HTTP {resp.status}). ComfyUI 실행 상태를 확인해 주세요.")
                info = await resp.json()
                node_info = info.get("SoyaSeeThroughDecompose_mdsoya")
                if not isinstance(node_info, dict):
                    raise RuntimeError(
                        "실행 중인 ComfyUI에 See-through 노드(SoyaSeeThroughDecompose_mdsoya)가 아직 로드되지 않았습니다. "
                        "설정 → Comfy 실행 관리에서 ComfyUI를 재시작한 뒤 다시 시도해 주세요."
                    )
                node_inputs_meta = node_info.get("input") or {}
                req_inputs = node_inputs_meta.get("required") or {}
                opt_inputs = node_inputs_meta.get("optional") or {}
                if "prompt_json" not in req_inputs:
                    raise RuntimeError(
                        "실행 중인 ComfyUI에 구버전 See-through 노드가 로드되어 있습니다. "
                        "설정 → Comfy 실행 관리에서 Comfy#1을 재시작한 뒤 다시 시도해 주세요."
                    )
                supports_garment_fb_split = ("garment_fb_split" in opt_inputs) or ("garment_fb_split" in req_inputs)
                if garment_fb_split and not supports_garment_fb_split:
                    raise RuntimeError(
                        "의상 앞/뒤 자동 분리 옵션을 사용하려면 설정 → Comfy 실행 관리에서 Comfy#1을 재시작해 주세요."
                    )

            if self._cancel_event.is_set():
                raise RuntimeError("cancelled")

            # 2. Build Base64 JSON payload in memory (never writes to ComfyUI input/ folder)
            self._update_job(phase="입력 이미지를 JSON(Base64)으로 직렬화하는 중…")
            prompt_payload = {
                "schema": SEETHROUGH_SCHEMA,
                "image": {
                    "encoding": "base64",
                    "media_type": "image/png",
                    "sha256": hashlib.sha256(png_bytes).hexdigest(),
                    "data": base64.b64encode(png_bytes).decode("ascii"),
                },
            }
            prompt_json_str = json.dumps(prompt_payload, ensure_ascii=False)
            self._append_log(
                f"입력 이미지 JSON 직렬화 완료 ({len(png_bytes) / 1024:.1f} KB, input 폴더 미사용)"
            )

            # 3. Queue single-node API prompt (no LoadImage, no SaveImage)
            client_id = f"soya_live2d_{uuid.uuid4().hex[:8]}"
            node_inputs: dict[str, Any] = {
                "prompt_json": prompt_json_str,
                "model_precision": precision,
                "layerdiff_dir": spec["layerdiff_dir"],
                "depth_dir": spec["depth_dir"],
                "resolution": resolution,
                "depth_resolution": depth_resolution,
                "steps": steps,
                "seed": seed,
                "memory_mode": memory_mode,
                "tblr_split": tblr_split,
                "job_id": job_id,
            }
            if supports_garment_fb_split:
                node_inputs["garment_fb_split"] = garment_fb_split
            prompt = {
                "1": {
                    "class_type": "SoyaSeeThroughDecompose_mdsoya",
                    "inputs": node_inputs,
                },
            }

            self._update_job(phase="See-through 추론 대기열에 등록 중…")
            ws_url = comfy_url.replace("http://", "ws://").replace("https://", "wss://") + f"/ws?clientId={client_id}"
            async with session.ws_connect(ws_url, heartbeat=20) as ws:
                async with session.post(
                    f"{comfy_url}/prompt",
                    json={"prompt": prompt, "client_id": client_id},
                ) as resp:
                    if resp.status == 413:
                        raise RuntimeError(
                            "입력 이미지 JSON 요청 크기가 ComfyUI 서버 허용 한도를 초과했습니다. (HTTP 413)"
                        )
                    payload = await resp.json()
                    if resp.status != 200 or payload.get("error"):
                        raise RuntimeError(f"ComfyUI 프롬프트 등록 실패: {payload}")
                    prompt_id = str(payload["prompt_id"])
                    self._update_job(prompt_id=prompt_id, phase="LayerDiff 3D 모델 로딩 및 신체 파츠 분해 중…")
                    self._append_log(f"ComfyUI 실행 시작 (prompt_id={prompt_id})")

                phase_labels = {
                    1: "LayerDiff 3D 신체 파츠 생성 중…",
                    2: "LayerDiff 3D 얼굴·머리 세부 파츠 생성 중…",
                    3: "Marigold 깊이(Depth) 추정 중…",
                    4: "파츠 정렬·좌우 분리 및 PSD 생성 중…",
                    5: "결과 저장 완료",
                }
                done = False
                while not done:
                    if self._cancel_event.is_set():
                        raise RuntimeError("cancelled")
                    try:
                        msg = await ws.receive(timeout=2.0)
                    except asyncio.TimeoutError:
                        # Fallback poll /history in case websocket missed final event
                        async with session.get(f"{comfy_url}/history/{prompt_id}") as hresp:
                            if hresp.status == 200:
                                hdata = await hresp.json()
                                if prompt_id in hdata:
                                    done = True
                        continue

                    if msg.type == aiohttp.WSMsgType.TEXT:
                        event = json.loads(msg.data)
                        etype = event.get("type")
                        edata = event.get("data") or {}
                        if etype == "progress" and edata.get("prompt_id") in (None, prompt_id):
                            val = int(edata.get("value", 0))
                            mx = max(1, int(edata.get("max", 5)))
                            label = phase_labels.get(val, f"See-through 추론 진행 중 ({val}/{mx})…")
                            self._update_job(progress=val, total=mx, phase=label)
                            self._append_log(f"[{val}/{mx}] {label}")
                        elif etype == "execution_error" and edata.get("prompt_id") == prompt_id:
                            raise RuntimeError(
                                edata.get("exception_message") or "ComfyUI 실행 중 오류가 발생했습니다."
                            )
                        elif etype == "execution_interrupted":
                            raise RuntimeError("cancelled")
                        elif etype == "executing" and edata.get("prompt_id") == prompt_id and edata.get("node") is None:
                            done = True
                    elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break

            # 4. Read history & ingest bundle into data/live2d_lab/projects/<project_id>/
            manifest_data = None
            async with session.get(f"{comfy_url}/history/{prompt_id}") as hresp:
                if hresp.status == 200:
                    hdata = await hresp.json()
                    entry = hdata.get(prompt_id) or {}
                    status_info = entry.get("status") or {}
                    if status_info.get("status_str") == "error":
                        raise RuntimeError("ComfyUI 실행이 오류로 종료되었습니다. ComfyUI 로그를 확인해 주세요.")
                    outputs = entry.get("outputs") or {}
                    for node_out in outputs.values():
                        st_list = (node_out or {}).get("seethrough")
                        if isinstance(st_list, list) and st_list:
                            manifest_data = st_list[0]
                            break

            proj_dir = _safe_subpath(self.projects_root, project_id)
            if proj_dir.exists():
                shutil.rmtree(proj_dir)

            local_out_dir: Path | None = None
            candidates = []
            if manifest_data and manifest_data.get("output_dir"):
                candidates.append(Path(str(manifest_data["output_dir"])))
            candidates.append(self.comfy_root / "temp" / "soya_seethrough" / job_id)
            candidates.append(self.comfy_root / "output" / "soya_seethrough" / job_id)
            for cand in candidates:
                if (cand / "manifest.json").is_file():
                    local_out_dir = cand
                    break

            if local_out_dir is not None:
                manifest = json.loads((local_out_dir / "manifest.json").read_text(encoding="utf-8"))
                shutil.copytree(local_out_dir, proj_dir)
                # Clean up ComfyUI temp bundle so no stray files remain
                try:
                    temp_base = (self.comfy_root / "temp" / "soya_seethrough").resolve()
                    if local_out_dir.resolve().is_relative_to(temp_base):
                        shutil.rmtree(local_out_dir, ignore_errors=True)
                except Exception:
                    pass
            elif isinstance(manifest_data, dict) and manifest_data.get("subfolder"):
                # Remote ComfyUI fallback: fetch files over HTTP via /view
                manifest = manifest_data
                storage_type = str(manifest.get("storage_type") or "temp")
                subfolder = str(manifest["subfolder"])
                proj_dir.mkdir(parents=True, exist_ok=True)
                (proj_dir / "layers").mkdir(parents=True, exist_ok=True)

                async def _fetch_view(sub: str, fname: str, dest: Path) -> None:
                    params = {"filename": fname, "subfolder": sub, "type": storage_type}
                    async with session.get(f"{comfy_url}/view", params=params) as vresp:
                        if vresp.status != 200:
                            raise RuntimeError(f"ComfyUI 결과 파일 다운로드 실패 ({fname}, HTTP {vresp.status})")
                        dest.write_bytes(await vresp.read())

                for top_file in (
                    manifest.get("source_file", "source.png"),
                    manifest.get("preview_file", "preview.png"),
                    manifest.get("psd_file", "result.psd"),
                ):
                    if top_file:
                        await _fetch_view(subfolder, str(top_file), proj_dir / str(top_file))
                for layer in manifest.get("layers") or []:
                    fname = str(layer.get("file") or "")
                    if fname:
                        await _fetch_view(f"{subfolder}/layers", fname, proj_dir / "layers" / fname)
                write_json_atomic(proj_dir / "manifest.json", manifest)
            else:
                raise RuntimeError("See-through 결과 매니페스트를 찾을 수 없습니다.")

            now = _now_iso()
            project_meta = {
                "id": project_id,
                "name": name,
                "source_type": source_type,
                "precision": precision,
                "width": int(manifest.get("width", resolution)),
                "height": int(manifest.get("height", resolution)),
                "settings": {
                    "precision": precision,
                    "memory_mode": manifest.get("memory_mode", memory_mode),
                    "resolution": int(manifest.get("resolution", resolution)),
                    "depth_resolution": int(manifest.get("depth_resolution", depth_resolution)),
                    "steps": int(manifest.get("steps", steps)),
                    "seed": int(manifest.get("seed", seed)),
                    "tblr_split": bool(manifest.get("tblr_split", tblr_split)),
                    "garment_fb_split": bool(manifest.get("garment_fb_split", garment_fb_split)),
                },
                "layers": manifest.get("layers", []),
                "rig_settings": None,
                "created_at": now,
                "updated_at": now,
            }
            write_json_atomic(proj_dir / "project.json", project_meta)
            self._append_log(f"파츠 {len(project_meta['layers'])}개 분해 및 PSD 저장 완료")
            self._update_job(
                state="succeeded",
                progress=5,
                total=5,
                phase="분해 완료",
                finished_at=_now_iso(),
            )

    def encode_animation_from_zip(
        self,
        *,
        frames_zip_bytes: bytes,
        fmt: str,
        fps: int,
        quality: int,
    ) -> tuple[bytes, str, str]:
        fmt = "webm" if str(fmt).lower() == "webm" else "webp"
        fps = max(8, min(60, int(fps)))
        quality = max(35, min(100, int(quality)))

        tmp_base = self.data_root / "runtime" / "live2d_export_tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix="live2d_anim_", dir=str(tmp_base)))
        try:
            frames_dir = work_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(frames_zip_bytes), "r") as zf:
                names = sorted(n for n in zf.namelist() if n.lower().endswith(".png") and "/" not in n and "\\" not in n)
                if not names:
                    raise ValueError("인코딩할 프레임 이미지가 비어 있습니다.")
                if len(names) > 600:
                    raise ValueError("프레임 수가 너무 많습니다 (최대 600프레임).")
                for idx, member in enumerate(names):
                    (frames_dir / f"frame_{idx:04d}.png").write_bytes(zf.read(member))

            ffmpeg_path: Path | None = None
            if FFMPEG_EXE.is_file():
                ffmpeg_path = FFMPEG_EXE
            else:
                found = shutil.which("ffmpeg")
                if found:
                    ffmpeg_path = Path(found)
                elif fmt == "webm":
                    try:
                        ffmpeg_path = ensure_ffmpeg()
                    except Exception:
                        ffmpeg_path = None

            if fmt == "webm":
                if not ffmpeg_path or not ffmpeg_path.is_file():
                    raise RuntimeError("WebM 인코딩에는 FFmpeg가 필요합니다.")
                out_file = work_dir / "output.webm"
                crf = max(12, min(42, int(round(50 - quality * 0.38))))
                cmd = [
                    str(ffmpeg_path),
                    "-y",
                    "-framerate",
                    str(fps),
                    "-i",
                    str(frames_dir / "frame_%04d.png"),
                    "-c:v",
                    "libvpx-vp9",
                    "-pix_fmt",
                    "yuva420p",
                    "-b:v",
                    "0",
                    "-crf",
                    str(crf),
                    "-auto-alt-ref",
                    "0",
                    "-deadline",
                    "good",
                    "-cpu-used",
                    "4",
                    "-an",
                    str(out_file),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                if proc.returncode != 0 or not out_file.is_file():
                    raise RuntimeError(f"FFmpeg WebM 인코딩 실패: {(proc.stderr or '')[-300:]}")
                return out_file.read_bytes(), "video/webm", "webm"

            # Animated WebP (with alpha, infinite loop, RisuAI native compatible)
            out_file = work_dir / "output.webp"
            if ffmpeg_path and ffmpeg_path.is_file():
                cmd = [
                    str(ffmpeg_path),
                    "-y",
                    "-framerate",
                    str(fps),
                    "-i",
                    str(frames_dir / "frame_%04d.png"),
                    "-c:v",
                    "libwebp_anim",
                    "-lossless",
                    "0",
                    "-compression_level",
                    "4",
                    "-q:v",
                    str(quality),
                    "-loop",
                    "0",
                    "-preset",
                    "drawing",
                    "-pix_fmt",
                    "yuva420p",
                    "-an",
                    str(out_file),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                if proc.returncode == 0 and out_file.is_file() and out_file.stat().st_size > 0:
                    return out_file.read_bytes(), "image/webp", "webp"

            # Fallback to Pillow Animated WebP
            frame_paths = sorted(frames_dir.glob("frame_*.png"))
            pil_frames = [Image.open(p).convert("RGBA") for p in frame_paths]
            try:
                buf = io.BytesIO()
                duration_ms = max(16, int(round(1000 / fps)))
                pil_frames[0].save(
                    buf,
                    format="WEBP",
                    save_all=True,
                    append_images=pil_frames[1:],
                    duration=duration_ms,
                    loop=0,
                    quality=quality,
                    method=4,
                )
                return buf.getvalue(), "image/webp", "webp"
            finally:
                for img in pil_frames:
                    img.close()
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


def register_live2d_lab(app: web.Application, project_root: Path, runtime, schema: str) -> Live2dLabService:
    service = Live2dLabService(project_root, runtime)
    headers = {"Cache-Control": "no-store"}

    def _check_api_headers(request: web.Request) -> web.Response | None:
        if request.headers.get("X-Comfy-Settings") != "1":
            raise web.HTTPForbidden()
        if request.headers.get("X-Comfy-Settings-Schema") != schema:
            return web.json_response({"error": "실험실 화면을 새로고침해 주세요."}, status=409, headers=headers)
        return None

    async def status_handler(request: web.Request) -> web.Response:
        if (err := _check_api_headers(request)) is not None:
            return err
        return web.json_response(await service.status_payload(), headers=headers)

    async def assets_handler(request: web.Request) -> web.Response:
        if (err := _check_api_headers(request)) is not None:
            return err
        items = await asyncio.to_thread(service.list_asset_images)
        return web.json_response({"characters": items}, headers=headers)

    async def asset_file_handler(request: web.Request) -> web.StreamResponse:
        asset_root = (service.data_root / "asset").resolve()
        try:
            target = _safe_subpath(asset_root, request.match_info["path"])
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400, headers=headers)
        if not target.is_file() or target.suffix.lower() not in _IMAGE_EXTS:
            raise web.HTTPNotFound()
        return web.FileResponse(target, headers=headers)

    async def projects_list_handler(request: web.Request) -> web.Response:
        if (err := _check_api_headers(request)) is not None:
            return err
        items = await asyncio.to_thread(service.list_projects)
        return web.json_response({"projects": items}, headers=headers)

    async def project_detail_handler(request: web.Request) -> web.Response:
        if (err := _check_api_headers(request)) is not None:
            return err
        try:
            project = await asyncio.to_thread(service.get_project, request.match_info["project_id"])
            return web.json_response({"project": project}, headers=headers)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400, headers=headers)
        except FileNotFoundError as exc:
            return web.json_response({"error": str(exc)}, status=404, headers=headers)

    async def project_rig_handler(request: web.Request) -> web.Response:
        if (err := _check_api_headers(request)) is not None:
            return err
        try:
            body = await request.json()
            rig = body.get("rig_settings") if isinstance(body, dict) else None
            project = await asyncio.to_thread(service.save_rig_settings, request.match_info["project_id"], rig)
            return web.json_response({"project": project}, headers=headers)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400, headers=headers)
        except FileNotFoundError as exc:
            return web.json_response({"error": str(exc)}, status=404, headers=headers)

    async def project_delete_handler(request: web.Request) -> web.Response:
        if (err := _check_api_headers(request)) is not None:
            return err
        try:
            await asyncio.to_thread(service.delete_project, request.match_info["project_id"])
            return web.json_response({"deleted": True}, headers=headers)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400, headers=headers)
        except FileNotFoundError as exc:
            return web.json_response({"error": str(exc)}, status=404, headers=headers)

    async def project_file_handler(request: web.Request) -> web.StreamResponse:
        try:
            pid = _validate_id(request.match_info["project_id"])
            proj_dir = _safe_subpath(service.projects_root, pid)
            target = _safe_subpath(proj_dir, request.match_info["subpath"])
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400, headers=headers)
        if not target.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(target, headers=headers)

    async def project_psd_handler(request: web.Request) -> web.StreamResponse:
        try:
            pid = _validate_id(request.match_info["project_id"])
            project = await asyncio.to_thread(service.get_project, pid)
            proj_dir = _safe_subpath(service.projects_root, pid)
            psd_path = proj_dir / "result.psd"
            if not psd_path.is_file():
                raise web.HTTPNotFound()
            filename = f"{_safe_filename_stem(project.get('name', pid), pid)}.psd"
            return web.FileResponse(
                psd_path,
                headers={
                    **headers,
                    "Content-Type": "image/vnd.adobe.photoshop",
                    "Content-Disposition": f"attachment; filename*=UTF-8''{urllib.parse.quote(filename)}",
                },
            )
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400, headers=headers)
        except FileNotFoundError as exc:
            return web.json_response({"error": str(exc)}, status=404, headers=headers)

    async def project_parts_zip_handler(request: web.Request) -> web.Response:
        try:
            pid = _validate_id(request.match_info["project_id"])
            project = await asyncio.to_thread(service.get_project, pid)
            proj_dir = _safe_subpath(service.projects_root, pid)

            def _build_zip() -> bytes:
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                    for rel in ("manifest.json", "source.png", "preview.png", "result.psd"):
                        p = proj_dir / rel
                        if p.is_file():
                            zf.write(p, arcname=rel)
                    layers_dir = proj_dir / "layers"
                    if layers_dir.is_dir():
                        for layer_file in sorted(layers_dir.glob("*.png")):
                            zf.write(layer_file, arcname=f"layers/{layer_file.name}")
                return buf.getvalue()

            content = await asyncio.to_thread(_build_zip)
            filename = f"{_safe_filename_stem(project.get('name', pid), pid)}_parts.zip"
            return web.Response(
                body=content,
                content_type="application/zip",
                headers={
                    **headers,
                    "Content-Disposition": f"attachment; filename*=UTF-8''{urllib.parse.quote(filename)}",
                },
            )
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400, headers=headers)
        except FileNotFoundError as exc:
            return web.json_response({"error": str(exc)}, status=404, headers=headers)

    async def import_psd_handler(request: web.Request) -> web.Response:
        if (err := _check_api_headers(request)) is not None:
            return err
        try:
            reader = await request.multipart()
            psd_bytes = b""
            filename = "imported.psd"
            while True:
                field = await reader.next()
                if field is None:
                    break
                if field.name == "file":
                    filename = field.filename or filename
                    chunks = []
                    total = 0
                    while True:
                        chunk = await field.read_chunk(1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > 128 * 1024 * 1024:
                            raise ValueError("PSD 파일은 128MB 이하여야 합니다.")
                        chunks.append(chunk)
                    psd_bytes = b"".join(chunks)
            if not psd_bytes:
                raise ValueError("업로드할 PSD 파일을 선택해 주세요.")
            project = await asyncio.to_thread(service.import_psd, filename, psd_bytes)
            return web.json_response({"project": project}, headers=headers)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400, headers=headers)

    async def decompose_handler(request: web.Request) -> web.Response:
        if (err := _check_api_headers(request)) is not None:
            return err
        try:
            reader = await request.multipart()
            fields: dict[str, str] = {}
            image_bytes = b""
            upload_filename = ""
            while True:
                field = await reader.next()
                if field is None:
                    break
                if field.name == "image":
                    upload_filename = field.filename or "upload.png"
                    chunks = []
                    total = 0
                    while True:
                        chunk = await field.read_chunk(512 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > 64 * 1024 * 1024:
                            raise ValueError("입력 이미지는 64MB 이하여야 합니다.")
                        chunks.append(chunk)
                    image_bytes = b"".join(chunks)
                elif field.name:
                    fields[field.name] = (await field.read(decode=True)).decode("utf-8", errors="replace").strip()

            source_type = "upload"
            asset_path = fields.get("asset_path", "")
            if not image_bytes and asset_path:
                asset_root = (service.data_root / "asset").resolve()
                target = _safe_subpath(asset_root, asset_path)
                if not target.is_file():
                    raise ValueError("선택한 에셋 이미지를 찾을 수 없습니다.")
                image_bytes = await asyncio.to_thread(target.read_bytes)
                source_type = "asset"
                if not upload_filename:
                    upload_filename = target.stem

            if not image_bytes:
                raise ValueError("분해할 이미지를 업로드하거나 에셋에서 선택해 주세요.")

            name = fields.get("name") or Path(upload_filename or "character").stem
            job = await asyncio.to_thread(
                service.start_decompose,
                image_bytes=image_bytes,
                name=name,
                source_type=source_type,
                precision=fields.get("precision", "bf16"),
                memory_mode=fields.get("memory_mode", "auto"),
                resolution=int(fields.get("resolution", "1280") or "1280"),
                depth_resolution=int(fields.get("depth_resolution", "768") or "768"),
                steps=int(fields.get("steps", "30") or "30"),
                seed=int(fields.get("seed", "42") or "42"),
                tblr_split=fields.get("tblr_split", "true").lower() not in {"false", "0", "no"},
                garment_fb_split=fields.get("garment_fb_split", "false").lower() in {"true", "1", "yes"},
            )
            return web.json_response({"job": job}, headers=headers)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400, headers=headers)

    async def decompose_cancel_handler(request: web.Request) -> web.Response:
        if (err := _check_api_headers(request)) is not None:
            return err
        job = await asyncio.to_thread(service.cancel_decompose)
        return web.json_response({"job": job}, headers=headers)

    async def export_animation_handler(request: web.Request) -> web.Response:
        if (err := _check_api_headers(request)) is not None:
            return err
        try:
            reader = await request.multipart()
            fields: dict[str, str] = {}
            zip_bytes = b""
            while True:
                field = await reader.next()
                if field is None:
                    break
                if field.name == "frames_zip":
                    chunks = []
                    total = 0
                    while True:
                        chunk = await field.read_chunk(1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > 256 * 1024 * 1024:
                            raise ValueError("프레임 데이터가 너무 큽니다 (최대 256MB).")
                        chunks.append(chunk)
                    zip_bytes = b"".join(chunks)
                elif field.name:
                    fields[field.name] = (await field.read(decode=True)).decode("utf-8", errors="replace").strip()

            if not zip_bytes:
                raise ValueError("인코딩할 프레임 ZIP이 누락되었습니다.")

            fmt = fields.get("format", "webp")
            fps = int(fields.get("fps", "24") or "24")
            quality = int(fields.get("quality", "82") or "82")
            stem = _safe_filename_stem(fields.get("name", "live2d"), "live2d")

            data, mime, ext = await asyncio.to_thread(
                service.encode_animation_from_zip,
                frames_zip_bytes=zip_bytes,
                fmt=fmt,
                fps=fps,
                quality=quality,
            )
            filename = f"{stem}.{ext}"
            return web.Response(
                body=data,
                content_type=mime,
                headers={
                    **headers,
                    "Content-Disposition": f"attachment; filename*=UTF-8''{urllib.parse.quote(filename)}",
                },
            )
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400, headers=headers)
        except RuntimeError as exc:
            return web.json_response({"error": str(exc)}, status=500, headers=headers)

    app.router.add_get("/api/lab/live2d/status", status_handler)
    app.router.add_get("/api/lab/live2d/assets", assets_handler)
    app.router.add_get("/api/lab/live2d/asset-file/{path:.+}", asset_file_handler)
    app.router.add_get("/api/lab/live2d/projects", projects_list_handler)
    app.router.add_get("/api/lab/live2d/projects/{project_id}", project_detail_handler)
    app.router.add_patch("/api/lab/live2d/projects/{project_id}/rig", project_rig_handler)
    app.router.add_delete("/api/lab/live2d/projects/{project_id}", project_delete_handler)
    app.router.add_get("/api/lab/live2d/projects/{project_id}/files/{subpath:.+}", project_file_handler)
    app.router.add_get("/api/lab/live2d/projects/{project_id}/psd", project_psd_handler)
    app.router.add_get("/api/lab/live2d/projects/{project_id}/parts-zip", project_parts_zip_handler)
    app.router.add_post("/api/lab/live2d/import-psd", import_psd_handler)
    app.router.add_post("/api/lab/live2d/decompose", decompose_handler)
    app.router.add_post("/api/lab/live2d/decompose/cancel", decompose_cancel_handler)
    app.router.add_post("/api/lab/live2d/export/animation", export_animation_handler)
    return service
