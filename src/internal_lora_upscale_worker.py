"""Subprocess worker for internal LoRA image upscaling using ComfyUI's spandrel/torch runtime.

Pure dimension helpers live in this module (stdlib only) so both ``src/.venv``
and ``data/comfy/.venv`` share a single implementation without dependency overlap.
Heavy dependencies (``PIL``, ``numpy``, ``torch``, ``spandrel``) are imported lazily.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
import urllib.request

DEFAULT_TARGET_MP = 1.0
MIN_TARGET_MP = 0.25
MAX_TARGET_MP = 4.0
DEFAULT_STRIDE = 16


def compute_target_dimensions(
    width: int,
    height: int,
    target_mp: float = DEFAULT_TARGET_MP,
    stride: int = DEFAULT_STRIDE,
) -> tuple[int, int]:
    """Return closest ``stride``-multiple ``(tw, th)`` preserving aspect ratio with area <= target."""
    if width <= 0 or height <= 0:
        raise ValueError(f"유효하지 않은 이미지 크기입니다: {width}x{height}")
    stride = max(1, int(stride))
    target_area = int(round(float(target_mp) * 1024 * 1024))
    aspect = width / height
    best: tuple[float, int, int] | None = None
    approx_w = math.sqrt(target_area * aspect)
    base_w = max(stride, int(round(approx_w / stride)) * stride)
    for dw in (-2 * stride, -stride, 0, stride, 2 * stride):
        tw = max(stride, base_w + dw)
        th_ideal = tw / aspect
        for th in (
            max(stride, math.floor(th_ideal / stride) * stride),
            max(stride, math.ceil(th_ideal / stride) * stride),
        ):
            area = tw * th
            if area > target_area or area < int(target_area * 0.94):
                continue
            ar_err = abs((tw / th) - aspect) / aspect
            area_err = abs(area - target_area) / target_area
            score = ar_err * 4.0 + area_err * 0.25
            if best is None or score < best[0]:
                best = (score, tw, th)
    if best is None:
        tw = max(stride, int(math.floor(math.sqrt(target_area * aspect) / stride)) * stride)
        th = max(stride, int(math.floor(math.sqrt(target_area / aspect) / stride)) * stride)
        return tw, th
    return best[1], best[2]


def needs_upscale(
    width: int,
    height: int,
    target_mp: float = DEFAULT_TARGET_MP,
    stride: int = DEFAULT_STRIDE,
) -> bool:
    """Return True only when upscaling strictly increases area toward ``target_mp``."""
    if width <= 0 or height <= 0:
        return False
    target_area = int(round(float(target_mp) * 1024 * 1024))
    if (width * height) >= int(target_area * 0.94):
        return False
    tw, th = compute_target_dimensions(width, height, target_mp, stride=stride)
    return (tw * th) > (width * height)


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _comfy_is_idle(comfy_urls: list[str]) -> bool:
    for base_url in comfy_urls:
        url = base_url.rstrip("/") + "/queue"
        try:
            with urllib.request.urlopen(url, timeout=2.0) as response:
                queue = json.loads(response.read().decode("utf-8"))
                if queue.get("queue_running") or queue.get("queue_pending"):
                    return False
        except Exception:
            # Unreachable ComfyUI instance does not block upscaling.
            continue
    return True


def _wait_for_comfy_idle(
    comfy_urls: list[str],
    quiet_seconds: float,
    done: int,
    total: int,
    filename: str,
) -> None:
    idle_since: float | None = None
    announced = False
    while True:
        if _comfy_is_idle(comfy_urls):
            now = time.monotonic()
            if idle_since is None:
                idle_since = now
            elif now - idle_since >= quiet_seconds:
                return
        else:
            if not announced:
                _emit({"event": "yielding", "done": done, "total": total, "filename": filename})
                announced = True
            idle_since = None
        time.sleep(1.0)


def _save_matching_format(im: Any, dst: Path) -> None:
    ext = dst.suffix.lower()
    if ext == ".png":
        im.save(dst, format="PNG", compress_level=3)
    elif ext == ".webp":
        im.save(dst, format="WEBP", lossless=True, quality=100)
    elif ext in {".jpg", ".jpeg"}:
        im.save(dst, format="JPEG", quality=98, subsampling=0)
    else:
        im.save(dst)


def _upscale_tiled(
    im: Any,
    model: Any,
    device: str,
    dtype: Any,
    tile: int = 512,
    overlap: int = 32,
) -> Any:
    import numpy as np
    from PIL import Image
    import torch

    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    _, _, height, width = ten.shape
    scale = int(getattr(model, "scale", 2) or 2)
    out = torch.zeros((1, 3, height * scale, width * scale), dtype=torch.float32)
    weight = torch.zeros((1, 1, height * scale, width * scale), dtype=torch.float32)
    step = max(1, tile - overlap)
    with torch.inference_mode():
        for y in range(0, height, step):
            y1 = min(y + tile, height)
            y0 = max(0, y1 - tile)
            for x in range(0, width, step):
                x1 = min(x + tile, width)
                x0 = max(0, x1 - tile)
                patch = ten[:, :, y0:y1, x0:x1].to(device=device, dtype=dtype)
                pred = model(patch).float().clamp(0, 1).cpu()
                out[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] += pred
                weight[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] += 1.0
    res = (out / weight).squeeze(0).permute(1, 2, 0).numpy()
    return Image.fromarray(np.clip(res * 255.0 + 0.5, 0, 255).astype(np.uint8))


def _upscale_image_file(
    path: Path,
    tw: int,
    th: int,
    model: Any,
    device: str,
    dtype: Any,
    tile: int,
    overlap: int,
) -> None:
    from PIL import Image

    ext = path.suffix.lower()
    with Image.open(path) as raw:
        has_alpha_source = ext in {".png", ".webp"} and (
            raw.mode in ("RGBA", "LA") or "transparency" in raw.info
        )
        alpha_channel = None
        if has_alpha_source:
            rgba = raw.convert("RGBA")
            alpha = rgba.getchannel("A")
            extrema = alpha.getextrema()
            if extrema and extrema[0] < 255:
                alpha_channel = alpha.copy()
                rgb = Image.new("RGB", rgba.size, (255, 255, 255))
                rgb.paste(rgba, mask=alpha)
            else:
                rgb = rgba.convert("RGB")
        else:
            rgb = raw.convert("RGB")

    up = _upscale_tiled(rgb, model, device=device, dtype=dtype, tile=tile, overlap=overlap)
    if up.width < tw or up.height < th:
        up = _upscale_tiled(up, model, device=device, dtype=dtype, tile=tile, overlap=overlap)
    final = up.resize((tw, th), Image.Resampling.LANCZOS)
    if alpha_channel is not None:
        alpha_resized = alpha_channel.resize((tw, th), Image.Resampling.LANCZOS)
        final = final.convert("RGBA")
        final.putalpha(alpha_resized)

    tmp_path = path.with_name(f".{path.stem}.upscale-{os.getpid()}.tmp{path.suffix}")
    try:
        _save_matching_format(final, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def run_manifest(manifest_path: Path) -> int:
    from PIL import Image

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_path = Path(manifest["model_path"])
    target_mp = float(manifest.get("target_mp", DEFAULT_TARGET_MP))
    stride = int(manifest.get("stride", DEFAULT_STRIDE))
    tile = int(manifest.get("tile", 512))
    overlap = int(manifest.get("overlap", 32))
    comfy_urls = [str(url) for url in manifest.get("comfy_urls", []) if url]
    quiet_seconds = float(manifest.get("quiet_seconds", 4.0))
    items = list(manifest.get("items", []))
    total = len(items)

    done = 0
    upscaled = 0
    skipped = 0
    failed = 0
    pending: list[tuple[Path, str, int, int, int, int]] = []

    for item in items:
        path = Path(item["path"])
        label = str(item.get("label") or item.get("filename") or path.name)
        try:
            with Image.open(path) as im:
                w, h = im.size
        except Exception as exc:
            done += 1
            failed += 1
            _emit(
                {
                    "event": "progress",
                    "done": done,
                    "total": total,
                    "filename": label,
                    "action": "failed",
                    "before": None,
                    "after": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        if not needs_upscale(w, h, target_mp, stride=stride):
            done += 1
            skipped += 1
            _emit(
                {
                    "event": "progress",
                    "done": done,
                    "total": total,
                    "filename": label,
                    "action": "skipped",
                    "before": [w, h],
                    "after": [w, h],
                    "error": "",
                }
            )
            continue

        tw, th = compute_target_dimensions(w, h, target_mp, stride=stride)
        pending.append((path, label, w, h, tw, th))

    if not pending:
        _emit({"event": "done", "total": total, "upscaled": upscaled, "skipped": skipped, "failed": failed})
        return 0

    import spandrel
    import torch

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    if device == "cuda" and comfy_urls and not _comfy_is_idle(comfy_urls):
        _wait_for_comfy_idle(comfy_urls, quiet_seconds, done, total, pending[0][1])

    model = spandrel.ModelLoader(device="cpu").load_from_file(str(model_path)).eval()
    if device == "cuda":
        if getattr(model, "supports_half", False):
            run_dtype = torch.float16
        elif getattr(model, "supports_bfloat16", False):
            run_dtype = torch.bfloat16
        else:
            run_dtype = torch.float32
        model = model.to(device="cuda", dtype=run_dtype)
    else:
        run_dtype = torch.float32

    _emit(
        {
            "event": "start",
            "total": total,
            "device": device,
            "dtype": str(run_dtype).replace("torch.", ""),
            "model": model_path.name,
        }
    )

    try:
        for path, label, w, h, tw, th in pending:
            if device == "cuda" and comfy_urls and not _comfy_is_idle(comfy_urls):
                model = model.to("cpu", dtype=torch.float32)
                torch.cuda.empty_cache()
                _wait_for_comfy_idle(comfy_urls, quiet_seconds, done, total, label)
                model = model.to(device="cuda", dtype=run_dtype)

            try:
                _upscale_image_file(path, tw, th, model, device, run_dtype, tile=tile, overlap=overlap)
                done += 1
                upscaled += 1
                _emit(
                    {
                        "event": "progress",
                        "done": done,
                        "total": total,
                        "filename": label,
                        "action": "upscaled",
                        "before": [w, h],
                        "after": [tw, th],
                        "error": "",
                    }
                )
            except Exception as exc:
                done += 1
                failed += 1
                _emit(
                    {
                        "event": "progress",
                        "done": done,
                        "total": total,
                        "filename": label,
                        "action": "failed",
                        "before": [w, h],
                        "after": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    finally:
        if device == "cuda":
            del model
            torch.cuda.empty_cache()

    _emit({"event": "done", "total": total, "upscaled": upscaled, "skipped": skipped, "failed": failed})
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Internal LoRA image upscaling worker.")
    parser.add_argument("--manifest", required=True, help="Path to UTF-8 JSON job manifest.")
    args = parser.parse_args()
    try:
        return run_manifest(Path(args.manifest))
    except Exception as exc:
        _emit({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
