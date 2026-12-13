"""Image resolution parity utilities enforcing IMAGE_DPI and VLM pixel bounds."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium  # type: ignore[import-untyped]
from PIL import Image

from src.contracts.api_cache import compute_file_sha256
from src.contracts.constants import IMAGE_DPI, VLM_MAX_PIXELS, VLM_MIN_PIXELS

_FACTOR = 28


def valid_cached_png_dims(dest_path: Path) -> tuple[int, int] | None:
    """Return `(width, height)` if `dest_path` is a valid factor-28 PNG within pixel bounds."""
    if not dest_path.exists() or dest_path.stat().st_size <= 0:
        return None
    try:
        with Image.open(dest_path) as existing:
            existing.load()
            if (
                existing.width % _FACTOR == 0
                and existing.height % _FACTOR == 0
                and existing.width * existing.height <= VLM_MAX_PIXELS
            ):
                return existing.width, existing.height
    except Exception:  # noqa: BLE001
        return None
    return None


def smart_resize_for_vlm(
    img: Image.Image,
    *,
    min_pixels: int = VLM_MIN_PIXELS,
    max_pixels: int = VLM_MAX_PIXELS,
    factor: int = _FACTOR,
) -> Image.Image:
    """Resize RGB image to multiples of 28 strictly bounded within [min_pixels, max_pixels]."""
    rgb = img.convert("RGB")
    width, height = rgb.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")

    # Round initial dims to nearest multiple of factor
    w_bar = max(factor, round(width / factor) * factor)
    h_bar = max(factor, round(height / factor) * factor)
    pixels = w_bar * h_bar

    if pixels > max_pixels:
        beta = math.sqrt((height * width) / float(max_pixels))
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
        # Step down gently if rounding still leaves area slightly above max_pixels
        while w_bar * h_bar > max_pixels and (w_bar > factor or h_bar > factor):
            if w_bar >= h_bar and w_bar > factor:
                w_bar -= factor
            elif h_bar > factor:
                h_bar -= factor
            else:
                break
    elif pixels < min_pixels:
        beta = math.sqrt(float(min_pixels) / float(height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
        # Guard against extreme aspect ratio overshooting max_pixels on scale-up
        while w_bar * h_bar > max_pixels and (w_bar > factor or h_bar > factor):
            if w_bar >= h_bar and w_bar > factor:
                w_bar -= factor
            elif h_bar > factor:
                h_bar -= factor
            else:
                break

    if (w_bar, h_bar) == rgb.size:
        return rgb
    return rgb.resize((w_bar, h_bar), Image.Resampling.LANCZOS)


def render_pdf_pages(
    pdf_path: Path,
    output_dir: Path,
    *,
    dpi: int = IMAGE_DPI,
    max_pages: int | None = None,
    prefix: str = "",
) -> list[dict[str, Any]]:
    """Render PDF pages at locked `IMAGE_DPI=150`, bound pixels for Qwen2.5-VL, and save PNGs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[dict[str, Any]] = []
    scale = float(dpi) / 72.0
    stem = prefix or pdf_path.stem

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        total_pages = len(doc)
        limit = min(total_pages, max_pages) if max_pages is not None else total_pages
        for page_idx in range(limit):
            out_path = output_dir / f"{stem}_p{page_idx + 1:04d}.png"
            cached_dims = valid_cached_png_dims(out_path)
            if cached_dims is not None:
                rendered.append(
                    {
                        "page_num": page_idx + 1,
                        "image_path": out_path,
                        "image_sha256": compute_file_sha256(out_path),
                        "width": cached_dims[0],
                        "height": cached_dims[1],
                    }
                )
                continue

            page = doc[page_idx]
            try:
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil()
            finally:
                page.close()

            resized = smart_resize_for_vlm(pil_img)
            tmp_path = out_path.with_suffix(".png.tmp")
            resized.save(tmp_path, format="PNG", optimize=True)
            tmp_path.replace(out_path)
            rendered.append(
                {
                    "page_num": page_idx + 1,
                    "image_path": out_path,
                    "image_sha256": compute_file_sha256(out_path),
                    "width": resized.width,
                    "height": resized.height,
                }
            )
    finally:
        doc.close()

    return rendered
