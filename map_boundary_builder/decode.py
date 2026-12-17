"""One in-memory decode for every stage, in native image coordinates."""

from __future__ import annotations

import gzip
from io import BytesIO
from math import ceil, isfinite
from pathlib import Path

import _boundary_native as native
import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import _boundary_png as png
except ImportError:
    png = None

try:
    import _boundary_svg as artwork
except ImportError:
    artwork = None

from .extract import pil_image_to_rgb_array
from .image_io import capped_svg_output_size, svg_intrinsic_size
from .runtime_config import PROPOSAL_THREADS


def _size(w, h):
    if not (isfinite(w * h) and 0 < w <= 65536 and 0 < h <= 65536 and w * h <= 64_000_000):
        raise ValueError("Image exceeds 64 megapixels or has invalid dimensions")


def validate_rgb(rgb: np.ndarray) -> None:
    """Check cached pixels against the same limits as a fresh decode."""
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or not rgb.flags.c_contiguous
    ):
        raise ValueError("Invalid prepared RGB image")
    _size(rgb.shape[1], rgb.shape[0])


def decode_svg(path, limit, *, read_text=False):
    if path.suffix.lower() == ".svgz":
        with gzip.open(path) as f:
            data = f.read(64 * 1024**2 + 1)
    else:
        data = path.read_bytes()
    if len(data) > 64 * 1024**2:
        raise ValueError("SVG is too large to render")
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise ValueError("SVG document types and entities are unsupported")
    size = svg_intrinsic_size(data)
    if not size or not all(isfinite(v) and v > 0 for v in size):
        raise ValueError("SVG needs a finite viewBox or dimensions")
    width, height = capped_svg_output_size(data, max_dimension=limit) or tuple(map(ceil, size))
    _size(width, height)
    if artwork and len(data) > 128 * 1024 and b"<text" not in data:
        rgb = artwork.render(data, width, height, PROPOSAL_THREADS > 1)
        if rgb is not None:
            return rgb, ()
    try:
        import resvg_py

        def render(document):
            png_data = resvg_py.svg_to_bytes(
                svg_string=document.decode("utf-8", "replace"),
                skip_system_fonts=b"<text" not in data,
                background="#fff",
                width=width,
                height=height,
            )
            return decode_raster(png_data)

        image = render(data)
    except (ImportError, ValueError, RuntimeError):
        import cairosvg

        pixels = cairosvg.svg2png(
            bytestring=data, background_color="white", output_width=width, output_height=height
        )
        return decode_raster(pixels), ()
    if read_text and b"<text" in data:
        from .vector_text import visible_labels

        return image, visible_labels(data, image, render)
    return image, ()


def decode(path: Path, *, svg_limit: int | None):
    if svg_limit is not None:
        return decode_svg(path, svg_limit)[0]
    return decode_raster(path)


def decode_raster(source: bytes | Path) -> np.ndarray:
    """Return contiguous RGB in the user-visible orientation."""
    stream = BytesIO(source) if isinstance(source, bytes) else source
    with Image.open(stream) as im:
        _size(*im.size)
        if (
            png
            and im.format == "PNG"
            and im.mode in ("RGB", "RGBA")
            and 350_000 <= im.width * im.height <= 8_000_000
            and (isinstance(source, bytes) or source.stat().st_size <= 32 * 1024**2)
        ):
            data = source if isinstance(source, bytes) else source.read_bytes()
            frame = png.decode(data)
            if frame is not None:
                return frame
        # PNG orientation can follow the pixels. Pillow may already have
        # loaded them during getexif, so never start a second PNG decoder.
        if im.getexif().get(274, 1) != 1:
            return pil_image_to_rgb_array(ImageOps.exif_transpose(im))
        if im.format == "PNG":
            if im.mode == "RGB" and "transparency" not in im.info:
                return np.asarray(im)
            if im.mode == "RGBA":
                return native.rgb(np.asarray(im), bgr=False)
            return pil_image_to_rgb_array(im)
        if im.format in {"JPEG", "WEBP", "BMP"} and im.mode not in {"CMYK", "I", "I;16"}:
            if isinstance(source, bytes):
                pixels = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_UNCHANGED)
            else:
                pixels = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
            if pixels is not None and pixels.dtype == np.uint8:
                return native.rgb(pixels)
        return pil_image_to_rgb_array(im)
