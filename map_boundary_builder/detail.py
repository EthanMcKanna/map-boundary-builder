"""Recover small features where resampling blends type, linework and paint."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import _boundary_native as native
import cv2
import numpy as np
import shapely

from .coating import stroke_envelope
from .model_extract import load_onnx_session
from .proposals import _refine_outline, vectorize

MODEL = Path(__file__).with_name("models") / "detail_v1.onnx"
DISTRICTS = MODEL.with_name("districts_v1.onnx")


def district_lines(image):
    """Estimate printed dividers between neighbouring districts."""
    if not DISTRICTS.is_file():
        return None
    h, w = image.shape[:2]
    padded = cv2.copyMakeBorder(image, 0, -h % 8, 0, -w % 8, cv2.BORDER_REPLICATE)
    tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
    scores = load_onnx_session(DISTRICTS).run(None, {"rgb": tensor})[0]
    return np.ascontiguousarray(scores[0, 0, :h, :w])


def _survey(image, candidates):
    """Check for one tint split into pieces by the base map or by text."""
    first = candidates[0].diagnostics
    if first["method"] not in {"stroke", "fill"}:
        return None
    for candidate in candidates:
        info = candidate.diagnostics
        if (
            info["edge_support"] >= 0.64
            or info["method"] != first["method"]
            or max(abs(a - b) for a, b in zip(info["color"], first["color"])) > 14
            or info.get("outline_support")
        ):
            return None
    contour = stroke_envelope(image)
    if contour is not None:
        return contour
    if first["method"] == "stroke":
        return None
    hull = cv2.convexHull(
        cv2.findNonZero(np.uint8(np.logical_or.reduce([c.mask for c in candidates])))
    )
    return cv2.fillConvexPoly(np.zeros(image.shape[:2], np.uint8), hull, 1)


def refine(grid, result, simplify_px, allow_model):
    """The proposal decides which object to trace. Only refine its mask."""
    info = result.diagnostics or {}
    if (
        info.get("method") not in ("fill", "bordered", "model", "blocks", "stroke")
        or grid.image.shape != grid.source.shape
        or not 120 <= min(grid.image.shape[:2]) <= 384
        or not MODEL.is_file()
    ):
        return result
    # A regular grid of parcels gives direct evidence for the bare
    # blocks within a cutout. A continuous coating model need not apply.
    if info.get("block_support", 0) > 0.95 and info["density"] < 0.92:
        return result
    x, y, right, bottom = grid.window
    if result.alternatives:
        if grid.image.shape[:2] != result.mask.shape:
            return result
        prior = _survey(grid.image, (result, *result.alternatives))
        if prior is None:
            return result
    else:
        if info["method"] == "stroke":
            return result
        prior = np.ascontiguousarray(result.mask[y:bottom, x:right].view(np.uint8))
    tensor = native.detail_input(grid.image, prior)
    if tensor is None or (allow_model and not allow_model()):
        return result
    logits = load_onnx_session(MODEL).run(None, {"pixels": tensor})[0][0]
    pixels = native.detail_mask(prior, logits[0], tensor, logits[1])
    if pixels is None or np.array_equal(prior, pixels):
        return result
    try:
        geometry = vectorize(pixels, min(simplify_px, 0.5))
    except ValueError:
        return result
    mask, geometry = grid.expand(pixels, geometry)
    mask, geometry, support = _refine_outline(grid, mask, geometry, allow_tonal=True)
    if result.alternatives:
        if not support or support < 0.90:
            return result
        # Verify a continuous outline in the original image and require
        # every proposed object to be inside that same connected shell.
        main = max(shapely.get_parts(geometry), key=lambda part: part.area)
        if any(
            main.intersection(c.pixel_geometry).area < 0.85 * c.pixel_geometry.area
            for c in (result, *result.alternatives)
        ):
            return result
    # Resampling can move a high-contrast line towards the middle of a
    # colour transition. If both traces are solid, trust the one whose
    # perimeter has stronger support in the source pixels.
    direct = result.pixel_geometry
    if (
        info.get("outline_support", 0) >= max(0.80, support or 0)
        and direct.geom_type == geometry.geom_type == "Polygon"
        and not direct.interiors
        and not geometry.interiors
    ):
        return result
    common = cv2.countNonZero(cv2.bitwise_and(prior, pixels))
    union = cv2.countNonZero(cv2.bitwise_or(prior, pixels))
    changes = dict(info, detail_refined=True)
    changes.pop("outline_support", None)
    if support:
        changes["outline_support"] = support
    count = int(shapely.get_num_geometries(geometry))
    if count == 1:
        changes.pop("estimated_islands", None)
    return replace(
        result,
        mask=mask,
        pixel_geometry=geometry,
        alternatives=(),
        coverage_ratio=cv2.countNonZero(mask.view(np.uint8)) / mask.size,
        contour_count=count,
        diagnostics=changes,
        confidence=min(result.confidence, round(common / union, 4)),
    )
