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
from .proposals import _rasterize, _refine_outline, vectorize
from .resample import area_resize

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


def _interrupted_fill(image, result):
    # Two overlapping readings can be different substrates under one
    # wash. Separate, adjacent, or individually outlined regions must
    # still go through the picker.
    if len(result.alternatives) > 1 or image.shape[:2] != result.mask.shape:
        return None
    candidates = (result, *result.alternatives)
    if any(
        c.diagnostics["method"] != "fill" or c.diagnostics.get("outline_support")
        for c in candidates
    ):
        return None
    mask = result.mask.view(np.uint8)
    if result.alternatives:
        other = result.alternatives[0].mask.view(np.uint8)
        common = cv2.countNonZero(mask & other)
        if common < 0.24 * min(cv2.countNonZero(mask), cv2.countNonZero(other)):
            return None
        mask = mask | other
    contour = cv2.convexHull(cv2.findNonZero(mask))
    if contour is None:
        return None
    # The hull is only a prior for the reader. It is never exported.
    hull = cv2.fillConvexPoly(np.zeros_like(mask), contour, 1)
    return hull if native.shared_tint(image, hull) else None


def _read(prior, tensor):
    logits = load_onnx_session(MODEL).run(None, {"pixels": tensor})[0][0]
    return native.detail_mask(prior, logits[0], tensor, logits[1])


def _measure(grid, prior, allow_model):
    tensor = native.detail_input(grid.image, prior)
    if tensor is None or (allow_model and not allow_model()):
        return None
    return _read(prior, tensor)


def _crossing_paint(grid, prior, allow_model):
    """Recheck narrow protrusions when road ink resembles the overlay."""
    h, w = grid.image.shape[:2]
    if prior.shape != (h, w):
        prior = cv2.resize(prior, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
    width = 2 * round(0.012 * min(w, h)) + 1
    opened = cv2.morphologyEx(prior, cv2.MORPH_OPEN, np.ones((width, width), np.uint8))
    thin = prior - opened
    fraction = cv2.countNonZero(thin) / max(1, cv2.countNonZero(prior))
    if not 0.003 <= fraction <= 0.07:
        return None
    # A coloured road can cross a gap, or carry paint all the way to
    # the edge of the screenshot. Look for the same excess of pigment
    # on the narrow extensions and well outside the painted region.
    scale = 256 / min(w, h)
    size = round(w * scale), round(h * scale)

    def reduce(mask):
        return area_resize(mask * 255, size) >= 128

    core = reduce(opened).view(np.uint8)
    tensor = native.detail_input(area_resize(grid.image, size), core)
    if tensor is None:
        return None
    fields = tensor[0, :, : size[1], : size[0]]
    stronger = (fields[3] > 0.65) & (fields[5] < 1.3)
    for region, minimum in (
        (reduce(thin), 0.10),
        (~reduce(cv2.dilate(prior, np.ones((width, width), np.uint8))), 0.004),
    ):
        if not region.any() or stronger[region].mean() < minimum:
            return None
    if allow_model and not allow_model():
        return None
    corrected = _read(core, tensor)
    if corrected is None:
        return None
    # The opening is only a conditioning mask. Preserve the original
    # resolution and every unchallenged section of the boundary.
    corrected = cv2.resize(corrected, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
    span = 2 * width + 1
    nearby = cv2.dilate(thin, np.ones((span, span), np.uint8))
    # This pass can withdraw support for a road. It must never extend
    # paint across an already observed gap.
    revised = np.where(nearby, corrected & prior, prior)
    return _trim_crossing(prior, revised)


def _trim_crossing(prior, revised):
    # A road correction must reach an observed edge. A mark surrounded
    # by intact paint (a letter, badge or map pin) cannot open a new gap.
    count, gaps = cv2.connectedComponents(1 - revised, connectivity=4)
    observed = np.zeros(count, np.uint8)
    observed[gaps[prior == 0]] = 1
    revised = 1 - observed[gaps]
    # Cutting a road at the boundary can leave a detached tip. A second
    # scale cannot establish a new island. Every surviving component
    # must carry the bulk of one of the original connected regions.
    count, parts = cv2.connectedComponents(revised)
    if count > 1:
        originals, old = cv2.connectedComponents(prior)
        if count > 24 or originals > 24:
            return None
        mass = np.bincount(old.ravel())
        joint = np.bincount((parts * originals + old).ravel(), minlength=count * originals)
        overlap = joint.reshape(count, originals)[:, 1:]
        # Keep both lobes of a genuine narrow corridor. Refuse an edit
        # that would throw away a substantial part of either region.
        if np.any((mass[1:] > 0.01 * prior.size) & (overlap[1:].max(axis=0) < 0.90 * mass[1:])):
            return None
        keep = np.any(2 * overlap > mass[1:], axis=1)
        keep[0] = False
        revised = keep[parts].view(np.uint8)
    return (prior, revised) if cv2.countNonZero(revised) else None


def _bridge_dot(grid, result):
    """Separate a location dot from a similarly coloured service area.

    Require a uniform disk, a contrasting collar and two sides of the
    same edge entering the symbol. Never bridge across a real opening.
    """
    info = result.diagnostics or {}
    if (
        info.get("method") != "fill"
        or result.alternatives
        or info.get("color") is None
        or shapely.get_num_geometries(result.pixel_geometry) != 2
    ):
        return result
    body, piece = sorted(shapely.get_parts(result.pixel_geometry), key=lambda p: -p.area)
    x, y = grid.window[:2]
    image = grid.source
    a, b, c, d = piece.bounds
    span = max(c - a, d - b)
    if (
        piece.interiors
        or piece.area > 0.025 * body.area
        or not 6 <= span <= min(280, 0.14 * min(image.shape[:2]))
        or piece.area < 0.19 * span**2
        or piece.distance(body.exterior) > 0.6 * span
    ):
        return result
    left, top = max(0, int(a - x - span)), max(0, int(b - y - span))
    chip = image[top : int(d - y + span + 1), left : int(c - x + span + 1)]
    offset = np.array([x + left, y + top])
    points = np.int32(np.rint(shapely.get_coordinates(piece.exterior) - offset))
    area = cv2.fillPoly(np.zeros(chip.shape[:2], np.uint8), [points], 1)
    if not cv2.countNonZero(area):
        return result
    tone = np.median(chip[area != 0], axis=0)
    paint = np.asarray(info["color"], dtype=float)
    if np.ptp(tone) < 78 or np.max(abs(tone - paint)) < 36:
        return result
    matching = cv2.inRange(chip, tone - 36, tone + 36)
    contours = cv2.findContours(matching, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return result
    face = max(contours, key=cv2.contourArea)
    center, radius = cv2.minEnclosingCircle(face)
    if not 3 <= radius <= span or cv2.contourArea(face) < 0.74 * np.pi * radius**2:
        return result
    angles = np.arange(48) * (np.pi / 24)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    distances = radius * np.arange(0.55, 1.9, 0.1)
    rays = np.float32(center + directions[:, None] * distances[None, :, None])
    samples = cv2.remap(chip, rays, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    collar = samples[:, 5:10]
    level = collar.mean(axis=2)
    rim = (np.ptp(collar, axis=2) < 76) & ((level > 164) | (level < 64))
    matches = np.max(abs(samples[:, 11:] - paint), axis=2) < 40
    if (
        np.max(abs(samples[:, :2] - tone), axis=2).mean() > 22
        or np.mean(rim.any(axis=1)) < 0.85
        or not 0.26 <= np.mean(matches.any(axis=1)) <= 0.74
    ):
        return result
    # Keep every vertex outside the collar. A single open path gives
    # exactly two contacts. Closing it interpolates the covered chord.
    point = shapely.Point(offset + center)
    disk = point.buffer(radius * 1.85)
    if not disk.contains(piece) or any(disk.intersects(r) for r in body.interiors):
        return result
    path = shapely.line_merge(body.exterior.difference(disk))
    if path.geom_type != "LineString" or path.is_closed or len(path.coords) < 3:
        return result
    revised = shapely.Polygon(path, body.interiors)
    if not revised.is_valid or revised.exterior.distance(point) > 0.7 * radius:
        return result
    mask = _rasterize([revised], result.mask.shape)
    return replace(
        result,
        mask=mask,
        pixel_geometry=revised,
        contour_count=1,
        coverage_ratio=cv2.countNonZero(mask.view(np.uint8)) / mask.size,
        diagnostics=dict(info, marker_bridged=True, grouped=False),
    )


def refine(grid, result, simplify_px, allow_model):
    return _bridge_dot(grid, _refine(grid, result, simplify_px, allow_model))


def _refine(grid, result, simplify_px, allow_model):
    """The proposal decides which object to trace. Only refine its mask."""
    info = result.diagnostics or {}
    if (
        info.get("method") not in ("fill", "bordered", "model", "blocks", "stroke")
        or min(grid.image.shape[:2]) < 120
        or not MODEL.is_file()
    ):
        return result
    # A regular grid of parcels gives direct evidence for the bare
    # blocks within a cutout. A continuous coating model need not apply.
    if info.get("block_support", 0) > 0.95 and info["density"] < 0.92:
        return result
    x, y, right, bottom = grid.window
    interrupted = False
    large = min(grid.image.shape[:2]) > 384
    if large:
        if (
            info["method"] != "fill"
            or result.alternatives
            or info.get("outline_support")
            or info["interior_texture"] < 0.1
            or max(info["color"]) - min(info["color"]) < 24
        ):
            return result
        repair = _crossing_paint(grid, result.mask[y:bottom, x:right].view(np.uint8), allow_model)
        if repair is None:
            return result
        prior, pixels = repair
    elif grid.image.shape != grid.source.shape:
        return result
    elif result.alternatives:
        if grid.image.shape[:2] != result.mask.shape:
            return result
        prior = _survey(grid.image, (result, *result.alternatives))
        if prior is None:
            prior = _interrupted_fill(grid.image, result)
            if prior is None:
                return result
            interrupted = True
    else:
        if info["method"] == "stroke":
            return result
        prior = np.ascontiguousarray(result.mask[y:bottom, x:right].view(np.uint8))
    if not large:
        pixels = _measure(grid, prior, allow_model)
    if pixels is None and not result.alternatives and info["method"] == "fill":
        prior = _interrupted_fill(grid.image, result)
        if prior is None:
            return result
        interrupted = True
        pixels = _measure(grid, prior, allow_model)
    if pixels is None or np.array_equal(prior, pixels):
        return result
    try:
        geometry = vectorize(pixels, min(simplify_px, 0.5))
    except ValueError:
        return result
    mask, geometry = grid.expand(pixels, geometry)
    mask, geometry, support = _refine_outline(grid, mask, geometry, allow_tonal=True)
    if result.alternatives or interrupted:
        if not interrupted and (not support or support < 0.90):
            return result
        # Both the continuous outline and shared tint checks require
        # every proposed object to be inside one connected shell.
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
    if large:
        changes["crossing_paint"] = True
    if interrupted:
        changes["shared_tint"] = True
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
