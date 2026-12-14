"""Trace clear overlays directly and use the packaged model for ambiguous maps.

Explicit model settings always use the model path. LAB clustering
provides a final fallback for degenerate predictions.
"""

from __future__ import annotations

import json
import math
from importlib import resources
from pathlib import Path

import cv2
import numpy as np

from .extract import (
    DEFAULT_SIMPLIFY_PX,
    ExtractionHints,
    ExtractionResult,
    auto_fill_extraction_result,
    extraction_confidence,
    fill_binary_holes,
    keep_main_components,
    mask_to_geometry,
    resolve_extraction_hints,
)
from .overlay import bordered_fill, contrast_overlay, overlay_mask
from .zone_fill import printed_zone
from .model_extract import (
    ModelExtractionConfig,
    load_onnx_session,
    predict_mask_probabilities,
)

MODEL_STYLE = "model-mask"
DEFAULT_MODEL_FILENAME = "boundary_v1.onnx"
DEFAULT_MODEL_INPUT_SIZE = 384
DEFAULT_MODEL_THRESHOLD = 0.5

# The model result is discarded in favor of the auto-fill fallback when it
# looks degenerate: almost nothing selected, almost everything selected, a
# large uncertain band, or a mask that hugs the image border.
DEGENERATE_MIN_COVERAGE = 0.005
DEGENERATE_MAX_COVERAGE = 0.90
DEGENERATE_MAX_UNCERTAINTY = 0.35
DEGENERATE_MAX_BORDER_FRACTION = 0.60


def default_model_path() -> Path:
    return Path(str(resources.files("map_boundary_builder").joinpath("models", DEFAULT_MODEL_FILENAME)))


def load_model_config(
    model_path: str | Path,
    *,
    simplify_px: float = DEFAULT_SIMPLIFY_PX,
    threshold: float | None = None,
) -> ModelExtractionConfig:
    """Build the inference config from the model's JSON sidecar, if present."""
    production = {}
    input_size = DEFAULT_MODEL_INPUT_SIZE
    sidecar_threshold = DEFAULT_MODEL_THRESHOLD
    activation = "logits"
    sidecar = Path(str(model_path) + ".json")
    if sidecar.is_file():
        try:
            production = json.loads(sidecar.read_text(encoding="utf-8")).get("production", {})
        except (OSError, json.JSONDecodeError):
            production = {}
        input_size = int(production.get("input_width", input_size))
        sidecar_threshold = float(production.get("threshold", sidecar_threshold))
        activation = str(production.get("output_activation", activation))
    return ModelExtractionConfig(
        input_width=input_size,
        input_height=int(production.get("input_height", input_size)),
        threshold=float(threshold) if threshold is not None else sidecar_threshold,
        simplify_px=simplify_px,
        style=MODEL_STYLE,
        output_activation=activation,  # type: ignore[arg-type]
        input_channels=3,
    )


def _overlay_result(mask: np.ndarray | None, simplify_px: float, engine: str) -> ExtractionResult | None:
    if mask is None:
        return None
    try:
        geometry, count = mask_to_geometry(mask, simplify_px)
    except ValueError:
        return None
    return ExtractionResult(
        mask=mask,
        style="overlay",
        pixel_geometry=geometry,
        coverage_ratio=float(mask.mean()),
        contour_count=count,
        confidence=extraction_confidence(mask, "overlay", count),
        diagnostics={"segmentation_engine": engine},
    )


def bordered_extraction(rgb: np.ndarray, simplify_px: float) -> ExtractionResult | None:
    """Propose a compact bordered zone for independent regional road verification."""
    border = bordered_fill(rgb)
    if border is None:
        return None
    shortest = min(cv2.boundingRect(border.view(np.uint8))[2:])
    tolerance = min(simplify_px, max(1.5, shortest / 200))
    return _overlay_result(border, tolerance, "bordered")


def _tapped_zone(rgb, point, simplify_px):
    """Isolate a colored patch at a user-selected pixel, including interior gaps."""
    h, w = rgb.shape[:2]
    x, y = (round(value) for value in point)
    if not 0 <= x < w or not 0 <= y < h:
        return None
    short = min(h, w)
    radius = max(2, min(10, round(short / 160)))
    sample = rgb[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1]
    # Chroma is stable beneath gray basemap roads. In LAB space adjacent
    # zones of similar brightness can still be separated by hue.
    color = np.median(sample.reshape(-1, 3), axis=0).astype(np.uint8)
    if np.ptp(color) < 24:
        return None
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    target = cv2.cvtColor(color.reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0].astype(int)
    l, a, b = cv2.split(lab)
    spread = int(np.clip(.42 * np.hypot(target[1]-128, target[2]-128), 6, 19))
    delta_a = cv2.absdiff(a, int(target[1]))
    delta_b = cv2.absdiff(b, int(target[2]))
    chroma = cv2.magnitude(delta_a.astype(np.float32), delta_b.astype(np.float32))
    raw = ((chroma < spread) & (cv2.absdiff(l, int(target[0])) < 59)).astype(np.uint8)
    # Remove color fringes, bridge text and streets, then follow only the
    # connected area under the tap. Never jump to a distant same-color zone.
    core = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    joined = cv2.morphologyEx(core, cv2.MORPH_CLOSE, kernel)
    if not joined[y, x]:
        return None
    count = cv2.floodFill(joined, None, (x, y), 2, flags=4)[0]
    if count < max(180, .001*h*w) or count > .89*h*w:
        return None
    mask = (joined == 2).astype(np.uint8)
    if cv2.countNonZero(mask & raw) < .48*count:
        return None
    # Very small holes are commonly speckles from a label or route shield.
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for i, contour in enumerate(contours):
        if hierarchy[0, i, 3] >= 0 and cv2.contourArea(contour) < max(48, .001*count):
            cv2.drawContours(mask, contours, i, 1, -1)
    # For a complete printed zone, keep the cartographic trace if the
    # tap selected that same area. It reconstructs occluded edges better.
    printed = printed_zone(rgb)
    if printed is not None and printed[y, x]:
        overlap = np.count_nonzero(printed & mask)
        if overlap > .85 * np.count_nonzero(printed | mask):
            mask = printed
    return _overlay_result(mask.astype(bool), min(1.5, simplify_px), "tap-fill")


def segment_image(
    rgb: np.ndarray,
    *,
    model_path: str | Path | None = None,
    simplify_px: float = DEFAULT_SIMPLIFY_PX,
    threshold: float | None = None,
    hints: ExtractionHints | dict[str, object] | None = None,
) -> ExtractionResult:
    """Extract the service-area mask with an optional model or user hint.

    Raises ValueError when neither producer yields a usable boundary.
    """
    extraction_hints = resolve_extraction_hints(hints)
    automatic = (
        model_path is None and threshold is None
        and extraction_hints.seed_point is None and extraction_hints.target_rgb is None
    )
    if (model_path is None and threshold is None and extraction_hints.seed_point is not None
            and extraction_hints.target_rgb is None):
        guided = _tapped_zone(rgb, extraction_hints.seed_point, simplify_px)
        if guided is not None:
            return guided
    if automatic:
        mask = printed_zone(rgb)
        if mask is not None:
            tolerance = min(simplify_px, max(1.0, min(rgb.shape[:2]) / 500))
            result = _overlay_result(mask, tolerance, "zone-fill")
            if result is not None:
                return result
        mask = overlay_mask(rgb)
        if mask is None:
            mask = contrast_overlay(rgb)
        if mask is None:
            # Preserve small corners on compact outlined maps.
            tolerance = min(simplify_px, max(1.5, min(rgb.shape[:2]) / 250))
            result = _overlay_result(_isolated_outline(rgb), tolerance, "stroke")
        else:
            tolerance = min(simplify_px, max(1.5, min(rgb.shape[:2]) / 200))
            result = _overlay_result(mask, tolerance, "overlay")
        if result is not None:
            return result
    model_result = _model_segmentation(
        rgb,
        model_path=model_path,
        simplify_px=simplify_px,
        threshold=threshold,
        hints=extraction_hints,
    )
    if model_result is not None:
        return model_result
    if automatic:
        result = _overlay_result(_trace_outline(rgb, None), simplify_px, "outline")
        if result is not None:
            return result
    fallback = auto_fill_extraction_result(rgb, simplify_px=simplify_px, hints=extraction_hints)
    if fallback is not None:
        diagnostics = dict(fallback.diagnostics or {})
        diagnostics["segmentation_engine"] = "auto-fill-fallback"
        return ExtractionResult(
            mask=fallback.mask,
            style=fallback.style,
            pixel_geometry=fallback.pixel_geometry,
            coverage_ratio=fallback.coverage_ratio,
            contour_count=fallback.contour_count,
            confidence=fallback.confidence,
            extraction_profile=fallback.extraction_profile,
            diagnostics=diagnostics,
        )
    raise ValueError("No service-area polygon could be extracted")


def _model_segmentation(
    rgb: np.ndarray,
    *,
    model_path: str | Path | None,
    simplify_px: float,
    threshold: float | None,
    hints: ExtractionHints,
) -> ExtractionResult | None:
    path = Path(model_path) if model_path is not None else default_model_path()
    if not path.is_file():
        return None
    config = load_model_config(path, simplify_px=simplify_px, threshold=threshold)
    try:
        session = load_onnx_session(str(path))
        probabilities = predict_mask_probabilities(rgb, session, config=config)
    except Exception:
        return None
    raw_mask = probabilities >= config.threshold
    uncertainty_fraction = float(((probabilities >= 0.40) & (probabilities <= 0.60)).mean())
    diagnostics = {
        "segmentation_engine": "model",
        "model_path": path.name,
        "model_threshold": config.threshold,
        "model_input_size": config.input_width,
        "uncertainty_fraction": uncertainty_fraction,
        "probability_mean": float(probabilities.mean()),
    }
    # Degeneracy is judged on the raw model output: zone selection could trim
    # an everything-is-boundary prediction into something plausible-looking,
    # but such an output is untrustworthy and belongs to the fallback.
    degenerate = _degenerate_reason(raw_mask, uncertainty_fraction)
    if degenerate is not None:
        diagnostics["degenerate_reason"] = degenerate
        return None
    diagnostics["high_probability_fraction"] = float(
        np.count_nonzero(probabilities >= 0.95) / np.count_nonzero(raw_mask)
    )
    mask = select_primary_zone(raw_mask, rgb, probabilities, hints)
    mask = select_hinted_components(mask, rgb, hints)
    # Zone selection already enforces color consistency, so allow more
    # disconnected same-color islands than the legacy cap of three — real
    # service areas (Tesla Orlando, Miami) ship with four or more.
    if hints.seed_point is None and hints.target_rgb is None:
        mask = _trim_background(mask, rgb)
    mask = keep_main_components(mask, max_components=6)
    mask = fill_binary_holes(mask)
    if hints.seed_point is None and hints.target_rgb is None and diagnostics["high_probability_fraction"] < 0.5:
        mask = _recover_outline(mask, rgb)
    if (
        hints.seed_point is None and hints.target_rgb is None
        and model_path is None and threshold is None and diagnostics["high_probability_fraction"] < 0.80
    ):
        traced = _trace_outline(rgb, mask)
        if traced is not None:
            mask = traced
            diagnostics["outline_refined"] = True
    mask = refine_fill_components(mask, rgb)
    try:
        pixel_geometry, contour_count = mask_to_geometry(mask, simplify_px)
    except ValueError:
        return None
    confidence = min(
        extraction_confidence(mask, MODEL_STYLE, contour_count),
        max(0.0, 1.0 - uncertainty_fraction),
    )
    return ExtractionResult(
        mask=mask,
        style=MODEL_STYLE,
        pixel_geometry=pixel_geometry,
        coverage_ratio=float(mask.mean()),
        contour_count=contour_count,
        confidence=round(confidence, 3),
        diagnostics=diagnostics,
    )


def _bridge_stroke(stroke: np.ndarray, contour: np.ndarray) -> bool:
    """Close one short interruption between the two tips of a single stroke."""
    # A contour around an open line doubles back at its ends. Simplify
    # beyond the pen width so that these turns survive antialiasing.
    length = cv2.arcLength(contour, True)
    width = 2 * cv2.countNonZero(stroke) / length
    # Removing a solid UI panel can leave one squared-off tip. If only
    # one turn is visible, suppress that small spur and check both ends
    # again. Never simplify away extra tips on a branching road network.
    for scale in (1.6, 2.5):
        points = cv2.approxPolyDP(contour, max(2.5, width * scale), True)[:, 0].astype(float)
        if len(points) < 8:
            return False
        sides = np.roll(points, 1, axis=0) - points
        sides /= np.linalg.norm(sides, axis=1, keepdims=True)
        tips = points[(sides * -np.roll(sides, -1, axis=0)).sum(axis=1) > 0.88].astype(int)
        if len(tips) != 1:
            break
    if len(tips) != 2 or np.linalg.norm(tips[1] - tips[0]) > length * 0.025:
        return False
    cv2.line(stroke, tips[0], tips[1], 255, max(1, round(width)))
    return True


def _marker_windows(rgb):
    """Find small, saturated disks that can hide part of an outline."""
    h, w = rgb.shape[:2]
    vivid = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (0, 130, 115), (179, 255, 255))
    contours, _ = cv2.findContours(vivid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if not 4 <= radius <= .065 * min(h, w) or cv2.contourArea(contour) < .72 * np.pi * radius**2:
            continue
        r = round(radius * 1.5)
        x, y = round(x), round(y)
        if r + 3 < min(x, y, w - x, h - y):
            yield x, y, r


def _repair_occlusion(ink, x, y, r):
    # Require two thin strokes entering opposite sides of the marker.
    # A road junction, isolated pin or thick band is not enough.
    d = r + 3
    patch = ink[y - d:y + d + 1, x - d:x + d + 1]
    ring = np.zeros_like(patch)
    cv2.circle(ring, (d, d), r + 1, 255, 2)
    count, _, stats, centers = cv2.connectedComponentsWithStats(ring & patch)
    if count != 3 or np.linalg.norm(centers[1] - centers[2]) < 1.6 * r:
        return
    widths = stats[1:, cv2.CC_STAT_AREA] / 3
    if widths.max() > .75 * r or widths.max() > 2.5 * widths.min():
        return
    a, b = np.rint(centers[1:]).astype(int)
    cv2.circle(patch, (d, d), r, 0, -1)
    cv2.line(patch, a, b, 255, max(1, round(widths.mean())))


def _faint_street_network(gray: np.ndarray, core: np.ndarray) -> bool:
    """Verify faint local structure when a global road-tone test fails."""
    # A slow brightness ramp can overwhelm the road/ground contrast.
    # Look for long, narrow features relative to their local background.
    detail = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((11, 11), np.uint8))
    faint = cv2.inRange(detail, 5, 40) & core
    area = cv2.countNonZero(core)
    if area and cv2.countNonZero(faint) >= .22 * area:
        # Suppress compression noise when it connects adjacent streets.
        # The stronger strokes must still form a sparse, elongated network.
        faint = cv2.inRange(detail, 7, 40) & core
    if not area or not .025 * area < cv2.countNonZero(faint) < .22 * area:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(faint)
    _, _, widths, heights, counts = stats[1:].T
    # Isolated glyphs, JPEG blocks and broad shadows are not roads.
    long = np.maximum(widths, heights) >= max(30, .13 * min(gray.shape))
    narrow = counts < .25 * widths * heights
    network = long & narrow
    return counts[network].sum() >= .015 * area and (
        widths[network].sum() > .30 * gray.shape[1]
        and heights[network].sum() > .30 * gray.shape[0]
    )


def _panel_edge(labels: np.ndarray, component: int) -> bool:
    """Check whether a competing frame-sized stroke is confined to the bezel."""
    h, w = labels.shape
    # One JPEG block can extend beyond the panel on a small thumbnail.
    rim = max(8, round(min(h, w) * .02))
    interior = labels[rim:-rim, rim:-rim] == component
    if not np.any(interior):
        return True

    # A corner caption can attach to two adjacent straight edges. Never
    # discard a stroke that curves back into the middle of the map.
    horizontal = max(np.mean(edge == component) for edge in (labels[0], labels[-1]))
    vertical = max(np.mean(edge == component) for edge in (labels[:, 0], labels[:, -1]))
    if max(horizontal, vertical) < 1 or min(horizontal, vertical) < .85:
        return False
    x, y, width, height = cv2.boundingRect(interior.view(np.uint8))
    return (min(x + width, interior.shape[1] - x) < .13 * w
            and min(y + height, interior.shape[0] - y) < .13 * h)


def _isolated_outline(rgb: np.ndarray) -> np.ndarray | None:
    """Recover a thin, mostly continuous boundary on a muted street map."""
    h, w = rgb.shape[:2]
    if min(h, w) < 128 or max(h, w) > 3000:
        return None
    step = max(1, max(h, w) // 192)
    sample = rgb[::step, ::step]
    if np.mean(np.ptp(sample, axis=2) < 28) < 0.85:
        return None
    ground = int(np.median(sample))
    if 90 < ground < 165:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if ground < 128:
        gray = cv2.bitwise_not(gray)
        ground = 255 - ground
    # Compression can fragment the darkest part of the stroke. Stop
    # lowering contrast before ordinary pale roads dominate the mask.
    # Thin strokes on thumbnails have fewer fully covered pixels.
    contrasts = (100, 90, 80, 70, 60, 50) if min(h, w) < 480 else (100, 80, 60)
    markers = list(_marker_windows(rgb)) if np.any(np.ptp(sample, axis=2) > 80) else []
    for contrast in contrasts:
        ink = cv2.inRange(gray, 0, ground - contrast)
        if not min(h, w) < cv2.countNonZero(ink) < 0.14 * ink.size:
            continue
        # A solid control touching the rim otherwise becomes part of
        # the connected stroke. Strip broad blocks before tracing loops.
        block = max(15, 2 * (min(w, h) // 44) + 1)
        ink ^= cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((block, block), np.uint8))
        # A caption beside a pin can conceal one incoming stroke until
        # broad controls have been removed.
        for marker in markers:
            _repair_occlusion(ink, *marker)
        closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        # Keep the thin line separate from labels, pins and solid UI panels.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
        _, _, widths, heights, counts = stats[1:].T
        boxes = widths * heights
        candidates = np.flatnonzero(
            (boxes >= 0.10 * h * w)
            & (np.minimum(widths, heights) >= min(h, w) * 0.25)
            & (counts <= 0.09 * boxes)
        )
        # Consider screen borders only when a separate candidate exists.
        if len(candidates) > 1:
            for index in candidates[(widths[candidates] == w) | (heights[candidates] == h)]:
                if _panel_edge(labels, index + 1):
                    candidates = candidates[candidates != index]
        # Multiple large strokes may mean a multi-zone map. Let the
        # model interpret them instead of arbitrarily taking the largest.
        if len(candidates) != 1:
            continue
        index = candidates[0] + 1
        x, y, width, height, count = map(int, stats[index])
        box = width * height
        crop = np.s_[y:y + height, x:x + width]
        stroke = (labels[crop] == index).astype(np.uint8) * 255
        contours, _ = cv2.findContours(stroke, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = contours[0]
        if cv2.contourArea(contour) < 0.20 * box:
            if not _bridge_stroke(stroke, contour):
                continue
            contours, _ = cv2.findContours(stroke, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = contours[0]
        area = cv2.contourArea(contour)
        if not 0.30 * box < area < 0.89 * box:
            continue
        length = cv2.arcLength(contour, True)
        if area < 0.018 * length**2:
            continue
        if area > 0.965 * cv2.contourArea(cv2.convexHull(contour)):
            # Convex service polygons can have real corners. Smooth badges
            # and rectangular frames lack a sequence of distinct turns.
            corners = cv2.approxPolyDP(contour, max(2, .004 * length), True)
            if len(corners) < 5:
                continue
            if len(corners) > 14:
                # A nearly convex zone can still contain distinct notches.
                # Smooth badges have no appreciable inward corners.
                hull = cv2.convexHull(corners)
                if len(corners) > 32:
                    continue
                notches = [
                    point for point in corners[:, 0].astype(float)
                    if cv2.pointPolygonTest(hull, tuple(point), True) > .008 * length
                ]
                # Repairing a location pin adds short turns to a polygon.
                # Keep requiring a real notch away from the marker.
                repaired = len(corners) <= 18 and len(notches) == 1 and any(
                    abs(cv2.pointPolygonTest(contour, (cx - x, cy - y), True)) < radius
                    and np.linalg.norm(notches[0] - (cx - x, cy - y)) > 2 * radius
                    for cx, cy, radius in markers
                )
                if not repaired and (len(notches) < 2 or np.ptp(notches, axis=0).max() < .08 * length):
                    continue
        region = cv2.drawContours(np.zeros_like(stroke), [contour], 0, 255, -1)
        # Road webs and attached branches leave ink deep in the interior.
        pen_width = count / length
        inset = max(1, round(pen_width * 1.7))
        core = cv2.erode(region, np.ones((2 * inset + 1,) * 2, np.uint8), borderValue=0)
        if cv2.countNonZero(core & stroke) > 0.04 * count:
            continue
        # A real basemap has intermediate tones inside the outline.
        tones = cv2.inRange(gray[crop], ground - contrast + 1, ground - 15)
        if cv2.countNonZero(core & tones) < 0.01 * area:
            # A brighter fill can put every street above the outside
            # background threshold. Check texture relative to the fill.
            inside = gray[crop][core > 0]
            if not inside.size:
                continue
            if (
                np.count_nonzero(inside < np.median(inside) - 9) < .012 * area
                and not _faint_street_network(gray[crop], core)
            ):
                continue
        inset = round(pen_width * 0.42)
        mask = np.zeros((h, w), bool)
        mask[crop] = cv2.erode(region, np.ones((2 * inset + 1,) * 2, np.uint8), borderValue=0)
        return mask
    return None


def _stroke_candidates(rgb: np.ndarray, mask: np.ndarray | None):
    """Rank thin, uncommon ink colors using a thumbnail before scanning the full raster."""
    step = max(1, round(max(rgb.shape[:2]) / 256))
    sample = rgb[::step, ::step].astype(np.uint32)
    packed = (sample[:, :, 0] << 16) | (sample[:, :, 1] << 8) | sample[:, :, 2]
    colors, counts = np.unique(packed, return_counts=True)
    ids = np.flatnonzero((counts > packed.size * 0.0015) & (counts < packed.size * 0.042))
    band = None
    if mask is not None:
        band = cv2.morphologyEx(
            mask[::step, ::step].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((19, 19), np.uint8),
        )
    for index in ids[np.argsort(counts[ids])[::-1][:14]]:
        value = int(colors[index])
        ink = (packed == value).astype(np.uint8)
        if band is not None and cv2.countNonZero(ink & band) < 0.22 * counts[index]:
            continue
        if cv2.countNonZero(cv2.erode(ink, np.ones((3, 3), np.uint8))) > 0.25 * counts[index]:
            continue
        # Reject scattered labels, tiny symbols and nearly solid fills.
        spread = cv2.dilate(ink, np.ones((11, 11), np.uint8))
        if not 0.035 < cv2.countNonZero(spread) / spread.size < 0.55:
            continue
        yield (value >> 16, (value >> 8) & 255, value & 255)


def _stroke_masks(rgb: np.ndarray, mask: np.ndarray | None):
    for color in _stroke_candidates(rgb, mask):
        yield cv2.inRange(rgb, color, color), False
    if mask is None:
        return
    # Compression and antialiasing split a pen stroke across many RGB
    # values. Pool only rare, high-contrast ink on a light or dark map.
    sample = rgb[::4, ::4]
    low, high = sample.min(axis=2), sample.max(axis=2)
    if low.mean() < 132 and 0.001 < np.mean(low >= 165) < 0.06:
        yield cv2.inRange(rgb, (165, 165, 165), (255, 255, 255)), True
    if low.mean() > 150 and 0.001 < np.mean(high <= 112) < 0.06:
        yield cv2.inRange(rgb, (0, 0, 0), (112, 112, 112)), True


def _trace_outline(rgb: np.ndarray, mask: np.ndarray | None) -> np.ndarray | None:
    """Bridge dashed or obscured outlines only with evidence around the whole loop."""
    h, w = rgb.shape[:2]
    if min(h, w) < 240 or max(h, w) > 2400:
        return None
    for ink, pooled in _stroke_masks(rgb, mask):
        count = cv2.countNonZero(ink)
        if count < min(h, w) * 1.6:
            continue
        for radius in (3, 7, 16):
            kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
            expanded = cv2.dilate(ink, kernel)
            loops, _ = cv2.findContours(expanded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            loop = max(loops, key=cv2.contourArea)
            area = cv2.contourArea(loop)
            _, _, width, height = cv2.boundingRect(loop)
            if not 0.044 * h * w < area < 0.86 * h * w or min(width, height) < min(h, w) * 0.2:
                continue
            if not 0.24 < area / (width * height) < 0.91:
                continue
            body = cv2.drawContours(np.zeros_like(ink), [loop], 0, 255, -1)
            region = cv2.erode(body, kernel)
            contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if len(contours) != 1 or cv2.contourArea(contours[0]) < 0.04 * h * w:
                continue
            points = contours[0][:, 0]
            if not 1.1 < count / len(points) < 10:
                continue
            # Check both directions. Most of the ink must belong to this
            # outline, and the outline must follow the original ink.
            edge = cv2.morphologyEx(region, cv2.MORPH_GRADIENT, np.ones((21, 21), np.uint8))
            fraction = cv2.countNonZero(ink & edge) / count
            near = cv2.dilate(ink, np.ones((5, 5), np.uint8))
            support = np.mean(near[points[:, 1], points[:, 0]] > 0)
            if fraction < 0.54 or support < 0.62:
                continue
            # Shift the outer edge toward the center of the pen stroke.
            inset = round(0.45 * fraction * count / len(points))
            proposal = cv2.erode(region, np.ones((2 * inset + 1,) * 2, np.uint8)).astype(bool)
            if not proposal.any():
                continue
            if mask is not None:
                overlap = np.count_nonzero(proposal & mask) / np.count_nonzero(proposal | mask)
                if pooled or overlap < 0.45:
                    # A complete loop can recover a missing lobe of a weak
                    # prediction. Reject borders, round badges and road webs.
                    area = cv2.contourArea(contours[0])
                    solidity = area / cv2.contourArea(cv2.convexHull(contours[0]))
                    if (
                        overlap < 0.28 or fraction < 0.75 or support < 0.97
                        or not 0.55 < solidity < 0.95 or area < 0.07 * w * h
                        or np.any(points == 0) or np.any(points == [w - 1, h - 1])
                    ):
                        continue
                elif overlap < 0.60 and not (fraction > 0.8 and support > 0.9):
                    continue
            else:
                # With no model support, reject frames, circular viewports,
                # sprawling road networks, and loops closed by the image edge.
                area = cv2.contourArea(contours[0])
                border = ((points == 0) | (points == [w - 1, h - 1])).any(axis=1)
                if (
                    fraction < 0.90 or support < 0.90 or border.mean() > 0.10
                    or area < max(0.10 * h * w, 0.012 * len(points) ** 2)
                    or area > 0.86 * cv2.contourArea(cv2.convexHull(contours[0]))
                ):
                    continue
            return proposal
    return None


def _recover_outline(mask: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """On diffuse predictions, look for a continuous stroke along the edge."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(contours) != 1 or len(contours[0]) < 100:
        return mask
    points = contours[0][:, 0]
    colors = rgb[points[:, 1], points[:, 0]]
    values, counts = np.unique(colors, axis=0, return_counts=True)
    area = np.count_nonzero(mask)
    for i in np.argsort(counts)[::-1][:4]:
        if counts[i] < len(points) * 0.1:
            break
        color = values[i].astype(float)
        strokes = cv2.inRange(rgb, color, color)
        if cv2.countNonZero(strokes) > mask.size * 0.05:
            continue
        closed = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        loops, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for loop in loops:
            if not 0.65 * area < cv2.contourArea(loop) < 1.5 * area:
                continue
            proposal = cv2.drawContours(np.zeros_like(strokes), [loop], 0, 1, -1).astype(bool)
            if np.count_nonzero(proposal & mask) > 0.65 * np.count_nonzero(proposal | mask):
                return proposal
    return mask


def _trim_background(mask: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Discard distant predictions unsupported by a consistent overlay.

    A monochrome overlay and the underlying map can have identical chroma.
    Only trim when the interior is uniform and clearly separated from the
    background. Keep a margin around the fill for labels, strokes and roads.
    """
    h, w = mask.shape
    scale = min(1.0, 384 / max(w, h))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    region = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    image = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    sampled = region[::3, ::3].astype(bool)
    if sampled.all() or not sampled.any():
        return mask
    pixels = image[::3, ::3]
    inside = np.median(pixels[sampled], axis=0)
    outside = np.median(pixels[~sampled], axis=0)
    contrast = np.max(np.abs(inside - outside))
    if contrast < 16:
        return mask
    # Use the direction of the color change. Perpendicular variation
    # (e.g. light streets under a colored overlay) carries little evidence.
    direction = inside - outside
    axis = direction / (direction @ direction)
    projection = cv2.transform(image.astype(np.float32), axis.reshape(1, 3))
    support = (projection > outside @ axis + 0.5).astype(np.uint8) & region
    area = cv2.countNonZero(region)
    if cv2.countNonZero(support) < 0.72 * area:
        return mask
    # Isolated matching pixels (e.g. road shields) are weak evidence.
    support = cv2.morphologyEx(support, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    support = cv2.dilate(support, np.ones((23, 23), np.uint8))
    retained = cv2.countNonZero(support & region)
    if retained == area or retained < 0.80 * area:
        return mask
    return mask & cv2.resize(support, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


def _degenerate_reason(mask: np.ndarray, uncertainty_fraction: float) -> str | None:
    coverage = float(mask.mean())
    if coverage < DEGENERATE_MIN_COVERAGE:
        return "coverage_too_low"
    if coverage > DEGENERATE_MAX_COVERAGE:
        return "coverage_too_high"
    if uncertainty_fraction > DEGENERATE_MAX_UNCERTAINTY:
        return "uncertain_probabilities"
    if _border_fraction(mask) > DEGENERATE_MAX_BORDER_FRACTION:
        return "mask_hugs_border"
    return None


def _border_fraction(mask: np.ndarray) -> float:
    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    if border.size == 0:
        return 0.0
    return float(border.mean())


def select_hinted_components(
    mask: np.ndarray,
    rgb: np.ndarray,
    hints: ExtractionHints,
) -> np.ndarray:
    """Reduce a multi-component mask using optional seed/color guidance.

    Replaces the old five-channel model input: guidance now selects among
    predicted components instead of steering the network.
    """
    if hints.seed_point is None and hints.target_rgb is None:
        return mask
    count, labels = cv2.connectedComponents(mask.astype(np.uint8))
    if count <= 2:
        return mask
    if hints.seed_point is not None:
        x = int(np.clip(round(hints.seed_point[0]), 0, mask.shape[1] - 1))
        y = int(np.clip(round(hints.seed_point[1]), 0, mask.shape[0] - 1))
        label = int(labels[y, x])
        if label == 0:
            label = _nearest_component_label(labels, x, y)
        return labels == label
    target = np.asarray(hints.target_rgb, dtype=np.float64)
    # One pass per channel, independent of the number of islands.
    ids = labels.ravel()
    areas = np.bincount(ids, minlength=count)[1:]
    means = np.column_stack([
        np.bincount(ids, weights=channel.ravel(), minlength=count)[1:] / areas
        for channel in np.moveaxis(rgb, 2, 0)
    ])
    return labels == 1 + np.argmin(np.sum((means - target) ** 2, axis=1))


# Fill-contrast refinement. A component whose interior is clearly a fill
# (far from the ground just outside it) proves the map uses filled areas;
# any other component indistinguishable from its own surroundings is then
# plain basemap the model mistook for the target, and is dropped. Maps with
# no clear fill (outline-only boundaries) are left untouched.
FILL_CLEAR_MIN_DELTA_E = 25.0
FILL_BACKGROUND_MAX_DELTA_E = 6.0
FILL_RING_FRACTION = 0.006
FILL_MIN_SAMPLE_PIXELS = 50


def refine_fill_components(mask: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    mask_u8 = mask.astype(np.uint8)
    count, labels = cv2.connectedComponents(mask_u8)
    if count <= 2:
        return mask
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    radius = max(3, int(FILL_RING_FRACTION * max(mask.shape)))
    inner_kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    outer_kernel = np.ones((4 * radius + 1, 4 * radius + 1), np.uint8)
    outside = ~cv2.dilate(mask_u8, inner_kernel).astype(bool)
    stats: list[tuple[np.ndarray, float | None]] = []
    for label in range(1, count):
        component = labels == label
        component_u8 = component.astype(np.uint8)
        inner = cv2.erode(component_u8, inner_kernel).astype(bool)
        ring = cv2.dilate(component_u8, outer_kernel).astype(bool) & outside
        if inner.sum() < FILL_MIN_SAMPLE_PIXELS or ring.sum() < FILL_MIN_SAMPLE_PIXELS:
            stats.append((component, None))
            continue
        fill = np.median(lab[inner], axis=0)
        ground = np.median(lab[ring], axis=0)
        stats.append((component, float(np.linalg.norm(fill - ground))))
    contrasts = [delta for _component, delta in stats if delta is not None]
    if not contrasts or max(contrasts) < FILL_CLEAR_MIN_DELTA_E:
        return mask
    refined = np.zeros_like(mask)
    for component, delta in stats:
        if delta is not None and delta < FILL_BACKGROUND_MAX_DELTA_E:
            continue
        refined |= component
    if not refined.any():
        return mask
    return fill_binary_holes(refined)


ZONE_MERGE_MAX_AB_DISTANCE = 30.0
ZONE_MERGE_MAX_GRAY_CHROMA = 12.0
ZONE_MERGE_MAX_HUE_DEGREES = 40.0
ZONE_KMEANS_MAX_SAMPLES = 50_000
ZONE_MIN_COVERAGE_OF_MASK = 0.02
ZONE_MIN_OPENING_RETENTION = 0.5


def select_primary_zone(
    mask: np.ndarray,
    rgb: np.ndarray,
    probabilities: np.ndarray,
    hints: ExtractionHints,
) -> np.ndarray:
    """Reduce a multi-zone mask to its primary color-consistent zone.

    A screenshot can contain several differently-colored highlighted regions
    with different meanings (the target service area plus unrelated shaded
    districts), and they may touch, so connected components cannot separate
    them. The mask is clustered by LAB color into zones; the winning zone is
    the one containing the seed / matching the target color when hints are
    given, otherwise the most salient by model confidence, size, centrality,
    and border avoidance — a highlighted target is usually centered while
    background shading runs off the crop edges.
    """
    if not mask.any():
        return mask
    zones = _color_zones(mask, rgb)
    if len(zones) <= 1:
        return mask
    if hints.seed_point is not None:
        x = int(np.clip(round(hints.seed_point[0]), 0, mask.shape[1] - 1))
        y = int(np.clip(round(hints.seed_point[1]), 0, mask.shape[0] - 1))
        containing = [zone for zone in zones if zone[y, x]]
        winner = containing[0] if containing else None
    elif hints.target_rgb is not None:
        target = np.asarray(hints.target_rgb, dtype=np.float64)
        winner = min(zones, key=lambda zone: float(np.linalg.norm(rgb[zone].reshape(-1, 3).mean(axis=0) - target)))
    else:
        winner = max(zones, key=lambda zone: _zone_salience(zone, probabilities))
    if winner is None:
        return mask
    selected = _components_for_zone(mask, winner)
    if hints.seed_point is None and hints.target_rgb is None:
        # A cluster centered on a few saturated roads can absorb pale fill
        # over water. Check the actual excluded pixels before cutting it out.
        removed = mask & ~selected
        if removed.any():
            def median_color(region):
                indices = np.flatnonzero(region)[::max(1, np.count_nonzero(region) // 2048)]
                return np.median(rgb.reshape(-1, 3)[indices], axis=0)

            if np.max(np.abs(median_color(removed) - median_color(selected))) < 12:
                return mask
    return selected


def _components_for_zone(mask: np.ndarray, winner: np.ndarray) -> np.ndarray:
    """Map the winning color zone back onto whole mask components.

    Components mostly covered by the winner are kept intact (interior
    texture like roads and labels belongs to its zone even when its pixels
    cluster differently); components barely touching the winner are dropped
    (different-colored stray zones); components genuinely straddling two
    color zones — touching zones merged into one component — keep only
    their winner-colored pixels.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    overlap = np.bincount(labels[winner], minlength=count)
    area = stats[:, cv2.CC_STAT_AREA]
    # Classification by integer counts avoids one full-frame scan per
    # component. Zero is always the background, including after closing.
    whole = 5 * overlap >= 4 * area
    partial = 5 * overlap >= area
    whole[0] = partial[0] = False
    keep = whole[labels] | (partial[labels] & winner)
    if not keep.any():
        return mask
    return keep


def _color_zones(mask: np.ndarray, rgb: np.ndarray) -> list[np.ndarray]:
    """Split the mask into distinct-color zones, conservatively.

    Clustering runs on the chromatic (a, b) LAB plane only: a translucent
    overlay's lightness varies with the basemap underneath, but its hue
    direction is stable, while genuinely different zones (green vs orange)
    sit far apart chromatically. The split is accepted only when every
    candidate zone is spatially coherent — texture speckle inside one
    translucent fill interleaves and dissolves under morphological opening,
    whereas real zones survive it.
    """
    # Fit only the sampled mask pixels. Most images have one overlay and
    # never need a full-frame LAB conversion or assignment.
    pixels = np.flatnonzero(mask)
    step = pixels.size // ZONE_KMEANS_MAX_SAMPLES + 1 if pixels.size > ZONE_KMEANS_MAX_SAMPLES else 1
    sampled_rgb = rgb.reshape(-1, 3)[pixels[::step]]
    if len(sampled_rgb) < 8:
        return [mask]
    fit_samples = cv2.cvtColor(sampled_rgb[:, None, :], cv2.COLOR_RGB2LAB)[:, 0, 1:].astype(np.float32)
    fit_samples -= 128.0
    # Near-neutral regions do not have a stable hue. Leave faint overlays
    # intact when the only saturated pixels are a few labels or roads.
    if np.count_nonzero(np.sum(fit_samples ** 2, axis=1) > ZONE_MERGE_MAX_GRAY_CHROMA ** 2) < (
        ZONE_MIN_COVERAGE_OF_MASK * len(fit_samples)
    ):
        return [mask]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    # Seed the largest color group near its mean, then add the farthest
    # uncovered colors. Random k-means++ can split the same island differently
    # depending on which other maps a worker has already processed.
    center = fit_samples.mean(axis=0)
    distance = np.sum((fit_samples - center) ** 2, axis=1)
    assignment = np.zeros(len(fit_samples), np.int32)
    for index in (1, 2):
        farthest = fit_samples[distance.argmax()]
        candidate = np.sum((fit_samples - farthest) ** 2, axis=1)
        assignment[candidate < distance] = index
        np.minimum(distance, candidate, out=distance)
    if not assignment.any():
        return [mask]
    _compactness, _labels, centers = cv2.kmeans(
        fit_samples, 3, assignment, criteria, 1, cv2.KMEANS_USE_INITIAL_LABELS
    )

    # Merge centers that read as the same overlay color. A fill drawn over
    # dark basemap regions (water, unlit blocks) keeps its hue but loses
    # chroma, so same-hue centers merge regardless of chroma magnitude;
    # low-chroma (grayish) centers have no meaningful hue and merge together.
    def _same_overlay_color(first: np.ndarray, second: np.ndarray) -> bool:
        first_chroma = float(np.linalg.norm(first))
        second_chroma = float(np.linalg.norm(second))
        if first_chroma <= ZONE_MERGE_MAX_GRAY_CHROMA and second_chroma <= ZONE_MERGE_MAX_GRAY_CHROMA:
            return True
        if first_chroma <= ZONE_MERGE_MAX_GRAY_CHROMA or second_chroma <= ZONE_MERGE_MAX_GRAY_CHROMA:
            return float(np.linalg.norm(first - second)) <= ZONE_MERGE_MAX_AB_DISTANCE
        hue_difference = abs(
            (math.degrees(math.atan2(first[1], first[0]) - math.atan2(second[1], second[0])) + 180.0) % 360.0
            - 180.0
        )
        return hue_difference <= ZONE_MERGE_MAX_HUE_DEGREES

    merged: list[np.ndarray] = []
    for center in centers.astype(np.float64):
        for index, existing in enumerate(merged):
            if _same_overlay_color(center, existing):
                merged[index] = (existing + center) / 2.0
                break
        else:
            merged.append(center)
    if len(merged) <= 1:
        return [mask]

    # OpenCV LAB chroma has only 256² possible pairs. Classify that
    # fixed grid once instead of building a pixels × centers × 2 tensor.
    a, b = np.ogrid[-128:128, -128:128]
    distances = [(a - ca) ** 2 + (b - cb) ** 2 for ca, cb in merged]
    lookup = np.argmin(distances, axis=0).astype(np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    assignments = lookup[lab[:, :, 1], lab[:, :, 2]]
    zones = []
    minimum = max(64, int(ZONE_MIN_COVERAGE_OF_MASK * pixels.size))
    kernel = np.ones((5, 5), np.uint8)
    for index in range(len(merged)):
        zone = ((assignments == index) & mask).astype(np.uint8)
        area = cv2.countNonZero(zone)
        if area < minimum:
            continue
        opened = cv2.morphologyEx(zone, cv2.MORPH_OPEN, kernel)
        retention = cv2.countNonZero(opened) / area
        if retention < ZONE_MIN_OPENING_RETENTION:
            # Interleaved speckle (roads, labels, texture inside another
            # zone's fill) is not a zone candidate; its pixels stay with
            # whatever component they sit in via the majority mapping.
            continue
        zone = cv2.morphologyEx(zone, cv2.MORPH_CLOSE, kernel).astype(bool)
        zones.append(zone & mask)
    if len(zones) <= 1:
        return [mask]
    return zones


def _zone_salience(zone: np.ndarray, probabilities: np.ndarray) -> float:
    area = int(zone.sum())
    if area == 0:
        return 0.0
    height, width = zone.shape
    ys, xs = np.nonzero(zone)
    center_y, center_x = (height - 1) / 2.0, (width - 1) / 2.0
    center_norm = float(np.hypot(center_x, center_y))
    border = float(
        zone[0, :].sum() + zone[-1, :].sum() + zone[:, 0].sum() + zone[:, -1].sum()
    ) / max(1.0, 2.0 * (height + width))
    centroid_distance = float(np.hypot(xs.mean() - center_x, ys.mean() - center_y)) / max(1.0, center_norm)
    mean_probability = float(probabilities[zone].mean())
    return (
        mean_probability
        * float(np.sqrt(area))
        * (1.0 - min(0.8, 3.0 * border))
        * (1.0 - 0.5 * centroid_distance)
    )


def _nearest_component_label(labels: np.ndarray, x: int, y: int) -> int:
    ys, xs = np.nonzero(labels)
    squared = (xs - x) ** 2 + (ys - y) ** 2
    nearest = squared == squared.min()
    return int(labels[ys[nearest], xs[nearest]].min())
