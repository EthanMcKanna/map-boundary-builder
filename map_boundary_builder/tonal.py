"""Measure a neutral wash where colour alone cannot identify the object.

A candidate needs three independent observations. Two surfaces are visible
in the histogram, a narrow stroke follows the perimeter, and the brightness
step across it has the expected direction. Never accept a mask prediction
alone. Small regions of uncovered paper get a separate local reading, so
a word over a hole and a word over paint can have different outcomes.
"""

from __future__ import annotations

from pathlib import Path

import _boundary_native as native
import cv2
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon

from .model_extract import load_onnx_session

MODEL = Path(__file__).with_name("models") / "tonal_v1.onnx"


def features(rgb, paper, fill):
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    r, g, b = cv2.split(rgb)
    gray = y.astype(np.float32)
    value = gray if fill > paper else 255 - gray
    return np.stack(
        [
            (gray - paper) / (fill - paper) - 0.5,
            (value - 128) / 96,
            (r.astype(np.float32) - g) / 35,
            (b.astype(np.float32) - g) / 35,
        ]
    ).clip(-2, 2)


def _read(image, levels, limit, *, minimum=0):
    h, w = image.shape[:2]
    side = max(h, w)
    scale = min(limit, max(minimum, side)) / side
    if scale != 1:
        image = cv2.resize(
            image,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
    hh, ww = image.shape[:2]
    chip = cv2.copyMakeBorder(image, 0, (-hh) % 16, 0, (-ww) % 16, cv2.BORDER_REPLICATE)
    scores = load_onnx_session(MODEL).run(None, {"pixels": features(chip, *levels)[None]})[0]
    return scores[0, :, :hh, :ww], np.array([w / ww, h / hh])


def _coarse(gray, exposure):
    # Extreme intensities are more likely to be ink than either surface.
    # Downweight them before voting across the width of a small label.
    r = max(2, round(0.023 * min(gray.shape)))
    weight = np.clip(1.65 - abs(exposure - 0.5) * 1.3, 0.15, 1.0)
    lut = np.uint8(128 + 120 * weight * np.clip(2 * (exposure - 0.54), -1, 1))
    smooth = cv2.blur(cv2.LUT(gray, lut), (2 * r + 1,) * 2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * max(1, r // 4) + 1,) * 2)
    ink = cv2.morphologyEx(np.uint8(smooth > 128), cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)


def _surface(mask, scale):
    paths, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not paths:
        return None
    main = max(paths, key=cv2.contourArea)
    area = cv2.contourArea(main)
    if not 0.035 * mask.size < area < 0.85 * mask.size:
        return None
    # Independent objects must go through normal proposal selection.
    if any(path is not main and cv2.contourArea(path) > 0.05 * area for path in paths):
        return None
    p = cv2.approxPolyDP(main, 0.003 * min(mask.shape), True)
    if not 3 <= len(p) <= 340:
        return None
    shell = Polygon((p[:, 0] + 0.5) * scale - 0.5)
    if not shell.is_valid:
        shell = max(shapely.get_parts(shell.buffer(0)), key=lambda q: q.area, default=None)
    return shell if shell and not shell.is_empty else None


def _trace(source, prior, direction, *, second_pass=False):
    if prior is None:
        return None
    result = native.band(source, list(prior.exterior.coords), direction)
    if result is None:
        return None
    points, support, step = result
    # On a compressed thumbnail a line can be fainter than the surface
    # step it encloses. Require a second, independent estimate and tighter
    # agreement before accepting a partially visible stroke.
    faint = support < 0.70
    if step < 0.44 or faint and not (second_pass and support >= 0.31 and step > 0.66):
        return None
    fit = Polygon(points)
    if not fit.is_valid or fit.is_empty:
        return None
    common = prior.intersection(fit).area
    if common < (0.91 if faint else 0.84) * (prior.area + fit.area - common):
        return None
    return fit, support, step


def _shapes(layer, low, high, origin, scale):
    # A confident centre establishes existence. A lower threshold locates
    # the margins hidden by overprinted labels.
    candidates, _ = cv2.findContours(
        np.uint8(layer > low), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for path in candidates:
        if cv2.contourArea(path) < 0.00035 * layer.size:
            continue
        x, y, w, h = cv2.boundingRect(path)
        if high > low and layer[y : y + h, x : x + w].max() < high:
            continue
        line = cv2.approxPolyDP(path, 0.0025 * min(layer.shape), True)
        if not 3 <= len(line) <= 256:
            continue
        shape = Polygon((line[:, 0] + 0.5) * scale + origin - 0.5)
        if not shape.is_valid:
            shape = max(shapely.get_parts(shape.buffer(0)), key=lambda p: p.area, default=None)
        if shape is not None and not shape.is_empty:
            yield shape


def _colored_ring(chip, coordinates, width):
    # A navigation pin on a monochrome map can have the colour of
    # unpainted paper at its centre. Sample its rim, since a real gap
    # may itself contain a coloured station symbol or number shield.
    boundary = np.rint(coordinates).astype(np.int32)
    band = np.zeros(chip.shape[:2], np.uint8)
    cv2.polylines(band, [boundary], True, 1, max(2, round(0.07 * width)))
    return cv2.mean(np.uint8(np.ptp(chip, axis=2) > 31), band)[0] > 0.41


def _inside(image, levels, shell, scale, full):
    (_, void, _), ratio = full
    hints = _shapes(void, 0, 3.0, np.zeros(2), scale * ratio)
    holes, islands = [], []
    attempts = 0
    for hint in hints:
        if not 0.0023 * shell.area < hint.area < 0.38 * shell.area or not shell.contains(hint):
            continue
        # Evaluate the complete face before the local inspection. A word
        # can split one exclusion into several separate paper patches.
        attempts += 1
        if attempts > 10:
            return None
        x, y, u, v = np.array(hint.bounds) / np.tile(scale, 2)
        width = max(u - x, v - y)
        pad = 0.53 * width
        left, top = max(0, round(x - pad)), max(0, round(y - pad))
        chip = image[top : round(v + pad) + 1, left : round(u + pad) + 1]
        origin = np.array([left, top]) * scale
        if hint.area < 0.045 * shell.area and _colored_ring(
            chip, (shapely.get_coordinates(hint) - origin) / scale, width
        ):
            continue
        (_, gap, inn), s = _read(chip, levels, 144, minimum=112)
        candidates = [
            p
            for p in _shapes(gap, 0, 1.5, origin, s * scale)
            if shell.contains(p) and p.intersection(hint).area > 0.44 * max(p.area, hint.area)
        ]
        if not candidates:
            continue
        hole = max(candidates, key=lambda p: p.intersection(hint).area)
        if any(hole.intersects(a) for a in holes):
            continue
        holes.append(hole)
        for piece in _shapes(inn, -1.35, 1.35, origin, s * scale):
            if 0.008 * hole.area < piece.area < 0.68 * hole.area and hole.contains(piece):
                islands.append(piece)
    if not holes:
        return shell
    body = Polygon(shell.exterior, [h.exterior for h in holes])
    result = MultiPolygon([body, *islands]) if islands else body
    return result if result.is_valid else None


def detect(grid, allow_model):
    levels = native.tone_levels(grid.image)
    if levels is None or grid.source.shape[0] * grid.source.shape[1] > 12_000_000:
        return None
    paper, fill = levels
    direction = 1 if fill > paper else -1
    gray = cv2.cvtColor(grid.image, cv2.COLOR_RGB2GRAY)
    exposure = (np.arange(256) - paper) / (fill - paper)
    scale = np.array(grid.source.shape[1::-1]) / grid.image.shape[1::-1]
    if not MODEL.is_file() or (allow_model is not None and not allow_model()):
        return None
    prior = _surface(_coarse(gray, exposure), scale)
    found = _trace(grid.source, prior, direction)
    full = _read(grid.image, levels, 224)
    # A row of streets can have a stronger peak than the real line.
    # Where it detours across a corner of the region, confirm the trace
    # against a surface estimate that has seen the complete map.
    side = min(grid.source.shape[:2])
    drift = prior.exterior.hausdorff_distance(found[0].exterior) / side if found else 0.0
    if not found or found[1] < 0.9 or drift > 0.027:
        (surface, _, _), ratio = full
        estimate = _surface(np.uint8(surface > 0), scale * ratio)
        alt = _trace(grid.source, estimate, direction, second_pass=True)
        if alt:

            def score(trace):
                polygon, support, step = trace
                error = estimate.exterior.hausdorff_distance(polygon.exterior) / side
                return support + 0.3 * step - 2.5 * max(0, error - 0.016)

            if not found or score(alt) > score(found):
                found = alt
    if not found:
        return None
    shell, support, step = found
    shape = _inside(grid.image, levels, shell, scale, full)
    if shape is None:
        return None
    return shape, support, step, fill, cv2.LUT(gray, np.uint8(abs(exposure - 1) < 0.45))
