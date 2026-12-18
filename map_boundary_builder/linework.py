"""Check an uncertain foreground mask against a separately measured outline.

A thin dashed border often crosses much stronger roads. The region reader
can stop at the road, or trace a block of the street grid as an exclusion.
Measure ink along both paths before changing an existing single choice.
"""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .model_extract import load_onnx_session
from .proposals import vectorize
from .resample import area_resize

MODEL = Path(__file__).with_name("models") / "linework_v1.onnx"


def features(rgb):
    """Keep narrow low-contrast lines visible beside high-contrast labels."""
    pixels = np.float32(rgb)
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    red = pixels[:, :, 0] - pixels[:, :, 1]
    blue = pixels[:, :, 2] - pixels[:, :, 1]

    def contrast(x, size):
        kernel = (size, size)
        mean = cv2.blur(x, kernel)
        variance = cv2.blur(x * x, kernel) - mean * mean
        return (x - mean) / np.sqrt(np.maximum(variance, 0) + 4)

    return np.stack(
        [
            (gray - 128) / 78,
            red / 43,
            blue / 43,
            contrast(gray, 7),
            contrast(gray, 19),
            contrast(red, 9),
            contrast(blue, 9),
            (gray - cv2.blur(gray, (5, 5))) / 16,
        ]
    ).clip(-3, 3)


def read_lines(source, model):
    h, w = source.shape[:2]
    scale = min(192 / min(h, w), 416 / max(h, w))
    h, w = round(h * scale), round(w * scale)
    image = area_resize(source, (w, h))
    fields = features(image)
    if h % 32 or w % 32:
        fields = np.pad(fields, ((0, 0), (0, -h % 32), (0, -w % 32)), mode="edge")
    output = load_onnx_session(model).run(None, {"rgb": fields[None]})[0]
    return image, output[0, :, :h, :w]


def _holes(mask):
    # The outline can run along the frame. Start in a known exterior pixel.
    filled = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    cv2.floodFill(filled, None, (0, 0), 1)
    return 1 - filled[1:-1, 1:-1]


def _edge(mask):
    return cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))


def _probability(logits):
    return 1 / (1 + np.exp(-logits.clip(-40, 40)))


def _protected_opening(old, near, paint, count):
    if not count and not cv2.countNonZero(old):
        return False
    n, pieces, stats, _ = cv2.connectedComponentsWithStats(old, connectivity=4)
    # A narrow opening can disappear on the coarse grid. Never use the
    # absence of evidence there to remove a ring found at higher resolution.
    if n - 1 < count or n > 17:
        return True
    for index in range(1, n):
        x, y, width, height, _ = stats[index]
        region = np.s_[max(0, y - 1) : y + height + 1, max(0, x - 1) : x + width + 1]
        hole = np.uint8(pieces[region] == index)
        # Check each ring separately. A large false opening around a
        # label can otherwise drown out a smaller real exclusion.
        if cv2.mean(near[region], _edge(hole))[0] > 0.25 or cv2.mean(paint[region], hole)[0] < 0.96:
            return True
    return False


def _check(fields, prior, openings=0):
    surface, line, presence = fields
    if presence.mean() < 0.65:
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.uint8(surface >= 0), connectivity=4
    )
    if count < 2:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(areas.argmax())
    area = int(areas[largest])
    if not 0.025 * prior.size < area < 0.88 * prior.size or areas.sum() > 1.025 * area:
        return None
    mask = np.uint8(labels == largest + 1)
    shared = cv2.countNonZero(cv2.bitwise_and(prior, mask))
    if shared < 0.74 * min(area, cv2.countNonZero(prior)):
        return None
    paint = _probability(surface)
    if cv2.mean(paint, mask)[0] < 0.94:
        return None
    edge = _edge(mask)
    ink = _probability(line)
    support = cv2.mean(ink, edge)[0]
    if support < 0.78 or support < cv2.mean(ink, _edge(prior))[0] + 0.17:
        return None
    near = cv2.dilate(ink, np.ones((5, 5), np.uint8))
    if cv2.mean(near, edge)[0] < 0.88:
        return None

    # An outer line alone cannot certify the inside of an exclusion.
    # Keep the original whenever either reading supports an inner edge.
    holes = _holes(mask)
    if cv2.countNonZero(holes) > 0.01 * area:
        return None
    cores = cv2.erode(holes, np.ones((5, 5), np.uint8))
    if cv2.countNonZero(cores) and cv2.minMaxLoc(paint, mask=cores)[0] < 0.15:
        return None
    if _protected_opening(_holes(prior), near, paint, openings):
        return None
    return mask | holes, support


def refine(grid, result, simplify_px, allow_model):
    info = result.diagnostics or {}
    if (
        info.get("method") != "model"
        or info.get("quality", 1) > 0.98
        or result.alternatives
        or result.contour_count != 1
        or result.pixel_geometry.geom_type != "Polygon"
        or info.get("islands_revised")
        or info.get("outline_support")
        or min(grid.source.shape[:2]) < 160
        or grid.source.size > 36_000_000
        or not MODEL.is_file()
        or (allow_model and not allow_model())
    ):
        return result
    _, fields = read_lines(grid.source, MODEL)
    x, y, right, bottom = grid.window
    pixels = result.mask[y:bottom, x:right]
    prior = np.uint8(area_resize(np.float32(pixels), fields.shape[:0:-1]) > 0.5)
    alternative = _check(fields, prior, len(result.pixel_geometry.interiors))
    if alternative is None:
        return result
    mask, support = alternative
    pixels = np.uint8(cv2.resize(np.float32(mask), grid.image.shape[1::-1]) > 0.5)
    try:
        geometry = vectorize(pixels, min(simplify_px, 0.5))
    except ValueError:
        return result
    if geometry.geom_type != "Polygon" or geometry.interiors:
        return result
    pixels, geometry = grid.expand(pixels, geometry)
    return replace(
        result,
        pixel_geometry=geometry,
        mask=pixels,
        coverage_ratio=cv2.countNonZero(pixels.view(np.uint8)) / pixels.size,
        diagnostics={**info, "linework_support": round(support, 4)},
    )
