"""Verify islands inside previously measured map exclusions.

A road crossing, a park or a word can look like a second region when
viewed in isolation. Compare the local mask with the same paint and paper
seen across the whole map. Never propose an exterior or a new hole here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import _boundary_native as native
import cv2
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon

from .model_extract import load_onnx_session

if TYPE_CHECKING:
    from .proposals import Grid

MODEL = Path(__file__).with_name("models") / "inclusions_v1.onnx"
SIDE = 96


def features(x, base, ink):
    # Separate the component parallel to the observed tint from changes
    # in luminance and hue. A road of a different brightness can have
    # the same tint. A green park can have similar brightness but an
    # entirely different hue. For gray maps the first channel carries
    # the contrast step and the next two stay at zero.
    y = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    mu, sd = cv2.meanStdDev(y)
    light = y.astype(np.float32)
    r, g, b = cv2.split(x.astype(np.float32))
    bg = np.asarray(base, np.float32)
    shift = np.asarray(ink, np.float32) - bg
    u = r - g - (bg[0] - bg[1])
    v = b - g - (bg[2] - bg[1])
    a, b0 = shift[0] - shift[1], shift[2] - shift[1]
    norm = a * a + b0 * b0
    du = (r + 2 * g + b) * 0.25 - (bg[0] + 2 * bg[1] + bg[2]) * 0.25
    step = (shift[0] + 2 * shift[1] + shift[2]) * 0.25
    change = du * step / max(256.0, step * step)
    if norm > 190:
        over = (a * u + b0 * v) / norm
        cross = (b0 * u - a * v) / norm
    else:
        over = change
        cross = u * 0.0
    return (
        np.stack(
            [
                (light - 128) / 96,
                (r - g) / 58,
                (b - g) / 58,
                (light - float(mu[0, 0])) / max(21, float(sd[0, 0])),
                over - 0.5,
                cross,
                change - 0.5,
                (du - step) * np.sign(step) / 39,
            ]
        )
        .astype(np.float32, copy=False)
        .clip(-3.5, 3.5)
    )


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


def _chroma(colors):
    # Four-level bins in the two chromatic directions. Ignore brightness
    # differences from pavement, shading and white text.
    r, g, b = colors.astype(np.int32).T
    return (64 + (r - g) // 4) * 128 + 64 + (b - g) // 4


@dataclass
class _Surface:
    grid: Grid
    mask: np.ndarray
    pair: tuple

    @cached_property
    def exposed(self):
        bare = cv2.erode(1 - self.mask, np.ones((9, 9), np.uint8))
        colors = self.grid.image[bare != 0]
        return np.bincount(_chroma(colors), minlength=128**2) > 0.002 * len(colors)

    def _colors(self, island):
        grid = self.grid
        ratio = np.array(grid.image.shape[1::-1]) / grid.source.shape[1::-1]
        xy = (shapely.get_coordinates(island) - grid.window[:2] + 0.5) * ratio - 0.5
        path = np.int32(np.rint(xy))
        x, y, w, h = cv2.boundingRect(path)
        x, y = max(x, 0), max(y, 0)
        chip = grid.image[y : y + h, x : x + w]
        mask = np.zeros(chip.shape[:2], np.uint8)
        cv2.fillPoly(mask, [path], 1, offset=(-x, -y))
        return chip[mask != 0]

    def bare(self, island, contrary):
        # A weak patch may have lost most of its chroma to JPEG and
        # overprinting. Check the original samples before discarding it.
        # A hue seen repeatedly on bare map can also come from a park.
        colors = self._colors(island)
        if len(colors) < 4:
            return False
        amount, cross = features(colors[None], *self.pair)[4:6, 0]
        plausible = (amount + 0.5 > 0.18) & (np.abs(cross) < 0.10)
        if np.mean(plausible) < 0.12 and np.median(amount + 0.5) < 0.18:
            return True
        # When some paint may have survived, require strong contrary
        # evidence and an alternative explanation for the visible tint.
        if not contrary:
            return False
        return np.mean(plausible & ~self.exposed[_chroma(colors)]) < 0.36

    def terrain(self, island):
        # A word printed on a different tint (e.g. a park) can show
        # a convincing edge. Look for that tint in other unpainted
        # areas. Purely occluded patches need to keep their estimate.
        colors = self._colors(island)
        if len(colors) < 4:
            return False
        _, cross = features(colors[None], *self.pair)[4:6, 0]
        return np.mean((np.abs(cross) > 0.28) & self.exposed[_chroma(colors)]) > 0.40


def _surfaces(grid, result):
    x, y, u, v = grid.window
    pixels = result.mask[y:v, x:u].view(np.uint8)
    if pixels.shape != grid.image.shape[:2]:
        pixels = cv2.resize(pixels, grid.image.shape[1::-1], interpolation=cv2.INTER_NEAREST_EXACT)
    pair = native.surface_colors(grid.image, np.ascontiguousarray(pixels))
    if pair is None or np.ptp(np.subtract(*pair)) < 16:
        return None
    return _Surface(grid, pixels, pair)


def _material(samples, island, scale, origin):
    # The inferred patch must actually expose paint. Sample the local
    # area, not the bounding box of a concave or oblique island.
    path = np.rint((shapely.get_coordinates(island) - origin + 0.5) / scale - 0.5)
    inside = cv2.fillPoly(np.zeros((SIDE, SIDE), np.uint8), [path.astype(np.int32)], 1)
    amount = samples[4] + 0.5
    cross = np.abs(samples[5])
    clean = (np.abs(amount - 1) < 0.31) & (cross < 0.30)
    stroke = (amount > 1.35) & (cross < 0.52 * amount + 0.14)
    # JPEG chroma subsampling can almost erase tint on a tiny patch
    # between letters. Require it to remain aligned with the map tint.
    partial = (amount > 0.24) & (cross < 0.18)
    return tuple(
        cv2.mean(np.uint8(region), inside)[0] for region in (clean | stroke, stroke, partial)
    )


def _estimate(chip, pair, offset, ratio):
    how = cv2.INTER_AREA if max(chip.shape[:2]) >= SIDE else cv2.INTER_LINEAR
    samples = features(cv2.resize(chip, (SIDE, SIDE), interpolation=how), *pair)
    gap, core, present = load_onnx_session(MODEL).run(None, {"pixels": samples[None]})[0][0]
    scale = np.array(chip.shape[1::-1]) * ratio / SIDE
    aperture = max(_shapes(gap, 0, 0, offset, scale), key=lambda p: p.area, default=None)
    return aperture, core, float(present.mean()), samples, scale


def confirm_island(chip, levels, origin, ratio, hole, weak, peak):
    if not MODEL.is_file():
        return peak >= 1.35
    # A brightly coloured shield in a grey map is not the neutral
    # tint. Test the whole patch so coloured text alone cannot erase it.
    points = np.rint((shapely.get_coordinates(weak) - origin) / ratio).astype(np.int32)
    inside = cv2.fillPoly(np.zeros(chip.shape[:2], np.uint8), [points], 1)
    if cv2.mean(np.uint8(np.ptp(chip, axis=2) > 48), inside)[0] > 0.42:
        return False
    pair = [[c] * 3 for c in levels]
    aperture, core, score, _, scale = _estimate(chip, pair, origin, ratio)
    # A word with a pale halo can give a strong response in the grey
    # channel even on completely bare paper. Check the second reader
    # for a clear contradiction before accepting that response.
    if peak >= 4.5:
        return score >= 0 or core.max() > 0
    if not aperture:
        return False
    minimum = 2.25 if peak < 1.35 else 1.65
    if (peak < 1.35 or peak >= 3) and -1 < score < minimum and core.max() > 0:
        # These two measurements disagree about a small, faint patch.
        # Let the caller check its outline at different sampling scales.
        return None
    if score < minimum or core.max() < 1:
        return False
    if aperture.intersection(hole).area < 0.72 * max(hole.area, aperture.area):
        return False
    return any(
        p.intersection(weak).area > 0.48 * max(weak.area, p.area)
        for p in _shapes(core, -0.85, 1.0, origin, scale)
    )


def _rim_support(samples, scale, offset, path):
    # Count how much of the proposed perimeter follows actual pen.
    amount = samples[4] + 0.5
    pen = (amount > 1.48) & (np.abs(samples[5]) < 0.45 * amount + 0.12)
    near = cv2.dilate(np.uint8(pen), np.ones((5, 5), np.uint8))
    xy = (shapely.get_coordinates(path) - offset + 0.5) / scale - 0.5
    ring = cv2.polylines(np.zeros_like(near), [np.int32(np.rint(xy))], True, 1)
    return cv2.mean(near, ring)[0]


def _profiles(path, scale, offset, distance):
    """Return evenly spaced sampling lines along the inward normals."""
    points = shapely.line_interpolate_point(path.exterior, np.arange(80) / 80, normalized=True)
    xy = (shapely.get_coordinates(points) - offset + 0.5) / scale - 0.5
    tangent = np.roll(xy, -3, axis=0) - np.roll(xy, 3, axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    if not path.exterior.is_ccw:
        normal = -normal
    normal /= np.maximum(0.01, np.linalg.norm(normal, axis=1))[:, None]
    return np.float32(xy[:, None] + normal[:, None] * distance[None, :, None])


def _edge(samples, scale, offset, path):
    # A road running through a gap changes a few profiles. A real
    # boundary has a persistent step of tint, or a contrasting line.
    rows = _profiles(path, scale, offset, np.arange(-6, 7))
    light, amount = cv2.split(
        cv2.remap(
            np.dstack((samples[0], samples[4])),
            rows,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    )
    step = amount[:, :4].mean(1) - amount[:, -4:].mean(1)
    contrast = np.ptp(light[:, 3:10], 1)
    return float(np.mean(step > 0.32)), float(np.mean(contrast > 0.47))


def _depends_on_baseline(samples, scale, offset, shape, score, surface):
    """Distinguish a crossing word from a stable patch of paint."""
    if score >= 4 or shape.area > 0.12 * SIDE**2 * scale.prod():
        return False
    fraction, pen, partial = _material(samples, shape, scale, offset)
    # A consistently tinted face survives even if subsampling weakened
    # every pixel. The text itself can have a strong but intermittent edge.
    if fraction >= 0.40 or pen >= 0.015 or partial >= 0.80:
        return False
    if _edge(samples, scale, offset, shape)[1] >= 0.70:
        return False
    # Lettering has a preferred direction. A faint park directly under
    # a word can look like an island only when aligned to its baseline.
    # Recheck just these weak observations in both transverse directions.
    model = load_onnx_session(MODEL)
    total = 0.0
    for turn in (-1, 1):
        view = np.ascontiguousarray(np.rot90(samples, turn, axes=(1, 2)))
        total += float(model.run(None, {"pixels": view[None]})[0][0, 2].mean())
    return total < 0 and surface.bare(shape, contrary=total < -2)


def _center_stroke(grid, hole, prior):
    # A thick rim may take up most of a tiny island. If the original
    # polygon follows the inside edge, move it to the centre of the line.
    distance = np.arange(-4, 5.1, 0.5)
    rays = _profiles(prior, 1, grid.window[:2], -distance)
    colors = cv2.remap(grid.source, rays, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(colors, cv2.COLOR_RGB2GRAY).astype(np.float32)
    for polarity in (1, -1):
        light = polarity * gray
        base = np.minimum(light[:, :2].mean(1), light[:, -2:].mean(1))
        peaks = light[:, 2:-2]
        support = peaks.min(1) < base - 36
        if support.mean() < 0.72:
            continue
        step = np.median(distance[2:-2][peaks[support].argmin(1)])
        if 0.8 < step <= 2.5:
            centered = prior.buffer(float(step), quad_segs=2)
            if hole.contains(centered) and centered.area < 1.95 * prior.area:
                return centered
    return prior


def _matching_rim(grid, hole, candidate):
    """Find both edges of a closed stroke in the ink of the enclosing rim."""
    # A road underneath the island can change its entire interior colour.
    # Use only the print measured around the opening as a reference.
    origin = np.array(grid.window[:2])
    rays = _profiles(hole, 1, origin, np.arange(-5, 6))
    sample = cv2.remap(grid.source, rays, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    level = np.median(cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY), axis=0)
    low, high = sorted((level[0], level[-1]))
    dark = low - level[5] > level[5] - high
    contrast = low - level[5] if dark else level[5] - high
    if contrast < 65:
        return None
    x, y, u, v = np.rint(np.array(candidate.bounds) - np.tile(origin, 2)).astype(int)
    pad = max(8, round(max(u - x, v - y) * 0.35))
    x, y = max(0, x - pad), max(0, y - pad)
    gray = cv2.cvtColor(grid.source[y : v + pad, x : u + pad], cv2.COLOR_RGB2GRAY)
    line = gray < level[5] + 0.2 * contrast if dark else gray > level[5] - 0.2 * contrast
    rings, tree = cv2.findContours(line.view(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return None
    for inner, node in zip(rings, tree[0]):
        if node[3] < 0 or cv2.contourArea(inner) < 0.34 * candidate.area:
            continue
        outer = rings[node[3]]
        area = cv2.contourArea(outer)
        if not 0.65 * candidate.area < area < 2.1 * candidate.area:
            continue
        # Recover the stroke centre. A single dark blob, a character
        # counter or an open path cannot provide the two nested edges.
        half = (area - cv2.contourArea(inner)) / (
            cv2.arcLength(inner, True) + cv2.arcLength(outer, True)
        )
        if not 0.5 <= half <= 4:
            continue
        center = Polygon(inner[:, 0] + origin + [x, y]).buffer(half, quad_segs=2)
        if (
            center.geom_type == "Polygon"
            and not center.interiors
            and hole.contains(center)
            and center.intersection(candidate).area > 0.64 * max(center.area, candidate.area)
        ):
            return center
    return None


def _local(grid, hole, previous, surface, *, bordered=False):
    original = (hole, previous)
    origin = np.array(grid.window[:2])
    ratio = np.array(grid.source.shape[1::-1]) / grid.image.shape[1::-1]
    x, y, u, v = (np.array(hole.bounds) - np.tile(origin, 2)) / np.tile(ratio, 2)
    width = max(u - x, v - y)
    if min(u - x, v - y) < 10 or min(u - x, v - y) < 0.36 * width:
        return original
    pad = 0.53 * width
    left, top = max(0, round(x - pad)), max(0, round(y - pad))
    chip = grid.image[top : round(v + pad) + 1, left : round(u + pad) + 1]
    offset = origin + np.array([left, top]) * ratio
    aperture, core, score, samples, scale = _estimate(chip, surface.pair, offset, ratio)
    if not aperture:
        return original
    overlap = aperture.intersection(hole).area
    agreement = overlap / (hole.area + aperture.area - overlap)
    if agreement < 0.5:
        return original
    peak = float(core.max())
    # A broad patch may itself be the feature of interest. Only
    # reconsider it if both the local prediction and the printed
    # colours contradict the crossing inferred from the full map.
    if (
        previous is not None
        and previous.area > 0.42 * hole.area
        and (
            score >= -2
            or peak >= -1
            or _material(samples, previous, scale, offset)[0] > 0.20
            or _edge(samples, scale, offset, previous)[1] > 0.45
        )
    ):
        return original
    if previous is not None and agreement < 0.72:
        # A bundle of roads can look like a filled patch while also
        # distorting the opening. Keep the original rim, but discard a
        # patch with no visible edge whose colours recur on bare map.
        if (
            score < -2
            and peak < -1
            and _edge(samples, scale, offset, previous)[1] < 0.25
            and surface.bare(previous, contrary=True)
        ):
            return hole, None
        return original
    if agreement < 0.80 and previous is None and width > 36:
        # A park of the same hue may be connected to the rim. Only
        # adopt a conflicting contour if it follows more visible ink.
        direct = _rim_support(samples, scale, offset, hole)
        observed = _rim_support(samples, scale, offset, aperture)
        stronger = observed > max(0.56, direct + 0.14)
        if not stronger and overlap > 0.96 * hole.area and score < -1:
            # Roads of the same hue can leave only a fraction of the
            # unpainted face. Demand a better signed colour step.
            inside = _edge(samples, scale, offset, hole)[0]
            outer = _edge(samples, scale, offset, aperture)[0]
            stronger = outer > max(0.76, inside + 0.12)
        if stronger:
            hole = aperture
            original = (hole, None)
        elif agreement < 0.72:
            return original
    elif agreement < 0.72:
        return original
    if previous is not None:
        if score < -1 and peak < -0.45:
            return hole, None
        if width <= 44 and _depends_on_baseline(samples, scale, offset, previous, score, surface):
            return hole, None
        if score < 1.85 and peak < 1.85:
            fraction, pen, partial = _material(samples, previous, scale, offset)
            # JPEG can leave only a few aligned pixels on a tiny patch.
            weak = width <= 44 and (score >= 0 or partial >= 0.12)
            if (
                not weak
                and fraction < 0.2
                and pen < 0.012
                and (
                    _edge(samples, scale, offset, previous)[1] < 0.45
                    or (fraction < 0.07 and surface.terrain(previous))
                )
            ):
                return hole, None
    # A confident centre establishes presence. The lower contour level
    # compensates for the inward rounding of a small shape on a 96px grid.
    if score < (1.3 if previous else 1.6) or peak < (1.0 if previous else 1.8):
        return original
    level = -0.85
    pieces = [
        p
        for p in _shapes(core, level, level, offset, scale)
        if 0.012 * hole.area < p.area < 0.63 * hole.area
        and (hole.contains(p) or aperture.contains(p))
    ]
    if len(pieces) != 1:
        return original
    candidate = pieces[0]
    if (
        bordered
        and width > 40
        and candidate.area > 64
        and (previous is not None or (score >= 2 and peak >= 2))
        and (previous is None or previous.area < 0.75 * candidate.area)
        and _edge(samples, scale, offset, candidate)[1] >= 0.8
        and _material(samples, candidate, scale, offset)[2] >= 0.10
    ):
        traced = _matching_rim(grid, hole, candidate)
        if traced is not None and (
            previous is None or traced.intersection(previous).area > 0.70 * previous.area
        ):
            return hole, traced
    if (
        previous is None
        and width <= 44
        and _depends_on_baseline(samples, scale, offset, candidate, score, surface)
    ):
        return original
    if previous is not None:
        overlap = previous.intersection(candidate).area
        if overlap < 0.43 * min(candidate.area, previous.area):
            return original
        agreement = overlap / (candidate.area + previous.area - overlap)
        if agreement < 0.76:
            prior = _edge(samples, scale, offset, previous)[1]
            if prior > 0.9 and prior > _edge(samples, scale, offset, candidate)[1] + 0.14:
                # Preserve a measured outline if the alternative shifts
                # it onto a less continuous edge.
                return original
    # When an island touches paint of a similar colour the lower
    # contour can spill onto the neighbouring material. Trim the halo
    # if much of its area has only weak support.
    if candidate.area > 0.15 * hole.area and peak > 1.85:
        inner = max(_shapes(core, 0, 0, offset, scale), key=lambda p: p.area, default=None)
        if (
            inner
            and inner.area > 0.36 * candidate.area
            and candidate.intersection(inner).area > 0.90 * inner.area
            and aperture.contains(inner)
        ):
            candidate = inner
    fraction, _, partial = _material(samples, candidate, scale, offset)
    if fraction < 0.07:
        if (
            previous is not None
            and score < 1.85
            and _edge(samples, scale, offset, previous)[1] < 0.45
        ):
            return hole, None
        # A thick stroke can cover most of the paint. If the original
        # trace saw the tinted centre, its surrounding stroke can still
        # establish the full extent of that same island.
        outlined = (
            previous is not None
            and score >= 2
            and peak >= 2
            and partial >= 0.25
            and candidate.area > previous.area
            and candidate.intersection(previous).area >= 0.85 * previous.area
            and _material(samples, previous, scale, offset)[0] >= 0.10
            and _edge(samples, scale, offset, candidate)[1] >= 0.85
        )
        if not outlined and (partial < 0.10 or width > 40):
            return original
    if previous is not None:
        overlap = previous.intersection(candidate).area
        if overlap > 0.76 * (candidate.area + previous.area - overlap):
            return original
    if hole.contains(candidate):
        return hole, candidate
    # A label can join an island to the rim. Reopen the narrow neck
    # only when the local estimate explains the original opening plus
    # the island and the visible paint independently supports the latter.
    if previous is not None or score < 3 or peak < 2.4 or fraction < 0.12:
        return original
    joined = hole.union(candidate)
    if aperture.intersection(joined).area < 0.8 * aperture.union(joined).area:
        return original
    return aperture, candidate


def _repaint(mask, old, hole, replacement):
    x, y, u, v = old.union(hole).bounds if hole is not old else hole.bounds
    x, y = max(0, int(x) - 1), max(0, int(y) - 1)
    region = mask[y : int(v) + 3, x : int(u) + 3].view(np.uint8)

    def draw(poly):
        points = np.rint((shapely.get_coordinates(poly) - [x, y]) * 16).astype(np.int32)
        return cv2.fillPoly(np.zeros_like(region), [points], 1, shift=4)

    if old is not hole:
        region |= draw(old)
    within = cv2.erode(draw(hole), np.ones((3, 3), np.uint8), borderValue=0)
    region[within != 0] = 0
    if replacement is not None:
        region |= draw(replacement)


def verify(grid, result, allow_model):
    info = result.diagnostics or {}
    method = info.get("method")
    if method not in ("fill", "bordered", "model", "blocks") or result.alternatives:
        return result
    if result.pixel_geometry.geom_type == "Polygon" and not result.pixel_geometry.interiors:
        return result
    if shapely.get_num_geometries(result.pixel_geometry) > 24:
        return result
    bodies = sorted(shapely.get_parts(result.pixel_geometry), key=lambda p: -p.area)
    body = bodies[0]
    holes = body.interiors
    if not 1 <= len(holes) <= 10 or not MODEL.is_file():
        return result
    if (
        method == "blocks"
        and not info.get("coating_reconstructed")
        and info.get("density", 0) < 0.82
    ):
        return result
    if allow_model and not allow_model():
        return result
    surface = _surfaces(grid, result)
    if surface is None:
        return result
    changes = []
    estimated = info.get("estimated_islands", 0)
    rings = list(holes)
    for index, ring in enumerate(holes):
        hole = Polygon(ring)
        if not 0.0023 * body.area < hole.area < 0.32 * body.area:
            continue
        islands = [p for p in bodies[1:] if hole.contains(p)]
        if len(islands) > 1:
            continue
        before = islands[0] if islands else None
        if before is not None and (before.interiors or before.area > 0.60 * hole.area):
            continue
        opened, after = _local(grid, hole, before, surface, bordered=method == "bordered")
        if (
            method == "bordered"
            and before is not None
            and after is before
            and 50 < before.area < min(1800, 0.15 * hole.area)
        ):
            after = _center_stroke(grid, hole, before)
        if after is before and opened is hole:
            continue
        changes.append((hole, opened, after))
        rings[index] = opened.exterior
        if before is not None:
            bodies.remove(before)
        if after is not None:
            bodies.append(after)
            estimated += int(before is None)
    if not changes:
        return result
    bodies[0] = Polygon(body.exterior, rings)
    geometry = MultiPolygon(bodies) if len(bodies) > 1 else bodies[0]
    if not geometry.is_valid:
        return result
    # Only repaint inside the specific openings. The original edge
    # may be subpixel or unsimplified and is not part of this estimate.
    mask = result.mask.copy()
    for old, hole, replacement in changes:
        _repaint(mask, old, hole, replacement)
    details = dict(info, islands_revised=len(changes))
    if estimated and len(bodies) > 1:
        details["estimated_islands"] = min(estimated, len(bodies) - 1)
    else:
        details.pop("estimated_islands", None)
    return replace(
        result,
        mask=mask,
        pixel_geometry=geometry,
        contour_count=len(bodies),
        coverage_ratio=cv2.countNonZero(mask.view(np.uint8)) / mask.size,
        diagnostics=details,
    )
