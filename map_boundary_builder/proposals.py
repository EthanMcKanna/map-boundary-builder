"""Boundary proposals in the coordinate system of the original image.

The inference grid, connected components and directed pixel edges stay in
native code. Only the few plausible objects cross the Python boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

import _boundary_native as native
import cv2
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon

from .extract import ExtractionResult
from .runtime_config import PROPOSAL_THREADS


@dataclass(frozen=True)
class Grid:
    image: np.ndarray
    window: tuple[int, int, int, int]
    width: int
    height: int
    source: np.ndarray

    @classmethod
    def prepare(cls, rgb, hint=None):
        h, w = rgb.shape[:2]
        x, y, right, bottom = native.window(rgb)
        if hint is not None:
            u, v = hint
            if not (0 <= u < w and 0 <= v < h):
                raise ValueError("Seed point is outside the image")
            if not (x <= u < right and y <= v < bottom):
                x, y, right, bottom = 0, 0, w, h
        source = image = rgb[y:bottom, x:right]
        scale = min(1.0, 768 / max(right - x, bottom - y))
        if scale < 1:
            size = (max(1, round((right - x) * scale)), max(1, round((bottom - y) * scale)))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        return cls(np.ascontiguousarray(image), (x, y, right, bottom), w, h, source)

    def point(self, seed):
        if seed is None:
            return None
        x, y, right, bottom = self.window
        h, w = self.image.shape[:2]
        return int((seed[0] - x) * w / (right - x)), int((seed[1] - y) * h / (bottom - y))

    def expand(self, mask, geometry):
        x, y, right, bottom = self.window
        h, w = mask.shape
        sx, sy = (right - x) / w, (bottom - y) / h
        if sx != 1 or sy != 1:
            mask = cv2.resize(mask, (right - x, bottom - y), interpolation=cv2.INTER_NEAREST_EXACT)
        if x or y or right != self.width or bottom != self.height:
            full = np.zeros((self.height, self.width), np.uint8)
            full[y:bottom, x:right] = mask
            mask = full
        if sx != 1 or sy != 1 or x or y:
            coords = shapely.get_coordinates(geometry)
            coords = (coords + 0.5) * [sx, sy] + [x - 0.5, y - 0.5]
            geometry = shapely.set_coordinates(geometry, coords)
        return mask.view(np.bool_), geometry


def vectorize(mask, tolerance):
    """Keep the shell/hole tree intact even when a narrow neck simplifies away."""
    for epsilon in dict.fromkeys((tolerance, tolerance * 0.35, 0.0)):
        rings = native.contours(mask, epsilon)
        parts = [Polygon(shell, holes) for shell, *holes in rings]
        if not parts:
            raise ValueError("Empty boundary")
        geom = parts[0] if len(parts) == 1 else MultiPolygon(parts)
        if geom.is_valid:
            return geom
    # Pinched pixel corners can produce a self-contact even at zero error.
    repaired = shapely.make_valid(geom)
    parts = [p for p in shapely.get_parts(repaired) if isinstance(p, Polygon) and p.area > 0]
    if not parts:
        raise ValueError("Boundary could not be polygonized")
    geom = parts[0] if len(parts) == 1 else MultiPolygon(parts)
    if not geom.is_valid:
        raise ValueError("Boundary could not be repaired")
    return geom


@dataclass(frozen=True)
class Proposal:
    mask: np.ndarray
    method: str
    color: tuple[int, int, int]
    quality: float
    density: float
    evidence: float
    grouped: bool
    area: float
    edge: float
    compact: float
    texture: float
    surroundings: float
    variation: float
    noise: float
    contrast: float
    support: float

    @classmethod
    def measured(cls, grid, mask, method, color, quality, density, evidence, grouped):
        return cls(
            mask,
            method,
            tuple(color),
            quality,
            density,
            evidence,
            grouped,
            *native.measure(grid.image, mask, color),
        )

    def plausible(self):
        if (
            not 0.009 < self.area < 0.82
            or self.edge > (0.33 if self.method == "stroke" else 0.24)
            or self.compact < (0.09 if self.method == "model" and self.quality > 0.90 else 0.14)
        ):
            return False
        if self.method == "model":
            return self.quality > 0.68
        # Small, opaque rectangles are frequently swatches or floating cards.
        if self.area < 0.075 and self.compact > 0.955 and self.noise > 0.09:
            return False
        return not (
            self.method == "fill" and (self.evidence < 0.16 and self.quality < 0.825 or self.quality < 0.735)
        )

    def _shares_edge(self, other):
        """A small adjacent zone can be just as explicit as a large one."""
        if (
            self.method not in ("fill", "bordered")
            or other.method not in ("fill", "bordered")
            or min(self.density, other.density, self.support, other.support) < 0.74
            or min(self.evidence, other.evidence) < 0.64
            or min(self.quality, other.quality) < 0.84
            or min(max(p.color) - min(p.color) for p in (self, other)) < 42
            or max(abs(a - b) for a, b in zip(self.color, other.color)) < 24
        ):
            return False
        # Measure a common seam. Point contacts, unrelated swatches and
        # two estimates of the same footprint do not count.
        if cv2.countNonZero(cv2.bitwise_and(self.mask, other.mask)) > 0.08 * other.area * self.mask.size:
            return False
        band = cv2.dilate(self.mask, np.ones((11, 11), np.uint8))
        reach = cv2.countNonZero(cv2.bitwise_and(band, other.mask))
        return reach >= 1.6 * (other.area * self.mask.size) ** 0.5

    def peer(self, other):
        # A legend and a lake should not make an otherwise clear map interactive.
        # Compare independent boundaries, never two estimates of the same region.
        if (
            other.edge > 0.07
            or other.area < 0.025
            or other.density < (0.27 if other.method == "blocks" else 0.68)
        ):
            return False
        # Two independently traced rims provide direct evidence even
        # when one interior is much fainter than the other.
        rim = self.method == other.method == "bordered" and min(other.support, other.density) > 0.84
        if (
            other.quality < (0.80 if rim else max(0.77, self.quality - 0.125))
            or other.area < 0.235 * self.area
        ):
            return self._shares_edge(other)
        if other.method == "wash" and (
            self.method != "wash" or self.color[0] > self.color[2] and other.color[0] < other.color[2]
        ):
            return False
        if other.compact > 0.94 and self.compact < 0.9 and other.area < 0.55 * self.area:
            return False
        return not (other.evidence < 0.4 * self.evidence and other.method != self.method)

    def result(self, grid, simplify_px, engine=None):
        x, y, right, bottom = grid.window
        scale = max((right - x) / self.mask.shape[1], (bottom - y) / self.mask.shape[0])
        tolerance = min(simplify_px / scale, max(1.0, min(self.mask.shape) / 420))
        geometry = vectorize(self.mask, tolerance)
        mask, geometry = grid.expand(self.mask, geometry)
        count = len(geometry.geoms) if isinstance(geometry, MultiPolygon) else 1
        details = {
            "segmentation_engine": engine or self.method,
            "method": self.method,
            "color": list(self.color),
            "quality": round(self.quality, 4),
            "density": round(self.density, 4),
            "edge_support": round(self.support, 4),
            "edge_fraction": round(self.edge, 4),
            "contrast": round(self.contrast, 2),
            "interior_texture": round(self.texture, 4),
            "exterior_texture": round(self.surroundings, 4),
            "grouped": self.grouped,
            "window": list(grid.window),
        }
        # Ranking prefers conspicuous colours. Once selected, a measured
        # transition around the perimeter is direct evidence for a fill,
        # even if the paint itself is grey or desaturated.
        confidence = self.quality
        if self.method == "fill":
            confidence += 0.24 * max(0.0, self.support - self.evidence)
        return ExtractionResult(
            mask=mask,
            style="model-mask" if self.method == "model" else "overlay",
            pixel_geometry=geometry,
            coverage_ratio=cv2.countNonZero(mask.view(np.uint8)) / mask.size,
            contour_count=count,
            confidence=round(min(0.995, confidence), 4),
            diagnostics=details,
        )


def _independent_objects(choices):
    """A single foreground prediction can erase genuine peer objects."""
    if len(choices) < 2:
        return False
    first = choices[0]
    if first.area < 0.04 or first.edge > 0.04:
        return False
    for other in choices[1:]:
        if other.area < 0.04 or other.edge > 0.04 or not first.peer(other):
            continue
        if first.method == other.method == "stroke":
            # Neighbouring blocks of a street map can also be closed loops.
            # Bypass the foreground check only for clearly coloured ink.
            saturation = min(max(p.color) - min(p.color) for p in (first, other))
            if saturation < 48 or min(first.density, other.density) <= 0.84:
                continue
            if max(abs(u - v) for u, v in zip(first.color, other.color)) > 36:
                return True
        elif first.method == "fill":
            if first.color != other.color:
                return True
            if min(first.support, other.support, first.density, other.density) < 0.78:
                continue
        else:
            continue
        # An uninterrupted band of background distinguishes two objects
        # with the same paint from one object bisected by a road.
        gap = max(3, round(0.024 * min(first.mask.shape)))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (gap * 2 + 1, gap * 2 + 1))
        if not cv2.countNonZero(cv2.bitwise_and(cv2.dilate(first.mask, kernel), other.mask)):
            return True
    return False


def _partition(choices):
    """Test the joint perimeter before treating touching areas as a chart."""
    first = choices[0]
    if first.surroundings < 0.06 or first.edge > 0.02:
        return False
    areas = [
        p
        for p in choices
        if p.method in ("fill", "bordered")
        and p.area > 0.012
        and p.quality > 0.82
        and p.density > 0.78
        and p.texture > 0.045
        and p.edge < 0.02
        and max(p.color) - min(p.color) > 32
    ]
    if not areas or areas[0] is not first or not any(first.peer(p) for p in areas[1:]):
        return False
    union = first.mask.copy()
    for p in areas[1:]:
        cv2.bitwise_or(union, p.mask, dst=union)
    joined = cv2.morphologyEx(union, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    edges, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not edges:
        return False
    edge = max(edges, key=cv2.contourArea)
    area = cv2.contourArea(edge)
    # Include small wedges even if they are too small to be choices.
    # A pie with one missing slice still has a nearly circular hull.
    hull = cv2.convexHull(edge)
    extent = cv2.contourArea(hull)
    _, radius = cv2.minEnclosingCircle(hull)
    return (
        area > 0.88 * cv2.countNonZero(union) and area < 0.94 * extent and extent < 0.97 * np.pi * radius**2
    )


def _chart_baseline(p):
    if (
        p.method not in {"fill", "stroke", "outline"}
        or p.texture > 0.21
        or p.surroundings > 0.25
        or p.density < 0.84
        or p.compact > 0.92
    ):
        return False
    # A chart may have a key or a caption in the same colour below
    # the actual baseline. Discard sparse rows at both extremes. A
    # second broad edge at the top is consistent with a rectangle.
    mask = p.mask
    if p.grouped:
        # A matching legend swatch can be anywhere on a dashboard.
        # Test the largest piece in its own frame so the key cannot
        # move the apparent baseline or multiply its expected width.
        count, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
        if count > 2:
            i = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
            mask = (ids == i).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    if h < 7 or w < 7:
        return False
    rows = cv2.reduce(mask[y : y + h, x : x + w], 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
    main = np.flatnonzero(rows > 0.24 * rows.max())
    if not main.size:
        return False
    rows = rows[main[0] : main[-1] + 1]
    band = max(3, h // 50)
    return bool(rows[-band:].max() > 0.91 * w and rows[:band].max() < 0.55 * w)


def _needs_check(choices):
    """A small, pristine patch may be the legend on a much fainter map."""
    if not choices:
        return True
    p = choices[0]
    # Repeated panes of a chart can share their palette. A single
    # colour may then be a disconnected pair of wedges. Test the whole
    # scene before treating these repeated patches as map objects.
    if (
        len(choices) >= 3
        and p.grouped
        and p.method == "fill"
        and p.density > 0.95
        and p.texture < 0.2
        and p.surroundings < 0.18
        and any(other.grouped and other.density > 0.95 for other in choices[1:])
    ):
        return True
    if p.method == "fill" and p.compact > 0.65 and max(p.color) - min(p.color) < 20:
        # A light or dark sheet over the map can have excellent edge
        # support. Verify broad, inset panels and small untextured badges.
        _, y, w, h = cv2.boundingRect(p.mask)
        height, width = p.mask.shape
        if y > height * 0.24 and w > width * 0.86 and w > 1.5 * h and p.evidence < 0.72:
            return True
        if p.area < 0.08 and p.texture < 0.09 and p.surroundings > 0.005:
            return True
    if p.method == "fill" and p.quality < 0.86 and p.surroundings > 0.6 and p.texture > 0.25:
        return True
    if p.method == "blocks":
        return p.quality < 0.8 or p.edge > 0.02
    # Untextured panels and wedges pass a colour test with near-perfect
    # scores. Check the complete scene before treating a chart or button
    # as a set of map regions. Separated objects remain independent.
    if p.texture < 0.12 and p.surroundings < 0.19 and p.density > 0.9:
        if p.compact > 0.9 and p.surroundings > 0.025:
            return True
        if p.method == "fill" and p.contrast > 40 and p.area < 0.25:
            # JPEG noise around a highway shield can reach both sides
            # of an otherwise well supported perimeter. Check whether
            # most detail lies inside the area before flagging it as UI.
            textured = (
                len(choices) == 1
                and p.area > 0.12
                and p.edge < 0.01
                and p.support > 0.95
                and p.texture > 2 * p.surroundings
            )
            if not any(p.peer(c) for c in choices[1:]) and (
                (p.surroundings > 0.025 and not textured) or (p.area < 0.05 and p.compact > 0.75)
            ):
                return True
            if len(choices) >= 3:
                expanded = cv2.dilate(p.mask, np.ones((9, 9), np.uint8))
                if any(cv2.countNonZero(cv2.bitwise_and(expanded, c.mask)) for c in choices[1:]):
                    return True
    if _independent_objects(choices):
        return False
    if p.method == "stroke" and p.support < 0.4 and p.contrast < 48 and len(choices) > 1:
        # Crossing streets can close several similar loops. Require a
        # second signal when most of the perimeter has no color step.
        return True
    if p.method == "bordered":
        return False
    if p.area < 0.078:
        return p.surroundings > 0.027 or p.quality < 0.89
    if p.method == "wash":
        return p.quality < 0.80 or (p.area > 0.53 and p.edge > 0.02) or (p.density < 0.6 and p.edge > 0.04)
    if p.method in ("stroke", "outline"):
        return (
            p.edge > 0.035 and p.density < 0.96 or (p.area < 0.21 and (len(choices) > 1 or p.contrast < 25))
        )
    if p.method != "fill":
        return False
    # Ink interrupts the interior of a printed overlay. When the interior
    # contains more detail than the surroundings, prefer the observed
    # perimeter of a single large, well-supported object to a soft mask.
    if (
        len(choices) == 1
        and p.quality > 0.84
        and p.area > 0.12
        and p.edge < 0.04
        and p.texture > max(0.30, p.surroundings)
        and p.support > (0.6 if p.area > 0.45 else 0.9)
    ):
        return False
    if p.edge > 0.016:
        return True
    # A road may split the paint into peers. Check it before trusting the
    # perimeter of just one side. A text-heavy printed map also has many
    # high-contrast interruptions, without any ambiguity between areas.
    if not any(p.peer(c) for c in choices[1:]):
        if p.support > 0.93 and p.quality > 0.86 and p.edge < 0.01:
            return False
        if (
            min(p.color) > 181
            and p.support > 0.67
            and p.variation > 5
            and p.area > 0.09
            and (p.support > 0.86 or p.noise > 0.025 or p.texture > 0.38)
        ):
            return False
        if p.density > 0.98 and p.texture > 0.3 and p.surroundings > 0.24 and p.support > 0.56:
            return False
    if p.evidence < 0.45 and p.contrast < 45 and p.texture < 0.4:
        return True
    if p.density < 0.9 and p.contrast < 110 and p.variation < 18 or p.compact < 0.32 and p.contrast < 100:
        return True
    return (
        p.surroundings > 0.095
        and any(c.method == "fill" and c.area > 0.015 for c in choices[1:])
        and p.area < 0.35
    )


def _reconcile(candidates, predictions):
    """Arbitrate between a local colour trace and independent object evidence."""
    if not predictions or not candidates:
        return predictions
    a, b = candidates[0], predictions[0]
    intersection = cv2.countNonZero(cv2.bitwise_and(a.mask, b.mask)) / a.mask.size
    overlap = intersection / (a.area + b.area - intersection)
    if overlap > 0.955:
        return candidates
    # Even a clean closed contour may just be one block of the street
    # network. When the independent mask is decisive, disjointness is
    # evidence against that contour, not a reason to keep it.
    if b.quality > 0.96 or (overlap < 0.23 and b.quality > 0.72):
        return predictions
    if b.quality >= 0.75 and b.area > 1.48 * a.area and a.area < 0.115:
        return predictions
    return candidates


def _rank(candidates, guided=False):
    def score(c):
        # A very faint tint on the entire land layer can be more
        # contiguous than the actual overlay. Distinguish them by the
        # fraction of the contour with a measurable change of colour.
        background = 0.15 * max(0.0, 0.72 - c.support) if c.method == "wash" and not guided else 0.0
        return c.quality + 0.07 * min(1.0, c.area / 0.12) - 0.35 * c.edge - background

    return sorted((c for c in candidates if guided or c.plausible()), key=score, reverse=True)


def select(grid, candidates, tolerance, *, guided=False, engine=None):
    if not (isfinite(tolerance) and tolerance >= 0):
        raise ValueError("Simplification must be finite and non-negative")
    ranked = _rank(candidates, guided)
    if not ranked:
        return None
    selected = []
    for candidate in ranked:
        if selected and (guided or not ranked[0].peer(candidate)):
            continue
        try:
            selected.append(candidate.result(grid, tolerance, engine))
        except ValueError:
            continue
        if len(selected) >= 5:
            break
    if not selected:
        return None
    return replace(selected[0], alternatives=tuple(selected[1:]))


def _ink_contour(grid, ranked, check):
    # Preserve independent regions and skip extra work for a confident
    # fill. Even a strong loop on a dark map can be a cell of the roads.
    if ranked:
        p = ranked[0]
        if not check and p.method not in {"stroke", "outline"}:
            return None
        if p.method != "stroke" and any(p.peer(c) for c in ranked[1:]):
            return None
    source = grid.source if max(grid.source.shape) <= 1600 else grid.image
    item = native.isolated_ink(grid.image, source)
    if item is None:
        return None
    ink = Proposal.measured(grid, *item)
    if not ink.plausible() or ink.area < 0.065 or ink.compact > 0.95:
        return None
    if ink.density < 0.93 and ink.evidence < 0.96:
        return None
    if ranked:
        # Roads can split one saturated loop into several cells. Preserve
        # independent strokes beyond the rim, including different inks.
        for other in ranked[1:]:
            if p.peer(other) and other.method == "stroke" and max(other.color) - min(other.color) >= 48:
                overlap = cv2.countNonZero(cv2.bitwise_and(ink.mask, other.mask))
                if overlap < 0.82 * other.area * other.mask.size:
                    return None
        if p.method == "fill":
            # Nearby routes can also form closed loops. Require spatial
            # agreement before replacing an independently supported tint.
            if p.quality > 0.9 and p.support > 0.8:
                overlap = cv2.countNonZero(cv2.bitwise_and(ink.mask, p.mask))
                if overlap < 0.45 * min(ink.area, p.area) * p.mask.size:
                    return p if p.quality > 0.94 and p.area > 0.10 and p.support > 0.9 else None
            # An outer stroke often omits the inner boundary of an
            # exclusion. Do not overwrite a supported hole in the fill.
            contours, hierarchy = cv2.findContours(p.mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hierarchy is not None and any(
                parent >= 0 and cv2.contourArea(c) > 0.001 * p.mask.size
                for c, (_, _, _, parent) in zip(contours, hierarchy[0])
            ):
                return None
    return ink


def _unbacked_arc(image, mask):
    """Check whether a model has closed an open route across blank paper."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return True
    edge = max(contours, key=cv2.contourArea)[:, 0, :]
    # Allow dashed edges and a few pixels of model drift. Use the
    # strongest channel so even nearly isoluminant outlines can count.
    gradient = cv2.morphologyEx(image, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    r, g, b = cv2.split(gradient)
    near = cv2.dilate(cv2.max(r, cv2.max(g, b)), np.ones((11, 11), np.uint8))
    supported = np.flatnonzero(near[edge[:, 1], edge[:, 0]] >= 12)
    if not supported.size:
        return True
    longest = np.diff(supported, append=supported[0] + len(edge)).max()
    return longest > len(edge) / 4 and len(supported) < len(edge) / 2


def propose(grid, hints, tolerance, *, engine=None, predict=None):
    tap = grid.point(hints.seed_point)
    candidates = [
        Proposal.measured(grid, *item)
        for item in native.propose(grid.image, tap, hints.target_rgb, PROPOSAL_THREADS)
    ]
    if predict and tap is None and hints.target_rgb is None:
        ranked = _rank(candidates)
        bars = native.text_bars(grid.image)
        # A small stack can also be a legend. Only require verification
        # when the leading region has little support of its own.
        listed = bars >= 5
        if bars >= 3 and ranked:
            lead = ranked[0]
            listed |= (lead.method == "fill" and lead.evidence < 0.5) or (
                lead.method == "stroke" and lead.support < 0.5
            )
        chart = (
            bool(ranked) and _chart_baseline(ranked[0]) and (len(ranked) > 1 or ranked[0].surroundings > 0.01)
        )
        check = listed or chart or _needs_check(ranked)
        if (
            check
            and not listed
            and len(ranked) > 1
            and (chart or ranked[0].texture < 0.12)
            and _partition(ranked)
        ):
            check = False
        ink = _ink_contour(grid, ranked, check) if bars < 3 and not chart else None
        if ink:
            candidates = [ink]
        elif check:
            # An empty prediction is a vote against a boundary. None
            # means the model was unavailable or deliberately skipped.
            predictions = predict()
            if predictions is not None:
                candidates = _reconcile(ranked, _rank(predictions))
                if (
                    bars >= 3
                    and candidates
                    and candidates[0].method == "model"
                    and candidates[0].area < 0.075
                    and candidates[0].support < 0.2
                    and candidates[0].quality < 0.94
                ):
                    candidates = []
                if not ranked and len(candidates) == 1:
                    p = candidates[0]
                    if (
                        p.method == "model"
                        and p.quality < 0.9
                        and p.support < 0.2
                        and p.contrast < 20
                        and _unbacked_arc(grid.image, p.mask)
                    ):
                        candidates = []
    return select(
        grid,
        candidates,
        tolerance,
        guided=tap is not None or hints.target_rgb is not None,
        engine=engine or ("tap-fill" if tap is not None else None),
    )


def from_probability(grid, probability, threshold, hints):
    candidates = []
    point = grid.point(hints.seed_point)
    for mask, score in native.learned(probability, threshold):
        if point is not None and not mask[point[1], point[0]]:
            continue
        color = tuple(round(c) for c in cv2.mean(grid.image, mask=mask)[:3])
        candidates.append(Proposal.measured(grid, mask, "model", color, score, score, score, False))
    if hints.target_rgb is not None:
        candidates.sort(key=lambda p: sum((a - b) ** 2 for a, b in zip(p.color, hints.target_rgb)))
        candidates = candidates[:1]
    return candidates
