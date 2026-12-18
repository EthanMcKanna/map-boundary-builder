"""Boundary proposals in the coordinate system of the original image.

The inference grid, connected components and directed pixel edges stay in
native code. Only the few plausible objects cross the Python boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from math import isfinite

import _boundary_native as native
import cv2
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon

from .coating import (
    corner_endpoints,
    faded_outline,
    reconstruct,
    stroke_envelope,
    unbroken_tint,
)
from .extract import ExtractionResult
from .resample import area_resize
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
            size = (
                max(1, round((right - x) * scale)),
                max(1, round((bottom - y) * scale)),
            )
            image = area_resize(image, size)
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


def vectorize(mask, tolerance, *, labels=None):
    """Keep the shell/hole tree intact even when a narrow neck simplifies away."""
    for epsilon in dict.fromkeys((tolerance, tolerance * 0.35, 0.0)):
        rings = native.contours(mask, epsilon, labels)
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


def _refine_outline(grid, mask, geometry, *, allow_tonal=False, allow_transition=False):
    """Measure the visible stroke in the source pixels, including thin oblique edges."""
    x, y, right, bottom = grid.window
    if (
        min(right - x, bottom - y) < 120
        or (right - x) * (bottom - y) > 12_000_000
        or geometry.area < 0.025 * (right - x) * (bottom - y)
        or shapely.get_num_coordinates(geometry) > 4096
    ):
        return mask, geometry, None
    parts = list(shapely.get_parts(geometry))
    k = max(range(len(parts)), key=lambda i: parts[i].area)
    body = parts[k]

    def local(ring):
        return (shapely.get_coordinates(ring) - [x, y]).tolist()

    holes = list(body.interiors)
    probes = [local(ring) for ring in holes] if len(holes) <= 32 else []
    fit = native.outline(
        grid.source, local(body.exterior), probes, allow_tonal, corner_endpoints, allow_transition
    )
    if fit is None:
        return mask, geometry, None
    vertices, support, traced = fit
    exterior = np.asarray(vertices) + [x, y]
    refined = Polygon(exterior, holes)
    if not refined.is_valid or refined.is_empty:
        return mask, geometry, None
    common = body.intersection(refined).area
    if common < 0.84 * (refined.area + body.area - common):
        return mask, geometry, None
    # A thin line can disappear behind a word at a sharp corner.
    # Tracing straight across the word loses little area but moves
    # the corner a long way. Keep the surface estimate in that case.
    side = min(right - x, bottom - y)
    if (
        side <= 384
        and support < 0.94
        and body.exterior.hausdorff_distance(refined.exterior) > 0.05 * side
    ):
        return mask, geometry, None
    parts[k] = refined
    result = parts[0] if len(parts) == 1 else MultiPolygon(parts)
    if not result.is_valid:
        return mask, geometry, None
    for idx, points in traced:
        previous = Polygon(holes[idx])
        updated = Polygon(np.asarray(points) + [x, y])
        if not updated.is_valid or updated.is_empty:
            continue
        overlap = previous.intersection(updated).area
        if overlap > 0.78 * (previous.area + updated.area - overlap):
            holes[idx] = updated.exterior
    if holes and len(parts) == 1 and len(holes) <= 8 and support >= 0.90:
        # A park under the wash can have the same hue as bare land. Keep
        # every traced inner rim. For unlined openings require the observed
        # colour shift to repeat in terrain outside the measured perimeter.
        scale = np.array(grid.image.shape[1::-1]) / [right - x, bottom - y]

        def stencil(points):
            path = np.rint((points - [x, y] + 0.5) * scale - 0.5).astype(np.int32)
            return cv2.fillPoly(np.zeros(grid.image.shape[:2], np.uint8), [path], 1)

        surface = stencil(exterior)
        lined = {idx for idx, _ in traced}
        holes = [
            ring
            for j, ring in enumerate(holes)
            if j in lined
            or not native.shared_tint(
                grid.image, surface, stencil(shapely.get_coordinates(ring)), enclosed=True
            )
        ]
    if traced or len(holes) != len(body.interiors):
        parts[k] = Polygon(exterior, holes)
        adjusted = parts[0] if len(parts) == 1 else MultiPolygon(parts)
        if adjusted.is_valid:
            result = adjusted
        else:
            parts[k] = refined
    # Redraw the same rings for overlays and previews. Interior exclusions
    # and disconnected components remain independent of the outside line.
    return _rasterize(parts, mask.shape), result, round(support, 4)


def _rasterize(parts, shape):
    rings = [
        np.rint(shapely.get_coordinates(ring) * 16).astype(np.int32)
        for poly in parts
        for ring in (poly.exterior, *poly.interiors)
    ]
    pixels = cv2.fillPoly(np.zeros(shape, np.uint8), rings, 1, shift=4)
    return pixels.view(np.bool_)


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
            self.method == "fill"
            and (self.evidence < 0.16 and self.quality < 0.825 or self.quality < 0.735)
        )

    def _shares_edge(self, other):
        """A small adjacent zone can be just as explicit as a large one."""
        if (
            self.method not in ("fill", "bordered")
            or other.method not in ("fill", "bordered")
            or min(self.density, other.density, self.support, other.support) < 0.74
            or min(self.evidence, other.evidence) < 0.64
            or min(self.quality, other.quality) < 0.81
            or min(max(p.color) - min(p.color) for p in (self, other)) < 42
            or max(abs(a - b) for a, b in zip(self.color, other.color)) < 24
        ):
            return False
        # Measure a common seam. Point contacts, unrelated swatches and
        # two estimates of the same footprint do not count.
        if (
            cv2.countNonZero(cv2.bitwise_and(self.mask, other.mask))
            > 0.08 * other.area * self.mask.size
        ):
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
            or other.density < (0.17 if other.method == "blocks" else 0.68)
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
            self.method != "wash"
            or self.color[0] > self.color[2]
            and other.color[0] < other.color[2]
        ):
            return False
        if other.compact > 0.94 and self.compact < 0.9 and other.area < 0.55 * self.area:
            return False
        # Smooth shading on a basemap can cover as much area as the zone
        # itself. Require some boundary support or contrast before offering
        # that patch alongside a sharply defined fill.
        if (
            self.method == other.method == "fill"
            and min(self.support, self.density) > 0.90
            and self.contrast > 45
            and other.support < 0.4
            and other.evidence < 0.30
            and other.contrast < 25
            and other.noise < 0.015
        ):
            return False
        return not (other.evidence < 0.4 * self.evidence and other.method != self.method)

    def result(self, grid, simplify_px, engine=None, *, single=True, neutral_rim=False):
        x, y, right, bottom = grid.window
        scale = max((right - x) / self.mask.shape[1], (bottom - y) / self.mask.shape[0])
        tolerance = min(simplify_px / scale, max(1.0, min(self.mask.shape) / 420))
        # In a clearly repeated grid, the light pixels between parcels
        # are streets. A second estimate based on a continuous wash must
        # show a visible rim before it can change these boundaries.
        delineated = (
            self.method == "bordered" and self.support > 0.86 and self.density > 0.90
        ) or (
            self.method == "blocks"
            and (self.evidence > 0.8 or min(self.evidence, self.texture, self.support) > 0.65)
        )
        color = self.color if self.method == "fill" else None
        inferred = None
        if single:
            inferred = reconstruct(
                grid.image, self.mask, color=color, bordered=self.method == "bordered"
            )
        pixels = self.mask if inferred is None else inferred.mask
        geometry = vectorize(pixels, tolerance)
        # A visible word can split a translucent overlay into little
        # windows of bare map. Check only masks with interior rings.
        repaired = None
        if self.method != "district" and any(
            part.interiors for part in shapely.get_parts(geometry)
        ):
            repaired = native.restore(grid.image, pixels)
            if repaired is not None:
                pixels, _ = repaired
                geometry = vectorize(pixels, tolerance)
        mask, geometry = grid.expand(pixels, geometry)
        # A district shares its seam with its neighbour. Moving either
        # boundary independently would introduce overlaps or gaps.
        outline = None
        if self.method != "district":
            mask, geometry, outline = _refine_outline(
                grid,
                mask,
                geometry,
                # A step can be a divider between touching districts.
                # Use it as the outside edge only on an isolated fill.
                allow_transition=single and self.method == "fill",
                allow_tonal=neutral_rim
                or (inferred is not None and self.method != "bordered")
                or (
                    single
                    and self.method in ("fill", "stroke")
                    and (min(grid.image.shape[:2]) <= 384 or max(self.color) - min(self.color) < 22)
                ),
            )
        if inferred is not None and outline is None:
            if inferred.needs_rim or delineated:
                return self.result(grid, simplify_px, engine, single=False)
            if self.method == "bordered":
                direct = self.result(grid, simplify_px, engine, single=False)
                if direct.diagnostics.get("outline_support"):
                    # The stroke measures the outside, even where the
                    # surface estimate stops at a word on the perimeter.
                    # It supplies no evidence about holes inside the ink.
                    # Keep the independently verified coating in there.
                    rim = direct.pixel_geometry
                    if (
                        isinstance(rim, Polygon)
                        and isinstance(geometry, Polygon)
                        and len(rim.interiors) > len(geometry.interiors)
                        and (
                            direct.diagnostics.get("occlusions_repaired")
                            or inferred.continuous_under(self.mask)
                        )
                    ):
                        fitted = Polygon(rim.exterior, geometry.interiors)
                        if fitted.is_valid and fitted.intersection(geometry).area > 0.95 * max(
                            fitted.area, geometry.area
                        ):
                            return self._finish(
                                grid,
                                _rasterize([fitted], mask.shape),
                                fitted,
                                engine,
                                direct.diagnostics["outline_support"],
                                inferred,
                                repaired,
                            )
                    return direct
        return self._finish(grid, mask, geometry, engine, outline, inferred, repaired)

    def _finish(self, grid, mask, geometry, engine, outline, inferred=None, repaired=None):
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
        if inferred is not None:
            details["coating_reconstructed"] = True
            if inferred.estimated_islands:
                details["estimated_islands"] = inferred.estimated_islands
        if repaired is not None:
            details["occlusions_repaired"] = repaired[1]
        if self.method == "blocks":
            details["block_support"] = round(self.evidence, 4)
        if outline is not None:
            details["outline_support"] = outline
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


def shared_results(grid, proposals, simplify_px, engine=None):
    """Treat the pixels as faces of a single subdivision during simplification."""
    if not (isfinite(simplify_px) and simplify_px >= 0):
        raise ValueError("Simplification must be finite and non-negative")
    labels = np.zeros(grid.image.shape[:2], np.uint8)
    for i, p in enumerate(proposals, 1):
        if cv2.countNonZero(cv2.bitwise_and(labels, labels, mask=p.mask)):
            raise ValueError("Districts overlap")
        labels[p.mask.view(np.bool_)] = i
    x, y, right, bottom = grid.window
    h, w = labels.shape
    scale = max((right - x) / w, (bottom - y) / h)
    tolerance = min(simplify_px / scale, max(1.0, min(w, h) / 420))
    # Very short necks can pinch off if a shortcut crosses another arc.
    # In that case retry the entire subdivision at the same finer tolerance.
    for epsilon in dict.fromkeys((tolerance, tolerance * 0.35, 0.0)):
        shapes = [vectorize(p.mask, epsilon, labels=labels) for p in proposals]
        if shapely.coverage_is_valid(shapes):
            return [
                p._finish(grid, *grid.expand(p.mask, shape), engine, None)
                for p, shape in zip(proposals, shapes)
            ]
    raise ValueError("Unable to trace districts consistently")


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
        if first.method == other.method and first.method in {"stroke", "outline"}:
            # Neighbouring blocks of a street map can also be closed loops.
            # Bypass the foreground check only for clearly coloured ink.
            saturation = min(max(p.color) - min(p.color) for p in (first, other))
            if (
                saturation < (17 if first.method == "outline" else 48)
                or min(first.density, other.density) <= 0.84
            ):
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
        and (p.texture > 0.045 or (p.support > 0.9 and p.evidence > 0.70 and p.quality > 0.90))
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
        area > 0.88 * cv2.countNonZero(union)
        and area < 0.94 * extent
        and extent < 0.97 * np.pi * radius**2
    )


def _panels(choices):
    if len(choices) < 2:
        return False
    p = choices[0]
    width = p.mask.shape[1]
    # A column of neutral cards may not contain text at all. Require
    # both margins to repeat, with space for a caption between cards.
    if len(choices) >= 3 and all(
        q.method == "fill" and max(q.color) - min(q.color) < 16 and q.compact > 0.88
        for q in choices[:3]
    ):
        boxes = sorted((cv2.boundingRect(q.mask) for q in choices[:3]), key=lambda b: b[1])
        x0, _, w0, _ = boxes[0]
        return (
            w0 > 0.65 * width
            and all(abs(x - x0) + abs(w - w0) < 0.05 * width for x, _, w, _ in boxes)
            and all(a[1] + a[3] < b[1] for a, b in pairwise(boxes))
        )
    # Repeated unbacked loops on otherwise smooth panels often come
    # from the axes and strokes of a line chart.
    return (
        p.method == "stroke"
        and p.surroundings < 0.2
        and p.texture < 0.2
        and all(q.method == "stroke" and q.support < 0.12 and q.contrast < 35 for q in choices[:2])
        and cv2.boundingRect(p.mask)[2] > 0.5 * width
    )


def _chart_baseline(p):
    if (
        p.method not in {"fill", "wash", "stroke", "outline"}
        or p.texture > (0.32 if p.noise < 0.12 else 0.21)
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
    # A skyline or a patch of shadow can close a loop in a smooth
    # photograph. Ask for independent evidence before tracing it.
    if p.area < 0.12 and p.support < 0.60 and p.texture < 0.065 and p.surroundings < 0.05:
        return True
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
    # A wide paint step enclosing the same street texture as the
    # surroundings is strong evidence even on a very sparse map.
    # A foreground model can split this surface at every crossing.
    if (
        len(choices) == 1
        and p.method == "fill"
        and p.area > 0.10
        and p.edge < 0.01
        and min(p.support, p.quality, p.density) > 0.95
        and min(p.texture, p.surroundings) > 0.075
        and 0.6 * p.surroundings < p.texture < 1.6 * p.surroundings
        and max(p.color) - min(p.color) >= 24
    ):
        return False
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
        return (
            p.quality < 0.80
            or (p.area > 0.53 and p.edge > 0.02)
            or (p.density < 0.6 and p.edge > 0.04)
        )
    if p.method in ("stroke", "outline"):
        return (
            p.edge > 0.035
            and p.density < 0.96
            or (p.area < 0.21 and (len(choices) > 1 or p.contrast < 25))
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
    if (
        p.density < 0.9
        and p.contrast < 110
        and p.variation < 18
        or p.compact < 0.32
        and p.contrast < 100
    ):
        return True
    return (
        p.surroundings > 0.095
        and any(c.method == "fill" and c.area > 0.015 for c in choices[1:])
        and p.area < 0.35
    )


def _panel_item(bars, lead, votes):
    """Distinguish floating controls and open routes from supported regions."""
    if bars < 2:
        return False
    if (
        lead.area < 0.025
        and lead.quality < 0.94
        and (lead.support < 0.4 or (bars >= 5 and lead.method == "model"))
    ):
        return True
    if bars < 3:
        return False
    if lead.method == "fill":
        # The local colour trace can be excellent on a rounded button.
        return lead.area < 0.04 and lead.compact > 0.8 and bool(votes) and votes[0].support < 0.15
    if lead.method == "wash" and (lead.support < 0.2 or (lead.edge > 0.02 and lead.contrast < 30)):
        # A floating panel often sits above a strip of coastline or a
        # muted street network. Check for independent support at its scale.
        return bool(votes) and votes[0].support < 0.15 and votes[0].area < lead.area / 2
    if lead.method == "model" and lead.area < 0.05 and lead.contrast < 25 and lead.quality < 0.95:
        return True
    if lead.area >= 0.075 or lead.support >= 0.35:
        return False
    if lead.method == "model":
        return lead.quality < 0.94 or lead.contrast < 30
    return lead.method in ("stroke", "outline") and lead.contrast < 12 and lead.support < 0.1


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


def _dominant_stroke(image, outline, votes):
    """Check for one consistent pen surrounded by much fainter streets."""
    if (
        outline.area < 0.075
        or outline.compact > 0.85
        or outline.texture < 0.035
        or outline.surroundings < 0.018
        or any(p.quality > 0.96 or p.support > 0.53 or p.contrast > 74 for p in votes)
    ):
        return False
    tone = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if np.median(tone[::8, ::8]) < 128:
        tone = 255 - tone
    edge = cv2.morphologyEx(outline.mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    sample = cv2.erode(tone, np.ones((5, 5), np.uint8))[edge != 0]
    dark, light = np.percentile(sample, (10, 93))
    paper = np.median(tone[::8, ::8])
    if light - dark > 29 or paper - light < 68:
        return False
    # Another equally clear line elsewhere is independent evidence. A
    # label or a small group of icons can share the pen but will not
    # account for much of its length.
    ink = np.uint8(tone < light + 0.22 * (paper - light))
    near = cv2.dilate(edge, np.ones((13, 13), np.uint8))
    return cv2.countNonZero(ink & near) >= 0.64 * cv2.countNonZero(ink)


def _enclosed_predictions(grid, ranked, votes, tolerance):
    """Check whether weak predictions are just pieces of one closed stroke."""
    if len(ranked) != 1:
        return None
    outline = ranked[0]
    if (
        outline.method != "stroke"
        or outline.edge > 0.01
        or outline.density < 0.95
        or outline.quality < 0.90
        or outline.evidence < 0.94
    ):
        return None
    fragments = len(votes) >= 2 and all(
        p.quality <= 0.92
        and p.area <= 0.50 * outline.area
        and cv2.countNonZero(p.mask & outline.mask) >= 0.95 * p.area * p.mask.size
        for p in votes
    )
    if not fragments and not _dominant_stroke(grid.image, outline, votes):
        return None
    try:
        result = outline.result(grid, tolerance)
    except ValueError:
        return None
    if result.diagnostics.get("outline_support", 0) < 0.94:
        return None
    return result


def _rank(candidates, guided=False):
    def score(c):
        # A very faint tint on the entire land layer can be more
        # contiguous than the actual overlay. Distinguish them by the
        # fraction of the contour with a measurable change of colour.
        background = 0.15 * max(0.0, 0.72 - c.support) if c.method == "wash" and not guided else 0.0
        return c.quality + 0.07 * min(1.0, c.area / 0.12) - 0.35 * c.edge - background

    return sorted((c for c in candidates if guided or c.plausible()), key=score, reverse=True)


def _enclosing_rim(grid, choices, tolerance, engine, *, partial=False):
    """Distinguish fragments of a single overlay from independent regions."""
    if any(p._shares_edge(q) for i, p in enumerate(choices) for q in choices[i + 1 :]):
        return None
    if sum(p.support > 0.82 and p.density > 0.90 and p.method == "bordered" for p in choices) > 1:
        return None
    prior = stroke_envelope(grid.image)
    if prior is None:
        return None
    survey = reconstruct(grid.image, prior, survey_rim=True)
    if survey is None:
        return None
    mask, color = survey.mask, survey.color
    if partial and (
        cv2.countNonZero(mask) < 1.25 * cv2.countNonZero(choices[0].mask)
        or not native.shared_tint(grid.image, mask)
    ):
        return None
    # An unfilled loop inside the tint can be an exclusion. Only count
    # it as such if the measured hole explains the complete stroke and
    # its interior has little support as a filled object.
    gaps = None
    terrain = False
    for item in choices:
        size = cv2.countNonZero(item.mask)
        common = cv2.countNonZero(cv2.bitwise_and(mask, item.mask))
        if common >= 0.67 * size:
            continue
        if (
            item is not choices[0]
            and item.method in ("fill", "blocks")
            and common < 0.04 * size
            and native.shared_tint(grid.image, mask, item.mask)
        ):
            terrain = True
            continue
        if item.method != "stroke" or item.support > 0.25 or common > 0.3 * size:
            return None
        if gaps is None:
            paths, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            gaps = np.zeros_like(mask)
            for j in range(len(paths)):
                if tree[0, j, 3] >= 0:
                    cv2.drawContours(gaps, paths, j, 1, -1)
        if cv2.countNonZero(cv2.bitwise_and(gaps, item.mask)) < 0.88 * size:
            return None
    lead = choices[0]
    merged = Proposal.measured(
        grid, mask, "bordered", color, lead.quality, lead.density, lead.evidence, False
    )
    try:
        result = merged.result(grid, tolerance, engine, single=False)
    except ValueError:
        return None
    support = result.diagnostics.get("outline_support")
    if not support or ((terrain or partial) and support < 0.91):
        return None
    result.diagnostics["coating_reconstructed"] = True
    if survey.estimated_islands:
        result.diagnostics["estimated_islands"] = survey.estimated_islands
    return result


def _continuous_layer(grid, lead, peers):
    """Recover a single outlined tint split into modes by a dense road network."""
    if (
        lead.method not in ("fill", "stroke", "bordered")
        or (lead.method == "bordered" and not peers)
        or lead.area < 0.08
        or lead.support > 0.73
        or lead.density < 0.78
        or lead.quality < 0.90
        or lead.grouped
        or max(lead.color) - min(lead.color) < 40
        or any(
            p.method not in ("fill", "bordered")
            or p.grouped
            or max(abs(a - b) for a, b in zip(lead.color, p.color)) > 28
            for p in peers
        )
    ):
        return None
    mask = unbroken_tint(grid.image, lead.mask)
    if mask is None:
        return None
    # Allow the original edge to reach the far side of the ink. Reject
    # a competing patch which extends past the stroke itself.
    band = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    if any(
        cv2.countNonZero(band & part.mask) < 0.98 * part.area * mask.size
        for part in (lead, *peers)
    ):
        return None
    color = tuple(round(c) for c in cv2.mean(grid.image, mask)[:3])
    return Proposal.measured(
        grid, mask, "fill", color, lead.quality, lead.density, lead.evidence, False
    )


def select(grid, candidates, tolerance, *, guided=False, engine=None):
    if not (isfinite(tolerance) and tolerance >= 0):
        raise ValueError("Simplification must be finite and non-negative")
    ranked = _rank(candidates, guided)
    if not ranked:
        return None
    lead = ranked[0]
    peers = [] if guided else [p for p in ranked[1:] if lead.peer(p)]
    if not guided and engine is None:
        combined = _continuous_layer(grid, lead, peers)
        if combined is not None:
            try:
                result = combined.result(grid, tolerance, single=False, neutral_rim=True)
            except ValueError:
                pass
            else:
                if result.diagnostics.get("outline_support", 0) >= 0.90:
                    result.diagnostics["continuous_layer"] = True
                    return result
    single = not guided and not peers
    # A weak cluster of blocks can be just the portion of a larger
    # overlay drawn on top of parks. Check the visible enclosing line
    # before committing to the individual block outlines.
    survey = single and lead.method == "blocks" and lead.support < 0.5
    if peers or survey:
        resolved = _enclosing_rim(grid, [lead, *peers], tolerance, engine)
        if resolved is not None:
            return resolved
    selected = []
    for candidate in ranked:
        if selected and (guided or not ranked[0].peer(candidate)):
            continue
        try:
            selected.append(candidate.result(grid, tolerance, engine, single=single))
        except ValueError:
            continue
        if len(selected) >= 5:
            break
    if not selected:
        return None
    if single and not survey and not selected[0].diagnostics.get("outline_support"):
        # A road can split the overlay into fragments that each look
        # convincing on their own. Require a larger, independently traced
        # rim and evidence of the same wash over multiple backgrounds.
        partial = lead.support >= 0.80
        if partial and not (
            lead.method == "fill"
            and isinstance(selected[0].pixel_geometry, Polygon)
            and selected[0].pixel_geometry.interiors
        ):
            return selected[0]
        resolved = _enclosing_rim(grid, [lead], tolerance, engine, partial=partial)
        if resolved is not None:
            return resolved
        if lead.method == "fill" and selected[0].contour_count > 1:
            measured = faded_outline(grid.image, lead.mask)
            if measured:
                fit, support = measured
                corrected = Proposal.measured(
                    grid,
                    fit.mask,
                    lead.method,
                    fit.color,
                    lead.quality,
                    lead.density,
                    lead.evidence,
                    False,
                )
                try:
                    result = corrected.result(grid, tolerance, engine, single=False)
                except ValueError:
                    return selected[0]
                result.diagnostics.update(coating_reconstructed=True, rim_support=round(support, 4))
                if fit.estimated_islands:
                    result.diagnostics["estimated_islands"] = fit.estimated_islands
                return result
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
    if (
        ink.density < 0.93
        and ink.evidence < 0.96
        and not (ink.density >= 0.76 and ink.evidence >= 0.78 and ink.quality > 0.88)
    ):
        return None
    if ranked:
        # A grid of streets may consume most of a common grey pigment.
        # Its cells reach the frame, unlike the independently observed
        # closed line that the streets cross.
        if (
            p.method == "stroke"
            and p.edge < 0.005
            and p.density > 0.97
            and p.quality > 0.90
            and ink.edge > 0.025
            and ink.evidence < 0.94
        ):
            # A valid continuous zone can be clipped by the screen.
            # Only prefer the other trace if this one breaks into cells.
            faces = cv2.findContours(ink.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if len(faces) > 5:
                return p
        # Roads can split one saturated loop into several cells. Preserve
        # independent strokes beyond the rim, including different inks.
        for other in ranked[1:]:
            if (
                p.peer(other)
                and other.method == "stroke"
                and max(other.color) - min(other.color) >= 48
            ):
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


def _districts(grid, seed, tolerance, allow_model=None):
    if not native.district_sheet(grid.image):
        return None
    if seed is None and allow_model and not allow_model():
        return None
    from .detail import district_lines

    # Work at source resolution when possible. A shared boundary can
    # be a single pixel wide even when both areas have the same fill.
    if grid.source.shape != grid.image.shape:
        source = grid.source
        h, w = source.shape[:2]
        if max(h, w) > 1600:
            scale = 1600 / max(h, w)
            source = area_resize(source, (round(w * scale), round(h * scale)))
        grid = replace(grid, image=np.ascontiguousarray(source))
    lines = district_lines(grid.image)
    if lines is None:
        return None
    tap = grid.point(seed)
    rows = native.districts(grid.image, *(tap or (-1, -1)), lines)
    if not rows:
        return None
    if not (isfinite(tolerance) and tolerance >= 0):
        raise ValueError("Simplification must be finite and non-negative")
    try:
        proposals = [Proposal.measured(grid, *row) for row in rows]
        choices = shared_results(grid, proposals, tolerance)
    except ValueError:
        return None
    return replace(choices[0], alternatives=tuple(choices[1:]))


def _neutral_overlay(grid, allow_model):
    from .tonal import detect

    result = detect(grid, allow_model)
    if result is None:
        return None
    shape, support, step, fill, matching = result
    x, y, right, bottom = grid.window
    if x or y:
        shape = shapely.set_coordinates(shape, shapely.get_coordinates(shape) + [x, y])
    mask = _rasterize(shapely.get_parts(shape), (grid.height, grid.width))
    small = mask[y:bottom, x:right].view(np.uint8)
    if grid.image.shape[:2] != small.shape:
        small = cv2.resize(small, grid.image.shape[1::-1], interpolation=cv2.INTER_NEAREST_EXACT)
    quality = 0.6 * support + 0.4 * step
    proposal = Proposal.measured(
        grid,
        np.ascontiguousarray(small),
        "tone",
        (fill,) * 3,
        quality,
        cv2.mean(matching, small)[0],
        support,
        isinstance(shape, MultiPolygon),
    )
    return proposal._finish(grid, mask, shape, None, round(support, 4))


def propose(grid, hints, tolerance, *, engine=None, predict=None, allow_model=None):
    gradient = False
    bars = 0
    if predict and hints.target_rgb is None and hints.seed_point is None:
        if native.bare_network(grid.image):
            return None
        gradient = native.smooth_gradient(grid.image)
        # Repeated lines of small text can resemble a grid of city
        # blocks once the gaps between words have been downsampled.
        bars = native.text_bars(grid.image)
    if predict and hints.target_rgb is None and not gradient:
        if (
            hints.seed_point is None
            and bars < 5
            and native.parcel_texture(grid.image)
            and (allow_model is None or allow_model())
        ):
            from .parcels import detect

            result = detect(grid, tolerance)
            if result is not None:
                return result
        result = _districts(grid, hints.seed_point, tolerance, allow_model)
        if result is not None:
            return result
        if hints.seed_point is None:
            result = _neutral_overlay(grid, allow_model)
            if result is not None:
                return result
    tap = grid.point(hints.seed_point)
    items, paper, palette = native.propose(
        grid.image, tap, hints.target_rgb, PROPOSAL_THREADS, include_palette=True
    )
    candidates = [Proposal.measured(grid, *item) for item in items]
    if predict and tap is None and hints.target_rgb is None:
        ranked = _rank(candidates)
        dashboard = (
            not ranked
            or max(len(palette), len(ranked)) >= 2
            or (ranked[0].texture < 0.40 and ranked[0].surroundings < 0.28)
        ) and native.chart_geometry(grid.image)
        # A small stack can also be a legend. Only require verification
        # when the leading region has little support of its own.
        listed = bars >= 5 or gradient
        if bars >= 3 and ranked:
            lead = ranked[0]
            listed |= (
                (bars >= 4 and lead.area < 0.12 and not palette)
                or (lead.method == "fill" and lead.evidence < 0.5)
                or (lead.method in {"stroke", "outline", "wash"} and lead.support < 0.5)
                or (lead.area < 0.12 and lead.support < 0.6)
            )
        dashboard = dashboard or _panels(ranked)
        chart = dashboard or (
            bool(ranked)
            and _chart_baseline(ranked[0])
            and (len(ranked) > 1 or ranked[0].surroundings > 0.01)
        )
        if not chart and not listed:
            from .neighbors import detect

            partition = detect(grid, paper, palette, ranked, tolerance, allow_model)
            if partition is not None:
                return partition
        check = listed or chart or _needs_check(ranked)
        if (
            check
            and not listed
            and not dashboard
            and len(ranked) > 1
            and (chart or ranked[0].texture < 0.12)
            and _partition(ranked)
        ):
            check = False
        ink = None
        if not chart and not gradient:
            if bars < 3:
                ink = _ink_contour(grid, ranked, check)
            elif ranked and ranked[0].method == "stroke" and ranked[0].density > 0.97:
                # Several labels may align by chance. Require the stroke
                # and its exact-ink trace to enclose the same region.
                loop = _ink_contour(grid, ranked, check)
                if loop and loop.evidence > 0.97 and loop.density > 0.97:
                    lead = ranked[0]
                    common = cv2.countNonZero(cv2.bitwise_and(loop.mask, lead.mask))
                    if common >= 0.95 * max(loop.area, lead.area) * loop.mask.size:
                        ink = loop
        if ink:
            candidates = [ink]
        elif check:
            # An empty prediction is a vote against a boundary. None
            # means the model was unavailable or deliberately skipped.
            predictions = predict()
            if predictions is not None:
                votes = _rank(predictions)
                candidates = _reconcile(ranked, votes)
                if candidates and _panel_item(bars, candidates[0], votes):
                    candidates = []
                elif candidates is votes and bars < 2 and not dashboard:
                    measured = _enclosed_predictions(grid, ranked, votes, tolerance)
                    if measured is not None:
                        return measured
                if not ranked and len(candidates) == 1:
                    p = candidates[0]
                    if (
                        p.method == "model"
                        and p.quality < 0.9
                        and p.support < 0.2
                        and p.contrast < 20
                        and (
                            # Extremely sparse charts can have a line
                            # close to both sides of a small prediction.
                            (p.area < 0.04 and p.contrast < 8 and p.texture < 0.06)
                            or _unbacked_arc(grid.image, p.mask)
                        )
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
