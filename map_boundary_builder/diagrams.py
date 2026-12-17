"""Estimate a camera from labels, then verify it against visible roads.

A street label can sit anywhere along the named road. Retain its endpoints,
and measure the perpendicular displacement rather than using the midpoint
of the street as a geographic control. Only a separate ink match can authorize export.
"""

from __future__ import annotations

import re
from collections import defaultdict
from math import hypot
from pathlib import Path
from typing import NamedTuple

import _boundary_native as native
import numpy as np

from . import landmarks
from .alignment import Association, Estimate, _hint, key, placement
from .georef_transform import (
    EARTH_RADIUS_M,
    lonlat_to_mercator,
    mercator_to_lonlat,
    pixel_to_lonlat,
)
from .resources import cached_resource


def _world(arr):
    a = np.radians(arr.astype(np.float64) * 1e-5)
    a[:, 1::2] = np.arcsinh(np.tan(a[:, 1::2]))
    return a * EARTH_RADIUS_M


@cached_resource(maxsize=1)
def index():
    with np.load(Path(__file__).with_name("named_roads.npz")) as z:
        return z["keys"], z["segments"], z["regions"].tolist()


class Feature(NamedTuple):
    token: str
    box: int
    street: bool
    weight: float
    parts: np.ndarray


def collect(labels, city):
    centers = _hint(city)
    if city and "," in city and not centers:
        return []
    keys, lines, regions = index()
    boxes = defaultdict(list)
    explicit = set()
    for i, l in enumerate(labels[:260]):
        if l.confidence < 70:
            continue
        text = re.sub(r"^([NSEW])([A-Z][a-z]{2,})", r"\1 \2", l.text)
        street = landmarks.street_key(text)
        if street:
            explicit.add(i)
        street = street or landmarks.street_key(text, implicit=True)
        if street:
            boxes[street].append(i)
    data = defaultdict(list)
    for street, ids in boxes.items():
        hashed = np.uint64(landmarks.digest(street))
        l, r = keys["hash"].searchsorted(hashed), keys["hash"].searchsorted(hashed, side="right")
        for row in keys[l:r]:
            name = regions[row["region"]]
            begin, length = int(row["start"]), int(row["length"])
            selected = lines[begin : begin + length]
            if len(selected) > 420:
                selected = selected[np.linspace(0, len(selected) - 1, 420, dtype=int)]
            parts = _world(selected)
            for j in sorted(ids, key=lambda i: i not in explicit)[:2]:
                data[name].append(Feature(street, j, True, 1.0 if j in explicit else 0.55, parts))
    poi = landmarks.lookup(labels)
    ranked = []
    for name, features in data.items():
        if centers:
            x, y = features[0].parts[0, :2]
            if all(hypot(x - u, y - v) > 120_000 for u, v in centers):
                continue
        elif city and key(name) != key(city.partition(",")[0]):
            continue
        scores = {f.token: f.weight for f in features}
        if len(scores) < 2:
            continue
        for token, (ids, rows) in poi.get(name, {}).items():
            points = _world(np.column_stack((rows["lon"], rows["lat"])))
            parts = np.column_stack((points, points))
            weight = min(1.0, 0.45 + 0.04 * len(token)) / max(1.0, (len(rows) / 4) ** 0.35)
            for j in ids[:2]:
                features.append(Feature(token, j, False, weight, parts))
            scores[token] = max(scores.get(token, 0.0), weight)
        if len(scores) >= 4:
            ranked.append((sum(scores.values()), name, features))
    return sorted(ranked, reverse=True, key=lambda item: item[0])


def street_offsets(labels, w, h, pose):
    """Check explicit street captions against an independent image registration.

    A line fixes one dimension only. Measure distance to its closest
    segment, count each road once and keep these out of the point fit.
    """
    offsets = {}
    if sum(bool(landmarks.street_key(l.text)) for l in labels) < 3:
        return offsets
    for _, city, features in collect(labels, pose.city):
        if city != pose.city:
            continue
        for feature in features:
            if not feature.street or feature.weight < 1.0:
                continue
            label = labels[feature.box]
            projected = lonlat_to_mercator(*pixel_to_lonlat(label.x, label.y, w, h, pose))
            start = feature.parts[:, :2]
            street = feature.parts[:, 2:] - start
            delta = projected - start
            length2 = (street * street).sum(axis=1)
            fraction = np.clip((delta * street).sum(axis=1) / np.maximum(0.001, length2), 0, 1)
            distance = (
                np.linalg.norm(delta - fraction[:, None] * street, axis=1).min() / pose.meters_per_pixel
            )
            if distance <= min(0.015 * min(w, h), max(3.0, 0.65 * label.height)):
                offsets[feature.token] = min(float(distance), offsets.get(feature.token, float("inf")))
    return offsets


def solve(features, labels, w, h, *, mirror=False):
    unit = min(w, h)
    rows = []
    parts = []
    names = {}
    start = 0
    for f in features[:96]:
        if start + len(f.parts) > 10000:
            break
        l = labels[f.box]
        x = (l.x - w / 2) / unit
        y = (h / 2 - l.y) / unit
        if max(abs(x), abs(y)) > 5:
            return []
        rows.append(
            (
                -x if mirror else x,
                y,
                names.setdefault(f.token, len(names)),
                f.box,
                f.street,
                f.weight * l.confidence / 100,
                start,
                len(f.parts),
            )
        )
        parts.append(f.parts)
        start += len(f.parts)
    if len(rows) < 4:
        return []
    return native.diagram(np.asarray(rows), np.concatenate(parts))


def _estimates(groups, labels, w, h):
    for strength, region, features in groups:
        for u, v, x, y, score, hits in solve(features, labels, w, h):
            points = []
            errors = []
            for i, lonx, laty, error in hits:
                f = features[i]
                lon, lat = mercator_to_lonlat(lonx, laty)
                points.append(
                    Association(
                        f.box,
                        labels[f.box],
                        f.token,
                        lon,
                        lat,
                        "street" if f.street else "poi",
                        f.weight,
                        True,
                        region,
                    )
                )
                errors.append(error * min(w, h))
            a, b = u / min(w, h), v / min(w, h)
            positions = np.array([(p.label.x, p.label.y) for p in points])
            eig = np.linalg.eigvalsh(np.cov(positions.T, bias=True))
            minor, major = np.sqrt(np.maximum(0, eig))
            med, p90 = np.percentile(errors, [50, 90])
            s = Estimate(
                a,
                b,
                x - (w * a + h * b) * 0.5,
                y - (w * b - h * a) * 0.5,
                score,
                med,
                p90,
                0.0,
                minor,
                major,
                p90 + 0.1 * min(w, h),
                None,
                list(range(len(points))),
            )
            yield strength, region, s, points


def review(labels, w, h, city=None, minimum=3):
    """Suggest a starting point for manual alignment on schematic maps."""
    if len(labels) < max(4, minimum):
        return None
    groups = collect(labels, city)[:3]
    results = sorted(_estimates(groups, labels, w, h), key=lambda item: -item[2].score)
    if not results:
        return None
    total, region, s, points = results[0]
    short = min(w, h)
    # Implicit and repeated road names provide weak evidence. Require
    # several distinct, well dispersed names and a large share of the
    # available labels. A busy diagram offers many accidental alignments.
    if (
        len(points) < max(4, minimum)
        or sum(p.weight >= 0.7 for p in points) < 3
        or s.score < max(3.4, (0.50 if len(points) < 6 else 0.40) * total)
        or s.minor < 0.05 * short
        or s.major < 0.135 * short
    ):
        return None
    x, y = s.center(w, h)
    for _, other, t, _ in results[1:]:
        if t.score < 0.90 * s.score:
            break
        a, b = t.center(w, h)
        if (
            region != other
            or hypot(a - x, b - y) > 0.25 * s.scale * short
            or not 0.72 < t.scale / s.scale < 1.38
        ):
            return None
    # Long parallel streets can appear just as convincing after reflection.
    # Such a fit cannot even identify the side of town reliably.
    for _, _, features in groups:
        opposite = solve(features, labels, w, h, mirror=True)
        if opposite and opposite[0][4] >= 0.85 * s.score:
            return None
    return placement(s, points, region, "diagram-review", False, 0.4)


_STROKE_SIDE = 752


class StrokeMatch(NamedTuple):
    adjustment: tuple[float, float, float, float]
    names: int
    candidates: int
    probes: int
    agreement: float
    overall: float
    background: float
    median: float
    withheld_p90: float
    worst_shift: float
    last_step: float
    label_gap: float
    ink: list[tuple[float, float, float, float, float, float, float]]

    def deformation(self):
        # The search only allowed uniform scale and rotation. Diagnose
        # independent stretch and shear on a wider band of observations.
        # A systematic difference matters even when the closest strokes
        # happen to agree with the constrained model.
        x, y, nx, ny, name, offset, hit = np.asarray(self.ink).T
        x = (x - x.mean()) / _STROKE_SIDE
        y = (y - y.mean()) / _STROKE_SIDE
        # Projection of a general affine displacement onto each normal.
        design = np.column_stack((nx, ny, nx * x + ny * y, ny * x - nx * y, nx * x - ny * y, ny * x + nx * y))
        beta = np.linalg.lstsq(design, offset, rcond=None)[0]
        for scale in (3.0, 2.0, 1.5):
            weight = 1 / np.sqrt(1 + ((offset - design @ beta) / scale) ** 2)
            beta = np.linalg.lstsq(design * weight[:, None], offset * weight, rcond=None)[0]
        warp = float(np.linalg.norm(beta[-2:]))
        # A parallel grid may look exact because it cannot observe the
        # other axis. Test the weakest measurable affine direction, once
        # with every named road withheld.
        included = hit > 0
        a = np.column_stack((nx, ny, nx * x, nx * y, ny * x, ny * y))[included]
        gram = a.T @ a
        parts = [a[name[included] == i] for i in np.unique(name[included])]
        matrices = np.stack([gram, *[gram - m.T @ m for m in parts]])
        energy = np.maximum(0.0, np.linalg.eigvalsh(matrices)[:, 0])
        weakest = np.sqrt(energy / matrices.trace(axis1=1, axis2=2))
        return weakest[0], min(weakest[1:]), warp

    def usable(self):
        return (
            self.names >= 4
            and self.names >= 0.5 * self.candidates
            and self.agreement >= 0.59
            and self.overall > 0.5
            and self.median < 1.7
            and self.worst_shift <= 10
            and self.withheld_p90 <= 5
            and self.last_step < 6
            and self.label_gap < 18
        )

    def precise(self):
        return (
            self.names >= 5
            and self.names >= 0.72 * self.candidates
            and self.overall >= 0.72
            and self.agreement - self.background > 0.38
            and self.withheld_p90 < 3.25
            and self.worst_shift <= 6
            and self.last_step <= 2
            and self.label_gap < 13
        )


def _project_streets(labels, features, seed, w, h, ratio):
    # Project to screen coordinates once. The native search then operates
    # in small pixel units, avoiding loss of precision far from longitude 0.
    names = {}
    captions = []
    parts = []
    size = 0
    origin = complex(*seed.center(w, h))
    gain = complex(seed.real, seed.imag)
    for feature in features:
        if not feature.street:
            continue
        if feature.token not in names:
            if len(names) >= 20 or size + len(feature.parts) > 10000:
                continue
            index = names[feature.token] = len(names)
            path = feature.parts
            z = (path[:, 0::2] + 1j * path[:, 1::2] - origin) / gain
            xy = np.stack((z.real + w / 2, h / 2 - z.imag), axis=-1).reshape(-1, 4) * ratio
            parts.append(np.column_stack((np.full(len(path), index), xy)))
            size += len(path)
        label = labels[feature.box]
        captions.append((names[feature.token], label.x * ratio, label.y * ratio))
    if len(names) < 4:
        return None
    edges = np.vstack(parts)
    if not np.all(np.abs(edges) < 1e6):
        return None
    return np.asarray(captions, np.float32), edges.astype(np.float32)


def _reflection_competes(image, projected, labels, group, seed, seen, w, h, ratio):
    """Repeated grid lines may fit even when the drawing is backwards."""
    from dataclasses import replace

    import cv2

    flipped = cv2.flip(image, 1)

    def competes(inputs):
        alt = native.align_streets(flipped, *inputs) if inputs else None
        if not alt:
            return False
        other = StrokeMatch(*alt)
        return other.usable() and other.overall >= 0.94 * seen.overall and other.names >= 0.8 * seen.names

    # Independent of whether captions came from the reflected image or
    # were rendered upright as a separate layer.
    if competes(projected):
        return True
    reverse = [replace(label, x=w - 1 - label.x) for label in labels]
    candidate = next(_estimates([group], reverse, w, h), None)
    if candidate and candidate[2].score >= 0.78 * seed.score:
        return competes(_project_streets(reverse, group[2], candidate[2], w, h, ratio))
    return False


def align(rgb, labels, city=None):
    """Require visible, independently supported paths for street registration."""
    import cv2

    from .alignment import Placement, _named_center
    from .georef_transform import GeoreferenceTransform
    from .records import GeoreferenceResult, RoadMatchResult

    h, w = rgb.shape[:2]
    side = _STROKE_SIDE
    ratio = side / max(w, h)
    if len(labels) < 4 or ratio * min(w, h) < 80:
        return None
    groups = collect(labels, city)
    if not groups:
        return None
    strength, region, features = groups[0]
    if len({f.token for f in features if f.street}) < 4:
        return None
    if len(groups) > 1 and groups[1][0] > 0.85 * strength:
        return None
    best = next(_estimates(groups[:1], labels, w, h), None)
    if best is None:
        return None
    seed = best[2]
    projected = _project_streets(labels, features, seed, w, h, ratio)
    if projected is None:
        return None
    image = cv2.resize(rgb, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    result = native.align_streets(image, *projected)
    if not result:
        return None
    seen = StrokeMatch(*result)
    if not seen.usable():
        return None
    overall, withheld, warp = seen.deformation()
    if overall < 0.01:
        return None
    dx, dy, a, b = seen.adjustment
    # The optimizer moved street geometry onto image pixels. Invert it
    # before composing with the pixel-to-Mercator camera. Y points south.
    gain = complex(seed.real, seed.imag) / (1 + complex(a, -b) / side)
    center = complex(*seed.center(w, h)) - gain * complex(dx, -dy) / ratio
    lon, lat = mercator_to_lonlat(center.real, center.imag)
    precise = bool(seen.precise() and overall >= 0.032 and withheld >= 0.016 and warp <= 6.0)
    if precise and _reflection_competes(image, projected, labels, groups[0], seed, seen, w, h, ratio):
        return None
    name, basis = _named_center(labels, best[3], (center.real, center.imag), abs(gain) * max(w, h))
    if basis == "map_label":
        name, basis = region, "atlas"
    pose = GeoreferenceTransform(
        name,
        lon,
        lat,
        0.5,
        0.5,
        abs(gain),
        float(np.angle(gain)),
        0.87 if precise else 0.4,
        "named-street-alignment",
    )
    ink = tuple((x / ratio, y / ratio) for x, y, *tail in seen.ink if tail[-1])
    match = RoadMatchResult(pose, seen.overall, seen.probes, tie_points=seen.names, stroke_pixels=ink)
    units = abs(gain) / ratio
    fit = GeoreferenceResult(
        pose, [], seen.median * units, seen.withheld_p90 * units, match, city_basis=basis
    )
    return Placement(
        fit, precise, seen.names * seen.agreement, max(seen.withheld_p90, seen.worst_shift) / ratio
    )
