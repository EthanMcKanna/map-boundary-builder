"""Register north-up maps against a small index of public OSM road geometry."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
import json
import re

import cv2
import numpy as np

from .georef_transform import GeoreferenceTransform, lonlat_to_mercator, mercator_to_lonlat
from .georeference import GeoreferenceResult, confidence_from_fit
from .ocr import OcrLabel
from .osm_roads import RoadMatchResult

ATLAS = resources.files("map_boundary_builder").joinpath("road_atlas.npz")
GRID = 192
PAD = 12


@dataclass(frozen=True)
class Peak:
    city: str
    score: float
    # Center and longest side in pixels of the coarse reference grid.
    x: float
    y: float
    span: float


@lru_cache(maxsize=1)
def _metadata():
    with ATLAS.open("rb") as file, np.load(file) as atlas:
        data = json.loads(str(atlas["metadata"]))
    return data["resolution"], {entry["city"]: entry for entry in data["cities"]}


@lru_cache(maxsize=3)
def _tile(city: str) -> np.ndarray:
    with ATLAS.open("rb") as file, np.load(file) as atlas:
        return atlas[city]


def _smooth(image, size, sigma):
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(resized.astype(np.float32), (5, 5), sigma)


@lru_cache(maxsize=16)
def _coarse(city: str) -> np.ndarray:
    return np.pad(_smooth(_tile(city), (GRID, GRID), 0.65), PAD)


@lru_cache(maxsize=16)
def _road_integral(city: str) -> np.ndarray:
    return cv2.integral((_coarse(city) >= 1).astype(np.uint8))


def _mask_empty_windows(scores, city, w, h):
    # On x86, normalized correlation can round to 1 on nearly constant
    # windows. Count actual road support before choosing either peak.
    integral = _road_integral(city)
    counts = integral[h:, w:] - integral[:-h, w:]
    counts -= integral[h:, :-w]
    counts += integral[:-h, :-w]
    scores[counts < w * h * 0.01] = -1


def _features(rgb: np.ndarray) -> np.ndarray:
    scale = min(1.0, 512 / max(rgb.shape[:2]))
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    # Thin strokes stand out against either polarity of slowly varying fill.
    # Clipping limits the influence of text, badges and the service outline.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    op = cv2.MORPH_TOPHAT if gray.mean() < 128 else cv2.MORPH_BLACKHAT
    return np.minimum(cv2.morphologyEx(gray, op, kernel), 18).astype(np.float32)


def _size(shape, span):
    h, w = shape
    ratio = span / max(h, w)
    return round(w * ratio), round(h * ratio)


def _search(features, cities):
    # Compare all translations in one correlation map per scale. Penalize
    # small templates where an accidental agreement is more likely.
    reduced = cv2.resize(features, _size(features.shape, 192), interpolation=cv2.INTER_AREA)
    peaks = []
    for span in np.geomspace(22, 144, 25):
        w, h = _size(features.shape, span)
        template = _smooth(reduced, (w, h), 0.65)
        if template.std() < 0.1:
            continue
        for city in cities:
            scores = cv2.matchTemplate(_coarse(city), template, cv2.TM_CCOEFF_NORMED)
            if scores.max() <= 0.38:
                continue
            _mask_empty_windows(scores, city, w, h)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score > 0.38:
                # Keep a competing location even at the very same zoom.
                radius = max(3, round(span * 0.10))
                scores[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1] = -1
                _, other, _, (u, v) = cv2.minMaxLoc(scores)
                if other > score - 0.10:
                    peaks.append(Peak(city, other, u + w / 2 - PAD, v + h / 2 - PAD, max(w, h)))
                peaks.append(Peak(city, score, x + w / 2 - PAD, y + h / 2 - PAD, max(w, h)))
    peaks.sort(key=lambda p: p.score * min(1, p.span / 52), reverse=True)
    candidates = []
    for p in peaks:
        if not (0 < p.x < GRID and 0 < p.y < GRID):
            continue
        if p.score < peaks[0].score - 0.14:
            continue
        if all(q.city != p.city or max(abs(q.x - p.x), abs(q.y - p.y), abs(q.span - p.span)) > 0.10 * p.span
               for q in candidates):
            candidates.append(p)
            if len(candidates) == 3:
                break
    return candidates


def _refine(features, peak):
    tile = _tile(peak.city)
    factor = len(tile) / GRID
    length = round(1.22 * peak.span * factor)
    center = (peak.x * factor - 0.5, peak.y * factor - 0.5)
    crop = cv2.getRectSubPix(tile, (length, length), center)
    size = 224
    reference = _smooth(crop, (size, size), 1.0)
    step = length / (factor * size)
    best = None
    # Pre-filter once so each scale adjustment is just a bilinear sample.
    source = cv2.GaussianBlur(features, (5, 5), max(features.shape) / 370)
    for span in range(172, 197, 2):
        w, h = _size(features.shape, span)
        template = cv2.resize(source, (w, h), interpolation=cv2.INTER_LINEAR)
        scores = cv2.matchTemplate(reference, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if best is None or score > best.score:
            best = Peak(
                peak.city, score, peak.x + (x + (w - size) / 2) * step,
                peak.y + (y + (h - size) / 2) * step, span * step,
            )
            origin = (x, y)
            target = template
    return best, reference, target, origin, step, cv2.countNonZero(crop)


def _align_patches(peak, reference, target, origin, step):
    """Measure local offsets independently and polish north-up scale/translation."""
    h, w = target.shape
    radius = 6
    pairs = []
    for j in range(4):
        top, bottom = h * j // 4, h * (j + 1) // 4
        for i in range(4):
            left, right = w * i // 4, w * (i + 1) // 4
            patch = target[top:bottom, left:right]
            if patch.std() < 0.25:
                continue
            x, y = origin
            search = reference[y + top - radius:y + bottom + radius, x + left - radius:x + right + radius]
            if search.shape != (patch.shape[0] + 2 * radius, patch.shape[1] + 2 * radius):
                continue
            scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(scores)
            if score < 0.45 or max(abs(u - radius), abs(v - radius)) > 3:
                continue
            # Reject straight streets that constrain only one axis.
            scores[max(0, v - 2):v + 3, max(0, u - 2):u + 3] = -1
            if scores.max() > score - 0.06:
                continue
            pairs.append(((left + right - w) / 2, (top + bottom - h) / 2, u - radius, v - radius))
    if len(pairs) < 5:
        return None
    points, offsets = np.hsplit(np.asarray(pairs), 2)
    centered = points - points.mean(axis=0)
    if np.any(np.ptp(points, axis=0) < np.array([w, h]) * 0.45):
        return None
    delta = float((centered * offsets).sum() / (centered ** 2).sum())
    shift = np.median(offsets - points * delta, axis=0)
    errors = np.linalg.norm(offsets - points * delta - shift, axis=1)
    if abs(delta) > 0.02 or np.quantile(errors, 0.9) > 2.5:
        return None
    refined = Peak(
        peak.city, peak.score, peak.x + float(shift[0]) * step,
        peak.y + float(shift[1]) * step, peak.span * (1 + delta),
    )
    return refined, errors * step


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def _candidates(labels: tuple[OcrLabel, ...], city: str | None) -> list[str]:
    _, entries = _metadata()
    names = {_normalize(city)} if city else {_normalize(l.text) for l in labels if l.confidence >= 75}
    matches = []
    for name, entry in entries.items():
        aliases = (name, f"{name} {entry['code']}", f"{name} {entry['region']}")
        if any(_normalize(alias) in names for alias in aliases):
            matches.append(name)
    if matches or city:
        return matches
    # No readable title. Bound the global search to genuinely sparse maps.
    return list(entries) if len(labels) <= 8 else []


def fit_roads(
    rgb: np.ndarray, labels: tuple[OcrLabel, ...], city: str | None,
) -> GeoreferenceResult | None:
    height, width = rgb.shape[:2]
    if min(height, width) < 192 or min(height, width) < 0.4 * max(width, height):
        return None
    candidates = _candidates(labels, city)
    if not candidates:
        return None
    features = _features(rgb)
    if np.count_nonzero(features >= 5) < features.size * 0.015:
        return None
    matches = [_refine(features, p) for p in _search(features, candidates)]
    if not matches:
        return None
    matches.sort(key=lambda match: match[0].score, reverse=True)
    peak, reference, target, origin, step, samples = matches[0]
    # Global correlation alone can be dominated by one highway or a coast.
    # Require spatial support and reject near-ties with another placement.
    if peak.score < 0.50:
        return None
    if len(matches) > 1 and peak.score - matches[1][0].score < 0.07:
        return None
    aligned = _align_patches(peak, reference, target, origin, step)
    if aligned is None:
        return None
    peak, errors = aligned
    resolution, entries = _metadata()
    x, y = lonlat_to_mercator(*entries[peak.city]["center"])
    factor = len(_tile(peak.city)) / GRID
    # cv2.resize maps pixel centers with a half-pixel offset. The atlas
    # builder places the geographic origin at integer index side // 2.
    x += ((peak.x - GRID / 2) * factor - 0.5) * resolution
    y -= ((peak.y - GRID / 2) * factor - 0.5) * resolution
    lon, lat = mercator_to_lonlat(x, y)
    median, p90 = np.quantile(errors * factor * resolution, [0.5, 0.9])
    # The correlation bounds confidence even when the patch residuals
    # quantize to zero. It is a ranking score, not a calibrated probability.
    confidence = confidence_from_fit(len(errors), 16, median, p90)
    transform = GeoreferenceTransform(
        city=peak.city, lon=lon, lat=lat, origin_x_ratio=0.5, origin_y_ratio=0.5,
        meters_per_pixel=peak.span * factor * resolution / max(width, height),
        rotation_radians=0.0, confidence=min(confidence, peak.score ** 0.5), source="osm-road-correlation",
    )
    return GeoreferenceResult(
        transform=transform, control_points=[], residual_median_m=float(median), residual_p90_m=float(p90),
        road_match=RoadMatchResult(transform, peak.score, samples, tie_points=len(errors)),
    )
