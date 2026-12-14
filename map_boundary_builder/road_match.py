"""Register near-north-up maps against a small index of public OSM road geometry."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import resources
import json
import re

import cv2
import numpy as np

from .georef_transform import GeoreferenceTransform, lonlat_to_mercator, mercator_to_lonlat, pixel_to_lonlat
from .georeference import GeoreferenceResult, confidence_from_fit, residual_median_p90
from .ocr import OcrLabel
from .osm_roads import RoadMatchResult

ATLAS = resources.files("map_boundary_builder").joinpath("road_atlas.npz")
GRID = 128
PAD = 8
STREET_SIDE = 416


@dataclass(frozen=True)
class Peak:
    city: str
    score: float
    # Center and longest side in pixels of the coarse reference grid.
    x: float
    y: float
    span: float
    rotation: float = 0.0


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


@lru_cache(maxsize=32)
def _coarse(city: str | tuple[str, int]) -> np.ndarray:
    if isinstance(city, tuple):
        name, zoom = city
        tile = _tile(name)
        center = len(tile) // 2
        half = center // zoom
        tile = tile[center - half:center + half, center - half:center + half]
    else:
        tile = _tile(city)
    return np.pad(_smooth(tile, (GRID, GRID), 0.65), PAD)


@lru_cache(maxsize=32)
def _road_integral(city: str | tuple[str, int]) -> np.ndarray:
    return cv2.integral((_coarse(city) >= 1).astype(np.uint8))


def _mask_empty_windows(scores, city, w, h):
    # On x86, normalized correlation can round to 1 on nearly constant
    # windows. Count actual road support before choosing either peak.
    integral = _road_integral(city)
    counts = _window_sums(integral, w, h)
    scores[counts < w * h * 0.01] = -1


def _features(rgb: np.ndarray, *, mixed: bool = False, suppress_ink: bool = False) -> np.ndarray:
    # Small map cards need a consistent stroke scale. Only resample the
    # feature raster so the transform still uses native pixel centers.
    size = max(rgb.shape[:2])
    scale = 352 / size if suppress_ink else min(1.0, 512 / size)
    method = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=method)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    # Thin strokes stand out against either polarity of slowly varying fill.
    # Clipping limits the influence of text, badges and the service outline.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    if mixed:
        # Light roads on a dark fill can cross into a pale basemap
        # where the same road becomes darker than the background.
        light = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        response = cv2.max(light, dark)
        if suppress_ink:
            # Limit the response along street edges by local contrast,
            # then suppress bold text and the rim, including antialiasing.
            background = cv2.GaussianBlur(gray, (15, 15), 3)
            local = cv2.min(response, cv2.absdiff(gray, background))
            response = cv2.addWeighted(response, 0.5, local, 0.5, 0)
            ground = int(np.median(gray))
            ink = gray < ground - 58 if ground >= 128 else gray > ground + 58
            response[cv2.dilate(ink.view(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
        return np.minimum(response, 18).astype(np.float32)
    op = cv2.MORPH_TOPHAT if gray.mean() < 128 else cv2.MORPH_BLACKHAT
    return np.minimum(cv2.morphologyEx(gray, op, kernel), 18).astype(np.float32)


def _size(shape, span):
    h, w = shape
    ratio = span / max(h, w)
    return round(w * ratio), round(h * ratio)


@lru_cache(maxsize=32)
def _atlas_statistics(city: str | tuple[str, int]):
    # The atlas is immutable. Reuse its frequency representation and window
    # statistics across scales and requests. Keep squared sums in float64
    # to avoid catastrophic cancellation in low-contrast neighborhoods.
    tile = _coarse(city)
    total, squares = cv2.integral2(tile, sdepth=cv2.CV_64F, sqdepth=cv2.CV_64F)
    return cv2.dft(tile), total, squares


def _window_sums(integral, w, h):
    result = cv2.subtract(integral[h:, w:], integral[:-h, w:])
    cv2.subtract(result, integral[h:, :-w], result)
    cv2.add(result, integral[:-h, :-w], result)
    return result


def _query_spectrum(template):
    # Subtract the query mean once. The dot product then cancels the
    # reference window's mean without centering each window separately.
    h, w = template.shape
    side = GRID + 2 * PAD
    query = np.zeros((side, side), dtype=np.float32)
    query[:h, :w] = template - template.mean(dtype=np.float64)
    query[:h, :w] /= cv2.norm(query)
    return cv2.dft(query)


def _correlate(city, spectrum, w, h):
    return _normalized_scores(_atlas_statistics(city), spectrum, w, h)


def _normalized_scores(stats, spectrum, w, h, min_energy=1.0):
    reference, total, squares = stats
    product = cv2.mulSpectrums(reference, spectrum, 0, conjB=True)
    rows = reference.shape[0] - h + 1
    correlation = cv2.idft(product, flags=cv2.DFT_SCALE, nonzeroRows=rows)
    # Only take windows fully inside the atlas so the circular transform
    # never wraps a road from one edge of the tile to the opposite edge.
    scores = correlation[:rows, :reference.shape[1] - w + 1]
    energy = _window_sums(squares, w, h)
    sums = _window_sums(total, w, h)
    cv2.multiply(sums, sums, sums, scale=1.0 / (w * h))
    cv2.subtract(energy, sums, energy)
    np.maximum(energy, min_energy, out=energy)
    cv2.sqrt(energy, energy)
    return cv2.divide(scores, energy, dtype=cv2.CV_32F)


def _search(features, cities, *, wide=False, regional=False, streets=False, inner=False, zoom=1):
    # Compare all translations in one correlation map per scale. Penalize
    # small templates where an accidental agreement is more likely.
    reduced = cv2.resize(features, _size(features.shape, 192), interpolation=cv2.INTER_AREA)
    peaks = []
    spans = np.geomspace(15, 96, 25)
    if wide:
        # Focus the overview search on larger templates. Tiny windows
        # admit spurious peaks on coastlines and repetitive street grids.
        spans = np.geomspace(21, 126, 22)
        if regional:
            # Smaller windows already fit in a city tile. On the sparse
            # highway layer they yield many chance matches to single roads.
            spans = spans[spans >= GRID / 2]
    elif len(cities) == 1:
        spans = np.append(spans, [104, 112, 121, 130, 140])
    if inner:
        spans = spans[spans >= 42]
    threshold = 0.19 if streets else 0.38
    for span in spans:
        w, h = _size(features.shape, span)
        template = _smooth(reduced, (w, h), 0.65)
        if streets:
            # Reduce the influence of broad coastlines and blank margins in
            # the query. The reference spectra can still be shared by all modes.
            template -= 0.6 * cv2.GaussianBlur(template, (0, 0), 2.5)
        if template.std() < 0.1:
            continue
        # For one known city the native matcher avoids transforming a
        # full atlas-sized query. Share the transform across global lookups.
        spectrum = _query_spectrum(template) if len(cities) > 1 else None
        for city in cities:
            key = city if zoom == 1 else (city, zoom)
            if spectrum is None:
                scores = cv2.matchTemplate(_coarse(key), template, cv2.TM_CCOEFF_NORMED)
            else:
                scores = _correlate(key, spectrum, w, h)
            if scores.max() <= threshold:
                continue
            _mask_empty_windows(scores, key, w, h)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score > threshold:
                # Keep a competing location even at the very same zoom.
                radius = max(3, round(span * 0.10))
                scores[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1] = -1
                _, other, _, (u, v) = cv2.minMaxLoc(scores)
                if other > score - 0.10:
                    peaks.append(Peak(city, other, u + w / 2 - PAD, v + h / 2 - PAD, max(w, h)))
                peaks.append(Peak(city, score, x + w / 2 - PAD, y + h / 2 - PAD, max(w, h)))
    size_penalty = 60 if streets else 35
    peaks.sort(key=lambda p: p.score * min(1, p.span / size_penalty), reverse=True)
    candidates = []
    for p in peaks:
        if not (0 < p.x < GRID and 0 < p.y < GRID):
            continue
        if p.score < peaks[0].score - (0.35 if streets else 0.14):
            continue
        if all(q.city != p.city or max(abs(q.x - p.x), abs(q.y - p.y), abs(q.span - p.span)) > 0.10 * p.span
               for q in candidates):
            candidates.append(p)
            if len(candidates) == 3:
                break
    if zoom != 1:
        # Restore coordinates in the native atlas before any verification.
        mid = GRID / 2
        return [replace(p, x=mid + (p.x - mid) / zoom, y=mid + (p.y - mid) / zoom,
                        span=p.span / zoom) for p in candidates]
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


def _peak_offset(left, center, right):
    """Fit a parabola through the three samples around a correlation maximum."""
    curvature = 2 * center - left - right
    if curvature <= 1e-6:
        return 0.0
    return 0.5 * (right - left) / curvature


def _align_patches(peak, reference, target, origin, step, shape):
    """Measure local offsets independently and refine scale, angle and position."""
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
            dx = _peak_offset(float(scores[v, u - 1]), score, float(scores[v, u + 1]))
            dy = _peak_offset(float(scores[v - 1, u]), score, float(scores[v + 1, u]))
            # Reject straight streets that constrain only one axis.
            scores[max(0, v - 2):v + 3, max(0, u - 2):u + 3] = -1
            if scores.max() > score - 0.06:
                continue
            pairs.append(((left + right - w) / 2, (top + bottom - h) / 2, u + dx - radius, v + dy - radius))
    if len(pairs) < 5:
        return None
    points, offsets = np.hsplit(np.asarray(pairs), 2)
    if np.any(np.ptp(points, axis=0) < np.array([w, h]) * 0.45):
        return None
    # The resized template has an integer aspect ratio. Undo its rounding
    # before estimating a similarity transform from the patch displacements.
    expected = np.array(shape[::-1]) * (max(w, h) / max(shape))
    ideal = points * (expected / [w, h])
    offsets += points - ideal
    centered = ideal - ideal.mean(axis=0)
    norm = (centered ** 2).sum()
    delta = float((centered * offsets).sum() / norm)
    # A positive geographic angle turns a rightward vector up in image space.
    perpendicular = ideal[:, ::-1] * (1, -1)
    spin = float(((perpendicular - perpendicular.mean(axis=0)) * offsets).sum() / norm)
    residuals = offsets - ideal * delta
    if len(points) >= 7 and abs(spin) >= 0.003:
        rotated = residuals - perpendicular * spin
        before = np.linalg.norm(residuals - np.median(residuals, axis=0), axis=1)
        after = np.linalg.norm(rotated - np.median(rotated, axis=0), axis=1)
        if np.median(after) < 0.70 * np.median(before):
            residuals = rotated
        else:
            spin = 0.0
    else:
        spin = 0.0
    shift = np.median(residuals, axis=0)
    errors = np.linalg.norm(residuals - shift, axis=1)
    if abs(delta) > 0.02 or abs(spin) > 0.04 or np.quantile(errors, 0.9) > 2.5:
        return None
    refined = Peak(
        peak.city, peak.score, peak.x + float(shift[0]) * step,
        peak.y + float(shift[1]) * step, peak.span * float(np.hypot(1 + delta, spin)),
        float(np.arctan2(spin, 1 + delta)),
    )
    return refined, errors * step


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def _candidates(labels: tuple[OcrLabel, ...], city: str | None) -> list[str]:
    resolution, entries = _metadata()
    names = {_normalize(city)} if city else {_normalize(l.text) for l in labels if l.confidence >= 75}
    matches = []
    for name, entry in entries.items():
        aliases = (name, f"{name} {entry['code']}", f"{name} {entry['region']}")
        if any(_normalize(alias) in names for alias in aliases):
            matches.append(name)
    if matches or city:
        return matches
    # No readable title. Bound the global search to genuinely sparse maps.
    if len(labels) > 8:
        return []
    return [name for name, entry in entries.items() if entry.get("resolution", resolution) == resolution]


def fit_roads(
    rgb: np.ndarray, labels: tuple[OcrLabel, ...], city: str | None,
) -> GeoreferenceResult | None:
    return _fit_roads(rgb, labels, city, mixed=False)


def _fit_roads(rgb, labels, city, *, mixed, suppress_ink=False):
    height, width = rgb.shape[:2]
    minimum = 96 if suppress_ink else 192
    if min(height, width) < minimum or min(height, width) < 0.4 * max(width, height):
        return None
    candidates = _candidates(labels, city)
    if not candidates:
        return None
    features = _features(rgb, mixed=mixed, suppress_ink=suppress_ink)
    return _match_features(features, candidates, height, width, wide=mixed)


def _match_features(features, candidates, height, width, *, wide, regional=False):
    if np.count_nonzero(features >= 5) < features.size * 0.015:
        return None
    peaks = _search(features, candidates, wide=wide, regional=regional)
    matches = [_refine(features, p) for p in peaks]
    if not matches:
        return None
    matches.sort(key=lambda match: match[0].score, reverse=True)
    peak, reference, target, origin, step, samples = matches[0]
    # Global correlation alone can be dominated by one highway or a coast.
    # Require spatial support and reject near-ties with another placement.
    for other, *_ in matches[1:]:
        if peak.score - other.score >= 0.07:
            break
        # Adjacent coarse zooms can converge on the same set of streets.
        # Count distinct solutions, including any third competing location.
        if (
            peak.city != other.city or abs(peak.span - other.span) > 0.02 * peak.span
            or np.hypot(peak.x - other.x, peak.y - other.y) > 0.01 * peak.span
        ):
            return None
    aligned = _align_patches(peak, reference, target, origin, step, (height, width))
    if aligned is None:
        return None
    peak, errors = aligned
    if peak.score < 0.50:
        # Slight rotation can hide a good global match. Only remeasure it
        # if the patches independently agree on the angle. No angle sweep.
        if len(errors) < 10 or abs(peak.rotation) < 0.008:
            return None
        h, w = features.shape
        matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), np.degrees(peak.rotation), 1)
        rotated = cv2.warpAffine(features, matrix, (w, h))
        check, reference, target, origin, step, _ = _refine(rotated, peak)
        if check.score < max(0.55, peak.score + 0.07):
            return None
        verified = _align_patches(check, reference, target, origin, step, (height, width))
        if verified is None or len(verified[1]) < 8 or abs(verified[0].rotation) > 0.005:
            return None
        peak = replace(peak, score=check.score)
    return _registration(peak, errors, samples, width, height)


def overview_window(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """Find the usable street field on a filled map, excluding flat page margins."""
    h, w = rgb.shape[:2]
    if min(w, h) < 190 or min(w, h) < 0.38 * max(w, h):
        return None
    # Sample just enough pixels to detect a large tinted area, even on a
    # small or dimmed JPEG. Preserve narrow features in the actual search.
    sample = rgb[::max(1, h // 144), ::max(1, w // 192)]
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    chroma = np.ptp(sample, axis=2)
    ink = chroma > 72
    # Dimmed close-ups may show a narrow highlight or a pale cutout.
    # Keep the full road network around it for the higher-resolution search.
    if _subdued(chroma):
        rows = np.flatnonzero((gray > 30).mean(axis=1) > 0.65)
        if len(rows) < len(gray) * 0.55:
            return None
        top = round(int(rows[0]) * h / len(gray))
        bottom = round((int(rows[-1]) + 1) * h / len(gray))
        return (0, top, w, bottom - top) if bottom - top >= 0.4 * w else None
    if 0.045 < ink.mean() < 0.60 and np.mean(gray > 180) > 0.26:
        rows = np.flatnonzero(((gray > 180) | ink).mean(axis=1) > 0.60)
    elif 0.035 < np.mean(chroma > 34) < 0.65 and np.median(gray) < 112:
        rows = np.flatnonzero((gray > 30).mean(axis=1) > 0.65)
    else:
        return None
    if len(rows) < 0.45 * len(gray):
        return None
    top = round(int(rows[0]) * h / len(gray))
    bottom = round((int(rows[-1]) + 1) * h / len(gray))
    height = bottom - top
    # Keep the long side within the atlas on wide maps and leave enough
    # surrounding context to constrain zoom on tightly cropped maps.
    if w > 1.32 * height:
        cw, ch = min(w, round(1.20 * height)), round(0.87 * height)
    else:
        cw, ch = round(0.84 * w), round(0.84 * height)
    if min(cw, ch) < 120 or min(cw, ch) < 0.45 * max(cw, ch):
        return None
    return (w - cw) // 2, top + (height - ch) // 2, cw, ch


def _subdued(chroma):
    return np.mean(chroma > 72) < 0.02 and np.mean(chroma > 24) > 0.35


def _street_field(frame, *, layers=False):
    """Select ridge polarity per pixel from the local background, across a tinted fill."""
    scale = STREET_SIDE / max(frame.shape[:2])
    interpolation = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=interpolation)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    light = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    background = cv2.GaussianBlur(gray, (11, 11), 2)
    field = np.minimum(np.where(background < 164, light, dark), 16).astype(np.float32)
    if layers:
        return field, np.minimum(cv2.max(light, dark), 20).astype(np.float32), np.minimum(light, 20).astype(np.float32)
    return field


def _street_details(features, peak):
    """Reproject onto a finer grid and test high-frequency road detail.

    A strong coarse response can be caused by the shoreline or density of
    development. Require independent, unambiguous local maxima near the
    predicted coordinates, with support across both dimensions.
    """
    side = 320
    tile = _tile(peak.city)
    factor = len(tile) / GRID
    length = round(peak.span * factor)
    center = (peak.x * factor - 0.5, peak.y * factor - 0.5)
    crop = cv2.getRectSubPix(tile, (length, length), center)
    atlas = _smooth(crop, (side, side), 1.15)
    h, w = features.shape
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), np.degrees(peak.rotation), side / max(w, h))
    matrix[:, 2] += [(side - w) / 2, (side - h) / 2]
    image = cv2.GaussianBlur(cv2.warpAffine(features, matrix, (side, side)), (5, 5), 1)
    image -= cv2.GaussianBlur(image, (11, 11), 2.2)
    atlas -= cv2.GaussianBlur(atlas, (11, 11), 2.2)
    pairs = []
    for y in range(0, side, 64):
        for x in range(0, side, 64):
            patch = image[y + 5:y + 59, x + 5:x + 59]
            ref = atlas[y:y + 64, x:x + 64]
            if cv2.meanStdDev(patch)[1][0, 0] < 0.15 or cv2.meanStdDev(ref)[1][0, 0] < 0.1:
                continue
            scores = cv2.matchTemplate(ref, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(scores)
            if score < 0.22 or max(abs(u - 5), abs(v - 5)) > 2:
                continue
            dx = _peak_offset(float(scores[v, u - 1]), score, float(scores[v, u + 1]))
            dy = _peak_offset(float(scores[v - 1, u]), score, float(scores[v + 1, u]))
            scores[v - 2:v + 3, u - 2:u + 3] = -1
            if scores.max() < score - 0.05:
                pairs.append((x + 32 - side / 2, y + 32 - side / 2, u - 5 + dx, v - 5 + dy))
    if len(pairs) < 9:
        return None
    points, offsets = np.hsplit(np.asarray(pairs), 2)
    # Estimate a residual similarity in the rectified frame. Two passes
    # exclude local mismatches before computing the final transform.
    for tolerance in (1.35, 0.85):
        centered = points - points.mean(axis=0)
        norm = (centered ** 2).sum()
        delta = (centered * offsets).sum() / norm
        spin = (centered[:, ::-1] * (1, -1) * offsets).sum() / norm
        residual = offsets - points * delta - points[:, ::-1] * (1, -1) * spin
        shift = np.median(residual, axis=0)
        errors = np.linalg.norm(residual - shift, axis=1)
        keep = errors <= tolerance
        points, offsets = points[keep], offsets[keep]
        if len(points) < 9 or min(np.ptp(points, axis=0)) < side * 0.4:
            return None
    if max(abs(delta), abs(spin)) > 0.012 or np.linalg.norm(shift) > 1.65:
        return None
    step = length / (factor * side)
    result = replace(
        peak, x=float(peak.x + shift[0] * step), y=float(peak.y + shift[1] * step),
        span=float(length / factor * np.hypot(1 + delta, spin)),
        rotation=float(peak.rotation + np.arctan2(spin, 1 + delta)),
    )
    return result, errors[keep] * step


def _verify_streets(features, prior, detail_field=None):
    peak, reference, target, origin, step, samples = _refine(features, prior)
    if peak.score < 0.28:
        return None
    coarse = _align_patches(peak, reference, target, origin, step, features.shape)
    if coarse is None:
        return None
    peak, _ = coarse
    # Retest rotation against the full image before checking fine detail.
    if abs(peak.rotation) > 0.004:
        h, w = features.shape
        matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), np.degrees(peak.rotation), 1)
        rotated = cv2.warpAffine(features, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
        check, reference, target, origin, step, _ = _refine(rotated, peak)
        if check.score > peak.score:
            corrected = _align_patches(check, reference, target, origin, step, features.shape)
            if corrected and abs(corrected[0].rotation) < 0.009:
                peak = replace(corrected[0], rotation=peak.rotation + corrected[0].rotation)
    if peak.score < 0.4:
        return None
    detail = _street_details(features if detail_field is None else detail_field, peak)
    if detail is None or (peak.score < 0.5 and len(detail[1]) < 12):
        return None
    return detail[0], detail[1], samples


def fit_overview(
    rgb: np.ndarray, labels: tuple[OcrLabel, ...], city: str | None,
    window: tuple[int, int, int, int],
) -> GeoreferenceResult | None:
    """Search a map crop and only return a fit verified at two spatial scales."""
    resolution, entries = _metadata()
    candidates = [c for c in _candidates(labels, city) if entries[c].get("resolution", resolution) == resolution]
    regions = _regions(city)
    if not (candidates or regions):
        return None
    x, y, w, h = window
    frame = rgb[y:y + h, x:x + w]
    sample = frame[::max(1, h // 144), ::max(1, w // 192)]
    close = _subdued(np.ptp(sample, axis=2))
    search = {"close": close}
    matches = _street_matches(frame, candidates, **search) if candidates else []
    if not matches and not close and regions:
        search = {"regional": True}
        matches = _street_matches(frame, regions, **search)
    if not matches and not close and candidates:
        # Some maps exceed the atlas extent. Only search the larger
        # scales for this second view, since small spans already fit.
        dx, dy = round(w * 0.21), round(h * 0.21)
        w, h = w - 2 * dx, h - 2 * dy
        if min(w, h) >= 96:
            window = x + dx, y + dy, w, h
            frame = frame[dy:dy + h, dx:dx + w]
            search = {"inner": True}
            matches = _street_matches(frame, candidates, **search)
    if not matches:
        return None
    matches.sort(key=lambda m: m[0].score, reverse=True)
    peak, errors, samples = matches[0]
    for other, *_ in matches[1:]:
        if (peak.city != other.city or abs(peak.span - other.span) > 0.02 * peak.span
                or np.hypot(peak.x - other.x, peak.y - other.y) > 0.01 * peak.span):
            return None
    if peak.score < .62:
        # Repetitive blocks can also match backwards at overview scale.
        # Compare the same crop, atlas and zoom as the accepted candidate.
        mirrored = _street_matches(cv2.flip(frame, 1), [peak.city], **search)
        if any(other.score >= peak.score - .04 for other, *_ in mirrored):
            return None
    fit = _registration(peak, errors, samples, w, h, patches=25)
    # resize(fx=..., fy=...) keeps the requested sample spacing, but
    # rounds the short side to a whole number of samples. The matched
    # center can therefore be a fraction of a source pixel off-center.
    scale = STREET_SIDE / max(w, h)
    dx = (round(w * scale) / scale - w) / 2
    dy = (round(h * scale) / scale - h) / 2
    return _in_image(fit, (window[0] + dx, window[1] + dy, w, h), rgb.shape[:2])


def _street_matches(frame, candidates, *, inner=False, close=False, regional=False):
    pale = close and np.mean(frame[::8, ::8]) > 128
    if pale:
        _, mixed, features = _street_field(frame, layers=True)
    else:
        features = _street_field(frame)
    if np.count_nonzero(features >= 5) < features.size * 0.015:
        return []
    peaks = _search(features, candidates, wide=True, streets=True, regional=regional,
                    inner=inner or close, zoom=4 if close else 1)
    # A dim mask can reverse contrast on major highways, while fine streets
    # stay pale. In that case verify on two different feature layers.
    matches = [result for p in peaks if (result := _verify_streets(features, p))]
    if pale and not matches:
        matches = [result for p in peaks if (result := _verify_streets(mixed, p, features))]
    return matches


def _regions(city: str | None) -> list[str]:
    resolution, entries = _metadata()
    regions = []
    for name, entry in entries.items():
        if entry.get("resolution", resolution) <= resolution:
            continue
        if city:
            aliases = (name, *entry.get("aliases", ()))
            if not any(_normalize(f"{alias} {suffix}") == _normalize(city)
                       for alias in aliases for suffix in ("", entry["code"], entry["region"])):
                continue
        regions.append(name)
    return regions


def fit_region(rgb: np.ndarray, mask: np.ndarray, city: str | None) -> GeoreferenceResult | None:
    """Match regional highways across a bordered fill, including the surrounding streets."""
    regions = _regions(city)
    if not regions:
        return None
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    if min(w, h) < 128 or min(w, h) < 0.45 * max(w, h):
        return None
    frame = rgb[y:y + h, x:x + w]
    fit = _match_region(frame, regions, 384)
    # On compressed thumbnails upsampling can smear the highway response.
    # Retry only a near miss, preserving the same final verification gates.
    if max(w, h) < 320 and fit and fit.road_match and 7 <= fit.road_match.tie_points < 10:
        retry = _match_region(frame, regions, 256)
        if retry and retry.transform.city == fit.transform.city:
            a, b = fit.transform, retry.transform
            shift = np.subtract(lonlat_to_mercator(a.lon, a.lat), lonlat_to_mercator(b.lon, b.lat))
            if abs(a.meters_per_pixel / b.meters_per_pixel - 1) < 0.02 and np.linalg.norm(shift) < 3 * a.meters_per_pixel:
                fit = retry
    if fit is None or fit.road_match is None or fit.road_match.tie_points < 10:
        return None
    return _in_image(fit, (x, y, w, h), rgb.shape[:2])


def _match_region(frame, regions, size):
    h, w = frame.shape[:2]
    scale = size / max(w, h)
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=method), cv2.COLOR_RGB2GRAY)
    if gray.mean() < 128:
        gray = 255 - gray
    # The tint changes the background gradually. Keep faint, narrow lines
    # but discard the strong responses around text and the border itself.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    features = np.minimum(dark, 16).astype(np.float32)
    features[cv2.dilate(dark, np.ones((5, 5), np.uint8)) > 40] = 0
    return _match_features(features, regions, h, w, wide=True, regional=True)


def fit_window(
    rgb: np.ndarray, labels: tuple[OcrLabel, ...], city: str | None,
    window: tuple[int, int, int, int], *, outline: bool = False,
) -> GeoreferenceResult | None:
    """Register the visible streets, keeping the original image coordinate system."""
    x, y, w, h = window
    frame = rgb[y:y + h, x:x + w]
    if outline:
        # If both light and dark details are common, start with the mixed
        # street response. Avoid paying for two atlas searches on these maps.
        sample = frame[::4, ::4, 1]
        ground = int(np.median(sample))
        mixed = np.mean(sample > ground + 10) > 0.04 and np.mean(sample < ground - 10) > 0.04
        for both in (mixed, not mixed):
            fit = _fit_roads(frame, labels, city, mixed=both, suppress_ink=both)
            if fit and fit.road_match and fit.road_match.tie_points >= 9:
                break
        else:
            return None
    else:
        fit = _fit_roads(frame, labels, city, mixed=frame[::16, ::16].mean() > 128)
        if fit is None or fit.road_match is None or fit.road_match.tie_points < 7:
            return None
    return _in_image(fit, window, rgb.shape[:2])


def _in_image(fit, window, shape):
    x, y, w, h = window
    height, width = shape
    transform = replace(
        fit.transform,
        origin_x_ratio=(x + fit.transform.origin_x_ratio * w) / width,
        origin_y_ratio=(y + fit.transform.origin_y_ratio * h) / height,
    )
    return replace(fit, transform=transform, road_match=replace(fit.road_match, transform=transform))


def _registration(peak, errors, samples, width, height, *, patches=16):
    resolution, entries = _metadata()
    resolution = entries[peak.city].get("resolution", resolution)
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
    confidence = confidence_from_fit(len(errors), patches, median, p90)
    transform = GeoreferenceTransform(
        city=peak.city, lon=lon, lat=lat,
        # OpenCV contours use integer pixel centers. The matched window
        # center lies halfway between the first and last sample.
        origin_x_ratio=(width - 1) / (2 * width), origin_y_ratio=(height - 1) / (2 * height),
        meters_per_pixel=peak.span * factor * resolution / max(width, height),
        rotation_radians=peak.rotation, confidence=min(confidence, peak.score ** 0.5), source="osm-road-correlation",
    )
    return GeoreferenceResult(
        transform=transform, control_points=[], residual_median_m=float(median), residual_p90_m=float(p90),
        road_match=RoadMatchResult(transform, peak.score, samples, tie_points=len(errors)),
    )


def _atlas_window(seed, w, h):
    resolution, entries = _metadata()
    x, y = lonlat_to_mercator(*pixel_to_lonlat((w - 1) / 2, (h - 1) / 2, w, h, seed))
    # A label fit can name a suburb rather than the indexed metro. Match
    # by coordinates in that case and preserve the user's place name.
    def distance(name):
        cx, cy = lonlat_to_mercator(*entries[name]["center"])
        return np.hypot(cx - x, cy - y)

    city = seed.city
    if city not in entries:
        city = min(entries, key=distance)
        if distance(city) > 26000:
            return None
    resolution = entries[city].get("resolution", resolution)
    meters = resolution * len(_tile(city)) / GRID
    span = max(w, h) * seed.meters_per_pixel / meters
    cx, cy = lonlat_to_mercator(*entries[city]["center"])
    # Invert the atlas pixel-center convention in _registration.
    center = GRID / 2 + .5 * resolution / meters
    prior = Peak(city, 0, center + (x - cx) / meters, center + (cy - y) / meters,
                 span, seed.rotation_radians)
    if not (0 < prior.x < GRID and 0 < prior.y < GRID):
        return None
    return prior, resolution


def confirm_landmarks(rgb, fit):
    """Test independent road geometry in a narrow window around an uncertain label fit."""
    from .street_consensus import fit_nearby

    h, w = rgb.shape[:2]
    if min(w, h) < 180 or abs(fit.transform.rotation_radians) > .16:
        return None
    window = _atlas_window(fit.transform, w, h)
    if window is None:
        return None
    pose = fit_nearby(rgb, window[0])
    if pose is None:
        return None
    joint = corroborate(pose, fit, w, h)
    if joint is None:
        return None
    # The road fit provides the confidence. The original label-only fit
    # has no authority to release a boundary.
    transform = replace(pose.transform, source="osm-landmarks+streets")
    return replace(joint, transform=transform, road_match=replace(pose.road_match, transform=transform))


def refine_label_fit(rgb: np.ndarray, fit: GeoreferenceResult) -> GeoreferenceResult:
    """Test a near-north-up label fit against a local window of independent road data."""
    seed = fit.transform
    h, w = rgb.shape[:2]
    if (
        len(fit.control_points) < 3 or abs(seed.rotation_radians) > .16
        or min(h, w) < .45 * max(h, w) or seed.meters_per_pixel <= 0
        or (fit.road_match is not None and seed.source.endswith("+atlas"))
    ):
        return fit
    # A whole chain of labels can be shifted in the same direction, even
    # with a low residual. On a wide map that can mean a kilometer of drift.
    extent = np.hypot(w, h) * seed.meters_per_pixel
    strong_labels = len(fit.control_points) >= 10 and (
        (fit.residual_median_m < .01 * extent and fit.residual_p90_m < .025 * extent)
        or (seed.confidence >= .94 and fit.residual_median_m < .02 * extent)
    )
    if strong_labels and (extent < 30_000 or fit.residual_p90_m < .004 * extent):
        return fit
    window = _atlas_window(seed, w, h)
    if window is None:
        return fit
    prior, resolution = window
    span = prior.span
    from .street_consensus import refine_pose

    if strong_labels and fit.residual_p90_m < 4 * resolution:
        return fit
    pose = refine_pose(rgb, prior, compare_prior=strong_labels)
    if pose is not None:
        local = replace(pose, transform=replace(pose.transform, city=seed.city))
        joint = corroborate(local, fit, w, h)
        if joint:
            if (seed.city == "Inferred map area" and prior.city in _regions(None)
                    and pose.road_match.tie_points >= 18):
                transform = replace(joint.transform, city=prior.city)
                return replace(joint, transform=transform, road_match=replace(joint.road_match, transform=transform))
            return joint

    if (strong_labels or fit.road_match is not None or fit.residual_median_m < 4 * resolution
            or not 16 <= span <= GRID + 2 * PAD or abs(seed.rotation_radians) > .04):
        return fit
    peak, reference, target, origin, step, samples = _refine(_features(rgb, mixed=True), prior)
    if peak.score < 0.55:
        return fit
    aligned = _align_patches(peak, reference, target, origin, step, rgb.shape[:2])
    if aligned is None:
        return fit
    peak, errors = aligned
    if (
        len(errors) < 10 or abs(peak.span / span - 1) > 0.04
        or np.hypot(peak.x - prior.x, peak.y - prior.y) > 0.025 * span
    ):
        return fit

    road = _registration(peak, errors, samples, w, h)
    return corroborate(road, fit, w, h) or fit


def corroborate(road, fit, w, h):
    """Keep genuine label controls only when they support the road pose."""
    seed = fit.transform
    if not fit.control_points or road.road_match is None or road.transform.city != seed.city:
        return None
    projected = [
        lonlat_to_mercator(*pixel_to_lonlat(c.label.x, c.label.y, w, h, road.transform))
        for c in fit.control_points
    ]
    offsets = np.subtract(projected, [c.mercator for c in fit.control_points])
    errors = np.linalg.norm(offsets, axis=1)
    median, p90 = residual_median_p90(errors)
    extent = np.hypot(w, h) * seed.meters_per_pixel
    points = fit.control_points
    if (median > .025 * extent or p90 > .055 * extent
            or median > fit.residual_median_m + .008 * extent or p90 > fit.residual_p90_m + .012 * extent):
        # Labels can be deliberately displaced from their true coordinates.
        # A fit with extensive independent road support may discard outliers
        # if a majority of place names still agree within a few text heights.
        ties, score = road.road_match.tie_points, road.road_match.score
        heights = np.array([c.label.height for c in points]) * road.transform.meters_per_pixel
        keep = errors <= np.clip(2 * heights, .025 * extent, .045 * extent)
        if ties < 18 or score < .48 or keep.sum() < 3 or keep.sum() <= .50 * len(points):
            # Never count displaced text as control points. A broad street
            # consensus can stand alone if the labels locate the same area.
            # Demand tighter geographic agreement for low-contrast matches.
            support = np.count_nonzero(errors <= (.04 if score < .55 else .05) * extent)
            strong = ties >= 26 and score >= .55
            broad = ties >= 28 and score >= .42
            if (strong or broad) and support >= 3 and median < (.05 if strong else .045) * extent:
                return replace(road, road_match=replace(road.road_match, transform=road.transform))
            return None
        points = [c for c, retained in zip(points, keep) if retained]
        median, p90 = residual_median_p90(errors[keep])
    confidence = seed.confidence
    if len(points) < len(fit.control_points):
        confidence = min(confidence, road.transform.confidence)
    transform = replace(road.transform, source=seed.source + "+atlas", confidence=confidence)
    return replace(
        fit, transform=transform, control_points=points, residual_median_m=median, residual_p90_m=p90,
        road_match=replace(road.road_match, transform=transform),
    )
