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


@lru_cache(maxsize=16)
def _atlas_statistics(city: str):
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
    reference, total, squares = _atlas_statistics(city)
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
    np.maximum(energy, 1.0, out=energy)
    cv2.sqrt(energy, energy)
    return cv2.divide(scores, energy, dtype=cv2.CV_32F)


def _search(features, cities, *, wide=False, regional=False):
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
    for span in spans:
        w, h = _size(features.shape, span)
        template = _smooth(reduced, (w, h), 0.65)
        if template.std() < 0.1:
            continue
        # For one known city the native matcher avoids transforming a
        # full atlas-sized query. Share the transform across global lookups.
        spectrum = _query_spectrum(template) if len(cities) > 1 else None
        for city in cities:
            if spectrum is None:
                scores = cv2.matchTemplate(_coarse(city), template, cv2.TM_CCOEFF_NORMED)
            else:
                scores = _correlate(city, spectrum, w, h)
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
    peaks.sort(key=lambda p: p.score * min(1, p.span / 35), reverse=True)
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


def fit_region(rgb: np.ndarray, mask: np.ndarray, city: str | None) -> GeoreferenceResult | None:
    """Match regional highways across a bordered fill, including the surrounding streets."""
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
        origin_x_ratio=(x + (w - 1) / 2) / width,
        origin_y_ratio=(y + (h - 1) / 2) / height,
    )
    return replace(fit, transform=transform, road_match=replace(fit.road_match, transform=transform))


def _registration(peak, errors, samples, width, height):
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
    confidence = confidence_from_fit(len(errors), 16, median, p90)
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


def refine_label_fit(rgb: np.ndarray, fit: GeoreferenceResult) -> GeoreferenceResult:
    """Test a near-north-up label fit against a local window of independent road data."""
    seed = fit.transform
    h, w = rgb.shape[:2]
    if (
        fit.road_match is not None or len(fit.control_points) < 3
        or abs(seed.rotation_radians) > 0.04 or min(h, w) < 0.45 * max(h, w)
        or seed.meters_per_pixel <= 0
    ):
        return fit
    resolution, entries = _metadata()
    # Fits already accurate to a few native atlas cells have little to
    # gain from the coarser patch grid, even with a single outlying label.
    if seed.city not in entries:
        return fit
    resolution = entries[seed.city].get("resolution", resolution)
    if fit.residual_median_m < 4 * resolution:
        return fit

    meters = resolution * len(_tile(seed.city)) / GRID
    span = max(w, h) * seed.meters_per_pixel / meters
    if not 16 <= span <= GRID + 2 * PAD:
        return fit
    x, y = lonlat_to_mercator(*pixel_to_lonlat((w - 1) / 2, (h - 1) / 2, w, h, seed))
    cx, cy = lonlat_to_mercator(*entries[seed.city]["center"])
    # Invert the atlas pixel-center convention in _registration.
    center = GRID / 2 + 0.5 * resolution / meters
    prior = Peak(seed.city, 0, center + (x - cx) / meters, center + (cy - y) / meters, span)
    if not (0 < prior.x < GRID and 0 < prior.y < GRID):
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

    # Check the original labels under the proposed transform. Keep residuals
    # in label space; independently matched road patches are reported separately.
    road = _registration(peak, errors, samples, w, h)
    projected = [
        lonlat_to_mercator(*pixel_to_lonlat(c.label.x, c.label.y, w, h, road.transform))
        for c in fit.control_points
    ]
    offsets = np.subtract(projected, [c.mercator for c in fit.control_points])
    median, p90 = residual_median_p90(np.linalg.norm(offsets, axis=1))
    extent = np.hypot(w, h) * seed.meters_per_pixel
    if median > 0.025 * extent or p90 > 0.055 * extent:
        return fit
    if median > fit.residual_median_m + 0.008 * extent or p90 > fit.residual_p90_m + 0.012 * extent:
        return fit
    transform = replace(road.transform, source=seed.source + "+atlas", confidence=seed.confidence)
    return replace(
        fit, transform=transform, residual_median_m=median, residual_p90_m=p90,
        road_match=replace(road.road_match, transform=transform),
    )
