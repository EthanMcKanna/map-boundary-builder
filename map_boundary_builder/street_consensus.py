"""Estimate camera pose from distributed street motion on difficult maps.

A small frequency-domain index proposes locations across two fields of
view. Local translations then vote on one similarity transform. The final
check resamples the original atlas, rather than fitting the search raster.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np

from . import road_match as roads
from .georeference import GeoreferenceResult
from .ocr import OcrLabel

SIDE = 64
PAD = 8
ZOOMS = (1, 3)
SPANS = np.geomspace(.295, .91, 15)
DETAIL = 320


def _strokes(rgb):
    scale = roads.STREET_SIDE / max(rgb.shape[:2])
    method = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=method)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    light = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    # Exclude the rim and nearby antialiasing from both polarities.
    ink = cv2.dilate(cv2.max(light, dark), np.ones((5, 5), np.uint8)) > 58
    light[ink] = dark[ink] = 0
    # A dense grid has more dark gaps than white roads (or vice
    # versa). Stroke counts alone can select the inverse lattice.
    if roads._subdued(np.ptp(small[::5, ::5], axis=2)):
        field = light
    else:
        background = cv2.GaussianBlur(gray, (17, 17), 3)
        field = np.where(background < 150, light, dark)
    return np.minimum(field, 22).astype(np.float32)


def _bandpass(image, strength):
    # Suppress density changes along shorelines in both the query and atlas.
    return image - strength * cv2.GaussianBlur(image, (11, 11), 1.9)


@lru_cache(maxsize=96)
def _index(city, zoom, side, strength):
    tile = roads._tile(city)
    mid = len(tile) // 2
    half = mid // zoom
    crop = tile[mid - half:mid + half, mid - half:mid + half]
    grid = np.pad(_bandpass(roads._smooth(crop, (side, side), .63), strength), PAD)
    total, squares = cv2.integral2(grid, sdepth=cv2.CV_64F, sqdepth=cv2.CV_64F)
    return cv2.dft(grid), total, squares


def _locations(features, cities, *, side=SIDE, zooms=ZOOMS, strength=.65):
    reduced = cv2.resize(features, roads._size(features.shape, side * 2), interpolation=cv2.INTER_AREA)
    size = side + 2 * PAD
    buffer = np.zeros((size, size), np.float32)
    peaks = []
    for ratio in SPANS:
        span = ratio * side
        w, h = roads._size(features.shape, span)
        template = _bandpass(roads._smooth(reduced, (w, h), .63), strength)
        if template.std() < .08:
            continue
        buffer.fill(0)
        buffer[:h, :w] = template - template.mean()
        buffer /= cv2.norm(buffer)
        spectrum = cv2.dft(buffer)
        for city in cities:
            for zoom in zooms:
                # Clamp almost-empty windows before comparing local maxima.
                scores = roads._normalized_scores(_index(city, zoom, side, strength), spectrum, w, h, .15 * w * h)
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score < .11:
                    continue
                step = roads.GRID / (zoom * side)
                peak = roads.Peak(city, score, roads.GRID / 2 + (x + (w - size) / 2) * step,
                                  roads.GRID / 2 + (y + (h - size) / 2) * step, max(w, h) * step)
                weight = min(1, span / (side * .62)) ** .8
                peaks.append((score * weight, peak))
    # Suppress neighboring scales, keeping different cities in contention.
    selected = []
    for _, p in sorted(peaks, reverse=True, key=lambda pair: pair[0]):
        if all(q.city != p.city or max(abs(p.x - q.x), abs(p.y - q.y), abs(p.span - q.span)) > .075 * p.span
               for q in selected):
            selected.append(p)
            if len(selected) == 5:
                break
    return selected


def _area_average(crop, size):
    """Pool wide atlas windows using a summed-area table at fractional edges."""
    height, width = crop.shape
    w, h = size
    # The standard resampler is faster for small reductions. Bound the
    # temporary table at 32 MB and its signed 32-bit sums below 2**31.
    if crop.dtype != np.uint8 or width < 4 * w or height < 4 * h or crop.size > 8_000_000:
        return cv2.resize(crop, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    integral = cv2.integral(crop)
    # Bilinearly interpolate the integral using integer weights. The
    # factors w*h cancel against the pixel area when taking differences.
    x, wx = np.divmod(np.arange(w + 1, dtype=np.int64) * width, w)
    y, wy = np.divmod(np.arange(h + 1, dtype=np.int64)[:, None] * height, h)
    nx, ny = np.minimum(x + 1, width), np.minimum(y + 1, height)
    top = integral[y, x] * (w - wx) + integral[y, nx] * wx
    bottom = integral[ny, x] * (w - wx) + integral[ny, nx] * wx
    values = top * (h - wy) + bottom * wy
    return np.rint(np.diff(np.diff(values, axis=1), axis=0) / crop.size).astype(np.float32)


def _rectify(features, peak, side, margin):
    tile = roads._tile(peak.city)
    factor = len(tile) / roads.GRID
    step = peak.span * factor / side
    h, w = features.shape
    u, v = roads._size(features.shape, side)
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), np.degrees(peak.rotation), side / max(w, h))
    matrix[:, 2] += [(u - w) / 2, (v - h) / 2]
    query = cv2.warpAffine(features, matrix, (u, v))
    center = (peak.x * factor - .5, peak.y * factor - .5)
    size = (u + 2 * margin, v + 2 * margin)
    crop = cv2.getRectSubPix(tile, tuple(round(n * step) for n in size), center)
    ref = _area_average(crop, size)

    def detail(a):
        smooth = cv2.GaussianBlur(a, (5, 5), 1)
        return smooth - .94 * cv2.GaussianBlur(smooth, (13, 13), 2.7)

    return detail(query), detail(ref), cv2.countNonZero(crop)


def _correspondences(query, reference, margin, grid, patch):
    h, w = query.shape
    pairs = []
    for y in np.linspace(0, h - patch, grid).round().astype(int):
        for x in np.linspace(0, w - patch, grid).round().astype(int):
            q = query[y:y + patch, x:x + patch]
            ref = reference[y:y + patch + 2 * margin, x:x + patch + 2 * margin]
            if cv2.meanStdDev(q)[1][0, 0] < .18 or cv2.meanStdDev(ref)[1][0, 0] < .12:
                continue
            scores = cv2.matchTemplate(ref, q, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(scores)
            if score < .25 or min(u, v) <= 0 or max(u, v) >= 2 * margin:
                continue
            dx = roads._peak_offset(float(scores[v, u - 1]), score, float(scores[v, u + 1]))
            dy = roads._peak_offset(float(scores[v - 1, u]), score, float(scores[v + 1, u]))
            scores[max(0, v - 2):v + 3, max(0, u - 2):u + 3] = -1
            if scores.max() > score - .02:
                continue
            pairs.append((x + (patch - w) / 2, y + (patch - h) / 2, u + dx - margin, v + dy - margin, score))
    return np.asarray(pairs)


def _correct(features, peak, side, margin, grid, patch):
    query, ref, samples = _rectify(features, peak, side, margin)
    pairs = _correspondences(query, ref, margin, grid, patch)
    if len(pairs) < 5:
        return None
    points = np.ascontiguousarray(pairs[:, :2])
    target = points + pairs[:, 2:4]
    matrix, _ = cv2.estimateAffinePartial2D(points, target, ransacReprojThreshold=1.75, maxIters=200)
    if matrix is None or not np.isfinite(matrix).all():
        return None
    errors = np.linalg.norm(points @ matrix[:, :2].T + matrix[:, 2] - target, axis=1)
    keep = errors < 1.4
    if keep.sum() < 5 or min(np.ptp(points[keep], axis=0)) < side * .22:
        return None
    a, b = matrix[0, :2]
    angle, scale = np.arctan2(b, a), np.hypot(a, b)
    if abs(angle) > .16 or abs(scale - 1) > .11:
        return None
    dx, dy = peak.span / side * matrix[:, 2]
    updated = replace(peak, x=float(peak.x + dx), y=float(peak.y + dy), span=float(peak.span * scale),
                      rotation=float(peak.rotation + angle), score=float(pairs[keep, 4].mean()))
    return updated, errors[keep], samples


def _verify(features, coarse, peak, *, compare_prior=False):
    initial = _correct(coarse, peak, 144, 16, 6, 27)
    if initial is None:
        return None
    pose = initial[0]
    middle = _correct(features, pose, 204, 10, 6, 40)
    if middle:
        pose = middle[0]
    fine = _correct(features, pose, DETAIL, 7, 7, 44)
    if fine is None:
        return None
    best, errors, samples = fine
    if (len(errors) < 10 or np.median(errors) > .62 or abs(best.rotation - pose.rotation) > .017
            or abs(best.span / pose.span - 1) > .02 or abs(best.rotation) > .16):
        return None
    # Independent windows can all vote for repeated blocks. Require the
    # rest of the viewport to predict the very same translation, including
    # streets that did not contribute to the robust similarity estimate.
    image, reference, _ = _rectify(features, best, DETAIL, 8)
    scores = cv2.matchTemplate(reference, image, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < .32 or max(abs(x - 8), abs(y - 8)) > 1:
        return None
    final_score = scores[8, 8]
    scores[6:11, 6:11] = -1
    if score - scores.max() < .1:
        return None
    if compare_prior:
        # Many accurate labels may already give a good pose. Compare
        # whole-frame correlation *at* each pose, without applying the
        # template matching offset to either of them.
        if (len(errors) < 18 or best.score < .48
                or abs(best.rotation - peak.rotation) > .06
                or abs(best.span / peak.span - 1) > .07
                or np.hypot(best.x - peak.x, best.y - peak.y) > .04 * peak.span):
            return None
        before, atlas, _ = _rectify(features, peak, DETAIL, 8)
        initial_score = cv2.matchTemplate(atlas, before, cv2.TM_CCOEFF_NORMED)[8, 8]
        if final_score < max(.32, initial_score + .035):
            return None
    return best, errors * best.span / DETAIL, samples


def _rotate(field, angle):
    h, w = field.shape
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1)
    return cv2.warpAffine(field, matrix, (w, h))


def _proposals(field, cities):
    yield from _locations(field, cities)
    # On a turned map, distant streets shift outside the central match.
    # Only pay for these views if the north-up proposals fail verification.
    for angle in (5, -5):
        upright = _rotate(field, angle)
        for peak in _locations(upright, cities)[:2]:
            yield replace(peak, rotation=float(np.deg2rad(angle)))
        # This intermediate field of view preserves short streets lost
        # on the full tile while keeping more context than the city core.
        for peak in _locations(upright, cities, side=80, zooms=(2,), strength=1.)[:2]:
            yield replace(peak, rotation=float(np.deg2rad(angle)))


def _small_map_peaks(field, cities):
    # A full-tile view at this resolution gives the compressed streets
    # more room than the initial search. Only verify the best per tilt.
    for angle in (5.5, -5.5):
        upright = _rotate(field, angle)
        for peak in _locations(upright, cities, side=128, zooms=(1,), strength=1.)[:1]:
            yield replace(peak, rotation=float(np.deg2rad(angle)))
    # The initial north-up search used an unclipped field. On small,
    # low-contrast crops the clipped grid can also reveal an upright fit.
    yield from _locations(field, cities, side=80, zooms=(1,), strength=1.)[:1]


def _tilted(field, cities, *, dark):
    # For fine grids a small angular error moves the outer blocks by a
    # full street. Recheck both wide views and close-ups in more detail.
    offset = 3 if dark else 5
    for angle in (offset, -offset, 8, -8):
        upright = _rotate(field, angle)
        for zoom in ZOOMS:
            for peak in _locations(upright, cities, side=112, zooms=(zoom,), strength=1.)[:1]:
                yield replace(peak, rotation=float(np.deg2rad(angle)))


def fit_consensus(
    rgb: np.ndarray, labels: tuple[OcrLabel, ...], city: str | None, *, exhaustive: bool = False,
) -> GeoreferenceResult | None:
    """Fit the full viewport without treating a display label as a control point."""
    h, w = rgb.shape[:2]
    if min(h, w) < 180 or min(h, w) < .45 * max(h, w):
        return None
    resolution, entries = roads._metadata()
    cities = [c for c in roads._candidates(labels, city) if entries[c].get("resolution", resolution) == resolution]
    if not cities and exhaustive and not city:
        # A busy card can contain many words without a usable place name.
        cities = roads._candidates((), None)
    if not cities:
        return None
    field = _strokes(rgb)
    if np.count_nonzero(field >= 5) < .012 * field.size:
        return None
    match = _fit_candidates(field, _proposals(field, cities), w, h)
    if match:
        return match
    if min(h, w) <= 512:
        # The shorter dimension limits the detail in a street grid.
        # On thumbnails strong JPEG edges can drown out faint streets.
        # Cap their influence, retaining the full pose and mirror checks.
        limited = np.minimum(field, 10)
        match = _fit_candidates(limited, _small_map_peaks(limited, cities), w, h)
        if match and match.road_match.tie_points >= 24:
            return match
    # A dense road mesh can have little contrast after reduction. Use a
    # finer, locally whitened index for close-ups and restore strokes near
    # the boundaries of saturated fills on light maps.
    sample = rgb[::max(1, h // 100), ::max(1, w // 100)]
    chroma = np.ptp(sample, axis=2)
    dark = sample.mean() < 125
    if dark or np.mean(chroma > 115) < .05:
        tilted = _fit_candidates(field, _tilted(field, cities, dark=dark), w, h)
        if tilted:
            return tilted
    if roads._subdued(chroma):
        # Muted overlays can hide both light streets and dark highways.
        if sample.mean() > 128:
            _, mixed, _ = roads._street_field(rgb, layers=True)
            match = _fit_candidates(mixed, _locations(mixed, cities)[:3], w, h)
            if match:
                return match
        peaks = _locations(field, cities, side=96, zooms=(4,), strength=1.)
    elif np.mean(chroma > 72) > .06 and sample.mean() > 130:
        field = roads._street_field(rgb)
        peaks = _locations(field, cities, side=96, zooms=(1, 2), strength=.65)
    elif sample.mean() < 125:
        # A bright city grid can be embedded in a darker shaded map.
        field = roads._street_field(rgb)
        peaks = _locations(field, cities)
    else:
        return None
    return _fit_candidates(field, peaks, w, h)


def fit_card_detail(rgb: np.ndarray, city: str | None) -> GeoreferenceResult | None:
    """Check one high-resolution upright proposal for a muted, outlined card."""
    h, w = rgb.shape[:2]
    if not 180 <= min(h, w) <= 512 or min(h, w) < .45 * max(h, w):
        return None
    resolution, entries = roads._metadata()
    cities = [c for c in roads._candidates((), city) if entries[c].get("resolution", resolution) == resolution]
    if not cities:
        return None
    # Capping the response reduces the weight of JPEG edges and lettering. Keep
    # the original correlation, pose and reflection checks on the winner.
    field = np.minimum(_strokes(rgb), 5)
    if np.count_nonzero(field >= 5) < .012 * field.size:
        return None
    peaks = _locations(field, cities, side=128, strength=1.)[:1]
    fit = _fit_candidates(field, peaks, w, h)
    if fit is None or fit.road_match.tie_points < 18:
        return None
    return fit


def _reflected(field, score, rotation=0.):
    # A reflected grid can resemble blocks in a different city at a
    # different zoom. Search across the atlas for a competing explanation.
    flipped = cv2.flip(field, 1)
    smooth = cv2.GaussianBlur(flipped, (7, 7), 1.4)
    # Reflection reverses the sign of the fitted camera angle.
    upright = _rotate(flipped, -np.degrees(rotation)) if abs(rotation) > .01 else flipped
    for alt in _locations(upright, roads._candidates((), None))[:2]:
        mirror = _verify(flipped, smooth, replace(alt, rotation=-rotation))
        if mirror and mirror[0].score >= score - .04:
            return True
    return False


def _fit_candidates(field, proposals, w, h, *, compare_prior=False):
    coarse = cv2.GaussianBlur(field, (7, 7), 1.4)
    for proposal in proposals:
        verified = _verify(field, coarse, proposal, compare_prior=compare_prior)
        if not verified:
            continue
        peak, errors, samples = verified
        if peak.score < .39 or (peak.score < .50 and len(errors) < 18):
            continue
        if peak.score < .70:
            if compare_prior:
                # Ten or more label controls already identify the region.
                # Test the mirrored road network in that same window.
                mirror = _verify(cv2.flip(field, 1), cv2.flip(coarse, 1),
                                 replace(peak, rotation=-peak.rotation))
                if mirror and mirror[0].score >= peak.score - .04:
                    continue
            elif _reflected(field, peak.score, peak.rotation):
                return None
        result = roads._registration(peak, errors, samples, w, h, patches=49)
        # cv2.resize rounds only the short axis to an integral sample count.
        # Restore that fractional pixel before moving into screenshot space.
        scale = roads.STREET_SIDE / max(w, h)
        dx = (field.shape[1] / scale - w) / 2
        dy = (field.shape[0] / scale - h) / 2
        return roads._in_image(result, (dx, dy, w, h), (h, w))
    return None


def card_window(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """Find a single inset panel between controls on a portrait screenshot."""
    height, width = rgb.shape[:2]
    if width < 210 or not 1.30 * width < height < 3.25 * width:
        return None
    step = max(1, round(width / 360))
    small = rgb[::step, ::step]
    w = small.shape[1]
    rails = np.concatenate([small[:, :3], small[:, -3:]], axis=1).reshape(-1, 3)
    background = np.median(rails, axis=0).astype(np.int16)
    noise = np.max(np.abs(rails.astype(np.int16) - background), axis=1)
    quiet = np.mean(noise <= 6)
    # A compressed card can tint a narrow margin. Permit small deviations
    # only if nearly the entire rail is still close to one background tone.
    if quiet < .80 or (quiet < .90 and np.mean(noise <= 12) < .97):
        return None
    delta = np.max(np.abs(small.astype(np.int16) - background), axis=2)
    # Some basemaps are only a few levels away from system gray.
    windows = []
    for threshold in (5, 2, 7):
        # Chroma bleed can extend a bright card all the way across the
        # side rails. Only use the high threshold when no crop survived.
        if threshold == 7 and windows:
            break
        active = delta >= threshold
        coverage = np.mean(active, axis=1)
        rows = coverage > .61
        if threshold == 2:
            # Faint JPEGs can dip just below the row cutoff for one sample.
            # Bridge only a majority-active row, never a blank divider.
            rows[1:-1] |= rows[:-2] & rows[2:] & (coverage[1:-1] > .50)
        runs = np.flatnonzero(np.diff(np.r_[0, rows, 0])).reshape(-1, 2)
        candidates = []
        for top, bottom in runs:
            if not .42 * w <= bottom - top <= 1.6 * w:
                continue
            cols = np.flatnonzero(np.mean(active[top:bottom], axis=0) > .70)
            if len(cols) < .62 * w:
                continue
            left, right = cols[0], cols[-1] + 1
            if left < .015 * w or right > .985 * w:
                if quiet >= .90:
                    continue
                # Bleed reached the side of the screenshot. Preserve the
                # faint row limits and use stronger contrast for the sides.
                cols = np.flatnonzero(np.mean(delta[top:bottom] >= 14, axis=0) > .28)
                if len(cols) < .62 * w:
                    continue
                left, right = cols[0], cols[-1] + 1
                if left < .015 * w or right > .985 * w:
                    continue
            pad = max(1, round(w * .008))
            rect = left + pad, top + pad, right - left - 2 * pad, bottom - top - 2 * pad
            candidates.append(tuple(int(n * step) for n in rect))
        if len(candidates) > 1:
            return None
        windows.extend(candidates)
    if not windows:
        return None
    # Favor the stronger edge unless it cuts well into the map, which
    # can happen when the basemap and phone share the same gray.
    if len(windows) == 2 and any(b > 1.08 * a for a, b in zip(windows[0][2:], windows[1][2:])):
        return windows[1]
    return windows[0]


def _local_detail(rgb, cities):
    """Normalize each street by the contrast in its own neighborhood.

    Zoomed street grids can be much fainter than nearby parks, route
    shields and text. Compress those peaks without erasing minor roads.
    """
    h, w = rgb.shape[:2]
    scale = roads.STREET_SIDE / max(h, w)
    if rgb[::8, ::8].mean() < 128:
        field = roads._street_field(rgb)
    else:
        size = (round(w * scale), round(h * scale))
        small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        kernel = np.ones((7, 7), np.uint8)
        light = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        strokes = cv2.add(light, dark).astype(np.float32)
        field = 12 * strokes / (1 + cv2.GaussianBlur(strokes, (11, 11), 3) + .32 * strokes)
    peaks = _locations(field, cities, side=144, zooms=(3,), strength=1.)
    return _fit_candidates(field, peaks[:3], w, h)


def fit_nearby(rgb, prior):
    """Search near the proposed scale with and without the estimated tilt."""
    if not 10 <= prior.span <= roads.GRID:
        return None
    h, w = rgb.shape[:2]
    proposals = [prior]
    if abs(prior.rotation) > .01:
        proposals.append(replace(prior, rotation=0))
    field = _strokes(rgb)
    fit = _fit_candidates(field, proposals, w, h)
    if fit:
        return fit
    streets = roads._street_field(rgb)
    fit = _fit_candidates(streets, proposals, w, h)
    if fit or abs(prior.rotation) > .1:
        return fit
    # Weak typography or a shifted icon can bias scale. Let the streets
    # vote independently within this city and recheck against the labels.
    for layer in (field, streets):
        peaks = _locations(layer, [prior.city])[:3]
        nearby = [p for p in peaks if abs(p.span-prior.span) < .2*prior.span
                  and np.hypot(p.x-prior.x, p.y-prior.y) < .12*prior.span]
        if nearby:
            fit = _fit_candidates(layer, nearby, w, h)
            if fit:
                return fit
    return None


def refine_pose(rgb, prior, *, compare_prior=False):
    """Use the label fit as a proposal, without a new global search."""
    h, w = rgb.shape[:2]
    if not 10 <= prior.span <= 2.2 * roads.GRID:
        return None
    if compare_prior:
        # The labels constrain the region. Only test that one window.
        return _fit_candidates(roads._street_field(rgb), (prior,), w, h, compare_prior=True)
    # Prefer unmasked streets in regional views, where individual road
    # lines can be as thin as a single pixel.
    field = roads._street_field(rgb) if prior.span > roads.GRID else _strokes(rgb)
    fit = _fit_candidates(field, (prior,), w, h)
    if fit is not None:
        return fit
    if prior.span <= roads.GRID:
        fit = _fit_candidates(field, _locations(field, [prior.city])[:2], w, h)
        if fit:
            return fit
        _, mixed, _ = roads._street_field(rgb, layers=True)
        fit = _fit_candidates(mixed, _locations(mixed, [prior.city])[:3], w, h)
        if (fit is None or fit.road_match.score < .48) and prior.span < .43 * roads.GRID:
            detailed = _local_detail(rgb, [prior.city])
            if detailed and (fit is None or detailed.road_match.score > fit.road_match.score):
                fit = detailed
        if fit is None and roads._subdued(np.ptp(rgb[::8, ::8], axis=2)):
            return fit_inset(rgb, (), prior.city)
        return fit
    return None


def fit_inset(rgb, labels, city):
    """Retry beyond the atlas extent, or behind page margins, on smaller windows."""
    h, w = rgb.shape[:2]
    if min(h, w) < 210 or min(h, w) < .45 * max(h, w):
        return None
    resolution, entries = roads._metadata()
    candidates = roads._candidates(labels, city)
    if not candidates and not city:
        candidates = roads._candidates((), None)
    candidates = [c for c in candidates if entries[c].get("resolution", resolution) == resolution]
    regions = roads._regions(city)
    if not candidates and not regions:
        return None
    field = _strokes(rgb)
    # Test the unmodified full field before changing contrast or cropping.
    # A crop of an otherwise unmistakable mirror can look plausible.
    if _reflected(field, .62):
        return None
    if candidates:
        match = _local_detail(rgb, candidates)
        if match:
            return match
        peaks = _locations(field, candidates, side=80, zooms=(2,), strength=1.)
        match = _fit_candidates(field, peaks[:2], w, h)
        if match:
            return match
    for ratio in (.72, .46):
        width, height = round(ratio * w), round(ratio * h)
        if min(width, height) < 106:
            break
        x, y = (w - width) // 2, (h - height) // 2
        frame = rgb[y:y + height, x:x + width]
        sample = frame[::8, ::8]
        if sample.mean() > 128 and roads._subdued(np.ptp(sample, axis=2)):
            _, _, field = roads._street_field(frame, layers=True)
        else:
            field = roads._street_field(frame)
        if np.mean(field > 4) < .018:
            continue
        proposals = _locations(field, candidates + regions)
        fit = _fit_candidates(field, proposals[:3], width, height)
        if fit and fit.road_match.tie_points >= 15:
            return roads._in_image(fit, (x, y, width, height), (h, w))
    return None
