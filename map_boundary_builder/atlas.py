"""Register the visible street pattern without requiring a place name.

Coordinates of a hypothesis are centred at the middle pixel of its atlas
tile, in tile pixels. A positive angle rotates screen pixels clockwise onto
the north-up tile. Keep all intermediate transforms in this one frame.
"""

from __future__ import annotations

import json
from math import cos, hypot, sin
from pathlib import Path
from typing import NamedTuple

import _boundary_native as native
import cv2
import numpy as np

from .resample import area_resize
from .resources import cached_resource
from .runtime_config import REGISTRATION_THREADS

ATLAS = Path(__file__).with_name("road_atlas.npz")
SIDE = 64
CHECK_SIDE = 166
SCALES = (2048, 1280, 768, 480)
SPANS = tuple(round(n) for n in np.geomspace(25, 85, 21))


class Peak(NamedTuple):
    score: float
    city: str
    x: float
    y: float
    span: float
    angle: float

    def same(self, p, relative=0.08):
        return (
            self.city == p.city
            and abs(self.span - p.span) < relative * self.span * 1.5
            and (self.x - p.x) ** 2 + (self.y - p.y) ** 2 < (relative * self.span) ** 2
            and abs(self.angle - p.angle) < 0.16
        )


@cached_resource(maxsize=1)
def entries():
    with np.load(ATLAS) as archive:
        meta = json.loads(str(archive["metadata"]))
    return {row["city"]: dict({"resolution": meta["resolution"]}, **row) for row in meta["cities"]}


@cached_resource(maxsize=18)
def tile(city):
    with np.load(ATLAS) as archive:
        return archive[city]


def resize(image, size):
    h, w = image.shape[:2]
    scale = size / max(w, h)
    dims = max(1, round(w * scale)), max(1, round(h * scale))
    if scale == 1:
        return image
    if scale < 1 and image.ndim == 2 and image.dtype == np.float32:
        return native.area(image, *dims)
    if scale < 1:
        return area_resize(image, dims)
    return cv2.resize(image, dims, interpolation=cv2.INTER_LINEAR)


def smooth(image, size):
    return cv2.GaussianBlur(resize(image, size), (5, 5), 0.72)


def local_contrast(image):
    return image - 0.84 * cv2.GaussianBlur(image, (0, 0), 2.5)


def search_images(images, side, extents):
    """Same map pyramid for the offline builder and a legacy atlas."""
    planes = []
    for image in images:
        for extent in extents:
            a = (len(image) - extent) // 2
            region = image[a : a + extent, a : a + extent]
            planes.append(cv2.resize(region, (side, side), interpolation=cv2.INTER_AREA))
    return np.stack(planes)


def _search_planes(side, extents):
    # Building a global index should not decode the full-resolution
    # verification tiles. Their integer area averages pack into ~200 KB.
    key = f"previews_{side}"
    with np.load(ATLAS) as archive:
        if (
            key in archive
            and "extents" in archive
            and tuple(archive["extents"]) == SCALES
            and tuple(extents) == SCALES[: len(extents)]
        ):
            planes = archive[key]
            if planes.shape == (len(entries()) * len(extents), side, side):
                return planes
    return search_images((tile(city) for city in entries()), side, extents)


class Index:
    def __init__(self, fine=False):
        side = self.side = 2 * SIDE if fine else SIDE
        self.spans = tuple(dict.fromkeys(round(n) for n in np.geomspace(17, 158, 39))) if fine else SPANS
        extents = SCALES[:1] if fine else SCALES
        self.layers = [(city, extent) for city in entries() for extent in extents]
        refs = [
            local_contrast(cv2.GaussianBlur(base.astype(np.float32), (5, 5), 0.68))
            for base in _search_planes(side, extents)
        ]
        spectra = np.stack([cv2.dft(r, flags=cv2.DFT_COMPLEX_OUTPUT) for r in refs])
        self.stats = native.SearchGrid(np.stack(refs), spectra)

    def search(self, field, cities=None, angles=(0.0, -0.105, 0.105), *, minimum=0.19, sweep="full"):
        return self.distill(self.correlate(field, cities, angles, minimum, sweep))

    def correlate(self, field, cities, angles, minimum, sweep):
        """Share each template transform across all tiles and magnifications."""
        layers = [i for i, (city, _) in enumerate(self.layers) if cities is None or city in cities]
        if not layers:
            return []
        side = self.side
        reduced = resize(field, 2 * side + 32)
        rh, rw = reduced.shape
        center = ((rw - 1) / 2, (rh - 1) / 2)
        windows = []
        cameras = []
        if sweep == "quick":
            views = [(angle, self.spans[::2]) for angle in angles]
        elif sweep == "gaps":
            views = [(angle, self.spans[1::2]) for angle in angles]
            views.extend((angle, self.spans) for angle in (0.052, -0.052, 0.15, -0.15))
        else:
            views = [(angle, self.spans) for angle in angles]
        spectra = np.empty((sum(len(spans) for _, spans in views), side, side, 2), np.float32)
        results = []
        for angle, spans in views:
            if angle:
                transform = cv2.getRotationMatrix2D(center, -np.degrees(angle), 1.0)
                source = cv2.warpAffine(reduced, transform, (rw, rh), borderValue=float(reduced.mean()))
            else:
                source = reduced
            for span in spans:
                template = local_contrast(smooth(source, span))
                th, tw = template.shape
                x = max(0, (tw - int(0.81 * side)) // 2)
                y = max(0, (th - int(0.81 * side)) // 2)
                template = template[y : th - y, x : tw - x]
                th, tw = template.shape
                if min(th, tw) < 9:
                    continue
                cv2.dft(
                    native.spectrum_input(template, side), spectra[len(windows)], flags=cv2.DFT_COMPLEX_OUTPUT
                )
                weight = min(1.0, (th * tw / 1350) ** 0.28)
                windows.append((tw, th, minimum / weight))
                cameras.append((span, angle, weight))
        responses = self.stats.search(spectra[: len(windows)], windows, layers, REGISTRATION_THREADS)
        for (tw, th, _), (span, angle, weight), peaks in zip(windows, cameras, responses):
            for score, i, u, v in peaks:
                city, extent = self.layers[i]
                unit = extent / side
                results.append(
                    Peak(
                        score * weight,
                        city,
                        (u + (tw - side) / 2) * unit,
                        (v + (th - side) / 2) * unit,
                        span * unit,
                        angle,
                    )
                )
        return results

    @staticmethod
    def distill(results):
        results.sort(reverse=True)
        distilled = []
        for p in results:
            if not any(p.same(q) for q in distilled):
                distilled.append(p)
                if len(distilled) >= 24:
                    break
        return distilled

    def initial_match(self, field, scope):
        """Try north up first. Reuse every correlation on a wider search."""
        peaks = self.correlate(field, scope, (0.0,), 0.19, "quick")
        facing = self.distill(peaks)
        if (
            facing
            and facing[0].score >= 0.43
            and (len(facing) == 1 or facing[0].score - facing[1].score >= 0.07)
        ):
            match = verified(field, facing[:2], False, wide=True, restricted=bool(scope))
            if (
                match
                and match.peak.same(facing[0], 0.14)
                and abs(match.peak.angle) < 0.025
                and match.peak.score >= 0.55
                and match.strength >= 0.58
                and match.support >= 24
                and match.median < 0.46
            ):
                return match
        # Suppress duplicates jointly so a rotated rival can still win.
        peaks.extend(self.correlate(field, scope, (-0.105, 0.105), 0.19, "quick"))
        return verified(field, self.distill(peaks), False, wide=True, restricted=bool(scope))


@cached_resource(maxsize=1)
def index():
    return Index()


@cached_resource(maxsize=1)
def fine_index():
    return Index(True)


def directional_field(frame):
    """Select road polarity per neighbourhood, including inverted overlays."""
    img = resize(frame, 400)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    br = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    dk = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
    cap = float(np.clip(np.percentile(contrast[::3, ::3], 70) * 1.6 + 4, 10, 38))
    # Light roads are common on a pale, cool background too. Use the
    # dominant background rather than title plates or individual glyphs.
    r, _, b = cv2.mean(img)[:3]
    pale = gray.mean() > 164 and b - r > 12 and np.percentile(gray[::4, ::4], 15) > 140
    positive = cv2.blur(gray, (27, 27)) < 128
    line = br if pale else np.where(positive, br, dk)
    # A sea, lake or blank margin can occupy most of a coastal map.
    # Derive contrast from the textured pixels when the percentile falls
    # on a nearly uniform background. A flat field has no votes.
    if cap <= 12:
        active = contrast[::3, ::3]
        active = active[active > 3]
        if active.size >= contrast.size // 90:
            cap = max(cap, float(np.percentile(active, 50)) * 1.6 + 4)
    if cap >= 34:
        return np.minimum(line, 10).astype(np.float32)
    # Suppress high-contrast glyphs where local street contrast is faint.
    weight = np.minimum(1, cap / np.maximum(1, contrast).astype(np.float32))
    return np.minimum(line, 7) * weight**2


def field_for(rgb, mode=0):
    if mode < 2:
        return native.streets(resize(rgb, 432), mode)
    image = cv2.cvtColor(resize(rgb, 400), cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    ridges = cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)
    valleys = cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel)
    if mode == 4:
        return np.minimum(ridges if image.mean() < 128 else valleys, 18).astype(np.float32)
    strength = cv2.max(ridges, valleys)
    if mode == 3:
        # A bright glyph on an otherwise subdued basemap can be an order
        # of magnitude stronger than the road. Suppress the entire halo.
        contrast = cv2.morphologyEx(image, cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
        limit = np.clip(np.percentile(contrast[::3, ::3], 65) * 2 + 6, 16, 60)
        strength[contrast > limit] = 0
        return np.minimum(strength, min(18.0, limit * 0.32)).astype(np.float32)
    local = cv2.absdiff(image, cv2.GaussianBlur(image, (15, 15), 3))
    value = cv2.addWeighted(strength, 0.5, cv2.min(strength, local), 0.5, 0)
    value[cv2.dilate(strength, np.ones((3, 3), np.uint8)) > 65] = 0
    return np.minimum(value, 18).astype(np.float32)


@cached_resource(maxsize=72)
def level(city, size):
    image = tile(city)
    return local_contrast(cv2.GaussianBlur(resize(image, size).astype(np.float32), (5, 5), 0.85))


def view(p, size):
    side = 2 ** int(np.clip(round(np.log2(size * 2048 / p.span)), 7, 10))
    unit = 2048 / side
    return (
        level(p.city, side),
        unit,
        (p.x / unit + (side - 1) / 2, p.y / unit + (side - 1) / 2, p.span / unit, p.angle),
    )


def improve(query, p, iterations):
    base, unit, start = view(p, max(query.shape))
    score, (x, y, span, angle) = native.optimize(query, base, start, iterations)
    return Peak(
        score, p.city, (x - (len(base) - 1) / 2) * unit, (y - (len(base) - 1) / 2) * unit, span * unit, angle
    )


def refine(field, peaks, fine=False, wide=False):
    if not peaks:
        return []
    levels = ((7, 64, 11), (3, 112, 9), (2, 160, 6)) if fine else ((8, 40, 11), (4, 84, 9), (2, 160, 7))
    if wide:
        levels = ((16, 60, 10), (6, 84, 9), (3, 160, 7))
    for count, side, steps in levels:
        query = local_contrast(cv2.GaussianBlur(resize(field, side), (5, 5), 0.8))
        batch = peaks[:count]
        bases, units, starts = zip(*(view(p, max(query.shape)) for p in batch))
        solutions = native.optimize_many(query, bases, starts, steps, REGISTRATION_THREADS)
        updated = [
            Peak(score, p.city, (x - (len(base) - 1) * 0.5) * u, (y - (len(base) - 1) * 0.5) * u, span * u, a)
            for (score, (x, y, span, a)), u, base, p in zip(solutions, units, bases, batch)
        ]
        if wide and side == 60:
            updated = [
                p._replace(score=0.82 * p.score + 0.18 * prior.score) for p, prior in zip(updated, peaks)
            ]
        elif side < 100 and not wide:
            updated = [
                p._replace(score=0.62 * p.score + 0.38 * prior.score) for p, prior in zip(updated, peaks)
            ]
        updated.sort(reverse=True)
        peaks = []
        for p in updated:
            if not any(p.same(q, 0.037) for q in peaks):
                peaks.append(p)
    return peaks


def adjust(field, p, side=210, radius=5, cells=7):
    query = local_contrast(cv2.GaussianBlur(resize(field, side), (5, 5), 0.78))
    base, _, start = view(p, side)
    checks = np.asarray(native.verify(query, base, start, cells, radius))
    return fit_patches(p, checks, side, radius)[0]


def fit_patches(p, checks, side, radius, *, detailed=False):
    """Estimate a small correction from patch displacements in image coordinates."""
    u, v, dx, dy, corr, runner, _ = checks.T
    quality = 0.04 if detailed else 0.03
    minimum = 0.23 if detailed else 0.21
    aligned = (np.hypot(dx, dy) < radius - 0.6) & (corr - runner > quality) & (corr > minimum)
    if aligned.sum() < (18 if detailed else 5):
        return p, None
    if detailed:
        quadrants = (u[aligned] > 0).astype(int) + 2 * (v[aligned] > 0)
        if (
            np.ptp(u[aligned]) < 0.4 * np.ptp(u)
            or np.ptp(v[aligned]) < 0.4 * np.ptp(v)
            or len(set(quadrants)) < 3
        ):
            return p, None
    z = (u[aligned] + 1j * v[aligned]) / side
    offset = (dx[aligned] + 1j * dy[aligned]) / side
    weight = corr[aligned] ** 2 * np.minimum(0.28, (corr - runner)[aligned])
    sigma = 0.85 if detailed else 1.65
    for _ in range(4 if detailed else 3):
        weights = weight / weight.sum()
        delta = z - np.sum(weights * z)
        ds = (weights * delta.conj() * offset).sum() / (weights * (abs(delta) ** 2)).sum()
        dt = (weights * (offset - z * ds)).sum()
        error = side * abs(offset - dt - ds * z)
        weight /= 1 + (error / sigma) ** 2
    gain = p.span * np.exp(1j * p.angle)
    pos = p.x + 1j * p.y + gain * dt
    scale = gain * (1 + ds)
    refined = Peak(p.score, p.city, pos.real, pos.imag, abs(scale), np.angle(scale))
    if not detailed:
        return refined, None
    # The dense estimate has to agree with the independent coarse grid
    # across the viewport. Reject extrapolation from isolated road patches.
    shift = side * (abs(dt) + 0.7 * abs(ds))
    consistent = error < 1.95
    count = int(consistent.sum())
    if shift > 3.4 or count < 18 or count < 0.69 * len(z):
        return p, None
    median, p90 = np.quantile(error[consistent], (0.5, 0.9))
    strength = float(np.mean(corr[aligned][consistent]))
    if median > 0.85 or p90 > 1.61 or strength < 0.32:
        return p, None
    return refined, Match(refined, count, float(median), float(p90), strength)


def check(field, p):
    query = local_contrast(cv2.GaussianBlur(resize(field, CHECK_SIDE), (5, 5), 0.8))
    base, _, start = view(p, max(query.shape))
    return np.asarray(native.verify(query, base, start, 6, 4))


class Match(NamedTuple):
    peak: Peak
    support: int
    median: float
    p90: float
    strength: float
    probes: int = 36


def evidence(field, p):
    """Require independent, distinctive tie points spread across the viewport."""
    checks = check(field, p)
    x, y, dx, dy, score, runner, center = checks.T
    shift = np.hypot(dx, dy)
    consistent = (shift < 1.6) & (score > 0.27) & (score - runner > 0.045) & (center > 0.20)
    n = int(consistent.sum())
    if n < 8:
        return None
    quadrants = (x[consistent] > 0).astype(int) + 2 * (y[consistent] > 0)
    if np.ptp(x[consistent]) < 0.32 * np.ptp(x) or np.ptp(y[consistent]) < 0.32 * np.ptp(y):
        return None
    coastal = len(set(quadrants)) < 3
    if coastal:
        # Two occupied quadrants are sufficient only if the actual hull
        # spans a large two-dimensional area with strong repeatability.
        if n < 12 or p.score < 0.4:
            return None
        points = np.array([x[consistent] / np.ptp(x), y[consistent] / np.ptp(y)], np.float32).T
        if cv2.contourArea(cv2.convexHull(points)) < 0.27:
            return None
    median, p90 = np.quantile(shift[consistent], (0.5, 0.9))
    if median > 0.96 or p90 > 1.48:
        return None
    strength = float(np.mean(center[consistent])) * min(1.0, n / 18)
    if coastal and (strength < 0.4 or median > 0.6 or p90 > 1.0):
        return None
    if strength < 0.23 or (p.score < 0.16 and strength < 0.42):
        return None
    # Several patches can describe one repeated grid. Demand independent
    # structure after removing the locally constant horizontal and vertical
    # lines. A tiny, highly correlated residual on its own is insufficient.
    query = local_contrast(cv2.GaussianBlur(resize(field, 160), (5, 5), 0.8))
    base, _, start = view(p, max(query.shape))
    fraction, correlation = native.distinctive(query, base, start)
    if coastal and (fraction < 0.06 or correlation < 0.32):
        return None
    if fraction < 0.015 or correlation < 0.18:
        return None
    return Match(p, n, float(median), float(p90), strength)


def same_view(a, b):
    """Overlapping atlas tiles can encode the same streets at different scales."""
    if a.city == b.city:
        return a.same(b, 0.019)
    from .georef_transform import lonlat_to_mercator

    def world(p):
        entry = entries()[p.city]
        x, y = lonlat_to_mercator(*entry["center"])
        unit = entry["resolution"]
        return (x + (p.x - 0.5) * unit, y - (p.y - 0.5) * unit, p.span * unit)

    x, y, span = world(a)
    u, v, other = world(b)
    return (
        abs(a.angle - b.angle) < 0.021
        and abs(span - other) < 0.018 * span
        and (x - u) ** 2 + (y - v) ** 2 < (0.014 * span) ** 2
    )


def _sparse_network(field, p):
    """Verify thinner strips of land when most of the viewport is open water."""
    side, cells = 192, 9
    query = local_contrast(cv2.GaussianBlur(resize(field, side), (5, 5), 0.8))
    base, _, start = view(p, side)
    x, y, dx, dy, score, runner, center = np.asarray(native.verify(query, base, start, cells, 4)).T
    shift = np.hypot(dx, dy)
    good = (shift < 1.2) & (score - runner > 0.055) & (center > 0.48)
    n = int(good.sum())
    if n < 8:
        return None
    # A single strip of highway cannot determine a camera, even when
    # it has a near-perfect score. Look for non-collinear support and
    # structure left over after subtracting the repeated grid.
    points = np.float32(np.column_stack((x[good] / np.ptp(x), y[good] / np.ptp(y))))
    if cv2.contourArea(cv2.convexHull(points)) < 0.10:
        return None
    fraction, correlation = native.distinctive(query, base, start)
    if fraction < 0.02 or correlation < 0.34:
        return None
    median, p90 = np.quantile(shift[good], (0.5, 0.9))
    if median > 0.48 or p90 > 1.05:
        return None
    strength = float(center[good].mean()) * min(1.0, n / 18)
    scale = CHECK_SIDE / side
    return Match(p, n, float(median * scale), float(p90 * scale), strength, cells * cells)


def verified(field, peaks, fine, *, mirror_check=True, wide=False, restricted=False, traffic=False):
    fits = refine(field, peaks, fine, wide)
    candidates = []
    for p in fits:
        if (p.score < 0.045 and not fine) or abs(p.angle) > 0.44:
            continue
        if candidates and p.score < candidates[0].peak.score - 0.15:
            break
        # Weak peaks must show some local support before fitting the
        # higher-resolution patches. Use a looser gate than the final
        # check to tolerate initial displacement.
        if not fine and p.score < 0.245:
            _, _, dx, dy, corr, _, center = check(field, p).T
            if np.count_nonzero((dx * dx + dy * dy < 9) & (center > 0.11) & (corr > 0.23)) < 4:
                continue
        coarse = p
        p = adjust(field, p)
        p = adjust(field, p, 304, 4, 8)
        if wide and max(field.shape) >= 320:
            # A small visible patch can bias a fine-scale shift when one
            # side is water. Keep the independent full-frame observation.
            fine_peak = adjust(field, p, 390, 4, 8)
            if coarse.same(fine_peak, 0.008) and abs(coarse.angle - fine_peak.angle) < 0.009:
                p = Peak(p.score, p.city, *((a + b) * 0.5 for a, b in zip(coarse[2:], fine_peak[2:])))
        p = improve(local_contrast(cv2.GaussianBlur(resize(field, 160), (5, 5), 0.8)), p, 0)
        match = evidence(field, p)
        if traffic and p.score >= 0.68 and (match is None or match.support < 11):
            match = _sparse_network(field, p) or match
        if match is not None:
            for i, other in enumerate(candidates):
                if same_view(other.peak, p):
                    if match.strength + 0.4 * p.score > other.strength + 0.4 * other.peak.score:
                        candidates[i] = match
                    break
            else:
                candidates.append(match)
    if not candidates:
        return None
    candidates.sort(key=lambda m: m.strength + 0.4 * m.peak.score, reverse=True)
    winner = candidates[0]
    if len(candidates) > 1 and candidates[1].strength >= 0.78 * winner.strength:
        return None
    # Gridded cities may also align after reflection. Check the opposite
    # handedness for a close finish without searching unrelated cities again.
    p = winner.peak
    if mirror_check and (p.score < 0.47 or winner.support < 21 or winner.strength < 0.43):
        flipped = cv2.flip(field, 1)
        # Repeated grids can explain local patches in unrelated cities.
        # For weak evidence the opposite orientation gets the same search
        # space, even if the original hypothesis was seeded by a title.
        uncertain = p.score < 0.34 or winner.support < 15 or winner.median > 0.68
        if restricted and uncertain:
            # A user hint may restrict the answer, but not erase evidence
            # of a better camera elsewhere. A conflicting fit is a veto.
            competitors = set(entries()) - {p.city}
            rival = verified(field, index().search(field, competitors), False, mirror_check=False, wide=True)
            if (
                rival
                and not same_view(rival.peak, p)
                and rival.strength + 0.35 * rival.peak.score > 0.83 * (winner.strength + 0.35 * p.score)
            ):
                return None
        alt = index().search(flipped, None if uncertain else {p.city})
        opposite = verified(flipped, alt, False, mirror_check=False, wide=uncertain)
        if opposite and opposite.strength + 0.35 * opposite.peak.score > 0.75 * (
            winner.strength + 0.35 * p.score
        ):
            return None
    return winner


def title_cities(labels, city=None):
    from .alignment import key, qualified

    candidates = {}
    if city:
        candidates[key(city.partition(",")[0])] = [(city, 1)]
    else:
        for label in labels:
            if label.confidence >= 54:
                token = key(label.text.partition(",")[0])
                candidates.setdefault(token, []).append((label.text, label.confidence))
    found = {}
    for name, data in entries().items():
        for alias in (name, *data.get("aliases", ())):
            for text, score in candidates.get(key(alias), ()):
                if qualified(text, "US." + data["code"]):
                    found[name] = max(found.get(name, 0), score)
    return set(sorted(found, key=found.get, reverse=True)[:4])


def _window_center(prior, window, dimensions):
    from .georef_transform import lonlat_to_mercator, pixel_to_lonlat

    w, h = dimensions
    x0, y0, x1, y1 = window
    transform = prior.result.transform
    center = pixel_to_lonlat((x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2, w, h, transform)
    return lonlat_to_mercator(*center)


def overlaps(prior, window, dimensions):
    """Conservative footprint check, independent of camera angle and zoom."""
    from .georef_transform import lonlat_to_mercator

    x0, y0, x1, y1 = window
    x, y = _window_center(prior, window, dimensions)
    # Enclose the entire rotated image and allow extra space for uncertain
    # label positions. The local atlas has 2048-pixel square tiles.
    radius = (
        0.5 * hypot(x1 - x0, y1 - y0) + 4 * prior.uncertainty_px
    ) * prior.result.transform.meters_per_pixel
    for data in entries().values():
        u, v = lonlat_to_mercator(*data["center"])
        if max(abs(x - u), abs(y - v)) <= 1024 * data["resolution"] + radius:
            return True
    return False


def seeds(prior, window, dimensions, allowed):
    if not prior:
        return []
    from .georef_transform import lonlat_to_mercator

    x0, y0, x1, y1 = window
    transform = prior.result.transform
    x, y = _window_center(prior, window, dimensions)
    span = max(x1 - x0, y1 - y0) * transform.meters_per_pixel
    options = []
    for name, data in entries().items():
        if allowed is not None and name not in allowed:
            continue
        u, v = lonlat_to_mercator(*data["center"])
        d = data["resolution"]
        if max(abs(x - u), abs(y - v)) > d * 830 or not 96 < span / d < 3150:
            continue
        p = Peak(0.56, name, (x - u) / d + 0.5, (v - y) / d + 0.5, span / d, -transform.rotation_radians)
        options.append(p)
        if 0.023 < abs(p.angle) < 0.25:
            options.append(p._replace(angle=0.0))
    return options


def _detail(a):
    return a - cv2.GaussianBlur(a, (0, 0), 3)


def _nearby(field, seed, side=320):
    """An OCR camera restricts translation to a small part of one tile."""
    tile_image = level(seed.city, 1024)
    observation = _detail(smooth(field, side))
    h, w = observation.shape
    pad = round(0.042 * side)
    u, v = (w - 1) / 2 + pad, (h - 1) / 2 + pad
    guesses = []
    for ratio in (1.0, 0.98, 1.02):
        distance = seed.span * ratio / (2 * side)
        for angle in np.arange(-3, 4) * 0.02 + seed.angle:
            c, s = distance * cos(angle), distance * sin(angle)
            matrix = np.array(
                ((c, -s, seed.x / 2 + 511.5 - c * u + s * v), (s, c, seed.y / 2 + 511.5 - s * u - c * v))
            )
            patch = cv2.warpAffine(
                tile_image, matrix, (w + 2 * pad, h + 2 * pad), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            )
            scores = cv2.matchTemplate(_detail(patch), observation, cv2.TM_CCORR_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            dx, dy = 2 * (x - pad), 2 * (y - pad)
            guesses.append(
                Peak(
                    score,
                    seed.city,
                    seed.x + c * dx - s * dy,
                    seed.y + c * dy + s * dx,
                    seed.span * ratio,
                    angle,
                )
            )
    return sorted(guesses, reverse=True)[:5]


def _block_reference(seed):
    x, y = seed.x + 1023.5, seed.y + 1023.5
    radius = int(seed.span * 0.85) + 25
    x0, y0 = max(0, int(x) - radius), max(0, int(y) - radius)
    data = tile(seed.city)[y0 : int(y) + radius, x0 : int(x) + radius]
    base = _detail(cv2.GaussianBlur(data.astype(np.float32), (5, 5), 0.9))
    return base, x0, y0


def _check_blocks(frame, seed, candidate, reference):
    """Recheck the fixed pose at another scale using narrower street gaps."""
    base, x0, y0 = reference
    gray = cv2.cvtColor(resize(frame, 1536), cv2.COLOR_RGB2GRAY)
    contrast = np.clip(cv2.blur(gray.astype(np.float32), (17, 17)) - gray, -5, 8)
    query = _detail(smooth(contrast, 544))
    if query.size > 250000:
        query = _detail(smooth(contrast, 488))

    def score(p):
        start = p.x + 1023.5 - x0, p.y + 1023.5 - y0, p.span, p.angle
        return native.optimize(query, base, start, 0)

    new, pose = score(candidate)
    if new < 0.1 or new < score(seed)[0] + 0.04:
        return False
    u, v, dx, dy, _, _, center = np.asarray(native.verify(query, base, pose, 8, 3)).T
    supported = (center > 0.16) & (np.hypot(dx, dy) < 1.5)
    quarters = (u[supported] > 0).astype(int) + 2 * (v[supported] > 0)
    return bool(supported.sum() >= 7 and len(set(quarters)) >= 3)


def _corridors(frame, seed, reference):
    """On a building map the *gaps* between blocks trace the street grid.

    Keep fine detail and subtract the local mean on both sides. At this
    zoom the coarser city search loses the width of a single block.
    """
    gray = cv2.cvtColor(resize(frame, 1000), cv2.COLOR_RGB2GRAY).astype(np.float32)
    field = np.clip(cv2.GaussianBlur(gray, (19, 19), 6) - gray, -4, 11)
    peaks = _nearby(field, seed)
    if not peaks or peaks[0].score < 0.068:
        return None
    base, x0, y0 = reference
    query = _detail(smooth(field, 400))
    starts = [(p.x + 1023.5 - x0, p.y + 1023.5 - y0, p.span, p.angle) for p in peaks]
    score, pose = max(native.optimize_many(query, [base] * len(peaks), starts, 7, REGISTRATION_THREADS))
    if score < 0.07:
        return None
    # At block scale the gaps form a nearly periodic pattern. Refine
    # using only patches that have a unique peak in the search window.
    checks = np.asarray(native.verify(query, base, pose, 9, 5))
    adjusted, _ = fit_patches(Peak(score, seed.city, *pose), checks, 400, 5)
    score, pose = max((score, pose), native.optimize(query, base, adjusted[2:], 4))
    if score < 0.09:
        return None
    x, y, span, angle = pose
    peak = Peak(score, seed.city, x + x0 - 1023.5, y + y0 - 1023.5, span, angle)
    if not seed.same(peak, 0.044) or abs(seed.angle - angle) > 0.074:
        return None
    u, v, dx, dy, corr, second, center = np.asarray(native.verify(query, base, pose, 9, 5)).T
    shift = np.hypot(dx, dy)
    good = (shift < 1.9) & (corr > 0.19) & (corr - second > 0.025) & (center > 0.145)
    n = int(good.sum())
    if n < 8 or np.ptp(u[good]) < 0.32 * np.ptp(u) or np.ptp(v[good]) < 0.34 * np.ptp(v):
        return None
    if len(set((u[good] > 0).astype(int) + 2 * (v[good] > 0))) < 3:
        return None
    median, p90 = np.quantile(shift[good], (0.5, 0.9))
    if median > 0.88 or p90 > 1.56:
        return None
    return Match(peak, n, float(median), float(p90), float(np.mean(center[good])))


def precise_on_paper(fit, window):
    """Demand sub-cell geometric agreement on a potentially schematic map.

    A diagram can depict the correct streets but stretch them by different
    amounts. A city match on its own cannot verify the boundary. The 90th
    percentile local displacement must stay inside one verification cell.
    """
    left, top, right, bottom = window
    span = max(right - left, bottom - top) * fit.transform.meters_per_pixel
    return fit.residual_p90_m * CHECK_SIDE <= span


def result(match, window, dims, *, support_side=CHECK_SIDE, probes=36, adjustment=0.0):
    from .georef_transform import (
        GeoreferenceTransform,
        lonlat_to_mercator,
        mercator_to_lonlat,
    )
    from .records import GeoreferenceResult, RoadMatchResult

    p = match.peak
    data = entries()[p.city]
    resolution = data["resolution"]
    x, y = lonlat_to_mercator(*data["center"])
    lon, lat = mercator_to_lonlat(x + (p.x - 0.5) * resolution, y - (p.y - 0.5) * resolution)
    x0, y0, x1, y1 = window
    w, h = dims
    side = max(x1 - x0, y1 - y0)
    scale = p.span * resolution / side
    score = min(0.985, match.strength * 0.68 + p.score * 0.32)
    # Match correlation is sensitive to the drawing style. Use it to
    # qualify a peak. For independent cross-scale confirmation, score
    # geometric repeatability and spatial support separately. These are
    # quality indicators, not probabilities or metre-level error bounds.
    confidence = min(0.97, 0.61 + 0.31 * score + 0.06 * min(1, match.support / 24))
    if probes == 144:
        # A displacement of 1% of the visible map loses 20 points. Thin
        # or low-contrast support carries an additional uncertainty cost.
        error = (0.5 * match.median + 0.5 * match.p90) / support_side
        support = min(1.0, match.support / (0.6 * probes))
        strength = min(1.0, max(0.0, score / 0.7))
        confidence = min(0.985, 1.0 - 20 * error - 0.12 * (1 - support) - 0.1 * (1 - strength))
    confidence = round(confidence, 4)
    pose = GeoreferenceTransform(
        p.city,
        lon,
        lat,
        (x0 + x1 - 1) / (2 * w),
        (y0 + y1 - 1) / (2 * h),
        float(scale),
        -float(p.angle),
        confidence,
        "osm-road-correlation",
    )
    evidence = RoadMatchResult(
        pose, float(score), probes, tie_points=match.support, centerline_adjustment_px=adjustment
    )
    unit = resolution * p.span / support_side
    return GeoreferenceResult(
        pose, [], float(match.median * unit), float(match.p90 * unit), evidence, city_basis="atlas"
    )


def _block_window(points, window):
    """Concentrate local street verification around the observed features.

    Empty water and sidebars can otherwise occupy most of the verification
    grid. Keep context beyond all four extremes of the control network.
    """
    left, top, right, bottom = window
    width, height = right - left, bottom - top
    pad = round(min(width, height) * 0.18)
    xs = [point.label.x for point in points]
    ys = [point.label.y for point in points]
    crop = (
        max(left, round(min(xs)) - pad),
        max(top, round(min(ys)) - pad),
        min(right, round(max(xs)) + pad),
        min(bottom, round(max(ys)) + pad),
    )
    w, h = crop[2] - crop[0], crop[3] - crop[1]
    if min(w, h) >= 360 and 920 <= max(w, h) <= 0.8 * max(width, height):
        return crop
    return window


def refine_places(rgb, prior, window):
    """Use small street gaps as checks on a camera inferred from place names."""
    from dataclasses import replace

    if not prior or not prior.automatic or len(prior.result.control_points) < 6:
        return None
    points = prior.result.control_points
    window = _block_window(points, window)
    x, y, right, bottom = window
    if max(right - x, bottom - y) < 920 or min(right - x, bottom - y) < 360:
        return None
    dims = rgb.shape[1::-1]
    seeds_nearby = seeds(prior, window, dims, None)
    if not seeds_nearby or not 240 <= seeds_nearby[0].span <= 1150:
        return None
    frame = rgb[y:bottom, x:right]
    seed = seeds_nearby[0]
    reference = _block_reference(seed)
    match = _corridors(frame, seed, reference)
    if not match:
        return None
    fit = result(match, window, dims, support_side=400, probes=81)
    # Project the original observations again. Reject a correction that
    # weakens their consensus significantly, even if some streets agree.
    from .alignment import point_residuals

    t = fit.transform
    median, p90 = point_residuals(points, *dims, t)
    if median > 1.35 * prior.result.residual_median_m or p90 > 1.25 * prior.result.residual_p90_m:
        # Text may be offset for legibility. Never move a measured symbol,
        # and never trade away a good text fit on block evidence alone.
        # Verify new pixels without further fitting before allowing a
        # displacement of up to half a line at the median.
        line = np.median([p.label.height for p in points]) * t.meters_per_pixel
        if (
            prior.result.transform.source != "place-consensus"
            or len(points) < 8
            or median > prior.result.residual_median_m + 0.5 * line
            or p90 > prior.result.residual_p90_m + 0.75 * line
            or not _check_blocks(frame, seed, match.peak, reference)
        ):
            return None
    t = replace(t, source="place-consensus+streets", confidence=prior.result.transform.confidence)
    return replace(fit, transform=t, control_points=points, road_match=replace(fit.road_match, transform=t))


def viewport(rgb, window=None):
    """A half-open rectangle in full-image coordinates, including sheet offsets."""
    h, w = rgb.shape[:2]
    crop = window or native.window(rgb)
    if tuple(crop) == (0, 0, w, h):
        crop = native.street_window(rgb)
    return tuple(crop)


def centerlines(frame, match):
    """Refine a verified view on the native screenshot grid.

    The patch residuals describe the registration that qualified this match.
    Report the final fine adjustment separately. It cannot promote a weak
    match or raise its confidence.
    """
    p = match.peak
    side = max(frame.shape[:2])
    # Below this scale the verification pass already sees individual
    # pixels. At large street widths the centre of a road can be flat.
    if side < 640 or p.span < 0.5 * min(2560, side):
        return match, 0.0
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    data = resize(gray, 2560) if side > 2560 else gray
    ref = tile(p.city)
    offset = (len(ref) - 1) * 0.5
    initial = p.x + offset, p.y + offset, p.span, p.angle
    correction, stats = native.centerlines(data, ref, initial, 18000)
    before, after, *changes = stats
    # Signal is measured in signed luma levels over the background.
    # A single sharp label in one quadrant must not move the entire map.
    gain = after - before
    if after < 2.0 or gain < 0.035 or sum(v > 0.04 * gain for v in changes) < 3 or min(changes) < -0.2 * gain:
        return match, 0.0
    dx, dy, real, imag = correction
    length = max(data.shape)
    # The optimizer moved atlas points onto the image, so invert that
    # correction before composing with the image-to-atlas registration.
    scale = p.span * np.exp(1j * p.angle) / (1 + complex(real, imag) / length)
    center = complex(p.x, p.y) - scale * complex(dx, dy) / length
    updated = Peak(p.score, p.city, center.real, center.imag, abs(scale), np.angle(scale))
    change = (abs(complex(dx, dy)) + 0.71 * abs(complex(real, imag))) * side / length
    return match._replace(peak=updated), change


def _registered(frame, match, window, dims):
    """Check an accepted camera against a finer grid of independent streets."""
    p = match.peak
    if max(frame.shape[:2]) < 430:
        return result(match, window, dims)
    side = 448
    gray = cv2.cvtColor(resize(frame, side), cv2.COLOR_RGB2GRAY)
    kernel = np.ones((7, 7), np.uint8)
    light = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    signal = np.where(gray > 170, cv2.min(dark, 8), cv2.min(light, 10))
    query = _detail(cv2.GaussianBlur(signal.astype(np.float32), (5, 5), 0.75))
    unit = 2 ** int(np.clip(round(np.log2(p.span / side / 1.6)), 0, 3))
    n = 2048 // unit
    # Filtering a full 2048² float tile would cost 16 MiB per city. Cut
    # a pixel-aligned window including the search and convolution halo.
    x, y = p.x / unit + (n - 1) / 2, p.y / unit + (n - 1) / 2
    radius = int(0.5 * (abs(cos(p.angle)) + abs(sin(p.angle))) * p.span / unit) + 24
    x0, y0 = max(0, int(x) - radius), max(0, int(y) - radius)
    x1, y1 = min(n, int(x) + radius + 1), min(n, int(y) + radius + 1)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return result(match, window, dims)
    base = tile(p.city)[unit * y0 : unit * y1, unit * x0 : unit * x1]
    if unit > 1:
        base = cv2.resize(base, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    base = _detail(cv2.GaussianBlur(base.astype(np.float32), (7, 7), 1.05))
    pose = (x - x0, y - y0, p.span / unit, p.angle)
    patch = np.asarray(native.verify(query, base, pose, 12, 4))
    _, fine = fit_patches(p, patch, side, 4, detailed=True)
    aligned, change = centerlines(frame, fine or match)
    if fine is None:
        return result(aligned, window, dims, adjustment=change)
    return result(aligned, window, dims, support_side=side, probes=144, adjustment=change)


def _nearby_tiles(city):
    """Look up a named suburb without treating it as a map centre."""
    from .alignment import hint_rows
    from .georef_transform import lonlat_to_mercator

    anchors = {}
    for row in hint_rows(city):
        u, v = lonlat_to_mercator(row[3], row[4])
        for name, entry in entries().items():
            x, y = lonlat_to_mercator(*entry["center"])
            resolution = entry["resolution"]
            if max(abs(x - u), abs(y - v)) <= 1024 * resolution:
                anchors.setdefault(name, []).append((u, v))
    return anchors


def _near_view(fit, window, anchors):
    """A suburb should be in the viewport or just outside its edge."""
    from .georef_transform import lonlat_to_mercator

    left, top, right, bottom = window
    t = fit.transform
    x, y = lonlat_to_mercator(t.lon, t.lat)
    a, b = cos(t.rotation_radians), sin(t.rotation_radians)
    width, height = (right - left) * t.meters_per_pixel, (bottom - top) * t.meters_per_pixel
    margin = max(2500.0, 0.1 * max(width, height))
    for u, v in anchors.get(t.city, ()):
        dx, dy = u - x, v - y
        if abs(a * dx + b * dy) <= width * 0.5 + margin and abs(a * dy - b * dx) <= height * 0.5 + margin:
            return True
    return False


def _traffic_regions(labels):
    """A city in a venue caption may narrow a road search, never locate a map."""
    from . import landmarks
    from .alignment import key

    regions = title_cities(labels)
    if regions:
        return regions
    # A stacked title often appears as one OCR string, sometimes with
    # the spaces inside the place name missing. Keep the word boundary
    # before the name so a short suffix cannot match inside another word.
    tails = set()
    for label in labels[:400]:
        if label.confidence >= 85:
            words = label.text.split()
            tails.update(
                key(" ".join(words[i:])) for i in range(max(1, len(words) - 3), len(words))
            )
    names = {name for name in entries() if len(key(name)) >= 6 and key(name) in tails}
    if names:
        return names if len(names) <= 3 else set()
    venues = landmarks.lookup(labels)
    roads = landmarks.lookup(labels, streets=True)
    for name in entries():
        hits = set(venues.get(name, ())) | set(roads.get(name, ()))
        if len(hits) >= 2:
            names.add(name)
    return names if len(names) <= 3 else set()


def register_traffic(rgb, labels, city, window):
    """Recover a street pattern drawn on top of photographic imagery."""
    x, y, right, bottom = window
    frame = rgb[y:bottom, x:right]
    h, w = frame.shape[:2]
    if min(w, h) < 144 or max(w, h) > min(w, h) * 3.6 or not (city or labels):
        return None
    field = native.traffic(resize(frame, 1600) if max(w, h) > 1600 else frame)
    if field is None:
        return None
    anchors = None
    known = title_cities((), city) if city else _traffic_regions(labels)
    if city and not known:
        anchors = _nearby_tiles(city)
        known = set(anchors)
    if not known:
        return None
    # Preserve thin roads with partial pixel coverage. The traffic layer
    # need only cover a subset of the streets in the reference tile.
    field = cv2.sqrt(cv2.GaussianBlur(resize(field, 460), (7, 7), 1.0))
    peaks = fine_index().search(field, known, angles=(0.0,))
    match = verified(field, peaks, True, restricted=True, traffic=True)
    if not match or match.strength < 0.34 or match.peak.score < 0.34:
        return None
    if match.support < 11 and match.probes == 36 and match.peak.score < 0.68:
        return None
    fit = result(match, window, rgb.shape[1::-1], probes=match.probes)
    return fit if anchors is None or _near_view(fit, window, anchors) else None


def register(rgb, labels=(), city=None, *, prior=None, window=None, global_search=True):
    """A location hint limits the domain. It can never stand in for street evidence."""
    h, w = rgb.shape[:2]
    window = window or viewport(rgb)
    x, y, right, bottom = window
    frame = rgb[y:bottom, x:right]
    if min(frame.shape[:2]) < 75 or max(frame.shape[:2]) > min(frame.shape[:2]) * 3.6:
        return None
    known = title_cities(labels, city)
    anchors = None
    if city and not known:
        anchors = _nearby_tiles(city)
        if not anchors:
            return None
        known = set(anchors)

    def finish(match):
        fit = _registered(frame, match, window, (w, h))
        return fit if anchors is None or _near_view(fit, window, anchors) else None

    starting = seeds(prior, window, (w, h), known if city else None)
    if not known and not starting and not global_search:
        return None
    if known or starting:
        field = field_for(frame)
        if starting:
            known.update(p.city for p in starting)
            match = verified(field, starting, True, restricted=True)
            if match:
                return finish(match)
        peaks = fine_index().search(field, known, angles=(0.0,))
        match = verified(field, peaks, True, restricted=True)
        if match:
            return finish(match)
        if known:
            plain = field_for(frame, 4)
            peaks = fine_index().search(plain, known, angles=(0.0,))
            match = verified(plain, peaks, True, restricted=True)
            if match:
                return finish(match)
    if global_search:
        field = directional_field(frame)
        if field.std() < 0.12:
            return None
        scope = known if city or (prior and prior.automatic and known) else None
        match = index().initial_match(field, scope)
        if match:
            return finish(match)
        # Only revisit the gaps between sampled rotations on a miss.
        peaks = index().search(field, scope, sweep="gaps")
        match = verified(field, peaks, False, wide=True, restricted=bool(scope))
        if match:
            return finish(match)
        # A relief field without polarity assumptions recovers streets
        # crossing two differently coloured translucent layers.
        plain = field_for(frame, 3)
        peaks = index().search(plain, scope, sweep="quick")
        match = verified(plain, peaks, False, restricted=bool(scope))
        if match:
            return finish(match)
    return None
