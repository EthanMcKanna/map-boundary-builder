"""Register printed maps from repeated POI symbols and public institution names."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import gzip
from importlib import resources
import itertools
import re

import cv2
import numpy as np

from .geocoder import GeocodeResult
from .georef_transform import GeoreferenceTransform, mercator_to_lonlat
from .georeference import ControlPoint, GeoreferenceResult
from .ocr import OcrLabel


@lru_cache(maxsize=1)
def _index():
    # Group by postal town so a name shared by many states costs little to try.
    towns = defaultdict(list)
    with resources.files("map_boundary_builder").joinpath("civic.tsv.gz").open("rb") as stream:
        for row in gzip.decompress(stream.read()).decode().splitlines():
            town, rest = row.split("\t", 1)
            towns[town].append(rest)
    return towns


def find_markers(rgb):
    # Prefer square/circular symbols repeated in the same size and ink. Text
    # glyphs and numbered route shields tend to have low interior density.
    short = min(rgb.shape[:2])
    r, g, b = cv2.split(rgb)
    dark = cv2.min(r, cv2.min(g, b))
    delta = cv2.max(r, cv2.max(g, b)) - dark
    binary = ((delta > 72) & (dark < 100)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(binary)
    w, h, area = stats[1:, 2:].T
    valid = (w >= max(4, short * .004)) & (w <= short * .032) & (area > .62*w*h)
    valid &= (w >= .76*h) & (h >= .76*w)
    if not 4 <= valid.sum() <= 160:
        return []
    points = centers[1:][valid]
    size = w[valid]
    x, y = points.round().astype(int).T
    ink = rgb[y, x].astype(float)
    similar = np.max(np.abs(ink[:, None] - ink), axis=2) <= 46
    similar &= np.abs(np.log(size[:, None] / size)) < .34
    family = similar[similar.sum(axis=1).argmax()]
    return [(tuple(p), int(d)) for p, d in zip(points[family], size[family])]


@dataclass(frozen=True)
class _Match:
    point: ControlPoint
    marker: int
    key: str
    explicit: bool


_SCHOOL = re.compile(r" (el|elementary|middle|high|h s|primary|junior high|ms|es|hs)(?: school)?$")


def _school_name(text):
    match = _SCHOOL.search(text)
    if not match:
        return text, None
    level = match[1]
    if level in ("el", "elementary", "primary"):
        level = "es"
    elif level in ("middle", "junior high"):
        level = "ms"
    elif level in ("high", "h s"):
        level = "hs"
    return text[:match.start()], level


def _matches(town, rows, labels, markers, state_hint):
    by_state = defaultdict(list)
    schools = defaultdict(list)
    for text in labels:
        stem, level = _school_name(text)
        schools[stem].append((text, level))
    for row in rows:
        state, kind, title, lon, lat = row.split("\t")
        if state_hint and state != state_hint:
            continue
        if kind == "L":
            stem = re.sub(r" (?:public )?library$", "", title)
            aliases = [stem+" public library", stem+" library", title]
            if stem == town and town in labels:
                aliases.append("public library")
            matches = [(text, True) for text in dict.fromkeys(aliases) if text in labels]
            key = title
        else:
            stem, level = _school_name(title)
            if not level:
                continue
            matches = [
                (text, observed is not None)
                for alias in dict.fromkeys([stem, stem.split()[-1]]) if len(alias) >= 4
                for text, observed in schools.get(alias, ()) if observed in (None, level)
            ]
            key = stem + " " + level
        for text, explicit in matches:
            for idx, label in labels[text].items():
                center = markers[idx][0]
                geo = GeocodeResult(text, float(lon), float(lat), title, None, .5,
                                    "library" if kind == "L" else "school")
                point = ControlPoint(replace(label, x=center[0], y=center[1]), geo)
                by_state[state].append(_Match(point, idx, key, explicit))
    return by_state


def _consensus(matches, short, required, symbol_size):
    # Pair hypotheses followed by a one-to-one assignment and similarity refit.
    # Different text merges, abbreviations or repeated city labels cannot give
    # the same landmark multiple votes.
    if not required <= len(matches) <= 64 or len({m.key for m in matches}) < required:
        return
    # Do not cherry-pick a small subset from a page of contradictory names.
    explicit = {m.key for m in matches if m.explicit}
    required = max(required, (len(explicit) + 1) // 2)
    src = np.array([complex(*m.point.pixel) for m in matches])
    dst = np.array([complex(*m.point.mercator) for m in matches])
    # A crop changes the dimensions of the page, but not the positional
    # uncertainty of a pin. Allow roughly one marker of cartographic offset.
    tolerance = min(.028 * short, max(.018 * short, 1.7 * symbol_size))
    seen = set()
    for i, j in itertools.combinations(range(len(matches)), 2):
        if abs(src[i] - src[j]) < short * .14:
            continue
        k = (dst[i] - dst[j]) / (src[i] - src[j])
        if not 0.4 < abs(k) < 120:
            continue
        errors = abs((dst-dst[i])/k - (src-src[i]))
        ids, used, keys = [], set(), set()
        for n in errors.argsort():
            if errors[n] > 1.7 * tolerance:
                break
            m = matches[n]
            if m.marker in used or m.key in keys:
                continue
            if any(abs(dst[n]-dst[prev]) < .025*short*abs(k) for prev in ids):
                continue
            ids.append(n)
            used.add(m.marker)
            keys.add(m.key)
        key = tuple(sorted(ids))
        if len(ids) < required or key in seen or not any(matches[n].explicit for n in ids):
            continue
        seen.add(key)
        s, t = src[ids], dst[ids]
        pixels = np.array([s.real, s.imag])
        minor, major = np.linalg.eigvalsh(np.cov(pixels))
        if minor < (.048*short)**2 or major < (.12*short)**2:
            continue
        centered = s - s.mean()
        k = (t-t.mean()) @ centered.conj() / (abs(centered)**2).sum()
        # Strong rotations need extra support. Reflections of a narrow
        # constellation can look convincing with only four markers.
        if not 0.4 < abs(k) < 120 or (len(ids) < 6 and abs(np.angle(k)) > np.pi/4):
            continue
        origin = t.mean() - k*s.mean()
        residual = abs(t - origin - k*s)
        if residual.max() > min(250, tolerance * abs(k)) or np.median(residual) > .65 * tolerance * abs(k):
            continue
        # PRESS residuals measure the prediction error for each landmark
        # when omitted from the fit. A lone distant dot can otherwise pull
        # the entire overlay out of place while fitting itself closely.
        leverage = 1 / len(s) + abs(centered)**2 / (abs(centered)**2).sum()
        if np.any(residual > 2 * tolerance * abs(k) * (1 - leverage)):
            continue
        yield [matches[n].point for n in ids], k, origin, residual


def _adjacent_labels(labels, markers):
    adjacent = defaultdict(dict)
    offsets = {}
    for label in labels[:300]:
        if label.confidence < 75 or len(label.text) < 4:
            continue
        text = " ".join(label.text.lower().split())
        for idx, ((x, y), size) in enumerate(markers):
            dx = max(0, abs(label.x-x) - label.width/2)
            dy = max(0, abs(label.y-y) - label.height/2)
            if (dx*dx + dy*dy <= (1.5*size)**2 and label.height < 4.5*size
                    and label.width <= 20*size):
                adjacent[text][idx] = label
                # A symbol's offset from the nearest label edge is independent
                # of the length of the text. Keep the edge orientation, too.
                side = complex(abs(label.x-x) - label.width/2, label.y-y)
                end = complex(label.x-x, abs(label.y-y) - label.height/2)
                if abs(side) <= abs(end):
                    anchor = ("left" if label.x > x else "right", side / size)
                else:
                    anchor = ("top" if label.y > y else "bottom", end / size)
                offsets[text, idx] = anchor
    # Some maps use a consistent anchor for most symbols. Disallow
    # unrelated nearby dots in that case, but preserve mixed layouts.
    required_votes = max(4, .65 * len(adjacent))
    for edge in ("left", "right", "top", "bottom"):
        group = {key: z for key, (side, z) in offsets.items() if side == edge}
        if len(group) < required_votes:
            continue
        offsets_xy = np.asarray(list(group.values()))
        center = complex(np.median(offsets_xy.real), np.median(offsets_xy.imag))
        voters = [(text, idx) for (text, idx), z in group.items() if abs(z-center) < .50]
        if (len({text for text, _ in voters}) >= required_votes
                and len({idx for _, idx in voters}) >= required_votes):
            for (text, idx), (side, z) in offsets.items():
                if side != edge or abs(z-center) > 1.25:
                    del adjacent[text][idx]
            return {text: sites for text, sites in adjacent.items() if sites}
    return adjacent


def fit_landmarks(rgb, labels: tuple[OcrLabel, ...], city: str | None, min_controls: int, *, markers=None):
    required = max(4, min_controls)
    if markers is None:
        markers = find_markers(rgb)
    if len(markers) < required:
        return None
    adjacent = _adjacent_labels(labels, markers)
    if len(adjacent) < required:
        return None
    index = _index()
    parts = city.lower().split(",") if city else []
    state = parts[1].strip().upper() if len(parts) > 1 and len(parts[1].strip()) == 2 else None
    towns = {parts[0].strip()} if city else {
        re.sub(r" (?:public library|library|station|city hall)$", "", key) for key in adjacent
    }
    height, width = rgb.shape[:2]
    short = min(width, height)
    fits = []
    symbol_size = np.median([size for _, size in markers])
    for town in sorted(towns & index.keys()):
        if len(town) < 4 or len(index[town]) < required:
            continue
        for candidates in _matches(town, index[town], adjacent, markers, state).values():
            for controls, k, origin, errors in _consensus(candidates, short, required, symbol_size):
                fits.append((town, controls, k, origin, errors))
    if not fits:
        return None
    fits.sort(key=lambda f: (-len(f[1]), np.median(f[4])/abs(f[2])))
    town, points, k, origin, errors = fits[0]
    for _, alt, gain, offset, _ in fits[1:]:
        if len(alt) < len(points):
            break
        if max(abs(origin-offset+(k-gain)*p) for p in (0, width, -height*1j, width-height*1j)) > .045*short*abs(k):
            return None
    lon, lat = mercator_to_lonlat(origin.real, origin.imag)
    transform = GeoreferenceTransform(town.title(), lon, lat, 0, 0, float(abs(k)), float(np.angle(k)),
                                      min(.82, .60 + .03*len(points)), "ocr-georeference:civic-markers")
    return GeoreferenceResult(transform, points, float(np.median(errors)), float(np.percentile(errors, 90)))
