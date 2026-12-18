"""Convert spatial evidence to an independently checkable map placement.

No city is required as an input. Ambiguous spellings and multiple sites for
one name survive until a single camera explains the other observations.
"""

from __future__ import annotations

import gzip
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from math import atan2, cos, hypot, log1p, pi, sin
from pathlib import Path
from typing import NamedTuple

import _boundary_native as native
import numpy as np

from . import place_index
from .geocoder import GeocodeResult
from .georef_transform import (
    GeoreferenceTransform,
    lonlat_to_mercator,
    mercator_to_lonlat,
)
from .records import ControlPoint, GeoreferenceResult, OcrLabel
from .resources import cached_resource


def key(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if c.isalnum())


_GENERIC = {
    "north",
    "south",
    "west",
    "east",
    "central",
    "downtown",
    "center",
    "centre",
    "school",
    "district",
    "heights",
    "town",
    "city",
    "village",
    "community",
    "university",
    "hospital",
    "college",
    "station",
    "airport",
    "museum",
    "area",
    "market",
    "plaza",
    "main",
    "river",
    "springs",
    "county",
    "park",
    "lake",
    "hill",
    "creek",
    "point",
    "beach",
    "map",
    "service",
    "road",
    "street",
    "drive",
    "avenue",
    "hotel",
    "library",
    "public",
    "stop",
    "metro",
    "transportation",
    "route",
    "pickup",
    "zone",
    "terminal",
    "shopping",
    "transit",
    "office",
    "garden",
    "gardens",
}
_TYPES = {"county", "region", "state", "statistical", "census"}
_ROAD_TYPES = {"road", "highway", "tertiary", "residential", "secondary", "primary", "trunk"}
_DIRECTIONS = {
    "n": "north",
    "s": "south",
    "e": "east",
    "w": "west",
    "ne": "northeast",
    "nw": "northwest",
    "se": "southeast",
    "sw": "southwest",
}
_ABBR = dict(
    st="street",
    dr="drive",
    rd="road",
    blvd="boulevard",
    ave="avenue",
    hwy="highway",
    ln="lane",
    pkwy="parkway",
    **_DIRECTIONS,
)


class Association(NamedTuple):
    box: int
    label: OcrLabel
    name: str
    lon: float
    lat: float
    kind: str
    weight: float
    exact: bool
    region: str = ""
    # Distinct OCR crops of one line can have different candidate
    # counts. Keep the original reading for ranking but share one vote.
    vote_id: int | None = None

    @property
    def world(self):
        return lonlat_to_mercator(self.lon, self.lat)

    def control(self):
        return ControlPoint(
            self.label,
            GeocodeResult(
                self.label.text,
                self.lon,
                self.lat,
                self.name,
                None,
                self.weight,
                self.kind,
            ),
        )


class Estimate(NamedTuple):
    real: float
    imag: float
    tx: float
    ty: float
    score: float
    median: float
    p90: float
    omission: float
    minor: float
    major: float
    uncertainty: float
    amplification: float | None
    ids: list[int]

    @property
    def scale(self):
        return hypot(self.real, self.imag)

    @property
    def angle(self):
        return atan2(self.imag, self.real)

    def center(self, w, h):
        return self.tx + (self.real * w + self.imag * h) / 2, self.ty + (self.imag * w - self.real * h) / 2


@dataclass(frozen=True)
class Placement:
    result: GeoreferenceResult
    automatic: bool
    quality: float
    uncertainty_px: float


# Each table has its own initialization lock. Both gzip and the C++ index
# builder release the GIL, so independent tables can load concurrently.
_TABLES = {name: cached_resource(maxsize=1)(place_index.load) for name in place_index.TABLES}


def table(name):
    return _TABLES[name](name)


def _tokens(labels, *, marked=False):
    for i, label in enumerate(labels[:240]):
        if label.confidence < 54 or len(label.text) > 80:
            continue
        raw = label.text.casefold().replace(".", "").strip()
        if (
            not raw
            or raw[0].isdigit()
            and not (re.match(r"\d+(st|nd|rd|th)\b", raw) or marked and sum(c.isalpha() for c in raw) >= 5)
        ):
            continue
        variants = [raw]
        # Double Vs and Ws have essentially the same silhouette at map scale.
        if "vv" in raw.replace(" ", ""):
            variants.append(raw.replace(" ", "").replace("vv", "w"))
        words = raw.split()
        if len(words) > 1 and any(t in _ABBR for t in words):
            variants.append(" ".join(_ABBR.get(t, t) for t in words))
        for text in dict.fromkeys(variants):
            k = key(text)
            # A pair of Han characters can spell a whole municipality.
            # Short Latin tokens are commonly fragments of app chrome.
            if (4 <= len(k) <= 45 or _logographic(k)) and k not in _GENERIC:
                yield i, k


def _logographic(word):
    return bool(re.fullmatch(r"[\u3400-\u9fff]{2,16}", word))


@cached_resource(maxsize=1)
def _qualifiers():
    with gzip.open(Path(__file__).with_name("qualifiers.tsv.gz"), "rt", encoding="utf8") as f:
        display = {}
        options = {}
        for line in f:
            code, name, *values = line.rstrip().split("\t")
            display[code] = name
            options[code] = set(values)
        return display, options


def qualified(city, region):
    """Check every supplied qualifier against this place's own country or region."""
    parts = [key(p) for p in city.split(",")[1:] if p.strip()]
    if not parts:
        return True
    _, names = _qualifiers()
    country = region.partition(".")[0]
    return all(p and (p in names.get(country, ()) or p in names.get(region, ())) for p in parts)


def hint_rows(city):
    if not city:
        return []
    token = key(city.partition(",")[0])
    options = [row for row in table("places").lookup([token], False) if qualified(city, row[6])]
    if not options and "," not in city:
        options = [
            row for row in table("local").lookup([token], False) if row[7] in ("city", "town", "region")
        ]
    if not options:
        options = [r for r in table("neighborhoods").lookup([token], False) if qualified(city, r[6])]
    if not options:
        options = [r for r in table("villages").lookup([token], False) if qualified(city, r[6])]
    return options[:16]


def _hint(city):
    return [lonlat_to_mercator(r[3], r[4]) for r in hint_rows(city)]


def associations(labels, city=None, *, fuzzy=True, anchored=False, marked=False, villages=False):
    tokens = list(_tokens(labels, marked=marked))
    if not tokens:
        return []
    names = [v for _, v in tokens]
    candidates = {}
    centers = _hint(city)
    if city and not centers:
        return []
    sources = ["local", "places", "neighborhoods"]
    if villages:
        sources.append("villages")
    if any(_logographic(word) for word in names):
        # Some country files list the romanized name as primary. Search
        # alternate scripts exactly, without adding historic Roman spellings
        # or airport codes to the automatic matcher's search space.
        sources.append("aliases")
    for source in sources:
        # Many small neighborhoods share a short name. Use exact matches
        # unless an independent street camera will verify the observation.
        errors = fuzzy and source != "aliases" and (source != "neighborhoods" or anchored)
        query = names if source != "aliases" else [s if _logographic(s) else "" for s in names]
        # A common district name can occur in hundreds of cities. During
        # recovery an independently verified layout can disambiguate them.
        limit = 256 if anchored and len(tokens) <= (24 if marked else 16) else 48
        for j, target, name, lon, lat, pop, region, kind, cost in table(source).lookup(
            query, errors, anchored, max_hits=limit
        ):
            i, token = tokens[j]
            label = labels[i]
            if kind in _TYPES or target in _GENERIC:
                continue
            if cost and (label.confidence < 64 or token.isdigit() or (source == "places" and len(token) < 6)):
                continue
            if source == "villages" and (
                label.confidence < 78 or cost and (len(token) < 8 or cost > 1)
            ):
                continue
            if centers:
                x, y = lonlat_to_mercator(lon, lat)
                if all(hypot(x - u, y - v) > 180_000 for u, v in centers):
                    continue
            weight = (0.4 + 0.006 * label.confidence) * min(1, 0.6 + len(token) / 16) / (1 + 0.52 * cost)
            if source == "neighborhoods":
                weight *= 0.9
            elif source == "villages":
                weight *= 0.85
            if kind in _ROAD_TYPES:
                weight *= 0.62
            # Rounding to a city block can merge the gazetteer's
            # neighbourhood and town centroids. A pin at close zoom
            # can distinguish them, so let the geometry resolve both.
            identity = (
                (i, target, lon, lat)
                if marked and anchored
                else (i, target, round(lon, 3), round(lat, 3))
            )
            candidates.setdefault(
                identity, Association(i, label, name, lon, lat, kind, weight, cost == 0, region)
            )
    return list(candidates.values())


def point_residuals(points, w, h, pose):
    """Measure control offsets at the final camera in projected metres."""
    origin = complex(*lonlat_to_mercator(pose.lon, pose.lat))
    pixel = complex(pose.origin_x_ratio * w, -pose.origin_y_ratio * h)
    factor = pose.meters_per_pixel * complex(cos(pose.rotation_radians), sin(pose.rotation_radians))
    distances = [abs(origin + (complex(*p.pixel) - pixel) * factor - complex(*p.mercator)) for p in points]
    median, tail = np.quantile(distances, (0.5, 0.9))
    return float(median), float(tail)


def verified_controls(labels, w, h, pose):
    """Check name anchors against an independent street solution in screen space."""
    from .georef_transform import pixel_to_lonlat

    if not labels:
        return []
    candidates = []
    for m in associations(labels, anchored=True):
        l = m.label
        if m.kind in _ROAD_TYPES or l.confidence < 64 or not m.exact and l.confidence < 80:
            continue
        x, y = lonlat_to_mercator(*pixel_to_lonlat(l.x, l.y, w, h, pose))
        projected = hypot(x - m.world[0], y - m.world[1]) / pose.meters_per_pixel
        # A printed name may be offset from its anchor by its own height.
        limit = min(0.043 * hypot(w, h), max(5.0, l.height * 1.65, 0.013 * min(w, h)))
        if projected <= limit and (m.exact or projected <= 0.72 * limit):
            candidates.append((projected / limit + 0.25 * (not m.exact), m))
    selected = []
    seen = set()
    for _, m in sorted(candidates, key=lambda v: v[0]):
        if key(m.name) in seen:
            continue
        l = m.label
        # Reject aliases, duplicate boxes and the subwords of a long name.
        if any(
            (
                abs(l.y - p.label.y) < 0.7 * max(l.height, p.label.height)
                and abs(l.x - p.label.x) < 0.55 * max(l.width, p.label.width)
            )
            or hypot(m.world[0] - p.world[0], m.world[1] - p.world[1])
            < pose.meters_per_pixel * 0.6 * l.height
            for p in selected
        ):
            continue
        selected.append(m)
        seen.add(key(m.name))
    return [m.control() for m in selected]


def solve(matches, w, h, radius, *, scales=(0.25, 4500.0), angle=pi, reflected=False):
    if len(matches) < 3:
        return []
    # Repeated branches are useful as checks but poor seeds. Preserve their
    # chance of voting by discounting, rather than deleting, common names.
    counts = Counter(m.box for m in matches)
    names = {}
    rows = [
        (
            w - 1 - m.label.x if reflected else m.label.x,
            m.label.y,
            *m.world,
            m.box if m.vote_id is None else m.vote_id,
            names.setdefault(key(m.name), len(names)),
            m.weight / (1 + 0.16 * log1p(counts[m.box] - 1)),
        )
        for m in matches[:4096]
    ]
    return [Estimate(*s) for s in native.solve(np.asarray(rows), w, h, radius, *scales, angle)]


def placement(solution, matches, city, source, automatic, confidence, *, city_basis=None, radius=None):
    s = solution
    lon, lat = mercator_to_lonlat(s.tx, s.ty)
    transform = GeoreferenceTransform(
        city, lon, lat, 0, 0, s.scale, s.angle, round(confidence, 4) if automatic else 0.4, source
    )
    controls = [matches[i].control() for i in s.ids]
    result = GeoreferenceResult(
        transform,
        controls,
        s.median * s.scale,
        s.p90 * s.scale,
        city_basis=city_basis,
        supported_radius_px=radius,
    )
    return Placement(result, automatic and radius is None, s.score, s.uncertainty)


def _named_center(labels, support, center, span):
    # A title is a useful name for an already located map, but its pixel
    # position is a UI choice. It never anchors a camera.
    titles = [label.text for label in labels if re.search(r",\s*[A-Za-z]{2}$", label.text)]
    for title in titles:
        if any(hypot(x - center[0], y - center[1]) < max(35000, 0.7 * span) for x, y in _hint(title)):
            return title.partition(",")[0].title(), "title"
    from .atlas import entries

    tiles = entries()
    reference = max(Counter(t["resolution"] for t in tiles.values()).items(), key=lambda x: x[1])[0]
    nearby = []
    for name, tile in tiles.items():
        x, y = lonlat_to_mercator(*tile["center"])
        radius = max(15000, min(41000, span * 0.55))
        distance = hypot(x - center[0], y - center[1])
        if tile.get("resolution", reference) > reference:
            if span > 72000 and distance < radius:
                return max(tile.get("aliases", [name]), key=len), "atlas"
        elif distance < radius:
            nearby.append((distance, name))
    if nearby:
        return min(nearby)[1], "atlas"
    # Maps commonly omit the central city and name only surrounding
    # districts. Reverse lookup is descriptive, after all camera tests.
    # Only use a nearby town for an urban or regional view, and do not
    # infer a country across a border without evidence on that side.
    if span <= 420000:
        nearest = table("places").nearby(*mercator_to_lonlat(*center))
        countries = {
            m.region.partition(".")[0]
            for m in support
            if "." in m.region and not m.region.startswith(".")
        }
        if nearest and (not countries or nearest[6].partition(".")[0] in countries):
            _, _, name, lon, lat, pop, _, _, _ = nearest
            x, y = lonlat_to_mercator(lon, lat)
            limit = max(5000, span * 0.22) if pop >= 50000 else max(2800, span * 0.05)
            if hypot(x - center[0], y - center[1]) <= limit:
                return name, "near_center"
    known = [m for m in support if m.kind in ("city", "town")]
    if known:
        return min(
            known, key=lambda m: (m.kind != "city", hypot(m.world[0] - center[0], m.world[1] - center[1]))
        ).name, "map_label"
    return min(
        support, key=lambda m: hypot(m.world[0] - center[0], m.world[1] - center[1])
    ).name + " area", "map_label"


def stable_projection(solution, support, w, h):
    # Close controls can agree to within a pixel yet disagree markedly at
    # the other end of the page. Regress again with each control withheld
    # and bound the maximum displacement at all four corners.
    points = [complex(m.label.x, -m.label.y) for m in support]
    world = [complex(*m.world) for m in support]
    gain = complex(solution.real, solution.imag)
    origin = complex(solution.tx, solution.ty)
    # Express the matched landmarks in the proposed image frame.
    targets = [(v - origin) / gain for v in world]
    sx, sy = sum(points), sum(targets)
    xx = sum(abs(z) ** 2 for z in points)
    xy = sum(z.conjugate() * p for z, p in zip(points, targets))
    corners = (0, w, -h * 1j, w - h * 1j)
    n = len(points) - 1
    delta = 0.0
    for point, target in zip(points, targets):
        x = (sx - point) / n
        y = (sy - target) / n
        spread = xx - abs(point) ** 2 - n * abs(x) ** 2
        if spread <= 1e-6:
            return False
        a = (xy - point.conjugate() * target - n * x.conjugate() * y) / spread
        b = y - a * x
        delta = max(delta, max(abs(b + (a - 1) * p) for p in corners))
    return delta < (0.016 if n < 4 else 0.024) * min(w, h)


def _contradicted(matches, support, span, *, precise_marks=False):
    """Compare a proposed fit to the spatial context of *all* the names.

    With hundreds of namesakes, a few distant towns can agree accidentally.
    Look for a stronger cluster without making any assumptions about where
    the labels were drawn, their order or the orientation of the image.
    """
    n = len(support)
    # Avoid counting the same name twice when a detector splits a line or
    # two data sources list different centroids for the same district.
    names = {}
    for m in matches:
        if m.exact and m.kind not in _ROAD_TYPES and m.label.confidence >= 70:
            names.setdefault(key(m.name), set()).add((round(m.lon, 2), round(m.lat, 2)))
    if n <= 6 and not precise_marks:
        options = Counter(m.box for m in matches)
        distinctive = sum(
            (m.exact and 1 <= len(names.get(key(m.name), ())) <= 3)
            or (not m.exact and options[m.box] == 1 and m.label.confidence >= 88)
            for m in support
        )
        if not distinctive and (n < 5 or span > 300_000):
            return True
        # With many homonyms, a good triangle can arise by chance. A pair
        # of names with few alternatives is needed to constrain the search.
        if n <= 4 and distinctive < 2:
            common = sum(len(names.get(key(m.name), ())) >= 8 for m in support)
            if common >= 2:
                return True
        if span > 1_000_000 and distinctive < n * 0.5:
            return True
        if n < 4 and distinctive < 2 and len(names) > n:
            return True
    if len(names) * 0.60 <= n or len(names) < n + 3:
        return False
    # Half-cell offsets keep a city that straddles a seam from disappearing.
    # Votes only veto inconsistent cameras. A cluster never provides a fit.
    cell_size = min(200_000.0, max(32_000.0, span * 0.5))
    regions = {}
    for token, coords in names.items():
        for lon, lat in coords:
            x, y = lonlat_to_mercator(lon, lat)
            u, v = int(x // cell_size), int(y // cell_size)
            for cell in ((u, v), (u + 1, v), (u, v + 1), (u + 1, v + 1)):
                found = regions.setdefault(cell, set())
                found.add(token)
                if len(found) * 0.60 > n and len(found) >= n + 3:
                    return True
    return False


def _misplaced_neighbors(matches, support, camera, w, h, radius, *, bounded=False):
    """Check unused, legible local names against a sparse hypothesis.

    Outliers anywhere in the world are uninformative. Two distinct names
    that should be on this map but are far from their printed locations
    are evidence against the fit. One could just be a title. For a fit
    confined to a small part of the frame, even a single contradiction
    inside the visible map is enough to withhold automatic placement.
    """
    used = {m.box for m in support}
    known = {key(m.name) for m in support}
    center = complex(w / 2, -h / 2)
    origin = complex(camera.tx, camera.ty)
    gain = complex(camera.real, camera.imag)
    local = 0.56 * hypot(w, h)
    rejected = set()
    for m in matches:
        if m.box in used or not m.exact or m.label.confidence < 80 or m.kind in _ROAD_TYPES:
            continue
        name = key(m.name)
        if name in known:
            continue
        p = (complex(*m.world) - origin) / gain
        if abs(p - center) <= local and abs(p - complex(m.label.x, -m.label.y)) > 2 * radius:
            if bounded and 0 <= p.real < w and 0 <= -p.imag < h:
                return True
            rejected.add(name)
            used.add(m.box)
            if len(rejected) >= 2:
                return True
    return False


def _caption_anchors(solution, support, matches, w, h):
    """Infer a common gap between labels and the places they identify.

    Each line may be set above or below its anchor. There are at most
    62 signed layouts to check. For each one, remove the best translation,
    rotation and scale, then solve for a single displacement per unit of
    type height. Four-name solutions need broad coverage in both axes
    and a particularly large reduction in residuals to be credible.
    """
    n = len(support)
    short, diagonal = min(w, h), hypot(w, h)
    if n == 4 and (solution.amplification >= 1.43 or solution.minor < 0.14 * short):
        return None
    if not (
        4 <= n <= 6
        and 0.006 * short < solution.p90 < 0.037 * short
        and solution.major >= 0.15 * short
        and solution.minor >= 0.055 * short
        and solution.scale * diagonal <= 250_000
        and all(m.exact and m.kind not in _ROAD_TYPES and m.label.confidence >= 76 for m in support)
    ):
        return None
    heights = np.array([m.label.height for m in support])
    if heights.min() <= 0 or heights.max() > min(1.85 * heights.min(), 0.06 * short):
        return None

    world = np.array([complex(*m.world) for m in support])
    world -= world.mean()
    spread = np.vdot(world, world).real
    if spread <= 1e-6:
        return None

    def residuals(points):
        gain = (points @ world.conj()) / spread
        return points - points.mean(axis=-1, keepdims=True) - gain[..., None] * world

    pixels = np.array([complex(m.label.x, -m.label.y) for m in support])
    angles = np.array([m.label.angle for m in support])
    normals = 1j * np.exp(-1j * angles)
    signs = 2 * ((np.arange(1, (1 << n) - 1)[:, None] >> np.arange(n)) & 1) - 1
    shifts = signs * normals * heights
    basis = residuals(shifts)
    errors = residuals(pixels)
    energy = np.sum(np.abs(basis) ** 2, axis=1)
    gap = (basis.conj() @ errors).real / np.maximum(energy, 1e-6)
    adjusted = errors - gap[:, None] * basis
    worst = np.max(np.abs(adjusted), axis=1)
    valid = (gap >= 0.39) & (gap <= 1.1) & (energy > n * heights.mean() ** 2 * 0.26)
    best, other = np.argsort(np.where(valid, worst, np.inf))[:2]
    if (
        not valid[best]
        or worst[best] > (0.0040 if n > 4 else 0.0026) * short
        or (n == 4 and (worst[best] > 0.175 * solution.p90 or gap[best] < 0.48 or gap[best] > 0.93))
        or (valid[other] and worst[other] < worst[best] + 0.0045 * short)
    ):
        return None

    # Leave each name out in turn. Evaluate its predicted gap and centre
    # analytically using the diagonal entries of the projection matrix.
    weight = 1 - 1 / n - abs(world) ** 2 / spread
    if np.min(weight) <= (0.097 if n > 4 else 0.19):
        return None
    axis, miss = basis[best], adjusted[best]
    remaining = energy[best] - abs(axis) ** 2 / weight
    if remaining.min() < 0.22 * heights.mean() ** 2:
        return None
    change = -(axis.conj() * miss).real / (weight * remaining)
    if (
        np.max(abs(change)) > (0.18 if n > 4 else 0.13)
        or np.max(abs(miss - change * axis) / weight) > (0.012 if n > 4 else 0.007) * short
    ):
        return None
    if _misplaced_neighbors(matches, support, solution, w, h, 0.034 * diagonal, bounded=True):
        return None

    shifted = list(matches)
    for j, xy in zip(solution.ids, pixels - gap[best] * shifts[best]):
        m = matches[j]
        shifted[j] = m._replace(label=replace(m.label, x=float(xy.real), y=float(-xy.imag)))
    found = solve(shifted, w, h, 0.008 * short, scales=(0.25, 640), angle=0.36)
    if not found or set(found[0].ids) != set(solution.ids):
        return None
    result = found[0]
    nearby = [shifted[i] for i in result.ids]
    if (
        result.amplification > (2.15 if n > 4 else 1.43)
        or result.uncertainty > (0.008 if n > 4 else 0.005) * short
        or not stable_projection(result, nearby, w, h)
    ):
        return None
    if any(
        len(m.ids) >= n
        and m.score >= solution.score * 0.9
        and m.p90 <= solution.p90 + 0.003 * short
        for m in solve(matches, w, h, 0.034 * diagonal, reflected=True)
    ):
        return None
    return result, nearby, shifted


def _type_residual(support, short):
    """Score placement along the label baselines separately from vertical offsets."""
    n = len(support)
    world = np.array([complex(*m.world) for m in support])
    world -= world.mean()
    size = np.linalg.norm(world)
    if size < 1e-6:
        return float("inf")
    world /= size
    angle = np.exp(1j * np.array([m.label.angle for m in support]))
    pixels = np.array([complex(m.label.x, -m.label.y) for m in support])
    scale = np.clip([m.label.height for m in support], 0.017 * short, 0.035 * short)
    # A name is often set above or below the place it describes. The
    # centre along the line is a tighter constraint than its baseline.
    unit = angle / scale
    b = unit * (pixels - pixels.mean())
    z = unit * world
    a = np.column_stack((unit, 1j * unit, z, 1j * z))
    x = np.vstack((a.real, a.imag / 3))
    y = np.concatenate((b.real, b.imag / 3))
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    return float(np.linalg.norm(x @ beta - y) / n**0.5)


def _precise_captions(s, support, matches, w, h, radius):
    """Check a sparse set of closely centred labels in both orientations."""
    n = len(support)
    short = min(w, h)
    # Flanking controls tolerate more text offset than a cluster at
    # one side of the image. Limit its amplification at all four corners.
    distributed = s.amplification < 1.5
    return (
        4 <= n <= 6
        and sum(m.exact for m in support) >= max(3, n - 1)
        and s.minor >= max(0.012 * short, 3.3 * s.p90)
        and s.major > 0.14 * short
        and s.p90 < (0.008 if distributed else 0.007) * short
        and s.omission <= (0.016 if distributed else 0.014) * short
        and s.uncertainty <= 0.013 * short
        and s.scale * hypot(w, h) <= 300_000
        and min(m.label.confidence for m in support) >= 68
        and stable_projection(s, support, w, h)
        and not _misplaced_neighbors(matches, support, s, w, h, radius, bounded=True)
        and not any(
            len(m.ids) >= n and m.p90 < max(0.015 * short, 2 * s.p90) and m.score >= 0.9 * s.score
            for m in solve(matches, w, h, radius, reflected=True)
        )
    )


def _ambiguous_sites(s, support, matches, short):
    # Parks, facilities and surrounding districts can share names. Check
    # for alternative controls about one caption away from each inlier.
    # One such name leaves an independent triangle. Two leave only a pair.
    disputed = 0
    for ref in support:
        if any(
            m.box == ref.box
            and m.exact
            and 0.018 * short * s.scale
            < abs(complex(*m.world) - complex(*ref.world))
            < 0.055 * short * s.scale
            for m in matches
        ):
            disputed += 1
    return disputed >= 2


def _line_votes(matches):
    """A phrase and a word cut out of it represent one printed position."""
    lines = {m.box: m.label for m in matches}
    if not 2 <= len(lines) <= 80:
        return matches
    groups = {}
    kept = []
    for box, label in sorted(lines.items(), key=lambda r: -r[1].width):
        word = key(label.text)
        for i, other, token, c, sine in kept:
            height = max(label.height, other.height)
            dx, dy = label.x - other.x, label.y - other.y
            along = abs(dx * c + dy * sine)
            across = abs(dy * c - dx * sine)
            # Whole-line and narrow word crops, including different OCR
            # readings. They may still compete for the same vote.
            if across < 0.65 * height and (
                along < 0.3 * other.width or (word in token and along < 0.5 * other.width)
            ):
                groups[box] = i
                break
        else:
            kept.append((box, label, word, cos(label.angle), sin(label.angle)))
    if not groups:
        return matches
    return [m._replace(vote_id=groups[m.box]) if m.box in groups else m for m in matches]


def match_places(
    labels,
    w,
    h,
    city=None,
    minimum=3,
    *,
    extra=(),
    street_hints: list[Placement] | None = None,
    recovering=False,
    villages=False,
):
    if villages:
        # Consult the long tail of small settlements only after the more
        # distinctive sources have failed. A triangle of homonyms is cheap.
        minimum = max(minimum, 4)
        recovering = True
    matches = associations(labels, city, anchored=recovering, villages=villages) + list(extra)
    if extra:
        matches = _line_votes(matches)
    if villages and not any(m.kind == "village" for m in matches):
        return None
    short = min(w, h)
    diagonal = hypot(w, h)
    radius = max(5.0, diagonal * 0.034)
    solutions = solve(matches, w, h, radius, scales=(0.25, 640), angle=0.36)
    if not solutions or len(solutions[0].ids) < 5:
        # Broad and rotated maps need stronger evidence to overcome
        # accidental triangles among namesakes on different continents.
        wide = solve(matches, w, h, radius, scales=(0.25, 4500.0))
        for s in wide:
            if abs(s.angle) <= 0.36 and s.scale <= 640:
                continue
            if len(s.ids) >= 5 and s.p90 < 0.025 * short:
                solutions.append(s)
            elif (
                villages
                and len(s.ids) >= 4
                and s.p90 < 0.04 * short
                and s.minor >= 0.09 * short
                and s.omission <= 0.09 * short
                and sum(matches[i].exact for i in s.ids) >= 3
            ):
                # Captions for rural districts can be far from the point
                # gazetteer. Allow a review overlay with extra corroboration.
                solutions.append(s)
        solutions.sort(key=lambda s: -s.score)
    # The labels may run along a river, a coast or a highway. A
    # near-collinear set cannot independently verify a two-dimensional map.
    # Use it only to aim a separate street search, never as an export.
    if street_hints is not None:
        for s in solutions:
            if len(s.ids) < 3:
                continue
            support = [matches[i] for i in s.ids]
            exact = sum(m.exact and m.kind not in _ROAD_TYPES for m in support)
            dense = len(s.ids) >= 7 and exact >= 4
            # A town cluster spanning two axes may still aim the street
            # search even if neither axis alone is long enough to export.
            extent = hypot(s.major, s.minor) if dense else s.major
            if extent < 0.105 * short:
                continue
            # Three reliable names can point at the right tile despite
            # a narrow baseline. Only a subsequent, independently verified
            # street match can turn this hint into a pose.
            if len(s.ids) == 3 and (
                exact < 3 or s.minor < 0.01 * short or any(m.label.confidence < 80 for m in support)
            ):
                continue
            # Many displaced neighbourhood names can establish the region
            # even when two local camera estimates disagree on rotation.
            if (
                s.p90 <= (0.052 if dense else 0.029) * short
                and s.omission <= (0.1 if dense else 0.05) * short
                and exact >= 2
            ):
                street_hints.append(placement(s, matches, city or "", "street-hint", False, 0))
                break
    # Consider a narrow corridor only during site recovery, where
    # the precise caption check below also tests the opposite orientation.
    floor = 0.012 if recovering and extra and not villages else 0.022
    solutions = [
        s
        for s in solutions
        if s.minor >= floor * short
        and s.omission < 0.16 * short
        and (len(s.ids) > 3 or s.uncertainty < 0.05 * short)
    ]
    if not solutions:
        return None
    s = solutions[0]
    support = [matches[i] for i in s.ids]
    n = len(support)
    exact = sum(m.exact for m in support)
    if villages and not (
        any(m.kind == "village" for m in support)
        and exact >= 3
        and len({key(m.name) for m in support}) >= minimum
        and s.scale * diagonal <= 600_000
    ):
        return None
    relative = s.uncertainty / short
    if (
        n < max(3, minimum)
        or s.major < 0.11 * short
        or s.minor < floor * short
        or s.omission > 0.16 * short
    ):
        return None
    rivals = [r for r in solutions[1:] if r.score >= 0.9 * s.score and len(r.ids) >= n - 1]
    # A town and its station can both score well in the broad search.
    # Break a tie only if the closer fit predicts every omitted exact
    # name and no rival explains the same pixels.
    if rivals and not (
        extra
        and recovering
        and not villages
        and n >= 4
        and exact == n
        and s.p90 <= 0.006 * short
        and s.omission <= 0.014 * short
        and any(m.kind == "landmark" for m in support)
        and all(r.p90 > max(3 * s.p90, 0.015 * short) for r in rivals)
    ):
        return None
    # Larger angles, ambiguous labels and long extrapolations need extra
    # independent observations. An unverified street name is not a point.
    streets = sum(m.kind in _ROAD_TYPES for m in support)
    if _contradicted(matches, support, s.scale * diagonal):
        return None
    if streets == n or (exact < 2 and n < 5 and s.p90 > 0.008 * short):
        return None
    # A few aligned names plus a distant namesake may explain one side of
    # an otherwise incompatible layout. Check the opposite orientation as
    # a veto only. It can never provide a location or an export.
    if n <= 6 and len({m.box for m in matches}) > n:
        if n <= 4 and _misplaced_neighbors(matches, support, s, w, h, radius):
            return None
        for mirror in solve(matches, w, h, radius, reflected=True):
            if (
                len(mirror.ids) >= max(4, n)
                and mirror.minor >= 0.022 * short
                and mirror.score >= 0.95 * s.score
                and mirror.p90 <= max(s.p90, 0.03 * short)
            ):
                return None
    automatic = (
        n >= 5
        and exact >= 3
        and relative < 0.055
        and s.p90 <= 0.04 * diagonal
        and s.minor > max(0.032 * short, s.median)
    )
    if abs(s.angle) <= 0.34 and exact >= 2 and n >= 4 and relative < 0.042 and s.p90 < 0.04 * short:
        automatic = True
    if (
        n == 3
        and abs(s.angle) < 0.14
        and s.minor > 0.052 * short
        and s.p90 < 0.009 * short
        and relative < 0.028
        and s.omission < 0.025 * short
        and (exact >= 2 or s.p90 < 0.005 * short)
    ):
        automatic = True
    if abs(s.angle) > 0.34:
        automatic &= n >= 5 and s.p90 < min(20, 0.025 * short) and exact >= n * 0.6
    automatic &= n - streets >= 3 and s.scale * diagonal < 9_000_000
    if n <= 4 and s.minor <= s.p90:
        automatic = False
    # Two exact names determine a similarity transform on their own.
    # Fuzzy names can confirm that prediction only when every omitted
    # label lands close to where the others put it. Keep a loose fit as
    # a hint for independent road and symbol checks.
    if n <= 4 and exact <= 2:
        # A single long, distinctive name can still constrain a triangle.
        # An extra match on a short OCR word adds much less evidence.
        long_name = (
            n == 3
            and exact == 2
            and all(
                m.exact or (len(key(m.label.text)) >= 10 and m.label.confidence >= 75)
                for m in support
            )
        )
        automatic &= (
            s.p90 < 0.006 * short and s.omission < 0.018 * short and (long_name or relative < 0.01)
        )
    # One or two parks can supplement a few district names on a map with
    # no symbols. Require their measured text centres to be much closer to
    # the corresponding points than we would for a dense name cluster.
    # This test cannot override another reason to withhold the projection.
    sites = sum(m.kind == "landmark" for m in support) if extra else 0
    sparse_sites = (recovering and (not villages or n < 6)) or (
        0 < sites < n and (sites < 3 or n == 4)
    )
    if villages:
        automatic &= exact >= min(4, n) and relative <= 0.035 and s.p90 < 0.030 * short
    precise = inferred = False
    if sparse_sites and sites and automatic and recovering and not villages and not streets:
        moved = _caption_anchors(s, support, matches, w, h) if n > sites else None
        if moved:
            inferred = precise = True
            s, support, matches = moved
            relative = s.uncertainty / short
        else:
            precise = _precise_captions(s, support, matches, w, h, radius)
    if s.minor < 0.022 * short and not precise:
        return None
    if sparse_sites and automatic and not precise:
        automatic = (
            (
                exact >= max(3, n - 1)
                or (
                    recovering
                    and exact >= max(2, n - 2)
                    and s.p90 <= 0.005 * short
                    and s.omission <= 0.012 * short
                )
            )
            and streets == 0
            and relative <= 0.010
            and s.p90 < 0.010 * short
            and s.minor >= 0.04 * short
            and stable_projection(s, support, w, h)
        )
    if (
        sparse_sites
        and sites
        and automatic
        and 4 <= n <= 6
        and not villages
        and _type_residual(support, short)
        > min(
            0.105 if inferred else 0.073, (0.194 if n >= 5 else 0.126) / max(1.0, s.amplification)
        )
    ):
        automatic = False
    # Bound the amplification of caption offsets. Solve the leverage
    # equation in fit.cpp for the maximum supported radius. If even one
    # image corner exceeds it, require a check of the actual vertices.
    limit = 1.5 if sparse_sites else 2.5
    if precise:
        # A centre error of r pixels per observation can move a corner by
        # at most r*sqrt(n)*amplification in the linear least-squares fit.
        # Estimate r from type size with a floor for observed omissions.
        type_size = (sum(m.label.height**2 for m in support) / n) ** 0.5
        error = max(0.009 * short, 0.46 * type_size, 1.1 * s.omission)
        limit = max(limit, min(2.35, 0.055 * short / (error * n**0.5)))
    supported = None
    if automatic and n <= 6 and s.amplification > limit and (sparse_sites or relative > 0.012):
        if (extra and not sparse_sites) or _misplaced_neighbors(
            matches, support, s, w, h, radius, bounded=True
        ):
            automatic = False
        else:
            supported = (n * limit**2 - 1) ** 0.5 * hypot(s.major, s.minor)
    if (
        sparse_sites
        and sites
        and n <= 4
        and automatic
        and relative > 0.006
        and _ambiguous_sites(s, support, matches, short)
    ):
        automatic = False
        supported = None
    x, y = s.center(w, h)
    if max(abs(x), abs(y), abs(s.tx), abs(s.ty)) > 20_037_508:
        return None
    name, basis = (city, "city_hint") if city else _named_center(labels, support, (x, y), s.scale * diagonal)
    confidence = min(0.98, 0.79 + 0.022 * n - 1.9 * relative - 0.015 * (n - exact))
    source = "caption-offset-consensus" if inferred else "place-consensus"
    if inferred:
        confidence = min(0.86, confidence)
    return placement(
        s, matches, name, source, automatic, confidence, city_basis=basis, radius=supported
    )
