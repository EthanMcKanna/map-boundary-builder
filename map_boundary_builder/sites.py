"""Identify a map from landmarks and street names, with or without point symbols."""

from __future__ import annotations

import gzip
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import replace
from math import cos, hypot, pi, sin
from pathlib import Path

import _boundary_native as native
import numpy as np

from . import landmarks
from .alignment import (
    _ROAD_TYPES,
    Association,
    _contradicted,
    _hint,
    _line_votes,
    _misplaced_neighbors,
    _named_center,
    associations,
    key,
    match_places,
    placement,
    qualified,
    solve,
    stable_projection,
    table,
)
from .georef_transform import lonlat_to_mercator, mercator_to_lonlat, pixel_to_lonlat
from .resources import cached_resource


def _addresses(labels, city):
    """A caption can supply a missing prefix, never a geographic control."""
    names = [city.partition(",")[0].strip()] if city else []
    for label in () if city else labels:
        if label.confidence >= 70 and re.fullmatch(r"[^,]{3,32},\s*[A-Za-z]{2}", label.text):
            name = label.text.partition(",")[0]
            if _hint(label.text) and name not in names:
                names.append(name)
    for name in names[:3]:
        tokens = [key(name) + key(l.text) for l in labels[:200]]
        for i, _, title, lon, lat, _, _, kind, _ in table("local").lookup(tokens, False):
            if len(key(labels[i].text)) >= 5 and labels[i].confidence >= 60:
                yield Association(i, labels[i], title, lon, lat, kind, 0.95, True, name)


def _pinned(matches, markers):
    """Match the end of a label to a nearby repeated symbol.

    Keep a second choice on crowded maps. The geometric solver enforces
    uniqueness of each text box, each symbol location and each named site.
    """
    by_box = {}
    for m in matches:
        if m.kind in ("road", "street"):
            continue
        if m.box not in by_box:
            l = m.label
            near = []
            for x, y, size in markers:
                if l.height > 5.4 * size or l.width > 35 * size:
                    continue
                dx, dy = abs(x - l.x), abs(y - l.y)
                # The reader can include a pictogram in the first or last
                # glyph. Keep corner symbols on multiline labels too, but
                # exclude a dot buried in the middle of a long word.
                if dx < l.width / 2 - 1.45 * size and dy < l.height / 2 - 0.35 * size:
                    continue
                gap = hypot(max(0, dx - l.width / 2), max(0, dy - l.height / 2)) / size
                if gap < 1.9:
                    near.append((gap, x, y))
            by_box[m.box] = sorted(near)[:2]
        for gap, x, y in by_box[m.box]:
            yield m._replace(label=replace(m.label, x=x, y=y), weight=m.weight / (1 + 0.17 * gap))


def _points(hits, labels, region, street):
    for token, (boxes, rows) in hits.items():
        # Multiple samples describe a line, not independent points. Decimate
        # them and let at most one point on a given street support a pose.
        step = (len(rows) + 19) // 20
        kind = "street" if street else "poi"
        weight = (0.57 if street else 1.0) * min(1.0, 0.54 + 0.07 * len(token))
        for box in boxes[:2]:
            label = labels[box]
            for lon, lat in zip(rows["lon"][::step].tolist(), rows["lat"][::step].tolist()):
                yield Association(
                    box,
                    label,
                    token,
                    lon * 1e-5,
                    lat * 1e-5,
                    kind,
                    weight * label.confidence * 0.01,
                    True,
                    region,
                )


def _local_symbols(labels, region, points):
    """Common shop names become useful once other names identify a region."""
    known = {p.box for p in points if p.kind == "poi"}
    keys = defaultdict(list)
    for i, label in enumerate(labels[:260]):
        if i in known or label.confidence < 70:
            continue
        token = landmarks._site_key(label.text)
        if len(token) < 3 or token in landmarks._GENERIC or token.isdigit():
            continue
        if len(token) >= 4:
            keys[token].append((i, True))
        if token.endswith("cityhall") and len(token) > 9:
            keys["cityhall"].append((i, False))
        if not token.endswith("pharmacy"):
            keys[token + "pharmacy"].append((i, False))
        if token.endswith("apts"):
            keys[token[:-4] + "apartments"].append((i, False))
    hits = landmarks.grouped(keys, only=region)
    for name, (pairs, rows) in hits.get(region, {}).items():
        for i, exact in pairs[:3]:
            for x, y in zip(rows["lon"].tolist(), rows["lat"].tolist()):
                yield Association(
                    i, labels[i], name, x * 1e-5, y * 1e-5, "site", 0.86 if exact else 0.65, exact, region
                )


def _scoped(points, centers):
    """Keep only sites near the user's qualified location, including its suburbs."""
    for p in points:
        x, y = p.world
        if any(hypot(x - u, y - v) <= 100_000 for u, v in centers):
            yield p


def _regions(labels, city):
    centers = _hint(city)
    if city and "," in city and not centers:
        return
    sites = landmarks.lookup(labels)
    ways = landmarks.lookup(labels, streets=True, implicit=True)
    candidates = []
    for region in sites.keys() | ways.keys():
        if city and not centers and key(region) != key(city.split(",")[0]):
            continue
        pois, roads = sites.get(region, {}), ways.get(region, {})
        count = len(pois.keys() | roads.keys())
        if count >= 3:
            strength = sum(1 / (len(v[1]) ** 0.25) for v in pois.values()) + 0.44 * len(roads)
            candidates.append((strength, region))
    for score, region in sorted(candidates, reverse=True)[:3]:
        if score < 1.5:
            continue
        points = [
            *_points(sites.get(region, {}), labels, region, False),
            *_points(ways.get(region, {}), labels, region, True),
        ]
        if centers:
            points = list(_scoped(points, centers))
        if points:
            yield region, points


@cached_resource(maxsize=1)
def facilities():
    with gzip.open(Path(__file__).with_name("civic.tsv.gz"), "rb") as f:
        return native.Gazetteer.facilities(f.read())


_LEVELS = (
    ("elementaryschool", "elementary", "el", "es", "elem", "primary", "primaryschool"),
    ("middleschool", "middle", "juniorhighschool", "juniorhigh", "ms"),
    ("highschool", "high", "hs"),
    ("publiclibrary", "library"),
)


def _facility_tokens(text, *, allow_bare=False):
    token = key(text)
    if not 4 <= len(token) <= 80:
        return
    yield token
    # Keep the grade level, including local district abbreviations.
    for endings in _LEVELS:
        matched = next((s for s in endings if token.endswith(s) and len(token) >= len(s) + 4), None)
        if matched:
            for s in endings:
                if matched != s:
                    yield token[: -len(matched)] + s
            return
    # A shorthand like "Lincoln" can stand for a school only after
    # other evidence has established the town.
    if allow_bare:
        for endings in _LEVELS[:3]:
            for suffix in endings:
                yield token + suffix


def _districts(labels, city):
    """Find towns with several independently named schools or libraries."""
    tokens = [
        (i, t) for i, l in enumerate(labels[:220]) if l.confidence >= 65 for t in _facility_tokens(l.text)
    ]
    if len(tokens) < 4:
        return
    groups = defaultdict(dict)
    for j, _, title, lon, lat, _, region, state, _ in facilities().lookup([t for i, t in tokens], False):
        i, t = tokens[j]
        if city and not qualified(city, "US." + state):
            continue
        label = labels[i]
        weight = label.confidence / 100 * (1 if t == key(label.text) else 0.87)
        group = groups[region, state]
        group.setdefault(
            (i, title, lon, lat),
            Association(
                i, label, title, lon, lat, "library" if "library" in title else "school", weight, True, region
            ),
        )
    ranked = []
    for (region, state), matches in groups.items():
        count = len({m.box for m in matches.values()})
        if count >= 3:
            ranked.append((count, region, state, list(matches.values())))
    centers = _hint(city)
    for _, region, state, points in sorted(ranked, reverse=True)[:4]:
        if centers:
            points = list(_scoped(points, centers))
        elif city and key(region) != key(city.partition(",")[0]):
            continue
        if len(points) >= 3:
            yield region.title(), points


def _institutions(town, labels):
    tokens = [
        (i, t)
        for i, label in enumerate(labels[:220])
        if label.confidence >= 67
        for t in _facility_tokens(label.text, allow_bare=True)
    ]
    if not tokens:
        return
    for j, _, title, lon, lat, _, _, _, _ in facilities().lookup(
        [t for _, t in tokens], False, region=town.casefold()
    ):
        i, t = tokens[j]
        label = labels[i]
        # Expanding the grade of a school is weaker than matching a
        # grade present on the sign. Preserve this distinction in the fit.
        full = t in _facility_tokens(label.text)
        yield Association(
            i,
            label,
            title,
            lon,
            lat,
            "library" if "library" in title else "school",
            1.0 if full else 0.68,
            full,
            town,
        )


def _change(s, other, w, h):
    """Largest change in projection at a corner, in image pixels."""
    return (
        max(
            hypot(
                s.tx - other.tx + (s.real - other.real) * a + (s.imag - other.imag) * b,
                s.ty - other.ty + (s.imag - other.imag) * a - (s.real - other.real) * b,
            )
            for a in (0, w)
            for b in (0, h)
        )
        / s.scale
    )


def _fit(name, matches, w, h, minimum, pinned, *, marker_size=0.0):
    # Three common names with no symbols (e.g. retailers and a city
    # hall) can form a plausible triangle in an unrelated city.
    if not pinned:
        minimum = max(4, minimum)
        # The reader retains both a stacked phrase and the words making
        # it up. They can compete for a name but describe one location.
        matches = _line_votes(matches)
    short = min(w, h)
    radius = max(5, short * (0.013 if pinned else 0.049))

    def hypotheses(points, limit):
        return solve(
            points, w, h, limit, scales=(0.18, 350.0 if pinned else 90.0), angle=0.90 if pinned else 0.38
        )

    candidates = hypotheses(matches, radius)
    viable = [
        s
        for s in candidates
        if len(s.ids) >= minimum
        and s.major >= (0.073 if pinned else 0.091) * short
        and s.minor >= (0.009 if pinned else 0.018) * short
        and s.omission <= 0.15 * short
        and s.uncertainty <= 0.13 * short
    ]
    if not viable:
        return None
    viable.sort(key=lambda f: f.score / (1 + 0.6 * abs(f.angle) + 2 * f.uncertainty / short), reverse=True)
    s = viable[0]
    # Printed symbols may be drawn clear of a road. Independently
    # fit a model at the symbol scale to detect a competing orientation
    # and recover redundant evidence on crowded layouts.
    broad = min(0.022 * short, 1.75 * marker_size)
    conflict = False
    limit_px = 0.013 * short
    if pinned and broad > radius and len(s.ids) >= 4:
        wide = hypotheses(matches, broad)
        if wide:
            conflict = any(
                other.score > 0.89 * wide[0].score
                and _change(s, other, w, h) > 0.06 * short
                and len(other.ids) >= len(s.ids)
                for other in wide
            )
        if (
            wide
            and not conflict
            and len(wide[0].ids) >= max(8, len(s.ids) + 1)
            and wide[0].minor > 0.065 * short
            and wide[0].uncertainty < 0.014 * short
        ):
            s = wide[0]
            viable = wide
            limit_px = min(0.018 * short, 1.38 * marker_size)
            radius = broad
    n = len(s.ids)
    support = [matches[i] for i in s.ids]
    exact = sum(m.exact for m in support)
    streets = sum(m.kind == "street" for m in support)
    close = []
    # Text printed beside a feature can shift the angle by several
    # degrees. A cluster around the same area is still useful for review.
    x, y = s.center(w, h)
    for other in viable[1:]:
        if other.score < 0.88 * s.score:
            continue
        # A second pairing with the same camera is corroboration. A
        # different map position or scale makes the answer ambiguous.
        shift = _change(s, other, w, h)
        if shift < 0.018 * short:
            continue
        if (
            pinned
            and shift < 0.038 * short
            and len(set(s.ids) & set(other.ids)) >= 0.75 * n
            and s.uncertainty < 0.008 * short
            and other.uncertainty > 1.6 * s.uncertainty
        ):
            # Same symbols, plus a displaced outlier. A fit that is
            # significantly less stable is not an independent location.
            continue
        close.append(other)
        u, v = other.center(w, h)
        if hypot(u - x, v - y) > 0.35 * short * s.scale or not 0.58 < other.scale / s.scale < 1.75:
            return None
    if n == 3 and (s.uncertainty > 0.052 * short or abs(s.angle) > 0.15 or streets > 0):
        return None
    if streets and (n < 4 or n - streets < 2 and n < 6):
        return None
    if pinned:
        # An outlier or collinear cluster can fit a small part of a
        # reflected layout. Give the competing orientation the same
        # marker choices, search space and residual budget.
        reflected = [m._replace(label=replace(m.label, x=w - 1 - m.label.x)) for m in matches]
        if any(t.score > 0.82 * s.score for t in hypotheses(reflected, radius)):
            return None
    # A redundant network with five exact names and seven symbols can
    # tolerate a little cartographic displacement. The leave-one-out corner
    # test below still applies to every automatic placement.
    limit = 0.011 if n == 4 else 0.020 if n >= 7 and exact >= 5 else 0.016
    automatic = (
        pinned
        and n >= 4
        and exact >= 3
        and s.p90 < limit_px
        and s.uncertainty < limit * short
        and s.omission < 0.035 * short
        and s.minor > max(0.009 * short, 3 * s.median)
        and stable_projection(s, support, w, h)
    )
    if not pinned:
        automatic = (
            n - streets >= 6
            and s.uncertainty < 0.022 * short
            and s.p90 < 0.017 * short
            and s.minor > 0.08 * short
            and s.omission < 0.035 * short
        )
    automatic = automatic and not close and not conflict
    confidence = min(0.94, 0.76 + 0.022 * n - 2 * s.uncertainty / short)
    return placement(
        s, matches, name, "symbol-consensus" if pinned else "landmark-consensus", automatic, confidence
    )


def _consistent(a, b, w, h, *, tolerance=0.065):
    # Two regions can share a name, or describe the same map using
    # different names. Compare where they put the image corners.
    def corners(t):
        from cmath import rect

        origin = complex(*lonlat_to_mercator(t.lon, t.lat))
        gain = rect(t.meters_per_pixel, t.rotation_radians)
        for x in (0, w):
            for y in (0, h):
                yield origin + gain * complex(x - t.origin_x_ratio * w, t.origin_y_ratio * h - y)

    scale = min(a.meters_per_pixel, b.meters_per_pixel)
    return all(abs(p - q) < tolerance * min(w, h) * scale for p, q in zip(corners(a), corners(b)))


def extends_support(prior, refined, w, h):
    """Keep the verified reach of the same placement after a stricter check."""
    if prior is None or prior.result.supported_radius_px is None:
        return False
    before, after = prior.result, refined.result
    if not refined.automatic and (after.supported_radius_px or 0) <= before.supported_radius_px:
        return False
    if refined.uncertainty_px > prior.uncertainty_px + 0.001 * min(w, h):
        return False

    # Searching for alternate readings slightly dilutes per-name weights.
    # That can lower a score despite independently confirming every point.
    def points(result):
        return {(p.geocode.lon, p.geocode.lat) for p in result.control_points}

    return points(before) <= points(after) and _consistent(
        before.transform, after.transform, w, h, tolerance=0.006
    )


def _verified_marks(s, symbols, styles, w, h, needed):
    """Measure each symbol once, and check the entire implied map extent."""
    short = min(w, h)
    if len(s.ids) < needed or s.omission > 0.018 * short:
        return None
    observations = np.array([styles[j] for j in s.ids])
    size, _ = np.median(observations, axis=0)
    # A corridor can be much narrower than the footprint of the map.
    # Require separation relative to actual disk size and to fit noise.
    narrow = s.minor < max(0.009 * short, 8 * s.p90, 5 * s.omission, 1.5 * size)
    if narrow:
        # Along a narrow corridor the two orientations look similar.
        # Require precise, exact matches and reject a credible mirror
        # even when all labels have already voted.
        if (
            s.minor < max(0.0035 * short, 4.5 * s.p90, 2 * s.omission, 0.56 * size)
            or s.major < 0.195 * short
            or s.p90 > 0.16 * size
            or not all(symbols[j].exact for j in s.ids)
        ):
            return None
        if any(
            len(other.ids) >= len(s.ids) and other.score >= s.score * 0.90
            for other in solve(symbols, w, h, max(size, 0.007 * short), reflected=True)
        ):
            return None
    elif s.minor < 0.035 * short:
        # Integer coordinates round a disk centre by up to half a pixel
        # per axis. Account for it only for a very tight, fully named fit.
        exact = all(symbols[j].exact for j in s.ids)
        rounding = hypot(0.5, 0.5) if exact and s.uncertainty < 0.002 * short else 0
        if s.omission > 0.5 * size + rounding or (
            s.minor < 0.015 * short and s.major < 0.16 * short
        ):
            return None
    if np.max(abs(observations[:, 0] - size)) > size * 0.4 or np.ptp(observations[:, 1]) > 85:
        return None
    # A reader may produce both a phrase and an individual word beside
    # the same dot. Neither distinct boxes nor distinct names suffice.
    support = [symbols[j] for j in s.ids]
    points = [complex(m.label.x, m.label.y) for m in support]
    if any(abs(p - q) < size * 1.5 for j, p in enumerate(points) for q in points[:j]):
        return None
    return (support, size) if stable_projection(s, support, w, h) else None


def _predicted_symbols(fits, symbols, labels, boxes, dots, by_box, w, h, radius):
    """Look up obscured captions using a triangle of independent symbols.

    The triangle alone cannot produce a location. It only narrows the
    spelling search at another printed disk. Extra readings must still
    pass the ordinary fit, including the leave-one-out and mirror checks.
    """
    s = fits[0]
    short = min(w, h)
    if (
        len(s.ids) != 3
        or s.uncertainty >= 0.006 * short
        or s.p90 >= radius * 0.5
        or s.major <= 0.12 * short
        or s.minor
        <= (0.006 if s.p90 < 0.0007 * short and s.omission < 0.0045 * short else 0.015) * short
    ):
        return
    support = [symbols[k] for k in s.ids]
    exact = sum(m.exact for m in support)
    if exact < 2 or any(
        other.score >= s.score * 0.9 and _change(other, s, w, h) > 0.04 * short
        for other in fits[1:]
    ):
        return
    used = {m.box for m in support}
    origin, gain = complex(s.tx, s.ty), complex(s.real, s.imag)
    limit = min(0.013 * short, max(radius, 2.5 * s.uncertainty)) * s.scale
    for j, x, y, size, tone in dots:
        i = boxes[int(j)]
        if i in used or any(hypot(m.label.x - x, m.label.y - y) < 0.04 * short for m in support):
            continue
        label = labels[i]
        token = key(label.text)
        generic = token in landmarks._GENERIC
        if not 4 <= len(token) <= 48 or token.isdecimal() or (generic and exact != 3):
            continue
        predicted = origin + gain * complex(x, -y)
        if max(abs(predicted.real), abs(predicted.imag)) > 20_037_508:
            continue
        lon, lat = mercator_to_lonlat(predicted.real, predicted.imag)
        for source in ("places", "neighborhoods", "public_sites"):
            nearby = table(source).local(token, lon, lat, min(15000, limit), fragments=exact == 3)
            for word, name, u, v, region, kind, cost in nearby:
                position = complex(*lonlat_to_mercator(u, v))
                if generic and (
                    token != word or abs(position - predicted) > min(limit, 0.005 * short * s.scale)
                ):
                    continue
                if not word or cost > min(5, 0.4 * len(word)) or abs(position - predicted) > limit:
                    continue
                if any(abs(complex(*m.world) - position) < 1 for m in by_box.get(i, ())):
                    continue
                # Even an exact spelling found by this location search
                # is dependent evidence. It never adds an exact vote.
                candidate = Association(
                    i, label, name, u, v, kind, 0.6 / (1 + cost / len(word)), False, region
                )
                yield candidate, candidate._replace(label=replace(label, x=x, y=y)), (size, tone)


_CAPTION_NAMESAKES = 24


def _ascii_reading(text, name):
    """Some readers omit a non-ASCII glyph instead of transliterating it."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return len(text) >= 5 and key(plain) == text


def _plain_spelling(match):
    """Recognize such a spelling as positive evidence only at a verified symbol."""
    return match.exact or _ascii_reading(key(match.label.text), match.name)


def _shared_omission(support):
    """Detect a systematic OCR omission, such as ø in several Danish names."""
    missing = {
        c
        for match in support
        for c in unicodedata.normalize("NFKD", match.name.lower())
        if not c.isascii() and c.isalpha()
    }
    return len(missing) == 1


def _omitted_names(labels):
    """Read through a lost glyph, even between two short parts of a name.

    The standard fuzzy index needs three common letters at one end.
    Neither end may survive when OCR misses the middle letter in Phú Đô.
    These candidates are always inexact and only used at physical symbols.
    """
    terms = [key(label.text) for label in labels]
    for i, _, name, u, v, _, region, kind, _ in table("omissions").lookup(
        terms, False, max_hits=_CAPTION_NAMESAKES
    ):
        label = labels[i]
        if label.confidence >= 76 and terms[i] not in landmarks._GENERIC:
            yield Association(i, label, name, u, v, kind, 0.48, False, region)


def joint_markers(
    rgb, labels, city, minimum, *, extra=None, recovering=False, villages=False, site_cache=None
):
    """Register symbols with no prior guess about location or text offsets.

    Town, district and landmark names constrain the same projection. Keep
    different readings and namesakes until their printed positions agree.
    """
    needed = max(4, minimum)
    if extra is None:
        extra = public_associations(
            labels, city, marked=True, approximate=recovering, site_cache=site_cache
        )
    # With the village index in play there are many short namesakes.
    # Require five precisely positioned symbols with exact readings.
    matches = (
        associations(
            labels, city, marked=True, anchored=recovering, villages=villages, fuzzy=not villages
        )
        + extra
    )
    recheck = recovering and not city and not villages and needed == 4 and len(labels) <= 64
    if recheck:
        known = {(m.box, m.lon, m.lat) for m in matches}
        matches.extend(m for m in _omitted_names(labels) if (m.box, m.lon, m.lat) not in known)
    by_box = defaultdict(list)
    for m in matches:
        if m.kind not in _ROAD_TYPES and m.label.confidence >= 68:
            by_box[m.box].append(m)
    if len(by_box) < (3 if recheck else needed):
        return None
    boxes = list(by_box)[:256]
    if recheck:
        boxes.extend(
            i
            for i, l in enumerate(labels)
            if i not in by_box
            and l.confidence >= 68
            and 4 <= len(key(l.text)) <= 48
            and not key(l.text).isdecimal()
        )
    dots = native.dots(rgb, [labels[i].oriented_box for i in boxes])
    if len({(x, y) for _, x, y, _, _ in dots}) < needed:
        return None
    symbols, styles = [], []
    for i, x, y, size, tone in dots:
        for m in by_box.get(boxes[int(i)], ()):
            symbols.append(m._replace(label=replace(m.label, x=x, y=y)))
            styles.append((size, tone))
    h, w = rgb.shape[:2]
    short, diagonal = min(w, h), hypot(w, h)
    radius = max(2.75, short * 0.005)
    fits = solve(symbols, w, h, radius, scales=(0.25, 640), angle=pi if villages else 0.36)
    if not fits:
        return None
    if recheck and len(fits[0].ids) == 3:
        additions = list(
            _predicted_symbols(fits, symbols, labels, boxes, dots, by_box, w, h, radius)
        )
        if not additions:
            return None
        for candidate, mark, style in additions:
            matches.append(candidate)
            symbols.append(mark)
            styles.append(style)
        fits = solve(symbols, w, h, radius, scales=(0.25, 640), angle=0.36)
        if not fits:
            return None
    s = fits[0]
    observations = _verified_marks(s, symbols, styles, w, h, needed)
    if observations is None:
        return None
    support, size = observations
    span = s.scale * diagonal
    if villages and (span > 600_000 or len(support) < 5):
        return None
    center = s.center(w, h)
    # Caption locations carry variable offsets, but four independently
    # identified symbols can distinguish namesakes when every omitted
    # symbol lands inside its own radius. Still check contradictory regions.
    exact = sum(m.exact for m in support)
    precise = exact == len(support) and s.omission <= size * 0.5 and s.p90 <= size * 0.18 and span < 300_000
    # Two readings with missing letters need proportionately stronger
    # geometry. Every omitted point must land inside its observed disk.
    corroborated = (
        exact >= max(2, len(support) - 3)
        and s.p90 < 0.17 * size
        and s.omission < 0.45 * size
        and span < 240_000
        and s.minor > 0.026 * short
        and s.major > 0.13 * short
        and all(len(key(m.name)) >= 5 and m.label.confidence >= 74 for m in support if not m.exact)
    )
    # Integer centres introduce up to half a pixel on each axis.
    rounding = 0.5 * hypot(1, 1) if exact == 4 and s.p90 < 0.17 * size else 0
    # A relatively isolated point can move further on omission. Only
    # allow this when the image corners are tightly constrained.
    if rounding and s.uncertainty < 0.002 * short and s.minor > 0.05 * short:
        rounding = max(rounding, 0.36 * size)
    # Latin-only OCR sometimes drops an entire glyph. This evidence
    # can only relax spelling checks when each omitted point still
    # lands well inside its own disk. The reading remains inexact.
    plain = all(_plain_spelling(m) for m in support)
    if (
        plain
        and (
            exact
            or (s.minor > 0.035 * short and s.omission < 0.2 * size and _shared_omission(support))
        )
        and s.p90 < 0.15 * size
        and s.omission < 0.3 * size
        and s.uncertainty < 0.002 * short
        and s.minor > 0.019 * short
        and s.major > 0.15 * short
        and span < 180000
    ):
        corroborated = True
        precise = True
    if (
        (exact < max(3, len(support) - 1) and not corroborated)
        or (len(support) == 4 and s.omission > 0.5 * size + rounding)
        or s.major < 0.11 * short
        or s.p90 > size * 0.65
        or s.uncertainty > 0.015 * short
        or max(map(abs, (*center, s.tx, s.ty))) > 20_037_508
        or _contradicted(matches, support, span, precise_marks=precise)
    ):
        return None
    if any(other.score >= 0.9 * s.score and _change(s, other, w, h) > 0.02 * short for other in fits[1:]):
        return None
    if len(support) <= 6 and len(by_box) > len(support):
        # Whole lines and cropped words read beside the same symbol are
        # competing readings, not independent contradictory observations.
        used = {(m.label.x, m.label.y) for m in support}
        shared = {m.box for m in symbols if (m.label.x, m.label.y) in used}
        remaining = [m for m in matches if m.box not in shared]
        if _misplaced_neighbors(remaining, support, s, w, h, 0.034 * diagonal):
            return None
        other_marks = [m for m in symbols if m.box not in shared]
        if _misplaced_neighbors(other_marks, support, s, w, h, max(radius, size)):
            return None
        if any(
            len(m.ids) >= len(s.ids) and m.minor >= 0.035 * short and m.score >= 0.95 * s.score
            for m in solve(symbols, w, h, radius, reflected=True)
        ):
            return None
    name, basis = (city, "city_hint") if city else _named_center(labels, support, center, span)
    confidence = min(0.985, 0.87 + 0.012 * len(s.ids) - 2 * s.uncertainty / short)
    public = any(m.kind == "landmark" for m in support)
    source = "landmark-symbol-consensus" if public else "place-symbol-consensus"
    return placement(s, symbols, name, source, True, confidence, city_basis=basis)


def confirm_symbols(rgb, labels, prior, city, minimum):
    """Check sparse caption fits against a larger set of physical anchors.

    Three town names printed at the same offset can fit perfectly while
    translating the entire map. An independently identified fourth pin
    distinguishes that translation from the true map origin.
    """
    if not prior or not prior.automatic or not 4 <= len(labels) <= 64:
        return prior
    result = prior.result
    points = result.control_points
    pinned = result.transform.source == "place-symbol-consensus"
    if len(points) > 5 or (not pinned and result.transform.source != "place-consensus"):
        return prior
    if not pinned:
        dots = native.dots(rgb, [p.label.oriented_box for p in points])
        if len({(x, y) for _, x, y, _, _ in dots}) < 3:
            return prior
    h, w = rgb.shape[:2]
    marked = joint_markers(rgb, labels, city, max(minimum, len(points)), recovering=True)
    if (
        marked
        and marked.uncertainty_px < 0.005 * min(w, h)
        and (not pinned or marked.uncertainty_px < prior.uncertainty_px)
        and _consistent(result.transform, marked.result.transform, w, h)
    ):
        return marked
    return prior


def refine_dots(rgb, prior, minimum, *, alternatives=()):
    """Replace offset place labels with their repeated point symbols.

    This only refines an established name consensus. A shape that resembles
    a dot cannot introduce a new label or vote twice for one location.
    """
    if not prior or not prior.automatic:
        return prior
    fit = prior.result
    t = fit.transform
    controls = fit.control_points
    needed = max(4, minimum, int(np.ceil(0.60 * len(controls))))
    if (
        len(controls) < needed
        or len(controls) > 128
        or t.source != "place-consensus"
        or fit.residual_p90_m < t.meters_per_pixel * 1.5
    ):
        return prior
    h, w = rgb.shape[:2]
    dots = native.dots(rgb, [p.label.oriented_box for p in controls])
    if len(dots) < needed:
        return prior
    # A station or a park may share its name with the surrounding
    # district. Give a nearby namesake a chance to explain the symbol
    # even if the offset caption was closer to the district centroid.
    nearby = defaultdict(list)
    for candidate in alternatives:
        nearby[candidate.label].append(candidate)
    symbols = []
    styles = []
    for box, x, y, size, tone in dots:
        index = int(box)
        cp = controls[index]
        label = replace(cp.label, x=x, y=y)
        geo = cp.geocode
        symbols.append(
            Association(
                index,
                label,
                geo.display_name,
                geo.lon,
                geo.lat,
                geo.place_type,
                label.confidence * 0.01,
                True,
            )
        )
        styles.append((size, tone))
        for m in nearby[cp.label]:
            if (m.lon, m.lat) == (geo.lon, geo.lat):
                continue
            u, v = cp.mercator
            a, b = m.world
            if hypot(a - u, b - v) <= 0.065 * min(w, h) * t.meters_per_pixel:
                symbols.append(m._replace(box=index, label=label))
                styles.append((size, tone))
    fits = solve(
        symbols,
        w,
        h,
        max(2.75, min(w, h) * 0.005),
        scales=(0.84 * t.meters_per_pixel, 1.16 * t.meters_per_pixel),
    )
    if not fits:
        return prior
    s = fits[0]
    if s.p90 > 0.50 * fit.residual_p90_m / t.meters_per_pixel or s.uncertainty >= prior.uncertainty_px:
        return prior
    observations = _verified_marks(s, symbols, styles, w, h, needed)
    if observations is None:
        return prior
    selected, size = observations
    confidence = min(0.985, 0.87 + 0.012 * len(s.ids) - 2 * s.uncertainty / min(w, h))
    refined = placement(
        s, symbols, t.city, "place-symbol-consensus", True, confidence, city_basis=fit.city_basis
    )
    if _consistent(t, refined.result.transform, w, h):
        return refined
    # Text offsets on opposite sides of a map can bias the original scale.
    # A complete set of unambiguous symbols may correct that extrapolation,
    # provided every original world location is unchanged and all withheld
    # points are predicted to within half a marker diameter.
    complete = len(controls) == len(selected) and all(
        match.world == controls[match.box].mercator for match in selected
    )
    if complete and s.omission < size * 0.5 and s.uncertainty < prior.uncertainty_px * 0.25:
        return refined
    return prior


def _site_records(terms, approximate, limit, cache):
    """Share name searches across readings of one image.

    A different crop can move every box or change the order of the
    captions. Reuse only the index rows and bind them to the current
    observations on every pass, including when one spelling occurs twice.
    """
    groups = {}
    missing = []
    for token in terms:
        key = token, approximate, limit
        if cache is not None and key in cache:
            groups[token] = cache[key]
        else:
            groups[token] = []
            missing.append(token)
    if missing:
        # One extra result distinguishes an ambiguous chain from a full
        # but usable set of namesakes. Preserve the native index order.
        records = table("public_sites").lookup(
            missing, approximate, approximate, max_hits=limit + 1
        )
        for i, token, name, lon, lat, _, region, _, cost in records:
            if cost and (len(token) < 7 or len(missing[i]) < 6):
                continue
            groups[missing[i]].append((name, lon, lat, region, cost))
        if cache is not None:
            for token in missing:
                values = groups[token]
                if len(cache) < 512 and len(values) <= _CAPTION_NAMESAKES:
                    cache[token, approximate, limit] = values
    return groups


def public_associations(labels, city=None, *, marked=False, approximate=False, site_cache=None):
    """Look up public landmark names, including non-Latin spellings.

    Several parks or hospitals can share a name. Never choose a namesake by
    popularity. Keep plausible candidates until the geometric consistency test.
    """
    terms = {}
    for i, label in enumerate(labels[:240]):
        token = key(label.text)
        if (
            label.confidence >= 68
            and 5 <= len(token.encode()) <= 96
            and not token.isdecimal()
            and token not in landmarks._GENERIC
        ):
            terms.setdefault(token, []).append(i)
    if len(terms) < 2:
        return []
    centers = _hint(city)
    if city and not centers:
        return []
    limit = 500 if centers else 256 if marked and len(terms) <= 24 else _CAPTION_NAMESAKES
    groups = _site_records(terms, approximate, limit, site_cache)
    hits = []
    for token, group in groups.items():
        if len(group) > limit:
            continue
        for name, lon, lat, region, cost in group:
            if centers:
                x, y = lonlat_to_mercator(lon, lat)
                if not any(hypot(x - u, y - v) <= 75000 for u, v in centers):
                    continue
            for i in terms[token][:2]:
                label = labels[i]
                hits.append(
                    Association(
                        i,
                        label,
                        name,
                        lon,
                        lat,
                        "landmark",
                        label.confidence * 0.01 / (1 + 0.52 * cost),
                        cost == 0,
                        region,
                    )
                )
    return hits


def _local_readings(labels, matches, w, h):
    """Check a damaged fourth name near its independently predicted location.

    A hypothesis from three anchors is never sufficient here. Reject
    disputed predictions and overlapping captions. Return extra spelling
    candidates to the original solver, never a camera.
    """
    short = min(w, h)
    solutions = solve(matches, w, h, 0.030 * short, scales=(0.25, 640), angle=0.36)
    if not solutions:
        return []
    s = solutions[0]
    support = [matches[i] for i in s.ids]
    if (
        len(support) != 3
        or sum(m.exact and m.label.confidence >= 70 for m in support) < 2
        or any(m.kind in _ROAD_TYPES for m in support)
        or s.minor < 0.03 * short
        or s.major < 0.11 * short
        or s.uncertainty > 0.025 * short
        or any(
            other.score >= 0.9 * s.score and _change(s, other, w, h) > 0.04 * short for other in solutions[1:]
        )
    ):
        return []
    origin, gain = complex(s.tx, s.ty), complex(s.real, s.imag)
    radius = min(0.035 * short, max(0.017 * short, 3 * s.uncertainty))
    additions = []
    for i, l in enumerate(labels[:64]):
        token = key(l.text)
        if (
            l.confidence < 60
            or not 5 <= len(token) <= 48
            or token.isdecimal()
            or token in landmarks._GENERIC
            or any(hypot(m.label.x - l.x, m.label.y - l.y) < 0.05 * short for m in support)
        ):
            continue
        p = origin + gain * complex(l.x, -l.y)
        if max(abs(p.real), abs(p.imag)) > 20_037_508:
            continue
        x, y = mercator_to_lonlat(p.real, p.imag)
        possibilities = []
        for source in ("places", "neighborhoods", "public_sites"):
            for word, name, lon, lat, region, kind, cost in table(source).local(
                token,
                x,
                y,
                min(15000, radius * s.scale),
                fragments=all(a.exact for a in support) and s.uncertainty < 0.014 * short,
            ):
                d = abs(complex(*lonlat_to_mercator(lon, lat)) - p) / s.scale
                if d > radius or len(word) < 5:
                    continue
                score = cost / max(len(word), len(token)) + 0.15 * d / radius
                # A reading selected with geographic help never counts as
                # an independent exact anchor, even for a common namesake.
                # The end of a nearby word sometimes runs into a caption.
                # If the entire name survived on one side, measure just
                # its share of the printed line. Keep the inexact vote.
                label = l
                if (
                    cost
                    and len(token) > len(word)
                    and len(word) >= 5
                    and (token.startswith(word) or token.endswith(word))
                ):
                    advance = max(l.width - l.height * 0.55, 0) / len(token)
                    diff = 0.5 * (len(token) - len(word)) * advance
                    dx = -diff if token.startswith(word) else diff
                    label = replace(
                        l,
                        x=l.x + cos(l.angle) * dx,
                        y=l.y + sin(l.angle) * dx,
                        width=l.width - 2 * diff,
                    )
                m = Association(i, label, name, lon, lat, kind, 0.6 / (1 + score), False, region)
                possibilities.append((score, m))
        if not possibilities:
            continue
        best, candidate = min(possibilities, key=lambda p: p[0])
        if any(
            score < best + 0.05 and abs(complex(*m.world) - complex(*candidate.world)) > s.scale * 3
            for score, m in possibilities
        ):
            continue
        additions.append(candidate)
    return additions


def _conflicting_label(result, labels, w, h):
    """An unused local name can disprove an otherwise plausible placement."""
    pose = result.transform
    controls = {key(p.label.text) for p in result.control_points}
    seen = set()
    # An administrative label often contains the name of a nearby town.
    # The town is not necessarily at the centre of that district.
    phrases = [(key(l.text), l) for l in labels[:80] if l.confidence >= 60]

    def in_phrase(token, label):
        for text, full in phrases:
            if len(text) < len(token) + 3 or token not in text:
                continue
            dx, dy = full.x - label.x, full.y - label.y
            c, s = cos(full.angle), sin(full.angle)
            if abs(dx * c + dy * s) <= full.width / 2 and abs(dy * c - dx * s) <= full.height / 2:
                return True
        return False

    words = [
        label
        for token, label in phrases
        if label.confidence >= 78 and len(token) >= 5 and not in_phrase(token, label)
    ]
    if not any(key(l.text) not in controls for l in words):
        return False
    # Keep all readings of the same label together. An unused namesake
    # must not veto a geographically consistent observation.
    candidates = associations(words, fuzzy=False) + public_associations(words)
    scale = pose.meters_per_pixel
    span = hypot(w, h) * scale
    center = complex(*lonlat_to_mercator(*pixel_to_lonlat(w / 2, h / 2, w, h, pose)))
    conflicts = set()
    for m in candidates:
        token = key(m.label.text)
        if token in seen or token in controls or m.kind in _ROAD_TYPES:
            continue
        if any(token in name or name in token for name in controls):
            continue
        point = complex(*m.world)
        if abs(point - center) > 0.9 * span:
            continue
        lon, lat = pixel_to_lonlat(m.label.x, m.label.y, w, h, pose)
        if abs(point - complex(*lonlat_to_mercator(lon, lat))) <= 0.095 * span:
            seen.add(token)
        elif token not in landmarks._GENERIC:
            conflicts.add(token)
    return bool(conflicts - seen)


def check_namesakes(fit, labels, w, h):
    """Downgrade a loose town fit when a nearby facility shares a caption.

    A station may be a kilometre from the town it serves. A three-point
    interpolation can even leave that station out. Search around the
    observed lines, including unused ones. Only the joint solver or an
    independent street / symbol alignment can settle such an ambiguity.
    """
    short = min(w, h)
    if not fit or len(labels) < 4:
        return fit
    result = fit.result
    pose = result.transform
    tight = fit.uncertainty_px < 0.01 * short
    if (
        pose.source != "place-consensus"
        or len(result.control_points) > 5
        or (tight and len(result.control_points) > 3)
        or not (fit.automatic or result.supported_radius_px is not None)
    ):
        return fit

    def review():
        proposed = replace(
            result, transform=replace(pose, confidence=0.4), supported_radius_px=None
        )
        return replace(fit, result=proposed, automatic=False)

    if len(result.control_points) <= 4 and _conflicting_label(result, labels, w, h):
        return review()
    anchors = {
        key(p.label.text): complex(*lonlat_to_mercator(p.geocode.lon, p.geocode.lat))
        for p in result.control_points
    }
    radius = min(15000, 0.13 * short * pose.meters_per_pixel)
    for label in labels[:80]:
        token = key(label.text)
        if not 5 <= len(token) <= 48 or label.confidence < 62 or token in landmarks._GENERIC:
            continue
        if tight and token in anchors:
            continue
        lon, lat = pixel_to_lonlat(label.x, label.y, w, h, pose)
        predicted = complex(*lonlat_to_mercator(lon, lat))
        for _, name, u, v, _, _, cost in table("public_sites").local(token, lon, lat, radius):
            # A dropped glyph cannot confirm a town, but the conflicting
            # station still casts doubt on a three-point interpolation.
            if cost and not _ascii_reading(token, name):
                continue
            site = complex(*lonlat_to_mercator(u, v))
            if abs(site - predicted) > radius:
                continue
            # A triangle has only two residual degrees of freedom. A
            # fourth name is an independent prediction even if the first
            # three fit nearly perfectly.
            if tight and abs(site - predicted) <= 0.012 * short * pose.meters_per_pixel:
                continue
            anchor = anchors.get(token)
            if anchor is not None and abs(anchor - site) < 0.006 * short * pose.meters_per_pixel:
                continue
            return review()
    return fit


def reviewable_captions(fit, short):
    """Can a later OCR pass provide a starting view for manual alignment?"""
    if not fit or fit.automatic or short <= 0:
        return False
    result = fit.result
    pose = result.transform
    points = result.control_points
    if (
        result.supported_radius_px is not None
        or pose.source != "public-landmark-consensus"
        or len(points) < 4
        or len({key(p.geocode.display_name) for p in points}) < 4
        or not any(p.geocode.place_type == "landmark" for p in points)
        or fit.uncertainty_px > 0.02 * short
        or result.residual_p90_m > 0.015 * short * pose.meters_per_pixel
    ):
        return False
    exact = sum(
        p.label.confidence >= 68 and key(p.label.text) == key(p.geocode.display_name)
        for p in points
    )
    return exact >= 3 or (
        exact == 2
        and fit.uncertainty_px < 0.012 * short
        and result.residual_p90_m < 0.006 * short * pose.meters_per_pixel
    )


def public_fit(rgb, labels, city=None, minimum=3, *, recovering=False, site_cache=None):
    """A fallback for maps outside the regional point and street extracts."""
    h, w = rgb.shape[:2]
    # A mark is a more precise observation than a caption centre. Keep
    # common names such as "Victory Park" for the symbol solver, without
    # feeding hundreds of namesakes to the much looser text-only fit.
    marked = public_associations(
        labels, city, marked=True, approximate=recovering, site_cache=site_cache
    )
    extra = marked
    if not city and len(marked) > _CAPTION_NAMESAKES:
        counts = Counter(m.box for m in marked)
        extra = [m for m in marked if counts[m.box] <= _CAPTION_NAMESAKES]
    if recovering and minimum <= 4:
        matches = associations(labels, city, anchored=True) + extra
        local = _local_readings(labels, matches, w, h)
        marked = marked + local
        extra = extra + local
    if marked:
        direct = joint_markers(rgb, labels, city, minimum, extra=marked, recovering=recovering)
        if direct and direct.result.transform.source == "landmark-symbol-consensus":
            return direct
    if not extra:
        return None
    candidate = match_places(labels, w, h, city, max(4, minimum), extra=extra, recovering=recovering)
    if not candidate:
        return None
    refined = refine_dots(rgb, candidate, minimum, alternatives=extra)
    result = refined.result
    pose = result.transform
    support = result.control_points
    landmarks_used = sum(p.geocode.place_type == "landmark" for p in support)
    if not landmarks_used:
        return None
    pinned = pose.source == "place-symbol-consensus"
    # A cartographic label can be far from a building entrance or a park
    # centroid. Require redundant evidence and bound the extrapolation at
    # the edge of the image, even when the label residuals are small.
    verified = (
        (refined.automatic or result.supported_radius_px is not None)
        and (pinned or len(support) >= 5 or landmarks_used < len(support))
        and refined.uncertainty_px <= (0.019 if len(support) <= 5 else 0.026) * min(w, h)
        and result.residual_p90_m <= 0.033 * min(w, h) * pose.meters_per_pixel
    )
    source = "landmark-symbol-consensus" if pinned else "public-landmark-consensus"
    if pose.source == "caption-offset-consensus":
        source = pose.source
    camera = replace(pose, source=source, confidence=pose.confidence if verified else 0.4)
    result = replace(
        result, transform=camera, supported_radius_px=result.supported_radius_px if verified else None
    )
    return replace(refined, automatic=verified and refined.automatic, result=result)


def locate(rgb, labels, city=None, minimum=3, *, markers=None):
    """Prefer achieved positional accuracy to raw numbers of label matches."""
    h, w = rgb.shape[:2]
    if markers is None:
        markers = native.markers(rgb)
    minimum = max(3, minimum)
    results = []
    if markers:
        for region, points in _districts(labels, city):
            fit = _fit(region, list(_pinned(points, markers)), w, h, minimum, True)
            if fit:
                results.append(fit)
        prefixed = list(_addresses(labels, city))
        towns = {m.region for m in prefixed}
        if city:
            towns.add(city.split(",")[0].strip())
        for town in sorted(towns):
            points = [*associations(labels, city or town), *prefixed, *_institutions(town, labels)]
            if city:
                points = list(_scoped(points, _hint(city)))
            fit = _fit(town, list(_pinned(points, markers)), w, h, minimum, True)
            if fit:
                results.append(fit)
    if not any(f.automatic for f in results):
        for name, points in _regions(labels, city):
            if markers:
                civic_points = _institutions(name, labels)
                points.extend(_scoped(civic_points, _hint(city)) if city else civic_points)
                extras = _local_symbols(labels, name, points)
                additional = list(_scoped(extras, _hint(city)) if city else extras)
                pins = list(_pinned([*points, *additional], markers))
                fit = _fit(
                    name, pins, w, h, minimum, True, marker_size=float(np.median([m[2] for m in markers]))
                )
                if fit:
                    results.append(fit)
            fit = _fit(name, points, w, h, minimum, False)
            if fit:
                results.append(replace(fit, automatic=False) if markers else fit)
    if not results:
        return None
    results.sort(
        key=lambda r: (r.automatic, r.quality / (1 + 7 * r.uncertainty_px / min(w, h))), reverse=True
    )
    winner = results[0]
    for other in results[1:]:
        if (
            other.automatic == winner.automatic
            and other.quality >= 0.78 * winner.quality
            and not _consistent(other.result.transform, winner.result.transform, w, h)
        ):
            return None
    return winner
