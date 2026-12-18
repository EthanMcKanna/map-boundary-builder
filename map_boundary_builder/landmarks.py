"""Offline registration against named places independent of the source artwork."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from .resources import cached_resource
from hashlib import blake2b
from importlib import resources
import re
import unicodedata

import cv2
import numpy as np

from .geocoder import GeocodeResult
from .records import ControlPoint, GeoreferenceResult
from .georef_transform import GeoreferenceTransform, lonlat_to_mercator, mercator_to_lonlat

# Store a sorted, fixed-size digest per name. Never load the entire place
# vocabulary as Python strings. Coordinates are quantized to 1e-5 degrees.
RECORD = np.dtype([("hash", "<u8"), ("lon", "<i4"), ("lat", "<i4"), ("region", "u1")])
_GENERIC = frozenset("""
north east west south downtown center central park school library station airport
market medical high middle community elementary college mall city hall station
public branch village creek river lake springs apartments hospital heights bus
transit university senior service zone pickup shopping golf plaza recreation
police garden gardens supercenter office hotel apartments road street avenue
express complex center general towers inn court regional main square united
legend mapkey scale nottoscale mapnottoscale
""".split())


def normalize(name):
    ascii_name = unicodedata.normalize("NFKD", name.casefold()).encode("ascii", "ignore").decode()
    return "".join(re.findall("[a-z0-9]+", ascii_name.replace("&", "and")))


def digest(key):
    return int.from_bytes(blake2b(key.encode(), digest_size=8).digest(), "little")


@cached_resource(maxsize=3)
def _index(path):
    with resources.files(__package__).joinpath(path).open("rb") as stream:
        with np.load(stream, allow_pickle=False) as data:
            return data["records"], data["regions"].tolist()


# OCR can append a parking pictogram (P) and adjacent transit symbols.
# Keep designators like "Station B" and avoid broad fuzzy name matching.
_PARKING = re.compile(r"(?i:\b(?:station|park\s*(?:and|&)\s*ride))((?:\s+[A-Z]){0,2}\s+P)$")


def _site_key(text):
    symbols = _PARKING.search(text)
    if symbols:
        text = text[:symbols.start(1)]
    return normalize(text)


def lookup(labels, streets=False, *, implicit=False):
    keys = {}
    for i, label in enumerate(labels[:400]):
        if label.confidence < 75:
            continue
        text = label.text
        # Preserve the case clue when OCR joins "E" and "Fairview Rd".
        if streets and re.match(r"^[NSEW][A-Z][a-z]{2,}", text) and _ROAD_SUFFIX.search(text.lower().strip()):
            text = text[1:]
        key = street_key(text, implicit=implicit) if streets else _site_key(text)
        if not key:
            continue
        if (
            (len(key) >= 4 or key in ("heb", "cvs", "acc", "ymca"))
            and key not in _GENERIC
            and not key.isdigit()
        ):
            keys.setdefault(key, []).append(i)
    return grouped(keys, streets)


def grouped(keys, streets=False, *, only=None):
    """Bound namesakes after, rather than before, applying a known region."""
    if not keys:
        return {}
    records, regions = _index("streets.npz" if streets else "landmarks.npz")
    if only is not None and only not in regions:
        return {}
    region = None if only is None else regions.index(only)
    hashes = np.fromiter((digest(key) for key in keys), dtype=np.uint64)
    starts = records["hash"].searchsorted(hashes)
    stops = records["hash"].searchsorted(hashes, side="right")
    hits = defaultdict(dict)
    for key, start, stop in zip(keys, starts, stops):
        if stop == start or (region is None and stop - start > 1200):
            continue
        rows = records[start:stop]
        if region is not None:
            sub = rows[rows["region"] == region]
            if 0 < len(sub) <= 256:
                hits[only][key] = (keys[key], sub)
            continue
        for code in np.unique(rows["region"]):
            sub = rows[rows["region"] == code]
            if len(sub) <= 80:
                hits[regions[code]][key] = (keys[key], sub)
    return hits


def _candidates(matches, labels, markers):
    """One place may have multiple spellings or branches. Keep each pairing once."""
    from . import civic

    pairs = {}
    for key, (ids, rows) in matches.items():
        if key.startswith("@") and markers:
            continue
        # Repeated OCR merges produce nearly identical boxes. Keep at
        # most two distinct label sites for a street, and sample evenly
        # along long roads to keep the hypothesis matrix bounded.
        if not markers and key.startswith("@") and len(rows) > 22:
            rows = rows[np.linspace(0, len(rows) - 1, 22, dtype=int)]
        sites = []
        for i in ids[:4]:
            label = labels[i]
            if not markers:
                if (key.startswith("@") and len(sites) >= 2) or any(
                    abs(label.x - x) + abs(label.y - y) < 2 * label.height for x, y in sites
                ):
                    continue
                sites.append((label.x, label.y))
            if markers:
                nearby = []
                for j, ((x, y), size) in enumerate(markers):
                    # A symbol inside the text box is usually from a
                    # neighboring row on crowded POI maps.
                    if (
                        abs(label.x - x) < label.width / 2 - size
                        and abs(label.y - y) < label.height / 2 - 0.35 * size
                    ):
                        continue
                    dx = max(0, abs(label.x - x) - label.width / 2)
                    dy = max(0, abs(label.y - y) - label.height / 2)
                    if (
                        dx * dx + dy * dy <= (1.8 * size) ** 2
                        and label.height < 4.5 * size
                        and label.width < 20 * size
                    ):
                        # Prefer the symbol centered beside this row or
                        # column. OCR boxes can extend into the symbol.
                        side = np.hypot(dx, abs(label.y - y))
                        end = np.hypot(dy, abs(label.x - x))
                        nearby.append((min(side, end) / size, j, replace(label, x=x, y=y)))
                if nearby:
                    best = min(d for d, _, _ in nearby)
                    nearby = [(j, pt) for d, j, pt in nearby if d <= best + 0.55]
            else:
                nearby = [(i, label)]
            for j, pt in nearby:
                for lon, lat in zip(rows["lon"], rows["lat"]):
                    identity = j, lon, lat
                    if identity in pairs and len(pairs[identity][0]) >= len(key):
                        continue
                    pairs[identity] = key, len(rows), pt
                    if len(pairs) > 900:
                        return []
    return [
        (
            civic._Match(
                ControlPoint(
                    label, GeocodeResult(label.text, lon / 1e5, lat / 1e5, label.text, None, 0.5, "landmark")
                ),
                j,
                key,
                count <= 3 and not key.startswith("@"),
            ),
            count,
        )
        for (j, lon, lat), (key, count, label) in pairs.items()
    ]


def _hypotheses(pairs, short, pinned):
    """Seed with rare names, verify on all labels, including multi-branch chains."""
    if len(pairs) < 3:
        return
    pairs.sort(key=lambda row: (row[1], -len(row[0].key)))
    matches = [m for m, _ in pairs]
    source = np.asarray([complex(*m.point.pixel) for m in matches])
    target = np.asarray([complex(*m.point.mercator) for m in matches])
    i, j = np.triu_indices(min(40, len(matches)), 1)
    spread = abs(source[i] - source[j]) > 0.12 * short
    i, j = i[spread], j[spread]
    gain = (target[i] - target[j]) / (source[i] - source[j])
    ok = (abs(gain) > 0.5) & (abs(gain) < 100) & (abs(np.angle(gain)) < (0.7 if pinned else 0.3))
    gain, i = gain[ok], i[ok]
    if not len(i):
        return
    origin = target[i] - gain * source[i]
    distance = abs((target - origin[:, None]) / gain[:, None] - source)
    radius = short * (0.045 if pinned else 0.085)
    # Saturate the penalty for gross outliers. A loose cluster of nearby
    # markers should not overwhelm a smaller, much more precise consensus.
    support = np.maximum(0, 1 - (distance / radius) ** 2).sum(axis=1)
    spacing = (0.024 if pinned else 0.04) * short
    # Road samples repeatedly share coordinates and labels. Keep the
    # scalar duplicate checks in Python rather than boxing NumPy scalars
    # inside the innermost pair loop.
    pixels = source.tolist()
    coords = target.tolist()
    words = [m.key.lstrip("@") for m in matches]
    seen = set()
    for row in np.argsort(-support)[:64]:
        ids = []
        keys = set()
        separation = float(spacing * abs(gain[row]))
        for n in np.argsort(distance[row]).tolist():
            if distance[row, n] >= radius:
                break
            word = words[n]
            if word in keys:
                continue
            for k in ids:
                if (
                    abs(pixels[n] - pixels[k]) < spacing
                    or abs(coords[n] - coords[k]) < separation
                    or words[k] in word
                    or word in words[k]
                ):
                    break
            else:
                keys.add(word)
                ids.append(n)
        # Text can sit between two adjacent symbols. Also score the
        # tight core so extra, mispaired symbols cannot pull its scale.
        tight = [n for n in ids if distance[row, n] < 0.012 * short] if pinned else []
        for group in (ids, tight):
            key = tuple(sorted(group))
            if len(group) < 4 or key in seen:
                continue
            if sum(matches[k].explicit for k in group) < 2 and (pinned or len(group) < 7):
                continue
            seen.add(key)
            yield [matches[n] for n in group]


def _fit(points, short, shape=None):
    s = np.array([complex(*m.point.pixel) for m in points])
    t = np.array([complex(*m.point.mercator) for m in points])
    center = s - s.mean()
    ss = (abs(center) ** 2).sum()
    # The minor eigenvalue of a 2D covariance matrix is the spread
    # across the long axis. Compute it directly from the complex moments.
    minor = (ss - abs(center @ center)) / (2 * (len(s) - 1))
    clustered = ss < len(s) * (0.105 * short) ** 2 or minor < (0.04 * short) ** 2
    if clustered and (shape is None or len(s) < 5 or minor < (0.018 * short) ** 2):
        return
    if clustered and sum(m.explicit and len(m.key) >= 7 for m in points) < 3:
        return
    k = (t - t.mean()) @ center.conj() / ss
    offset = t.mean() - k * s.mean()
    errors = abs(t - offset - k * s)
    if abs(k) < 0.5 or abs(k) > 100:
        return
    leverage = 1 / len(s) + abs(center) ** 2 / ss
    heldout = errors / (1 - leverage)
    omission = heldout.max() / abs(k) / short
    if clustered:
        # A handful of points can fit tightly while implying a very
        # uncertain pose at the opposite corner. Compute every corner's
        # change under every leave-one-out refit via the hat matrix.
        h, w = shape
        if omission > 0.011 or minor < 36 * np.mean(errors**2) / abs(k)**2:
            return
        corners = np.array([0, w, -h * 1j, w - h * 1j]) - s.mean()
        if abs(corners).max() > 3.25 * np.sqrt(ss):
            return
        influence = 1 / len(s) + np.outer(corners, center.conj()) / ss
        shifts = abs(influence) * heldout / abs(k)
        if np.linalg.norm(shifts, axis=1).max() > 0.012 * short:
            return
    median = float(np.median(errors))
    return k, offset, errors, omission, median / abs(k) / short


def proposals(rgb, labels, city=None, markers=None, *, implicit=False):
    from . import civic

    hits = lookup(labels)
    roads = lookup(labels, streets=True, implicit=implicit)
    if implicit:
        hits = {r: sites for r, sites in hits.items() if len(sites) >= 2 and len(roads.get(r, ())) >= 2}
    for region, streets in roads.items():
        if region in hits or (not implicit and len(streets) >= 7):
            for key, row in streets.items():
                hits.setdefault(region, {})["@" + key] = row
    short = min(rgb.shape[:2])
    regions = sorted(hits, key=lambda r: -sum(1 / len(rows) ** 0.5 for _, rows in hits[r].values()))
    if not any(len(group) >= 4 for group in hits.values()):
        return
    if city:
        regions = [r for r in regions if normalize(city.split(",")[0]) == normalize(r)]
    if not regions:
        return
    if markers is None:
        markers = civic.find_markers(rgb)
    for region in regions[:4]:
        if len(hits[region]) < 4:
            continue
        for group in ([markers, []] if len(markers) >= 3 else [[]]):
            pinned = bool(group)
            pairs = _candidates(hits[region], labels, group)
            for subset in _hypotheses(pairs, short, pinned):
                fit = _fit(subset, short, rgb.shape[:2] if pinned else None)
                if fit:
                    yield region, pinned, subset, fit


_ROAD_SUFFIX = re.compile(
    r" (?:street|st|avenue|ave|road|rd|parkway|pkwy|highway|hwy|lane|ln|boulevard|blvd|trail|trl|drive|dr|way|place|pl|court|ct|circle|cir|pike)$"
)


_QUADRANT = {
    "northeast": "ne",
    "northwest": "nw",
    "southeast": "se",
    "southwest": "sw",
    "ne": "ne",
    "nw": "nw",
    "se": "se",
    "sw": "sw",
}


def street_key(text, *, implicit=False):
    text = text.lower().strip().rstrip(".")
    # A speck in the gap before the suffix is often read as a period.
    # Preserve abbreviations like N.W. when the suffix test fails.
    stem, dot, tail = text.rpartition(".")
    if dot and _ROAD_SUFFIX.fullmatch(" " + tail):
        text = stem + " " + tail
    text = re.sub(r"^(?:north|south|east|west|[nsew]) +", "", text.replace(".", "").strip())
    # Some cities print a quadrant after the street type. Preserve it
    # so two roads with the same name across town remain distinct.
    stem, _, tail = text.rpartition(" ")
    quadrant = _QUADRANT.get(tail, "") if _ROAD_SUFFIX.search(stem) else ""
    if quadrant:
        text = stem
    suffix = _ROAD_SUFFIX.search(text)
    if not suffix and not implicit:
        return None
    key = normalize(text[: suffix.start()] if suffix else text)
    if len(key) >= (5 if implicit else 4) and key not in _GENERIC and not key[0].isdigit():
        return key + quadrant


def _station_controls(rgb, labels, region, subset, k, origin):
    """Add symbols printed in a different ink from the main POI family.

    Look only beside a named station on an already verified map. A symbol
    can refine the fit, never establish the region or make a draft pass.
    """
    from . import civic

    stations = []
    for label in labels[:400]:
        if label.confidence < 85 or not 10 <= label.height <= 80:
            continue
        name = re.sub(r"\s+station$", "", label.text, flags=re.I)
        if name != label.text and len(normalize(name)) >= 4:
            stations.append(replace(label, text=name))
    if not stations:
        return []
    hits = lookup(stations).get(region, {})
    h, w = rgb.shape[:2]
    short = min(h, w)
    result = []
    for key, (ids, rows) in list(hits.items())[:12]:
        coords = np.array(
            [complex(*lonlat_to_mercator(x / 1e5, y / 1e5)) for x, y in zip(rows["lon"], rows["lat"])]
        )
        for i in ids[:2]:
            label = stations[i]
            padding = round(2.3 * label.height)
            if label.width > 350:
                continue
            x = max(0, round(label.x - label.width / 2) - padding)
            y = max(0, round(label.y) - padding)
            patch = rgb[y : round(label.y) + padding, x : round(label.x + label.width / 2) + padding]
            if not patch.size:
                continue
            circles = cv2.HoughCircles(
                cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY),
                cv2.HOUGH_GRADIENT,
                1,
                label.height * 0.45,
                param1=90,
                param2=16,
                minRadius=max(5, round(0.26 * label.height)),
                maxRadius=round(0.65 * label.height),
            )
            if circles is None:
                continue
            for cx, cy, radius in circles[0, :6]:
                u, v = float(cx + x), float(cy + y)
                if abs(u - label.x) < label.width / 2 or abs(v - label.y) > 0.7 * label.height:
                    continue
                disk = cv2.getRectSubPix(patch, (int(radius), int(radius)), (float(cx), float(cy)))
                if np.mean(np.ptp(disk, axis=2) > 70) < 0.48:
                    continue
                point = complex(u, -v)
                if any(abs(complex(*m.point.pixel) - point) < 0.028 * short for m in subset + result):
                    continue
                near = coords[abs(coords - origin - k * point) < min(0.026 * short * abs(k), 260)]
                # A station name is often shared by an adjacent retail
                # center. Require a platform cluster with one clear mode.
                if len(near) < 2:
                    continue
                neighbors = abs(near[:, None] - near) < 60
                cluster = neighbors[neighbors.sum(axis=1).argmax()]
                if cluster.sum() <= max(1, len(near) / 2):
                    continue
                target = near[cluster].mean()
                lon, lat = mercator_to_lonlat(target.real, target.imag)
                station = replace(label, text=label.text + " Station", x=u, y=v)
                control = ControlPoint(
                    station, GeocodeResult(station.text, lon, lat, station.text, None, 0.5, "landmark")
                )
                result.append(civic._Match(control, -1, key, True))
                break
    return result


def _options(rgb, labels, city, minimum, markers, *, implicit=False):
    options = []
    h, w = rgb.shape[:2]
    for region, pinned, subset, (k, origin, residuals, omission, fraction) in proposals(
        rgb, labels, city, markers, implicit=implicit
    ):
        n = len(subset)
        precise = sum(m.explicit and len(m.key) >= 7 for m in subset)
        road_count = sum(m.key.startswith("@") for m in subset)
        if implicit and (n < 6 or road_count < 2 or n - road_count < 2):
            continue
        street_support = not pinned and n >= 7 and road_count >= 4 and abs(np.angle(k)) <= 0.14
        if n < max(4, minimum) or omission > 0.15 or fraction > 0.05:
            continue
        if precise < 2 and not street_support:
            continue
        if not pinned and (abs(k) > 40 or abs(np.angle(k)) > 0.22 or (n < 5 and precise < 3)):
            continue
        if pinned and abs(np.angle(k)) > 0.45:
            continue
        # Predict how much uncertainty in rotation and scale is magnified
        # outside the marker cluster, particularly on tall screenshots.
        error = residuals / (abs(k) * min(h, w))
        score = n
        accepted = False
        if pinned:
            pixels = np.array([complex(*m.point.pixel) for m in subset])
            span = np.linalg.norm(pixels - pixels.mean())
            reach = max(abs(z - pixels.mean()) for z in (0, w, -h * 1j, w - h * 1j))
            uncertainty = reach * np.linalg.norm(error) / (span * np.sqrt(n - 2))
            score = float(np.sum(1 / (1 + (error / 0.012) ** 2)))
            accepted = (
                omission < 0.055
                and fraction < 0.02
                and residuals.max() < 350
                and uncertainty < 0.022
                and (
                    n >= 8
                    or (n >= 7 and omission < 0.027)
                    or (n >= 6 and omission < 0.014 and uncertainty < 0.013)
                    or (n == 5 and omission < 0.011 and uncertainty < 0.011 and span > 0.42 * min(h, w))
                )
            )
        options.append((pinned, score, -fraction, region, k, origin, residuals, subset, accepted))
    return options


def locate(rgb, labels, city, minimum, *, markers=None):
    """Return a reliable marker fit or an approximate starting view for manual review."""
    h, w = rgb.shape[:2]
    options = _options(rgb, labels, city, minimum, markers)
    if not options and len(labels) >= 12:
        # Some transit maps omit road suffixes, e.g. "Mainland" for
        # "Mainland Drive". Only use these names for a draft with separate
        # POI support. Never replace or break a tie between existing fits.
        options = _options(rgb, labels, city, minimum, [], implicit=True)
    if not options:
        return None
    options.sort(key=lambda option: option[:3], reverse=True)
    pinned, score, _, region, k, origin, residuals, subset, accepted = options[0]
    n = len(subset)
    for alt in options[1:]:
        if pinned != alt[0] or alt[1] < score - 0.25:
            continue

        def delta(p):
            return abs(origin - alt[5] + (k - alt[4]) * p) / (min(h, w) * abs(k))

        if region != alt[3] or delta((w - h * 1j) / 2) > 0.10 or abs(k - alt[4]) > 0.25 * abs(k):
            return None
        if accepted and max(delta(p) for p in (0, w, -h * 1j, w - h * 1j)) > 0.06:
            accepted = False
    if accepted:
        extra = _station_controls(rgb, labels, region, subset, k, origin)
        if extra:
            refined = _fit(subset + extra, min(h, w))
            if refined and refined[3] < 0.055 and refined[4] < 0.02 and refined[2].max() < 350:
                k, origin, residuals = refined[:3]
                subset = subset + extra
                n = len(subset)
    lon, lat = mercator_to_lonlat(origin.real, origin.imag)
    method = "osm-landmark-markers" if accepted else "landmark-review"
    transform = GeoreferenceTransform(
        region,
        lon,
        lat,
        0,
        0,
        float(abs(k)),
        float(np.angle(k)),
        min(0.85, 0.6 + 0.025 * n) if accepted else 0.4,
        method,
    )
    points = [m.point for m in subset]
    return GeoreferenceResult(
        transform, points, float(np.median(residuals)), float(np.percentile(residuals, 90))
    )
