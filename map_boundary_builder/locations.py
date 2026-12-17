"""Local city search and manual map starting points.

A city and its approximate centre are useful for navigation. They supply no
pixel control points, scale or rotation and can never authorize export.
"""

from __future__ import annotations

import re
from collections import Counter
from math import cos, log2, radians

import numpy as np

from .alignment import _qualifiers, hint_rows, key, qualified, table


def _aliases(query):
    token = key(query.partition(",")[0])
    return [r for r in table("aliases").lookup([token], False) if qualified(query, r[6])]


def _split(query):
    """Allow an omitted comma before a state code, province or country."""
    if "," in query or " " not in query or hint_rows(query) or _aliases(query):
        return query
    words = query.split()
    if len(words) > 1:
        for i in range(len(words) - 1, max(0, len(words) - 4), -1):
            candidate = " ".join(words[:i]) + ", " + " ".join(words[i:])
            if hint_rows(candidate) or _aliases(candidate):
                return candidate
    return query


def _label(row):
    return _place_label(row[2], row[6])


def _place_label(name, region):
    country = region.partition(".")[0]
    names, _ = _qualifiers()
    state = names.get(region)
    if not state or key(name) == key(state) and country != "US":
        return f"{name}, {names.get(country, country)}" if country else name
    return f"{name}, {state}" if country == "US" else f"{name}, {state}, {country}"


def _places(rows, limit=5):
    results = []
    seen = set()
    for row in rows:
        _, _, _, lon, lat, pop, region, _, _ = row
        k = region, round(lon, 4), round(lat, 4)
        if k in seen:
            continue
        seen.add(k)
        result = {
            "label": _label(row),
            "lon": lon,
            "lat": lat,
            "zoom": round(max(9.0, min(13.0, 13.0 - 0.5 * log2(max(1, pop / 12000)))), 1),
        }
        if row[7] == "neighborhood":
            nearest = table("places").nearby(lon, lat)
            if nearest and nearest[6] == region and key(nearest[2]) != key(row[2]):
                result["label"] = row[2] + ", " + _label(nearest)
        if any(item["label"] == result["label"] for item in results):
            result["label"] += f" ({lat:.2f}, {lon:.2f})"
        if row[8]:
            result["suggestion"] = True
        results.append(result)
        if len(results) >= limit:
            break
    return results


def resolve_city(city):
    """Keep exact inputs intact. Never silently correct a misspelling."""
    if not city or len(city) > 128:
        return city
    normalized = _split(city)
    if hint_rows(normalized):
        return normalized
    token = key(normalized.partition(",")[0])
    if not token:
        return city
    aliases = _aliases(normalized)
    if len(aliases) == 1:
        return _label(aliases[0])
    return city


def search(query):
    if not query or len(query) > 128:
        return []
    text = _split(" ".join(query.split()))
    token = key(text.partition(",")[0])
    if len(token.encode("utf8")) < 3 or token.isdecimal():
        return []
    # Exact hits always come first. Prefix and edit-distance matches are
    # offered only to the user, never interpreted as their chosen city.
    rows = [row for row in table("places").lookup([token], True, prefix=True) if qualified(text, row[6])]
    exact = [r for r in rows if r[8] == 0]
    # Include major alternative-language names even when there is a
    # smaller town with that spelling (Roma, for example).
    aliases = _aliases(text)
    if exact:
        aliases = [r for r in aliases if r[5] > exact[0][5]]
    districts = [r for r in table("neighborhoods").lookup([token], False) if qualified(text, r[6])]
    if exact and "," in text:
        # A qualified municipality takes priority over an unrelated
        # subdivision across the country with the same spelling.
        regions = {r[6] for r in exact}
        districts = [r for r in districts if r[6] in regions]
    primary = aliases + exact + districts
    if not primary:
        primary = [r for r in table("villages").lookup([token], False) if qualified(text, r[6])]
    return _places(primary or rows)


def _vicinity(labels):
    """Suggest a nearby view even on schematics that distort distance.

    Require two distinctive names in the same part of one metro. Repeated
    OCR, chain stores and highways spanning an entire city do not get
    independent votes. This produces no image-to-world transform.
    """
    from .landmarks import lookup, street_key

    places = lookup(labels)
    roads = lookup(labels, streets=True, implicit=True)
    regions = places.keys() | roads.keys()
    names = {r: places.get(r, {}).keys() | roads.get(r, {}).keys() for r in regions}
    frequency = Counter(token for words in names.values() for token in words)
    towns = sorted({key(l.text) for l in labels[:180] if l.confidence >= 88 and 5 <= len(key(l.text)) <= 32})
    candidates = table("places").lookup(towns, False)
    counts = Counter(r[1] for r in candidates)
    possible = []
    for region, terms in names.items():
        anchors = []
        for token in sorted(terms, key=lambda k: (-len(k), k)):
            if len(token) < 4 or frequency[token] > 2:
                continue
            sites = places.get(region, {})
            ids, rows = sites[token] if token in sites else roads[region][token]
            l = labels[ids[0]]
            if l.confidence < 78 or any(token in prev for prev, *_ in anchors):
                continue
            xs, ys = rows["lon"] * 1e-5, rows["lat"] * 1e-5
            strong = bool((token in sites and len(token) >= 9) or street_key(l.text))
            if np.ptp(xs) > 0.26 or np.ptp(ys) > 0.21:
                # A long street can cross a named town even though its
                # midpoint is miles outside. It supplies no centre on its
                # own. Test actual road samples near a distinct town name.
                if strong and token not in sites:
                    for _, name, _, x, y, *_ in candidates[:64]:
                        if counts[name] != 1 or name in token or token in name:
                            continue
                        ds = ((xs - x) * cos(radians(y))) ** 2 + (ys - y) ** 2
                        j = int(ds.argmin())
                        if ds[j] < 0.05**2:
                            anchors.append((token, float(xs[j]), float(ys[j]), 1 / frequency[token], True))
                            break
                continue
            weight = (1 if strong else 0.7) / frequency[token]
            anchors.append((token, float(np.median(xs)), float(np.median(ys)), weight, strong))
            if len(anchors) == 48:
                break
        # A named suburb is more useful than the centre of its metro.
        # Require another name nearby, from a different feature. A place
        # name that also appears as a road gets a single vote.
        if not anchors:
            continue
        for _, token, _, x, y, _, _, _, _ in candidates:
            if counts[token] > 4 or any(token == other for other, *_ in anchors):
                continue
            if any(
                (x - u) ** 2 + (y - v) ** 2 < 0.15**2 and token != other
                for other, u, v, _, _ in anchors
                if other in terms
            ):
                anchors.append((token, x, y, 1.0 if counts[token] == 1 else 0.85, True))
        if len(anchors) < 2:
            continue
        _, lon, lat, weights, strong = zip(*anchors)
        points = np.column_stack((lon, lat))
        scale = np.array([111 * cos(radians(lat[0])), 111])
        distance = np.linalg.norm((points[:, None] - points) * scale, axis=2)
        scores = (distance < 14) @ np.asarray(weights)
        members = distance[scores.argmax()] < 14
        if scores.max() < 1.65 or (members.sum() < 3 and not any(np.asarray(strong)[members])):
            continue
        center = np.median(points[members], axis=0)
        extent = np.max(np.linalg.norm((points[members] - center) * scale, axis=1))
        possible.append((float(scores.max()), region, *map(float, center), float(extent)))
    possible.sort(reverse=True)
    if not possible or len(possible) > 1 and possible[1][0] >= 0.8 * possible[0][0]:
        return []
    _, region, x, y, spread = possible[0]
    nearest = table("places").nearby(x, y)
    name = _label(nearest) if nearest else region
    return [
        {
            "label": name,
            "lon": round(x, 5),
            "lat": round(y, 5),
            "zoom": round(11 - log2(max(1, spread / 3)), 1),
            "approximate": True,
        }
    ]


def _nearby_names(labels):
    """Aim a manual view from co-occurring names, even on a distorted map.

    A pair provides no way to check an image transform. It can still
    identify a region if there is only one plausible cluster on Earth.
    """
    from .alignment import associations

    hits = [
        m
        for m in associations(labels, fuzzy=False)
        if m.region and m.label.confidence >= 89 and m.kind in ("city", "town", "neighborhood")
    ]
    from .sites import public_associations

    hits.extend(m for m in public_associations(labels) if m.label.confidence >= 89)
    if not 2 <= len(hits) <= 240:
        return []
    # Retain namesakes until after clustering. Repeated text, including
    # an OCR phrase and one of its words, must not supply two votes.
    names = {m.name: key(m.name) for m in hits}
    counts = Counter(names[m.name] for m in hits)
    hits = [m for m in hits if counts[names[m.name]] <= 12]
    if len(hits) < 2:
        return []
    positions = np.array([(m.lon, m.lat) for m in hits])
    factors = 111 * np.cos(np.radians(positions[:, 1]))
    diff = positions[:, None, :] - positions
    distance = np.hypot(diff[:, :, 0] * factors[:, None], diff[:, :, 1] * 111)
    district = np.array([m.kind in ("neighborhood", "landmark") for m in hits])
    radius = np.where(district[:, None] | district[None, :], 28.0, 85.0)
    neighborhoods = distance <= radius
    clusters = []
    for i, indices in enumerate(neighborhoods):
        if indices.sum() < 2:
            continue
        factor = factors[i]
        group = []
        for j in distance[i].argsort():
            if not indices[j]:
                continue
            m = hits[j]
            word = names[m.name]
            if any(
                word in names[n.name]
                or names[n.name] in word
                or (
                    abs(m.label.x - n.label.x) < 0.5 * max(m.label.width, n.label.width)
                    and abs(m.label.y - n.label.y) < max(m.label.height, n.label.height)
                )
                for n in group
            ):
                continue
            group.append(m)
            if len(group) == 16:
                break
        if len(group) < 2 or (len(group) == 2 and min(counts[names[m.name]] for m in group) > 4):
            continue
        coords = np.array([(m.lon, m.lat) for m in group])
        center = coords.mean(axis=0)
        distances = np.linalg.norm((coords - center) * [factor, 111], axis=1)
        spread = float(distances.max())
        if spread < 0.25:
            continue
        closest = group[int(distances.argmin())]
        clusters.append((len(group), spread, center, closest))
    if not clusters:
        return []
    clusters.sort(key=lambda c: (-c[0], c[1]))
    n, spread, (lon, lat), place = clusters[0]
    for count, _, (x, y), _ in clusters[1:]:
        if count < 0.8 * n:
            break
        if np.hypot((lon - x) * cos(radians(lat)), lat - y) * 111 > max(12, spread):
            return []
    name = _place_label(place.name, place.region)
    if place.kind == "landmark":
        nearest = table("places").nearby(lon, lat)
        if nearest and nearest[6] == place.region:
            name = _label(nearest)
    return [
        {
            "label": name,
            "lon": round(float(lon), 5),
            "lat": round(float(lat), 5),
            "zoom": round(11 - log2(max(1, spread / 3)), 1),
            "approximate": True,
        }
    ]


def starting_points(labels, city):
    """Locate the editor only. Preserve an explicit hint above all inferred places."""
    if city:
        return search(city)
    titles = []
    for label in labels[:180]:
        if label.confidence >= 82 and re.fullmatch(r"[^,]{3,40},\s*[^,\W\d_]{2,25}", label.text):
            titles.extend(hint_rows(label.text))
    if titles:
        return _places(titles, limit=3)
    from .atlas import entries, title_cities

    if len(labels) >= 2:
        vicinity = _vicinity(labels) or _nearby_names(labels)
        if vicinity:
            return vicinity
    names = title_cities([l for l in labels if l.confidence >= 82])
    return _places(
        [row for name in sorted(names) for row in hint_rows(name + ", " + entries()[name]["code"])], limit=3
    )
