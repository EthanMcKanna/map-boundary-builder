"""Locate a map without a city label from geographically consistent OSM place names."""

from __future__ import annotations

from collections import defaultdict
from operator import attrgetter
from functools import lru_cache
import unicodedata

import numpy as np

from .geocoder import GeocodeResult
from .georef_transform import GeoreferenceTransform, lonlat_to_mercator, mercator_to_lonlat
from .georeference import (
    ControlPoint, GeoreferenceResult, confidence_from_fit, dedupe_control_points,
    residual_median_p90, robust_similarity_fit,
)
from .ocr import OcrLabel
from .osm_places import PlacePoint, load_osm_places_seed, parse_place_points


def _key(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if c.isalnum())


@lru_cache(maxsize=1)
def _place_index() -> dict[str, list[PlacePoint]]:
    # Seed boxes overlap. Deduplicate the same place before voting, including
    # nearby node/relation copies that represent the same settlement.
    index: dict[str, list[PlacePoint]] = defaultdict(list)
    for payload in load_osm_places_seed().get("overpass_places", {}).values():
        for place in parse_place_points(payload):
            group = index[_key(place.name)]
            if not any(abs(p.lon - place.lon) + abs(p.lat - place.lat) < 0.01 for p in group):
                group.append(place)
    return dict(index)


def fit_place_labels(
    labels: tuple[OcrLabel, ...], width: int, height: int, min_controls: int,
) -> GeoreferenceResult | None:
    """Resolve ambiguous names by geographic agreement, then verify pixel geometry."""
    required = max(5, min_controls)
    candidates = {}
    for label in sorted(labels, key=attrgetter("confidence"), reverse=True):
        key = _key(label.text)
        if len(key) >= 4 and label.confidence >= 60:
            candidates.setdefault(key, label)
    if len(candidates) < required:
        return None

    index = _place_index()
    matches = []
    for key, label in candidates.items():
        places = index.get(key, ())
        if 0 < len(places) <= 8:
            matches.append((label, places))
        if len(matches) >= 64:
            break
    if len(matches) < required:
        return None

    # Vote once per name for each neighbourhood. A second, geographically
    # disjoint cluster with equal support means the location is ambiguous.
    points = np.array([p.mercator for _, group in matches for p in group])
    starts = np.cumsum([0] + [len(group) for _, group in matches])
    x, y = points.T
    distance = np.hypot(x[:, None] - x, y[:, None] - y)
    nearest = np.minimum.reduceat(distance, starts[:-1], axis=1)
    votes = (nearest <= 140_000).sum(axis=1)
    winner = int(votes.argmax())
    if votes[winner] < required or np.any((distance[winner] > 280_000) & (votes == votes[winner])):
        return None

    controls = []
    for i, (label, places) in enumerate(matches):
        distances = distance[winner, starts[i]:starts[i + 1]]
        if distances.min() > 140_000 or np.count_nonzero(distances <= 140_000) > 1:
            continue
        p = places[int(distances.argmin())]
        controls.append(ControlPoint(label, GeocodeResult(
            label.text, p.lon, p.lat, p.name, None, 0.5, p.place_type,
        )))
    controls = dedupe_control_points(controls)
    if len(controls) < required:
        return None
    diagonal = float(np.hypot(width, height))
    fit = robust_similarity_fit(controls, inlier_threshold_pixel_multiplier=0.025 * diagonal)
    if fit is None:
        return None
    scale, rotation, tx, ty, inliers, errors = fit
    support = [controls[i] for i in inliers]
    if len(support) < required or len(support) * 2 < len(controls):
        return None
    median, p90 = residual_median_p90([errors[i] for i in inliers])
    # Avoid extrapolating from a single line of names or a tiny inset.
    pixels = np.array([c.pixel for c in support])
    minor, major = np.linalg.eigvalsh(np.cov(pixels.T))
    if (
        minor < max(0.015 * diagonal, median / scale) ** 2
        or major < (0.1 * diagonal) ** 2
        or p90 > 0.035 * scale * diagonal
    ):
        return None
    cities = [c.geocode.display_name for c in support if c.geocode.place_type == "city"]
    lon, lat = mercator_to_lonlat(tx, ty)
    transform = GeoreferenceTransform(
        city=cities[0] if len(cities) == 1 else "Inferred map area",
        lon=lon, lat=lat, origin_x_ratio=0.0, origin_y_ratio=0.0,
        meters_per_pixel=scale, rotation_radians=rotation,
        confidence=confidence_from_fit(len(support), len(controls), median, p90),
        source="ocr-georeference:place-consensus",
    )
    return GeoreferenceResult(transform, support, median, p90)


@lru_cache(maxsize=1)
def _named_areas():
    """Use only bundled administrative names with coordinates and bounds."""
    from .geocoder import load_geocoder_seed

    areas = set()
    for results in load_geocoder_seed().get("nominatim", {}).values():
        for item in results:
            kind = item.get("addresstype")
            name = item.get("name")
            if kind not in ("city", "region") or not name or not item.get("boundingbox"):
                continue
            south, north, west, east = map(float, item["boundingbox"])
            areas.add((kind, name, float(item["lon"]), float(item["lat"]), west, south, east, north))
    return tuple(areas)


def inferred_area_name(controls: list[ControlPoint]) -> str | None:
    """Name an anonymous fit only when its supporting places share one area."""
    if len(controls) < 5:
        return None
    x, y = np.array([point.mercator for point in controls]).T
    span = max(np.ptp(x), np.ptp(y))
    regional = span >= 30_000
    if regional and len(controls) < 8:
        return None
    kind = "region" if regional else "city"
    names = set()
    observed_cities = set()
    for area, name, lon, lat, west, south, east, north in _named_areas():
        if area != kind and not regional:
            continue
        if not all(west <= c.geocode.lon <= east and south <= c.geocode.lat <= north for c in controls):
            continue
        # Generous administrative boxes alone can label a distant suburb as a
        # major city. Require an observed place near the area's own center.
        cx, cy = lonlat_to_mercator(lon, lat)
        distances = np.hypot(x - cx, y - cy)
        if regional and area == "city":
            # A large municipality may span a regional-sized crop. Require
            # a direct city label matched to its own center inside the fit.
            if np.max(distances) <= 40_000 and any(
                distance < 150 and _key(c.label.text) == _key(name)
                for distance, c in zip(distances, controls)
            ):
                observed_cities.add(name)
            continue
        if np.min(distances) > (min(12_000, span * 0.25) if regional else 4_000):
            continue
        if np.max(distances) > (100_000 if regional else 18_000):
            continue
        names.add(name)
    names = names or observed_cities
    return names.pop() if len(names) == 1 else None
