"""Locate a map without a city label from geographically consistent OSM place names."""

from __future__ import annotations

from collections import defaultdict
from operator import attrgetter
from functools import lru_cache
import unicodedata

import numpy as np

from .geocoder import GeocodeResult
from .georef_transform import GeoreferenceTransform, mercator_to_lonlat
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
