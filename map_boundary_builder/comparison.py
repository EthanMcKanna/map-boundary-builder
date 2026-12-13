"""Validate edited geometry and compute directional changes between two map runs."""

from __future__ import annotations

import json
import math
from http import HTTPStatus

from shapely import STRtree, linestrings
from shapely.errors import GEOSException
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping, shape
from shapely.geometry.polygon import orient

MAX_BYTES = 1_000_000
MAX_POINTS = 6000
EARTH_RADIUS_KM = 6371.0088


def read_polygon(data, *, pixels=False):
    if not isinstance(data, dict) or data.get("type") not in ("Polygon", "MultiPolygon"):
        raise ValueError("Expected a Polygon or MultiPolygon.")
    polygons = data.get("coordinates")
    if data["type"] == "Polygon":
        polygons = [polygons]
    if not isinstance(polygons, (tuple, list)) or not polygons:
        raise ValueError("Missing polygon coordinates.")
    count = 0
    for rings in polygons:
        if not isinstance(rings, (tuple, list)) or not rings:
            raise ValueError("A polygon is empty.")
        for ring in rings:
            if not isinstance(ring, (tuple, list)):
                raise ValueError("Expected an array of polygon coordinates.")
            count += len(ring)
            if count > MAX_POINTS:
                raise ValueError("Simplify the boundary to at most 6,000 points.")
            if len(ring) < 4 or ring[0] != ring[-1]:
                raise ValueError("Each ring must be closed with at least three vertices.")
            for point in ring:
                if not isinstance(point, (tuple, list)) or len(point) != 2:
                    raise ValueError("Expected longitude and latitude.")
                lon, lat = point
                if pixels:
                    _check_pixel(point)
                elif (type(lon) not in (int, float) or type(lat) not in (int, float)
                      or not (-180 <= lon <= 180 and -85.051129 <= lat <= 85.051129)):
                    raise ValueError("Check the coordinates and map position.")
    # Only pass the checked coordinates to GEOS.
    result = shape({"type": data["type"], "coordinates": data["coordinates"]})
    if result.is_empty or not result.is_valid or result.area <= 0:
        raise ValueError("The boundary crosses itself or has no area. Undo the last edit and try again.")
    if not pixels and result.bounds[2] - result.bounds[0] >= 180:
        raise ValueError("Boundaries crossing the antimeridian are not supported.")
    return result


def _polygons(geom):
    if geom.is_empty:
        return
    if isinstance(geom, Polygon):
        yield geom
    elif hasattr(geom, "geoms"):
        for member in geom.geoms:
            yield from _polygons(member)


def _ring_area(ring):
    # Integrate between successive longitudes on the authalic sphere.
    points = list(ring.coords)

    def integral(a, b):
        lon1, lat1 = a
        lon2, lat2 = b
        # GeoJSON edges interpolate in lon/lat. Integrating the sine
        # exactly keeps totals additive when an intersection splits an edge.
        half = math.radians(lat2 - lat1) / 2
        factor = math.sin(half) / half if half else 1.0
        return math.radians(lon2 - lon1) * math.sin(math.radians((lat1 + lat2) / 2)) * factor

    return abs(math.fsum(integral(a, b) for a, b in zip(points, points[1:]))) * EARTH_RADIUS_KM ** 2


def area_km2(geom):
    return sum(_ring_area(p.exterior) - sum(map(_ring_area, p.interiors)) for p in _polygons(geom))


def _segments(geom):
    for poly in _polygons(geom):
        for ring in (poly.exterior, *poly.interiors):
            coords = list(ring.coords)
            yield from zip(coords, coords[1:])


def _check_complexity(before, after):
    # Two small but interleaved polygons can create millions of fragments.
    # Count potentially intersecting edge pairs in bounded batches first.
    left = linestrings(list(_segments(before)))
    right = linestrings(list(_segments(after)))
    limit = 50_000
    if len(left) * len(right) <= limit:
        return
    tree = STRtree(right)
    for start in range(0, len(left), 32):
        limit -= tree.query(left[start:start + 32]).shape[1]
        if limit < 0:
            raise ValueError("Too many overlapping edges. Simplify the boundaries and try again.")


def _check_pixel(point):
    if (not isinstance(point, (tuple, list)) or len(point) != 2
            or not all(type(v) in (int, float) and -100000 <= v <= 100000 for v in point)):
        raise ValueError("Invalid image position.")


def brush_edit(payload: dict) -> dict:
    """Apply a bounded stroke in image space without resampling other edges."""
    before = read_polygon(payload["pixels"], pixels=True)
    stroke = payload["stroke"]
    radius = payload["radius"]
    mode = payload["mode"]
    if (mode not in ("add", "erase") or not isinstance(stroke, list) or not 1 <= len(stroke) <= 128
            or type(radius) not in (int, float) or not .05 <= radius <= 10000):
        raise ValueError("Check the brush settings.")
    for point in stroke:
        _check_pixel(point)
    path = LineString(stroke) if len(stroke) > 1 else Point(stroke[0])
    brush = path.buffer(radius, quad_segs=6)
    _check_complexity(before, brush)
    result = before.union(brush) if mode == "add" else before.difference(brush)
    if result.is_empty:
        raise ValueError("Keep at least one area in the boundary.")
    if result.equals(before):
        raise ValueError("The brush missed the edge. Try a different position.")
    data = mapping(result)
    read_polygon(data, pixels=True)
    return {"pixels": data}


def measure(payload: dict) -> dict:
    before = read_polygon(payload["before"])
    old = area_km2(before)
    if "after" not in payload:
        return {"area_km2": old}
    after = read_polygon(payload["after"])
    _check_complexity(before, after)
    new = area_km2(after)
    features = []
    areas = {}
    for key, geom in (("added", after - before), ("removed", before - after), ("retained", before & after)):
        parts = [orient(poly) for poly in _polygons(geom)]
        areas[key] = area_km2(geom)
        if parts:
            features.append({
                "type": "Feature", "properties": {"change": key, "area_km2": areas[key]},
                "geometry": mapping(parts[0] if len(parts) == 1 else MultiPolygon(parts)),
            })
    return {
        "type": "FeatureCollection", "features": features,
        "summary": {
            "before_km2": old, "after_km2": new, "net_km2": new - old,
            "percent": 100 * (new - old) / old if old > 0 else None,
            "added_km2": areas["added"], "removed_km2": areas["removed"], "retained_km2": areas["retained"],
        },
    }


def geometry_request(handler) -> None:
    """Shared JSON endpoint for the streaming and inline web handlers."""
    try:
        length = int(handler.headers.get("Content-Length", "0"))
        if not 0 < length <= MAX_BYTES:
            raise ValueError("Supply a geometry request up to 1 MB.")
        payload = json.loads(handler.rfile.read(length))
        result = brush_edit(payload) if "stroke" in payload else measure(payload)
    except (TypeError, KeyError, RecursionError, UnicodeError, json.JSONDecodeError, GEOSException, OverflowError):
        handler.send_json({"error": "Invalid polygon data."}, status=HTTPStatus.BAD_REQUEST)
    except ValueError as exc:
        handler.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
    else:
        handler.send_json(result)
