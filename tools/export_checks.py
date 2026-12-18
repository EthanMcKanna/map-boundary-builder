"""Independent topology checks for synthetic maps with known raster truth."""

from __future__ import annotations

import cv2
import numpy as np
import shapely
from shapely.geometry import shape

from map_boundary_builder.geojson import GeoreferenceTransform, geometry_to_geojson

# A known projection exercises the exporter independently of city lookup.
_CAMERA = GeoreferenceTransform("Test", -98.49, 29.42, 0.5, 0.5, 12, 0.13, 1, "manual")


def _reference(mask):
    contours, parents = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if parents is None:
        return 0, 0
    # Ignore isolated sampling specks in the rasterized reference only.
    rings = [p[3] == -1 for c, p in zip(contours, parents[0]) if cv2.contourArea(c) >= 4]
    return rings.count(True), rings.count(False)


def _rings(geometry):
    parts = shapely.get_parts(geometry)
    return len(parts), sum(len(p.interiors) for p in parts)


def preserves_topology(mask, geometry):
    """Compare both the traced polygons and projected GeoJSON with the target."""
    expected = _reference(mask)
    if geometry.is_empty or not geometry.is_valid or _rings(geometry) != expected:
        return False
    h, w = mask.shape
    try:
        projected = shape(geometry_to_geojson(geometry, w, h, _CAMERA))
    except ValueError:
        return False
    return projected.is_valid and _rings(projected) == expected


def preserves_partition(masks, shapes):
    """Shared arcs must match and the union must have exactly the intended openings."""
    expected = _reference(np.logical_or.reduce(masks))

    def matches(parts):
        if not shapely.coverage_is_valid(parts):
            return False
        union = shapely.coverage_union_all(parts)
        return union.is_valid and _rings(union) == expected

    if not matches(shapes):
        return False
    h, w = masks[0].shape
    return matches([shape(geometry_to_geojson(g, w, h, _CAMERA)) for g in shapes])
