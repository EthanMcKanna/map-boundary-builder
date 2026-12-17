from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import _boundary_native as native
import shapely
from shapely.geometry import MultiPolygon, Polygon, mapping

from .extract import ExtractionResult
from .georef_transform import GeoreferenceTransform


def geometry_to_geojson(
    pixel_geometry: Polygon | MultiPolygon,
    width: int,
    height: int,
    geo_transform: GeoreferenceTransform,
) -> dict[str, Any]:
    """Project every ring together. Reject out-of-world or collapsed exports."""
    t = geo_transform

    def project(geometry):
        coordinates = native.project(
            shapely.get_coordinates(geometry),
            t.origin_x_ratio * width,
            t.origin_y_ratio * height,
            t.lon,
            t.lat,
            t.meters_per_pixel,
            t.rotation_radians,
        )
        return shapely.set_coordinates(geometry, coordinates)

    world = project(pixel_geometry)
    if not world.is_valid and isinstance(pixel_geometry, MultiPolygon) and pixel_geometry.is_valid:
        # At a T junction only one ring may include the contact vertex.
        # Projecting its neighbour as a single chord can put the vertex
        # inside that neighbour. Node the rings in their original space
        # so that both components project exactly the same contact point.
        world = project(shapely.union_all(shapely.get_parts(pixel_geometry)))
    if world.is_empty or not world.is_valid or world.area <= 0:
        raise ValueError("The map placement produces invalid geographic geometry")
    return json.loads(shapely.to_geojson(shapely.orient_polygons(world)))


def polygon_coordinates(
    poly: Polygon,
    width: int,
    height: int,
    geo_transform: GeoreferenceTransform,
) -> list[list[list[float]]]:
    return geometry_to_geojson(poly, width, height, geo_transform)["coordinates"]


def feature_collection(
    result: ExtractionResult,
    width: int,
    height: int,
    geo_transform: GeoreferenceTransform,
    image_path: str,
    city_input: str,
) -> dict[str, Any]:
    geom = geometry_to_geojson(result.pixel_geometry, width, height, geo_transform)
    attribution = "© OpenStreetMap contributors, https://www.openstreetmap.org/copyright"
    if geo_transform.source in {
        "place-symbol-consensus",
        "place-consensus",
        "place-consensus+streets",
        "landmark-symbol-consensus",
        "public-landmark-consensus",
        "symbol-consensus",
        "landmark-consensus",
        "geocoded-consensus",
    }:
        attribution += ", GeoNames (CC BY 4.0), https://www.geonames.org/"
    if geo_transform.source in {"ocr-georeference:civic-markers", "symbol-consensus", "landmark-consensus"}:
        attribution += ", NCES EDGE Public Schools 2024–25, IMLS Public Libraries Survey FY2024"
    feature = {
        "type": "Feature",
        "properties": {
            "city_input": city_input,
            "city": geo_transform.city,
            "style": result.style,
            "source_image": str(image_path),
            "coverage_ratio": round(result.coverage_ratio, 6),
            "contour_count": result.contour_count,
            "extraction_confidence": result.confidence,
            "target_selection_confidence": target_selection_confidence(result),
            "georeference_confidence": geo_transform.confidence,
            "georeference_source": geo_transform.source,
            "meters_per_pixel": geo_transform.meters_per_pixel,
            "rotation_degrees": round(geo_transform.rotation_radians * 180.0 / 3.141592653589793, 6),
            "origin_lon": geo_transform.lon,
            "origin_lat": geo_transform.lat,
            "origin_x_ratio": geo_transform.origin_x_ratio,
            "origin_y_ratio": geo_transform.origin_y_ratio,
        },
        "geometry": geom,
    }
    estimated = (result.diagnostics or {}).get("estimated_islands")
    if estimated:
        feature["properties"]["estimated_islands"] = estimated
    return {
        "type": "FeatureCollection",
        "features": [feature],
        "metadata": {
            "generator": "map-boundary-builder",
            "attribution": attribution,
            "image_width": width,
            "image_height": height,
            "pixel_geometry": mapping(result.pixel_geometry),
        },
    }


def target_selection_confidence(result: ExtractionResult) -> float:
    diagnostics = result.diagnostics or {}
    uncertainty = diagnostics.get("uncertainty_fraction")
    agreement = diagnostics.get("candidate_agreement_iou")
    scores = [float(result.confidence)]
    if isinstance(uncertainty, (int, float)):
        scores.append(max(0.0, min(1.0, 1.0 - float(uncertainty))))
    if isinstance(agreement, (int, float)):
        scores.append(max(0.0, min(1.0, float(agreement))))
    return round(sum(scores) / len(scores), 6)


def write_geojson(data: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2) + "\n")
