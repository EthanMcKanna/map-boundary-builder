"""Render public OSM highway geometry from the local Overpass response cache."""

import json
from pathlib import Path

import cv2
import numpy as np

from map_boundary_builder.georef_transform import lonlat_to_mercator
from map_boundary_builder.osm_roads import overpass_cache_file

SIDE = 2048
RESOLUTION = 32
WEIGHTS = {"tertiary": 135, "secondary": 205, "primary": 255, "trunk": 255, "motorway": 255}
# At regional zoom, dense local streets obscure bridges and freeways.
REGIONAL_WEIGHTS = {"primary": 90, "trunk": 255, "motorway": 255}


def render(data, center, *, resolution=RESOLUTION):
    weights = REGIONAL_WEIGHTS if resolution > RESOLUTION else WEIGHTS
    canvas = np.zeros((SIDE, SIDE), np.uint8)
    roads = {kind: [] for kind in weights}
    for element in data["elements"]:
        kind = element.get("tags", {}).get("highway")
        points = element.get("geometry", [])
        if kind in roads and len(points) >= 2:
            roads[kind].append([lonlat_to_mercator(p["lon"], p["lat"]) for p in points])
    for kind, lines in roads.items():
        if not lines:
            continue
        coords = np.asarray([xy for line in lines for xy in line])
        pixels = np.rint((coords - center) / [resolution, -resolution] + SIDE / 2).astype(np.int32)
        offsets = np.cumsum([0] + [len(line) for line in lines])
        cv2.polylines(canvas, [pixels[i:j] for i, j in zip(offsets, offsets[1:])], False, weights[kind])
    if not canvas.any():
        raise ValueError(f"No road geometry near {center}")
    return canvas


def main():
    manifest = Path(__file__).with_name("road_atlas_cities.json")
    cities = json.loads(manifest.read_text())
    tiles = {}
    for entry in cities:
        path = overpass_cache_file(tuple(entry["bbox"]))
        data = json.loads(path.read_bytes())
        entry["source"] = path.stem
        entry["timestamp"] = data["osm3s"]["timestamp_osm_base"]
        tiles[entry["city"]] = render(
            data, lonlat_to_mercator(*entry["center"]), resolution=entry.get("resolution", RESOLUTION),
        )
        del data
    if len(tiles) != len(cities):
        raise ValueError("City names must be unique")
    metadata = dict(resolution=RESOLUTION, cities=cities, attribution="© OpenStreetMap contributors, ODbL 1.0")
    output = manifest.parents[1] / "map_boundary_builder" / "road_atlas.npz"
    np.savez_compressed(output, metadata=json.dumps(metadata), **tiles)


if __name__ == "__main__":
    main()
