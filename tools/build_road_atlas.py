"""Render public OSM highway geometry from the local Overpass response cache."""

import argparse
import itertools
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from map_boundary_builder import atlas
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
        cv2.polylines(canvas, [pixels[i:j] for i, j in itertools.pairwise(offsets)], False, weights[kind])
    if not canvas.any():
        raise ValueError(f"No road geometry near {center}")
    return canvas


def build(output, selected=(), base=None):
    """Rebuild all tiles or replace named ones in a matching base atlas."""
    manifest = Path(__file__).with_name("road_atlas_cities.json")
    cities = json.loads(manifest.read_text())
    names = {entry["city"] for entry in cities}
    if len(names) != len(cities):
        raise ValueError("City names must be unique")
    unknown = set(selected) - names
    if unknown:
        raise ValueError(f"Unknown atlas cities {sorted(unknown)}")
    tiles = {}
    if selected:
        with np.load(base or output) as src:
            meta = json.loads(str(src["metadata"]))
            if meta["resolution"] != RESOLUTION:
                raise ValueError("Base atlas uses an incompatible resolution")
            old = {c["city"]: c for c in meta["cities"]}
            for entry in cities:
                name = entry["city"]
                if name in selected:
                    continue
                saved = old.get(name, {})
                if any(entry.get(k) != saved.get(k) for k in ("bbox", "center", "resolution")):
                    raise ValueError(f"Also rebuild changed tile {name}")
                image = src[name]
                if image.shape != (SIDE, SIDE) or image.dtype != np.uint8:
                    raise ValueError(f"Incompatible base tile {name}")
                tiles[name] = image
                entry.update(source=saved["source"], timestamp=saved["timestamp"])
    for entry in cities:
        if entry["city"] in tiles:
            continue
        path = overpass_cache_file(tuple(entry["bbox"]))
        data = json.loads(path.read_bytes())
        entry["source"] = path.stem
        entry["timestamp"] = data["osm3s"]["timestamp_osm_base"]
        tiles[entry["city"]] = render(
            data,
            lonlat_to_mercator(*entry["center"]),
            resolution=entry.get("resolution", RESOLUTION),
        )
        del data
    metadata = {
        "resolution": RESOLUTION,
        "cities": cities,
        "attribution": "© OpenStreetMap contributors, ODbL 1.0",
    }
    ordered = {entry["city"]: tiles[entry["city"]] for entry in cities}
    pyramid = {
        "extents": np.asarray(atlas.SCALES),
        f"previews_{atlas.SIDE}": atlas.search_images(ordered.values(), atlas.SIDE, atlas.SCALES),
        f"previews_{2 * atlas.SIDE}": atlas.search_images(ordered.values(), 2 * atlas.SIDE, atlas.SCALES[:1]),
    }
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, metadata=json.dumps(metadata), **pyramid, **ordered)
            stream.close()
            temporary.chmod(0o644)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    package = Path(__file__).resolve().parents[1] / "map_boundary_builder"
    parser.add_argument("--out", type=Path, default=package / "road_atlas.npz")
    parser.add_argument(
        "--only", action="append", default=[], metavar="CITY", help="Replace just this tile. May be repeated."
    )
    parser.add_argument("--base", type=Path, help="Existing atlas for incremental builds. Defaults to --out.")
    args = parser.parse_args()
    build(args.out, args.only, args.base)
