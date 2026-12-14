"""Collect approximate street positions from hash-checked OpenStreetMap extracts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from map_boundary_builder.osm_roads import overpass_cache_file
from map_boundary_builder.landmarks import street_key, digest, RECORD


def _ways(source, directory):
    if "extracts" in source:
        for item in source["extracts"]:
            path = directory / item["name"]
            data = gzip.decompress(path.read_bytes())
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Changed road input at {path}")
            yield from json.loads(data)["elements"]
    else:
        path = overpass_cache_file(tuple(source["bbox"]))
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != source["sha256"]:
            raise ValueError(f"Changed road input at {path}")
        yield from json.loads(data)["elements"]


def build(out, directory=Path(".")):
    sources = json.loads(Path(__file__).with_name("street_sources.json").read_text())
    rows = set()
    regions = []
    for source in sources:
        region = source["city"]
        bins = {}
        for way in _ways(source, directory):
            key = street_key(way.get("tags", {}).get("name", ""))
            if not key:
                continue
            for p in way.get("geometry", ()):
                x, y = round(p["lon"] * 100000), round(p["lat"] * 100000)
                bins[key, x // 700, y // 600] = x, y
        for (key, _, _), (x, y) in bins.items():
            rows.add((digest(key), x, y, len(regions)))
        regions.append(region)
        print(region, len(bins), flush=True)
    np.savez_compressed(out, records=np.array(sorted(rows), dtype=RECORD), regions=regions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extracts", type=Path, default=Path("."))
    build(Path("map_boundary_builder/streets.npz"), parser.parse_args().extracts)
