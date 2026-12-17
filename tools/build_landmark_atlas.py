"""Build a compact point atlas from named OpenStreetMap nodes and ways."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

CATEGORIES = (
    "amenity",
    "shop",
    "leisure",
    "tourism",
    "office",
    "railway",
    "public_transport",
    "aeroway",
    "place",
    "building",
    "landuse",
    "healthcare",
    "historic",
    "natural",
)
SKIP = {
    "bench",
    "bicycle_parking",
    "parking",
    "parking_space",
    "vending_machine",
    "toilets",
    "parking_entrance",
    "waste_basket",
    "drinking_water",
    "post_box",
    "atm",
    "bus_stop",
    "platform",
    "stop_position",
    "house",
    "detached",
    "residential",
    "garage",
    "shed",
    "roof",
    "yes",
    "construction",
    "tree",
    "service",
    "charging_station",
    "ticket_validator",
}


def extract(filename):
    import osmium

    points = set()
    reader = osmium.FileProcessor(osmium.io.File(str(filename), "pbf")).with_locations()
    for obj in reader.with_filter(osmium.filter.KeyFilter("name")):
        name = " ".join(obj.tags.get("name", "").split())
        if len(name) < 3 or len(name) > 90 or name.isnumeric() or "highway" in obj.tags:
            continue
        kind = next((obj.tags[key] for key in CATEGORIES if key in obj.tags), None)
        if not kind or kind in SKIP:
            continue
        if obj.is_node():
            lon, lat = obj.lon, obj.lat
        elif obj.is_way():
            coords = [(n.lon, n.lat) for n in obj.nodes if n.location.valid()]
            if not coords:
                continue
            x, y = zip(*coords)
            lon, lat = (min(x) + max(x)) / 2, (min(y) + max(y)) / 2
            if max(x) - min(x) > 0.04 or max(y) - min(y) > 0.04:
                continue
        else:
            continue
        points.add(f"{name}\t{round(lon*100000)}\t{round(lat*100000)}")
    return sorted(points)


def aliases(name):
    import re
    from map_boundary_builder.landmarks import normalize

    words = name.lower()
    yield normalize(words)
    # A map may print only the first institution at a shared site.
    # Keep long, multi-word titles. A short fragment such as "Arts"
    # or "College" would make a poor geographic control.
    first, separator, _ = words.partition(" and ")
    if separator and len(first.split()) >= 3 and len(normalize(first)) >= 15:
        yield normalize(first)
    if words.endswith(("post office", "postal service")):
        yield "usps"
    if words.endswith("supercenter"):
        yield normalize(words.removesuffix("supercenter"))
    if words.endswith("police department"):
        yield normalize(words.removesuffix("department") + "dept")
    if "library" in words:
        branch = re.search(r"library (?:- )?(.+) branch$", words)
        if branch:
            yield normalize(branch[1] + " public library")
            yield normalize(branch[1] + " library")
        yield normalize(words.replace("public ", ""))
    for suffix, short in (
        ("elementary school", "es"),
        ("middle school", "ms"),
        ("high school", "hs"),
        ("public library", "library"),
        ("recreation center", "rec center"),
        ("community college", "cc"),
        ("apartments", "apts"),
        ("shopping center", "center"),
        ("regional park", "park"),
        ("metropolitan park", "park"),
        ("station", "station"),
    ):
        if words.endswith(" " + suffix):
            stem = words.removesuffix(suffix).strip()
            yield normalize(stem)
            yield normalize(stem + short)
            if suffix.endswith(" school"):
                yield normalize(stem + " school")
                yield normalize(stem + " " + suffix.removesuffix(" school"))
                last = stem.split()[-1]
                if len(last) >= 5:
                    yield normalize(last)
                    yield normalize(last + short)
    if words.startswith(("saint ", "st. ")):
        yield normalize(words.replace("saint ", "st ").replace("st. ", "saint "))
    if "community college" in words:
        yield normalize(words[0] + "cc" + words.split("community college")[-1].replace("campus", ""))


def pack(sources, path):
    import numpy as np
    from map_boundary_builder.landmarks import RECORD, digest, _GENERIC

    regions, tables = [], []
    for region, parts in sources.items():
        rows = set()
        for part in parts:
            for row in part:
                name, x, y = row.strip().split("\t")
                for key in aliases(name):
                    if len(key) >= 3 and key not in _GENERIC and not key.isdigit():
                        rows.add((digest(key), int(x), int(y), len(regions)))
        tables.append(np.array(list(rows), dtype=RECORD))
        regions.append(region)
    records = np.concatenate(tables)
    records.sort(order="hash")
    np.savez(path, records=records, regions=regions)
    print(len(records), len(regions), path.stat().st_size)


def overpass(data):
    payload = json.loads(data)
    if payload.get("remark"):
        raise ValueError("Incomplete query response")
    for element in payload["elements"]:
        point = element.get("center", element)
        tags = element["tags"]
        name = " ".join(tags["name"].split())
        if not 3 <= len(name) <= 90 or "lon" not in point or "highway" in tags:
            continue
        if any(tags.get(k) in SKIP for k in CATEGORIES if k != "building"):
            continue
        yield f"{name}\t{round(point['lon']*1e5)}\t{round(point['lat']*1e5)}"


def assemble(directory, sources, dest):
    groups = {}
    for item in sources:
        key = item["name"]
        if "query" in item:
            data = gzip.decompress((directory / f"{key}.osm.gz").read_bytes())
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Changed Overpass source for {key}")
            rows = overpass(data)
        else:
            cached = directory / f"{key}.gz"
            if not cached.exists():
                src = directory / f"{key}.osm.pbf"
                with src.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                        raise ValueError(f"Changed extract for {key}")
                cached.write_bytes(gzip.compress("\n".join(extract(src)).encode(), mtime=0))
            data = gzip.decompress(cached.read_bytes()).rstrip(b"\n")
            if hashlib.sha256(data).hexdigest() != item["points_sha256"]:
                raise ValueError(f"Changed point table for {key}")
            rows = data.decode().splitlines()
        groups.setdefault(item["region"], []).append(rows)
    pack(groups, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    assemble(args.src, json.loads(Path(__file__).with_name("landmark_sources.json").read_text()), args.dest)
