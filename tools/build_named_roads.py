"""Compile a local index of named OpenStreetMap line segments for diagram review.

Uses the same hash-pinned ways as the point index. Preserve segment endpoints
and connectivity instead of interpreting a road label as an intersection.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from map_boundary_builder.landmarks import digest, street_key
from tools.build_street_names import _ways

PACKAGE = Path(__file__).resolve().parents[1] / "map_boundary_builder"


def build(out, directory):
    sources = json.loads(Path(__file__).with_name("street_sources.json").read_text())
    names = []
    edges = []
    for region, source in enumerate(sources):
        groups = defaultdict(set)
        for way in _ways(source, directory):
            name = street_key(way.get("tags", {}).get("name", ""))
            coords = way.get("geometry", ())
            if not name or len(coords) < 2:
                continue
            # Longitude and latitude are fixed point like the place table.
            # The line is a layout constraint for a schematic map. Remove
            # redundant collinear vertices to keep evaluation inexpensive.
            path = np.array([(round(p["lon"] * 100000), round(p["lat"] * 100000)) for p in coords], np.int32)
            line = cv2.approxPolyDP(path, 18.0, False).reshape(-1, 2).tolist()
            for a, b in itertools.pairwise(line):
                if a != b:
                    groups[name].add(tuple(a + b if a < b else b + a))
        for name, segments in sorted(groups.items()):
            names.append((digest(name), region, len(edges), len(segments)))
            edges.extend(sorted(segments))
        print(source["city"], len(groups), "names,", len(edges), "cumulative segments", flush=True)
    # Unsigned name hashes use the same key as the POI index.
    keys = np.array(
        sorted(names), dtype=[("hash", "<u8"), ("region", "<u2"), ("start", "<u4"), ("length", "<u4")]
    )
    np.savez_compressed(
        out,
        keys=keys,
        segments=np.array(edges, np.int32),
        regions=[s["city"] for s in sources],
        attribution="© OpenStreetMap contributors, ODbL 1.0",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extracts", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=PACKAGE / "named_roads.npz")
    opts = parser.parse_args()
    build(opts.out, opts.extracts)
