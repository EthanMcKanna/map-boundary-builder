"""Measure single-layer extraction independently of camera recovery.

Cycle through the road atlas, alternating phone layouts and bare maps.
Invert only the generator's camera to obtain the exact polygon in pixels.
The segmenter receives just the decoded JPEG, without a seed point or city.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from shapely.geometry import Polygon

from map_boundary_builder import road_match
from map_boundary_builder.segment import segment_image
from tools.evaluate_map_challenge import STYLES, render
from tools.export_checks import preserves_topology


def evaluate(scene):
    jpeg, polygon, pixels, world, metadata = scene
    inverse = np.linalg.lstsq(
        np.column_stack((world, np.ones(len(world)))), pixels, rcond=None
    )[0]
    vertices = np.asarray(polygon.exterior.coords)
    path = np.column_stack((vertices, np.ones(len(vertices)))) @ inverse
    target = Polygon(path)
    image = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    started = perf_counter()
    try:
        result = segment_image(image)
    except ValueError:
        return dict(metadata, choices=0, iou=0, passed=False)
    elapsed = (perf_counter() - started) * 1000
    area = result.pixel_geometry
    overlap = target.intersection(area).area / target.union(area).area
    count = len(result.alternatives) + 1
    reference = cv2.fillPoly(
        np.zeros(image.shape[:2], np.uint8), [np.rint(path).astype("i")], 1
    )
    intact = (
        area.geom_type == "Polygon"
        and not area.interiors
        and preserves_topology(reference, area)
    )
    return dict(
        metadata,
        method=result.diagnostics.get("method"),
        ms=round(elapsed, 2),
        choices=count,
        intact=intact,
        iou=round(overlap, 5),
        passed=count == 1 and intact and overlap >= 0.95,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--style", choices=STYLES, default="muted")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("At least one map is required")
    os.environ["MAP_BOUNDARY_BLOCK_NETWORK"] = "1"
    cities = sorted(road_match._metadata()[1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    passed = 0
    with args.out.open("w") as log:
        seeds = np.random.default_rng(args.seed).integers(2**32, size=args.count)
        for i, seed in enumerate(seeds):
            city = cities[i % len(cities)]
            card = bool(i % 2)
            row = evaluate(render(city, int(seed), args.style, 3, card=card))
            row.update(city=city, style=args.style, seed=int(seed), card=card)
            print(json.dumps(row), file=log, flush=True)
            passed += row["passed"]
    print(
        args.style, passed, "of", args.count, "intact single regions with IoU >= 0.95"
    )
    return int(passed != args.count)


if __name__ == "__main__":
    raise SystemExit(main())
