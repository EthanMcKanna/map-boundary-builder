"""Measure false placements on synthetic street grids with no geographic identity.

These backgrounds are generated without using any atlas data. Even a close
spacing or angle match to actual city streets is a false positive. An angle
limit of zero leaves the drawings upright and uncompressed. With a positive
limit we also add labels, occasional shear and JPEG compression.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from map_boundary_builder import atlas


def grids(count: int, seed: int):
    rng = np.random.default_rng(seed)
    for index in range(count):
        w = int(rng.integers(390, 880))
        h = int(rng.integers(450, 840))
        image = np.full((h, w, 3), 239, np.uint8)
        a = int(rng.integers(35, 225))
        b = a if index % 4 < 2 else int(a * rng.uniform(0.82, 1.2))
        noise = (0, 1, 3, 7, 19, 35)[index % 6]
        for _ in range(2):
            offset = rng.uniform(-0.1, 0.1) if index % 3 == 2 else 0.0
            for p in range(int(rng.integers(b)), int(h * 1.1), b):
                y = round(p + rng.normal() * noise)
                thickness = int(rng.choice([2, 3, 4, 7]))
                points = np.array(
                    [
                        (0, y),
                        (w // 2, int(y + offset * w / 2 + rng.normal() * noise)),
                        (w, int(y + w * offset)),
                    ]
                )
                cv2.polylines(image, [points], False, (205, 204, 205), thickness, cv2.LINE_AA)
            image = np.ascontiguousarray(np.transpose(image, (1, 0, 2)))
            a, b, w, h = b, a, h, w
        if index % 2:
            image[h // 7 : h * 4 // 5, w // 6 : w * 7 // 8] -= np.array([0, 21, 56], np.uint8)
        yield image


def cases(count=240, seed=782541, angle=0.0):
    rng = np.random.default_rng(634984)
    for i, image in enumerate(grids(count, seed)):
        if not angle:
            yield image, 0.0
            continue
        h, w = image.shape[:2]
        if i % 3 != 2:
            for label in "ABCDEFGHIJK":
                position = int(rng.integers(w)), int(rng.integers(h))
                cv2.putText(image, "Region " + label, position, 0, 0.56, (74, 90, 81), 1, cv2.LINE_AA)
        degrees = rng.uniform(-angle, angle)
        transform = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), degrees, 1.21)
        if i % 8 == 0:
            transform[0, 1] += rng.uniform(-0.16, 0.16)
        image = cv2.warpAffine(image, transform, (w, h), borderMode=cv2.BORDER_REFLECT)
        data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 99))])[1]
        yield cv2.imdecode(data, 1), degrees


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=240)
    parser.add_argument("--seed", type=int, default=782541)
    parser.add_argument("--angle", type=float, default=0.0)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.count < 1 or not 0 <= args.angle <= 180:
        parser.error("Use a positive count and an angle between 0 and 180.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    elapsed = []
    mistakes = 0
    with args.out.open("w") as stream:
        for i, (image, angle) in enumerate(cases(args.count, args.seed, args.angle)):
            started = perf_counter()
            found = atlas.register(image)
            elapsed.append(1000 * (perf_counter() - started))
            row = {
                "index": i,
                "seed": args.seed,
                "angle": round(angle, 3),
                "ms": round(elapsed[-1], 2),
                "passed": found is None,
            }
            if found:
                row.update(
                    city=found.transform.city,
                    score=found.road_match.score,
                    tie_points=found.road_match.tie_points,
                )
                mistakes += 1
            print(json.dumps(row), file=stream, flush=True)
    print(
        f"{mistakes}/{args.count} false placements, median and p95 milliseconds",
        np.round(np.percentile(elapsed, [50, 95]), 1),
    )
    return int(mistakes > 0)


if __name__ == "__main__":
    raise SystemExit(main())
