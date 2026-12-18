"""Distinguish a road lattice from a real zone drawn over the same lattice.

Use the plain half of the registration negatives, including transformed
and labelled views. Evaluate each one by itself and with new overlays.
The highlighted area and the negative share every road and text pixel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import shapely

from map_boundary_builder.segment import segment_image
from tools.evaluate_grid_rejection import cases
from tools.evaluate_label_topology import _polygon

STYLES = ("plain", "tint", "wash", "edge", "border")


def layers(image, seed, styles):
    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]
    ring = _polygon(rng, w * 0.50, h * 0.5, w * 0.405, h * 0.40, int(rng.integers(7, 18)), 0.145)
    mask = cv2.fillPoly(np.zeros((h, w), np.uint8), [ring], 1)
    color = tuple(
        int(c) for c in rng.choice([(224, 58, 63), (81, 133, 231), (20, 161, 92), (213, 126, 26)])
    )
    weight = max(1, round(min(w, h) * rng.uniform(0.002, 0.006)))
    alpha = rng.uniform(0.20, 0.44)
    for style in styles:
        if style == "plain":
            yield style, image, None
            continue
        ink = color if style in ("tint", "border") else (46,) * 3
        view = image.copy()
        if style in ("tint", "wash"):
            wash = cv2.addWeighted(image, 1 - alpha, np.full_like(image, ink), alpha, 0)
            cv2.copyTo(wash, mask, view)
        cv2.polylines(view, [ring], True, ink, weight, cv2.LINE_AA)
        yield style, view, mask


def score(image, truth):
    try:
        result = segment_image(image)
    except ValueError:
        return {"passed": truth is None}
    row = {
        "passed": False,
        "method": result.diagnostics["method"],
        "choices": 1 + len(result.alternatives),
    }
    if truth is None:
        return row
    iou = (result.mask & truth).sum() / (result.mask | truth).sum()
    parts = shapely.get_parts(result.pixel_geometry)
    holes = sum(len(p.interiors) for p in parts)
    row.update(
        iou=round(float(iou), 5),
        holes=holes,
        parts=len(parts),
        passed=bool(iou >= 0.95 and not holes and len(parts) == 1 and not result.alternatives),
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=876214)
    parser.add_argument("--angle", type=float, default=45)
    parser.add_argument("--styles", nargs="+", choices=STYLES, default=STYLES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1 or not 0 <= args.angle <= 180:
        parser.error("Count must be positive and angle must be in [0, 180].")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    groups = {style: [] for style in args.styles}
    with args.out.open("w") as out:
        for i, (image, angle) in enumerate(cases(args.count * 2, args.seed, args.angle)):
            if i % 2:
                continue
            for style, scene, truth in layers(image, args.seed + i, args.styles):
                start = perf_counter()
                row = score(scene, truth)
                row.update(
                    index=i,
                    seed=args.seed,
                    angle=round(angle, 4),
                    style=style,
                    ms=round((perf_counter() - start) * 1000, 2),
                )
                groups[style].append(row["passed"])
                print(json.dumps(row), file=out, flush=True)
    for name, flags in groups.items():
        print(name, sum(flags), len(flags))
    return int(any(not all(flags) for flags in groups.values()))


if __name__ == "__main__":
    raise SystemExit(main())
