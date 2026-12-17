"""Measure object selection after downsampling a map and its known regions.

Street crossings are paired with internal dividers. Only one of the
two should ask the user to select an area. Block maps also require
the correct status at every centre and no additional holes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from tools import evaluate_block_maps as blocks
from tools import evaluate_partitions as partitions
from tools import evaluate_selection as selection

GROUPS = {
    "separate": selection.STYLES + selection.EXTRAS,
    "adjacent": partitions.STYLES,
    "blocks": ("same", "different", "single"),
    "crossing": ("straight", "curved", "side-roads", "curved-side-roads"),
}


def render(group, style, seed, index, side, quality=0, through=False):
    maximum = {"nest": 3, "small": 2}.get(style, 5)
    count = index % (maximum - 1) + 2
    centers = None
    if group == "separate":
        image, masks = selection.scene(seed, count, style)
    elif group == "adjacent":
        image, masks = partitions.scene(seed, style, count)
    elif group == "crossing":
        image, masks = partitions.crossing(
            seed, through, curved="curved" in style, side_roads="side-roads" in style
        )
    else:
        image, masks, centers = blocks.scene(seed, style, bool(index % 2), bool(index // 2 % 2))
    h, w = image.shape[:2]
    scale = side / min(h, w)
    dims = (round(w * scale), round(h * scale))
    small = cv2.resize(image, dims, interpolation=cv2.INTER_AREA)
    if quality:
        encoded = cv2.imencode(".jpg", small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
        small = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    truth = [cv2.resize(np.float32(m), dims, interpolation=cv2.INTER_AREA) > 0.5 for m in masks]
    if centers:
        centers = [(round(x * dims[0] / w), round(y * dims[1] / h)) for x, y in centers]
    return small, truth, centers


def evaluate(group, style, seed, index, side, quality, through):
    image, truth, centers = render(group, style, seed, index, side, quality, through)
    if group == "blocks":
        row = blocks.measure(
            seed,
            style,
            bool(index % 2),
            bool(index // 2 % 2),
            image,
            truth,
            centers,
            max(1, round(side * 0.014)),
        )
        row["count"] = row["expected"]
        row["passed"] = bool(
            row["returned"] == row["count"]
            and row["worst_iou"] >= 0.9
            and row["topology_ok"]
            and row["center_ok"]
            and not row["extra_holes"]
        )
    else:
        row = selection.measure(seed, len(truth), style, image, truth)
    return dict(row, group=group, index=index, side=side, quality=quality, through=through)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1428934)
    parser.add_argument(
        "--quality", type=int, default=0, help="Re-encode as JPEG after resizing (0 disables)"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or not 0 <= args.quality <= 100:
        parser.error("Use at least one round and quality in [0,100]")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w") as file:
        for group in args.groups:
            rng = np.random.default_rng(args.seed)
            for style in GROUPS[group]:
                rows = []
                for i in range(args.rounds):
                    side = (192, 288, 320, 240, 160)[i % 5]
                    seed = int(rng.integers(2**31))
                    for through in [False, True] if group == "crossing" else [False]:
                        row = evaluate(group, style, seed, i, side, args.quality, through)
                        rows.append(row)
                        print(json.dumps(row), file=file, flush=True)
                print(
                    group,
                    style,
                    len(rows),
                    "maps",
                    sum(r["count"] == r["returned"] for r in rows),
                    "correct counts",
                    sum(r["passed"] for r in rows),
                    "passed",
                    flush=True,
                )


if __name__ == "__main__":
    main()
