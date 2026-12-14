"""Probe the enclosed-fill detector with partially obscured islands.

This isolates cell classification. The metrics count center hits, not area
overlap or geographic placement. The outside marker deliberately matches
the island's appearance, including the road across it.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json

import cv2
import numpy as np

from map_boundary_builder.zone_fill import _enclosed_wash


def scenes(seed, count):
    rng = np.random.default_rng(seed)
    paper = (245, 244, 240)
    colors = [(239, 186, 155), (178, 216, 236), (198, 173, 216), (156, 225, 179)]
    for i in range(count):
        side = int(rng.integers(520, 855))
        mid = side // 2
        radius = round(side * .017)
        rgb = np.full((side, side, 3), paper, np.uint8)
        tint = colors[i % len(colors)]
        for scale, color in ((.38, tint), (.15, paper)):
            cv2.circle(rgb, (mid, mid), int(side * scale), color, -1)
            cv2.circle(rgb, (mid, mid), int(side * scale), (40,) * 3, 2)
        controls = {
            "island": (mid, mid),
            "outside_symbol": (side // 12, side // 12),
            "road": (mid + side // 12, mid),
            "letter": (mid, mid - side // 12),
        }
        width = int(rng.uniform(.46, 1.16) * radius)
        for kind, (x, y) in controls.items():
            if kind in {"island", "outside_symbol"}:
                cv2.circle(rgb, (x, y), radius, tint, -1)
            cv2.line(rgb, (x - radius, y), (x + radius, y), (190,) * 3, width)
            if kind == "road":
                cv2.line(rgb, (x - radius, y - 4), (x + radius, y + 4), (241, 206, 123), 2)
            if kind == "letter":
                cv2.putText(rgb, "H", (x - 6, y + 4), 0, .42, (82,) * 3, 1, cv2.LINE_AA)
            cv2.circle(rgb, (x, y), radius, (40,) * 3, 2)
        quality = int(rng.integers(50, 97))
        data = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
        yield cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), controls


def evaluate(seed, count):
    hits = Counter()
    for rgb, controls in scenes(seed, count):
        mask = _enclosed_wash(rgb)
        hits["declined"] += int(mask is None)
        for kind, (x, y) in controls.items():
            hits[kind] += int(mask is not None and mask[y, x])
    return {"seed": seed, "count": count, **hits}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--count", type=int, default=400)
    args = cli.parse_args()
    if args.count <= 0:
        cli.error("--count must be positive")
    print(json.dumps(evaluate(args.seed, args.count), sort_keys=True))
