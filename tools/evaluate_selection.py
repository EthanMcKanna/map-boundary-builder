"""Check whether one-shot and multi-target maps expose exactly the intended objects.

Each case has one to five independently drawn regions over an unlabelled
street field. Areas need distinct masks, including when their paint is
identical. This tests segmentation independently of location and OCR.
"""

from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import shapely

from map_boundary_builder import atlas
from map_boundary_builder.segment import segment_image

STYLES = ("day", "night", "pastel", "same", "outline")
EXTRAS = ("mixed", "same-mixed")
PALETTE = np.array([(44, 110, 242), (244, 128, 30), (183, 60, 198), (25, 156, 88), (233, 70, 75)])
ROWS = {1: [1], 2: [2], 3: [2, 1], 4: [2, 2], 5: [3, 2]}


def scene(seed, count, style):
    rng = np.random.default_rng(seed)
    width = int(rng.integers(620, 1000))
    height = round(width * rng.uniform(0.67, 1.08))
    base = atlas.tile(rng.choice(sorted(atlas.entries())))
    y, x = rng.integers(120, 850, size=2)
    field = base[y : y + height, x : x + width].astype(np.float32) / 255.0
    night = style == "night"
    value = (38 + 45 * field) if night else (241 - 53 * field)
    rgb = np.repeat(value[:, :, None], 3, axis=2)
    rows = ROWS[count]
    masks = []
    colors = PALETTE[rng.permutation(5)]
    alpha = 0.36 if style == "pastel" else rng.uniform(0.62, 0.82)
    for j, n in enumerate(rows):
        for i in range(n):
            x = width * (i + 0.5) / n
            y = height * (j + 0.5) / len(rows)
            scale = rng.uniform(0.34, 0.418)
            rx = width / max(rows) * scale
            ry = height / len(rows) * scale
            theta = np.arange(14) * np.pi / 7 + rng.random()
            k = rng.uniform(0.77, 1.08, 14)
            ring = (
                np.stack((x + rx * np.cos(theta) * k, y + ry * np.sin(theta) * k), axis=1)
                .round()
                .astype(np.int32)
            )
            mask = cv2.fillPoly(np.zeros((height, width), np.uint8), [ring], 1).astype(bool)
            color = colors[0 if style in ("same", "same-mixed") else len(masks)]
            if style == "outline" or (style in EXTRAS and len(masks) % 2):
                cv2.polylines(
                    rgb, [ring], True, tuple(map(float, color)), int(rng.integers(3, 7)), cv2.LINE_AA
                )
            else:
                rgb[mask] = rgb[mask] * (1 - alpha) + alpha * color
            cv2.putText(
                rgb,
                chr(65 + len(masks)),
                (round(x) - 8, round(y) + 7),
                0,
                0.83,
                (240, 240, 240) if night else (38, 41, 45),
                2,
                cv2.LINE_AA,
            )
            masks.append(mask)
    # The legend is another occurrence of one of the colours.
    rgb[12:31, 17:47] = colors[0]
    quality = int(rng.integers(52, 97))
    jpg = cv2.imencode(".jpg", rgb.astype(np.uint8)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return cv2.imdecode(jpg, 1)[:, :, ::-1].copy(), masks


def evaluate(seed, count, style):
    return measure(seed, count, style, *scene(seed, count, style))


def measure(seed, count, style, rgb, truth):
    started = perf_counter()
    try:
        primary = segment_image(rgb)
        results = [primary, *getattr(primary, "alternatives", ())]
    except ValueError:
        results = []
    elapsed = (perf_counter() - started) * 1000

    def iou(a, b):
        return float(np.count_nonzero(a & b) / np.count_nonzero(a | b))

    scores = [[iou(t, p.mask) for p in results] for t in truth]
    # Each prediction may satisfy at most one intended object.
    worst, order = max(
        (
            (min(scores[i][j] for i, j in enumerate(order)), order)
            for order in permutations(range(len(results)), count)
        ),
        default=(0.0, ()),
    )

    # A piece of a second outline can have almost no effect on the
    # overlap score while adding a completely unrelated export polygon.
    # Measure the actual export, including all small rings and islands.
    def topology(mask):
        contours, parents = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        if parents is None:
            return 0, 0
        # Ignore isolated sampling specks in the rasterized *reference*.
        rings = [p[3] == -1 for c, p in zip(contours, parents[0]) if cv2.contourArea(c) >= 4]
        return rings.count(True), rings.count(False)

    def exported(geometry):
        parts = shapely.get_parts(geometry)
        return len(parts), sum(len(p.interiors) for p in parts)

    topology_ok = len(results) == count and all(
        topology(truth[i]) == exported(results[j].pixel_geometry) for i, j in enumerate(order)
    )
    return {
        "seed": seed,
        "count": count,
        "style": style,
        "returned": len(results),
        "methods": [(p.diagnostics or {}).get("method", p.style) for p in results],
        "worst_iou": round(worst, 4),
        "topology_ok": topology_ok,
        "passed": topology_ok and worst >= 0.90,
        "ms": round(elapsed, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=965173)
    parser.add_argument("--styles", nargs="+", choices=STYLES + EXTRAS, default=STYLES)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(args.seed)
    rows = []
    with args.out.open("w") as stream:
        for i in range(args.rounds):
            for style in args.styles:
                for count in ROWS:
                    row = evaluate(int(rng.integers(1 << 31)), count, style)
                    rows.append(row)
                    print(json.dumps(row), file=stream, flush=True)
    for style in [*args.styles, "all"]:
        cases = [r for r in rows if style == "all" or r["style"] == style]
        print(
            style,
            sum(r["passed"] for r in cases),
            "/",
            len(cases),
            "by count",
            [sum(r["passed"] for r in cases if r["count"] == n) for n in ROWS],
            "median/p95 ms",
            np.round(np.percentile([r["ms"] for r in cases], [50, 95]), 2),
        )


if __name__ == "__main__":
    main()
