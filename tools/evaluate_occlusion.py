"""Test a boundary crossed by lettering, a thin road or a highway shield.

IoU alone can hide a long, thin extension caused by ink bleeding into the
boundary. Report the error at the right edge as well. This isolates tracing
from OCR, georeferencing and any benchmark-dependent location information.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from map_boundary_builder.segment import segment_image

STYLES = ("paper", "day", "gray", "night")
COLORS = ((39, 127, 62), (214, 69, 89), (44, 107, 189), (75, 56, 147), (202, 117, 44))


def example(seed: int, style: str):
    rng = np.random.default_rng(seed)
    h, w = 600, 720
    light = style in ("paper", "day")
    image = np.full((h, w, 3), 255 if light else 22, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    y = int(rng.integers(164, 440))
    x = int(rng.integers(315, 502))
    shape = np.array([(145, 53), (x, 100), (x, 490), (354, 541), (98, 467)], dtype=np.int32)
    cv2.fillPoly(mask, [shape], 1)
    pigment = np.asarray(COLORS[seed % len(COLORS)])
    alpha = rng.uniform(0.22, 0.33) if style == "paper" else rng.uniform(0.54, 0.81)
    image[mask == 1] = 80 if style == "gray" else np.rint(alpha * pigment + (1 - alpha) * image[0, 0])
    for _ in range(5):
        origin = (int(x + rng.integers(-180, 110)), int(rng.integers(70, 538)))
        cv2.putText(image, "300", origin, cv2.FONT_HERSHEY_DUPLEX, 0.4, (147,) * 3, 1, cv2.LINE_AA)
    if light:
        for j, word in enumerate(("Station", "Convention Center", "The Mall"), start=-1):
            ink = tuple(map(int, pigment * rng.uniform(0.48, 0.94)))
            font = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX)[seed % 3]
            cv2.putText(
                image,
                word,
                (x - 58, y + 44 * j),
                font,
                rng.uniform(0.42, 0.76),
                ink,
                int(rng.integers(1, 4)),
                cv2.LINE_AA,
            )
        cv2.line(image, (60, 370), (600, 603), (168, 220, 244), 3, cv2.LINE_AA)
    else:
        r = int(rng.integers(11, 25))
        cx = x + int(rng.integers(-10, 10))
        cv2.circle(image, (cx, y), r + 1, (134,) * 3, -1, cv2.LINE_AA)
        cv2.circle(image, (cx, y), r - 1, (218,) * 3, -1, cv2.LINE_AA)
        cv2.putText(
            image,
            "52",
            (cx - int(r * 0.79), y + int(0.5 * r)),
            cv2.FONT_HERSHEY_DUPLEX,
            r / 24,
            (51,) * 3,
            2,
            cv2.LINE_AA,
        )
    if seed % 4 == 0:
        jpg = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
        image = cv2.imdecode(jpg, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    return image, mask.astype(bool)


def evaluate(seed, style):
    image, truth = example(seed, style)
    row = {"style": style, "seed": seed}
    try:
        result = segment_image(image)
    except ValueError as exc:
        return dict(row, iou=0.0, choices=0, error=str(exc))
    actual = result.mask
    edge = int(np.nonzero(actual)[1].max() - np.nonzero(truth)[1].max())
    return dict(
        row,
        iou=round(float(np.sum(actual & truth) / np.sum(actual | truth)), 6),
        choices=1 + len(getattr(result, "alternatives", ())),
        right_edge_px=edge,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=32864)
    parser.add_argument("--count", type=int, default=135, help="examples per style")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for style in STYLES:
            rows = [evaluate(args.seed + i, style) for i in range(args.count)]
            for row in rows:
                print(json.dumps(row), file=f)
            edges = [abs(row["right_edge_px"]) for row in rows if row["choices"]]
            print(
                style,
                "one choice",
                sum(row["choices"] == 1 for row in rows),
                "/",
                len(rows),
                "mean IoU",
                round(np.mean([r["iou"] for r in rows]), 4),
                "absolute right edge median/p95/max px",
                np.percentile(edges, [50, 95, 100]) if edges else "n/a",
            )


if __name__ == "__main__":
    main()
