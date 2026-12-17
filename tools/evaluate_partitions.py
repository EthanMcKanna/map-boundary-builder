"""Evaluate jointly drawn service zones with shared edges.

Each map has two to five separately selectable regions. Include changes of
surface (parks, water), a repeated legend, text and JPEG compression.
Compare masks by a one-to-one assignment so two near-duplicates cannot
count as two zones. This is a segmentation benchmark, with no OCR or city
input. Run with python -m tools.evaluate_partitions --out out/zones.jsonl.
Add --crossings to compare a through-road with an internal divider on
the same map. Only the latter should trigger a choice.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from map_boundary_builder import atlas
from tools.evaluate_selection import PALETTE, measure

STYLES = ("adjacent", "rim", "palerim", "pale", "similar", "small", "nest", "night", "mono")


def scene(seed, style, count):
    r = np.random.default_rng(seed)
    w = int(r.integers(642, 1044))
    h = round(w * r.uniform(0.71, 1.0))
    im = atlas.tile(r.choice(sorted(atlas.entries())))
    x, y = r.integers(80, 800, size=2)
    roads = im[y : y + h, x : x + w].astype("float32") / 255
    night = style == "night"
    back = (32 + 65 * roads) if night else (243 - 58 * roads)
    bg = np.repeat(back[:, :, None], 3, axis=-1)
    cv2.line(bg, (0, h * 2 // 3), (w, h // 4), (226, 205, 201) if not night else (109, 104, 93), 5)
    for j in range(19):
        p = tuple(r.integers([0, 0], [w, h]))
        color = (218, 234, 211) if j % 2 == 0 else (202, 227, 243)
        cv2.ellipse(
            bg,
            p,
            (int(r.integers(10, 46)), int(r.integers(10, 56))),
            int(r.integers(180)),
            0,
            360,
            color if not night else (44, 57, 49),
            -1,
        )
    angles = np.arange(36) * np.pi / 18 + r.random() * 0.5
    radius = r.uniform(0.78, 1.11, len(angles))
    ring = np.stack(
        (w * (0.5 + 0.41 * radius * np.cos(angles)), h * (0.5 + 0.40 * radius * np.sin(angles))), 1
    ).astype("int32")
    full = cv2.fillPoly(np.zeros((h, w), "uint8"), [ring], 1)
    colors = PALETTE[r.permutation(5)][:count]
    if style == "similar":
        colors = np.array([[45, 92, 195], [86, 203, 210], [78, 124, 200], [30, 168, 160], [88, 82, 240]])
    if style == "mono":
        colors = colors[[0] * count]
    if style == "small":
        split = round(w * r.uniform(0.692, 0.785))
        path = np.stack((split + r.integers(-w // 38, w // 38, 12), np.linspace(0, h, 12)), axis=1)
        ring2 = np.vstack([path, [[w, h], [w, 0]]]).astype("int32")
        zone = full + full * cv2.fillPoly(np.zeros_like(full), [ring2], 1)
        if np.count_nonzero(zone == 2) < 0.027 * zone.size:
            return scene(seed + 237, style, count)
    elif style == "nest":
        b = np.array([w / 2, h / 2])
        zone = full.copy()
        for s in np.linspace(0.62, 0.32, count - 1):
            zone += cv2.fillPoly(np.zeros_like(full), [((ring - b) * s + b).astype("int32")], 1)
    else:
        theta = r.random() * 6.283
        center = r.uniform([0.468, 0.449], [0.532, 0.551]) * [w, h]
        zone = full * count
        for j in range(count - 1):
            a = theta + np.linspace(2 * j * np.pi / count, 2 * (j + 1) * np.pi / count, 8)
            end = np.stack((w * np.cos(a), h * np.sin(a)), 1)
            triangle = np.vstack((center, center + end)).astype("int32")
            cv2.fillPoly(zone, [triangle], j + 1)
        zone *= full
    alpha = r.uniform(0.27, 0.39) if style in ("pale", "palerim") else r.uniform(0.48, 0.8)
    masks = [zone == i + 1 for i in range(count)]
    for i, m in enumerate(masks):
        bg[m] = bg[m] * (1 - alpha) + colors[i] * alpha
        bg[9:23, 20 + i * 45 : 45 + i * 45] = colors[i]
    if style in ("rim", "palerim", "mono"):
        for i, m in enumerate(masks):
            cs, _ = cv2.findContours(m.astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(
                bg,
                cs,
                -1,
                (49, 55, 64) if style == "mono" else tuple(map(float, colors[i])),
                int(r.integers(2, 5)),
            )
    for i in range(17):
        p = tuple(r.integers([0, 0], [w, h]))
        cv2.putText(
            bg,
            ("Park", "Central", "East", "Pine St", "Rd")[i % 5],
            p,
            0,
            r.uniform(0.34, 0.58),
            (224, 224, 215) if night else (65, 70, 82),
            1,
            cv2.LINE_AA,
        )
    quality = int(r.integers(62, 99))
    jpg = cv2.imencode(".jpg", bg.astype("uint8")[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return cv2.imdecode(jpg, 1)[:, :, ::-1].copy(), masks


def crossing(seed, through, *, curved=False, side_roads=False):
    """Draw one road or two adjacent faces using identical interior paint."""
    rng = np.random.default_rng(seed)
    height, width = 640, 960
    image = np.full((height, width, 3), (244, 243, 234), np.uint8)
    for x in range(37, width, 53):
        cv2.line(image, (x - 20, 0), (x + 16, height), (220, 232, 234), 2, cv2.LINE_AA)
    for y in range(30, height, 66):
        cv2.line(image, (0, y - 7), (width, y + 15), (255, 230, 130), 4, cv2.LINE_AA)
    ring = np.array(
        [
            (126, 82),
            (324, 138),
            (421, 83),
            (570, 236),
            (820, 189),
            (727, 499),
            (487, 515),
            (252, 419),
            (231, 280),
        ],
        dtype=np.int32,
    )
    face = cv2.fillPoly(np.zeros((height, width), np.uint8), [ring], 1).astype(bool)
    pigment = PALETTE[rng.integers(len(PALETTE))]
    image[face] = image[face] * 0.24 + pigment * 0.76
    ink = ((40, 48, 55), (58, 52, 47), (26, 38, 52))[rng.integers(3)]
    road = (ink, (70, 69, 67), (36, 36, 36))[rng.integers(3)]
    thickness = int(rng.integers(3, 8))
    center = rng.integers(380, 581)
    slope = rng.uniform(-0.71, 0.71)
    positions = center + (np.arange(height) - 333) * slope
    line = np.zeros_like(face, np.uint8)
    if curved:
        y = np.arange(height)
        positions = np.clip(slope, -0.31, 0.31) * (y - 320) + 475
        positions += rng.uniform(20, 90) * np.sin(y * 0.011 + rng.uniform(-2, 2))
        cv2.polylines(line, [np.stack([positions, y], axis=1).astype(np.int32)], False, 1, thickness)
    else:
        cv2.line(line, (round(positions[0]), 0), (round(positions[-1]), height - 1), 1, thickness)
    line = line.astype(bool)
    cv2.polylines(image, [ring], True, ink, thickness)
    image[line if through else line & face] = road if through else ink
    if side_roads:
        # Two unrelated streets near the same end of a genuine seam.
        bottom = np.where((line & face).any(axis=1))[0][-1]
        for offset in (-50, 50):
            x = round(positions[bottom]) + offset
            side = np.zeros_like(face, np.uint8)
            cv2.line(side, (x, bottom - 90), (x, height - 1), 1, 6)
            image[side.astype(bool) & ~face] = road
    if seed % 2:
        jpg = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 72])[1]
        image = cv2.imdecode(jpg, 1)[:, :, ::-1].copy()
    left = np.arange(width) < positions[:, None]
    return image, [face] if through else [face & left, face & ~left]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1312484)
    parser.add_argument("--rounds", type=int, default=14)
    parser.add_argument("--crossings", action="store_true", help="Run pairs of crossing and dividing lines")
    parser.add_argument("--curved", action="store_true", help="Test winding lines with --crossings")
    parser.add_argument("--side-roads", action="store_true", help="Add nearby dead ends with --crossings")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if (args.curved or args.side_roads) and not args.crossings:
        parser.error("--curved and --side-roads require --crossings")
    rng = np.random.default_rng(args.seed)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    rows = []
    with args.out.open("w") as f:
        if args.crossings:
            for _ in range(args.rounds):
                seed = int(rng.integers(1 << 31))
                for style, through in (("road", True), ("divider", False)):
                    image, masks = crossing(seed, through, curved=args.curved, side_roads=args.side_roads)
                    row = measure(seed, len(masks), style, image, masks)
                    print(json.dumps(row), file=f, flush=True)
                    rows.append(row)
        else:
            for style in STYLES:
                maximum = {"small": 2, "nest": 3}.get(style, 5)
                for _ in range(args.rounds):
                    for count in range(2, maximum + 1):
                        seed = int(rng.integers(1 << 31))
                        row = measure(seed, count, style, *scene(seed, style, count))
                        print(json.dumps(row), file=f, flush=True)
                        rows.append(row)
    styles = ("road", "divider") if args.crossings else STYLES
    for style in [*styles, "all"]:
        group = [r for r in rows if style == "all" or r["style"] == style]
        print(
            style,
            len(group),
            "maps",
            sum(r["count"] == r["returned"] for r in group),
            "correct counts",
            sum(r["passed"] for r in group),
            "all masks IoU >= 0.90",
            "median/p95 ms",
            np.round(np.percentile([r["ms"] for r in group], [50, 95]), 2),
        )


if __name__ == "__main__":
    main()
