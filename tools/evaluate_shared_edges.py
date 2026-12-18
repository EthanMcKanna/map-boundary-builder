"""Compare touching districts with labels on solid paint and on real holes.

Use the same streets, type and district outlines in each pair. Each district
has to survive as an independent choice, including after GeoJSON conversion.
Run with python -m tools.evaluate_shared_edges --out out/shared.jsonl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from tools.evaluate_label_topology import WORDS, _font, _paper
from tools.evaluate_selection import measure

STYLES = ("light", "dark", "ramp", "pale", "border")


def _districts(rng, width, height, count):
    # Piecewise dividers between winding upper and lower boundaries.
    # Keep space between dividers so each district has a visible core.
    x = np.arange(width)
    y = np.arange(height)[:, None]
    top, bottom = [
        np.interp(x, np.linspace(0, width, 17), rng.uniform(lo, hi, 17)) * height
        for lo, hi in [(0.07, 0.29), (0.72, 0.94)]
    ]
    dx = width * 0.80 / count
    # A winding divider crossing an equally winding coast twice would
    # accidentally add detached islands. Keep each divider straight
    # where it meets the outer edge. Island tests live in evaluate_cutouts.
    middle = np.clip(y, 0.30 * height, 0.70 * height)
    districts = np.zeros((height, width), np.uint8)
    for index in range(count + 1):
        div = np.interp(middle, np.linspace(0, height, 12), rng.uniform(-0.2, 0.2, 12))
        districts[x > width * 0.10 + (index + div) * dx] = index + 1
    districts[(districts > count) | (y < top) | (y > bottom)] = 0
    return districts


def _divider(zones, count, target, center):
    """Place an opening across the seam, away from the winding outer edges."""
    h = zones.shape[0]
    y = int(np.clip(center[1], 0.43 * h, 0.57 * h))
    district = 1 + (target - 1) % (count - 1)
    left = np.flatnonzero(zones[y] == district)
    right = np.flatnonzero(zones[y] == district + 1)
    radius = 0.58 * min(len(left), len(right), 0.29 * h)
    return (int(left[-1]), y), radius


def scene(seed, count, side, style, excluded, quality, *, stacked=False, straddle=False):
    rng = np.random.default_rng(seed)
    h = side * 2
    w = 2 * round(side * rng.uniform(1.08, 1.40))
    dark = style == "dark"
    bg = _paper(rng, w, h, dark)
    zones = _districts(rng, w, h, count)
    target = rng.integers(1, count + 1)
    distance = cv2.distanceTransform(np.uint8(zones == target), cv2.DIST_L2, 5)
    _, radius, _, center = cv2.minMaxLoc(distance)
    if straddle:
        center, radius = _divider(zones, count, target, center)
    if excluded:
        axes = round(0.54 * radius), round(0.45 * radius)
        cv2.ellipse(zones, center, axes, 17, 0, 360, 0, -1)
    hue = rng.integers(180)
    step = rng.uniform(11, 16) if style == "ramp" else 180 / count
    alpha = rng.uniform(0.3, 0.41) if style == "pale" else rng.uniform(0.5, 0.8)
    # A split sample belongs to just one side of its edge.
    votes = [
        cv2.resize(np.uint8(zones == j) * 255, (w // 2, side), interpolation=cv2.INTER_AREA)
        for j in range(count + 1)
    ]
    ownership = np.argmax(votes, axis=0)
    masks = [ownership == j for j in range(1, count + 1)]
    borders = []
    for i in range(count):
        color = [(hue + i * step) % 180, rng.integers(161, 239), rng.integers(170, 253)]
        pigment = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_HSV2RGB)[0, 0]
        mask = zones == i + 1
        bg[mask] = bg[mask] * (1 - alpha) + pigment * alpha
        if style == "border":
            rings, _ = cv2.findContours(np.uint8(mask), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            borders.append((rings, tuple(map(int, pigment))))
    for rings, paint in borders:
        cv2.drawContours(bg, rings, -1, paint, 3, cv2.LINE_AA)

    frame = Image.fromarray(bg)
    draw = ImageDraw.Draw(frame)
    ink, halo = ((244, 247, 248), (40, 41, 51)) if dark else ((46, 56, 63), (250, 250, 249))
    centers = [center]
    if stacked:
        # Put three lines of type over the same spot. Use the same
        # locations for the solid and excluded members of each pair.
        x, y = center
        centers.extend([(x, y - 26), (x, y + 26)])
    centers.extend(rng.integers([40, 42], [w - 40, h - 42], size=(7 - len(centers), 2)))
    for point, label in zip(centers, rng.choice(WORDS, len(centers), replace=False)):
        draw.text(
            tuple(point),
            label,
            fill=ink,
            stroke_width=2,
            stroke_fill=halo,
            anchor="mm",
            font=_font(int(rng.integers(18, 28))),
        )
    rgb = cv2.resize(np.asarray(frame), (w // 2, side), interpolation=cv2.INTER_AREA)
    if quality:
        ok, data = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("Could not encode map")
        rgb = cv2.cvtColor(cv2.imdecode(data, 1), cv2.COLOR_BGR2RGB)
    if rng.random() < 0.5:
        rgb = np.ascontiguousarray(np.rot90(rgb))
        masks = [np.ascontiguousarray(np.rot90(m)) for m in masks]
    return rgb, masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--seed", type=int, default=589351934)
    parser.add_argument(
        "--stacked", action="store_true", help="Use smaller maps with three lines over each target"
    )
    parser.add_argument(
        "--straddle", action="store_true", help="Place the gap across a shared district boundary"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Use at least one round")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    sides = (185, 201, 238, 270, 315) if args.stacked else (193, 268, 320, 462, 540)
    with args.out.open("w") as stream:
        for style in STYLES:
            rows = []
            for j in range(args.rounds):
                seed = int(rng.integers(2**31))
                count = 2 + j % 4
                side = sides[j % len(sides)]
                quality = (0, 57, 79)[j % 3]
                for excluded in (False, True):
                    image, masks = scene(
                        seed,
                        count,
                        side,
                        style,
                        excluded,
                        quality,
                        stacked=args.stacked,
                        straddle=args.straddle,
                    )
                    row = measure(seed, count, style, image, masks, partition=True)
                    row.update(
                        side=side,
                        quality=quality,
                        excluded=excluded,
                        stacked=args.stacked,
                        straddle=args.straddle,
                    )
                    rows.append(row)
                    print(json.dumps(row), file=stream, flush=True)
            print(style, sum(r["passed"] for r in rows), "/", len(rows), flush=True)


if __name__ == "__main__":
    main()
