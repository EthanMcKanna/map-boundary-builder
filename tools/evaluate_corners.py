"""Measure both sharp and clipped corners hidden by map text.

Each pair uses the same streets, tint and foreground lettering. The second
member really has a short closing edge. Blindly extending the two long
sides through every label should fail on these cases. Tilted inputs also
move the label off center and allow asymmetric cuts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from tools.evaluate_label_topology import ACCENTS, WORDS, _font, _paper
from tools.evaluate_screenshot_outlines import score

STYLES = ("red", "blue", "coral", "chalk", "graphite")


def _corners(rng, tilted):
    apex = np.array([0.5, 0.112 if tilted else 0.09])
    angle = rng.uniform(0.40, 0.89)
    left = np.array([-np.sin(angle), np.cos(angle)])
    right = np.array([np.sin(angle), np.cos(angle)])
    cut = rng.uniform(0.028, 0.078)
    length = rng.uniform(0.24, 0.49)
    base = [
        apex + right * length,
        [0.882, 0.499],
        [0.79, 0.843],
        [0.54, 0.922],
        [0.22, 0.776],
        [0.14, 0.48],
        apex + left * length,
    ]
    ratio = rng.uniform(0.71, 1.32) if tilted else 1
    return np.array([apex, *base]), np.array([apex + left * cut, apex + right * cut * ratio, *base])


def pair(seed, style, *, tilted=False):
    rng = np.random.default_rng(seed)
    night = style in ("blue", "coral", "chalk")
    sizes = [332, 396, 462, 506, 554] if tilted else [348, 446, 562, 768, 1036]
    side = int(rng.choice(sizes))
    bg = _paper(rng, side, side, night)
    if style in ("chalk", "graphite"):
        bg = cv2.cvtColor(cv2.cvtColor(bg, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        ink = (241,) * 3 if night else (20,) * 3
    else:
        ink = ACCENTS[1] if style == "blue" else ACCENTS[0]
    alpha = rng.uniform(0.15, 0.42)
    stroke = max(1, round(side * rng.uniform(0.0016, 0.0042)))
    quality = int(rng.choice([0, 0, 91, 76, 53]))
    size = round(side * rng.uniform(0.012, 0.037))
    text = rng.choice(WORDS)
    rotate = int(rng.integers(4))
    corners = _corners(rng, tilted)
    skew = rng.uniform(-0.27, 0.27) if tilted else 0.0
    spin = np.array([[np.cos(skew), np.sin(skew)], [-np.sin(skew), np.cos(skew)]])
    offset = (
        rng.uniform([-0.036, -0.03], [0.036, 0.032])
        if tilted
        else rng.uniform([-0.028, -0.007], [0.028, 0.01])
    )
    pen, halo = ((235, 235, 240), (41, 41, 45)) if night else ((38, 38, 45), (245, 245, 247))
    color = cv2.addWeighted(bg, 1 - alpha, np.full_like(bg, ink), alpha, 0)
    for cut, points in enumerate(corners):
        ring = np.int32(np.round(((points - 0.5) @ spin + 0.5) * side))
        ground = bg.copy()
        truth = cv2.fillPoly(np.zeros((side, side), np.uint8), [ring], 1)
        cv2.copyTo(color, truth, ground)
        cv2.polylines(ground, [ring], True, ink, stroke, cv2.LINE_AA)
        for _ in range(rotate):
            ring = np.column_stack((ring[:, 1], side - 1 - ring[:, 0]))
        target = Polygon(ring)
        if not target.is_valid:
            raise ValueError(f"Invalid reference polygon for seed {seed}")
        focus = (np.mean(ring[: cut + 1], axis=0) + offset * side).round().astype(int)
        frame = Image.fromarray(np.rot90(ground, rotate))
        ImageDraw.Draw(frame).text(
            tuple(focus),
            text,
            font=_font(size),
            anchor="mm",
            stroke_width=max(1, round(0.1 * size)),
            stroke_fill=halo,
            fill=pen,
        )
        image = np.asarray(frame)
        if quality:
            ok, data = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise ValueError("Could not encode input")
            image = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        yield (
            image,
            target,
            {
                "seed": seed,
                "style": style,
                "cut": cut,
                "quality": quality,
                "side": side,
                "tilted": tilted,
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=355721)
    parser.add_argument("--rounds", type=int, default=64)
    parser.add_argument("--tilted", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    passed = total = 0
    with args.out.open("w") as out:
        for index, style in enumerate(STYLES):
            # Separate random streams keep the basemap independent across styles.
            start = args.seed + (
                index * max(100, args.rounds) if args.tilted else sum(ord(c) ** 3 for c in style)
            )
            results = []
            for seed in range(start, start + args.rounds):
                for img, target, meta in pair(seed, style, tilted=args.tilted):
                    row = {**meta, **score(img, target)}
                    print(json.dumps(row), file=out, flush=True)
                    results.append(row)
            good = sum(r["passed"] for r in results)
            clean = sum(r.get("one_shot", False) for r in results)
            print(
                f"{style} {clean}/{len(results)} one-shot, {good}/{len(results)} within tolerance",
                flush=True,
            )
            passed += good
            total += len(results)
    return int(passed != total)


if __name__ == "__main__":
    raise SystemExit(main())
