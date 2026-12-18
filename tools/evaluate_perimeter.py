"""Exercise road shields and place names crossing a translucent map boundary.

Generate each scene with the same annotations above and below the stroke.
The renderer knows the true corners before any symbols are added. Measure
both geometric overlap and the largest local detour. A valid answer must
also export a single connected region without bogus interior rings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon

from map_boundary_builder.segment import segment_image
from tools.evaluate_label_topology import ACCENTS, WORDS, _paper, _polygon

STYLES = ("chalk", "graphite", "red", "blue")


def signs(image, rng, ring, night):
    h, w = image.shape[:2]
    short = min(h, w)
    light = (188,) * 3 if night else (253,) * 3
    shade = (45,) * 3
    sides = rng.choice(len(ring), size=4, replace=False)
    for j, i in enumerate(sides):
        a, b = ring[i - 1], ring[i]
        center = np.rint(a + (b - a) * rng.uniform(0.28, 0.72)).astype(int)
        scale = short * rng.uniform(0.02, 0.037)
        font = cv2.FONT_HERSHEY_SIMPLEX
        weight = max(1, round(short / 560))
        if j % 2:
            text = rng.choice(WORDS).upper()
            size = scale / 42
            paper, letters = (shade, light) if night else (light, shade)
        else:
            x, y = center
            r = round(scale)
            poly = np.int32(
                [
                    (x - r, y - r),
                    (x + r, y - r),
                    (x + r, y + r // 3),
                    (x, y + r),
                    (x - r, y + r // 3),
                ]
            )
            cv2.fillPoly(image, [poly], light, cv2.LINE_AA)
            cv2.polylines(image, [poly], True, shade, weight, cv2.LINE_AA)
            text = str(rng.integers(12, 999))
            size = scale / 38
            paper, letters = light, shade
        (dx, dy), _ = cv2.getTextSize(text, font, size, weight)
        origin = tuple(center - [dx // 2, -dy // 2])
        for color, line in ((paper, weight * 3), (letters, weight)):
            cv2.putText(image, text, origin, font, size, color, line, cv2.LINE_AA)


def cases(seed, style):
    rng = np.random.default_rng(seed)
    night = style in ("chalk", "blue")
    side = int(rng.choice([460, 606, 852, 1020, 1280]))
    w, h = side, round(side * rng.uniform(0.77, 1.1))
    short = min(w, h)
    bg = _paper(rng, w, h, night)
    if style in ("chalk", "graphite"):
        # Desaturate the basemap while keeping its street and park texture.
        bg = cv2.cvtColor(cv2.cvtColor(bg, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        ink = (239,) * 3 if night else (35,) * 3
    else:
        ink = ACCENTS[0] if style == "red" else ACCENTS[1]
    ring = _polygon(rng, 0.5 * w, 0.5 * h, 0.397 * w, 0.392 * h, int(rng.integers(7, 17)), 0.192)
    truth = cv2.fillPoly(np.zeros((h, w), np.uint8), [ring], 1)
    alpha = rng.uniform(0.185, 0.35)
    color = cv2.addWeighted(bg, 1 - alpha, np.full_like(bg, ink), alpha, 0)
    cv2.copyTo(color, truth, bg)
    stroke = max(1, round(short * rng.uniform(0.0015, 0.004)))
    quality = int(rng.choice([0, 93, 76, 54]))
    scale = float(rng.choice([1.0, 1.0, 0.65, 0.4]))
    size = (round(w * scale), round(h * scale))
    target = Polygon((ring + 0.5) * np.divide(size, (w, h)) - 0.5)
    for layer in ("under", "above"):
        arr = bg.copy()
        if layer == "above":
            cv2.polylines(arr, [ring], True, ink, stroke, cv2.LINE_AA)
        signs(arr, np.random.default_rng(seed + 1), ring, night)
        if layer == "under":
            cv2.polylines(arr, [ring], True, ink, stroke, cv2.LINE_AA)
        if size != (w, h):
            arr = cv2.resize(arr, size, interpolation=cv2.INTER_AREA)
        if quality:
            ok, data = cv2.imencode(".jpg", arr[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
            assert ok
            arr = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        yield (
            arr,
            target,
            {
                "seed": seed,
                "style": style,
                "layer": layer,
                "quality": quality,
                "scale": scale,
                "stroke": stroke,
                "side": min(size),
            },
        )


def evaluate(arr, target, meta):
    t = perf_counter()
    try:
        o = segment_image(arr)
    except ValueError:
        return dict(meta, passed=False, error="unresolved")
    ms = (perf_counter() - t) * 1000
    g = o.pixel_geometry
    overlap = g.intersection(target).area / g.union(target).area
    holes = sum(len(p.interiors) for p in shapely.get_parts(g))
    parts = shapely.get_num_geometries(g)
    worst = shapely.hausdorff_distance(
        target.exterior, max(shapely.get_parts(g), key=lambda p: p.area).exterior, densify=0.12
    )
    ok = overlap >= 0.97 and worst <= max(3, 0.012 * meta["side"])
    return dict(
        meta,
        passed=bool(ok and parts == 1 and not o.alternatives and not holes),
        iou=round(overlap, 5),
        worst=round(worst, 3),
        ms=round(ms, 2),
        holes=holes,
        parts=int(parts),
        choices=len(o.alternatives) + 1,
        method=o.diagnostics.get("method"),
        fit=o.diagnostics.get("outline_support"),
        vertices=int(shapely.get_num_coordinates(g)) - 1,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=44781291)
    p.add_argument("--rounds", type=int, default=25)
    p.add_argument("--styles", nargs="+", choices=STYLES, default=STYLES)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    passed = 0
    with args.out.open("w") as out:
        for style in args.styles:
            results = []
            for i in range(args.rounds):
                for arr, target, meta in cases(args.seed + i, style):
                    row = evaluate(arr, target, meta)
                    print(json.dumps(row), file=out, flush=True)
                    results.append(row)
            hits = sum(r["passed"] for r in results)
            print(style, hits, len(results), flush=True)
            passed += hits
    return int(passed != args.rounds * len(args.styles) * 2)


if __name__ == "__main__":
    raise SystemExit(main())
