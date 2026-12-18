"""Test downloaded geometry with displaced and multiple interior rings.

The same map is rendered with lettering on uninterrupted paint, on a
cutout with and without an inner border, and across two exclusions. A
pair of controls puts the street names in the same positions. Each small
feature must match a different ground-truth polygon, irrespective of the
IoU of the large outer shell.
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
from shapely.geometry import Polygon

from map_boundary_builder.segment import segment_image
from tools.evaluate_label_topology import _paper
from tools.export_checks import preserves_topology

STYLES = ("light", "dark", "color")
CASES = ("labels", "open", "rim", "island", "pair", "both")


def family(seed, style, short=None, *, outline=False):
    rng = np.random.default_rng(seed)
    w = int(rng.integers(556, 960))
    h = round(w * rng.uniform(0.75, 1.21))
    size = min(h, w)
    dark = style == "dark" or (style == "color" and seed % 2)
    base = _paper(rng, w, h, dark)
    if style == "color":
        ink = tuple(int(c) for c in rng.choice([(54, 143, 228), (207, 57, 85), (23, 166, 89)]))
    else:
        base = cv2.cvtColor(cv2.cvtColor(base, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        ink = (242,) * 3 if dark else (30,) * 3
    center = np.array([w / 2, h / 2])
    angle = rng.uniform(0, 2 * np.pi)
    axis = np.array([np.cos(angle), np.sin(angle)])
    centers = [center + axis * size * direction * rng.uniform(0.12, 0.175) for direction in (-1, 1)]

    def shape(at, radii, vertices):
        t = np.linspace(0, 2 * np.pi, vertices, endpoint=False)
        pts = np.column_stack([np.cos(t), np.sin(t)]) * np.array(radii)
        theta = rng.uniform(-0.6, 0.6)
        c, s = np.cos(theta), np.sin(theta)
        pts = pts @ [[c, -s], [s, c]]
        return np.int32(np.rint(at + pts * rng.uniform(0.93, 1.07, (vertices, 1))))

    shell = shape(center, (0.41 * size, 0.40 * size), int(rng.integers(9, 22)))
    gaps, islands = [], []
    for at in centers:
        a, b = size * rng.uniform(0.075, 0.099), size * rng.uniform(0.062, 0.089)
        gaps.append(shape(at, (a, b), int(rng.integers(6, 14))))
        offset = rng.uniform(-0.18, 0.18, 2) * min(a, b)
        islands.append(
            shape(at + offset, (0.39 * min(a, b), 0.36 * min(a, b)), int(rng.integers(5, 10)))
        )
    assert all(
        Polygon(g).contains(Polygon(p)) and Polygon(shell).contains(Polygon(g))
        for g, p in zip(gaps, islands)
    )
    assert not Polygon(gaps[0]).intersects(Polygon(gaps[1]))
    alpha = rng.uniform(0.21, 0.38)
    shaded = cv2.addWeighted(base, 1 - alpha, np.full_like(base, ink), alpha, 0)
    thickness = (0.003, 0.007) if outline else (0.002, 0.005)
    width = max(1, round(rng.uniform(*thickness) * size))
    quality = int(rng.choice([0, 85, 67, 48]))
    names = rng.choice(
        ["Devon", "Croft", "Union", "Valley", "Hilltop", "Eden", "Lake St", "Oxford"],
        4,
        replace=False,
    )
    labels = []
    for name, point in zip(
        names, [*centers, center - 0.255 * size * axis[::-1], center + 0.235 * size * axis[::-1]]
    ):
        font = int(rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX]))
        height = round(size * rng.uniform(0.015, 0.033))
        weight = max(1, round(height * 0.085))
        scale = cv2.getFontScaleFromHeight(font, height, weight)
        (length, _), _ = cv2.getTextSize(name, font, scale, weight)
        anchor = tuple(
            np.int32(point + [-length / 2, height / 2] + rng.uniform(-0.017, 0.017, 2) * size)
        )
        labels.append((name, anchor, font, scale, weight))
    text, halo = ((210,) * 3, (25,) * 3) if dark else ((40,) * 3, (244,) * 3)
    for case in CASES:
        # Without a fill or an inner stroke an opening is invisible.
        if outline and case == "open":
            continue
        count = 0 if case == "labels" else 2 if case in ("pair", "both") else 1
        holes = gaps[:count]
        parts = islands[:count] if case in ("island", "both") else []
        rings = [shell, *holes, *parts]
        truth = cv2.fillPoly(np.zeros((h, w), np.uint8), rings, 1)
        image = base.copy()
        if not outline:
            cv2.copyTo(shaded, truth, image)
        cv2.polylines(image, [shell] if case == "open" else rings, True, ink, width, cv2.LINE_AA)
        for name, anchor, font, scale, weight in labels:
            for pen, wide in [(halo, weight * 3), (text, weight)]:
                cv2.putText(image, name, anchor, font, scale, pen, wide, cv2.LINE_AA)
        ratio = np.ones(2)
        if short:
            dims = round(w * short / size), round(h * short / size)
            image = cv2.resize(image, dims, interpolation=cv2.INTER_AREA)
            truth = cv2.resize(truth, dims, interpolation=cv2.INTER_NEAREST_EXACT)
            ratio = np.array(dims) / [w, h]
        if quality:
            data = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
            image = cv2.imdecode(data, 1)[:, :, ::-1].copy()

        def project(paths, ratio=ratio):
            return [Polygon((ring + 0.5) * ratio - 0.5) for ring in paths]

        yield case, image, truth, project(holes), project(parts), quality


def agreement(actual, expected):
    if len(actual) != len(expected):
        return 0.0
    if not expected:
        return 1.0
    return max(
        min(x.intersection(y).area / x.union(y).area for x, y in zip(order, expected))
        for order in permutations(actual)
    )


def score(image, truth, holes, parts, *, check_export=False):
    try:
        answer = segment_image(image)
    except ValueError:
        return {"passed": False}
    found = sorted(shapely.get_parts(answer.pixel_geometry), key=lambda p: -p.area)
    empty = [Polygon(h) for p in found for h in p.interiors]
    h = agreement(empty, holes)
    p = agreement(found[1:], parts)
    iou = float((answer.mask & truth).sum() / (answer.mask | truth).sum())
    export = preserves_topology(truth, answer.pixel_geometry) if check_export else None
    return {
        "export_ok": export,
        "method": answer.diagnostics["method"],
        "choices": 1 + len(answer.alternatives),
        "parts": len(found),
        "holes": len(empty),
        "hole_iou": round(h, 4),
        "island_iou": round(p, 4),
        "iou": round(iou, 4),
        "passed": bool(
            iou >= 0.95
            and h >= 0.66
            and p >= 0.5
            and not answer.alternatives
            and export is not False
            and answer.pixel_geometry.is_valid
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--short", type=int)
    parser.add_argument("--outline", action="store_true", help="Draw nested strokes without a fill")
    parser.add_argument("--styles", nargs="+", choices=STYLES, default=STYLES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or args.short is not None and not 120 <= args.short <= 400:
        parser.error("Use positive rounds and a thumbnail size in [120,400].")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    ok = True
    with args.out.open("w") as f:
        for style in args.styles:
            results = []
            for seed in np.random.default_rng(args.seed).integers(2**32, size=args.rounds):
                for case, image, truth, holes, parts, q in family(
                    int(seed), style, args.short, outline=args.outline
                ):
                    start = perf_counter()
                    row = score(image, truth, holes, parts, check_export=args.outline)
                    results.append(row["passed"])
                    row.update(
                        case=case,
                        style=style,
                        seed=int(seed),
                        ms=round((perf_counter() - start) * 1000, 2),
                        side=min(image.shape[:2]),
                        quality=q,
                        outline=args.outline,
                    )
                    print(json.dumps(row), file=f, flush=True)
            ok &= all(results)
            print(style, sum(results), len(results), flush=True)
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
