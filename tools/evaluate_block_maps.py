"""Evaluate shaded city blocks, street gaps and actual holes independently of OCR."""

import argparse
import json
from itertools import permutations
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from map_boundary_builder.segment import segment_image
from tools.export_checks import preserves_topology


def scene(seed, style, dark, hole):
    rng = np.random.default_rng(seed)
    h, w = 518, 760
    palette = (
        [(35, 81, 81), (83, 56, 128), (128, 70, 31), (135, 34, 92)]
        if dark
        else [(147, 187, 240), (193, 230, 161), (248, 177, 162), (229, 182, 233)]
    )
    a, b = rng.permutation(4)[:2]
    colors = [palette[a]]
    if style != "single":
        colors.append(palette[a if style == "same" else b])
    base = np.array([36, 48, 49] if dark else [233, 232, 226])
    pavement = np.array([22, 34, 37] if dark else [251, 250, 245])
    cell_w = w / len(colors)
    blocks = np.empty((h, w, 3), dtype=np.float32)
    blocks[:] = base
    truth = []
    centers = []
    for j, color in enumerate(colors):
        cx, cy = int((j + 0.5) * cell_w), int(rng.uniform(0.45, 0.54) * h)
        t = np.arange(12) * np.pi / 6 + rng.random()
        length = rng.uniform(0.73, 1.05, len(t))
        ring = np.stack(
            [cx + cell_w * 0.42 * np.cos(t) * length, cy + h * 0.405 * np.sin(t) * length], axis=1
        ).round()
        area = cv2.fillPoly(np.zeros((h, w), np.uint8), [ring.astype(np.int32)], 1)
        if hole:
            cv2.circle(area, (cx, cy), int(rng.integers(24, 61)), 0, -1)
        truth.append(area)
        centers.append((cx, cy))
        blocks[area > 0] = color
    y, x = np.indices((h, w), dtype=np.float32)
    step = rng.uniform(8, 24)
    width = step * rng.uniform(0.78, 1.6)
    gap = rng.uniform(0.12, 0.39) * step
    angle = rng.uniform(-0.77, 0.77)
    c, s = np.cos(angle), np.sin(angle)
    u, v = x * c + y * s, y * c - x * s
    ix = np.floor(u / width).astype(int)
    iy = np.floor(v / step).astype(int)
    material = rng.uniform(-1, 1, (384, 384))[iy, ix]
    visible = (u % width >= gap) & (v % step >= gap) & (material > -0.90)
    image = np.where(visible[:, :, None], blocks, pavement).astype(np.float32)
    image += (
        rng.uniform(-6, 6) * material[:, :, None]
        + rng.uniform(-9, 9) * ((x / w + y / h) * 0.5 - 0.5)[:, :, None]
    )
    image = np.clip(image, 0, 255).astype(np.uint8)
    for x, y in [(90, 110), (270, 178), (360, 337), (463, 121), (524, 379), (594, 186)]:
        cv2.putText(image, "Rock Hill", (x, y), 0, 0.57, (230,) * 3 if dark else (77,) * 3, 1, cv2.LINE_AA)
    if rng.random() < 0.8:
        quality = int(rng.integers(68, 95))
        image = cv2.imdecode(
            cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR
        )[:, :, ::-1].copy()
    return image, truth, centers


def evaluate(seed, style, dark, hole):
    image, truth, centers = scene(seed, style, dark, hole)
    return measure(seed, style, dark, hole, image, truth, centers)


def measure(seed, style, dark, hole, image, truth, centers, radius=7):
    start = perf_counter()
    try:
        main = segment_image(image)
        found = [main, *main.alternatives]
    except ValueError:
        found = []
    ms = (perf_counter() - start) * 1000

    def score(order):
        return min(np.count_nonzero(r.mask & t) / np.count_nonzero(r.mask | t) for r, t in zip(order, truth))

    best = max(permutations(found, len(truth)), key=score, default=None)
    center_ok = best is not None and all(
        bool(r.mask[y - radius : y + radius, x - radius : x + radius].mean() > 0.5) != hole
        for r, (x, y) in zip(best, centers)
    )
    topology_ok = best is not None and len(found) == len(truth) and all(
        preserves_topology(t, r.pixel_geometry) for t, r in zip(truth, best)
    )
    extra_holes = sum(
        max(0, cv2.connectedComponents((~r.mask).astype(np.uint8))[0] - 2 - int(hole)) for r in found
    )
    return {
        "seed": seed,
        "style": style,
        "dark": dark,
        "hole": hole,
        "expected": len(truth),
        "returned": len(found),
        "worst_iou": round(score(best), 4) if best else 0.0,
        "center_ok": center_ok,
        "extra_holes": extra_holes,
        "topology_ok": topology_ok,
        "methods": [(r.diagnostics or {}).get("method", r.style) for r in found],
        "ms": round(ms, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=350081)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w") as out:
        for style in ("single", "same", "different"):
            rows = []
            for _ in range(args.rounds):
                for dark in [True, False]:
                    for hole in [True, False]:
                        row = evaluate(int(rng.integers(0, 2**32)), style, dark, hole)
                        print(json.dumps(row), file=out)
                        rows.append(row)
            clean = sum(
                r["expected"] == r["returned"]
                and r["topology_ok"]
                and r["center_ok"]
                and r["worst_iou"] >= 0.90
                and not r["extra_holes"]
                for r in rows
            )
            print(
                style,
                len(rows),
                "right count",
                sum(r["expected"] == r["returned"] for r in rows),
                "center",
                sum(r["center_ok"] for r in rows),
                "export topology",
                sum(r["topology_ok"] for r in rows),
                "no extra holes",
                sum(not r["extra_holes"] for r in rows),
                "all and IoU >= .90",
                clean,
                "mean IoU",
                round(np.mean([r["worst_iou"] for r in rows]), 4),
                "median ms",
                round(np.median([r["ms"] for r in rows]), 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
