"""Stress the choice of abutting districts, including seams between like fills."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import shapely

from map_boundary_builder.segment import segment_image


def scene(seed, style, quality, size=460):
    """Four irregular map sheets meeting at a junction. Some lines cross a river."""
    rng = np.random.default_rng(seed)
    h, w = size, round(size * rng.uniform(1.25, 1.8))
    a, b = rng.uniform(0.38, 0.62, 2)
    hub = np.array([w * a, h * b])
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]])
    boundaries = []
    for i, corner in enumerate(corners):
        t = np.linspace(0, 1, 15)[:, None]
        end = corner + rng.uniform(0.3, 0.7) * (corners[(i + 1) % 4] - corner)
        line = hub + t * (end - hub)
        line[1:-1, i % 2] += h * rng.uniform(-0.035, 0.035, len(t) - 2)
        boundaries.append(np.int32(line))
    ids = np.zeros((h, w), np.uint8)
    for i, line in enumerate(boundaries):
        outline = np.int32(np.vstack((line, corners[(i + 1) % 4], boundaries[(i + 1) % 4][::-1])))
        cv2.fillPoly(ids, [outline], i)
    centers = [tuple(map(int, (hub + corners[(i + 1) % 4]) * 0.5)) for i in range(4)]
    colors = np.asarray(
        [[3, 153, 240], [238, 24, 110], [117, 40, 227], [19, 162, 72], [242, 122, 0], [0, 183, 190]]
    )
    first = int(rng.integers(0, len(colors)))
    other = rng.choice(
        [i for i, c in enumerate(colors) if np.linalg.norm(c - colors[first]) > 180],
        2,
        replace=False,
    )
    inks = colors[[first, first, *other]].astype(np.uint8)
    background = rng.normal(218, 17, (h // 6, w // 6)).astype(np.float32)
    shade = cv2.resize(background, (w, h), interpolation=cv2.INTER_LINEAR)
    relief = np.stack([shade - 6, shade + 5, shade - 3], -1)
    for _ in range(50):
        y = int(rng.integers(0, h))
        x = int(rng.integers(0, w))
        cv2.line(relief, (x, y), (x + w // 8, y - h // 4), (243, 244, 244), int(rng.integers(1, 4)))
    if style == "river":
        t = np.linspace(0, 1, 64)
        river = np.int32(np.column_stack([w * t, h * (0.43 + 0.18 * np.sin(11 * t))]))
        cv2.polylines(relief, [river], False, (44, 147, 243), h // 15 + 4)
        cv2.polylines(relief, [river], False, (105, 186, 250), h // 15)
    alpha = rng.uniform(0.23, 0.44)
    paint = inks[ids]
    if style == "exclave":
        cx, cy = centers[0]
        space = cv2.distanceTransform(np.pad(np.uint8(ids == 0), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        cv2.circle(space, (cx, cy), h // 10, 0, -1)
        circle = cv2.minMaxLoc(space)[3]
        assert space[circle[1], circle[0]] > h // 15 + 6
        cv2.circle(ids, circle, h // 15, 4, -1)
        paint[ids == 4] = inks[2]
    image = np.clip((1 - alpha) * relief + alpha * paint, 0, 255).astype(np.uint8)
    width = int(rng.integers(1, 4))
    for i, line in enumerate(boundaries):
        cv2.polylines(image, [line], False, tuple(map(int, inks[i])), width, cv2.LINE_AA)
    if style == "exclave":
        cv2.circle(image, circle, h // 15, tuple(map(int, inks[2])), width, cv2.LINE_AA)
    for i, (x, y) in enumerate(centers):
        cv2.putText(
            image, str(400023 + i), (x - 25, y), 0, 0.53, tuple(map(int, inks[i])), 1, cv2.LINE_AA
        )
    for line in boundaries:
        x, y = line[int(rng.integers(4, 11))]
        cv2.putText(
            image, "Old Creek", (int(x) - 35, int(y)), 0, 0.48, (73, 75, 82), 1, cv2.LINE_AA
        )
    if quality:
        data = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
        image = cv2.imdecode(data, 1)[:, :, ::-1].copy()
    return image, ids, centers, width


def mosaic(seed, style, quality, size):
    """Warp Voronoi cells over terrain. Vary the number of regions and the palette."""
    rng = np.random.default_rng(seed)
    count = int(rng.integers(3, 6))
    h, w = size, round(size * rng.uniform(0.85, 1.55))
    t = np.arange(count) * (np.pi * 2 / count) + rng.uniform(0, 2 * np.pi)
    hubs = np.stack([np.cos(t), np.sin(t)], axis=1) * rng.uniform(0.24, 0.38, (count, 1))
    y, x = np.indices((h, w), dtype=np.float32)

    def field(k):
        return cv2.resize(
            rng.normal(0, 1, (k, k)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC
        )

    u = x / w - 0.5 + 0.023 * field(4) + 0.006 * field(12)
    v = y / h - 0.5 + 0.023 * field(4) + 0.006 * field(12)
    ids = np.argmin(
        [(u - a) ** 2 + (v - b) ** 2 for a, b in hubs.astype(np.float32)], axis=0
    ).astype(np.uint8)
    centers = []
    for k in range(count):
        depth = cv2.distanceTransform(np.pad(np.uint8(ids == k), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        centers.append(cv2.minMaxLoc(depth)[3])
    # Neighbouring cells can share a tint. One region uses a contrasting
    # hue and the others use independent offsets around the colour wheel.
    n = count - 1
    hues = (rng.uniform(0, 180) + np.arange(n) * 180 / n + rng.uniform(-7, 7, n)) % 180
    hsv = np.uint8(
        np.stack((hues, rng.uniform(195, 255, n), rng.uniform(181, 254, n)), axis=1)[None]
    )
    inks = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0]
    inks = np.concatenate([inks[:1], inks], axis=0)
    dark = style == "night"
    base = 47 if dark else 215
    terrain = base + 11 * field(6) + 6 * field(31) + 4 * field(77)
    relief = np.stack([terrain - 6, terrain + 6, terrain - 2], axis=-1)
    road = (84, 83, 79) if dark else (248, 247, 243)
    for _ in range(74):
        u, v = int(rng.integers(w)), int(rng.integers(h))
        cv2.line(
            relief,
            (u, v),
            (u + w // 7, v + int(rng.integers(-h // 8, h // 7))),
            road,
            int(rng.integers(1, 4)),
        )
    if style == "lagoon":
        t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        r = 0.21 + 0.06 * np.sin(t * 4.7) + 0.022 * np.cos(t * 11)
        coast = np.int32(np.stack([w * (0.5 + r * np.cos(t)), h * (0.52 + r * np.sin(t))], axis=1))
        cv2.fillPoly(relief, [coast], (100, 182, 241))
        cv2.polylines(relief, [coast], True, (40, 153, 225), 2)
    opacity = rng.uniform(0.25, 0.46)
    image = np.uint8(np.clip((1 - opacity) * relief + opacity * inks[ids], 0, 255))
    width = int(rng.integers(1, 4))
    for k in range(count):
        source = np.uint8(ids == k)
        # Draw only the internal seams, leaving the edge of the image open.
        edge = cv2.subtract(
            source, cv2.erode(source, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        )
        if width > 1:
            edge = cv2.dilate(edge, np.ones((width, width), np.uint8))
        image[edge != 0] = inks[k]
    type_color = (240, 238, 231) if dark else (53, 49, 64)
    for k, (u, v) in enumerate(centers):
        cv2.putText(image, f"Ward {k + 1}", (u - 30, v), 0, 0.57, type_color, 1, cv2.LINE_AA)
    for _ in range(6):
        u, v = int(rng.integers(w)), int(rng.integers(h))
        cv2.putText(image, "Bridge Rd", (u - 25, v), 0, 0.39, type_color, 1, cv2.LINE_AA)
    if quality:
        data = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
        image = cv2.imdecode(data, 1)[:, :, ::-1].copy()
    return image, ids, centers, width


def measure(seed, style, quality, size, guided, *, voronoi=False):
    render = mosaic if voronoi else scene
    image, ids, centers, width = render(seed, style, quality, size)
    count = len(centers)
    then = perf_counter()
    try:
        result = segment_image(image)
        choices = [result, *result.alternatives]
    except ValueError:
        choices = []
    ms = (perf_counter() - then) * 1000

    def iou(region, i):
        truth = ids == i
        return np.count_nonzero(truth & region.mask) / np.count_nonzero(truth | region.mask)

    scores = []
    holes = []
    for i in range(count):
        best = max(choices, key=lambda r: iou(r, i), default=None)
        scores.append(iou(best, i) if best else 0)
        holes.append(
            sum(len(p.interiors) for p in shapely.get_parts(best.pixel_geometry)) if best else -1
        )
    tap = 1.0
    if guided:
        i = seed % count
        try:
            selected = segment_image(image, hints={"seed_point": centers[i]})
            tap = 0 if selected.alternatives else iou(selected, i)
        except ValueError:
            tap = 0
    passed = (
        len(choices) == count
        and min(*scores, tap) >= 0.94
        and holes == [int(style == "exclave")] + [0] * (count - 1)
    )
    return {
        "seed": seed,
        "expected": count,
        "style": style,
        "quality": quality,
        "size": size,
        "width": width,
        "ms": round(ms, 3),
        "iou": round(min(scores), 5),
        "tap": round(tap, 5),
        "holes": holes,
        "choices": len(choices),
        "method": choices[0].diagnostics["method"] if choices else None,
        "passed": bool(passed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=172807)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--size", type=int, default=460)
    parser.add_argument(
        "--voronoi", action="store_true", help="Vary the number of districts and their colours"
    )
    parser.add_argument("--guided", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    with args.output.open("w") as f:
        for j in range(args.rounds):
            for style in (
                ("day", "night", "lagoon") if args.voronoi else ("land", "river", "exclave")
            ):
                for q in (0, 90, 67, 44):
                    row = measure(
                        args.seed + j, style, q, args.size, args.guided, voronoi=args.voronoi
                    )
                    print(json.dumps(row), file=f, flush=True)
                    rows.append(row)
    print(
        json.dumps(
            {
                "passed": sum(row["passed"] for row in rows),
                "total": len(rows),
                "median_ms": round(float(np.median([r["ms"] for r in rows])), 3),
                "worst_iou": min(r["iou"] for r in rows),
            }
        )
    )
    return int(any(not row["passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
