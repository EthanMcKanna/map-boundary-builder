"""Measure registration of traffic roads under type, pen marks and imagery.

The default uses independently transformed crops of the bundled street tiles.
Pass --vectors to draw the original OSM ways at screen resolution, with some
missing and individual traffic colours. Both tests cover alignment and
rejection within the atlas, not recognition of previously unseen cities.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from map_boundary_builder import atlas
from map_boundary_builder.georef_transform import lonlat_to_mercator, pixel_to_lonlat
from map_boundary_builder.osm_roads import overpass_cache_file
from map_boundary_builder.records import OcrLabel


def roads(entry):
    """Project the source polylines directly, retaining subpixel coordinates."""
    path = overpass_cache_file(tuple(entry["bbox"]))
    data = json.loads(path.read_bytes())
    origin = np.asarray(lonlat_to_mercator(*entry["center"]))
    ways = []
    for obj in data["elements"]:
        kind = obj.get("tags", {}).get("highway")
        points = obj.get("geometry", [])
        if kind not in {"motorway", "trunk", "primary", "secondary", "tertiary"} or len(points) < 2:
            continue
        xy = np.array([lonlat_to_mercator(p["lon"], p["lat"]) for p in points])
        ways.append((xy - origin) / [entry["resolution"], -entry["resolution"]] + 1024)
    return ways


def project(ways, matrix, size, rng):
    # Most of a network is moving. Change colours at junctions and
    # leave some ways out, as happens when a provider has no samples.
    w, h = size
    out = np.zeros((h, w), np.uint8)
    grouped = [[] for _ in range(4)]
    for line in ways:
        xy = line @ matrix[:, :2].T + matrix[:, 2]
        if xy[:, 0].max() < 0 or xy[:, 0].min() > w or xy[:, 1].max() < 0 or xy[:, 1].min() > h:
            continue
        bucket = np.searchsorted((0.08, 0.17, 0.30), rng.random())
        if bucket:
            grouped[bucket].append(np.int32(np.round(xy * 8)))
    for i in range(1, 4):
        cv2.polylines(out, grouped[i], False, i, int(rng.integers(3, 6)), shift=3)
    return out


def render(city, rng, index, *, ways=None):
    entry = atlas.entries()[city]
    w, h = [512, 832] if index % 2 else [768, 528]
    span = rng.uniform(310, 815)
    # Shift the view away from the anchor, including suburban crops.
    center = 1024 + rng.uniform(-0.39, 0.39, 2) * span
    angle = 0 if index % 3 else rng.uniform(-1.8, 1.8)
    matrix = cv2.getRotationMatrix2D(tuple(center), angle, max(w, h) / span)
    matrix[:, 2] += [(w - 1) / 2, (h - 1) / 2] - center
    if ways is None:
        tile = atlas.tile(city)
        lane = cv2.warpAffine(tile, matrix, (w, h))
        broad = cv2.dilate(lane, np.ones((3, 3), np.uint8))
        colors = cv2.resize(
            rng.integers(1, 9, (17, 17), np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
        )
        signal = np.where(broad > 80, np.minimum(colors, 3), 0)
    else:
        signal = project(ways, matrix, (w, h), rng)
    # Multi-scale textured paper, not an input image from the test corpus.
    paper = np.full((h, w), 110, np.float32)
    for step, sd in ((2, 32), (8, 30), (32, 36)):
        paper += cv2.resize(rng.normal(0, sd, (h // step, w // step)).astype(np.float32), (w, h))
    rgb = np.clip(paper[:, :, None] + rng.integers(-19, 20, (1, 1, 3)), 0, 255).astype(np.uint8)
    for color, tint in enumerate(((214, 53, 42), (246, 168, 61), (76, 198, 126)), 1):
        rgb[signal == color] = np.clip(tint + rng.integers(-14, 15, 3), 0, 255)
    pen = np.int32(
        [
            [0.09 * w, 0.59 * h],
            [0.48 * w, 0.12 * h],
            [0.89 * w, 0.22 * h],
            [0.81 * w, 0.73 * h],
            [0.28 * w, 0.83 * h],
        ]
    )
    cv2.polylines(rgb, [pen], True, (255, 255, 255), int(rng.integers(3, 11)), cv2.LINE_AA)
    for text in ("Gallery", "Park", "Old Town", "NORTH", "Bridge", "Central Library"):
        x, y = int(rng.uniform(0.1, 0.8) * w), int(rng.uniform(0.1, 0.95) * h)
        for width, value in ((4, 30), (1, 255)):
            cv2.putText(rgb, text, (x, y), 0, 0.54, (value,) * 3, width, cv2.LINE_AA)
    quality = int(rng.integers(48, 95))
    data = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    frame = cv2.imdecode(data, 1)[:, :, ::-1].copy()
    points = np.array([[(w - 1) / 2, (h - 1) / 2], [0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    inverse = cv2.invertAffineTransform(matrix)
    pixels = points @ inverse[:, :2].T + inverse[:, 2]
    origin = np.array(lonlat_to_mercator(*entry["center"]))
    expected = origin + (pixels - 1024) * [entry["resolution"], -entry["resolution"]]
    return frame, points, expected, span, quality


def cases(seed, count, *, vectors=False, cities=()):
    rng = np.random.default_rng(seed)
    for city, entry in atlas.entries().items():
        if cities and city not in cities:
            continue
        if vectors and not overpass_cache_file(tuple(entry["bbox"])).is_file():
            raise FileNotFoundError("Missing OSM source for " + city)
        ways = roads(entry) if vectors else None
        wrong = max(
            atlas.entries(), key=lambda c: abs(atlas.entries()[c]["center"][0] - entry["center"][0])
        )
        for i in range(count):
            frame, points, expected, span, quality = render(city, rng, i, ways=ways)
            h, w = frame.shape[:2]
            caption = (
                "Town hall " + city.replace(" ", "")
                if i % 2 and len(city.replace(" ", "")) >= 6
                else city
            )
            words = [OcrLabel(caption, w * 0.6, h * 0.3, 154, 24, 94)]
            for scenario, image, hint in (
                ("match", frame, None),
                ("mirror", cv2.flip(frame, 1), None),
                ("conflict", frame, wrong),
            ):
                start = time.perf_counter()
                answer = atlas.register_traffic(image, words, hint, (0, 0, w, h))
                row = {
                    "city": city,
                    "index": i,
                    "scenario": scenario,
                    "span": round(span),
                    "jpeg": quality,
                    "ms": round((time.perf_counter() - start) * 1000, 2),
                    "predicted": answer.transform.city if answer else None,
                }
                if answer:
                    actual = np.array(
                        [
                            lonlat_to_mercator(*pixel_to_lonlat(x, y, w, h, answer.transform))
                            for x, y in points
                        ]
                    )
                    errors = np.linalg.norm(expected - actual, axis=1)
                    row.update(
                        center_m=round(errors[0], 2),
                        worst_m=round(max(errors), 2),
                        span_fraction=round(max(errors) / (span * entry["resolution"]), 5),
                    )
                yield row


def report(rows):
    for kind in ("match", "mirror", "conflict"):
        group = [r for r in rows if r["scenario"] == kind]
        solved = [r for r in group if r["predicted"]]
        correct = [r for r in solved if r["city"] == r["predicted"] and r["span_fraction"] <= 0.02]
        print(
            kind,
            len(group),
            "accepted",
            len(solved),
            "correct",
            len(correct) if kind == "match" else len(group) - len(solved),
        )
        if correct and kind == "match":
            print(
                "Median and p95 worst corner error (Mercator m)",
                np.percentile([r["worst_m"] for r in correct], [50, 95]),
            )
    print("Median and p95 ms", np.percentile([r["ms"] for r in rows], [50, 95]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--per-city", type=int, default=6)
    parser.add_argument("--cities", nargs="+", choices=sorted(atlas.entries()))
    parser.add_argument("--vectors", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    with args.out.open("w") as output:
        for row in cases(args.seed, args.per_city, vectors=args.vectors, cities=args.cities):
            print(json.dumps(row), file=output, flush=True)
            rows.append(row)
    report(rows)


if __name__ == "__main__":
    main()
