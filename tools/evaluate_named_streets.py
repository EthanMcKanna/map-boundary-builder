"""Evaluate registration of street captions against strokes of known geometry.

The renderer uses full-resolution OpenStreetMap ways. Registration sees only
the simplified line index from the same extracts, and label observations with
synthetic offsets. This isolates geometric errors, not OCR or data coverage.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from map_boundary_builder import diagrams
from map_boundary_builder.georef_transform import lonlat_to_mercator, pixel_to_lonlat
from map_boundary_builder.landmarks import street_key
from map_boundary_builder.records import OcrLabel
from tools.build_street_names import _ways


def network(source, extracts):
    streets = defaultdict(list)
    for way in _ways(source, extracts):
        name = way.get("tags", {}).get("name", "")
        if street_key(name) and len(way.get("geometry", ())) >= 2:
            streets[name].append([complex(*lonlat_to_mercator(p["lon"], p["lat"])) for p in way["geometry"]])
    coords = []
    ids = []
    for i, lines in enumerate(streets.values()):
        for path in lines:
            coords.extend(itertools.pairwise(path))
            ids.extend([i] * (len(path) - 1))
    return list(streets), np.array(coords), np.array(ids)


def scene(data, rng, index):
    names, edges, ids = data
    w, h = 786, 632
    scale = rng.uniform(10, 26)
    center = edges[rng.integers(0, len(edges)), 0]
    angle = np.radians(rng.uniform(-5, 5))
    factor = scale * np.exp(1j * angle)
    px = (edges - center) / factor
    screen = np.stack((w / 2 + px.real, h / 2 - px.imag), axis=-1)
    valid = np.all((screen >= (6, 6)) & (screen < (w - 6, h - 6)), axis=(1, 2))
    screen = screen[valid]
    visible = ids[valid]
    lengths = np.linalg.norm(screen[:, 1] - screen[:, 0], axis=1)
    span = np.bincount(visible, weights=lengths, minlength=len(names))
    candidates = np.flatnonzero(span > 120)
    if len(candidates) < 12:
        return None
    paper = index % 2 == 0
    bg = (238, 239, 236) if paper else (21, 32, 48)
    image = np.full((h, w, 3), bg, np.uint8)
    cv2.fillConvexPoly(
        image,
        np.array([(90, 260), (280, 90), (690, 106), (662, 528), (136, 512)], np.int32),
        (241, 211, 140) if paper else (50, 68, 102),
    )
    labels = []
    paths = []
    # Draw a subset of the network, leaving clutter without captions.
    for k in rng.choice(candidates, min(40, len(candidates)), replace=False):
        way = screen[visible == k]
        paths.extend(way)
        if len(labels) >= 13:
            continue
        options = (way[:, 0] + way[:, 1]) / 2
        options = options[
            (options[:, 0] > 36) & (options[:, 0] < w - 36) & (options[:, 1] > 24) & (options[:, 1] < h - 24)
        ]
        if not len(options):
            continue
        points = options[rng.integers(len(options), size=8)]
        if labels:
            previous = np.array([[l.x, l.y] for l in labels])
            distance = np.linalg.norm(points[:, None, :] - previous[None, :, :], axis=-1).min(1)
            if distance.max() < 48:
                continue
            x, y = points[distance.argmax()]
        else:
            x, y = points[0]
        x, y = np.rint((x, y) + rng.uniform(-10, 10, 2))
        labels.append(OcrLabel(names[k], x, y, len(names[k]) * 5, 13, 98))
    if len(labels) < 8:
        return None
    color = (194, 197, 201) if paper else (104, 111, 123)
    cv2.polylines(image, np.rint(paths).astype(np.int32), False, color, int(rng.integers(1, 4)), cv2.LINE_AA)
    for label in labels:
        origin = (round(label.x - 0.5 * label.width), round(label.y + 4))
        cv2.putText(image, label.text, origin, 0, 0.36, (77,) * 3 if paper else (159,) * 3, 1, cv2.LINE_AA)
    if index % 3:
        encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])[1]
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return image, labels, center, factor


def score(image, labels, center, factor, mode):
    h, w = image.shape[:2]
    if mode in ("mirror", "reflected"):
        image = image[:, ::-1].copy()
        if mode == "reflected":
            labels = [replace(l, x=w - 1 - l.x) for l in labels]
    if mode == "shuffle":
        labels = [replace(label, text=other.text) for label, other in zip(labels, labels[1:] + labels[:1])]
    if mode == "stretch":
        image = cv2.warpAffine(image, np.array([[1.24, 0, -0.12 * w], [0, 0.86, 0.07 * h]]), (w, h))
        labels = [replace(l, x=1.24 * l.x - 0.12 * w, y=0.86 * l.y + 0.07 * h) for l in labels]
    start = perf_counter()
    fit = diagrams.align(image, labels)
    row = {"mode": mode, "ms": (perf_counter() - start) * 1000, "automatic": bool(fit and fit.automatic)}
    if fit:
        t = fit.result.transform
        worst = 0
        for x in (0, w):
            for y in (0, h):
                actual = complex(*lonlat_to_mercator(*pixel_to_lonlat(x, y, w, h, t)))
                expected = center + factor * complex(x - w / 2, h / 2 - y)
                worst = max(worst, abs(actual - expected))
        row.update(
            center_error_m=abs(center - complex(*lonlat_to_mercator(t.lon, t.lat))),
            corner_error_m=worst,
            corner_error_px=worst / abs(factor),
            streets=fit.result.road_match.tie_points,
        )
    return row


def benchmark(extracts, seed, count, only=None):
    for source in json.loads(Path(__file__).with_name("street_sources.json").read_text()):
        if only and source["city"] not in only:
            continue
        rng = np.random.default_rng(seed + int.from_bytes(source["city"].encode(), "little"))
        roads = network(source, extracts)
        done = 0
        for index in range(5 * count):
            layout = scene(roads, rng, index)
            if layout is None:
                continue
            for mode in ("original", "mirror", "reflected", "shuffle", "stretch"):
                yield dict(city=source["city"], index=index, **score(*layout, mode))
            done += 1
            if done >= count:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extracts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", action="append")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=811693)
    args = parser.parse_args()
    rows = []
    with args.out.open("w") as out:
        for row in benchmark(args.extracts, args.seed, args.count, args.only):
            print(json.dumps(row), file=out, flush=True)
            rows.append(row)
    print(Counter((r["mode"], r["automatic"]) for r in rows))
    for mode in ("original", "mirror", "reflected", "shuffle", "stretch"):
        accepted = [row for row in rows if row["mode"] == mode and row["automatic"]]
        if accepted:
            print(
                mode,
                "worst corner px p50/p95/max",
                np.percentile([r["corner_error_px"] for r in accepted], [50, 95, 100]),
            )
