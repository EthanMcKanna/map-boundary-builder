"""Stress-test matching with known transforms and held-out layouts.

This isolates association from OCR. Reference positions are sampled from
the source extracts, so this cannot measure errors in OpenStreetMap itself.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

from map_boundary_builder.georef_transform import lonlat_to_mercator
from map_boundary_builder.sites import locate
from map_boundary_builder.ocr import OcrLabel


def catalogs(folder):
    for item in json.loads(Path(__file__).with_name("landmark_sources.json").read_text()):
        if "query" in item:
            continue
        cells = defaultdict(dict)
        with gzip.open(folder / (item["name"] + ".gz"), "rt") as stream:
            for row in stream:
                name, x, y = row.split("\t")
                if 5 <= len(name) <= 32 and name.isascii():
                    point = complex(*lonlat_to_mercator(int(x) / 1e5, int(y) / 1e5))
                    cells[int(point.real // 5000), int(point.imag // 5000)][name] = point
        yield item["region"], [v for v in cells.values() if len(v) >= 12]


def evaluate(folder, count, seed):
    rng = np.random.default_rng(seed)
    stats = Counter()
    errors = []
    for region, areas in catalogs(folder):
        if not areas:
            continue
        for _ in range(count):
            sites = areas[rng.integers(len(areas))]
            names = list(rng.choice(list(sites), size=10, replace=False))
            positions = np.array([sites[k] for k in names])
            k = 9 * np.exp(1j * rng.uniform(-0.30, 0.30))
            origin = positions.mean() - (460 - 460j) * k
            pixels = (positions - origin) / k
            pixels += rng.normal(size=10) * 2 + 1j * rng.normal(size=10) * 2
            pixels[0] += 125 - 95j
            image = np.full((920, 920, 3), 251, np.uint8)
            labels = []
            for name, pixel in zip(names, pixels):
                x, y = round(pixel.real), -round(pixel.imag)
                if not (12 < x < 908 and 12 < y < 908):
                    continue
                cv2.rectangle(image, (x - 6, y - 6), (x + 6, y + 6), (15, 91, 170), -1)
                width = min(156, len(name) * 6)
                dx = width / 2 + 10 if x < 630 else -width / 2 - 10
                labels.append(OcrLabel(name, x + dx, y, width, 14, 95.0))
            stats["layouts"] += 1
            result = locate(image, labels, None, 3)
            if result and result.automatic:
                t = result.result.transform
                offset = complex(*lonlat_to_mercator(t.lon, t.lat))
                gain = t.meters_per_pixel * np.exp(1j * t.rotation_radians)
                error = max(abs(offset - origin + (gain - k) * z) / abs(k) for z in (0, 920, -920j, 920 - 920j))
                errors.append(error)
                stats["good" if error < 24 else "wrong"] += 1
                if error >= 24:
                    print(
                        "wrong",
                        region,
                        stats["layouts"],
                        round(error, 1),
                        t.city,
                        len(result.result.control_points),
                    )
            else:
                stats["review" if result else "abstain"] += 1
            # Remove all genuine spatial correspondence by reflecting in x.
            flipped = [replace(l, x=919 - l.x) for l in labels]
            other = locate(image[:, ::-1].copy(), flipped, None, 3)
            if other:
                stats["mirrored_auto" if other.automatic else "mirrored_review"] += 1
    print(dict(stats))
    if errors:
        print("Corner error median/p95 in pixels", np.percentile(errors, [50, 95]).round(2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--sources", type=Path, required=True)
    cli.add_argument("--per-region", type=int, default=25)
    cli.add_argument("--seed", type=int, default=73451)
    args = cli.parse_args()
    evaluate(args.sources, args.per_region, args.seed)
