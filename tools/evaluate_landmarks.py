"""Stress-test marker association separately from OCR and zone extraction.

Use real town/landmark sets with a known random transform, inaccurate dots,
inconsistent markers and negative controls. Labels stand in for OCR output.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace

import cv2
import numpy as np

from map_boundary_builder import civic
from map_boundary_builder.georef_transform import lonlat_to_mercator
from map_boundary_builder.ocr import OcrLabel


def towns():
    for town, rows in civic._index().items():
        if len(town) < 4:
            continue
        by_state = defaultdict(dict)
        for row in rows:
            state, kind, title, lon, lat = row.split("\t")
            if kind == "S" and (not civic._SCHOOL.search(title) or len(civic._SCHOOL.sub("", title)) < 4):
                continue
            by_state[state][title] = complex(*lonlat_to_mercator(float(lon), float(lat)))
        for state, places in by_state.items():
            if len(places) >= 7:
                yield town, state, places


def examples(count, seed):
    rng = np.random.default_rng(seed)
    sample = list(towns())
    rng.shuffle(sample)
    for town, state, places in sample:
        names = list(places)
        rng.shuffle(names)
        names = names[:9]
        coords = np.array([places[n] for n in names])
        k = np.ptp(coords.real) + np.ptp(coords.imag)
        k = max(1., k / 680) * np.exp(1j*rng.uniform(-.6, .6))
        origin = coords.mean() - (460-460j)*k
        pixel = (coords-origin)/k
        pixel += rng.normal(size=len(pixel))*2 + 1j*rng.normal(size=len(pixel))*2
        pixel[0] += 100 + 90j
        image = np.full((920, 920, 3), 249, np.uint8)
        labels = [OcrLabel(town, 147, 48, 84, 16, 95.)]
        cv2.rectangle(image, (88, 43), (98, 53), (23, 105, 172), -1)
        for name, point in zip(names, pixel):
            x, y = round(point.real), -round(point.imag)
            if not 8 < x < 912 or not 8 < y < 912:
                continue
            cv2.rectangle(image, (x-5, y-5), (x+5, y+5), (23, 105, 172), -1)
            width = min(154, len(name)*6)
            labels.append(OcrLabel(name, x+width/2+9, y, width, 14, 98.))
        if len(labels) < 7:
            continue
        yield town, state, image, tuple(labels), origin, k
        count -= 1
        if count <= 0:
            return


def evaluate(count, seed, *, hide_town=False):
    from map_boundary_builder import sites

    passed = wrong = negative_matches = total = 0
    errors = []
    for town, state, rgb, labels, origin, k in examples(count, seed):
        total += 1
        if hide_town:
            labels = labels[1:]
        result = sites.locate(rgb, labels, None, 3)
        if result and result.automatic:
            t = result.result.transform
            position = complex(*lonlat_to_mercator(t.lon, t.lat))
            factor = t.meters_per_pixel * np.exp(1j*t.rotation_radians)
            error = max(abs(position-origin + (factor-k)*p) for p in (0, 920, -920j, 920-920j))/abs(k)
            errors.append(error)
            if error < 24 and t.city.lower() == town:
                passed += 1
            else:
                wrong += 1
                print("wrong", town, state, round(error, 1))
        # All names and symbols are present but the layout is mirrored.
        flipped = tuple(replace(label, x=919-label.x) for label in labels)
        other = sites.locate(rgb[:, ::-1].copy(), flipped, None, 3)
        negative_matches += bool(other and other.automatic)
    print(f"{passed}/{total} within 24px at all corners, {wrong} wrong placements, "
          f"{negative_matches}/{total} accepted mirrors")
    if errors:
        print("median / p95 max corner error in pixels", np.percentile(errors, (50, 95)).round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=180)
    parser.add_argument("--seed", type=int, default=89041)
    parser.add_argument("--hide-town", action="store_true", help="Withhold the central town label.")
    args = parser.parse_args()
    evaluate(args.count, args.seed, hide_town=args.hide_town)
