"""Keep whole maps intact and find those same maps inside phone cards.

The ground truth comes from composing the screen. Neither OCR nor the
region solver gets to tell the cropper what the test expected.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _boundary_native as native
import cv2
import numpy as np

from tools.evaluate_label_topology import ACCENTS, WORDS, _paper


def pair(seed):
    rng = np.random.default_rng(seed)
    w = int(rng.choice([180, 240, 305, 390, 480, 610]))
    h = round(w * rng.uniform(1.31, 1.83))
    dark = bool(rng.integers(2))
    land = _paper(rng, w, h, dark)
    color = (219, 222, 225) if dark else (45, 51, 55)
    count = int(rng.integers(1, 6))
    # Some district edges look like the border of a card. A large area
    # of empty land or a road at the top can act like an app toolbar.
    y = rng.uniform(0.04, 0.21)
    gap = rng.uniform(0.05, 0.19)
    for paint in rng.permutation(ACCENTS)[:count]:
        top = y
        y += 0.72 / count
        coords = np.float32([(gap, top), (1 - gap, top), (1 - gap, y), (gap, y)])
        if rng.random() < 0.62:
            coords += rng.uniform(-0.04, 0.04, coords.shape)
        pts = np.int32(coords * (w, h))
        mask = cv2.fillPoly(np.zeros((h, w), np.uint8), [pts], 1)
        alpha = rng.uniform(0.28, 0.76)
        pixels = mask != 0
        land[pixels] = land[pixels] * (1 - alpha) + alpha * paint
    for text in rng.choice(WORDS, 8):
        x, y0 = rng.integers([w // 16, h // 16], [13 * w // 16, 15 * h // 16])
        cv2.putText(land, text, (x, y0), 0, w / 985, color, 1, cv2.LINE_AA)
    margin = round(rng.uniform(0.032, 0.12) * w)
    top = round(w * rng.uniform(0.16, 0.41))
    height = max(round(2.03 * (w + 2 * margin)), top + h + round(w * 0.36))
    width = w + 2 * margin
    bg = int(rng.choice((23, 38, 222, 226, 255)))
    text = (244, 244, 244) if bg < 100 else (43, 43, 43)
    card = np.full((height, width, 3), bg, np.uint8)
    card[top : top + h, margin : margin + w] = land
    cv2.putText(card, "Service area", (margin, top // 2), 0, w / 730, text, 1, cv2.LINE_AA)
    y0 = top + h + round(0.13 * w)
    cv2.rectangle(card, (margin, y0), (margin + w, y0 + round(0.13 * w)), (56, 126, 241), -1)
    cv2.putText(
        card,
        "Next",
        (round(0.46 * width), y0 + round(0.08 * w)),
        0,
        w / 900,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.line(card, (width // 3, height - 12), (2 * width // 3, height - 12), text, 3)
    quality = int(rng.choice([0, 45, 62, 79, 88]))
    for image, box in [(land, (0, 0, w, h)), (card, (margin, top, margin + w, top + h))]:
        if quality:
            stream = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
            image = cv2.cvtColor(cv2.imdecode(stream, 1), cv2.COLOR_BGR2RGB)
        yield image, box, quality


def _measure(seed, image, expected, quality, *, road=False):
    window = native.window(image)
    h, w = image.shape[:2]
    inset = expected[0] != 0
    error = max(abs(a - b) for a, b in zip(expected, window))
    cut = max(0, *[(a - b) * d for a, b, d in zip(window, expected, (1, 1, -1, -1))])
    # Tolerate only ringing at the edge of an actual inset. A full
    # map is a strict negative for cropping.
    limit = max(3, w * 0.01 if road else round(w * 0.01)) if inset else 0
    return {
        "seed": seed,
        "inset": inset,
        "quality": quality,
        "size": [w, h],
        "window": window,
        "expected": expected,
        "max_error": error,
        "cut": cut,
        "passed": error <= limit,
    }


def evaluate(seed):
    for image, expected, quality in pair(seed):
        yield _measure(seed, image, expected, quality)


def road_card(city, seed, style):
    from tools.evaluate_map_challenge import render

    stream, _, _, _, scene = render(city, seed, style, 3, card=True)
    image = cv2.cvtColor(cv2.imdecode(stream, 1), cv2.COLOR_BGR2RGB)
    row = _measure(seed, image, scene["content_box"], scene["quality"], road=True)
    return dict(row, city=city, style=style)


def _road_maps(seeds):
    from tools.evaluate_map_challenge import STYLES, road_match

    resolution, entries = road_match._metadata()
    for source in seeds:
        for city, entry in entries.items():
            if entry.get("resolution", resolution) != resolution:
                continue
            for style in STYLES:
                key = [source, 0, *city.encode(), 0, *style.encode()]
                seed = int(np.random.SeedSequence(key).generate_state(1)[0])
                yield road_card(city, seed, style)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=192563739)
    parser.add_argument("--count", type=int, default=640)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--roads",
        nargs="+",
        type=int,
        metavar="SEED",
        help="Test all offline street atlas styles for each seed instead of random pairs",
    )
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Use at least one pair")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    passed = [0, 0]
    with args.out.open("w") as stream:
        if args.roads:
            total = count = 0
            for row in _road_maps(args.roads):
                count += row["passed"]
                total += 1
                print(json.dumps(row), file=stream, flush=True)
            if not total:
                parser.error("No street atlas maps were available")
            print("Street map cards", count, "/", total)
            return
        for seed in rng.integers(2**31, size=args.count):
            for row in evaluate(int(seed)):
                passed[row["inset"]] += row["passed"]
                print(json.dumps(row), file=stream, flush=True)
    print("Whole maps", passed[0], "/", args.count)
    print("Phone cards", passed[1], "/", args.count)


if __name__ == "__main__":
    main()
