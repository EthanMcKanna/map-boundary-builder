"""Measure extrapolation from isolated labels without segmenting or reading text.

The generator and locator share the same GeoNames data. This isolates the
geometry of a sparse fit. It cannot measure gazetteer quality. An exact label
is placed above or below the actual site, as in a map with unobserved pins.
The extra jitter test adds independent displacements in both directions.
The three controls must never be exported, even at low confidence.

Run with python -m tools.evaluate_sparse_labels --rounds 8 --out out/sparse.jsonl
Use --markers to exercise the symbol solver independently. It sees the
printed points as well as the labels. --corridors selects narrow layouts
and adds an exactly collinear negative control.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np
from shapely.geometry import box

from map_boundary_builder.alignment import match_places
from map_boundary_builder.evidence import within_support
from map_boundary_builder.georef_transform import lonlat_to_mercator, pixel_to_lonlat
from map_boundary_builder.records import OcrLabel
from map_boundary_builder.sites import joint_markers
from tools.evaluate_place_challenge import HEIGHT, WIDTH, scenes

CONTROLS = ("reflected", "shuffled", "scattered")
TARGET = box(WIDTH / 4, HEIGHT / 4, 3 * WIDTH / 4, 3 * HEIGHT / 4)


@cache
def _subsets(n, count):
    return np.array(list(combinations(range(n), count)))


def corridor(scene, count):
    """Pick the subset with minor-axis spread closest to 2% of the map."""
    *info, rows, seed = scene
    indexes = _subsets(len(rows), count)
    points = np.array([[x, y] for x, y, _ in rows])[indexes]
    points -= points.mean(axis=1, keepdims=True)
    variance = np.linalg.eigvalsh(points.transpose(0, 2, 1) @ points / count)
    score = np.abs(np.sqrt(np.maximum(0, variance[:, 0])) - 0.02 * HEIGHT)
    chosen = indexes[score.argmin()]
    return (*info, [rows[i] for i in chosen], seed)


def trial(scene, count, mode, *, markers=False):
    town, country, center, gain, rows, seed = scene
    rng = random.Random(seed + count)
    order = list(range(count))
    if mode == "shuffled":
        offset = rng.randrange(1, count)
        order = order[offset:] + order[:offset]
    labels = []
    frame = np.full((HEIGHT, WIDTH, 3), 235, np.uint8) if markers else None
    for i, (x, y, _) in enumerate(rows[:count]):
        text = rows[order[i]][2]
        if mode == "reflected":
            x = -x
        if mode == "jitter":
            x += rng.uniform(-18, 18)
            y += rng.uniform(-18, 18)
        if mode == "scattered":
            x, y = rng.uniform(-420, 420), rng.uniform(-320, 320)
        if mode == "collinear":
            y = 0.25 * x
        if markers:
            a, b = round(WIDTH / 2 + x), round(HEIGHT / 2 + y)
            frame[b - 2 : b + 3, a - 1 : a + 2] = 32
            frame[b - 1 : b + 2, a - 2 : a + 3] = 32
        y += rng.choice((-13, 13))
        labels.append(OcrLabel(text, WIDTH / 2 + x, HEIGHT / 2 + y, len(text) * 10, 19, 96))
    fit = joint_markers(frame, labels, None, 4) if markers else match_places(labels, WIDTH, HEIGHT)
    export = bool(fit and fit.automatic)
    limited = bool(fit and fit.result.supported_radius_px is not None)
    local = limited and within_support(fit.result, TARGET)
    error = local_error = None
    if export or local:

        def distance(x, y):
            predicted = complex(
                *lonlat_to_mercator(*pixel_to_lonlat(x, y, WIDTH, HEIGHT, fit.result.transform))
            )
            expected = center + gain * complex(x - WIDTH / 2, HEIGHT / 2 - y)
            return abs(predicted - expected) / abs(gain)

        if export:
            error = round(max(distance(x, y) for x in (0, WIDTH) for y in (0, HEIGHT)), 3)
        if local:
            local_error = round(max(distance(x, y) for x, y in TARGET.exterior.coords), 3)
    return {
        "town": town,
        "country": country,
        "seed": seed,
        "count": count,
        "mode": mode,
        "markers": markers,
        "export": export,
        "review": bool(fit and not export),
        "worst_px": error,
        "limited": limited,
        "target_worst_px": local_error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--rounds", type=int, default=1, help="Each round uses 150 city and 150 district layouts"
    )
    parser.add_argument("--seed", type=int, default=4920691)
    parser.add_argument("--markers", action="store_true")
    parser.add_argument("--corridors", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")

    groups = defaultdict(list)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w") as out:
        for i in range(args.rounds):
            for district in (True, False):
                for scene in scenes(args.seed + i * 938247, 150, neighborhoods=district):
                    for count in (4, 5, 6):
                        case = corridor(scene, count) if args.corridors else scene
                        controls = (*CONTROLS, "collinear") if args.corridors else CONTROLS
                        for mode in ("ordinary", "jitter", *controls):
                            row = trial(case, count, mode, markers=args.markers)
                            row["district"] = district
                            row["corridor"] = args.corridors
                            groups[count, mode].append(row)
                            print(json.dumps(row, ensure_ascii=False), file=out)
    for (count, mode), rows in groups.items():
        errors = [r["worst_px"] for r in rows if r["export"]]
        targets = [r["target_worst_px"] for r in rows if r["target_worst_px"] is not None]
        print(
            count,
            mode,
            "exports",
            len(errors),
            "/",
            len(rows),
            "review",
            sum(r["review"] for r in rows),
            "worst corner px p50/p95/max",
            np.round(np.percentile(errors, [50, 95, 100]), 1) if errors else "-",
            "over 55px",
            sum(e > 55 for e in errors),
            "limited",
            sum(r["limited"] for r in rows),
            "additional central targets",
            len(targets),
            "over 55px",
            sum(e > 55 for e in targets),
        )


if __name__ == "__main__":
    main()
