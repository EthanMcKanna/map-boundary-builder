"""Isolate placement errors from visual recognition on sparse maps.

Names and reference locations come from evaluate_place_challenge. Feed the
solver readable captions and generate symbols independently of it. Adverse
layouts preserve the names but break the geometry. On deliberately displaced
controls a solver may decline, but every export still has to meet the same
corner-error bound. No OCR or external services are used.
"""

from __future__ import annotations

import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import box

from map_boundary_builder import alignment, pipeline, sites
from map_boundary_builder.evidence import within_support
from map_boundary_builder.georef_transform import mercator_to_lonlat
from map_boundary_builder.records import OcrLabel
from tools.evaluate_place_challenge import HEIGHT, WIDTH, corner_error, mixed_scenes

KINDS = ("pin", "joined", "center", "offset")
MODES = ("ordinary", "reflected", "shuffled", "scattered", "collinear", "jitter")
REGION = box(92, 134, 801, 617)


def layout(rows, seed, kind, mode):
    rng = random.Random(seed)
    offset = rng.randrange(1, len(rows)) if mode == "shuffled" else 0
    labels = []
    frame = np.full((HEIGHT, WIDTH, 3), 235, np.uint8)
    for i, (x, y, _) in enumerate(rows):
        text = rows[(i + offset) % len(rows)][2]
        if mode == "reflected":
            x = -x
        elif mode == "jitter":
            x += rng.uniform(-18, 18)
            y += rng.uniform(-18, 18)
        elif mode == "scattered":
            x, y = rng.uniform(-420, 420), rng.uniform(-320, 320)
        elif mode == "collinear":
            y = 0.25 * x
        if kind in ("pin", "joined"):
            a, b = round(WIDTH / 2 + x), round(HEIGHT / 2 + y)
            frame[b - 2 : b + 3, a - 1 : a + 2] = 32
            frame[b - 1 : b + 2, a - 2 : a + 3] = 32
            if kind == "joined" and i % 2:
                phi = rng.uniform(-np.pi, np.pi)
                tip = round(a + 14 * np.cos(phi)), round(b + 14 * np.sin(phi))
                cv2.line(frame, (a, b), tip, (32,) * 3, 2)
            y += rng.choice((-13, 13))
        elif kind == "center":
            x += rng.uniform(-1.2, 1.2)
            y += rng.uniform(-4, 4)
        else:
            x += rng.uniform(-2, 2)
            y += rng.choice((-1, 1)) * rng.uniform(10, 16)
        labels.append(OcrLabel(text, WIDTH / 2 + x, HEIGHT / 2 + y, len(text) * 10, 19, 96))
    return frame, labels


def evaluate(scene, kind, mode, *, decision=False):
    town, country, center, gain, rows, seed = scene
    frame, labels = layout(rows, seed, kind, mode)
    if decision:
        # Exercise the real choice between a town-only solution and a
        # facility with the same name, including the three-control shortcut.
        # Skip reader and street inference. No street pixels are rendered.
        search = pipeline._PlacementSearch(
            None,
            frame,
            None,
            labels,
            None,
            pipeline.PipelineOptions(),
            {"timings": {}, "ocr_mode": "normal"},
            False,
        )
        search._places()
        if not search.prior or not search.prior.automatic:
            search._recover_sites(labels)
        fit = search.prior
    else:
        match = sites.joint_markers if kind in ("pin", "joined") else sites.public_fit
        fit = match(frame, labels, None, 4, recovering=True)
    row = score(fit, town, country, center, gain, seed, kind, mode)
    return dict(row, decision=decision, source=fit.result.transform.source if fit else None)


def score(fit, town, country, center, gain, seed, kind, mode):
    exported = bool(
        fit
        and (
            fit.automatic
            or (fit.result.supported_radius_px is not None and within_support(fit.result, REGION))
        )
    )
    error = corner_error(fit.result.transform, center, gain, WIDTH, HEIGHT) if exported else None
    wrong = exported and (mode not in ("ordinary", "jitter") or error > 0.05 * WIDTH)
    return {
        "seed": seed,
        "town": town,
        "country": country,
        "mode": mode,
        "kind": kind,
        "export": exported,
        "wrong": wrong,
        "worst_px": None if error is None else round(error, 3),
        "passed": not wrong and (mode != "ordinary" or exported),
    }


def displaced_trials(scenes, seed, count):
    """Stress just the projection with known identities and perturbed locations.

    Bypass the dictionary, OCR and dot detector. All labels are correct.
    Displace each independently by up to 18 px per axis, in addition to its
    typographic offset. A small residual alone cannot certify a projection
    if the displacements happen to describe another consistent camera.
    """
    rng = random.Random(seed)
    catalog = []
    for town, country, center, gain, rows, sample in scenes:
        places = []
        for i, (x, y, name) in enumerate(rows):
            z = center + gain * complex(x, -y)
            lon, lat = mercator_to_lonlat(z.real, z.imag)
            places.append((i, name, x, y, lon, lat, rng.uniform(0.88, 0.99)))
        catalog.append((town, country, center, gain, sample, places))
    for kind in ("center", "offset"):
        for trial in range(count):
            town, country, center, gain, sample, places = rng.choice(catalog)
            matched = []
            for i, name, x, y, lon, lat, weight in places:
                u = x + rng.uniform(-18, 18)
                v = y + rng.uniform(-18, 18)
                if kind == "center":
                    u += rng.uniform(-1.2, 1.2)
                    v += rng.uniform(-4, 4)
                else:
                    u += rng.uniform(-2, 2)
                    v += rng.choice((-1, 1)) * rng.uniform(10, 16)
                label = OcrLabel(name, WIDTH / 2 + u, HEIGHT / 2 + v, len(name) * 10, 19, 96)
                category = "landmark" if i < 2 else "town"
                matched.append(
                    alignment.Association(i, label, name, lon, lat, category, weight, True)
                )
            fit = alignment.match_places([], WIDTH, HEIGHT, town, 4, extra=matched, recovering=True)
            result = score(fit, town, country, center, gain, sample, kind, "jitter")
            yield dict(result, trial=trial, trial_seed=seed)


def scattered_trials(scenes, seed, repeats):
    """Present real neighbouring names at independent, unrelated locations.

    This exercises only the first, fast town lookup, including its check
    for contradictory public landmarks. None of these layouts has a map
    projection. A review-only guess does not constitute a false export.
    """
    rng = random.Random(seed)
    for town, country, center, gain, rows, sample in scenes:
        for trial in range(repeats):
            labels = [
                OcrLabel(
                    name,
                    rng.uniform(45, WIDTH - 45),
                    rng.uniform(55, HEIGHT - 55),
                    10 * len(name),
                    19,
                    96,
                )
                for _, _, name in rows
            ]
            fit = alignment.match_places(labels, WIDTH, HEIGHT)
            fit = sites.check_namesakes(fit, labels, WIDTH, HEIGHT)
            result = score(fit, town, country, center, gain, sample, "towns", "scattered")
            yield dict(result, trial=trial, trial_seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed-sites", required=True, type=Path, help="GeoNames allCountries.zip")
    parser.add_argument("--seed", type=int, default=617390818)
    parser.add_argument("--count", type=int, default=198)
    parser.add_argument("--kinds", choices=KINDS, nargs="+", default=KINDS)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument(
        "--decision",
        action="store_true",
        help="Compare town and landmark placements in pipeline order",
    )
    parser.add_argument(
        "--projection-trials",
        type=int,
        default=0,
        help="Additional jitter trials per text layout with known identities",
    )
    parser.add_argument("--projection-seed", type=int, default=723605435)
    parser.add_argument(
        "--scatter-repeats",
        type=int,
        default=0,
        help="Additional randomized negative trials for the initial town lookup, per scene",
    )
    parser.add_argument("--scatter-seed", type=int, default=21754338)
    parser.add_argument("--out", type=Path, help="Optional detailed JSON Lines report")
    args = parser.parse_args()
    if args.count < 1 or args.projection_trials < 0 or args.scatter_repeats < 0:
        parser.error("--count must be positive and trial counts must be nonnegative")
    scenes = list(mixed_scenes(args.seed, args.count, args.mixed_sites))
    failures = 0
    with args.out.open("w") if args.out else nullcontext() as out:
        for kind in args.kinds:
            for mode in args.modes:
                results = [evaluate(s, kind, mode, decision=args.decision) for s in scenes]
                if out:
                    for row in results:
                        print(json.dumps(row, ensure_ascii=False), file=out)
                wrong = sum(r["wrong"] for r in results)
                failures += wrong
                print(
                    kind,
                    mode,
                    "exports",
                    sum(r["export"] for r in results),
                    "/",
                    len(results),
                    "wrong",
                    wrong,
                    "worst px",
                    max((r["worst_px"] for r in results if r["export"]), default=None),
                    flush=True,
                )
        if args.projection_trials:
            exports = wrong = 0
            for row in displaced_trials(scenes, args.projection_seed, args.projection_trials):
                exports += row["export"]
                wrong += row["wrong"]
                if out:
                    print(json.dumps(row, ensure_ascii=False), file=out)
            failures += wrong
            print(
                "Projection only, exports", exports, "/", 2 * args.projection_trials, "wrong", wrong
            )
        if args.scatter_repeats:
            wrong = 0
            for row in scattered_trials(scenes, args.scatter_seed, args.scatter_repeats):
                wrong += row["wrong"]
                if out:
                    print(json.dumps(row, ensure_ascii=False), file=out)
            failures += wrong
            print(
                "Scattered town placements", wrong, "wrong in", len(scenes) * args.scatter_repeats
            )
    if failures:
        raise SystemExit(f"{failures} unsafe exports")


if __name__ == "__main__":
    main()
