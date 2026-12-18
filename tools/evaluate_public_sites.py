"""Can a world landmark index recognize layouts from a different data source?

Use only names and locations in the regional OSM extracts. Choose points by
their captions, without checking availability or accuracy in GeoNames. The
test supplies perfect text with positional noise to isolate association and
registration. It deliberately disables the regional OSM matcher itself.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from map_boundary_builder.georef_transform import lonlat_to_mercator, pixel_to_lonlat
from map_boundary_builder.records import OcrLabel
from map_boundary_builder.sites import public_fit

WIDTH, HEIGHT = 960, 720
TERMS = re.compile(
    r"\b(?:parks?|library|preserve|reserve|gardens?|squares?|airport|hospital|college|universit\w+|"
    r"museum|theatre|theater|stadium|mall|commons|station|plaza|zoo|medical cent\w+|shopping cent\w+|"
    r"clinic|memorial|arena|parc|estacion|gare|railway|biblioth\w+|mus\w?eum|musée|hôpital)\b",
    re.IGNORECASE,
)


def catalogs(folder):
    for item in sorted(
        json.loads(Path(__file__).with_name("landmark_sources.json").read_text()),
        key=lambda entry: entry["name"],
    ):
        if "query" in item:
            continue
        rows = []
        with gzip.open(folder / (item["name"] + ".gz"), "rt") as stream:
            for row in stream:
                text, x, y = row.rstrip().split("\t")
                if 6 <= len(text) <= 36 and TERMS.search(text):
                    rows.append((text, complex(*lonlat_to_mercator(int(x) * 1e-5, int(y) * 1e-5))))
        if len(rows) >= 20:
            yield item["name"], rows


def layouts(catalog, seed, rounds, count, jitter):
    rng = np.random.default_rng(seed)
    for name, rows in catalog:
        world = np.array([point for _, point in rows])
        for _ in range(rounds):
            center = world[rng.integers(len(world))]
            gain = rng.uniform(14, 39) * np.exp(1j * rng.uniform(-0.27, 0.27))
            local = (world - center) / gain
            nearby = np.flatnonzero(
                (np.abs(local.real) < WIDTH * 0.435) & (np.abs(local.imag) < HEIGHT * 0.435)
            )
            if len(nearby) < count:
                continue
            points = []
            for j in rng.permutation(nearby):
                text = rows[j][0]
                if any(abs(local[j] - p) < 50 or t == text for p, t in points):
                    continue
                points.append((local[j], text))
                if len(points) == count:
                    break
            if len(points) < count:
                continue
            labels = [
                OcrLabel(
                    text,
                    p.real + rng.normal() * jitter + WIDTH / 2,
                    -p.imag + rng.normal() * jitter + HEIGHT / 2,
                    len(text) * 11,
                    22,
                    98,
                )
                for p, text in points
            ]
            yield name, center, gain, labels


def evaluate(name, center, gain, labels):
    blank = np.full((HEIGHT, WIDTH, 3), 232, np.uint8)
    reflected = [replace(l, x=WIDTH - l.x) for l in labels]
    shuffled = [replace(l, text=labels[(j + 2) % len(labels)].text) for j, l in enumerate(labels)]
    for kind, observations in (("ordinary", labels), ("reflected", reflected), ("shuffled", shuffled)):
        fit = public_fit(blank, observations)
        automatic = bool(fit and fit.automatic)
        disposition = "automatic" if automatic else "review" if fit else "abstain"
        error = None
        if automatic and kind == "ordinary":
            pose = fit.result.transform
            errors = []
            for x in (0, WIDTH):
                for y in (0, HEIGHT):
                    lon, lat = pixel_to_lonlat(x, y, WIDTH, HEIGHT, pose)
                    expected = center + gain * complex(x - WIDTH / 2, HEIGHT / 2 - y)
                    errors.append(abs(complex(*lonlat_to_mercator(lon, lat)) - expected) / abs(gain))
            error = round(max(errors), 2)
        yield {
            "region": name,
            "count": len(labels),
            "kind": kind,
            "status": disposition,
            "controls": len(fit.result.control_points) if fit else 0,
            "worst_px": error,
            "wrong": bool(automatic and (kind != "ordinary" or error > 0.05 * WIDTH)),
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sources", type=Path, required=True)
    cli.add_argument("--per-region", type=int, default=9)
    cli.add_argument("--seed", type=int, default=91673)
    cli.add_argument("--jitter", type=float, default=5.0)
    cli.add_argument("--labels", nargs="+", type=int, default=[14, 24, 36])
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    data = list(catalogs(args.sources))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w") as stream:
        for count in args.labels:
            rows = []
            for layout in layouts(data, args.seed, args.per_region, count, args.jitter):
                for row in evaluate(*layout):
                    print(json.dumps(row), file=stream)
                    rows.append(row)
            if not rows:
                raise ValueError("No eligible OSM layouts")
            errors = [r["worst_px"] for r in rows if r["worst_px"] is not None]
            print(
                count,
                "labels",
                dict(Counter((r["kind"], r["status"]) for r in rows)),
                "wrong",
                sum(r["wrong"] for r in rows),
                "worst corner p50/p95",
                np.round(np.percentile(errors, [50, 95]), 2) if errors else "n/a",
                flush=True,
            )


if __name__ == "__main__":
    main()
