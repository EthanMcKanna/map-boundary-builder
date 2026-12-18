"""Check map placement against approximate hand-marked intersections.

The marks never enter inference. OpenStreetMap also supplies the road layers,
so these check image registration, not the accuracy of OpenStreetMap itself.
Use with the raw output of tools.evaluate_transit_placement and its --pairs
directory, pass the original --grand-rapids and --san-francisco images,
or specify --real-screenshots to include Las Vegas, Tampa and Orlando.
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from map_boundary_builder.georef_transform import lonlat_to_mercator, pixel_to_lonlat
from map_boundary_builder.pipeline import PipelineOptions, run_pipeline
from map_boundary_builder.real_benchmark import resolve_image_path
from tools.build_street_names import _ways

MARKS = Path(__file__).resolve().parents[1] / "benchmarks" / "junctions.csv"
SCREENSHOTS = {
    "vegas": ("zoox-las-vegas-service-area", (622, 584)),
    "tampa": ("tampa-tesla-sparse-labels", (1048, 988)),
    "orlando": ("orlando-tesla-sparse-labels", (1100, 994)),
}


def junctions(region, extracts):
    sources = json.loads(Path(__file__).with_name("street_sources.json").read_text())
    source = next(s for s in sources if s["city"] == region)
    names = defaultdict(set)
    for way in _ways(source, extracts):
        street = way.get("tags", {}).get("name")
        if street:
            for point in way["geometry"]:
                names[point["lon"], point["lat"]].add(street)
    return [(a, b, xy) for xy, streets in names.items() for a, b in combinations(sorted(streets), 2)]


def references(panels, extracts):
    marks = defaultdict(list)
    with MARKS.open() as f:
        for row in csv.DictReader(f):
            if row["panel"] in panels:
                marks[row["region"]].append(row)
    result = defaultdict(list)
    for region, rows in marks.items():
        pairs = junctions(region, extracts)
        for row in rows:
            a, b = [
                re.compile(r"\b" + re.escape(row[k]) + r"\b", re.IGNORECASE).search
                for k in ("street", "cross")
            ]
            nodes = [xy for u, v, xy in pairs if (a(u) and b(v)) or (a(v) and b(u))]
            # Average divided carriageways. Discard ambiguous pairs during
            # annotation and fail loudly if the source data have changed.
            if not nodes or np.ptp(nodes, axis=0).max() > 0.0022:
                raise ValueError(f"Missing or ambiguous junction in {row}")
            world = complex(*lonlat_to_mercator(*np.mean(nodes, axis=0)))
            pos = complex(int(row["x"]), int(row["y"]))
            result[row["panel"]].append((pos, world, row["street"] + "/" + row["cross"]))
    return result


def views(directory, name, marks):
    # Follow the crop, resampling and frame in evaluate_zone_geometry.examples.
    path = directory / (name + "-truth.png")
    truth = cv2.imread(str(path), 0)
    if truth is None:
        raise ValueError(path)
    h, w = truth.shape
    yield "original", w, h, marks
    x, y, cw, ch = cv2.boundingRect(truth)
    pad = round(max(cw, ch) * 0.07)
    left, top = max(0, x - pad), max(0, y - pad)
    right, bottom = min(w, x + cw + pad), min(h, y + ch + pad)
    crop = [
        (p - complex(left, top), q, z)
        for p, q, z in marks
        if left <= p.real < right and top <= p.imag < bottom
    ]
    w, h = right - left, bottom - top
    yield "crop", w, h, crop
    for view, edge, dx, dy in [("jpeg", 640, 0, 0), ("phone", 900, 32, 140)]:
        scale = edge / max(w, h)
        nw, nh = round(w * scale), round(h * scale)

        def resize(p, nw=nw, nh=nh, dx=dx, dy=dy):
            return complex((p.real + 0.5) * nw / w - 0.5 + dx, (p.imag + 0.5) * nh / h - 0.5 + dy)

        yield view, nw + 2 * dx, nh + 2 * dy, [(resize(p), q, z) for p, q, z in crop]


def score(name, view, route, width, height, marks, fit, lon, lat):
    result = {"name": name, "view": view, "route": route, "marks": len(marks)}
    if not fit or not marks:
        return result
    center = complex(*lonlat_to_mercator(lon, lat))
    angle = np.radians(fit["rotation_degrees"])
    gain = np.exp(1j * angle) / fit["meters_per_pixel"]
    errors = {
        z: round(abs(complex(width / 2, height / 2) + (world - center).conjugate() * gain - p), 2)
        for p, world, z in marks
    }
    sizes = list(errors.values())
    return dict(
        **result,
        median_px=round(np.median(sizes), 2),
        p90_px=round(np.percentile(sizes, 90), 2),
        worst_px=max(sizes),
        errors=errors,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extracts", type=Path, default=Path("."))
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--placements", type=Path)
    parser.add_argument("--grand-rapids", type=Path)
    parser.add_argument("--san-francisco", type=Path)
    parser.add_argument("--real-screenshots", type=Path, metavar="DIR")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.pairs) != bool(args.placements):
        parser.error("Use --pairs with --placements")
    images = [
        ("gr", args.grand_rapids, (1280, 1012)),
        ("sf", args.san_francisco, (2880, 1620)),
    ]
    if args.real_screenshots:
        cases = json.loads(MARKS.with_name("real-screenshot-stress.json").read_text())["cases"]
        paths = {case["slug"]: case["image"] for case in cases}
        for name, (slug, size) in SCREENSHOTS.items():
            path = resolve_image_path(paths[slug], args.real_screenshots)
            if path is None:
                parser.error(f"Missing screenshot for {slug}")
            images.append((name, path, size))
    if not args.pairs and not any(path for _, path, _ in images):
        parser.error("Supply a panel benchmark or at least one original image")
    index = {}
    if args.placements:
        with args.placements.open() as f:
            index = {(r["name"], r["view"]): r for r in map(json.loads, f)}
    names = {n for n, _ in index}
    names.update(name for name, path, _ in images if path)
    refs = references(names, args.extracts)
    rows = []
    for name, path, size in images:
        if path is None:
            continue
        result = run_pipeline(path, options=PipelineOptions(ocr_cache=False, allow_tesseract_fallback=False))
        w, h = result.summary["image_width"], result.summary["image_height"]
        if (w, h) != size:
            raise ValueError(f"The {name} marks use the original {size[0]} × {size[1]} image")
        lon = lat = None
        if result.georeference:
            lon, lat = pixel_to_lonlat(w / 2, h / 2, w, h, result.georeference.transform)
        row = score(
            name,
            "original",
            result.status,
            w,
            h,
            refs.pop(name),
            result.summary.get("georeference"),
            lon,
            lat,
        )
        rows.append(row)
        print(name, row)
    if args.pairs:
        by_route = defaultdict(list)
        for name, marks in sorted(refs.items()):
            for view, w, h, subset in views(args.pairs, name, marks):
                r = index[name, view]
                row = score(name, view, r["route"], w, h, subset, r["fit"], r["lon"], r["lat"])
                rows.append(row)
                by_route[r["route"]].append(row)
        for route, group in sorted(by_route.items()):
            errors = [r["median_px"] for r in group if "median_px" in r]
            print(
                route,
                len(group),
                "views with scores",
                len(errors),
                "p50/p90/max of per-view medians",
                np.round(np.percentile(errors, [50, 90, 100]), 2) if errors else "-",
            )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
