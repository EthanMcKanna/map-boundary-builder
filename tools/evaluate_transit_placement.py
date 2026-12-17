"""Measure routing and plausible metro coverage independently of polygon IoU.

Bounds are coarse wrong-region alarms. They cannot certify geographic accuracy.
Use --pairs with the transit benchmark's prepared source artwork.
"""

import argparse
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from map_boundary_builder.georef_transform import GeoreferenceTransform, pixel_to_lonlat
from map_boundary_builder.pipeline import PipelineOptions, run_pipeline
from tools.evaluate_zone_geometry import examples


def evaluate(directory, output):
    counts = Counter()
    durations = []
    with tempfile.TemporaryDirectory() as tmp, output.open("w") as stream:
        for name, view, rgb, _ in examples(directory):
            path = Path(tmp) / "input.png"
            assert cv2.imwrite(str(path), rgb[:, :, ::-1])
            started = time.monotonic()
            opts = PipelineOptions(
                allow_manual_placement=True,
                min_confidence=0.55,
                allow_tesseract_fallback=False,
                ocr_cache=False,
            )
            result = run_pipeline(path, options=opts)
            duration = time.monotonic() - started
            durations.append(duration)
            summary = result.summary
            suggestion = summary.get("suggested_placement")
            route = result.status
            lon = lat = None
            if result.georeference:
                h, w = rgb.shape[:2]
                lon, lat = pixel_to_lonlat(w / 2, h / 2, w, h, result.georeference.transform)
                assert not summary.get("not_to_scale")
            elif suggestion:
                assert not result.geojson
                route = "review"
                h, w = rgb.shape[:2]
                draft = GeoreferenceTransform(
                    suggestion["city"], suggestion["origin_lon"], suggestion["origin_lat"],
                    suggestion["origin_x_ratio"], suggestion["origin_y_ratio"],
                    suggestion["meters_per_pixel"], np.radians(suggestion["rotation_degrees"]),
                    .4, "review",
                )
                lon, lat = pixel_to_lonlat(w / 2, h / 2, w, h, draft)
            expected = (-97.75, 30.35)
            if name.startswith("d"):
                expected = (-96.8, 32.85)
            elif name.startswith("p") and name != "phone":
                expected = (-87.96, 42)
            elif name.startswith("v"):
                expected = (-98.5, 29.45)
            if lon is not None and (abs(lon - expected[0]) > 0.85 or abs(lat - expected[1]) > 0.75):
                counts["wrong_region"] += 1
            # A manual starting view is not an image registration. Retain
            # needs_city in the totals and check the navigation hint separately.
            options = summary.get("location_options", [])
            if options:
                assert not result.geojson and not suggestion
                counts["editor_hint"] += 1
                if any(
                    abs(option["lon"] - expected[0]) > 0.85 or abs(option["lat"] - expected[1]) > 0.75
                    for option in options
                ):
                    counts["wrong_hint_region"] += 1
            counts[route] += 1
            row = dict(
                name=name,
                view=view,
                route=route,
                lon=lon,
                lat=lat,
                fit=summary.get("georeference") or suggestion,
                location_options=options,
                unscaled=bool(summary.get("not_to_scale")),
                seconds=round(duration, 3),
            )
            print(json.dumps(row), file=stream, flush=True)
    print(dict(counts), "median/p95", np.percentile(durations, [50, 95]).round(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--pairs", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    evaluate(args.pairs, args.out)
