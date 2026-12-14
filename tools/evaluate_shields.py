"""Measure alignment at manually marked highway shields in real screenshots.

See benchmarks/highway-shields.md for the inputs, protocol and limitations.
Run with MAP_BOUNDARY_BLOCK_NETWORK=1 python -m tools.evaluate_shields.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from shapely.geometry import MultiLineString, Point

from map_boundary_builder.extract import load_rgb
from map_boundary_builder.georef_transform import lonlat_to_mercator, pixel_to_lonlat
from map_boundary_builder.pipeline import PipelineOptions, run_pipeline
from map_boundary_builder.real_benchmark import geojson_bbox


BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def load_roads():
    """Decode the lossless OSM longitude and latitude deltas, in 1e-7 degrees."""
    with gzip.open(BENCHMARKS / "highway-shields.json.gz") as file:
        cities = json.load(file)["cities"]
    roads = {}
    for city, data in cities.items():
        for ref, paths in data["roads"].items():
            lines = [[lonlat_to_mercator(*p) for p in np.cumsum(path, axis=0) / 1e7] for path in paths]
            roads[city, ref] = MultiLineString(lines)
    return roads


def variants(case, path, folder):
    yield case["slug"], path, None
    if case["slug"] != "bay-area-waymo":
        return
    rgb = load_rgb(path)
    for side, angle, margin in [(1500, 0, 0), (960, 0, 0), (720, 0, 0),
                                (1280, 1.8, 0), (1280, -2.3, 0), (900, 0, 150)]:
        k = side / 2400
        matrix = cv2.getRotationMatrix2D((1199.5, 1199.5), angle, k)
        matrix[:, 2] += (side - 2400) / 2, (side - 2400) / 2 + margin
        image = cv2.warpAffine(rgb, matrix, (side, side + 2 * margin), borderValue=(255, 255, 255))
        target = folder / "view.jpg"
        if not cv2.imwrite(str(target), image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82]):
            raise OSError(f"Cannot write {target}")
        yield f"jpeg-{side}-tilt-{angle}-border-{margin}", target, matrix


def projected_box(bounds):
    return np.array([lonlat_to_mercator(*bounds[:2]), lonlat_to_mercator(*bounds[2:])])


def measure(result, case, matrix, roads, historical_bounds):
    transform = result.georeference.transform
    h, w = result.extraction.mask.shape
    scale = (2400 if matrix is not None else w) / case["width"]
    distances = {"pipeline": []}
    if historical_bounds is not None:
        # Hypothetical axis-aligned stretch of this same extracted area.
        # This is never a prediction from an older pipeline.
        source = projected_box(geojson_bbox(result.geojson))
        target = projected_box(historical_bounds)
        ratio = (target[1] - target[0]) / (source[1] - source[0])
        distances["hypothetical_legacy_bbox"] = []
    for ref, centers in case["marks"].items():
        road = roads[case["city"], ref]
        for x, y in centers:
            xy = (np.array([x, y]) + .5) * scale - .5
            if matrix is not None:
                xy = matrix @ np.array([*xy, 1])
            projected = lonlat_to_mercator(*pixel_to_lonlat(*xy, w, h, transform))
            distances["pipeline"].append(road.distance(Point(projected)))
            if historical_bounds is not None:
                implied = (projected - source[0]) * ratio + target[0]
                distances["hypothetical_legacy_bbox"].append(road.distance(Point(implied)))
    metrics = {}
    for name, values in distances.items():
        median, p90 = np.percentile(values, [50, 90])
        metrics[name] = dict(count=len(values), median_projected_m=round(float(median), 1),
                             p90_projected_m=round(float(p90), 1),
                             per_shield_projected_m=[round(value, 1) for value in values])
    return metrics


def main():
    cases = json.loads((BENCHMARKS / "highway-shields.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=BENCHMARKS / "real-screenshots")
    parser.add_argument("--city", choices=sorted({c["city"] for c in cases}))
    parser.add_argument("--historical", action="store_true",
                        help="Also show a hypothetical stretch to the archived bounds for each original.")
    args = parser.parse_args()
    bounds = {}
    if args.historical:
        legacy = json.loads((BENCHMARKS / "real-screenshot-stress.json").read_text())
        bounds = {c["slug"]: c["expect"].get("bbox_approx") for c in legacy["cases"]}
    roads = load_roads()
    options = PipelineOptions(ocr_cache=False, allow_tesseract_fallback=False)
    with TemporaryDirectory() as folder:
        for case in cases:
            if args.city and case["city"] != args.city:
                continue
            path = args.images / case["image"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != case["sha256"]:
                raise ValueError(f"Unexpected input version at {path}")
            for name, image, matrix in variants(case, path, Path(folder)):
                result = run_pipeline(image, options=options)
                row = {"view": name, "status": result.status}
                if result.georeference and result.geojson:
                    row["source"] = result.georeference.transform.source
                    row.update(measure(result, case, matrix, roads, bounds.get(name)))
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
