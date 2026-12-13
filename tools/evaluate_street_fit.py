"""Measure automatic placement against known transforms, without OCR labels.

Run with python -m tools.evaluate_street_fit --seed 89235 --out out/street-fit.json.
The atlas supplies the underlying streets. These tests measure geometric error,
abstention and false matches on altered maps, not coverage of unseen places.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
from shapely.geometry import Polygon, shape
from shapely.ops import transform

from map_boundary_builder import pipeline, road_match
from map_boundary_builder.georef_transform import lonlat_to_mercator, pixel_to_lonlat

VERTICES = np.array([(0.09, 0.24), (0.52, 0.12), (0.53, 0.26), (0.82, 0.18),
                     (0.86, 0.63), (0.65, 0.70), (0.69, 0.92), (0.25, 0.81)])


def render(city, rng, *, angle, size, close=False):
    """Render a clipped, tinted road network with variable zoom and translation."""
    resolution, entries = road_match._metadata()
    tile = road_match._tile(city)
    # Keep the region within the known map, away from repeated edge pixels.
    side = rng.uniform(240, 390) if close else rng.uniform(730, 1540)
    offset = rng.uniform(-0.21, 0.21, 2) * side
    center = len(tile) / 2 + offset
    height = int(size * rng.uniform(0.60, 0.98))
    matrix = cv2.getRotationMatrix2D(tuple(center), angle, size / side)
    matrix[:, 2] += [(size - 1) / 2, (height - 1) / 2] - center
    kernel = np.ones((3, 3) if close else (5, 5), np.uint8)
    roads = cv2.warpAffine(cv2.dilate(tile, kernel), matrix, (size, height))
    inside = np.zeros_like(roads)
    cv2.fillPoly(inside, [np.int32(VERTICES * [size, height])], 1)
    strength = roads.astype(np.float32)[:, :, None] * rng.uniform(0.10, 0.23)
    if close:
        paper = [181, 198, 221] + strength
        fill = [230, 233, 238] + strength
    else:
        paper = [245, 246, 242] - strength
        fill = np.roll([16, 73, 183], int(rng.integers(3))) + strength
    rgb = np.clip(np.where(inside[:, :, None], fill, paper), 0, 255).astype(np.uint8)
    cv2.rectangle(rgb, (0, 0), (int(size * 0.32), int(height * 0.17)), (250, 250, 250), -1)
    cv2.putText(rgb, "Service", (7, int(height * 0.13)), 0, 0.65, (40, 40, 40), 2)
    quality = int(rng.integers(48, 91))
    jpeg = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    image = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    inverse = cv2.invertAffineTransform(matrix)
    origin = np.array(lonlat_to_mercator(*entries[city]["center"]))
    points = np.array([[(size - 1) / 2, (height - 1) / 2], [0, 0], [size - 1, 0],
                       [size - 1, height - 1], [0, height - 1]])
    pixels = points @ inverse[:, :2].T + inverse[:, 2]
    meters = entries[city].get("resolution", resolution)
    expected = origin + (pixels - len(tile) / 2) * [meters, -meters]
    return image, points, expected


def measure(image, points, expected, city, *, mirrored=False, end_to_end=False):
    if mirrored:
        image = cv2.flip(image, 1)
    start = time.perf_counter()
    if end_to_end:
        with TemporaryDirectory() as work:
            path = Path(work) / "map.png"
            # Losslessly wrap the already JPEG-compressed pixels.
            if not cv2.imwrite(str(path), image[:, :, ::-1]):
                raise OSError("Could not write test image")
            opts = pipeline.PipelineOptions(min_confidence=0.55, ocr_cache=False, allow_tesseract_fallback=False)
            result = pipeline.run_pipeline(path, options=opts)
            fit = result.georeference if result.geojson else None
    else:
        crop = road_match.overview_window(image)
        fit = road_match.fit_overview(image, (), None, crop) if crop else None
    row = dict(city=city, mirrored=mirrored, ms=round(1000 * (time.perf_counter() - start), 2),
               predicted=fit.transform.city if fit else None)
    if fit and not mirrored:
        h, w = image.shape[:2]
        actual = [lonlat_to_mercator(*pixel_to_lonlat(x, y, w, h, fit.transform)) for x, y in points]
        errors = np.linalg.norm(actual - expected, axis=1)
        row.update(center_m=float(errors[0]), worst_corner_m=float(max(errors[1:])))
        if end_to_end:
            # Reconstruct the true polygon from the known corners, independent
            # of the model's recovered transform and predicted image mask.
            basis = np.array([expected[2] - expected[1], expected[4] - expected[1]])
            uv = np.int32(VERTICES * [w, h]) / [w - 1, h - 1]
            truth = Polygon(expected[1] + uv @ basis)
            predicted = transform(lonlat_to_mercator, shape(result.geojson["features"][0]["geometry"]))
            row["geographic_iou"] = truth.intersection(predicted).area / truth.union(predicted).area
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--per-city", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--end-to-end", action="store_true", help="Score exported GeoJSON. Run with MAP_BOUNDARY_BLOCK_NETWORK=1.")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []
    resolution, entries = road_match._metadata()
    for city, entry in entries.items():
        if entry.get("resolution", resolution) != resolution:
            continue
        for i in range(args.per_city):
            angle = float(rng.uniform(-2, 2))
            size = int(rng.integers(395, 851))
            close = i % 3 == 0
            scene = render(city, rng, angle=angle, size=size, close=close)
            for mirrored in (False, True) if i % 3 == 1 or i % 6 == 0 else (False,):
                row = measure(*scene, city, mirrored=mirrored, end_to_end=args.end_to_end)
                rows.append(dict(row, angle=angle, size=size, close=close))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(seed=args.seed, end_to_end=args.end_to_end, rows=rows), indent=2))
    for mode in ("close", "overview", "mirror"):
        subset = [r for r in rows if ("mirror" if r["mirrored"] else "close" if r["close"] else "overview") == mode]
        predicted = [r for r in subset if r["predicted"]]
        print(mode, len(predicted), "of", len(subset), "placed")
        if predicted and mode != "mirror":
            print("wrong city", sum(r["city"] != r["predicted"] for r in predicted))
            if args.end_to_end:
                overlaps = [r["geographic_iou"] for r in predicted]
                print("geographic IoU min, p05, median", np.round(np.quantile(overlaps, [0, .05, .5]), 4))
            for field in ("center_m", "worst_corner_m"):
                print(field, "p50, p95, max", np.round(np.quantile([r[field] for r in predicted], [.5, .95, 1]), 2))


if __name__ == "__main__":
    main()
