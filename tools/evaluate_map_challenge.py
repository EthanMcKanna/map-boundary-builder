"""Reproducible, end-to-end placement challenge on held-out rendering parameters.

The test knows the exact polygon and camera. It shares only the road atlas
with the estimator, so it measures robustness, not geographic coverage.
Run offline with python -m tools.evaluate_map_challenge --seed 123 --out out/run.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
from shapely.geometry import Polygon, shape
from shapely.ops import transform

from map_boundary_builder import pipeline, road_match
from map_boundary_builder.georef_transform import lonlat_to_mercator, pixel_to_lonlat

STYLES = ("tint", "pale", "night", "ink", "muted", "outline")
# Outside and inside colors, signed road contrast, optional ink stroke.
PALETTES = {
    "tint": ((243, 246, 241), (31, 87, 188), -46, 45, None),
    "pale": ((166, 193, 219), (230, 233, 238), 34, 31, None),
    "night": ((30, 35, 43), (78, 47, 148), 41, 38, None),
    "ink": ((222, 224, 226), (240, 241, 243), -40, -37, (64, 62, 63)),
    "muted": ((231, 232, 227), (233, 158, 137), -30, -32, (25, 28, 31)),
    "outline": ((48, 50, 53), (48, 50, 53), 31, 31, (238, 238, 238)),
}


def vector_roads(path, entry, resolution):
    """Read raw Overpass curves, including ramps excluded from the matcher."""
    origin = lonlat_to_mercator(*entry["center"])
    groups = {}
    for item in json.loads(path.read_bytes())["elements"]:
        kind = item.get("tags", {}).get("highway")
        points = item.get("geometry", ())
        if not kind or len(points) < 2:
            continue
        groups.setdefault(kind, []).append([lonlat_to_mercator(p["lon"], p["lat"]) for p in points])
    layers = []
    for kind, paths in groups.items():
        lengths = np.cumsum([0, *map(len, paths)])
        points = np.concatenate(paths)
        offsets = (points - origin) / [resolution, -resolution]
        layers.append((kind, offsets, lengths))
    return layers


def draw_roads(layers, view, origin, w, h, rng):
    """Project curves directly at display resolution, with randomized road hierarchy."""
    roads = np.zeros((h, w), np.uint8)
    style = {"motorway": (255, 3), "trunk": (238, 3), "primary": (220, 2),
             "secondary": (168, 1), "tertiary": (115, 1)}
    for kind, offsets, lengths in sorted(layers, key=lambda layer: style.get(layer[0], (90, 1))):
        value, width = style.get(kind, (90, 1))
        pixels = (offsets + origin) @ view[:, :2].T + view[:, 2]
        visible = ((pixels > [-5, -5]) & (pixels < [w + 5, h + 5])).all(axis=1)
        keep = np.logical_or.reduceat(visible, lengths[:-1])
        keep &= rng.random(len(keep)) > rng.uniform(.04, .19)
        coords = np.int32(np.round(16 * pixels))
        curves = [coords[lengths[i]:lengths[i+1]] for i in np.flatnonzero(keep)]
        if curves:
            cv2.polylines(roads, curves, False, value, width, cv2.LINE_AA, shift=4)
    return roads.astype(np.float32) / 255


def render(city, seed, style, level, *, vectors=None, card=False):
    """Vary zoom independently of style, along with the silhouette and viewport."""
    rng = np.random.default_rng(seed)
    resolution, entries = road_match._metadata()
    tile = road_match._tile(city)
    angle_limit = (2, 4, 7, 8)[level]
    angle = rng.uniform(-angle_limit, angle_limit)
    side = rng.uniform(255, 420) if rng.random() < .35 else rng.uniform(570, 1530)
    size = int(rng.integers((475, 385, 320, 300)[level], 870))
    w, h = size, int(size * rng.uniform(.64, 1))
    if rng.random() < .45:
        w, h = h, w
    center = len(tile) / 2 + side * rng.uniform(-.19, .19, 2)
    view = cv2.getRotationMatrix2D(tuple(center), angle, size / side)
    view[:, 2] += [(w - 1) / 2, (h - 1) / 2] - center
    diameter = int(rng.choice([3, 5] if side > 530 else [1, 3]))
    if vectors is None:
        roads = cv2.dilate(tile, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter)))
        roads = cv2.warpAffine(roads, view, (w, h)).astype(np.float32) / 255
    else:
        roads = draw_roads(vectors, view, len(tile) / 2, w, h, np.random.default_rng(seed + 1))
    # Irregular concave polygon. No stored provider boundaries or city labels.
    theta = np.linspace(0, 2 * np.pi, int(rng.integers(11, 26)), endpoint=False)
    radius = rng.uniform(.245, .43, (len(theta), 1))
    vertices = np.int32((.5 + radius * np.column_stack((np.cos(theta), np.sin(theta)))) * [w, h])
    mask = cv2.fillPoly(np.zeros((h, w), np.uint8), [vertices], 1)
    outer, inner, outside, inside, stroke = PALETTES[style]
    paper = np.where(mask[..., None], inner, outer)
    signal = roads * np.where(mask, inside, outside) * rng.uniform(.77 - .13 * level, 1.2)
    rgb = np.clip(paper + signal[..., None], 0, 255).astype(np.uint8)
    if stroke:
        cv2.polylines(rgb, [vertices], True, stroke, max(2, size // 210), cv2.LINE_AA)
    if level:
        for _ in range(3 + level * 2):
            x, y = rng.integers([0, 15], [w - 45, h])
            cv2.putText(rgb, rng.choice(["Park", "Lake", "Hill", "West", "35"]),
                        (int(x), int(y)), 0, .42, (134, 134, 134), 1, cv2.LINE_AA)
        cv2.rectangle(rgb, (0, 0), (w // 3, h // 8), (248, 248, 248), -1)
        cv2.putText(rgb, "Area", (8, h // 12), 0, .64, (36, 36, 36), 2, cv2.LINE_AA)
        if level >= 2:
            marker = (w // 2, h // 2)
            if level == 3:
                # The service boundary passes under a GPS marker. Keep
                # the complete underlying polygon as the scoring target.
                i = rng.integers(len(vertices))
                marker = tuple((vertices[i] + vertices[i - 1]) // 2)
                shade = np.linspace(.91, 1., w, dtype=np.float32)
                rgb = (rgb * shade[None, :, None]).astype(np.uint8)
                cv2.circle(rgb, marker, size // 32, (250, 250, 250), -1)
            cv2.circle(rgb, marker, size // 40, (21, 110, 235), -1)
            rgb = cv2.GaussianBlur(rgb, (5, 5), rng.uniform(.5, 1.1))
    content_box = (0, 0, w, h)
    if card:
        # Offset the view independently of the image center. The controls
        # are decorations and carry no geographic information.
        gap = int(rng.uniform(.035, .10) * w)
        full_width = w + 2 * gap
        full_height = max(int(full_width * rng.uniform(1.88, 2.22)), h + int(.58 * w))
        top = int((full_height - h) * rng.uniform(.24, .64))
        screen = np.full((full_height, full_width, 3), 226, np.uint8)
        screen[top:top + h, gap:gap + w] = rgb
        cv2.putText(screen, "Service area", (gap, top - 25), 0, .85, (24, 24, 24), 2, cv2.LINE_AA)
        cv2.rectangle(screen, (gap, top + h + 35), (w + gap, top + h + 112), (249, 249, 249), -1)
        cv2.putText(screen, "Explore the map", (gap + 12, top + h + 79), 0, .68, (34, 34, 34), 2, cv2.LINE_AA)
        cv2.line(screen, (full_width // 3, full_height - 14), (2 * full_width // 3, full_height - 14),
                 (36, 36, 36), 5)
        content_box = (gap, top, gap + w, top + h)
        rgb = screen
        vertices += [gap, top]
        view[:, 2] += [gap, top]
        w, h = full_width, full_height
    quality = int(rng.integers(65 - 12 * level, 93))
    jpeg = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    origin = lonlat_to_mercator(*entries[city]["center"])
    inverse = cv2.invertAffineTransform(view)

    def project(points):
        pixels = points @ inverse[:, :2].T + inverse[:, 2]
        return origin + (pixels - len(tile) / 2) * [resolution, -resolution]

    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    return jpeg, Polygon(project(vertices)), corners, project(corners), dict(
        angle=round(angle, 3), span=round(side, 1), width=w, height=h, quality=quality, content_box=content_box)


def evaluate(path, city, scene, mirror=False):
    jpeg, polygon, corners, expected, row = scene
    if mirror:
        image = cv2.flip(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), 1)
        path = path.with_suffix(".png")
        cv2.imwrite(str(path), image)
    else:
        path.write_bytes(jpeg.tobytes())
    opts = pipeline.PipelineOptions(min_confidence=.55, allow_tesseract_fallback=False, ocr_cache=False)
    started = time.perf_counter()
    result = pipeline.run_pipeline(path, options=opts)
    row = dict(row, mirror=mirror, ms=round((time.perf_counter() - started) * 1000, 1),
               status=result.status, reason=result.reason, engine=result.summary.get("extraction", {}).get("engine"))
    if not result.geojson:
        rejected = result.reason in (
            "no_city_context", "no_boundary_found", "low_confidence", "not_enough_control_points",
        )
        return dict(row, passed=mirror and rejected)
    fit = result.georeference.transform
    actual = np.array([lonlat_to_mercator(*pixel_to_lonlat(x, y, row["width"], row["height"], fit))
                       for x, y in corners])
    error = float(np.linalg.norm(actual - expected, axis=1).max())
    geometry = transform(lonlat_to_mercator, shape(result.geojson["features"][0]["geometry"])).buffer(0)
    iou = geometry.intersection(polygon).area / geometry.union(polygon).area
    return dict(row, predicted=fit.city, worst_m=round(error, 2), iou=round(iou, 5),
                passed=not mirror and fit.city == city and iou >= .95 and error < 150)


def summarize(rows):
    for key in (*STYLES, "all", "mirror"):
        group = [r for r in rows if (key == "mirror") == r["mirror"] and key in ("all", "mirror", r["style"])]
        if not group:
            continue
        print(key, len(group), "passes", sum(r["passed"] for r in group),
              "exports", sum("predicted" in r for r in group),
              "wrong city", sum(r["city"] != r.get("predicted", r["city"]) for r in group),
              "ms p50/p95", np.round(np.quantile([r["ms"] for r in group], [.5, .95])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--level", type=int, choices=range(4), default=0)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mirrors", action="store_true")
    parser.add_argument("--vectors", type=Path, help="Overpass cache directory for independent vector rendering")
    parser.add_argument("--card", action="store_true", help="Embed the map in a portrait phone layout")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("At least one round is required")
    os.environ["MAP_BOUNDARY_BLOCK_NETWORK"] = "1"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    resolution, entries = road_match._metadata()
    rows = []
    with TemporaryDirectory() as tmp, args.out.open("w") as log:
        for index in range(args.rounds):
            for city, entry in entries.items():
                if entry.get("resolution", resolution) != resolution:
                    continue
                vectors = None
                if args.vectors:
                    source = args.vectors / (entry["source"] + ".json")
                    if not source.exists():
                        print("Skipping missing geometry", city)
                        continue
                    vectors = vector_roads(source, entry, resolution)
                for style in STYLES:
                    key = [args.seed, index, *city.encode(), 0, *style.encode()]
                    seed = int(np.random.SeedSequence(key).generate_state(1)[0])
                    scene = render(city, seed, style, args.level, vectors=vectors, card=args.card)
                    for mirror in ((False, True) if args.mirrors else (False,)):
                        row = evaluate(Path(tmp) / "map.jpg", city, scene, mirror)
                        row.update(city=city, style=style, seed=seed, level=args.level,
                                   vectors=vectors is not None, card=args.card)
                        print(json.dumps(row), file=log, flush=True)
                        rows.append(row)
    if not rows:
        parser.error("No scenes generated. Check the cache path and round count.")
    summarize(rows)


if __name__ == "__main__":
    main()
