"""Offline paired evaluation with known pixel masks and map transforms.

Run the same command on two revisions using a fresh seed for each comparison.
Example: python -m tools.evaluate_reliability --seed 10203 --out out/reliability.json
The registration tests resample our own atlas, so they measure alignment and
abstention under perturbations, not coverage of unseen cities or map providers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
from PIL import Image

from map_boundary_builder import pipeline, road_match
from map_boundary_builder.extract import load_rgb
from map_boundary_builder.georef_transform import lonlat_to_mercator, pixel_to_lonlat
from map_boundary_builder.segment import segment_image
from map_boundary_builder.synthetic import generator as gen


def _window_scene(gray: np.ndarray, phone: bool, rng):
    """Add an unregistered UI layer or page margins around the known map."""
    h, w = gray.shape
    if phone:
        panel = int(h * rng.uniform(0.52, 0.80))
        image = cv2.copyMakeBorder(gray, 0, panel, 0, 0, cv2.BORDER_CONSTANT, value=0)
        cv2.putText(image, "Request ride", (25, h + 60), 0, 0.8, 220, 2)
        return image, 0, 0
    # Emulate a road that changes contrast between the zone and the
    # surrounding map. Keep the true road grid underneath both colors.
    roads = np.clip(gray.astype(np.int16) - 20, 0, 60)
    image = np.repeat((249 - roads)[:, :, None], 3, axis=2)
    inside = np.zeros_like(gray)
    ring = np.array([(0.13, 0.08), (0.88, 0.14), (0.87, 0.81), (0.58, 0.95), (0.18, 0.76)])
    cv2.fillPoly(inside, [np.int32(ring * [w, h])], 1)
    zone = inside > 0
    image[zone] = [7, 100, 192] + roads[zone, None]
    x, y = np.rint(np.array([w, h]) * rng.uniform(0.29, 0.40)).astype(int)
    return np.pad(image.astype(np.uint8), ((y, y), (x, x), (0, 0)), constant_values=247), x, y


def road_cases(seed: int, per_city: int, *, windowed: bool = False):
    resolution, entries = road_match._metadata()
    rng = np.random.default_rng(seed)
    for city, entry in entries.items():
        tile = road_match._tile(city)
        center = np.array(lonlat_to_mercator(*entry["center"]))
        for index in range(per_city):
            w, h = rng.integers(430, 1010, size=2) // 2 * 2
            phone = index % 2 == 0
            if windowed:
                w, h = sorted((w, h), reverse=not phone)
            dx, dy = rng.integers(-200, 200, size=2)
            x, y = len(tile) // 2 + dx, len(tile) // 2 + dy
            crop = tile[y - h // 2:y + h // 2, x - w // 2:x + w // 2]
            gray = 20 + cv2.dilate(crop, np.ones((3, 3), np.uint8)) // 5
            ring = [(60, 90), (w // 2, 90), (w // 2, 165), (w - 110, 180),
                    (w - 110, h - 112), (163, h - 112), (60, h // 2)]
            cv2.polylines(gray, [np.array(ring, np.int32)], True, 184, 3)
            cv2.rectangle(gray, (0, 0), (175, 57), 0, -1)
            scale = rng.uniform(0.69, 1.6)
            if windowed:
                scale = max(scale, 720 / max(w, h))
            angle = 0 if index % 5 == 0 else rng.uniform(-2.2, 2.2)
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
            gray = cv2.warpAffine(gray, matrix, (int(w), int(h)), borderMode=cv2.BORDER_REPLICATE)
            gray = cv2.resize(gray, None, fx=scale, fy=scale)
            quality = int(rng.integers(45, 86))
            source, left, top = (gray if phone else 255 - gray), 0, 0
            if windowed:
                source, left, top = _window_scene(gray, phone, rng)
                if source.ndim == 3:
                    source = cv2.cvtColor(source, cv2.COLOR_RGB2BGR)
            jpeg = cv2.imencode(".jpg", source, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
            image = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            # A mirror image cannot be registered by a similarity transform.
            for mirrored in (False, True) if index % 5 == 0 else (False,):
                query = cv2.flip(image, 1) if mirrored else image
                start = time.perf_counter()
                if windowed:
                    window = pipeline._road_window(query, pipeline.PipelineOptions())
                    fit = road_match.fit_window(query, (), None, window) if window else None
                else:
                    fit = road_match.fit_roads(query, (), None)
                elapsed = time.perf_counter() - start
                row = dict(city=city, index=index, mirrored=mirrored, angle=angle, scale=scale,
                           jpeg=quality, ms=elapsed * 1000, predicted=fit.transform.city if fit else None)
                if windowed:
                    row["scene"] = "phone" if phone else "overview"
                if fit and not mirrored:
                    height, width = image.shape[:2]
                    inverse = cv2.invertAffineTransform(matrix)
                    errors = []
                    right, bottom = left + gray.shape[1], top + gray.shape[0]
                    for u, v in (
                        ((left + right) / 2, (top + bottom) / 2), (left, top),
                        (right, top), (left, bottom), (right, bottom),
                    ):
                        # Undo OpenCV's half-pixel resize convention and rotation.
                        a, b = inverse @ [(u - left + 0.5) / scale - 0.5, (v - top + 0.5) / scale - 0.5, 1]
                        expected = center + resolution * np.array([dx + a - w / 2, -dy - b + h / 2])
                        actual = lonlat_to_mercator(*pixel_to_lonlat(u, v, width, height, fit.transform))
                        errors.append(float(np.linalg.norm(actual - expected)))
                    row.update(center_m=errors[0], worst_corner_m=max(errors[1:]))
                yield row


def mask_cases(seed: int, count: int):
    shapes = ("blocks", "angular", "real-catalog", "road-following", "rectilinear", "radial")
    rng = np.random.default_rng(seed)
    for kind in ("outline", "mixed", "negative"):
        for index in range(count):
            case_seed = int(rng.integers(1, 2**30))
            if kind == "outline":
                style = gen.outline_only_overlay_style(case_seed, index=index)
            else:
                style = gen.randomized_overlay_style(case_seed, index=index)
            family = gen.NEGATIVE_FAMILIES[index % len(gen.NEGATIVE_FAMILIES)]
            config = gen.SyntheticSceneConfig(
                seed=case_seed, overlay_style=style, shape_family=str(rng.choice(shapes)),
                touch_border=index % 7 == 0, include_ui_chrome=index % 4 == 1,
                include_distractor=index % 5 == 1, labels_on_top=index % 2 == 0,
                circular_viewport=index % 11 == 3, textured_basemap=index % 8 == 2,
                include_admin_shading=index % 6 == 0, complex_boundary=index % 3 == 0,
                large_service_area=index % 7 == 2, provider_style="tesla-dark" if index % 3 == 1 else None,
                jpeg_quality=int(rng.integers(55, 90)) if index % 5 == 2 else None,
                negative_scene=kind == "negative", negative_family=family,
            )
            with tempfile.TemporaryDirectory() as directory:
                paths = gen.generate_synthetic_sample(directory, config).sample.artifacts
                rgb = load_rgb(Path(directory) / paths.screenshot)
                with Image.open(Path(directory) / paths.mask) as image:
                    truth = np.asarray(image.convert("L")) > 127
            start = time.perf_counter()
            try:
                result = segment_image(rgb)
            except ValueError:
                result = None
            elapsed = time.perf_counter() - start
            row = dict(kind=kind, seed=case_seed, index=index, ms=elapsed * 1000,
                       predicted=result.style if result else None, shape=config.shape_family,
                       dashed=style.dashed, jpeg=config.jpeg_quality)
            if kind == "negative":
                row["family"] = family
            else:
                assert truth.any()
                row["iou"] = float(np.sum(truth & result.mask) / np.sum(truth | result.mask)) if result else 0.0
            yield row


def summarize(roads, masks):
    summary = {}
    for group, rows in (
        ("roads", [r for r in roads if not r["mirrored"]]),
        ("mirrored", [r for r in roads if r["mirrored"]]),
        *((k, [r for r in masks if r["kind"] == k]) for k in ("outline", "mixed", "negative")),
    ):
        if not rows:
            continue
        stats = {"cases": len(rows), "predictions": sum(r["predicted"] is not None for r in rows)}
        if group == "roads":
            stats["wrong_city"] = sum(r["predicted"] not in (None, r["city"]) for r in rows)
        for metric in ("ms", "center_m", "worst_corner_m", "iou"):
            values = [r[metric] for r in rows if metric in r]
            if values:
                stats[metric] = dict(zip(("p05", "median", "p95"), np.quantile(values, [0.05, 0.5, 0.95])))
                stats[metric]["mean"] = float(np.mean(values))
        summary[group] = stats
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--per-city", type=int, default=10)
    parser.add_argument("--per-kind", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--windowed", action="store_true", help="Exercise phone panels and page margins.")
    args = parser.parse_args()
    roads = list(road_cases(args.seed, args.per_city, windowed=args.windowed))
    masks = list(mask_cases(args.seed, args.per_kind))
    summary = summarize(roads, masks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(seed=args.seed, summary=summary, roads=roads, masks=masks), indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
