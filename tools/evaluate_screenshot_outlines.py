"""Measure whole boundaries against independently clicked screenshot vertices.

No expected locations or shapes are passed to segmentation. Missing local
screenshots, unexpected choices, holes and extra parts all count as failures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import shapely
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from map_boundary_builder.decode import decode
from map_boundary_builder.real_benchmark import resolve_image_path
from map_boundary_builder.segment import segment_image
from tools.evaluate_label_topology import WORDS, _font
from tools.export_checks import preserves_topology

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def variants(image, points, stress):
    height, width = image.shape[:2]
    yield "original", image, Polygon(points)
    if not stress:
        return
    for scale in (0.33, 0.5, 0.72, 1.0, 1.4):
        size = (round(width * scale), round(height * scale))
        scaled = cv2.resize(
            image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        )
        target = Polygon((points + 0.5) * np.divide(size, (width, height)) - 0.5)
        for quality in (None, 92, 70, 45):
            if scale == 1.0 and quality is None:
                continue
            if quality is None:
                view = scaled
            else:
                ok, data = cv2.imencode(
                    ".jpg", scaled[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality]
                )
                assert ok
                view = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            yield f"{scale:g}-{quality or 'raw'}", view, target


def overprint(image, target, kind, seed):
    """Use the visible screen scale for the lettering on the final capture."""
    rng = np.random.default_rng(seed)
    height, width = image.shape[:2]
    side = min(width, height)
    points = np.array(target.exterior.coords[:-1])
    if kind == "corner":
        center = points[rng.integers(len(points))]
    elif kind == "edge":
        steps = np.roll(points, -1, axis=0) - points
        weights = np.linalg.norm(steps, axis=1)
        k = rng.choice(len(points), p=weights / weights.sum())
        center = points[k] + steps[k] * rng.uniform(0.24, 0.76)
    else:
        filled = np.zeros((height, width), np.uint8)
        cv2.fillPoly(filled, [np.int32(points)], 1)
        clearance = cv2.distanceTransform(filled, cv2.DIST_L2, 3)
        rows, cols = np.nonzero(clearance > min(0.082 * side, 0.95 * float(clearance.max())))
        idx = rng.integers(len(rows))
        center = cols[idx], rows[idx]
    size = max(9, round(side * rng.uniform(0.015, 0.032)))
    text = int(rng.integers(1, 4)) if kind == "inside" else 1
    halo = max(1, round(rng.uniform(0.05, 0.14) * size))
    ink, paper = (244, 244, 247), (40, 43, 51)
    if np.median(image[::13, ::13]) > 130:
        ink, paper = paper, ink
    bold = bool(rng.integers(2))
    frame = Image.fromarray(image)
    draw = ImageDraw.Draw(frame)
    for i, word in enumerate(rng.choice(WORDS, text, replace=False)):
        point = (round(center[0]), round(center[1] + 1.16 * size * (i - (text - 1) / 2)))
        draw.text(
            point,
            word.upper() if bold else word,
            font=_font(size),
            anchor="mm",
            fill=ink,
            stroke_fill=paper,
            stroke_width=halo,
        )
    return np.asarray(frame)


def labeled_variants(image, points, rounds, seed):
    """Put new words on the capture after scaling, before compression."""
    h, w = image.shape[:2]
    for index, kind in enumerate(("inside", "edge", "corner")):
        for j in range(rounds):
            key = seed + index * 3001 + j
            scale = (1.0, 0.5, 0.72, 1.0)[j % 4]
            size = round(w * scale), round(h * scale)
            quality = (None, 78, 53)[(j // 4) % 3]
            pic = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            target = Polygon((points + 0.5) * np.divide(size, (w, h)) - 0.5)
            view = overprint(pic, target, kind, key)
            if quality:
                ok, encoded = cv2.imencode(
                    ".jpg", view[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality]
                )
                if not ok:
                    raise ValueError("Could not encode example")
                view = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            yield f"{kind}-{key}", view, target


def score(image, target):
    try:
        result = segment_image(image)
    except ValueError as exc:
        return {"passed": False, "error": str(exc)}
    out = result.pixel_geometry
    iou = target.intersection(out).area / target.union(out).area
    # Include the interiors of long straight segments in the distance check.
    worst = float(
        shapely.hausdorff_distance(
            shapely.segmentize(out.boundary, 2), shapely.segmentize(target.boundary, 2)
        )
    )
    clean = not result.alternatives and isinstance(out, Polygon) and not out.interiors
    truth = cv2.fillPoly(
        np.zeros(image.shape[:2], np.uint8), [np.int32(np.rint(target.exterior.coords))], 1
    )
    exported = clean and preserves_topology(truth, out)
    return {
        "passed": exported and iou >= 0.98 and worst <= max(3.0, min(image.shape[:2]) * 0.006),
        "one_shot": clean,
        "export_ok": exported,
        "iou": round(iou, 5),
        "worst_px": round(worst, 3),
        "vertices": int(shapely.get_num_coordinates(out)) - 1,
        "method": result.diagnostics.get("method"),
        "support": result.diagnostics.get("outline_support"),
    }


def evaluate(root, stress, overprints=0, seed=4139252):
    cases = json.loads((BENCHMARKS / "real-screenshot-stress.json").read_text())["cases"]
    images = {c["slug"]: c["image"] for c in cases}
    for index, case in enumerate(
        json.loads((BENCHMARKS / "screenshot-outlines.json").read_text())["cases"]
    ):
        slug = case["slug"]
        path = resolve_image_path(images[slug], root)
        if not path:
            yield {"slug": slug, "passed": False, "error": "Missing screenshot"}
            continue
        image = decode(path, svg_limit=None)
        if list(image.shape[:2][::-1]) != case["size"]:
            yield {"slug": slug, "passed": False, "error": "Image size differs from annotations"}
            continue
        points = np.array(case["ring"])
        for variant, view, truth in variants(image, points, stress):
            yield dict(slug=slug, variant=variant, **score(view, truth))
        for variant, view, truth in labeled_variants(
            image, points, overprints, seed + index * 200003
        ):
            yield dict(slug=slug, variant=variant, **score(view, truth))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=BENCHMARKS / "real-screenshots")
    parser.add_argument("--stress", action="store_true")
    parser.add_argument(
        "--overprints",
        type=int,
        default=0,
        help="Extra trials per image for each of interior, edge and corner lettering",
    )
    parser.add_argument("--seed", type=int, default=4139252)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.overprints < 0 or args.seed < 0:
        parser.error("Use a non-negative seed and overprint count")
    rows = list(evaluate(args.images, args.stress, args.overprints, args.seed))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("".join(json.dumps(row) + "\n" for row in rows))
    for row in rows:
        if not row["passed"] or row.get("variant") == "original":
            print(row)
    passed = sum(r["passed"] for r in rows)
    if args.overprints:
        clean = sum(bool(r.get("one_shot")) for r in rows)
        print(f"{clean}/{len(rows)} produced one polygon with no holes or extra choices")
    print(f"{passed}/{len(rows)} passed")
    return int(passed != len(rows) or not rows)


if __name__ == "__main__":
    raise SystemExit(main())
