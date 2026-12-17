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
from shapely.geometry import Polygon

from map_boundary_builder.decode import decode
from map_boundary_builder.real_benchmark import resolve_image_path
from map_boundary_builder.segment import segment_image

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
    return {
        "passed": clean and iou >= 0.98 and worst <= max(3.0, min(image.shape[:2]) * 0.006),
        "one_shot": clean,
        "iou": round(iou, 5),
        "worst_px": round(worst, 3),
        "vertices": int(shapely.get_num_coordinates(out)) - 1,
        "method": result.diagnostics.get("method"),
        "support": result.diagnostics.get("outline_support"),
    }


def evaluate(root, stress):
    cases = json.loads((BENCHMARKS / "real-screenshot-stress.json").read_text())["cases"]
    images = {c["slug"]: c["image"] for c in cases}
    for case in json.loads((BENCHMARKS / "screenshot-outlines.json").read_text())["cases"]:
        slug = case["slug"]
        path = resolve_image_path(images[slug], root)
        if not path:
            yield {"slug": slug, "passed": False, "error": "Missing screenshot"}
            continue
        image = decode(path, svg_limit=None)
        if list(image.shape[:2][::-1]) != case["size"]:
            yield {"slug": slug, "passed": False, "error": "Image size differs from annotations"}
            continue
        for variant, view, truth in variants(image, np.array(case["ring"]), stress):
            yield dict(slug=slug, variant=variant, **score(view, truth))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=BENCHMARKS / "real-screenshots")
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = list(evaluate(args.images, args.stress))
    if args.output:
        args.output.write_text("".join(json.dumps(row) + "\n" for row in rows))
    for row in rows:
        if not row["passed"] or row.get("variant") == "original":
            print(row)
    passed = sum(r["passed"] for r in rows)
    print(f"{passed}/{len(rows)} passed")
    return int(passed != len(rows) or not rows)


if __name__ == "__main__":
    raise SystemExit(main())
