"""Check that routes, articles, charts and scenery produce no boundary.

Use --seed to sample a new set. Each output row contains all the inputs
needed to reproduce the screenshot with render(). A city or object picker
on an image without a boundary counts as a false positive.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from map_boundary_builder.segment import segment_image
from map_boundary_builder.synthetic import generator


def cases(count, seed):
    rng = np.random.default_rng(seed)
    families = generator.NEGATIVE_FAMILIES
    for index in range(count):
        i, family = divmod(index, len(families))
        yield {
            "seed": int(rng.integers(2**31)),
            "family": families[family],
            "chrome": index % 7 == 1,
            "quality": int(rng.integers(48, 95)) if index % 3 else None,
            "height": (160, 288, 320, 435, 516)[i % 5] if i % 3 else 640,
        }


def render(seed, family, chrome, quality, height):
    config = generator.SyntheticSceneConfig(
        seed=seed,
        negative_scene=True,
        negative_family=family,
        include_ui_chrome=chrome,
        jpeg_quality=quality,
    )
    image = generator.render_negative(config)
    if quality:
        stream = BytesIO()
        image.save(stream, format="JPEG", quality=quality)
        bgr = cv2.imdecode(np.frombuffer(stream.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        rgb = np.array(image.convert("RGB"))
    if rgb.shape[0] != height:
        rgb = cv2.resize(rgb, (3 * height // 2, height), interpolation=cv2.INTER_AREA)
    return rgb


def measure(case):
    rgb = render(**case)
    start = perf_counter()
    try:
        result = segment_image(rgb)
    except ValueError as exc:
        if str(exc) != "No service-area polygon could be extracted":
            raise
        result = None
    return {
        **case,
        "ms": round((perf_counter() - start) * 1000, 2),
        "engine": result.diagnostics["segmentation_engine"] if result else None,
        "objects": 1 + len(result.alternatives) if result else 0,
        "passed": result is None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=38165761)
    parser.add_argument("--count", type=int, default=4096)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Use at least one control")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    total, passed = Counter(), Counter()
    with args.out.open("w") as stream:
        for case in cases(args.count, args.seed):
            row = measure(case)
            total[row["family"]] += 1
            passed[row["family"]] += row["passed"]
            print(json.dumps(row), file=stream, flush=True)
    for name, count in total.items():
        print(name, passed[name], "/", count, "correctly rejected")


if __name__ == "__main__":
    main()
