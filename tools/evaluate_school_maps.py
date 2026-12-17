"""Exercise OCR, marker association and routing together on U.S. school maps.

No city title or hint is provided. School names may contain a town's name.
The directory is shared with the solver. All pixel locations, shapes and
backgrounds are independently generated. Negative controls preserve readable
text but reverse the marker layout or shuffle the signs.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from map_boundary_builder.georef_transform import lonlat_to_mercator, pixel_to_lonlat
from map_boundary_builder.pipeline import PipelineOptions, run_pipeline
from tools.evaluate_landmarks import towns

SIZE = 960
FONT = ImageFont.load_default(size=17)


def scenes(count, seed):
    rng = random.Random(seed)
    data = list(towns())
    rng.shuffle(data)
    for town, state, points in data:
        labels = [n for n in points if 6 < len(n) < 38]
        if len(labels) < 7:
            continue
        rng.shuffle(labels)
        keys = labels[:17]
        coords = np.array([points[n] for n in keys])
        mpp = max(1.0, max(np.ptp(coords.real), np.ptp(coords.imag)) / 685)
        gain = mpp * np.exp(1j * rng.uniform(-0.35, 0.35))
        center = complex(coords.real.min() + coords.real.max(), coords.imag.min() + coords.imag.max()) * 0.5
        used = []
        for n, pos in zip(keys, (coords - center) / gain):
            pos += complex(rng.uniform(-2, 2), rng.uniform(-2, 2))
            if abs(pos.real) > 425 or abs(pos.imag) > 430:
                continue
            for sign in (1 if pos.real < 0 else -1, 1 if pos.real >= 0 else -1):
                edge = pos.real + sign * (11 + FONT.getlength(n.title()))
                a = min(edge, pos.real) - 10
                b = max(edge, pos.real) + 10
                if a < -466 or b > 466:
                    continue
                if any(abs(pos.imag - y) < 28 and b > left and a < right for _, y, _, _, left, right in used):
                    continue
                used.append((pos.real, pos.imag, n.title(), sign, a, b))
                break
            if len(used) >= 10:
                break
        if len(used) >= 6:
            yield town, state, center, gain, used, rng.randrange(1 << 31)
            count -= 1
            if count == 0:
                return


def render(path, scene, negative):
    *_, sites, seed = scene
    rng = random.Random(seed)
    im = Image.new("RGB", (SIZE, SIZE), (249, 248, 244))
    draw = ImageDraw.Draw(im)
    draw.polygon(
        [(64, 160), (723, 108), (884, 265), (796, 687), (480, 818), (116, 744), (167, 500)],
        fill=(255, 219, 158),
    )
    for i in range(27):
        x = rng.randrange(SIZE)
        draw.line((x, 0, x + rng.randint(-155, 155), SIZE), fill=(225, 220, 211), width=2)
        y = rng.randrange(SIZE)
        draw.line((0, y, SIZE, y + rng.randint(-70, 70)), fill=(225, 220, 211), width=1)
    dot = draw.rectangle if seed % 2 else draw.ellipse
    for i, (x, y, name, side, *_) in enumerate(sites):
        if negative == "mirror":
            x = -x
            side = -side
        if negative == "shuffle":
            name = sites[(i + len(sites) // 2) % len(sites)][2]
        a = round(SIZE / 2 + x)
        b = round(SIZE / 2 - y)
        dot([a - 6, b - 6, a + 6, b + 6], fill=(15, 85, 166))
        draw.text((a + side * 11, b), name, font=FONT, anchor="lm" if side == 1 else "rm", fill=(32, 39, 46))
    im.save(path, quality=rng.randrange(70, 97))


def evaluate(path, scene, negative):
    town, state, center, gain, sites, seed = scene
    render(path, scene, negative)
    start = perf_counter()
    r = run_pipeline(path, options=PipelineOptions(ocr_cache=False, allow_tesseract_fallback=False))
    elapsed = perf_counter() - start
    error = None
    if r.geojson:
        t = r.georeference.transform

        def distance(x, y):
            predicted = complex(*lonlat_to_mercator(*pixel_to_lonlat(x, y, SIZE, SIZE, t)))
            return abs(predicted - center - gain * complex(x - SIZE / 2, SIZE / 2 - y)) / abs(gain)

        error = round(float(max(distance(i, j) for i in (0, SIZE) for j in (0, SIZE))), 2)
    return {
        "town": town,
        "state": state,
        "seed": seed,
        "negative": negative,
        "sites": len(sites),
        "read": len(r.labels),
        "status": r.status,
        "ms": round(elapsed * 1000, 1),
        "error": error,
        "fit": r.summary.get("georeference"),
        "passed": (not r.geojson if negative else error is not None and error < 24),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--seed", type=int, default=43914)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    os.environ["MAP_BOUNDARY_BLOCK_NETWORK"] = "1"
    args.out.parent.mkdir(exist_ok=True, parents=True)
    results = []
    with TemporaryDirectory() as folder, args.out.open("w") as stream:
        for scene in scenes(args.count, args.seed):
            for variant in (None, "mirror", "shuffle"):
                row = evaluate(Path(folder) / "scene.jpg", scene, variant)
                results.append(row)
                print(json.dumps(row), file=stream, flush=True)
    for variant in (None, "mirror", "shuffle"):
        rows = [r for r in results if r["negative"] == variant]
        print(
            variant or "ordinary",
            sum(r["passed"] for r in rows),
            "/",
            len(rows),
            "exports",
            sum(r["status"] == "complete" for r in rows),
            "ms p50/p95",
            np.round(np.percentile([r["ms"] for r in rows], [50, 95])),
        )


if __name__ == "__main__":
    main()
