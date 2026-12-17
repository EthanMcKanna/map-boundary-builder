"""Paired maps with foreground lettering, exclusions and embedded islands.

Each family has the same background, outline, typography and encoding. Only
the paint under a label changes. Score the exported rings independently of
the filled pixel count. Even many erroneous holes can have almost no impact
on whole-map IoU.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon

from map_boundary_builder import atlas
from map_boundary_builder.segment import segment_image

LAYERS = ("labels", "pin", "open", "ring", "island")
SYMBOLS = ("marker", "shield", "station", "marker-gap", "shield-gap", "station-gap")
STYLES = ("night", "light", "flat", "subtle")
NEUTRAL_STYLES = ("chalk", "graphite")
WORDS = (
    "North End",
    "Dunbar",
    "Old Town",
    "University",
    "The Heights",
    "Upper Bay",
    "Rock Creek",
    "Riverside",
    "Park Hills",
    "Lake View",
    "East Village",
    "Newport",
)
ACCENTS = (
    (252, 66, 89),
    (31, 150, 246),
    (17, 186, 132),
    (208, 85, 231),
    (247, 135, 35),
)


@lru_cache(maxsize=96)
def _font(size):
    return ImageFont.load_default(size=size)


def _paper(rng, w, h, dark):
    base = np.array([27, 33, 42] if dark else [239, 239, 235], np.int16)
    image = np.full((h, w, 3), base, np.uint8)
    green = (27, 52, 47) if dark else (210, 229, 202)
    for _ in range(32):
        x, y = rng.integers([w, h])
        axes = tuple(rng.integers([10, 5], [w // 9, h // 12]))
        cv2.ellipse(image, (x, y), axes, int(rng.integers(180)), 0, 360, green, -1, cv2.LINE_AA)
    tile = atlas.tile(rng.choice(list(atlas.entries())))
    span = int(rng.integers(450, 1310))
    x, y = rng.integers(0, len(tile) - span, 2)
    crop = tile[y : y + span, x : x + span]
    streets = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
    depth = (streets.astype(np.float32) - np.median(streets)) * (1 if dark else -0.7)
    image = np.uint8(np.clip(image + depth[..., None], 0, 255))
    for _ in range(6):
        points = rng.integers([0, 0], [w, h], (3, 2)).astype(np.int32)
        cv2.polylines(
            image,
            [points],
            False,
            (74, 84, 101) if dark else (253, 253, 250),
            int(rng.integers(1, 5)),
            cv2.LINE_AA,
        )
    return image


def _polygon(rng, cx, cy, rx, ry, count, jitter):
    angles = np.arange(count) * 2 * np.pi / count + rng.uniform(0, 2 * np.pi)
    r = rng.uniform(1 - jitter, 1 + jitter, count)
    return np.rint(
        np.stack([cx + rx * np.cos(angles) * r, cy + ry * np.sin(angles) * r], axis=1)
    ).astype(np.int32)


def _symbol(image, kind, anchor, side, accent):
    """Map furniture can share the exact hue of a service area."""
    x, y = anchor
    r = max(7, round(side * 0.021))
    white = (253, 253, 253)
    if kind == "marker":
        red = (233, 66, 58)
        cv2.fillConvexPoly(
            image, np.int32([(x - r, y), (x + r, y), (x, y + 2 * r)]), red, cv2.LINE_AA
        )
        cv2.circle(image, anchor, r, red, -1, cv2.LINE_AA)
        cv2.circle(image, anchor, round(r * 0.42), white, -1, cv2.LINE_AA)
    elif kind == "shield":
        poly = np.int32(
            [(x - r, y - r), (x + r, y - r), (x + r, y + r // 2), (x, y + r), (x - r, y + r // 2)]
        )
        cv2.fillConvexPoly(image, poly, (39, 89, 178), cv2.LINE_AA)
        cv2.polylines(image, [poly], True, white, max(1, r // 9), cv2.LINE_AA)
        cv2.putText(
            image,
            "35",
            (x - round(0.8 * r), y + round(0.3 * r)),
            0,
            r / 25,
            white,
            max(1, r // 8),
            cv2.LINE_AA,
        )
    else:
        cv2.circle(image, anchor, r, white, -1, cv2.LINE_AA)
        cv2.circle(image, anchor, round(r * 0.79), accent, -1, cv2.LINE_AA)
        cv2.circle(image, anchor, round(r * 0.43), white, -1, cv2.LINE_AA)


def family(seed, style, *, symbols=False, thumbnail=False):
    """Render all variants before JPEG encoding. The truth precedes annotation."""
    rng = np.random.default_rng(seed)
    dark = style in ("night", "chalk") or (style in ("subtle", "flat") and bool(seed % 2))
    w = int(rng.choice([470, 620, 760, 912, 1240]))
    h = round(w * rng.uniform(0.71, 1.07))
    side = min(w, h)
    background = _paper(rng, w, h, dark)
    accent = ACCENTS[int(rng.integers(len(ACCENTS)))]
    if style in NEUTRAL_STYLES:
        gray = cv2.cvtColor(background, cv2.COLOR_RGB2GRAY)
        background = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        accent = (239,) * 3 if dark else (35,) * 3
    alpha = rng.uniform(*{"subtle": (0.13, 0.22), "flat": (0.26, 0.56)}.get(style, (0.19, 0.38)))
    stroke = max(1, round(side * rng.uniform(0.002, 0.006)))
    shell = _polygon(rng, w * 0.5, h * 0.5, w * 0.405, h * 0.413, int(rng.integers(8, 22)), 0.157)
    cx, cy = int(w * 0.48), int(h * 0.49)
    radius = int(side * rng.uniform(0.062, 0.107))
    gap = _polygon(rng, cx, cy, radius * 1.3, radius, 9, 0.14)
    isle = _polygon(rng, cx, cy, radius * 0.46, radius * 0.39, 8, 0.14)

    layer = Image.new("RGBA", (w, h))
    draw = ImageDraw.Draw(layer)
    stroke_color = (9, 15, 22) if dark else (253, 253, 253)
    letters = (191, 205, 216) if dark else (49, 60, 72)
    offset = rng.uniform(-0.03, 0.03)
    for i, (x, y) in enumerate(
        (
            (0.29, 0.28),
            (0.63, 0.22),
            (0.42, 0.73),
            (0.79, 0.43),
            (0.65, 0.81),
            (0.18, 0.55),
            (0.91, 0.54),
            (0.28, 0.64),
            (0.74, 0.65),
            (0.1, 0.12),
            (0.48, 0.49),
        )
    ):
        size = max(
            10,
            round(side * (rng.uniform(0.021, 0.038) if i != 10 else rng.uniform(0.032, 0.052))),
        )
        weight = max(1, round(size * rng.uniform(0.055, 0.14)))
        draw.text(
            (w * x, h * (y + (offset if i != 10 else 0))),
            rng.choice(WORDS) if i != 10 else "Central",
            anchor="mm",
            fill=letters,
            stroke_fill=stroke_color,
            stroke_width=weight,
            font=_font(size),
        )
    quality = int(rng.choice([0, 0, 0, 91, 78, 60]))
    if thumbnail:
        # Render at the normal map resolution before downsampling. Text,
        # the outline and the base map are all mixed into the same pixels.
        short = int(rng.choice([132, 160, 192, 240, 320]))
        dims = round(w * short / side), round(h * short / side)
        scale = np.array([dims[0] / w, dims[1] / h])
        quality = int(rng.choice([0, 92, 74, 56, 48]))
    for kind in SYMBOLS if symbols else LAYERS:
        rings = [shell]
        if kind in ("open", "ring", "island") or kind.endswith("-gap"):
            rings.append(gap)
        if kind == "island":
            rings.append(isle)
        truth = cv2.fillPoly(np.zeros((h, w), np.uint8), rings, 1)
        image = background.copy()
        shade = cv2.addWeighted(image, 1 - alpha, np.full_like(image, accent), alpha, 0)
        cv2.copyTo(shade, truth, image)
        if style != "flat":
            cv2.polylines(
                image,
                [shell] if kind == "open" else rings,
                True,
                accent,
                stroke,
                cv2.LINE_AA,
            )
        overlay = Image.fromarray(image)
        overlay.paste(layer, mask=layer.getchannel("A"))
        image = np.array(overlay)
        if kind == "pin":
            r = max(9, round(0.032 * side))
            dot = (int(0.60 * w), int(0.355 * h))
            cv2.circle(image, dot, r, (20, 132, 246), -1, cv2.LINE_AA)
            cv2.circle(image, dot, round(0.81 * r), stroke_color, -1, cv2.LINE_AA)
            cv2.circle(image, dot, round(0.29 * r), letters, -1, cv2.LINE_AA)
        if symbols:
            anchor = (cx, cy) if len(rings) > 1 else (int(w * 0.6), int(h * 0.355))
            _symbol(image, kind.split("-")[0], anchor, side, accent)
        if thumbnail:
            image = cv2.resize(image, dims, interpolation=cv2.INTER_AREA)
            truth = cv2.resize(truth, dims, interpolation=cv2.INTER_NEAREST_EXACT)
            rings = [(points + 0.5) * scale - 0.5 for points in rings]
        if quality:
            data = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
        yield kind, image, truth, rings, quality


def evaluate(image, truth, rings):
    """Count topology errors on the geometry the user would download."""
    t = perf_counter()
    try:
        result = segment_image(image)
    except ValueError:
        return {"passed": False, "method": None, "ms": round((perf_counter() - t) * 1000, 2)}
    ms = round((perf_counter() - t) * 1000, 2)
    output = result.pixel_geometry
    parts = sorted(shapely.get_parts(output), key=lambda p: -p.area)
    holes = [Polygon(ring) for part in parts for ring in part.interiors]
    iou = float((result.mask & truth).sum() / (result.mask | truth).sum())
    expected_holes = int(len(rings) > 1)
    correct_parts = len(parts) == 1 + int(len(rings) > 2)
    correct_holes = len(holes) == expected_holes
    exclusion_iou = None
    if expected_holes:
        gap = Polygon(rings[1])
        exclusion_iou = max(
            (h.intersection(gap).area / h.union(gap).area for h in holes), default=0
        )
        correct_holes &= exclusion_iou >= 0.66
        if len(rings) > 2:
            isle = Polygon(rings[2])
            correct_parts &= any(
                p.intersection(isle).area / p.union(isle).area >= 0.50 for p in parts[1:]
            )
    error = parts[0].exterior.hausdorff_distance(Polygon(rings[0]).exterior) / min(truth.shape)
    return {
        "method": result.diagnostics["method"],
        "ms": ms,
        "choices": 1 + len(result.alternatives),
        "iou": round(iou, 5),
        "parts": len(parts),
        "holes": len(holes),
        "parts_ok": bool(correct_parts),
        "holes_ok": bool(correct_holes),
        "exclusion_iou": round(exclusion_iou, 5) if expected_holes else None,
        "boundary_error": round(error, 5),
        "passed": bool(
            correct_parts
            and correct_holes
            and not result.alternatives
            and iou >= 0.95
            and error <= 0.04
            and output.is_valid
        ),
    }


def summary(name, rows):
    if rows:
        print(
            name,
            len(rows),
            "passed",
            sum(r["passed"] for r in rows),
            "one choice",
            sum(r.get("choices") == 1 for r in rows),
            "holes",
            sum(r.get("holes_ok", False) for r in rows),
            "parts",
            sum(r.get("parts_ok", False) for r in rows),
            "mean IoU",
            round(np.mean([r.get("iou", 0.0) for r in rows]), 4),
            "median ms",
            round(np.median([r["ms"] for r in rows]), 2),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--styles", choices=STYLES + NEUTRAL_STYLES, nargs="+", default=STYLES)
    p.add_argument(
        "--symbols", action="store_true", help="Draw symbols over tint and real exclusions"
    )
    p.add_argument(
        "--thumbnail", action="store_true", help="Test downsizing and JPEG recompression"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    rows = []
    rng = np.random.default_rng(args.seed)
    with args.out.open("w") as out:
        for _ in range(args.rounds):
            for style in args.styles:
                seed = int(rng.integers(0, 2**32))
                for case, image, truth, rings, quality in family(
                    seed, style, symbols=args.symbols, thumbnail=args.thumbnail
                ):
                    row = dict(
                        style=style,
                        seed=seed,
                        case=case,
                        width=image.shape[1],
                        quality=quality,
                        **evaluate(image, truth, rings),
                    )
                    rows.append(row)
                    print(json.dumps(row), file=out)
    for k in (*args.styles, *(SYMBOLS if args.symbols else LAYERS), "all"):
        summary(k, [r for r in rows if k in (r["style"], r["case"], "all")])


if __name__ == "__main__":
    main()
