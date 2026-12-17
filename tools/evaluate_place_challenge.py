"""End-to-end OCR and camera checks outside the street atlas.

Render named towns from the bundled GeoNames table on an invented street
background. Both the evaluator and matcher use that table, so this measures
recovery from labels and distractors, not the accuracy of the gazetteer.
Negative controls reflect the positions or permute the labels, leaving all letters readable.

Run offline with python -m tools.evaluate_place_challenge --seed 61832 --out out/places.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from map_boundary_builder import pipeline
from map_boundary_builder.georef_transform import lonlat_to_mercator, pixel_to_lonlat

PACKAGE = Path(pipeline.__file__).resolve().parent
WIDTH, HEIGHT = 960, 720


def printed_names(rows):
    """Resolve aliases once and choose printable Latin names for the test font."""
    seen = set()
    for name, lon, lat, pop, region in rows:
        if (lon, lat) in seen:
            continue
        seen.add((lon, lat))
        visible = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
        if len(visible) < 0.8 * len(name) or not 5 <= len(visible) <= 18:
            continue
        x, y = lonlat_to_mercator(int(lon) / 1e5, int(lat) / 1e5)
        yield visible, complex(x, y), int(pop), region.partition(".")[0]


def observations(table="places"):
    with gzip.open(PACKAGE / (table + ".tsv.gz"), "rt") as f:
        yield from printed_names(line.rstrip().split("\t")[1:6] for line in f)


def site_names(archive):
    # Render from the source dump independently of the production lookup.
    from tools.build_places import key
    from tools.build_site_index import public_sites

    rows = []
    for name, alias, x, y, region in public_sites(archive):
        tokens = [t for t in (key(name), key(alias)) if 5 <= len(t.encode()) <= 96 and not t.isdecimal()]
        if tokens:
            rows.append((min(tokens), name, round(1e5 * x), round(1e5 * y), 0, region))
    yield from printed_names(r[1:] for r in sorted(rows))


def local_spellings():
    """Include both traditional and simplified forms when present."""
    with gzip.open(PACKAGE / "aliases.tsv.gz", "rt") as f:
        for line in f:
            token, _, x, y, pop, region, _ = line.rstrip().split("\t")
            if region.startswith("CN.") and re.fullmatch(r"[\u3400-\u9fff]{2,6}", token):
                point = complex(*lonlat_to_mercator(int(x) / 1e5, int(y) / 1e5))
                yield token, point, int(pop), region[:2]


def scenes(seed, count, neighborhoods=False, *, han=False, sites=None, villages=False):
    if sites:
        neighborhoods = True
    rng = random.Random(seed)
    if han:
        items = list(local_spellings())
        rng.shuffle(items)
        centers = list({row[1]: row for row in items}.values())
    else:
        items = (
            list(site_names(sites))
            if sites
            else list(
                observations(
                    "villages" if villages else "neighborhoods" if neighborhoods else "places"
                )
            )
        )
        centers = [
            item
            for item in (observations() if neighborhoods or villages else items)
            if item[2] >= 75000
        ]
    world = np.array([p for _, p, *_ in items])
    rng.shuffle(centers)
    with np.load(PACKAGE / "road_atlas.npz") as archive:
        metadata = json.loads(str(archive["metadata"]))
    atlas = [complex(*lonlat_to_mercator(*t["center"])) for t in metadata["cities"]]
    countries = Counter()
    for name, center, _, country in centers:
        if (not han and countries[country] >= max(1, math.ceil(count / 25))) or any(
            abs(center - p) < 180000 for p in atlas
        ):
            continue
        if han:
            mpp, tilt = rng.uniform(155.0, 450.0), rng.uniform(-0.24, 0.24)
        else:
            mpp = rng.uniform(10.0, 36.0) if neighborhoods else rng.uniform(65.0, 190.0)
            tilt = math.radians(rng.uniform(-14, 14))
        gain = mpp * complex(math.cos(tilt), math.sin(tilt))
        delta = (world - center) / gain
        nearby = np.flatnonzero((abs(delta.real) < 0.422 * WIDTH) & (abs(delta.imag) < 0.437 * HEIGHT))
        if han:
            nearby = np.flatnonzero((abs(delta.real) <= 411) & (abs(delta.imag) <= 287) & (abs(delta) >= 1))
        rows = []
        for j in sorted(nearby, key=lambda k: -items[k][2]):
            caption = items[j][0]
            if caption == name:
                continue  # withhold the central city on purpose
            u, v = delta[j].real, -delta[j].imag
            spacing, height = (14, 56) if han else (6, 46)
            if any(
                (abs(u - x) < spacing * (len(caption) + len(s)) + 22 and abs(v - y) < height) or s == caption
                for x, y, s in rows
            ):
                continue
            rows.append((u, v, caption))
            if len(rows) == 11:
                break
        if len(rows) < (8 if han else 9) or min(np.ptp(np.asarray([r[:2] for r in rows]), axis=0)) < 300:
            continue
        countries[country] += 1
        yield name, country, center, gain, rows, rng.getrandbits(32)
        if sum(countries.values()) == count:
            return
    raise ValueError("Insufficient separated town clusters")


def mixed_scenes(seed, count, sites):
    """Withhold the city and split four or five labels between two sources."""
    rng = random.Random(seed)
    towns = list(observations())
    centers = [row for row in towns if row[2] >= 55_000]
    rng.shuffle(centers)
    groups = []
    for entries in [list(site_names(sites)), [*observations("neighborhoods"), *towns]]:
        entries.sort(key=lambda item: item[1].real)
        groups.append((entries, np.array([r[1] for r in entries])))
    with np.load(PACKAGE / "road_atlas.npz") as archive:
        metadata = json.loads(str(archive["metadata"]))
    atlas = [complex(*lonlat_to_mercator(*t["center"])) for t in metadata["cities"]]
    countries = Counter()
    n = 0
    for name, center, _, country in centers:
        if countries[country] >= max(1, math.ceil(count / 20)) or any(
            abs(center - p) < 180000 for p in atlas
        ):
            continue
        tilt = math.radians(rng.uniform(-14, 14))
        gain = rng.uniform(15, 52) * complex(math.cos(tilt), math.sin(tilt))
        rows = []
        quota = ((2, 2), (2, 3), (1, 3))[n % 3]
        for wanted, (entries, world) in zip(quota, groups):
            reach = 610 * abs(gain)
            lo, hi = np.searchsorted(world.real, [center.real - reach, center.real + reach])
            delta = (world[lo:hi] - center) / gain
            nearby = np.flatnonzero((abs(delta.real) < 385) & (abs(delta.imag) < 295))
            rng.shuffle(nearby)
            for j in nearby:
                caption = entries[lo + j][0]
                u, v = delta[j].real, -delta[j].imag
                if (
                    caption == name
                    or abs(delta[j]) < 8
                    or any(
                        caption == other
                        or (abs(u - x) < 6 * (len(caption) + len(other)) + 22 and abs(v - y) < 53)
                        for x, y, other in rows
                    )
                ):
                    continue
                rows.append((u, v, caption))
                wanted -= 1
                if not wanted:
                    break
            if wanted:
                break
        if len(rows) < sum(quota) or min(np.ptp(np.asarray([r[:2] for r in rows]), axis=0)) < 255:
            continue
        countries[country] += 1
        yield name, country, center, gain, rows, rng.getrandbits(32)
        n += 1
        if n == count:
            return
    raise ValueError("Insufficient separated site and town clusters")


def render_svg(path, rows, seed, negative):
    """Text remains editable. Shifts of the origin must not move the camera."""
    from xml.sax.saxutils import escape

    rng = random.Random(seed)
    chunks = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-100 -50 {WIDTH} {HEIGHT}">',
        '<g transform="translate(-100 -50)">',
        (
            '<path fill="#8ec2e2" d="M92 319L190 182 393 134 610 217 725 168 801 357'
            ' 712 554 514 526 412 617 176 513Z"/>'
        ),
    ]
    for _ in range(45):
        x, y = rng.randrange(WIDTH), rng.randrange(HEIGHT)
        chunks.append(
            f'<path fill="none" stroke="#cecfd6" d="M{x - 160} {y - 72}l96 72 226 {rng.randrange(-35, 35)}"/>'
        )
    chunks.append(
        f'<g transform="translate({WIDTH / 2} {HEIGHT / 2})" font-family="sans-serif" text-anchor="middle">'
    )
    offset = rng.randrange(1, len(rows)) if negative == "shuffled" else 0
    for i, (x, y, _) in enumerate(rows):
        caption = escape(rows[(i + offset) % len(rows)][2])
        a = -x if negative == "reflected" else x
        chunks.append(f'<text x="{a}" y="{y + 6}" font-size="{rng.randint(17, 21)}">{caption}</text>')
    chunks.append("</g></g></svg>")
    path.write_text("".join(chunks), encoding="utf-8")


def render(path, rows, seed, negative, font_path=None):
    if path.suffix == ".svg":
        return render_svg(path, rows, seed, negative)
    rng = random.Random(seed)
    dark = rng.random() < 0.4
    paper, ink, road, tint = (
        ((38, 40, 46), (245, 245, 241), (74, 75, 79), (41, 106, 127))
        if dark
        else ((243, 243, 240), (36, 40, 46), (211, 213, 212), (148, 195, 238))
    )
    im = Image.new("RGB", (WIDTH, HEIGHT), paper)
    draw = ImageDraw.Draw(im)
    draw.polygon(
        [
            (92, 319),
            (190, 182),
            (393, 134),
            (610, 217),
            (725, 168),
            (801, 357),
            (712, 554),
            (514, 526),
            (412, 617),
            (176, 513),
        ],
        tint,
    )
    for _ in range(45):
        x, y = rng.randrange(WIDTH), rng.randrange(HEIGHT)
        draw.line([(x - 160, y - 72), (x - 64, y), (x + 162, y + rng.randrange(-34, 35))], road, width=2)
    if negative == "shuffled":
        offset = random.Random(seed).randrange(1, len(rows))
        rows = [(x, y, rows[(j + offset) % len(rows)][2]) for j, (x, y, _) in enumerate(rows)]
    for x, y, s in rows:
        a = int(WIDTH / 2 + (-x if negative == "reflected" else x))
        b = int(HEIGHT / 2 + y)
        draw.ellipse((a - 2, b - 2, a + 2, b + 2), ink)
        size = rng.randint(16, 21)
        font = (
            ImageFont.truetype(str(font_path), size + 5) if font_path else ImageFont.load_default(size=size)
        )
        draw.text((a, b + rng.choice((-13, 13))), s, font=font, anchor="mm", fill=ink)
    draw.text((36, 22), "Service zone", fill=ink, font=ImageFont.load_default(size=26))
    im.save(path, quality=rng.randint(52, 92))


# Pixel sizes before rotating and JPEG-encoding labels. Keep the camera
# angle and text baseline distinct, as on rotated phone screenshots.
TYPE_SIZES = {
    "tiny": (9, 12),
    "slant": (14, 18),
    "phone": (11, 15),
    "gap": (12, 17),
    "tilted": (11, 15),
    "washed": (12, 16),
}


def render_micro(path, scene, negative, style):
    _, _, _, gain, rows, seed = scene
    rng = random.Random(seed)
    dark = rng.random() < 0.5
    paper, ink, road, tint, river = (
        ((38, 40, 46), (233, 236, 231), (74, 75, 79), (41, 106, 127), (39, 84, 120))
        if dark
        else ((243, 243, 240), (53, 59, 61), (206, 207, 203), (171, 209, 239), (139, 189, 219))
    )
    im = Image.new("RGB", (WIDTH, HEIGHT), paper)
    draw = ImageDraw.Draw(im)
    draw.line(
        [(0, 199), (212, 130), (287, 163), (376, 152), (612, 402), (913, 408), (986, 475)], river, width=10
    )
    draw.polygon(
        [
            (92, 319),
            (190, 182),
            (393, 134),
            (610, 217),
            (725, 168),
            (801, 357),
            (712, 554),
            (514, 526),
            (412, 617),
            (176, 513),
        ],
        tint,
    )
    for _ in range(280):
        x, y = rng.randrange(WIDTH), rng.randrange(HEIGHT)
        draw.line(
            [(x - 90, y - 76), (x - 34, y), (x + 144, y + rng.randrange(-34, 35))],
            road,
            width=1 if rng.random() < 0.9 else 3,
        )
    if negative == "shuffled":
        offset = random.Random(seed).randrange(1, len(rows))
        rows = [(x, y, rows[(j + offset) % len(rows)][2]) for j, (x, y, _) in enumerate(rows)]
    for x, y, text in rows:
        a = int(WIDTH / 2 + (-x if negative == "reflected" else x))
        b = int(HEIGHT / 2 + y)
        s = rng.randint(*TYPE_SIZES[style])
        angle = (
            math.degrees(np.angle(gain)) * 1.2 + (1 if np.angle(gain) > 0 else -1) * 18
            if style in ("slant", "tilted")
            else 0.0
        )
        yoff = rng.choice((-1, 1)) * (s // 2 + 6)
        if style in ("slant", "gap", "tiny", "tilted"):
            draw.ellipse((a - 2, b - 2, a + 2, b + 2), ink)
        word = text
        if style == "gap":
            word = " ".join(text.upper())
        if style in ("phone", "washed"):
            yoff = rng.randint(-3, 3)
        c = tuple((x * 4 + y * 6) // 10 for x, y in zip(ink, paper)) if style == "washed" else ink
        box = Image.new("RGBA", (300, 120))
        e = ImageDraw.Draw(box)
        font = ImageFont.load_default(size=s)
        e.text(
            (150, 60),
            word,
            font=font,
            anchor="mm",
            fill=c,
            stroke_width=(0 if style in ("tilted", "tiny", "phone", "washed") else 1),
            stroke_fill=paper,
        )
        if angle:
            box = box.rotate(angle, resample=Image.Resampling.BICUBIC)
        u = int(a + yoff * math.sin(math.radians(angle)))
        v = int(b + yoff * math.cos(math.radians(angle)))
        im.paste(box, (u - 150, v - 60), box)
    for _ in range(9):
        t = rng.choice(
            ["LAKE", "Route 32", "HWY", "Central", "St", "River", "Ridge", "I-10", "Airport", "Hill", "Park"]
        )
        draw.text(
            (rng.randint(22, 900), rng.randint(42, 670)),
            t,
            fill=ink,
            font=ImageFont.load_default(size=rng.randint(10, 15)),
        )
    draw.text((36, 22), "Coverage", fill=ink, font=ImageFont.load_default(size=22))
    im.save(path, quality=rng.randint(39, 72))


def corner_error(t, center, gain, width, height):
    """Worst pixel-equivalent displacement from an independent reference camera."""
    distances = []
    for x in (0, width):
        for y in (0, height):
            observed = complex(*lonlat_to_mercator(*pixel_to_lonlat(x, y, width, height, t)))
            expected = center + gain * complex(x - width / 2, height / 2 - y)
            distances.append(abs(observed - expected) / abs(gain))
    return max(distances)


def evaluate(path, scene, negative, font_path=None, style="standard", turn=0):
    name, country, center, gain, rows, seed = scene
    if style == "standard":
        render(path, rows, seed, negative, font_path)
    else:
        render_micro(path, scene, negative, style)
    width, height = WIDTH, HEIGHT
    if turn:
        # Turn the *entire* completed map, including its type. Validate the
        # corners against the independently rotated ground truth camera.
        with Image.open(path) as source:
            turned = source.transpose(
                Image.Transpose.ROTATE_90 if turn > 0 else Image.Transpose.ROTATE_270
            )
        turned.save(path, quality=94)
        width, height = HEIGHT, WIDTH
        gain *= -1j if turn > 0 else 1j
    options = pipeline.PipelineOptions(ocr_cache=False, allow_tesseract_fallback=False)
    start = perf_counter()
    result = pipeline.run_pipeline(path, options=options)
    ms = (perf_counter() - start) * 1000
    exported = result.status == "complete" and result.geojson is not None
    error = None
    if exported:
        error = round(corner_error(result.georeference.transform, center, gain, width, height), 2)
    passed = (not exported) if negative else exported and error <= 0.05 * WIDTH
    georef = result.summary.get("georeference") or {}
    known = {re.sub(r"\W", "", label.text).lower() for label in result.labels}
    exact = sum(re.sub(r"\W", "", text).lower() in known for _, _, text in rows)
    return {
        "style": style,
        "turn": turn,
        "exact": exact,
        "labels": len(rows),
        "prediction": result.summary.get("city"),
        "city_basis": georef.get("city_basis"),
        "source": georef.get("source"),
        "town": name,
        "country": country,
        "seed": seed,
        "negative": negative,
        "status": result.status,
        "reason": result.reason,
        "mode": result.summary.get("ocr_mode"),
        "controls": georef.get("control_points"),
        "worst_px": error,
        "passed": passed,
        "ms": round(ms, 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    script = parser.add_mutually_exclusive_group()
    script.add_argument(
        "--han-font", type=Path, help="Test exact Chinese labels with the given local TrueType font"
    )
    script.add_argument(
        "--neighborhoods", action="store_true", help="Use districts within cities instead of nearby towns"
    )
    script.add_argument(
        "--villages", action="store_true", help="Use small settlements omitted from cities500"
    )
    parser.add_argument(
        "--sideways", action="store_true", help="Turn the entire map a quarter turn either way"
    )
    script.add_argument(
        "--public-sites", type=Path, help="Generate landmarks from a local GeoNames allCountries.zip"
    )
    script.add_argument(
        "--mixed-sites",
        type=Path,
        help="Combine sparse public sites from allCountries.zip with towns and districts",
    )
    parser.add_argument("--svg", action="store_true", help="Test editable text and transformed vector maps")
    parser.add_argument(
        "--styles",
        nargs="+",
        choices=["standard", *TYPE_SIZES],
        default=["standard"],
        help="Raster variations include tiny print, rotated text, letter spacing and faded labels",
    )
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=61832)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    if (args.svg or args.han_font) and args.styles != ["standard"]:
        parser.error("Raster stress styles only support the default Latin font")
    if args.svg and args.han_font:
        parser.error("--han-font only applies to raster scenes")
    if args.svg and args.sideways:
        parser.error("Whole-image rotations require raster scenes")
    os.environ["MAP_BOUNDARY_BLOCK_NETWORK"] = "1"
    args.out.parent.mkdir(exist_ok=True, parents=True)
    rows = []
    with TemporaryDirectory() as folder, args.out.open("w") as output:
        cases = (
            mixed_scenes(args.seed, args.count, args.mixed_sites)
            if args.mixed_sites
            else scenes(
                args.seed,
                args.count,
                args.neighborhoods,
                han=bool(args.han_font),
                sites=args.public_sites,
                villages=args.villages,
            )
        )
        for i, scene in enumerate(cases):
            for style in args.styles:
                for negative in (None, "reflected", "shuffled"):
                    row = evaluate(
                        Path(folder) / ("scene.svg" if args.svg else "scene.jpg"),
                        scene,
                        negative,
                        args.han_font,
                        style,
                        (1 if i % 2 else -1) if args.sideways else 0,
                    )
                    rows.append(row)
                    print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
    for style in args.styles:
        for negative in (None, "reflected", "shuffled"):
            subset = [row for row in rows if row["negative"] == negative and row["style"] == style]
            errors = [row["worst_px"] for row in subset if row["worst_px"] is not None]
            print(
                style,
                negative or "ordinary",
                sum(r["passed"] for r in subset),
                "/",
                len(subset),
                "exports",
                len(errors),
                "ms p50/p95",
                np.round(np.percentile([r["ms"] for r in subset], [50, 95])),
                "corner px p50/p95/max",
                np.round(np.percentile(errors, [50, 95, 100]), 1) if errors else "—",
            )


if __name__ == "__main__":
    main()
