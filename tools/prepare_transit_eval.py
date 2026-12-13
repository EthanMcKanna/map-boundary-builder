"""Rebuild 53 transit map and zone pairs from pinned public PDF editions.

For offline evaluation only. Requires Poppler tools and PyMuPDF. The artwork
indices and PDF operators below apply only to these hash-checked editions.
Do not use this script on arbitrary or uploaded PDF files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import pymupdf as pdf
from PIL import Image

from map_boundary_builder.image_io import rasterize_svg_to_png

SOURCES = Path(__file__).resolve().parents[1] / "benchmarks" / "transit-sources.json"

# Map-panel bounds in page points and the zone's fill paths on page two.
PANELS = {
    "pace0": [("p0", [35], (182, 24, 792, 485))],
    "pace1": [("p1", [2], (0, 0, 674, 488))],
    "pace2": [("p2", [17], (208, 104, 790, 486))],
    "pace3": [("p3", [1], (260, 0, 792, 479))],
    "pace4": [("p4", [1], (233, 12, 585, 462))],
    "via": [
        ("v0", [49, 44], (743, 39, 1044, 318)),
        ("v1", [1498], (469, 39, 737, 318)),
        ("v2", [10495], (469, 345, 737, 617)),
        ("v3", [15688], (743, 345, 1044, 617)),
    ],
}


def save(root, name, truth, image=None):
    if not 0.03 < truth.mean() < 0.8:
        raise ValueError(f"Check source artwork for {name}")
    if image is not None:
        Image.fromarray(image).save(root / f"{name}.png")
    Image.fromarray(truth.astype(np.uint8) * 255).save(root / f"{name}-truth.png")


def capmetro(path, root):
    """Separate the original orange vector paths from roads, symbols and text."""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        subprocess.run(
            [
                "pdftoppm",
                "-jpeg",
                "-jpegopt",
                "quality=90",
                "-scale-to",
                "1550",
                "-singlefile",
                path,
                root / path.stem,
            ],
            check=True,
            timeout=30,
        )
        subprocess.run(
            ["pdftocairo", "-svg", path, base / "page.svg"], check=True, timeout=30
        )
        s = (base / "page.svg").read_text()
        ink = re.compile(r'fill="rgb\((?:100|98[0-9.]+)%, 8[0-9.]+%, [456][0-9.]+%\)"')
        paths = [
            p for p in re.findall("<path [^>]+>", s) if len(p) > 200 and ink.search(p)
        ]
        header = re.search("<svg [^>]+>", s)
        if not paths or not header:
            raise ValueError(path)
        (base / "zone.svg").write_text(header.group(0) + "".join(paths) + "</svg>")
        rasterize_svg_to_png(base / "zone.svg", base / "zone.png", max_dimension=1550)
        with (
            Image.open(root / (path.stem + ".jpg")) as page,
            Image.open(base / "zone.png") as zone,
        ):
            truth = (
                np.asarray(
                    zone.convert("RGBA")
                    .getchannel("A")
                    .resize(page.size, Image.Resampling.NEAREST)
                )
                > 127
            )
    # Small legend squares and, in one edition, disconnected header artwork.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(truth.astype(np.uint8))
    keep = stats[:, 4] >= 800
    keep[0] = False
    if path.stem == "aus06":
        keep &= stats[:, 1] + stats[:, 3] >= 0.21 * truth.shape[0]
    save(root, path.stem, keep[labels])


def render(page, clip, rotate=False):
    pix = page.get_pixmap(
        matrix=pdf.Matrix(3, 3) if rotate else pdf.Matrix(2, 2), clip=pdf.Rect(clip)
    )
    array = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    return np.rot90(array, -1) if rotate else array


def vector_panel(path, root, name, indices, bounds):
    with pdf.open(path) as doc:
        page = doc[1]
        paths = page.get_drawings()
        rotate = path.stem == "via"
        image = render(page, bounds, rotate)
        blank = doc.new_page(width=page.rect.width, height=page.rect.height)
        for index in indices:
            shape = blank.new_shape()
            for command, *args in paths[index]["items"]:
                if command == "re":
                    shape.draw_rect(args[0])
                else:
                    {
                        "l": shape.draw_line,
                        "c": shape.draw_bezier,
                        "qu": shape.draw_quad,
                    }[command](*args)
            shape.finish(color=None, fill=(0, 0, 0), even_odd=True)
            shape.commit()
        truth = render(blank, bounds, rotate)[:, :, 0] < 128
        if name == "p0":
            # This brochure draws a hollow border around a single zone.
            outlines = cv2.findContours(
                truth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]
            truth = (
                cv2.drawContours(np.zeros(truth.shape, np.uint8), outlines, -1, 1, -1)
                > 0
            )
        save(root, name, truth, image)


def golink(page, root):
    # GoLink uses tiled gradients clipped to service boundaries. Identify
    # the warm tiles in the PDF resources before rendering or segmentation.
    names = set()
    doc = page.parent
    for resource in page.get_images():
        pix = pdf.Pixmap(doc, resource[0])
        if pix.n == 3:
            r, g, b = (
                np.frombuffer(pix.samples, np.uint8).reshape(-1, 3)[::31].astype(int).T
            )
            if np.mean((r - b >= 3) & (r > 220) & (r >= g)) > 0.65:
                names.add(resource[7].encode())
    bottom = min([r.y0 for r in page.search_for("LEGEND") if r.y0 > 245] or [390])
    bounds = (0, 27, 504, round(bottom - 9))
    image = render(page, bounds)
    # Preserve the clipping paths, discard text and linework, and paint
    # only the selected tiles in black. The source PDF stays unchanged.
    data = re.sub(
        rb"\bBT\b.*?\bET\b|/\w+\s+sh\b", b" ", page.read_contents(), flags=re.DOTALL
    )
    data = re.sub(rb"(?<!\S)[fsSbBF]\*?(?!\S)", b"n", data)
    data = re.sub(
        rb"/(\w+)\s+Do\b",
        lambda m: b"0 g 0 0 1 1 re f" if m[1] in names else b" ",
        data,
    )
    ref = doc.get_new_xref()
    doc.update_object(ref, "<<>>")
    doc.update_stream(ref, data)
    page.set_contents(ref)
    save(root, f"d{page.number}", render(page, bounds)[:, :, 0] < 128, image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    for target in (args.out, args.cache):
        target.mkdir(parents=True, exist_ok=True)
    for row in json.loads(SOURCES.read_text()):
        key = row["id"]
        path = args.cache / (key + ".pdf")
        if not path.exists():
            with urlopen(row["url"], timeout=45) as response:
                data = response.read(40_000_000)
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Source edition changed for {key}")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Check cached edition for {key}")
        if key == "dart":
            with pdf.open(path) as doc:
                for i in range(10, 42):
                    golink(doc[i], args.out)
        elif key in PANELS:
            for panel in PANELS[key]:
                vector_panel(path, args.out, *panel)
        else:
            capmetro(path, args.out)


if __name__ == "__main__":
    main()
