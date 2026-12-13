"""Score service-zone masks and exported pixel polygons, including missing holes.

Run python -m tools.evaluate_zone_geometry --pairs DIR --out scores.json.
Each NAME-truth.png is a binary reference for NAME.jpg or NAME.png. Reference
masks should come from independent source artwork, never from model output.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from map_boundary_builder.extract import load_rgb
from map_boundary_builder.segment import segment_image


def jpeg(rgb, quality):
    encoded = cv2.imencode(
        ".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality]
    )[1]
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def examples(directory):
    for path in sorted(directory.glob("*-truth.png")):
        name = path.name.removesuffix("-truth.png")
        image = next(
            p
            for p in (directory / (name + ext) for ext in (".png", ".jpg"))
            if p.exists()
        )
        rgb = load_rgb(image)
        truth = cv2.imread(str(path), 0)
        if truth.shape != rgb.shape[:2] or not truth.any():
            raise ValueError(path)
        yield name, "original", rgb, truth > 127
        x, y, w, h = cv2.boundingRect(truth)
        pad = round(max(w, h) * 0.07)
        window = np.s_[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad]
        crop = rgb[window]
        target = truth[window]
        yield name, "crop", crop, target > 127
        for width, quality, frame in ((640, 75, 0), (900, 88, 140)):
            scale = width / max(crop.shape[:2])
            size = tuple(round(dim * scale) for dim in crop.shape[1::-1])
            small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(target, size, interpolation=cv2.INTER_LINEAR)
            if frame:
                small = cv2.copyMakeBorder(
                    small, frame, frame, 32, 32, 0, value=(22,) * 3
                )
                mask = cv2.copyMakeBorder(mask, frame, frame, 32, 32, 0)
            yield name, "phone" if frame else "jpeg", jpeg(small, quality), mask > 127


def complex_cases(seed, count, *, stress=False):
    """Known polygons independent of linework, labels, paper and codec."""
    rng = np.random.default_rng(seed)
    for i in range(count):
        side = int(rng.integers(490, 941))
        xy = lambda u, v, side=side: (round(u * side), round(v * side))
        truth = np.zeros((side, side), np.uint8)
        angle = np.arange(160) * (np.pi / 80)
        radius = 0.405 + 0.042 * np.sin(7 * angle + i) + 0.024 * np.cos(13 * angle - i)
        shell = np.column_stack((np.cos(angle), np.sin(angle))) * radius[:, None] + 0.5
        cv2.fillPoly(truth, [np.int32(shell * side)], 1)
        for j in range(1 + i % 5):
            u, v = (
                (0.5, 0.5)
                if not j
                else (
                    0.5 + 0.212 * np.sin(j * np.pi / 2),
                    0.5 + 0.212 * np.cos(j * np.pi / 2),
                )
            )
            cv2.ellipse(
                truth,
                xy(u, v),
                xy(rng.uniform(0.044, 0.084), rng.uniform(0.03, 0.065)),
                int(rng.integers(180)),
                0,
                360,
                0,
                -1,
            )
        if i % 3 == 1:
            cv2.circle(truth, xy(0.09, 0.09), round(side * 0.052), 1, -1)
        if i % 4 == 2:
            cv2.circle(truth, xy(0.5, 0.5), round(side * 0.017), 1, -1)
        rgb = np.full((*truth.shape, 3), (246, 244, 240), np.uint8)
        for j in range(38):
            a, b = rng.random(2)
            start, end = (xy(a, 0), xy(b, 1)) if j % 2 else (xy(0, a), xy(1, b))
            cv2.line(
                rgb,
                start,
                end,
                (245, 209, 115) if j % 6 == 0 else (214, 212, 207),
                3,
                cv2.LINE_AA,
            )
        color = [
            (237, 129, 97),
            (43, 142, 218),
            (140, 74, 193),
            (28, 173, 118),
            (246, 167, 29),
        ][(i // 3) % 5]
        opacity = (0.39, 0.62, 0.8)[i % 3]
        inside = truth > 0
        rgb[inside] = rgb[inside] * (1 - opacity) + np.array(color) * opacity
        style = ["ink", "fill", "thin", "fill"][i % 4]
        if style != "fill":
            contours = cv2.findContours(truth, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[
                0
            ]
            cv2.drawContours(
                rgb, contours, -1, (39, 38, 41), 4 if style == "ink" else 2, cv2.LINE_AA
            )
        for j in range(12):
            cv2.putText(
                rgb,
                "Oak Ave",
                xy(*rng.uniform(0.1, 0.88, 2)),
                0,
                0.43,
                (45, 45, 42),
                1,
                cv2.LINE_AA,
            )
        image = jpeg(rgb, int(rng.integers(65, 96)))
        if stress:
            # Re-render and transcode with the same target transform. Vary
            # polarity independently of the outline style.
            if (i // 3) % 2:
                image = cv2.bitwise_not(image)
                style += "-dark"
            rotation = cv2.getRotationMatrix2D(
                (side * 0.5, side * 0.5), (-1 if i % 3 else 1) * 4.5, 0.93
            )
            image = cv2.warpAffine(
                image, rotation, (side, side), borderMode=cv2.BORDER_REPLICATE
            )
            inside = cv2.warpAffine(truth, rotation, (side, side)) > 0
            image = jpeg(image, 70)
        yield f"generated-{seed}-{i}", style, image, inside


def iou(mask, truth):
    return float((mask & truth).sum() / (mask | truth).sum())


def mask_rings(mask, *, interior):
    contours, tree = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if tree is None:
        return []
    return [
        c
        for c, node in zip(contours, tree[0])
        if (node[3] >= 0) == interior
        and cv2.contourArea(c) >= max(120, mask.size * 0.0004)
    ]


def correspond(expected, actual):
    """Match rings one-to-one, independently of total area overlap."""
    remaining = list(actual)
    matched = 0
    for contour in expected:
        x, y, w, h = cv2.boundingRect(contour)
        target = cv2.drawContours(
            np.zeros((h, w), np.uint8), [contour], -1, 1, -1, offset=(-x, -y)
        )
        area = cv2.countNonZero(target)
        for j, other in enumerate(remaining):
            ox, oy, ow, oh = cv2.boundingRect(other)
            if ox >= x + w or oy >= y + h or ox + ow <= x or oy + oh <= y:
                continue
            candidate = cv2.drawContours(
                np.zeros_like(target), [other], -1, 1, -1, offset=(-x, -y)
            )
            intersection = cv2.countNonZero(candidate & target)
            other_area = cv2.countNonZero(
                cv2.drawContours(
                    np.zeros((oh, ow), np.uint8), [other], -1, 1, -1, offset=(-ox, -oy)
                )
            )
            if intersection >= 0.60 * (area + other_area - intersection):
                matched += 1
                remaining.pop(j)
                break
    return matched


def score(name, variant, rgb, truth):
    start = time.perf_counter()
    try:
        result = segment_image(rgb)
    except ValueError:
        result = None
    elapsed = time.perf_counter() - start
    painted = np.zeros(truth.shape, np.uint8)
    if result:
        geometry = result.pixel_geometry
        for poly in getattr(geometry, "geoms", [geometry]):
            rings = [
                np.rint(ring.coords).astype(np.int32)
                for ring in [poly.exterior, *poly.interiors]
            ]
            cv2.fillPoly(painted, rings, 1)
    expected, actual = (
        mask_rings(truth, interior=True),
        mask_rings(painted, interior=True),
    )
    matched = correspond(expected, actual)
    shells, predicted_shells = (
        mask_rings(truth, interior=False),
        mask_rings(painted, interior=False),
    )
    matched_shells = correspond(shells, predicted_shells)
    topology = len(expected) == matched == len(actual) and len(
        shells
    ) == matched_shells == len(predicted_shells)
    mask_iou = iou(result.mask, truth) if result else 0
    polygon_iou = iou(painted > 0, truth)
    return {
        "name": name,
        "variant": variant,
        "seconds": elapsed,
        "mask_iou": mask_iou,
        "polygon_iou": polygon_iou,
        "holes": len(expected),
        "predicted": len(actual),
        "matched": matched,
        "shells": len(shells),
        "predicted_shells": len(predicted_shells),
        "matched_shells": matched_shells,
        "passed": min(mask_iou, polygon_iou) >= 0.95 and topology,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--seed", type=int, default=7891)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--count", type=int, default=90)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for cases in (
        examples(args.pairs) if args.pairs else [],
        complex_cases(args.seed, args.count, stress=args.stress),
    ):
        group = [score(*case) for case in cases]
        if group:
            print(
                sum(row["passed"] for row in group),
                "/",
                len(group),
                "mean polygon IoU",
                round(np.mean([row["polygon_iou"] for row in group]), 4),
            )
            rows.extend(group)
    args.out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
