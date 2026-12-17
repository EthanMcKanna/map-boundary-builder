"""Trace paint applied to individual lots on a small street map.

A street can be vacant on both sides of a boundary. Estimate the coverage
and the visible lot surfaces separately so we can compare painted and
unpainted lots without using the intervening pavement as evidence.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .model_extract import load_onnx_session
from .proposals import Proposal, vectorize

MODEL = Path(__file__).with_name("models") / "parcels_v1.onnx"


def _fields(image, side=176):
    h, w = image.shape[:2]
    scale = side / min(w, h)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    view = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=interpolation)
    a, b = view.shape[:2]
    patch = cv2.copyMakeBorder(view, 0, -a % 16, 0, -b % 16, cv2.BORDER_REPLICATE)
    tensor = np.ascontiguousarray(patch.transpose(2, 0, 1)[None], dtype=np.float32)
    tensor -= 128
    tensor *= 0.01
    logits = load_onnx_session(MODEL).run(None, {"rgb": tensor})[0][0, :, :a, :b]
    # The grid classifier is trained on a spatial average. An isolated
    # patch of regular streets doesn't make the whole map a parcel layer.
    if logits[2].mean() < 6:
        return None
    return cv2.resize(logits[0], (w, h)), cv2.resize(logits[1], (w, h))


def _surfaces(scores, image):
    h, w = scores.shape
    positive = cv2.GaussianBlur(scores, (0, 0), min(h, w) * 0.004) > -0.3
    # Two pixels meeting only at a corner have disjoint interiors in
    # GeoJSON. Use the same connectivity as the directed edge tracer.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(positive.view(np.uint8), connectivity=4)
    areas = stats[1:, cv2.CC_STAT_AREA]
    ids = np.flatnonzero(areas >= 0.026 * scores.size) + 1
    if not 1 <= ids.size <= 5:
        return
    for j in ids:
        # A clipped region needs the full-resolution colour tracer. Do
        # not guess where an open side meets the edge of the screenshot.
        x, y, width, height, _ = stats[j]
        if not x or not y or x + width == w or y + height == h:
            return
    second = None
    for j in ids:
        mask = np.uint8(labels == j)
        _, gaps, parts, _ = cv2.connectedComponentsWithStats(1 - mask, connectivity=4)
        # Small gaps can be intersections. Keep a gap of any size when
        # there is strong direct evidence of a bare interior.
        speck = parts[:, cv2.CC_STAT_AREA] < 0.006 * scores.size
        speck[0] = False
        speck[gaps[0, 0]] = False
        if speck.any():
            speck[gaps[scores < -4]] = False
            # Intersections and text can look like a small bare lot.
            # Recheck only ambiguous openings at a second sampling scale.
            weak = np.zeros_like(speck)
            weak[gaps[scores < -2]] = True
            if (speck & weak).any():
                if second is None:
                    check = _fields(image, 160)
                    second = check[0] if check is not None else scores
                speck[gaps[second < -2.5]] = False
            mask |= speck[gaps]
        yield mask


def detect(grid, tolerance):
    if not MODEL.is_file():
        return None
    fields = _fields(grid.image)
    if fields is None:
        return None
    scores, plots = fields
    visible = plots > -1.5
    bare = (scores < -3) & visible
    if cv2.countNonZero(bare.view(np.uint8)) < 0.10 * scores.size:
        return None
    paper = np.array(cv2.mean(grid.image, mask=bare.view(np.uint8))[:3])
    choices = []
    for mask in _surfaces(scores, grid.image):
        area = cv2.countNonZero(mask)
        supported = cv2.countNonZero(mask & (scores > 2)) / area
        surface = mask & visible
        density = cv2.countNonZero(surface) / area
        ink = np.array(cv2.mean(grid.image, mask=surface)[:3])
        if supported < 0.80 or density < 0.22 or np.max(np.abs(ink - paper)) < 10:
            return None
        color = tuple(map(round, ink))
        proposal = Proposal.measured(
            grid, mask, "blocks", color, 0.5 + 0.46 * supported, density, supported, False
        )
        if not proposal.plausible():
            return None
        geometry = vectorize(mask, min(tolerance, 0.7))
        choices.append(proposal._finish(grid, *grid.expand(mask, geometry), "parcels", None))
    if not choices:
        return None
    choices.sort(key=lambda p: -p.coverage_ratio)
    return replace(choices[0], alternatives=tuple(choices[1:]))
