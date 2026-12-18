"""Recover shared district boundaries behind text, roads and thin rims."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import _boundary_native as native
import cv2
import numpy as np

from .model_extract import load_onnx_session, rgb_fields
from .proposals import Proposal, _enclosing_rim, shared_results

MODEL = Path(__file__).with_name("models") / "neighbors_v1.onnx"


def _same_pair(parts, ranked):
    """Can a common edge replace the two independently traced contours?"""
    if len(ranked) != 2 or not ranked[0].peer(ranked[1]):
        return False

    def agrees(mask, other):
        overlap = cv2.countNonZero(cv2.bitwise_and(mask, other))
        return overlap >= 0.9 * (cv2.countNonZero(mask) + cv2.countNonZero(other) - overlap)

    first, second = (p.mask for p in ranked)
    a, b = (p[0] for p in parts)
    return (agrees(a, first) and agrees(b, second)) or (agrees(a, second) and agrees(b, first))


def _pockets(inside, cutoff, lower, upper):
    """Return the weakest score in each small, enclosed patch."""
    h, w = inside.shape
    _, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(inside < cutoff), connectivity=4)
    for k, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if not lower * inside.size < area < upper * inside.size:
            continue
        if x == 0 or y == 0 or x + width == w or y + height == h:
            continue
        box = np.s_[y : y + height, x : x + width]
        yield float(inside[box][ids[box] == k].min())


def _inspect(image, session):
    scores = rgb_fields(image, session, 192)
    support = float(scores[2].mean())
    if support < 2:
        return scores, support, None
    inside = scores[0]
    side = min(image.shape[:2])
    # A whole divider can land on one cell in a thumbnail. Test both
    # edges together when a small exclusion is near that divider.
    small = (
        support >= 8 and side < 240 and next(_pockets(inside, 0, 0.002, 0.035), None) is not None
    )
    if small or any(-4.2 < d < 0.5 for d in _pockets(inside, 1.25, 0.003, 0.04)):
        scales = ((232, 1), (256, 2), (208, 3))
        channels = 2
    elif support >= 8 and side >= 260 and any(0 < d < 2 for d in _pockets(inside, 3, 0.004, 0.045)):
        # At higher resolutions a label may hide the entire opening
        # when reduced. Keep the original estimate of the divider.
        scales = ((288, 0), (304, 1))
        channels = 1
    else:
        return scores, support, None
    original = scores[1].copy() if channels == 2 else None
    for size, turns in scales:
        rotated = np.ascontiguousarray(np.rot90(image, turns))
        view = rgb_fields(rotated, session, size)
        for k in range(channels):
            aligned = np.ascontiguousarray(np.rot90(view[k], -turns))
            scores[k] += cv2.resize(aligned, inside.shape[::-1])
    scores[:channels] /= 1 + len(scales)
    return scores, support, original


def detect(grid, paper, palette, ranked, tolerance, allow_model):
    """Return a complete partition, or leave the independent proposals alone."""
    image = grid.image
    h, w = image.shape[:2]
    if paper is None or min(w, h) < 120 or max(w, h) > 2.4 * min(w, h):
        return None
    fills = [
        item.color
        for item in ranked
        if item.method in ("fill", "wash", "bordered") and item.area > 0.02
    ]
    sparse = max(len(palette), len(fills)) < 2
    partial = (
        len(fills) == 1
        and len(ranked) == 1
        and ranked[0].surroundings > 0.55
        and ranked[0].area < 0.32
        and ranked[0].texture > 0.45
    )
    # A fade or two very similar colours may yield no separate peaks.
    # Require the texture of a map before spending a model read on it.
    if (
        sparse
        and not partial
        and not (len(ranked) <= 1 and not palette and native.parcel_texture(image))
    ):
        return None
    # This decoder gives each pigment one continuous interior. Preserve
    # independent evidence for islands on the end of a narrow peninsula.
    if (
        len(ranked) == 2
        and len(fills) == 2
        and min(p.quality for p in ranked) > 0.8
        and min(p.area for p in ranked) < 0.25 * max(p.area for p in ranked)
        and ranked[0].peer(ranked[1])
        and (any(p.grouped for p in ranked) or min(p.density for p in ranked) > 0.99)
    ):
        return None
    if (allow_model is not None and not allow_model()) or not MODEL.is_file():
        return None
    logits, support, original = _inspect(image, load_onnx_session(MODEL))
    # A translucent overlay crossing a river may produce several
    # colours. In a marginal two-colour case require independent
    # support for the proposed divider along its actual path.
    if sparse and support < 1.6:
        return None
    if support < -2 or (support < 0 and len(fills) != 2):
        return None
    field = cv2.resize(logits[0], (w, h))
    wall = cv2.resize(logits[1], (w, h))
    smooth = cv2.GaussianBlur(np.float32(image), (3, 3), 0.77)
    parts = native.neighbors(image, smooth, field, wall, paper, palette, fills)
    if not parts:
        return None
    weakest = min(p[2] for p in parts)
    if sparse and weakest < (0.86 if len(parts) < 3 or support < 6 else 0.60):
        return None
    # A second look at a small opening can break or extend a seam.
    # Keep the improved surface, but anchor the divider to the original
    # reading when the least supported face would otherwise be dubious.
    if original is not None and weakest < 0.6:
        anchored = cv2.addWeighted(wall, 0.5, cv2.resize(original, (w, h)), 0.5, 0)
        other = native.neighbors(image, smooth, field, anchored, paper, palette, fills)
        if other and len(other) != len(parts) and min(p[2] for p in other) >= 0.6:
            parts = other
    # A park can extend through a translucent tint. Require both the
    # repeated terrain colour and a single independently measured rim.
    if (
        len(parts) == 2
        and support < 2
        and len(palette) < 2
        and len(ranked) >= 2
        and native.shared_tint(image, parts[0][0] | parts[1][0])
    ):
        resolved = _enclosing_rim(grid, ranked, tolerance, None)
        if resolved and resolved.diagnostics.get("outline_support", 0) >= 0.91:
            return resolved
    if support < 0:
        if len(parts) != 2 or min(p[2] for p in parts) < 0.6:
            return None
        left, right = (p[0] for p in parts)
        contact = cv2.dilate(left, np.ones((3, 3), np.uint8)) & right
        scores = wall[contact != 0]
        if scores.size < 0.25 * min(w, h):
            return None
        if (
            len(palette) != 2 or np.count_nonzero(scores > 0) < 0.55 * scores.size
        ) and not _same_pair(parts, ranked):
            return None
    proposals = []
    for mask, color, support in parts:
        if support < 0.38:
            return None
        candidate = Proposal.measured(
            grid, mask, "district", color, 0.56 + 0.42 * support, support, support, False
        )
        if not candidate.plausible():
            return None
        proposals.append(candidate)
    try:
        choices = shared_results(grid, proposals, tolerance, "neighbors")
    except ValueError:
        return None
    choices.sort(key=lambda p: -p.coverage_ratio)
    return replace(choices[0], alternatives=tuple(choices[1:]))
