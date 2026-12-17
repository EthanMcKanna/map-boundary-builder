"""Recover shared district boundaries behind text, roads and thin rims."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import _boundary_native as native
import cv2
import numpy as np

from .model_extract import load_onnx_session, rgb_fields
from .proposals import Proposal, shared_results

MODEL = Path(__file__).with_name("models") / "neighbors_v1.onnx"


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
    if max(len(palette), len(fills)) < 2:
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
    logits = rgb_fields(image, load_onnx_session(MODEL), 192)
    # A translucent overlay crossing a river may produce several
    # colours. In a marginal two-colour case require independent
    # support for the proposed divider along its actual path.
    support = float(logits[2].mean())
    if support < -2 or (support < 0 and (len(palette) != 2 or len(fills) < 2)):
        return None
    field = cv2.resize(logits[0], (w, h))
    wall = cv2.resize(logits[1], (w, h))
    smooth = cv2.GaussianBlur(np.float32(image), (3, 3), 0.77)
    parts = native.neighbors(image, smooth, field, wall, paper, palette, fills)
    if not parts:
        return None
    if support < 0:
        if len(parts) != 2 or min(p[2] for p in parts) < 0.6:
            return None
        left, right = (p[0] for p in parts)
        contact = cv2.dilate(left, np.ones((3, 3), np.uint8)) & right
        scores = wall[contact != 0]
        if scores.size < 0.25 * min(w, h) or np.count_nonzero(scores > 0) < 0.6 * scores.size:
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
