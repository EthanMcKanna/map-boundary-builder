"""Block paint, bare lots and streets at thumbnail resolutions."""

import json
from hashlib import sha256

import cv2
import numpy as np
import pytest

from map_boundary_builder import parcels
from map_boundary_builder.proposals import Grid, native
from map_boundary_builder.segment import segment_image
from tools.evaluate_thumbnails import evaluate, render
from tools.export_checks import preserves_topology


def test_parcel_model_matches_manifest_and_handles_non_square_inputs():
    model = parcels.MODEL
    meta = json.loads(model.with_suffix(".onnx.json").read_text())
    assert meta["artifact"] == {
        "bytes": model.stat().st_size,
        "sha256": sha256(model.read_bytes()).hexdigest(),
    }
    assert meta["production"]["logits"] == ["coverage", "plot", "grid"]
    x = np.zeros((1, 3, 160, 224), dtype=np.float32)
    result = parcels.load_onnx_session(model).run(None, {"rgb": x})[0]
    assert result.shape == x.shape and np.isfinite(result).all()


@pytest.mark.parametrize(
    "style,seed,index,side,quality",
    [
        ("same", 507475666, 3, 240, 48),
        ("single", 552270161, 2, 320, 48),
        ("different", 682472750, 60, 192, 48),
        ("different", 313973132, 190, 192, 48),
        ("different", 727573872, 95, 192, 40),
        ("same", 1526226256, 84, 160, 40),
    ],
)
def test_small_lots_at_a_label_do_not_detach_or_form_a_hole(style, seed, index, side, quality):
    rgb, truth, centers = render("blocks", style, seed, index, side, quality, False)
    result = segment_image(rgb)
    found = sorted((result, *result.alternatives), key=lambda p: p.pixel_geometry.centroid.x)
    for choice, mask, (x, y) in zip(found, truth, centers, strict=True):
        assert choice.diagnostics["segmentation_engine"] == "parcels"
        assert preserves_topology(mask, choice.pixel_geometry)
        assert choice.mask[y, x] == mask[y, x]
        assert np.count_nonzero(mask & choice.mask) / np.count_nonzero(mask | choice.mask) >= 0.90


@pytest.mark.parametrize(
    "style,seed,index,side,quality",
    [
        ("same", 1449182519, 20, 192, 0),
        ("single", 1273494918, 22, 320, 75),
        ("single", 672330980, 20, 192, 0),
    ],
)
def test_unsure_parcel_or_clipped_edge_uses_native_trace(style, seed, index, side, quality):
    args = ("blocks", style, seed, index, side, quality, False)
    rgb, _, _ = render(*args)
    assert parcels.detect(Grid.prepare(rgb), 2) is None
    assert evaluate(*args)["passed"]


def test_only_look_for_parcels_when_the_image_and_budget_allow_it(monkeypatch):
    def unexpected(*args):
        pytest.fail("parcel inference should have been skipped")

    monkeypatch.setattr(parcels, "detect", unexpected)
    rgb, _, _ = render("blocks", "same", 507475666, 3, 240, 48, False)
    assert native.parcel_texture(rgb)
    segment_image(rgb, allow_model=lambda: False)
    # A featureless map needs neither a model call nor an estimate of its blocks.
    blank = np.full_like(rgb, 240)
    cv2.circle(blank, (120, 120), 60, (180, 202, 240), -1)
    assert not native.parcel_texture(blank)
    assert segment_image(blank).mask[120, 120]


def test_continuous_paint_is_not_a_parcel_sheet():
    rgb, _, _ = render("adjacent", "pale", 1840835016, 0, 192, 0, False)
    assert parcels.detect(Grid.prepare(rgb), 2) is None
