"""Only change an unambiguous proposal when both outline and surface agree."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from shapely.geometry import box

from map_boundary_builder import linework, segment
from map_boundary_builder.extract import ExtractionResult, load_rgb
from map_boundary_builder.proposals import Grid
from map_boundary_builder.synthetic import generator


def fields():
    mask = np.zeros((192, 256), np.uint8)
    mask[12:169, 38:211] = 1
    logits = np.float32([mask, linework._edge(mask), np.ones_like(mask)]) * 16 - 8
    prior = np.zeros_like(mask)
    prior[11:163, 61:196] = 1
    return mask, logits, prior


def test_enclosed_word_next_to_the_frame_is_not_an_exterior_seed():
    mask = np.ones((50, 77), np.uint8)
    mask[0:10, 10:37] = 0
    mask[20:34, 9:40] = 0
    holes = linework._holes(mask)
    assert holes.sum() == 14 * 31 and holes[21, 15] == 1


def test_the_largest_missing_patch_must_not_hide_a_smaller_confirmed_exclusion():
    mask, logits, prior = fields()
    prior[41:123, 77:148] = 0
    prior[94:104, 160:170] = 0
    traced, _ = linework._check(logits, prior, 2)
    np.testing.assert_array_equal(traced, mask)
    # The tiny hole has a visible rim. The large false hole has no rim.
    logits[1, 93:105, 159:171] = 8
    assert linework._check(logits, prior, 2) is None
    logits[1, 93:105, 159:171] = -8
    logits[0, 94:104, 160:170] = -8
    assert linework._check(logits, prior, 2) is None


def test_never_delete_a_ring_that_vanished_during_downsampling():
    _, logits, prior = fields()
    assert linework._check(logits, prior, 1) is None


def test_new_interior_or_disconnected_body_requires_more_than_a_clear_outer_stroke():
    _, logits, prior = fields()
    logits[0, 90:99, 119:128] = -8
    assert linework._check(logits, prior) is None
    logits[0, 25:70, :26] = 8
    assert linework._check(logits, prior) is None


def test_clear_or_disjoint_or_unconfirmed_paths_are_untouched():
    mask, logits, prior = fields()
    assert linework._check(logits, mask) is None
    assert linework._check(logits, np.flip(prior, axis=1).copy() & (1 - mask)) is None
    logits[2] = -1
    assert linework._check(logits, prior) is None
    logits[2] = 1
    logits[1] = -1
    assert linework._check(logits, prior) is None


def proposal():
    _, _, prior = fields()
    image = np.full((*prior.shape, 3), 236, np.uint8)
    grid = Grid(image, (0, 0, 256, 192), 256, 192, image)
    info = {"method": "model", "quality": 0.86}
    result = ExtractionResult(
        prior.view(bool),
        "model-mask",
        box(61, 11, 195, 162),
        prior.mean(),
        1,
        0.86,
        diagnostics=info,
    )
    return grid, result


def test_skip_model_when_choice_or_evidence_is_already_present(monkeypatch):
    monkeypatch.setattr(linework, "read_lines", lambda *_: pytest.fail("unnecessary read"))
    grid, original = proposal()
    for result in (
        replace(original, alternatives=(original,)),
        replace(original, contour_count=2),
        *(
            replace(original, diagnostics={**original.diagnostics, **info})
            for info in (
                {"method": "stroke"},
                {"quality": 0.99},
                {"outline_support": 0.95},
                {"islands_revised": 1},
            )
        ),
    ):
        assert linework.refine(grid, result, 1, None) is result
    assert linework.refine(grid, original, 1, lambda: False) is original


@pytest.mark.parametrize(
    "params",
    [
        {"threshold": 0.4},
        {"hints": {"seed_point": (112, 112)}},
        {"hints": {"target_rgb": (255, 0, 0)}},
    ],
)
def test_never_second_guess_an_explicit_request(monkeypatch, params):
    from map_boundary_builder import detail, proposals

    grid, target = proposal()
    monkeypatch.setattr(segment, "_model_segmentation", lambda *_: [])
    monkeypatch.setattr(proposals, "propose", lambda *a, **kw: target)
    monkeypatch.setattr(detail, "refine", lambda *_: pytest.fail("revised a manual selection"))
    monkeypatch.setattr(linework, "refine", lambda *_: pytest.fail("revised a manual selection"))
    assert segment.segment_image(grid.source, **params) is target


def test_recover_a_faint_unfilled_district_crossed_by_realistic_streets(tmp_path):
    seed = 988066618
    config = generator.SyntheticSceneConfig(
        seed=seed,
        overlay_style=generator.outline_only_overlay_style(seed, index=7),
        shape_family="rectilinear",
        touch_border=True,
        labels_on_top=False,
        provider_style="tesla-dark",
        jpeg_quality=70,
    )
    artifacts = generator.generate_synthetic_sample(tmp_path, config).sample.artifacts
    image = load_rgb(tmp_path / artifacts.screenshot)
    answer = segment.segment_image(image)
    truth = cv2.imread(str(tmp_path / artifacts.mask), cv2.IMREAD_GRAYSCALE) > 127
    assert not answer.alternatives and answer.pixel_geometry.is_valid
    assert not answer.pixel_geometry.interiors
    assert (truth & answer.mask).sum() / (truth | answer.mask).sum() > 0.96
