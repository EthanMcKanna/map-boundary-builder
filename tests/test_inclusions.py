"""Paint, labels and genuine islands must survive the same export path."""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, Polygon, box

from map_boundary_builder import inclusions
from map_boundary_builder.coating import _local_paint, _split_opening
from map_boundary_builder.extract import ExtractionResult
from map_boundary_builder.proposals import Grid, _rasterize, native
from map_boundary_builder.segment import segment_image
from tools.evaluate_cutouts import family, score
from tools.evaluate_label_topology import evaluate
from tools.evaluate_label_topology import family as annotated


def material():
    bg, ink = (242, 232, 235), (170, 210, 142)
    region = box(45, 46, 126, 111)
    body = Polygon(box(14, 12, 191, 158).exterior, [region.exterior])
    mask = _rasterize([body], (176, 206))
    pixels = np.full((*mask.shape, 3), bg, np.uint8)
    pixels[mask] = ink
    grid = Grid(pixels, (0, 0, 206, 176), 206, 176, pixels)
    result = ExtractionResult(
        mask, "test", body, mask.mean(), 1, 0.98, diagnostics={"method": "fill"}
    )
    return grid, result, bg, ink


def test_surface_modes_require_two_observed_materials():
    grid, result, bg, ink = material()
    pixels = grid.image.copy()
    pixels[::10] = (84, 92, 130)
    modes = native.surface_colors(pixels, result.mask.view(np.uint8))
    assert np.allclose(modes, [bg, ink])
    assert native.surface_colors(pixels, np.zeros(pixels.shape[:2], np.uint8)) is None
    with pytest.raises(ValueError, match="surface grid"):
        native.surface_colors(pixels, np.zeros((31, 23), np.uint8))
    with pytest.raises(ValueError, match="surface grid"):
        native.surface_colors(np.zeros((769, 769, 3), np.uint8), np.zeros((769, 769), np.uint8))


def test_conditioning_is_invariant_to_reversal_of_map_palette():
    grid, _, bg, ink = material()
    image = grid.image
    x = inclusions.features(image, bg, ink)
    inverted = inclusions.features(255 - image, np.subtract(255, bg), np.subtract(255, ink))
    assert x.dtype == np.float32
    assert np.allclose(x[4:], inverted[4:])
    assert x[4, 0, 0] == -0.5 and x[4, 23, 45] == 0.5
    assert np.isfinite(inclusions.features(image, bg, bg)).all()


def test_packaged_local_graph_signature_and_digest():
    model = inclusions.MODEL
    meta = json.loads(model.with_suffix(".onnx.json").read_text())
    assert sha256(model.read_bytes()).hexdigest() == meta["artifact"]["sha256"]
    assert meta["production"]["logits"] == ["aperture", "island", "presence"]
    x = np.zeros((1, 8, 96, 96), np.float32)
    output = inclusions.load_onnx_session(model).run(None, {"pixels": x})[0]
    assert output.shape == (1, 3, 96, 96) and np.isfinite(output).all()


def test_unambiguous_objects_without_holes_and_competing_proposals_skip_verification(monkeypatch):
    grid, r, _, _ = material()

    def unexpected(*args):
        pytest.fail("unexpected inference")

    monkeypatch.setattr(inclusions, "_surfaces", unexpected)
    for result in (
        replace(r, alternatives=(r,)),
        replace(r, pixel_geometry=box(10, 10, 170, 152)),
        replace(r, diagnostics={"method": "district"}),
    ):
        assert inclusions.verify(grid, result, unexpected) is result
    assert inclusions.verify(grid, r, lambda: False) is r


def test_verification_cannot_join_an_island_to_the_exterior(monkeypatch):
    grid, r, _, _ = material()
    monkeypatch.setattr(inclusions, "_local", lambda *a: (box(0, 0, 80, 80), box(42, 42, 65, 65)))
    assert inclusions.verify(grid, r, None) is r


def test_moving_an_opening_repaints_only_its_interior(monkeypatch):
    grid, r, _, _ = material()
    opening = box(51, 38, 122, 104)
    island = box(76, 50, 100, 92)
    monkeypatch.setattr(inclusions, "_local", lambda *a: (opening, island))
    before = r.mask.copy()
    output = inclusions.verify(grid, r, None)
    assert isinstance(output.pixel_geometry, MultiPolygon)
    assert output.pixel_geometry.geoms[0].exterior.equals(r.pixel_geometry.exterior)
    assert output.contour_count == 2 and output.pixel_geometry.is_valid
    assert output.mask[75, 85] and output.mask[96, 48]
    assert not output.mask[42, 73] and not output.mask[96, 111]
    assert np.array_equal(r.mask, before)
    assert np.array_equal(output.mask[:31], before[:31])
    assert output.coverage_ratio == pytest.approx(output.mask.mean())


def test_candidate_fill_requires_local_evidence_and_cannot_bleed_around_perimeter():
    changed = np.zeros((180, 210), np.uint8)
    changed[10:12, 6:198] = 1
    changed[43:59, 55:82] = changed[114:148, 99:124] = 1
    paint = changed.copy()
    paper = np.zeros_like(paint)
    paper[115:140, 100:121] = 1
    paint[paper != 0] = 0
    recovered = _local_paint(changed, paint, paper, 20000)
    assert recovered is not None and recovered[48, 71]
    assert not recovered[10].any() and not recovered[65:].any()
    assert _local_paint(changed, np.zeros_like(paint), changed, 20000) is None


def test_two_gaps_can_only_be_reconnected_across_observed_paper():
    original = np.zeros((180, 220), np.uint8)
    original[15:165, 22:199] = 1
    original[80:114, 57:82] = original[80:114, 92:131] = 0
    original[30:61, 135:170] = 0
    measured = original.copy()
    measured[80:114, 82:92] = 0
    measured[35:50, 40:65] = 0  # an unrelated spurious exclusion
    assert _split_opening(original, measured, 1 - original, original) is None
    combined = _split_opening(original, measured, 1 - measured, measured)
    assert not combined[80:114, 57:131].any()
    assert combined[35:50, 40:65].all()
    assert np.array_equal(combined[:80], original[:80])


@pytest.mark.parametrize(
    "seed,style,side",
    [
        (1799731854, "color", None),  # text appears to connect an island to the edge
        (4230580806, "color", None),  # a park touches a cutout
        (4135451155, "color", None),  # multiple green parks outside a green wash
        (4099190970, "color", None),  # a small gap under the middle of a label
        (3131395852, "light", 208),  # faint type over a small island
        (2121774361, "light", 149),  # a street competes with the outer stroke
        (1044685702, "dark", None),
        (1539317955, "color", None),
        (3821004106, "color", None),
        (252808941, "dark", None),  # a word halo appears to outline an island
        (3424538925, "dark", None),  # a true island directly behind a word
        (1370466067, "light", 165),
        (1104022275, "light", 192),
        (3225589359, "color", 149),
        (3441774181, "color", 192),
        (1515050421, "color", 165),
        (2224315591, "color", 165),
        (762643925, "color", 165),
        (2983198055, "color", 137),
        (4196412799, "color", 137),  # a separate patch of terrain in the margin
    ],
)
def test_same_labels_over_paint_holes_and_nested_shapes(seed, style, side):
    for case, image, truth, holes, islands, _ in family(seed, style, side):
        report = score(image, truth, holes, islands)
        assert report["passed"], (case, report)


@pytest.mark.parametrize(
    "seed,style,thumbnail",
    [
        (2871124488, "light", True),
        (596175395, "night", True),
        (164230847, "flat", True),
        (2989473371, "flat", True),
        (2637851091, "flat", False),
        (3773206166, "flat", False),
        (461275462, "chalk", True),
        (4223735072, "chalk", True),
        (4192229592, "subtle", True),
        (682142157, "flat", True),
        (3215315979, "graphite", True),
    ],
)
def test_type_over_parks_and_real_gaps(seed, style, thumbnail):
    for case, image, truth, rings, _ in annotated(seed, style, thumbnail=thumbnail):
        report = evaluate(image, truth, rings)
        assert report["passed"], (case, report)


def test_colored_highway_shield_inside_a_grey_hole_does_not_add_an_island():
    for case, image, _, _, _ in annotated(230917560, "chalk", symbols=True):
        if case == "shield-gap":
            r = segment_image(image)
            assert isinstance(r.pixel_geometry, Polygon)
            assert len(r.pixel_geometry.interiors) == 1
            assert shapely.is_valid(r.pixel_geometry)
            break
    else:
        pytest.fail("expected a highway shield control")
