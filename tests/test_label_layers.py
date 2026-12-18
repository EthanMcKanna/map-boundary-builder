"""A printed label must not change the topology of a service area."""

import _boundary_native as native
import cv2
import numpy as np
import pytest
import shapely
from shapely.geometry import shape

from map_boundary_builder.geojson import GeoreferenceTransform, feature_collection
from map_boundary_builder.pipeline import _description
from map_boundary_builder.segment import segment_image
from tools.evaluate_label_topology import evaluate, family
from tools.evaluate_thumbnails import evaluate as thumbnail


@pytest.mark.parametrize(
    "group,style,seed,index,side",
    [
        ("blocks", "same", 90804469, 39, 160),
        ("blocks", "single", 771256428, 5, 192),
        ("blocks", "different", 1443585374, 26, 288),
        ("separate", "same", 859871973, 7, 320),
        ("separate", "outline", 2040498023, 14, 160),
        ("adjacent", "mono", 1615118524, 0, 192),
        ("adjacent", "mono", 1065323648, 4, 160),
        ("crossing", "straight", 506885797, 3, 240),
        ("crossing", "side-roads", 1607338769, 30, 192),
        ("crossing", "curved-side-roads", 88860192, 18, 240),
        ("crossing", "curved-side-roads", 231451595, 26, 288),
    ],
)
def test_downsampling_preserves_choices_and_centres(group, style, seed, index, side):
    for through in [True, False] if group == "crossing" else [False]:
        row = thumbnail(group, style, seed, index, side, 0, through)
        assert row["passed"], row


@pytest.mark.parametrize(
    "group,style,seed,index,side",
    [
        ("adjacent", "mono", 1989056705, 7, 320),
        ("adjacent", "mono", 1507003839, 13, 240),
        ("crossing", "straight", 2005020795, 7, 320),
        ("crossing", "side-roads", 937741088, 116, 288),
    ],
)
def test_compressed_divider_is_not_the_outer_edge(group, style, seed, index, side):
    row = thumbnail(group, style, seed, index, side, 66, False)
    assert row["passed"], row


@pytest.mark.parametrize(
    "style,seed,index,side,quality",
    [
        ("outline", 262403045, 128, 240, 51),
        ("outline", 1215581870, 190, 192, 51),
        ("outline", 1122583807, 51, 288, 71),
        ("mixed", 2147292170, 30, 192, 54),
        ("same-mixed", 5854735, 63, 240, 51),
        ("same-mixed", 9930125, 35, 192, 51),
        ("same-mixed", 1416116586, 89, 160, 51),
    ],
)
def test_compressed_outlines_belong_to_only_one_choice(style, seed, index, side, quality):
    row = thumbnail("separate", style, seed, index, side, quality, False)
    assert row["passed"] and row["topology_ok"], row


@pytest.mark.parametrize("seed,index,side", [(530439369, 28, 240), (1813863536, 20, 192)])
def test_jpeg_seam_does_not_absorb_a_small_adjacent_zone(seed, index, side):
    row = thumbnail("adjacent", "small", seed, index, side, 62, False)
    assert row["passed"] and row["topology_ok"], row


@pytest.mark.parametrize(
    "seed,index,side,quality",
    [
        (471689946, 0, 192, 66),
        (489026547, 14, 160, 66),
        (442367164, 18, 240, 66),
        (1939803161, 68, 240, 0),
    ],
)
def test_thin_internal_strokes_meet_the_painted_rim(seed, index, side, quality):
    row = thumbnail("adjacent", "mono", seed, index, side, quality, False)
    assert row["passed"], row


@pytest.mark.parametrize(
    "style,seed,index,side,quality",
    [
        ("side-roads", 1741303072, 27, 320, 66),
        ("curved", 185837374, 79, 160, 0),
        ("side-roads", 262052465, 41, 288, 0),
        ("curved-side-roads", 1065625607, 11, 288, 62),
        ("curved-side-roads", 58054420, 16, 288, 62),
        ("curved-side-roads", 652355387, 18, 240, 0),
        ("curved-side-roads", 1536544301, 20, 192, 0),
        ("curved-side-roads", 222892915, 70, 192, 0),
    ],
)
def test_roads_must_continue_beyond_the_printed_rim(style, seed, index, side, quality):
    for through in (False, True):
        row = thumbnail("crossing", style, seed, index, side, quality, through)
        assert row["passed"], row


@pytest.mark.parametrize(
    "style,seed",
    [("subtle", 2723358340), ("subtle", 3813056253), ("flat", 2731304636), ("light", 3811103062)],
)
def test_downsampled_text_is_not_a_polygon(style, seed):
    for case, image, truth, rings, _ in family(seed, style, thumbnail=True):
        stats = evaluate(image, truth, rings)
        assert stats["passed"], (case, stats)


def test_refinement_channels_and_native_buffer_contract():
    rgb = np.full((171, 197, 3), (232, 231, 233), np.uint8)
    mask = np.zeros(rgb.shape[:2], np.uint8)
    mask[40:145, 20:125] = 1
    rgb[mask != 0] = (145, 160, 211)
    data = native.detail_input(rgb, mask)
    assert data.shape == (1, 8, 176, 208)
    assert data.dtype == np.float32
    assert np.abs(data).max() <= 2
    np.testing.assert_allclose(data[0, 3, :171, :197], mask - 0.5, atol=1e-5)
    expected = cv2.blur(mask.astype(np.float32), (13, 13))
    np.testing.assert_allclose(data[0, 7, :171, :197], expected - 0.5, atol=1e-5)
    assert native.detail_input(rgb, mask * 0) is None
    with pytest.raises(ValueError):
        native.detail_input(rgb, mask[:, 1:])
    scores = data[0, 3] * 16
    np.testing.assert_array_equal(native.detail_mask(mask, scores, data), mask)
    assert native.detail_mask(mask, -scores, data) is None
    np.testing.assert_array_equal(native.detail_mask(mask, scores, data, -scores), mask)
    for bad in (scores[None], scores[:140], np.full_like(scores, np.inf)):
        with pytest.raises(ValueError):
            native.detail_mask(mask, scores, data, bad)
    with pytest.raises(ValueError):
        native.detail_mask(mask, scores[:140], data)
    with pytest.raises(ValueError):
        native.detail_mask(mask, scores, data[:, :4])
    with pytest.raises(ValueError):
        native.detail_mask(mask, np.full_like(scores, np.nan), data)


@pytest.mark.parametrize(
    ("style", "seed"),
    [
        ("night", 1719775415),
        ("subtle", 1404078889),
        ("light", 2658015243),
        ("light", 2112634192),
        ("flat", 1400337678),
    ],
)
def test_same_word_over_fill_exclusion_and_island(style, seed):
    for case, image, truth, rings, _ in family(seed, style):
        report = evaluate(image, truth, rings)
        assert report["passed"], (case, report)
        assert report["choices"] == 1
        assert report["iou"] > 0.97
        assert report["holes"] == (case in ("open", "ring", "island"))
        assert report["parts"] == 1 + (case == "island")


@pytest.mark.parametrize(("style", "seed"), [("night", 2037324339), ("flat", 2270792255)])
def test_pins_shields_and_station_symbols_do_not_create_rings(style, seed):
    for case, image, truth, rings, _ in family(seed, style, symbols=True):
        report = evaluate(image, truth, rings)
        assert report["passed"], (case, report)
        assert report["parts"] == 1
        assert report["holes"] == int(case.endswith("-gap"))


@pytest.mark.parametrize(("seed", "estimated"), [(281427889, True), (2658015243, False)])
def test_export_and_summary_describe_estimated_islands(seed, estimated):
    style = "flat" if estimated else "light"
    image = next(a for case, a, *_ in family(seed, style) if case == "island")
    result = segment_image(image)
    camera = GeoreferenceTransform("Test", -98.49, 29.42, 0.5, 0.5, 12, 0.1, 0.9, "manual")
    height, width = image.shape[:2]
    document = feature_collection(result, width, height, camera, "input.png", "Test")
    feature = document["features"][0]
    world = shape(feature["geometry"])
    assert world.is_valid
    assert len(shapely.get_parts(world)) == 2
    assert sum(len(p.interiors) for p in shapely.get_parts(world)) == 1
    for entry in (_description(result), feature["properties"]):
        if estimated:
            assert entry["estimated_islands"] == 1
        else:
            assert "estimated_islands" not in entry


def test_two_similar_roads_crossing_a_cutout_are_not_a_new_island():
    image = np.full((560, 560, 3), (246, 244, 240), np.uint8)
    overlay = np.zeros(image.shape[:2], np.uint8)
    cv2.ellipse(overlay, (280, 280), (218, 207), 31, 0, 360, 1, -1)
    cv2.ellipse(overlay, (280, 280), (36, 31), 45, 0, 360, 0, -1)
    for y in [141, 261, 422]:
        for dy in (-160, 160):
            cv2.line(image, (0, y - dy + 19), (559, y + dy + 19), (245, 209, 115), 4, cv2.LINE_AA)
    image[overlay != 0] = image[overlay != 0] * 0.61 + np.array((246, 167, 29)) * 0.39
    cv2.putText(image, "Oak Ave", (277, 270), 0, 0.43, (45, 45, 42), 1, cv2.LINE_AA)
    encoded = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 78])[1]
    rgb = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    result = segment_image(rgb)
    assert not result.alternatives
    assert result.pixel_geometry.geom_type == "Polygon"
    assert len(result.pixel_geometry.interiors) == 1
    assert not result.mask[280, 280]
    assert (result.mask & overlay).sum() > 0.98 * (result.mask | overlay).sum()


def test_native_layers_reject_incompatible_rasters_and_invalid_coordinates():
    image = np.zeros((140, 160, 3), np.uint8)
    plane = image[:, :, 0]
    wrong = plane[:, 1:]
    pair = [229, 226, 221, 100, 40, 55]
    for function in (native.printed_marks, native.restore):
        with pytest.raises(ValueError):
            function(image, wrong)
    with pytest.raises(ValueError):
        native.coating_samples(image, plane, wrong)
    with pytest.raises(ValueError):
        native.focus(image, plane, wrong, plane, plane, pair)
    with pytest.raises(ValueError):
        native.pigment(image, [0] * 6)
    with pytest.raises(ValueError):
        native.pigment(image, [256, *pair[1:]])
    with pytest.raises(ValueError):
        native.outline(image, [(0, 0), (20, 0), (20, 20), (0, 20)], [], False)
    for x in (float("nan"), float("inf"), -5.0, 161.0):
        with pytest.raises(ValueError):
            native.outline(image, [(0, 0), (20, 0), (x, 20), (0, 0)], [], False)
