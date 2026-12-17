"""A name crossing a district rim should neither split nor join the districts."""

import _boundary_native as native
import cv2
import numpy as np
import pytest
import shapely

from map_boundary_builder import detail
from map_boundary_builder.segment import segment_image
from tools.evaluate_districts import measure, scene


@pytest.mark.parametrize(
    "seed,style,quality,size",
    [
        (33120990, "river", 44, 460),
        (33120984, "river", 90, 460),
        (812961, "exclave", 44, 230),
        (812939, "land", 0, 230),
        (182553645, "night", 44, 214),
        (182553684, "lagoon", 0, 214),
    ],
)
def test_hidden_dividers_and_real_cutouts(seed, style, quality, size):
    row = measure(seed, style, quality, size, True, voronoi=style in ("night", "lagoon"))
    assert row["passed"], row
    assert row["method"] == "district"


def test_tiles_have_disjoint_masks_and_stable_coordinates():
    image, ids, centers, _ = scene(172807, "exclave", 90, 720)
    first = segment_image(image)
    choices = (first, *first.alternatives)
    assert len(choices) == 4
    total = np.sum([c.mask for c in choices], axis=0)
    assert total.max() == 1 and not total[ids == 4].all()
    for i, seed in enumerate(centers):
        result = segment_image(image, hints={"seed_point": seed})
        assert result.pixel_geometry.is_valid and not result.alternatives
        assert result.mask[seed[1], seed[0]]
        assert any(np.array_equal(c.mask, result.mask) for c in choices)
        assert sum(len(p.interiors) for p in shapely.get_parts(result.pixel_geometry)) == int(
            i == 0
        )


def test_no_inference_on_unpainted_or_vetoed_input(monkeypatch):
    def unexpected(_image):
        pytest.fail("Unnecessary district inference")

    monkeypatch.setattr(detail, "district_lines", unexpected)
    empty = np.full((230, 340, 3), 241, np.uint8)
    assert not native.district_sheet(empty)
    with pytest.raises(ValueError):
        segment_image(empty)
    image, *_ = scene(172807, "river", 0, 220)
    try:
        segment_image(image, allow_model=lambda: False)
    except ValueError:
        pass


@pytest.mark.parametrize(
    "kind", ("flat", "grid", "thin", "painted", "bars", "dark", "text", "checker")
)
def test_rectangular_panels_are_not_districts(kind):
    x, y = np.meshgrid(np.arange(560), np.arange(352))
    index = 2 * (y >= 176) + (x >= 280)
    if kind == "bars":
        index = x // 140
    elif kind == "checker":
        index = (x // 70 + y // 44) % 4
    colors = np.uint8([[172, 219, 230], [236, 148, 159], [188, 216, 156], [232, 197, 156]])
    image = colors[index]
    if kind in ("thin", "dark", "painted"):
        line = (0, 149, 233) if kind == "painted" else (66, 69, 70)
        cv2.line(image, (0, 176), (559, 176), line, 2)
        cv2.line(image, (280, 0), (280, 351), line, 2)
    if kind == "text":
        cv2.putText(image, "Total Revenue", (80, 180), 0, 1, (19, 20, 21), 2)
    if kind == "dark":
        image = np.uint8(image * 0.43)
    if kind == "grid":
        image[(x % 20 < 2) | (y % 17 < 1)] = 245
    with pytest.raises(ValueError, match="No service-area"):
        segment_image(image)


def test_district_bounds_and_score_validation():
    image, *_ = scene(172807, "river", 67, 230)
    h, w = image.shape[:2]
    score = np.zeros((h, w), np.float32)
    for x, y in [(-1, 0), (w, 0), (0, h), (-2, -2)]:
        with pytest.raises(ValueError, match="bounds"):
            native.districts(image, x, y, score)
    for bad in [score[:, :-1], score[:-1], score[0], score[None]]:
        with pytest.raises(ValueError, match="dimensions"):
            native.districts(image, -1, -1, bad)
    score[h - 1, w - 1] = np.nan
    with pytest.raises(ValueError, match="score"):
        native.districts(image, -1, -1, score)
