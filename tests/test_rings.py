"""One enclosing stroke can contain words, real cutouts and smaller islands."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from shapely.geometry import box

from map_boundary_builder import rings
from map_boundary_builder.extract import ExtractionResult
from map_boundary_builder.proposals import Grid
from tools.evaluate_cutouts import family, score


@pytest.mark.parametrize(
    "seed, style, short",
    [
        (1548180447, "light", None),
        (3195052021, "dark", None),
        (643956212, "color", None),
        (1548180447, "color", None),
        (3434754885, "color", None),
        (3954618007, "color", None),
        (2060127085, "light", 238),
        (643956212, "dark", 238),
        (2060127085, "color", 238),
    ],
)
def test_only_the_inner_strokes_change_on_the_same_map(seed, style, short):
    seen = []
    for name, rgb, mask, holes, islands, _ in family(seed, style, short, outline=True):
        result = score(rgb, mask, holes, islands, check_export=True)
        assert result["passed"], (name, result)
        assert result["export_ok"]
        seen.append(name)
    assert seen == ["labels", "rim", "island", "pair", "both"]


def test_measure_peaks_on_both_sides_of_a_stroke():
    region = box(31, 38, 212, 165)
    image = np.full((192, 252, 3), 231, np.uint8)
    cv2.rectangle(image, (31, 38), (212, 165), (30, 60, 110), 2)
    section = rings._sections(image, region)
    profile = rings._profile(section[0])
    assert min(rings._support(section, profile)) > 0.95
    cv2.rectangle(image, (31, 38), (212, 165), (30, 60, 110), -1)
    assert max(rings._support(rings._sections(image, region), profile)) < 0.1


def test_never_collapse_multiple_independent_areas(monkeypatch):
    image = np.full((192, 256, 3), 225, np.uint8)
    grid = Grid(image, (0, 0, 256, 192), 256, 192, image)
    mask = np.zeros(image.shape[:2], bool)
    mask[25:165, 20:113] = True
    info = {"method": "stroke", "outline_support": 0.98}
    left = ExtractionResult(
        mask, "overlay", box(20, 25, 112, 164), mask.mean(), 1, 0.98, diagnostics=info
    )
    right = replace(left, mask=mask[:, ::-1].copy(), pixel_geometry=box(143, 25, 235, 164))

    def unexpected(*args):
        pytest.fail("a supported choice should not trigger an extra read")

    monkeypatch.setattr(rings, "read_lines", unexpected)
    for peer in [right, replace(right, diagnostics={"method": "fill"})]:
        choice = replace(left, alternatives=(peer,), diagnostics={"method": "stroke"})
        assert rings.verify(grid, choice, None) is choice
    assert rings.verify(grid, left, lambda: False) is left


def test_unrelated_island_outside_the_hole_cannot_escape_its_parent(monkeypatch):
    image = np.full((192, 256, 3), 230, np.uint8)
    shape = box(28, 31, 224, 165)
    cv2.rectangle(image, (28, 31), (224, 165), (157, 14, 52), 2)
    cv2.rectangle(image, (75, 65), (125, 117), (157, 14, 52), 2)
    grid = Grid(image, (0, 0, 256, 192), 256, 192, image)
    mask = np.zeros(image.shape[:2], bool)
    mask[31:166, 28:225] = True
    current = ExtractionResult(
        mask,
        "overlay",
        shape,
        mask.mean(),
        1,
        0.95,
        diagnostics={"method": "stroke", "outline_support": 0.99},
    )
    outputs = np.full((3, 192, 256), -12, np.float32)
    outputs[0, mask] = 12
    outputs[1, 65:118, 75:126] = 12
    outputs[2, 90:110, 168:188] = 12
    monkeypatch.setattr(rings, "read_lines", lambda *args: (image, outputs))
    monkeypatch.setattr(rings, "_reread", lambda image, fields: fields)
    revised = rings.verify(grid, current, None)
    assert revised.contour_count == 1
    assert len(revised.pixel_geometry.interiors) == 1
    assert not revised.mask[90, 90] and revised.mask[95, 174]
