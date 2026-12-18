"""Check the final vector topology, including paint beneath the lettering."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import shapely

from map_boundary_builder import tonal
from map_boundary_builder.extract import ExtractionHints
from map_boundary_builder.proposals import Grid, native
from map_boundary_builder.segment import segment_image
from tools.evaluate_cutouts import family, score


def streets():
    image = np.full((480, 592, 3), 239, np.uint8)
    for x in range(30, 570, 49):
        cv2.line(image, (x, 0), (x + 18, 480), (202,) * 3, 4, cv2.LINE_AA)
    for y in range(18, 479, 61):
        cv2.line(image, (0, y), (592, y - 5), (202,) * 3, 2, cv2.LINE_AA)
    cv2.putText(image, "ROAD D", (275, 216), 0, 0.56, (83,) * 3, 1, cv2.LINE_AA)
    return image


def test_road_cells_do_not_trigger_inference(monkeypatch):
    from map_boundary_builder import segment

    image = streets()
    assert native.bare_network(image)
    monkeypatch.setattr(segment, "_model_segmentation", lambda *a: pytest.fail("unmarked streets"))
    with pytest.raises(ValueError, match="No service-area"):
        segment_image(image)


@pytest.mark.parametrize("color", [(45,) * 3, (81, 133, 231), (20, 161, 92)])
def test_single_pixel_stroke_over_roads_preserves_letter_counters(color):
    image = streets()
    shell = np.int32([(114, 60), (468, 103), (499, 296), (394, 401), (183, 377), (75, 247)])
    truth = cv2.fillPoly(np.zeros(image.shape[:2], np.uint8), [shell], 1)
    cv2.polylines(image, [shell], True, color, 1, cv2.LINE_AA)
    assert not native.bare_network(image)
    r = segment_image(image)
    assert not r.alternatives
    assert r.pixel_geometry.is_valid and r.pixel_geometry.geom_type == "Polygon"
    assert not r.pixel_geometry.interiors
    assert (r.mask & truth).sum() / (r.mask | truth).sum() > 0.97


def test_guided_and_automatic_do_not_share_the_network_rejection(monkeypatch):
    image = streets()
    cv2.circle(image, (286, 237), 137, (241, 143, 61), -1)
    monkeypatch.setattr(native, "bare_network", lambda *_: pytest.fail("explicit target"))
    result = segment_image(image, hints=ExtractionHints(seed_point=(276, 255)))
    assert result.mask[237, 286] and not result.mask[22, 22]


@pytest.mark.parametrize("style", ["light", "dark"])
@pytest.mark.parametrize("short", [None, 208])
def test_shifted_islands_remain_separate_and_labels_never_cut_the_fill(style, short):
    for name, image, mask, gaps, islands, _ in family(38168391, style, short):
        row = score(image, mask, gaps, islands)
        assert row["passed"], (name, row)


@pytest.mark.parametrize("invert", [False, True])
def test_road_shield_does_not_expose_unpainted_paper(invert):
    def value(level):
        return 255 - level if invert else level

    paper, fill = levels = value(15), value(60)
    chip = np.full((80, 96, 3), fill, np.uint8)
    sign = (value(191),) * 3
    ink = (value(37),) * 3
    cv2.rectangle(chip, (14, 19), (81, 60), sign, -1)
    cv2.putText(chip, "436", (22, 50), 0, 0.83, ink, 2, cv2.LINE_AA)
    inside = np.array([[21, 26], [73, 26], [73, 54], [21, 54]])
    assert tonal._overprint(chip, levels, inside)
    # An exclusion may have a bright perimeter, or the very same shield
    # printed inside it. In both cases preserve the exposed map.
    chip[30:51, 26:69] = paper
    assert not tonal._overprint(chip, levels, inside)
    chip[20:60, 15:81] = paper
    chip[28:54, 23:73] = sign
    assert not tonal._overprint(chip, levels, inside)


def test_a_pin_has_a_chromatic_edge_but_a_symbol_inside_a_gap_does_not():
    a = np.full((80, 80, 3), 200, np.uint8)
    cv2.circle(a, (40, 40), 24, (245, 20, 32), 5, cv2.LINE_AA)
    t = np.linspace(0, 2 * np.pi, 80)
    rays = np.column_stack([np.cos(t), np.sin(t)])
    assert tonal._colored_ring(a, 40 + 24 * rays, 48)
    assert not tonal._colored_ring(a, 40 + 36 * rays, 72)


def test_surface_alone_cannot_propose_a_boundary(monkeypatch):
    image = np.full((380, 500, 3), 238, np.uint8)
    image[:, 300:] = 165
    grid = Grid.prepare(image)
    assert tonal.detect(grid, lambda: False) is None
    bad = np.zeros((3, 224, 224), np.float32)
    bad[0, 54:165, 54:165] = 1
    monkeypatch.setattr(tonal, "_read", lambda *a, **kw: (bad, np.array([500, 380]) / 224))
    assert tonal.detect(grid, None) is None


def test_band_only_accepts_closed_finite_in_bounds_rings():
    image = streets()
    shell = [(100.0, 100.0), (290.0, 60.0), (410.0, 386.0), (203.0, 365.0), (100.0, 100.0)]
    assert native.band(image, shell, -1) is None
    with pytest.raises(ValueError, match="light or dark"):
        native.band(image, shell, 0)
    with pytest.raises(ValueError, match="closed"):
        native.band(image, shell[:-1], 1)
    for x in (-2.0, float("inf"), float("nan"), 600.0):
        with pytest.raises(ValueError, match="outside"):
            native.band(image, [shell[0], (x, 105), *shell[2:]], -1)


def test_contact_at_one_pixel_preserves_a_valid_exclusion():
    scores = np.full((64, 64), -8, np.float32)
    scores[4:21, 4:21] = 4
    scores[21:27, 21:27] = 4
    parts = list(tonal._shapes(scores, 0, 1, np.zeros(2), np.ones(2)))
    assert len(parts) == 1
    assert parts[0].is_valid and shapely.area(parts[0]) > 200
