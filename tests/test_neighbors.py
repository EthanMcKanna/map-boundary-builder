"""A shared boundary needs to survive both simplification and projection."""

import _boundary_native as native
import cv2
import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon

from map_boundary_builder import neighbors
from map_boundary_builder.proposals import Grid, Proposal, shared_results
from map_boundary_builder.segment import segment_image
from tools.evaluate_selection import measure
from tools.evaluate_shared_edges import scene
from tools.export_checks import preserves_partition


@pytest.mark.parametrize(
    "seed,count,side,style,quality",
    [
        (271013613, 4, 193, "light", 57),
        (1301008716, 4, 193, "dark", 57),
        (1247749000, 5, 320, "ramp", 57),
        (2121018182, 5, 320, "pale", 57),
        (31350360, 5, 320, "border", 57),
        (1085470982, 2, 268, "pale", 0),
        (2125991436, 5, 462, "pale", 0),
        (1425782735, 2, 540, "pale", 0),
        (1297339340, 4, 193, "border", 0),
        (1851696032, 5, 193, "light", 57),
        (1490062720, 5, 320, "light", 79),
        (827567862, 5, 193, "pale", 79),
        (1134482572, 4, 193, "pale", 57),
        (96856480, 4, 462, "pale", 57),
        (506527721, 4, 540, "pale", 57),
    ],
)
def test_printed_word_over_continuous_paint_or_exclusion(seed, count, side, style, quality):
    for excluded in (True, False):
        rgb, masks = scene(seed, count, side, style, excluded, quality)
        row = measure(seed, count, style, rgb, masks, partition=True)
        assert row["passed"], row


def subdivision():
    # One face has a straight side at the junction between two others.
    # The small enclosed fourth face has no junction and shares a whole ring.
    y, x = np.mgrid[:240, :320]
    labels = np.zeros(x.shape, np.uint8)
    labels[15:-15, 11:-11] = 1
    labels[(labels == 1) & (x >= 110)] = 2
    labels[(labels == 2) & (y > 74 + (x - 110) // 3 + 5 * np.sin(x / 12))] = 3
    labels[(x - 61) ** 2 + (y - 95) ** 2 < 30**2] = 4
    return labels


@pytest.mark.parametrize("tolerance", [0, 0.8, 2.5])
def test_t_junctions_and_enclosed_cycles_have_identical_arcs(tolerance):
    labels = subdivision()
    source = np.full((576, 824, 3), 240, np.uint8)
    grid = Grid(np.zeros((*labels.shape, 3), np.uint8), (15, 8, 812, 540), 824, 576, source)
    proposals = [
        Proposal.measured(grid, np.uint8(labels == j), "district", (0, 0, 0), 1, 1, 1, False)
        for j in (3, 1, 4, 2)
    ]
    out = shared_results(grid, proposals, tolerance)
    shapes = [p.pixel_geometry for p in out]
    assert preserves_partition([p.mask for p in out], shapes)
    assert shapely.coverage_is_valid(shapes)
    # Each adjoining pair must share a line. A gap passes coverage_is_valid
    # when the outside is still connected through it.
    for i, j in [(0, 1), (1, 2), (1, 3), (3, 0)]:
        assert shapes[i].intersection(shapes[j]).length > 100
    assert Polygon(shapes[1].interiors[0]).equals(shapes[2])
    with pytest.raises(ValueError, match="overlap"):
        shared_results(grid, [proposals[0]] * 2, tolerance)


def test_seam_solver_uses_all_interiors_and_checks_buffer_sizes():
    labels = subdivision()
    colors = [(246, 243, 240), (17, 94, 225), (246, 83, 103), (30, 184, 122), (120, 173, 201)]
    rgb = np.uint8(colors)[labels]
    inside = np.where(labels, 8, -8).astype(np.float32)
    walls = np.where(
        cv2.morphologyEx(labels, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)), 5, -5
    ).astype(np.float32)
    args = [rgb, rgb.astype(np.float32), inside, walls, colors[0], colors[1:3], []]
    result = native.neighbors(*args)
    assert len(result) == 4
    assert np.array_equal(sum(mask for mask, _, _ in result), labels > 0)
    for mask, color, confidence in result:
        assert confidence > 0.95
        assert mask[labels == colors.index(tuple(color))].mean() > 0.96
    for idx, value in [
        (1, rgb[:, :, :2]),
        (2, inside[:-1]),
        (3, walls.T),
        (4, (0, -1, 0)),
        (5, colors * 2),
        (6, [(30, 0, 256)]),
    ]:
        bad = args.copy()
        bad[idx] = value
        with pytest.raises(ValueError):
            native.neighbors(*bad)
    with pytest.raises(ValueError, match="label"):
        native.contours(np.uint8(labels == 1), 1.0, labels[:, :-1])


def test_explicit_seed_or_model_budget_leaves_independent_selection_available(monkeypatch):
    rgb, masks = scene(271013613, 4, 193, "light", False, 57)

    def unexpected(*_args):
        pytest.fail("Attempted joint inference")

    monkeypatch.setattr(neighbors, "rgb_fields", unexpected)
    grid = Grid.prepare(rgb)
    _, paper, palette = native.propose(grid.image, None, None, include_palette=True)
    assert neighbors.detect(grid, paper, palette, [], 1, lambda: False) is None
    depth = cv2.distanceTransform(np.uint8(masks[0]), cv2.DIST_L2, 5)
    _, _, _, seed = cv2.minMaxLoc(depth)
    choice = segment_image(rgb, hints={"seed_point": seed})
    assert choice.mask[seed[1], seed[0]]
    assert not choice.alternatives
