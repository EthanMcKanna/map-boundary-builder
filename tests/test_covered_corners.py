"""An obscured vertex must not change the topology of a single painted area."""

import numpy as np
import pytest

from map_boundary_builder import proposals
from tools.evaluate_corners import pair
from tools.evaluate_screenshot_outlines import score


@pytest.mark.parametrize(
    ("style", "seed"),
    [
        ("red", 246538332),  # a park seen through the fill
        ("blue", 246538416),  # lettering across an indentation
        ("graphite", 246538686),  # three gray layers and a busy street grid
        ("graphite", 246538769),
    ],
)
def test_label_near_a_corner_keeps_one_face_through_geojson(style, seed):
    for image, shape, _ in pair(seed, style, tilted=True):
        result = score(image, shape)
        assert result["one_shot"] and result["export_ok"]
        assert result["iou"] >= 0.96
        if style == "graphite":
            assert result["passed"]


def test_terrain_can_be_more_common_than_the_gray_wash():
    image = np.full((320, 320, 3), 239, np.uint8)
    image[48:272, 48:272] = 220
    image[64:256, 81:233] = 206
    image[115:195, 81:233] = 190
    assert proposals.native.tone_levels(image) == [239, 206]
    # Adjacent histogram bins on the same peak do not establish a second surface.
    image[48:272, 48:272] = 237
    assert proposals.native.tone_levels(image) is None
