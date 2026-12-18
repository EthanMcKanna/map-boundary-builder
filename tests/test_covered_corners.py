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


@pytest.mark.parametrize(
    ("style", "seed", "tilted"),
    [
        ("red", 1176283177, True),  # a park overlapping the west edge
        ("blue", 1176283309, True),  # a group of blocks outside the wash
        ("blue", 4200995655, False),  # a road separates two halves of the same fill
        ("chalk", 246538590, True),
        ("graphite", 246538736, True),
        ("graphite", 10121335, False),
        ("graphite", 1176283748, True),  # a street at the foot of the missing corner
        ("chalk", 1176283604, True),
        ("red", 1176283182, True),  # two competing line fits
        ("red", 4199674672, False),
        ("blue", 4200995675, False),
        ("red", 2213378426, True),  # a compact park completely inside the wash
        ("red", 2213378475, True),
        ("red", 2213378479, True),
        ("red", 2213378482, True),
        ("blue", 2213378510, True),
        ("blue", 864315016, False),
        ("red", 862994103, False),  # a compressed point and a flat end under the same label
        ("red", 4199674712, False),  # only a faint wash still marks the cut
        ("blue", 1176283268, True),
        ("blue", 5188581, False),
        ("graphite", 2213378905, True),
        ("graphite", 869247821, False),  # a faint outline around a dark region
    ],
)
def test_follow_the_paint_across_parks_roads_and_captions(style, seed, tilted):
    for image, truth, _ in pair(seed, style, tilted=tilted):
        result = score(image, truth)
        assert result["one_shot"] and result["export_ok"]
        assert result["passed"], result


@pytest.mark.parametrize("seed", [1176283149, 1176283166])
def test_a_weak_parcel_grid_cannot_cut_up_a_tinted_surface(seed):
    for image, truth, _ in pair(seed, "red", tilted=True):
        result = score(image, truth)
        assert result["one_shot"] and result["export_ok"], result
        assert result["iou"] > 0.96, result


def test_transition_without_a_stroke_keeps_the_measured_curve():
    import cv2

    image = np.full((440, 600, 3), 247, np.uint8)
    cv2.ellipse(image, (290, 220), (198, 137), 16, 0, 360, (155, 88, 245), -1)
    points = cv2.findContours(
        np.uint8(image[:, :, 1] < 150), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0][0].reshape(-1, 2)
    shell = np.vstack([points, points[:1]]).tolist()
    assert proposals.native.outline(image, shell, [], False, allow_transition=True) is None


@pytest.mark.parametrize("thickness", [1, 2])
def test_white_outline_continues_across_a_highway_shield(thickness):
    import cv2
    from shapely.geometry import Polygon

    points = np.int32(
        [
            [75, 245],
            [235, 165],
            [295, 65],
            [395, 125],
            [450, 235],
            [415, 385],
            [275, 440],
            [180, 365],
        ]
    )
    image = np.full((500, 500, 3), 16, np.uint8)
    cv2.fillPoly(image, [points], (60,) * 3)
    cv2.rectangle(image, (125, 192), (195, 212), (135,) * 3, 2)
    cv2.rectangle(image, (130, 199), (190, 205), (180,) * 3, -1)
    cv2.putText(image, "172", (131, 203), 0, 0.7, (30,) * 3, 2, cv2.LINE_AA)
    cv2.polylines(image, [points], True, (235,) * 3, thickness, cv2.LINE_AA)
    # The initial surface estimate follows the top of the shield.
    prior = [points[0], [125, 192], [195, 192], *points[1:], points[0]]
    contour, support, _ = proposals.native.outline(image, prior, [], True)
    assert support > 0.97
    assert Polygon(contour).hausdorff_distance(Polygon(points)) < 1


def test_terrain_must_repeat_outside_both_candidates():
    image = np.full((200, 320, 3), 240, np.uint8)
    tint = np.zeros(image.shape[:2], np.uint8)
    tint[25:175, 20:200] = 1
    image[tint != 0] = [196, 210, 240]
    image[60:140, 96:200] = [172, 202, 216]
    alternative = np.zeros_like(tint)
    alternative[60:140, 200:255] = 1
    image[alternative != 0] = [210, 230, 210]
    assert not proposals.native.shared_tint(image, tint, alternative)
    image[40:160, 280:300] = [210, 230, 210]
    assert proposals.native.shared_tint(image, tint, alternative)
    image[alternative != 0] = [225, 115, 165]
    assert not proposals.native.shared_tint(image, tint, alternative)


def test_single_pixel_gaps_need_a_diagonal_and_matching_ink():
    image = np.full((50, 50, 3), 240, np.uint8)
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[5:45, 5:45] = 1
    image[mask != 0] = [184, 207, 244]
    mask[15, 15] = mask[16, 16] = mask[34, 34] = 0
    repaired, count = proposals.native.restore(image, mask)
    assert count == 2 and repaired[15, 15] and repaired[16, 16] and not repaired[34, 34]
    image[mask == 0] = 240
    assert proposals.native.restore(image, mask) is None


def test_enclosed_terrain_requires_both_transmission_and_a_match_outside():
    shared_tint = proposals.native.shared_tint
    image = np.full((200, 320, 3), 240, np.uint8)
    area = np.zeros(image.shape[:2], np.uint8)
    area[25:175, 20:200] = 1
    image[area != 0] = [196, 210, 240]
    inner = np.zeros_like(area)
    inner[65:135, 75:145] = 1
    image[inner != 0] = [172, 202, 216]
    assert not shared_tint(image, area, inner, enclosed=True)
    image[40:160, 280:300] = [210, 230, 210]
    assert shared_tint(image, area, inner, enclosed=True)
    image[inner != 0] = [210, 230, 210]
    assert not shared_tint(image, area, inner, enclosed=True)
    image[inner != 0] = 240
    assert not shared_tint(image, area, inner, enclosed=True)
    for missing in (None, inner[:10], area[:, :20].copy()):
        with pytest.raises(ValueError, match="Invalid tint survey"):
            shared_tint(image, area, missing, enclosed=True)


def test_covered_vertex_with_a_tight_inset_stays_a_single_polygon():
    for image, truth, _ in pair(2213378484, "red", tilted=True):
        result = score(image, truth)
        assert result["one_shot"] and result["export_ok"]
        assert result["iou"] > 0.98
