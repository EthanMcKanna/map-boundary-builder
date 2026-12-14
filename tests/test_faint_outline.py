"""Sparse street grids should be distinguishable from plain outline art."""

import cv2
import numpy as np
import pytest

from map_boundary_builder.segment import _isolated_outline


@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("start", [0, 42])
def test_panel_rim_does_not_hide_an_interior_outline(dark, mirror, start):
    image = np.full((302, 314, 3), 207, np.uint8)
    image[:, ::19] = 184
    image[::27] = 177
    ring = np.array([(31, 70), (185, 36), (268, 91), (281, 222), (172, 179), (104, 251), (46, 201)])
    cv2.polylines(image, [ring], True, (26,) * 3, 2, cv2.LINE_AA)
    image[-3:] = 35
    image[start:, -4:] = 35
    if dark:
        image = cv2.bitwise_not(image)
    if mirror:
        image = cv2.flip(image, -1)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 32])
    assert ok
    mask = _isolated_outline(cv2.imdecode(encoded, cv2.IMREAD_COLOR))
    assert mask is not None
    truth = cv2.fillPoly(np.zeros(image.shape[:2], np.uint8), [ring], 1).astype(bool)
    if mirror:
        truth = truth[::-1, ::-1]
    assert np.count_nonzero(mask & truth) / np.count_nonzero(mask | truth) > .98


def test_frame_sized_stroke_with_interior_notch_still_counts_as_second_zone():
    image = np.full((400, 400, 3), 220, np.uint8)
    image[:, ::16] = 188
    ring = np.array([(76, 90), (248, 63), (315, 220), (188, 186), (69, 310)])
    cv2.polylines(image, [ring], True, (30,) * 3, 2, cv2.LINE_AA)
    assert _isolated_outline(image) is not None
    edge = np.array([(0, 0), (200, 33), (399, 0), (399, 399), (0, 399)])
    cv2.polylines(image, [edge], True, (30,) * 3, 2, cv2.LINE_AA)
    assert _isolated_outline(image) is None


def test_corner_attachment_does_not_excuse_an_interior_branch():
    from map_boundary_builder.segment import _panel_edge

    labels = np.zeros((310, 350), np.int32)
    labels[:, :3] = 1
    labels[-3:, :] = 1
    labels[18:23, :38] = 1
    assert _panel_edge(labels, 1)
    labels[145:150, :38] = 1
    assert not _panel_edge(labels, 1)


@pytest.mark.parametrize("dark", [False, True])
def test_faint_crossing_streets_verify_a_loop_on_a_shaded_background(dark):
    ring = np.array([(40, 101), (300, 38), (340, 156), (492, 94), (557, 359), (240, 447), (64, 370)])
    image = np.full((500, 600, 3), 215, np.uint8)
    image -= np.linspace(0, 8, 600, dtype=np.uint8)[None, :, None]
    cv2.polylines(image, [ring], True, (34,) * 3, 3, cv2.LINE_AA)
    if dark:
        image = cv2.bitwise_not(image)
    assert _isolated_outline(image) is None

    roads = np.zeros(image.shape[:2], np.uint8)
    for i in range(50, 530, 47):
        cv2.line(roads, (i, 65), (i + 76, 435), 6, 2)
        cv2.line(roads, (20, i), (490, i - 70), 6, 2)
    if dark:
        image += roads[:, :, None]
    else:
        image -= roads[:, :, None]
    mask = _isolated_outline(image)
    truth = cv2.fillPoly(np.zeros_like(roads), [ring], 1).astype(bool)
    assert mask is not None
    assert np.count_nonzero(mask & truth) / np.count_nonzero(mask | truth) > .98


def test_separated_notches_distinguish_an_almost_convex_zone_from_a_badge():
    angles = np.linspace(0, 2 * np.pi, 18, endpoint=False)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    for notches in ([], [2], [2, 9]):
        radius = np.full(18, 200)
        radius[notches] = 171
        points = np.rint(250 + directions * radius[:, None]).astype(np.int32)
        image = np.full((500, 500, 3), 225, np.uint8)
        image[:, ::15] = 205
        cv2.polylines(image, [points], True, (48,) * 3, 3, cv2.LINE_AA)
        mask = _isolated_outline(image)
        if len(notches) < 2:
            assert mask is None
        else:
            assert mask is not None
            truth = cv2.fillPoly(np.zeros(mask.shape, np.uint8), [points], 1).astype(bool)
            assert np.count_nonzero(mask & truth) / np.count_nonzero(mask | truth) > .98


def test_corner_touching_a_control_panel_on_a_dark_thumbnail():
    ring = np.array([
        (108, 50), (165, 50), (255, 109), (297, 159), (259, 228),
        (291, 309), (209, 388), (126, 372), (45, 305), (68, 232), (62, 172),
    ])
    image = np.full((469, 331, 3), 48, np.uint8)
    image[:, ::23] = 81
    cv2.polylines(image, [ring], True, (236,) * 3, 3, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (105, 63), (230,) * 3, -1)
    encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 55])[1]
    mask = _isolated_outline(cv2.imdecode(encoded, cv2.IMREAD_COLOR))
    assert mask is not None
    truth = cv2.fillPoly(np.zeros(mask.shape, np.uint8), [ring], 1).astype(bool)
    assert np.count_nonzero(mask & truth) / np.count_nonzero(mask | truth) > .98
