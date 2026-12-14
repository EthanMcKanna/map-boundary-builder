"""Distinguish clipped roads from genuine detached service areas."""

import math

import cv2
import numpy as np
import pytest
from shapely.geometry import Point

from map_boundary_builder.segment import segment_image


def _service_map(*, island=False):
    image = np.full((500, 500, 3), (246, 244, 240), np.uint8)
    for y in range(90, 435, 42):
        cv2.line(image, (22, y), (440, y + 45), (214, 212, 207), 4)
    zone = np.zeros(image.shape[:2], np.uint8)
    cv2.circle(zone, (250, 250), 183, 1, -1)
    cv2.circle(zone, (230, 260), 50, 0, -1)
    if island:
        cv2.circle(zone, (488, 463), 18, 1, -1)
    inside = zone > 0
    image[inside] = image[inside] * 0.38 + np.array((246, 167, 29)) * 0.62
    return image


def _extract(image):
    data = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 75])[1]
    return segment_image(cv2.imdecode(data, cv2.IMREAD_COLOR)[:, :, ::-1].copy())


@pytest.mark.parametrize("angle", [22, 32, 42])
def test_clipped_diagonal_road_does_not_form_a_second_shell(angle):
    image = _service_map()
    end = (435, 470 + round(65 * math.tan(math.radians(angle))))
    cv2.line(image, (500, 470), end, (245, 209, 115), 15, cv2.LINE_AA)
    result = _extract(image)
    assert not result.mask[475:, 435:].any()
    assert result.pixel_geometry.geom_type == "Polygon"
    assert len(result.pixel_geometry.interiors) == 1


def test_compact_clipped_island_survives_road_filter():
    result = _extract(_service_map(island=True))
    assert result.mask[463, 488]
    assert result.pixel_geometry.contains(Point(488, 463))
    assert len(result.pixel_geometry.geoms) == 2
