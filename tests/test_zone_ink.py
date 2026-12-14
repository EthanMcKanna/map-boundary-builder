"""Printed zone regressions with obscured edges and detached coverage."""

import cv2
import numpy as np
from shapely.geometry import Point

from map_boundary_builder.segment import segment_image


def test_faint_satellite_is_preserved_but_legend_is_rejected():
    image = np.full((600, 880, 3), 255, np.uint8)
    wash = (248, 245, 242)
    cv2.ellipse(image, (540, 295), (261, 217), 0, 0, 360, wash, -1)
    cv2.ellipse(image, (135, 200), (27, 22), 0, 0, 360, wash, -1)
    cv2.rectangle(image, (48, 489), (85, 524), wash, -1)
    for y in range(65, 521, 57):
        cv2.line(image, (30, y), (870, y - 29), (220, 221, 224), 4)
    result = segment_image(image)
    assert result.mask[200, 135] and not result.mask[500, 60]
    assert result.pixel_geometry.contains(Point(135, 200))
    assert len(result.pixel_geometry.geoms) == 2


def test_muted_zone_includes_overprinted_park_but_not_detached_swatches():
    image = np.full((580, 780, 3), (218, 217, 219), np.uint8)
    cv2.ellipse(image, (330, 280), (250, 216), 0, 0, 360, (200, 230, 247), -1)
    cv2.rectangle(image, (490, 254), (574, 311), (195, 214, 142), -1)
    cv2.rectangle(image, (620, 373), (695, 421), (195, 214, 142), -1)
    for x in range(25, 710, 60):
        cv2.line(image, (x, 45), (x + 33, 520), (255, 255, 255), 3)
    result = segment_image(image)
    assert result.mask[279, 546]
    assert not result.mask[400, 660]
    assert result.pixel_geometry.contains(Point(546, 279))


def test_parallel_routes_on_dark_tint_do_not_cut_the_zone_in_half():
    image = np.full((500, 500, 3), (246, 244, 240), np.uint8)
    truth = np.zeros(image.shape[:2], np.uint8)
    cv2.ellipse(truth, (250, 250), (198, 189), 0, 0, 360, 1, -1)
    cv2.circle(truth, (205, 323), 31, 0, -1)
    for y in range(10, 490, 55):
        cv2.line(image, (0, y), (500, y + 75), (214, 212, 207), 3, cv2.LINE_AA)
    for y in (190, 203):
        cv2.line(image, (0, y), (500, y + 50), (245, 209, 115), 5, cv2.LINE_AA)
    inside = truth > 0
    image[inside] = image[inside] * 0.61 + np.array([237, 129, 97]) * 0.39
    dark = cv2.bitwise_not(image)
    data = cv2.imencode(".jpg", dark[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 70])[1]
    result = segment_image(cv2.imdecode(data, cv2.IMREAD_COLOR)[:, :, ::-1].copy())
    assert (result.mask & inside).sum() / (result.mask | inside).sum() > 0.98
    assert result.pixel_geometry.contains(Point(250, 218))
    assert not result.pixel_geometry.contains(Point(205, 323))


def test_printed_arm_crosses_station_symbol_but_not_blank_gap():
    image = np.full((500, 640, 3), 255, np.uint8)
    fill = (250, 204, 118)
    cv2.ellipse(image, (226, 260), (195, 189), 0, 0, 360, fill, -1)
    cv2.rectangle(image, (390, 252), (532, 268), fill, -1)
    cv2.circle(image, (540, 260), 55, fill, -1)
    for y in range(84, 450, 55):
        cv2.line(image, (60, y), (475, y - 22), (175, 176, 180), 3)
    cv2.rectangle(image, (451, 249), (466, 271), (10, 100, 175), -1)
    assert segment_image(image).pixel_geometry.geom_type == "Polygon"
    cv2.rectangle(image, (451, 249), (466, 271), (255, 255, 255), -1)
    assert len(segment_image(image).pixel_geometry.geoms) == 2
