"""Topology and transit regressions using independent, generated artwork."""

import cv2
import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Point, shape

from map_boundary_builder.extract import mask_to_geometry, write_overlay_image
from map_boundary_builder.geojson import geometry_to_geojson
from map_boundary_builder.georef_transform import GeoreferenceTransform, pixel_to_lonlat
from map_boundary_builder.segment import segment_image
from tools.evaluate_zone_geometry import complex_cases, score


def test_holes_and_islands_survive_polygonization_preview_and_export(tmp_path):
    mask = np.zeros((360, 580), np.uint8)
    cv2.rectangle(mask, (20, 20), (365, 334), 1, -1)
    cv2.circle(mask, (160, 140), 94, 0, -1)
    cv2.circle(mask, (160, 140), 32, 1, -1)
    cv2.circle(mask, (160, 140), 12, 0, -1)
    cv2.circle(mask, (470, 198), 80, 1, -1)
    cv2.circle(mask, (470, 198), 24, 0, -1)
    poly, count = mask_to_geometry(mask.astype(bool), simplify_px=8)
    assert count == 3 and poly.is_valid
    assert [len(p.interiors) for p in poly.geoms] == [1, 1, 1]
    assert all(p.exterior.is_ccw and not p.interiors[0].is_ccw for p in poly.geoms)
    tr = GeoreferenceTransform("Test", -97, 30, 0.5, 0.5, 3, 0.3, 1, "manual")
    geo = shape(geometry_to_geojson(poly, 580, 360, tr))
    assert geo.is_valid
    for p in ((25, 25), (160, 140), (160, 163), (125, 140), (470, 198), (470, 236)):
        expected = bool(mask[p[1], p[0]])
        assert poly.contains(Point(*p)) == expected
        assert geo.contains(Point(*pixel_to_lonlat(*p, 580, 360, tr))) == expected
    rgb = np.full((360, 580, 3), 235, np.uint8)
    path = tmp_path / "preview.png"
    write_overlay_image("unused", mask.astype(bool), path, rgb=rgb)
    with Image.open(path) as image:
        assert image.getpixel((160, 140)) == (235, 235, 235)
        assert min(image.getpixel((160, 163))) < 230
        assert np.array(image)[140, 250:260, 0].min() < 60


@pytest.mark.parametrize("frame", [False, True])
def test_service_area_excludes_loop_route_and_callouts(frame):
    rgb = np.full((675, 760, 3), 255, np.uint8)
    truth = np.zeros(rgb.shape[:2], np.uint8)
    points = np.int32(
        [
            (35, 230),
            (245, 80),
            (402, 117),
            (485, 350),
            (365, 535),
            (154, 454),
            (105, 324),
        ]
    )
    cv2.fillPoly(truth, [points], 1)
    rgb[truth > 0] = (252, 214, 147)
    for x in range(76, 478, 52):
        cv2.line(rgb, (x, 123), (x + 80, 473), (193, 191, 185), 2)
    route = (186, 41, 37)
    cv2.polylines(
        rgb,
        [np.int32([(329, 82), (495, 46), (675, 323), (560, 504), (443, 419)])],
        True,
        route,
        5,
    )
    cv2.rectangle(rgb, (495, 512), (686, 598), route, 2)
    cv2.putText(rgb, "Route 55", (509, 550), 0, 0.65, (41, 41, 41), 2)
    cv2.rectangle(rgb, (65, 531), (83, 549), (252, 214, 147), -1)
    if frame:
        rgb = cv2.copyMakeBorder(rgb, 112, 140, 25, 25, 0, value=(16, 16, 16))
        truth = cv2.copyMakeBorder(truth, 112, 140, 25, 25, 0)
    result = segment_image(rgb)
    assert (result.mask & truth).sum() / (result.mask | truth).sum() > 0.96
    assert not result.pixel_geometry.contains(Point(600, 310))
    assert result.contour_count == 1


@pytest.mark.parametrize("stress", [False, True])
def test_generated_zone_topology(stress):
    # Every case must retain holes and detached islands, even if the
    # missing area would be too small to move the global overlap score.
    for case in complex_cases(7891, 12, stress=stress):
        row = score(*case)
        assert row["passed"], row


@pytest.mark.parametrize("background", [255, 244, 24, 36])
def test_isolated_hole_crossed_by_roads(background):
    rgb = np.full((440, 560, 3), background, np.uint8)
    cv2.ellipse(rgb, (274, 211), (196, 158), 0, 0, 360, (26, 124, 233), -1)
    cv2.circle(rgb, (262, 221), 53, (background,) * 3, -1)
    for x in range(140, 390, 45):
        cv2.line(rgb, (x, 54), (x + 18, 387), (164,) * 3, 2)
    result = segment_image(rgb)
    assert result.mask[210, 130] and not result.mask[221, 262]
    assert len(result.pixel_geometry.interiors) == 1


def test_faint_wash_exclusion_beside_transit_line():
    rgb = np.full((520, 750, 3), 255, np.uint8)
    zone = np.int32([(96, 60), (565, 60), (688, 366), (420, 453), (83, 390)])
    cv2.fillPoly(rgb, [zone], (249, 247, 246))
    for y in range(93, 418, 51):
        cv2.line(rgb, (35, y), (703, y), (220, 221, 222), 5)
    cv2.ellipse(rgb, (313, 222), (41, 66), 0, 0, 360, (224, 244, 251), -1)
    cv2.line(rgb, (367, 12), (367, 496), (255, 255, 255), 16)
    cv2.line(rgb, (367, 12), (367, 496), (24, 131, 63), 7)
    cv2.rectangle(rgb, (329, 104), (431, 131), (255, 255, 255), -1)
    cv2.putText(rgb, "Park", (335, 124), 0, 0.55, (28, 28, 28), 1)
    result = segment_image(rgb)
    assert not result.mask[222, 313]
    assert result.mask[222, 222] and result.mask[222, 460]
    assert len(result.pixel_geometry.interiors) == 1


def test_road_crossing_an_island_does_not_promote_matching_legend_symbol():
    from map_boundary_builder.zone_fill import _enclosed_wash

    paper = (245, 244, 240)
    tint = (239, 186, 155)
    image = np.full((700, 700, 3), paper, np.uint8)
    for radius, color in ((245, tint), (78, paper)):
        cv2.circle(image, (350, 350), radius, color, -1)
        cv2.circle(image, (350, 350), radius, (40,) * 3, 2)

    # Same partially inked cell inside the exclusion and outside the map.
    for x, y in ((350, 350), (60, 60)):
        cv2.circle(image, (x, y), 12, tint, -1)
        cv2.line(image, (x - 15, y), (x + 15, y), (190,) * 3, 9)
        cv2.circle(image, (x, y), 12, (40,) * 3, 2)
    mask = _enclosed_wash(image)
    assert mask is not None
    assert mask[350, 350] and mask[211, 350]
    assert not mask[60, 60] and not mask[385, 350]


def test_clipped_road_does_not_hide_exclusions_or_remove_a_matching_satellite():
    from map_boundary_builder.zone_fill import _regions

    image = np.full((520, 520, 3), 245, np.uint8)
    evidence = np.zeros(image.shape[:2], np.uint8)
    for region, ink in (
        (np.s_[100:421, 50:421], (245, 195, 109)),
        (np.s_[486:, :157], (249, 213, 143)),
        (np.s_[:45, 450:495], (247, 192, 108)),
    ):
        image[region] = ink
        evidence[region] = 255
    cv2.circle(evidence, (200, 220), 54, 0, -1)
    mask = _regions(image, evidence, 5, "translucent")
    assert mask is not None
    assert mask[30, 460] and mask[130, 100]
    assert not mask[500, 90] and not mask[220, 200]
