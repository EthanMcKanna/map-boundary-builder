"""Roads, caption plates and the position dot can share a region's palette."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from shapely.geometry import MultiPolygon, Point, Polygon, box

from map_boundary_builder.detail import _bridge_dot
from map_boundary_builder.extract import ExtractionResult
from map_boundary_builder.proposals import Grid, _rasterize
from tools.evaluate_street_overlays import evaluate, render


@pytest.mark.parametrize(
    "style, city, seed, card",
    [
        ("ink", "Denver", 3189365774, True),
        ("ink", "Nashville", 3869162457, False),
        ("ink", "Bay Area", 1444519543, True),
        ("ink", "Grand Rapids", 1853456322, True),
        ("ink", "Atlanta", 409409669, False),
        ("ink", "Bay Area", 2608716955, False),
        ("pale", "Austin", 3986121133, True),
        ("pale", "Tampa", 1376495010, True),
        ("pale", "Los Angeles", 2495722901, False),
        ("pale", "Denver", 164843727, True),
        ("pale", "San Francisco", 919368499, True),
        ("pale", "Miami", 3254672155, True),
        ("pale", "San Francisco", 4065044509, True),
        ("pale", "Dallas", 1397942083, True),
        ("night", "Miami", 2011904408, False),
        ("night", "San Francisco", 1822595830, False),
        ("night", "Bay Area", 3079107311, False),
        ("night", "San Francisco", 2355154212, False),
        ("muted", "Phoenix", 3850584759, False),
        ("muted", "Los Angeles", 2689083460, True),
        ("tint", "Dallas", 242478695, False),
        ("tint", "Bay Area", 527460654, True),
        ("tint", "Atlanta", 694525893, False),
    ],
)
def test_roads_and_type_leave_one_intact_region(style, city, seed, card):
    result = evaluate(render(city, seed, style, 3, card=card))
    assert result["passed"], result
    if style == "tint":
        assert result["iou"] > 0.99


@pytest.mark.parametrize(
    "city, seed, card",
    [
        ("Dallas", 1218011842, True),
        ("Bay Area", 2816296576, False),
        ("Bay Area", 217916661, True),
        ("Bay Area", 3988698125, True),
        ("Bay Area", 3857268154, True),
    ],
)
def test_sharp_fill_stops_at_the_inside_of_the_road(city, seed, card):
    result = evaluate(render(city, seed, "tint", 3, card=card))
    assert result["passed"] and result["iou"] > 0.98, result


def test_tinted_streets_do_not_split_a_solid_area_into_parcels():
    result = evaluate(render("Denver", 3142978188, "tint", 3, card=True))
    assert result["passed"] and result["iou"] > 0.97, result


@pytest.mark.parametrize("control", ["same_paint", "no_rim", "cutout", "peer", "disjoint", "gps"])
def test_small_sites_near_a_boundary_need_independent_marker_evidence(control):
    color = (195, 40, 62)
    dot = color if control == "same_paint" else (75, 45, 196)
    paper = (154, 136, 118)
    image = np.full((260, 310, 3), paper, np.uint8)
    x = 192 if control == "disjoint" else 175
    image[20:240, 20:175] = color
    center = (x, 130)
    body = box(20, 20, 175, 240)
    piece = Point(center).buffer(10)
    if control != "no_rim":
        cv2.circle(image, center, 14, (248, 248, 248), -1)
    cv2.circle(image, center, 10, dot, -1)
    if control == "cutout":
        body = Polygon(body.exterior, [box(150, 117, 159, 125).exterior])
    body = body.difference(Point(center).buffer(14))
    mask = _rasterize([body, piece], image.shape[:2])
    current = ExtractionResult(
        mask,
        "overlay",
        MultiPolygon([body, piece]),
        mask.mean(),
        2,
        0.99,
        diagnostics={"method": "fill", "color": color},
    )
    if control == "peer":
        current = replace(current, alternatives=(current,))
    assert current.pixel_geometry.is_valid
    checked = _bridge_dot(Grid.prepare(image, None), current)
    if control == "gps":
        assert checked.contour_count == 1
        assert checked.pixel_geometry.equals(box(20, 20, 175, 240))
        assert checked.mask[130, 165] and not checked.mask[130, 180]
    else:
        assert checked is current
