"""Regression tests for refining well-supported regional label fits."""

import cv2
import numpy as np
import pytest

from map_boundary_builder import road_match, street_consensus
from map_boundary_builder.geocoder import GeocodeResult
from map_boundary_builder.georef_transform import (
    GeoreferenceTransform, lonlat_to_mercator, mercator_to_lonlat, pixel_to_lonlat,
)
from map_boundary_builder.georeference import ControlPoint, GeoreferenceResult
from map_boundary_builder.ocr import OcrLabel


def regional_map(city, drift=1):
    """A high-confidence label fit with a shared scale and position bias."""
    tile = road_match._tile(city)
    center = len(tile) // 2
    crop = tile[center - 650:center + 650, center - 800:center + 800]
    strokes = cv2.dilate(crop, np.ones((2, 2), np.uint8))
    gray = cv2.resize(230 - strokes // 3, (800, 650), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    h, w = gray.shape
    resolution, towns = road_match._metadata()
    res = towns[city].get("resolution", resolution)
    x, y = lonlat_to_mercator(*towns[city]["center"])
    lon, lat = mercator_to_lonlat(x + drift * 9 * res, y - drift * 12 * res)
    seed = GeoreferenceTransform(city, lon, lat, .5, .5, 2 * res * (1 + .028 * drift),
                                 .015 * drift, .91, "labels")
    controls = []
    for i in range(12):
        a, b = (i % 4 + 1) * w / 5, (i // 4 + 1) * h / 4
        u, v = pixel_to_lonlat(a + (-1)**i * 4, b + (-1)**(i // 4) * 6, w, h, seed)
        key = f"Site {i}"
        controls.append(ControlPoint(OcrLabel(key, a, b, 48, 15, 99),
                                     GeocodeResult(key, u, v, key, None, 1)))
    return rgb, GeoreferenceResult(seed, controls, 14 * res, 24 * res), (x, y), res


@pytest.mark.parametrize("city", ["Austin", "Bay Area", "Denver"])
def test_refine_regional_offset_without_global_search(monkeypatch, city):
    def unexpected(*args, **kwargs):
        pytest.fail("label controls should already identify the region")

    monkeypatch.setattr(street_consensus, "_locations", unexpected)
    rgb, fit, center, res = regional_map(city)
    result = road_match.refine_label_fit(rgb, fit)
    transform = result.transform
    assert result.road_match.tie_points >= 18
    assert np.linalg.norm(np.subtract(lonlat_to_mercator(transform.lon, transform.lat), center)) < 3 * res
    assert abs(transform.meters_per_pixel / (2 * res) - 1) < .003
    assert abs(transform.rotation_radians) < .003
    assert road_match.refine_label_fit(rgb[:, ::-1].copy(), fit) is fit
    assert road_match.refine_label_fit(np.full_like(rgb, 255), fit) is fit


def test_keep_well_aligned_prior():
    rgb, fit, _, _ = regional_map("Austin", drift=0)
    assert road_match.refine_label_fit(rgb, fit) is fit


@pytest.mark.parametrize("shape,size", [
    ((901, 1261), (192, 142)), ((800, 800), (160, 160)), ((104, 77), (33, 40)),
])
def test_area_average_matches_opencv_up_to_half_integer_rounding(shape, size):
    image = np.random.default_rng(12891).integers(0, 256, size=shape, dtype=np.uint8)
    reference = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    result = street_consensus._area_average(image, size)
    assert result.dtype == np.float32
    assert np.max(np.abs(result - reference)) <= 1
    assert np.mean(np.abs(result - reference)) < .001
