import numpy as np
import pytest

from map_boundary_builder import place_match
from map_boundary_builder.georef_transform import mercator_to_lonlat
from map_boundary_builder.georeference import _robust_similarity_fit_cached
from map_boundary_builder.ocr import OcrLabel
from map_boundary_builder.osm_places import PlacePoint


def controls(n, angle=0.0):
    rng = np.random.default_rng(337)
    points = rng.uniform(40, 760, size=(n, 2))
    coords = (points[:, 0] - 1j * points[:, 1]) * 12 * np.exp(1j * angle) + (100000 + 200000j)
    return [(x, -y, w.real, w.imag) for (x, y), w in zip(points, coords)]


@pytest.mark.parametrize("n", [5, 24, 64])
@pytest.mark.parametrize("angle", [0.0, -0.17, 0.85, -2.3])
def test_similarity_recovers_dense_and_rotated_maps_with_outlier(n, angle):
    rows = controls(n, angle)
    rows.append((100, -100, -20000, -10000))
    fit = _robust_similarity_fit_cached((500, None, 90, tuple(rows)))
    assert fit is not None
    assert fit[:4] == pytest.approx((12, angle, 100000, 200000), abs=1e-7)
    assert fit[4] == list(range(n))


def test_weak_rotation_or_degenerate_support_cannot_locate_map():
    for rows in (controls(4, 1.0), [(0, 0, 0, 0)] * 6, controls(2)):
        assert _robust_similarity_fit_cached((500, None, 90, tuple(rows))) is None


def test_place_consensus_without_city_uses_distinct_names_and_rejects_ambiguity(monkeypatch):
    labels = []
    index = {}
    for i, (x, y, mx, my) in enumerate(controls(9, 0.65)):
        name = f"Île Est {i}"
        point = PlacePoint(name, "suburb", *mercator_to_lonlat(mx, my))
        index[place_match._key(name)] = [point]
        labels.append(OcrLabel(f"ILEEST{i}", x, -y, 50, 10, 95))
    monkeypatch.setattr(place_match, "_place_index", lambda: index)
    result = place_match.fit_place_labels(tuple(labels), 800, 800, 3)
    assert result is not None
    assert result.transform.rotation_radians == pytest.approx(0.65)
    assert result.transform.meters_per_pixel == pytest.approx(12)
    # Two labels are within the 180 m duplicate-control radius.
    assert len(result.control_points) == 8
    assert place_match.fit_place_labels(tuple(labels), 800, 800, 10) is None
    assert place_match.fit_place_labels(tuple(labels[:3] * 5), 800, 800, 3) is None
    for group in index.values():
        point = group[0]
        group.append(PlacePoint(point.name, "suburb", point.lon + 10, point.lat))
    assert place_match.fit_place_labels(tuple(labels), 800, 800, 3) is None


def test_diagonal_strip_of_labels_is_not_strong_rotation_evidence():
    rows = [(100 * i, -100 * i, 1200 * i, 1200 * i) for i in range(8)]
    assert _robust_similarity_fit_cached((500, None, 90, tuple(rows))) is None


def test_inferred_name_requires_one_supported_area(monkeypatch):
    area = ("city", "Central", -100, 32, -100.2, 31.8, -99.8, 32.2)
    points = []
    for i in range(6):
        label = OcrLabel(str(i), i * 30, i * 10, 30, 18, 95)
        place = place_match.GeocodeResult(str(i), -100 + i * .01, 32, str(i), None, .8)
        points.append(place_match.ControlPoint(label, place))
    monkeypatch.setattr(place_match, "_named_areas", lambda: (area,))
    assert place_match.inferred_area_name(points) == "Central"
    assert place_match.inferred_area_name(points[:3]) is None
    neighbor = ("city", "Neighbor", -99.95, *area[3:])
    monkeypatch.setattr(place_match, "_named_areas", lambda: (area, neighbor))
    assert place_match.inferred_area_name(points) is None


def test_wide_city_requires_direct_center_label_and_preserves_region(monkeypatch):
    area = ("city", "Central", -100, 32, -100.2, 31.8, -99.8, 32.2)
    monkeypatch.setattr(place_match, "_named_areas", lambda: (area,))

    def point(text, lon):
        label = OcrLabel(text, lon * 100, 200, 30, 18, 95)
        place = place_match.GeocodeResult(text, lon, 32, text, None, .8)
        return place_match.ControlPoint(label, place)

    others = [point(str(i), -100 + i * .04) for i in [-4, -3, -2, -1, 1, 2, 3, 4]]
    assert place_match.inferred_area_name(others) is None
    assert place_match.inferred_area_name(others + [point("Central", -99.97)]) is None
    support = others + [point("Central", -100)]
    assert place_match.inferred_area_name(support) == "Central"
    assert place_match.inferred_area_name(support + [point("Edge", -99.79)]) is None
    region = ("region", "Metro", *area[2:])
    monkeypatch.setattr(place_match, "_named_areas", lambda: (area, region))
    assert place_match.inferred_area_name(support) == "Metro"
