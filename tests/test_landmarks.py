"""Association, ambiguity and map-review guards with a fictional atlas."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from map_boundary_builder import landmarks as lm
from map_boundary_builder.georef_transform import lonlat_to_mercator, mercator_to_lonlat, pixel_to_lonlat
from map_boundary_builder.ocr import OcrLabel


@pytest.fixture
def scene(monkeypatch):
    rgb = np.full((800, 800, 3), 250, np.uint8)
    labels = []
    records = []
    origin = complex(*lonlat_to_mercator(-99, 38))
    gain = 6 * np.exp(1j * 0.038)
    places = (
        "Wharf Hall",
        "Canton Library",
        "Redwood Park",
        "Clifton Golf",
        "Cool Springs",
        "Shady Mill",
        "Rocky Creek",
        "Summit Academy",
        "Elm Farms",
    )
    for i, name in enumerate(places):
        x, y = 85 + 240 * (i % 3), 110 + 260 * (i // 3)
        p = origin + gain * complex(x, -y)
        lon, lat = mercator_to_lonlat(p.real, p.imag)
        records.append((lm.digest(lm.normalize(name)), round(lon * 1e5), round(lat * 1e5), 0))
        if i == 4:
            x, y = x - 141, y + 105
        cv2.rectangle(rgb, (x - 6, y - 6), (x + 6, y + 6), (24, 62, 161), -1)
        labels.append(OcrLabel(name, x + 55, y, 90, 14, 97))
    rows = np.array(sorted(records), dtype=lm.RECORD)
    monkeypatch.setattr(lm, "_index", lambda path: (rows, ["Foothills"]))
    return rgb, labels, rows


def test_recovers_pose_despite_displaced_marker(scene):
    rgb, labels, _ = scene
    fit = lm.locate(rgb, labels, None, 3)
    assert fit.transform.source == "osm-landmark-markers"
    assert fit.transform.city == "Foothills"
    assert len(fit.control_points) == 8
    assert pixel_to_lonlat(0, 0, 800, 800, fit.transform) == pytest.approx((-99, 38), abs=1e-5)
    assert fit.transform.meters_per_pixel == pytest.approx(6, abs=0.004)
    assert fit.transform.rotation_radians == pytest.approx(0.038, abs=0.001)
    assert lm.locate(rgb, labels, "Elsewhere", 3) is None
    assert lm.locate(rgb, labels, None, 9) is None
    assert lm.locate(rgb, labels[:3] * 5, None, 3) is None


def test_mirrored_and_text_only_never_auto_export(scene):
    rgb, labels, _ = scene
    text = lm.locate(np.full_like(rgb, 255), labels, None, 3)
    assert text.transform.source == "landmark-review"
    mirrored = lm.locate(rgb[:, ::-1].copy(), [replace(label, x=799 - label.x) for label in labels], None, 3)
    assert not mirrored or mirrored.transform.source == "landmark-review"


def test_same_names_in_two_identical_towns_are_ambiguous(monkeypatch, scene):
    rgb, labels, rows = scene
    shifted = rows.copy()
    shifted["lon"] += 100000
    shifted["region"] = 1
    both = np.sort(np.concatenate((rows, shifted)), order="hash")
    monkeypatch.setattr(lm, "_index", lambda path: (both, ["Foothills", "Hollow"]))
    assert lm.locate(rgb, labels, None, 3) is None
    assert lm.locate(rgb, labels, "Hollow", 3).transform.city == "Hollow"


def test_bundled_atlas_and_road_keys():
    assert lm.street_key("North Anderson Mill Rd.") == "andersonmill"
    assert lm.street_key("1st Avenue") is None
    assert lm.normalize("Café & Co.") == "cafeandco"
    markers = [OcrLabel("Robin Bledsoe Park", 10, 10, 70, 12, 98)]
    assert "Austin" in lm.lookup(markers)
    assert not lm.lookup([replace(markers[0], confidence=60)])
    for path in ("landmarks.npz", "streets.npz"):
        rows, regions = lm._index(path)
        assert np.all(rows["hash"][1:] >= rows["hash"][:-1])
        assert rows["region"].max() < len(regions)


def test_compact_controls_must_predict_corners(monkeypatch):
    rgb = np.full((800, 800, 3), 250, np.uint8)
    origin = complex(*lonlat_to_mercator(-98, 37))
    rows, labels = [], []
    for i, y in enumerate((380, 417, 372, 430, 414, 358, 401)):
        x = 140 + 90 * i
        name = f"Orchard {i}"
        z = origin + 6 * complex(x, -y)
        lon, lat = mercator_to_lonlat(z.real, z.imag)
        rows.append((lm.digest(lm.normalize(name)), round(lon * 1e5), round(lat * 1e5), 0))
        cv2.rectangle(rgb, (x - 6, y - 6), (x + 6, y + 6), (24, 62, 161), -1)
        labels.append(OcrLabel(name, x + 40, y, 60, 14, 96))
    rows = np.array(sorted(rows), dtype=lm.RECORD)
    monkeypatch.setattr(lm, "_index", lambda path: (rows, ["Meadow"]))
    fit = lm.locate(rgb, labels, None, 3)
    assert fit.transform.source == "osm-landmark-markers"
    assert pixel_to_lonlat(0, 0, 800, 800, fit.transform) == pytest.approx((-98, 37), abs=1e-5)

    # The same cluster in the corner of an oversized image cannot
    # constrain scale far enough to extrapolate the opposite edge.
    oversized = np.pad(rgb, ((0, 800), (0, 800), (0, 0)), constant_values=250)
    other = lm.locate(oversized, labels, None, 3)
    assert not other or other.transform.source == "landmark-review"


def test_unmarked_streets_require_independent_places(monkeypatch, scene):
    rgb, labels, rows = scene
    markerless = np.full_like(rgb, 255)
    # Keep seven street names without suffixes plus two named sites.
    names = {lm.digest(lm.normalize(label.text)) for label in labels[:2]}
    is_site = np.array([int(row["hash"]) in names for row in rows])
    monkeypatch.setattr(
        lm, "_index", lambda path: (rows[is_site if path == "landmarks.npz" else ~is_site], ["Meadow"])
    )
    labels += [replace(labels[0], text="Station")] * 4
    assert not lm.lookup(labels, streets=True)
    fit = lm.locate(markerless, labels, None, 3)
    assert fit.transform.source == "landmark-review"
    assert fit.transform.city == "Meadow"
    assert lm.locate(markerless, labels[1:] * 2, None, 3) is None


def test_station_parking_pictograms_and_joined_directions(monkeypatch):
    assert lm._site_key("Westside Park& Ride G P") == "westsideparkandride"
    assert lm._site_key("Lakewood Station P") == "lakewoodstation"
    assert lm._site_key("Station B") == "stationb"
    assert lm._site_key("Transit Plaza P") == "transitplazap"
    assert lm._site_key("North Park") == "northpark"
    rows = np.array([(lm.digest("fairview"), -10000000, 3200000, 0)], dtype=lm.RECORD)
    monkeypatch.setattr(lm, "_index", lambda path: (rows, ["Example"]))
    labels = [OcrLabel(name, 100, 100, 90, 16, 99) for name in ("EFairview Rd", "EFAIRVIEW RD", "EFairview")]
    assert lm.lookup(labels, streets=True)["Example"]["fairview"][0] == [0]
