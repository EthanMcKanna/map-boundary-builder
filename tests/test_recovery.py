"""Registration after a first pass has too little evidence to place a map."""

from math import pi

import cv2
import numpy as np
import pytest

from map_boundary_builder import alignment, atlas, reader, sites
from map_boundary_builder.georef_transform import lonlat_to_mercator
from map_boundary_builder.records import OcrLabel
from tools.evaluate_traffic import cases


def test_traffic_geometry_confirms_the_venue_caption():
    hit, mirrored, wrong_region = cases(5144925, 1, cities=["Las Vegas"])
    assert hit["predicted"] == "Las Vegas" and hit["span_fraction"] < 0.01
    assert mirrored["predicted"] is wrong_region["predicted"] is None


def test_traffic_region_can_use_a_suffix_but_requires_a_word_boundary():
    def regions(caption, score=93):
        return atlas._traffic_regions([OcrLabel(caption, 250, 195, 110, 15, score)])

    assert regions("Downtown LasVegas") == {"Las Vegas"}
    assert not regions("Downtown NotLasVegas")
    assert not regions("Downtown LasVegas", 64)
    image = np.full((400, 480, 3), [76, 198, 126], np.uint8)
    assert atlas.register_traffic(image, [], "Austin", (0, 0, 480, 400)) is None


@pytest.mark.parametrize("clockwise", [True, False])
def test_rotated_readings_keep_original_coordinates_and_baselines(monkeypatch, tmp_path, clockwise):
    pixels = np.zeros((243, 390, 3), np.uint8)
    words = tuple(
        OcrLabel(name, 64, 85, 41, 15, 91, angle=0.07)
        for name in ("West", "East", "North", "South")
    )
    calls = []

    def read(path, image, **options):
        assert image.shape == (390, 243, 3)
        calls.append(options["cache"])
        return words if clockwise or len(calls) == 2 else ()

    monkeypatch.setattr(reader, "extract_ocr_labels_from_rgb", read)
    monkeypatch.setattr(reader.native, "glyphs", lambda *args: list(range(7)))
    path = tmp_path / "plain.png"
    rotated = reader.sideways_labels(path, pixels, (), cache=False)
    assert calls == [False] * (1 if clockwise else 2)
    assert len(rotated) == 4
    label = rotated[0]
    assert (label.x, label.y) == ((85, 178) if clockwise else (304, 64))
    assert label.angle == pytest.approx(0.07 + (-pi / 2 if clockwise else pi / 2))
    assert label.width == 41 and label.height == 15
    assert not reader.sideways_labels(path, pixels, words)
    monkeypatch.setattr(reader.native, "glyphs", lambda *args: [])
    assert not reader.sideways_labels(path, pixels, ())
    assert len(calls) == (1 if clockwise else 2)


def test_rural_markers_require_repeated_independent_support():
    # Several of these names recur in different parts of Germany.
    villages = [
        ("Schossin", 11.21727, 53.54428),
        ("Pampow", 11.35795, 53.56817),
        ("Gneven", 11.56805, 53.63538),
        ("Göhren", 11.60881, 53.53470),
        ("Tessin", 11.58728, 53.72447),
        ("Böken", 11.32808, 53.71011),
        ("Wendorf", 11.66348, 53.66840),
        ("Perlin", 11.17654, 53.58645),
    ]
    rgb = np.full((880, 1050, 3), 242, np.uint8)
    center = complex(*lonlat_to_mercator(11.42, 53.63))
    labels = []
    for i, (name, lon, lat) in enumerate(villages):
        p = (complex(*lonlat_to_mercator(lon, lat)) - center) / 66
        x, y = round(525 + p.real), round(440 - p.imag)
        cv2.circle(rgb, (x, y), 5, (22, 24, 26), -1, cv2.LINE_AA)
        labels.append(OcrLabel(name, x, y + (-18 if i % 2 else 18), len(name) * 9, 15, 96))

    def locate(image, words):
        return sites.joint_markers(image, words, None, 3, extra=[], recovering=True, villages=True)

    assert locate(rgb, labels[:4]) is None
    assert locate(rgb, labels[:4] * 3) is None
    assert locate(np.full_like(rgb, 242), labels) is None
    assert not alignment.match_places(labels[:3], 1050, 880, villages=True)
    candidate = locate(rgb, labels)
    assert candidate and candidate.automatic
    assert candidate.result.transform.city == "Schwerin"
    assert len(candidate.result.control_points) >= 7
