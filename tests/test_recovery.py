"""Registration after a first pass has too little evidence to place a map."""

from math import pi

import cv2
import numpy as np
import pytest

from map_boundary_builder import alignment, atlas, landmarks, reader, sites
from map_boundary_builder.georef_transform import lonlat_to_mercator
from map_boundary_builder.records import OcrLabel
from tools.evaluate_traffic import cases


def test_cartographic_notes_are_not_landmarks(monkeypatch):
    labels = [
        OcrLabel(text, 120, 100 + 20 * i, 50, 16, 98)
        for i, text in enumerate(("Map not to scale", "ścale", "Legend", "Scale House"))
    ]
    monkeypatch.setattr(landmarks, "grouped", lambda keys, streets: keys)
    assert landmarks.lookup(labels) == {"scalehouse": [3]}


def test_regional_fit_counts_a_stacked_landmark_once(monkeypatch):
    labels = [
        OcrLabel("Memorial", 85, 100, 68, 14, 95),
        OcrLabel("Memorial Elementary", 85, 108, 82, 30, 95),
        OcrLabel("Memorial", 490, 100, 68, 14, 95),
        OcrLabel("Valley Mall", 385, 360, 98, 14, 95),
    ]
    matches = [
        alignment.Association(i, label, label.text, -97, 32, "poi", 1, True)
        for i, label in enumerate(labels)
    ]
    votes = []

    def record(rows, *args, **kwargs):
        votes.extend(m.box if m.vote_id is None else m.vote_id for m in rows)
        return []

    monkeypatch.setattr(sites, "solve", record)
    assert sites._fit("Region", matches, 600, 410, 3, False) is None
    assert votes[0] == votes[1] and len(set(votes)) == 3


def test_site_records_reuse_spellings_but_rebind_observations(monkeypatch):
    calls = []

    class Index:
        def lookup(self, words, fuzzy, anchored, *, max_hits):
            calls.append((words, fuzzy, max_hits))
            assert anchored == fuzzy
            return [
                (i, word, word.title(), 1, 2, 3, "GB", "station", 0)
                for i, word in enumerate(words)
                if word != "unreadable"
            ]

    monkeypatch.setattr(sites, "table", lambda name: Index())
    cache = {}

    def read(words, *, marked=True, approximate=True, memo=cache):
        labels = [OcrLabel(word, 77 * i, 90, 60, 17, 98) for i, word in enumerate(words)]
        hits = sites.public_associations(
            labels, marked=marked, approximate=approximate, site_cache=memo
        )
        assert all(hit.label is labels[hit.box] for hit in hits)
        return [(hit.name, hit.box) for hit in hits]

    read(["Larchfield", "Unreadable", "Southbank"])
    words = ["Southbank", "Newmill", "Unreadable", "Larchfield", "Southbank"]
    assert read(words) == [("Southbank", 0), ("Southbank", 4), ("Newmill", 1), ("Larchfield", 3)]
    assert calls[-1] == (["newmill"], True, 257)
    assert read(words) == read(words, memo={})
    assert len(calls) == 3 and len(calls[-1][0]) == 4
    read(words, approximate=False)
    assert not calls[-1][1] and len(calls[-1][0]) == 4
    read(words, marked=False)
    assert calls[-1][2] == 25 and len(calls[-1][0]) == 4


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
