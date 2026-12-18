"""Small type should recover a camera only when independent points agree."""

from dataclasses import replace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import box

from map_boundary_builder import alignment, evidence, lettering, pipeline, sites
from map_boundary_builder.records import OcrLabel


def test_packaged_readers_locate_short_and_long_lines_on_odd_size_map():
    image = Image.new("RGB", (667, 483), (229, 238, 236))
    draw = ImageDraw.Draw(image)
    names = ["Radcliffe", "Latham Park", "Vernon Mall", "Briarwood", "Dover", "Sumner Houses"]
    centers = {}
    for i, name in enumerate(names):
        x, y = 146 + (i % 2) * 352, 82 + (i // 2) * 130
        centers[alignment.key(name)] = (x, y)
        draw.text(
            (x, y),
            name,
            font=ImageFont.load_default(14 + i % 3),
            anchor="mm",
            fill=(56, 62, 72),
            stroke_width=1,
            stroke_fill="white",
        )
        draw.ellipse((x - 2, y - 18, x + 2, y - 14), fill="black")
    words = lettering.captions(np.array(image), (), 4).words
    seen = set()
    for word in words:
        k = alignment.key(word.text)
        if k in centers:
            assert 60 <= word.confidence <= 100
            assert (word.x, word.y) == pytest.approx(centers[k], abs=5)
            seen.add(k)
    assert seen == set(centers)


def test_ctc_repetitions_need_a_blank_and_short_strings_are_dropped():
    data = np.full((2, 8, len(lettering._ALPHABET)), -8.0, np.float32)
    for j, line in enumerate(("baa_l_ly", "boo___kk")):
        for i, ch in enumerate(line):
            data[j, i, lettering._ALPHABET.index(ch)] = 12
    box = (240, 145, 90, 26, 0.5, 1.0)
    (word,) = lettering._decode(data, (box, box))
    assert word.text == "bally"
    assert word.oriented_box == box[:5]


def test_symbol_layout_uses_repeated_print_positions_even_if_one_box_is_off_center():
    image = Image.new("RGB", (640, 384), "#dee7db")
    draw = ImageDraw.Draw(image)
    labels = []
    names = ["Hampton", "Kingston", "Windsor", "Franklin"]
    for i, name in enumerate(names):
        x, y = 144 + (i % 2) * 318, 88 + (i // 2) * 174
        draw.text((x, y), name, font=ImageFont.load_default(15), anchor="mm", fill="#172133")
        draw.ellipse((x - 2, y - 16, x + 2, y - 12), fill="#172133")
        shift = 18 if i == 3 else 0
        labels.append(OcrLabel("unreadable", x + shift, y, 80 + 2 * shift, 24, 83))
    rgb = np.array(image)
    words = lettering.symbol_words(rgb, labels)
    assert {alignment.key(n) for n in names} <= {w.text for w in words}
    assert all(w.angle == 0 for w in words)
    # Alternate crops of a single caption do not establish repetition.
    assert not lettering.symbol_words(rgb, [labels[0]] * 8)
    assert not lettering.symbol_words(np.zeros_like(rgb), labels)
    with pytest.raises(ValueError):
        lettering.native.symbol_captions(rgb, [labels[0].oriented_box] * 65)


def search_for(names):
    return pipeline._PlacementSearch(
        None,
        np.full((720, 960, 3), 245, np.uint8),
        None,
        tuple(names),
        None,
        pipeline.PipelineOptions(),
        {"timings": {}, "ocr_mode": "normal"},
        False,
    )


def test_crops_are_reused_without_promoting_a_partial_match(monkeypatch):
    found = [
        OcrLabel("Ratmalana", 218.41, 549.53, 90, 19, 96),
        OcrLabel("Kottawa", 703.1, 349.94, 70, 19, 96),
        OcrLabel("Kirilapone", 222.07, 258.53, 100, 19, 96),
        OcrLabel("Battaramulla South", 409.72, 131.64, 180, 19, 96),
    ]
    calls = []

    def captions(rgb, known, needed):
        calls.append(needed)
        return lettering.Scan((found[1], found[2], replace(found[2], x=found[2].x + 1)))

    monkeypatch.setattr(lettering, "captions", captions)
    search = search_for(found[:1])
    assert not search._read_captions()
    assert search.labels == (found[0],) and not search.prior
    search._observe((found[0], found[3]))
    fit = search._read_captions()
    assert fit and fit.automatic
    assert fit.result.transform.city == "Maharagama"
    assert not search._read_captions()
    assert calls == [4]


def test_failed_model_does_not_cache_a_missed_placement_or_erase_previous_evidence(monkeypatch):
    word = OcrLabel("Edmonton", 120, 71, 84, 22, 91)
    search = search_for([word])

    def error(*_):
        raise RuntimeError("reader failed")

    monkeypatch.setattr(lettering, "captions", error)
    assert search._read_captions() is None
    assert search.labels == (word,)
    assert search.timings["caption_error"] == "RuntimeError"
    assert not search.cacheable


def test_fine_print_reuses_boxes_and_stops_before_redetection(monkeypatch):
    rgb = np.zeros((240, 320, 3), np.uint8)
    boxes = ((90, 52, 80, 24, 0, 1),)
    initial = lettering.Scan(boxes=boxes)
    calls = []

    def read(_, selected, *args, model=None):
        calls.append((selected, model))
        return (OcrLabel("Vernon", *boxes[0][:4], 85),)

    monkeypatch.setattr(lettering, "_recognize", read)
    monkeypatch.setattr(lettering, "_lines", lambda *_: pytest.fail("unexpected redetection"))
    assert not list(lettering.fine_print(rgb, lettering.Scan(), 4))
    scan = next(lettering.fine_print(rgb, initial, 4))
    assert scan.boxes == boxes and scan.words[0].text == "Vernon"
    assert calls and all(box == boxes and reader == lettering._FINE_READER for box, reader in calls)
    assert not initial.words


@pytest.mark.parametrize("dark", [True, False])
def test_faint_lines_are_detected_separately_but_read_on_the_original(dark):
    gray = np.full((480, 720), 35, np.uint8)
    gray[60:63, 100:141] = 96
    gray[90:93, 100:141] = 220
    if not dark:
        gray = 255 - gray
    rgb = np.repeat(gray[..., None], 3, axis=2)
    rgb[:, 250:, 0] = 150 if dark else 105
    layers = list(lettering._faint_layers(rgb, gray))
    quiet, pixels, _ = layers[0]
    assert quiet is pixels
    assert np.array_equal(quiet, gray)
    for detect, pixels, _ in layers[1:]:
        assert pixels is gray
        contrast = detect if dark else 255 - detect
        assert contrast[61, 120] > contrast[91, 120] + 100
    assert len(layers) == 3
    # A tall screen already at the detector limit should only get one
    # reading of the foreground-suppressed image.
    tall = np.tile(gray, (4, 1))
    assert len(list(lettering._faint_layers(np.tile(rgb, (4, 1, 1)), tall))) == 2


def test_washed_out_landmarks_survive_stronger_road_labels(tmp_path, monkeypatch):
    from tools.evaluate_place_challenge import evaluate

    monkeypatch.setenv("MAP_BOUNDARY_BLOCK_NETWORK", "1")
    # Relative point positions and a known projected camera for Antibes.
    # Cover the same ground three times, changing only the label positions.
    scene = (
        "Antibes",
        "FR",
        793136.90 + 5400869.77j,
        34.64524 - 3.00862j,
        [
            (-306.90, 163.72, "La Malmaison"),
            (11.09, 1.21, "Picasso Museum"),
            (-33.05, 55.29, "Juan-les-Pins"),
            (-335.47, 49.76, "Le Cannet"),
            (-263.37, -159.40, "Sophia Antipolis"),
        ],
        3291428678,
    )
    for variant in (None, "reflected", "shuffled"):
        result = evaluate(tmp_path / "coast.jpg", scene, variant, style="washed")
        assert result["passed"], result


def test_failed_retry_keeps_observations_and_is_not_cached_or_repeated(monkeypatch):
    labels = tuple(OcrLabel(f"Line {i}", i * 120, 71, 84, 22, 91) for i in range(1, 5))
    search = search_for(labels)
    search.captions = lettering.Scan(boxes=((120, 71, 84, 22, 0, 1),))
    calls = []

    def broken(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("bad checkpoint")

    monkeypatch.setattr(lettering, "_recognize", broken)
    assert not search._fine_print()
    assert search.timings["caption_error"] == "RuntimeError"
    assert not search._fine_print()
    assert len(calls) == 1
    assert search.labels == labels and not search.cacheable


def test_inferred_box_centres_are_only_usable_at_verified_symbols(monkeypatch):
    labels = tuple(OcrLabel(f"Line {i}", i * 120, 71, 84, 22, 91) for i in range(1, 5))
    search = search_for(labels)
    search.captions = lettering.Scan(boxes=((120, 71, 84, 22, 0, 1),))
    inferred = OcrLabel("Evergreen", 241, 89, 81, 20, 98)
    calls = []
    monkeypatch.setattr(lettering, "symbol_words", lambda *_: (inferred,))
    monkeypatch.setattr(lettering, "fine_print", lambda *_: iter(()))
    monkeypatch.setattr(sites, "joint_markers", lambda _, rows, *a, **kw: calls.append(rows))
    monkeypatch.setattr(sites, "public_fit", lambda *a, **k: pytest.fail("unverified centres"))
    assert not search._fine_print()
    assert len(calls) == 1 and inferred in calls[0]
    assert search.labels == labels and not search.prior


@pytest.mark.parametrize("flag", ["retry", "printed", "page", "unscaled", "roads"])
def test_caption_retry_skipped_when_evidence_is_already_fixed(monkeypatch, flag):
    search = search_for([OcrLabel(f"Line {i}", i * 120, 71, 84, 22, 91) for i in range(1, 5)])
    setattr(search, flag, True)
    monkeypatch.setattr(lettering, "captions", lambda *_: pytest.fail("unnecessary inference"))
    assert not search._read_captions()
    search.captions = lettering.Scan(boxes=((120, 71, 84, 22, 0, 1),))
    assert not search._fine_print()
    assert "fine_print_s" not in search.timings


def test_strokes_can_correct_a_cropped_center_without_a_location_hint():
    ink = np.zeros((200, 320), np.uint8)
    ink[49:60, 110:186:2] = 1
    word = OcrLabel("Frankfurt", 144, 55, 90, 19, 99)
    tilted = replace(word, angle=0.4)
    scan = lettering.Scan((word,), ink, 1.0)
    refined, unchanged = scan.centered((word, tilted))
    assert refined.x == pytest.approx(147.5)
    assert refined.y == pytest.approx(54.5)
    assert unchanged is tilted and word.x == 144
    # A few intersecting strokes do not establish the bounds of a name.
    ink[:, 124:] = 0
    assert scan.centered((word,)) == (word,)


def test_sparse_town_fit_must_agree_with_an_unused_station():
    labels = [
        OcrLabel(name, x, y, len(name) * 10, 19, 96)
        for name, x, y in [
            ("Royapuram", 608.61, 242.46),
            ("Puliantope", 414.04, 223.66),
            ("Siruvallur", 277.17, 104.94),
            ("Satyamurti Nagar", 210.41, 595.61),
        ]
    ]
    triangle = alignment.match_places(labels, 960, 720)
    assert triangle and triangle.automatic and len(triangle.result.control_points) == 3
    search = search_for(labels)
    search._places()
    assert search.prior and not search.prior.automatic
    assert search.prior.result.supported_radius_px is None
    assert search.decide() is None


def test_station_can_contradict_a_triangle_even_with_a_dropped_glyph():
    # A reader that drops ß sees "Yorckstrae" rather than "Yorckstrasse".
    labels = [
        OcrLabel(name, x, y, len(name) * 10, 19, 96)
        for name, x, y in [
            ("Yorckstrae Bahn", 361, 166.89),
            ("Mariendorf", 371.82, 613.67),
            ("Treptow", 724.16, 165.77),
            ("Schoneberg", 216.77, 95.4),
        ]
    ]
    triangle = alignment.match_places(labels, 960, 720)
    assert triangle and triangle.automatic and triangle.uncertainty_px < 4
    search = search_for(labels)
    search._places()
    search._recover_sites(labels)
    assert search.decide() is None


def test_two_fuzzy_names_do_not_confirm_a_coincidence_between_distant_towns():
    labels = [
        OcrLabel(name, x, y, len(name) * 10, 19, 96)
        for name, x, y in [
            ("Kwai Hing", 351.67, 410.63),
            ("Tuen Mun", 430.54, 610.35),
            ("The Pacifica", 446.91, 643.68),
            ("Qilong", 807.08, 299.26),
            ("Kaiping", 210.46, 170.14),
        ]
    ]
    search = search_for(labels)
    search._places()
    search._recover_sites(labels)
    assert search.decide() is None


def test_independent_local_caption_can_disprove_an_exact_triangle():
    labels = [
        OcrLabel(name, x, y, len(name) * 10, 19, 96)
        for name, x, y in [
            ("Mushketove", 61.17, 141.69),
            ("Chumakivskyi", 533.67, 244.94),
            ("Nova Dilnytsya", 101.90, 314.11),
            ("Lysychanske", 650.27, 476.50),
        ]
    ]
    fit = alignment.match_places(labels, 960, 720)
    assert fit and fit.automatic and fit.uncertainty_px < 4
    assert sites._conflicting_label(fit.result, labels, 960, 720)
    assert not sites._conflicting_label(fit.result, labels[:2] + labels[3:], 960, 720)
    search = search_for(labels)
    search._places()
    search._recover_sites(labels)
    assert search.decide() is None


def test_four_exact_positions_disambiguate_a_station_and_a_town():
    labels = [
        OcrLabel(*row, 96)
        for row in [
            ("Mushketove", 782, 512, 97, 30),
            ("Donetsk", 478, 184, 68, 23),
            ("Sotsmistechko", 516, 310, 114, 28),
            ("Hladkivka", 510, 90, 69, 25),
        ]
    ]
    initial = alignment.match_places(labels, 960, 720)
    assert initial and initial.automatic and initial.uncertainty_px > 20
    search = search_for(labels)
    search._places()
    search._recover_sites(labels)
    assert search.prior and search.prior.uncertainty_px < 5
    corrected = search.decide()
    assert corrected and evidence.within_support(corrected, box(92, 134, 801, 617))
    assert corrected.transform.source == "public-landmark-consensus"
    station = next(p.geocode for p in corrected.control_points if p.label.text == "Mushketove")
    assert station.place_type == "landmark"
    assert (station.lon, station.lat) == pytest.approx((37.85793, 47.97738), abs=0.00001)


def test_confirming_the_same_camera_can_increase_its_reach_but_shifting_it_cannot():
    search = search_for(
        [
            OcrLabel(name, x, y, len(name) * 10, 19, 96)
            for name, x, y in [
                ("Miraflores Park", 488.7, 334.1),
                ("Mall del Rio", 428.1, 401.8),
                ("Deleg", 699.47, 118.07),
                ("Sinincay", 458, 252.49),
                ("Paccha", 613.74, 390.60),
            ]
        ]
    )
    region = box(92, 134, 801, 617)
    search._places()
    prior = search.prior
    assert prior and not evidence.within_support(prior.result, region)
    search._recover_sites(search.labels)
    refined = search.prior
    assert evidence.within_support(refined.result, region)
    assert sites.extends_support(prior, refined, 960, 720)
    result = refined.result
    shifted = replace(result.transform, lon=result.transform.lon + 0.01)
    for changed in [
        replace(refined, result=replace(result, transform=shifted)),
        replace(refined, result=replace(result, control_points=result.control_points[1:])),
        replace(refined, uncertainty_px=prior.uncertainty_px + 2),
    ]:
        assert not sites.extends_support(prior, changed, 960, 720)
