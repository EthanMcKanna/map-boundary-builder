"""Registration checks independent of city names, image filenames and OCR models."""

from dataclasses import replace
from math import pi

import numpy as np
import pytest

from map_boundary_builder import alignment, atlas, evidence, pipeline, reader, sites
from map_boundary_builder.georef_transform import lonlat_to_mercator, pixel_to_lonlat
from map_boundary_builder.ocr import OcrLabel
from map_boundary_builder.pipeline import PipelineOptions

# Two sides of a border, omitting the main city and country names. One
# missing glyph and a second, wrong reading of a different location.
TOWNS = [
    ("Haguenau", 7.79051, 48.81557),
    ("Saverne", 7.36221, 48.74164),
    ("Kehl", 7.81523, 48.57297),
    ("Obernal", 7.48100, 48.46313),
    ("Lahr", 7.86886, 48.34042),
    ("Offenburg", 7.94495, 48.47377),
    ("Selestat", 7.44890, 48.26195),
    ("Bühl", 8.13523, 48.69676),
    ("Baden-Baden", 8.23975, 48.76060),
    ("Erstein", 7.66262, 48.42373),
]
CENTER = complex(*lonlat_to_mercator(7.74553, 48.58392))
W, H = 1160, 1050


def labels_for(gain):
    result = []
    for name, lon, lat in TOWNS:
        p = (complex(*lonlat_to_mercator(lon, lat)) - CENTER) / gain
        result.append(OcrLabel(name, W / 2 + p.real, H / 2 - p.imag, len(name) * 11, 18, 96))
    result.extend([replace(result[2], text="Portland"), replace(result[3], text="Road")])
    return tuple(result)


def test_atlas_footprint_includes_adjacent_tiles_and_uncertainty(monkeypatch):
    transform = alignment.match_places(labels_for(136 * np.exp(0.7j)), W, H)
    window = (0, 0, W, H)
    assert not atlas.overlaps(transform, window, (W, H))
    # A tile near the edge overlaps the rotated viewport even though the
    # center is too far away to seed a precise street search.
    monkeypatch.setattr(atlas, "entries", lambda: {"edge": {"center": [8.64, 48.59], "resolution": 8}})
    assert atlas.overlaps(transform, window, (W, H))
    assert not atlas.seeds(transform, window, (W, H), None)
    crop = (W // 2 - 20, H // 2 - 20, W // 2 + 20, H // 2 + 20)
    assert not atlas.overlaps(transform, crop, (W, H))
    assert atlas.overlaps(replace(transform, uncertainty_px=200), crop, (W, H))


@pytest.mark.parametrize("angle", [0, 0.23, -0.63, 1.12, pi * 0.9])
def test_match_without_city_across_languages_and_rotation(angle):
    gain = 136 * np.exp(angle * 1j)
    labels = labels_for(gain)
    fit = alignment.match_places(labels, W, H)
    assert fit and fit.automatic and len(fit.result.control_points) >= 9
    t = fit.result.transform
    for x, y in ((0, 0), (W, H), (W, 0), (0, H)):
        p = complex(*lonlat_to_mercator(*pixel_to_lonlat(x, y, W, H, t)))
        assert abs(p - CENTER - gain * complex(x - W / 2, H / 2 - y)) < 1
    assert not alignment.match_places(labels, W, H, "Austin, TX")
    assert not alignment.match_places(labels, W, H, minimum=13)
    reflected = alignment.match_places([replace(l, x=W - l.x) for l in labels], W, H)
    assert not reflected or not reflected.automatic


def test_duplicated_boxes_and_collinear_controls_do_not_verify_a_map():
    labels = labels_for(138)
    assert alignment.match_places([*labels[:2]] * 10, W, H) is None
    line = [replace(l, y=410) for l in labels]
    assert alignment.match_places(line, W, H) is None


def test_sparse_fit_supports_only_the_nearby_choice_and_checks_every_component():
    from shapely.geometry import MultiPolygon, box

    from map_boundary_builder.extract import ExtractionResult

    labels = tuple(
        replace(label, x=label.x + 500, y=label.y + (3 if i == 0 else -3))
        for i, label in enumerate(labels_for(200)[:3])
    )
    fit = alignment.match_places(labels, 1800, 850)
    assert fit and not fit.automatic
    assert fit.result.supported_radius_px == pytest.approx(601, abs=2)
    near = box(670, 200, 1230, 610)
    far = box(40, 120, 330, 360)
    assert evidence.within_support(fit.result, near)
    assert not evidence.within_support(fit.result, MultiPolygon([near, far]))
    summary = {"city_input": None, "image": "two.png", "image_width": 1800, "image_height": 850}
    frame = np.zeros((850, 1800, 3), np.uint8)
    objects = tuple(ExtractionResult(frame[:, :, 0], "overlay", shape, 0.1, 1, 0.98) for shape in (far, near))
    result = pipeline._choice_result(
        objects, fit.result, labels, PipelineOptions(), summary, True, frame, preview=False
    )
    review, automatic = result.choices
    assert review.status == "needs_city" and review.geojson is None
    assert review.summary["placement_review_reason"] == "limited_coverage"
    assert automatic.status == "complete" and automatic.geojson


@pytest.mark.parametrize(
    "hint,code",
    [
        ("Portland, ME", "US.ME"),
        ("Portland, Oregon, United States", "US.OR"),
        ("Montreal, QC, Canada", "CA.10"),
        ("London, England", "GB.ENG"),
        ("Dublin, Ireland", "IE.L"),
    ],
)
def test_qualifiers_are_checked_against_each_namesake(hint, code):
    assert {r[6] for r in alignment.hint_rows(hint)} == {code}
    assert not alignment.hint_rows(hint + ", ZZ")
    assert atlas.title_cities([], "Austin, MN") == set()
    assert atlas.title_cities([], "Austin, Texas") == {"Austin"}


def test_structured_marker_matching_extends_long_labels_and_obeys_grade():
    labels = [OcrLabel("Lincoln Elementary School", 240, 70, 380, 18, 97)]
    hit = alignment.Association(0, labels[0], "Lincoln Elementary School", -90, 30, "school", 0.9, True)
    paired = list(sites._pinned([hit], [(40, 70, 12), (227, 69, 12), (716, 519, 12)]))
    assert len(paired) == 1 and paired[0].label.x == 40
    assert hit.label.x == 240
    tokens = list(sites._facility_tokens("Lincoln MS"))
    assert "lincolnmiddleschool" in tokens and "lincolnhs" not in tokens


def test_text_passes_keep_the_stronger_reading_in_the_original_frame():
    a = OcrLabel("Grand", 40, 18, 62, 18, 88)
    b = OcrLabel("Rapids", 44, 38, 67, 18, 98)
    weaker = replace(a, text="GRAND", confidence=57)
    same_elsewhere = replace(a, x=211)
    merged = reader.merge_labels([a], reader.phrases([weaker, b]), [same_elsewhere])
    assert a in merged and weaker not in merged and same_elsewhere in merged
    assert any(l.text == "GRAND Rapids" for l in merged)


@pytest.mark.parametrize("text", ["Not to scale", "MAP NOT TO SCALE", "No a escala", "Pas à l’échelle"])
def test_warning_keeps_even_a_precise_camera_for_review(text, tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setenv("MAP_BOUNDARY_BLOCK_NETWORK", "1")
    labels = labels_for(136) + (OcrLabel(text, 113, 62, 190, 21, 95),)
    monkeypatch.setattr(pipeline, "extract_ocr_labels_from_rgb", lambda *args, **kwargs: labels)
    rgb = np.full((H, W, 3), 239, np.uint8)
    rgb[130:830, 270:873] = (46, 142, 214)
    file = tmp_path / "image.png"
    Image.fromarray(rgb).save(file)
    r = pipeline.run_pipeline(file, options=PipelineOptions(allow_tesseract_fallback=False))
    assert r.status == "needs_city" and r.summary["not_to_scale"]
    assert r.summary["suggested_placement"]["matches"] >= 9
    assert r.geojson is None
    retry = pipeline.complete_with_city(
        file, r, "Strasbourg, France", options=PipelineOptions(allow_manual_placement=True)
    )
    assert not retry.geojson and retry.summary["not_to_scale"]


def test_disclaimer_split_across_lines_is_spatially_local():
    a = OcrLabel("Not to", 34, 24, 60, 12, 87)
    b = OcrLabel("scale", 33, 39, 51, 12, 91)
    assert evidence.unscaled([a, b])
    assert not evidence.unscaled([a, replace(b, x=510)])


@pytest.mark.parametrize("angle,index", [(0.0, 1), (0.0, 13), (0.0, 24), (9.0, 7), (45.0, 19)])
def test_repeating_blocks_without_identifying_streets_are_ambiguous(angle, index):
    from itertools import islice

    from tools.evaluate_grid_rejection import cases

    rgb, _ = next(islice(cases(index + 1, angle=angle), index, None))
    assert atlas.register(rgb) is None


@pytest.mark.parametrize("warning", ["Map not to s", "Map not to sca", "North · Map not to scal"])
def test_cropped_footer_still_warns_about_scale(warning):
    label = OcrLabel(warning, 400, 200, 82, 22, 98)
    assert evidence.unscaled([label])
    for unrelated in ["Map", "Not to", "Scale", "Map not to show", "Map not to share"]:
        assert not evidence.unscaled([replace(label, text=unrelated)])


def test_printed_street_consensus_requires_consistent_scale():
    from types import SimpleNamespace

    pose = SimpleNamespace(meters_per_pixel=6.0)
    viewport = (100, 320, 930, 900)
    assert atlas.precise_on_paper(SimpleNamespace(transform=pose, residual_p90_m=17), viewport)
    assert not atlas.precise_on_paper(SimpleNamespace(transform=pose, residual_p90_m=37), viewport)


@pytest.mark.parametrize(
    "first,second,x",
    [
        ("I mapa no epresenta", "la escala", 120),
        ("No representa la", "escala", 160),
        ("not to", "ale", 5),
    ],
)
def test_fragmentary_scale_warnings(first, second, x):
    a = OcrLabel(first, x, 24, 100, 12, 87)
    b = OcrLabel(second, x + 1, 39, 51, 12, 91)
    assert evidence.unscaled([a, b])
    assert not evidence.unscaled([a, replace(b, y=110)])
    if second == "ale":
        assert not evidence.unscaled([replace(a, x=127), replace(b, x=125)])


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Portland, Maine", "Portland, ME"),
        ("Austin TX", "Austin, TX"),
        ("New York NY", "New York City, NY"),
        ("München", "Munich, Bavaria, DE"),
        ("東京", "Tokyo, Japan"),
        ("Bogota Colombia", "Bogotá, Bogota D.C., CO"),
        ("Portland, OR, US", "Portland, OR"),
    ],
)
def test_local_city_search_prefers_precise_matches(query, expected):
    from map_boundary_builder.locations import resolve_city, search

    rows = search(query)
    assert len(rows) == 1 and rows[0]["label"] == expected and "suggestion" not in rows[0]
    assert alignment.hint_rows(resolve_city(query))
    assert 8 <= rows[0]["zoom"] <= 15


def test_location_options_distinguish_namesakes_and_never_silently_correct_typos():
    from map_boundary_builder.locations import resolve_city, search, starting_points

    assert [r["label"] for r in search("Portland")][:2] == ["Portland, OR", "Portland, ME"]
    assert search("Roma")[0]["label"] == "Rome, Lazio, IT"
    assert search("Portlnd, Oregon")[0]["suggestion"]
    assert resolve_city("Portlnd, Oregon") == "Portlnd, Oregon"
    assert not search("Portland, Oregon, Japan")
    assert not search("O" * 140) and not search("") and not search(",,,")
    a = OcrLabel("Dallas, GA", 40, 18, 62, 18, 88)
    assert "Dallas" not in atlas.title_cities([a])
    assert "Dallas" in atlas.title_cities([replace(a, text="Dallas, TX")])
    assert [r["label"] for r in starting_points([a], None)] == ["Dallas, GA"]
    assert starting_points([a], "Portland ME") == search("Portland, ME")


@pytest.mark.parametrize(
    "names,expected,lon,lat",
    [
        (("Gartner Rd", "E Warrenville Rd"), "Naperville, IL", -88.15, 41.78),
        (("Glenn Heights", "S Cockrell Hill Rd", "E Bear Creek Rd"), "Glenn Heights, TX", -96.86, 32.55),
    ],
)
def test_distinct_names_in_one_area_can_aim_the_editor(names, expected, lon, lat):
    from map_boundary_builder.locations import starting_points

    labels = tuple(OcrLabel(name, 50 + 120 * i, 90, 90, 12, 95) for i, name in enumerate(names))
    (result,) = starting_points(labels, None)
    assert result["approximate"] and result["label"] == expected
    assert result["lon"] == pytest.approx(lon, abs=0.04) and result["lat"] == pytest.approx(lat, abs=0.04)
    assert not starting_points([labels[1], replace(labels[1], x=502)], None)
    assert not starting_points([replace(l, confidence=60) for l in labels], None)


def test_conflicting_regions_and_retail_chains_do_not_choose_a_city():
    from map_boundary_builder.locations import starting_points

    def hints(*names):
        return starting_points([OcrLabel(s, 25 + i * 98, 90, 90, 12, 94) for i, s in enumerate(names)], None)

    assert not hints("Walmart", "Target", "Kroger", "Office Depot", "City Hall")
    assert not hints("Gartner Rd", "Wurzbach Rd")


def test_three_unpinned_business_names_never_make_a_review_draft():
    points = []
    for i, (name, x, y) in enumerate(
        [("Neighborhood", 156, 182), ("City Hall", 470, 235), ("Target", 211, 525)]
    ):
        from map_boundary_builder.georef_transform import mercator_to_lonlat

        lon, lat = mercator_to_lonlat(-8240000 + 10 * x, 4980000 - 10 * y)
        label = OcrLabel(name, x, y, 90, 12, 99)
        points.append(alignment.Association(i, label, name, lon, lat, "poi", 1.0, True))
    assert sites._fit("New York", points, 640, 640, 3, False) is None


@pytest.mark.parametrize(
    "phrases,active",
    [
        (["Cancel Ride", "Plate:XY4947"], True),
        (["Ride is 3 min away", "Dropoff"], True),
        (["Payment", "Trip fare"], True),
        (["Pick-up", "Cancel ride"], False),
        (["Service area", "Trip fare", "Pickup"], False),
        (["Cancel ride", "Plate tectonics"], False),
    ],
)
def test_trip_actions_do_not_turn_the_route_into_an_area(phrases, active):
    from map_boundary_builder.evidence import trip_screen

    labels = [OcrLabel(text, 90, y * 20 + 40, 100, 16, 97) for y, text in enumerate(phrases)]
    assert trip_screen(labels) == active


def test_similarly_named_subdivision_and_municipality_can_be_distinguished():
    from map_boundary_builder.locations import search

    places = search("Germantown, TN")
    assert [p["label"] for p in places] == ["Germantown, TN", "Germantown, Nashville, TN"]
    assert abs(places[0]["lon"] - places[1]["lon"]) > 2
    assert search("Historic Edgefield, TN")[0]["lat"] == pytest.approx(36.17225, abs=0.003)
    assert search("Pudong, China")[0]["lon"] == pytest.approx(121.55, abs=0.2)


def test_districts_support_a_map_without_a_city_name_or_street_tile(tmp_path, monkeypatch):
    monkeypatch.setenv("MAP_BOUNDARY_BLOCK_NETWORK", "1")
    from tools.evaluate_place_challenge import evaluate, scenes

    scene = next(scenes(116234, 55, neighborhoods=True))
    for variant in (None, "reflected", "shuffled"):
        assert evaluate(tmp_path / "districts.jpg", scene, variant)["passed"]


@pytest.mark.parametrize("paper,ink", [(235, 24), (20, 238)])
def test_dot_coordinates_refine_a_place_without_reinterpreting_the_text(paper, ink):
    import cv2

    gain = 144 * np.exp(0.16j)
    anchors = labels_for(gain)[: len(TOWNS)]
    annotations = [replace(l, y=l.y + (14 if i % 2 else -14)) for i, l in enumerate(anchors)]
    prior = alignment.match_places(annotations, W, H)
    assert prior and prior.automatic
    frame = np.full((H, W, 3), paper, np.uint8)
    assert sites.refine_dots(frame, prior, 3) is prior
    for l in anchors:
        cv2.circle(frame, (round(l.x), round(l.y)), 3, (ink, ink, ink), -1)
    improved = sites.refine_dots(frame, prior, 3)
    assert improved.result.transform.source == "place-symbol-consensus"
    assert improved.result.residual_p90_m < gain.real
    assert sites.refine_dots(frame, replace(prior, automatic=False), 3).automatic is False
    assert sites.refine_dots(frame, prior, 12) is prior


def test_printed_map_checks_two_dimensional_coverage():
    from types import SimpleNamespace

    from shapely.geometry import box

    viewport = box(0, 0, 800, 800)

    def distributed(rows, outline=viewport):
        return evidence.well_distributed(
            SimpleNamespace(control_points=[SimpleNamespace(pixel=(x, -y)) for x, y in rows]), outline
        )

    assert not distributed([(140, 520), (190, 510), (185, 555), (180, 542), (627, 312)])
    assert not distributed([(163, 200), (250, 290), (365, 413), (560, 617), (679, 710)])
    assert distributed([(70, 220), (139, 580), (621, 550), (745, 130)])
    controls = [(220, 280), (260, 400), (345, 380), (340, 265)]
    assert distributed(controls, box(200, 200, 370, 450))
    assert not distributed(controls, box(600, 500, 770, 750))


def test_a_small_coincidence_must_not_overrule_a_stronger_geographic_cluster():
    hits = [
        alignment.Association(i, l, name, lon, lat, "town", 1.0, True)
        for i, ((name, lon, lat), l) in enumerate(zip(TOWNS, labels_for(138)))
    ]
    assert alignment._contradicted(hits, hits[:3], 495000)
    assert not alignment._contradicted(hits, hits, 495000)


def test_reflected_grid_with_a_fuzzy_namesake_cannot_use_a_partial_match():
    # OCR on a mirrored Pearl River Delta map. One letter can turn a
    # fourth name into a plausible match beside three collinear controls.
    observations = [
        ("Longgang", 424, 174),
        ("Humen", 853, 170),
        ("Hong Kong", 427, 525),
        ("Qanshui", 288, 84),
        ("Zhuhai", 860, 598),
        ("Wong Tal sin", 429, 464),
        ("Bao'an", 671, 346),
        ("Macau", 864, 657),
    ]
    labels = [OcrLabel(s, x, y, len(s) * 10, 19, 96) for s, x, y in observations]
    assert not alignment.match_places(labels, 960, 720, minimum=4)
    real = alignment.match_places([replace(l, x=959 - l.x) for l in labels], 960, 720, minimum=4)
    assert real and real.automatic and len(real.result.control_points) >= 6


def test_small_residual_at_the_edge_cannot_verify_the_opposite_corner():
    observations = [
        ("Porte Saint-Martin", 556, 501),
        ("Austerlitz", 577, 669),
        ("Auteuil", 307, 611),
        ("Chaillot", 375, 519),
        ("Grenelle", 318, 594),
    ]
    labels = [OcrLabel(s, x, y, len(s) * 10, 19, 96) for s, x, y in observations]
    fit = alignment.match_places(labels, 960, 720)
    assert fit and not fit.automatic


def test_two_displaced_local_labels_contradict_an_accidental_triangle():
    observations = [
        ("Falcon", 392.79, 450.26),
        ("Erskine", 631.64, 325.06),
        ("Halls Head", 587.38, 235.34),
        ("Greenfields", 277, 605),
        ("Meadow Springs", 433, 483),
    ]
    labels = [OcrLabel(s, x, y, len(s) * 10, 19, 96) for s, x, y in observations]
    assert alignment.match_places(labels[:3], 960, 720).automatic
    assert not alignment.match_places(labels, 960, 720)


def test_limited_fit_requires_agreement_of_other_visible_local_names():
    scattered = [
        ("Dlamini", 795, 528),
        ("Dobsonville", 750, 272),
        ("Eldorado Park", 229, 507),
        ("Eldoradopark", 635, 202),
        ("Fordsburg", 594, 403),
    ]
    labels = [OcrLabel(s, x, y, len(s) * 10, 19, 96) for s, x, y in scattered]
    fit = alignment.match_places(labels, 960, 720)
    assert not fit or (not fit.automatic and fit.result.supported_radius_px is None)


def test_many_local_namesakes_need_more_than_one_distinctive_anchor():
    scattered = [
        ("Ap Ba", 368, 194),
        ("Ap Bac", 223, 503),
        ("Ap Bay", 323, 59),
        ("Ap Bon", 308, 561),
    ]
    labels = [OcrLabel(s, x, y, len(s) * 10, 19, 96) for s, x, y in scattered]
    assert not alignment.match_places(labels, 960, 720)


def test_named_street_quadrants_do_not_collapse_to_one_road():
    from map_boundary_builder.landmarks import street_key

    assert street_key("Walker Avenue Northwest") == street_key("Walker Ave NW")
    assert street_key("Lake Michigan Dr NW") != street_key("Lake Michigan Drive NE")


@pytest.mark.parametrize(
    "extra,skip",
    [
        (["Account", "Sync now"], True),
        (["Followers", "Following"], True),
        (["Account", "Settings"], False),
        (["Followers", "Following", "Waterloo service area"], False),
        (["Sign in", "Password", "Street network"], False),
    ],
)
def test_non_map_ui_can_skip_only_the_optional_mask_pass(extra, skip):
    words = ["Today", "Messages", "Links", "More"] + extra
    labels = [OcrLabel(word, 50, 20 * i, 65, 12, 92) for i, word in enumerate(words)]
    assert evidence.skip_mask_inference(labels) is skip
    assert not evidence.skip_mask_inference([replace(label, confidence=63) for label in labels])


def test_exact_han_names_survive_and_aliases_do_not_add_votes():
    cities = [
        ("嘉兴", 120.75, 30.7522),
        ("杭州", 120.16142, 30.29365),
        ("苏州", 120.59538, 31.30408),
        ("上海", 121.45806, 31.22222),
        ("宁波", 121.54945, 29.87819),
        ("无锡", 120.28857, 31.56887),
        ("绍兴", 120.57864, 30.00237),
        ("湖州", 120.0933, 30.8703),
        ("常州", 119.95401, 31.77359),
    ]
    center = complex(*lonlat_to_mercator(120.77, 30.8))
    labels = []
    for text, x, y in cities:
        pixel = (complex(*lonlat_to_mercator(x, y)) - center) / 330
        labels.append(OcrLabel(text, W / 2 + pixel.real, H / 2 - pixel.imag, 52, 26, 98))
    labels.append(replace(labels[3], text="Shanghai"))
    fit = alignment.match_places(labels, W, H)
    assert fit.automatic and len(fit.result.control_points) == len(cities)
    assert fit.result.transform.meters_per_pixel == pytest.approx(330, abs=0.1)
    mirrored = [replace(l, x=W - l.x) for l in labels]
    assert not (wrong := alignment.match_places(mirrored, W, H)) or not wrong.automatic


def test_sparse_pairs_aim_only_the_editor_and_respect_ambiguity():
    from map_boundary_builder.locations import starting_points

    labels = [
        OcrLabel(s, 24 + 184 * i, 54, 96, 15, 97)
        for i, s in enumerate(("Kawasaki", "Yokohama", "Bayonne", "Biarritz"))
    ]
    for pair, x, y in [(labels[:2], 139.68, 35.48), (labels[2:], -1.51, 43.49)]:
        (place,) = starting_points(pair, None)
        assert place["approximate"] and place["lat"] == pytest.approx(y, abs=0.04)
        assert place["lon"] == pytest.approx(x, abs=0.04)
        assert not alignment.match_places(pair, 800, 600)
    assert not starting_points(labels, None)
    assert not starting_points([labels[0], replace(labels[1], x=labels[0].x)], None)


def test_three_concentrated_towns_can_only_seed_an_independent_search():
    labels = [
        OcrLabel(s, x, y, 135, 37, 99)
        for s, x, y in [("Tempe", 1239, 1298), ("Chandler", 1576, 1871), ("Scottsdale", 1300, 1034)]
    ]
    seeds = []
    guess = alignment.match_places(labels, 2400, 2400, street_hints=seeds)
    assert not guess or not guess.automatic
    assert len(seeds) == 1 and not seeds[0].automatic
    assert atlas.seeds(seeds[0], (0, 0, 2400, 2400), (2400, 2400), None)[0].city == "Phoenix"


def test_named_street_distances_follow_segments_and_count_each_name_once(monkeypatch):
    from map_boundary_builder import diagrams
    from map_boundary_builder.georef_transform import GeoreferenceTransform

    labels = [
        OcrLabel(s, 100, 101, 75, 16, 99)
        for s in ("Pine St", "Pine Street", "Willow St", "Spruce St", "Cherry St")
    ]
    pose = GeoreferenceTransform("Example", 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.9, "test")

    def line(i, name, segment):
        return diagrams.Feature(name, i, True, 1.0, np.array([segment]))

    features = [
        line(0, "pine", [50, -97, 120, -97]),
        line(1, "pine", [50, -100, 120, -100]),
        line(2, "willow", [98, 0, 98, -200]),
        line(3, "spruce", [0, -100, 50, -100]),
        line(4, "cherry", [0, -180, 200, -180]),
    ]
    monkeypatch.setattr(diagrams, "collect", lambda *_: [(4.0, "Example", features)])
    offsets = diagrams.street_offsets(labels, 800, 640, pose)
    assert offsets == pytest.approx({"pine": 1.0, "willow": 2.0})


def test_editable_svg_geolocates_with_neither_city_nor_ocr(tmp_path, monkeypatch):
    labels = labels_for(140)[:10]
    path = tmp_path / "anonymous.svg"
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">'
        '<path fill="#9dd0ef" d="M240 350L686 122L860 478L774 752L398 761Z"/>'
        '<g font-size="20" font-family="sans-serif" text-anchor="middle">'
        + "".join(f'<text x="{label.x}" y="{label.y + 7}">{label.text}</text>' for label in labels)
        + "</g></svg>"
    )
    monkeypatch.setattr(
        pipeline, "extract_ocr_labels_from_rgb", lambda *a, **kw: pytest.fail("unused reader")
    )
    result = pipeline.run_pipeline(path)
    assert result.status == "complete"
    assert result.summary["ocr_mode"] == "vector" and result.summary["svg_label_count"] >= 9
    assert len(result.georeference.control_points) >= 8
    t = result.georeference.transform
    for x, y in ((0, 0), (W, H), (W, 0), (0, H)):
        point = complex(*lonlat_to_mercator(*pixel_to_lonlat(x, y, W, H, t)))
        assert abs(point - CENTER - 140 * complex(x - W / 2, H / 2 - y)) < 140 * 8


def test_inferred_center_names_a_city_without_voting_for_the_pose(monkeypatch):
    labels = labels_for(136)
    placed = alignment.match_places(labels, W, H)
    assert placed.result.transform.city == "Strasbourg"
    assert placed.result.city_basis == "near_center"
    monkeypatch.setattr(alignment, "_named_center", lambda *a: ("Another name", "near_center"))
    alternative = alignment.match_places(labels, W, H)
    assert placed.result.transform == replace(alternative.result.transform, city="Strasbourg")
    assert placed.result.control_points == alternative.result.control_points
    assert placed.automatic == alternative.automatic
    hinted = alignment.match_places(labels, W, H, "Strasbourg, France")
    assert hinted.result.transform.city == "Strasbourg, France"
    assert hinted.result.city_basis == "city_hint"


def test_residual_summary_distinguishes_street_patches_from_caption_offsets():
    from map_boundary_builder.records import RoadMatchResult

    original = alignment.match_places(labels_for(136), W, H).result
    shifted = replace(original.transform, origin_x_ratio=original.transform.origin_x_ratio + 20 / W)
    result = replace(
        original,
        transform=shifted,
        road_match=RoadMatchResult(shifted, 0.89, 36, tie_points=21),
        residual_median_m=136,
        residual_p90_m=272,
    )
    info = pipeline._fit_details(result, W, H)
    assert info["residual_basis"] == "street_patches" and info["residual_median_px"] == 1
    assert info["residual_p90_px"] == 2
    assert info["control_median_px"] == 20 and info["control_p90_px"] == 20
    assert pipeline._fit_details(original, W, H)["residual_basis"] == "control_points"


# GeoNames (CC BY 4.0) public sites. Several stations are also the names of
# nearby districts. The dots mark the stations, not the district centroids.
def station_layout():
    import cv2

    stations = [
        ("Admirality", 114.16517, 22.27891),
        ("Canton Road", 114.16852, 22.29925),
        ("Fortress Hill", 114.19351, 22.28823),
        ("Hutchison Park", 114.19092, 22.30753),
        ("Jordan", 114.17164, 22.30490),
        ("Kwun Tong", 114.22642, 22.31222),
        ("Mong Kok", 114.16937, 22.31924),
        ("Police Museum", 114.16893, 22.26801),
        ("Sai Wan Ho", 114.22203, 22.28206),
        ("Tiger Balm Gardens", 114.19499, 22.27508),
        ("Victoria Park", 114.18885, 22.28264),
    ]
    center = complex(*lonlat_to_mercator(114.1905, 22.282))
    gain = 16 * np.exp(-0.19j)
    labels = []
    image = np.full((720, 960, 3), 236, np.uint8)
    for n, (name, lon, lat) in enumerate(stations):
        point = (complex(*lonlat_to_mercator(lon, lat)) - center) / gain
        x, y = round(480 + point.real), round(360 - point.imag)
        cv2.circle(image, (x, y), 2, (28, 28, 28), -1)
        labels.append(OcrLabel(name, x, y + (13 if n % 2 else -13), 10 * len(name), 32, 96))
    return labels, image, center, gain


def test_station_markers_resolve_ambiguous_district_names():
    labels, image, center, gain = station_layout()
    fit = sites.public_fit(image, labels)
    assert fit and fit.automatic
    assert fit.result.transform.source == "landmark-symbol-consensus"
    assert len(fit.result.control_points) >= 7
    for x in (0, 960):
        for y in (0, 720):
            expected = center + gain * complex(x - 480, 360 - y)
            found = complex(*lonlat_to_mercator(*pixel_to_lonlat(x, y, 960, 720, fit.result.transform)))
            assert abs(found - expected) < 2 * abs(gain)
    assert sites.public_fit(image, labels, "Amsterdam, Netherlands") is None
    assert sites.public_fit(image, labels, minimum=12) is None
    mirrored = [replace(l, x=959 - l.x) for l in labels]
    wrong = sites.public_fit(image[:, ::-1].copy(), mirrored)
    assert not wrong or not wrong.automatic
    shuffled = [replace(l, text=labels[i - 2].text) for i, l in enumerate(labels)]
    wrong = sites.public_fit(image, shuffled)
    assert not wrong or not wrong.automatic


def test_public_site_pair_can_aim_the_editor_but_cannot_place_a_map():
    from map_boundary_builder.locations import starting_points

    labels = [
        OcrLabel(name, 180 + i * 426, 210, 135, 21, 99)
        for i, name in enumerate(("Anne Frankhuis", "Bijbels Museum"))
    ]
    image = np.zeros((740, 950, 3), np.uint8)
    assert sites.public_fit(image, labels) is None
    assert sites.public_fit(image, labels * 4) is None
    (place,) = starting_points(labels, None)
    assert place["approximate"] and place["lon"] == pytest.approx(4.885, abs=0.02)
    assert place["lat"] == pytest.approx(52.372, abs=0.02)
    assert not starting_points([labels[0], replace(labels[1], x=180)], None)


def _street_drawing(monkeypatch):
    import cv2

    from map_boundary_builder import diagrams

    # The strokes and paper have similar brightness, but different hues.
    w, h = 752, 622
    image = np.full((h, w, 3), [255, 224, 151], np.uint8)
    lines = [
        (80, 0, 90, h),
        (219, 0, 157, h),
        (381, 0, 415, h),
        (667, 0, 588, h),
        (0, 107, w, 177),
        (0, 247, w, 219),
        (0, 361, w, 463),
        (0, 552, w, 581),
    ]
    labels = []
    features = []
    for i, (x, y, u, v) in enumerate(lines):
        cv2.line(image, (x, y), (u, v), (212, 212, 212), 2, cv2.LINE_AA)
        fraction = 0.28 if i % 2 else 0.69
        a = x + fraction * (u - x) + (7 if i % 2 else -9)
        b = y + fraction * (v - y) + 9
        labels.append(OcrLabel(f"Road {i}", a, b, 54, 14, 97))
        world = np.array([[12 * x, -12 * y, 12 * u, -12 * v]], float)
        features.append(diagrams.Feature(f"street{i}", i, True, 1.0, world))
    monkeypatch.setattr(diagrams, "collect", lambda *_: [(8.0, "Example", features)])
    return image, labels


def test_named_paths_use_ink_and_reject_the_same_captions_on_another_background(monkeypatch):
    from shapely.geometry import box

    from map_boundary_builder import diagrams

    image, labels = _street_drawing(monkeypatch)
    placed = diagrams.align(image, labels)
    assert placed and placed.automatic
    result = placed.result
    assert result.road_match.tie_points == 8 and result.control_points == []
    assert evidence.well_distributed(result, box(50, 60, 715, 610))
    assert not evidence.well_distributed(result, box(-3400, 60, 715, 610))
    for x, y in [(0, 0), (752, 0), (0, 622), (752, 622)]:
        actual = lonlat_to_mercator(*pixel_to_lonlat(x, y, 752, 622, result.transform))
        assert np.linalg.norm(np.array(actual) - [12 * x, -12 * y]) < 6.0
    summary = pipeline._fit_details(result, 752, 622)
    assert summary["residual_basis"] == "street_centerlines"
    assert summary["road_tie_points"] == 8
    for negative in [np.zeros_like(image), image[:, ::-1].copy(), np.ascontiguousarray(image[::-1])]:
        alternative = diagrams.align(negative, labels)
        assert alternative is None or not alternative.automatic


def test_stretch_is_unobservable_with_one_transverse_road():
    from map_boundary_builder.diagrams import StrokeMatch

    samples = [
        (x, y, 0.0, 1.0, i, 0.0, 1.0) for i, y in enumerate(range(30, 600, 70)) for x in range(80, 650, 16)
    ]
    samples += [(435, y, 1.0, 0.0, 10, 0.0, 1.0) for y in range(40, 600, 10)]
    # A large sample count, low residuals, and even a full-rank
    # similarity would not detect horizontal stretching here.
    obs = StrokeMatch(
        (0.0, 0.0, 0.0, 0.0), 10, 10, len(samples), 0.88, 0.79, 0.05, 0.7, 0.9, 1.0, 0.1, 4.0, samples
    )
    assert obs.deformation()[0] < 0.001


def test_marker_at_corner_of_stacked_caption_and_common_name_scope():
    label = OcrLabel("Market", 200.0, 240.0, 150.0, 46.0, 97.0)
    hit = alignment.Association(0, label, "Market", -90, 30, "poi", 1, True)
    pins = list(sites._pinned([hit], [(279.0, 211.0, 14.0), (200.0, 240.0, 14.0)]))
    assert [(m.label.x, m.label.y) for m in pins] == [(279.0, 211.0)]
    labels = [replace(label, text="Walgreens"), replace(label, text="CVS")]
    matches = list(sites._local_symbols(labels, "Austin", []))
    assert any(m.name == "walgreens" and m.exact for m in matches)
    assert any(m.name == "cvspharmacy" and not m.exact for m in matches)
    assert all(m.region == "Austin" for m in matches)
    assert not list(sites._local_symbols(labels, "Unmapped", []))


def test_small_crop_can_request_detail_when_only_a_few_words_survive():
    from types import SimpleNamespace

    labels = [
        OcrLabel("Market", 100.0, 60.0, 36.0, 12.0, 96.0),
        OcrLabel("Grove", 220.0, 140.0, 35.0, 13.0, 98.0),
    ]
    image = np.full((390, 640, 3), 220, np.uint8)
    search = pipeline._PlacementSearch(
        None, image, SimpleNamespace(diagnostics={}), labels, None, PipelineOptions(), {"timings": {}}, False
    )
    assert search._needs_detail()
    search.labels = labels[:1]
    assert not search._needs_detail()
    search.labels = labels
    search.retry = True
    assert not search._needs_detail()


def test_street_residuals_reveal_unequal_scales_even_with_many_inliers():
    from map_boundary_builder.diagrams import _STROKE_SIDE, StrokeMatch

    samples = []
    for road, t in enumerate(range(70, 670, 90)):
        for u in range(60, 680, 22):
            samples.append((u, t, 0.0, 1.0, road, -0.015 * t, 1.0))
            samples.append((t, u, 1.0, 0.0, road + 10, 0.015 * t, 1.0))
    obs = StrokeMatch(
        (0.0, 0.0, 0.0, 0.0), 14, 14, len(samples), 0.88, 0.79, 0.05, 0.7, 0.9, 1.0, 0.1, 4.0, samples
    )
    overall, withheld, shear = obs.deformation()
    assert overall > 0.05 and withheld > 0.05
    assert shear == pytest.approx(0.015 * _STROKE_SIDE)


def test_read_beside_symbols_needs_distinct_points_and_preserves_far_edge(monkeypatch):
    image = np.zeros((240, 320, 3), np.uint8)
    markers = [(95, 90, 10), (245, 170, 10)]
    left = OcrLabel("1First Museum", 150, 92, 120, 20, 98)
    right = OcrLabel("Second MuseumI", 185, 168, 110, 21, 97)
    boxes = []
    monkeypatch.setattr(reader, "_read", lambda _, rows: boxes.extend(rows))
    assert not reader.beside_markers(image, [left] * 6, markers, 2)
    assert not boxes
    reader.beside_markers(image, [replace(left, x=125, width=70), left, right], markers, 2)
    assert len(boxes) == 2
    for (cx, cy, width, height, _, _), (a, b, y) in zip(boxes, ((102, 210, 91), (130, 238, 169))):
        assert (cx - width / 2, cx + width / 2, cy) == pytest.approx((a, b, y))
        assert height <= 18


@pytest.mark.parametrize("mirrored", [False, True])
def test_civic_marker_readings_require_verified_layout(monkeypatch, mirrored):
    image = np.full((960, 960, 3), 240, np.uint8)
    points = [
        (477, 423, "Glasgow Middle School"),
        (433, 381, "North Jackson Elementary"),
        (593, 541, "Eastern Elementary School"),
        (360, 512, "Barren County Middle School"),
        (491, 833, "Temple Hill Elementary School"),
        (324, 471, "Red Cross Elementary School"),
        (702, 178, "Hiseville Elementary School"),
    ]
    labels, extra = [], []
    for x, y, name in points:
        x = 960 - x if mirrored else x
        image[y - 6 : y + 7, x - 6 : x + 7] = (25, 90, 200)
        width = len(name) * 9
        cx = x + (width / 2 if x < 480 else -width / 2)
        labels.append(OcrLabel("I" + name, cx, y, width, 28, 94))
        extra.append(OcrLabel(name, cx, y, width - 18, 22, 99))
    monkeypatch.setattr(pipeline, "marker_labels", lambda *_: ())
    monkeypatch.setattr(reader, "_read", lambda *_: extra)
    search = pipeline._PlacementSearch(
        None, image, None, labels, None, PipelineOptions(), {"timings": {}, "ocr_mode": "normal"}, False
    )
    found = search._read_markers()
    if mirrored:
        assert not found and search.labels == labels
    else:
        assert found and search._precise() and found.result.transform.city == "Glasgow"
        assert len(found.result.control_points) == len(points)


def mixed_markers(*, corridor=False):
    """A station and three towns, or two parks and two neighborhoods."""
    import cv2

    if corridor:
        origin, gain = (79.4419, 23.83312), 41 * np.exp(-0.15j)
        names = [
            ("Karhiya Bhadeli", 79.50456, 23.85846),
            ("Bansatarkheda", 79.33896, 23.79192),
            ("Hirdepur", 79.42353, 23.82716),
            ("Hindoria", 79.56861, 23.90345),
        ]
    else:
        origin, gain = (-73.87791, 40.73649), 24 * np.exp(-0.13j)
        names = [
            ("Vernon Mall", -73.95417, 40.74250),
            ("Latham Park", -73.89833, 40.74194),
            ("Briarwood", -73.81529, 40.70935),
            ("Sumner Houses", -73.94111, 40.69722),
        ]
    center = complex(*lonlat_to_mercator(*origin))
    image = np.full((720, 960, 3), 236, np.uint8)
    labels = []
    for i, (text, lon, lat) in enumerate(names):
        xy = (complex(*lonlat_to_mercator(lon, lat)) - center) / gain
        x, y = round(480 + xy.real), round(360 - xy.imag)
        cv2.circle(image, (x, y), 2, (28, 28, 28), -1)
        labels.append(OcrLabel(text, x, y + (-16 if i % 2 else 13), 10 * len(text), 32, 96))
    return image, labels, center, gain


def marker_scene(rows):
    dots = np.full((720, 960, 3), 235, np.uint8)
    labels = []
    for name, x, y, offset in rows:
        dots[y - 2 : y + 3, x - 1 : x + 2] = 32
        dots[y - 1 : y + 2, x - 2 : x + 3] = 32
        labels.append(OcrLabel(name, x, y + offset, 10 * len(name), 19, 96))
    return dots, labels


def test_common_park_name_requires_the_pin_positions():
    dots, labels = marker_scene(
        [
            ("Victory Park", 639, 349, -13),
            ("Yelshanka", 272, 76, 13),
            ("Lesopilnyy", 373, 634, -13),
            ("Zonalnoye", 788, 179, -13),
        ]
    )
    assert not sites.public_associations(labels)
    fit = sites.public_fit(dots, labels, recovering=True)
    assert fit and fit.automatic
    park = next(p.geocode for p in fit.result.control_points if p.label.text == "Victory Park")
    assert (park.lon, park.lat) == pytest.approx((46.05319, 51.54457), abs=1e-5)
    assert sites.public_fit(np.full_like(dots, 235), labels, recovering=True) is None
    assert sites.public_fit(dots[:, ::-1].copy(), labels, recovering=True) is None


def test_precise_markers_overrule_a_confident_but_translated_caption_fit():
    dots, labels = marker_scene(
        [
            ("Jordan", 738, 633, -13),
            ("Tsuen Wan West", 541, 285, -13),
            ("Kadoorie", 772, 556, -13),
            ("Chak On Estate", 743, 465, -13),
            ("Ma Wan", 313, 312, 13),
        ]
    )
    center = complex(12701553.89951, 2553599.11683)
    gain = complex(25.078137, 5.518634)

    def error(fit):
        p = fit.result.transform
        actual = complex(*lonlat_to_mercator(p.lon, p.lat))
        return abs((actual - center) / gain + 480 - 360j)

    prior = alignment.match_places(labels, 960, 720)
    assert prior and prior.automatic and error(prior) > 20
    assert sites.confirm_symbols(np.full_like(dots, 235), labels, prior, None, 3) is prior
    fit = sites.confirm_symbols(dots, labels, prior, None, 3)
    assert fit.automatic and len(fit.result.control_points) == 5
    assert fit.result.transform.source == "landmark-symbol-consensus"
    assert error(fit) < 1


@pytest.mark.parametrize(
    ("rows", "missing"),
    [
        (
            [
                ("Hanoi / Gialam", 605, 300, 13),
                ("Phu o", 269, 399, -13),
                ("Duong Noi", 241, 522, 13),
                ("Van ien", 508, 599, -13),
            ],
            {"Phu o": "Phú Đô", "Van ien": "Văn Điển"},
        ),
        (
            [
                ("Dessau Adria", 709, 521, -13),
                ("Rolau", 533, 68, -13),
                ("Kochstedt", 204, 550, 13),
                ("Grokuhnau", 249, 231, 13),
            ],
            {"Rolau": "Roßlau", "Grokuhnau": "Großkühnau"},
        ),
        (
            [
                ("Hjgard", 447, 112, 13),
                ("Mlholm", 503, 425, -13),
                ("Vejle st", 727, 307, 13),
                ("Sndermarken", 454, 480, 13),
            ],
            {"Hjgard": "Højgård", "Vejle st": "Vejle Øst", "Mlholm": "Mølholm"},
        ),
    ],
)
def test_short_omissions_need_independent_map_symbols(rows, missing):
    dots, labels = marker_scene(rows)
    assert all(not m.exact for m in sites._omitted_names(labels))
    match = sites.joint_markers(dots, labels, None, 4, recovering=True)
    assert match and match.automatic
    controls = {p.label.text: p.geocode.display_name for p in match.result.control_points}
    assert missing.items() <= controls.items()
    assert not sites.joint_markers(np.full_like(dots, 235), labels, None, 4, recovering=True)
    mirrored = [replace(label, x=959 - label.x) for label in labels]
    assert not sites.joint_markers(dots[:, ::-1].copy(), mirrored, None, 4, recovering=True)


@pytest.mark.parametrize("corridor", [False, True])
def test_sparse_distributed_symbols_place_mixed_names_without_a_city(corridor):
    image, labels, center, gain = mixed_markers(corridor=corridor)
    assert len({m.box for m in sites.public_associations(labels)}) < 4
    result = sites.public_fit(image, labels)
    assert result and result.automatic
    fit = result.result
    assert fit.transform.source == "landmark-symbol-consensus"
    assert len(fit.control_points) == 4
    assert len({p.geocode.place_type for p in fit.control_points}) >= 2
    for x in (0, 960):
        for y in (0, 720):
            expected = center + gain * complex(x - 480, 360 - y)
            observed = complex(*lonlat_to_mercator(*pixel_to_lonlat(x, y, 960, 720, fit.transform)))
            assert abs(observed - expected) < 2 * abs(gain)
    assert sites.joint_markers(image, labels, None, 5) is None
    assert sites.joint_markers(image, labels, "Amsterdam, Netherlands", 3) is None
    assert sites.joint_markers(image, labels[:3] * 4, None, 3) is None
    assert sites.joint_markers(image, labels[1:] + labels[:1], None, 3) is not None
    scrambled = [replace(l, text=labels[i - 1].text) for i, l in enumerate(labels)]
    assert sites.joint_markers(image, scrambled, None, 3) is None
    reflected = [replace(l, x=959 - l.x) for l in labels]
    assert sites.joint_markers(image[:, ::-1].copy(), reflected, None, 3) is None


@pytest.mark.parametrize("paper,ink", [(240, 20), (20, 240)])
def test_dot_can_touch_a_descender_but_a_straight_stem_is_not_a_dot(paper, ink):
    image = np.full((80, 160, 3), paper, np.uint8)
    # Touch a five-pixel disk to the end of a single-pixel stroke.
    image[28:50, 80] = ink
    image[48:53, 79:82] = ink
    image[49:52, 78:83] = ink
    image[28:53, 86:88] = ink
    dots = sites.native.dots(image, [(80, 35, 102, 32, 0)])
    assert [(x, y, size) for _, x, y, size, _ in dots] == [(80, 50, 5)]
    image[48:53] = paper
    assert sites.native.dots(image, [(80, 35, 102, 32, 0)]) == []


def test_recover_damaged_name_only_at_independently_predicted_location():
    frame, labels, _, _ = mixed_markers()
    frame[:] = 235
    labels = [replace(l, y=l.y + (16 if i % 2 else -13)) for i, l in enumerate(labels)]
    # Both ends are damaged, so a global prefix or suffix query misses.
    words = [replace(labels[0], text="Xernon Mxll"), *labels[1:]]
    assert sites.public_fit(frame, words) is None
    fit = sites.public_fit(frame, words, recovering=True)
    assert fit and fit.automatic
    controls = {p.label.text: p.geocode.display_name for p in fit.result.control_points}
    assert controls["Xernon Mxll"] == "Vernon Mall"
    for unverified in (
        words[1:],
        [replace(words[0], x=words[0].x + 110), *words[1:]],
        [replace(words[0], text="Library Square"), *words[1:]],
        [replace(words[0], text=words[1].text), *words[1:]],
    ):
        unsure = sites.public_fit(frame, unverified, recovering=True)
        assert not unsure or not unsure.automatic and unsure.result.supported_radius_px is None
    assert not sites.public_fit(frame, words, "Austin, TX", recovering=True)
    assert not sites.public_fit(frame, words, minimum=5, recovering=True)


def test_oriented_labels_keep_marks_out_of_the_reader_crop(monkeypatch):
    frame, labels, _, _ = mixed_markers()
    text = []
    angle = np.deg2rad(42)
    offsets = []
    for i, l in enumerate(labels):
        x, y = l.x, l.y + (16 if i % 2 else -13)
        offsets.append((x, y))
        d = 15 if i % 2 else -15
        text.append(replace(l, x=x - d * np.sin(angle), y=y + d * np.cos(angle), height=27, angle=angle))
    observed = []

    def recognize(rgb, boxes):
        observed.extend(boxes)
        return []

    monkeypatch.setattr(reader, "_read", recognize)
    reader.marker_labels(frame, text, 4)
    assert len(observed) == 4
    for (x, y, _, height, radians, _), (a, b) in zip(observed, offsets):
        assert radians == pytest.approx(angle)
        assert abs((x - a) * np.cos(angle) + (y - b) * np.sin(angle)) < 1
        assert np.hypot(x - a, y - b) > height / 2
    fit = sites.public_fit(frame, text)
    assert fit and fit.automatic and fit.result.transform.source == "landmark-symbol-consensus"


def test_accurate_local_fit_beats_more_extrapolatable_namesake():
    # London has a place and a park with the same name. Only the park
    # agrees closely with the positions of the other three captions.
    image = np.full((720, 960, 3), 255, np.uint8)
    labels = [
        OcrLabel(text, x, y, len(text) * 11, height, 98)
        for text, x, y, height in [
            ("Regents Park", 330, 648, 26),
            ("New River", 760, 358, 23),
            ("Barnsbury", 560, 630, 23),
            ("Hackney Central", 834, 579, 21),
        ]
    ]
    broader = alignment.match_places(labels, 960, 720)
    local = sites.public_fit(image, labels)
    assert broader and broader.automatic
    assert local and not local.automatic and local.result.supported_radius_px is not None
    assert local.uncertainty_px < broader.uncertainty_px / 4
    assert pipeline._best(broader, local) is local


def test_contrast_retry_checks_for_district_and_station_with_same_name(monkeypatch):
    image = np.full((720, 960, 3), 245, np.uint8)
    labels = [
        OcrLabel("Konkovo", 171, 582, 74, 19, 94),
        OcrLabel("Nizhniye Kotly", 771, 91, 142, 23, 97),
        OcrLabel("Kotlovka", 686, 337, 90, 22, 95),
        OcrLabel("Route 32", 72, 610, 80, 27, 99),
    ]
    extra = OcrLabel("Poselok Stroiteley", 859, 264, 185, 25, 96)
    monkeypatch.setattr(pipeline, "faint_labels", lambda _: (extra,))
    search = pipeline._PlacementSearch(
        None,
        image,
        None,
        labels,
        None,
        PipelineOptions(),
        {"timings": {}, "ocr_mode": "normal"},
        False,
    )
    first = alignment.match_places([*labels, extra], 960, 720)
    assert first and first.automatic and first.uncertainty_px > 15
    better = search._faint()
    assert better is search.prior
    assert better.automatic and better.result.transform.source == "public-landmark-consensus"
    assert better.uncertainty_px < 4


def test_damaged_station_suffix_does_not_shift_the_map_to_the_neighboring_town():
    image = np.full((720, 960, 3), 245, np.uint8)
    # Two readings of the same station. The weaker one loses the "II"
    # suffix and matches a nearby town after punctuation is stripped.
    labels = [
        OcrLabel("Kliucharky", 276, 543, 100, 20, 100),
        OcrLabel("Pidhoryany", 592, 266, 100, 20, 100),
        OcrLabel("Nove Davydkovo", 198, 414, 140, 20, 100),
        OcrLabel("ChynadiiovolI", 832, 71, 130, 20, 95),
        OcrLabel("Chynadiovo!!", 829.5, 71, 111, 30, 76),
    ]
    first = alignment.match_places(labels, 960, 720)
    assert first and first.automatic and first.uncertainty_px > 25
    search = pipeline._PlacementSearch(
        None, image, None, labels, None, PipelineOptions(), {"timings": {}, "ocr_mode": "normal"}, False
    )
    fit = search._public_sites(first)
    assert fit and fit.automatic and fit.uncertainty_px < 4
    assert fit.result.transform.source == "public-landmark-consensus"
    assert len(fit.result.control_points) == 4


@pytest.mark.parametrize("angle", [0, 0.2, -0.34])
def test_shared_type_offset_respects_coverage_and_orientation(angle):
    frame, labels, center, gain = mixed_markers()
    frame.fill(236)
    xy = (complex(*lonlat_to_mercator(-73.81736, 40.76538)) - center) / gain
    points = [replace(l, y=l.y + (16 if i % 2 else -13)) for i, l in enumerate(labels)]
    points.append(OcrLabel("Flushing", 480 + xy.real, 360 - xy.imag, 80, 20, 96))
    displaced = []
    for i, label in enumerate(points):
        side = (1 if i % 2 else -1) * 14
        displaced.append(
            replace(
                label,
                x=label.x + side * np.sin(angle),
                y=label.y - side * np.cos(angle),
                height=20,
                angle=angle,
            )
        )
    # Both layouts surround the map centre. A four-name solution
    # must explain the offset and still predict each omitted point.
    for group in (displaced, displaced[:4]):
        fit = sites.public_fit(frame, group, recovering=True)
        assert fit and fit.automatic
        pose = fit.result.transform
        assert pose.source == "caption-offset-consensus"
        assert pose.confidence <= 0.86
        for x in (0, 960):
            for y in (0, 720):
                expected = center + gain * complex(x - 480, 360 - y)
                observed = complex(*lonlat_to_mercator(*pixel_to_lonlat(x, y, 960, 720, pose)))
                assert abs(observed - expected) < 2 * abs(gain)
    clustered = [
        replace(l, x=480 + 0.6 * (l.x - 480), y=360 + 0.6 * (l.y - 360), height=12)
        for l in displaced[:4]
    ]
    for unverified in (
        clustered,
        [replace(l, x=959 - l.x, angle=-angle) for l in displaced],
        [replace(displaced[0], x=displaced[0].x + 14), *displaced[1:]],
    ):
        review = sites.public_fit(frame, unverified, recovering=True)
        assert not review or not review.automatic and review.result.supported_radius_px is None


def test_multiple_readings_of_a_slanted_caption_cast_one_vote():
    angle = 0.62
    full = OcrLabel("Maragua Station", 300, 220, 180, 18, 98, angle)
    part = replace(
        full,
        text="Maragua",
        width=62,
        x=full.x - 60 * np.cos(angle),
        y=full.y - 60 * np.sin(angle),
    )
    other = replace(part, y=part.y + 27)
    labels = [part, full, other, replace(full, text="Maragva Staton", width=155)]
    associations = [
        alignment.Association(i, l, l.text, 0, 0, "town", 1, True) for i, l in enumerate(labels)
    ]
    mapped = alignment._line_votes(associations)
    assert mapped[0].vote_id == mapped[1].box == mapped[3].vote_id
    assert mapped[2].vote_id is None
    assert [m.box for m in mapped] == list(range(4))
    assert [m.label for m in mapped] == labels


@pytest.mark.parametrize("paper,ink", [(235, 30), (30, 235)])
def test_partial_word_only_confirms_a_predicted_dot_even_under_crossing_ink(paper, ink):
    import cv2

    frame, labels, _, _ = mixed_markers()
    frame.fill(paper)
    labels[0] = replace(labels[0], text="Verno")
    for i, label in enumerate(labels):
        x = int(label.x)
        y = int(label.y) + (16 if i % 2 else -13)
        frame[y - 2 : y + 3, x - 1 : x + 2] = ink
        frame[y - 1 : y + 2, x - 2 : x + 3] = ink
        cv2.line(frame, (x - 9, y - 5), (x + 5, y + 3), (ink,) * 3, 2)
    fit = sites.joint_markers(frame, labels, None, 4, recovering=True)
    assert fit and fit.automatic
    assert fit.result.transform.source == "landmark-symbol-consensus"
    controls = {p.label.text: p.geocode.display_name for p in fit.result.control_points}
    assert controls["Verno"] == "Vernon Mall"
    assert not sites.joint_markers(frame, labels[1:] * 2, None, 4, recovering=True)
    unrelated = [replace(labels[0], text="Mountain"), *labels[1:]]
    assert not sites.joint_markers(frame, unrelated, None, 4, recovering=True)
    x = int(labels[0].x)
    frame[:, x - 20 : x + 20] = paper
    assert not sites.joint_markers(frame, labels, None, 4, recovering=True)


def test_omitted_unicode_glyphs_need_separate_verification():
    from map_boundary_builder.alignment import native

    names = native.Gazetteer("đongngac\tĐông Ngạc\t10578000\t2107500\t1000\tVN.01\ttown\n".encode())
    # The exact lookup must never report a folded fragment as a full match.
    assert names.lookup(["ongngac"], False) == []
    assert names.lookup(["ongngac"], True, False) == []
    found = names.lookup(["ongngac"], True, True)
    assert len(found) == 1 and found[0][-1] > 0 and found[0][2] == "Đông Ngạc"
    assert not names.lookup(["ovgngac"], True, True)
    assert not names.local("ongngac", 105.78, 21.075, 500)
    nearby = names.local("ongngac", 105.78, 21.075, 500, fragments=True)
    assert len(nearby) == 1 and nearby[0][-1] > 0
    assert not names.local("ongngac", 105.79, 21.075, 500, fragments=True)


def test_close_residuals_can_still_hide_displaced_label_centers():
    frame = np.full((720, 960, 3), 235, np.uint8)
    names = ("Ratmalana", "Kottawa", "Kirilapone", "Battaramulla South")

    def match(places):
        labels = [
            OcrLabel(name, x, y, 10 * len(name), 19, 96)
            for name, (x, y) in zip(names, places, strict=True)
        ]
        return sites.public_fit(frame, labels, minimum=4, recovering=True)

    reliable = match([(218.41, 549.53), (703.1, 349.94), (222.07, 258.53), (409.72, 131.64)])
    assert reliable and reliable.automatic
    assert reliable.result.transform.city == "Maharagama"
    displaced = match([(230.14, 561.89), (713.71, 328.01), (208.72, 269.53), (397.8, 124.15)])
    assert displaced and not displaced.automatic
    assert displaced.result.supported_radius_px is None


@pytest.fixture
def french_captions():
    # A faint fifth name and offset type. The positions are useful to a
    # person lining up the map but do not certify a corner projection.
    image = np.full((720, 960, 3), 245, np.uint8)
    labels = [
        OcrLabel(text, x, y, len(text) * 10, height, 95)
        for text, x, y, height in [
            ("La Malmaison", 173, 524, 23),
            ("Sophia Antipolis", 216, 202, 23),
            ("Picasso Museum", 491, 360, 22),
            ("Le Cannet", 136, 409, 23),
            ("juaniespins", 446, 420, 19),
        ]
    ]
    return image, labels


@pytest.mark.parametrize("mode", ["review", "unscaled", "printed", "verified"])
def test_late_captions_can_only_suggest_an_initial_manual_view(french_captions, mode, monkeypatch):
    image, labels = french_captions
    summary = {"timings": {}}
    search = pipeline._PlacementSearch(
        None, image, None, (), None, PipelineOptions(), summary, False
    )
    assert search._recover_sites(labels) is None
    assert search.prior is None
    assert not search.labels

    def lookup():
        assert search.prior is None
        if mode == "verified":
            search.prior = alignment.match_places(labels_for(136), W, H)

    monkeypatch.setattr(search, "_lookup", lookup)
    search.unscaled = mode == "unscaled"
    search.printed = mode == "printed"
    decision = search.decide()
    if mode == "verified":
        assert decision is search.prior.result
    else:
        assert decision is None
    if mode == "review":
        assert summary["placement_review_reason"] == "approximate_labels"
        assert summary["suggested_placement"]["matches"] == 5
        assert summary["suggested_placement"]["city"] == "Antibes"
    else:
        assert "suggested_placement" not in summary


def test_late_caption_review_needs_distinct_confident_grounded_names(french_captions):
    image, labels = french_captions
    fit = sites.public_fit(image, labels, recovering=True)
    points = fit.result.control_points
    assert sites.reviewable_captions(fit, 720)

    def with_points(group):
        return replace(fit, result=replace(fit.result, control_points=group))

    weak = [replace(p, label=replace(p.label, confidence=40)) for p in points]
    towns = [replace(p, geocode=replace(p.geocode, place_type="town")) for p in points]
    assert not sites.reviewable_captions(with_points(weak), 720)
    assert not sites.reviewable_captions(with_points(towns), 720)
    assert not sites.reviewable_captions(with_points(points[:3] * 2), 720)
    assert not sites.reviewable_captions(replace(fit, uncertainty_px=30), 720)
    distant = replace(fit, result=replace(fit.result, residual_p90_m=800))
    assert not sites.reviewable_captions(distant, 720)
