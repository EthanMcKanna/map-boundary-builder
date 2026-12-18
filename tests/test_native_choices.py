"""Selection must not require a second inference or leak into a later upload."""

import json
from dataclasses import replace
from hashlib import sha256
from http import HTTPStatus
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Point, shape

import api.index as serverless
from map_boundary_builder import atlas, cli, pipeline, segment, web
from map_boundary_builder.extract import ExtractionHints
from map_boundary_builder.pipeline import (
    PipelineOptions,
    complete_with_city,
    complete_with_proposal,
    run_pipeline,
)
from map_boundary_builder.request_options import proposal_field

COLORS = [(81, 157, 235), (253, 164, 72), (193, 99, 196), (101, 183, 133), (230, 86, 86)]


def picture(points, *, same=False, outline=False, roads=True):
    frame = np.full((680, 900, 3), 241, np.uint8)
    for i, (x, y) in enumerate(points):
        theta = np.arange(9) * (np.pi * 2 / 9) + i
        vertices = np.stack(
            (x + np.sin(theta) * 120, y + np.cos(theta) * (124 + 15 * np.sin(3 * theta))), axis=1
        ).astype(np.int32)
        color = COLORS[0 if same else i]
        if outline:
            cv2.polylines(frame, [vertices], True, color, 4, cv2.LINE_AA)
        else:
            cv2.fillPoly(frame, [vertices], color)
    frame[11:21, 14:34] = COLORS[0]  # repeated legend swatch
    if roads:
        tile = atlas.tile("Austin")[584:1264, 601:1501]
        frame = np.clip(frame - tile.astype(np.float32)[:, :, None] * 0.2, 0, 255).astype(np.uint8)
    return frame


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MAP_BOUNDARY_BLOCK_NETWORK", "1")
    monkeypatch.setattr(pipeline, "extract_ocr_labels_from_rgb", lambda *args, **kwargs: ())
    monkeypatch.setattr(pipeline, "supplement_sparse_labels", lambda rgb, labels: labels)


def test_clear_unlabelled_image_goes_directly_to_geojson(tmp_path):
    path = tmp_path / "filename-from-another-city.png"
    Image.fromarray(picture([(432, 354)])).save(path)
    output = tmp_path / "one.geojson"
    result = run_pipeline(path, output_path=output)
    assert result.status == "complete" and not result.choices
    assert result.summary["city"] == "Austin"
    assert result.georeference.road_match.tie_points >= 8 and not result.labels
    document = json.loads(output.read_text())
    assert shape(document["features"][0]["geometry"]).is_valid
    assert "selected_proposal" not in document["features"][0]["properties"]


@pytest.mark.parametrize("same,outline", [(False, False), (True, False), (False, True)])
def test_five_comparable_regions_share_one_camera_and_no_fallback_model(tmp_path, monkeypatch, same, outline):
    centers = [(166, 165), (450, 165), (727, 165), (274, 480), (590, 480)]
    path = tmp_path / "five.png"
    Image.fromarray(picture(centers, same=same, outline=outline)).save(path)
    monkeypatch.setattr(
        segment, "_model_segmentation", lambda *a: pytest.fail("independent contours must survive")
    )
    locate = Mock(wraps=pipeline._locate)
    monkeypatch.setattr(pipeline, "_locate", locate)
    out = tmp_path / "area.geojson"
    seen = []
    group = run_pipeline(path, output_path=out, progress=lambda stage, *_: seen.append(stage))
    assert group.status == "needs_selection" and group.geojson is None and not out.exists()
    assert seen[-1] == "needs_selection" and "complete" not in seen
    assert len(group.choices) == 5 and len(group.summary["proposals"]) == 5
    assert all(item.georeference is group.choices[0].georeference for item in group.choices)
    monkeypatch.setattr(pipeline, "decode", lambda *a, **kw: pytest.fail("unexpected decode"))
    for i, (description, (x, y)) in enumerate(zip(group.summary["proposals"], centers, strict=True), start=1):
        geometry = shape(description["pixel_geometry"])
        assert description["id"] == i and geometry.contains(Point(description["anchor"]))
        assert geometry.contains(Point(x, y))
        choice = complete_with_proposal(group, i, output_path=out)
        assert choice.status == "complete" and choice.summary["city"] == "Austin"
        assert shape(choice.geojson["metadata"]["pixel_geometry"]).equals(geometry)
        assert json.loads(out.read_text())["features"][0]["properties"]["selected_proposal"] == i
    assert locate.call_count == 1
    with pytest.raises(ValueError):
        complete_with_city(path, group, "Austin")
    for invalid in (False, 0, 6, -1, 1.0):
        with pytest.raises(ValueError):
            complete_with_proposal(group, invalid)


def test_guided_selection_and_invalid_choices(tmp_path):
    rgb = picture([(218, 330), (650, 330)])
    path = tmp_path / "input.png"
    Image.fromarray(rgb).save(path)
    for opts in (
        PipelineOptions(proposal=2),
        PipelineOptions(seed_point=(650, 330)),
        PipelineOptions(target_rgb=COLORS[1]),
    ):
        r = run_pipeline(path, options=opts)
        assert r.status == "complete" and not r.choices
        assert r.extraction.mask[330, 650] and not r.extraction.mask[330, 218]
    for opts in (PipelineOptions(proposal=3), PipelineOptions(proposal=1, seed_point=(650, 330))):
        assert run_pipeline(path, options=opts).reason == "invalid_proposal"
    with pytest.raises(ValueError, match="outside"):
        segment.segment_image(rgb, hints=ExtractionHints(seed_point=(900, 0)))


def test_city_retry_keeps_selected_area_and_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "CITY_RETRIES", {})
    monkeypatch.setattr(atlas, "register", lambda *a, **kw: None)
    file = tmp_path / "two.png"
    Image.fromarray(picture([(200, 320), (700, 320)], roads=False)).save(file)
    state = web.RunState(
        "multi",
        None,
        file.name,
        tmp_path,
        file,
        tmp_path / "area.geojson",
        tmp_path / "debug",
        vector_preview=True,
    )
    opts = PipelineOptions(allow_manual_placement=True, allow_tesseract_fallback=False)
    web.run_worker(state, opts)
    payload = state.snapshot()
    assert payload["status"] == "needs_selection" and state.trace_event is None
    items = payload["summary"]["proposals"]
    assert len(items) == 2 and all(i["outcome"]["summary"]["can_resume"] for i in items)
    assert not state.output_path.exists() and not payload["artifacts"]
    digest = sha256(file.read_bytes()).hexdigest()
    held = web.CITY_RETRIES[state.run_id].result
    assert web.retry_mask_bytes(held) == 2 * 680 * 900
    for n in (None, 3):
        with pytest.raises(web.RequestError):
            web.take_city_retry(state.run_id, digest, replace(opts, proposal=n))
    with pytest.raises(web.RequestError):
        web.take_city_retry(state.run_id, "wrong", replace(opts, proposal=2))
    entry = web.take_city_retry(state.run_id, digest, replace(opts, proposal=2))
    monkeypatch.setattr(pipeline, "segment_image", lambda *a, **kw: pytest.fail("retraced"))
    monkeypatch.setattr(pipeline, "extract_ocr_labels_from_rgb", lambda *a, **kw: pytest.fail("read again"))
    retry = complete_with_city(file, entry.result, "Portland, ME", options=entry.options)
    assert retry.status == "needs_city" and retry.summary["selected_proposal"] == 2
    assert retry.extraction.mask[320, 700] and not retry.extraction.mask[320, 200]
    assert not web.CITY_RETRIES
    monkeypatch.setattr(web, "MAX_RETRY_MASK_BYTES", 680 * 900)
    assert not web.remember_city_retry(state, opts, held)


def test_cli_and_stateless_api_handle_the_same_numbering(tmp_path, capsys):
    path = tmp_path / "two.png"
    target = tmp_path / "area.geojson"
    Image.fromarray(picture([(193, 330), (700, 330)])).save(path)
    args = ["--image", str(path), "--output", str(target), "--no-input", "--print-summary"]
    assert cli.main(args) == 4
    assert len(json.loads(capsys.readouterr().out)["proposals"]) == 2
    assert not target.exists()
    assert cli.main([*args, "--proposal", "2"]) == 0
    result = json.loads(target.read_text())
    group = run_pipeline(path)
    payload = serverless.run_result_payload(group, "multi", path.name, [])
    assert payload["status"] == "needs_selection" and "artifacts" not in payload
    assert serverless.response_status(payload["status"], cached=False) == HTTPStatus.OK
    choice = payload["summary"]["proposals"][1]["outcome"]
    assert choice["status"] == "complete"
    assert json.loads(json.dumps(choice["artifacts"]["geojson_inline"])) == result
    options = PipelineOptions()
    assert serverless.cache_identity(None, options) != serverless.cache_identity(
        None, replace(options, proposal=2)
    )
    assert proposal_field({"proposal": " 2 "}) == 2
    for invalid in (
        {"proposal": "0"},
        {"proposal": "6"},
        {"proposal": "1", "target_color": "abcdef"},
        {"proposal": "2", "seed_x": "3", "seed_y": "9"},
    ):
        with pytest.raises(ValueError):
            proposal_field(invalid)


@pytest.mark.parametrize("same", [True, False])
def test_outline_beside_a_fill_remains_independently_selectable(same, monkeypatch):
    left = picture([(215, 310)], same=same)
    right = picture([(215, 310), (680, 310)], same=same, outline=True)
    rgb = left.copy()
    rgb[:, 450:] = right[:, 450:]
    monkeypatch.setattr(segment, "_model_segmentation", lambda *a: pytest.fail("two distinct areas"))
    result = segment.segment_image(rgb)
    assert len(result.alternatives) == 1
    assert {p.diagnostics["method"] for p in (result, *result.alternatives)} == {"stroke", "fill"}
    tapped = segment.segment_image(rgb, hints=ExtractionHints(seed_point=(680, 310)))
    assert tapped.mask[310, 680] and not tapped.mask[310, 215] and not tapped.alternatives
    if not same:
        picked = segment.segment_image(rgb, hints=ExtractionHints(target_rgb=COLORS[1]))
        assert picked.mask[310, 680] and not picked.mask[310, 215]


def test_contrasting_page_frame_is_not_a_peer_of_the_fill():
    rgb = picture([(455, 329)])
    cv2.rectangle(rgb, (35, 37), (863, 643), (0, 110, 172), 5)
    cv2.fillPoly(rgb, [np.array([(35, 37), (346, 37), (232, 98), (35, 98)])], (0, 110, 172))
    trace = segment.segment_image(rgb)
    assert not trace.alternatives
    assert trace.mask[329, 455] and not trace.mask[190, 169]


@pytest.mark.parametrize("handler", [web.BoundaryWebHandler, serverless.handler])
def test_city_search_both_servers(handler):
    request = handler.__new__(handler)
    request.path = "/api/places?q=Portland%2C+ME"
    request.send_json = Mock()
    request.do_GET()
    matches = request.send_json.call_args.args[0]["places"]
    assert len(matches) == 1 and matches[0]["label"] == "Portland, ME"
    assert matches[0]["lon"] == pytest.approx(-70.26, abs=0.01)
    request.path = "/api/places"
    request.do_GET()
    assert request.send_json.call_args.args[0] == {"places": []}


def test_city_is_only_a_place_to_start_manual_alignment(tmp_path):
    path = tmp_path / "city.png"
    Image.fromarray(picture([(210, 230)], roads=False)).save(path)
    result = run_pipeline(path, city="Portland ME", options=PipelineOptions(allow_manual_placement=True))
    assert result.status == "needs_city" and not result.geojson
    assert result.summary["location_options"][0]["label"] == "Portland, ME"
    assert result.summary["pixel_geometry"] and "suggested_placement" not in result.summary


@pytest.mark.parametrize("seed,style", [(1099282774, "night"), (4146986127, "outline")])
def test_card_header_does_not_override_street_evidence(tmp_path, seed, style):
    from tools.evaluate_map_challenge import render

    path = tmp_path / "map.jpg"
    data, *_ = render("Dallas", seed, style, 3, card=True)
    path.write_bytes(data.tobytes())
    result = run_pipeline(path, options=PipelineOptions(ocr_cache=False, allow_tesseract_fallback=False))
    assert result.status == "complete" and result.georeference.transform.city == "Dallas"


def test_supplemental_ocr_with_no_place_matches_preserves_verified_streets(tmp_path, monkeypatch):
    from map_boundary_builder.ocr import OcrLabel

    path = tmp_path / "unlabelled.png"
    Image.fromarray(picture([(432, 354)])).save(path)
    monkeypatch.setattr(pipeline, "_read_mode", lambda rgb, opts: "page")
    monkeypatch.setattr(
        pipeline,
        "extract_ocr_labels_from_rgb",
        Mock(side_effect=[(), (OcrLabel("Explore the map", 230, 90, 188, 15, 97),)]),
    )
    result = run_pipeline(path)
    assert result.status == "complete" and result.georeference.transform.city == "Austin"
    assert len(result.labels) == 1 and result.georeference.road_match.tie_points >= 8


def test_ingress_can_pass_the_decoded_pixels_without_decoding_again(tmp_path, monkeypatch):
    rgb = picture([(432, 354)])
    path = tmp_path / "map.png"
    Image.fromarray(rgb).save(path)
    monkeypatch.setattr(pipeline, "decode", lambda *a, **kw: pytest.fail("unexpected second decode"))
    result = run_pipeline(path, prepared_rgb=rgb)
    assert result.status == "complete" and result.georeference.transform.city == "Austin"
    assert run_pipeline(path, prepared_rgb=rgb[:, :, 0]).reason == "invalid_image"


@pytest.mark.parametrize(
    "city,seed,style",
    [
        ("Houston", 81098503, "outline"),  # dense grid on a small viewport
        ("Miami", 2121674002, "tint"),  # all distinctive matches on one side
        ("Miami", 2779163212, "ink"),  # mostly water
        ("San Antonio", 4021062216, "ink"),  # faint fragments inside one loop
        ("Austin", 2237414538, "ink"),  # a caption and a pin interrupt the loop
        ("Miami", 1082034984, "tint"),  # narrow tips on a low resolution JPEG
        ("Los Angeles", 1161463357, "muted"),  # shaded grid beneath salmon fill
        ("San Diego", 2602809413, "tint"),  # light streets under a dark overlay
    ],
)
def test_road_only_maps_restore_the_boundary_and_the_camera(tmp_path, city, seed, style):
    from tools.evaluate_map_challenge import evaluate, render

    scene = render(city, seed, style, 3)
    result = evaluate(tmp_path / "map.jpg", city, scene)
    assert result["passed"], result
    assert evaluate(tmp_path / "mirror.jpg", city, scene, mirror=True)["passed"]


@pytest.mark.parametrize(
    "city,seed,card",
    [
        ("Houston", 1691625892, True),
        ("San Francisco", 1016469512, True),
        ("Dallas", 3781878736, True),
        ("Miami", 352693290, True),
        ("Los Angeles", 674566208, False),
    ],
)
def test_roads_under_one_inked_wash_do_not_split_the_export(tmp_path, city, seed, card):
    from tools.evaluate_map_challenge import evaluate, render

    scene = render(city, seed, "muted", 3, card=card)
    result = evaluate(tmp_path / "map.jpg", city, scene)
    assert result["passed"] and result["iou"] > 0.98, result


def test_unbroken_tint_requires_neither_a_divider_nor_a_small_exclusion():
    from map_boundary_builder.coating import unbroken_tint

    frame = np.full((340, 460, 3), 242, np.uint8)
    cv2.rectangle(frame, (45, 40), (420, 308), (12, 13, 16), -1)
    frame[44:305, 49:417] = (234, 159, 137)
    prior = np.zeros(frame.shape[:2], np.uint8)
    prior[44:305, 49:365] = 1
    assert unbroken_tint(frame, prior) is not None
    divided = frame.copy()
    divided[44:305, 365:367] = (12, 13, 16)
    assert unbroken_tint(divided, prior) is None
    prior[160:176, 145:161] = 0
    frame[160:176, 145:161] = 242
    assert unbroken_tint(frame, prior) is None


@pytest.mark.parametrize(
    "city,seed,card",
    [
        ("Grand Rapids", 3121908275, True),  # white type beside a dark stroke
        ("Las Vegas", 2396674263, True),  # multiple pinholes around the rim
        ("San Diego", 516881762, True),  # second pass measuring the centreline
        ("Orlando", 4072269466, False),
    ],
)
def test_stroke_refinement_preserves_the_single_surface_through_geojson(city, seed, card):
    from tools.evaluate_street_overlays import evaluate, render

    result = evaluate(render(city, seed, "muted", 3, card=card))
    assert result["passed"], result


def test_suburb_limits_the_atlas_and_must_be_near_the_verified_camera(tmp_path):
    rgb = picture([(432, 354)])
    path = tmp_path / "neighborhood.png"
    Image.fromarray(rgb).save(path)
    result = run_pipeline(path, city="West Lake Hills TX")
    assert result.status == "complete"
    assert result.summary["city_input"] == "West Lake Hills TX"
    assert result.georeference.transform.city == "Austin"
    assert result.georeference.road_match.tie_points >= 8
    # Also inside the same large atlas tile, well beyond this viewport.
    assert atlas.register(rgb, city="Round Rock, TX") is None
    assert atlas.register(rgb, city="West Lake Hills, CA") is None
    assert atlas.register(rgb, city="Austin, MN") is None
    # An accurate city hint cannot create a camera on a flat drawing.
    assert atlas.register(picture([(432, 354)], roads=False), city="West Lake Hills, TX") is None


def test_stream_lets_user_choose_before_placement_and_keeps_ids(tmp_path, monkeypatch):
    file = tmp_path / "preview.png"
    Image.fromarray(picture([(700, 320), (200, 320)])).save(file)
    state = web.RunState(
        "draft",
        None,
        file.name,
        tmp_path,
        file,
        tmp_path / "area.geojson",
        tmp_path / "debug",
        vector_preview=True,
    )
    early = []
    locate = pipeline._locate

    def during_registration(*args, **kwargs):
        assert state.trace_event.startswith(b"event: proposals\ndata: ")
        event = json.loads(state.trace_event.split(b"data: ")[1])
        assert event["image_width"] == 900 and event["image_height"] == 680
        early.extend(event["proposals"])
        assert not state.output_path.exists()
        assert state.snapshot()["artifacts"] == {}
        assert not any("outcome" in obj for obj in early)
        return locate(*args, **kwargs)

    monkeypatch.setattr(pipeline, "_locate", during_registration)
    web.run_worker(state, PipelineOptions())
    assert state.trace_event is None and state.status == "needs_selection"
    final = state.snapshot()["summary"]["proposals"]
    assert [item["id"] for item in early] == [1, 2]
    assert early[0]["anchor"][0] < early[1]["anchor"][0]
    for draft, item in zip(early, final, strict=True):
        assert item["id"] == draft["id"]
        assert shape(item["pixel_geometry"]).equals(shape(draft["pixel_geometry"]))
        assert item["outcome"]["status"] == "complete"


@pytest.mark.parametrize("tap", [None, (440, 166)])
def test_worker_count_preserves_every_choice_and_score(tap):
    import _boundary_native as native

    from map_boundary_builder.proposals import Grid

    image = Grid.prepare(picture([(166, 165), (450, 165), (727, 165), (274, 480), (590, 480)])).image
    seed = None if not tap else (round(tap[0] * image.shape[1] / 900), round(tap[1] * image.shape[0] / 680))
    serial = native.propose(image, seed, None, 1)
    assert len(serial) == (1 if tap else 5)
    for workers in (2, 3, 6):
        concurrent = native.propose(image, seed, None, workers)
        assert len(concurrent) == len(serial)
        for single, parallel in zip(serial, concurrent):
            np.testing.assert_array_equal(single[0], parallel[0])
            assert single[1:] == parallel[1:]
    for invalid in (0, 7):
        with pytest.raises(ValueError):
            native.propose(image, None, None, invalid)


@pytest.mark.parametrize("ink,pigment", [((188, 217, 193), (36, 93, 41)), ((211, 147, 90), (145, 87, 31))])
def test_type_crossing_a_pale_region_does_not_extend_the_export(ink, pigment):
    image = np.full((600, 720, 3), 255, np.uint8)
    image[90:520, 130:422] = ink
    for i, caption in enumerate(("University", "Convention Center", "Station")):
        cv2.putText(
            image, caption, (390, 190 + i * 49), cv2.FONT_HERSHEY_DUPLEX, 0.73, pigment, 2, cv2.LINE_AA
        )
    result = segment.segment_image(image)
    assert not result.alternatives
    assert result.mask[130:480, 169:401].mean() > 0.997
    # An extraneous word can change the bounds by a hundred pixels
    # while barely affecting IoU.
    assert result.pixel_geometry.bounds[2] < 442


def test_genuine_painted_corridor_between_two_filled_regions_survives():
    image = np.full((620, 720, 3), 255, np.uint8)
    color = (239, 197, 125)
    image[80:300, 70:280] = color
    image[275:553, 456:640] = color
    cv2.line(image, (255, 225), (490, 367), color, 6, cv2.LINE_AA)
    cv2.putText(image, "Station", (316, 282), cv2.FONT_HERSHEY_DUPLEX, 0.45, (85, 85, 85), 1, cv2.LINE_AA)
    result = segment.segment_image(image)
    assert not result.alternatives
    assert result.pixel_geometry.geom_type == "Polygon"
    assert all(result.mask[y, x] for x, y in ((162, 144), (385, 303), (517, 448)))


@pytest.mark.parametrize("paper,ink,dot", [(17, 157, (50, 125, 220)), (241, 66, (250, 160, 60))])
def test_outline_keeps_real_exclusion_but_ignores_location_dot_and_letters(paper, ink, dot):
    image = np.full((540, 780, 3), paper, np.uint8)
    ring = np.array([[55, 193], [100, 90], [446, 63], [695, 140], [724, 400], [328, 463], [126, 381]])
    cv2.polylines(image, [ring], True, (ink,) * 3, 4, cv2.LINE_AA)
    cv2.putText(image, "ROAD", (149, 179), cv2.FONT_HERSHEY_SIMPLEX, 1, (ink,) * 3, 4, cv2.LINE_AA)
    cv2.circle(image, (280, 283), 28, (ink,) * 3, -1, cv2.LINE_AA)
    cv2.circle(image, (280, 283), 22, dot, -1, cv2.LINE_AA)
    cv2.circle(image, (490, 276), 46, (ink,) * 3, 4, cv2.LINE_AA)
    result = segment.segment_image(image)
    assert result.mask[283, 280] and result.mask[150:190, 138:248].all()
    assert not result.mask[276, 490]
    assert len(result.pixel_geometry.interiors) == 1


def test_contrasting_rim_excludes_similar_colored_parks():
    frame = np.full((512, 744, 3), (231, 224, 214), np.uint8)
    ring = np.array([[125, 138], [380, 89], [470, 170], [490, 260], [374, 394], [111, 319]], np.int32)
    paint, rim, park = (151, 181, 95), (187, 164, 105), (199, 222, 164)
    cv2.fillPoly(frame, [ring], paint)
    cv2.circle(frame, (480, 134), 55, park, -1)
    cv2.circle(frame, (578, 324), 34, park, -1)
    cv2.polylines(frame, [ring], True, rim, 7, cv2.LINE_AA)
    truth = cv2.fillPoly(np.zeros(frame.shape[:2], np.uint8), [ring], 1).astype(bool)
    for x in range(0, frame.shape[1], 55):
        cv2.line(frame, (x, 0), (x - 40, frame.shape[0]), (208, 204, 201), 1, cv2.LINE_AA)
    result = segment.segment_image(frame)
    assert not result.alternatives
    assert result.pixel_geometry.geom_type == "Polygon"
    assert np.count_nonzero(result.mask & truth) / np.count_nonzero(result.mask | truth) > 0.98


@pytest.mark.parametrize(
    "seed,style", [(4, "paper"), (7, "paper"), (8, "paper"), (47, "paper"), (32884, "night")]
)
def test_roads_and_shields_are_not_satellites_or_cutouts(seed, style):
    from tools.evaluate_occlusion import example

    image, truth = example(seed, style)
    result = segment.segment_image(image)
    assert not result.alternatives
    assert np.count_nonzero(result.mask & truth) / np.count_nonzero(result.mask | truth) > 0.98
    assert abs(result.pixel_geometry.bounds[2] - np.nonzero(truth)[1].max()) < 20


@pytest.mark.parametrize("parallel", [False, True])
def test_tall_screen_saves_detailed_ocr_only_on_a_rejection(monkeypatch, parallel):
    from map_boundary_builder.records import OcrLabel

    rgb = np.zeros((1100, 480, 3), np.uint8)
    receipt = [OcrLabel("Ride receipt", 100, 50, 85, 14, 95), OcrLabel("Payment", 100, 90, 85, 14, 95)]
    coverage = [OcrLabel("Service area", 100, 50, 85, 14, 95)]
    calls = []

    def read(*args, **kw):
        preview = bool(kw.get("rapidocr_max_dimension"))
        calls.append(preview)
        return receipt if preview else coverage

    def reject(image, **kwargs):
        assert not kwargs["allow_model"]()
        raise ValueError("No map")

    monkeypatch.setattr(pipeline, "PARALLEL_STAGES", parallel)
    monkeypatch.setattr(pipeline, "extract_ocr_labels_from_rgb", read)
    monkeypatch.setattr(pipeline, "segment_image", reject)
    result, labels, err = pipeline._extract(None, rgb, PipelineOptions(), {}, mode="page")
    assert not result and err and calls == [True]
    assert list(labels) == receipt
    monkeypatch.setattr(pipeline, "segment_image", lambda *a, **kw: Mock(diagnostics={}))
    result, labels, err = pipeline._extract(None, rgb, PipelineOptions(), {}, mode="page")
    assert result and not err and calls == [True, True, False]
    assert list(labels) == coverage


def test_completed_picker_replay_without_retaining_the_geometry(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "RUNS", {})
    monkeypatch.setattr(web, "CITY_RETRIES", {})
    file = tmp_path / "map.png"
    Image.fromarray(picture([(200, 320), (700, 320)])).save(file)
    live = web.RunState(
        "job",
        None,
        file.name,
        tmp_path,
        file,
        tmp_path / "map.geojson",
        tmp_path / "details",
        vector_preview=True,
    )
    web.RUNS["job"] = live
    web.run_worker(live, PipelineOptions(allow_tesseract_fallback=False))
    assert live.status == "needs_selection" and live.summary["proposals"]
    assert "build_boundary_s" in live.profile
    assert isinstance(web.RUNS["job"], web.SavedRun)
    compact = web.get_run("job", details=False)
    assert compact.summary is None and "details" not in compact.events[-1]
    replay = web.get_run("job")
    assert replay.events[-1]["details"] == replay.summary
    assert replay.snapshot() == json.loads(json.dumps(live.snapshot()))
    assert live.summary is live.events[-1]["details"]
    (live.debug_dir / "summary.json").write_text("incomplete")
    with pytest.raises(web.RequestError, match="unavailable"):
        web.get_run("job")
    # Paths and the connected stream do not depend on replay.
    assert web.artifact_file(web.get_run("job", details=False), "input") == file
    assert live.summary["proposals"]


def test_write_failure_finishes_stream_and_includes_timings(tmp_path, monkeypatch):
    file = tmp_path / "input.png"
    file.write_bytes(b"not a directory")
    live = web.RunState(
        "job", None, file.name, tmp_path, file, tmp_path / "map.geojson", file, vector_preview=True
    )
    result = pipeline.PipelineResult("complete", None, {"city": "London"})
    monkeypatch.setattr(web, "run_pipeline", lambda *a, **kw: result)
    web.run_worker(live, PipelineOptions())
    assert live.status == "failed" and live.events[-1]["percent"] == 100
    assert live.error and live.profile["build_boundary_s"] >= 0


@pytest.mark.parametrize(
    "seed,style,dark,hole",
    [
        (1716047148, "same", False, False),
        (2323090961, "different", True, True),
        (3957046967, "different", False, True),
        (417901417, "different", True, True),
        (3096417107, "same", False, True),
        (24776777, "different", False, False),
        (346178784, "different", False, True),
        (2079710361, "same", True, False),
        (979292195, "same", True, True),
        (39198909, "single", True, True),
        (889841639, "single", True, True),
        (3179919953, "single", True, True),
        (4023538242, "single", True, False),
        (2800684542, "single", False, False),
        (193387216, "single", True, False),
        (3268938507, "same", True, False),
        (2685321256, "different", True, True),
    ],
)
def test_shaded_blocks_leave_peers_selectable_and_preserve_exclusions(seed, style, dark, hole):
    # A compression halo can span several blocks or even both targets.
    from tools.evaluate_block_maps import scene

    image, truth, centers = scene(seed, style, dark, hole)
    first = segment.segment_image(image)
    choices = pipeline.ordered_objects(first)
    assert len(choices) == len(truth)
    for obj, area, (x, y) in zip(choices, truth, centers):
        assert obj.diagnostics["method"] == "blocks"
        assert np.count_nonzero(obj.mask & area) > 0.93 * np.count_nonzero(obj.mask | area)
        assert obj.mask[y, x] != hole
        assert len(obj.pixel_geometry.interiors) == int(hole)


def test_early_local_search_is_shared_after_tracing(tmp_path, monkeypatch):
    from threading import Event

    from map_boundary_builder.records import OcrLabel

    path = tmp_path / "regions.png"
    Image.fromarray(picture([(239, 356), (656, 356)])).save(path)
    labels = tuple(
        OcrLabel(text, 180.0 + i * 120, 90.0, 90.0, 20.0, 95.0)
        for i, text in enumerate(["Heights", "South", "County", "Lake"])
    )
    monkeypatch.setattr(pipeline, "PARALLEL_STAGES", True)
    monkeypatch.setattr(pipeline, "_read_mode", lambda *a: "normal")
    monkeypatch.setattr(pipeline, "_read_labels", lambda *a, **kw: labels)
    # Keep the observations fixed. A second pass at lower contrast can
    # legitimately find new words, which warrants a second fit.
    monkeypatch.setattr(pipeline, "faint_labels", lambda *_: ())
    searching = Event()
    original = pipeline.segment_image

    def trace(*args, **kwargs):
        assert searching.wait(timeout=4)
        return original(*args, **kwargs)

    def fit(*args, **kwargs):
        assert pipeline.network_blocked()
        searching.set()

    match = Mock(side_effect=fit)
    monkeypatch.setattr(pipeline, "match_places", match)
    monkeypatch.setattr(pipeline, "segment_image", trace)
    result = run_pipeline(path)
    assert result.status == "needs_selection" and len(result.choices) == 2
    assert all(
        option.status == "complete" and option.summary["city"] == "Austin" for option in result.choices
    )
    match.assert_called_once()


def _street_grid():
    image = np.full((640, 960, 3), (244, 243, 234), np.uint8)
    for x in range(37, 960, 53):
        cv2.line(image, (x - 20, 0), (x + 16, 640), (220, 232, 234), 2, cv2.LINE_AA)
    for y in range(30, 640, 66):
        cv2.line(image, (0, y - 7), (960, y + 15), (255, 230, 130), 4, cv2.LINE_AA)
    return image


def _concave_ring():
    return np.array(
        [
            [126, 82],
            [324, 138],
            [421, 83],
            [570, 236],
            [820, 189],
            [727, 499],
            [487, 515],
            [252, 419],
            [231, 280],
        ]
    )


def test_pale_ink_survives_resizing_and_crossing_streets(monkeypatch):
    from map_boundary_builder.proposals import Grid, native

    image = _street_grid()
    ring = _concave_ring()
    cv2.polylines(image, [ring], True, (244, 243, 243), 3)
    grid = Grid.prepare(image)
    assert native.text_bars(grid.image) < 3
    item = native.isolated_ink(grid.image, grid.source)
    assert item is not None and tuple(item[2]) == (244, 243, 243)
    monkeypatch.setattr(segment, "_model_segmentation", lambda *a: pytest.fail("clear perimeter"))
    result = segment.segment_image(image)
    expected = cv2.fillPoly(np.zeros(image.shape[:2], np.uint8), [ring], 1).astype(bool)
    assert not result.alternatives
    assert np.count_nonzero(expected & result.mask) / np.count_nonzero(expected | result.mask) > 0.97


def test_outer_stroke_without_an_inner_stroke_preserves_an_exclusion(monkeypatch):
    original = _street_grid()
    image = original.copy()
    ring = _concave_ring()
    cv2.fillPoly(image, [ring], (67, 132, 217))
    cv2.polylines(image, [ring], True, (19, 73, 153), 3)
    image[285:353, 394:494] = original[285:353, 394:494]
    monkeypatch.setattr(segment, "_model_segmentation", lambda *a: pytest.fail("supported fill"))
    result = segment.segment_image(image)
    assert result.mask[315, 360] and not result.mask[315, 445]
    assert len(result.pixel_geometry.interiors) == 1
    assert not result.pixel_geometry.contains(Point(445, 315))


def test_consistent_empty_prediction_is_distinct_from_unavailable(monkeypatch):
    # A mixed chart can look like a set of independent zones.
    image = np.full((640, 960, 3), 239, np.uint8)
    chart = np.array([(35, 350), (90, 264), (230, 100), (320, 237), (415, 174), (440, 540), (35, 540)])
    cv2.fillPoly(image, [chart], (30, 128, 209))
    cv2.rectangle(image, (535, 95), (897, 555), (252, 252, 252), -1)
    for i, color in enumerate(COLORS[:4]):
        cv2.ellipse(image, (705, 310), (164, 164), 0, 90 * i, 90 * i + 90, color, -1)
    verify = Mock(return_value=[])
    monkeypatch.setattr(segment, "_model_segmentation", verify)
    with pytest.raises(ValueError, match="No service-area"):
        segment.segment_image(image)
    verify.assert_called_once()
    verify.return_value = None
    assert segment.segment_image(image).mask[450, 250]


def test_column_of_list_items_does_not_become_a_service_area():
    from map_boundary_builder.proposals import Grid, native

    image = _street_grid()
    image[240:561, 27:909] = 247
    for i in range(9):
        cv2.rectangle(image, (60, 260 + i * 32), (550 + (i * 41) % 190, 268 + i * 32), (125, 126, 123), -1)
    assert native.text_bars(Grid.prepare(image).image) >= 5
    with pytest.raises(ValueError, match="No service-area"):
        segment.segment_image(image)


@pytest.mark.parametrize("style", ["similar", "divided", "small", "road"])
def test_adjacent_areas_need_independent_paint_or_closed_rims(style):
    image = _street_grid()
    cv2.ellipse(image, (483, 355), (185, 46), 28, 0, 360, (219, 235, 216), -1)
    ring = _concave_ring()
    face = cv2.fillPoly(np.zeros(image.shape[:2], np.uint8), [ring], 1).astype(bool)
    cut = 653 if style == "small" else 455
    left = face & (np.arange(image.shape[1]) < cut)
    right = face & ~left
    blue = (40, 93, 202)
    second = {"similar": (85, 130, 210), "small": (233, 71, 84)}.get(style, blue)
    for area, color in ((left, blue), (right, second)):
        image[area] = 0.36 * image[area] + 0.64 * np.array(color)
    ink = (51, 57, 65)
    if style == "divided":
        cv2.polylines(image, [ring], True, ink, 5)
        image[face & (abs(np.arange(image.shape[1]) - cut) <= 2)] = ink
    if style == "road":
        cv2.line(image, (cut, 0), (cut, 639), ink, 4)
    encoded = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 76])[1]
    rgb = cv2.imdecode(encoded, 1)[:, :, ::-1].copy()
    result = segment.segment_image(rgb)
    if style == "road":
        assert not result.alternatives
        assert result.mask[300, 325] and result.mask[300, 681]
        return
    assert len(result.alternatives) == 1
    areas = sorted([result, *result.alternatives], key=lambda p: p.pixel_geometry.centroid.x)
    for choice, expected in zip(areas, (left, right)):
        assert (choice.mask & expected).sum() / (choice.mask | expected).sum() > 0.90
    tapped = segment.segment_image(rgb, hints=ExtractionHints(seed_point=(681, 300)))
    assert tapped.mask[300, 681] and not tapped.mask[300, 325]


@pytest.mark.parametrize(
    "seed,count,style",
    [
        (1609886079, 5, "similar"),
        (1645361629, 5, "palerim"),
        (661433952, 4, "mono"),
        (176690076, 5, "mono"),
        (812045041, 4, "pale"),
        (17975932, 3, "night"),
        (670687099, 3, "pale"),
        (206459879, 5, "similar"),
        (1253296135, 5, "similar"),
        (1996460254, 5, "similar"),
        (2108175905, 4, "rim"),
        (1223457105, 3, "similar"),
        (136257494, 2, "similar"),
        (65227767, 3, "rim"),
        (616712401, 2, "similar"),
        (2093356773, 2, "rim"),
        (1676243189, 2, "pale"),
        (1516205148, 2, "small"),
        (2123446147, 2, "small"),
        (82129556, 2, "small"),
    ],
)
def test_touching_zones_remain_separate_across_parks_and_water(seed, count, style):
    from tools.evaluate_partitions import measure, scene

    result = measure(seed, count, style, *scene(seed, style, count))
    assert result["passed"], result


@pytest.mark.parametrize(
    "seed,curved,side_roads",
    [
        (173039173, False, False),
        (159129426, False, False),
        (1871081194, False, False),
        (9634372, False, False),
        (439345643, False, False),
        (376776354, True, False),
        (2079422635, False, True),
        (502852139, True, True),
        (2072263809, True, False),
    ],
)
def test_only_an_internal_divider_should_request_a_choice(seed, curved, side_roads):
    from tools.evaluate_partitions import crossing, measure

    for through in [True, False]:
        image, truth = crossing(seed, through, curved=curved, side_roads=side_roads)
        result = measure(seed, len(truth), "crossing", image, truth)
        assert result["passed"], result


@pytest.mark.parametrize(
    "family,seed,quality",
    [("app-ui", 1046290902, 56), ("chart", 333876128, 62)],
)
def test_open_route_and_paired_pies_do_not_request_city_or_choice(tmp_path, family, seed, quality):
    from map_boundary_builder.synthetic import generator

    config = generator.SyntheticSceneConfig(
        seed=seed, jpeg_quality=quality, negative_scene=True, negative_family=family
    )
    paths = generator.generate_synthetic_sample(tmp_path, config).sample.artifacts
    result = run_pipeline(tmp_path / paths.screenshot, options=PipelineOptions(ocr_cache=False))
    assert result.status == "failed"
    assert result.extraction is None


def test_a_pie_with_a_small_wedge_still_requires_model_verification(monkeypatch):
    image = np.full((640, 960, 3), (42, 44, 48), np.uint8)
    angles = [0, 106, 201, 281, 337, 360]
    for color, a, b in zip(COLORS, angles, angles[1:]):
        cv2.ellipse(image, (295, 336), (230, 230), 0, a, b, color, -1)
    for i, height in enumerate((210, 187, 93, 195, 69, 111)):
        cv2.rectangle(image, (589 + 50 * i, 509 - height), (620 + 50 * i, 509), COLORS[2], -1)
    calls = []

    def predict(*args):
        calls.append(True)
        return []

    monkeypatch.setattr(segment, "_model_segmentation", predict)
    with pytest.raises(ValueError, match="No service-area"):
        segment.segment_image(image)
    assert calls


def test_multiply_blending_over_water_is_one_area():
    image = np.full((720, 960, 3), 247, np.uint8)
    image[:, 580:] = (212, 218, 221)
    ring = _concave_ring()
    face = cv2.fillPoly(np.zeros(image.shape[:2], np.uint8), [ring], 1).astype(bool)
    image[face] = (image[face] * np.array([0.1, 0.47, 1.0])).round().astype(np.uint8)
    result = segment.segment_image(image)
    assert not result.alternatives
    assert (result.mask & face).sum() / (result.mask | face).sum() > 0.97


def test_rejected_legend_never_opens_the_interactive_picker(tmp_path, monkeypatch):
    path = tmp_path / "legend.png"
    rgb = picture([(230, 350), (650, 350)])
    assert segment.segment_image(rgb).alternatives
    Image.fromarray(rgb).save(path)
    words = ("Flood Risk", "Low", "Medium", "High")
    labels = tuple(pipeline.OcrLabel(word, 124, 48 + 28 * i, 100, 23, 98) for i, word in enumerate(words))
    monkeypatch.setattr(pipeline, "_read_labels", lambda *args, **kwargs: labels)
    monkeypatch.setattr(pipeline, "_read_mode", lambda *args: "normal")
    trace = Mock()
    result = run_pipeline(path, trace=trace)
    assert result.status == "failed" and result.reason == "no_boundary_found"
    trace.assert_not_called()


def test_dashboard_key_cannot_move_the_chart_baseline():
    from map_boundary_builder.proposals import Grid, Proposal, _chart_baseline

    frame = np.full((400, 600, 3), 239, np.uint8)
    grid = Grid.prepare(frame)
    color = (171, 133, 70)
    mask = np.zeros(frame.shape[:2], np.uint8)
    curve = np.array(
        [(306, 225), (318, 116), (382, 205), (420, 74), (443, 120), (522, 55), (574, 153), (574, 225)]
    )
    cv2.fillPoly(mask, [curve], 1)
    cv2.circle(mask, (61, 340), 27, 1, -1)
    frame[mask > 0] = color
    grouped = Proposal.measured(grid, mask, "fill", color, 0.95, 0.88, 0.95, True)
    assert _chart_baseline(grouped)
    mask[55:226, 306:575] = 1
    assert not _chart_baseline(replace(grouped, mask=mask))


def test_wide_bottom_panel_requires_independent_support():
    from map_boundary_builder.proposals import Grid, Proposal, _needs_check

    frame = _street_grid()
    grid = Grid.prepare(frame)
    h, w = grid.image.shape[:2]
    color = (229, 229, 230)
    mask = np.zeros((h, w), np.uint8)
    mask[h * 3 // 5 : h * 4 // 5, 8:-8] = 1
    mask[h * 7 // 10 : h * 7 // 10 + 5, 17 : w // 3] = 0
    grid.image[mask > 0] = color
    panel = Proposal.measured(grid, mask, "fill", color, 0.91, 0.96, 0.51, False)
    assert _needs_check([panel])
