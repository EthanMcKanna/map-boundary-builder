"""Geometry and rejection tests for the multiscale matcher."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from map_boundary_builder import pipeline, road_match, segment, street_consensus
from map_boundary_builder.geocoder import GeocodeResult
from map_boundary_builder.georef_transform import pixel_to_lonlat
from map_boundary_builder.georeference import ControlPoint, GeoreferenceResult
from map_boundary_builder.ocr import OcrLabel
from tools.evaluate_map_challenge import evaluate, render


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MAP_BOUNDARY_BLOCK_NETWORK", "1")
    monkeypatch.setattr(pipeline, "live_lookups", lambda *args: pytest.fail("unexpected live lookup"))


@pytest.mark.parametrize("city,seed,style,card", [
    ("Houston", 4098070008, "ink", False),
    ("Denver", 1058018329, "pale", False),
    ("Dallas", 3068681430, "night", False),
    ("Dallas", 923837653, "muted", True),
    ("Houston", 2490568360, "outline", True),
])
def test_rotated_export_with_unknown_city(tmp_path, city, seed, style, card):
    scene = render(city, seed, style, 2, card=card)
    row = evaluate(tmp_path / "image.jpg", city, scene)
    assert row["passed"], row


@pytest.mark.parametrize("city,seed,style", [
    ("Las Vegas", 3069745139, "tint"),
    ("Las Vegas", 2565939995, "tint"),
    ("Las Vegas", 2268435327, "muted"),
    ("Dallas", 915049893, "outline"),
    ("Houston", 2829001241, "muted"),
    ("San Diego", 3620168489, "pale"),
    ("Phoenix", 3427915088, "outline"),
    ("Atlanta", 1154204898, "pale"),
])
def test_compressed_thumbnail_recovers_pose_and_rejects_mirror(tmp_path, city, seed, style):
    scene = render(city, seed, style, 3)
    result = evaluate(tmp_path / "small.jpg", city, scene)
    assert result["passed"], result
    mirror = evaluate(tmp_path / "small.jpg", city, scene, mirror=True)
    assert mirror["passed"] and "predicted" not in mirror, mirror


@pytest.mark.parametrize("seed,style,level", [
    (2626749359, "night", 3),  # Near-symmetric blocks at overview scale.
    (1541170326, "tint", 1),
    (1231312421, "pale", 0),  # Previously matched Los Angeles at the wrong zoom.
    (1231312421, "pale", 1),
    (3446164858, "outline", 3),
])
def test_mirrored_grid_must_not_select_a_different_city(tmp_path, seed, style, level):
    scene = render("Phoenix", seed, style, level)
    row = evaluate(tmp_path / "grid.jpg", "Phoenix", scene, mirror=True)
    assert row["passed"] and "predicted" not in row, row


@pytest.mark.parametrize("city,seed,style", [
    ("Houston", 3545220329, "pale"),
    ("Tampa", 569556089, "outline"),
    ("San Diego", 4131775285, "ink"),
    ("Denver", 133468633, "outline"),
    ("Miami", 3643237190, "muted"),
    ("Los Angeles", 2755956081, "night"),
    ("San Antonio", 62848366, "tint"),
    ("Nashville", 3766200647, "outline"),
    ("Austin", 1746971088, "outline"),
    ("San Diego", 962588819, "outline"),
])
def test_recover_obscured_edge_and_pose(tmp_path, city, seed, style):
    row = evaluate(tmp_path / "marker.jpg", city, render(city, seed, style, 3))
    assert row["passed"], row


def test_marker_does_not_connect_unrelated_roads():
    # A three-way junction under a pin has no unique continuation.
    ink = np.zeros((96, 96), np.uint8)
    for tip in [(0, 48), (48, 0), (95, 48)]:
        cv2.line(ink, (48, 48), tip, 255, 3)
    cv2.circle(ink, (48, 48), 12, 0, -1)
    before = ink.copy()
    segment._repair_occlusion(ink, 48, 48, 16)
    np.testing.assert_array_equal(ink, before)


def test_bright_cutout_separated_from_corner_legend():
    from tools.evaluate_street_fit import measure, render as render_streets

    # Recreate the faint, densely connected strokes without consuming
    # the renderer RNG for unrelated cities.
    image, points, expected = render_streets(
        "Miami", np.random.default_rng(621), angle=-.95, size=570, close=True,
    )
    row = measure(image, points, expected, "Miami", end_to_end=True)
    assert row.get("geographic_iou", 0) > .95, row


@pytest.mark.parametrize(("city", "seed"), [
    ("Atlanta", 3825333195),      # narrow card with six pixels of JPEG bleed
    ("Houston", 2295638191),      # faint streets connected by noise
    ("Orlando", 165595621),       # frame joined to a corner caption
    ("San Antonio", 2440284721),  # pin on an almost convex boundary
    ("Austin", 3957995616),       # pin beside the caption
])
def test_phone_frame_and_markers_preserve_the_whole_outline(tmp_path, city, seed):
    scene = render(city, seed, "outline", 3, card=True)
    result = evaluate(tmp_path / "panel.jpg", city, scene)
    assert result["passed"] and result["iou"] >= .98, result


@pytest.mark.parametrize(("city", "seed", "style"), [
    ("Austin", 56626476, "night"),
    ("Denver", 1009274283, "pale"),
])
def test_compression_tinted_margins_recover_without_accepting_busy_edges(tmp_path, city, seed, style):
    scene = render(city, seed, style, 3, card=True)
    image = cv2.cvtColor(cv2.imdecode(scene[0], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    assert street_consensus.card_window(image) is not None
    result = evaluate(tmp_path / "card.jpg", city, scene)
    assert result["passed"], result
    image[::2, :5] = 0
    assert street_consensus.card_window(image) is None


@pytest.mark.parametrize(("city", "seed"), [
    ("Miami", 1894035589),
    ("Phoenix", 3382844974),
    ("Los Angeles", 2293302029),
    ("Denver", 2818692180),
    ("Dallas", 1586111070),
])
def test_dark_outline_card_keeps_city_and_rejects_reflection(tmp_path, city, seed):
    scene = render(city, seed, "outline", 3, card=True)
    result = evaluate(tmp_path / "panel.jpg", city, scene)
    assert result["passed"], result
    rgb = cv2.cvtColor(cv2.imdecode(scene[0], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    assert pipeline._fit_card(cv2.flip(rgb, 1), pipeline.PipelineOptions(), None) is None


@pytest.mark.parametrize(("city", "seed", "style", "card"), [
    ("Tampa", 3012458198, "pale", False),
    ("Tampa", 3012458198, "pale", True),
    ("Los Angeles", 3099701841, "pale", False),
    ("Houston", 1417481274, "ink", True),
])
def test_low_contrast_maps_keep_dim_regions_and_fine_streets(tmp_path, city, seed, style, card):
    scene = render(city, seed, style, 3, card=card)
    result = evaluate(tmp_path / "faint.jpg", city, scene)
    assert result["passed"] and result["iou"] > .97, result


def test_card_coordinates_and_explicit_city_limit():
    jpeg, _, _, _, _ = render("Dallas", 923837653, "muted", 1, card=True)
    screen = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    x, y, w, h = street_consensus.card_window(screen)
    assert 0 < x < x + w < screen.shape[1]
    assert 0 < y < y + h < screen.shape[0]
    assert pipeline._fit_card(screen, pipeline.PipelineOptions(), "Unknown Place") is None
    extraction, fit = pipeline._fit_card(screen, pipeline.PipelineOptions(), "Dallas")
    assert extraction.mask.shape == screen.shape[:2]
    assert extraction.coverage_ratio == pytest.approx(extraction.mask.mean())
    assert not extraction.mask[:y].any()
    assert fit.transform.city == "Dallas"
    assert fit.road_match.transform == fit.transform


def test_single_faint_scanline_does_not_split_a_card():
    screen = np.full((810, 360, 3), 225, np.uint8)
    screen[245:521, 26:334] = 222
    screen[380, 26:128] = 225
    assert street_consensus.card_window(screen) == (29, 248, 302, 270)
    screen[380] = 225
    assert street_consensus.card_window(screen) is None


def test_rejects_multiple_inset_maps_and_flat_ui():
    screen = np.full((1040, 460, 3), 225, np.uint8)
    screen[80:465, 25:435] = 130
    screen[560:945, 25:435] = 170
    assert street_consensus.card_window(screen) is None
    assert street_consensus.fit_consensus(screen[80:465], (), None) is None


def test_independent_streets_can_discard_displaced_label_but_not_override_all_labels():
    jpeg, *_ = render("Denver", 1058018329, "pale", 2)
    image = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    roads = street_consensus.fit_consensus(image, (), None)
    assert roads.road_match.tie_points >= 18
    points = []
    for x, y in [(50, 50), (360, 130), (200, 470), (510, 500)]:
        lon, lat = pixel_to_lonlat(x, y, w, h, roads.transform)
        label = OcrLabel(str(x), x, y, 30, 15, 98)
        points.append(ControlPoint(label, GeocodeResult(label.text, lon, lat, label.text, None, 1)))
    shifted = [replace(p, label=replace(p.label, x=p.label.x + 160)) for p in points]
    seed = replace(roads.transform, source="labels")
    labels = GeoreferenceResult(seed, points[:3] + shifted[3:], 60, 100)
    result = road_match.corroborate(roads, labels, w, h)
    assert result.control_points == points[:3]
    assert result.residual_p90_m < .01
    assert road_match.corroborate(roads, replace(labels, control_points=shifted), w, h) is None


def test_internal_error_does_not_count_as_a_rejection(tmp_path, monkeypatch):
    from types import SimpleNamespace

    error = SimpleNamespace(status="failed", reason="georeference_error", geojson=None, summary={})
    monkeypatch.setattr(pipeline, "run_pipeline", lambda *args, **kwargs: error)
    scene = render("Denver", 125, "ink", 1)
    assert not evaluate(tmp_path / "test.jpg", "Denver", scene, mirror=True)["passed"]


def test_well_distributed_precise_fit_avoids_redundant_search(monkeypatch):
    jpeg, *_ = render("Denver", 1058018329, "pale", 2)
    image = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    roads = street_consensus.fit_consensus(image, (), None)
    points = []
    for index in range(12):
        x, y = w * (1 + index % 4) / 5, h * (1 + index // 4) / 4
        lon, lat = pixel_to_lonlat(x, y, w, h, roads.transform)
        label = OcrLabel(str(index), x, y, 30, 15, 98)
        points.append(ControlPoint(label, GeocodeResult(label.text, lon, lat, label.text, None, 1)))
    fit = GeoreferenceResult(replace(roads.transform, source="labels"), points, 0, 0)
    monkeypatch.setattr(street_consensus, "refine_pose", lambda *args: pytest.fail("redundant search"))
    assert road_match.refine_label_fit(image, fit) is fit
