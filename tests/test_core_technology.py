"""Regression checks for sparse placement, progressive tracing and corrections."""
import json
import threading

import numpy as np
import pytest
from shapely.geometry import box, mapping, shape

from map_boundary_builder import civic, pipeline, web
from map_boundary_builder.comparison import brush_edit
from map_boundary_builder.extract import ExtractionHints
from map_boundary_builder.georef_transform import lonlat_to_mercator, mercator_to_lonlat
from map_boundary_builder.georeference import LineFeatureSet, _line_agreement
from map_boundary_builder.ocr import OcrLabel
from map_boundary_builder.segment import segment_image


def zones():
    rgb = np.full((480, 580, 3), 255, np.uint8)
    rgb[30:400, 20:270] = (250, 193, 98)
    rgb[30:400, 270:470] = (85, 210, 191)
    rgb[30:400, 505:560] = (85, 210, 191)
    rgb[130:230, 320:400] = 255
    rgb[300:303] = 45
    return rgb


def test_tap_uses_connected_color_and_keeps_interior_ring():
    result = segment_image(zones(), hints=ExtractionHints(seed_point=(310, 73)))
    assert result.diagnostics["segmentation_engine"] == "tap-fill"
    assert result.mask[360, 350]
    assert not result.mask[170, 360]
    assert not result.mask[70, 536] and not result.mask[120, 180]
    assert len(result.pixel_geometry.interiors) == 1
    assert pipeline._paper_zone(zones(), result)


def test_trace_available_before_ocr_and_excluded_from_history(tmp_path, monkeypatch):
    state = web.RunState("sample", None, "img.png", tmp_path, tmp_path / "img.png",
                         tmp_path / "out.json", tmp_path / "debug")
    ready = threading.Event()

    def callback(extraction):
        web.publish_trace(state, extraction)
        ready.set()

    def read(*args, **kwargs):
        assert ready.wait(4)
        assert state.trace_event.startswith(b"event: trace\ndata: ")
        event = json.loads(state.trace_event.split(b"data: ")[1])
        assert (event["width"], event["height"]) == (580, 480)
        assert len(shape(event["geometry"]).interiors) == 1
        return ()

    monkeypatch.setattr(pipeline, "_read_labels", read)
    result, _, error = pipeline._extract(state.image_path, zones(),
                                         pipeline.PipelineOptions(seed_point=(310, 73)), {}, trace=callback)
    assert result and error is None
    assert "trace" not in json.dumps(state.snapshot())
    web.record_event(state, {"status": "failed"})
    web.publish_trace(state, result)
    assert state.trace_event is None


def test_brush_hole_split_join_and_undo_safety():
    original = mapping(box(0, 0, 900, 600))

    def stroke(pixels, points, mode="erase", radius=15):
        return brush_edit(dict(pixels=pixels, mode=mode, radius=radius, stroke=points))["pixels"]

    ring = stroke(original, [[220, 200]])
    assert len(shape(ring).interiors) == 1
    assert shape(stroke(ring, [[220, 200]], "add", 20)).equals(shape(original))
    split = stroke(ring, [[370, -10], [370, 620]])
    assert len(shape(split).geoms) == 2
    assert len(shape(stroke(split, [[340, 400], [400, 400]], "add")).interiors) == 1
    for pts in ([], [[1, 1]]*129, [[float("nan"), 1]], [[False, 3]], [[-300, -10]]):
        with pytest.raises(ValueError):
            stroke(original, pts)
    with pytest.raises(ValueError):
        stroke(original, [[50, 50]], radius=1400)
    assert shape(original).area == 540000


def test_civic_requires_independent_consistent_markers(monkeypatch):
    rgb = np.full((700, 700, 3), 251, np.uint8)
    origin = np.array(lonlat_to_mercator(-80, 35))
    labels, rows = [], []
    for i, (name, x, y) in enumerate([
        ("Pineville Public Library", 85, 140), ("Valley ES", 470, 125),
        ("North Middle", 130, 540), ("Central HS", 410, 450), ("South HS", 300, 320),
    ]):
        rgb[y-5:y+6, x-5:x+6] = (14, 102, 170)
        labels.append(OcrLabel(name, x+60, y, 102, 15, 99))
        lon, lat = mercator_to_lonlat(*(origin + np.array([x, -y])*5))
        title = name.lower().replace(" es", " elementary school").replace(" hs", " high school")
        rows.append(f"NC\t{'S' if i else 'L'}\t{title}\t{lon + (0.01 if i == 4 else 0)}\t{lat}")
    monkeypatch.setattr(civic, "_index", lambda: {"pineville": rows})
    fit = civic.fit_landmarks(rgb, tuple(labels), None, 3)
    assert len(fit.control_points) == 4
    assert fit.transform.city == "Pineville"
    assert fit.transform.meters_per_pixel == pytest.approx(5)
    assert fit.residual_median_m < .001
    assert civic.fit_landmarks(rgb, tuple(labels), "Pineville, SC", 3) is None
    assert civic.fit_landmarks(rgb, tuple(labels[:3]*2), None, 3) is None
    assert civic.fit_landmarks(rgb, tuple(labels), None, 5) is None
    assert pipeline._unscaled((OcrLabel("Map not to scale", 100, 42, 115, 12, 95),))


@pytest.mark.parametrize("extent", [18, 500])
def test_sparse_line_search_matches_exhaustive_scoring(extent):
    rng = np.random.default_rng(1098)
    image = LineFeatureSet(rng.uniform(0, extent, (162, 2)), rng.uniform(0, np.pi, 162), rng.uniform(1, 26, 162))
    roads = LineFeatureSet(rng.uniform(-12, extent+12, (196, 2)), rng.uniform(0, np.pi, 196), rng.uniform(1, 26, 196))

    def brute(a, b, limit):
        squared = ((a.midpoints[:, None] - b.midpoints)**2).sum(axis=2)
        delta = (a.angles[:, None] - b.angles + np.pi/2) % np.pi - np.pi/2
        score = np.exp(-squared/25 - (delta/np.deg2rad(12))**2)
        score[squared > limit**2] = 0
        closest = np.take_along_axis(score, squared.argsort(axis=1)[:, :8], axis=1)
        return np.average(closest.max(axis=1), weights=a.weights)

    expected = .45 * brute(roads, image, 12) + .55 * brute(image, roads, 10)
    assert _line_agreement(image, roads.midpoints, roads.angles, roads.weights) == pytest.approx(expected)
    assert _line_agreement(image, roads.midpoints[:0], roads.angles[:0], roads.weights[:0]) == 0
