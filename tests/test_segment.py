from __future__ import annotations

import json

import numpy as np
import pytest

from map_boundary_builder.extract import ExtractionHints
from map_boundary_builder import segment as segment_module
from map_boundary_builder.segment import (
    refine_fill_components,
    DEFAULT_MODEL_THRESHOLD,
    _degenerate_reason,
    load_model_config,
    segment_image,
    select_hinted_components,
)


def synthetic_fill_image(width: int = 320, height: int = 240) -> np.ndarray:
    """Map-like fixture: light basemap with road lines and a blue overlay fill.

    The auto-fill fallback gates on interior texture (real map fills keep
    roads visible through the overlay), so the fixture draws a road grid
    under a translucent-looking fill rather than flat rectangles.
    """
    rgb = np.full((height, width, 3), 245, dtype=np.uint8)
    for x in range(0, width, 24):
        rgb[:, x : x + 2] = 210
    for y in range(0, height, 24):
        rgb[y : y + 2, :] = 210
    fill = rgb[60:180, 80:240].astype(np.float64)
    overlay = np.array([60.0, 120.0, 235.0])
    rgb[60:180, 80:240] = (0.35 * fill + 0.65 * overlay).astype(np.uint8)
    return rgb


def test_segment_image_falls_back_without_model(tmp_path):
    rgb = synthetic_fill_image()
    result = segment_image(rgb, model_path=tmp_path / "missing.onnx")
    assert result.mask.shape == rgb.shape[:2]
    assert result.diagnostics["segmentation_engine"] == "auto-fill-fallback"
    assert 0.05 < result.coverage_ratio < 0.5
    assert result.mask[120, 160]


def test_segment_image_raises_when_nothing_extractable(tmp_path):
    flat = np.full((64, 64, 3), 250, dtype=np.uint8)
    with pytest.raises(ValueError):
        segment_image(flat, model_path=tmp_path / "missing.onnx")


def test_segment_image_prefers_model_result(tmp_path, monkeypatch):
    rgb = synthetic_fill_image()
    probabilities = np.zeros(rgb.shape[:2], dtype=np.float32)
    probabilities[60:180, 80:240] = 0.95
    model_path = tmp_path / "boundary_v1.onnx"
    model_path.write_bytes(b"stub")
    monkeypatch.setattr(segment_module, "load_onnx_session", lambda path: object())
    monkeypatch.setattr(
        segment_module,
        "predict_mask_probabilities",
        lambda rgb, session, config: probabilities,
    )
    result = segment_image(rgb, model_path=model_path)
    assert result.diagnostics["segmentation_engine"] == "model"
    assert result.style == "model-mask"
    assert result.confidence > 0.5
    assert result.mask[120, 160]
    assert not result.mask[10, 10]


def test_segment_image_degenerate_model_falls_back(tmp_path, monkeypatch):
    rgb = synthetic_fill_image()
    # Near-total coverage is degenerate; the auto-fill fallback should win.
    probabilities = np.full(rgb.shape[:2], 0.99, dtype=np.float32)
    model_path = tmp_path / "boundary_v1.onnx"
    model_path.write_bytes(b"stub")
    monkeypatch.setattr(segment_module, "load_onnx_session", lambda path: object())
    monkeypatch.setattr(
        segment_module,
        "predict_mask_probabilities",
        lambda rgb, session, config: probabilities,
    )
    result = segment_image(rgb, model_path=model_path)
    assert result.diagnostics["segmentation_engine"] == "auto-fill-fallback"


def test_load_model_config_reads_sidecar(tmp_path):
    model_path = tmp_path / "boundary_v1.onnx"
    model_path.write_bytes(b"stub")
    sidecar = {
        "production": {
            "threshold": 0.42,
            "output_activation": "logits",
            "input_width": 320,
            "input_height": 320,
        }
    }
    (tmp_path / "boundary_v1.onnx.json").write_text(json.dumps(sidecar), encoding="utf-8")
    config = load_model_config(model_path)
    assert config.threshold == 0.42
    assert config.input_width == 320
    assert config.output_activation == "logits"


def test_load_model_config_defaults_without_sidecar(tmp_path):
    config = load_model_config(tmp_path / "boundary_v1.onnx")
    assert config.threshold == DEFAULT_MODEL_THRESHOLD
    assert config.input_channels == 3


def test_load_model_config_threshold_override(tmp_path):
    config = load_model_config(tmp_path / "boundary_v1.onnx", threshold=0.61)
    assert config.threshold == 0.61


def test_degenerate_reasons():
    empty = np.zeros((50, 50), dtype=bool)
    assert _degenerate_reason(empty, 0.0) == "coverage_too_low"
    full = np.ones((50, 50), dtype=bool)
    assert _degenerate_reason(full, 0.0) == "coverage_too_high"
    ok = np.zeros((50, 50), dtype=bool)
    ok[10:40, 10:40] = True
    assert _degenerate_reason(ok, 0.0) is None
    assert _degenerate_reason(ok, 0.5) == "uncertain_probabilities"
    border = np.zeros((50, 50), dtype=bool)
    border[0:40, :] = True
    assert _degenerate_reason(border, 0.0) == "mask_hugs_border"


def test_select_hinted_components_seed():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:30, 10:30] = True
    mask[60:90, 60:90] = True
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    hints = ExtractionHints(seed_point=(70.0, 70.0))
    selected = select_hinted_components(mask, rgb, hints)
    assert selected[75, 75]
    assert not selected[20, 20]


def test_select_hinted_components_seed_off_component_snaps_to_nearest():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:30, 10:30] = True
    mask[60:90, 60:90] = True
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    hints = ExtractionHints(seed_point=(55.0, 55.0))
    selected = select_hinted_components(mask, rgb, hints)
    assert selected[75, 75]
    assert not selected[20, 20]


def test_select_hinted_components_target_color():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:30, 10:30] = True
    mask[60:90, 60:90] = True
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    rgb[10:30, 10:30] = (200, 40, 40)
    rgb[60:90, 60:90] = (40, 40, 200)
    hints = ExtractionHints(target_rgb=(210, 50, 50))
    selected = select_hinted_components(mask, rgb, hints)
    assert selected[20, 20]
    assert not selected[75, 75]


def test_primary_zone_keeps_same_hue_fill_over_dark_basemap(tmp_path, monkeypatch):
    """An overlay spanning light land and dark water keeps both halves.

    Over dark basemap the fill keeps its hue but loses chroma; the zone
    merge must not split it into separate zones (the Tesla Tampa/Orlando
    over-water failure)."""
    rgb = np.full((200, 300, 3), 235, dtype=np.uint8)
    rgb[120:, :] = (25, 28, 32)  # dark water half
    # bright orange fill over land, dark orange (same hue, low chroma) over water
    rgb[40:120, 60:240] = (214, 106, 62)
    rgb[120:180, 60:240] = (96, 52, 34)
    probabilities = np.zeros(rgb.shape[:2], dtype=np.float32)
    probabilities[40:180, 60:240] = 0.95
    model_path = tmp_path / "boundary_v1.onnx"
    model_path.write_bytes(b"stub")
    monkeypatch.setattr(segment_module, "load_onnx_session", lambda path: object())
    monkeypatch.setattr(
        segment_module,
        "predict_mask_probabilities",
        lambda rgb, session, config: probabilities,
    )
    result = segment_image(rgb, model_path=model_path)
    assert result.mask[80, 150]   # over land
    assert result.mask[160, 150]  # over water — must not be dropped
    assert result.coverage_ratio == pytest.approx((140 * 180) / (200 * 300), rel=0.15)


def test_select_hinted_components_single_component_untouched():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:30, 10:30] = True
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    hints = ExtractionHints(seed_point=(70.0, 70.0))
    selected = select_hinted_components(mask, rgb, hints)
    assert np.array_equal(selected, mask)


def test_rectangular_model_reads_both_dimensions(tmp_path):
    model = tmp_path / "custom.onnx"
    (tmp_path / "custom.onnx.json").write_text(json.dumps({
        "production": {"input_width": 640, "input_height": 384}
    }))
    config = load_model_config(model)
    assert (config.input_width, config.input_height) == (640, 384)


def test_zone_component_overlap_includes_exact_cutoffs():
    mask = np.zeros((50, 50), dtype=bool)
    winner = np.zeros_like(mask)
    expected = np.zeros_like(mask)
    for i, overlap in enumerate([1, 2, 7, 8]):
        row = i * 10
        mask[row, :10] = True
        winner[row, :overlap] = True
        expected[row, :[0, 2, 7, 10][i]] = True
    np.testing.assert_array_equal(segment_module._components_for_zone(mask, winner), expected)


def test_background_trim_preserves_separate_areas_with_the_same_fill():
    rgb = np.full((260, 310, 3), 20, np.uint8)
    rgb[30:210, 90:230] = 75
    rgb[90:140, 250:300] = 75
    mask = rgb[:, :, 0] == 75
    mask[80:120, 10:55] = True
    rgb[80:85, :] = 130
    trimmed = segment_module._trim_background(mask, rgb)
    assert trimmed[100, 270] and trimmed[82, 130]
    assert not trimmed[100, 30]
    assert not np.any(trimmed & ~mask)


def test_recover_faint_closed_stroke_when_model_cuts_off_corner():
    rgb = np.full((160, 210, 3), 250, np.uint8)
    rgb[25:130, 40:170] = 242
    rgb[27:128, 42:168] = 250
    mask = np.zeros(rgb.shape[:2], bool)
    mask[25:130, 40:170] = True
    mask[25:70, 40:100] = False
    recovered = segment_module._recover_outline(mask, rgb)
    assert recovered[36, 50] and recovered.sum() == 105 * 130
    assert np.array_equal(segment_module._recover_outline(mask, np.zeros_like(rgb)), mask)


def test_primary_zone_is_independent_of_opencv_random_state():
    import cv2

    rgb = np.full((240, 320, 3), (230, 234, 227), dtype=np.uint8)
    rgb[:, :95] = (221, 233, 235)
    rgb[::12] = (201, 164, 80)
    rgb[40:100, 200:280] = (26, 90, 202)
    probabilities = np.ones(rgb.shape[:2], np.float32)
    results = []
    for seed in (1, 737, 50):
        cv2.setRNGSeed(seed)
        results.append(segment_module.select_primary_zone(
            probabilities > 0.5, rgb, probabilities, ExtractionHints(),
        ))
    assert all(np.array_equal(results[0], result) for result in results[1:])


def _dark_basemap(height: int = 300, width: int = 400) -> np.ndarray:
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:] = (38, 58, 60)
    rgb[::25, :] = (70, 88, 90)  # road strokes
    return rgb


def test_refine_fill_components_drops_basemap_islands_beside_a_clear_fill():
    rgb = _dark_basemap()
    rgb[100:200, 150:260] = (88, 176, 146)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[100:200, 150:260] = True
    mask[40:120, 20:100] = True  # basemap the model mistook for a fill
    refined = refine_fill_components(mask, rgb)
    assert refined[150, 200]
    assert not refined[80, 60]


def test_refine_fill_components_leaves_outline_only_maps_alone():
    rgb = _dark_basemap()
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[100:200, 150:260] = True
    mask[40:120, 20:100] = True
    assert np.array_equal(refine_fill_components(mask, rgb), mask)


def test_faint_stroke_recovers_after_empty_prediction(monkeypatch):
    import cv2

    rgb = np.full((480, 640, 3), 239, np.uint8)
    rgb[:, ::27] = 248
    rgb[::31, :] = 248
    ring = np.array([(95, 90), (235, 90), (235, 255), (545, 255), (545, 396), (95, 396)])
    cv2.polylines(rgb, [ring], True, (243, 243, 241), 3)
    rgb[80:100, 163:186] = 239
    monkeypatch.setattr(segment_module, "_model_segmentation", lambda *a, **kw: None)
    result = segment_image(rgb)
    assert result.diagnostics["segmentation_engine"] == "outline"
    truth = cv2.fillPoly(np.zeros((480, 640), np.uint8), [ring], 1).astype(bool)
    assert np.count_nonzero(result.mask & truth) / np.count_nonzero(result.mask | truth) > 0.97
    rgb[80:100, 110:218] = 239
    assert segment_module._trace_outline(rgb, None) is None


def test_outline_rejects_ui_frames_and_disjoint_evidence():
    import cv2

    rgb = np.full((480, 640, 3), 245, np.uint8)
    cv2.rectangle(rgb, (60, 60), (560, 390), (211, 211, 211), 4)
    assert segment_module._trace_outline(rgb, None) is None
    cv2.circle(rgb, (310, 240), 150, (163, 163, 163), 3)
    assert segment_module._trace_outline(rgb, None) is None
    elsewhere = np.zeros((480, 640), bool)
    elsewhere[30:140, 40:140] = True
    assert segment_module._trace_outline(rgb, elsewhere) is None


@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("tight", [False, True])
def test_compressed_outline_with_pin_and_phone_chrome(dark, tight, monkeypatch):
    import cv2

    rgb = np.full((960, 464, 3), 226, np.uint8)
    rgb[:, ::21] = 195
    rgb[::27, :] = 182
    cv2.rectangle(rgb, (80, 15), (380, 60), (8, 8, 8), -1)
    cv2.rectangle(rgb, (20, 652), (440, 930), (248, 248, 248), -1)
    ring = np.array([(70, 174), (294, 117), (396, 239), (301, 272), (365, 505),
                     (244, 580), (190, 496), (70, 523)])
    truth = cv2.fillPoly(np.zeros(rgb.shape[:2], np.uint8), [ring], 1).astype(bool)
    cv2.polylines(rgb, [ring], True, (88, 88, 91), 2, cv2.LINE_AA)
    cv2.circle(rgb, (70, 365), 18, (250, 250, 250), -1)
    cv2.circle(rgb, (70, 365), 14, (45, 140, 240), -1)
    if tight:
        rgb, truth = rgb[117:581, 70:397], truth[117:581, 70:397]
    if dark:
        rgb = 255 - rgb
    encoded = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 65])[1]
    monkeypatch.setattr(segment_module, "_model_segmentation", lambda *a, **kw: pytest.fail("unexpected model"))
    result = segment_image(cv2.imdecode(encoded, cv2.IMREAD_COLOR))
    assert result.diagnostics["segmentation_engine"] == "stroke"
    assert result.contour_count == 1 and result.pixel_geometry.is_valid
    assert np.count_nonzero(result.mask & truth) / np.count_nonzero(result.mask | truth) > 0.975


@pytest.mark.parametrize("shape", ["frame", "badge", "route", "branches", "blank"])
def test_isolated_outline_rejects_non_zones(shape):
    import cv2

    rgb = np.full((500, 480, 3), 235, np.uint8)
    if shape != "blank":
        rgb[:, ::23] = 205
    ink = (79, 79, 79)
    if shape == "frame":
        cv2.rectangle(rgb, (20, 20), (460, 460), ink, 3)
    elif shape == "badge":
        cv2.circle(rgb, (240, 250), 188, ink, 2)
    else:
        ring = np.array([(36, 90), (337, 48), (315, 244), (441, 300), (274, 448), (36, 390)])
        cv2.polylines(rgb, [ring], shape != "route", ink, 2, cv2.LINE_AA)
        if shape == "branches":
            cv2.line(rgb, (36, 230), (249, 230), ink, 2)
    assert segment_module._isolated_outline(rgb) is None


def test_low_contrast_outline_on_small_map_card():
    import cv2

    image = np.full((158, 250, 3), 210, np.uint8)
    image[:, ::19] = 189
    image[::17] = 235
    ring = np.array([(10, 21), (152, 22), (159, 42), (232, 20), (220, 111),
                     (176, 80), (152, 137), (19, 135)])
    cv2.polylines(image, [ring], True, (155, 155, 155), 2, cv2.LINE_AA)
    mask = segment_module._isolated_outline(image)
    assert mask is not None
    truth = cv2.fillPoly(np.zeros(image.shape[:2], np.uint8), [ring], 1).astype(bool)
    assert np.count_nonzero(mask & truth) / np.count_nonzero(mask | truth) > 0.96
