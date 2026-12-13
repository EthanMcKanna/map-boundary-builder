import cv2
import numpy as np
import pytest

from map_boundary_builder import ocr, segment
from map_boundary_builder.overlay import overlay_mask


def _region():
    mask = np.zeros((430, 600), np.uint8)
    vertices = np.array([(110, 60), (410, 60), (500, 210), (260, 375), (110, 300)])
    cv2.fillPoly(mask, [vertices], 255)
    return vertices, mask > 0


@pytest.mark.parametrize("color", [(230, 30, 25), (36, 95, 240), (160, 50, 205)])
def test_overlay_recovers_a_region_crossed_by_streets(monkeypatch, color):
    _, truth = _region()
    rgb = np.full((*truth.shape, 3), 240, np.uint8)
    rgb[truth] = color
    rgb[:, 155:159] = 235
    rgb[121:124] = 240
    monkeypatch.setattr(segment, "load_onnx_session", lambda *_: pytest.fail("unexpected inference"))
    result = segment.segment_image(rgb)
    assert result.style == "overlay"
    assert np.sum(result.mask & truth) / np.sum(result.mask | truth) > 0.99


def test_gray_fill_needs_a_closed_stroke_and_interior_support():
    vertices, truth = _region()
    rgb = np.full((*truth.shape, 3), 17, np.uint8)
    rgb[truth] = 70
    assert overlay_mask(rgb) is None
    cv2.polylines(rgb, [vertices], True, (155, 155, 155), 2)
    recovered = overlay_mask(rgb)
    assert np.sum(recovered & truth) / np.sum(recovered | truth) > 0.98
    rgb[truth] = 17
    assert overlay_mask(rgb) is None


def test_competing_colors_and_flat_images_defer_to_model():
    _, truth = _region()
    rgb = np.full((*truth.shape, 3), 235, np.uint8)
    assert overlay_mask(rgb) is None
    rgb[truth] = (20, 40, 220)
    rgb[120:260, 160:310] = (210, 20, 20)
    assert overlay_mask(rgb) is None


def test_no_angle_retry_without_detected_boxes(monkeypatch):
    class NoBoxes:
        supports_box_detection = True

        def load_img(self, _):
            return np.zeros((64, 64, 3), np.uint8)

        def preprocess(self, image):
            return image, 1, 1

        def maybe_add_letterbox(self, image, record):
            return image, record

        def auto_text_det(self, image):
            return None, 0

    monkeypatch.setattr(ocr, "rapidocr_engine", lambda *args: NoBoxes())
    monkeypatch.setattr(ocr, "rapidocr_classifier_engine", lambda *args: pytest.fail("no crops"))
    assert ocr.run_rapidocr_words("unused.png", prepared_bgr=np.zeros((64, 64, 3), np.uint8)) == []


def test_gray_outline_enclosing_an_unfilled_lobe_defers_to_model():
    vertices, truth = _region()
    rgb = np.full((*truth.shape, 3), 17, np.uint8)
    rgb[truth] = 70
    cv2.polylines(rgb, [vertices], True, (155, 155, 155), 2)
    cv2.rectangle(rgb, (56, 110), (110, 270), (155, 155, 155), 2)
    assert overlay_mask(rgb) is None


def test_solid_fill_with_distinct_thick_rim_follows_stroke_center():
    vertices, truth = _region()
    rgb = np.full((*truth.shape, 3), 235, np.uint8)
    rgb[truth] = (40, 110, 250)
    cv2.polylines(rgb, [vertices], True, (16, 61, 185), 6)
    recovered = overlay_mask(rgb)
    assert recovered is not None
    assert np.sum(recovered & truth) / np.sum(recovered | truth) > 0.985


def test_large_clear_interior_is_not_automatically_filled():
    _, truth = _region()
    rgb = np.full((*truth.shape, 3), 240, np.uint8)
    rgb[truth] = (36, 95, 240)
    rgb[120:210, 170:270] = 240
    assert overlay_mask(rgb) is None


def test_wide_flat_area_chart_is_not_a_map():
    rgb = np.full((480, 720, 3), 40, np.uint8)
    shape = np.array([(30, 185), (190, 80), (320, 260), (540, 150), (690, 90), (690, 420), (30, 420)])
    cv2.fillPoly(rgb, [shape], (155, 54, 201))
    assert overlay_mask(rgb) is None
    rgb[120:400:32, 150:300] = (187, 80, 219)
    assert overlay_mask(rgb) is not None


def test_tinted_shoreline_excludes_water_and_thin_roads(monkeypatch):
    rgb = np.full((640, 960, 3), (35, 50, 53), np.uint8)
    rgb[:, 530:] = (75, 97, 101)
    polygon = np.array([(450, 230), (530, 230), (530, 410), (420, 410)])
    cv2.fillPoly(rgb, [polygon], (68, 138, 120))
    for y in range(250, 400, 24):
        cv2.line(rgb, (80, y), (529, y), (92, 152, 140), 1)
    monkeypatch.setattr(segment, "load_onnx_session", lambda *_: pytest.fail("unexpected inference"))
    result = segment.segment_image(rgb)
    assert result.style == "overlay"
    assert result.mask[320, 490] and not result.mask[320, 600]
    assert 0.025 < result.coverage_ratio < 0.031

    from map_boundary_builder.overlay import contrast_overlay

    rgb[:, 531:] = rgb[0, 0]
    assert contrast_overlay(rgb) is None


def test_printed_zone_can_be_paler_than_the_page_header():
    from map_boundary_builder.overlay import contrast_overlay

    vertices, truth = _region()
    rgb = np.full((*truth.shape, 3), 255, np.uint8)
    rgb[:44, :215] = (0, 96, 154)
    cv2.fillPoly(rgb, [vertices], (255, 213, 144))
    # A solid chart shape with no streets should defer to the model.
    assert contrast_overlay(rgb) is None
    for x in range(140, 387, 27):
        cv2.line(rgb, (x, 85), (x, 300), (220, 178, 132), 1)
    mask = contrast_overlay(rgb)
    assert mask is not None and not mask[:44].any()
    assert np.count_nonzero(mask & truth) / np.count_nonzero(mask | truth) > 0.98
