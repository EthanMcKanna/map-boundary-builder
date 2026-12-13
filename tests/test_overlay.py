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
