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
    dimmed = cv2.convertScaleAbs(rgb, alpha=0.7, beta=35)
    dim_mask = contrast_overlay(dimmed)
    assert dim_mask is not None
    assert np.count_nonzero(dim_mask & truth) / np.count_nonzero(dim_mask | truth) > 0.98


@pytest.mark.parametrize("light", [True, False])
def test_compressed_outline_recovers_a_missing_lobe(light):
    points = np.array([
        (65, 60), (510, 60), (510, 190), (295, 190),
        (295, 355), (65, 355),
    ])
    shape = (430, 600)
    truth = cv2.fillPoly(np.zeros(shape, np.uint8), [points], 255) > 0
    image = np.full((*shape, 3), 42, np.uint8)
    image[::24, :] = 68
    image[:, ::24] = 63
    cv2.polylines(image, [points], True, (205, 212, 216), 4, cv2.LINE_AA)
    rng = np.random.default_rng(43)
    image += rng.integers(0, 18, size=image.shape, dtype=np.uint8)
    if light:
        image = 255 - image
    image = cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 72])[1], 1)
    partial = truth.copy()
    partial[:, 201:] = False
    mask = segment._trace_outline(image, partial)
    assert mask is not None
    assert np.sum(mask & truth) / np.sum(mask | truth) > 0.96
    assert segment._trace_outline(image, np.roll(partial, 330, axis=1)) is None


def test_tinted_mobile_zone_ignores_bottom_controls_and_compression():
    rgb = np.full((920, 440, 3), (50, 66, 68), np.uint8)
    vertices = np.array([(22, 240), (140, 240), (140, 110), (320, 110),
                         (320, 310), (414, 310), (414, 490), (22, 490)])
    truth = cv2.fillPoly(np.zeros(rgb.shape[:2], np.uint8), [vertices], 1).astype(bool)
    rgb[truth] = (34, 77, 70)
    for y in range(70, 630, 21):
        rgb[y:y + 2] += 25
    rgb[650:] = 0
    cv2.putText(rgb, "Book a ride", (28, 720), 0, 0.7, (61, 211, 143), 2)
    rgb = cv2.imdecode(cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 68])[1], 1)
    from map_boundary_builder.overlay import contrast_overlay

    mask = contrast_overlay(rgb)
    assert mask is not None
    assert np.sum(mask & truth) / np.sum(mask | truth) > 0.92
    assert not mask[650:].any()
    assert contrast_overlay(rgb[:640]) is None


def test_bordered_fill_requires_a_supported_loop():
    from map_boundary_builder.overlay import bordered_fill

    vertices, truth = _region()
    image = np.full((*truth.shape, 3), 230, np.uint8)
    image[truth] = (230, 165, 160)
    assert bordered_fill(image) is None
    cv2.polylines(image, [vertices], True, (30, 30, 30), 2)
    for source in (image, 255 - image):
        mask = bordered_fill(source)
        assert np.sum(mask & truth) / np.sum(mask | truth) > 0.985
    image[100:260, 140:345] = 230
    assert bordered_fill(image) is None


def test_gray_bordered_fill_needs_brightness_separation():
    from map_boundary_builder.overlay import bordered_fill

    vertices, truth = _region()
    image = np.full((*truth.shape, 3), 15, np.uint8)
    cv2.polylines(image, [vertices], True, (200, 200, 200), 1)
    assert bordered_fill(image) is None
    image[truth] = 65
    cv2.polylines(image, [vertices], True, (200, 200, 200), 2)
    mask = bordered_fill(image)
    assert np.sum(mask & truth) / np.sum(mask | truth) > 0.985


@pytest.mark.parametrize("tint", [(181, 198, 221), (188, 225, 191), (215, 186, 222)])
def test_neutral_cutout_recovers_streets_brighter_than_the_zone(tint):
    from map_boundary_builder.overlay import contrast_overlay

    _, truth = _region()
    rgb = np.full((*truth.shape, 3), tint, np.uint8)
    rgb[truth] = (230, 233, 238)
    # A flat, light icon on a monochrome background lacks street texture.
    assert contrast_overlay(rgb) is None
    roads = np.zeros(truth.shape, np.uint8)
    for x in range(0, 600, 34):
        cv2.line(roads, (x, 0), (x + 120, 430), 35, 4)
    roads[::27] = 30
    rgb = np.clip(rgb.astype(np.int16) + roads[:, :, None], 0, 255).astype(np.uint8)
    cv2.rectangle(rgb, (0, 0), (172, 56), (250, 250, 250), -1)
    _, data = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 75])
    image = cv2.cvtColor(cv2.imdecode(data, 1), cv2.COLOR_BGR2RGB)
    result = contrast_overlay(image)
    assert result is not None
    assert np.sum(result & truth) / np.sum(result | truth) > 0.97
    assert not result[:50, :165].any()


def test_neutral_cutout_rejects_rectangular_panels_and_mixed_hue():
    from map_boundary_builder.overlay import contrast_overlay

    image = np.full((420, 580, 3), (180, 207, 218), np.uint8)
    panel = image[70:360, 180:470]
    panel[:] = 237
    panel[::12] = 253
    assert contrast_overlay(image) is None
    image[:, :120] = (208, 182, 222)
    assert contrast_overlay(image) is None
