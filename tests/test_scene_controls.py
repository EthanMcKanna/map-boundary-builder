"""The region picker should only appear for actual map regions."""

import _boundary_native as native
import cv2
import numpy as np
import pytest

from map_boundary_builder.segment import segment_image
from tools.evaluate_controls import measure


@pytest.mark.parametrize(
    "seed,family,quality,height",
    [
        (242987105, "chart", 91, 516),
        (1575958993, "chart", 48, 640),
        (1493360371, "chart", 86, 160),
        (219186161, "chart", 58, 160),
        (1444325740, "chart", 69, 435),
        (2132116639, "chart", 54, 640),
        (954561931, "chart", None, 288),
        (304400530, "app-ui", None, 640),
        (2028611062, "app-ui", 91, 288),
        (1465154041, "app-ui", 68, 435),
        (252643931, "document", None, 160),
        (1894761349, "document", None, 160),
        (116431855, "document", 69, 320),
        (791817104, "photo", 86, 288),
        (1992446523, "photo", 87, 160),
        (605756617, "photo", 49, 516),
        (1684143401, "photo", 79, 516),
        (305732785, "photo", 92, 288),
        (2108585688, "chart", 59, 160),
        (1718284111, "app-ui", 84, 435),
        (314043875, "app-ui", None, 640),
    ],
)
def test_no_floating_controls_wedges_or_silhouettes(seed, family, quality, height):
    result = measure(
        {"seed": seed, "family": family, "chrome": False, "quality": quality, "height": height}
    )
    assert result["passed"], result


@pytest.mark.parametrize("dark", [True, False])
@pytest.mark.parametrize("rounded", [True, False])
def test_flat_circle_or_rectangle_on_a_small_map_is_still_one_shot(rounded, dark):
    canvas = np.full((360, 440, 3), 40 if dark else 241, np.uint8)
    for x in range(23, 470, 19):
        cv2.line(canvas, (x, 0), (x - 75, 360), (74, 74, 78) if dark else (202, 203, 212), 1)
    mask = np.zeros(canvas.shape[:2], np.uint8)
    if rounded:
        cv2.circle(mask, (185, 173), 82, 1, -1)
    else:
        cv2.rectangle(mask, (97, 71), (320, 280), 1, -1)
    canvas[mask > 0] = (0.62 * np.array([85, 156, 242]) + 0.38 * canvas[mask > 0]).round()
    assert not native.smooth_gradient(canvas)
    assert not native.chart_geometry(canvas)
    result = segment_image(canvas)
    assert not result.alternatives
    assert np.sum(result.mask & mask) / np.sum(result.mask | mask) > 0.96


@pytest.mark.parametrize(
    "seed,family,chrome,quality,height",
    [
        (1313468063, "app-ui", True, 53, 320),
        (253142454, "app-ui", True, 78, 160),
        (1161619321, "app-ui", False, 91, 160),
        (1797207839, "app-ui", False, None, 640),
        (1382192140, "document", False, None, 160),
    ],
)
def test_water_under_a_panel_and_text_columns_are_not_districts(
    seed, family, chrome, quality, height
):
    row = measure(
        {"seed": seed, "family": family, "chrome": chrome, "quality": quality, "height": height}
    )
    assert row["passed"], row


@pytest.mark.parametrize(
    "seed", [909078257, 1380932800, 321446814, 1932226650, 380602935, 1653256495, 1951027858]
)
def test_keep_the_whole_map_and_trim_only_the_phone_controls(seed):
    from tools.evaluate_windows import evaluate

    full, inset = evaluate(seed)
    assert full["passed"], full
    assert inset["passed"], inset


@pytest.mark.parametrize(
    "city,seed,style",
    [
        ("Houston", 2699709101, "ink"),
        ("Phoenix", 1043738384, "pale"),
        ("Atlanta", 1624432872, "muted"),
        ("Miami", 2641081451, "ink"),
        ("Austin", 346622495, "pale"),
    ],
)
def test_faint_streets_continue_past_a_gap(city, seed, style):
    from tools.evaluate_windows import road_card

    result = road_card(city, seed, style)
    assert result["passed"], result
