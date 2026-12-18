"""The pixel grid must agree across tracing, OCR, alignment and mask export."""

import _boundary_native as native
import cv2
import numpy as np
import pytest

from map_boundary_builder.resample import area_resize


@pytest.mark.parametrize("rgb", [True, False])
@pytest.mark.parametrize(
    ("shape", "target"),
    [
        ((580, 880), (768, 506)),
        ((1222, 1462), (432, 361)),
        ((160, 257), (257, 127)),
        ((501, 3), (1, 497)),
        ((1, 911), (500, 1)),
        ((31, 2183), (2127, 17)),
        ((222, 101), (93, 1)),
        ((72, 24), (12, 36)),  # integer shrink uses the fast box kernel
        ((63, 32), (32, 63)),
        ((21, 73), (90, 64)),
    ],
)
def test_byte_resize_matches_inter_area(shape, target, rgb):
    rng = np.random.default_rng(6280353)
    h, w = shape
    image = rng.integers(0, 256, (h, w + 7, 3), dtype=np.uint8)
    crop = image[:, 3 : w + 3] if rgb else image[:, 3 : w + 3, 1]
    expected = cv2.resize(crop, target, interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(area_resize(crop, target), expected)


def test_very_narrow_overlaps_and_half_intensity_rounding():
    a = np.arange(65536, dtype=np.uint8)[None]
    for width in (65433, 65535, 43331, 2799, 225):
        expected = cv2.resize(a, (width, 1), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(native.shrink(a, width, 1), expected)


def test_floating_fields_keep_their_precision():
    rng = np.random.default_rng(4578)
    image = rng.random((228, 376), dtype=np.float32)
    expected = cv2.resize(image, (201, 114), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(area_resize(image, (201, 114)), expected)


@pytest.mark.parametrize(
    ("shape", "target"),
    [
        ((4,), (1, 1)),
        ((7, 9, 4), (3, 4)),
        ((0, 1), (1, 1)),
        ((4, 1), (0, 1)),
        ((4, 1), (2, 1)),
        ((4, 8, 3), (8, 5)),
        ((65537, 1), (1, 1)),
    ],
)
def test_native_reducer_rejects_invalid_images_or_targets(shape, target):
    with pytest.raises(ValueError):
        native.shrink(np.zeros(shape, np.uint8), *target)
