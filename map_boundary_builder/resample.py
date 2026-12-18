"""Area reduction for the pixels shared by tracing, text and registration."""

import _boundary_native as native
import cv2
import numpy as np


def area_resize(image, size):
    """Use streaming integration for fractional reductions of byte images."""
    h, w = image.shape[:2]
    width, height = size
    if (
        0 < width <= w
        and 0 < height <= h
        and (w % width or h % height)
        and image.dtype == np.uint8
        and (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3))
    ):
        return native.shrink(image, width, height)
    # Keep OpenCV's integer box kernels, including their rounding rules.
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)
