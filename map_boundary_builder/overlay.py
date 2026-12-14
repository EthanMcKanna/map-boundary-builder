"""Native-resolution extraction for maps with unambiguous overlay evidence."""

from __future__ import annotations

import cv2
import numpy as np


def _single_hue(hues: np.ndarray) -> int | None:
    if not hues.size:
        return None
    hue = int(np.bincount(hues).argmax())
    distance = np.abs(hues.astype(np.int16) - hue)
    if np.count_nonzero(np.minimum(distance, 180 - distance) <= 9) >= 0.90 * len(hues):
        return hue
    return None


def _hue_band(image, center, radius, min_sat, min_value):
    """OpenCV hue wraps from 179 to zero at red."""
    low, high = center - radius, center + radius
    mask = cv2.inRange(image, (max(low, 0), min_sat, min_value), (min(high, 179), 255, 255))
    if low < 0:
        mask |= cv2.inRange(image, (low + 180, min_sat, min_value), (179, 255, 255))
    if high >= 180:
        mask |= cv2.inRange(image, (0, min_sat, min_value), (high - 180, 255, 255))
    return mask


def _light_overlay(rgb, sample):
    """Look for a saturated fill on neutral ground, or a clear area in a tinted map."""
    hue, sat, value = cv2.split(sample)
    saturated = (sat >= 100) & (value >= 100)
    if 0.05 < saturated.mean() < 0.72:
        center = _single_hue(hue[saturated])
        if center is None or np.median(sat[~saturated]) > 40:
            return None
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = _hue_band(image, center, 14, 85, 80)
        return mask, False
    # An inverted overlay should have a dominant tinted background on all
    # sides. A white app panel on a mostly white street map isn't evidence.
    if saturated.mean() > 0.02 or not 0.08 < (value >= 235).mean() < 0.65:
        return None
    for side in (sample[:6], sample[-6:], sample[:, :6], sample[:, -6:]):
        if not (np.median(side[:, :, 1]) >= 25 and 140 < np.median(side[:, :, 2]) < 230):
            return None
    return cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (0, 0, 232), (179, 40, 255)), True


def _gray_overlay(rgb, sample):
    """Require two distinct midtones and a brighter closed stroke."""
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256)
    peaks = np.convolve(hist, np.ones(5), mode="same")
    ground = 4 + int(peaks[4:40].argmax())
    fill = ground + 28 + int(peaks[ground + 28:125].argmax())
    if peaks[ground] < 0.12 * gray.size or peaks[fill] < 0.065 * gray.size:
        return None
    if np.count_nonzero(gray > fill + 35) > gray.size * 0.12:
        return None
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    stroke = cv2.threshold(image, fill + 20, 255, cv2.THRESH_BINARY)[1]
    support = cv2.threshold(image, fill - 0.30 * (fill - ground), 255, cv2.THRESH_BINARY)[1]
    return stroke, support, cv2.inRange(image, fill - 6, fill + 6)


def _dark_chroma(rgb, sample):
    """A dark basemap may show only a colored outline or translucent streets."""
    hue, sat, value = cv2.split(sample)
    cutoff = max(115, int(np.median(sat)) + 35)
    selected = (sat >= cutoff) & (value >= 80)
    if not 0.008 < selected.mean() < 0.5 or _single_hue(hue[selected]) is None:
        return None
    return cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (0, cutoff, 80), (179, 255, 255))


def _center_stroke(rgb: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Find a distinct, continuous rim and trace its center instead of its outside."""
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = max(contours, key=cv2.contourArea)[:, 0]
    # OpenCV's outer rings run counterclockwise in display coordinates.
    stride = max(1, len(points) // 384)
    tangent = (np.roll(points, -5, axis=0) - np.roll(points, 5, axis=0))[::stride]
    normal = tangent[:, ::-1] * (1, -1)
    normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1)
    samples = points[::stride, None] + normal[:, None] * np.arange(1, 13)[:, None]
    x, y = np.rint(samples).astype(np.int32).T
    h, w = region.shape
    valid = ((x >= 0) & (y >= 0) & (x < w) & (y < h)).all(axis=0)
    if valid.sum() < 64:
        return region
    colors = rgb[y[:, valid], x[:, valid]].astype(np.int16)
    # Ignore antialiasing at the outermost pixel. Require a sustained,
    # consistent change relative to the local fill across most of the loop.
    delta = colors[:-2] - colors[-1]
    contrast = np.max(np.abs(delta), axis=2)
    # A dense grid changes many pixels, but the changes have opposite
    # signs on adjacent blocks. A pen stroke has a common color shift.
    coherent = np.max(np.abs(np.median(delta, axis=1)), axis=1)
    strong = ((contrast >= 12).mean(axis=1) > .70) & (coherent >= 12)
    width = int(np.count_nonzero(np.cumprod(strong))) + 1
    if width < 3 or width > 9 or strong[width:].any():
        return region
    radius = width // 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.erode(region, kernel)


def bordered_fill(rgb: np.ndarray) -> np.ndarray | None:
    """Trace a neutral pen line enclosing a single tint on a muted basemap."""
    h, w = rgb.shape[:2]
    if min(h, w) < 192 or max(h, w) > 3 * min(h, w):
        return None
    step = max(1, round(max(w, h) / 160))
    sample = np.ascontiguousarray(rgb[::step, ::step])
    r, g, b = cv2.split(sample)
    chroma = cv2.max(cv2.max(r, g), b) - cv2.min(cv2.min(r, g), b)
    vivid = chroma >= 45
    # Some dark themes use a brighter gray fill instead of a hue.
    gray_fill = vivid.mean() < 0.01 and np.mean(sample[:, :, 1] < 40) > 0.50
    if not gray_fill and not (0.045 < vivid.mean() < 0.70 and np.mean(chroma < 16) >= 0.25):
        return None
    # A color threshold alone stops at the inside of the line. Recover
    # both edges from the neutral ink independently of the fill hue.
    light = not gray_fill and np.median(g[chroma < 16]) > 128
    if light:
        ink = cv2.inRange(rgb, (0, 0, 0), (135, 135, 135))
    else:
        ink = cv2.inRange(rgb, (135, 135, 135), (255, 255, 255))
    loops, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not loops:
        return None
    loop = max(loops, key=cv2.contourArea)
    area = cv2.contourArea(loop)
    _, _, width, height = cv2.boundingRect(loop)
    if not gray_fill and area < .05 * w * h and width * height > .05 * w * h:
        # A floating legend may clip a short section of the rim. A tinted
        # interior can close that gap, provided the remaining ink follows
        # the recovered perimeter almost everywhere.
        r, g, b = cv2.split(rgb)
        colored = cv2.max(cv2.max(r, g), b) - cv2.min(cv2.min(r, g), b)
        joined = cv2.bitwise_or(ink, cv2.inRange(colored, 45, 255))
        loops, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        loop = max(loops, key=cv2.contourArea)
        area = cv2.contourArea(loop)
        _, _, width, height = cv2.boundingRect(loop)
        perimeter = cv2.drawContours(np.zeros_like(ink), [loop], 0, 255, 1)
        adjacent = cv2.dilate(ink, np.ones((5, 5), np.uint8))
        if cv2.countNonZero(perimeter & adjacent) < .80 * cv2.countNonZero(perimeter):
            return None
    if not 0.05 * w * h < area < 0.75 * w * h or not 0.22 < area / (width * height) < 0.92:
        return None
    body = cv2.drawContours(np.zeros_like(ink), [loop], 0, 255, -1)
    inside = body[::step, ::step] > 0
    if gray_fill:
        gray = sample[:, :, 1]
        if np.percentile(gray[inside], 10) < np.percentile(gray[~inside], 90) + 12:
            return None
    else:
        covered = np.count_nonzero(inside & vivid)
        if covered < 0.85 * inside.sum() or covered < 0.85 * vivid.sum():
            return None
        hue = cv2.cvtColor(sample, cv2.COLOR_RGB2HSV)[:, :, 0]
        if _single_hue(hue[inside & vivid]) is None:
            return None
    # Only count ink near the edge so labels cannot inflate the pen width.
    band = body ^ cv2.erode(body, np.ones((21, 21), np.uint8))
    thickness = cv2.countNonZero(ink & band) / cv2.arcLength(loop, True)
    if not 1.2 <= thickness <= 9:
        return None
    radius = int(thickness / 2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.erode(body, kernel).astype(bool)


def overlay_mask(rgb: np.ndarray) -> np.ndarray | None:
    """Return a supported mask, or defer the entire decision to the model."""
    h, w = rgb.shape[:2]
    if min(h, w) < 192 or max(h, w) > 2.3 * min(h, w):
        return None
    step = max(1, max(w, h) // 320)
    sample = np.ascontiguousarray(rgb[::step, ::step])
    hsv = cv2.cvtColor(sample, cv2.COLOR_RGB2HSV)
    dark = max(cv2.mean(sample)[:3]) < 95
    color_fill = None
    if np.median(hsv[:, :, 2]) < 85:
        # A chromatic fill can have the same brightness histogram as a
        # gray outline. Use hue when the interior has a single stable tint.
        hue, sat, value = cv2.split(hsv)
        vivid = (sat >= 105) & (value >= 94)
        if .055 < vivid.mean() < .61 and (center := _single_hue(hue[vivid])) is not None:
            color_fill = _hue_band(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), center, 12, 88, 78)
            dark = True
    radius = max(1, round(min(h, w) / 550))
    midtone = None
    inverted = False
    if color_fill is not None:
        source = evidence = color_fill
        radius = max(3, radius)
    elif dark:
        gray = _gray_overlay(rgb, sample)
        if gray is None:
            source = _dark_chroma(rgb, hsv)
            if source is None:
                return None
            evidence = source
            radius = max(2, round(min(h, w) / 150))
        else:
            source, evidence, midtone = gray
    else:
        light = _light_overlay(rgb, hsv)
        if light is None:
            return None
        evidence, inverted = light
        # Remove stray labels before closing narrow streets crossing the fill.
        source = cv2.morphologyEx(evidence, cv2.MORPH_OPEN, np.ones((2 * radius + 1,) * 2, np.uint8))
        radius = max(5 if inverted else 3, radius)

    closed = cv2.morphologyEx(source, cv2.MORPH_CLOSE, np.ones((2 * radius + 1,) * 2, np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    if not contours or cv2.contourArea(contours[0]) < 0.04 * w * h:
        return None
    minimum = max(0.0005 * w * h, (0.025 if dark else 0.005) * cv2.contourArea(contours[0]))
    retained = [c for c in contours if cv2.contourArea(c) >= minimum]
    if inverted:
        # Brand chips on shaded maps are small, solid white rectangles.
        retained = [
            c for c in retained
            if cv2.contourArea(c) >= 0.05 * cv2.contourArea(contours[0])
            or cv2.contourArea(c) < 0.75 * np.prod(cv2.boundingRect(c)[2:])
        ]
    if not retained or len(retained) > 6:
        return None
    region = cv2.drawContours(np.zeros_like(source), retained, -1, 255, -1)
    area = cv2.countNonZero(region)
    if not 0.05 * w * h < area < 0.75 * w * h:
        return None
    if any(np.count_nonzero(edge) > 0.1 * len(edge) for edge in (region[0], region[-1], region[:, 0], region[:, -1])):
        return None
    # Wide area charts have a horizontal baseline and a completely flat
    # interior. Check for actual map detail before treating one as a fill.
    x, y, width, height = cv2.boundingRect(retained[0])
    if width > 0.75 * w and height > 0.2 * h:
        base = region[y + height - max(5, height // 20):y + height, x:x + width]
        if np.count_nonzero(base.any(axis=0)) > 0.94 * width:
            inside = cv2.erode(region, np.ones((17, 17), np.uint8))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            detail = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            if cv2.countNonZero(inside & (detail > 10).astype(np.uint8)) < 0.001 * cv2.countNonZero(inside):
                return None
    support = cv2.countNonZero(region & evidence)
    if dark and midtone is None:
        # A partially connected fill can split at narrow streets. Leave
        # that ambiguous middle ground to the model.
        if 0.50 * area < support < 0.90 * area:
            return None
        # Sparse strokes must actually follow the recovered perimeter.
        edge = region ^ cv2.erode(region, np.ones((3, 3), np.uint8))
        nearby = cv2.dilate(evidence, np.ones((2 * max(2, radius // 2) + 1,) * 2, np.uint8))
        if support < 0.93 * cv2.countNonZero(evidence) or cv2.countNonZero(edge & nearby) < 0.80 * cv2.countNonZero(edge):
            return None
    elif support < 0.84 * area or support < 0.68 * cv2.countNonZero(evidence):
        return None
    if midtone is not None:
        # A crossing label or bright second polygon can close a much
        # larger loop than the actual fill. Check the whole interior.
        if support < 0.95 * area or cv2.countNonZero(region & midtone) < 0.28 * area:
            return None
        region = cv2.erode(region, np.ones((3, 3), np.uint8))
    elif inverted:
        # A fixed white threshold can split a shaded cutout where the
        # basemap darkens. Only expand it if the locally calibrated fill
        # also explains almost all of the original bright region.
        dim = cv2.inRange(hsv, (0, 0, 180), (179, 16, 231))
        if cv2.countNonZero(dim) > .05 * dim.size:
            zone = _clear_zone(rgb, hsv)
            if (zone is not None and np.count_nonzero(zone) > 1.10 * area
                    and np.count_nonzero(zone & (region > 0)) > .90 * area):
                return zone
    elif not dark:
        # Closing gaps must not silently absorb whole unshaded blocks.
        # A single stroke width also cannot describe disconnected fills.
        if support < 0.95 * area or len(retained) != 1:
            return None
        region = _center_stroke(rgb, region)
    return region.astype(bool)


def _shaded_phone_zone(rgb, sample):
    """Recover a faint tint when compression breaks a thin boundary.

    Black controls below a dark map can dominate the palette. Estimate the
    colorful end of the distribution on the visible basemap alone.
    """
    h, w = rgb.shape[:2]
    if h < 1.5 * w:
        return None
    hue, sat, value = cv2.split(sample)
    if np.mean(value[-len(value) // 6:] < 52) < 0.70:
        return None
    ground = (value >= 56) & (value <= 165)
    if np.mean(ground) < 0.40:
        return None
    chroma = (sat.astype(np.uint16) * value) // 255
    typical, rich = np.quantile(chroma[ground], [0.4, 0.87])
    if not (8 <= typical <= 36 and typical + 12 < rich < 78):
        return None
    vivid = ground & (chroma >= rich)
    center = _single_hue(hue[vivid])
    if center is None:
        return None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    r, g, b = cv2.split(rgb)
    spread = cv2.subtract(cv2.max(cv2.max(r, g), b), cv2.min(cv2.min(r, g), b))
    evidence = _hue_band(hsv, center, 7, 36, 45)
    evidence[spread < (rich + typical) / 2] = 0
    opened = cv2.morphologyEx(evidence, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    radius = max(2, round(w / 110))
    fill = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((2 * radius + 1,) * 2, np.uint8))
    contours, _ = cv2.findContours(fill, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    zone = max(contours, key=cv2.contourArea)
    x, y, width, height = cv2.boundingRect(zone)
    area = cv2.contourArea(zone)
    if not 0.07 < area / (w * h) < 0.43 or area > 0.93 * width * height:
        return None
    if y < h * 0.05 or y + height > h * 0.85 or width < 0.35 * w:
        return None
    region = cv2.drawContours(np.zeros_like(evidence), [zone], 0, 255, -1)
    support = cv2.countNonZero(region & evidence)
    if support < 0.80 * cv2.countNonZero(region) or support < 0.84 * cv2.countNonZero(evidence):
        return None
    return _textured_fill(rgb, region)


def _clear_zone(rgb, sample):
    """Recover a pale cutout even when surrounding streets are brighter than the fill."""
    hue, saturation, value = cv2.split(sample)
    # The tint persists across roads while their brightness can vary sharply.
    # Require a consistent hue on the surroundings and a separate neutral mode.
    tinted = (saturation >= 24) & (saturation <= 85) & (value >= 145)
    if not 0.32 < tinted.mean() < 0.88 or np.mean(saturation > 90) > 0.025:
        return None
    if _single_hue(hue[tinted]) is None:
        return None
    # Ignore the first few pixels of a card, where JPEG blends the
    # surrounding interface into the tint.
    inset = max(2, round(min(tinted.shape) * .03))
    for rim in (tinted, tinted[inset:-inset, inset:-inset]):
        sides = rim[:6], rim[-6:], rim[:, :6], rim[:, -6:]
        if all(side.mean() >= .50 for side in sides):
            break
    else:
        return None
    pale = (saturation <= 16) & (value >= 180)
    if not 0.08 < pale.mean() < 0.64:
        return None
    background = np.median(saturation[tinted])
    foreground = np.median(saturation[pale])
    if background - foreground < 22:
        return None
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    level = int(np.median(value[pale]))
    # Try the half-tint point first. If highlight clipping connects
    # streets to the frame, require a stronger neutral interior.
    for fraction, margin in ((.50, 30), (.34, 22)):
        cutoff = int(foreground + fraction * (background - foreground))
        evidence = cv2.inRange(image, (0, 0, level - margin), (179, cutoff, 255))
        zone = _clear_interior(rgb, evidence)
        if zone is not None:
            return zone
    return None


def _clear_interior(rgb, evidence):
    # A white corner card can be separated from the zone by less than one
    # street width. Strip its continuous runs before closing narrow gaps.
    vertical = np.minimum.accumulate(evidence, axis=0) | np.minimum.accumulate(evidence[::-1], axis=0)[::-1]
    horizontal = np.minimum.accumulate(evidence, axis=1) | np.minimum.accumulate(evidence[:, ::-1], axis=1)[:, ::-1]
    evidence[(vertical & horizontal) > 0] = 0
    radius = max(3, round(min(rgb.shape[:2]) / 110))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    # Bridge lettering before removing isolated specks. Eroding first
    # can cut off an entire corner where a label crosses the perimeter.
    clean = cv2.morphologyEx(evidence, cv2.MORPH_CLOSE, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    main = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(main)
    height, width = evidence.shape
    area = cv2.contourArea(main)
    if min(x, y, width - x - w, height - y - h) <= 0 or not 0.07 * evidence.size < area < 0.93 * w * h:
        return None
    region = cv2.drawContours(np.zeros_like(evidence), [main], -1, 255, -1)
    support = cv2.countNonZero(evidence & region)
    if support < 0.95 * cv2.countNonZero(region) or support < 0.78 * cv2.countNonZero(evidence):
        return None
    return _textured_fill(rgb, region, min_gradient=7)


def contrast_overlay(rgb: np.ndarray) -> np.ndarray | None:
    """Isolate a dominant fill on a white sheet or a tinted dark basemap.

    Colorful headers can out-saturate a printed service zone. On a dark
    basemap, water can be as bright as the zone but have much less chroma.
    Estimate the ink from a thumbnail and verify its extent at full size.
    """
    h, w = rgb.shape[:2]
    if min(h, w) < 192 or w > 2.3 * h or h > 2.85 * w:
        return None
    step = max(1, max(w, h) // 320)
    sample = cv2.cvtColor(rgb[::step, ::step], cv2.COLOR_RGB2HSV)
    hue, sat, value = cv2.split(sample)
    if h > 1.5 * w and np.mean(value < 125) > 0.65:
        phone = _shaded_phone_zone(rgb, sample)
        if phone is not None:
            return phone
    if h > 2.3 * w:
        return None
    if np.mean((sat >= 24) & (value >= 145)) > 0.32:
        zone = _clear_zone(rgb, sample)
        if zone is not None:
            return zone
    paper = np.mean((value >= 248) & (sat < 12)) > 0.40
    levels = None
    if not paper and np.mean((value >= 180) & (sat < 12)) > 0.45:
        # Scans and dimmed screenshots often have off-white paper and
        # raised black levels. Require a broad, nearly constant page color.
        neutral = np.bincount(value[sat < 12], minlength=256)
        white = int(neutral.argmax())
        if 180 <= white < 248 and neutral[white] > 0.40 * value.size:
            black = int(np.percentile(rgb[::step, ::step].min(axis=2), 0.05))
            if white - black >= 110 and np.mean(value > white + 8) < 0.02:
                levels = np.clip((np.arange(256) - black) * 255 / (white - black), 0, 255).astype(np.uint8)
                sample = cv2.cvtColor(cv2.LUT(rgb[::step, ::step], levels), cv2.COLOR_RGB2HSV)
                hue, sat, value = cv2.split(sample)
                paper = True
    if paper:
        vivid = (sat >= 63) & (value >= 183)
        minimum = 0.064
    elif np.mean(value < 117) > 0.64 and np.mean(sat > 28) > 0.52:
        vivid = (sat >= 75) & (value >= 118) & (sat.astype(np.uint16) * value > 11000)
        minimum = 0.008
    else:
        return None
    population = np.count_nonzero(vivid)
    if population < minimum * hue.size:
        return None
    peak = int(np.bincount(hue[vivid]).argmax())
    distance = np.abs(hue.astype(np.int16) - peak)
    target = (np.minimum(distance, 180 - distance) < 8) & vivid
    pixels = np.count_nonzero(target)
    if not minimum * hue.size < pixels < 0.52 * hue.size:
        return None
    # A white sheet needs a second ink (e.g. the legend or page header).
    # Single-color maps are handled by the existing hue or model paths.
    if paper:
        accent = (np.minimum(distance, 180 - distance) >= 15) & (sat >= 72) & (value >= 100)
        if np.mean(accent) < 0.02:
            return None
        solid = cv2.erode(accent.astype(np.uint8), np.ones((5, 5), np.uint8))
        if cv2.countNonZero(solid) < 0.005 * solid.size:
            return None
    else:
        # Reserve this path for a muted fill close in hue to the dark
        # ground. Strongly contrasting overlays often have a separate rim
        # or multiple zones that benefit from model inference.
        # Without a substantial second background shade there is no
        # shoreline ambiguity. Preserve the model's usual edge placement.
        if np.mean((sat < 88) & (value > 84) & (value < 118)) < 0.08:
            return None
        ground = hue[(sat > 28) & (value < 115)]
        if not ground.size:
            return None
        offset = abs(int(np.bincount(ground).argmax()) - peak)
        if not 5 <= min(offset, 180 - offset) <= 24:
            return None
    if pixels < (0.58 if paper else 0.85) * population:
        return None

    saturation = int(np.median(sat[target]))
    brightness = int(np.median(value[target]))
    if paper:
        if brightness < 217 or saturation < 65:
            return None
        # Project onto the dominant ink direction, perpendicular to
        # neutral gray. White paper, black print and gray roads contribute
        # zero even if they change the brightness of the underlying fill.
        ink = cv2.cvtColor(np.uint8([[[peak, 255, 255]]]), cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)
        ink -= ink.mean()
        ink *= 255 / (ink @ ink)
        if levels is not None:
            rgb = cv2.LUT(rgb, levels)
        response = cv2.transform(rgb, ink[None])
        evidence = cv2.inRange(response, .38 * saturation * brightness / 255, 255)
        radius = max(2, round(min(h, w) / 140))
    else:
        if not 121 <= brightness <= 180 or saturation > 160:
            return None
        min_sat, min_value = max(55, saturation - 48), max(90, brightness - 50)

        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        evidence = _hue_band(image, peak, 9, min_sat, min_value)
        radius = max(2, round(min(h, w) / 220))
    opened = cv2.morphologyEx(evidence, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((2 * radius + 1,) * 2, np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    x, y, width, height = cv2.boundingRect(largest)
    if area < minimum * w * h * 0.85 or area > 0.94 * width * height:
        return None
    if min(x, y, w - x - width, h - y - height) <= 0:
        return None
    if area < 0.05 * h * w and (
        abs(x + width / 2 - w / 2) > 0.16 * w or abs(y + height / 2 - h / 2) > 0.16 * h
    ):
        return None
    # Preserve detached zones while excluding small rectangular legend swatches.
    retained = [c for c in contours if cv2.contourArea(c) > .035 * area or (
        paper and .005 * area < cv2.contourArea(c) < .87 * np.prod(cv2.boundingRect(c)[2:])
    )]
    if len(retained) > 4:
        return None
    region = cv2.drawContours(np.zeros_like(evidence), retained, -1, 255, -1)
    # Check for both hollow regions and substantial unexplained ink.
    support = cv2.countNonZero(region & evidence)
    if support < 0.79 * cv2.countNonZero(region) or support < 0.86 * cv2.countNonZero(evidence):
        return None
    return _textured_fill(rgb, region)


def _textured_fill(rgb, region, *, min_gradient=12):
    # A line, plot or solid-colored badge can also be contiguous.
    # Probe away from the outline for streets crossing the interior.
    interior = cv2.erode(region, np.ones((11, 11), np.uint8))
    inner_area = cv2.countNonZero(interior)
    if inner_area < 0.35 * cv2.countNonZero(region):
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    detail = cv2.threshold(gradient, min_gradient, 255, cv2.THRESH_BINARY)[1]
    if cv2.countNonZero(interior & detail) < 0.045 * inner_area:
        return None
    return region.astype(bool)
