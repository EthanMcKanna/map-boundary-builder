"""Recover areas from continuous map inks, independently of route strokes."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from .overlay import _textured_fill

_Style = Literal["gradient", "neutral", "print", "muted", "translucent"]


def _disk(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def _regions(rgb, evidence, radius, style: _Style):
    """Bridge interrupted streets, keeping sizeable voids and nested islands."""
    translucent = style == "translucent"
    opening = 9 if translucent else 3
    if translucent:
        red, _, blue, _ = cv2.mean(rgb, mask=evidence)
        if blue > red:
            opening = 3

    source = cv2.morphologyEx(
        evidence, cv2.MORPH_OPEN, np.ones((opening, opening), np.uint8)
    )
    kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
    padded = cv2.copyMakeBorder(
        source, radius, radius, radius, radius, cv2.BORDER_CONSTANT
    )
    joined = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, kernel)[
        radius:-radius, radius:-radius
    ]
    if style == "gradient":
        # White station labels and route shields often sit directly on a
        # road. Bridge spans supported from opposite sides along either axis.
        span = radius * 4
        vertical = cv2.morphologyEx(
            joined, cv2.MORPH_CLOSE, np.ones((span * 2 + 1, 1), np.uint8),
            borderType=cv2.BORDER_CONSTANT, borderValue=0,
        )
        horizontal = cv2.morphologyEx(
            joined, cv2.MORPH_CLOSE, np.ones((1, span * 2 + 1), np.uint8),
            borderType=cv2.BORDER_CONSTANT, borderValue=0,
        )
        white = cv2.inRange(rgb, (251,) * 3, (255,) * 3)
        content = cv2.blur(white, (span, span))
        letters = cv2.inRange(rgb, (0,) * 3, (100,) * 3)
        labels_mask = cv2.dilate(letters, np.ones((span, span), np.uint8))
        vertical &= labels_mask
        horizontal &= labels_mask
        joined |= (
            (vertical | horizontal)
            & cv2.inRange(content, 5, 220)
            & cv2.dilate(joined, np.ones((span, span), np.uint8))
        )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    areas = stats[:, 4]
    if n < 2 or areas[1:].max() < 0.035 * source.size:
        return None
    large = areas[1:].max()
    # Reject small isolated route fragments and legend squares. A compact
    # island wholly inside a larger outline may be considerably smaller.
    widths, heights = stats[:, 2], stats[:, 3]
    keep = areas > 0.006 * large
    keep[0] = False
    if not translucent:
        keep &= (areas > 0.025 * large) | (
            (np.minimum(widths, heights) > 0.027 * min(joined.shape))
            & ((areas < 0.86 * widths * heights) | (areas > 0.011 * large))
        )
    if style == "gradient":
        # A smaller satellite in the same faint wash can be valid. Keep
        # compact, irregular patches away from the mainland. A small chip
        # just off the rim is often a fragment behind a shield or road.
        mainland = keep & (areas > 0.02 * large)
        satellites = (
            keep & ~mainland
            & (np.minimum(widths, heights) > 0.55 * np.maximum(widths, heights))
            & (areas > 0.31 * widths * heights)
        )
        if satellites.any():
            zone = mainland[labels].astype(np.uint8)
            near = cv2.dilate(zone, np.ones((radius * 10 + 1,) * 2, np.uint8))
            satellites[np.bincount(labels[near > 0], minlength=n) > 0] = False
        keep = mainland | satellites
    elif style == "muted":
        keep &= areas > 0.02 * large
    if keep.sum() > 12:
        return None
    if translucent and keep.sum() > 1:
        # A clipped road can be wide enough to survive the opening and
        # trip the frame check. Compare detached edge pieces against the
        # main zone before rejecting a map with otherwise clear holes.
        x, y = stats[:, :2].T
        edge = (x == 0) | (y == 0) | (x + widths == joined.shape[1]) | (y + heights == joined.shape[0])
        fragments = np.flatnonzero(keep & edge & (areas < .10 * large))
        if fragments.size:
            step = max(1, min(joined.shape) // 160)
            patch = rgb[::step, ::step]
            ids = labels[::step, ::step]
            ink = np.median(patch[ids == 1 + np.argmax(areas[1:])], axis=0)
            tolerance = max(16, .16 * np.ptp(ink))
            for i in fragments:
                pixels = patch[ids == i]
                if len(pixels) and np.max(np.abs(np.median(pixels, axis=0) - ink)) > tolerance:
                    keep[i] = False
    zone = keep[labels].astype(np.uint8)
    if style == "print" and keep.sum() > 1:
        # A station symbol can split a thin arm from a colored zone.
        # Reconnect only through visible ink within reach of both pieces.
        smaller = keep & (areas < large)
        other = smaller[labels].astype(np.uint8)
        window = np.ones((radius * 4 + 1,) * 2, np.uint8)
        gap = cv2.dilate(zone ^ other, window) & cv2.dilate(other, window)
        if cv2.countNonZero(gap):
            symbols = cv2.inRange(rgb, (0,) * 3, (230,) * 3)
            bridge = cv2.morphologyEx(zone, cv2.MORPH_CLOSE, window)
            zone |= cv2.dilate(gap, window) & bridge & cv2.dilate(symbols, _disk(1))
    if translucent:
        compact = (np.minimum(widths, heights) > 0.53 * np.maximum(widths, heights)) & (
            areas > 0.5 * widths * heights
        )
        tiny = compact & ~keep & (areas > 0.00020 * source.size)
        tiny[0] = False
        # A junction in the same hue as a warm fill can survive the
        # opening. Require ink wider than the road on both axes.
        if opening > 3:
            tiny &= np.minimum(widths, heights) > opening + 2
        if tiny.any():
            outer = cv2.findContours(zone, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
                0
            ]
            shell = cv2.drawContours(np.zeros_like(zone), outer, -1, 1, -1)
            # Restore the stroke around an island without expanding the mainland.
            islands = shell & tiny[labels].astype(np.uint8)
            zone |= cv2.dilate(islands, _disk(1))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    rim = cv2.subtract(cv2.dilate(zone, _disk(2)), zone)
    border_value = cv2.mean(gray, mask=rim)[0]
    if border_value < 160:
        zone = cv2.dilate(zone, _disk(3))
    elif style == "muted" or border_value < 205:
        zone = cv2.dilate(zone, _disk(1))
    if style == "muted":
        zone = cv2.dilate(zone, _disk(1))
    if style == "gradient":
        # Lanes and their white casing interrupt the tint: extend across
        # nearby, saturated linework only within half a road corridor.
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        route = cv2.inRange(hsv, (0, 88, 70), (179, 255, 255))
        nearby = cv2.dilate(route, np.ones((radius // 2 | 1,) * 2, np.uint8))
        zone |= (
            cv2.dilate(zone, np.ones((radius * 2 + 1,) * 2, np.uint8))
            & nearby
            & cv2.inRange(cv2.blur(zone * 255, (span * 2 + 1,) * 2), 72, 255)
        )
        zone = cv2.morphologyEx(zone, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return zone


def _refine_muted(rgb, zone, evidence, radius):
    """Separate the tint from gray ground and overprinted features.

    Estimate a flat background mode. Only peel material that matches the
    background. Darker streets, captions and white lines are occluders.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    mode = 160 + int(hist[160:235].argmax())
    if hist[mode] < 0.035 * zone.size:
        return zone
    ground = cv2.inRange(rgb, (mode - 14,) * 3, (mode + 14,) * 3)
    kernel = np.ones((3, 3), np.uint8)
    size = (radius * 2 + 1,) * 2
    ink = cv2.blur(cv2.morphologyEx(evidence, cv2.MORPH_OPEN, kernel), size)
    clear = cv2.blur(cv2.morphologyEx(ground, cv2.MORPH_OPEN, kernel), size)
    contact = cv2.blur(zone * 255, size)
    zone[(ink >= clear) & (ink > 22) & (contact > 20)] = 1
    zone[ground > 0] = 0
    zone = cv2.medianBlur(zone, 5)

    # In some print styles parks replace the tint right up to the edge.
    # Only admit small patches supported by a substantial part of the zone,
    # and never treat a green service area as an overprinted park.
    red, green, blue, _ = cv2.mean(rgb, mask=evidence)
    if blue > green > red:
        parks = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (25, 40, 120), (82, 175, 249))
        parks = cv2.morphologyEx(parks, cv2.MORPH_CLOSE, _disk(3))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(parks)
        if n > 1:
            near = cv2.dilate(zone, _disk(radius))
            counts = np.bincount(labels[near > 0], minlength=n)
            area = stats[:, cv2.CC_STAT_AREA]
            keep = (counts > 0.35 * area) & (area > 0.0004 * zone.size) & (area < 0.04 * zone.size)
            keep[0] = False
            zone |= keep[labels].astype(np.uint8)
    return cv2.morphologyEx(zone, cv2.MORPH_CLOSE, _disk(3))


def _clear_inlets(rgb, zone):
    """Undo bridges across blue inlets that continue into exterior water."""
    r, _, b = cv2.split(rgb)
    water = cv2.inRange(rgb, (180, 210, 225), (245, 255, 255)) & cv2.inRange(
        cv2.subtract(b, r), 8, 65
    )
    if cv2.countNonZero(water) <= 0.008 * zone.size:
        return
    water = cv2.morphologyEx(water, cv2.MORPH_OPEN, _disk(3))
    water = cv2.morphologyEx(water, cv2.MORPH_CLOSE, _disk(5))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(water)
    hits = np.bincount(labels[zone > 0], minlength=n)
    inlet = (hits > 0.005 * cv2.countNonZero(zone)) & (hits < 0.84 * stats[:, cv2.CC_STAT_AREA])
    inlet[0] = False
    zone[inlet[labels]] = 0


def _clear_gaps(rgb, zone, style: _Style, night):
    """Fill lettering and swatches. Only keep gaps that expose the base map."""
    contours, tree = cv2.findContours(zone, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0
    children = np.flatnonzero(tree[0, :, 3] >= 0)
    if not children.size:
        return 0
    translucent = style == "translucent"
    level = 226 if style in {"translucent", "muted"} else 249
    if style == "gradient":
        level = 251
    if night:
        level = 205
    ground = cv2.inRange(rgb, (level,) * 3, (255,) * 3)
    # Small breaks in a gradient are often tile seams or a white
    # station label. Revisit significant occluded cells separately.
    minimum = max(100, (0.004 if style == "gradient" else 0.00042) * zone.size)
    holes = 0
    for i in children:
        c = contours[i]
        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        if area >= minimum and min(w, h) >= (0.016 if translucent else 0.044) * min(
            zone.shape
        ):
            patch = ground[y : y + h, x : x + w]
            inside = cv2.drawContours(
                np.zeros_like(patch), [c], -1, 1, -1, offset=(-x, -y)
            )
            inside = cv2.erode(
                inside, _disk(3), borderType=cv2.BORDER_CONSTANT, borderValue=0
            )
            ratio = cv2.countNonZero(inside & patch) / max(1, cv2.countNonZero(inside))
            required = 0.10 if translucent else 0.59
            # Small rectangular light panels with lettering are commonly
            # station labels. A plain cutout still passes this test.
            if not translucent and area > 0.62 * w * h and area < 0.015 * zone.size:
                required = 0.94
            if ratio > required:
                holes += 1
                continue
        cv2.drawContours(zone, [c], 0, 1, -1)
    return holes


def _restore_occluded_gaps(rgb, zone):
    """Trace clear cells interrupted by a colored line along their edge.

    A near-white printed wash can vanish completely below a route or a
    station box. Require clear ground surrounded by the zone and a nearby
    line accounting for the interruption. Do not infer a gap from a body of
    water, station label or open bay alone.
    """
    short = min(zone.shape)
    route = cv2.inRange(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (0, 53, 80), (179, 255, 255)
    )
    r, _, b = cv2.split(rgb)
    water = cv2.inRange(rgb, (185, 209, 230), (245, 255, 255)) & cv2.inRange(
        cv2.subtract(b, r), 6, 80
    )
    paper = cv2.inRange(rgb, (251,) * 3, (255,) * 3)
    for ground in (paper, water):
        contours = cv2.findContours(ground, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if min(w, h) < short * 0.05 or max(w, h) > 0.38 * short:
                continue
            area = cv2.contourArea(c)
            if (
                area < 0.003 * zone.size
                or not 0.45 * w * h < area < 0.92 * w * h
                or w > 1.8 * h
            ):
                continue
            pad = max(8, round(0.26 * max(w, h)))
            if min(x, y, zone.shape[1] - x - w, zone.shape[0] - y - h) < pad:
                continue
            window = np.s_[y - pad : y + h + pad, x - pad : x + w + pad]
            patch = zone[window]
            cell = cv2.drawContours(
                np.zeros_like(patch), [c], 0, 1, -1, offset=(pad - x, pad - y)
            )
            cell = cv2.morphologyEx(cell, cv2.MORPH_CLOSE, _disk(max(3, pad // 4)))
            if ground is water and area < 0.01 * zone.size:
                continue
            if cv2.mean(ground[window], mask=cell)[0] < 176:
                continue
            margin = max(1, pad // 8)
            gap = cv2.dilate(cell, _disk(margin))
            rim = cv2.dilate(cell, _disk(pad // 2)) - cv2.dilate(cell, _disk(pad // 4))
            near = cv2.dilate(route[window], np.ones((2 * pad + 1,) * 2, np.uint8))
            length = cv2.countNonZero(rim)
            if (
                not length
                or cv2.countNonZero(patch & rim) < 0.45 * length
                or cv2.countNonZero(near & rim) < 0.12 * length
                or cv2.countNonZero((patch | near) & rim) < 0.83 * length
            ):
                continue
            patch |= cv2.dilate(gap, _disk(margin + 1))
            patch[gap > 0] = 0


def _pale_wash(rgb, sample):
    # A printed gradient may be just a few RGB levels away from the white
    # paper. Separate its warm/cool direction from neutral streets and water.
    r, g, b = cv2.split(sample)
    warm = (
        (r >= 226)
        & (r < 254)
        & (b >= 210)
        & (g >= 217)
        & (r > g)
        & (cv2.subtract(r, b) >= 3)
        & (cv2.subtract(r, b) < 24)
    )
    if warm.mean() < 0.033:
        return None
    r, g, b = cv2.split(rgb)
    diff = cv2.subtract(r, b)
    return (
        cv2.inRange(rgb, (224, 208, 192), (255, 251, 251))
        & cv2.inRange(diff, 2, 52)
        & cv2.compare(r, g, cv2.CMP_GT)
        & ((r >= 236) | (diff >= 7)).astype(np.uint8) * 255
    )


def _dominant_ink(sample):
    flat = sample.reshape(-1, 3)
    # Quantize only the thumbnail. Ignore white margins and dark UI chrome.
    bins = (flat.astype(np.int32) // 8) @ np.array([1024, 32, 1], np.int32)
    palette = np.bincount(bins, minlength=32768)
    candidates = np.flatnonzero(palette >= 0.018 * len(flat))
    for i in candidates[palette[candidates].argsort()[::-1][:8]]:
        # Even the furthest colors in these bins cannot reach a 27-level
        # channel separation. Skip costly medians of paper and gray streets.
        channels = (i >> 10, (i >> 5) & 31, i & 31)
        if max(channels) - min(channels) < 3:
            continue
        color = np.median(flat[bins == i], axis=0).astype(int)
        if max(color) < 145 or min(color) >= 250:
            continue
        if max(color) - min(color) >= 27:
            return color
    return None


def printed_zone(rgb: np.ndarray) -> np.ndarray | None:
    """Detect a single textured fill on a neutral sheet or basemap."""
    h, w = rgb.shape[:2]
    short = min(h, w)
    if short < 192 or max(h, w) > 2.8 * short:
        return None
    stride = max(1, max(h, w) // 270)
    sample = np.ascontiguousarray(rgb[::stride, ::stride])
    # Negating a dark map preserves chroma distances. Only admit the
    # result if we can verify actual cutouts, never an inverted UI panel.
    r, g, b = cv2.split(sample)
    low = cv2.min(cv2.min(r, g), b)
    high = cv2.max(cv2.max(r, g), b)
    center = high[len(high) // 4 : 3 * len(high) // 4]
    night = (center < 58).mean() > 0.12 and (low > 250).mean() < 0.015
    if night:
        sample = cv2.bitwise_not(sample)
        rgb = cv2.bitwise_not(rgb)
        low, high = cv2.bitwise_not(high), cv2.bitwise_not(low)
    neutral = high - low <= 9
    white = np.mean(low >= 251)
    if 0.006 < np.mean(high < 110) < 0.34 and white < 0.10:
        enclosed = _enclosed_wash(rgb)
        if enclosed is not None:
            return enclosed
    if np.mean(neutral & (low >= 190)) < 0.10:
        return None
    paper = not night and white > 0.08
    light = night or np.mean(low >= 232) > 0.235
    if not paper and not light and white < 0.008:
        return None
    proposal = _ink_mask(rgb, sample, short, low, neutral, white, paper, light)
    if proposal is None:
        return None
    evidence, radius, style = proposal
    if style == "gradient":
        # Exclude substantial dark letterboxing from the estimate of
        # typical street width. The original pixel frame is preserved.
        sheet = high > 110
        height = np.count_nonzero(sheet.mean(axis=1) > 0.55) * stride
        width = np.count_nonzero(sheet.mean(axis=0) > 0.55) * stride
        if 0.35 * short < min(height, width) < 0.8 * short:
            radius = max(6, round((2 * min(height, width) + short) / 180))
    zone = _regions(rgb, evidence, radius, style)
    if zone is None:
        return None
    if style == "muted":
        zone = _refine_muted(rgb, zone, evidence, radius)
    elif style == "gradient":
        _clear_inlets(rgb, zone)
    holes = _clear_gaps(rgb, zone, style, night)
    if style == "gradient":
        _restore_occluded_gaps(rgb, zone)
    if (night or style == "translucent") and not holes:
        return None
    if style == "print" and holes:
        # Remove hairline bridges that seal narrow mouths into false holes.
        zone = cv2.morphologyEx(zone, cv2.MORPH_OPEN, _disk(2))
    area = cv2.countNonZero(zone)
    if not 0.05 * zone.size < area < 0.77 * zone.size or holes > 20:
        return None
    if any(edge.mean() > 0.25 for edge in (zone[0], zone[-1], zone[:, 0], zone[:, -1])):
        return None
    support = cv2.countNonZero(evidence & zone)
    if support < (
        0.26 if style == "gradient" else 0.51
    ) * area or support < 0.63 * cv2.countNonZero(evidence):
        return None
    _, _, width, height = cv2.boundingRect(zone)
    if area > 0.955 * width * height:
        return None
    if style == "translucent":
        zone = cv2.morphologyEx(zone, cv2.MORPH_OPEN, _disk(3))
        # A road can intersect a narrow arm and detach a residual spur.
        # Reject only small fragments outside every retained shell.
        outlines = cv2.findContours(zone, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in outlines:
            fragment_area = cv2.contourArea(c)
            if fragment_area >= 0.012 * area:
                continue
            x, y, width, height = cv2.boundingRect(c)
            at_edge = min(x, y, w - x - width, h - y - height) <= 0
            narrow = min(width, height) < 0.4 * max(width, height)
            if at_edge and not narrow:
                # A diagonal road can have a nearly square bounding box.
                # Measure its width along the road's own axes.
                sides = cv2.minAreaRect(c)[1]
                narrow = min(sides) < 0.4 * max(sides)
            if fragment_area < 0.004 * area or (at_edge and narrow):
                cv2.drawContours(zone, [c], 0, 0, -1)
    return _textured_fill(rgb, zone * 255, min_gradient=7 if holes else 12)


def _ink_mask(
    rgb, sample, short, low, neutral, white, paper, light
) -> tuple[np.ndarray, int, _Style] | None:
    if paper and np.mean(neutral) > 0.70:
        gradient = _pale_wash(rgb, sample)
        if gradient is not None:
            return gradient, max(6, round(short / 60)), "gradient"
    color = _dominant_ink(sample)
    if color is None:
        if not paper or white < 0.135 or np.mean(neutral) < 0.68:
            return None
        # Neutral fills require a distinct, repeatable second paper tone.
        gray = (sample.max(axis=2) - low < 18) & (low >= 219) & (low <= 243)
        if np.mean(gray) < 0.09:
            return None
        peak = int(np.bincount(low[gray]).argmax())
        core = gray & (cv2.absdiff(low, peak) <= 3)
        if np.mean(core) < 0.065:
            return None
        color = np.median(sample[core], axis=0).astype(int)
        mask = cv2.inRange(
            rgb,
            tuple(map(int, color - 12)),
            tuple(map(int, np.minimum(color + 8, [248, 255, 255]))),
        )
        return mask, max(6, round(short / 42)), "neutral"

    delta = int(np.ptp(color))
    if paper and (delta < 65 or max(color) < 215):
        return None
    if not paper and not light and max(color) < 234:
        return None
    tol = max(22, round(delta * 0.47))
    upper = tuple(map(int, color + tol))
    evidence = cv2.inRange(rgb, tuple(map(int, color - tol)), upper)
    if paper:
        # Preserve the tint under gray roads, especially after subsampling.
        hi, lo = int(color.argmax()), int(color.argmin())
        channels = cv2.split(rgb)
        tint = cv2.subtract(channels[hi], channels[lo])
        evidence |= cv2.inRange(tint, 0.36 * delta, 1.2 * delta) & cv2.inRange(
            rgb, tuple(map(int, color - tol - 40)), upper
        )
        return evidence, max(5, round(short / 81)), "print"
    if light:
        # Project away gray ramps, rejecting neutral streets.
        ink = color - color.mean()
        response = cv2.transform(
            rgb, (ink * (100 / (ink @ ink)))[None].astype(np.float32)
        )
        evidence = (evidence | cv2.inRange(response, 68, 134)) & cv2.inRange(
            response, 45, 148
        )
        # A warm road can be almost the same hue as the wash; opening
        # removes narrow roads. With a contrasting hue it instead cuts
        # across the fill, so bridge the interruption before opening.
        if ink[2] > 0:
            evidence = cv2.morphologyEx(evidence, cv2.MORPH_CLOSE, _disk(4))
        elif ink[0] > 0:
            # A road in the same hue as the fill can overshoot its
            # chroma range. Recover it only next to a stable patch of ink.
            # Suppress isolated JPEG artifacts before estimating that patch.
            evidence = cv2.medianBlur(evidence, 3)
            core = cv2.morphologyEx(evidence, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            near = cv2.dilate(core, np.ones((11, 11), np.uint8))
            evidence |= near & cv2.inRange(response, 135, 255)
        return evidence, max(4, round(short / 103)), "translucent"
    return evidence, max(5, round(short / 72)), "muted"


def _enclosed_wash(rgb):
    """Use ink as a barrier where a textured street map breaks up the fill."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (gray > 107).astype(np.uint8), connectivity=4
    )
    h, w = gray.shape
    x, y, width, height, area = stats.T
    large = np.flatnonzero(
        (area > 0.085 * gray.size)
        & (area < 0.72 * gray.size)
        & (x > 0)
        & (y > 0)
        & (x + width < w)
        & (y + height < h)
    )
    if len(large) != 1:
        return None
    # The large cell must have a persistent color shift from the outside.
    stride = max(1, max(h, w) // 250)
    patch = rgb[::stride, ::stride]
    ids = labels[::stride, ::stride]
    outside = (area[ids] > 0.04 * gray.size) & (ids != large[0]) & (ids != 0)
    if outside.sum() < 0.1 * ids.size:
        return None
    base = np.median(patch[outside], axis=0)
    ink = np.median(patch[ids == large[0]], axis=0) - base
    ink -= ink.mean()
    if np.linalg.norm(ink) < 22:
        return None
    shift = (patch.astype(np.float32) - base) @ ink / (ink @ ink)
    if (
        np.mean(shift[ids == large[0]] > 0.48) < 0.64
        or np.mean(shift[outside] > 0.48) > 0.27
    ):
        return None
    # Test all cells, not just the largest. Thin passes can disappear
    # under the stroke, disconnecting genuine lobes and enclosed islands.
    inside = (x > 0) & (y > 0) & (x + width < w) & (y + height < h)
    minimum = max(32, gray.size * 0.00014)
    cells = inside & (area > minimum)
    cells[0] = False
    if not 2 <= cells.sum() <= 96:
        return None
    mass = np.bincount(ids.ravel(), minlength=n)
    votes = np.bincount(ids[shift > 0.46], minlength=n)
    painted = cells & (votes > 0.54 * mass)
    if not painted[large[0]]:
        return None
    # A small island may have most of its tint obscured by lettering.
    # Require both a surrounding clear cell and a solid patch of the
    # mainland's ink at native resolution before reinstating it.
    compact = (area > .50 * width * height) & (
        np.minimum(width, height) >= .60 * np.maximum(width, height)
    )
    uncertain = cells & ~painted & compact & (area < gray.size * .001) & (votes > .10 * mass)
    for i in np.flatnonzero(uncertain):
        pad = max(width[i], height[i]) // 2
        neighbors = labels[
            max(0, y[i] - pad):y[i] + height[i] + pad,
            max(0, x[i] - pad):x[i] + width[i] + pad,
        ]
        clear = cells[neighbors] & ~painted[neighbors] & (area[neighbors] > 3 * area[i])
        if np.mean(clear) < .40:
            continue
        crop = np.s_[y[i]:y[i] + height[i], x[i]:x[i] + width[i]]
        interior = labels[crop] == i
        # Ignore brightness but compare all chromatic components. A road
        # can project onto the fill direction while having a different hue.
        pigment = rgb[crop][interior] - base
        pigment -= pigment.mean(axis=1, keepdims=True)
        match = np.zeros(interior.shape, np.uint8)
        match[interior] = np.sum((pigment - ink) ** 2, axis=1) < .40**2 * (ink @ ink)
        if cv2.countNonZero(match) > .12 * area[i] and cv2.countNonZero(
            cv2.erode(match, _disk(1), borderValue=0)
        ):
            painted[i] = True
    # Dark labels are part of the surrounding cell. Use a local majority
    # of non-ink neighbors to place the boundary midway through the stroke.
    field = painted[labels].astype(np.uint8)
    clear = ((~painted & (area > minimum))[labels] & (labels != 0)).astype(np.uint8)
    size = max(7, round(min(w, h) / 74) | 1)

    def near(mask):
        return cv2.boxFilter(mask, cv2.CV_32F, (size, size), normalize=False)

    output = field | ((near(field) > near(clear)) & (clear == 0)).astype(np.uint8)
    # Majority voting biases very small enclosed islands inward. Return
    # their half of the rim without taking any pixels of the clear cell.
    small = painted & (area < gray.size * 0.001)
    if small.any():
        islands = small[labels].astype(np.uint8)
        output |= cv2.dilate(islands, _disk(max(2, size // 2))) & (clear == 0)
    rings, tree = cv2.findContours(output, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    count = 0
    for i, c in enumerate(rings):
        if tree[0, i, 3] < 0:
            continue
        if cv2.contourArea(c) > max(55, 0.00025 * gray.size):
            count += 1
        else:
            cv2.drawContours(output, rings, i, 1, -1)
    return output.astype(bool) if 0 < count <= 40 else None
