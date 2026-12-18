"""Infer a translucent overlay beneath labels, routes and location markers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import _boundary_native as native
import cv2
import numpy as np

CORNER_MODEL = Path(__file__).with_name("models") / "corners_v1.onnx"


def corner_endpoints(patches):
    """Measure both ends of a broken stroke in the coordinates of its two sides."""
    from .model_extract import load_onnx_session

    if not CORNER_MODEL.is_file():
        return None
    return load_onnx_session(CORNER_MODEL).run(None, {"corner": patches})[0]


@dataclass(frozen=True)
class Coating:
    mask: np.ndarray
    needs_rim: bool
    color: tuple[int, int, int]
    estimated_islands: int
    samples: tuple[np.ndarray, np.ndarray] | None = None

    def continuous_under(self, prior):
        """Check each enclosed gap in the stroke proposal against observed map colours."""
        if self.samples is None:
            return False
        paper, paint = self.samples
        h, w = prior.shape
        count, labels, stats, _ = cv2.connectedComponentsWithStats(1 - prior, connectivity=4)
        if count > 34:
            return False
        found = False
        for i in range(1, count):
            x, y, width, height, area = stats[i]
            if x == 0 or y == 0 or x + width == w or y + height == h:
                continue
            box = np.s_[y : y + height, x : x + width]
            gap = np.uint8(labels[box] == i)
            # Require direct evidence throughout the gap. A few tinted
            # roads crossing otherwise bare paper do not establish a fill.
            if (
                area < 16
                or cv2.mean(self.mask[box], gap)[0] < 0.98
                or cv2.mean(paint[box], gap)[0] < 0.55
                or cv2.mean(paper[box], gap)[0] > 0.02
            ):
                return False
            found = True
        return found


def _pigment_fragments(ink, depth, paint, paper, area):
    """Require evidence away from the enclosing stroke, on either side of the occlusion."""
    span = min(ink.shape)
    strong = ((ink == 2) & (depth > 0)).astype(np.uint8)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(strong)
    if n <= 1 or n > 1024:
        return None
    size = stats[:, cv2.CC_STAT_AREA]
    far = np.zeros(n, np.float32)
    np.maximum.at(far, ids, depth)
    keep = (far > 0.18 * span) & (size >= 3)
    keep[ids[depth < max(2, 0.074 * span)]] = False
    # The tint of parkland is often close to the colour of the
    # overlay. Veto complete fragments supported by outdoor samples,
    # including the less certain pixels around the park's edges.
    substrate = np.bincount(ids[paper != 0], minlength=n)
    keep &= substrate < 0.20 * size
    keep[0] = False
    if size[keep].sum() < max(6, 0.005 * area):
        return None
    # A very small trace can be useful opposite the visible arc, as
    # long as it is clearly separated from the outer stroke.
    largest = size[keep].max()
    keep &= (size >= 0.08 * largest) | ((size >= 0.05 * largest) & (far > 0.30 * span))
    selected = keep[ids].astype(np.uint8)
    ref = cv2.dilate(selected, np.ones((3, 3), np.uint8)) & (ink != 0)
    contour = cv2.convexHull(cv2.findNonZero(ref))
    _, _, w, h = cv2.boundingRect(contour)
    if cv2.contourArea(contour) < 0.055 * area or min(w, h) < 0.49 * max(w, h):
        # A thin arc can survive at one end of a label, and just a few
        # antialiased samples at the other. Look for small clusters of the
        # weaker tint, avoiding the rim and large background materials.
        weak = (depth > 0.18 * span) & (ink != 0)
        density = cv2.boxFilter(weak.astype(np.uint8), -1, (3, 3), normalize=False)
        extra = weak & (density >= 3)
        if np.count_nonzero(extra) < 0.24 * area:
            ref[extra] = 1
        # Tint over another substrate (such as a park) can be off the
        # primary pigment axis. Require those observations to actually touch
        # the surviving trace so distant ink cannot enlarge it.
        extra = (depth > 0.13 * span) & (paint != 0)
        n, ids, stats, _ = cv2.connectedComponentsWithStats(extra.astype(np.uint8))
        touches = np.bincount(ids[ref != 0], minlength=n)
        grow = (touches >= 3) & (stats[:, cv2.CC_STAT_AREA] >= 6)
        grow[0] = False
        ref[grow[ids]] = 1
    hull = cv2.convexHull(cv2.findNonZero(ref))
    if not 0.014 * area < cv2.contourArea(hull) < 0.46 * area:
        return None
    return hull


def _tinted_fragments(ink, depth, paint, paper, area):
    """Recover tint over a different substrate, e.g. a park inside the hole."""
    # A red veil over grass may still look brown. Require an observed
    # interior material and some independently matching pigment.
    inside = paint & (depth > 0.16 * min(depth.shape))
    n, ids, stats, _ = cv2.connectedComponentsWithStats(inside)
    sizes = stats[:, cv2.CC_STAT_AREA]
    if not 1 < n <= 1024 or sizes[1:].max() < max(18, 0.009 * area):
        return None
    keep = sizes >= max(6, 0.0014 * area)
    keep[0] = False
    support = keep[ids]
    evidence = ink[support]
    if np.count_nonzero(evidence) < max(6, 0.001 * area) or np.count_nonzero(evidence == 2) < 3:
        return None
    hull = cv2.convexHull(cv2.findNonZero(support.astype(np.uint8)))
    if not 0.005 * area < cv2.contourArea(hull) < 0.34 * area:
        return None
    # Two roads crossing a hole can enclose a convincing triangle.
    # The paper visible between them rules out a continuous island.
    footprint = cv2.fillConvexPoly(np.zeros_like(ink), hull, 1)
    bare = cv2.countNonZero(cv2.bitwise_and(footprint, paper))
    covered = cv2.countNonZero(cv2.bitwise_and(footprint, paint))
    return hull if bare < 0.5 * covered else None


def _covered_arc(image, ink, depth, paint, pair, area, hull):
    """Estimate the hidden extent of an arc in the actual lettering.

    Find the largest disk inside the occluding glyphs that touches the
    visible cap along the text normal. This bounds the extension by the
    width of the printed word instead of the size of the enclosing hole.
    """
    span = min(depth.shape)
    if hull is None:
        # A solid fill may leave only a small cap. Require a unique
        # component matching both the exposure model and the pigment.
        if np.ptp(np.subtract(pair[3:], pair[:3])) < 44:
            return None
        core = (ink == 2) & (depth > 0.16 * span)
        n, ids, stats, centers = cv2.connectedComponentsWithStats(core.astype(np.uint8))
        if not 1 < n < 50:
            return None
        size = stats[:, cv2.CC_STAT_AREA]
        votes = np.bincount(ids[paint != 0], minlength=n)
        active = (size >= 7) & (votes >= np.maximum(3, 0.25 * size))
        active[0] = False
        if np.count_nonzero(active) != 1:
            return None
        k = np.argmax(active)
        cap = ids == k
        if size[k] > 0.03 * area or np.max(np.abs(image[cap].mean(axis=0) - pair[3:])) > 20:
            return None
        center = centers[k]
    else:
        minor, chord = sorted(cv2.minAreaRect(hull)[1])
        if chord < 10 or minor > 0.54 * chord:
            return None
        cap = cv2.fillConvexPoly(np.zeros_like(ink), hull, 1) != 0
        center = hull[:, 0].mean(axis=0)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    strokes = (contrast > 90).astype(np.uint8)
    samples = cv2.findNonZero(strokes & (depth > 3))
    if samples is None or len(samples) < 0.18 * area:
        return None
    _, axes, energy = cv2.PCACompute2(samples[:, 0].astype(float), mean=None)
    if energy[0, 0] < 1.45 * energy[1, 0]:
        return None
    if hull is not None:
        along, normal = np.ptp(hull[:, 0] @ axes.T, axis=0)
        if along < normal:
            return None
    width = 2 * max(2, round(span * 0.04)) + 1
    shadow = cv2.dilate(strokes, np.ones((width, width), np.uint8))
    hidden = (shadow | cap) & (depth > 4.1)
    radius = cv2.distanceTransform(hidden, cv2.DIST_L2, 5)
    distance = cv2.distanceTransform((~cap).astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.ogrid[: depth.shape[0], : depth.shape[1]]
    drift = np.abs((x - center[0]) * axes[0, 0] + (y - center[1]) * axes[0, 1])
    score = radius - 0.8 * np.abs(distance - radius) - 0.5 * drift
    _, peak, _, point = cv2.minMaxLoc(score)
    r = float(radius[point[1], point[0]])
    if peak < 0.6 * r or not 0.115 * span < r < 0.30 * span:
        return None
    arc = cv2.circle(cap.astype(np.uint8), point, round(r), 1, -1)
    return cv2.fillConvexPoly(arc, cv2.convexHull(cv2.findNonZero(arc)), 1)


def _opposing_arcs(image, ink, depth, pair, hull, area):
    """Look for two surviving sections of opaque rim behind a caption."""
    red, green, blue = cv2.split(image)
    chroma = cv2.max(red, cv2.max(green, blue)) - cv2.min(red, cv2.min(green, blue))
    ridge = (chroma > max(pair[3:]) - min(pair[3:]) + 18) & (depth > 0)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(ridge.astype(np.uint8))
    if not 2 < n < 600:
        return hull
    span = min(depth.shape)
    size = stats[:, cv2.CC_STAT_AREA]
    far = np.zeros(n, np.float32)
    np.maximum.at(far, ids, depth)
    matches = np.bincount(ids[ink != 0], minlength=n)
    keep = (size >= max(6, 0.001 * area)) & (far > 0.14 * span) & (matches > 0.13 * size)
    keep[ids[depth < max(2, 0.04 * span)]] = False
    keep[0] = False
    if np.count_nonzero(keep) < 2:
        return hull
    keep &= size >= 0.16 * size[keep].max()
    if np.count_nonzero(keep) < 2:
        return hull
    arcs = cv2.convexHull(cv2.findNonZero(keep[ids].astype(np.uint8)))
    extent = cv2.contourArea(arcs)
    if not 0.042 * area < extent < 0.32 * area or extent < 1.45 * size[keep].sum():
        return hull
    overlap = cv2.intersectConvexConvex(hull, arcs)[0]
    return arcs if overlap > 0.35 * min(extent, cv2.contourArea(hull)) else hull


def _island(image, depth, paint, paper, pair, area):
    ink = native.pigment(image, pair)
    marks = native.printed_marks(image, depth > 0)
    if marks is not None:
        ink = cv2.subtract(ink, marks * 2)
        paint = cv2.subtract(paint, marks)
    hull = _pigment_fragments(ink, depth, paint, paper, area)
    if hull is None:
        hull = _tinted_fragments(ink, depth, paint, paper, area)
        if hull is None:
            return _covered_arc(image, ink, depth, paint, pair, area, None), True
    if cv2.contourArea(hull) < 0.145 * area:
        hull = _opposing_arcs(image, ink, depth, pair, hull, area)
    target = cv2.fillConvexPoly(np.zeros_like(ink), hull, 1)
    # Estimate uncertainty from the shape size. Only extend the trace
    # where it runs into high contrast lettering.
    if cv2.contourArea(hull) < 0.1 * area:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        contrast = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
        letters = cv2.dilate(cv2.compare(contrast, 55, cv2.CMP_GT), np.ones((3, 3), np.uint8))
        extended = _covered_arc(image, ink, depth, paint, pair, area, hull)
        if extended is not None:
            return extended, True
        if cv2.contourArea(hull) < 0.082 * area and cv2.countNonZero(
            cv2.bitwise_and(target, letters)
        ) > 0.22 * cv2.countNonZero(target):
            r = min(7, max(1, round(0.11 * max(cv2.boundingRect(hull)[2:]))))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            uncertain = cv2.dilate(target, kernel) & letters
            target[(uncertain != 0) & (depth > 0.09 * min(ink.shape))] = 1
            cv2.fillConvexPoly(target, cv2.convexHull(cv2.findNonZero(target)), 1)
    return target, False


def _inclusions(image, mask, paint, paper, pair):
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not 1 < len(contours) <= 256:
        return 0
    # Two windows separated by text may be one exclusion surrounding
    # an island. Closing proposes a search window only, never a new hole.
    gaps = np.zeros_like(mask)
    count = 0
    for i, contour in enumerate(contours):
        parent = hierarchy[0][i][3]
        if (
            parent < 0
            or hierarchy[0][parent][3] >= 0
            or cv2.contourArea(contour) < 0.00044 * mask.size
        ):
            continue
        cv2.drawContours(gaps, contours, i, 1, -1)
        count += 1
    if not count:
        return 0
    estimates = 0
    if count > 1:
        r = round(0.017 * min(mask.shape))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        gaps = cv2.morphologyEx(gaps, cv2.MORPH_CLOSE, kernel)
    for contour in cv2.findContours(gaps, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if min(w, h) < 16 or not 0.0017 * mask.size < area < 0.18 * mask.size:
            continue
        hull = cv2.convexHull(contour)
        if area < 0.6 * cv2.contourArea(hull):
            continue
        region = np.s_[y : y + h, x : x + w]
        padded = np.zeros((h + 2, w + 2), np.uint8)
        cv2.fillConvexPoly(padded, hull - np.int32([x - 1, y - 1]), 1)
        depth = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        island, estimated = _island(
            image[region], depth, paint[region], paper[region], pair, cv2.countNonZero(padded)
        )
        if island is None:
            continue
        inside = mask[region]
        pixels = cv2.countNonZero(island)
        if (
            cv2.countNonZero(cv2.bitwise_and(inside, island)) > 0.85 * pixels
            and np.count_nonzero((inside != 0) & (depth > 0.13 * min(w, h))) < 1.15 * pixels
        ):
            continue
        # A recovered island must stay separate from the surrounding
        # mainland even after simplification on the extraction grid.
        selected = (island != 0) & (depth > 4.5)
        if np.count_nonzero(selected) < 0.65 * pixels:
            continue
        inside[depth > 1.7] = 0
        inside[selected] = 1
        estimates += int(estimated)
    return estimates


def _missed_paint(image, prior, color, count):
    """Check for cohesive patches lost with a narrow connecting road."""
    if color is None or max(color) - min(color) < 28:
        return False
    near = cv2.inRange(image, tuple(int(c) - 18 for c in color), tuple(int(c) + 18 for c in color))
    near[prior != 0] = 0
    exposed = cv2.countNonZero(near)
    if not 0.002 * count < exposed < 0.08 * count:
        return False
    if cv2.countNonZero(cv2.erode(near, np.ones((3, 3), np.uint8))) > 0.002 * count:
        return True
    # A road with the same hue as the wash can also bisect an opening.
    # Nearby fragments trigger a fresh surface measurement. Do not join
    # pieces based on their distance alone.
    contours, tree = cv2.findContours(prior, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return False
    holes = [
        cv2.boundingRect(c)
        for c, node in zip(contours, tree[0])
        if node[3] >= 0 and cv2.contourArea(c) > 0.001 * count
    ]
    if not 2 <= len(holes) <= 20:
        return False
    pad = round(0.02 * min(prior.shape))
    for i, (x, y, w, h) in enumerate(holes):
        for u, v, a, b in holes[:i]:
            if max(u - x - w, x - u - a, v - y - h, y - v - b) <= pad:
                return True
    return False


def _local_paint(recovered, paint, paper, count):
    """Keep only independently supported pieces lost to a road or caption."""
    # Compare cores instead of a one-pixel fringe around the whole map.
    # The fringe can connect unrelated patches, and colour mixing at
    # that edge is weak evidence of paint in either direction.
    inset = cv2.erode(recovered, np.ones((3, 3), np.uint8))
    minimum = max(40, 0.0004 * count)
    if cv2.countNonZero(inset) < minimum:
        return None
    n, ids, stats, _ = cv2.connectedComponentsWithStats(inset)
    if not 1 < n <= 1024:
        return None
    area = stats[:, cv2.CC_STAT_AREA]
    supported = (area >= minimum) & (np.minimum(stats[:, 2], stats[:, 3]) >= 5)
    supported[0] = False
    if not supported.any():
        return None
    ink = np.bincount(ids[paint != 0], minlength=n)
    bare = np.bincount(ids[paper != 0], minlength=n)
    supported &= (ink > 0.2 * area) & (bare < 0.015 * area)
    if not supported.any():
        return None
    patch = cv2.dilate(np.uint8(supported[ids]), np.ones((5, 5), np.uint8))
    return recovered & patch


def _split_opening(prior, candidate, paper, paint):
    """Undo a road crossing only if it split one measured face into pieces."""
    n, ids, stats, _ = cv2.connectedComponentsWithStats(1 - candidate, connectivity=4)
    if n > 64:
        return None
    parts, original = cv2.connectedComponents(1 - prior, connectivity=4)
    if parts > 64:
        return None
    h, w = prior.shape
    removed = np.zeros_like(prior)
    for i, (x, y, width, height, size) in enumerate(stats[1:], 1):
        if not (x and y and x + width < w and y + height < h):
            continue
        if not 0.001 * prior.size < size < 0.16 * prior.size:
            continue
        rect = np.s_[y : y + height, x : x + width]
        face = ids[rect] == i
        overlap = np.bincount(original[rect][face], minlength=parts)
        if np.count_nonzero(overlap[1:] > 0.05 * size) < 2 or not (0 < overlap[0] < 0.45 * size):
            continue
        change = face & (prior[rect] != 0)
        exposed = np.count_nonzero(paper[rect][change])
        if exposed > max(0.3 * overlap[0], 1.7 * np.count_nonzero(paint[rect][change])):
            removed[rect][change] = 1
    return prior - removed if removed.any() else None


def reconstruct(image, prior, *, survey_rim=False, color=None, bordered=False):
    """Use local votes from quiet pixels, then interpolate across missing evidence."""
    short = min(prior.shape)
    count = cv2.countNonZero(prior)
    if short < 120 or not 0.04 * prior.size < count < 0.84 * prior.size:
        return None
    gradient = cv2.morphologyEx(
        cv2.cvtColor(image, cv2.COLOR_RGB2GRAY),
        cv2.MORPH_GRADIENT,
        np.ones((3, 3), np.uint8),
    )
    if not survey_rim:
        # Resampling a phone screenshot attenuates text, but a busy
        # caption still has many neighboring, moderately strong edges.
        def contrast(level):
            return cv2.countNonZero(
                cv2.bitwise_and(cv2.compare(gradient, level, cv2.CMP_GT), prior)
            )

        if contrast(134) < count * 0.003 and contrast(50) < count * 0.07:
            # Where text has already knocked out the paint, its
            # edges are just outside the current boundary.
            span = 2 * round(0.023 * short) + 1
            dense = cv2.morphologyEx(prior, cv2.MORPH_CLOSE, np.ones((span, span), np.uint8))
            dense = cv2.erode(dense, np.ones((9, 9), np.uint8))
            sharp = cv2.compare(gradient, 134, cv2.CMP_GT)
            if cv2.countNonZero(cv2.bitwise_and(dense, sharp)) < count * 0.012:
                # The stroke of a bordered proposal need not have the
                # same colour as its fill. Measure the dominant tint
                # before checking for a park interrupting the interior.
                sample = color
                if bordered:
                    pair = native.surface_colors(image, prior)
                    if pair is not None:
                        sample = pair[1]
                if not _missed_paint(image, prior, sample, count):
                    return None
    # The hull is only a survey area. It lets us learn the appearance of
    # tinted parks missed in the first pass without imposing a convex zone.
    pieces = cv2.findContours(prior, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    outer = [c for c in pieces if cv2.contourArea(c) > prior.size * 0.0005]
    if not outer or len(outer) > 100:
        return None
    hull = cv2.convexHull(np.vstack(outer))
    survey = cv2.fillConvexPoly(np.zeros_like(prior), hull, 1)
    band = 2 * max(2, round(short * 0.022)) + 1
    edge = cv2.morphologyEx(survey, cv2.MORPH_GRADIENT, np.ones((band, band), np.uint8))
    survey[edge != 0] = 2
    samples = native.coating_samples(image, survey, gradient)
    if samples is None:
        return None
    paper, paint, pair = samples
    width = max(3, round(short / 250) * 2 + 1)

    def distance(observed):
        strength = cv2.boxFilter(observed, -1, (width, width), normalize=False)
        return cv2.distanceTransform(
            cv2.compare(strength, int(np.ceil(0.47 * width**2)), cv2.CMP_LT),
            cv2.DIST_L2,
            3,
        )

    candidate = cv2.compare(distance(paint), distance(paper), cv2.CMP_LE)
    candidate = cv2.medianBlur(candidate, 5)
    candidate &= 1
    candidate = native.focus(image, prior, candidate, paper, paint, pair)
    common = cv2.countNonZero(cv2.bitwise_and(prior, candidate))
    if common < 0.64 * count or common < 0.14 * cv2.countNonZero(candidate):
        return None
    estimates = _inclusions(image, candidate, paint, paper, pair)
    # Streets drawn above the tint can repeatedly expose the very
    # same pavement inside and outside. A colour-only estimate is
    # ambiguous in this case and needs an independently measured rim.
    conflict = cv2.countNonZero(cv2.bitwise_and(paper, prior))
    change = cv2.countNonZero(cv2.bitwise_xor(candidate, prior))
    if conflict > 0.006 * count:
        # Parks mistakenly joined to the outside edge do not imply
        # ambiguity inside the corrected footprint.
        inner = np.zeros_like(candidate)
        contours = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(inner, contours, -1, 1, -1)
        # A clearly exposed hole is also a place we should see the
        # underlying map. Measure conflicts away from those holes.
        inner &= cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        conflict = cv2.countNonZero(cv2.bitwise_and(paper, prior, mask=inner))
        if 0.006 * count < conflict < 0.018 * count:
            # The border of a corrected cutout may itself be a coloured
            # road. Check whether the disagreement extends into the fill.
            core = cv2.erode(candidate, np.ones((3, 3), np.uint8))
            conflict = cv2.countNonZero(cv2.bitwise_and(paper, prior, mask=core))
    if common < 0.80 * count or change > 0.16 * count:
        # Compare the two descriptions of the same paint. Large
        # corrections are credible if an observation-rich contour
        # eliminates spurious boundaries, e.g. individual parks.
        def complexity(layer):
            paths = cv2.findContours(layer, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
            return (
                sum(cv2.arcLength(p, True) for p in paths) / max(1, cv2.countNonZero(layer)) ** 0.5
            )

        support = cv2.countNonZero(cv2.bitwise_and(candidate, paint))
        simpler = (
            common > 0.62 * cv2.countNonZero(candidate)
            and support > 0.45 * cv2.countNonZero(candidate)
            and complexity(candidate) < 0.75 * complexity(prior)
        )
        # A hull around a stroke spans concavities. It is only a sampling
        # prior. A large departure still needs a confirmed perimeter.
        if common < (0.73 if survey_rim else 0.80) * count and not simpler:
            return None
        needs_rim = not simpler or conflict > 0.008 * count
    else:
        needs_rim = conflict > 0.006 * count
    if not needs_rim and not survey_rim:
        nearby = cv2.dilate(cv2.compare(gradient, 106, cv2.CMP_GT), np.ones((9, 9), np.uint8))
        recovered = cv2.subtract(candidate, prior)
        explained = cv2.countNonZero(cv2.bitwise_and(nearby, recovered))
        # A road running just outside a crisp fill can hide the surrounding
        # paper. Nearest-sample interpolation then expands the region out
        # onto the road. Keep the measured edge when the new pixels contain
        # almost no paint and moving the edge loses image support. Changes
        # to islands or exclusions still go through the normal checks.
        if (
            color is not None
            and max(color) - min(color) > 40
            and not estimates
            and common > 0.98 * count
            and 0.018 * count < change < 0.16 * count
            and cv2.countNonZero(cv2.bitwise_and(paint, recovered)) < 0.02 * change
            and all(
                len(cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]) == 1
                for m in (prior, candidate)
            )
        ):
            kernel = np.ones((3, 3), np.uint8)
            sharp = cv2.dilate(cv2.compare(gradient, 120, cv2.CMP_GT), kernel)

            def alignment(layer):
                border = cv2.subtract(layer, cv2.erode(layer, kernel))
                return cv2.mean(sharp, mask=border)[0] / 255

            if alignment(prior) > alignment(candidate) + 0.10:
                return None
        if explained < 0.006 * count and change <= 0.16 * count:
            # An interrupted tip, or a park attached to the outer edge,
            # need not have any high contrast lettering. Count only
            # corrections backed by measured material on that side.
            removed = cv2.subtract(prior, candidate)
            votes = cv2.countNonZero(cv2.bitwise_and(paint, recovered))
            votes += cv2.countNonZero(cv2.bitwise_and(paper, removed))
            needs_rim = votes < max(0.006 * count, 0.25 * change)
            if needs_rim and color is not None and common > 0.996 * count and change < 0.06 * count:
                patch = _local_paint(recovered, paint, paper, count)
                if patch is not None:
                    return Coating(prior | patch, False, tuple(pair[3:]), 0)
            if needs_rim and color is not None and common < 0.997 * count and votes > 0.30 * change:
                split = _split_opening(prior, candidate, paper, paint)
                if split is not None:
                    return Coating(split, False, tuple(pair[3:]), 0)
    samples = (paper, paint) if bordered and not needs_rim else None
    return Coating(candidate, needs_rim, tuple(pair[3:]), estimates, samples)


def _stroke(image, *, faded=False):
    if min(image.shape[:2]) < 120:
        return None
    red, green, blue = cv2.split(image)
    chroma = cv2.max(red, cv2.max(green, blue)) - cv2.min(red, cv2.min(green, blue))
    hist = cv2.calcHist([chroma], [0], None, [256], [0, 256]).ravel()
    surface, tail, high = np.searchsorted(
        hist.cumsum(), chroma.size * np.array([0.943, 0.995, 0.997])
    )
    if high < surface + (9 if faded else 23):
        return None
    threshold = max(45, tail) if faded else max(45, surface + 15, 0.65 * high)
    line = cv2.compare(chroma, float(threshold), cv2.CMP_GT)
    points = cv2.findNonZero(line)
    if points is None or len(points) < 0.002 * chroma.size:
        return None
    hull = cv2.convexHull(points)
    if not 0.08 * chroma.size < cv2.contourArea(hull) < 0.82 * chroma.size:
        return None
    return cv2.fillConvexPoly(np.zeros_like(line), hull, 1), line


def unbroken_tint(image, prior):
    """Look for a single paint layer wrapping a much darker or lighter street grid.

    A translucent overlay shifts the colour of the entire background.
    The streets can still have very different brightness. Measure the
    chroma on the selected material and require one connected component,
    no significant exclusions, and a separately visible perimeter.
    """
    y, cr, cb = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb))
    samples = prior[::3, ::3] != 0
    if np.count_nonzero(samples) < 32:
        return None
    depth, red, blue = (int(np.median(c[::3, ::3][samples])) for c in (y, cr, cb))
    if (red - 128) ** 2 + (blue - 128) ** 2 < 25**2:
        return None
    tint = cv2.inRange(cr, red - 14, red + 14) & cv2.inRange(cb, blue - 14, blue + 14)
    tint &= cv2.inRange(y, depth - 52, depth + 52)
    total = cv2.countNonZero(tint)
    area = cv2.countNonZero(prior)
    if total < 0.98 * area or total > 0.76 * tint.size:
        return None
    if total - cv2.countNonZero(prior & tint) < 0.03 * area:
        return None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(tint)
    if n < 2:
        return None
    k = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    size = stats[k, cv2.CC_STAT_AREA]
    if size < 0.975 * total:
        return None
    raw = np.uint8(labels == k)
    radius = min(max(1, round(min(y.shape) * 0.004)), 4)
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    body = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, brush)
    contours = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.fillPoly(body, [max(contours, key=cv2.contourArea)], 1)
    if size < 0.99 * cv2.countNonZero(body):
        return None
    # A real opening can be much smaller than 1% of a city. A single
    # connected gap missing from both measurements is enough to veto
    # this shortcut, even if the average paint coverage looks excellent.
    exposed = cv2.inRange(cr, red - 24, red + 24) & cv2.inRange(cb, blue - 24, blue + 24)
    missing = cv2.subtract(body, raw) & (prior == 0).view(np.uint8) & ~exposed
    minimum = max(12, round(size * 0.001))
    if cv2.countNonZero(missing) >= minimum:
        gaps = cv2.connectedComponentsWithStats(missing)[2][1:]
        if gaps[:, cv2.CC_STAT_AREA].max() >= minimum:
            return None
    # A genuine divider must survive even when JPEG subsampling carries
    # the colour onto it from both sides.
    ink = cv2.inRange(y, 0, depth - 62) if depth > 136 else cv2.inRange(y, depth + 62, 255)
    band = np.ones((2 * radius + 5,) * 2, np.uint8)
    core = cv2.erode(body, band)
    edge = body - cv2.erode(body, np.ones((3, 3), np.uint8))
    if cv2.countNonZero(core & ink) > 0.05 * cv2.countNonZero(edge):
        return None
    if cv2.mean(cv2.dilate(ink, band), edge)[0] < 0.91 * 255:
        return None
    return body


def stroke_envelope(image):
    """Use the hull to sample a fill independently of the selected mask."""
    result = _stroke(image)
    return result[0] if result else None


def faded_outline(image, prior):
    """Test whether parks of similar hue have extended a wash beyond its rim."""
    stroke = _stroke(image, faded=True)
    if not stroke:
        return None
    survey, peaks = stroke
    common = cv2.countNonZero(prior & survey)
    if common < 0.64 * cv2.countNonZero(survey) or not (
        0.65 * cv2.countNonZero(prior) < common < 0.97 * cv2.countNonZero(prior)
    ):
        return None
    # Remeasure both materials using the visible rim for the survey.
    # The inferred shape can have any concavities and interior rings.
    fit = reconstruct(image, survey, survey_rim=True)
    if fit is None or fit.needs_rim:
        return None
    contours = cv2.findContours(fit.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if len(contours) != 1:
        return None
    edge = cv2.drawContours(np.zeros_like(peaks), contours, 0, 255, 1)
    r = max(2, round(0.009 * min(image.shape[:2])))
    band = np.ones((2 * r + 1,) * 2, np.uint8)
    # Agreement in both directions. Scattered highlights cannot support
    # an edge, and a small loop cannot account for a map full of lines.
    follows = cv2.mean(cv2.dilate(peaks, band), edge)[0] / 255
    explains = cv2.mean(cv2.dilate(edge, band), peaks)[0] / 255
    if min(follows, explains) < 0.70:
        return None
    return fit, follows
