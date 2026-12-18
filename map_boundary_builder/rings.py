"""Recover nested loops on maps that outline regions without shading them.

Estimate the outside, openings and islands independently. A word can
resemble a loop. Require a stroke that matches the exterior on both
sides of each proposed inner path, even when the network is confident.
"""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon

from .linework import _probability, features, read_lines
from .model_extract import load_onnx_session
from .proposals import _rasterize

MODEL = Path(__file__).with_name("models") / "rings_v1.onnx"


def _loops(logits, confidence, peak, min_area=10):
    if logits.max() < peak:
        return []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(logits > 0))
    if count > 150:
        return []
    found = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < min_area:
            continue
        left, top = max(0, x - 2), max(0, y - 2)
        region = np.s_[top : y + height + 2, left : x + width + 2]
        values = logits[region]
        inside = labels[region] == index
        strength = values[inside]
        score = float(_probability(strength).mean())
        if score < confidence or strength.max() < peak:
            continue
        # Use the subpixel zero crossing. A single cell can comprise a
        # large fraction of the area of a small island.
        isolated = np.where((values > 0) & ~inside, -1, values)
        fine = cv2.resize(isolated, (values.shape[1] * 3, values.shape[0] * 3))
        rings = cv2.findContours(np.uint8(fine > 0), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not rings:
            continue
        points = max(rings, key=cv2.contourArea)[:, 0]
        if len(points) < 3:
            continue
        shape = Polygon((points + 0.5) / 3 - 0.5 + [left, top]).simplify(0.39)
        if shape.is_valid and shape.area > 5:
            found.append((shape, score))
    return sorted(found, key=lambda item: -item[0].area)


def _sections(image, polygon):
    """Sample across the normal on each side of an outline."""
    path = shapely.get_coordinates(polygon.exterior)
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    along = np.r_[0, lengths.cumsum()]
    side = min(image.shape[:2])
    distance = np.arange(0, along[-1], max(along[-1] / 144, 1.8))
    centers = np.column_stack([np.interp(distance, along, component) for component in path.T])
    tangent = np.roll(centers, -1, axis=0) - np.roll(centers, 1, axis=0)
    normal = tangent[:, ::-1] * [1, -1] / np.maximum(1e-5, np.linalg.norm(tangent, axis=1)[:, None])
    width = max(1, min(round(side * 0.004), round(np.sqrt(polygon.area) * 0.106)))
    radius = max(2, round(side * 0.011))
    gap = 2 * width + 1
    offsets = np.arange(-radius - gap, radius + gap + 1)
    coords = centers[:, None] + normal[:, None] * offsets[None, :, None]
    colors = cv2.remap(
        image, np.float32(coords), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype("f")
    center = colors[:, gap:-gap]
    inside, outside = colors[:, : -2 * gap], colors[:, 2 * gap :]
    return center - (inside + outside) * 0.5, inside - outside


def _profile(contrast):
    """Robust colour direction and typical strength of the exterior ink."""
    magnitude = np.linalg.norm(contrast, axis=2)
    best = magnitude.argmax(axis=1)
    indices = np.arange(len(best)), best
    vote = contrast[indices] / np.maximum(1, magnitude[indices])[:, None]
    channel = np.median(vote, axis=0)
    ink = channel / max(0.1, np.linalg.norm(channel))
    return ink, np.median(contrast[indices] @ ink)


def _support(sections, hue):
    contrast, step = sections
    ink, level = hue
    # A solid fill gives a step, not a peak. Count only the lesser
    # contrast between the stroke centre and either side.
    least = contrast @ ink - abs(step @ ink) * 0.50
    strength = np.max(least, axis=1)
    return np.mean(strength > max(16, 0.19 * level)), np.mean(strength > max(12, 0.40 * level))


def _pieces(result):
    # Multiple fragments cut by roads can appear to be separate areas.
    # A measured outline or a shared divider is an independent choice.
    return all(
        (p.diagnostics or {}).get("method") == "stroke"
        and p.pixel_geometry.geom_type == "Polygon"
        and not p.diagnostics.get("outline_support")
        for p in (result, *result.alternatives)
    )


def _terrain(result):
    """Parks and water can form a set of small, muted paint proposals."""
    for piece in (result, *result.alternatives):
        info = piece.diagnostics or {}
        color = info.get("color")
        if (
            info.get("method") not in ("blocks", "fill")
            or info.get("outline_support")
            or info.get("rim_support")
            or info.get("quality", 1) > 0.91
            or piece.coverage_ratio > 0.24
            or not color
            or max(color) - min(color) > 40
            or (info["method"] == "fill" and not (result.alternatives or info.get("grouped")))
        ):
            return False
    return True


def _isolated_ink(image, shell, fields, result):
    """Check the stroke in both directions, independently of brightness.

    Most of the path must have the same narrow colour peak. Nearly all
    ink of that colour must also be explained by this family of loops.
    The second check protects separate outlines and shared dividers.
    """
    if shell.area < 0.16 * fields[0].size or any(
        piece.coverage_ratio * fields[0].size > 0.52 * shell.area
        for piece in (result, *result.alternatives)
    ):
        return False
    peak, step = _sections(image, shell)
    ink, _ = _profile(peak)
    color = ink - ink.mean()
    scale = np.linalg.norm(color)
    if scale < 0.22:
        return False
    color /= scale
    # The ink budget below says nothing about a *different* pigment.
    # Never discard a saturated alternative of a different hue.
    for other in (result, *result.alternatives):
        rgb = np.float32(other.diagnostics.get("color", (0, 0, 0)))
        cast = rgb - rgb.mean()
        if np.ptp(rgb) > 40 and cast @ color < 0.7 * np.linalg.norm(cast):
            return False
    strength = (peak @ color - abs(step @ color) * 0.5).max(axis=1)
    level = np.median(strength)
    if level < 35 or np.mean(strength > max(20, 0.34 * level)) < 0.85:
        return False
    pigment = image @ color
    line = pigment > np.median(pigment) + max(22, 0.34 * level)
    if not 0.003 < line.mean() < 0.08:
        return False
    paths = [shell]
    for layer in fields[1:]:
        paths.extend(body for body, _ in _loops(layer, 0.77, 1.7) if shell.contains(body))
    band = np.zeros(line.shape, np.uint8)
    edges = [np.int32(np.rint(shapely.get_coordinates(body.exterior))) for body in paths]
    cv2.polylines(band, edges, True, 1, 6)
    return np.count_nonzero(line & band) >= 0.96 * np.count_nonzero(line)


def _reread(image, fields):
    # A diagonal segment can land between two cells at a single scale.
    # Read the same ink with a different sampling grid and orientation.
    size = 224
    adjusted = np.rot90(cv2.resize(image, (size, size))).copy()
    output = load_onnx_session(MODEL).run(None, {"rgb": features(adjusted)[None]})[0][0]
    aligned = np.rot90(output, -1, axes=(1, 2))
    aligned = cv2.resize(aligned.transpose(1, 2, 0), image.shape[1::-1]).transpose(2, 0, 1)
    return 0.47 * fields + 0.53 * aligned


def _enclosing_stroke(image, shell, before, score, overlap, shared):
    # A side can follow a road straight through the interior.
    # Compare the complete perimeters using the same exterior ink.
    if shared <= 0.93 * before.area or overlap >= 0.94 or score <= 0.94:
        return False
    probe = _sections(image, shell)
    colour = _profile(probe[0])
    solid, clear = _support(probe, colour)
    return bool(
        colour[1] > 52
        and solid > 0.94
        and clear > 0.87
        and _support(_sections(image, before), colour)[1] < clear - 0.04
    )


def _independent(image, shape, shell, hue):
    if not shape.is_valid or not shape.area or shape.area > 0.61 * shell.area:
        return True
    if shape.intersection(shell).area < 0.89 * shape.area:
        return True
    return _support(_sections(image, shape), hue)[1] > 0.77


def verify(grid, result, allow_model):
    info = result.diagnostics or {}
    geometry = result.pixel_geometry
    terrain = info.get("method") in ("fill", "blocks") and _terrain(result)
    if terrain and geometry.geom_type == "MultiPolygon":
        geometry = max(geometry.geoms, key=lambda p: p.area)
    if (
        (not terrain and info.get("method") not in ("model", "stroke"))
        or (result.alternatives and not terrain and not _pieces(result))
        or geometry.geom_type != "Polygon"
        or info.get("islands_revised")
        or len(geometry.interiors) > 24
        or min(grid.source.shape[:2]) < 160
        or grid.source.size > 36_000_000
        or not MODEL.is_file()
        or (allow_model and not allow_model())
    ):
        return result
    image, fields = read_lines(grid.source, MODEL)
    if (geometry.interiors or fields[1].max() > 1 or result.alternatives) and (
        not allow_model or allow_model()
    ):
        fields = _reread(image, fields)
    exterior, opening, island = fields
    outside = _loops(exterior, 0.90, 3, 0.02 * exterior.size)
    x, y, right, bottom = grid.window
    origin = np.array([x, y])
    ratio = np.array([right - x, bottom - y]) / image.shape[1::-1]

    def expand(body):
        return Polygon((shapely.get_coordinates(body.exterior) + 0.5) * ratio + origin - 0.5)

    def project(ring):
        return Polygon((shapely.get_coordinates(ring) + 0.5 - origin) / ratio - 0.5)

    before = project(geometry.exterior)
    if not before.is_valid or not before.area:
        return result
    # An independently traced external stroke can still locate the
    # search area when one or more inner loops confuse the surface read.
    if outside:
        shell, score = outside[0]
    elif info.get("outline_support", 0) > 0.9 and opening.max() >= 4:
        shell, score = before, 0.0
    else:
        return result
    isolated = (
        (terrain or bool(result.alternatives))
        and len(outside) == 1
        and score > 0.97
        and _isolated_ink(image, shell, fields, result)
    )
    if terrain and not isolated:
        return result
    shared = before.intersection(shell).area
    if not isolated and shared < 0.78 * min(before.area, shell.area):
        return result
    overlap = shared / (before.area + shell.area - shared)
    verified = bool(info.get("linework_support"))
    trusted = verified or info.get("outline_support", 0) > 0.82
    move = not trusted and overlap < 0.977 and score > 0.95
    larger = isolated or (
        not verified and _enclosing_stroke(image, shell, before, score, overlap, shared)
    )
    move = move or larger
    if not trusted and not move and geometry.interiors and score > 0.9:
        # The exterior may be close overall yet follow a road in one
        # neighbourhood. Require stronger ink before replacing it.
        probe = _sections(image, shell)
        prior = _sections(image, before)
        colour = _profile(probe[0])
        observed = _support(probe, colour)
        move = observed[0] > 0.95 and observed[1] > _support(prior, colour)[1] + 0.07
    selected = shell if move else before
    section = _sections(image, selected)
    hue = _profile(section[0])
    coverage, strong = _support(section, hue)
    holes = _loops(opening, 0.89, 4)
    if len(holes) > 8:
        return result
    if move and not larger and overlap > 0.50:
        # A coarse mask can bridge a real inlet or cut off a peninsula.
        # Keep a well supported, higher-resolution path unless there is
        # a measurable gain on the other side of the stroke.
        prior = _sections(image, before)
        visible, clear = _support(prior, hue)
        if (
            visible >= max(0.9, coverage - 0.03)
            and clear >= max(0.82, strong - 0.02)
            and all(before.contains(g) or not shell.contains(g) for g, _ in holes)
        ):
            move = False
            selected = before
            hue = _profile(prior[0])
            coverage, strong = _support(prior, hue)
    if hue[1] < 42 or coverage < 0.83 or strong < 0.64:
        return result
    if result.alternatives and not isolated:
        if not larger or overlap > 0.61 or len(outside) > 1 or score < 0.95:
            return result
        for other in (result, *result.alternatives):
            shape = project(other.pixel_geometry.exterior)
            if _independent(image, shape, shell, hue):
                return result
    gaps = []
    for shape, _ in holes:
        if selected.contains(shape):
            visible, distinct = _support(_sections(image, shape), hue)
            if visible >= 0.76 and distinct >= 0.57:
                gaps.append(shape)
    if not gaps and not larger:
        # A mask can stop at an internal road and leave a false opening.
        # Check the old ring below when a single continuous outer stroke
        # is clear in both the predicted field and the original pixels.
        clear = coverage > 0.95 or (score > 0.98 and min(coverage, strong) > 0.90)
        if not (clear and overlap > 0.50 and (move or geometry.interiors)):
            return result
    # An already measured outline can place an opening more precisely.
    # Keep it when both measurements agree. Never lose a supported ring.
    for original in (() if isolated else geometry.interiors):
        old = project(original)
        if not old.is_valid or not old.area:
            return result
        # A contraction can put a provisional hole on the exterior
        # stroke itself. It is no longer an independent interior edge.
        if (
            move
            and not trusted
            and coverage > 0.95
            and selected.intersection(old).area < 0.25 * old.area
        ):
            continue
        intersections = [p.intersection(old).area for p in gaps]
        probe = _sections(image, old)
        strength = _support(probe, hue)[0]
        if intersections:
            index = int(np.argmax(intersections))
            area = intersections[index]
            if area > 0.66 * (old.area + gaps[index].area - area):
                if trusted and strength >= 0.85:
                    gaps[index] = old
                continue
            if not trusted and area > 0.90 * old.area:
                # The new opening already includes the old one.
                continue
        # A real cutout in translucent paint need not have its own
        # outline. A consistent change in tint also marks a boundary.
        shift = np.median(probe[1], axis=(0, 1))
        unaccounted = max(intersections, default=0) < 0.25 * old.area
        if selected.contains(old) and (
            strength >= (0.79 if trusted else 0.90) or (unaccounted and np.ptp(shift) > 18)
        ):
            return result
    embedded = []
    if gaps:
        confirmed = set()
        faint = []
        for part, confidence in _loops(island, 0.68, 1.7):
            parent = next((i for i, g in enumerate(gaps) if g.contains(part)), None)
            if parent is None:
                continue
            visible, strong = _support(_sections(image, part), hue)
            if (confidence >= 0.85 and visible >= 0.43 and strong >= 0.29) or (
                visible >= 0.82 and strong >= 0.60
            ):
                confirmed.add(parent)
                embedded.append(expand(part))
            elif confidence >= 0.80 and visible >= 0.42 and strong >= 0.20:
                faint.append((part, parent))
        # At thumbnail scale a label can obscure one of two inner loops.
        # Require the same pattern to be independently established in a
        # different cutout before accepting a weaker stroke.
        for part, parent in faint:
            if confirmed - {parent}:
                embedded.append(expand(part))
    exterior_ring = expand(shell).exterior if move else geometry.exterior
    body = Polygon(exterior_ring, [expand(p).exterior for p in gaps])
    if not embedded and body.equals_exact(geometry, 1e-6):
        return result
    pieces = [body, *embedded]
    revised = MultiPolygon(pieces) if embedded else body
    if not revised.is_valid or revised.is_empty:
        return result
    mask = _rasterize(pieces, result.mask.shape)
    details = dict(info, ring_support=round(float(coverage), 4))
    if move:
        details.pop("outline_support", None)
    if isolated:
        details.update(method="stroke", isolated_ink=True)
    if result.alternatives:
        details["stroke_fragments"] = 1 + len(result.alternatives)
    return replace(
        result,
        mask=mask,
        pixel_geometry=revised,
        alternatives=(),
        contour_count=len(pieces),
        coverage_ratio=float(mask.mean()),
        diagnostics=details,
    )
