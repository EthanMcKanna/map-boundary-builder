"""Independent checks on what the image can support."""

from __future__ import annotations

import re

import cv2
import numpy as np
import shapely

from .alignment import Association, _hint, hint_rows, key, match_places
from .geocoder import geocode


def paper(rgb, extraction, minimum=1 / 3):
    sample = rgb[::5, ::5]
    bright = sample.min(2) >= 248
    return bool(bright.sum() >= minimum * max(1, np.count_nonzero(sample.max(2) > 60)))


def dense_page(rgb):
    """Identify paper with many ink/white transitions before reading text."""
    h, w = rgb.shape[:2]
    if min(w, h) < 2:
        return False
    sample = rgb[:: max(1, h // 128), :: max(1, w // 128)]
    light = sample.max(axis=2)
    dark = sample.min(axis=2)
    white = (dark >= 248).sum() / max(1, np.count_nonzero(light > 60))
    ink = np.mean(np.abs(np.diff(light.astype(np.int16), axis=1)) >= 70)
    # Scanned or tinted paper may have few pure whites. Closely spaced
    # strokes and broad areas of colour still call for the larger text budget.
    return bool(
        (white >= 0.12 and ink > 0.015)
        or (white >= 0.01 and ink > 0.022 and np.mean(light - dark > 45) > 0.03)
    )


def unscaled(labels):
    fragments = [(key(l.text), l) for l in labels if l.confidence >= 66]
    # OCR may split the disclaimer over consecutive lines or join words.
    for text, l in fragments:
        if re.search(
            r"not(?:drawn)?to(?:s?cale)|notatscale|no(?:esta)?aescala|"
            r"nor?epresentalaescala|(?:pas|non)alechelle|semescala|nichtmassstabsgetreu",
            text,
        ):
            return True
        # A clipped footer can end halfway through the last word. Do not
        # interpret standalone "Map", "Not" or "Scale" as a disclaimer.
        if re.search(r"mapnotto(?:s|sc|sca|scal)$", text):
            return True
        if text.endswith(("not", "notto", "noepresenta", "norepresenta", "norepresentala")):
            for suffix, r in fragments:
                if text.endswith("notto"):
                    expected = ("scale", "cale") if l.x > l.width else ("scale", "cale", "ale")
                elif text.endswith("norepresentala"):
                    expected = ("escala",)
                elif text.endswith("epresenta"):
                    expected = ("laescala", "escala")
                else:
                    expected = ("toscale",)
                if (
                    suffix.startswith(expected)
                    and abs(l.x - r.x) < max(l.width, r.width)
                    and 0 < r.y - l.y < 3 * max(l.height, r.height)
                ):
                    return True
    return False


def _dense_text(labels):
    """Count distinct lines once, excluding phrases built from those lines."""
    if len(labels) <= 50:
        return False
    lines = []
    for label in sorted(labels, key=lambda item: item.width * item.height):
        if any(
            abs(label.x - other.x) < 0.48 * label.width and abs(label.y - other.y) < 0.48 * label.height
            for other in lines
        ):
            continue
        lines.append(label)
        if len(lines) > 50:
            return True
    return False


def printed(rgb, extraction, labels, *, window=None):
    text = " ".join(l.text for l in labels).casefold()
    legend = re.search(
        r"\b(?:transit\s*cent(?:er|re)|on\s*demand|see\s*inset|metro\s*rail|"
        r"zonas?\s*de\s*servicio|rutas?\s*de\s*\w+|autobuses|transportation\s*center)\b",
        text,
    )
    if legend:
        return True
    x, y, _, _ = window or (extraction.diagnostics or {}).get("window", (0, 0, rgb.shape[1], rgb.shape[0]))
    if (x > 0 or y > 0) and len(labels) < 16:
        return False
    key = re.search(
        r"\b(?:station|service\s*(?:area|zone)|transit|bus|route\s*\d+|servicio|pick\s*up)\b", text
    )
    return bool((key or _dense_text(labels)) and paper(rgb, extraction, 0.14))


def within_support(result, outline):
    """The farthest vertex also bounds every point on each straight edge."""
    radius = result.supported_radius_px
    if radius is None:
        return True
    ring = shapely.get_coordinates(outline)
    if not len(ring) or not result.control_points:
        return False
    center = np.mean([p.pixel for p in result.control_points], axis=0) * (1.0, -1.0)
    return bool(np.max(np.sum(np.square(ring - center), axis=1)) <= radius**2)


def well_distributed(result, outline):
    """Check geographic support over the selected shape, excluding page margins."""
    strokes = getattr(getattr(result, "road_match", None), "stroke_pixels", ())
    if strokes:
        # An entire street contributes at most one independent constraint,
        # even when it spans hundreds of observed pixels.
        count = result.road_match.tie_points
        points = np.asarray(strokes)
    else:
        count = len(result.control_points)
        # ControlPoint.pixel is y-up. Geometry vertices use screen coordinates.
        points = np.array([p.pixel for p in result.control_points]) * (1.0, -1.0)
    if count < 4 or len(points) < 4:
        return False
    ring = shapely.get_coordinates(outline)
    if not len(ring):
        return False
    size = np.ptp(ring, axis=0)
    if size.min() <= 0 or np.any(np.ptp(points, axis=0) < 0.25 * size):
        return False
    # A diagonal corridor can have large extents but very little width.
    covariance = np.cov(points.T, bias=True)
    if np.linalg.eigvalsh(covariance)[0] < (0.06 * min(size)) ** 2:
        return False
    # Would a slight nonuniform stretch of this diagram produce a large
    # extrapolation at the boundary? Affine prediction leverage is largest
    # at an extreme vertex. Limit amplification of control noise to 3x.
    offset = ring - points.mean(axis=0)
    distance2 = np.sum((offset @ np.linalg.inv(covariance)) * offset, axis=1)
    return bool(1 + distance2.max() <= 9 * count)


def photo(rgb):
    h, w = rgb.shape[:2]
    colors = rgb[:: max(1, h // 150), :: max(1, w // 150)]
    _, sat, light = cv2.split(cv2.cvtColor(colors, cv2.COLOR_RGB2HSV))
    samples = colors[(light > 14) & ((light < 249) | (sat >= 8))].astype(np.uint16) >> 4
    if len(samples) < light.size * 0.5 or np.count_nonzero(sat > 48) < light.size * 0.25:
        return False
    counts = np.bincount((samples[:, 0] << 8) + (samples[:, 1] << 4) + samples[:, 2], minlength=4096)
    return bool(
        counts.max() < 0.15 * len(samples)
        and np.count_nonzero(counts >= 3) >= 96
        and np.partition(counts, -10)[-10:].sum() < 0.55 * len(samples)
    )


def trip_screen(labels):
    """Require two independent booking signals on a trip or receipt UI."""
    text = " ".join(label.text.casefold() for label in labels if label.confidence >= 52)
    if re.search(r"\b(?:service|operating|coverage) (?:area|zone|boundary)\b", text):
        return False
    booking = re.search(r"\b(?:ride (?:is |i |s )?\d+ min|trip fare|ride receipt)\b", text)
    vehicle = re.search(r"\b(?:plate:?\s*(?=[a-z0-9]*\d)[a-z0-9]{4,}|space for \d+ riders)\b", text)
    cancel = re.search(r"\bcancel (?:ride|trip)\b", text)
    details = re.search(r"\b(?:pick[ -]?up|drop[ -]?off|payment)\b", text)
    return bool(booking and (vehicle or cancel or details) or vehicle and cancel)


def skip_mask_inference(labels):
    """Skip the expensive last pass on an unambiguous app screen.

    Called only on tall images with no usable visual proposal. A map in
    someone's feed can share the surrounding navigation, so preserve
    sheets with geographic context. A login or a profile requires two
    independent signals. A single UI word never vetoes the image.
    """
    if trip_screen(labels):
        return True
    words = [label.text.casefold() for label in labels if label.confidence >= 80]
    if len(words) < 6:
        return False
    text = " ".join(words)
    if re.search(
        r"\b(?:maps?|areas?|zones?|boundar(?:y|ies)|coverage|streets?|avenue|road|transit|districts?)\b", text
    ):
        return False
    account = re.search(r"\b(?:account|sign in|sign out|log in|log out|connect|disconnect)\b", text)
    access = re.search(r"\b(?:password|keychain|oauth|verification code|two.factor|sync|credentials)\b", text)
    profile = re.search(r"\bfollowers\b", text) and re.search(r"\bfollowing\b", text)
    return bool(account and access or profile)


def unsupported(extraction, labels, rgb=None):
    if trip_screen(labels):
        return True
    diagnostics = extraction.diagnostics or {}
    text = " ".join(l.text.casefold() for l in labels)
    if (extraction.contour_count >= 3 or extraction.alternatives) and re.search(
        r"\b(?:risk|hazard|vulnerability)\b", text
    ):
        levels = set(re.findall(r"\b(?:low|moderate|medium|high|severe|extreme)\b", text))
        if len(levels) >= 3 or len(levels) >= 2 and "no data" in text:
            return True
    core = diagnostics.get("high_probability_fraction", extraction.confidence)
    if (
        len(labels) < 2
        and core < 0.80
        and rgb is not None
        and not diagnostics.get("outline_refined")
        and photo(rgb)
    ):
        return True
    if core < 0.05 and extraction.coverage_ratio < 0.04:
        return True
    # A confidence averaged over selected pixels can be high on a jagged
    # patch of street texture. It cannot overrule an explicit ride screen.
    if (
        diagnostics.get("method") == "model"
        and re.search(r"\bpick[ -]?up\b", text)
        and re.search(r"\bdrop[ -]?off\b", text)
        and re.search(r"\b(?:trip fare|plate:? [a-z0-9]{4,}|ride is \d+ min)\b", text)
    ):
        return True
    if core >= 0.65 and extraction.coverage_ratio >= 0.04:
        return False
    endpoint = re.search(r"\b(?:pick[ -]?up|drop[ -]?off)\b", text)
    booking = re.search(
        r"\b(?:cancel (?:ride|trip)|trip fare|ride receipt|plate:? [a-z0-9]{4,}|ride is \d+ min)\b", text
    )
    if endpoint and booking:
        return True
    # A small photographic inset on a profile page can be high contrast.
    return bool(extraction.coverage_ratio < 0.04 and "followers" in text and "following" in text)


def city_contexts(labels, city):
    if city:
        return [city]
    names = []
    for l in labels:
        if l.confidence >= 75 and re.fullmatch(r"[^,]{3,32},\s*[A-Za-z]{2}", l.text) and _hint(l.text):
            names.append(l.text)
    if not names:
        from .atlas import title_cities

        names = sorted(title_cities(labels))
    return list(dict.fromkeys(names))


def online(labels, w, h, city, minimum):
    """Use a small number of city-qualified public place names as a last resort.

    Free-form UI text, ambiguous locations and arbitrary OCR fragments are
    never sent to a geocoder. An external result is evidence for the same
    solver as an offline result, not permission to center on a city.
    """
    contexts = city_contexts(labels, city)
    if len(contexts) != 1:
        return None
    context = contexts[0]
    cities = hint_rows(context)
    centers = _hint(context)
    if not centers:
        return None
    requests = {}
    category = re.compile(
        r"\b(school|university|park|museum|library|station|airport|hospital|college|plaza|stadium|mall|arena|lake|beach)\b",
        re.IGNORECASE,
    )
    for i, l in enumerate(labels):
        if (
            l.confidence >= 85
            and 2 <= len(l.text.split()) <= 5
            and category.search(l.text)
            and re.fullmatch(r"[a-zA-ZÀ-ž .'-]{7,58}", l.text)
        ):
            requests.setdefault(key(l.text), i)
    if len(requests) < minimum:
        return None
    country = ",".join(dict.fromkeys(row[6].split(".")[0].lower() for row in cities if row[6]))
    extra = []
    for i in list(requests.values())[:6]:
        label = labels[i]
        for hit in geocode(f"{label.text}, {context}", country_codes=country):
            name = hit.display_name.split(",")[0]
            if key(name) != key(label.text):
                continue
            x, y = hit.mercator
            if any((x - u) ** 2 + (y - v) ** 2 < 120_000**2 for u, v in centers):
                extra.append(Association(i, label, name, hit.lon, hit.lat, hit.place_type, 0.95, True))
    return match_places(labels, w, h, context, minimum, extra=extra) if extra else None
