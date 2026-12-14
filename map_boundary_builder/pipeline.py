"""Unified boundary pipeline.

Decode once, run segmentation and OCR concurrently, then fit locally
before requesting live map data.

The pipeline never hard-fails just because the city could not be inferred:
it returns ``status="needs_city"`` with the extracted pixel boundary intact
so callers can prompt the user and finish with ``complete_with_city``.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Literal

import cv2
import numpy as np
from PIL import features

from .extract import DEFAULT_SIMPLIFY_PX, ExtractionHints, ExtractionResult, load_rgb, write_mask_png, write_overlay_image
from .geojson import feature_collection, target_selection_confidence, write_geojson
from .georef_transform import GeoreferenceTransform
from .georeference import (
    GeoreferenceResult,
    georeference_from_city_context,
    georeference_from_labels,
    georeference_result_with_city,
    resolve_city_contexts,
)
from .image_io import is_svg_image, normalize_image_for_processing
from .network_policy import live_lookups, local_lookups, network_blocked
from .ocr import OcrLabel, extract_ocr_labels_from_rgb, supplement_sparse_labels
from .runtime_config import LOOKUP_SECONDS, RAPIDOCR_DET_LIMIT_SIDE_LEN, RAPIDOCR_MAX_DIMENSION, SVG_RASTER_MAX_DIMENSION
from .segment import bordered_extraction, segment_image

PipelineStatus = Literal["complete", "needs_city", "failed"]

ProgressCallback = Callable[[str, int, str], None]
TraceCallback = Callable[[ExtractionResult], None]

NEEDS_CITY_SAMPLE_LABELS = 8


@dataclass(frozen=True)
class PipelineOptions:
    simplify_px: float = DEFAULT_SIMPLIFY_PX
    min_control_points: int = 3
    min_confidence: float = 0.0
    seed_point: tuple[float, float] | None = None
    target_rgb: tuple[int, int, int] | None = None
    model_path: Path | None = None
    model_threshold: float | None = None
    ocr_cache: bool = True
    allow_tesseract_fallback: bool = True
    compact_preview: bool = False
    allow_manual_placement: bool = False

    def extraction_hints(self) -> ExtractionHints:
        return ExtractionHints(seed_point=self.seed_point, target_rgb=self.target_rgb)


@dataclass(frozen=True)
class NeedsCityDetail:
    reason: Literal["no_city_context", "georeference_failed"]
    ocr_label_count: int
    sample_labels: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "ocr_label_count": self.ocr_label_count,
            "sample_labels": list(self.sample_labels),
        }


@dataclass(frozen=True)
class PipelineResult:
    status: PipelineStatus
    reason: str | None
    summary: dict[str, Any]
    geojson: dict[str, Any] | None = None
    extraction: ExtractionResult | None = None
    labels: tuple[OcrLabel, ...] | None = None
    georeference: GeoreferenceResult | None = None
    needs_city: NeedsCityDetail | None = None
    output_path: Path | None = None
    mask_path: Path | None = None
    overlay_path: Path | None = None
    # False for transient failures (network, engine init) that callers must
    # not memoize; True for deterministic outcomes.
    cacheable: bool = True


def run_pipeline(
    image_path: str | Path,
    *,
    city: str | None = None,
    output_path: str | Path | None = None,
    debug_dir: str | Path | None = None,
    options: PipelineOptions | None = None,
    progress: ProgressCallback | None = None,
    trace: TraceCallback | None = None,
) -> PipelineResult:
    """An optional trace callback receives a provisional outline during OCR."""
    return _run(image_path, city, output_path, debug_dir, options, progress, prior=None, trace=trace)


def complete_with_city(
    image_path: str | Path,
    prior: PipelineResult,
    city: str,
    *,
    output_path: str | Path | None = None,
    debug_dir: str | Path | None = None,
    options: PipelineOptions | None = None,
    progress: ProgressCallback | None = None,
) -> PipelineResult:
    """Finish a ``needs_city`` run with a user-supplied city.

    Reuses the prior extraction and OCR labels; only georeference and export
    are recomputed.
    """
    if prior.extraction is None:
        raise ValueError("prior result carries no extraction to reuse")
    return _run(image_path, city, output_path, debug_dir, options, progress, prior=prior)


def _run(
    image_path: str | Path,
    city: str | None,
    output_path: str | Path | None,
    debug_dir: str | Path | None,
    options: PipelineOptions | None,
    progress: ProgressCallback | None,
    *,
    prior: PipelineResult | None,
    trace: TraceCallback | None = None,
) -> PipelineResult:
    opts = options or PipelineOptions()
    emit = progress or (lambda stage, percent, detail: None)
    started = time.monotonic()
    timings: dict[str, float] = {}
    summary = _base_summary(image_path, city, timings)
    if prior is not None and prior.summary.get("not_to_scale"):
        # A detailed pass can recover a warning absent in the retained
        # labels. Supplying a city does not make that diagram to scale.
        summary["not_to_scale"] = True
    path = Path(image_path)
    debug = Path(debug_dir) if debug_dir is not None else None

    with ExitStack() as stack:
        emit("load", 5, "Reading image")
        try:
            normalized = path
            if is_svg_image(path):
                # Keep intermediates out of the input directory. Pixel hints
                # use native coordinates, including when resuming a prior fit.
                limit = 0 if opts.seed_point is not None else SVG_RASTER_MAX_DIMENSION
                if prior is not None:
                    limit = prior.summary.get("svg_max_dimension", limit)
                summary["svg_max_dimension"] = limit
                normalized = normalize_image_for_processing(
                    path, output_dir=debug or stack.enter_context(TemporaryDirectory()),
                    svg_max_dimension=limit,
                )
            # load_rgb composites alpha in memory, without a PNG round trip.
            rgb = load_rgb(normalized)
        except Exception as exc:
            return _failed_result("invalid_image", f"Could not read image: {exc}", summary=summary)
        timings["load_s"] = round(time.monotonic() - started, 3)
        height, width = rgb.shape[:2]
        summary.update(image_width=width, image_height=height)

        road_fit = None
        overview_crop = None
        detail_read = False
        if prior is None:
            emit("extract", 20, "Extracting boundary and reading labels")
            window = _road_window(rgb, opts)
            preview = window is not None or _use_road_preview(rgb, opts)
            if _can_preview(opts) and (window is None or window[2] < width):
                from .road_match import overview_window

                overview_crop = overview_window(rgb)
            # On small images, try the street field before expensive full OCR.
            # Keep the existing fast paths for larger, label-rich source maps.
            early_overview = overview_crop is not None and max(width, height) < 960
            # On tinted regional maps, the outline and freeway network can
            # independently establish the geometry before running OCR.
            start = time.monotonic()
            extraction = bordered_extraction(rgb, opts.simplify_px) if _can_preview(opts) else None
            if extraction is not None:
                from .road_match import fit_region

                timings["segment_s"] = round(time.monotonic() - start, 3)
                if trace:
                    trace(extraction)
                search_start = time.monotonic()
                candidate = fit_region(rgb, extraction.mask, city)
                if candidate and candidate.transform.confidence * extraction.confidence >= opts.min_confidence:
                    road_fit = candidate
                timings["road_region_s"] = round(time.monotonic() - search_start, 3)
            if road_fit is None and _can_preview(opts) and height > width * 1.3:
                probe = time.monotonic()
                card = _fit_card(rgb, opts, city)
                timings["card_s"] = round(time.monotonic() - probe, 3)
                if card:
                    extraction, road_fit = card
                    if trace:
                        trace(extraction)
            if road_fit is None:
                border = extraction
                extraction, labels, error = _extract(
                    normalized, rgb, opts, timings, preview=preview or early_overview, trace=trace,
                )
                # A filled mask often stops at the inside of the ink. Use
                # the measured pen center if both traces describe one zone.
                if border is not None and extraction is not None and extraction.contour_count == 1:
                    shared = np.count_nonzero(border.mask & extraction.mask)
                    # On thumbnails the rim alone can account for over
                    # ten percent of the area. Allow for that ink when
                    # the filled region is contained within the border.
                    filled = extraction.mask.sum()
                    if shared > .90 * filled and shared > .85 * border.mask.sum():
                        extraction = border
            else:
                labels, error = (), None
                timings["extract_s"] = round(time.monotonic() - start, 3)
            # A blank thumbnail would trigger an atlas-wide street search.
            # Small labels can still be readable at native resolution. For
            # filled zones, recover them before spending time on every city.
            paper = extraction is not None and _paper_zone(rgb, extraction)
            if extraction is not None and not paper and (preview or early_overview):
                paper = _printed_transit_diagram(rgb, extraction, labels) or _unscaled(labels)
            native_labels = None
            # Printed artwork can have a gray page and a colored fill. On
            # small thumbnails its fine legends vanish, leaving only one or
            # two large names. Read the native text before a global search.
            zone = extraction is not None and (extraction.diagnostics or {}).get("segmentation_engine") == "zone-fill"
            recover = zone and not city and (
                (early_overview and not preview and not labels)
                or ((early_overview or preview) and len(labels) <= 4 and _colored_ink(rgb))
            )
            if (paper and (preview or early_overview)) or recover:
                start = time.monotonic()
                if recover and not paper and max(width, height) <= 720 and min(width, height) >= 400:
                    native_labels = _read_labels(normalized, rgb, opts, preview=False, detail=True)
                    detail_read = True
                else:
                    native_labels = _read_labels(normalized, rgb, opts, preview=False)
                timings["ocr_retry_s"] = round(time.monotonic() - start, 3)
                if not paper and recover:
                    paper = _printed_transit_diagram(rgb, extraction, native_labels) or _unscaled(native_labels)
                if paper or len(native_labels) > 8:
                    labels = native_labels
                    preview = early_overview = False
                    if paper:
                        overview_crop = None
            if (
                extraction is not None and road_fit is None and _can_preview(opts)
                and max(width, height) < 960 and not paper and len(labels) <= 8
                and extraction.style == "overlay"
            ):
                from .street_consensus import fit_consensus

                start = time.monotonic()
                candidate = fit_consensus(rgb, labels, city)
                if candidate and candidate.transform.confidence * extraction.confidence >= opts.min_confidence:
                    road_fit = candidate
                key = "street_field_s" if road_fit else "consensus_s"
                timings[key] = round(time.monotonic() - start, 3)
            if (
                extraction is not None and road_fit is None and _can_preview(opts)
                and (extraction.diagnostics or {}).get("segmentation_engine") == "stroke"
            ):
                # On outlined maps the outside is often dimmed. Search the
                # visible streets inside the rim before trying displaced labels.
                from .road_match import fit_window

                start = time.monotonic()
                x, y, w, h = cv2.boundingRect(extraction.mask.view(np.uint8))
                dx, dy = w // 6, h // 6
                inner = (x + dx, y + dy, w - 2 * dx, h - 2 * dy)
                candidate = fit_window(rgb, labels, city, inner, outline=True)
                if candidate and candidate.transform.confidence * extraction.confidence >= opts.min_confidence:
                    road_fit = candidate
                timings["road_window_s"] = round(time.monotonic() - start, 3)
            if early_overview and extraction is not None and road_fit is None:
                from .road_match import fit_overview

                if extraction.style == "overlay":
                    start = time.monotonic()
                    candidate = fit_overview(rgb, labels, city, overview_crop)
                    if candidate and candidate.transform.confidence * extraction.confidence >= opts.min_confidence:
                        road_fit = candidate
                    timings["street_field_s"] = round(time.monotonic() - start, 3)
                overview_crop = None
                if road_fit is None and native_labels is not None:
                    labels = native_labels
                elif road_fit is None and not preview:
                    start = time.monotonic()
                    labels = _read_labels(normalized, rgb, opts, preview=False)
                    timings["ocr_retry_s"] = round(time.monotonic() - start, 3)
            if preview and extraction is not None and road_fit is None:
                # Overview thumbnails that retain multiple labels are
                # promising candidates for a full-resolution label fit.
                overview = window is not None and window[2] < width
                if extraction.style == "overlay" and not (overview and len(labels) >= 2):
                    from .road_match import fit_roads, fit_window

                    start = time.monotonic()
                    road_fit = fit_window(rgb, labels, city, window) if window else fit_roads(rgb, labels, city)
                    if window and not overview and not window[1] and (
                        road_fit is None or road_fit.transform.confidence < 0.74
                    ):
                        # A status bar or buttons may obscure the top of the map.
                        top = round(0.12 * window[3])
                        inner = (0, top, width, window[3] - top)
                        retry = fit_window(rgb, labels, city, inner)
                        if retry and (road_fit is None or retry.transform.confidence > road_fit.transform.confidence):
                            road_fit = retry
                    timings["road_preview_s"] = round(time.monotonic() - start, 3)
                if (
                    road_fit is None or road_fit.transform.confidence < 0.74
                    or road_fit.transform.confidence * extraction.confidence < opts.min_confidence
                ):
                    road_fit = None
                    if native_labels is not None:
                        labels = native_labels
                    else:
                        start = time.monotonic()
                        labels = _read_labels(normalized, rgb, opts, preview=False)
                        timings["ocr_retry_s"] = round(time.monotonic() - start, 3)
            summary["ocr_label_count"] = len(labels)
            if extraction is None:
                return _failed_result("no_boundary_found", str(error), summary=summary, labels=labels)
            # The probability cutoffs are specific to the packaged model.
            if (
                opts.seed_point is None and opts.target_rgb is None
                and opts.model_path is None and opts.model_threshold is None
                and _unsupported_map(extraction, labels, rgb)
            ):
                return _failed_result(
                    "no_boundary_found",
                    "No reliable service area found. Use a coverage map or select the region explicitly.",
                    summary=summary, labels=labels,
                )
        else:
            extraction, labels = prior.extraction, prior.labels or ()
            if extraction is None or extraction.mask.shape != (height, width):
                raise ValueError("prior extraction does not match the image dimensions")
            summary["ocr_label_count"] = len(labels)

        summary["extraction"] = _extraction_summary(extraction)
        emit("georeference", 55, "Fitting georeference" if city else "Inferring location and fitting georeference")
        return _georeference_and_export(
            normalized_path=normalized, source_path=path, rgb=rgb,
            extraction=extraction, labels=labels, city=city,
            output_path=Path(output_path) if output_path is not None else None,
            debug_dir=debug, options=opts, summary=summary, timings=timings,
            road_fit=road_fit, overview_crop=overview_crop, started=started, emit=emit,
            retry_ocr=prior is None and opts.allow_tesseract_fallback,
            detail_read=detail_read or prior is not None,
        )


def _letterboxed(rgb, x, y, w, h):
    height, width = rgb.shape[:2]
    if min(x, y, width - x - w, height - y - h) < 12:
        return False
    samples = (
        rgb[:y // 2:3, ::4], rgb[(height + y + h) // 2::3, ::4],
        rgb[::4, :x // 2:3], rgb[::4, (width + x + w) // 2::3],
    )
    return all(np.max(band) < 65 and np.ptp(band) < 12 for band in samples)


def _colored_ink(rgb):
    sample = rgb[::5, ::5]
    return bool(np.mean(np.max(sample, axis=2) < 60) > .003 and np.mean(np.ptp(sample, axis=2) > 32) > .10)


def _fit_card(rgb, opts, city):
    """Use a proposed crop only if both extraction and placement succeed."""
    from shapely.affinity import translate

    from .road_match import _in_image
    from .street_consensus import card_window, fit_card_detail, fit_consensus

    rect = card_window(rgb)
    if rect is None:
        return None
    x, y, w, h = rect
    frame = rgb[y:y + h, x:x + w]
    # Skip speculative atlas searches inside white print panels and
    # isolated flat-color fills. The full image can still match roads.
    sample = frame[::5, ::5]
    white = np.mean(np.min(sample, axis=2) >= 248)
    rich = np.mean(np.ptp(sample, axis=2) > 32)
    # A scan displayed in a letterbox has uniform bands on all four
    # sides. Keep real app cards with status text and controls eligible.
    if white > .20 or rich > .80 or _letterboxed(rgb, x, y, w, h):
        return None
    fit = fit_consensus(frame, (), city)
    detail = fit is None
    if detail and rich < .10:
        fit = fit_card_detail(frame, city)
        # A pale panel often has text with stronger contrast than the
        # streets. Require the full small-map support on those panels.
        if fit and sample.mean() >= 125 and fit.road_match.tie_points < 24:
            return None
    if fit is None:
        return None
    extraction = bordered_extraction(frame, opts.simplify_px)
    if extraction is None:
        try:
            extraction = segment_image(frame, simplify_px=opts.simplify_px)
        except ValueError:
            return None
    if detail and (extraction.diagnostics or {}).get("segmentation_engine") != "stroke":
        return None
    if (_unsupported_map(extraction, (), frame)
            or fit.transform.confidence * extraction.confidence < opts.min_confidence):
        return None
    full = np.zeros(rgb.shape[:2], dtype=bool)
    full[y:y + h, x:x + w] = extraction.mask
    return replace(extraction, mask=full, pixel_geometry=translate(extraction.pixel_geometry, x, y),
                   coverage_ratio=float(full.mean())), _in_image(fit, rect, rgb.shape[:2])


def _can_preview(opts: PipelineOptions) -> bool:
    return (
        opts.min_control_points <= 3 and opts.min_confidence <= 0.80
        and opts.seed_point is None and opts.target_rgb is None
        and opts.model_path is None and opts.model_threshold is None
    )


def _road_window(rgb: np.ndarray, opts: PipelineOptions) -> tuple[int, int, int, int] | None:
    """Choose a registration window without cropping segmentation or OCR."""
    h, w = rgb.shape[:2]
    if max(w, h) < 440 or min(w, h) < 0.35 * max(w, h) or not _can_preview(opts):
        return None
    sample = rgb[::max(1, h // 240), ::max(1, w // 180)]
    if h > 1.4 * w:
        # A tall screenshot can include a solid bottom sheet with a few
        # rows of controls. Look for runs of nearly uniform, dark rows.
        value = sample.max(axis=2)
        background = min(52, int(np.median(value[-24:])) + 7)
        dark = np.mean(value < background, axis=1) > 0.85
        middle = len(dark) // 2
        if dark[-30:].mean() > 0.60 and dark[middle // 2:middle].mean() < 0.10:
            # Text and small rotations interrupt solid rows. Find the
            # first dark row of a sustained run, allowing gaps.
            runs = np.convolve(dark.astype(int), np.ones(16), "valid")
            bars = dark[:len(runs)] & (runs >= 8)
            start = np.flatnonzero(bars[middle:])
            if start.size:
                step = max(1, h // 240)
                end = int(start[0] + middle) * step
                # Exclude headers, including a white inset in a dark map.
                header = np.mean(value[:middle // 2] > 235, axis=1) > 0.28
                if header[:5].all():
                    top = step * int(np.argmax(~header)) if not header.all() else 0
                else:
                    top = round(h * 0.09) if bars[0] else 0
                if end < 0.9 * h:
                    return 0, top, w, end - top
    # Wide overview maps can extend beyond the road atlas. Use a centered
    # sample to retain road detail and exclude legends around the edges.
    if max(w, h) >= 720 and min(h, w) >= 400 and w >= 0.9 * h and np.mean(sample.min(axis=2) > 220) > 0.38:
        if 0.12 < np.mean(np.ptp(sample, axis=2) > 115) < 0.45:
            x, y = round(0.22 * w), round(0.22 * h)
            return x, y, w - 2 * x, h - 2 * y
    return None


def _use_road_preview(rgb: np.ndarray, opts: PipelineOptions) -> bool:
    height, width = rgb.shape[:2]
    if (
        max(width, height) < 720 or min(height, width) < 0.65 * max(width, height)
        or not _can_preview(opts)
    ):
        return False
    sample = rgb[::max(1, height // 96), ::max(1, width // 96)]
    if np.mean(sample) >= 65 or np.mean(np.ptp(sample, axis=2) > 8) >= 0.10:
        return False
    low, high = np.percentile(sample[:, :, 1], [20, 90])
    return bool(high - low >= 28)


def _read_labels(
    path: Path, rgb: np.ndarray, opts: PipelineOptions, *, preview: bool, detail: bool = False,
) -> tuple[OcrLabel, ...]:
    limits = {"rapidocr_max_dimension": 352, "rapidocr_detector_limit_type": "max"} if preview else {}
    if detail:
        limits = {"rapidocr_detector_limit_side_len": 896}
    try:
        return tuple(extract_ocr_labels_from_rgb(
            str(path), rgb, allow_tesseract_fallback=False, cache=opts.ocr_cache, **limits,
        ))
    except Exception:
        return ()


def _extract(
    normalized_path: Path, rgb: np.ndarray, opts: PipelineOptions, timings: dict[str, float],
    *, preview: bool = False, trace: TraceCallback | None = None,
) -> tuple[ExtractionResult | None, tuple[OcrLabel, ...], Exception | None]:
    stage_start = time.monotonic()

    def segment() -> ExtractionResult:
        start = time.monotonic()
        try:
            result = segment_image(
                rgb,
                model_path=opts.model_path,
                simplify_px=opts.simplify_px,
                threshold=opts.model_threshold,
                hints=opts.extraction_hints(),
            )
        finally:
            timings["segment_s"] = round(time.monotonic() - start, 3)
        if trace:
            trace(result)
        return result

    with ThreadPoolExecutor(max_workers=1) as executor:
        extraction_future = executor.submit(segment)
        ocr_start = time.monotonic()
        labels = _read_labels(normalized_path, rgb, opts, preview=preview)
        timings["ocr_s"] = round(time.monotonic() - ocr_start, 3)
        extraction_error: Exception | None = None
        try:
            extraction = extraction_future.result()
        except ValueError as exc:
            extraction = None
            extraction_error = exc
    timings["extract_s"] = round(time.monotonic() - stage_start, 3)
    return extraction, labels, extraction_error


def _photographic_background(rgb: np.ndarray) -> bool:
    """Detect continuous-tone scenes without a dominant map palette.

    Applied only to unguided, low-evidence model masks with almost no text.
    Ignore black margins and white page backgrounds in the color histogram.
    """
    h, w = rgb.shape[:2]
    sample = rgb[::max(1, round(h / 170)), ::max(1, round(w / 170))]
    _, sat, value = cv2.split(cv2.cvtColor(sample, cv2.COLOR_RGB2HSV))
    visible = (value > 14) & ((value < 249) | (sat >= 8))
    size = np.count_nonzero(visible)
    if size < 0.5 * visible.size or np.count_nonzero(visible & (sat > 48)) < 0.25 * visible.size:
        return False
    colors = sample[visible].astype(np.uint16) >> 4
    codes = (colors[:, 0] << 8) | (colors[:, 1] << 4) | colors[:, 2]
    bins = np.bincount(codes, minlength=4096)
    return bool(
        bins.max() < 0.15 * size
        and np.count_nonzero(bins >= max(3, visible.size * 0.0004)) >= 96
        and np.partition(bins, -10)[-10:].sum() < 0.55 * size
    )


def _unsupported_map(
    extraction: ExtractionResult, labels: tuple[OcrLabel, ...], rgb: np.ndarray | None = None,
) -> bool:
    """A trip itinerary or small, diffuse prediction isn't evidence of coverage."""
    core = (extraction.diagnostics or {}).get("high_probability_fraction")
    if core is None:
        return False
    if (
        len(labels) <= 1 and core < 0.80 and rgb is not None
        and not extraction.diagnostics.get("outline_refined") and _photographic_background(rgb)
    ):
        return True
    if core < 0.05 and extraction.coverage_ratio < 0.04:
        return True
    text = " ".join(label.text.casefold() for label in labels)
    # An ordered risk legend plus multiple regions signals a thematic
    # map. A single neighborhood name such as High Point is insufficient.
    if extraction.contour_count >= 3 and re.search(r"\b(?:risk|hazard|vulnerability)\b", text):
        levels = set(re.findall(r"\b(?:low|moderate|medium|high|severe|extreme)\b", text))
        if len(levels) >= 3:
            return True
    if core >= 0.65:
        return False
    endpoint = re.search(r"\b(?:pick[ -]?up|drop[ -]?off)\b", text)
    trip = re.search(r"\b(?:cancel (?:ride|trip)|trip fare|ride receipt|plate [a-z0-9]{4,})\b", text)
    return bool(endpoint and trip)


def _write_previews(
    directory: Path, source: Path, rgb: np.ndarray, mask: np.ndarray, compact: bool,
) -> tuple[Path, Path]:
    # Scale only the display overlay. The downloadable mask stays pixel exact.
    mask_path = directory / "mask.png"
    write_mask_png(mask, mask_path)
    use_webp = compact and features.check("webp")
    overlay_path = directory / ("overlay.webp" if use_webp else "overlay.png")
    write_overlay_image(source, mask, overlay_path, rgb=rgb, max_dimension=1600 if compact else None)
    return mask_path, overlay_path


def _georeference_and_export(
    *,
    normalized_path: Path,
    source_path: Path,
    rgb: np.ndarray,
    extraction: ExtractionResult,
    labels: tuple[OcrLabel, ...],
    city: str | None,
    output_path: Path | None,
    debug_dir: Path | None,
    options: PipelineOptions,
    summary: dict[str, Any],
    timings: dict[str, float],
    started: float,
    emit: ProgressCallback,
    retry_ocr: bool,
    detail_read: bool = False,
    road_fit: GeoreferenceResult | None = None,
    overview_crop: tuple[int, int, int, int] | None = None,
) -> PipelineResult:
    height, width = rgb.shape[:2]
    stage_start = time.monotonic()

    def fit() -> GeoreferenceResult | None:
        return georeference_from_labels(
            list(labels), str(normalized_path), city, width, height,
            rgb=rgb, min_control_points=options.min_control_points,
        )

    def local_fit() -> GeoreferenceResult | None:
        result = fit()
        if result is None and not city:
            from .place_match import fit_place_labels

            result = fit_place_labels(labels, width, height, options.min_control_points)
        return result

    def rescue(
        labels: tuple[OcrLabel, ...],
        details: dict[str, Any],
        deadline: float = float("inf"),
        checkpoint: Future[GeoreferenceResult] | None = None,
    ) -> tuple[GeoreferenceResult | None, tuple[OcrLabel, ...]]:
        georeference = _road_search_fallback(rgb, extraction, labels, city)
        if time.monotonic() >= deadline:
            return georeference, labels
        if checkpoint is not None and georeference is not None:
            # This fit is already usable if optional refinement runs long.
            # The usual export confidence checks still apply.
            checkpoint.set_result(georeference)
        fallback_score = _full_resolution_road_score(rgb, georeference, labels, city)
        if time.monotonic() < deadline and (georeference is None or fallback_score < ROAD_RESCUE_MIN_SCORE):
            # Retry the detector at a larger scale when the first pass missed
            # small street names. Only replace a fit with stronger road evidence.
            dense_labels = _dense_label_retry(normalized_path, rgb, labels, options)
            if dense_labels is not None and time.monotonic() < deadline:
                details["ocr_dense_retry_label_count"] = len(dense_labels)
                dense = georeference_from_labels(
                    list(dense_labels),
                    str(normalized_path),
                    city,
                    width,
                    height,
                    rgb=rgb,
                    min_control_points=options.min_control_points,
                )
                if dense is None and time.monotonic() < deadline:
                    dense = _road_search_fallback(rgb, extraction, dense_labels, city)
                if dense is not None and (
                    georeference is None
                    or _full_resolution_road_score(rgb, dense, dense_labels, city)
                    >= fallback_score + DENSE_RETRY_MIN_SCORE_GAIN
                ):
                    georeference = dense
                    labels = dense_labels
                    details["ocr_label_count"] = len(labels)
        return georeference, labels

    paper = _paper_zone(rgb, extraction)
    unscaled = bool(summary.get("not_to_scale")) or _unscaled(labels)
    diagram = unscaled or _printed_transit_diagram(rgb, extraction, labels)
    # Illustrated zones can have colored margins or gray basemaps and
    # no legend. Let their own landmarks propose a reviewable placement.
    dense_zone = (
        len(labels) >= 18 and (extraction.diagnostics or {}).get("segmentation_engine") == "zone-fill"
    )
    proposal = None
    if unscaled:
        summary["not_to_scale"] = True
        road_fit = None
    cacheable = True
    try:
        # Complete the entire local fit before a single live request. A
        # per-request policy also reaches nested place and geocode workers.
        with local_lookups():
            georeference = None if unscaled else road_fit
            tried_local = False
            if georeference is None and dense_zone and not (paper or diagram):
                # Preserve established geographic fits on labeled city maps.
                georeference = local_fit()
                tried_local = True
            if georeference is None and (paper or diagram or dense_zone) and len(labels) >= 4:
                from .civic import fit_landmarks, find_markers
                from .landmarks import locate

                start = time.monotonic()
                markers = find_markers(rgb)
                atlas = locate(rgb, labels, city, options.min_control_points, markers=markers)
                civic = None if unscaled else fit_landmarks(rgb, labels, city, options.min_control_points, markers=markers)
                if atlas and (unscaled or atlas.transform.source == "landmark-review"):
                    proposal, atlas = atlas, None
                conflict = False
                if civic and atlas:
                    # Preserve the postal town when a regional fit corroborates
                    # the civic sites. Never assign the name to a distant fit.
                    from .georef_transform import pixel_to_lonlat, lonlat_to_mercator

                    def center(fit):
                        xy = pixel_to_lonlat(width/2, height/2, width, height, fit.transform)
                        return np.array(lonlat_to_mercator(*xy))

                    difference = np.linalg.norm(center(civic) - center(atlas))
                    if difference > .06 * min(height, width) * civic.transform.meters_per_pixel:
                        conflict = True
                        proposal, civic, atlas = atlas, None, None
                    elif len(atlas.control_points) > len(civic.control_points):
                        atlas = georeference_result_with_city(atlas, civic.transform.city)
                    else:
                        atlas = None
                candidate = atlas or civic
                if proposal and not (unscaled or conflict or candidate) and _can_preview(options):
                    from .road_match import confirm_landmarks

                    candidate = confirm_landmarks(rgb, proposal)
                if (
                    not proposal and not candidate and diagram and options.allow_manual_placement
                    and not detail_read and len(labels) >= 10
                    and (len(labels) >= 48 or unscaled or _colored_ink(rgb))
                    and min(height, width) < 880 and max(height, width) <= 2 * min(height, width)
                ):
                    # A second sampling scale can separate names touching
                    # roads. Restrict it to unresolved diagrams and require
                    # a human review of every placement recovered here.
                    detail = _read_labels(normalized_path, rgb, options, preview=False, detail=True)
                    if _unscaled(detail):
                        unscaled = True
                        summary["not_to_scale"] = True
                    if detail:
                        proposal = locate(rgb, detail, city, options.min_control_points, markers=markers)
                        if proposal:
                            labels = detail
                            summary["ocr_label_count"] = len(labels)
                if proposal and (paper or dense_zone):
                    diagram = True
                if candidate and candidate.transform.confidence * extraction.confidence >= options.min_confidence:
                    georeference = candidate
                timings["landmarks_s"] = round(time.monotonic() - start, 3)
            # On schematics keep a reviewable draft. A street or destination
            # name alone must never place the entire service area.
            if georeference is None and not unscaled and not proposal and not tried_local:
                georeference = local_fit()
            if road_fit and "street_field_s" in timings and len(labels) >= 3:
                from .road_match import corroborate

                label_fit = local_fit()
                if label_fit:
                    joint = corroborate(road_fit, label_fit, width, height)
                    if joint and joint.transform.confidence * extraction.confidence >= options.min_confidence:
                        georeference = joint
            # A local road refinement can inherit a bad rotation from a
            # sparse label fit. Verify it independently just like a raw
            # label fit. Preserve strong fits and pure road registrations.
            if not diagram and road_fit is None and overview_crop is not None and extraction.style == "overlay" and (
                georeference is None or (
                    (georeference.road_match is None or georeference.control_points) and (
                        len(georeference.control_points) < 6 or georeference.transform.confidence < 0.84
                        or abs(georeference.transform.rotation_radians) > 0.04
                    )
                )
            ):
                from .road_match import fit_overview

                start = time.monotonic()
                candidate = fit_overview(rgb, labels, city, overview_crop)
                if candidate and candidate.transform.confidence * extraction.confidence >= options.min_confidence:
                    georeference = candidate
                timings["street_field_s"] = round(time.monotonic() - start, 3)
            if (
                not diagram and georeference is not None and georeference.road_match is None
                and options.min_control_points <= 3 and len(georeference.control_points) <= 4
                and abs(georeference.transform.rotation_radians) > 0.07
            ):
                # A few displaced labels can imply a large artificial rotation.
                # Only override it with a well distributed independent match.
                from .road_match import fit_roads

                check = fit_roads(rgb, labels, city or georeference.transform.city)
                if (
                    check is not None and check.road_match is not None
                    and check.road_match.tie_points >= 10 and check.road_match.score >= 0.55
                ):
                    georeference = check
            if georeference is None and not diagram and options.min_control_points <= 3:
                from .road_match import fit_roads

                georeference = fit_roads(rgb, labels, city)
            if georeference is None and not diagram and _can_preview(options) and "consensus_s" not in timings:
                from .street_consensus import fit_consensus

                start = time.monotonic()
                candidate = fit_consensus(rgb, labels, city, exhaustive=True)
                if candidate and candidate.transform.confidence * extraction.confidence >= options.min_confidence:
                    georeference = candidate
                timings["consensus_s"] = round(time.monotonic() - start, 3)
            if georeference is None and not diagram and _can_preview(options):
                from .street_consensus import fit_inset

                start = time.monotonic()
                candidate = fit_inset(rgb, labels, city)
                if candidate and candidate.transform.confidence * extraction.confidence >= options.min_confidence:
                    georeference = candidate
                timings["street_inset_s"] = round(time.monotonic() - start, 3)
            if georeference is None and not diagram and retry_ocr:
                retry_start = time.monotonic()
                try:
                    extra = supplement_sparse_labels(normalized_path, labels, (height, width))
                except (OSError, ValueError):
                    extra = labels
                if extra != labels:
                    labels = extra
                    summary["ocr_label_count"] = len(labels)
                    timings["ocr_retry_s"] = round(time.monotonic() - retry_start, 3)
                    georeference = local_fit()
        summary["live_lookups_enabled"] = False
        if georeference is None and not unscaled and not (diagram and (proposal or len(labels) >= 20)):
            # Route destinations and service legends frequently name another
            # city. Avoid sending diagram labels through open-ended live search.
            if network_blocked() or LOOKUP_SECONDS == 0 or (diagram and not city):
                with local_lookups():
                    georeference, labels = rescue(labels, summary)
            else:
                summary["live_lookups_enabled"] = True
                with live_lookups(LOOKUP_SECONDS) as budget:
                    checkpoint: Future[GeoreferenceResult] = Future()

                    # A provider can block beyond its socket timeout. Keep
                    # retries and summary changes private until the fit wins.
                    def live_fit():
                        details: dict[str, Any] = {}
                        result = fit()
                        active_labels = labels
                        if result is None and time.monotonic() < budget.deadline:
                            result, active_labels = rescue(labels, details, budget.deadline, checkpoint)
                        return result, active_labels, details

                    outcome = budget.run(live_fit)
                    if outcome is None:
                        summary["live_lookup_timeout"] = True
                        if checkpoint.done():
                            georeference = checkpoint.result()
                    else:
                        georeference, labels, details = outcome
                        summary.update(details)
                cacheable = not budget.failed
    except Exception as exc:
        summary["georeference_error"] = str(exc)
        return _failed_result(
            "georeference_error",
            f"Georeferencing failed: {exc}",
            summary=summary,
            extraction=extraction,
            labels=labels,
            cacheable=False,
        )
    timings["georeference_s"] = round(time.monotonic() - stage_start, 3)

    if georeference is None:
        if city is not None and not options.allow_manual_placement:
            return _failed_result(
                "georeference_failed_with_city",
                "Could not fit a reliable georeference even with the provided city. "
                "The screenshot may not contain enough readable map labels.",
                summary=summary,
                extraction=extraction,
                labels=labels,
                cacheable=cacheable,
            )
        with local_lookups():
            detail = _needs_city_detail(labels, city)
        from shapely.geometry import mapping

        if proposal:
            transform = proposal.transform
            summary["suggested_placement"] = {
                "city": transform.city,
                "origin_lon": transform.lon, "origin_lat": transform.lat,
                "origin_x_ratio": transform.origin_x_ratio, "origin_y_ratio": transform.origin_y_ratio,
                "meters_per_pixel": transform.meters_per_pixel,
                "rotation_degrees": float(np.degrees(transform.rotation_radians)),
                "matches": len(proposal.control_points),
            }
        summary["needs_city"] = detail.to_dict()
        summary["pixel_geometry"] = mapping(extraction.pixel_geometry)
        summary["status"] = "needs_city"
        mask_path = overlay_path = None
        if debug_dir is not None:
            # The caller will show the extracted boundary while prompting for
            # a city, so the debug artifacts are written even without a fit.
            mask_path, overlay_path = _write_previews(
                debug_dir, normalized_path, rgb, extraction.mask, options.compact_preview,
            )
        summary["total_s"] = round(time.monotonic() - started, 3)
        return PipelineResult(
            status="needs_city",
            reason=detail.reason,
            summary=summary,
            extraction=extraction,
            labels=labels,
            needs_city=detail,
            cacheable=cacheable,
            mask_path=mask_path,
            overlay_path=overlay_path,
        )

    if not city and georeference.transform.city == "Inferred map area":
        from .place_match import inferred_area_name

        name = inferred_area_name(georeference.control_points)
        if name:
            georeference = georeference_result_with_city(georeference, name)
    if georeference.control_points and georeference.transform.source not in {"ocr-georeference:civic-markers", "osm-landmark-markers", "osm-landmarks+streets"} and (
        extraction.style == "overlay" or (extraction.style == "model-mask" and _can_preview(options))
    ):
        from .road_match import refine_label_fit

        refinement_start = time.monotonic()
        refined = refine_label_fit(rgb, georeference)
        if (len(refined.control_points) >= options.min_control_points
                or (_can_preview(options) and not refined.control_points and refined.road_match)):
            if refined.transform.confidence * extraction.confidence >= options.min_confidence:
                georeference = refined
        timings["atlas_refine_s"] = round(time.monotonic() - refinement_start, 3)
    transform = georeference.transform
    combined_confidence = round(float(extraction.confidence) * float(transform.confidence), 3)
    summary["georeference"] = {
        "source": transform.source,
        "city": transform.city,
        "confidence": transform.confidence,
        "control_points": len(georeference.control_points),
        "residual_median_m": round(georeference.residual_median_m, 1),
        "residual_p90_m": round(georeference.residual_p90_m, 1),
        "meters_per_pixel": transform.meters_per_pixel,
        "rotation_degrees": round(transform.rotation_radians * 180.0 / np.pi, 3),
    }
    if georeference.road_match is not None:
        info = summary["georeference"]
        info["road_score"] = round(georeference.road_match.score, 4)
        info["road_tie_points"] = georeference.road_match.tie_points
    summary["combined_confidence"] = combined_confidence
    if options.min_confidence > 0 and combined_confidence < options.min_confidence:
        return _failed_result(
            "low_confidence",
            f"Combined confidence {combined_confidence} is below the required minimum "
            f"{options.min_confidence}.",
            summary=summary,
            extraction=extraction,
            labels=labels,
            georeference=georeference,
            cacheable=cacheable,
        )

    emit("export", 90, "Writing artifacts")
    export_started = time.monotonic()
    geojson = feature_collection(
        extraction,
        width,
        height,
        transform,
        str(source_path),
        city or "",
    )
    mask_path = overlay_path = None
    if output_path is not None:
        write_geojson(geojson, output_path)
    if debug_dir is not None:
        mask_path, overlay_path = _write_previews(
            debug_dir, normalized_path, rgb, extraction.mask, options.compact_preview,
        )
    timings["export_s"] = round(time.monotonic() - export_started, 3)
    summary["status"] = "complete"
    summary["city"] = transform.city
    summary["target_selection_confidence"] = target_selection_confidence(extraction)
    summary["total_s"] = round(time.monotonic() - started, 3)
    emit("complete", 100, "Boundary complete")
    return PipelineResult(
        status="complete",
        cacheable=cacheable,
        reason=None,
        summary=summary,
        geojson=geojson,
        extraction=extraction,
        labels=labels,
        georeference=georeference,
        output_path=output_path,
        mask_path=mask_path,
        overlay_path=overlay_path,
    )


ROAD_SEARCH_MAX_DIMENSION = 500
# Dense OCR retry: only worth it when the default detector downscaled the
# image substantially, and only kept when it reads more labels.
DENSE_OCR_MIN_DOWNSCALE = 1.5
# Road refinement of a north-up label-anchor fit. Street and neighbourhood
# geocodes sit wherever the geocoder puts the name, not where the label is
# drawn, so the anchor fit's scale can be off by a third. The road refiner
# only searches about ±12% scale around its seed, so seed it across a
# geometric range of scales (scaled about the image centre) and keep the
# best road match.
ROAD_SEED_SCALE_MULTIPLIERS = tuple(float(m) for m in np.geomspace(0.7, 1.6, 8))
ROAD_RESCUE_MIN_SCORE = 0.85
DENSE_RETRY_MIN_SCORE_GAIN = 0.05
RESCUE_MAX_ROTATION_DEGREES = 8.0
RESCUE_MIN_METERS_PER_PIXEL = 1.5
RESCUE_MAX_METERS_PER_PIXEL = 120.0
RESCUE_MAX_LABEL_ERROR_FRACTION = 0.15
RESCUE_MAX_CITY_DISTANCE_M = 80_000.0


def _label_anchors(
    labels: tuple[OcrLabel, ...],
    city_center_mercator: tuple[float, float] | None,
    city_query: str = "",
) -> list[tuple[OcrLabel, tuple[float, float], bool]]:
    """Geocoded label anchors near the candidate city.

    Each entry is (label, mercator, is_city_label). Ambiguous names are
    resolved by choosing the geocode candidate nearest the inferred city —
    a map of Orlando means "Conway" is the Orlando neighborhood, not the
    Arkansas city. City-name labels are flagged: their drawn position is
    cartographic, not geographic, so they validate but never fit.
    """
    from .geocoder import geocode

    city_tokens = {token for token in city_query.lower().replace(",", " ").split() if len(token) > 2}
    anchors: list[tuple[OcrLabel, tuple[float, float], bool]] = []
    for label in labels:
        text = label.text.strip()
        if len(text) < 4 or not any(ch.isalpha() for ch in text):
            continue
        try:
            results = geocode(text, limit=5)
        except Exception:
            continue
        if not results:
            continue
        best: tuple[float, tuple[float, float]] | None = None
        for result in results:
            mercator = result.mercator
            if city_center_mercator is None:
                best = (0.0, mercator)
                break
            distance = float(
                np.hypot(mercator[0] - city_center_mercator[0], mercator[1] - city_center_mercator[1])
            )
            if distance <= RESCUE_MAX_CITY_DISTANCE_M and (best is None or distance < best[0]):
                best = (distance, mercator)
        if best is None:
            continue
        label_tokens = {token for token in text.lower().split() if len(token) > 2}
        is_city_label = bool(city_tokens and city_tokens & label_tokens)
        anchors.append((label, best[1], is_city_label))
    return anchors


def _north_up_anchor_fit(
    anchors: list[tuple[OcrLabel, tuple[float, float], bool]],
    width: int,
    height: int,
    city: str,
) -> GeoreferenceResult | None:
    """Least-squares north-up similarity fit from geocoded label anchors.

    Screenshots of coverage maps are north-up; locking rotation to zero
    makes two anchors sufficient and immune to the rotated local optima the
    road search can fall into. City-name labels are excluded (their drawn
    position is arbitrary)."""
    from .georef_transform import mercator_to_lonlat

    fitting = [(label, mercator) for label, mercator, is_city in anchors if not is_city]
    if len(fitting) < 2:
        return None
    pixels = np.array([[label.x, -label.y] for label, _ in fitting])
    mercs = np.array([list(mercator) for _, mercator in fitting])
    spread = float(np.hypot(*(pixels.max(axis=0) - pixels.min(axis=0))))
    if spread < 0.12 * float(np.hypot(width, height)):
        return None
    # Solve merc = origin + pixel * mpp in least squares over both axes.
    pixel_deltas = pixels - pixels.mean(axis=0)
    merc_deltas = mercs - mercs.mean(axis=0)
    denominator = float((pixel_deltas**2).sum())
    if denominator <= 0:
        return None
    mpp = float((pixel_deltas * merc_deltas).sum() / denominator)
    if not RESCUE_MIN_METERS_PER_PIXEL <= mpp <= RESCUE_MAX_METERS_PER_PIXEL:
        return None
    origin = mercs.mean(axis=0) - pixels.mean(axis=0) * mpp
    residuals = np.hypot(*(mercs - (origin + pixels * mpp)).T)
    lon, lat = mercator_to_lonlat(float(origin[0]), float(origin[1]))
    transform = GeoreferenceTransform(
        city=city,
        lon=lon,
        lat=lat,
        origin_x_ratio=0.0,
        origin_y_ratio=0.0,
        meters_per_pixel=mpp,
        rotation_radians=0.0,
        confidence=0.58,
        source="label-anchors:north-up-fit",
    )
    return GeoreferenceResult(
        transform=transform,
        control_points=[],
        residual_median_m=float(np.median(residuals)),
        residual_p90_m=float(np.quantile(residuals, 0.9)),
    )


def _mercator_to_pixel(
    mercator: tuple[float, float],
    width: int,
    height: int,
    transform,
) -> tuple[float, float]:
    import math

    from .georef_transform import lonlat_to_mercator

    origin_x = transform.origin_x_ratio * width
    origin_y = transform.origin_y_ratio * height
    origin_merc = lonlat_to_mercator(transform.lon, transform.lat)
    rx = (mercator[0] - origin_merc[0]) / transform.meters_per_pixel
    ry = (mercator[1] - origin_merc[1]) / transform.meters_per_pixel
    cos_r = math.cos(transform.rotation_radians)
    sin_r = math.sin(transform.rotation_radians)
    px = rx * cos_r + ry * sin_r
    py = -rx * sin_r + ry * cos_r
    return px + origin_x, origin_y - py


def _rescue_fit_is_sane(
    result: GeoreferenceResult,
    anchors: list[tuple[OcrLabel, tuple[float, float], bool]],
    width: int,
    height: int,
) -> bool:
    transform = result.transform
    rotation_degrees = abs(transform.rotation_radians) * 180.0 / np.pi
    if rotation_degrees > RESCUE_MAX_ROTATION_DEGREES:
        return False
    if not RESCUE_MIN_METERS_PER_PIXEL <= transform.meters_per_pixel <= RESCUE_MAX_METERS_PER_PIXEL:
        return False
    if anchors:
        diagonal = float(np.hypot(width, height))
        errors = []
        for label, mercator, _is_city in anchors:
            px, py = _mercator_to_pixel(mercator, width, height, transform)
            errors.append(float(np.hypot(px - label.x, py - label.y)))
        if float(np.median(errors)) > RESCUE_MAX_LABEL_ERROR_FRACTION * diagonal:
            return False
    return True


def _paper_zone(rgb: np.ndarray, extraction: ExtractionResult, minimum: float = 1/3) -> bool:
    # White borders around a street map are common. Require substantial
    # paper inside the non-black page unless a legend corroborates it.
    if (extraction.diagnostics or {}).get("segmentation_engine") not in {"zone-fill", "tap-fill"}:
        return False
    sample = rgb[::4, ::4]
    bright = np.min(sample, axis=2) >= 248
    return bool(bright.sum() >= minimum * max(1, np.sum(np.max(sample, axis=2) > 60)))


def _unscaled(labels):
    # OCR often collapses spaces in narrow legends or splits the warning
    # across two lines. Require both fragments to be near one another.
    words = [(re.sub("[^a-z]", "", l.text.lower()), l) for l in labels if l.confidence >= 70]
    # A thin initial s is easily lost next to a line break in "to scale".
    if any("nottoscale" in word or "mapnottocale" in word or "norepresentalaescala" in word for word, _ in words):
        return True
    for word, label in words:
        if not word.endswith(("mapnot", "not", "norepresenta")):
            continue
        for other, second in words:
            if other.startswith(("toscale", "laescala")) and (
                abs(label.x-second.x) < max(label.width, second.width)
                and 0 < second.y-label.y < 3*max(label.height, second.height)
            ):
                return True
    return False


def _printed_transit_diagram(rgb: np.ndarray, extraction: ExtractionResult, labels: tuple[OcrLabel, ...]) -> bool:
    # On printed service maps a large white page, route keys and callouts can
    # dominate a correlation against a city-wide road grid.
    text = " ".join(label.text for label in labels)
    # A transit legend can also sit over a gray basemap with almost no paper.
    if re.search(
        r"\b(?:transit\s*cent(?:er|re)|on\s*demand|go\s*link|via\s*link|pace\s*connect|metro\s*rail|"
        r"see\s*inset\s*map|zonas?\s*de\s*servicio|rutas?\s*de\s*\w+|autobuses|transportation\s*center)\b",
        text, re.I,
    ):
        return True
    if (len(labels) >= 18 and (extraction.diagnostics or {}).get("segmentation_engine") == "zone-fill"
            and any(re.fullmatch(r"(?:[a-z ]{1,5}\s+)?lin\s*k", label.text.strip(), re.I) for label in labels)):
        return True
    if len(labels) >= 40 and _paper_zone(rgb, extraction) and re.search(
        r"\b(?:station|hacia|servicio|bus|transit|pick\s*up)\b", text, re.I
    ):
        return True
    if not re.search(
        r"\b(?:route\s*\d+|service\s*(?:area|zone)|transit|metro\s*rail|bus\s*stop|pick\s*up)\b",
        text, re.IGNORECASE,
    ):
        return False
    return _paper_zone(rgb, extraction, minimum=.14)


def _road_search_fallback(
    rgb: np.ndarray,
    extraction: ExtractionResult,
    labels: tuple[OcrLabel, ...],
    city: str | None,
) -> GeoreferenceResult | None:
    try:
        contexts = resolve_city_contexts(list(labels), city)
    except Exception:
        return None
    candidates = [city] if city else [context.query for context in contexts[:2]]
    if not candidates:
        return None
    height, width = rgb.shape[:2]
    anchors = _label_anchors(labels, contexts[0].center.mercator, candidates[0]) if contexts else []

    # A north-up anchor fit beats road matching whenever at least two solid
    # geocoded neighborhood labels exist (three is the standard fit's
    # minimum, which already declined). Rotation is locked to zero — these
    # screenshots are north-up — making the fit immune to the rotated
    # optima the road search can fall into.
    north_up = _north_up_anchor_fit(anchors, width, height, candidates[0])
    if north_up is not None and _rescue_fit_is_sane(north_up, anchors, width, height):
        refined = _road_refined_anchor_fit(rgb, north_up, contexts[0].center, anchors) if contexts else None
        return refined if refined is not None else north_up

    # Preserve label anchors, but don't search for a road-only placement on
    # a schematic. Dense OCR can still supply better anchors on the next pass.
    if _printed_transit_diagram(rgb, extraction, labels) or (
        not city and (extraction.diagnostics or {}).get("segmentation_engine") in {"zone-fill", "tap-fill"} and not anchors
    ):
        return None

    # The road-structure search works on low-resolution street grids (its
    # line-feature matcher only activates below ~520 px), so search on a
    # downscaled copy and rescale the fitted transform back to source pixels.
    import cv2
    from dataclasses import replace as dataclass_replace

    from shapely.affinity import scale as scale_geometry

    factor = min(1.0, ROAD_SEARCH_MAX_DIMENSION / max(height, width))
    if factor < 1.0:
        small = cv2.resize(
            rgb,
            (max(1, round(width * factor)), max(1, round(height * factor))),
            interpolation=cv2.INTER_AREA,
        )
        geometry = scale_geometry(extraction.pixel_geometry, xfact=factor, yfact=factor, origin=(0, 0))
        pixel_scale = small.shape[1] / float(width)
    else:
        small = rgb
        geometry = extraction.pixel_geometry
        pixel_scale = 1.0

    for index, candidate in enumerate(candidates):
        try:
            if city:
                result = georeference_from_city_context(small, candidate, geometry)
            else:
                result = georeference_from_city_context(small, candidate, geometry, city_center=contexts[index].center)
        except Exception:
            continue
        if result is None:
            continue
        transform = dataclass_replace(
            result.transform,
            meters_per_pixel=result.transform.meters_per_pixel * pixel_scale,
        )
        rescued = GeoreferenceResult(
            transform=transform,
            control_points=result.control_points,
            residual_median_m=result.residual_median_m,
            residual_p90_m=result.residual_p90_m,
        )
        # Road matching can converge to rotated or mis-scaled optima; a fit
        # that disagrees with where geocoded labels actually sit is wrong.
        if not _rescue_fit_is_sane(rescued, anchors, width, height):
            continue
        return rescued
    return None


def _full_resolution_road_score(
    rgb: np.ndarray,
    georeference: GeoreferenceResult | None,
    labels: tuple[OcrLabel, ...],
    city: str | None,
) -> float:
    """How well a fit lays OSM roads onto the screenshot's road strokes (0-1)."""
    if georeference is None:
        return 0.0
    if georeference.road_match is not None:
        return float(georeference.road_match.score)
    from .osm_roads import (
        ROAD_MATCH_MAX_POINTS,
        feature_score_image,
        image_feature_distance,
        load_road_points,
        sample_road_points,
        score_georeference_transform_on_score_image,
    )

    try:
        contexts = resolve_city_contexts(list(labels), city)
        bbox = contexts[0].center.bbox if contexts else None
        if bbox is None:
            return 0.0
        road_points = load_road_points(bbox)
        if road_points.size == 0:
            return 0.0
        road_points = sample_road_points(road_points, max_points=ROAD_MATCH_MAX_POINTS).astype(np.float32, copy=False)
        score, count = score_georeference_transform_on_score_image(
            road_points,
            feature_score_image(image_feature_distance(rgb)),
            georeference.transform,
        )
    except Exception:
        return 0.0
    return float(score) if count >= 1000 else 0.0


def _dense_label_retry(
    normalized_path: Path,
    rgb: np.ndarray,
    labels: tuple[OcrLabel, ...],
    options: PipelineOptions,
) -> tuple[OcrLabel, ...] | None:
    detector_side = min(max(rgb.shape[:2]), RAPIDOCR_MAX_DIMENSION)
    if detector_side < DENSE_OCR_MIN_DOWNSCALE * RAPIDOCR_DET_LIMIT_SIDE_LEN:
        return None
    try:
        dense = extract_ocr_labels_from_rgb(
            str(normalized_path),
            rgb,
            rapidocr_detector_limit_side_len=detector_side,
            allow_tesseract_fallback=options.allow_tesseract_fallback,
            cache=options.ocr_cache,
        )
    except Exception:
        return None
    return tuple(dense) if len(dense) > len(labels) else None


def _road_refined_anchor_fit(
    rgb: np.ndarray,
    anchor_fit: GeoreferenceResult,
    city_center,
    anchors: list[tuple[OcrLabel, tuple[float, float], bool]],
) -> GeoreferenceResult | None:
    """Sharpen a rough north-up anchor fit against OSM road geometry."""
    from dataclasses import replace as dataclass_replace

    from .georef_transform import lonlat_to_mercator, mercator_to_lonlat, pixel_to_lonlat
    from .osm_roads import image_feature_distance, refine_transform_with_osm_roads

    if getattr(city_center, "bbox", None) is None:
        return None
    height, width = rgb.shape[:2]
    seed = anchor_fit.transform
    try:
        feature_distance = image_feature_distance(rgb)
        center_x, center_y = lonlat_to_mercator(*pixel_to_lonlat(width / 2.0, height / 2.0, width, height, seed))
        best = None
        for multiplier in ROAD_SEED_SCALE_MULTIPLIERS:
            mpp = seed.meters_per_pixel * multiplier
            lon, lat = mercator_to_lonlat(center_x - (width / 2.0) * mpp, center_y + (height / 2.0) * mpp)
            match = refine_transform_with_osm_roads(
                rgb,
                city_center,
                dataclass_replace(seed, lon=lon, lat=lat, meters_per_pixel=mpp),
                feature_distance=feature_distance,
            )
            if match is not None and (best is None or match.score > best.score):
                best = match
    except Exception:
        return None
    if best is None or best.score < ROAD_RESCUE_MIN_SCORE:
        return None
    refined = GeoreferenceResult(
        transform=dataclass_replace(
            best.transform,
            confidence=max(seed.confidence, min(0.8, seed.confidence + (best.score - ROAD_RESCUE_MIN_SCORE) + 0.1)),
            source="label-anchors:north-up-fit+osm-road-refine",
        ),
        control_points=anchor_fit.control_points,
        residual_median_m=anchor_fit.residual_median_m,
        residual_p90_m=anchor_fit.residual_p90_m,
        road_match=best,
    )
    if not _rescue_fit_is_sane(refined, anchors, width, height):
        return None
    return refined


def _needs_city_detail(labels: tuple[OcrLabel, ...], city: str | None) -> NeedsCityDetail:
    contexts = resolve_city_contexts(list(labels), city)
    reason: Literal["no_city_context", "georeference_failed"] = (
        "no_city_context" if not contexts else "georeference_failed"
    )
    ranked = sorted(labels, key=lambda label: label.confidence, reverse=True)
    samples: list[str] = []
    for label in ranked:
        text = label.text.strip()
        if text and text not in samples:
            samples.append(text)
        if len(samples) >= NEEDS_CITY_SAMPLE_LABELS:
            break
    return NeedsCityDetail(
        reason=reason,
        ocr_label_count=len(labels),
        sample_labels=tuple(samples),
    )


def _extraction_summary(extraction: ExtractionResult) -> dict[str, Any]:
    diagnostics = extraction.diagnostics or {}
    return {
        "engine": diagnostics.get("segmentation_engine", extraction.style),
        "style": extraction.style,
        "coverage_ratio": round(extraction.coverage_ratio, 6),
        "contour_count": extraction.contour_count,
        "confidence": extraction.confidence,
    }


def _base_summary(
    image_path: str | Path,
    city: str | None,
    timings: dict[str, float],
) -> dict[str, Any]:
    return {
        "image": str(image_path),
        "city_input": city,
        "timings": timings,
        "status": "in_progress",
    }


def _failed_result(
    reason: str,
    message: str,
    *,
    summary: dict[str, Any],
    extraction: ExtractionResult | None = None,
    labels: tuple[OcrLabel, ...] = (),
    georeference: GeoreferenceResult | None = None,
    cacheable: bool = True,
) -> PipelineResult:
    summary = dict(summary)
    summary["status"] = "failed"
    summary["reason"] = reason
    summary["message"] = message
    return PipelineResult(
        status="failed",
        reason=reason,
        summary=summary,
        extraction=extraction,
        labels=tuple(labels),
        georeference=georeference,
        cacheable=cacheable,
    )
