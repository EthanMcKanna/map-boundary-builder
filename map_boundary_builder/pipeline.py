"""Trace several plausible objects once and register the underlying map once.

The selected boundary and its placement are independent decisions. Retain
the original pixels and observations for either kind of user correction.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cache, cached_property
from math import degrees
from pathlib import Path
from typing import Any, Literal

import _boundary_native as native
import cv2
import numpy as np
import shapely
from PIL import features
from shapely.geometry import mapping

from . import atlas, diagrams, lettering, sites
from .alignment import (
    Placement,
    match_places,
    point_residuals,
    table,
    verified_controls,
)
from .decode import decode, decode_svg, validate_rgb
from .evidence import (
    city_contexts,
    dense_page,
    online,
    skip_mask_inference,
    well_distributed,
    within_support,
)
from .evidence import paper as _paper_zone  # noqa: F401 - compatibility with the evaluation tools
from .evidence import printed as _printed_transit_diagram
from .evidence import unscaled as _unscaled
from .evidence import unsupported as _unsupported_map
from .extract import (
    DEFAULT_SIMPLIFY_PX,
    ExtractionHints,
    ExtractionResult,
    write_mask_png,
    write_overlay_image,
)
from .geojson import feature_collection, target_selection_confidence, write_geojson
from .image_io import is_svg_image
from .locations import resolve_city, starting_points
from .network_policy import live_lookups, local_lookups, network_blocked
from .reader import (
    beside_markers,
    extract_ocr_labels_from_rgb,
    faint_labels,
    marker_labels,
    merge_labels,
    sideways_labels,
    supplement_sparse_labels,
)
from .records import GeoreferenceResult, OcrLabel
from .runtime_config import LOOKUP_SECONDS, PARALLEL_STAGES, SVG_RASTER_MAX_DIMENSION
from .segment import segment_image

_PREVIEW_MODES = ("border", "preview", "card")
_workers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="boundary")
PipelineStatus = Literal["complete", "needs_city", "needs_selection", "failed"]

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
    proposal: int | None = None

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
    choices: tuple[PipelineResult, ...] = ()


def run_pipeline(
    image_path: str | Path,
    *,
    city: str | None = None,
    output_path: str | Path | None = None,
    debug_dir: str | Path | None = None,
    options: PipelineOptions | None = None,
    progress: ProgressCallback | None = None,
    trace: TraceCallback | None = None,
    prepared_rgb: np.ndarray | None = None,
) -> PipelineResult:
    """Trace and place a map.

    `prepared_rgb` may contain the exact output of decode_raster for this
    upload, allowing a pixel cache lookup without a second decode. The
    optional trace callback receives a provisional outline during OCR.
    """
    return _run(
        image_path,
        city,
        output_path,
        debug_dir,
        options,
        progress,
        prior=None,
        trace=trace,
        prepared_rgb=prepared_rgb,
    )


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
    if prior.choices:
        raise ValueError("Choose a boundary before supplying a city")
    if prior.extraction is None:
        raise ValueError("prior result carries no extraction to reuse")
    return _run(image_path, city, output_path, debug_dir, options, progress, prior=prior)


def _elapsed(start):
    return round(time.perf_counter() - start, 5)


def _read_mode(rgb, opts):
    """Cheap first read for road-rich screenshots. Never skip a requested fit."""
    h, w = rgb.shape[:2]
    if (
        opts.min_control_points > 3
        or opts.seed_point
        or opts.target_rgb
        or opts.model_path
        or min(w, h) < 240
    ):
        return "normal"
    if dense_page(rgb):
        # A dark phone frame and white title bar can look like a sheet
        # of printed text. Measure ink inside the actual map as well.
        left, top, right, bottom = native.window(rgb)
        if (left, top, right, bottom) != (0, 0, w, h) and not dense_page(rgb[top:bottom, left:right]):
            return "card"
        return "page"
    if max(w, h) <= 940 or (w <= 620 and h <= 1200):
        sample = rgb[::5, ::5]
        light = sample.min(axis=2)
        if np.mean(light >= 248) > 0.23:
            return "normal"
        if (
            w <= 620
            and np.mean(light > 180) > 0.3
            and np.mean(light < 82) > 0.004
            and np.mean(np.ptp(sample, axis=2) > 30) > 0.05
        ):
            return "border"
    if max(w, h) > 940:
        # A tall screenshot often puts a small map in a card surrounded
        # by unrelated labels. Start the street search inside that card.
        if h > 1.35 * w and max(w, h) <= 2800 and tuple(native.window(rgb)) != (0, 0, w, h):
            return "card"
        return "normal"
    return "preview"


def _scan_roads(rgb, city):
    start = time.perf_counter()
    with local_lookups():
        window = atlas.viewport(rgb)
        result = atlas.register(rgb, (), city, window=window)
    return result, window, _elapsed(start)


def _read_labels(path, rgb, opts, *, preview=False):
    return tuple(
        extract_ocr_labels_from_rgb(
            path,
            rgb,
            cache=opts.ocr_cache,
            rapidocr_max_dimension=352 if preview else None,
        )
    )


@cache
def _prefetch(loader, *args):
    """Overlap a cold index build with the first text pass.

    A speculative load never decides an outcome. The normal access path
    waits for the shared loader and can retry or report any actual error.
    """
    _workers.submit(loader, *args)


def _extract(path, rgb, opts, timings, *, mode="normal", trace=None, embedded=(), on_labels=None):
    start = time.perf_counter()

    tall = rgb.shape[0] >= 1.5 * rgb.shape[1]
    screen = (
        tall
        and mode in ("normal", "page")
        and not (opts.model_path or opts.model_threshold is not None or opts.seed_point or opts.target_rgb)
    )

    def read(*, check=False):
        began = time.perf_counter()
        try:
            if mode == "page" and not check:
                labels = tuple(
                    extract_ocr_labels_from_rgb(
                        path, rgb, cache=opts.ocr_cache, rapidocr_detector_limit_side_len=512
                    )
                )
            else:
                labels = _read_labels(path, rgb, opts, preview=check or mode in _PREVIEW_MODES)
        except Exception as exc:  # noqa: BLE001 - isolate third-party backends at the stage boundary
            # Streets remain usable if the text engine is unavailable.
            return (), type(exc).__name__, _elapsed(began)
        return labels, None, _elapsed(began)

    def first_read():
        # Ride receipts and account pages often resemble a printed map.
        # Test for independent UI signals before spending a poster-sized
        # OCR pass on them. A real proposal always gets its full read.
        if screen:
            preliminary = read(check=True)
            if skip_mask_inference(preliminary[0]):
                return preliminary, True
        observed = read()
        if on_labels and not observed[1] and len(observed[0]) >= 4:
            on_labels(observed[0])
        return observed, False

    pending = None
    if mode not in ("border", "vector") and PARALLEL_STAGES:
        pending = _workers.submit(first_read)
    if mode not in _PREVIEW_MODES and PARALLEL_STAGES:
        _prefetch(table, "places")
        _prefetch(table, "neighborhoods")
        if mode == "page":
            _prefetch(sites.facilities)

    observed = None

    def observations():
        nonlocal observed
        if observed is None:
            observed = pending.result() if pending else first_read()
        return observed

    def allow_model():
        return mode in ("vector", "border") or not tall or not skip_mask_inference(observations()[0][0])

    began = time.perf_counter()
    error = None
    try:
        result = segment_image(
            rgb,
            model_path=opts.model_path,
            threshold=opts.model_threshold,
            simplify_px=opts.simplify_px,
            hints=opts.extraction_hints(),
            allow_model=allow_model,
        )
    except ValueError as exc:
        result, error = None, exc
    timings["segment_s"] = _elapsed(began)
    # A single outline is a passive preview. An interactive choice
    # must wait for the OCR check that distinguishes zones from legends.
    if trace and result and not result.alternatives and opts.proposal is None:
        trace(result)
    if mode == "vector" or (
        mode == "border" and result and (result.diagnostics or {}).get("method") == "bordered"
    ):
        timings["ocr_deferred"] = True
        labels = ()
    else:
        values, early = observations()
        if early and result:
            values = read()
        labels, failure, timings["ocr_s"] = values
        if failure:
            timings["ocr_error"] = failure
    if embedded:
        labels = merge_labels(embedded, labels)
    timings["extract_s"] = _elapsed(start)
    return result, labels, error


def _best(*observations):
    outcomes = [o for o in observations if o is not None]
    # A larger footprint need not be more accurate. Choose the best
    # verified fit, then enforce its reach separately for each boundary.
    return max(
        outcomes,
        key=lambda o: (
            o.automatic or o.result.supported_radius_px is not None,
            o.quality / (5 + o.uncertainty_px),
            o.automatic,
        ),
        default=None,
    )


class _PlacementSearch:
    """Evidence for one map, shared by every proposed boundary.

    Street evidence and place-name evidence can stand alone. A hint can
    narrow the other search but cannot promote a candidate to an export.
    """

    def __init__(self, path, rgb, extraction, labels, city, opts, summary, retry):
        self.path = path
        self.rgb = rgb
        self.h, self.w = rgb.shape[:2]
        self.short, self.long = sorted((self.w, self.h))
        self.extraction = extraction
        self.city = city
        self.opts = opts
        self.minimum = opts.min_control_points
        self.summary = summary
        self.timings = summary["timings"]
        self.summary["live_lookups_enabled"] = False
        self.cacheable = "ocr_error" not in self.timings
        self.retry = retry
        self.page = summary.get("ocr_mode") == "page"
        self.crop = tuple(
            native.window(rgb)
            if extraction is None
            else (extraction.diagnostics or {}).get("window") or (0, 0, self.w, self.h)
        )
        self.window = atlas.viewport(rgb, self.crop)
        self.printed = False
        self.unscaled = summary.get("not_to_scale", False)
        self._observe(labels)
        self.searched = False
        self.prior: Placement | None = None
        # Keep tentative readings out of camera selection and road search.
        self.caption_review: Placement | None = None
        self.contrast_labels = ()
        self.site_cache = {}
        self.captions: lettering.Scan | None = None
        self.roads: GeoreferenceResult | None = None

    def _observe(self, labels):
        self.labels = labels
        # Keep warning text from any resolution, even after re-ranking.
        self.unscaled |= _unscaled(labels)
        self.printed |= _printed_transit_diagram(self.rgb, self.extraction, labels, window=self.crop)

    def _read_more(self, limit=None):
        """Keep every previous observation when changing detector scale."""
        start = time.perf_counter()
        try:
            if limit is None:
                more = _read_labels(self.path, self.rgb, self.opts, preview=False)
            else:
                more = tuple(
                    extract_ocr_labels_from_rgb(
                        self.path, self.rgb, cache=self.opts.ocr_cache, rapidocr_detector_limit_side_len=limit
                    )
                )
        except Exception as exc:  # noqa: BLE001 - isolate third-party backends at the stage boundary
            self.timings["ocr_error"] = type(exc).__name__
            self.cacheable = False
            more = ()
        self.timings["detail_s" if limit else "full_ocr_s"] = _elapsed(start)
        if limit:
            self.summary["ocr_dense_retry_label_count"] = len(more)
        return more

    def _preview(self, street_scan):
        if self.retry or self.summary.get("ocr_mode") not in _PREVIEW_MODES:
            return None
        if self.minimum <= 3 and not self.unscaled and not self.printed:
            if street_scan is not None:
                try:
                    roads, observed, self.timings["street_field_s"] = street_scan.result()
                    self.searched = observed == self.window
                    if self.searched and roads:
                        return roads
                except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                    # The speculative street scan is optional. Continue with
                    # label evidence, retaining a chance to retry with context.
                    self.timings["street_scan_error"] = type(exc).__name__
                    self.cacheable = False
                    self.searched = True
            if not self.searched:
                start = time.perf_counter()
                roads = atlas.register(self.rgb, (), self.city, window=self.window)
                self.timings["street_field_s"] = _elapsed(start)
                self.searched = True
                if roads:
                    return roads
        if "ocr_error" not in self.timings:
            self._observe(merge_labels(self.labels, self._read_more()))
        return None

    def _places(self, *, check_sites=True):
        seeds = []
        fit = match_places(self.labels, self.w, self.h, self.city, self.minimum, street_hints=seeds)
        fit = sites.refine_dots(self.rgb, fit, self.minimum)
        fit = sites.check_namesakes(fit, self.labels, self.w, self.h)
        if not self.printed and not self.unscaled:
            fit = sites.confirm_symbols(self.rgb, self.labels, fit, self.city, self.minimum)
        self.prior = _best(self.prior, fit)
        if check_sites:
            fit = self._public_sites(fit)
        return fit, seeds[0] if seeds and not self.printed else None

    def _public_sites(self, fit):
        # A railway station may also name the entire district. Check
        # independently named public sites before trusting displaced labels.
        if len(self.labels) >= max(4, self.minimum) and not (
            fit and fit.automatic and fit.uncertainty_px < 0.01 * self.short
        ):
            public = self._fit_sites(self.labels)
            fit = _best(fit, public)
            # An OCR error can turn a station into the similarly named
            # town next door. Before accepting a loose, sparse placement,
            # compare it to a more strictly verified landmark solution.
            if (
                fit
                and fit.automatic
                and len(fit.result.control_points) <= 6
                and fit.uncertainty_px >= 0.01 * self.short
                and len(self.labels) <= 80
                and not (self.printed or self.unscaled)
            ):
                alternative = self._fit_sites(self.labels, recovering=True)
                fit = _best(fit, alternative)
        self.prior = _best(self.prior, fit)
        return fit

    def _local_view(self, hint):
        return bool(hint and len(hint.result.control_points) >= 6 and self.long >= 920)

    def _covers_proposals(self):
        # During the speculative phase the outlines are still being traced.
        # A projection with limited reach can finish the job only after
        # all outlines, including any later picker choice, have been checked.
        if (
            not self.prior
            or self.prior.result.supported_radius_px is None
            or self.extraction is None
            or self.printed
            or self.page
            or self.unscaled
        ):
            return False
        return all(
            within_support(self.prior.result, obj.pixel_geometry) for obj in ordered_objects(self.extraction)
        )

    def _precise(self):
        if not self.prior or not self.prior.automatic:
            return False
        fit = self.prior.result
        if fit.transform.source in (
            "place-symbol-consensus",
            "landmark-symbol-consensus",
            "symbol-consensus",
        ):
            return True
        if len(fit.control_points) < 6:
            return False
        # Nominal points for a town may be offset even when many names
        # agree. Trust a name-only pose without a street check only if
        # the discrepancies are substantially smaller than the type.
        line = float(np.median([p.label.height for p in fit.control_points]))
        tolerance = min(0.006 * self.short, 0.5 * line)
        return max(self.prior.uncertainty_px, fit.residual_p90_m / fit.transform.meters_per_pixel) < tolerance

    def _search_streets(self, hint, known):
        if self.minimum > 3 or self.unscaled or self._precise():
            return
        if self.printed and not known and not (self.prior and self.prior.automatic):
            return
        if self.searched and not hint and not known:
            return
        if (
            not known
            and not self.city
            and hint
            and (hint.automatic or hint.result.supported_radius_px is not None)
            and len(hint.result.control_points) >= 4
            and not atlas.overlaps(hint, self.window, (self.w, self.h))
        ):
            return
        start = time.perf_counter()
        local = self._local_view(hint)
        if local and not known and not atlas.seeds(hint, self.window, (self.w, self.h), None):
            return
        # On a rotated close-up, start with the observed angle. A north-up
        # tile search has little reach at this zoom.
        tilted = (
            local
            and self.prior
            and self.prior.automatic
            and not self.printed
            and abs(self.prior.result.transform.rotation_radians) > 0.04
        )
        if tilted:
            self.roads = atlas.refine_places(self.rgb, self.prior, self.window)
        if not self.roads:
            self.roads = atlas.register(
                self.rgb,
                self.labels,
                self.city,
                prior=hint,
                window=self.window,
                global_search=not self.printed and not self.searched and not local,
            )
        if not self.roads and local and not self.printed and not tilted:
            self.roads = atlas.refine_places(self.rgb, self.prior, self.window)
        self.timings["roads_s"] = self.timings.get("roads_s", 0.0) + _elapsed(start)

    @cached_property
    def markers(self):
        return native.markers(self.rgb)

    def _sites(self):
        if self.roads or self.prior and self.prior.automatic or len(self.labels) < 3:
            return
        start = time.perf_counter()
        local = sites.locate(self.rgb, self.labels, self.city, self.minimum, markers=self.markers)
        self.prior = _best(self.prior, local)
        self.timings["sites_s"] = _elapsed(start)

    def _diagram(self, labels):
        return diagrams.review(labels, self.w, self.h, self.city, self.minimum)

    def _needs_detail(self):
        if self.retry or "ocr_error" in self.timings:
            return False
        if self.page and not self.roads:
            if not self.prior and len(self.labels) >= 4:
                self.prior = self._diagram(self.labels)
                if self.prior:
                    return False
            if (
                self.printed
                and self.prior
                and not self.prior.automatic
                and len(self.prior.result.control_points) >= 6
                and len(self.labels) >= 24
            ):
                return False
        # A printed warning may be the smallest text on a page. Read it
        # before exporting, even when the map appears to fit well.
        if self.prior and (self.unscaled or self.prior.automatic and not self.printed and not self.page):
            return False
        # Crops can contain many tiny captions even on a small canvas.
        # Two readable but small words justify a denser pass on a miss.
        small_print = (
            self.short >= 240
            and sum(l.confidence >= 75 and l.height <= 16 and len(l.text) >= 4 for l in self.labels) >= 2
        )
        return (
            self.page
            or small_print
            or self.long >= 740
            or self.summary.get("ocr_mode") == "vector"
            or ((self.printed or self.unscaled) and len(self.labels) >= 12)
        )

    def _detail(self, hint, known):
        limit = 896
        if self.page:
            limit = 760 if self.unscaled or self.prior or self.roads else 1024
        more = self._read_more(limit)
        merged = merge_labels(self.labels, more)
        if not more or merged == self.labels:
            if not self.contrast_labels and not self.roads and len(self.labels) >= 4:
                self._recover_sites(self.labels)
            return
        self.unscaled |= _unscaled(more)
        self._refine(merged, hint, known)
        if not self.roads and not (self.prior and self.prior.automatic) and len(merged) >= 4:
            self._recover_sites(
                merge_labels(merged, self.contrast_labels) if self.contrast_labels else merged
            )
        if self.page and not self.roads and not self.prior and len(more) >= 4:
            single = sites.locate(self.rgb, more, self.city, self.minimum) or self._diagram(more)
            if single:
                self.prior = replace(single, automatic=False)

    def _refine(self, merged, hint, known):
        """Reconsider local evidence after either reader adds new names."""
        self._observe(merged)
        fit, seed = self._places()
        if not self.roads and not self.printed and not self.unscaled and self.minimum <= 3:
            improved = self.prior or seed or hint
            if fit and self.prior is fit:
                self.roads = atlas.refine_places(self.rgb, self.prior, self.window)
            # A new city or camera can aim a tile lookup. Never repeat a
            # global street scan just because the reader found more text.
            new_area = atlas.title_cities(self.labels, self.city) - known
            if not self.roads and (new_area or (improved and (not hint or fit))):
                self.roads = atlas.register(
                    self.rgb, self.labels, self.city, prior=improved, window=self.window, global_search=False
                )
        self._sites()

    def _review_streets(self):
        if not self.unscaled and (not self.printed or atlas.precise_on_paper(self.roads, self.window)):
            if self.printed:
                offsets = diagrams.street_offsets(self.labels, self.w, self.h, self.roads.transform)
                if offsets:
                    median = float(np.median(list(offsets.values())))
                    self.summary["street_evidence"] = {"count": len(offsets), "median_px": round(median, 2)}
            return self.roads
        if not self.unscaled:
            self.summary["placement_review_reason"] = "uneven_scale"
        self.prior = Placement(self.roads, False, 1.0, 0.1 * self.short)
        return None

    def _align_streets(self):
        """Test a named street model only on a miss or an uncertain fit."""
        if self.minimum > 3 or len(self.labels) < 4 or (self.prior and self.prior.automatic):
            return
        start = time.perf_counter()
        aligned = diagrams.align(self.rgb, self.labels, self.city)
        self.timings["named_streets_s"] = _elapsed(start)
        if not aligned:
            return
        if (
            aligned.automatic
            and not self.unscaled
            and (self.printed or self.page)
            and "detail_s" not in self.timings
            and not self.retry
        ):
            # Even when the broad search succeeded on a small preview,
            # don't miss a fine-print scale warning before export.
            detail = self._read_more(760)
            self.unscaled |= _unscaled(detail)
            self._observe(merge_labels(self.labels, detail))
        self.prior = _best(self.prior, aligned)
        if self.prior is aligned:
            self.summary["street_evidence"] = {"count": aligned.result.road_match.tie_points}
            if aligned.automatic:
                self.summary.pop("placement_review_reason", None)

    def _supplement(self, hint):
        if (
            self.retry
            or not self.opts.allow_tesseract_fallback
            or self.unscaled
            or self.prior
            or len(self.labels) >= 8
        ):
            return
        start = time.perf_counter()
        try:
            extra = supplement_sparse_labels(self.rgb, self.labels)
            if extra != self.labels:
                known = atlas.title_cities(self.labels, self.city)
                self._refine(tuple(extra), hint, known)
                if not self.roads and not self.prior and len(extra) >= 4:
                    self.prior = self._diagram(extra)
        except (OSError, RuntimeError):
            self.cacheable = False
        self.timings["supplement_s"] = _elapsed(start)

    def _recover_places(self, hint, known):
        fit = self._read_captions()

        def unresolved():
            # A few namesakes can suggest a distant city. A review-only
            # fit must not block a better supported local interpretation.
            if self.roads or self.printed or self.unscaled or self.page:
                return False
            return not self.prior or (
                not self.prior.automatic
                and self.prior.result.supported_radius_px is None
                and self.prior.result.transform.source == "place-consensus"
            )

        if not fit and unresolved() and not self.retry and "ocr_error" not in self.timings:
            start = time.perf_counter()
            try:
                more = sideways_labels(self.path, self.rgb, self.labels, cache=self.opts.ocr_cache)
            except Exception as exc:  # noqa: BLE001 - optional OCR must not discard existing evidence
                self.timings["ocr_error"] = type(exc).__name__
                self.cacheable = False
                more = ()
            self.timings["sideways_s"] = _elapsed(start)
            if more:
                self.summary["sideways_label_count"] = len(more)
                self._refine(merge_labels(self.labels, more), hint, known)
        if self._fine_print() or fit or not unresolved():
            return
        if len({r.text.casefold() for r in self.labels if r.confidence >= 64}) < max(
            4, self.minimum
        ):
            return
        start = time.perf_counter()
        candidate = match_places(
            self.labels, self.w, self.h, self.city, self.minimum, villages=True
        )
        if candidate and candidate.automatic:
            candidate = sites.refine_dots(self.rgb, candidate, self.minimum)
        elif len(self.labels) >= 5:
            # The map maker can place a name on either side of a dot. Try
            # matching the symbols directly before offering a rough overlay.
            marks = sites.joint_markers(
                self.rgb,
                self.labels,
                self.city,
                self.minimum,
                extra=[],
                recovering=True,
                villages=True,
            )
            candidate = _best(candidate, marks)
        if candidate:
            self.prior = _best(self.prior, candidate)
        self.timings["villages_s"] = _elapsed(start)
        if self.prior:
            villages = sum(
                point.geocode.place_type == "village" for point in self.prior.result.control_points
            )
            if villages:
                self.summary["village_match_count"] = villages

    def _read_markers(self):
        needed = max(4, self.minimum)
        if (
            self.retry
            or self.printed
            or self.unscaled
            or self.summary.get("ocr_mode") != "normal"
            or not needed <= len(self.labels) <= 64
            or "ocr_error" in self.timings
            or self._precise()
        ):
            return None
        start = time.perf_counter()
        try:
            more = marker_labels(self.rgb, self.labels, needed)
            if more:
                labels = merge_labels(self.labels, more)
                fit = self._fit_markers(labels, needed)
                if fit:
                    self._observe(labels)
                    self.prior = fit
                    return fit
            # Longer names beside repeated symbols are common on civic
            # maps. Omit the full-frame symbol scan on short street labels.
            if (
                self.w * self.h > 4_000_000
                or self.prior
                and self.prior.automatic
                or sum(l.width >= 4 * l.height and len(l.text) >= 8 for l in self.labels) < needed - 1
            ):
                return None
            more = beside_markers(self.rgb, self.labels, self.markers, needed)
        except (OSError, RuntimeError, ValueError, cv2.error):
            self.cacheable = False
            return None
        finally:
            self.timings["marker_read_s"] = _elapsed(start)
        if not more:
            return None
        labels = merge_labels(self.labels, more)
        # Keep new readings only when the physical markers agree. A second
        # reading of the same line cannot add a second vote to the result.
        fit = sites.locate(self.rgb, labels, self.city, needed, markers=self.markers)
        if not fit or not fit.automatic or fit.result.transform.source != "symbol-consensus":
            return None
        self._observe(labels)
        self.prior = fit
        return fit

    def _fit_sites(self, labels, *, recovering=False):
        return sites.public_fit(
            self.rgb, labels, self.city, self.minimum, recovering=recovering, site_cache=self.site_cache
        )

    def _fit_markers(self, labels, needed):
        return sites.joint_markers(
            self.rgb, labels, self.city, needed, recovering=True, site_cache=self.site_cache
        )

    def _recover_sites(self, labels):
        if self.unscaled or self.printed or len(labels) > 80:
            return None
        fit = self._fit_sites(labels, recovering=True)
        if sites.reviewable_captions(fit, self.short):
            self.caption_review = _best(self.caption_review, fit)
        if (
            fit
            and (fit.automatic or fit.result.supported_radius_px is not None)
            and (
                _best(self.prior, fit) is fit
                or sites.extends_support(self.prior, fit, self.w, self.h)
            )
        ):
            self._observe(labels)
            self.prior = fit
            return fit
        return None

    def _faint(self):
        # Coarse road discovery and full-resolution neural OCR are both
        # more expensive than a second contrast scale. Only adopt its
        # words if several agree on a verifiable camera.
        if (
            self.retry
            or self.printed
            or self.unscaled
            or self.summary.get("ocr_mode") != "normal"
            or self.short < 340
            or self.long > 1800
            or not 4 <= len(self.labels) <= 64
            or "ocr_error" in self.timings
            or (self.prior and self.prior.automatic)
        ):
            return None
        start = time.perf_counter()
        try:
            more = faint_labels(self.rgb)
        except (OSError, RuntimeError, ValueError, cv2.error):
            self.cacheable = False
            return None
        finally:
            self.timings["contrast_s"] = _elapsed(start)
        if not more:
            return None
        labels = merge_labels(self.labels, more)
        if labels == self.labels:
            return None
        self.contrast_labels = more
        fit = match_places(labels, self.w, self.h, self.city, max(4, self.minimum))
        fit = sites.refine_dots(self.rgb, fit, max(4, self.minimum))
        fit = sites.check_namesakes(fit, labels, self.w, self.h)
        fit = sites.confirm_symbols(self.rgb, labels, fit, self.city, self.minimum)
        if not fit or not fit.automatic:
            return self._recover_sites(labels)
        self._observe(labels)
        # New words can resolve a namesake just as on the first pass.
        # Recheck an imprecise town fit against nearby named landmarks.
        return self._public_sites(fit)

    def _needs_captions(self):
        return not (
            self.retry
            or self.printed
            or self.unscaled
            or self.page
            or self.roads
            or self.short < 320
            or self.long > 1800
            or len(self.labels) > 64
            or "ocr_error" in self.timings
            or (self.prior and self.prior.automatic)
            or self._covers_proposals()
        )

    def _caption_failure(self, exc):
        self.timings["caption_error"] = type(exc).__name__
        self.cacheable = False

    def _read_captions(self):
        """Try map-specific lettering once. Reuse the crops after a detail pass."""
        if not self._needs_captions():
            return None
        needed = max(4, self.minimum)
        if self.captions is None:
            start = time.perf_counter()
            try:
                self.captions = lettering.captions(self.rgb, self.labels, needed)
            except Exception as exc:  # noqa: BLE001 - an optional reader cannot invalidate earlier evidence
                self._caption_failure(exc)
                self.captions = lettering.Scan()
            finally:
                self.timings["caption_s"] = _elapsed(start)
        return self._verify_captions(self.captions, needed)

    def _rescan_captions(self, needed):
        # Isolate the optional OCR. Errors from geometric verification
        # must still reach the caller.
        try:
            yield from lettering.fine_print(self.rgb, self.captions, needed)
        except Exception as exc:  # noqa: BLE001
            self._caption_failure(exc)

    def _fine_print(self):
        if (
            self.captions is None
            or not self.captions.boxes
            or "fine_print_s" in self.timings
            or not 3 <= len(self.labels) <= 48
            or not self._needs_captions()
        ):
            return None
        needed = max(4, self.minimum)
        start = time.perf_counter()
        try:
            base = merge_labels(self.labels, self.contrast_labels, self.captions.words)
            try:
                words = lettering.symbol_words(self.rgb, base)
            except Exception as exc:  # noqa: BLE001 - OCR is optional
                self._caption_failure(exc)
                words = ()
            if words:
                # The centres of these crops were inferred from disks.
                # They cannot serve as independent text-only evidence.
                labels = merge_labels(base, words)
                fit = self._fit_markers(labels, needed)
                if fit:
                    self._observe(labels)
                    self.prior = fit
                    self.summary["symbol_read_count"] = len(words)
                    return fit
            for scan in self._rescan_captions(needed):
                fit = self._verify_captions(scan, needed, self.captions.words)
                if fit and (fit.automatic or self._covers_proposals()):
                    return fit
            return None
        finally:
            self.timings["fine_print_s"] = _elapsed(start)

    def _verify_captions(self, scan, needed, extra=()):
        if not scan.words:
            return None
        labels = merge_labels(self.labels, self.contrast_labels, extra, scan.words)
        if len(labels) < needed or labels == self.labels:
            return None
        fit = self._recover_sites(labels)
        if not fit:
            fit = self._fit_markers(labels, needed)
            if fit:
                self._observe(labels)
                self.prior = fit
        if not fit:
            centered = scan.centered(labels)
            if centered != labels:
                fit = self._recover_sites(centered)
        if fit:
            self.summary["caption_read_count"] = len(scan.words)
        return fit

    def initial(self):
        start = time.perf_counter()
        fit, seed = self._places(check_sites=False)
        first = fit or seed
        known = atlas.title_cities(self.labels, self.city)
        self.timings["names_s"] = _elapsed(start)
        # When a plausible tile exists, a verified street alignment can
        # finish before any re-reading of captions. A city title alone
        # only selects the tile to try. It never determines the projection.
        targeted = not (self.printed or self.page or self.unscaled) and (
            bool(known) or bool(first and atlas.seeds(first, self.window, (self.w, self.h), None))
        )
        if targeted:
            self._search_streets(first, known)
            if self.roads:
                return first, known
        start = time.perf_counter()
        fit = self._public_sites(fit)
        self.timings["names_s"] += _elapsed(start)
        original = self.labels
        hint = self._read_markers() or self._faint()
        if (
            not hint
            and not self.city
            and self.long <= 1280
            and self.summary.get("ocr_mode") == "normal"
            and 4 <= len(self.labels) <= 32
        ):
            hint = self._read_captions()
        hint = hint or fit or seed
        if self.labels is not original:
            known = atlas.title_cities(self.labels, self.city)
        if not targeted or hint is not first:
            if targeted:
                self.searched = True
            self._search_streets(hint, known)
        return hint, known

    def local(self, street_scan, initial=None):
        if initial is None:
            preview = self._preview(street_scan)
            if preview:
                return preview
            initial = self.initial()
        hint, known = initial
        if self.roads and not (self.printed or self.page):
            return self.roads
        if not self.roads and self._covers_proposals():
            return None
        self._sites()
        if self._needs_detail():
            self._detail(hint, known)
        if self.roads:
            accepted = self._review_streets()
            if accepted:
                return accepted
        if not self.roads and self._covers_proposals():
            return None
        if not self.prior and len(self.labels) >= 4:
            start = time.perf_counter()
            self.prior = self._diagram(self.labels)
            self.timings["diagram_s"] = _elapsed(start)
        if not self.roads:
            self._supplement(hint)
            if self.roads:
                accepted = self._review_streets()
                if accepted:
                    return accepted
        if (
            self.minimum <= 3
            and not self.unscaled
            and not self.printed
            and not self.roads
            and not (self.prior and self.prior.automatic)
        ):
            start = time.perf_counter()
            self.roads = atlas.register_traffic(self.rgb, self.labels, self.city, self.window)
            self.timings["traffic_s"] = _elapsed(start)
            if self.roads:
                return self.roads
        self._align_streets()
        if not self.roads:
            self._recover_places(hint, known)
            if self.roads:
                return self._review_streets()
        return None

    def _lookup(self):
        if network_blocked() or LOOKUP_SECONDS <= 0 or len(self.labels) < self.minimum:
            return
        if not city_contexts(self.labels, self.city):
            return
        start = time.perf_counter()
        self.summary["live_lookups_enabled"] = True
        with live_lookups(LOOKUP_SECONDS) as budget:
            self.prior = budget.run(lambda: online(self.labels, self.w, self.h, self.city, self.minimum))
            if budget.failed:
                self.cacheable = False
                self.summary["live_lookup_timeout"] = time.monotonic() >= budget.deadline
        self.timings["lookup_s"] = _elapsed(start)

    def decide(self):
        if self.unscaled:
            self.summary["not_to_scale"] = True
        elif not self.printed and not self.prior:
            self._lookup()
        if not self.prior:
            if self.caption_review and not self.unscaled and not self.printed:
                self.summary["suggested_placement"] = _suggestion(self.caption_review.result)
                self.summary["placement_review_reason"] = "approximate_labels"
            return None
        self.summary["placement_uncertainty_px"] = round(self.prior.uncertainty_px, 2)
        bounded = self.prior.result.supported_radius_px is not None and not self.printed
        if (self.prior.automatic or bounded) and not self.unscaled:
            if self.printed or getattr(self.prior.result.road_match, "stroke_pixels", ()):
                self.summary["printed_map"] = True
            return self.prior.result
        self.summary["suggested_placement"] = _suggestion(self.prior.result)
        return None


def _begin_placement(path, rgb, labels, city, opts, mode):
    # Geometry can still be tracing. Only do local matching, without
    # changing the public summary or exposing an unverified proposal.
    with local_lookups():
        search = _PlacementSearch(
            path, rgb, None, labels, city, opts, {"ocr_mode": mode, "timings": {}}, False
        )
        return search, search.initial(), labels


def _locate(path, rgb, extraction, labels, city, opts, summary, *, retry, street_scan=None, prepared=None):
    """Stop at a verified camera. More OCR is useful only if evidence is missing."""
    with local_lookups():
        initial = None
        if prepared is not None:
            search, initial, readings = prepared.result()
            if (
                search.crop != tuple((extraction.diagnostics or {}).get("window", (0, 0, search.w, search.h)))
                or readings != labels
            ):
                initial = None
            else:
                search.extraction = extraction
                summary["timings"].update(search.timings)
                search.summary = summary
                search.timings = summary["timings"]
                summary["live_lookups_enabled"] = False
        if initial is None:
            search = _PlacementSearch(path, rgb, extraction, labels, city, opts, summary, retry)
        streets = search.local(street_scan, initial)
    return streets or search.decide(), search.labels, search.cacheable


def _suggestion(fit):
    t = fit.transform
    return {
        "city": t.city,
        "source": t.source,
        "origin_lon": t.lon,
        "origin_lat": t.lat,
        "origin_x_ratio": t.origin_x_ratio,
        "origin_y_ratio": t.origin_y_ratio,
        "meters_per_pixel": t.meters_per_pixel,
        "rotation_degrees": degrees(t.rotation_radians),
        "matches": (fit.road_match.tie_points if fit.road_match else len(fit.control_points)),
    }


def _description(extraction):
    info = extraction.diagnostics or {}
    return {
        "engine": info.get("segmentation_engine", extraction.style),
        "style": extraction.style,
        "coverage_ratio": round(extraction.coverage_ratio, 6),
        "contour_count": extraction.contour_count,
        "confidence": extraction.confidence,
        **(
            {"estimated_islands": info["estimated_islands"]}
            if info.get("estimated_islands")
            else {}
        ),
    }


def _inside(geometry):
    # Put the numbered target far from edges and holes, including in
    # concave shapes whose centroid is outside the area.
    largest = max(shapely.get_parts(geometry), key=lambda p: p.area)
    return list(shapely.maximum_inscribed_circle(largest, tolerance=2).coords[0])


def _reading_order(objects):
    """Give one row consecutive numbers, even if the detector ranks by size."""

    def center(item):
        x, y, right, bottom = item.pixel_geometry.bounds
        return ((x + right) * 0.5, (y + bottom) * 0.5, bottom - y)

    remaining = sorted(((*center(obj), obj) for obj in objects), key=lambda row: row[1])
    while remaining:
        _, top, height, _ = remaining[0]
        row = [item for item in remaining if item[1] - top <= 0.5 * min(height, item[2])]
        for *_, obj in sorted(row, key=lambda item: item[0]):
            yield obj
        remaining = [item for item in remaining if item[1] - top > 0.5 * min(height, item[2])]


def ordered_objects(extraction):
    """Stable chooser IDs, independent of the primary region used for map analysis."""
    if not extraction.alternatives:
        return (extraction,)
    return tuple(_reading_order((replace(extraction, alternatives=()), *extraction.alternatives)))


def proposal_details(objects):
    return [
        {
            "id": i,
            "color": (item.diagnostics or {}).get("color"),
            **_description(item),
            "bounds": list(item.pixel_geometry.bounds),
            "anchor": _inside(item.pixel_geometry),
            "pixel_geometry": mapping(item.pixel_geometry),
        }
        for i, item in enumerate(objects, 1)
    ]


def _failed(reason, message, summary, extraction=None, labels=(), fit=None, *, cacheable=True):
    cacheable = cacheable and "ocr_error" not in summary["timings"]
    details = dict(summary, status="failed", reason=reason, message=message)
    return PipelineResult(
        "failed", reason, details, extraction=extraction, labels=labels, georeference=fit, cacheable=cacheable
    )


def _fit_details(fit: GeoreferenceResult, width: int, height: int) -> dict[str, Any]:
    t = fit.transform
    info = {
        "residual_basis": "street_patches" if fit.road_match else "control_points",
        "residual_median_px": round(fit.residual_median_m / t.meters_per_pixel, 2),
        "residual_p90_px": round(fit.residual_p90_m / t.meters_per_pixel, 2),
        "source": t.source,
        "city": t.city,
        "confidence": t.confidence,
        "control_points": len(fit.control_points),
        "residual_median_m": round(fit.residual_median_m, 1),
        "residual_p90_m": round(fit.residual_p90_m, 1),
        "meters_per_pixel": t.meters_per_pixel,
        "rotation_degrees": round(degrees(t.rotation_radians), 3),
    }
    if fit.city_basis:
        info["city_basis"] = fit.city_basis
    if fit.supported_radius_px is not None:
        info["supported_radius_px"] = round(fit.supported_radius_px, 2)
    if fit.road_match:
        if getattr(fit.road_match, "stroke_pixels", ()):
            info["residual_basis"] = "street_centerlines"
        info.update(road_score=round(fit.road_match.score, 4), road_tie_points=fit.road_match.tie_points)
        if fit.control_points:
            # Caption positions are often displaced for legibility. Their
            # agreement with this camera differs from street-grid agreement.
            median, p90 = point_residuals(fit.control_points, width, height, t)
            info.update(
                control_median_px=round(median / t.meters_per_pixel, 2),
                control_p90_px=round(p90 / t.meters_per_pixel, 2),
            )
        shift = getattr(fit.road_match, "centerline_adjustment_px", 0.0)
        if shift:
            info["centerline_adjustment_px"] = round(shift, 2)
    return info


def _outcome(extraction, fit, labels, opts, summary, cacheable):
    summary = dict(
        summary,
        extraction=_description(extraction),
        target_selection_confidence=target_selection_confidence(extraction),
    )
    # One printed area may be surrounded by controls while another lies
    # far from all of them. Assess each choice on the same shared fit.
    if fit and (
        not within_support(fit, extraction.pixel_geometry)
        or (summary.get("printed_map") and not well_distributed(fit, extraction.pixel_geometry))
    ):
        summary["placement_review_reason"] = "limited_coverage"
        summary["suggested_placement"] = _suggestion(fit)
        fit = None
    city = summary["city_input"]
    if fit is None:
        if city and not opts.allow_manual_placement:
            return _failed(
                "georeference_failed_with_city",
                "The map could not be reliably placed in that city.",
                summary,
                extraction,
                labels,
                cacheable=cacheable,
            )
        context = city_contexts(labels, city) or summary.get("suggested_placement")
        samples = dict.fromkeys(
            l.text.strip() for l in sorted(labels, key=lambda l: -l.confidence) if l.text.strip()
        )
        detail = NeedsCityDetail(
            "georeference_failed" if context else "no_city_context",
            len(labels),
            tuple(list(samples)[:NEEDS_CITY_SAMPLE_LABELS]),
        )
        summary.update(
            status="needs_city",
            needs_city=detail.to_dict(),
            pixel_geometry=mapping(extraction.pixel_geometry),
        )
        return PipelineResult(
            "needs_city",
            detail.reason,
            summary,
            extraction=extraction,
            labels=labels,
            needs_city=detail,
            cacheable=cacheable,
        )
    t = fit.transform
    info = _fit_details(fit, summary["image_width"], summary["image_height"])
    combined = round(extraction.confidence * t.confidence, 3)
    summary.update(georeference=info, combined_confidence=combined, city=t.city)
    if combined < opts.min_confidence:
        return _failed(
            "low_confidence",
            f"Combined confidence {combined} is below {opts.min_confidence}.",
            summary,
            extraction,
            labels,
            fit,
            cacheable=cacheable,
        )
    try:
        geojson = feature_collection(
            extraction, summary["image_width"], summary["image_height"], t, summary["image"], city or ""
        )
    except ValueError as exc:
        return _failed("invalid_projection", str(exc), summary, extraction, labels, fit, cacheable=cacheable)
    if fit.city_basis:
        geojson["features"][0]["properties"]["city_basis"] = fit.city_basis
    if "selected_proposal" in summary:
        geojson["features"][0]["properties"]["selected_proposal"] = summary["selected_proposal"]
    summary["status"] = "complete"
    return PipelineResult("complete", None, summary, geojson, extraction, labels, fit, cacheable=cacheable)


def _write_previews(directory, source, rgb, mask, compact):
    mask_path = directory / "mask.png"
    write_mask_png(mask, mask_path)
    webp = compact and features.check("webp")
    overlay_path = directory / ("overlay.webp" if webp else "overlay.png")
    write_overlay_image(source, mask, overlay_path, rgb=rgb, max_dimension=1600 if compact else None)
    return mask_path, overlay_path


def _save(result, output_path, debug_dir, compact, rgb=None):
    if result.status not in {"complete", "needs_city"}:
        return result
    mask = overlay = output = None
    if debug_dir is not None:
        path = Path(result.summary["image"])
        if rgb is None:
            rgb = decode(path, svg_limit=result.summary.get("svg_max_dimension"))
        mask, overlay = _write_previews(Path(debug_dir), path, rgb, result.extraction.mask, compact)
    if result.geojson is not None and output_path is not None:
        output = Path(output_path)
        write_geojson(result.geojson, output)
    return replace(result, output_path=output, mask_path=mask, overlay_path=overlay)


def complete_with_proposal(
    prior: PipelineResult, proposal: int, *, output_path=None, debug_dir=None, compact_preview=False
) -> PipelineResult:
    """Resolve a one-based choice without rerunning segmentation, OCR or registration."""
    if type(proposal) is not int or not 1 <= proposal <= len(prior.choices):
        raise ValueError("Choose a boundary from this run")
    return _save(prior.choices[proposal - 1], output_path, debug_dir, compact_preview)


def _read_image(path, opts, prior, summary, prepared_rgb):
    """Reuse a raster on cache miss. Keep SVG seed and retry coordinates stable."""
    if is_svg_image(path):
        limit = 0 if opts.seed_point is not None else SVG_RASTER_MAX_DIMENSION
        summary["svg_max_dimension"] = prior.summary.get("svg_max_dimension", limit) if prior else limit
        return decode_svg(path, summary["svg_max_dimension"], read_text=prior is None)
    if prepared_rgb is not None:
        validate_rgb(prepared_rgb)
        return prepared_rgb, ()
    return decode(path, svg_limit=None), ()


def _choice_result(objects, fit, labels, opts, summary, cacheable, rgb, *, preview):
    """Prepare every outcome now so switching objects is a local operation."""
    extraction = replace(objects[0], alternatives=objects[1:])
    choices = tuple(
        _outcome(item, fit, labels, opts, dict(summary, selected_proposal=i), cacheable)
        for i, item in enumerate(objects, 1)
    )
    summary.update(status="needs_selection", proposals=proposal_details(objects))
    if preview:
        # A browser may not decode the source (e.g. TIFF or SVGZ).
        from base64 import b64encode

        preview_rgb = atlas.resize(rgb, min(1200, max(rgb.shape[:2])))
        _, encoded = cv2.imencode(".jpg", cv2.cvtColor(preview_rgb, cv2.COLOR_RGB2BGR))
        summary["preview_url"] = "data:image/jpeg;base64," + b64encode(encoded).decode()
    return PipelineResult(
        "needs_selection",
        "multiple_boundaries",
        summary,
        extraction=extraction,
        labels=labels,
        choices=choices,
        cacheable=cacheable,
    )


def _run(
    image_path, city, output_path, debug_dir, options, progress, *, prior, trace=None, prepared_rgb=None
):
    opts = options or PipelineOptions()
    emit = progress or (lambda *args: None)
    path = Path(image_path)
    city = city.strip() if city and city.strip() else None
    start = time.perf_counter()
    timings = {}
    summary = {"image": str(image_path), "city_input": city, "timings": timings}
    city = resolve_city(city)
    emit("load", 5, "Reading image")
    try:
        rgb, embedded = _read_image(path, opts, prior, summary, prepared_rgb)
    except Exception as exc:  # noqa: BLE001 - isolate third-party backends at the stage boundary
        return _failed("invalid_image", f"Could not read image: {exc}", summary)
    h, w = rgb.shape[:2]
    summary.update(image_width=w, image_height=h)
    timings["load_s"] = _elapsed(start)
    street_scan = None
    prepared = None
    emit("extract", 20, "Tracing regions and reading labels")
    if prior is not None:
        extraction, labels = prior.extraction, prior.labels or ()
        if extraction.mask.shape != (h, w):
            return _failed("invalid_image", "The image dimensions changed between runs.", summary)
        for field in ("not_to_scale", "selected_proposal", "ocr_mode", "svg_label_count"):
            if field in prior.summary:
                summary[field] = prior.summary[field]
    else:
        summary["ocr_mode"] = _read_mode(rgb, opts)
        if embedded:
            summary["svg_label_count"] = len(embedded)
            # Printed pages often combine a few live labels with a
            # rasterized legend. Keep reading those visually as well.
            if len(embedded) >= max(5, opts.min_control_points) and summary["ocr_mode"] != "page":
                summary["ocr_mode"] = "vector"
        # A card often contains a receipt or app chrome. Wait until a trace
        # exists before searching its streets. With one CPU every speculative
        # search competes with segmentation for the same time slice.
        if PARALLEL_STAGES and summary["ocr_mode"] in ("border", "preview") and opts.min_control_points <= 3:
            street_scan = _workers.submit(_scan_roads, rgb, city)

        def start_early(text):
            nonlocal prepared
            prepared = _workers.submit(_begin_placement, path, rgb, text, city, opts, summary["ocr_mode"])

        overlap = (
            PARALLEL_STAGES
            and not opts.seed_point
            and not opts.target_rgb
            and opts.min_control_points <= 3
            and h < 1.5 * w
            and min(h, w) >= 240
        )
        if overlap and summary["ocr_mode"] == "vector":
            start_early(merge_labels(embedded))
        extraction, labels, error = _extract(
            path,
            rgb,
            opts,
            timings,
            mode=summary["ocr_mode"],
            trace=trace,
            embedded=embedded,
            on_labels=start_early if overlap and summary["ocr_mode"] == "normal" and not embedded else None,
        )
        summary["ocr_label_count"] = len(labels)
        if extraction is None:
            return _failed("no_boundary_found", str(error), summary, labels=labels)
    guided = opts.seed_point is not None or opts.target_rgb is not None
    if not guided and _unsupported_map(extraction, labels, rgb):
        return _failed("no_boundary_found", "No distinct service area was found.", summary, labels=labels)
    if trace and extraction.alternatives and prior is None and opts.proposal is None:
        trace(extraction)
    objects = ordered_objects(extraction)
    number = opts.proposal if prior is None else None
    if number is not None:
        if type(number) is not int or not 1 <= number <= len(objects) or guided:
            return _failed("invalid_proposal", "Select a listed boundary without a seed or color.", summary)
        summary["selected_proposal"] = number
        objects = (objects[number - 1],)
    emit("georeference", 56, "Matching streets and map labels")
    t = time.perf_counter()
    try:
        fit, labels, cacheable = _locate(
            path,
            rgb,
            extraction,
            labels,
            city,
            opts,
            summary,
            retry=prior is not None,
            street_scan=street_scan,
            prepared=prepared,
        )
    except Exception as exc:  # noqa: BLE001 - isolate third-party backends at the stage boundary
        return _failed(
            "georeference_error",
            f"Georeferencing failed: {exc}",
            summary,
            extraction,
            labels,
            cacheable=False,
        )
    if prior is not None:
        cacheable = cacheable and prior.cacheable
    if fit and fit.road_match and not fit.control_points and labels:
        controls = verified_controls(labels, w, h, fit.transform)
        if controls:
            fit = replace(fit, control_points=controls)
    if not fit and not summary.get("suggested_placement") and opts.allow_manual_placement:
        places = starting_points(labels, city)
        if places:
            summary["location_options"] = places
    timings["georeference_s"] = _elapsed(t)
    summary["ocr_label_count"] = len(labels)
    if not guided and _unsupported_map(extraction, labels, rgb):
        return _failed(
            "no_boundary_found",
            "No distinct service area was found.",
            summary,
            labels=labels,
            cacheable=cacheable,
        )
    t = time.perf_counter()
    if len(objects) > 1:
        result = _choice_result(
            objects, fit, labels, opts, summary, cacheable, rgb, preview=debug_dir is not None
        )
        emit("needs_selection", 100, "Choose a boundary")
    else:
        result = _outcome(objects[0], fit, labels, opts, summary, cacheable)
        if result.status == "complete":
            emit("export", 90, "Preparing GeoJSON")
        result = _save(result, output_path, debug_dir, opts.compact_preview, rgb)
        if result.status == "complete":
            emit("complete", 100, "Boundary complete")
    timings["export_s"] = _elapsed(t)
    elapsed = _elapsed(start)
    for item in (result, *result.choices):
        item.summary["total_s"] = elapsed
    return result
