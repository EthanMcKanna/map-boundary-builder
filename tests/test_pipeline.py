from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Polygon

from map_boundary_builder import pipeline as pipeline_module
from map_boundary_builder.extract import ExtractionResult
from map_boundary_builder.georef_transform import GeoreferenceTransform
from map_boundary_builder.georeference import GeoreferenceResult
from map_boundary_builder.ocr import OcrLabel
from map_boundary_builder.pipeline import (
    PipelineOptions,
    complete_with_city,
    run_pipeline,
)


@pytest.fixture
def image_path(tmp_path):
    rgb = np.full((120, 160, 3), 245, dtype=np.uint8)
    rgb[30:90, 40:120] = (60, 120, 235)
    path = tmp_path / "sample.png"
    Image.fromarray(rgb).save(path)
    return path


def fake_extraction() -> ExtractionResult:
    mask = np.zeros((120, 160), dtype=bool)
    mask[30:90, 40:120] = True
    return ExtractionResult(
        mask=mask,
        style="model-mask",
        pixel_geometry=Polygon([(40, 30), (120, 30), (120, 90), (40, 90)]),
        coverage_ratio=float(mask.mean()),
        contour_count=1,
        confidence=0.9,
        diagnostics={"segmentation_engine": "model"},
    )


def fake_labels() -> list[OcrLabel]:
    return [
        OcrLabel(text="Main St", x=50.0, y=40.0, width=30.0, height=8.0, confidence=95),
        OcrLabel(text="Oak Ave", x=80.0, y=70.0, width=30.0, height=8.0, confidence=90),
    ]


def fake_georeference() -> GeoreferenceResult:
    transform = GeoreferenceTransform(
        city="Austin, TX",
        lon=-97.74,
        lat=30.27,
        origin_x_ratio=0.5,
        origin_y_ratio=0.5,
        meters_per_pixel=25.0,
        rotation_radians=0.0,
        confidence=0.8,
        source="ocr-georeference:nominatim-label-fit",
    )
    return GeoreferenceResult(
        transform=transform,
        control_points=[],
        residual_median_m=500.0,
        residual_p90_m=1200.0,
    )


def fake_placement(*, automatic=True, quality=1.0, uncertainty=1.0):
    return pipeline_module.Placement(fake_georeference(), automatic, quality, uncertainty)


@pytest.fixture
def patched_stages(monkeypatch):
    monkeypatch.setattr(pipeline_module.atlas, "register", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline_module, "supplement_sparse_labels", lambda rgb, labels: labels)
    monkeypatch.setattr(pipeline_module.sites, "locate", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline_module, "segment_image", lambda rgb, **kwargs: fake_extraction())
    monkeypatch.setattr(
        pipeline_module,
        "extract_ocr_labels_from_rgb",
        lambda path, rgb, **kwargs: fake_labels(),
    )
    return monkeypatch


def test_complete_run(image_path, tmp_path, patched_stages):
    patched_stages.setattr(
        pipeline_module,
        "match_places",
        lambda *args, **kwargs: fake_placement(),
    )
    output = tmp_path / "out" / "boundary.geojson"
    debug = tmp_path / "debug"
    result = run_pipeline(image_path, output_path=output, debug_dir=debug)
    assert result.status == "complete"
    assert result.reason is None
    assert result.geojson is not None
    assert result.geojson["type"] == "FeatureCollection"
    assert result.summary["city"] == "Austin, TX"
    assert result.summary["georeference"]["control_points"] == 0
    assert result.summary["combined_confidence"] == pytest.approx(0.72)
    assert output.is_file()
    assert (debug / "mask.png").is_file()
    assert (debug / "overlay.png").is_file()
    assert result.cacheable


def test_needs_city_when_no_georeference(image_path, patched_stages):
    patched_stages.setattr(
        pipeline_module,
        "match_places",
        lambda *args, **kwargs: None,
    )
    patched_stages.setattr(
        pipeline_module,
        "city_contexts",
        lambda labels, city: [],
    )
    result = run_pipeline(image_path)
    assert result.status == "needs_city"
    assert result.reason == "no_city_context"
    assert result.needs_city is not None
    assert result.needs_city.ocr_label_count == 2
    assert "Main St" in result.needs_city.sample_labels
    assert result.extraction is not None
    assert result.geojson is None
    assert result.summary["needs_city"]["reason"] == "no_city_context"


def test_printed_diagram_skips_only_unanchored_grid_search(monkeypatch):
    from dataclasses import replace

    extraction = replace(fake_extraction(), diagnostics={"segmentation_engine": "zone-fill"})
    rgb = np.full((120, 160, 3), 255, dtype=np.uint8)
    calls = []
    monkeypatch.setattr(
        pipeline_module.atlas,
        "register",
        lambda rgb, labels, city, **kw: calls.append((city, kw["global_search"])),
    )
    labels = (replace(fake_labels()[0], text="Service Zone"),)
    options = PipelineOptions(allow_tesseract_fallback=False)
    for image, trace, texts, city in [
        (rgb, extraction, labels, "Leander"),
        (rgb, extraction, tuple(fake_labels()), "Austin"),
        (rgb, fake_extraction(), labels, "Miami"),
        (rgb // 2, extraction, labels, "Dallas"),
    ]:
        result, _, _ = pipeline_module._locate(
            None, image, trace, texts, city, options, {"timings": {}}, retry=False
        )
        assert result is None
    assert calls == [("Austin", True), ("Miami", False), ("Dallas", True)]


def test_manual_placement_preserves_unfittable_city_retry(image_path, patched_stages, tmp_path):
    patched_stages.setattr(pipeline_module, "match_places", lambda *args, **kwargs: None)
    patched_stages.setattr(pipeline_module, "LOOKUP_SECONDS", 0)
    opts = PipelineOptions(allow_manual_placement=True)
    first = run_pipeline(image_path, options=opts)
    assert first.status == "needs_city"
    for prior in (None, first):
        kwargs = dict(city="Leander, TX", options=opts, debug_dir=tmp_path / "debug")
        result = run_pipeline(image_path, **kwargs) if prior is None else complete_with_city(image_path, prior, **kwargs)
        assert result.status == "needs_city"
        assert result.summary["city_input"] == "Leander, TX"
        assert result.summary["pixel_geometry"] == first.summary["pixel_geometry"]
        assert result.overlay_path.is_file()
        assert result.geojson is None


def test_failed_when_city_supplied_but_unfittable(image_path, patched_stages):
    # A live lookup failure would make this a transient, uncacheable miss.
    patched_stages.setattr(
        pipeline_module,
        "match_places",
        lambda *args, **kwargs: None,
    )
    result = run_pipeline(image_path, city="Austin, TX")
    assert result.status == "failed"
    assert result.reason == "georeference_failed_with_city"
    assert result.needs_city is None
    assert result.cacheable


def test_failed_when_no_boundary(image_path, monkeypatch):
    def raise_extraction(rgb, **kwargs):
        raise ValueError("No service-area polygon could be extracted")

    monkeypatch.setattr(pipeline_module, "segment_image", raise_extraction)
    monkeypatch.setattr(
        pipeline_module,
        "extract_ocr_labels_from_rgb",
        lambda path, rgb, **kwargs: fake_labels(),
    )
    result = run_pipeline(image_path)
    assert result.status == "failed"
    assert result.reason == "no_boundary_found"
    assert result.summary["ocr_label_count"] == 2
    assert result.cacheable


def test_failed_invalid_image(tmp_path):
    bogus = tmp_path / "bogus.png"
    bogus.write_bytes(b"not an image")
    result = run_pipeline(bogus)
    assert result.status == "failed"
    assert result.reason == "invalid_image"


def test_transient_georeference_error_not_cacheable(image_path, patched_stages):
    def explode(*args, **kwargs):
        raise TimeoutError("nominatim timed out")

    patched_stages.setattr(pipeline_module, "match_places", explode)
    result = run_pipeline(image_path)
    assert result.status == "failed"
    assert result.reason == "georeference_error"
    assert not result.cacheable


def test_low_confidence_gate(image_path, patched_stages):
    patched_stages.setattr(
        pipeline_module,
        "match_places",
        lambda *args, **kwargs: fake_placement(),
    )
    result = run_pipeline(image_path, options=PipelineOptions(min_confidence=95))
    assert result.status == "failed"
    assert result.reason == "low_confidence"


def test_complete_with_city_reuses_extraction(image_path, tmp_path, patched_stages):
    patched_stages.setattr(
        pipeline_module,
        "match_places",
        lambda *args, **kwargs: None,
    )
    first = run_pipeline(image_path)
    assert first.status == "needs_city"

    calls = {"segment": 0}

    def count_segment(rgb, **kwargs):
        calls["segment"] += 1
        return fake_extraction()

    patched_stages.setattr(pipeline_module, "segment_image", count_segment)
    patched_stages.setattr(
        pipeline_module,
        "match_places",
        lambda *args, **kwargs: fake_placement(),
    )
    output = tmp_path / "retry.geojson"
    second = complete_with_city(image_path, first, "Austin, TX", output_path=output)
    assert second.status == "complete"
    assert calls["segment"] == 0
    assert output.is_file()
    assert second.summary["city_input"] == "Austin, TX"


def test_road_search_fallback_rescues_label_fit_failure(image_path, patched_stages):
    patched_stages.setattr(
        pipeline_module,
        "match_places",
        lambda *args, **kwargs: None,
    )
    calls: list[str] = []

    def fake_road_search(rgb, labels, candidate, **kwargs):
        calls.append(candidate)
        return fake_georeference()

    patched_stages.setattr(pipeline_module.atlas, "register", fake_road_search)
    result = run_pipeline(image_path, city="Tampa, FL")
    assert result.status == "complete"
    assert calls == ["Tampa, FL"]


def test_blocked_live_fit_returns_outline_and_discards_late_completion(image_path, patched_stages):
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    patched_stages.delenv("MAP_BOUNDARY_BLOCK_NETWORK", raising=False)
    patched_stages.setattr(pipeline_module, "LOOKUP_SECONDS", 0.1)

    def stalled_fit(*args, **kwargs):
        if pipeline_module.network_blocked():
            return None
        started.set()
        release.wait(4)
        finished.set()
        return fake_placement()

    labels = [*fake_labels(), OcrLabel("Austin, TX", 35, 30, 55, 10, 99)]
    patched_stages.setattr(pipeline_module, "_read_labels", lambda *a, **kw: tuple(labels))
    patched_stages.setattr(pipeline_module, "online", stalled_fit)
    try:
        start = time.monotonic()
        result = run_pipeline(image_path)
        assert time.monotonic() - start < 3
        assert started.is_set() and not finished.is_set()
        assert result.status == "needs_city"
        assert result.extraction is not None and not result.cacheable
        assert result.summary["live_lookup_timeout"]
    finally:
        release.set()
    assert finished.wait(1)
    assert "georeference" not in result.summary and result.geojson is None


def test_completed_road_fit_never_waits_for_optional_online_refinement(image_path, patched_stages):
    patched_stages.delenv("MAP_BOUNDARY_BLOCK_NETWORK", raising=False)
    patched_stages.setattr(pipeline_module, "LOOKUP_SECONDS", 0.1)
    patched_stages.setattr(pipeline_module, "match_places", lambda *a, **kw: None)
    patched_stages.setattr(pipeline_module.atlas, "register", lambda *a, **kw: fake_georeference())

    def unexpected(*args, **kwargs):
        pytest.fail("A verified fit must bypass optional recognition and network requests")

    patched_stages.setattr(pipeline_module, "online", unexpected)
    patched_stages.setattr(pipeline_module, "supplement_sparse_labels", unexpected)
    result = run_pipeline(image_path, city="Austin")
    assert result.status == "complete" and result.cacheable
    assert result.summary["city"] == "Austin, TX"
    assert "ocr_dense_retry_label_count" not in result.summary
    assert len(result.labels) == 2


def test_road_search_fallback_uses_inferred_contexts(image_path, patched_stages):
    labels = [
        OcrLabel(text, i * 20, 25, 15, 8, 98)
        for i, text in enumerate(("Tampa", "Hillsborough County", "Orlando"))
    ]
    patched_stages.setattr(pipeline_module, "_read_labels", lambda *a, **kw: labels)
    calls = []

    def fake_road_search(rgb, labels, city, **kwargs):
        assert city is None
        calls.append(pipeline_module.atlas.title_cities(labels, city))
        return fake_georeference()

    patched_stages.setattr(pipeline_module.atlas, "register", fake_road_search)
    result = run_pipeline(image_path)
    assert result.status == "complete"
    # Both cities can share a single search. A county cannot be a point.
    assert calls == [{"Tampa", "Orlando"}]


def test_progress_callback_stages(image_path, patched_stages):
    patched_stages.setattr(
        pipeline_module,
        "match_places",
        lambda *args, **kwargs: fake_placement(),
    )
    stages: list[str] = []
    run_pipeline(image_path, progress=lambda stage, percent, detail: stages.append(stage))
    assert stages == ["load", "extract", "georeference", "export", "complete"]


def test_svg_private_raster_and_native_seed_coordinates(tmp_path, monkeypatch):
    path = tmp_path / "wide.png"
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 240"><rect width="100%" height="100%"/></svg>')
    sentinel = tmp_path / "wide.raster.png"
    sentinel.write_bytes(b"unrelated")
    monkeypatch.setattr(pipeline_module, "SVG_RASTER_MAX_DIMENSION", 160)
    monkeypatch.setattr(pipeline_module, "match_places", lambda *a, **k: fake_placement())
    monkeypatch.setattr(pipeline_module, "extract_ocr_labels_from_rgb", lambda *a, **k: [])
    shapes = []

    def segment(rgb, **kwargs):
        shapes.append(rgb.shape[:2])
        return fake_extraction()

    monkeypatch.setattr(pipeline_module, "segment_image", segment)
    assert run_pipeline(path).status == "complete"
    assert run_pipeline(path, options=PipelineOptions(seed_point=(300, 200))).status == "complete"
    assert shapes == [(120, 160), (240, 320)]
    assert sentinel.read_bytes() == b"unrelated"


def test_local_success_does_not_enter_live_lookup_mode(image_path, patched_stages):
    patched_stages.delenv("MAP_BOUNDARY_BLOCK_NETWORK", raising=False)
    calls = []

    def fit(*args, **kwargs):
        calls.append(pipeline_module.network_blocked())
        return fake_placement()

    patched_stages.setattr(pipeline_module, "match_places", fit)
    result = run_pipeline(image_path)
    assert result.status == "complete"
    assert calls == [True]
    assert {"load_s", "segment_s", "ocr_s", "extract_s", "georeference_s", "export_s"} <= result.summary["timings"].keys()


def test_failed_live_lookup_does_not_cache_result(image_path, patched_stages):
    from map_boundary_builder.network_policy import record_lookup_failure

    patched_stages.delenv("MAP_BOUNDARY_BLOCK_NETWORK", raising=False)
    patched_stages.setattr(pipeline_module, "LOOKUP_SECONDS", 1)
    modes = []

    def fit(*args, **kwargs):
        modes.append(pipeline_module.network_blocked())
        if not modes[-1]:
            record_lookup_failure()
        return None

    patched_stages.setattr(pipeline_module, "match_places", fit)
    patched_stages.setattr(pipeline_module, "online", fit)
    patched_stages.setattr(pipeline_module, "_read_labels", lambda *a, **kw: tuple(fake_labels() * 2))
    result = run_pipeline(image_path, city="Nowhere")
    assert modes == [True, False]
    assert result.status == "failed"
    assert not result.cacheable


def test_itinerary_rejection_requires_weak_mask_and_trip_context(image_path, patched_stages):
    extraction = fake_extraction()
    extraction.diagnostics["high_probability_fraction"] = 0.3
    patched_stages.setattr(pipeline_module, "segment_image", lambda *a, **kw: extraction)
    patched_stages.setattr(pipeline_module, "match_places", lambda *a, **kw: fake_placement())
    labels = [OcrLabel("Pick-up", 80, 50, 25, 10, 99)]
    patched_stages.setattr(pipeline_module, "extract_ocr_labels_from_rgb", lambda *a, **kw: labels)
    assert run_pipeline(image_path).status == "complete"
    labels.append(OcrLabel("Cancel ride", 80, 100, 30, 10, 99))
    assert run_pipeline(image_path).reason == "no_boundary_found"
    assert run_pipeline(image_path, options=PipelineOptions(seed_point=(60, 55))).status == "complete"
    extraction.diagnostics["high_probability_fraction"] = 0.9
    assert run_pipeline(image_path).status == "complete"


def test_deferred_ocr_retries_local_fit_before_using_network(image_path, patched_stages):
    extra = OcrLabel("Broadway", 70, 50, 45, 10, 97)
    patched_stages.setattr(pipeline_module, "supplement_sparse_labels", lambda rgb, labels: labels + (extra,))
    patched_stages.setattr(
        pipeline_module,
        "match_places",
        lambda labels, *args, **kwargs: fake_placement() if extra in labels else None,
    )
    patched_stages.setattr(pipeline_module, "live_lookups", lambda *args: pytest.fail("unexpected live request"))
    result = run_pipeline(image_path)
    assert result.status == "complete"
    assert result.labels[-1] == extra
    assert not result.summary["live_lookups_enabled"]
    assert result.summary["ocr_label_count"] == 3


def test_disabled_tesseract_skips_deferred_ocr(image_path, patched_stages):
    patched_stages.setattr(pipeline_module, "match_places", lambda *a, **k: None)
    patched_stages.setattr(pipeline_module, "city_contexts", lambda *args: [])
    patched_stages.setattr(pipeline_module, "supplement_sparse_labels", lambda *args: pytest.fail("OCR disabled"))
    result = run_pipeline(image_path, options=PipelineOptions(allow_tesseract_fallback=False))
    assert result.status == "needs_city"


@pytest.mark.parametrize("svg", [False, True])
def test_newly_read_city_retries_only_its_streets(image_path, patched_stages, svg):
    if svg:
        image_path = image_path.with_suffix(".svg")
        image_path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="120">'
            '<rect x="40" y="30" width="80" height="60" fill="blue"/></svg>'
        )
    title = OcrLabel("Austin, TX", 65, 25, 70, 12, 98)
    searches = []

    def streets(rgb, labels, city, *, global_search, **kwargs):
        areas = pipeline_module.atlas.title_cities(labels, city)
        searches.append((global_search, areas))
        return fake_georeference() if "Austin" in areas else None

    patched_stages.setattr(pipeline_module, "match_places", lambda *a, **kw: None)
    patched_stages.setattr(pipeline_module, "supplement_sparse_labels", lambda rgb, labels: labels + (title,))
    patched_stages.setattr(pipeline_module.atlas, "register", streets)
    result = run_pipeline(image_path)
    assert result.status == "complete"
    assert result.labels[-1] == title
    assert searches == [(True, set()), (False, {"Austin"})]


def test_backup_reader_warning_blocks_automatic_placement(image_path, patched_stages):
    warning = OcrLabel("NOT TO SCALE", 60, 50, 70, 14, 92)
    patched_stages.setattr(
        pipeline_module,
        "match_places",
        lambda labels, *args, **kwargs: fake_placement() if warning in labels else None,
    )
    patched_stages.setattr(
        pipeline_module, "supplement_sparse_labels", lambda rgb, labels: labels + (warning,)
    )
    result = run_pipeline(image_path)
    assert result.status == "needs_city"
    assert result.summary["not_to_scale"]
    assert result.geojson is None


def test_default_generation_never_starts_live_geocoding(image_path, patched_stages):
    from map_boundary_builder.runtime_config import GENERATION_ENV_DEFAULTS

    patched_stages.delenv("MAP_BOUNDARY_BLOCK_NETWORK", raising=False)
    default = float(GENERATION_ENV_DEFAULTS["MAP_BOUNDARY_LOOKUP_SECONDS"])
    assert default == 0
    patched_stages.setattr(pipeline_module, "LOOKUP_SECONDS", default)
    patched_stages.setattr(pipeline_module, "match_places", lambda *a, **kw: None)
    patched_stages.setattr(pipeline_module, "_read_labels", lambda *a, **kw: tuple(fake_labels() * 2))
    patched_stages.setattr(pipeline_module, "live_lookups", lambda *a: pytest.fail("unexpected live request"))
    result = run_pipeline(image_path, city="Nowhere", options=PipelineOptions(allow_manual_placement=True))
    assert result.status == "needs_city"
    assert not result.summary["live_lookups_enabled"]


@pytest.fixture
def large_image_path(tmp_path):
    rgb = np.full((900, 1600, 3), 245, dtype=np.uint8)
    rgb[300:600, 500:1100] = (60, 120, 235)
    path = tmp_path / "large.png"
    Image.fromarray(rgb).save(path)
    return path


def _dense_ocr(path, rgb, **kwargs):
    labels = fake_labels()
    if kwargs.get("rapidocr_detector_limit_side_len"):
        labels += [
            OcrLabel(text="Elm St", x=900.0, y=500.0, width=30.0, height=8.0, confidence=90),
            OcrLabel(text="Pine Rd", x=1200.0, y=200.0, width=30.0, height=8.0, confidence=90),
        ]
    return labels


def test_sparse_labels_retry_ocr_at_full_resolution(large_image_path, patched_stages):
    patched_stages.setattr(pipeline_module, "extract_ocr_labels_from_rgb", _dense_ocr)
    patched_stages.setattr(
        pipeline_module,
        "match_places",
        lambda labels, *args, **kwargs: fake_placement() if len(labels) > 2 else None,
    )
    result = run_pipeline(large_image_path, city="Austin, TX")
    assert result.status == "complete"
    assert result.summary["ocr_dense_retry_label_count"] == 4
    assert len(result.labels) == 4


def test_dense_retry_replaces_a_draft_only_when_more_reliable(large_image_path, patched_stages):
    patched_stages.setattr(pipeline_module, "extract_ocr_labels_from_rgb", _dense_ocr)
    draft = fake_placement(automatic=False, uncertainty=20)
    detailed = fake_placement(automatic=False, uncertainty=3)
    patched_stages.setattr(
        pipeline_module, "match_places", lambda labels, *a, **kw: detailed if len(labels) > 2 else draft
    )
    opts = PipelineOptions(allow_manual_placement=True)
    first = run_pipeline(large_image_path, city="Austin, TX", options=opts)
    assert first.summary["placement_uncertainty_px"] == 3
    assert first.status == "needs_city" and first.geojson is None
    detailed = fake_placement(automatic=False, uncertainty=28)
    second = run_pipeline(large_image_path, city="Austin, TX", options=opts)
    assert second.summary["placement_uncertainty_px"] == 20
    assert second.geojson is None
    detailed = fake_placement(automatic=True)
    confirmed = run_pipeline(large_image_path, city="Austin, TX", options=opts)
    assert confirmed.georeference is detailed.result


def test_small_images_skip_the_dense_ocr_retry(image_path, patched_stages):
    calls = []

    def ocr(path, rgb, **kwargs):
        calls.append(kwargs.get("rapidocr_detector_limit_side_len"))
        return fake_labels()

    patched_stages.setattr(pipeline_module, "extract_ocr_labels_from_rgb", ocr)
    patched_stages.setattr(pipeline_module, "match_places", lambda *args, **kwargs: None)
    run_pipeline(image_path, city="Austin, TX")
    assert calls == [None]


@pytest.mark.parametrize("webp", [True, False])
def test_compact_preview_preserves_original_mask(tmp_path, monkeypatch, webp):
    if webp and not pipeline_module.features.check("webp"):
        pytest.skip("Pillow has no WebP encoder")
    if not webp:
        monkeypatch.setattr(pipeline_module.features, "check", lambda name: False)
    rgb = np.full((960, 1920, 3), 211, np.uint8)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[123:701, 439:791] = True
    raw, preview = pipeline_module._write_previews(tmp_path, tmp_path / "unused", rgb, mask, True)
    with Image.open(raw) as stored:
        np.testing.assert_array_equal(np.asarray(stored) > 0, mask)
    with Image.open(preview) as stored:
        assert stored.size == (1600, 800)
        assert stored.format == ("WEBP" if webp else "PNG")


def test_risk_legend_requires_multiple_levels_and_regions():
    from dataclasses import replace

    extraction = replace(fake_extraction(), contour_count=4, diagnostics={"high_probability_fraction": 0.82})
    labels = tuple(OcrLabel(text, 20, 20, 30, 10, 95) for text in ("Hazard", "High", "High", "Moderate", "Low"))
    assert pipeline_module._unsupported_map(extraction, labels)
    assert not pipeline_module._unsupported_map(extraction, labels[1:])
    assert not pipeline_module._unsupported_map(extraction, labels[:-1])
    assert not pipeline_module._unsupported_map(replace(extraction, contour_count=1), labels)


def test_photo_rejection_requires_weak_mask_and_no_label_support():
    from dataclasses import replace

    rgb = np.random.default_rng(98).integers(0, 240, (400, 400, 3), dtype=np.uint8)
    # Broad distribution of colors with no dominant flat overlay.
    rgb = rgb // 32 * 32
    extraction = replace(fake_extraction(), diagnostics={"high_probability_fraction": 0.50})
    assert pipeline_module._unsupported_map(extraction, (), rgb)
    assert not pipeline_module._unsupported_map(extraction, tuple(fake_labels()), rgb)
    assert not pipeline_module._unsupported_map(extraction, (), np.full_like(rgb, 95))
    strong = replace(extraction, diagnostics={"high_probability_fraction": 0.94})
    assert not pipeline_module._unsupported_map(strong, (), rgb)


def test_unscaled_diagram_preserves_trace_without_guessing_city(image_path, patched_stages):
    message = OcrLabel("Map not to scale", 80, 40, 95, 12, 98)
    patched_stages.setattr(pipeline_module, "_read_labels", lambda *a, **kw: (message,))
    patched_stages.setattr(pipeline_module, "match_places", lambda *a, **kw: fake_placement())
    result = run_pipeline(image_path, city="Austin", options=PipelineOptions(allow_manual_placement=True))
    assert result.status == "needs_city" and result.summary["not_to_scale"]
    assert result.summary["pixel_geometry"]["type"] == "Polygon"
    assert result.geojson is None


def test_road_label_is_not_a_city_anchor_on_transit_diagram(monkeypatch):
    from dataclasses import replace

    extraction = replace(fake_extraction(), diagnostics={"segmentation_engine": "zone-fill"})
    rgb = np.full((120, 160, 3), 190, dtype=np.uint8)
    labels = (replace(fake_labels()[0], text="E Houston"), replace(fake_labels()[1], text="Transit Center"))
    monkeypatch.setattr(pipeline_module.atlas, "register", lambda *a, **kw: pytest.fail("guessed city"))
    assert pipeline_module._printed_transit_diagram(rgb, extraction, labels)
    assert not pipeline_module.atlas.title_cities(labels)
    result, _, _ = pipeline_module._locate(
        None,
        rgb,
        extraction,
        labels,
        None,
        PipelineOptions(allow_tesseract_fallback=False),
        {"timings": {}},
        retry=False,
    )
    assert result is None


@pytest.mark.parametrize("count", [0, 5, 12])
def test_blank_zone_thumbnail_reuses_native_labels_and_searches_once(
    image_path,
    patched_stages,
    count,
):
    from dataclasses import replace
    native = tuple(replace(fake_labels()[0], text=f"Place {i}") for i in range(count))
    reads, searches = [], []

    def read(*args, preview):
        reads.append(preview)
        return () if preview else native

    patched_stages.setattr(pipeline_module, "_read_mode", lambda *a: "preview")
    patched_stages.setattr(pipeline_module, "_read_labels", read)
    patched_stages.setattr(
        pipeline_module.atlas, "register", lambda *a, **kw: searches.append(kw.get("global_search", True))
    )
    result = run_pipeline(image_path)
    assert result.labels == native
    assert reads == [True, False]
    assert searches == [True]
    assert result.status == "needs_city"


def test_split_scale_warning_stays_review_only(image_path, patched_stages):

    labels = (
        OcrLabel("Mapnot", 75, 40, 70, 10, 95),
        OcrLabel("to scale", 73, 52, 70, 10, 95),
        *fake_labels(),
    )
    patched_stages.setattr(pipeline_module, "_read_labels", lambda *a, **kw: labels)
    patched_stages.setattr(pipeline_module.sites, "locate", lambda *a, **kw: fake_placement())
    result = run_pipeline(image_path, options=PipelineOptions(allow_manual_placement=True))
    assert result.status == "needs_city" and result.summary["not_to_scale"]
    assert result.summary["suggested_placement"]["origin_x_ratio"] == .5
    assert result.summary["suggested_placement"]["city"] == "Austin, TX"
    assert result.geojson is None and result.georeference is None


def test_detail_recovery_is_only_a_draft(image_path, patched_stages):

    diagram = (OcrLabel("Transit Center", 55, 45, 90, 16, 99), *fake_labels() * 24)
    warning = OcrLabel("Map not to cale", 70, 52, 65, 10, 96)
    reads = []

    def read(path, rgb, **kwargs):
        reads.append(kwargs.get("rapidocr_detector_limit_side_len"))
        return (*diagram, warning) if reads[-1] else diagram

    patched_stages.setattr(pipeline_module, "extract_ocr_labels_from_rgb", read)
    patched_stages.setattr(
        pipeline_module.sites,
        "locate",
        lambda rgb, labels, *a, **kw: fake_placement() if warning in labels else None,
    )
    patched_stages.setattr(
        pipeline_module.atlas, "register", lambda *a, **kw: pytest.fail("unexpected auto placement")
    )
    result = run_pipeline(image_path, options=PipelineOptions(allow_manual_placement=True))
    assert reads == [None, 896]
    assert result.status == "needs_city" and result.summary["not_to_scale"]
    assert result.summary["suggested_placement"]["city"] == "Austin, TX"
    assert result.geojson is None and result.georeference is None

    from dataclasses import replace

    patched_stages.setattr(pipeline_module, "match_places", lambda *a, **kw: fake_placement())
    retry = complete_with_city(
        image_path, replace(result, labels=diagram), "Austin", options=PipelineOptions(allow_manual_placement=True),
    )
    assert retry.summary["not_to_scale"] and retry.geojson is None
    assert reads == [None, 896]


def test_card_probe_crops_padding_but_preserves_app_chrome_for_text(tmp_path, monkeypatch):
    import _boundary_native as native

    rgb = np.full((720, 460, 3), 23, np.uint8)
    rgb[120:600, 40:420] = (160, 220, 255)
    assert native.window(rgb) == [40, 120, 420, 600]
    rgb[20:40, 100:120] = 255
    path = tmp_path / "screen.png"
    Image.fromarray(rgb).save(path)

    def check_chrome(path, image, **kw):
        np.testing.assert_array_equal(image, rgb)
        return fake_labels()

    monkeypatch.setattr(pipeline_module, "_read_labels", check_chrome)
    monkeypatch.setattr(pipeline_module, "segment_image", lambda *a, **kw: fake_extraction())
    monkeypatch.setattr(pipeline_module.atlas, "register", lambda *a, **kw: fake_georeference())
    assert run_pipeline(path).status == "complete"
