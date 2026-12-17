from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image

from map_boundary_builder import atlas, pipeline, road_match
from map_boundary_builder.georef_transform import lonlat_to_mercator
from map_boundary_builder.ocr import OcrLabel


def _map(city, light=False):
    # Uneven crop well away from the city center, rescaled to a different
    # pixel density. Include an overlay and occlusion absent from the atlas.
    tile = road_match._tile(city)
    x, y = len(tile) // 2 - 120, len(tile) // 2 + 40
    crop = tile[y - 262:y + 262, x - 327:x + 328]
    strokes = cv2.dilate(crop, np.ones((3, 3), np.uint8))
    gray = 20 + strokes // 4
    cv2.rectangle(gray, (120, 80), (450, 300), 120, 2)
    cv2.rectangle(gray, (0, 0), (180, 60), 0, -1)
    scaled = cv2.resize(gray, (752, 602))
    return cv2.cvtColor(255 - scaled if light else scaled, cv2.COLOR_GRAY2RGB)


@pytest.mark.parametrize("city,light", [("Phoenix", False), ("Nashville", True)])
def test_no_label_registration_recovers_city_offset_and_scale(city, light):
    rgb = _map(city, light)
    result = road_match.fit_roads(rgb, (), None)
    assert result is not None and result.transform.city == city
    assert not result.control_points
    assert result.road_match.tie_points >= 5
    resolution, entries = road_match._metadata()
    center = lonlat_to_mercator(*entries[city]["center"])
    position = lonlat_to_mercator(result.transform.lon, result.transform.lat)
    np.testing.assert_allclose(
        np.subtract(position, center), np.array([-120, -39.5]) * resolution, atol=65,
    )
    assert result.transform.meters_per_pixel == pytest.approx(655 * resolution / 752, rel=0.012)


def test_road_match_respects_explicit_city_and_rejects_weak_evidence():
    rgb = _map("Phoenix")
    title = OcrLabel("Phoenix, AZ", 80, 30, 100, 24, 97)
    assert road_match.fit_roads(rgb, (title,), "Phoenix, Texas") is None
    assert road_match.fit_roads(rgb, (title,), "Dallas, TX") is None
    assert road_match.fit_roads(np.zeros_like(rgb), (title,), None) is None
    repetitive = np.zeros_like(rgb)
    repetitive[::12] = 255
    repetitive[:, ::12] = 255
    assert road_match.fit_roads(repetitive, (title,), None) is None


def test_indistinguishable_tiles_are_ambiguous(monkeypatch):
    rgb = _map("Phoenix")
    tile = road_match._tile("Phoenix")
    coarse = road_match._coarse("Phoenix")
    monkeypatch.setattr(road_match, "_candidates", lambda *_: ["Phoenix", "Dallas"])
    monkeypatch.setattr(road_match, "_tile", lambda _: tile)
    stats = road_match._atlas_statistics("Phoenix")
    monkeypatch.setattr(road_match, "_atlas_statistics", lambda _: stats)
    monkeypatch.setattr(road_match, "_coarse", lambda _: coarse)
    assert road_match.fit_roads(rgb, (), None) is None


def test_single_city_title_finishes_before_tesseract_or_network(monkeypatch, tmp_path):
    path = tmp_path / "anonymous.png"
    Image.fromarray(_map("Phoenix")).save(path)
    title = OcrLabel("Phoenix, AZ", 80, 30, 100, 24, 97)
    monkeypatch.setattr(pipeline, "extract_ocr_labels_from_rgb", lambda *a, **kw: [title])
    monkeypatch.setattr(pipeline, "supplement_sparse_labels", lambda *a: pytest.fail("unnecessary OCR"))
    monkeypatch.setattr(pipeline, "live_lookups", lambda *a: pytest.fail("unnecessary network"))
    result = pipeline.run_pipeline(path, options=pipeline.PipelineOptions(seed_point=(260, 200)))
    assert result.status == "complete"
    assert result.summary["georeference"]["road_tie_points"] >= 5
    assert result.summary["georeference"]["control_points"] == 0
    assert result.geojson["features"][0]["properties"]["georeference_source"] == "osm-road-correlation"


def test_empty_atlas_windows_cannot_outrank_roads(monkeypatch):
    # Simulate the spurious perfect peaks seen on x86, including a window
    # touching only the faint outer edge of a blurred road.
    atlas = np.zeros((12, 16), np.float32)
    atlas[4:8, 6:10] = 12
    atlas[11, 15] = 0.0001
    monkeypatch.setattr(road_match, "_coarse", lambda _: atlas)
    scores = np.zeros((9, 13), np.float32)
    scores[0, 0] = scores[-1, -1] = 1.0
    scores[4, 6] = 0.81
    road_match._mask_empty_windows(scores, "test", 4, 4)
    assert scores[0, 0] == scores[-1, -1] == -1
    assert cv2.minMaxLoc(scores)[3] == (6, 4)


def test_local_refinement_corrects_scale_and_rejects_disagreement():
    from dataclasses import replace

    from map_boundary_builder.geocoder import GeocodeResult
    from map_boundary_builder.georef_transform import pixel_to_lonlat
    from map_boundary_builder.georeference import ControlPoint, GeoreferenceResult

    rgb = _map("Phoenix")
    h, w = rgb.shape[:2]
    truth = road_match.fit_roads(rgb, (), None).transform
    points = []
    for x, y in ((90, 130), (540, 160), (340, 470), (600, 475)):
        lon, lat = pixel_to_lonlat(x, y, w, h, truth)
        label = OcrLabel(str(x), x, y, 35, 10, 98)
        points.append(ControlPoint(label, GeocodeResult(label.text, lon, lat, label.text, None, 1)))
    seed = replace(truth, meters_per_pixel=truth.meters_per_pixel * 1.025, source="labels")
    fit = GeoreferenceResult(seed, points, 200, 300)
    refined = road_match.refine_label_fit(rgb, fit)
    assert refined.transform.meters_per_pixel == pytest.approx(truth.meters_per_pixel, rel=0.01)
    assert refined.control_points == points
    assert refined.road_match.tie_points >= 10
    assert refined.residual_median_m < fit.residual_median_m
    bad = replace(fit, control_points=[replace(c, label=replace(c.label, x=c.label.x + 200)) for c in points])
    assert road_match.refine_label_fit(rgb, bad) is bad
    rotated = replace(fit, transform=replace(seed, rotation_radians=0.2))
    assert road_match.refine_label_fit(rgb, rotated) is rotated


def test_preview_retries_at_full_resolution_without_road_support(tmp_path, monkeypatch):
    rgb = np.full((800, 800, 3), 15, np.uint8)
    rgb[180:640, 140:650] = 60
    cv2.rectangle(rgb, (140, 180), (650, 640), (180, 180, 180), 2)
    path = tmp_path / "blank.png"
    Image.fromarray(rgb).save(path)
    calls = []

    def read(*args, **kwargs):
        calls.append(kwargs.get("rapidocr_max_dimension"))
        return []

    monkeypatch.setattr(pipeline, "extract_ocr_labels_from_rgb", read)
    monkeypatch.setattr(pipeline, "LOOKUP_SECONDS", 0)
    result = pipeline.run_pipeline(path, options=pipeline.PipelineOptions(allow_tesseract_fallback=False))
    assert result.status == "needs_city"
    assert calls[:2] == [352, None]
    assert pipeline._read_mode(rgb, pipeline.PipelineOptions(min_control_points=5)) == "normal"


@pytest.mark.parametrize("h,w", [(18, 22), (53, 39), (86, 103), (144, 143)])
def test_frequency_search_agrees_with_spatial_match_including_edges(h, w):
    template = np.random.default_rng(7).uniform(0, 18, size=(h, w)).astype(np.float32)
    spectrum = road_match._query_spectrum(template)
    for name in ("Dallas", "Phoenix"):
        reference = road_match._coarse(name)
        expected = cv2.matchTemplate(reference, template, cv2.TM_CCOEFF_NORMED)
        actual = road_match._correlate(name, spectrum, w, h)
        road_match._mask_empty_windows(expected, name, w, h)
        road_match._mask_empty_windows(actual, name, w, h)
        np.testing.assert_allclose(actual, expected, atol=2e-5)


@pytest.mark.parametrize("angle", [-1.4, 1.4])
def test_road_fit_recovers_small_rotation(angle):
    rgb = _map("Phoenix")
    h, w = rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    rotated = cv2.warpAffine(rgb, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    result = road_match.fit_roads(rotated, (), None)
    assert result is not None
    transform = result.transform
    assert transform.city == "Phoenix"
    assert np.degrees(transform.rotation_radians) == pytest.approx(-angle, abs=0.15)
    resolution, entries = road_match._metadata()
    center = lonlat_to_mercator(*entries["Phoenix"]["center"])
    position = lonlat_to_mercator(transform.lon, transform.lat)
    np.testing.assert_allclose(np.subtract(position, center), np.array([-120, -39.5]) * resolution, atol=55)
    assert transform.meters_per_pixel == pytest.approx(655 * resolution / w, rel=0.004)


def test_flat_correlation_has_no_subpixel_correction():
    assert road_match._peak_offset(0.75, 0.75, 0.75) == 0
    assert road_match._peak_offset(0.25, 1.0, 0.75) == pytest.approx(0.25)


def test_registration_uses_the_center_of_the_pixel_grid():
    from map_boundary_builder.georef_transform import pixel_to_lonlat

    resolution, entries = road_match._metadata()
    factor = len(road_match._tile("Dallas")) / road_match.GRID
    center = road_match.GRID / 2 + 0.5 / factor
    peak = road_match.Peak("Dallas", 0.9, center, center, 640 / factor)
    fit = road_match._registration(peak, np.zeros(10), 100, 640, 480)
    corner = lonlat_to_mercator(*pixel_to_lonlat(0, 0, 640, 480, fit.transform))
    origin = lonlat_to_mercator(*entries["Dallas"]["center"])
    np.testing.assert_allclose(np.subtract(corner, origin), np.array([-319.5, 239.5]) * resolution)


@pytest.mark.parametrize("city", ["San Diego", "Denver", "Atlanta"])
def test_bottom_sheet_registration_preserves_full_image_origin(city):
    from map_boundary_builder.georef_transform import pixel_to_lonlat

    image = _map(city)
    h, w = image.shape[:2]
    screen = np.zeros((1105, w, 3), np.uint8)
    screen[:h] = image
    cv2.putText(screen, "Back", (24, h + 75), 0, 0.9, (255, 255, 255), 2)
    window = atlas.viewport(screen)
    assert window is not None and abs(window[3] - h) < 8
    fit = atlas.register(screen, window=window)
    assert fit is not None and fit.transform.city == city
    assert fit.road_match.transform == fit.transform
    resolution, entries = road_match._metadata()
    center = lonlat_to_mercator(*entries[city]["center"])
    actual = pixel_to_lonlat((w - 1) / 2, (h - 1) / 2, w, len(screen), fit.transform)
    np.testing.assert_allclose(
        np.subtract(lonlat_to_mercator(*actual), center), np.array([-120, -39.5]) * resolution, atol=65,
    )
    assert pipeline._read_mode(screen, pipeline.PipelineOptions(min_control_points=5)) == "normal"
    assert pipeline._read_mode(screen, pipeline.PipelineOptions(seed_point=(90, 170))) == "normal"


def test_overview_merges_converged_zooms_and_preserves_explicit_city():
    image = _map("Phoenix")
    h, w = image.shape[:2]
    # Gray roads outside the overlay become bright roads inside it.
    bright = np.where(image > 35, 225, 250).astype(np.uint8)
    bright[65:530, 95:600] = np.where(image[65:530, 95:600] > 35, (51, 175, 255), (0, 101, 243))
    overview = np.pad(bright, ((235, 235), (293, 293), (0, 0)), constant_values=245)
    window = atlas.viewport(overview)
    assert window is not None
    result = atlas.register(overview, window=window)
    assert result is not None and result.transform.city == "Phoenix"
    assert result.transform.meters_per_pixel == pytest.approx(655 * 32 / w, rel=0.01)
    assert atlas.register(overview, city="Dallas", window=window) is None


def test_third_competitor_still_blocks_a_duplicate_peak(monkeypatch):
    image = _map("Phoenix")
    peaks = [
        road_match.Peak("Phoenix", 0.82, 55, 64, 52),
        road_match.Peak("Phoenix", 0.81, 55, 64, 52),
        road_match.Peak("Dallas", 0.80, 55, 64, 52),
    ]
    monkeypatch.setattr(road_match, "_search", lambda *a, **kw: peaks)
    monkeypatch.setattr(road_match, "_refine", lambda _, p: (p, None, None, None, None, 100))
    monkeypatch.setattr(road_match, "_align_patches", lambda *a: pytest.fail("ambiguous solution"))
    assert road_match.fit_roads(image, (), None) is None


@pytest.mark.parametrize("city", ["Dallas", "Miami"])
def test_unlabeled_ink_boundary_registers_only_the_visible_streets(city, tmp_path, monkeypatch):
    from map_boundary_builder.georef_transform import pixel_to_lonlat

    # Build an off-center map from real road data with a pin interrupting
    # the left edge. Neither the phone panel nor the outline is in the atlas.
    tile = road_match._tile(city)
    x, y = len(tile) // 2 - 120, len(tile) // 2 + 40
    streets = cv2.dilate(tile[y - 512:y + 512, x - 420:x + 420], np.ones((6, 6), np.uint8))
    gray = cv2.resize(226 - streets // 5, (420, 512), interpolation=cv2.INTER_AREA)
    screen = np.full((860, 420, 3), 224, np.uint8)
    screen[50:562] = gray[:, :, None]
    cv2.rectangle(screen, (104, 12), (316, 42), (10, 10, 10), -1)
    cv2.rectangle(screen, (16, 591), (400, 780), (250, 250, 250), -1)
    ring = np.array([(40, 121), (211, 80), (310, 112), (308, 153), (381, 170), (355, 365),
                     (259, 396), (240, 508), (110, 446), (123, 374), (40, 331)])
    cv2.polylines(screen, [ring], True, (88, 88, 89), 2, cv2.LINE_AA)
    cv2.circle(screen, (40, 234), 18, (246, 246, 246), -1)
    cv2.circle(screen, (40, 234), 13, (35, 130, 235), -1)
    path = tmp_path / "phone.jpg"
    Image.fromarray(screen).save(path, quality=76)
    monkeypatch.setattr(pipeline, "extract_ocr_labels_from_rgb", lambda *a, **kw: [])
    monkeypatch.setattr(pipeline, "live_lookups", lambda *a: pytest.fail("unexpected network"))
    result = pipeline.run_pipeline(path)
    assert result.status == "complete"
    assert result.summary["extraction"]["engine"] == "stroke"
    assert result.summary["georeference"]["road_tie_points"] >= 9
    fit = result.georeference
    assert fit.transform.city == city and fit.road_match.transform == fit.transform
    resolution, entries = road_match._metadata()
    assert fit.transform.meters_per_pixel == pytest.approx(2 * resolution, rel=0.01)
    center = lonlat_to_mercator(*entries[city]["center"])
    lonlat = pixel_to_lonlat(209.5, 305.5, 420, 860, fit.transform)
    np.testing.assert_allclose(
        np.subtract(lonlat_to_mercator(*lonlat), center), np.array([-120.5, -39.5]) * resolution, atol=95,
    )


@pytest.mark.parametrize("city", ["Miami", "Nashville"])
def test_small_card_with_light_and_dark_roads_preserves_native_coordinates(city):
    from map_boundary_builder.georef_transform import pixel_to_lonlat

    # A landscape card inside a much taller support screen. Simulate
    # white local streets and dark highways beneath the map text.
    tile = road_match._tile(city)
    x, y = len(tile) // 2 - 260, len(tile) // 2 + 44
    part = tile[y - 480:y + 480, x - 600:x + 600]
    roads = cv2.dilate(part, np.ones((6, 6), np.uint8))
    gray = np.full(roads.shape, 224, np.uint8)
    gray[roads > 0] = 250
    gray[roads > 205] = 186
    screen = np.full((920, 536, 3), 218, np.uint8)
    screen[250:634, 28:508] = cv2.resize(gray, (480, 384), interpolation=cv2.INTER_AREA)[:, :, None]
    cv2.putText(screen, "Downtown", (249, 467), 0, 0.65, (133, 133, 133), 2)
    ring = np.array([(67, 368), (236, 331), (292, 367), (334, 349), (412, 357), (471, 438),
                     (363, 475), (405, 528), (324, 548), (128, 540), (109, 483), (77, 473)])
    cv2.polylines(screen, [ring], True, (90, 90, 90), 2, cv2.LINE_AA)
    encoded = cv2.imencode(".jpg", screen, [cv2.IMWRITE_JPEG_QUALITY, 76])[1]
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    window = (134, 367, 270, 146)
    fit = road_match.fit_window(image, (), None, window, outline=True)
    assert fit is not None and fit.transform.city == city
    assert fit.road_match.tie_points >= 9
    resolution, entries = road_match._metadata()
    assert fit.transform.meters_per_pixel == pytest.approx(2.5 * resolution, rel=0.01)
    center = lonlat_to_mercator(*entries[city]["center"])
    actual = pixel_to_lonlat(267.5, 441.5, 536, 920, fit.transform)
    np.testing.assert_allclose(
        np.subtract(lonlat_to_mercator(*actual), center), np.array([-260.5, -43.5]) * resolution, atol=95,
    )
    assert road_match.fit_window(image, (), "Denver", window, outline=True) is None
    assert road_match.fit_window(cv2.flip(image, 1), (), None, window, outline=True) is None


def test_miami_atlas_includes_streets_west_of_the_city_center():
    # Check continuity of the road data beyond the central city. A crop
    # resampled from the atlas alone cannot reveal missing coverage.
    streets = road_match._tile("Miami")
    side = len(streets)
    western = streets[side // 3:2 * side // 3, side // 6:side // 4]
    assert np.count_nonzero(western) > 0.01 * western.size


@pytest.mark.parametrize("crop", [False, True])
def test_tinted_regional_card_preserves_scale_without_ocr(tmp_path, monkeypatch, crop):
    from map_boundary_builder.georef_transform import pixel_to_lonlat

    # This off-center viewport spans 112.64 projected km. No city tile
    # contains the full road network. The polygon is unrelated to the atlas.
    tile = road_match._tile("Bay Area")
    part = tile[260:2020, 90:1850]
    roads = cv2.dilate(part, np.ones((7, 7), np.uint8))
    gray = cv2.resize(231 - roads // 10, (440, 440), interpolation=cv2.INTER_AREA)
    screen = np.full((1050, 540, 3), 219, np.uint8)
    panel = screen[280:720, 50:490]
    panel[:] = gray[:, :, None]
    ring = np.array([(21, 168), (78, 42), (215, 68), (216, 19), (360, 83), (387, 193),
                     (350, 228), (421, 337), (339, 419), (212, 368), (120, 390), (144, 313), (33, 298)])
    truth = cv2.fillPoly(np.zeros(gray.shape, np.uint8), [ring], 1).astype(bool)
    panel[truth] -= np.array([0, 66, 28], np.uint8)
    cv2.polylines(panel, [ring], True, (27, 27, 27), 2, cv2.LINE_AA)
    cv2.putText(panel, "Downtown", (220, 220), 0, 0.57, (130, 130, 130), 2)
    image = panel if crop else screen
    path = tmp_path / "card.jpg"
    Image.fromarray(image).save(path, quality=77)
    monkeypatch.setattr(pipeline, "extract_ocr_labels_from_rgb", lambda *a, **kw: pytest.fail("unexpected OCR"))
    monkeypatch.setattr(pipeline, "live_lookups", lambda *a: pytest.fail("unexpected network"))
    result = pipeline.run_pipeline(path, city="San Francisco Bay Area, CA" if crop else None)
    assert result.status == "complete"
    assert result.summary["extraction"]["engine"] == "bordered"
    fit = result.georeference
    assert fit.transform.city == "Bay Area" and fit.road_match.tie_points >= 10
    assert fit.transform.meters_per_pixel == pytest.approx(256, rel=0.005)
    center = lonlat_to_mercator(*road_match._metadata()[1]["Bay Area"]["center"])
    x, y = (219.5, 219.5) if crop else (269.5, 499.5)
    location = pixel_to_lonlat(x, y, image.shape[1], image.shape[0], fit.transform)
    np.testing.assert_allclose(
        np.subtract(lonlat_to_mercator(*location), center), np.array([-54.5, -115.5]) * 64, atol=90,
    )
    mask = result.extraction.mask
    zone = mask if crop else mask[280:720, 50:490]
    assert np.sum(zone & truth) / np.sum(zone | truth) > 0.985
    assert road_match.fit_region(image, mask, "Dallas") is None
    assert road_match.fit_region(cv2.flip(image, 1), np.fliplr(mask), None) is None


def test_regional_thumbnail_retry_requires_agreement(monkeypatch):
    from types import SimpleNamespace

    frame = np.zeros((280, 280, 3), np.uint8)
    mask = np.ones(frame.shape[:2], dtype=bool)
    attempts = []

    def match(_, regions, size):
        attempts.append(size)
        assert "Bay Area" in regions
        return SimpleNamespace(
            transform=SimpleNamespace(city="Bay Area", lon=-122.2 if size == 384 else -122.5,
                                      lat=37.5, meters_per_pixel=350),
            road_match=SimpleNamespace(tie_points=8 if size == 384 else 12),
        )

    monkeypatch.setattr(road_match, "_match_region", match)
    assert road_match.fit_region(frame, mask, None) is None
    assert attempts == [384, 256]


@pytest.mark.parametrize("city,close", [("Denver", False), ("Dallas", True)])
def test_street_field_recovers_rotated_compressed_maps_and_corners(city, close):
    from tools.evaluate_street_fit import measure, render

    scene = render(city, np.random.default_rng(553), angle=1.65, size=500, close=close)
    result = measure(*scene, city)
    assert result["predicted"] == city
    # The uneven resize is deliberately half a feature pixel off-center.
    assert result["center_m"] < 8
    assert result["worst_corner_m"] < 18
    assert measure(*scene, city, mirrored=True)["predicted"] is None
    image = scene[0]
    window = road_match.overview_window(image)
    assert road_match.fit_overview(image, (), "Orlando", window) is None
    assert road_match.fit_overview(image, (), "Denver, Texas", window) is None


def test_street_search_checks_detail_and_rejects_multiple_verified_places(monkeypatch):
    from tools.evaluate_street_fit import render

    image, *_ = render("Austin", np.random.default_rng(553), angle=1.65, size=500)
    window = road_match.overview_window(image)
    assert road_match.fit_overview(image, (), "Austin", window) is not None
    monkeypatch.setattr(road_match, "_street_details", lambda *args: None)
    assert road_match.fit_overview(image, (), "Austin", window) is None

    def competing(*args, **kwargs):
        return [(road_match.Peak(city, 0.8, 62, 69, 72), np.zeros(13), 100)
                for city in ("Denver", "Austin")]

    monkeypatch.setattr(road_match, "_street_matches", competing)
    assert road_match.fit_overview(image, (), None, window) is None


def test_unguided_overview_uses_fine_verification_before_full_ocr(tmp_path, monkeypatch):
    from tools.evaluate_street_fit import render

    image, *_ = render("Denver", np.random.default_rng(553), angle=1.65, size=500)
    path = tmp_path / "anonymous.png"
    Image.fromarray(image).save(path)
    calls = []

    def read(*args, **kwargs):
        calls.append(kwargs.get("rapidocr_max_dimension"))
        return []

    monkeypatch.setattr(pipeline, "extract_ocr_labels_from_rgb", read)
    monkeypatch.setattr(pipeline, "live_lookups", lambda *a: pytest.fail("unexpected network"))
    result = pipeline.run_pipeline(path, options=pipeline.PipelineOptions(min_confidence=0.55))
    assert result.status == "complete"
    assert result.georeference.transform.city == "Denver"
    assert result.georeference.road_match.tie_points >= 9
    assert "street_field_s" in result.summary["timings"]
    assert calls == [352]


@pytest.mark.parametrize(
    "anchors,refined,type_height,error_px,check_streets",
    [
        (3, False, 12, 2, True),
        (5, True, 12, 2, True),
        (8, False, 12, 2, False),
        (8, True, 12, 2, False),
        (8, False, 5, 3, True),  # A few pixels are large relative to tiny type.
        (8, False, 60, 10, True),  # A large label still cannot excuse broad scatter.
    ],
)
def test_large_overlay_checks_sparse_or_imprecise_label_fits(
    tmp_path, monkeypatch, anchors, refined, type_height, error_px, check_streets
):
    from dataclasses import replace

    from map_boundary_builder.geocoder import GeocodeResult
    from map_boundary_builder.georeference import ControlPoint, GeoreferenceResult
    from tools.evaluate_street_fit import render

    image, *_ = render("Denver", np.random.default_rng(553), angle=0, size=1150)
    path = tmp_path / "large.png"
    Image.fromarray(image).save(path)
    from map_boundary_builder.alignment import Placement

    monkeypatch.setattr(pipeline, "extract_ocr_labels_from_rgb", lambda *a, **kw: [])
    fit = road_match.fit_overview(image, (), "Denver", road_match.overview_window(image))
    assert fit is not None
    transform = replace(fit.transform, source="label-fit", confidence=0.95, rotation_radians=0.0)
    points = [
        ControlPoint(
            OcrLabel(str(x), x, 200, 25, type_height, 99),
            GeocodeResult(str(x), transform.lon, transform.lat, str(x), None, 1),
        )
        for x in range(100, 100 + 100 * anchors, 100)
    ]
    residual = error_px * transform.meters_per_pixel
    labels = GeoreferenceResult(
        transform, points, residual / 2, residual, road_match=fit.road_match if refined else None
    )
    monkeypatch.setattr(pipeline, "match_places", lambda *a, **kw: Placement(labels, True, 1.0, 2.0))
    calls = []

    def verify(*args, **kwargs):
        calls.append(True)
        return fit

    monkeypatch.setattr(atlas, "register", verify)
    result = pipeline.run_pipeline(path)
    assert result.status == "complete"
    assert bool(calls) == check_streets
    assert result.georeference is (fit if check_streets else labels)
