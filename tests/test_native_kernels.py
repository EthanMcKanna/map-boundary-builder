"""Independent numerical checks for the kernels used by the public pipeline."""

from concurrent.futures import ThreadPoolExecutor
from math import pi

import _boundary_native as native
import cv2
import numpy as np
import pytest
from PIL import Image, ImageOps
from shapely.geometry import Polygon, shape

from map_boundary_builder.decode import decode
from map_boundary_builder.geojson import geometry_to_geojson
from map_boundary_builder.georef_transform import GeoreferenceTransform, pixel_to_lonlat
from map_boundary_builder.proposals import vectorize


def test_solver_estimates_rotated_camera_and_counts_each_name_once():
    gain = 5.75 * np.exp(0.28j)
    offset = -9303290 + 5192215j
    pixels = [(70, 110), (790, 366), (134, 728), (603, 89), (293, 389), (504, 614)]
    rows = []
    for i, (x, y) in enumerate(pixels):
        z = offset + gain * complex(x, -y)
        rows.append([x, y, z.real, z.imag, i, i, 1.0])
    # One duplicate OCR box, one repeated name, one distant bad association.
    rows.extend([rows[0][:4] + [0, 88, 0.7], rows[1][:4] + [19, 1, 0.8], [99, 200, 0, 0, 7, 7, 0.9]])
    best = native.solve(np.asarray(rows), 920, 800, 15.0, 0.5, 200.0, pi)[0]
    np.testing.assert_allclose(best[:4], [gain.real, gain.imag, offset.real, offset.imag], rtol=0, atol=1e-6)
    assert sorted(best[-1]) == list(range(len(pixels)))
    assert max(best[5:8]) < 1e-6
    assert best[10] < 1e-6
    z = np.array([complex(x, y) for x, y in pixels])
    reach = max(abs(z.mean() - p) for p in [0, 920, 800j, 920 + 800j])
    assert best[11] == pytest.approx(np.sqrt((1 + reach**2 / z.var()) / len(z)))
    assert native.solve(np.asarray(rows[:2]), 920, 800, 15.0, 0.5, 200.0, pi) == []


@pytest.mark.parametrize("size", [64, 128])
def test_paired_fft_matches_direct_normalized_correlation_and_is_thread_safe(size):
    rng = np.random.default_rng(size)
    tiles = rng.standard_normal((5, size, size), dtype=np.float32)

    def transform(x):
        return cv2.dft(x, flags=cv2.DFT_COMPLEX_OUTPUT)

    grid = native.SearchGrid(tiles, np.stack([transform(t) for t in tiles]))
    windows = [(17, 25, -2.0), (43, 33, -2.0), (size, size, -2.0), (size - 7, size - 3, -2.0)]
    queries = [rng.standard_normal((h, w), dtype=np.float32) for w, h, _ in windows]
    spectra = np.stack([transform(native.spectrum_input(q, size)) for q in queries])

    def search(threads):
        return grid.search(spectra, windows, [0, 2, 3, 4], threads)

    expected = search(1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert all(r == expected for r in pool.map(search, [1, 2, 4, 3]))
    for query, peaks in zip(queries, expected, strict=True):
        assert {p[1] for p in peaks} == {0, 2, 3, 4}
        for i in (0, 2, 3, 4):
            direct = cv2.matchTemplate(tiles[i], query, cv2.TM_CCOEFF_NORMED)
            _, value, _, location = cv2.minMaxLoc(direct)
            best = next(r for r in peaks if r[1] == i)
            assert best[2:] == location
            assert best[0] == pytest.approx(value, abs=2e-6)
    with pytest.raises(ValueError):
        grid.search(spectra, windows, [5], 1)


@pytest.mark.parametrize("radius", [1, 3, 4, 5, 12])
def test_patch_correlations_match_direct_samples_on_uneven_cells(radius):
    rng = np.random.default_rng(radius)
    h, w, cells, pad = 38, 41, 3, radius + 3
    tile = rng.standard_normal((h + 2 * pad, w + 2 * pad), dtype=np.float32)
    query = rng.standard_normal((h, w), dtype=np.float32)
    pose = (pad + (w - 1) / 2, pad + (h - 1) / 2, w, 0.0)
    rows = native.verify(query, tile, pose, cells, radius)
    assert len(rows) == cells**2
    for k, (_, _, dx, dy, best, runner, center) in enumerate(rows):
        j, i = divmod(k, cells)
        y, end_y = j * h // cells, (j + 1) * h // cells
        x, end_x = i * w // cells, (i + 1) * w // cells
        region = tile[y + pad - radius : end_y + pad + radius, x + pad - radius : end_x + pad + radius]
        samples = np.lib.stride_tricks.sliding_window_view(region, (end_y - y, end_x - x))
        samples = samples[:, :, ::2, ::2].astype(float)
        target = query[y:end_y:2, x:end_x:2].astype(float)
        samples -= samples.mean(axis=(2, 3), keepdims=True)
        target -= target.mean()
        scores = np.sum(samples * target, axis=(2, 3)) / (
            np.linalg.norm(target) * np.linalg.norm(samples, axis=(2, 3))
        )
        by, bx = np.unravel_index(scores.argmax(), scores.shape)
        yy, xx = np.indices(scores.shape)
        second = scores[np.maximum(abs(yy - by), abs(xx - bx)) > 2].max(initial=-1)
        assert abs(dx + radius - bx) <= 0.5 and abs(dy + radius - by) <= 0.5
        assert (best, runner, center) == pytest.approx(
            (scores.max(), second, scores[radius, radius]), abs=1e-10
        )


def test_grid_lines_alone_cannot_supply_independent_street_evidence():
    # A perfectly registered repetitive field receives normalized correlation
    # one even though many cities share that same lattice.
    y, x = np.indices((160, 160))
    im = ((x % 30 < 3) * 1.0 + (y % 27 < 3)).astype(np.float32)
    tile = np.pad(im, 10)
    center = (89.5, 89.5, 160.0, 0.0)
    assert native.optimize(im, tile, center, 0)[0] > 0.99
    assert native.distinctive(im, tile, center)[0] < 1e-6
    rng = np.random.default_rng(513)
    detail = rng.standard_normal(im.shape, dtype=np.float32)
    fraction, correlation = native.distinctive(detail, np.pad(detail, 10), center)
    assert fraction > 0.65 and correlation > 0.9999


def test_fractional_area_integration_matches_reference_on_strided_inputs():
    rng = np.random.default_rng(395708)
    for _ in range(45):
        h, w = rng.integers(2, 230, size=2)
        image = rng.standard_normal((h, w), dtype=np.float32)[:, ::-1]
        width, height = int(rng.integers(1, w + 1)), int(rng.integers(1, h + 1))
        expected = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        np.testing.assert_allclose(native.area(image, width, height), expected, atol=2e-6)


def test_edge_walk_retains_island_in_hole_and_projected_winding():
    mask = np.zeros((109, 147), np.uint8)
    mask[0:90, 5:120] = 1
    mask[16:73, 18:104] = 0
    mask[38:57, 31:48] = 1
    mask[40:52, 34:44] = 0
    mask[80:104, 123:144] = 1
    geometry = vectorize(mask, 1.5)
    assert geometry.area == mask.sum()
    assert len(geometry.geoms) == 3
    assert sum(len(p.interiors) for p in geometry.geoms) == 2
    t = GeoreferenceTransform("test", -85, 37, 0.3, 0.7, 12, 0.43, 0.9, "test")
    world = shape(geometry_to_geojson(geometry, 147, 109, t))
    assert world.is_valid and len(world.geoms) == 3
    assert all(p.exterior.is_ccw and not any(ring.is_ccw for ring in p.interiors) for p in world.geoms)
    point = geometry.geoms[0].exterior.coords[0]
    expected = pixel_to_lonlat(*point, 147, 109, t)
    np.testing.assert_allclose(world.geoms[0].exterior.coords[0], expected, atol=5.1e-8, rtol=0)


def test_world_limits_reject_projection_instead_of_wrapping_a_contour():
    t = GeoreferenceTransform("edge", 179.999, 0, 0, 0, 500, 0, 0.88, "test")
    with pytest.raises(ValueError, match="Mercator"):
        geometry_to_geojson(Polygon([(2, 2), (20, 5), (30, 90)]), 90, 90, t)


def test_text_components_keep_source_coordinates_and_ctc_blanks():
    signals = np.zeros((96, 128), np.float32)
    signals[7:11, 10:33] = 0.93
    signals[57:64, 30:70] = 0.9
    boxes = native.lines(signals, 256, 192, 1)
    assert len(boxes) == 1
    x, y, w, h, angle, score = boxes[0]
    assert x == pytest.approx(99.5) and y == pytest.approx(120.5)
    assert w > h and angle == 0 and score == pytest.approx(0.9)
    alphabet = native.CTC(["", "É", "a", "n"])
    text, confidence = alphabet.read(np.eye(4, dtype=np.float32)[[0, 1, 1, 0, 3, 0, 3, 2]][None])
    assert text == "Énna" and confidence == 100
    with pytest.raises(ValueError):
        alphabet.read(np.zeros((1, 8, 3), np.float32))


def test_alpha_and_exif_are_in_the_preview_coordinate_system(tmp_path):
    rng = np.random.default_rng(453)
    data = rng.integers(0, 256, (31, 55, 4), dtype=np.uint8)
    png = tmp_path / "sample.png"
    original = Image.fromarray(data)
    original.save(png)
    expected = Image.alpha_composite(Image.new("RGBA", original.size, "white"), original).convert("RGB")
    np.testing.assert_array_equal(decode(png, svg_limit=None), np.asarray(expected))
    exif = Image.Exif()
    exif[274] = 6
    file = tmp_path / "rotated.jpg"
    original.convert("RGB").save(file, exif=exif)
    with Image.open(file) as image:
        np.testing.assert_array_equal(
            decode(file, svg_limit=None), np.asarray(ImageOps.exif_transpose(image))
        )


@pytest.mark.parametrize(
    "call",
    [
        lambda: native.window(np.zeros((0, 12, 3), np.uint8)),
        lambda: native.rgb(np.zeros((8, 8, 2), np.uint8)),
        lambda: native.propose(np.zeros((40, 40, 3), np.uint8), (40, 0), None),
        lambda: native.learned(np.array([[0.81, np.nan]]), 0.5),
        lambda: native.sample_line(np.zeros((10, 10, 3), np.uint8), [1, 2, 3, np.nan, 0, 0.7], False),
        lambda: native.contours(np.ones((8, 8), np.uint8), -1),
        lambda: native.area(np.zeros((6, 3)), 5, 2),
        lambda: native.verify(np.ones((3, 4)), np.ones((7, 5)), [0, 0, 1, 0], 13, 2),
        lambda: native.solve(np.full((5, 7), np.nan), 120, 120, 4.0, 1.0, 100.0, pi),
        lambda: native.solve(np.ones((5, 7)), 120, 120, 4.0, 1.0, np.inf, pi),
        lambda: native.solve(np.ones((5, 7)), 120, 120, np.inf, 1.0, 100.0, pi),
        lambda: native.solve(np.ones((5, 7)), 120, 120, 4.0, 1.0, 100.0, np.inf),
        lambda: native.project(np.empty((0, 2)), 0.0, 0.0, 0.0, 0.0, 1.0, np.nan),
        lambda: native.diagram(np.ones((3, 8)), np.ones((1, 4))),
        lambda: native.Gazetteer(b"incomplete\\tfirst row"),
    ],
)
def test_invalid_buffers_raise_value_errors(call):
    with pytest.raises(ValueError):
        call()


def test_t_junction_stays_a_touch_after_non_linear_projection():
    from shapely.geometry import MultiPolygon

    larger = Polygon([(10, 10), (90, 90), (90, 10)])
    smaller = Polygon([(50, 50), (50, 80), (20, 80)])
    pixels = MultiPolygon([larger, smaller])
    assert pixels.is_valid
    pose = GeoreferenceTransform("San Diego", -117.0, 32.7, 0.5, 0.5, 150.0, 0.0, 0.92, "test")
    world = shape(geometry_to_geojson(pixels, 100, 100, pose))
    assert world.is_valid and len(world.geoms) == 2
    a, b = world.geoms
    assert a.touches(b) and a.intersection(b).geom_type == "Point"


def test_parallel_pose_fits_are_ordered_and_match_individual_fits():
    rng = np.random.default_rng(201693)
    query = rng.standard_normal((56, 72), dtype=np.float32)
    tiles = [np.pad(query.copy(), i) for i in range(4, 13)]
    guesses = [((t.shape[1] - 1) * 0.5 + 0.3, (t.shape[0] - 1) * 0.5 + 0.3, 72.0, 0.004) for t in tiles]
    expected = [native.optimize(query, t, p, 6) for t, p in zip(tiles, guesses, strict=True)]
    for threads in (1, 2, 4, 8):
        assert native.optimize_many(query, tiles, guesses, 6, threads) == expected
    with pytest.raises(ValueError):
        native.optimize_many(query, tiles, guesses[:-1], 6, 4)
    with pytest.raises(ValueError):
        native.optimize_many(query, tiles, guesses, 6, 0)
    with pytest.raises(ValueError):
        native.optimize_many(query, tiles, guesses[:-1] + [(1.0, 2.0, 3.0, float("nan"))], 6, 4)


@pytest.mark.parametrize("background,delta", [(70, 105), (230, -105), (200, 41), (71, -49)])
def test_centerlines_recover_subpixel_translation_scale_and_rotation(background, delta):
    from map_boundary_builder import atlas

    crop = atlas.tile("Houston")[588:1468, 529:1529]
    gray = background + (delta / 255) * cv2.GaussianBlur(crop, (3, 3), 0.6).astype(float)
    frame = cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    peak = atlas.Peak(0.6, "Houston", 6.0, 3.1, 1001.3, 0.00085)
    accepted = atlas.Match(peak, 34, 0.6, 1.0, 0.77)
    updated, shift = atlas.centerlines(frame, accepted)
    assert 1 < shift < 4 and updated.support == accepted.support
    assert updated.peak.x == pytest.approx(5.0, abs=0.1)
    assert updated.peak.y == pytest.approx(4.0, abs=0.1)
    assert updated.peak.span == pytest.approx(1000.0, abs=0.2)
    assert updated.peak.angle == pytest.approx(0.0, abs=0.00025)
    assert atlas.centerlines(np.zeros_like(frame), accepted) == (accepted, 0.0)
    # Evidence in a single quadrant is insufficient to move the camera.
    frame[: frame.shape[0] // 2] = 0
    frame[:, : frame.shape[1] // 2] = 0
    assert atlas.centerlines(frame, accepted) == (accepted, 0.0)


def test_centerline_bounds():
    gray = np.zeros((5, 32), np.uint8)
    for start, budget in [
        ((0.0, np.nan, 24.0, 0.0), 1000),
        ((0.0, 0.0, 0.0, 0.0), 1000),
        ((12.0, 8.0, 24.0, 0.0), 100000),
    ]:
        with pytest.raises(ValueError):
            native.centerlines(gray, gray, start, budget)


@pytest.mark.parametrize("ink,paper", [(25, 216), (240, 14)])
def test_fast_text_boxes_need_repeated_edges_and_return_source_coordinates(ink, paper):
    gray = np.full((240, 410), paper, np.uint8)
    cv2.line(gray, (20, 20), (340, 180), ink, 2, cv2.LINE_AA)
    cv2.line(gray, (280, 225), (310, 5), ink, 2, cv2.LINE_AA)
    assert native.glyphs(gray, 820, 480, 32) == []
    gray.fill(paper)
    for name, origin, scale in [("Richmond", (24, 80), 0.45), ("Garden Heights", (180, 180), 0.52)]:
        cv2.putText(gray, name, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, ink, 1, cv2.LINE_AA)
    boxes = native.glyphs(gray, 820, 480, 32)
    assert len(boxes) == 2
    for box, center in zip(sorted(boxes), [(120, 152), (486, 352)]):
        assert box[:2] == pytest.approx(center, abs=5)
        assert box[2] > 2 * box[3] > 0
    assert native.glyphs(gray, 820, 480, 1) == boxes[:1]
    with pytest.raises(ValueError):
        native.glyphs(gray, 820, 480, 0)


def test_gradients_on_a_single_blurred_road_do_not_count_as_many_strokes():
    gray = np.full((110, 160), 15, np.uint8)
    gray[50:59, 50:57] = [44, 78, 121, 164, 207, 154, 83]
    assert native.glyphs(gray, 160, 110, 5) == []
    gray[50:59, 50:57] = [15, 100, 15, 100, 15, 100, 15]
    assert len(native.glyphs(gray, 160, 110, 5)) == 1


def test_weak_ink_adapts_to_local_polarity_and_clamps_contrast():
    gray = np.array([[85, 95, 100, 0, 108, 203, 234, 0]], np.uint8)
    paper = np.array([[85, 85, 106, 54, 0, 214, 200, 252]], np.uint8)
    edges, text = native.letter_ink(gray, paper)
    assert edges.tolist() == [[0, 20, 0, 0, 216, 22, 0, 255]]
    np.testing.assert_equal(text[:, :, 0], [[255, 195, 255, 255, 0, 189, 255, 0]])
    np.testing.assert_equal(text[:, :, 1], text[:, :, 0])
    np.testing.assert_equal(text[:, :, 2], text[:, :, 0])
    for invalid in [text, gray.T, gray[:0]]:
        with pytest.raises(ValueError):
            native.letter_ink(gray, invalid)


def test_repeated_tilt_and_low_contrast_text():
    page = np.full((420, 680), 230, np.uint8)
    names = (
        "Richmond",
        "Oak Ridge",
        "Hill Road",
        "Atlanta",
        "Bellevue",
        "Lexington",
        "Brooklyn",
        "Greenfield",
    )
    for i, name in enumerate(names):
        cv2.putText(
            page,
            name,
            (142 + 275 * (i % 2), 100 + 80 * (i // 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.57,
            25,
            1,
            cv2.LINE_AA,
        )
    rotated = cv2.warpAffine(page, cv2.getRotationMatrix2D((340, 210), 26, 1), (680, 420), borderValue=230)
    boxes = native.glyphs(rotated, 680, 420, 32)
    assert sum(abs(b[4] + np.deg2rad(26)) < 0.04 for b in boxes) >= 7
    faded = 230 - ((230 - page) // 5)
    assert not native.glyphs(faded, 680, 420, 32)
    assert len(native.faint_glyphs(faded, 680, 420, 32)) >= 7
    assert not native.faint_glyphs(np.full_like(page, 230), 680, 420, 32)


def test_precomputed_pyramid_has_the_same_regions_in_the_same_order():
    from map_boundary_builder import atlas

    for side, extents in ((atlas.SIDE, atlas.SCALES), (2 * atlas.SIDE, atlas.SCALES[:1])):
        expected = atlas.search_images((atlas.tile(city) for city in atlas.entries()), side, extents)
        np.testing.assert_array_equal(atlas._search_planes(side, extents), expected)
        if side == atlas.SIDE:
            reverse = expected.reshape((-1, len(extents), side, side))[:, ::-1].reshape(expected.shape)
            np.testing.assert_array_equal(atlas._search_planes(side, extents[::-1]), reverse)


def test_simultaneous_cold_misses_share_one_resource_and_a_failure_can_retry():
    from threading import Barrier, Event

    from map_boundary_builder.resources import cached_resource

    ready = Barrier(6, timeout=5)
    loading, release = Event(), Event()
    calls = []

    @cached_resource(maxsize=2)
    def load(name):
        calls.append(name)
        if len(calls) == 1:
            raise RuntimeError("temporary")
        loading.set()
        assert release.wait(timeout=5)
        return object()

    with pytest.raises(RuntimeError, match="temporary"):
        load("A")

    def request():
        ready.wait()
        return load("A")

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(request) for _ in range(6)]
        assert loading.wait(timeout=5)
        release.set()
        values = [f.result() for f in futures]
    assert all(item is values[0] for item in values)
    assert calls == ["A", "A"]
    assert load.cache_info().hits == 5
    load.cache_clear()
    assert load("A") is not values[0]


def test_stroke_matcher_requires_finite_bounded_road_inputs():
    rgb = np.zeros((120, 160, 3), np.uint8)
    captions = np.array([[0, 50, 16], [1, 64, 85]], np.float32)
    edges = np.array([[0, 0, 0, 10, 10]], np.float32)
    assert native.align_streets(rgb, captions, edges) is None
    for invalid in [
        np.array([[2.0, 0, 0, 10, 10]]),
        np.full((1, 5), np.inf),
        np.zeros((10001, 5)),
        np.zeros((5, 3)),
        np.full((1, 5), np.nan),
    ]:
        with pytest.raises(ValueError):
            native.align_streets(rgb, captions, invalid)
    with pytest.raises(ValueError):
        native.align_streets(rgb[:50], captions, edges)


def test_stroke_analysis_limits_and_minimum_size():
    small = np.zeros((130, 160, 3), np.uint8)
    for dims in [(161, 1601, 3), (1601, 128, 3), (128, 128, 2)]:
        with pytest.raises(ValueError):
            native.isolated_ink(small, np.zeros(dims, np.uint8))
    with pytest.raises(ValueError):
        native.isolated_ink(np.zeros((769, 769, 3), np.uint8), small)
    assert native.text_bars(small[:3]) == 0
    assert native.isolated_ink(small[:3], small) is None


def test_compiled_names_keep_unicode_nearest_and_duplicate_records():
    from map_boundary_builder import place_index

    for name in place_index.TABLES:
        source = place_index._source(name)
        a = native.Gazetteer(place_index._inflate(source))
        b = native.Gazetteer.unpack(a.pack())
        assert len(a) == len(b) and a.pack() == b.pack()
        probes = ["victoriapark", "hongkong", "新宿", "münchen", "london", "tulsa", "seatt1e"]
        for fuzzy in (True, False):
            assert a.lookup(probes, fuzzy) == b.lookup(probes, fuzzy)
        assert a.nearby(11.573, 48.137) == b.nearby(11.573, 48.137)


def test_damaged_or_stale_name_index_falls_back_to_the_matching_table(tmp_path, monkeypatch):
    import gzip
    import struct

    from map_boundary_builder import place_index

    monkeypatch.setenv("MAP_BOUNDARY_INDEX_DIR", str(tmp_path))
    data = b"riverside\tRiverside\t-11739617\t3395384\t303871\tUS.CA\tcity\n"
    monkeypatch.setattr(place_index, "_source", lambda name: gzip.compress(data, mtime=0))
    assert place_index.build("example", tmp_path) == 1
    file = tmp_path / "example.idx"
    compiled = file.read_bytes()
    db = place_index.load("example")
    assert db.lookup(["riverside"], False)[0][2] == "Riverside"
    file.write_bytes(compiled[:-1])
    assert place_index.load("example").pack() == db.pack()
    file.write_bytes(compiled)
    data = data.replace(b"Riverside", b"Updated name")
    assert place_index.load("example").lookup(["riverside"], False)[0][2] == "Updated name"
    payload = db.pack()
    for damaged in (
        b"",
        payload[:-1],
        payload + b"tail",
        struct.pack("<I", 0xFFFFFFFF) + payload[4:],
        payload[:4] + struct.pack("<I", 0xFFFFFFFF) + payload[8:],
        payload[:8] + b"\x01\x00" + payload[10:],
        payload[:16] + struct.pack("<i", 18000001) + payload[20:],
    ):
        with pytest.raises(ValueError):
            native.Gazetteer.unpack(damaged)


def test_color_ink_keeps_caption_edges_on_equal_brightness_tint():
    # Achromatic lettering and the blue overlay have nearly the same
    # luminance. Their red and blue channels still distinguish them.
    paper = np.array([[[37, 90, 140], [115, 185, 245], [50, 50, 50], [200, 200, 200]]], np.uint8)
    image = np.array([[[80] * 3, [171] * 3, [47] * 3, [202] * 3]], np.uint8)
    edges, text = native.letter_ink(image, paper)
    assert edges[0, 0] >= 42 and edges[0, 1] >= 74
    assert edges[0, 2:].tolist() == [0, 0]
    np.testing.assert_equal(text[:, :, 0], text[:, :, 2])
    for malformed in [image[:, :, :2], image[:, :, 0], image[:, 1:], image[:0]]:
        with pytest.raises(ValueError):
            native.letter_ink(malformed, paper)
    neutral = np.repeat(image[:, :, 0:1], 3, axis=2)
    for a, b in zip(
        native.letter_ink(neutral, neutral[:, ::-1]), native.letter_ink(neutral[:, :, 0], neutral[:, ::-1, 0])
    ):
        np.testing.assert_equal(a, b)
