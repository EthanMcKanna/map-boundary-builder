"""Verify exact pixels and the boundary of the optional accelerated codecs."""

import struct
import zlib
from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageOps

from map_boundary_builder.decode import decode_raster
from map_boundary_builder.extract import pil_image_to_rgb_array


def chunk(name, data):
    block = name + data
    return struct.pack(">I", len(data)) + block + struct.pack(">I", zlib.crc32(block))


def scanlines(channels, *, width=259, height=90, extra=b"", filter_code=None):
    # Start with residuals, so Pillow acts as an independent reference
    # decoder and every combination of predictor and channel count runs.
    rng = np.random.default_rng(7315)
    header = struct.pack(">IIBBBBB", width, height, 8, 6 if channels == 4 else 2, 0, 0, 0)
    rows = rng.integers(0, 256, (height, 1 + channels * width), np.uint8)
    rows[:, 0] = np.arange(height) % 5 if filter_code is None else filter_code
    rows[::3, 1 : width * channels // 2] = 0
    rows[1::4, -25:] = 0
    data = zlib.compress(rows.tobytes())
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", data[:37])
        + chunk(b"IDAT", data[37:])
        + extra
        + chunk(b"IEND", b"")
    )


def expected(data):
    with Image.open(BytesIO(data)) as image:
        return pil_image_to_rgb_array(ImageOps.exif_transpose(image))


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("width", [1, 3, 5, 16, 257, 892])
def test_optional_decoder_matches_pillow_for_each_png_filter(width, channels):
    decoder = pytest.importorskip("_boundary_png")
    data = scanlines(channels, width=width)
    np.testing.assert_array_equal(decoder.decode(data), expected(data))


def test_unsupported_and_malformed_data_are_declined_by_the_fast_decoder():
    decoder = pytest.importorskip("_boundary_png")
    valid = scanlines(4)
    for blob in (
        valid[:-6],
        valid[:22],
        valid + b"garbage",
        valid[:53] + b"x" + valid[54:],
        scanlines(3, filter_code=5),
        scanlines(4, extra=chunk(b"eXIf", b"orientation")),
    ):
        assert decoder.decode(blob) is None


@pytest.mark.parametrize("transparent", [True, False])
def test_decoding_from_disk_or_memory_matches_with_and_without_fast_png(tmp_path, monkeypatch, transparent):
    data = scanlines(4 if transparent else 3, width=710, height=520)
    path = tmp_path / "upload.png"
    path.write_bytes(data)
    reference = expected(data)
    for source in (data, path):
        np.testing.assert_array_equal(decode_raster(source), reference)
    monkeypatch.setattr("map_boundary_builder.decode.png", None)
    np.testing.assert_array_equal(decode_raster(data), reference)


def test_orientation_metadata_wins_over_large_png_acceleration():
    image = Image.new("RGB", (820, 510), "green")
    image.paste((4, 87, 164), (201, 0, 260, 510))
    exif = Image.Exif()
    exif[274] = 6
    stream = BytesIO()
    image.save(stream, format="PNG", exif=exif)
    data = stream.getvalue()
    assert decode_raster(data).shape == (820, 510, 3)
    np.testing.assert_array_equal(decode_raster(data), expected(data))


def test_rgb_transparency_key_is_composited_over_white():
    image = Image.new("RGB", (740, 640), "green")
    image.putpixel((470, 206), (4, 87, 164))
    stream = BytesIO()
    image.save(stream, format="PNG", transparency=(4, 87, 164))
    pixels = decode_raster(stream.getvalue())
    assert pixels[206, 470].tolist() == [255, 255, 255]
    assert pixels[100, 100].tolist() == [0, 128, 0]


def test_svg_uses_visible_ink_under_nested_transforms(tmp_path):
    import gzip

    from map_boundary_builder.decode import decode_svg

    markup = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1360 520">
      <defs><clipPath id="hidden"><rect x="0" y="0" width="1" height="1"/></clipPath></defs>
      <g font-family="sans-serif" font-size="40" text-anchor="middle" transform="translate(360,60)">
        <text x="60" y="200">San José</text>
        <text transform="translate(400 320) rotate(11)" style="fill:#366">Dallas</text>
        <text x="60" y="280">Grand <tspan font-weight="bold">Rapids</tspan></text>
        <text x="60" y="90" opacity="0.0">Hidden</text>
        <text x="360" y="152" fill="#fff">Ghost</text>
        <text x="200" y="90" fill="none">No ink</text>
        <text x="400" y="240" clip-path="url(#hidden)">Clipped</text>
        <text x="820" y="140">Covered</text>
        <rect x="660" y="40" width="340" height="130" fill="black"/>
      </g>
    </svg>"""
    path = tmp_path / "text.svgz"
    path.write_bytes(gzip.compress(markup.encode()))
    image, labels = decode_svg(path, 680, read_text=True)
    assert image.shape == (260, 680, 3)
    assert [l.text for l in labels] == ["San José", "Dallas", "Grand Rapids"]
    for label, (x, y) in zip(labels, [(210, 123), (380, 182), (210, 164)]):
        assert abs(label.x - x) < 5 and abs(label.y - y) < 5 and label.confidence == 100
    pixels, unused = decode_svg(path, 680)
    assert not unused
    np.testing.assert_array_equal(image, pixels)


def test_indexed_text_rejects_mismatched_frames_and_unpainted_codes():
    import _boundary_native as native

    pixels = np.full((48, 78, 3), [211, 4, 4], np.uint8)
    assert not native.text_extents(pixels, pixels, 1)
    assert not native.text_extents(np.zeros_like(pixels), pixels, 1)
    for bad in [pixels[:, :-1], pixels[:, :, 0]]:
        with pytest.raises(ValueError):
            native.text_extents(pixels, bad, 1)
    with pytest.raises(ValueError):
        native.text_extents(pixels, pixels, 1025)


def _strokes(*, paths=False):
    strokes = []
    for n in range(4700):
        x, y = n % 271, n * 79 % 167
        last = (x + 3, y + 2)
        if n % 2:
            middle = (x + 1, y + 7)
            if paths:
                node = f'<path class="r" d="M{x} {y} L{middle[0]} {middle[1]} {last[0]} {last[1]}"/>'
            else:
                node = f'<polyline class="r" points="{x} {y} {middle[0]} {middle[1]} {last[0]} {last[1]}"/>'
        elif paths:
            node = f'<path class="r" d="M{x} {y} L{last[0]} {last[1]}"/>'
        else:
            node = f'<line class="r" x1="{x}" y1="{y}" x2="{last[0]}" y2="{last[1]}"/>'
        strokes.append(node)
    return "".join(strokes)


def test_native_svg_batched_strokes_keep_order_clips_and_layer_style():
    art = pytest.importorskip("_boundary_svg")

    def scene(paths):
        return (
            f"""<svg viewBox="0 0 320 210" xmlns="http://www.w3.org/2000/svg">
        <defs><style>.r {{fill:none;stroke-linecap:square;stroke-width:1.3px}}</style>
        <clipPath id="edge"><rect x="5" y="5" width="245" height="195"/></clipPath></defs>
        <g opacity=".88" stroke="#3043ef" clip-path="url(#edge)" transform="translate(2 3)">
          {_strokes(paths=paths)}
          <rect x="20" y="20" width="110" height="40" fill="#fd7" stroke="none"/>
        </g>
        <g stroke="#dd1122"><line class="r" x1="0" y1="202" x2="320" y2="202"/></g>
        </svg>"""
        ).encode()

    expected = art.render(scene(True), 320, 210, False)
    assert expected is not None and expected[202, 120, 0] > expected[202, 120, 2]
    assert expected[45, 70, 0] > expected[45, 70, 2]
    for overlap in (False, True):
        np.testing.assert_array_equal(art.render(scene(False), 320, 210, overlap), expected)


def test_native_svg_discards_failed_batch_and_unknown_features():
    art = pytest.importorskip("_boundary_svg")
    doc = '<svg viewBox="0 0 320 210"><style>.r {stroke:#123;fill:none}</style>'
    strokes = _strokes()
    assert art.render((doc + strokes + '<polyline points="1 2 3"/></svg>').encode(), 320, 210) is None
    for node in ["<text>Hello</text>", '<path d="M100 10L10 6e40"/>', "<image/>", '<g opacity="oops"/>']:
        assert art.render((doc + '<rect width="9" height="7"/>' + node + "</svg>").encode(), 320, 210) is None
    assert art.render(("<!DOCTYPE svg>" + doc + strokes + "</svg>").encode(), 320, 210) is None
    assert art.render((doc + strokes + "</svg>").encode(), 320, 210) is not None


def test_inflate_rejects_truncated_corrupt_and_multi_member_tables():
    import gzip

    png = pytest.importorskip("_boundary_png")
    data = b"place\tPlace\t0\t0\t100\tAA\ttown\n" * 125
    raw = gzip.compress(data)
    assert png.inflate(raw) == data
    for broken in (b"", raw[:12], raw[:-8] + bytes(4) + raw[-4:], raw + raw, raw[:-4] + b"\xff" * 4):
        with pytest.raises(ValueError):
            png.inflate(broken)
