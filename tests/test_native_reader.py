"""Comparisons against the original portable OCR graph at every supported width."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from map_boundary_builder import reader


def test_portable_reading_does_not_require_model_specific_code(monkeypatch):
    monkeypatch.setattr(reader, "READER_BACKEND", "ort")
    reader._accelerator.cache_clear()
    reader._detector.cache_clear()
    reader._recognizer.cache_clear()
    try:
        assert reader._accelerator() is None
        assert reader.inference_backends() == "detector=ort,recognizer=ort"
        text, confidence = reader._recognizer("tiny")(np.zeros((1, 3, 48, 176), np.float32))
        assert isinstance(text, str) and 0 <= confidence <= 100
    finally:
        reader._accelerator.cache_clear()
        reader._detector.cache_clear()
        reader._recognizer.cache_clear()


@pytest.fixture(scope="module")
def accelerated_reader():
    module = pytest.importorskip("_boundary_reader", reason="Requires Apple Silicon and Accelerate")
    model = reader._model_path("tiny").read_bytes()
    with pytest.raises(ValueError):
        module.Reader(model[:-1])
    with pytest.raises(ValueError):
        module.Reader(model[:-1] + bytes([model[-1] ^ 1]))
    return module.Reader(model)


def test_line_shape_validation(accelerated_reader):
    for shape in [
        (1, 3, 48, 24),
        (1, 3, 48, 169),
        (1, 3, 48, 584),
        (2, 3, 48, 104),
        (1, 3, 47, 112),
        (1, 3, 48),
    ]:
        with pytest.raises(ValueError):
            accelerated_reader.read(np.zeros(shape, np.float32))


def test_concurrent_reader_matches_onnx(accelerated_reader):
    session, name, decoder = reader._weights("tiny")

    def compare(width):
        image = np.full((48, width, 3), 233, np.uint8)
        cv2.putText(
            image, "Oakland South 37", (3, 33), cv2.FONT_HERSHEY_SIMPLEX, 1.02, (67, 67, 72), 2, cv2.LINE_AA
        )
        line = np.ascontiguousarray(image.transpose(2, 0, 1)[None], np.float32) / 127.5 - 1
        text, confidence = accelerated_reader.read(line)
        expected, score = decoder.read(session.run(None, {name: line})[0])
        assert text == expected
        assert confidence == pytest.approx(score, abs=0.03)
        return text

    with ThreadPoolExecutor(4) as workers:
        words = list(workers.map(compare, range(32, 577, 8)))
    assert any("oakland" in word.lower() for word in words)


@pytest.fixture(scope="module")
def accelerated_detector():
    module = pytest.importorskip(
        "_boundary_detector", reason="Requires a native detector built with Accelerate or OpenBLAS"
    )
    model = reader._model_path("detector").read_bytes()
    with pytest.raises(ValueError):
        module.Detector(model[:-1])
    with pytest.raises(ValueError):
        module.Detector(model[:-1] + bytes([model[-1] ^ 1]))
    return module.Detector(model)


def test_detector_rejects_invalid_shape_and_thread_count(accelerated_detector):
    image = np.zeros((6, 6, 3), np.uint8)
    for parameters in [(0, 32, 1), (32, -32, 1), (160, 159, 1), (1568, 32, 1), (32, 32, 0), (32, 32, 17)]:
        with pytest.raises(ValueError):
            accelerated_detector.run(image, *parameters)
    for frame in [image[:, :, 0], image[:0], image[:, :, :2]]:
        with pytest.raises(ValueError):
            accelerated_detector.run(frame, 32, 32, 1)


def test_concurrent_detector_matches_onnx_on_different_aspect_ratios(accelerated_detector):
    import _boundary_native as native

    session, name, _ = reader._weights("detector")
    page = np.full((184, 357, 3), 229, np.uint8)
    for j, text in enumerate(("Creek Center", "Northwest", "BART Station")):
        cv2.putText(
            page, text, (20, 43 + 57 * j), cv2.FONT_HERSHEY_SIMPLEX, 1.18, (65, 53, 61), 2, cv2.LINE_AA
        )

    def compare(size):
        w, h, threads = size
        actual = accelerated_detector.run(page, w, h, threads)
        expected = session.run(None, {name: native.tensor(page, w, h, True)})[0][0, 0]
        np.testing.assert_allclose(actual, expected, atol=0.002, rtol=0.001)
        return len(native.lines(actual, page.shape[1], page.shape[0], 16))

    sizes = [(32, 32, 1), (384, 192, 3), (32, 480, 2), (512, 32, 1), (256, 128, 1), (384, 192, 1)]
    with ThreadPoolExecutor(3) as workers:
        counts = list(workers.map(compare, sizes))
    assert counts[1] == counts[-1] >= 2
