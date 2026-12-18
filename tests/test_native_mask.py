"""The specialized mask runner must preserve logits and be optional."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from map_boundary_builder import model_extract as model
from map_boundary_builder.segment import default_model_path


@pytest.fixture(scope="module")
def native():
    module = pytest.importorskip(
        "_boundary_mask", reason="Requires native mask inference built with Accelerate or OpenBLAS"
    )
    data = default_model_path().read_bytes()
    with pytest.raises(ValueError):
        module.Net(data[:-1], 1)
    with pytest.raises(ValueError):
        module.Net(data[:-1] + bytes([data[-1] ^ 1]), 1)
    for threads in (0, 9):
        with pytest.raises(ValueError):
            module.Net(data, threads)
    return module.Net(data, 2)


def test_invalid_inputs(native):
    image = np.empty((1, 3, 416, 416), dtype=np.float32)
    for threads in (0, 9):
        with pytest.raises(ValueError):
            native.run(image, threads)
    for frame in [image[0], image[:, :2], image[:, :, :415], image[:, :, :, :413], image[:0]]:
        with pytest.raises(ValueError):
            native.run(frame, 1)


def test_mask_concurrency_and_numerics(native):
    rng = np.random.default_rng(713078)
    rgb = np.full((416, 416, 3), 243, np.uint8)
    cv2.ellipse(rgb, (171, 206), (191, 121), 27, 0, 360, (74, 120, 218), 5, cv2.LINE_AA)
    cv2.putText(rgb, "East", (24, 183), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 90, 94), 1, cv2.LINE_AA)
    # Exercise edges, a noncontiguous view, and a different interpolation
    # in each thread. No result may alias the next run's scratch.
    frames = [
        rgb / np.float32(255),
        rng.random(rgb.shape, dtype=np.float32),
        rgb[::-1, ::-1] / np.float32(255),
    ]
    inputs = [frame.transpose(2, 0, 1)[None] for frame in frames]
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(native.run, frame, threads) for frame, threads in zip(inputs, [1, 3, 2])]
        actual = [job.result() for job in jobs]
    session = model._ort_session(default_model_path())
    name = session.get_inputs()[0].name
    for frame, y in zip(inputs, actual):
        (ref,) = session.run(None, {name: frame})
        assert y.shape == ref.shape == (1, 1, 416, 416)
        np.testing.assert_allclose(y, ref, atol=0.001, rtol=0.0001)
        assert np.count_nonzero((y >= np.log(1.5)) != (ref >= np.log(1.5))) < 5


def test_changed_model_uses_general_engine(tmp_path, monkeypatch):
    class Unrecognized:
        @staticmethod
        def Net(data, threads):
            assert data == b"new graph"
            raise ValueError("Unexpected mask model")

    monkeypatch.setattr(model, "_boundary_mask", Unrecognized)
    monkeypatch.setattr(model, "_BACKEND", "auto")
    monkeypatch.setattr(model, "_APPLE_ARM64", False)
    monkeypatch.setattr(model, "__file__", str(tmp_path / "model_extract.py"))
    monkeypatch.setattr(model, "_ort_session", lambda path: ("ort", path))
    packaged = tmp_path / "models" / "boundary_v1.onnx"
    packaged.parent.mkdir()
    packaged.write_bytes(b"new graph")
    try:
        assert model.load_onnx_session(packaged) == ("ort", packaged.resolve())
        other = tmp_path / "other.onnx"
        assert model.load_onnx_session(other) == ("ort", other.resolve())
    finally:
        model._load_session.cache_clear()
