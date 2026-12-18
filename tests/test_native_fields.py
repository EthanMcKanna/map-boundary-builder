"""The specialized readers and raster models share weights with the ONNX backend."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from map_boundary_builder import model_extract as model

ROOT = Path(model.__file__).parent / "models"
PATHS = [path for path in sorted(ROOT.glob("*_v1.onnx")) if path.stem != "boundary_v1"]


@pytest.fixture(scope="module")
def native():
    return pytest.importorskip("_boundary_fields")


def test_graph_index_describes_current_packaged_weights():
    pytest.importorskip("onnx")
    from tools import index_fields

    assert index_fields.HEADER.read_text() == index_fields.generate()


@pytest.mark.parametrize("path", PATHS, ids=lambda path: path.stem)
def test_shared_network_matches_portable_graph(native, path):
    rng = np.random.default_rng(513809)
    portable = model._ort_session(path)
    spec = portable.get_inputs()[0]
    net = native.Net(path.read_bytes())
    assert net.name == spec.name
    if spec.name == "text":
        sizes = [(3, 32, 101), (2, 32, 248)]
    elif spec.name == "corner":
        sizes = [(1, 32, 40), (9, 32, 40)]
    elif path.stem in ("linework_v1", "rings_v1"):
        sizes = [(1, 192, 288), (2, 64, 160)]
    elif isinstance(spec.shape[2], int):
        sizes = [(1, spec.shape[2], spec.shape[3])] * 2
    else:
        sizes = [(1, 128, 64), (2, 64, 176)]
    values = []
    for n, h, w in sizes:
        value = rng.normal(size=(n, spec.shape[1], h, w)).astype(np.float32)
        if spec.name == "text" or path.stem in ("districts_v1", "lettering_v1"):
            value = np.clip(128 + 60 * value, 0, 255)
        values.append(value[..., ::-1])

    expected = [portable.run(None, {spec.name: value})[0] for value in values]
    with ThreadPoolExecutor(max_workers=3) as pool:
        # Interleave shapes, thread counts and repeats to expose stale
        # activations or an output aliasing the next use of the workspace.
        runs = [pool.submit(net.run, values[j % 2], j % 3 + 1) for j in range(6)]
    for j, run in enumerate(runs):
        np.testing.assert_allclose(run.result(), expected[j % 2], atol=3e-4, rtol=1e-4)


def test_rejects_changed_weights_and_invalid_tensor_shapes(native):
    graph = (ROOT / "lettering_v1.onnx").read_bytes()
    with pytest.raises(ValueError):
        native.Net(graph[:-1])
    with pytest.raises(ValueError):
        native.Net(bytes([graph[0] ^ 1]) + graph[1:])
    net = native.Net(graph)
    ok = np.zeros((1, 3, 64, 48), np.float32)
    for threads in (0, 33):
        with pytest.raises(ValueError):
            net.run(ok, threads)
    for value in (ok[0], ok[:, :2], ok[:, :, 1:], ok[:0], ok[..., :0], ok[..., :38]):
        with pytest.raises(ValueError):
            net.run(value, 1)
    text = native.Net((ROOT / "caption_v1.onnx").read_bytes())
    with pytest.raises(ValueError):
        text.run(ok[:, :1], 1)
    corners = native.Net((ROOT / "corners_v1.onnx").read_bytes())
    with pytest.raises(ValueError):
        corners.run(np.zeros((1, 4, 32, 39), np.float32), 1)


def test_replaced_field_uses_portable_backend(native, tmp_path, monkeypatch):
    path = tmp_path / "models" / "lettering_v1.onnx"
    path.parent.mkdir()
    path.write_bytes(b"another network")
    monkeypatch.setattr(model, "__file__", str(tmp_path / "model_extract.py"))
    monkeypatch.setattr(model, "_BACKEND", "auto")
    monkeypatch.setattr(model, "_ort_session", lambda p: ("portable", p))
    assert model.load_onnx_session(path) == ("portable", path.resolve())


def test_auto_backend_respects_platform_and_explicit_override(monkeypatch):
    short = ROOT / "caption_v1.onnx"
    full = ROOT / "lettering_v1.onnx"
    monkeypatch.setattr(model, "_BACKEND", "auto")
    monkeypatch.setattr(model, "_X86", True)
    assert model._prefer_fields(full) and not model._prefer_fields(short)
    monkeypatch.setattr(model, "_BACKEND", "native")
    assert model._prefer_fields(short)
    monkeypatch.setattr(model, "_X86", False)
    monkeypatch.setattr(model, "_BACKEND", "auto")
    assert model._prefer_fields(short)
    monkeypatch.setattr(model, "_BACKEND", "ort")
    assert not model._prefer_fields(full)
