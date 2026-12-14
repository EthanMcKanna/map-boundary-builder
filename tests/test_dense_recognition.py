"""Exercise the actual packaged reader as well as its routing and fallback."""

from hashlib import sha256
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from map_boundary_builder import ocr


@pytest.mark.parametrize("threads", [1, 4])
def test_caption_order_and_sparse_routing(monkeypatch, threads):
    monkeypatch.setattr(ocr, "OCR_THREADS", threads)
    engine = SimpleNamespace(adaptive_recognition=True, text_rec=lambda rows, _: (["base"] * len(rows), 0))
    monkeypatch.setattr(ocr, "_dense_reader", lambda: lambda rows, _: ([str(i) for i in rows], .1))
    rows = list(range(ocr._DENSE_MIN_BOXES + 7))
    assert ocr._read_crops(engine, rows)[0] == [str(i) for i in rows]
    sparse = rows[:ocr._DENSE_MIN_BOXES - 1]
    assert ocr._read_crops(engine, sparse)[0] == ["base"] * len(sparse)
    engine.adaptive_recognition = False
    assert ocr._read_crops(engine, rows)[0] == ["base"] * len(rows)


def test_dense_model_failure_retries_entire_batch(monkeypatch):
    class ModelLoadFailure(Exception):
        pass

    def read(rows, _):
        if 13 in rows:
            raise ModelLoadFailure()
        return ["partial"] * len(rows), .1

    monkeypatch.setattr(ocr, "OCR_THREADS", 3)
    monkeypatch.setattr(ocr, "_dense_reader", lambda: read)
    engine = SimpleNamespace(adaptive_recognition=True, text_rec=lambda rows, _: (rows, 0))
    rows = list(range(ocr._DENSE_MIN_BOXES))
    assert ocr._read_crops(engine, rows)[0] == rows
    monkeypatch.setattr(ocr, "_dense_reader", lambda: None)
    assert ocr._read_crops(engine, rows)[0] == rows


def test_packaged_multilingual_reader():
    assert sha256(ocr._DENSE_MODEL.read_bytes()).hexdigest() == (
        "e16e242de5937ad92609223f19bc2aff3727ee40b095f996907c24749bad251b"
    )
    ocr.configure_rapidocr_onnxruntime_session_options()
    crop = np.full((48, 154, 3), 255, np.uint8)
    cv2.putText(crop, "AUSTIN", (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 0), 2, cv2.LINE_AA)
    result, _ = ocr._dense_reader()([crop], False)
    assert result[0][0].strip().upper() == "AUSTIN"


def test_resolution_changes_share_weights_and_keep_independent_limits():
    ocr.configure_rapidocr_onnxruntime_session_options()
    preview = ocr.rapidocr_engine_without_classifier(det_limit_side_len=352, det_limit_type="max")
    full = ocr.rapidocr_engine_without_classifier(det_limit_side_len=608, det_limit_type="min")
    assert preview.text_det is not full.text_det
    assert preview.text_det.infer is full.text_det.infer
    assert preview.text_rec is full.text_rec
    assert (preview.text_det.limit_side_len, preview.text_det.limit_type) == (352, "max")
    assert (full.text_det.limit_side_len, full.text_det.limit_type) == (608, "min")
