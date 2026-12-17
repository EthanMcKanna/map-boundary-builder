"""Exercise the actual packaged reader as well as its routing and fallback."""

from hashlib import sha256
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from map_boundary_builder import ocr, reader
from map_boundary_builder.records import OcrLabel


def test_tesseract_word_geometry_and_malformed_rows():
    row = b"5\t1\t1\t1\t1\t1\t10\t20\t80\t12\t88.5\tM\xc3\xbcnchen"
    records = [
        b"level\tpage_num",
        row,
        b"4" + row[1:],
        row.replace(b"88.5", b"64"),
        row.replace(b"88.5", b"nan"),
        row.replace(b"10", b"inf"),
        row.replace(b"80", b"bad"),
        row.replace(b"12", b"-2"),
        row.rsplit(b"\t", 1)[0] + b"\t |.",
    ]
    assert reader._tsv_words(b"\n".join(records), 2, 1.5) == [OcrLabel("München", 100, 39, 160, 18, 88.5)]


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


def test_native_reader_recovers_names_at_all_scales_without_a_wrapper(tmp_path, monkeypatch):
    assert sha256(reader._model_path("detector").read_bytes()).hexdigest() == (
        "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"
    )
    rgb = np.full((240, 440, 3), 255, np.uint8)
    for y, text in [(78, "AUSTIN"), (166, "Cedar Park")]:
        cv2.putText(rgb, text, (95, y), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 0), 2, cv2.LINE_AA)
    detector = reader._detector() or reader._weights("detector")[0]
    recognizer = reader._recognizer("tiny")
    dimensions = []
    detect = reader._detect_lines

    def sample(image, width, height, *args):
        dimensions.append((width, height))
        return detect(image, width, height, *args)

    monkeypatch.setattr(reader, "_detect_lines", sample)
    for options in ({"rapidocr_max_dimension": 352}, {}, {"rapidocr_detector_limit_side_len": 896}):
        result = reader.extract_ocr_labels_from_rgb(tmp_path / "not-used.png", rgb, cache=False, **options)
        names = {r.text.casefold(): r for r in result}
        assert names["austin"].y == pytest.approx(65, abs=5)
        assert names["cedar park"].x == pytest.approx(206, abs=5)
        assert (reader._detector() or reader._weights("detector")[0]) is detector
        assert reader._recognizer("tiny") is recognizer
    assert dimensions == [(352, 192), (896, 480), (1312, 704)]


def test_packaged_multilingual_reader():
    pytest.importorskip("rapidocr_onnxruntime", reason="Optional legacy OCR wrapper")
    assert sha256(ocr._DENSE_MODEL.read_bytes()).hexdigest() == (
        "e16e242de5937ad92609223f19bc2aff3727ee40b095f996907c24749bad251b"
    )
    ocr.configure_rapidocr_onnxruntime_session_options()
    crop = np.full((48, 154, 3), 255, np.uint8)
    cv2.putText(crop, "AUSTIN", (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 0), 2, cv2.LINE_AA)
    result, _ = ocr._dense_reader()([crop], False)
    assert result[0][0].strip().upper() == "AUSTIN"


def test_resolution_changes_share_weights_and_keep_independent_limits():
    pytest.importorskip("rapidocr_onnxruntime", reason="Optional legacy OCR wrapper")
    ocr.configure_rapidocr_onnxruntime_session_options()
    preview = ocr.rapidocr_engine_without_classifier(det_limit_side_len=352, det_limit_type="max")
    full = ocr.rapidocr_engine_without_classifier(det_limit_side_len=608, det_limit_type="min")
    assert preview.text_det is not full.text_det
    assert preview.text_det.infer is full.text_det.infer
    assert preview.text_rec is full.text_rec
    assert (preview.text_det.limit_side_len, preview.text_det.limit_type) == (352, "max")
    assert (full.text_det.limit_side_len, full.text_det.limit_type) == (608, "min")
