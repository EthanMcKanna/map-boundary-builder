"""Engine selection and scheduling for the native text reader."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from math import cos, isfinite, pi, sin
from pathlib import Path
from threading import Lock

import _boundary_native as native
import cv2
import numpy as np

from .label_store import ocr_cache_dependency_signature, read_ocr_cache, write_ocr_cache
from .records import OcrLabel
from .resources import cached_resource
from .runtime_config import (
    OCR_THREADS,
    ONNXRUNTIME_ENABLE_CPU_MEM_ARENA,
    RAPIDOCR_DET_LIMIT_SIDE_LEN,
    READER_BACKEND,
)

_MODELS = Path(__file__).with_name("ocr_models")
_detector_lock = Lock()
_readers = ThreadPoolExecutor(max_workers=OCR_THREADS, thread_name_prefix="read-label")


def _model_path(role):
    if role == "detector":
        return _MODELS / "ch_PP-OCRv4_det_infer.onnx"
    return _MODELS / ("PP-OCRv6_rec_tiny.onnx" if role == "tiny" else "en_PP-OCRv5_rec_mobile.onnx")


@cached_resource(maxsize=1)
def _reader_signature():
    """Version cached observations independently of the selected area and city."""
    digest = sha256(ocr_cache_dependency_signature().encode())
    digest.update(inference_backends().encode())
    native_dir = Path(__file__).with_name("native")
    sources = [
        Path(__file__),
        native_dir.parent / "codecs/detector.cpp",
        native_dir.parent / "codecs/detector_weights.hpp",
        native_dir.parent / "codecs/recognize.cpp",
        native_dir.parent / "codecs/tiny_weights.hpp",
        native_dir / "text.cpp",
        native_dir / "pixels.hpp",
        *(_model_path(role) for role in ("detector", "tiny", "alternate")),
    ]
    for path in sources:
        digest.update(path.name.encode())
        if path.is_file():
            with path.open("rb") as stream:
                while data := stream.read(262144):
                    digest.update(data)
    return digest.digest()


@cached_resource(maxsize=3)
def _weights(role):
    import onnxruntime as ort

    path = _model_path(role)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = OCR_THREADS if role == "detector" else 1
    opts.inter_op_num_threads = 1
    # Each input size has different scratch buffers. Do not retain a pool
    # sized to the largest poster on a long-lived worker by default.
    opts.enable_cpu_mem_arena = ONNXRUNTIME_ENABLE_CPU_MEM_ARENA
    opts.enable_mem_pattern = ONNXRUNTIME_ENABLE_CPU_MEM_ARENA
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    decoder = None
    if role != "detector":
        tokens = session.get_modelmeta().custom_metadata_map["character"].splitlines()
        decoder = native.CTC(["", *tokens, " "])
    return session, name, decoder


@cached_resource(maxsize=1)
def _accelerator():
    # The optional executor is compiled for exactly one known ONNX graph.
    # New or custom weights go straight through the general runtime.
    if READER_BACKEND == "ort":
        return None
    try:
        import _boundary_reader

        return _boundary_reader.Reader(_model_path("tiny").read_bytes())
    except (ImportError, OSError, ValueError):
        return None


@cached_resource(maxsize=1)
def _detector():
    if READER_BACKEND == "ort":
        return None
    try:
        import _boundary_detector

        return _boundary_detector.Detector(_model_path("detector").read_bytes())
    except (ImportError, OSError, ValueError):
        return None


def inference_backends():
    """Keep observations from different numerical kernels separate."""
    detector = "native" if _detector() is not None else "ort"
    recognizer = "accelerate" if _accelerator() is not None else "ort"
    return f"detector={detector},recognizer={recognizer}"


@cached_resource(maxsize=2)
def _recognizer(role):
    if role == "tiny":
        fast = _accelerator()
        if fast is not None:
            return fast.read
    session, name, decoder = _weights(role)

    def recognize(sample):
        return decoder.read(session.run(None, {name: sample})[0])

    return recognize


def warm_reader():
    _reader_signature()
    _detect_lines(np.zeros((160, 160, 3), np.uint8), 160, 160, 1)
    for role in ("tiny", "alternate"):
        _recognizer(role)(np.zeros((1, 3, 48, 128), np.float32))
    return True


def _read(image, boxes, role="tiny"):
    if not boxes:
        return []
    recognize = _recognizer(role)

    def one(box):
        sample = native.sample_line(image, box, role != "tiny")
        text, confidence = recognize(sample)
        text = " ".join(text.strip(" \t.,;:|").split())
        return OcrLabel(text, *box[:4], confidence, box[4])

    # All tensors have their own aspect ratio. Matching the recognizer's
    # stride avoids evaluating a wide empty margin on every short label.
    if OCR_THREADS == 1 or len(boxes) == 1:
        return list(map(one, boxes))
    return list(_readers.map(one, boxes))


def _join(a, b):
    left = min(a.x - a.width / 2, b.x - b.width / 2)
    top = min(a.y - a.height / 2, b.y - b.height / 2)
    right = max(a.x + a.width / 2, b.x + b.width / 2)
    bottom = max(a.y + a.height / 2, b.y + b.height / 2)
    return OcrLabel(
        a.text + " " + b.text,
        (left + right) / 2,
        (top + bottom) / 2,
        right - left,
        bottom - top,
        0.49 * (a.confidence + b.confidence),
    )


def phrases(labels):
    """Keep the original words alongside tightly stacked and same-line names."""
    result = list(labels)
    for a in labels:
        row, column = [], []
        for b in labels:
            size = max(a.height, b.height)
            if a is b or min(a.height, b.height) < 0.53 * size:
                continue
            dx, dy = b.x - a.x, b.y - a.y
            gap = dx - 0.5 * (a.width + b.width)
            if abs(dy) < 0.38 * size and -0.45 * size < gap < 1.3 * size:
                row.append((dx, b))
            if 0.48 * size < dy < 1.58 * size and abs(dx) < max(1.1 * size, 0.33 * max(a.width, b.width)):
                column.append((abs(dx) + dy, b))
        for choices in (row, column):
            if choices:
                result.append(_join(a, min(choices, key=lambda item: item[0])[1]))
    return result


def merge_labels(*passes):
    """A retry adds evidence. A weaker read must never erase an earlier name."""
    kept = {}
    for rows in passes:
        for r in rows:
            if len(r.text) < 2 or r.confidence < 46 or not any(c.isalpha() for c in r.text):
                continue
            k = re.sub(r"[\W_]+", "", r.text.casefold()), round(r.x / 12), round(r.y / 12)
            if k not in kept or kept[k].confidence < r.confidence:
                kept[k] = r
    return tuple(sorted(kept.values(), key=lambda r: -r.confidence)[:400])


def _small_print(rgb, preview):
    """Look for narrow, upright text too fine for the first detector scale."""
    h, w = rgb.shape[:2]
    if h > 1.5 * w or min(h, w) < 340 or h * w > 12000000:
        return [], False
    long = max(h, w)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if long > 1440:
        size = round(w * 1440 / long), round(h * 1440 / long)
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    boxes = native.glyphs(gray, w, h, 20 if preview else 44)
    if len(boxes) < 5:
        return [], False
    words = _read(rgb, boxes)
    readable = [r for r in words if r.confidence >= 73 and sum(c.isalpha() for c in r.text) >= 3]
    # Short fragments alone can be clipped ends of much longer labels.
    enough = sum(sum(c.isalpha() for c in w.text) >= 5 for w in readable) >= max(5, len(boxes) * 0.18)
    return readable, enough


def marker_labels(rgb, labels, minimum):
    """Read a repeated caption layout with the point just outside the crop.

    A detector can include a point as part of an adjacent word, even at
    high recognition confidence. The side of the point facing the text
    gives us a second estimate for the line edge. Try one crop per point.
    """
    dots = native.dots(rgb, [l.oriented_box for l in labels])
    found = {}
    for i, x, y, diameter, tone in dots:
        l = labels[int(i)]
        c, s = cos(l.angle), sin(l.angle)
        along = (l.x - x) * c + (l.y - y) * s
        across = (l.y - y) * c - (l.x - x) * s
        if (
            l.width < 1.3 * l.height
            or abs(along) > 0.36 * l.height
            or not 0.22 * l.height <= abs(across) <= 0.85 * l.height
        ):
            continue
        # Prefer a full line to either half of a multi-word name.
        prior = found.get((x, y))
        if prior is None or prior[0].width < l.width:
            found[x, y] = l, diameter, tone, across
    if len(found) < minimum:
        return ()
    size, color = np.median([(d, tone) for _, d, tone, _ in found.values()], axis=0)
    boxes = []
    for l, diameter, tone, across in found.values():
        if abs(size - diameter) > 0.4 * size or abs(color - tone) > 85:
            continue
        height = 0.78 * l.height
        offset = 0.5 * height + 0.18 * diameter
        shift = (offset if across > 0 else -offset) - across
        x, y = l.x - shift * sin(l.angle), l.y + shift * cos(l.angle)
        boxes.append((x, y, l.width, height, l.angle, 1))
    return _read(rgb, boxes[:16]) if len(boxes) >= minimum else ()


def beside_markers(rgb, labels, markers, minimum):
    """Remove an end symbol from a repeated row of horizontal captions."""
    if len(markers) < minimum:
        return ()
    found = {}
    for l in labels:
        if abs(l.angle) > 0.16 or l.width < 1.6 * l.height:
            continue
        for x, y, diameter in markers:
            if not 0.7 * diameter <= l.height <= 3.2 * diameter or abs(l.y - y) > 0.35 * l.height:
                continue
            overlap = l.width * 0.5 - abs(l.x - x)
            if abs(overlap) > diameter:
                continue
            # Fix only the edge adjacent to the symbol. A clipped name
            # may need to grow back toward it, so the cut can be negative.
            cut = overlap + 0.7 * diameter
            width = l.width - cut
            key = x, y
            if width < l.height or key in found and found[key][2] >= width:
                continue
            center = l.x + (0.5 if l.x > x else -0.5) * cut
            found[key] = center, (l.y + y) / 2, width, min(l.height, diameter * 1.78), l.angle, 1
    return _read(rgb, list(found.values())[:16]) if len(found) >= minimum else ()


def faint_labels(rgb):
    """Second view of weak lettering on the original pixel grid."""
    h, w = rgb.shape[:2]
    edges, text = native.letter_ink(rgb, cv2.blur(rgb, (13, 13)))
    boxes = native.faint_glyphs(edges, w, h, 36)
    if len(boxes) < 4:
        return ()
    words = _read(text, boxes)
    # An almost invisible letter can vanish on a contrast-normalized
    # crop. Reuse the same detection on the original pixels for difficult
    # Latin words. Keep the work bounded even on a full street grid.
    alternate = [
        box
        for box, word in zip(boxes, words)
        if 42 <= word.confidence < 96
        and 2.0 * word.height <= word.width
        and len(word.text) >= 4
        and re.search("[a-zA-Z]", word.text)
    ]
    if alternate:
        # Edge counts favor the dense middle of a word. Include the
        # terminal letters but leave less room for the row above or below.
        # A slight tilt in this estimate is often a single descender.
        crops = [
            (x, y, width + 0.42 * height, 0.83 * height, angle if abs(angle) > 0.17 else 0.0, score)
            for x, y, width, height, angle, score in alternate[:8]
        ]
        words += _read(rgb, crops, "alternate")
    return tuple(word for word in words if word.confidence >= 60 and len(word.text) >= 4)


def _detect_lines(rgb, dw, dh, budget):
    h, w = rgb.shape[:2]
    # The detector uses the entire OCR thread budget. Bound its activation
    # memory while leaving the small recognition jobs free to overlap.
    with _detector_lock:
        fast = _detector()
        if fast is not None:
            signal = fast.run(rgb, dw, dh, min(16, OCR_THREADS))
        else:
            session, name, _ = _weights("detector")
            signal = session.run(None, {name: native.tensor(rgb, dw, dh, True)})[0][0, 0]
    return native.lines(signal, w, h, budget)


def _recognize_lines(rgb, boxes, *, preview, detail):
    """Try alternate crops and orientations only where the first read is weak."""
    words = _read(rgb, boxes)
    # A vertical text baseline has no intrinsic direction. Read the
    # other end first on ambiguous lines, keeping evidence in the
    # original frame so both readings cannot count as two controls.
    reverse = [
        [*b[:4], b[4] + pi, b[5]]
        for b, r in zip(boxes, words)
        if abs(b[4]) > 1.0 and b[2] > 1.5 * b[3] and (r.confidence < 91 or len(r.text) < 5)
    ]
    if reverse:
        words += _read(rgb, reverse[: (4 if preview else 24)])
    if detail:
        uncertain = [
            b for b, r in zip(boxes, words) if r.confidence < 84 and abs(b[4]) <= 1.0 and b[2] > 1.6 * b[3]
        ]
        words += _read(rgb, uncertain[:12], "alternate")
    plausible = [word for word in words if word.confidence >= 46 and any(c.isalpha() for c in word.text)]
    joined = phrases(plausible)
    if not preview:
        # The detector can split a single widely tracked name around a
        # shield or a road. Recognize that line intact, including a one-
        # character margin. Preserve both readings for the spatial solver.
        gaps = [
            [l.x, l.y, l.width + 1.25 * l.height, 1.22 * l.height, 0.0, 1.0]
            for l in joined[len(plausible) :]
            if l.width > 3.5 * l.height and l.text.isupper() and l.confidence >= 68
        ]
        joined += _read(rgb, gaps[:8])
    # A high recognizer score says nothing about glyphs outside the box.
    # Probe text contrast at the ends and re-read only strong continuations.
    extended = native.continuations(rgb, boxes, 3 if preview else 8)
    if extended:
        joined += phrases(_read(rgb, extended))
    return joined


def extract_ocr_labels_from_rgb(
    path,
    rgb,
    *,
    cache=True,
    rapidocr_max_dimension=None,
    rapidocr_detector_limit_side_len=None,
    **_options,
):
    """Read normalized RGB without decoding the source again, in original pixels."""
    h, w = rgb.shape[:2]
    preview = rapidocr_max_dimension is not None
    detail = rapidocr_detector_limit_side_len is not None
    side = rapidocr_detector_limit_side_len or RAPIDOCR_DET_LIMIT_SIDE_LEN
    limit = min(1536, max(32, side))
    scale = (
        rapidocr_max_dimension / max(w, h)
        if preview
        else min(limit / min(w, h), (1536 if detail else 1120) / max(w, h), 3.0 if detail else 2.0)
    )
    dw, dh = (max(32, min(1536, round(v * scale / 32) * 32)) for v in (w, h))
    budget = 16 if preview else 128 if detail else 92
    if cache:
        digest = sha256(_reader_signature())
        digest.update(f"{w}:{h}:{dw}:{dh}:{budget}".encode())
        digest.update(memoryview(np.ascontiguousarray(rgb)).cast("B"))
        key = digest.hexdigest()
        hit = read_ocr_cache(key)
        if hit is not None:
            return hit

    extra, enough = _small_print(rgb, preview) if not detail else ([], False)
    if enough:
        joined = phrases(extra)
    else:
        boxes = _detect_lines(rgb, dw, dh, budget)
        joined = _recognize_lines(rgb, boxes, preview=preview, detail=detail)
        if extra:
            joined += phrases(extra)
    labels = merge_labels(joined)
    if cache:
        write_ocr_cache(key, list(labels))
    return labels


def _legible(labels):
    return sum(
        label.confidence >= 70 and sum(c.isalpha() for c in label.text) >= 4 for label in labels
    )


def sideways_labels(path, rgb, labels, *, cache=True):
    """Recover pages where the detector missed the long axis of the text.

    Reversing individual crops cannot help if detection itself returned
    only fragments. Require evidence of rows of glyphs before another pass.
    Keep the original image frame for every downstream measurement.
    """
    h, w = rgb.shape[:2]
    if min(w, h) < 180 or w * h > 12_000_000 or _legible(labels) >= 4:
        return ()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if max(w, h) > 1440:
        scale = 1440 / max(w, h)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    vertical = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
    if len(native.glyphs(vertical, h, w, 16)) < 4:
        return ()
    for turn in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        rows = extract_ocr_labels_from_rgb(
            path, cv2.rotate(rgb, turn), cache=cache, rapidocr_detector_limit_side_len=1536
        )
        if _legible(rows) < 4:
            continue
        if turn == cv2.ROTATE_90_CLOCKWISE:
            return tuple(replace(r, x=r.y, y=h - 1 - r.x, angle=r.angle - pi / 2) for r in rows)
        return tuple(replace(r, x=w - 1 - r.y, y=r.x, angle=r.angle + pi / 2) for r in rows)
    return ()


def _tsv_words(data, scale_x, scale_y):
    """Extract only confident word records and undo the PGM resize."""
    words = []
    for line in data.splitlines():
        fields = line.split(b"\t", 11)
        if len(fields) != 12 or fields[0] != b"5":
            continue
        try:
            left, top, width, height, score = map(float, fields[6:11])
        except ValueError:
            continue
        if (
            not 65 <= score <= 100
            or width <= 0
            or height <= 0
            or not all(isfinite(v) for v in (left, top, width, height))
        ):
            continue
        word = fields[11].decode("utf-8", errors="replace").strip(" .,|")
        if word:
            words.append(
                OcrLabel(
                    word,
                    (left + width / 2) * scale_x,
                    (top + height / 2) * scale_y,
                    width * scale_x,
                    height * scale_y,
                    score,
                )
            )
        if len(words) == 180:
            break
    return words


def supplement_sparse_labels(rgb, labels):
    """One bounded local fallback, reusing the decoded frame even for SVG."""
    import shutil
    import subprocess

    if len(labels) >= 8 or not shutil.which("tesseract"):
        return labels
    h, w = rgb.shape[:2]
    scale = min(1.0, 1320 / max(h, w))
    dw, dh = max(1, round(scale * w)), max(1, round(scale * h))
    image = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if int(gray.max()) - int(gray.min()) < 10:
        return labels
    # PGM is lossless and can be streamed without a temporary file.
    payload = f"P5\n{dw} {dh}\n255\n".encode() + gray.tobytes()
    try:
        p = subprocess.run(
            ["tesseract", "stdin", "stdout", "--psm", "11", "tsv"],
            input=payload,
            capture_output=True,
            timeout=1.25,
            check=True,
        )
    except subprocess.SubprocessError as exc:
        raise RuntimeError("Secondary text recognition failed") from exc
    usable = _tsv_words(p.stdout, w / dw, h / dh)
    return merge_labels(labels, phrases(usable)) if usable else labels
