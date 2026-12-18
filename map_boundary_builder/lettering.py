"""Recover map captions that break into fragments in a general OCR pass.

The detector learns the extent of a printed line, including gaps through
road casings, from generated map fragments. A small CTC network reads
normalized lines at two aspect ratios. No dictionary or place names enter
either model. Accept readings only after geometric verification in pipeline.
"""

from __future__ import annotations

import string
from dataclasses import dataclass, replace
from math import ceil, cos, sin
from pathlib import Path

import _boundary_native as native
import cv2
import numpy as np

from . import reader
from .model_extract import load_onnx_session
from .records import OcrLabel

_DETECTOR = Path(__file__).with_name("models") / "lettering_v1.onnx"
_READER = _DETECTOR.with_name("caption_v1.onnx")
_FINE_READER = _READER.with_name("overprint_v1.onnx")
_ALPHABET = "_" + string.ascii_lowercase + string.digits


@dataclass(frozen=True, eq=False)
class Scan:
    words: tuple[OcrLabel, ...] = ()
    ink: np.ndarray | None = None
    scale: float = 1
    boxes: tuple = ()

    def centered(self, labels):
        """Remeasure the centre of a line without using its expected position."""
        if self.ink is None:
            return labels
        return tuple(self._center(label) for label in labels)

    def _center(self, label):
        x, y, w, h, angle = label.oriented_box
        if abs(angle) > 0.12 or h > 64 or w < 16 or len(label.text) < 3:
            return label
        # Two other sources of boxes are a phrase assembled from individual
        # words and a displaced crop that includes a piece of a nearby name.
        # Accept only a comparable span with visible letters near its axis.
        scale = self.scale
        left = max(0, round((x - 0.6 * w) * scale))
        top = max(0, round((y - 0.5 * h) * scale))
        right = round((x + 0.6 * w) * scale)
        bottom = round((y + 0.5 * h) * scale)
        patch = self.ink[top:bottom, left:right]
        if not patch.size or cv2.countNonZero(patch) < 0.013 * scale**2 * w * h:
            return label
        u, v, width, height = cv2.boundingRect(patch)
        if not 0.52 * w <= (width - 1) / scale <= 1.26 * w:
            return label
        cx = (left + u + width * 0.5) / scale
        cy = (top + v + height * 0.5) / scale
        if abs(cx - x) > max(8, 0.45 * h) or abs(cy - y) > 0.32 * h:
            return label
        return replace(label, x=cx, y=cy)


def _lines(rgb, scale):
    image = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = image.shape[:2]
    padded = cv2.copyMakeBorder(image, 0, -h % 8, 0, -w % 8, cv2.BORDER_REPLICATE)
    tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
    lines, ink = load_onnx_session(_DETECTOR).run(None, {"rgb": tensor})[0][0, :, :h, :w]
    probability = 1 / (1 + np.exp(np.minimum(-lines, 80)))
    boxes = native.lines(probability, w, h, 42)
    return [
        (x / scale, y / scale, width / scale, height / scale, angle, score)
        for x, y, width, height, angle, score in boxes
        if height > 0
    ], np.uint8(ink > 0)


def _sample(gray, box, factor, stretch, width, pad):
    """Sample about a caption's centre with its baseline as the horizontal axis."""
    x, y, _, h, angle = box[:5]
    if abs(angle) < 0.11:
        angle = 0.0
    c, s = cos(angle), sin(angle)
    sy = h * factor / 32
    sx = sy / stretch
    dx = sx * (width - 1) * 0.5
    dy = sy * 15.5
    transform = np.float32(
        [[c * sx, -s * sy, x - c * dx + s * dy], [s * sx, c * sy, y - s * dx - c * dy]]
    )
    crop = cv2.warpAffine(
        gray,
        transform,
        (width, 32),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if pad:
        # Shorter members of the same batch must not acquire their neighbours' letters.
        crop[:, :pad] = crop[:, pad : pad + 1]
        crop[:, -pad:] = crop[:, -pad - 1 : -pad]
    return crop


def _decode(logits, boxes):
    indices = logits.argmax(-1)
    prob = 1 / np.exp(logits - logits.max(-1, keepdims=True)).sum(-1)
    active = indices != 0
    active[:, 1:] &= indices[:, 1:] != indices[:, :-1]
    for row, box in enumerate(boxes):
        letters = indices[row][active[row]]
        if len(letters) < 4:
            continue
        score = float(100 * prob[row][active[row]].mean())
        if score >= 60:
            text = "".join(_ALPHABET[letter] for letter in letters)
            yield OcrLabel(text, *box[:4], score, box[4])


def _recognize(gray, boxes, factor, stretch, *, model=None):
    # Pack similar aspect ratios together so a long road name cannot
    # multiply the cost of every short label. The recognizer has stride 8.
    session = load_onnx_session(model or _READER)
    buckets = {}
    for box in boxes:
        w, h = box[2:4]
        width = 8 * max(6, min(72, ceil((w * stretch + 0.28 * h) * 4 / (h * factor))))
        bucket = next(k for k in (112, 176, 256, 352, 576) if width <= k)
        buckets.setdefault(bucket, []).append((box, width))
    for key in sorted(buckets):
        rows = buckets[key]
        width = max(w for _, w in rows)
        data = np.empty((len(rows), 1, 32, width), np.float32)
        for j, (box, w) in enumerate(rows):
            data[j, 0] = _sample(gray, box, factor, stretch, width, (width - w) // 2)
        logits = session.run(None, {"text": data})[0]
        yield from _decode(logits, (box for box, _ in rows))


def captions(rgb, known, needed):
    """Return additional readings without replacing any existing evidence."""
    if not _DETECTOR.is_file() or not _READER.is_file():
        return Scan()
    scale = min(0.70, 1024 / max(rgb.shape[:2]))
    boxes, ink = _lines(rgb, scale)
    if len(boxes) < needed:
        return Scan()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    words = list(_recognize(gray, boxes, 0.76, 0.93))
    words.extend(_recognize(gray, boxes, 0.88, 1.11))
    # Retain spaces and punctuation on especially uncertain lines using
    # the existing multilingual reader. The Latin reader strips them.
    trusted = [label for label in known if label.confidence >= 80]
    uncertain = [
        (x, y, w + 0.24 * h, 0.76 * h, 0 if abs(a) < 0.12 else a, q)
        for x, y, w, h, a, q in boxes
        if all(abs(label.x - x) + abs(label.y - y) > 12 for label in trusted)
    ]
    words.extend(m for m in reader._read(rgb, uncertain[:10], "alternate") if m.confidence >= 60)
    return Scan(tuple(words), ink, scale, tuple(boxes))


def symbol_words(rgb, labels):
    """Crop both short and long names on a repeated row of point symbols."""
    if not 4 <= len(labels) <= 64 or not _FINE_READER.is_file():
        return ()
    boxes = native.symbol_captions(rgb, [l.oriented_box for l in labels])
    if not boxes:
        return ()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return tuple(_recognize(gray, boxes, 0.95, 1.13, model=_FINE_READER))


def fine_print(rgb, initial, needed):
    """Recover lettering crossed by street names or a contrasting road."""
    if not initial.boxes or not _FINE_READER.is_file():
        return
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    enhanced = cv2.addWeighted(gray, 1.8, cv2.blur(gray, (9, 9)), -0.8, 0)

    def read(boxes, model):
        observations = []
        for image, factor, stretch in (
            (gray, 0.76, 0.93),
            (gray, 0.88, 1.11),
            (enhanced, 0.66, 0.84),
            (enhanced, 0.80, 1.05),
        ):
            observations.extend(_recognize(image, boxes, factor, stretch, model=model))
        return tuple(observations)

    # A new transcription is cheaper than detecting every line again.
    yield replace(initial, words=read(initial.boxes, _FINE_READER))
    # Reduce the effect of sampling phase on small glyphs. Bound the
    # number of input pixels even when a phone image is very tall.
    scale = min(1.0, 1216 / max(gray.shape))
    boxes, ink = _lines(rgb, scale)
    if len(boxes) >= needed:
        yield Scan(read(boxes, _READER) + read(boxes, _FINE_READER), ink, scale)

    # The strongest words can be street names printed across much
    # fainter place names. Look for the two layers separately, after
    # the ordinary readings have failed geometric verification.
    for detect, pixels, ratio in _faint_layers(rgb, gray):
        scale = min(ratio, 1216 / max(gray.shape))
        boxes, ink = _lines(cv2.cvtColor(detect, cv2.COLOR_GRAY2RGB), scale)
        if len(boxes) < needed:
            continue
        observations = tuple(
            word
            for factor, stretch in ((0.76, 0.93), (0.89, 1.15))
            for word in _recognize(pixels, boxes, factor, stretch, model=_FINE_READER)
        )
        if observations:
            yield Scan(observations, ink, scale)


def _faint_layers(rgb, gray):
    """Expose quiet type in a tint without treating a predicted name as evidence."""
    dark = np.median(gray[::13, ::13]) < 128
    # On a dark map, the darkest channel changes least across a
    # translucent coloured wash. Use the opposite on light paper.
    channel = cv2.min if dark else cv2.max
    r, g, b = cv2.split(rgb)
    neutral = channel(channel(r, g), b)
    quiet = cv2.addWeighted(gray, 0.62, neutral, 0.38, 0)
    yield quiet, quiet, 0.73

    # Suppress very bright foreground ink to locate the quieter row.
    # Read the glyphs from the unmodified image. An overprint must
    # never turn into invented characters in the text recognizer.
    active = gray if dark else cv2.bitwise_not(gray)
    excess = cv2.subtract(active, cv2.blur(active, (15, 15)))
    foreground = np.arange(256, dtype=np.float32)
    boost = np.uint8(np.clip(foreground * 3.45 + 20, 20, 225))
    suppress = np.uint8(np.clip((foreground - 118) * 5, 0, 255))
    lines = cv2.subtract(cv2.LUT(excess, boost), cv2.LUT(active, suppress))
    if not dark:
        lines = cv2.bitwise_not(lines)
    yield lines, gray, 0.95
    if 1216 / max(gray.shape) > 0.73:
        yield lines, gray, 0.73
