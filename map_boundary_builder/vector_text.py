"""Recover sharply positioned labels from SVGs that retain editable type."""

from __future__ import annotations

import re
from xml.etree import ElementTree as ET

import _boundary_native as native

from .records import OcrLabel

# Do not reconstruct a second DOM for very large layered exports. Those
# still have a rendered frame and can use the ordinary image reader.
_MAX_BYTES = 2 * 1024 * 1024
_MAX_LABELS = 1024
_NO_INK = re.compile(r"(?:^|;)\s*fill\s*:\s*(?:none|transparent)\b", re.IGNORECASE)


def _indexed(data: bytes):
    root = ET.fromstring(data)
    words = []
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1] != "text":
            continue
        # Do not count titles, descriptions, hidden fragments, or several
        # lines positioned independently as one place. Simple styling spans
        # may divide a name across nodes.
        if any(
            child.tag.rsplit("}", 1)[-1] != "tspan"
            or set(child.attrib).intersection({"x", "y", "dy", "display", "opacity", "style", "visibility"})
            for child in node.iter()
            if child is not node
        ):
            continue
        word = " ".join("".join(node.itertext()).split())
        if not 2 <= len(word) <= 90 or not any(c.isalpha() for c in word):
            continue
        if node.get("fill") in {"none", "transparent"} or _NO_INK.search(node.get("style", "")):
            continue
        # The low three bits distinguish solid ink from antialiasing.
        i = len(words)
        color = f"#d3{4 + 8 * (i // 32):02x}{4 + 8 * (i % 32):02x}"
        style = node.get("style", "").strip().rstrip(";")
        node.set("style", (style + ";" if style else "") + "fill:" + color)
        words.append(word)
        if len(words) == _MAX_LABELS:
            break
    return words, ET.tostring(root, encoding="utf-8") if words else None


def visible_labels(data, image, render):
    """Use the same renderer twice so clipping, transforms and fonts agree."""
    h, w = image.shape[:2]
    if len(data) > _MAX_BYTES or w * h > 4_000_000 or b"<text" not in data:
        return ()
    try:
        words, indexed = _indexed(data)
        if not words:
            return ()
        boxes = native.text_extents(image, render(indexed), len(words))
    except (ValueError, RuntimeError, ET.ParseError, RecursionError, LookupError, OSError):
        return ()
    labels = []
    for i, x, y, width, height in boxes:
        # Reject a template reused at many positions, or a clipped sliver.
        length = len(words[i].replace(" ", ""))
        if not 0.12 * length <= width / height <= 2.5 * length:
            continue
        labels.append(OcrLabel(words[i], x + (width - 1) / 2, y + (height - 1) / 2, width, height, 100.0))
    return tuple(labels)
