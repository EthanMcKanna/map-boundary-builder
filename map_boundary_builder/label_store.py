"""Thread-safe cache of recognized labels in original image coordinates."""

from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

from .pipeline_version import runtime_dependency_signature
from .records import OcrLabel

_CACHE_ROOT = Path(os.environ.get("MAP_BOUNDARY_CACHE_DIR", ".cache/map-boundary-builder"))
OCR_CACHE_DIR = _CACHE_ROOT / "ocr-labels"
OCR_MEMORY_CACHE_MAX = 128
OCR_DISK_CACHE_ENABLED = os.environ.get("MAP_BOUNDARY_OCR_DISK_CACHE", "").lower() in {
    "1",
    "true",
    "yes",
}
OCR_CACHE_DEPENDENCY_PACKAGES = (
    "onnxruntime",
    "opencv-python",
    "opencv-python-headless",
    "pillow",
    "rapidocr-onnxruntime",
)
_OCR_MEMORY_CACHE: OrderedDict[str, tuple[OcrLabel, ...]] = OrderedDict()
_OCR_MEMORY_CACHE_LOCK = threading.RLock()


@lru_cache(maxsize=1)
def ocr_cache_dependency_signature() -> str:
    return runtime_dependency_signature(OCR_CACHE_DEPENDENCY_PACKAGES)


def read_ocr_cache(
    cache_key: str, *, directory: Path | None = OCR_CACHE_DIR if OCR_DISK_CACHE_ENABLED else None
) -> tuple[OcrLabel, ...] | None:
    with _OCR_MEMORY_CACHE_LOCK:
        cached = _OCR_MEMORY_CACHE.get(cache_key)
        if cached is not None:
            _OCR_MEMORY_CACHE.move_to_end(cache_key)
            return cached
    if directory is None:
        return None
    cache_path = directory / f"{cache_key}.json"
    if not cache_path.exists():
        return None
    try:
        data = json.loads(cache_path.read_text())
        labels = tuple(OcrLabel(**item) for item in data if isinstance(item, dict))
    except (OSError, TypeError, ValueError, RecursionError):
        return None
    remember_ocr_memory_cache(cache_key, labels)
    return labels


def write_ocr_cache(
    cache_key: str,
    labels: list[OcrLabel],
    *,
    directory: Path | None = OCR_CACHE_DIR if OCR_DISK_CACHE_ENABLED else None,
) -> None:
    cached = tuple(labels)
    remember_ocr_memory_cache(cache_key, cached)
    if directory is None:
        return
    cache_path = directory / f"{cache_key}.json"
    tmp_path = ocr_cache_tmp_path(cache_path)
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([label.__dict__ for label in cached], separators=(",", ":"))
        tmp_path.write_text(payload)
        tmp_path.replace(cache_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        return


def remember_ocr_memory_cache(cache_key: str, labels: tuple[OcrLabel, ...]) -> None:
    with _OCR_MEMORY_CACHE_LOCK:
        _OCR_MEMORY_CACHE[cache_key] = labels
        _OCR_MEMORY_CACHE.move_to_end(cache_key)
        while len(_OCR_MEMORY_CACHE) > OCR_MEMORY_CACHE_MAX:
            _OCR_MEMORY_CACHE.popitem(last=False)


def ocr_cache_tmp_path(cache_path: Path) -> Path:
    return cache_path.with_name(f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
