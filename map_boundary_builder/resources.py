"""Bound memory from the first concurrent requests to a cold worker."""

from __future__ import annotations

from functools import lru_cache, wraps
from threading import RLock


def cached_resource(*, maxsize):
    """Load a shared immutable resource just once, even on simultaneous misses.

    lru_cache protects its dictionary but can call the loader multiple times.
    A separate lock for each loader lets OCR, gazetteers and map tiles load
    concurrently. The lock never covers inference or registration.
    """

    def register(load):
        cached = lru_cache(maxsize=maxsize)(load)
        lock = RLock()

        @wraps(load)
        def get(*args, **kwargs):
            with lock:
                return cached(*args, **kwargs)

        get.cache_clear = cached.cache_clear
        get.cache_info = cached.cache_info
        return get

    return register
