"""Request-scoped lookup policy shared by geocoders and Overpass."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from functools import lru_cache, wraps
import os
from pathlib import Path
import time

NETWORK_BLOCK_ENV = "MAP_BOUNDARY_BLOCK_NETWORK"
_TRUE_VALUES = {"1", "true", "yes", "on"}
_live_workers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="map-lookup")


@dataclass
class LookupBudget:
    deadline: float
    failed: bool = False
    failed_keys: set[Path] = field(default_factory=set)

    def run(self, fn):
        """Bound the caller's wait across DNS, retries and nested place workers."""
        future = _live_workers.submit(copy_context().run, fn)
        done, _ = wait([future], timeout=max(0, self.deadline - time.monotonic()))
        if done:
            return future.result()
        # A blocked socket may outlive this request. Never wait on executor
        # shutdown or publish a late result into a finished run.
        self.failed = True
        future.cancel()
        return None


_local_only = ContextVar("local_only", default=False)
_budget: ContextVar[LookupBudget | None] = ContextVar("lookup_budget", default=None)


@contextmanager
def local_lookups():
    token = _local_only.set(True)
    try:
        yield
    finally:
        _local_only.reset(token)


@contextmanager
def live_lookups(seconds: float):
    budget = LookupBudget(time.monotonic() + seconds)
    token = _budget.set(budget)
    try:
        yield budget
    finally:
        _budget.reset(token)


def network_blocked() -> bool:
    return _local_only.get() or os.environ.get(NETWORK_BLOCK_ENV, "").strip().lower() in _TRUE_VALUES


def lookup_timeout(default: float, key: Path | None = None) -> float:
    budget = _budget.get()
    if budget is None:
        return default
    if key in budget.failed_keys:
        raise TimeoutError("Lookup already failed during this run")
    remaining = budget.deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Map lookup budget exhausted")
    return min(default, remaining)


def record_lookup_failure(key: Path | None = None) -> None:
    budget = _budget.get()
    if budget is not None:
        budget.failed = True
        if key is not None:
            budget.failed_keys.add(key)


class _UncachedResult(Exception):
    """Return a transient result without storing it in any enclosing LRU."""


def lookup_cache(maxsize: int):
    """Separate offline misses from live results, including derived point arrays."""
    def decorate(fn):
        @lru_cache(maxsize=maxsize)
        def cached(blocked, *args, **kwargs):
            result = fn(*args, **kwargs)
            budget = _budget.get()
            if budget is not None and budget.failed:
                raise _UncachedResult(result)
            return result

        @wraps(fn)
        def lookup(*args, **kwargs):
            try:
                return cached(network_blocked(), *args, **kwargs)
            except _UncachedResult as exc:
                return exc.args[0]

        lookup.cache_clear = cached.cache_clear
        lookup.cache_info = cached.cache_info
        return lookup
    return decorate
