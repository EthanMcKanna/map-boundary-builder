"""Request-scoped lookup policy shared by geocoders and Overpass."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, wraps
import os
import time

NETWORK_BLOCK_ENV = "MAP_BOUNDARY_BLOCK_NETWORK"
_TRUE_VALUES = {"1", "true", "yes", "on"}


@dataclass
class LookupBudget:
    deadline: float
    failed: bool = False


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


def lookup_timeout(default: float) -> float:
    budget = _budget.get()
    if budget is None:
        return default
    remaining = budget.deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Map lookup budget exhausted")
    return min(default, remaining)


def record_lookup_failure() -> None:
    budget = _budget.get()
    if budget is not None:
        budget.failed = True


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
