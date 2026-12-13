"""Latency / token telemetry plus optional LangSmith tracing.

Tracing: if `langsmith` is installed and LANGSMITH_TRACING=true (plus LANGSMITH_API_KEY) is set,
every function decorated with @traceable shows up as a run in LangSmith. Otherwise the decorator is a no-op.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager

try:  # pragma: no cover - exercised only when langsmith is installed
    from langsmith import traceable
except ImportError:  # pragma: no cover
    def traceable(*dargs, **dkwargs):  # type: ignore[no-redef]
        if len(dargs) == 1 and callable(dargs[0]) and not dkwargs:
            return dargs[0]

        def decorator(fn):
            return fn

        return decorator


def percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    rank = max(0, min(len(sorted_values) - 1, int(round(pct / 100 * len(sorted_values) + 0.5)) - 1))
    return sorted_values[rank]


class Metrics:
    """Thread-safe in-process metrics (counters + rolling latency windows)."""

    def __init__(self, window: int = 1000) -> None:
        self._lock = threading.Lock()
        self._latency: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self._counters: dict[str, int] = defaultdict(int)

    def observe(self, name: str, value_ms: float) -> None:
        with self._lock:
            self._latency[name].append(value_ms)

    def incr(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._counters[name] += n

    @contextmanager
    def timer(self, name: str, sink: dict | None = None):
        start = time.perf_counter()
        try:
            yield
        finally:
            ms = (time.perf_counter() - start) * 1000
            self.observe(name, ms)
            if sink is not None:
                sink[name] = round(ms, 2)

    def snapshot(self) -> dict:
        with self._lock:
            latency = {}
            for name, values in self._latency.items():
                s = sorted(values)
                latency[name] = {
                    "count": len(s),
                    "avg_ms": round(sum(s) / len(s), 2),
                    "p50_ms": round(percentile(s, 50), 2),
                    "p95_ms": round(percentile(s, 95), 2),
                    "max_ms": round(s[-1], 2),
                }
            return {"counters": dict(self._counters), "latency": latency}
