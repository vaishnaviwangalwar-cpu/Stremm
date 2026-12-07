"""Open-loop load generator for serving-latency measurements (NFR-1, prediction P4).

Arrivals follow a Poisson process. Each request is timed from its *scheduled* arrival, not
from when the generator got round to sending it, so a stall that delays the sender shows up
as latency instead of being hidden (coordinated omission).

Latency on a shared machine depends on how many cores there are and on what else runs. Report
the hardware with any number produced here.
"""

from __future__ import annotations

import math
import random
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Sample:
    t: float  # scheduled arrival, seconds since the epoch
    latency_ms: float
    ok: bool


@dataclass(frozen=True)
class LatencyStats:
    count: int
    errors: int
    p50_ms: float
    p99_ms: float
    p999_ms: float
    max_ms: float


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile of an ascending list, with ``q`` in [0, 100]."""
    if not sorted_values:
        raise ValueError("no values")
    if not 0.0 <= q <= 100.0:
        raise ValueError("q must lie in [0, 100]")
    n = len(sorted_values)
    rank = min(max(1, math.ceil(q / 100.0 * n)), n)
    return sorted_values[rank - 1]


def summarise(samples: Sequence[Sample], start: float | None = None,
              end: float | None = None) -> LatencyStats:
    """Latency statistics over the samples scheduled in [start, end)."""
    chosen = [s for s in samples
              if (start is None or s.t >= start) and (end is None or s.t < end)]
    if not chosen:
        raise ValueError("no samples in the requested window")
    lat = sorted(s.latency_ms for s in chosen)
    return LatencyStats(
        count=len(chosen),
        errors=sum(1 for s in chosen if not s.ok),
        p50_ms=percentile(lat, 50),
        p99_ms=percentile(lat, 99),
        p999_ms=percentile(lat, 99.9),
        max_ms=lat[-1],
    )


class LoadGenerator:
    def __init__(self, call: Callable[[], Any], rate_per_s: float, threads: int = 4,
                 seed: int = 0) -> None:
        if rate_per_s <= 0 or threads < 1:
            raise ValueError("rate_per_s must be positive and threads at least 1")
        self.call = call
        self.rate = rate_per_s
        self.threads = threads
        self.seed = seed
        self._stop = threading.Event()
        self._workers: list[threading.Thread] = []
        self._samples: list[list[Sample]] = []

    def _run(self, index: int, out: list[Sample]) -> None:
        rng = random.Random(self.seed + index)
        per_thread = self.rate / self.threads
        scheduled = time.time()
        while not self._stop.is_set():
            scheduled += rng.expovariate(per_thread)
            wait = scheduled - time.time()
            if wait > 0 and self._stop.wait(wait):
                break
            ok = True
            try:
                self.call()
            except Exception:  # noqa: BLE001 - a failed request is a data point, not a crash
                ok = False
            out.append(Sample(scheduled, (time.time() - scheduled) * 1000.0, ok))

    def start(self) -> LoadGenerator:
        if any(w.is_alive() for w in self._workers):
            raise RuntimeError("load generator is already running")
        self._stop.clear()
        self._samples = [[] for _ in range(self.threads)]
        self._workers = [
            threading.Thread(target=self._run, args=(i, self._samples[i]), daemon=True)
            for i in range(self.threads)
        ]
        for w in self._workers:
            w.start()
        return self

    def stop(self) -> list[Sample]:
        self._stop.set()
        for w in self._workers:
            w.join()
        return sorted((s for part in self._samples for s in part), key=lambda s: s.t)
