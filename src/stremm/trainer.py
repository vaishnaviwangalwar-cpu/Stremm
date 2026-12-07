"""Shadow trainer (TRN-1, TRN-2).

Training runs in a separate OS process with no shared mutable state with the serving
process. The worker has a lower scheduling priority (``nice``). The candidate is pickled to
the worker and the trained copy is pickled back, so the champion is never touched.

Two job kinds:

* ``train``: ``update(B)`` for incremental models; ``fit(B + replay)`` for fit-only models.
* ``replay``: ``update(delta_new)`` for incremental models; ``fit(B + replay + delta_all)``
  for fit-only models (they cannot absorb items one batch at a time).

The pool uses the ``spawn`` start method by default so a worker never inherits locks or
threads from a multi-threaded server. Adapters must be importable in the worker.
"""

from __future__ import annotations

import multiprocessing
import os
import time
from collections.abc import Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

from .adapter import supports_update
from .ingestion import Item


@dataclass(frozen=True)
class JobOutput:
    candidate: Any
    worker_pid: int
    seconds: float


def _init_worker(nice: int) -> None:
    if not hasattr(os, "nice"):
        return
    try:
        os.nice(nice)
    except OSError:  # not permitted on this platform; priority is best-effort
        pass


def _pairs(items: Sequence[Item]) -> list[tuple[Any, Any]]:
    return [(i.x, i.y) for i in items]


def run_job(
    kind: str,
    candidate: Any,
    training: Sequence[Item],
    replay: Sequence[Item],
    delta_all: Sequence[Item],
    delta_new: Sequence[Item],
) -> JobOutput:
    """Executed in the worker process. Top-level so it can be pickled."""
    start = time.perf_counter()
    if kind == "train":
        if supports_update(candidate):
            candidate.update(_pairs(training))
        else:
            candidate.fit(_pairs(list(training) + list(replay)))
    elif kind == "replay":
        if supports_update(candidate):
            candidate.update(_pairs(delta_new))
        else:
            candidate.fit(_pairs(list(training) + list(replay) + list(delta_all)))
    else:
        raise ValueError(f"unknown job kind: {kind!r}")
    return JobOutput(candidate, os.getpid(), time.perf_counter() - start)


class InlineTrainer:
    """Runs jobs synchronously in the calling process and returns completed futures.

    For the evaluation harness, where determinism and speed matter and delays are measured in
    stream time, not wall time. It gives no isolation from the serving path, so it must not
    be used for latency measurements or in production.
    """

    def submit(
        self,
        kind: str,
        candidate: Any,
        training: Sequence[Item],
        replay: Sequence[Item] = (),
        delta_all: Sequence[Item] = (),
        delta_new: Sequence[Item] = (),
    ) -> Future:
        future: Future = Future()
        try:
            future.set_result(
                run_job(kind, candidate, list(training), list(replay), list(delta_all),
                        list(delta_new))
            )
        except Exception as exc:  # noqa: BLE001 - mirror the pool, which surfaces errors on result()
            future.set_exception(exc)
        return future

    def reset(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    @property
    def worker_pids(self) -> list[int]:
        return []


class ShadowTrainer:
    def __init__(self, nice: int = 10, start_method: str = "spawn") -> None:
        self.nice = nice
        self.start_method = start_method
        self._pool: ProcessPoolExecutor | None = None

    def _ensure_pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context(self.start_method),
                initializer=_init_worker,
                initargs=(self.nice,),
            )
        return self._pool

    def submit(
        self,
        kind: str,
        candidate: Any,
        training: Sequence[Item],
        replay: Sequence[Item] = (),
        delta_all: Sequence[Item] = (),
        delta_new: Sequence[Item] = (),
    ) -> Future:
        return self._ensure_pool().submit(
            run_job, kind, candidate, list(training), list(replay), list(delta_all),
            list(delta_new),
        )

    def reset(self) -> None:
        """Discard the pool, for example after the worker died; a new one starts on demand."""
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    @property
    def worker_pids(self) -> list[int]:
        pool = self._pool
        procs = getattr(pool, "_processes", None) or {}
        return list(procs.keys())
