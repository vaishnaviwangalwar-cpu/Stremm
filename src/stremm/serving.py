"""Serving path: the champion behind an atomically swappable pointer.

``ServingPointer.current()`` is a single reference read, so a request that reads it once
finishes on that model even if a swap happens meanwhile. The model, its version, and the
encoder travel together in one immutable ``ServedModel``, so a response can never pair one
model's output with another model's version tag (PRM-3).

Learning work never runs on this path (SRV-2): this module has no dependency on the
trainer, gate, or validator.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .adapter import ModelAdapter
from .encoder import Encoder, require_same_encoder


@dataclass(frozen=True)
class ServedModel:
    version: str
    model: ModelAdapter
    encoder: Encoder
    created_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class Prediction:
    value: Any
    model_version: str
    encoder_version: str
    latency_ms: float


class ServingPointer:
    """Holds the champion. Reads are lock-free; swaps are serialised."""

    def __init__(self, initial: ServedModel) -> None:
        self._current = initial
        self._lock = threading.Lock()
        self._swaps = 0

    def current(self) -> ServedModel:
        return self._current  # one atomic reference read

    @property
    def swaps(self) -> int:
        return self._swaps

    def swap(self, new: ServedModel, allow_encoder_change: bool = False) -> ServedModel:
        """Replace the champion and return the previous one (kept for rollback)."""
        with self._lock:
            old = self._current
            if not allow_encoder_change:
                require_same_encoder(old.encoder, new.encoder)
            self._current = new
            self._swaps += 1
            return old


class Predictor:
    def __init__(self, pointer: ServingPointer, history: int = 256) -> None:
        if history < 0:
            raise ValueError("history must be non-negative")
        self.pointer = pointer
        self._recent: deque[Any] = deque(maxlen=history)  # encoded inputs, for warm-up
        self._recent_lock = threading.Lock()

    def predict(self, raw: Any) -> Prediction:
        start = time.perf_counter()
        served = self.pointer.current()  # read once; the whole request uses this model
        x = served.encoder.encode(raw)
        with self._recent_lock:
            self._recent.append(x)
        value = served.model.predict(x)
        return Prediction(
            value=value,
            model_version=served.version,
            encoder_version=served.encoder.version,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )

    def recent_inputs(self, n: int) -> list[Any]:
        """The ``n`` most recent encoded inputs, used to warm a candidate before the swap."""
        if n <= 0:
            return []
        with self._recent_lock:
            return list(self._recent)[-n:]
