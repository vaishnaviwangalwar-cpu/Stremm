"""Helpers for tests and experiments. Importable in the shadow worker (spawn start method)."""

from __future__ import annotations

import time
from typing import Any


class SlowAdapter:
    """Incremental adapter whose ``update`` sleeps, to simulate long shadow training."""

    def __init__(self, seconds: float = 3.0, label: int = 0) -> None:
        self.seconds = seconds
        self.label = label
        self.updates = 0

    def update(self, batch: Any) -> None:
        time.sleep(self.seconds)
        self.updates += 1

    def predict(self, x: Any) -> int:
        return self.label

    def loss(self, x: Any, y: Any) -> float:
        return 0.0 if y == self.label else 1.0

    def clone(self) -> SlowAdapter:
        c = SlowAdapter(self.seconds, self.label)
        c.updates = self.updates
        return c


class LabelAdapter:
    """Always predicts ``label``; loss is 0 when the true label matches and 1 otherwise."""

    def __init__(self, label: int = 0) -> None:
        self.label = label

    def update(self, batch: Any) -> None:
        pass

    def predict(self, x: Any) -> int:
        return self.label

    def loss(self, x: Any, y: Any) -> float:
        return 0.0 if y == self.label else 1.0

    def clone(self) -> LabelAdapter:
        return LabelAdapter(self.label)


class FreshableSlowAdapter(SlowAdapter):
    """A slow adapter that can also build an untrained copy of itself."""

    def fresh(self) -> FreshableSlowAdapter:
        return FreshableSlowAdapter(self.seconds, self.label)

    def clone(self) -> FreshableSlowAdapter:
        c = FreshableSlowAdapter(self.seconds, self.label)
        c.updates = self.updates
        return c
