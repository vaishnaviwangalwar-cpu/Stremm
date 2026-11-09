"""Drift scenarios (EVL-1), following the taxonomy of Gama et al. (2014).

Each scenario yields labelled SEA examples and a label-delay rule. ``drift_at`` is the first
item of the first change; it anchors the recovery-time metric. ``None`` marks the control.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

from ..streams import sea_stream, sea_stream_gradual

Example = tuple[list[float], int]

N_ITEMS = 8000
DRIFT_AT = 3000
INITIAL_THETA = 8.0
DRIFTED_THETA = 4.0


@dataclass(frozen=True)
class Scenario:
    name: str
    drift_at: int | None
    stream: Callable[[int, int], list[Example]]  # (n, seed) -> examples
    delay: str  # "none" or "geometric:<mean>"

    def delays(self, n: int, seed: int) -> list[int]:
        """Items between an item and the arrival of its label."""
        if self.delay == "none":
            return [0] * n
        kind, _, mean = self.delay.partition(":")
        if kind != "geometric":
            raise ValueError(f"unknown delay rule: {self.delay!r}")
        rng = random.Random(seed + 31337)
        p = 1.0 / float(mean)
        out = []
        for _ in range(n):
            d = 0
            while rng.random() > p:  # geometric with mean 1/p - 1 (about ``mean``)
                d += 1
            out.append(d)
        return out


def _abrupt(n: int, seed: int) -> list[Example]:
    return list(sea_stream(n, [(0, INITIAL_THETA), (DRIFT_AT, DRIFTED_THETA)], seed=seed))


def _recurring(n: int, seed: int) -> list[Example]:
    return list(sea_stream(n, [(0, INITIAL_THETA), (2500, DRIFTED_THETA), (5000, INITIAL_THETA)],
                           seed=seed))


def _gradual(n: int, seed: int) -> list[Example]:
    return list(sea_stream_gradual(n, INITIAL_THETA, DRIFTED_THETA, DRIFT_AT, 1000, seed=seed))


def _none(n: int, seed: int) -> list[Example]:
    return list(sea_stream(n, [(0, INITIAL_THETA)], seed=seed))


SCENARIOS: dict[str, Scenario] = {
    "abrupt": Scenario("abrupt", DRIFT_AT, _abrupt, "none"),
    "gradual": Scenario("gradual", DRIFT_AT, _gradual, "none"),
    "recurring": Scenario("recurring", 2500, _recurring, "none"),
    "none": Scenario("none", None, _none, "none"),
    "abrupt_delay": Scenario("abrupt_delay", DRIFT_AT, _abrupt, "geometric:100"),
}


def initial_training(seed: int) -> list[Example]:
    """Data the deployed model was trained on: the pre-drift concept."""
    return list(sea_stream(2000, [(0, INITIAL_THETA)], seed=1000 + seed))


def holdout(seed: int) -> list[Example]:
    """Held-out data from the pre-drift concept, used to seed the gate's loss baseline."""
    return list(sea_stream(1000, [(0, INITIAL_THETA)], seed=2000 + seed))
