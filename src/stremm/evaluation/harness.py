"""Run one system on one scenario and compute the metrics of the evaluation protocol.

Prequential evaluation adapted to delayed, batched training: every item is scored by the
model that is serving when the prediction is made, and its label reaches the system after the
scenario's delay. Windowed accuracy uses a fixed window of ``ACC_WINDOW`` items.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .scenarios import N_ITEMS, SCENARIOS
from .systems import build_system

ACC_WINDOW = 200
RECOVERY_FRACTION = 0.95
PRE_START = 1000  # skip the first items when estimating the pre-drift level


def windowed_accuracy(correct: np.ndarray, window: int = ACC_WINDOW) -> np.ndarray:
    """Accuracy over the trailing ``window`` items, defined from index ``window - 1``."""
    c = np.cumsum(np.insert(correct.astype(float), 0, 0.0))
    return (c[window:] - c[:-window]) / window


def recovery(correct: np.ndarray, drift_at: int, window: int = ACC_WINDOW,
             fraction: float = RECOVERY_FRACTION, pre_start: int = PRE_START
             ) -> tuple[float | None, int, bool]:
    """Items after the drift until windowed accuracy regains ``fraction`` of its pre-drift level.

    Only windows that lie entirely after the drift count, so pre-drift items cannot inflate the
    estimate. Returns (pre_level, items, censored); censored runs never recovered and report the
    remaining stream length.
    """
    n = len(correct)
    if drift_at <= pre_start:
        raise ValueError("drift must come after the pre-drift estimation period")
    pre = float(correct[pre_start:drift_at].mean())
    acc = windowed_accuracy(correct, window)  # acc[t - window + 1] ends at item t
    for end in range(drift_at + window - 1, n):
        if acc[end - window + 1] >= fraction * pre:
            return pre, end - drift_at, False
    return pre, n - drift_at, True


def run_once(scenario_name: str, system_name: str, seed: int, n: int = N_ITEMS
             ) -> dict[str, Any]:
    scenario = SCENARIOS[scenario_name]
    examples = scenario.stream(n, seed)
    delays = scenario.delays(n, seed)
    system = build_system(system_name, seed)
    correct = np.zeros(n, dtype=bool)
    due: dict[int, list[int]] = {}
    started = time.perf_counter()
    for t, (x, y) in enumerate(examples):
        correct[t] = system.predict(x) == y
        system.feed(t, x)
        due.setdefault(t + delays[t], []).append(t)
        for i in due.pop(t, []):
            system.label(i, examples[i][1])
    system.finish()
    out: dict[str, Any] = {
        "scenario": scenario_name, "system": system_name, "seed": seed, "n": n,
        "acc_overall": float(correct.mean()),
        "acc_last1000": float(correct[-1000:].mean()),
        "wall_s": time.perf_counter() - started,
    }
    if scenario.drift_at is not None:
        pre, items, censored = recovery(correct, scenario.drift_at)
        out.update(acc_pre=pre, acc_post=float(correct[scenario.drift_at:].mean()),
                   recovery_items=items, recovery_censored=censored)
    else:
        out.update(acc_pre=float(correct[PRE_START:].mean()))
    out.update(system.summary())
    return out
