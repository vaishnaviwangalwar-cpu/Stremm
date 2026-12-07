"""Run configuration with the defaults from the Stremm PRD (Section 8).

Defaults are starting points taken from the manuscript design. They are not validated
recommendations; the sensitivity analysis is part of the evaluation. ``delta`` is an
assumption made in the PRD, not a value from the manuscript.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Config:
    # Gate (Section III-C)
    weights: tuple[float, float, float] = (0.4, 0.3, 0.3)  # (wD, wU, wN)
    tau: float = 0.5
    k: int = 3
    q: float = 0.95
    window_size: int = 100
    loss_cusum_k: float = 1.0  # CUSUM allowance, in standard errors of a window mean
    loss_cusum_h: float = 5.0  # CUSUM level at which the loss signal saturates at 1
    loss_warmup_windows: int = 5  # windows used to learn the loss baseline when not seeded
    loss_min_labelled: int = 20  # fewest labelled items in a window for a loss estimate
    loss_std_floor_fraction: float = 0.01  # floor on the baseline loss std, as a fraction of R
    # Validator (Section III-E)
    delta: float = 0.05
    g_fraction: float = 0.05  # g = g_fraction * R
    loss_bound: float = 1.0  # R; set from a reference-set percentile in practice
    # Scheduling and training
    max_concurrent_jobs: int = 1
    cooldown_cap: int = 5
    buffer_cap: int = 10_000
    delta_log_cap: int | None = None  # C_delta; defaults to buffer_cap when None
    validation_size: int | None = None  # n; defaults to n_min(g) at the first decision
    replay_size: int = 2_000  # reservoir of earlier labelled items for fit-only models
    max_replay_rounds: int = 5  # abort if the delta log is still non-empty after this many rounds
    min_train_items: int = 200  # smallest labelled snapshot worth training on
    a_max_factor: float = 3.0  # A_max = a_max_factor * (T_t + T_r), in seconds
    a_max_floor_seconds: float = 1.0  # assumption: lower bound so tiny jobs are not discarded
    worker_nice: int = 10  # lower scheduling priority of the shadow worker
    log_windows: bool = True  # one window_scored record per window (GATE-5)
    warmup_requests: int = 50  # recent inputs the candidate is run on before the swap
    rollback_window: int | None = None  # n_m; defaults to the validation size, 0 disables
    require_approval: bool = False  # a passing candidate waits for an operator (PRM-4)
    training_window: str = "buffer"  # "buffer" (all labelled items) or "since_onset"
    candidate_init: str = "clone"  # "clone" (copy the champion) or "fresh" (train from scratch)
    delta_replay: bool = True  # ablation (e): replay items that arrive during training
    delta_allocation: str = "sequence"  # ablation (h): "sequence" (sums to delta) or "fixed"
    # Reproducibility
    seed: int = 0

    def __post_init__(self) -> None:
        if len(self.weights) != 3 or any(w < 0 for w in self.weights):
            raise ValueError("weights must be three non-negative numbers")
        if abs(sum(self.weights) - 1.0) > 1e-9:
            raise ValueError("weights must sum to 1")
        if not 0.0 < self.delta < 1.0:
            raise ValueError("delta must lie in (0, 1)")
        if self.loss_bound <= 0:
            raise ValueError("loss_bound must be positive")
        if self.training_window not in ("buffer", "since_onset"):
            raise ValueError('training_window must be "buffer" or "since_onset"')
        if self.candidate_init not in ("clone", "fresh"):
            raise ValueError('candidate_init must be "clone" or "fresh"')
        if self.delta_allocation not in ("sequence", "fixed"):
            raise ValueError('delta_allocation must be "sequence" or "fixed"')
        if self.loss_cusum_k < 0 or self.loss_cusum_h <= 0:
            raise ValueError("require loss_cusum_k >= 0 and loss_cusum_h > 0")
        if self.k < 1 or self.max_concurrent_jobs < 1:
            raise ValueError("k and max_concurrent_jobs must be at least 1")
        if self.window_size < 1 or self.buffer_cap < self.window_size:
            raise ValueError("require window_size >= 1 and buffer_cap >= window_size")
        if self.delta_log_cap is not None and self.delta_log_cap < 1:
            raise ValueError("delta_log_cap must be at least 1")
        if self.validation_size is not None and self.validation_size < 1:
            raise ValueError("validation_size must be at least 1")
        if self.min_train_items < 1:
            raise ValueError("min_train_items must be at least 1")
        if self.g_fraction <= 0:
            raise ValueError("g_fraction must be positive")
        if not 0.0 <= self.q <= 1.0:
            raise ValueError("q must lie in [0, 1]")
        if self.loss_warmup_windows < 1 or self.loss_min_labelled < 1:
            raise ValueError("loss_warmup_windows and loss_min_labelled must be at least 1")
        if self.loss_std_floor_fraction < 0:
            raise ValueError("loss_std_floor_fraction must be non-negative")
        if (
            self.replay_size < 0
            or self.max_replay_rounds < 0
            or self.cooldown_cap < 0
            or self.warmup_requests < 0
        ):
            raise ValueError(
                "replay_size, max_replay_rounds, cooldown_cap, and warmup_requests "
                "must be non-negative"
            )
        if self.rollback_window is not None and self.rollback_window < 0:
            raise ValueError("rollback_window must be non-negative")
        if self.a_max_factor < 0 or self.a_max_floor_seconds < 0:
            raise ValueError("a_max_factor and a_max_floor_seconds must be non-negative")

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, default=list)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]
