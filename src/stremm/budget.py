"""Budget controller (BUD-1, BUD-2).

At most ``max_jobs`` shadow jobs run at once, and triggers that fire during a job are ignored.
After r consecutive rejected, discarded, aborted, or rolled-back cycles, triggers are
suppressed for k * 2**r windows, with r capped. A promotion that survives resets r.
A cap of 0 disables the cool-down (ablation k).
"""

from __future__ import annotations

from .config import Config


class BudgetController:
    def __init__(self, cfg: Config) -> None:
        self.max_jobs = cfg.max_concurrent_jobs
        self.k = cfg.k
        self.cap = cfg.cooldown_cap
        self.active = 0
        self.failures = 0  # r
        self.suppress_until = 0  # window index before which triggers are ignored

    def can_start(self, window_index: int) -> bool:
        return self.active < self.max_jobs and window_index >= self.suppress_until

    def start(self) -> None:
        if self.active >= self.max_jobs:
            raise RuntimeError("job budget exhausted")
        self.active += 1

    def finish(self, success: bool, window_index: int) -> None:
        self.active = max(0, self.active - 1)
        if success:
            self.failures = 0
        else:
            self._back_off(window_index)

    def on_rollback(self, window_index: int) -> None:
        self._back_off(window_index)

    def _back_off(self, window_index: int) -> None:
        if self.cap == 0:  # cool-down disabled
            return
        self.failures = min(self.failures + 1, self.cap)
        self.suppress_until = window_index + self.k * 2**self.failures
