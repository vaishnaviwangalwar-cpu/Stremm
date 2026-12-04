"""Validator: paired test on held-out data (VAL-1..4).

For held-out items z_i, the paired difference d_i = loss(champion) - loss(candidate) lies in
[-R, R] when losses lie in [0, R]. The one-sided Hoeffding bound for the mean of n such
differences gives, with probability at least 1 - delta_j under i.i.d. sampling,

    epsilon = R * sqrt(2 ln(1/delta_j) / n).

The candidate is a promotion candidate only if mean(d) - epsilon > 0. Decision j uses
delta_j = 6 delta / (pi^2 j^2), so the sum over decisions is at most delta.

Stream data are temporally dependent, so the guarantee is a design guideline and not a formal
guarantee (manuscript Section III-E). The empirical false-promotion rate is measured in the
evaluation (prediction P6).
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .adapter import clip_loss
from .config import Config
from .ingestion import Item
from .registry import Registry


class ValidationSetError(ValueError):
    """Raised when the held-out set is not disjoint from the training data (VAL-1)."""


def hoeffding_radius(loss_bound: float, n: int, delta: float) -> float:
    if loss_bound <= 0:
        raise ValueError("loss_bound must be positive")
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0, 1)")
    return loss_bound * math.sqrt(2.0 * math.log(1.0 / delta) / n)


def delta_for_decision(delta: float, j: int) -> float:
    """Error budget of the j-th decision (j starts at 1); the series sums to at most delta."""
    if j < 1:
        raise ValueError("j starts at 1")
    return 6.0 * delta / (math.pi**2 * j**2)


def minimum_validation_size(loss_bound: float, g: float, delta_j: float) -> int:
    """Smallest n with epsilon <= g, i.e. the smallest improvement the test can detect."""
    if loss_bound <= 0 or g <= 0:
        raise ValueError("loss_bound and g must be positive")
    if not 0.0 < delta_j < 1.0:
        raise ValueError("delta_j must lie in (0, 1)")
    return math.ceil(2.0 * loss_bound**2 * math.log(1.0 / delta_j) / g**2)


def default_validation_size(cfg: Config) -> int:
    """n used when the configuration does not fix it: n_min(g) at the first decision."""
    if cfg.validation_size is not None:
        return cfg.validation_size
    g = cfg.g_fraction * cfg.loss_bound
    return minimum_validation_size(cfg.loss_bound, g, delta_for_decision(cfg.delta, 1))


def assert_disjoint(
    validation: Sequence[Item], training: Sequence[Item], delta_log: Sequence[Item]
) -> None:
    v_ids = {i.id for i in validation}
    clash = (v_ids & {i.id for i in training}) | (v_ids & {i.id for i in delta_log})
    if clash:
        raise ValidationSetError(f"validation items overlap training data: {sorted(clash)[:5]}")


@dataclass(frozen=True)
class ValidationResult:
    decision_index: int
    n: int
    delta_j: float
    mean_difference: float
    radius: float
    min_detectable_improvement: float
    promote: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackResult:
    decision_index: int
    n: int
    delta_j: float
    mean_difference: float  # mean of loss(previous) - loss(current); positive: current is better
    radius: float
    revert: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PairedHoeffdingTest:
    """Default promotion test. Other tests (VAL-5, P1) plug in behind the same method."""

    name = "paired_hoeffding"

    def decide(
        self, differences: Sequence[float], loss_bound: float, delta_j: float
    ) -> tuple[float, float, bool]:
        n = len(differences)
        if n == 0:
            raise ValueError("differences must not be empty")
        mean = sum(differences) / n
        radius = hoeffding_radius(loss_bound, n, delta_j)
        return mean, radius, (mean - radius) > 0.0


class MeanOnlyTest:
    """Ablation (d): promote when the mean improvement is positive, with no confidence bound."""

    name = "mean_only"

    def decide(
        self, differences: Sequence[float], loss_bound: float, delta_j: float
    ) -> tuple[float, float, bool]:
        n = len(differences)
        if n == 0:
            raise ValueError("differences must not be empty")
        mean = sum(differences) / n
        return mean, 0.0, mean > 0.0


class BlockBootstrapTest:
    """Dependence-robust alternative (ablation g): moving-block bootstrap of the mean.

    Blocks keep the short-range dependence of the stream. The candidate is promoted when the
    ``delta_j`` quantile of the bootstrap mean is above zero. Block length defaults to
    n^(1/3). This is a heuristic with no finite-sample guarantee, but it does not assume that
    the paired differences are independent.
    """

    name = "block_bootstrap"

    def __init__(self, resamples: int = 400, block: int | None = None, seed: int = 0) -> None:
        if resamples < 1:
            raise ValueError("resamples must be at least 1")
        if block is not None and block < 1:
            raise ValueError("block must be at least 1")
        self.resamples = resamples
        self.block = block
        self.seed = seed

    def decide(
        self, differences: Sequence[float], loss_bound: float, delta_j: float
    ) -> tuple[float, float, bool]:
        n = len(differences)
        if n == 0:
            raise ValueError("differences must not be empty")
        mean = sum(differences) / n
        b = min(n, self.block) if self.block is not None else max(1, min(n, round(n ** (1 / 3))))
        rng = random.Random(self.seed + n)
        starts = n - b + 1
        per_resample = -(-n // b)
        prefix = [0.0, *itertools.accumulate(differences)]
        means = []
        for _ in range(self.resamples):
            total, count = 0.0, 0
            for _ in range(per_resample):
                s = rng.randrange(starts)
                total += prefix[s + b] - prefix[s]
                count += b
            means.append(total / count)
        means.sort()
        lower = means[max(0, min(len(means) - 1, int(delta_j * len(means))))]
        return mean, mean - lower, lower > 0.0


class Validator:
    def __init__(
        self, cfg: Config, registry: Registry | None = None, test: Any | None = None
    ) -> None:
        self.cfg = cfg
        self.registry = registry
        self.test = test or PairedHoeffdingTest()
        self.decisions = 0

    def evaluate_rollback(
        self,
        previous: Any,
        current: Any,
        items: Sequence[Item],
        previous_version: str | None = None,
        current_version: str | None = None,
    ) -> RollbackResult:
        """Shadow-score the retained champion against the promoted model on the same items.

        Reverts when the promoted model is worse by more than the radius, that is when
        mean(loss(previous) - loss(current)) + radius < 0. The check is one more decision of
        the repeated-decision allocation, so it draws its own delta_j.
        """
        if not items:
            raise ValidationSetError("no monitoring items; defer the decision")
        self.decisions += 1
        j = self.decisions
        R = self.cfg.loss_bound
        dj = self._delta_j(j)
        diffs = self.paired_differences(previous, current, items)
        mean = sum(diffs) / len(diffs)
        radius = hoeffding_radius(R, len(diffs), dj)
        result = RollbackResult(j, len(diffs), dj, mean, radius, revert=(mean + radius) < 0.0)
        if self.registry is not None:
            self.registry.record(
                "validation",
                {"kind": "rollback_check", **result.to_dict()},
                champion_version=current_version,
                candidate_version=previous_version,
            )
        return result

    def _delta_j(self, j: int) -> float:
        if self.cfg.delta_allocation == "fixed":
            return self.cfg.delta
        return delta_for_decision(self.cfg.delta, j)

    def paired_differences(
        self, champion: Any, candidate: Any, validation: Sequence[Item]
    ) -> list[float]:
        R = self.cfg.loss_bound
        return [
            clip_loss(champion.loss(i.x, i.y), R) - clip_loss(candidate.loss(i.x, i.y), R)
            for i in validation
        ]

    def evaluate(
        self,
        champion: Any,
        candidate: Any,
        validation: Sequence[Item],
        training: Sequence[Item] = (),
        delta_log: Sequence[Item] = (),
        champion_version: str | None = None,
        candidate_version: str | None = None,
    ) -> ValidationResult:
        if not validation:
            raise ValidationSetError("validation set is empty; defer the decision (VAL-4)")
        assert_disjoint(validation, training, delta_log)
        self.decisions += 1
        j = self.decisions
        R = self.cfg.loss_bound
        dj = self._delta_j(j)
        diffs = self.paired_differences(champion, candidate, validation)
        mean, radius, promote = self.test.decide(diffs, R, dj)
        g = self.cfg.g_fraction * R
        result = ValidationResult(
            decision_index=j,
            n=len(diffs),
            delta_j=dj,
            mean_difference=mean,
            radius=radius,
            min_detectable_improvement=radius,
            promote=promote,
        )
        if self.registry is not None:
            payload = {"kind": "promotion_check", **result.to_dict(),
                       "test": self.test.name, "g": g,
                       "n_min_for_g": minimum_validation_size(R, g, dj)}
            self.registry.record(
                "validation",
                payload,
                champion_version=champion_version,
                candidate_version=candidate_version,
            )
        return result
