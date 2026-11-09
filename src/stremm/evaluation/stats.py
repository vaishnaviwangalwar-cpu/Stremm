"""Statistics for the evaluation (EVL-5): bootstrap CIs, paired Wilcoxon, Holm, AUC."""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np
from scipy.stats import wilcoxon


def mean_ci(values: Sequence[float], level: float = 0.95, resamples: int = 4000,
            seed: int = 0) -> tuple[float, float, float]:
    """Mean with a percentile-bootstrap confidence interval."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(resamples, arr.size), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(arr.mean()), float(lo), float(hi)


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value; 1.0 when every pair is identical."""
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if diffs.size < 2 or np.allclose(diffs, 0.0):
        return 1.0
    return float(wilcoxon(diffs, zero_method="wilcox").pvalue)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def auc(scores: Sequence[float], positives: Sequence[bool]) -> float | None:
    """Area under the ROC curve (Mann-Whitney); None when one class is missing."""
    pos = [s for s, y in zip(scores, positives, strict=True) if y]
    neg = [s for s, y in zip(scores, positives, strict=True) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def median_with_censoring(values: Sequence[float], censored: Sequence[bool]) -> tuple[float, int]:
    """Median of values, counting censored runs at their cap, and the censored count."""
    return float(np.median(values)), int(sum(censored))


def shuffled(seq: Sequence, seed: int) -> list:
    out = list(seq)
    random.Random(seed).shuffle(out)
    return out
