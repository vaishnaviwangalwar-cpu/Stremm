"""Informativeness gate (GATE-1..3, GATE-5).

The gate estimates whether an update is *worth attempting*. It does not establish that the
data is worth learning from; the validator decides that.

Signals, each in [0, 1]:

* D, drift: the larger of two parts.
  - D_feat: the fraction of input features whose ADWIN detector fires within the window.
  - D_loss: a *sustained* excess-loss signal. The mean champion loss on the labelled items of
    a window is compared with a baseline (mean and standard deviation of the champion's loss
    on held-out data), giving z, the excess in standard errors of a window mean. A one-sided
    CUSUM accumulates the evidence, C <- max(0, C + z - k), and D_loss = min(C / h, 1).
    A single 100-item window rarely separates a moderate change from noise, but evidence adds
    up over windows, and after a real change C stays high, so D_loss stays high for
    consecutive windows and the persistence rule can be met.
  Taking the maximum, not a fraction over all statistics, stops one strongly moving statistic
  from being diluted by the others.
* U, uncertainty: mean predictive uncertainty of the champion over the window. If the model
  has no ``uncertainty`` method, U is omitted and its weight is redistributed in proportion
  to the remaining weights.
* N, novelty: the fraction of window items whose distance to the nearest reference
  micro-cluster centre exceeds the q-th quantile of the same distance on a reference set.

Composite: S = wD*D + wU*U + wN*N. The gate triggers after S >= tau for k consecutive windows.

The loss baseline describes the *current champion*. Seed it with held-out losses
(``seed_loss_baseline``) or let it warm up over the first windows. It is re-seeded whenever the
champion changes (``on_model_change``).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from river.drift import ADWIN
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from .adapter import clip_loss, supports_uncertainty
from .config import Config
from .ingestion import Item


class LossMonitor:
    """Sustained excess-loss signal for one champion."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.mean: float | None = None
        self.std: float | None = None
        self._warm: list[float] = []
        self._warm_windows = 0
        self.cusum = 0.0

    @property
    def ready(self) -> bool:
        return self.mean is not None

    def seed(self, losses: Sequence[float]) -> None:
        if len(losses) < 2:
            raise ValueError("need at least two baseline losses")
        arr = np.asarray(losses, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError("baseline losses must be finite")
        floor = max(self.cfg.loss_std_floor_fraction * self.cfg.loss_bound, 1e-12)
        self.mean = float(arr.mean())
        self.std = max(float(arr.std(ddof=1)), floor)
        self._warm, self._warm_windows = [], 0
        self.cusum = 0.0

    def update(self, losses: Sequence[float]) -> tuple[float | None, float | None, str]:
        """Return (D_loss, z, status) for one window of champion losses."""
        if len(losses) < self.cfg.loss_min_labelled:
            return None, None, "no-labels"
        if not self.ready:
            self._warm.extend(losses)
            self._warm_windows += 1
            if self._warm_windows >= self.cfg.loss_warmup_windows:
                self.seed(self._warm)
            return None, None, "warming"
        assert self.mean is not None and self.std is not None
        se = self.std / math.sqrt(len(losses))
        z = (float(np.mean(losses)) - self.mean) / se
        self.cusum = max(0.0, self.cusum + z - self.cfg.loss_cusum_k)
        return min(self.cusum / self.cfg.loss_cusum_h, 1.0), z, "ok"


class NoveltyReference:
    """Reference summary for the novelty signal."""

    def __init__(self, n_clusters: int = 8, q: float = 0.95, seed: int = 0) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be at least 1")
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must lie in [0, 1]")
        self.n_clusters = n_clusters
        self.q = q
        self.seed = seed
        self.centres: np.ndarray | None = None
        self.threshold: float | None = None

    def fit(self, X: Sequence[Sequence[float]]) -> NoveltyReference:
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError("reference data must be a non-empty 2-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("reference data must be finite")
        k = min(self.n_clusters, len(arr))
        km = KMeans(n_clusters=k, n_init=3, random_state=self.seed).fit(arr)
        self.centres = km.cluster_centers_
        self.threshold = float(np.quantile(self._nearest(arr), self.q))
        return self

    def _nearest(self, arr: np.ndarray) -> np.ndarray:
        assert self.centres is not None
        return cdist(arr, self.centres).min(axis=1)

    def fraction_novel(self, X: Sequence[Sequence[float]]) -> float:
        if self.centres is None or self.threshold is None:
            raise RuntimeError("fit the novelty reference first")
        if len(X) == 0:
            return 0.0
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != self.centres.shape[1]:
            raise ValueError(
                f"expected 2-D array with {self.centres.shape[1]} features, got shape {arr.shape}"
            )
        return float(np.mean(self._nearest(arr) > self.threshold))


@dataclass(frozen=True)
class GateScore:
    D: float
    U: float | None
    N: float
    S: float
    counter: int
    triggered: bool
    mode: str  # "label-based" or "label-free"
    weights_used: tuple[float, float, float]
    D_feat: float = 0.0
    D_loss: float | None = None
    loss_z: float | None = None
    loss_status: str = "disabled"  # ok | warming | no-labels | disabled
    onset_seq: int | None = None  # arrival number where the current loss excess began

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def glr_onset(history: Sequence[tuple[int, float]]) -> int | None:
    """Most likely start of a positive shift in a series of window z-scores.

    For each candidate start tau the generalised likelihood ratio for an unknown shift is
    (sum of z from tau)^2 / (number of windows). The start that maximises it is returned as
    the arrival number of that window. Unlike "the last time the CUSUM was zero", a small
    excursion before the real change does not drag the estimate backwards.
    """
    best, best_seq = 0.0, None
    total, count = 0.0, 0
    for seq, z in reversed(history):
        total += z
        count += 1
        if total > 0:
            stat = total * total / count
            if stat > best:
                best, best_seq = stat, seq
    return best_seq


class Gate:
    def __init__(
        self,
        cfg: Config,
        reference: NoveltyReference,
        n_features: int,
        use_loss: bool = True,
    ) -> None:
        if n_features < 1:
            raise ValueError("n_features must be at least 1")
        self.cfg = cfg
        self.reference = reference
        self.n_features = n_features
        self.use_loss = use_loss
        self._feature_detectors = [ADWIN() for _ in range(n_features)]
        self._loss = LossMonitor(cfg)
        self._counter = 0
        self._onset_seq: int | None = None
        self._z_history: deque[tuple[int, float]] = deque(maxlen=60)

    def reset(self) -> None:
        """Reset the persistence counter (done when a job starts)."""
        self._counter = 0

    def seed_loss_baseline(self, losses: Sequence[float]) -> None:
        """Set the champion's baseline loss from held-out data."""
        self._loss.seed([clip_loss(v, self.cfg.loss_bound) for v in losses])

    def on_model_change(self, baseline_losses: Sequence[float] | None = None) -> None:
        """Re-baseline after the champion changes.

        The monitored loss describes the *champion*. A promotion shifts that distribution
        (usually downwards); without a reset the new, lower loss would not be comparable with
        the old baseline. Pass the new champion's losses on held-out data to avoid a warm-up.
        """
        self._loss = LossMonitor(self.cfg)
        if baseline_losses is not None and len(baseline_losses) >= 2:
            self.seed_loss_baseline(baseline_losses)
        self._counter = 0
        self._onset_seq = None
        self._z_history.clear()

    def _feature_drift(self, items: Sequence[Item]) -> float:
        fired = [False] * self.n_features
        for it in items:
            if len(it.x) != self.n_features:
                raise ValueError(f"expected {self.n_features} features, got {len(it.x)}")
            for j, v in enumerate(it.x):
                det = self._feature_detectors[j]
                det.update(float(v))
                if det.drift_detected:
                    fired[j] = True
        return sum(fired) / self.n_features

    def _loss_drift(
        self, items: Sequence[Item], model: Any
    ) -> tuple[float | None, float | None, str]:
        if not self.use_loss:
            return None, None, "disabled"
        losses = [
            clip_loss(model.loss(it.x, it.y), self.cfg.loss_bound)
            for it in items
            if it.y is not None
        ]
        return self._loss.update(losses)

    @staticmethod
    def _uncertainty(items: Sequence[Item], model: Any) -> float | None:
        if not supports_uncertainty(model) or not items:
            return None
        vals: list[float] = []
        for it in items:
            u = float(model.uncertainty(it.x))
            if math.isfinite(u):
                vals.append(min(max(u, 0.0), 1.0))
        return float(np.mean(vals)) if vals else None

    def score(self, items: Sequence[Item], model: Any) -> GateScore:
        if not items:
            raise ValueError("cannot score an empty window")
        d_feat = self._feature_drift(items)
        d_loss, z, status = self._loss_drift(items, model)
        if status == "ok" and z is not None:
            self._z_history.append((items[0].seq, z))
            # estimate when the excess began, but only while there is evidence of one
            self._onset_seq = glr_onset(self._z_history) if self._loss.cusum > 0.0 else None
        D = max(d_feat, d_loss if d_loss is not None else 0.0)
        U = self._uncertainty(items, model)
        N = self.reference.fraction_novel([it.x for it in items])
        wD, wU, wN = self.cfg.weights
        if U is None:
            total = wD + wN
            if total > 0.0:
                wD, wU, wN = wD / total, 0.0, wN / total
                S = wD * D + wN * N
            else:
                wD, wU, wN, S = 0.0, 0.0, 0.0, 0.0
        else:
            S = wD * D + wU * U + wN * N
        self._counter = self._counter + 1 if S >= self.cfg.tau else 0
        return GateScore(
            D=D,
            U=U,
            N=N,
            S=S,
            counter=self._counter,
            triggered=self._counter >= self.cfg.k,
            mode="label-based" if status == "ok" else "label-free",
            weights_used=(wD, wU, wN),
            D_feat=d_feat,
            D_loss=d_loss,
            loss_z=z,
            loss_status=status,
            onset_seq=self._onset_seq,
        )
