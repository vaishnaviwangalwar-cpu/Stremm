"""Reference wrapper for a batch-only scikit-learn classifier.

The model has no incremental update, so the shadow trainer retrains it with ``fit(buffer)``
(mixing in replay data, which is the runtime's job, not the wrapper's).

Inputs ``x`` are 1-D feature vectors. A ``buffer`` is a sequence of ``(x, y)`` pairs.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.base import clone as sk_clone
from sklearn.exceptions import NotFittedError

_EPS = 1e-12


class SklearnBatchAdapter:
    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    # -- training -------------------------------------------------------------------
    def fit(self, buffer: Sequence[tuple[Any, Any]]) -> None:
        if not buffer:
            raise ValueError("buffer must not be empty")
        X = np.asarray([np.asarray(x, dtype=float) for x, _ in buffer])
        y = np.asarray([y for _, y in buffer])
        self.estimator.fit(X, y)

    # -- inference ------------------------------------------------------------------
    def _check_fitted(self) -> None:
        if not hasattr(self.estimator, "classes_"):
            raise NotFittedError("the wrapped estimator has not been fitted")

    def _proba(self, x: Any) -> dict[Any, float]:
        self._check_fitted()
        row = np.asarray(x, dtype=float).reshape(1, -1)
        probs = self.estimator.predict_proba(row)[0]
        return dict(zip(self.estimator.classes_.tolist(), probs.tolist(), strict=True))

    def predict(self, x: Any) -> Any:
        self._check_fitted()
        row = np.asarray(x, dtype=float).reshape(1, -1)
        return self.estimator.predict(row)[0].item()

    def loss(self, x: Any, y: Any) -> float:
        """Log loss; probability of an unseen class is zero, giving a large (later clipped) loss."""
        p = self._proba(x).get(y, 0.0)
        return -math.log(max(p, _EPS))

    def uncertainty(self, x: Any) -> float:
        """Predictive entropy divided by its maximum, in [0, 1]."""
        probs = list(self._proba(x).values())
        k = len(probs)
        if k < 2:
            return 0.0
        h = -sum(p * math.log(p) for p in probs if p > 0.0)
        return min(max(h / math.log(k), 0.0), 1.0)

    def clone(self) -> SklearnBatchAdapter:
        return copy.deepcopy(self)

    def fresh(self) -> SklearnBatchAdapter:
        """An unfitted estimator with the same parameters."""
        return SklearnBatchAdapter(sk_clone(self.estimator))
