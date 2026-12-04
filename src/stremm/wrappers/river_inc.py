"""Reference wrapper for an incremental River classifier.

``update(batch)`` calls ``learn_one`` per item, so the shadow trainer can update the clone
in place. Inputs ``x`` are 1-D feature vectors, converted to the dict that River expects.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

_EPS = 1e-12


def _as_dict(x: Any) -> dict[Any, float]:
    if isinstance(x, Mapping):
        return {k: float(v) for k, v in x.items()}
    return {i: float(v) for i, v in enumerate(x)}


class RiverAdapter:
    def __init__(self, model: Any) -> None:
        self.model = model

    def update(self, batch: Sequence[tuple[Any, Any]]) -> None:
        for x, y in batch:
            self.model.learn_one(_as_dict(x), y)

    def predict(self, x: Any) -> Any:
        return self.model.predict_one(_as_dict(x))

    def _proba(self, x: Any) -> dict[Any, float]:
        return dict(self.model.predict_proba_one(_as_dict(x)))

    def loss(self, x: Any, y: Any) -> float:
        """Log loss; an unseen class has probability zero, giving a large (later clipped) loss."""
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

    def clone(self) -> RiverAdapter:
        return copy.deepcopy(self)

    def fresh(self) -> RiverAdapter:
        """An untrained model with the same hyper-parameters (River's ``clone``)."""
        return RiverAdapter(self.model.clone())
