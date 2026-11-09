"""Model adapter contract (ADP-1, ADP-2).

Required: ``predict(x)``, ``clone()``, ``loss(x, y)`` and at least one of
``update(batch)`` (incremental) or ``fit(buffer)`` (full retrain).
Optional: ``uncertainty(x)`` returning a value in [0, 1], and ``fresh()`` returning an
untrained model with the same configuration. ``fresh`` lets the runtime start a candidate from
scratch (``candidate_init="fresh"``), which an incremental learner such as a Hoeffding tree
needs when a drift makes its old structure wrong.

``BoundedAdapter`` enforces the bounded per-item loss in [0, R] that the promotion test
needs. Unbounded losses such as cross-entropy are clipped at R.
"""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable


class AdapterContractError(TypeError):
    """Raised when an object does not satisfy the adapter contract."""


@runtime_checkable
class ModelAdapter(Protocol):
    def predict(self, x: Any) -> Any: ...

    def clone(self) -> ModelAdapter: ...

    def loss(self, x: Any, y: Any) -> float: ...


def supports_update(adapter: Any) -> bool:
    return callable(getattr(adapter, "update", None))


def supports_fit(adapter: Any) -> bool:
    return callable(getattr(adapter, "fit", None))


def supports_uncertainty(adapter: Any) -> bool:
    return callable(getattr(adapter, "uncertainty", None))


def supports_fresh(adapter: Any) -> bool:
    return callable(getattr(adapter, "fresh", None))


def clip_loss(value: float, upper: float) -> float:
    """Clip a loss to [0, upper]. Non-finite values map to ``upper`` (the worst case)."""
    v = float(value)
    if not math.isfinite(v):
        return float(upper)
    return min(max(v, 0.0), float(upper))


class BoundedAdapter:
    """Wrap an adapter so that ``loss`` always lies in [0, upper]."""

    def __init__(self, inner: ModelAdapter, upper: float) -> None:
        if not (math.isfinite(upper) and upper > 0):
            raise ValueError("upper must be a positive finite number")
        if not isinstance(inner, ModelAdapter):
            raise AdapterContractError("inner must implement predict, clone, and loss")
        if not (supports_update(inner) or supports_fit(inner)):
            raise AdapterContractError("inner must implement update(batch) or fit(buffer)")
        self.inner = inner
        self.upper = float(upper)

    def predict(self, x: Any) -> Any:
        return self.inner.predict(x)

    def clone(self) -> BoundedAdapter:
        return BoundedAdapter(self.inner.clone(), self.upper)

    def loss(self, x: Any, y: Any) -> float:
        return clip_loss(self.inner.loss(x, y), self.upper)

    def __getattr__(self, name: str) -> Any:
        # Delegate only the optional methods, so hasattr() stays truthful.
        if name in ("update", "fit", "uncertainty"):
            return getattr(self.__dict__["inner"], name)
        if name == "fresh":
            inner_fresh = self.__dict__["inner"].fresh  # AttributeError if absent
            upper = self.__dict__["upper"]
            return lambda: BoundedAdapter(inner_fresh(), upper)
        raise AttributeError(name)


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(a == b)
    except (ValueError, TypeError):
        return False


def validate_contract(adapter: Any, x: Any, y: Any, train_batch: Any = None) -> None:
    """Check a *ready* (trained) adapter against the contract on one labelled example.

    ``train_batch`` is the data used for the clone-independence check; it defaults to the
    single example, which suffices for incremental models but not for every batch learner.
    """
    if not isinstance(adapter, ModelAdapter):
        raise AdapterContractError("adapter must implement predict, clone, and loss")
    if not (supports_update(adapter) or supports_fit(adapter)):
        raise AdapterContractError("adapter must implement update(batch) or fit(buffer)")

    before = adapter.predict(x)
    twin = adapter.clone()
    if twin is adapter:
        raise AdapterContractError("clone() must return a new object")
    if type(twin) is not type(adapter):
        raise AdapterContractError("clone() must return the same adapter type")
    if not _same(twin.predict(x), before):
        raise AdapterContractError("clone() must reproduce the original predictions")

    value = adapter.loss(x, y)
    try:
        float(value)
    except (TypeError, ValueError) as exc:
        raise AdapterContractError("loss() must return a number") from exc

    if supports_fresh(adapter):
        blank = adapter.fresh()
        if blank is adapter or type(blank) is not type(adapter):
            raise AdapterContractError("fresh() must return a new adapter of the same type")

    if supports_uncertainty(adapter):
        u = float(adapter.uncertainty(x))
        if not (0.0 <= u <= 1.0):
            raise AdapterContractError("uncertainty() must lie in [0, 1]")

    # Clone independence: training the clone must not change the original.
    batch = train_batch if train_batch is not None else [(x, y)]
    if supports_update(twin):
        twin.update(batch)
    elif supports_fit(twin):
        twin.fit(batch)
    if not _same(adapter.predict(x), before):
        raise AdapterContractError("training a clone must not change the original")
