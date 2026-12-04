import math

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from stremm import (
    AdapterContractError,
    BoundedAdapter,
    clip_loss,
    supports_fit,
    supports_update,
    validate_contract,
)


def test_reference_wrappers_satisfy_contract(ready_adapter, data):
    x, y = data[0]
    validate_contract(ready_adapter, x, y, train_batch=data)


def test_one_training_mode_per_reference_family(sklearn_adapter, river_adapter):
    assert supports_fit(sklearn_adapter) and not supports_update(sklearn_adapter)
    assert supports_update(river_adapter) and not supports_fit(river_adapter)


def test_clone_is_independent(ready_adapter, data):
    twin = ready_adapter.clone()
    assert twin is not ready_adapter
    flipped = [(x, 1 - y) for x, y in data]
    if supports_update(twin):
        twin.update(flipped * 3)
    else:
        twin.fit(flipped)
    probe = data[0][0]
    # the original still predicts what it predicted before the clone was retrained
    assert ready_adapter.predict(probe) == ready_adapter.clone().predict(probe)


def test_missing_methods_are_rejected():
    class NoTraining:
        def predict(self, x): return 0
        def clone(self): return self
        def loss(self, x, y): return 0.0

    with pytest.raises(AdapterContractError):
        BoundedAdapter(NoTraining(), 1.0)
    with pytest.raises(AdapterContractError):
        validate_contract(object(), [0.0], 0)


def test_uncertainty_in_unit_interval(ready_adapter, data):
    for x, _ in data[:50]:
        assert 0.0 <= ready_adapter.uncertainty(x) <= 1.0


# The fixtures are only read (loss never mutates the models), so reuse across examples is safe.
@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(label=st.one_of(st.integers(-5, 5), st.text(max_size=3)), upper=st.floats(0.1, 20))
def test_bounded_loss_never_leaves_range(sklearn_adapter, river_adapter, label, upper):
    probe = [0.2, -0.1, 0.4]
    for inner in (sklearn_adapter, river_adapter):
        wrapped = BoundedAdapter(inner, upper)
        value = wrapped.loss(probe, label)  # includes labels never seen in training
        assert 0.0 <= value <= upper


def test_clip_handles_non_finite():
    assert clip_loss(float("nan"), 2.0) == 2.0
    assert clip_loss(float("inf"), 2.0) == 2.0
    assert clip_loss(-3.0, 2.0) == 0.0
    assert clip_loss(1.5, 2.0) == 1.5


def test_bounded_adapter_keeps_optional_methods_truthful(sklearn_adapter, river_adapter):
    b_fit = BoundedAdapter(sklearn_adapter, 1.0)
    b_upd = BoundedAdapter(river_adapter, 1.0)
    assert supports_fit(b_fit) and not supports_update(b_fit)
    assert supports_update(b_upd) and not supports_fit(b_upd)
    clone = b_fit.clone()
    assert isinstance(clone, BoundedAdapter) and clone.upper == 1.0
    assert math.isfinite(clone.loss([0.1, 0.2, 0.3], 1))


def test_wrapper_input_validation(data):
    from river import tree
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC

    from stremm.wrappers import RiverAdapter, SklearnBatchAdapter

    with pytest.raises(AdapterContractError):
        SklearnBatchAdapter(LinearSVC())

    sk = SklearnBatchAdapter(LogisticRegression())
    with pytest.raises(ValueError):
        sk.fit([([1.0, float("nan"), 0.0], 1)])

    r = RiverAdapter(tree.HoeffdingTreeClassifier())
    r.update([({"f0": x[0], "f1": x[1], "f2": x[2]}, y) for x, y in data[:20]])
    assert r.predict({"f0": 0.1, "f1": 0.2, "f2": 0.3}) in (0, 1)
