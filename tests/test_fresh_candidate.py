import pytest
from river import tree
from sklearn.linear_model import LogisticRegression

from stremm import (
    AdapterContractError,
    BoundedAdapter,
    Config,
    Item,
    supports_fresh,
    validate_contract,
)
from stremm.evaluation.systems import BASE, STREMM_SPECS
from stremm.testing import FreshableSlowAdapter, LabelAdapter
from stremm.wrappers import RiverAdapter, SklearnBatchAdapter

from .helpers import build_slow, force_trigger


def test_reference_wrappers_can_build_fresh_models(sklearn_adapter, river_adapter):
    for adapter in (sklearn_adapter, river_adapter):
        assert supports_fresh(adapter)
        blank = adapter.fresh()
        assert blank is not adapter and type(blank) is type(adapter)
    assert not hasattr(sklearn_adapter.fresh().estimator, "classes_")  # unfitted
    assert river_adapter.fresh()._proba([0.0, 0.0, 0.0]) == {}  # a new tree knows no classes


def test_fresh_river_model_shares_no_state_with_the_original(river_adapter, data):
    blank = river_adapter.fresh()
    probe = data[0][0]
    before = river_adapter.predict(probe)
    blank.update([(x, 1 - y) for x, y in data])  # train the blank on flipped labels
    assert river_adapter.predict(probe) == before
    assert river_adapter.model is not blank.model


def test_bounded_adapter_delegates_fresh_and_keeps_the_bound(river_adapter, sklearn_adapter):
    wrapped = BoundedAdapter(river_adapter, 2.5)
    blank = wrapped.fresh()
    assert isinstance(blank, BoundedAdapter) and blank.upper == 2.5
    assert blank is not wrapped and blank.inner is not wrapped.inner
    assert supports_fresh(BoundedAdapter(sklearn_adapter, 1.0))
    assert not supports_fresh(BoundedAdapter(LabelAdapter(1), 1.0))


def test_contract_checks_fresh_when_present(data):
    ok = RiverAdapter(tree.HoeffdingTreeClassifier())
    ok.update(data)
    validate_contract(ok, *data[0], train_batch=data)

    class BadFresh(RiverAdapter):
        def fresh(self):
            return self  # must be a new object

    bad = BadFresh(tree.HoeffdingTreeClassifier())
    bad.update(data)
    with pytest.raises(AdapterContractError):
        validate_contract(bad, *data[0], train_batch=data)


def test_sklearn_fresh_is_independent_of_the_fitted_original(data):
    a = SklearnBatchAdapter(LogisticRegression(max_iter=200))
    a.fit(data)
    probe = data[0][0]
    before = a.predict(probe)
    blank = a.fresh()
    blank.fit([(x, 1 - y) for x, y in data])  # trained on flipped labels
    assert blank.estimator is not a.estimator
    assert a.predict(probe) == before and hasattr(a.estimator, "classes_")


def test_candidate_init_is_validated():
    assert Config().candidate_init == "clone"
    assert Config(candidate_init="fresh").candidate_init == "fresh"
    with pytest.raises(ValueError):
        Config(candidate_init="warm")


def _run_job(rt, pointer, train):
    start = force_trigger(rt, pointer, train)
    for i, (x, y) in enumerate(train[start:start + 60], start=start):
        rt.feed(Item(id=i, x=x, y=None))
        rt.attach_label(i, y)
    rt.wait_idle(timeout=60)


def test_runtime_trains_the_candidate_from_scratch_when_asked():
    rt, pointer, registry, train = build_slow(seconds=0.2, candidate_init="fresh")
    try:
        champion = pointer.current()
        # replace the champion with a freshable model so a fresh candidate can be built
        from stremm import ServedModel

        pointer.swap(ServedModel("v1", BoundedAdapter(FreshableSlowAdapter(0.2), 1.0),
                                 champion.encoder))
        _run_job(rt, pointer, train)
        started = next(registry.events("job_started"))["payload"]
        assert started["candidate_init"] == "fresh"
    finally:
        rt.shutdown()


def test_runtime_falls_back_to_a_clone_and_says_so_when_fresh_is_unsupported():
    rt, pointer, registry, train = build_slow(seconds=0.2, candidate_init="fresh")
    try:
        _run_job(rt, pointer, train)  # the default SlowAdapter has no fresh()
        started = next(registry.events("job_started"))["payload"]
        assert started["candidate_init"] == "clone (fresh unsupported)"
    finally:
        rt.shutdown()


def test_default_runtime_clones_the_champion():
    rt, pointer, registry, train = build_slow(seconds=0.2)
    try:
        _run_job(rt, pointer, train)
        assert next(registry.events("job_started"))["payload"]["candidate_init"] == "clone"
    finally:
        rt.shutdown()


def test_the_fresh_variant_differs_from_the_clone_variant_in_exactly_one_field():
    a, b = STREMM_SPECS["stremm_composite_ht"], STREMM_SPECS["stremm_composite_ht_fresh"]
    fields = [f for f in ("family", "weights", "gate", "use_loss", "k", "test", "delta_replay",
                          "replay_size", "delta_allocation", "cooldown_cap", "candidate_init")
              if getattr(a, f) != getattr(b, f)]
    assert fields == ["candidate_init"] and BASE.candidate_init == "clone"
