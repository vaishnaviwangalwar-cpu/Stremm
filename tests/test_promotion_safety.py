import pytest

from stremm import Config, Item, Predictor, ValidationSetError, Validator
from stremm.testing import LabelAdapter

from .helpers import (
    DRIFT,
    build,
    build_slow,
    build_stub,
    drive,
    feed_labelled,
    force_trigger,
    promote_stub,
)


@pytest.fixture
def made():
    created = []

    def factory(*args, **kwargs):
        parts = build(*args, **kwargs)
        created.append(parts[0])
        return parts

    yield factory
    for rt in created:
        rt.shutdown()


# --- rollback check: the statistic --------------------------------------------------------
class ByItem:
    def __init__(self, losses):
        self.losses = losses

    def loss(self, x, y):
        return self.losses[x]


def monitored(n):
    return [Item(id=i, x=i, y=0) for i in range(n)]


def test_rollback_check_matches_the_definition():
    cfg = Config(delta=0.2, loss_bound=1.0)
    n = 400
    items = monitored(n)
    prev = ByItem({i: 0.2 for i in range(n)})
    much_worse = ByItem({i: 0.9 for i in range(n)})   # mean(prev - current) = -0.7
    slightly_worse = ByItem({i: 0.25 for i in range(n)})
    better = ByItem({i: 0.1 for i in range(n)})

    v = Validator(cfg)
    r1 = v.evaluate_rollback(prev, much_worse, items)
    assert r1.mean_difference == pytest.approx(-0.7) and r1.revert
    r2 = v.evaluate_rollback(prev, slightly_worse, items)
    assert r2.mean_difference == pytest.approx(-0.05) and not r2.revert  # inside the radius
    assert not v.evaluate_rollback(prev, better, items).revert
    # each check is one more decision of the repeated-decision allocation
    assert (r1.decision_index, r2.decision_index) == (1, 2) and r2.delta_j < r1.delta_j
    assert r2.radius > r1.radius
    with pytest.raises(ValidationSetError):
        v.evaluate_rollback(prev, better, [])


# --- warm-up and the swap -------------------------------------------------------------------
def test_candidate_is_warmed_on_predictor_inputs_before_the_swap():
    rt, pointer, registry = build_stub()
    seen = []

    class Recording(LabelAdapter):
        def predict(self, x):
            seen.append(x)
            return self.label

    predictor = Predictor(pointer)
    rt.predictor = predictor
    for i in range(10):
        predictor.predict([float(i), 0.0, 0.0])
    report = rt._warm_up(Recording(1))
    assert report["warmup_inputs"] == 10 and len(seen) == 10
    assert seen[0] == [0.0, 0.0, 0.0] and seen[-1] == [9.0, 0.0, 0.0]


def test_warm_up_falls_back_to_recent_stream_items():
    rt, pointer, registry = build_stub(warmup_requests=7)
    feed_labelled(rt, 30, 0)
    report = rt._warm_up(LabelAdapter(1))
    assert report["warmup_inputs"] == 7


def test_promotion_records_warmup_swap_and_retains_the_previous_champion():
    rt, pointer, registry = build_stub(rollback_window=0)
    feed_labelled(rt, 30, 0)
    promote_stub(rt, pointer, candidate_label=1)
    assert pointer.current().version == "shadow-1" and pointer.swaps == 1
    assert rt.status()["retained_version"] == "v1"
    p = next(registry.events("promotion"))["payload"]
    assert p["warmup_inputs"] > 0 and p["warmup_ms"] >= 0 and p["swap_ms"] >= 0
    assert p["monitor_window"] == 0 and not rt.status()["monitoring"]


# --- rollback monitoring ----------------------------------------------------------------------
def test_a_promoted_model_that_is_clearly_worse_is_rolled_back():
    rt, pointer, registry = build_stub(champion_label=1)
    feed_labelled(rt, 60, 0)  # items before the swap
    promote_stub(rt, pointer, candidate_label=0)  # the promoted model gets every item wrong
    assert rt.status()["monitoring"]
    for i in range(60):  # late labels for pre-swap items must not count
        rt.attach_label(i, 1) if rt.ingestion.get(i).y is None else None
    assert pointer.current().version == "shadow-1"
    feed_labelled(rt, 99, 1000)
    assert pointer.current().version == "shadow-1"  # 99 of 100 monitoring items so far
    feed_labelled(rt, 1, 2000)
    assert pointer.current().version == "v1"  # reverted

    assert rt.stats["rollbacks"] == 1 and rt.budget.failures == 1
    rb = next(registry.events("rollback"))
    assert rb["payload"]["reason"] == "monitor" and rb["payload"]["from"] == "shadow-1"
    assert rb["payload"]["to"] == "v1"
    assert rb["payload"]["mean_difference"] < -rb["payload"]["radius"]
    check = [e["payload"] for e in registry.events("validation")
             if e["payload"].get("kind") == "rollback_check"]
    assert len(check) == 1 and check[0]["revert"] is True and check[0]["n"] == 100
    assert not rt.status()["monitoring"] and rt.status()["retained_version"] is None
    assert rt.gate._loss.ready  # re-baselined on the restored champion's losses


def test_a_promoted_model_that_holds_up_is_kept():
    rt, pointer, registry = build_stub(champion_label=0)
    feed_labelled(rt, 30, 0)
    promote_stub(rt, pointer, candidate_label=1)  # better: every monitored item has y = 1
    feed_labelled(rt, 100, 1000)
    assert pointer.current().version == "shadow-1" and rt.stats["rollbacks"] == 0
    check = [e["payload"] for e in registry.events("validation")
             if e["payload"].get("kind") == "rollback_check"]
    assert len(check) == 1 and check[0]["revert"] is False and check[0]["mean_difference"] > 0
    assert rt.status()["retained_version"] == "v1"  # still available to an operator
    assert not rt.status()["monitoring"]


def test_no_new_job_starts_while_the_swap_is_monitored(made):
    rt, pointer, registry, _ = made("sklearn")
    drive(rt, 9000, DRIFT)  # promotion, then a 1,000-item monitoring window
    rt.wait_idle()
    promo = next(registry.events("promotion"))
    assert promo["payload"]["warmup_inputs"] > 0
    triggers = [e for e in registry.events("trigger")]
    assert len(triggers) == 1  # the gate was suppressed during monitoring and quiet afterwards
    assert any(e["payload"].get("kind") == "rollback_check" for e in registry.events("validation"))


# --- operator controls -------------------------------------------------------------------------
def test_frozen_runtime_starts_no_job_and_resumes_when_unfrozen(made):
    rt, pointer, registry, _ = made("sklearn")
    rt.set_frozen(True)
    drive(rt, 6000, DRIFT)
    rt.wait_idle()
    assert rt.stats["triggers"] == 0 and pointer.swaps == 0
    assert [e["payload"]["action"] for e in registry.events("control_action")] == ["freeze"]
    rt.set_frozen(False)
    drive(rt, 6000, [(0, 4.0)], start=6000, seed=3)  # the drifted regime continues
    rt.wait_idle()
    assert rt.stats["triggers"] >= 1


def test_freezing_during_a_job_blocks_its_promotion(made):
    rt, pointer, registry, _ = made("sklearn")
    from .helpers import Item, sea_stream

    for i, (x, y) in enumerate(sea_stream(9000, DRIFT, seed=2)):
        rt.feed(Item(id=i, x=x, y=None))
        rt.attach_label(i, y)
        if rt.job_active:
            rt.set_frozen(True)
            break
    for j, (x, y) in enumerate(sea_stream(2500, [(0, 4.0)], seed=4), start=i + 1):
        while rt.training_in_flight:
            rt.poll()
        rt.feed(Item(id=j, x=x, y=None))
        rt.attach_label(j, y)
    rt.wait_idle()
    (event,) = list(registry.events("candidate_discarded"))
    assert event["payload"]["reason"] == "frozen" and pointer.current().version == "v1"


def test_force_rollback_reverts_and_records(made):
    rt, pointer, registry, _ = made("sklearn", rollback_window=0)
    drive(rt, 6000, DRIFT)
    rt.wait_idle()
    assert pointer.current().version == "shadow-1"
    rt.force_rollback()
    assert pointer.current().version == "v1" and rt.stats["rollbacks"] == 1
    assert next(registry.events("rollback"))["payload"]["reason"] == "operator"
    assert "force_rollback" in [e["payload"]["action"] for e in registry.events("control_action")]
    with pytest.raises(RuntimeError):
        rt.force_rollback()  # nothing retained any more


def test_force_rollback_without_a_retained_model_is_refused():
    rt, pointer, registry = build_stub()
    with pytest.raises(RuntimeError):
        rt.force_rollback()
    assert pointer.current().version == "v1"
    assert registry.count("control_action") == 0


def test_force_rollback_discards_stale_pending_approval():
    rt, pointer, registry = build_stub(champion_label=1, rollback_window=0, require_approval=True)
    feed_labelled(rt, 30, 0)
    promote_stub(rt, pointer, candidate_label=1, version="shadow-1")
    assert pointer.current().version == "shadow-1"
    # simulate a second candidate waiting for approval on top of shadow-1
    from concurrent.futures import Future

    from stremm import BoundedAdapter, ValidationResult
    from stremm.runtime import Job, Pending

    cand2 = BoundedAdapter(LabelAdapter(0), rt.cfg.loss_bound)
    job2 = Job("shadow-2", "shadow-1", cand2, [], [], Future(), 0, phase="pending_approval")
    rt._job = job2
    rt._pending = Pending(job2, ValidationResult(2, 100, 0.05, 0.5, 0.1, 0.1, True), {}, [])
    rt.force_rollback()
    assert pointer.current().version == "v1"
    assert rt.pending_approval is None and not rt.job_active
    discarded = [e["payload"]["reason"] for e in registry.events("candidate_discarded")]
    assert "champion_changed" in discarded


def test_stale_in_flight_job_is_discarded_when_champion_changes():
    rt, pointer, registry, train = build_slow(seconds=0.3, rollback_window=0)
    try:
        promote_stub(rt, pointer, candidate_label=1, version="v2")
        start = force_trigger(rt, pointer, train)
        rt.force_rollback()  # champion reverts from v2 to v1 while job is in flight
        assert pointer.current().version == "v1"
        for i, (x, y) in enumerate(train[start:start + 60], start=start):
            rt.feed(Item(id=i, x=x, y=None))
            rt.attach_label(i, y)
        rt.wait_idle(timeout=60)
        assert pointer.current().version == "v1"
        discarded = [e["payload"]["reason"] for e in registry.events("candidate_discarded")]
        assert "champion_changed" in discarded
    finally:
        rt.shutdown()


def test_approval_gate_holds_a_validated_candidate_until_an_operator_decides(made):
    rt, pointer, registry, _ = made("sklearn", require_approval=True, rollback_window=0)
    drive(rt, 6000, DRIFT)
    rt.wait_idle()
    pending = rt.pending_approval
    assert pending and pending["promote"] is True and pointer.current().version == "v1"
    assert rt.status()["job_phase"] == "pending_approval"
    rt.set_frozen(True)
    with pytest.raises(RuntimeError):
        rt.approve()  # frozen: refuse
    rt.set_frozen(False)
    rt.approve()
    assert pointer.current().version == "shadow-1" and rt.pending_approval is None
    actions = [e["payload"]["action"] for e in registry.events("control_action")]
    assert "approval_requested" in actions and "approve" in actions
    with pytest.raises(RuntimeError):
        rt.approve()


def test_rejecting_a_pending_candidate_keeps_the_champion_and_backs_off(made):
    rt, pointer, registry, _ = made("sklearn", require_approval=True)
    drive(rt, 6000, DRIFT)
    rt.wait_idle()
    rt.reject_pending()
    assert pointer.current().version == "v1" and rt.budget.failures == 1
    event = next(registry.events("rejection"))
    assert event["payload"]["reason"] == "operator"
    assert not rt.job_active and rt.pending_approval is None


def test_slow_job_runtime_status_reports_phases():
    rt, pointer, registry, train = build_slow(seconds=0.5)
    try:
        assert rt.status()["job_phase"] is None
        force_trigger(rt, pointer, train)
        assert rt.status()["job_phase"] in ("train", "replay", "wait_v")
        rt.wait_idle(timeout=60)
        assert rt.status()["job_phase"] is None
    finally:
        rt.shutdown()
