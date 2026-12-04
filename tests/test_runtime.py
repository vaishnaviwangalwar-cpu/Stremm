import os
import signal
import threading
import time

import pytest

from stremm import (
    Item,
    Predictor,
)

from .helpers import DRIFT, build, build_slow, drive, force_trigger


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


def event_types(registry):
    return [e["type"] for e in registry.events()]


def test_drift_triggers_shadow_training_and_a_validated_promotion(made):
    rt, pointer, registry, original = made("sklearn")
    predictor = Predictor(pointer)
    probe = [1.0, 2.0, 3.0]
    before = original.predict(probe)
    seen, errors, stop = set(), [], threading.Event()

    def serve():  # requests keep flowing for the whole run, including training and the swap
        while not stop.is_set():
            try:
                seen.add(predictor.predict(probe).model_version)
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))
            time.sleep(0.001)  # pace serving so the tight loop does not starve the GIL on CI

    thread = threading.Thread(target=serve)
    thread.start()
    drive(rt, 9000, DRIFT)
    rt.wait_idle()
    deadline = time.monotonic() + 10
    while "shadow-1" not in seen and time.monotonic() < deadline:
        time.sleep(0.01)  # give the serving thread a chance to run after the swap
    stop.set()
    thread.join()

    assert not errors
    assert seen == {"v1", "shadow-1"}  # the pointer changed while serving continued
    assert pointer.current().version == "shadow-1" and pointer.swaps == 1
    assert rt.stats["triggers"] == 1 and rt.stats["promotions"] == 1
    assert original.predict(probe) == before  # the old champion object is unchanged
    assert pointer.current().model is not original

    types = event_types(registry)
    order = [types.index(t) for t in ("trigger", "job_started", "validation", "promotion")]
    assert order == sorted(order)
    promo = next(registry.events("promotion"))["payload"]
    assert promo["promote"] is True and promo["mean_difference"] > promo["radius"]
    assert promo["worker_pid"] != os.getpid()  # trained in a separate process
    assert promo["n"] == 1000 and promo["delta_j"] > 0
    assert registry.count("window_scored") == rt.window_index == 90  # GATE-5


def test_candidate_that_is_not_clearly_better_is_rejected_and_cooldown_applies(made):
    rt, pointer, registry, _ = made("river")
    drive(rt, 9000, DRIFT)
    rt.wait_idle()
    assert rt.stats["rejections"] >= 1 and rt.stats["promotions"] == 0
    assert pointer.current().version == "v1" and pointer.swaps == 0
    rejection = next(registry.events("rejection"))["payload"]
    assert rejection["promote"] is False
    assert rejection["mean_difference"] <= rejection["radius"]
    assert rt.budget.failures >= 1 and rt.budget.suppress_until > 0


def test_stationary_stream_triggers_nothing(made):
    rt, pointer, registry, _ = made("sklearn")
    drive(rt, 6000, [(0, 8.0)])
    rt.wait_idle()
    assert rt.stats["triggers"] == 0 and registry.count("trigger") == 0
    assert pointer.swaps == 0


def feed_during_training(rt, train, start, n):
    for i, (x, y) in enumerate(train[start:start + n], start=start):
        rt.feed(Item(id=i, x=x, y=None))
        rt.attach_label(i, y)


def test_items_arriving_during_training_are_replayed_before_validation():
    rt, pointer, registry, train = build_slow(seconds=1.0)
    try:
        start = force_trigger(rt, pointer, train)
        # while the worker sleeps: 50 labelled items fill V, 150 more go to the delta log
        feed_during_training(rt, train, start, 200)
        rt.wait_idle(timeout=60)
        (event,) = list(registry.events("rejection"))  # identical models: not clearly better
        p = event["payload"]
        assert p["replay_rounds"] == 1 and p["t_replay_s"] >= 0.9 and p["t_train_s"] >= 0.9
        assert p["n"] == 50
        types = [e["type"] for e in registry.events() if e["type"] != "window_scored"]
        assert types == ["trigger", "job_started", "validation", "rejection"]
    finally:
        rt.shutdown()


def test_job_aborts_when_replay_does_not_converge():
    rt, pointer, registry, train = build_slow(seconds=1.0, max_replay_rounds=0)
    try:
        start = force_trigger(rt, pointer, train)
        feed_during_training(rt, train, start, 200)  # the delta log is non-empty at replay time
        rt.wait_idle(timeout=60)
        (event,) = list(registry.events("job_aborted"))
        assert event["payload"]["reason"] == "replay_not_converging"
        assert pointer.current().version == "v1" and rt.budget.failures == 1
        assert not rt.job_active and rt.ingestion.mode == "idle"
    finally:
        rt.shutdown()


def test_candidate_is_discarded_when_labels_do_not_arrive_in_time(made):
    now = {"t": 0.0}
    rt, pointer, registry, _ = made("sklearn", clock=lambda: now["t"], validation_size=100_000)
    drive(rt, 4000, DRIFT)
    deadline = time.monotonic() + 60
    while rt.job_active and rt._job.phase != "wait_v" and time.monotonic() < deadline:
        rt.poll()
        time.sleep(0.01)
    assert rt.job_active  # training done, still waiting for 100,000 validation labels
    now["t"] += 1_000.0  # far beyond A_max
    rt.poll()
    assert not rt.job_active
    (event,) = list(registry.events("candidate_discarded"))
    assert event["payload"]["reason"] == "a_max"
    assert pointer.current().version == "v1" and registry.count("promotion") == 0


def test_a_dead_worker_aborts_the_job_but_serving_continues():
    rt, pointer, registry, train = build_slow(seconds=30.0)
    predictor = Predictor(pointer)
    try:
        force_trigger(rt, pointer, train)
        deadline = time.monotonic() + 20
        while not rt.trainer.worker_pids and time.monotonic() < deadline:
            time.sleep(0.05)
        (pid,) = rt.trainer.worker_pids
        os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        while rt.job_active and time.monotonic() < deadline + 40:
            assert predictor.predict([0.0]).model_version == "v1"  # serving never waits
            rt.poll()
            time.sleep(0.02)
        assert not rt.job_active
        (event,) = list(registry.events("job_aborted"))
        assert event["payload"]["reason"] == "worker_failed"
        assert pointer.current().version == "v1" and rt.budget.failures == 1
    finally:
        rt.shutdown()
