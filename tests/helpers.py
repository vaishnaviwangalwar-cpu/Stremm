"""Shared builders for runtime tests."""

import time

from river import tree
from sklearn.linear_model import LogisticRegression

from stremm import (
    BoundedAdapter,
    Config,
    Gate,
    IdentityEncoder,
    Item,
    NoveltyReference,
    Registry,
    Runtime,
    ServedModel,
    ServingPointer,
    sea_stream,
)
from stremm.wrappers import RiverAdapter, SklearnBatchAdapter

DRIFT_AT = 3000


def build_slow(seconds=1.0, **overrides):
    """Runtime around a champion whose training sleeps, for deterministic job-phase tests."""
    from stremm.testing import SlowAdapter

    params = dict(window_size=100, weights=(0.0, 0.0, 1.0), tau=0.5, k=1, min_train_items=100,
                  validation_size=50, buffer_cap=500, delta=0.1)
    params.update(overrides)
    cfg = Config(**params)
    model = BoundedAdapter(SlowAdapter(seconds=seconds), cfg.loss_bound)
    train = list(sea_stream(500, [(0, 8.0)], seed=1))
    reference = NoveltyReference().fit([x for x, _ in train])
    registry = Registry()
    pointer = ServingPointer(ServedModel("v1", model, IdentityEncoder()))
    runtime = Runtime(pointer, registry, cfg, Gate(cfg, reference, 3, use_loss=False))
    return runtime, pointer, registry, train


def force_trigger(runtime, pointer, train, n_before=300):
    """Feed labelled items, then start a job directly (white-box)."""
    from stremm import GateScore

    for i, (x, y) in enumerate(train[:n_before]):
        runtime.feed(Item(id=i, x=x, y=None))
        runtime.attach_label(i, y)
    score = GateScore(D=0, U=None, N=1, S=1, counter=1, triggered=True, mode="label-free",
                      weights_used=(0, 0, 1))
    runtime._maybe_start_job(score, pointer.current())
    assert runtime.job_active
    return n_before



def frozen_clock():
    """A clock that never advances.

    The runtime discards a trained candidate when validation labels take longer than A_max of
    wall-clock time to arrive (floor 1 s). On a slow or shared machine that happens by chance,
    so tests that expect a promotion must not depend on real time. Tests of the A_max rule
    itself pass their own clock.
    """
    return 0.0


def build(kind="sklearn", clock=None, **overrides):
    """Champion trained on SEA concept theta=8, gate watching the loss for a drift."""
    params = dict(window_size=100, loss_bound=1.5, buffer_cap=800, min_train_items=200,
                  validation_size=1000, delta=0.1, replay_size=100)
    params.update(overrides)
    cfg = Config(**params)
    train = list(sea_stream(2000, [(0, 8.0)], seed=1))
    if kind == "sklearn":
        model = SklearnBatchAdapter(LogisticRegression(max_iter=300))
        model.fit(train)
    else:
        model = RiverAdapter(tree.HoeffdingTreeClassifier())
        model.update(train)
    model = BoundedAdapter(model, cfg.loss_bound)
    reference = NoveltyReference(q=cfg.q).fit([x for x, _ in train])
    registry = Registry(config_hash=cfg.hash(), seed=cfg.seed)
    pointer = ServingPointer(ServedModel("v1", model, IdentityEncoder()))
    gate = Gate(cfg, reference, n_features=3)  # default weights, tau, k; loss baseline seeded
    holdout = list(sea_stream(1000, [(0, 8.0)], seed=7))
    gate.seed_loss_baseline([model.loss(x, y) for x, y in holdout])
    runtime = Runtime(pointer, registry, cfg, gate, clock=clock or frozen_clock)
    return runtime, pointer, registry, model


def drive(runtime, n, thetas, seed=2, start=0, pace=True):
    """Feed ``n`` labelled SEA items; labels arrive right after each item.

    With ``pace`` the stream waits while the worker trains, which models a stream slower than
    training (replay throughput above the arrival rate). Without it, the stream outruns the
    worker and whether replay converges depends on machine speed.
    """
    for i, (x, y) in enumerate(sea_stream(n, thetas, seed=seed), start=start):
        while pace and runtime.training_in_flight:
            runtime.poll()
            time.sleep(0.001)
        runtime.feed(Item(id=i, x=x, y=None))
        runtime.attach_label(i, y)


DRIFT = [(0, 8.0), (DRIFT_AT, 4.0)]


def build_stub(champion_label=1, **overrides):
    """Runtime around always-predict-a-label models; the gate never triggers (no worker)."""
    from stremm.testing import LabelAdapter

    params = dict(window_size=100, loss_bound=1.0, delta=0.1, tau=2.0, k=1, validation_size=100,
                  rollback_window=100, weights=(0.0, 0.0, 1.0))
    params.update(overrides)
    cfg = Config(**params)
    model = BoundedAdapter(LabelAdapter(champion_label), cfg.loss_bound)
    train = list(sea_stream(300, [(0, 8.0)], seed=1))
    reference = NoveltyReference().fit([x for x, _ in train])
    registry = Registry()
    pointer = ServingPointer(ServedModel("v1", model, IdentityEncoder()))
    runtime = Runtime(pointer, registry, cfg, Gate(cfg, reference, 3, use_loss=False))
    return runtime, pointer, registry


def promote_stub(runtime, pointer, candidate_label, version="shadow-1"):
    """Apply a promotion directly (white-box), as the validator would after a passing test."""
    from concurrent.futures import Future

    from stremm import ValidationResult
    from stremm.runtime import Job
    from stremm.testing import LabelAdapter

    candidate = BoundedAdapter(LabelAdapter(candidate_label), runtime.cfg.loss_bound)
    job = Job(version, pointer.current().version, candidate, [], [], Future(), 0)
    result = ValidationResult(1, 100, 0.06, 0.5, 0.1, 0.1, True)
    runtime._apply_promotion(job, result, {}, pointer.current(), [])
    return candidate


def feed_labelled(runtime, n, start, y=1):
    for i in range(start, start + n):
        runtime.feed(Item(id=i, x=[1.0, 2.0, 3.0], y=None))
        runtime.attach_label(i, y)
