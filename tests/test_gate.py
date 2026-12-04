import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from stremm import Config, Gate, Item, NoveltyReference, sea_stream
from stremm.gate import LossMonitor
from stremm.wrappers import SklearnBatchAdapter


class NoUncertainty:
    def loss(self, x, y):
        return 0.0


@pytest.fixture(scope="module")
def reference():
    train = list(sea_stream(2000, [(0, 8.0)], seed=1))
    return NoveltyReference(q=0.95).fit([x for x, _ in train])


@pytest.fixture(scope="module")
def model():
    train = list(sea_stream(2000, [(0, 8.0)], seed=1))
    m = SklearnBatchAdapter(LogisticRegression(max_iter=300))
    m.fit(train)
    return m


def windows(stream, size=100):
    for w in range(0, len(stream), size):
        yield [Item(id=w + i, x=x, y=y) for i, (x, y) in enumerate(stream[w:w + size])]


def far_window(n=100):
    return [Item(id=i, x=[100.0, 100.0, 100.0], y=None) for i in range(n)]


def near_window(reference, n=100):
    centre = reference.centres[0].tolist()
    return [Item(id=i, x=centre, y=None) for i in range(n)]


def test_signals_lie_in_unit_interval_and_stationary_stream_is_quiet(reference, model):
    cfg = Config(loss_bound=3.0)
    gate = Gate(cfg, reference, n_features=3)  # no seed: the loss baseline warms up
    stream = list(sea_stream(4000, [(0, 8.0)], seed=2))
    scores = [gate.score(w, model) for w in windows(stream)]
    for s in scores:
        assert 0.0 <= s.D <= 1.0 and 0.0 <= s.N <= 1.0 and 0.0 <= s.U <= 1.0
        assert 0.0 <= s.S <= 1.0
    assert not any(s.triggered for s in scores)
    warm = cfg.loss_warmup_windows
    assert [s.loss_status for s in scores[:warm]] == ["warming"] * warm
    assert all(s.loss_status == "ok" and s.mode == "label-based" for s in scores[warm:])
    assert all(s.D_loss == 0.0 or s.D_loss < 0.5 for s in scores[warm:])


def seeded_gate(cfg, reference, model):
    gate = Gate(cfg, reference, n_features=3)
    gate.seed_loss_baseline([model.loss(x, y) for x, y in sea_stream(1000, [(0, 8.0)], seed=7)])
    return gate


def test_sustained_loss_signal_triggers_after_a_concept_drift(reference, model):
    """D_loss accumulates over windows, stays high, and meets the default k = 3, tau = 0.5."""
    cfg = Config(loss_bound=3.0)  # default weights, tau, k
    gate = seeded_gate(cfg, reference, model)
    stream = list(sea_stream(6000, [(0, 8.0), (3000, 4.0)], seed=2))  # drift at window 30
    scores = [gate.score(w, model) for w in windows(stream)]
    triggered = [i for i, s in enumerate(scores) if s.triggered]
    assert triggered and 30 <= triggered[0] <= 45  # detected within 15 windows of the drift
    d_loss = [s.D_loss for s in scores[triggered[0]:]]
    assert min(d_loss[:5]) == 1.0  # it stays saturated: one spike would not meet k = 3
    assert all(s.D_loss < 0.5 for s in scores[:30])  # quiet before the drift


def test_stationary_streams_do_not_trigger_with_default_settings(reference, model):
    cfg = Config(loss_bound=3.0)
    for seed in range(8):
        gate = seeded_gate(cfg, reference, model)
        stream = list(sea_stream(6000, [(0, 8.0)], seed=100 + seed))
        assert not any(gate.score(w, model).triggered for w in windows(stream))


def test_small_drift_is_not_detected(reference, model):
    """Known limit: a 1-point accuracy-scale change (theta 8 to 7) is below the signal's power."""
    cfg = Config(loss_bound=3.0)
    gate = seeded_gate(cfg, reference, model)
    stream = list(sea_stream(6000, [(0, 8.0), (3000, 7.0)], seed=2))
    assert not any(gate.score(w, model).triggered for w in windows(stream))


def test_loss_monitor_arithmetic_matches_the_definition():
    cfg = Config(loss_bound=1.0, loss_cusum_k=1.0, loss_cusum_h=5.0, loss_min_labelled=4)
    mon = LossMonitor(cfg)
    mon.seed([0.0, 1.0] * 50)  # mean 0.5, std about 0.5025
    window = [1.0] * 25  # excess 0.5 over the baseline mean
    d, z, status = mon.update(window)
    se = mon.std / 5.0
    assert status == "ok" and z == pytest.approx(0.5 / se)
    assert mon.cusum == pytest.approx(z - 1.0)
    assert d == pytest.approx(min(mon.cusum / 5.0, 1.0))
    mon.update([0.0] * 25)  # below the baseline: evidence drains but never goes negative
    mon.update([0.0] * 25)
    assert mon.cusum == 0.0
    assert mon.update([1.0])[2] == "no-labels"  # too few labelled items: no update
    with pytest.raises(ValueError):
        mon.seed([0.3])


def test_loss_monitor_warms_up_when_not_seeded():
    cfg = Config(loss_warmup_windows=3, loss_min_labelled=2)
    mon = LossMonitor(cfg)
    statuses = [mon.update([0.2, 0.4, 0.3])[2] for _ in range(4)]
    assert statuses == ["warming", "warming", "warming", "ok"]
    assert mon.ready and mon.mean == pytest.approx(0.3)


def test_persistence_needs_k_consecutive_windows(reference):
    cfg = Config(weights=(0.0, 0.0, 1.0), tau=0.5, k=3)
    gate = Gate(cfg, reference, n_features=3, use_loss=False)
    m = NoUncertainty()
    flags = [gate.score(far_window(), m).triggered for _ in range(2)]
    assert flags == [False, False]
    assert gate.score(far_window(), m).triggered  # third qualifying window
    # a quiet window resets the counter
    gate.reset()
    gate.score(far_window(), m)
    quiet = gate.score(near_window(reference), m)
    assert quiet.counter == 0 and not quiet.triggered
    assert gate.score(far_window(), m).counter == 1


def test_weights_are_renormalised_when_the_model_has_no_uncertainty(reference):
    gate = Gate(Config(), reference, n_features=3, use_loss=False)
    s = gate.score(far_window(), NoUncertainty())
    assert s.U is None and s.weights_used[1] == 0.0
    assert sum(s.weights_used) == pytest.approx(1.0)
    assert s.weights_used[0] == pytest.approx(0.4 / 0.7)
    assert s.S == pytest.approx(s.weights_used[2] * s.N + s.weights_used[0] * s.D)


def test_label_free_mode_is_reported_and_needs_no_labels(reference, model):
    gate = Gate(Config(), reference, n_features=3)
    unlabelled = [Item(id=i, x=x, y=None) for i, (x, _) in
                  enumerate(sea_stream(100, [(0, 8.0)], seed=3))]
    s = gate.score(unlabelled, model)
    assert s.mode == "label-free"
    assert np.isfinite(s.S)


def test_novelty_fraction_is_about_one_minus_q_on_reference_like_data(reference):
    fresh = [x for x, _ in sea_stream(3000, [(0, 8.0)], seed=9)]
    assert reference.fraction_novel(fresh) == pytest.approx(0.05, abs=0.03)
    assert reference.fraction_novel([[100.0, 100.0, 100.0]] * 10) == 1.0


def test_baseline_follows_the_champion(reference, model):
    """After the champion changes, the old baseline would read the new model as drifting."""
    cfg = Config(loss_bound=3.0)
    weak = SklearnBatchAdapter(LogisticRegression(max_iter=300, C=1e-4))
    weak.fit(list(sea_stream(2000, [(0, 8.0)], seed=1)))
    ws = list(windows(list(sea_stream(4000, [(0, 8.0)], seed=2))))
    hold = list(sea_stream(1000, [(0, 8.0)], seed=7))

    stale = seeded_gate(cfg, reference, model)  # baseline of the strong model
    stale_d = [stale.score(w, weak).D_loss for w in ws[:15]]
    assert max(stale_d) == 1.0  # the weaker champion looks like drift against that baseline

    fresh = seeded_gate(cfg, reference, model)
    fresh.on_model_change([weak.loss(x, y) for x, y in hold])
    assert fresh.score(ws[0], weak).counter == 0
    assert max(fresh.score(w, weak).D_loss for w in ws[:15]) < 0.5


def test_gate_and_novelty_edge_cases(reference):
    # weights=(0, 1, 0) without an uncertainty method must not ZeroDivisionError
    gate = Gate(Config(weights=(0.0, 1.0, 0.0)), reference, n_features=3, use_loss=False)
    s = gate.score(far_window(5), NoUncertainty())
    assert s.S == 0.0 and s.weights_used == (0.0, 0.0, 0.0)

    # non-finite uncertainty is ignored/clamped cleanly instead of poisoning S with NaN
    class WeirdUncertainty:
        def loss(self, x, y): return 0.0
        def uncertainty(self, x): return float("nan")

    gate2 = Gate(Config(), reference, n_features=3, use_loss=False)
    s2 = gate2.score(far_window(5), WeirdUncertainty())
    assert np.isfinite(s2.S) and s2.U is None

    # feature dimension mismatch, empty window, and invalid n_features are rejected
    with pytest.raises(ValueError):
        Gate(Config(), reference, n_features=0)
    with pytest.raises(ValueError):
        gate2.score([], NoUncertainty())
    with pytest.raises(ValueError):
        gate2.score([Item(id=0, x=[1.0, 2.0])], NoUncertainty())

    # NoveltyReference validation and empty fraction_novel
    assert reference.fraction_novel([]) == 0.0
    with pytest.raises(ValueError):
        NoveltyReference(n_clusters=0)
    with pytest.raises(ValueError):
        NoveltyReference().fit([])
    with pytest.raises(ValueError):
        reference.fraction_novel([[1.0, 2.0]])

    # LossMonitor handles zero variance baseline even with floor=0
    mon = LossMonitor(Config(loss_std_floor_fraction=0.0, loss_min_labelled=2))
    mon.seed([0.5, 0.5, 0.5])
    d, z, status = mon.update([0.5, 0.5])
    assert status == "ok" and z == 0.0 and d == 0.0
    with pytest.raises(ValueError):
        mon.seed([0.5, float("nan")])
