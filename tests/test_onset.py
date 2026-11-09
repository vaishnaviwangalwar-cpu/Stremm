import pytest
from sklearn.linear_model import LogisticRegression

from stremm import Config, Gate, Item, NoveltyReference, sea_stream
from stremm.gate import glr_onset
from stremm.wrappers import SklearnBatchAdapter

from .helpers import build, drive


def test_glr_onset_picks_the_real_change_not_an_earlier_excursion():
    # two noisy windows, a quiet stretch, then a real shift to about +4
    hist = [(0, 0.1), (100, -0.2), (200, 1.9), (300, 2.3), (400, 0.2), (500, -0.1),
            (600, 0.0), (700, 4.2), (800, 4.6), (900, 5.1)]
    assert glr_onset(hist) == 700


def test_glr_onset_handles_no_evidence_and_a_shift_from_the_start():
    assert glr_onset([]) is None
    assert glr_onset([(0, -1.0), (100, -0.5)]) is None  # nothing above zero
    assert glr_onset([(0, 3.0), (100, 3.5), (200, 4.0)]) == 0


def test_a_small_earlier_excursion_followed_by_quiet_windows_is_not_included():
    hist = [(0, 0.0), (100, 2.5), (200, 0.1), (300, 0.0), (400, 3.0), (500, 3.2), (600, 3.1)]
    assert glr_onset(hist) == 400  # including the old excursion adds less evidence than it costs
    # a larger earlier spike is evidence the estimator does include; it is not hidden
    assert glr_onset([(0, 0.0), (100, 6.0), (200, 0.1), (300, 0.0), (400, 3.0), (500, 3.2),
                      (600, 3.1)]) == 100


@pytest.fixture(scope="module")
def champion():
    train = list(sea_stream(2000, [(0, 8.0)], seed=1))
    m = SklearnBatchAdapter(LogisticRegression(max_iter=300))
    m.fit(train)
    return m, NoveltyReference().fit([x for x, _ in train])


def test_gate_estimates_the_change_close_to_when_it_happened(champion):
    model, reference = champion
    cfg = Config(loss_bound=3.0)
    gate = Gate(cfg, reference, n_features=3)
    gate.seed_loss_baseline([model.loss(x, y) for x, y in sea_stream(1000, [(0, 8.0)], seed=7)])
    stream = list(sea_stream(6000, [(0, 8.0), (3000, 4.0)], seed=2))
    trigger_onset = None
    for w in range(0, 6000, 100):
        items = [Item(id=w + i, x=x, y=y, seq=w + i) for i, (x, y) in enumerate(stream[w:w + 100])]
        score = gate.score(items, model)
        if score.triggered and trigger_onset is None:
            trigger_onset = score.onset_seq
        if w < 3000:
            assert score.onset_seq is None or score.onset_seq >= 0
    # drift at item 3,000; the estimate is noisy and may lag by a few windows, never lead
    assert trigger_onset is not None and 2900 <= trigger_onset <= 3500


def test_no_onset_is_reported_without_evidence(champion):
    model, reference = champion
    gate = Gate(Config(loss_bound=3.0), reference, n_features=3)
    gate.seed_loss_baseline([model.loss(x, y) for x, y in sea_stream(1000, [(0, 8.0)], seed=7)])
    stream = list(sea_stream(1500, [(0, 8.0)], seed=2))
    for w in range(0, 1500, 100):
        items = [Item(id=w + i, x=x, y=y, seq=w + i) for i, (x, y) in enumerate(stream[w:w + 100])]
        score = gate.score(items, model)
    assert score.onset_seq is None and not score.triggered


def test_model_change_clears_the_onset_history(champion):
    model, reference = champion
    gate = Gate(Config(loss_bound=3.0), reference, n_features=3)
    gate.seed_loss_baseline([model.loss(x, y) for x, y in sea_stream(1000, [(0, 8.0)], seed=7)])
    stream = list(sea_stream(4000, [(0, 8.0), (1000, 4.0)], seed=2))
    for w in range(0, 2000, 100):
        items = [Item(id=w + i, x=x, y=y, seq=w + i) for i, (x, y) in enumerate(stream[w:w + 100])]
        score = gate.score(items, model)
    assert score.onset_seq is not None
    gate.on_model_change([model.loss(x, y) for x, y in sea_stream(500, [(0, 4.0)], seed=9)])
    assert not gate._z_history and gate._onset_seq is None


def test_runtime_trains_on_data_since_the_onset():
    rt, pointer, registry, _ = build("sklearn", training_window="since_onset")
    try:
        drive(rt, 6000, [(0, 8.0), (3000, 4.0)])
        rt.wait_idle()
        started = next(registry.events("job_started"))["payload"]
        assert started["training_window"] == "since_onset"
        assert 2800 <= started["onset_seq"] <= 3500
        assert pointer.current().version == "shadow-1"  # the clean candidate is accepted first
    finally:
        rt.shutdown()


def test_runtime_falls_back_to_the_buffer_when_too_few_items_follow_the_onset():
    rt, pointer, registry, _ = build("sklearn", training_window="since_onset",
                                     min_train_items=790)
    try:
        drive(rt, 6000, [(0, 8.0), (3000, 4.0)])
        rt.wait_idle()
        started = next(registry.events("job_started"))["payload"]
        assert started["training_window"] == "buffer (too few items since onset)"
    finally:
        rt.shutdown()


def test_training_window_is_validated_and_snapshot_respects_since():
    from stremm import Ingestion

    with pytest.raises(ValueError):
        Config(training_window="last_hour")
    ing = Ingestion(10, 100, 50)
    for i in range(30):
        ing.add(Item(id=i, x=[0.0], y=None))
        ing.attach_label(i, 1)
    assert len(ing.snapshot_labelled()) == 30
    assert {i.id for i in ing.snapshot_labelled(since_seq=20)} == set(range(20, 30))
