import pytest

from stremm import BudgetController, Config, Ingestion, Item, ReplayReservoir


def make(window=10, buffer_cap=100, delta_cap=50):
    return Ingestion(window, buffer_cap, delta_cap, seed=0)


def feed(ing, n, start=0):
    windows = []
    for i in range(start, start + n):
        w = ing.add(Item(id=i, x=[float(i)], y=None))
        if w is not None:
            windows.append(w)
    return windows


def test_windows_have_configured_size():
    ing = make()
    windows = feed(ing, 35)
    assert [len(w) for w in windows] == [10, 10, 10]


def test_buffer_is_bounded_and_late_labels_for_evicted_items_are_dropped():
    ing = make(buffer_cap=20)
    feed(ing, 100)
    assert len(ing.snapshot_labelled()) == 0
    assert ing.attach_label(0, 1) == "dropped" and ing.dropped_labels == 1
    assert ing.attach_label(99, 1) == "buffer"


def test_duplicate_labels_are_ignored():
    ing = make()
    feed(ing, 5)
    assert ing.attach_label(1, 0) == "buffer"
    assert ing.attach_label(1, 1) == "duplicate" and ing.duplicate_labels == 1
    assert ing.get(1).y == 0


def test_every_label_lands_in_exactly_one_store_with_delays():
    ing = make(buffer_cap=500)
    feed(ing, 100)
    for i in range(0, 50):  # labelled before the trigger -> training snapshot B
        ing.attach_label(i, i % 2)
    training = ing.snapshot_labelled()
    ing.begin_collection(v_target=20)
    feed(ing, 100, start=100)  # new items arriving after the trigger
    for i in range(50, 100):   # late labels for items that arrived before the trigger
        assert ing.attach_label(i, 0) == "delta"
    routes = [ing.attach_label(i, 1) for i in range(100, 160)]
    assert routes[:20] == ["validation"] * 20 and routes[20:] == ["delta"] * 40
    v, delta = ing.validation_items, ing.drain_delta()
    ids = [i.id for i in training] + [i.id for i in v] + [i.id for i in delta]
    assert len(ids) == len(set(ids))  # no item in two stores
    assert all(i.seq > 99 for i in v)  # V only holds items that arrived after the trigger
    assert ing.validation_ready


def test_delta_log_is_capped_by_reservoir_sampling():
    ing = make(buffer_cap=1000, delta_cap=30)
    feed(ing, 10)
    ing.begin_collection(v_target=1)
    feed(ing, 400, start=10)
    for i in range(10, 410):
        ing.attach_label(i, 0)
    delta = ing.drain_delta()
    assert len(delta) == 30
    assert max(i.id for i in delta) > 100  # sample spans the stream, not only its start


def test_collection_cannot_be_nested():
    ing = make()
    ing.begin_collection(5)
    with pytest.raises(RuntimeError):
        ing.begin_collection(5)
    ing.end_collection()
    ing.begin_collection(5)


def test_replay_reservoir_is_bounded_and_excludes_ids():
    r = ReplayReservoir(size=10, seed=0)
    for i in range(200):
        r.add(Item(id=i, x=[0.0], y=0))
    assert len(r) == 10
    kept = {i.id for i in r.sample()}
    assert r.sample(exclude_ids=kept) == []


def test_budget_allows_one_job_and_ignores_overlapping_triggers():
    b = BudgetController(Config())
    assert b.can_start(0)
    b.start()
    assert not b.can_start(1)
    with pytest.raises(RuntimeError):
        b.start()


def test_cooldown_doubles_and_is_capped():
    cfg = Config(k=3, cooldown_cap=5)
    b = BudgetController(cfg)
    window = 100
    expected = [3 * 2, 3 * 4, 3 * 8, 3 * 16, 3 * 32, 3 * 32, 3 * 32]  # r capped at 5
    for e in expected:
        b.start()
        b.finish(False, window)
        assert b.suppress_until == window + e
        assert not b.can_start(window + e - 1) and b.can_start(window + e)
        window += e


def test_success_resets_the_cooldown_exponent():
    b = BudgetController(Config(k=3))
    for window in (10, 30):
        b.start()
        b.finish(False, window)
    assert b.failures == 2
    b.start()
    b.finish(True, 100)
    assert b.failures == 0
    b.on_rollback(120)
    assert b.suppress_until == 120 + 3 * 2


def test_ingestion_validates_duplicate_ids_and_targets():
    ing = make(buffer_cap=20)
    ing.add(Item(id="a", x=[1.0]))
    with pytest.raises(ValueError):
        ing.add(Item(id="a", x=[2.0]))
    with pytest.raises(ValueError):
        ing.begin_collection(0)
    with pytest.raises(ValueError):
        ReplayReservoir(-1)
    empty = ReplayReservoir(0)
    empty.add(Item(id=1, x=[0.0], y=0))
    assert len(empty) == 0
