import time

import pytest

from stremm.loadtest import LoadGenerator, Sample, percentile, summarise


def test_percentile_is_nearest_rank():
    v = list(range(1, 101))
    assert percentile(v, 50) == 50 and percentile(v, 99) == 99
    assert percentile(v, 99.9) == 100 and percentile(v, 100) == 100
    assert percentile([5.0], 99) == 5.0
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile(v, 101)


def test_summarise_windows_and_errors():
    samples = [Sample(t=float(i), latency_ms=float(i), ok=(i != 3)) for i in range(10)]
    s = summarise(samples)
    assert s.count == 10 and s.errors == 1 and s.max_ms == 9.0
    w = summarise(samples, start=5.0, end=8.0)
    assert w.count == 3 and w.max_ms == 7.0
    with pytest.raises(ValueError):
        summarise(samples, start=100.0)


def test_open_loop_generator_hits_its_rate_and_counts_failures():
    calls = {"n": 0}

    def call():
        calls["n"] += 1
        if calls["n"] % 10 == 0:
            raise RuntimeError("boom")

    gen = LoadGenerator(call, rate_per_s=400, threads=2, seed=1).start()
    time.sleep(1.0)
    samples = gen.stop()
    assert 250 < len(samples) < 600  # Poisson arrivals around 400 per second
    stats = summarise(samples)
    assert stats.errors == len([s for s in samples if not s.ok]) > 0
    assert samples == sorted(samples, key=lambda s: s.t)


def test_latency_is_measured_from_the_scheduled_arrival():
    """A stalled sender must show up as latency (no coordinated omission)."""
    def slow():
        time.sleep(0.05)  # service time 50 ms against ~100 requests per second per thread

    gen = LoadGenerator(slow, rate_per_s=100, threads=1, seed=2).start()
    time.sleep(1.0)
    samples = gen.stop()
    assert summarise(samples).p99_ms > 100.0  # the backlog grows; service time alone is 50 ms


def test_load_generator_rejects_double_start():
    gen = LoadGenerator(lambda: None, rate_per_s=20, threads=1, seed=0).start()
    try:
        with pytest.raises(RuntimeError):
            gen.start()
    finally:
        gen.stop()
