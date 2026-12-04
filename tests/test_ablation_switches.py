import random

import pytest

from stremm import (
    BlockBootstrapTest,
    BudgetController,
    Config,
    InlineTrainer,
    Item,
    MeanOnlyTest,
    Validator,
    delta_for_decision,
    sea_stream,
    sea_stream_gradual,
)
from stremm.testing import LabelAdapter

from .helpers import build_slow, force_trigger


def test_block_bootstrap_promotes_a_clear_gain_and_not_noise():
    rng = random.Random(0)
    gain = [0.3 + rng.gauss(0, 0.2) for _ in range(500)]
    noise = [rng.gauss(0, 0.2) for _ in range(500)]
    test = BlockBootstrapTest(seed=1)
    m, r, promote = test.decide(gain, 1.0, 0.05)
    assert promote and m > 0.25 and r > 0
    assert not test.decide(noise, 1.0, 0.05)[2]
    # block larger than sample size must clamp cleanly instead of raising ValueError
    m_small, _, _ = BlockBootstrapTest(resamples=50, block=30, seed=1).decide(
        [0.4] * 10, 1.0, 0.05
    )
    assert m_small == pytest.approx(0.4)
    with pytest.raises(ValueError):
        BlockBootstrapTest(resamples=0)
    with pytest.raises(ValueError):
        BlockBootstrapTest(block=0)


def test_block_bootstrap_is_wider_than_iid_for_dependent_differences():
    """Positively autocorrelated differences carry less information than independent ones."""
    rng = random.Random(3)
    iid = [rng.gauss(0.05, 0.3) for _ in range(600)]
    ar, prev = [], 0.0
    for _ in range(600):
        prev = 0.9 * prev + rng.gauss(0, 0.13)  # same marginal variance, strong dependence
        ar.append(0.05 + prev)
    test = BlockBootstrapTest(seed=2, block=30)
    assert test.decide(ar, 1.0, 0.05)[1] > test.decide(iid, 1.0, 0.05)[1]


def test_mean_only_test_has_no_margin():
    assert MeanOnlyTest().decide([0.001] * 50, 1.0, 0.05) == (pytest.approx(0.001), 0.0, True)
    assert not MeanOnlyTest().decide([-0.001] * 50, 1.0, 0.05)[2]


def test_fixed_allocation_uses_delta_for_every_decision():
    cfg = Config(delta=0.1, delta_allocation="fixed")
    v = Validator(cfg)
    items = [Item(id=i, x=i, y=1) for i in range(40)]
    a, b = LabelAdapter(1), LabelAdapter(0)
    r1, r2 = v.evaluate(b, a, items), v.evaluate(b, a, items)
    assert r1.delta_j == r2.delta_j == 0.1
    seq = Validator(Config(delta=0.1))
    assert seq.evaluate(b, a, items).delta_j == pytest.approx(delta_for_decision(0.1, 1))
    with pytest.raises(ValueError):
        Config(delta_allocation="bogus")


def test_cooldown_cap_zero_disables_back_off():
    b = BudgetController(Config(k=3, cooldown_cap=0))
    for window in (10, 20, 30):
        b.start()
        b.finish(False, window)
        assert b.can_start(window) and b.failures == 0


def test_inline_trainer_returns_completed_futures_and_surfaces_errors():
    t = InlineTrainer()
    cand = LabelAdapter(1)
    out = t.submit("train", cand, [Item(id=0, x=[0.0], y=1)]).result()
    assert out.candidate is cand and out.seconds >= 0
    with pytest.raises(ValueError):
        t.submit("nonsense", cand, []).result()


def test_gradual_stream_mixes_concepts_between_start_and_end():
    n, start, width = 6000, 2000, 1000
    s = list(sea_stream_gradual(n, 8.0, 2.0, start, width, noise=0.0, seed=1))
    def old_rule_share(lo, hi):
        return sum((x[0] + x[1] <= 8.0) == bool(y) for x, y in s[lo:hi]) / (hi - lo)
    assert old_rule_share(0, start) == 1.0  # before the drift only the old concept
    early, middle = old_rule_share(2000, 2200), old_rule_share(2400, 2600)
    after = old_rule_share(3000, 6000)
    assert early > 0.9  # the new concept has barely started
    assert 0.65 < after < 0.78  # fully new concept: only the items both rules label alike agree
    assert after < middle < early  # a gradual mix in between
    assert list(sea_stream(10, seed=1)) == list(sea_stream(10, seed=1))  # deterministic
    with pytest.raises(ValueError):
        list(sea_stream_gradual(10, width=0))


def test_delta_replay_off_skips_the_replay_round():
    rt, pointer, registry, train = build_slow(seconds=0.5, delta_replay=False)
    try:
        start = force_trigger(rt, pointer, train)
        for i, (x, y) in enumerate(train[start:start + 200], start=start):
            rt.feed(Item(id=i, x=x, y=None))
            rt.attach_label(i, y)
        rt.wait_idle(timeout=60)
        p = next(registry.events("rejection"))["payload"]
        assert p["replay_rounds"] == 0 and p["t_replay_s"] == 0.0
    finally:
        rt.shutdown()
