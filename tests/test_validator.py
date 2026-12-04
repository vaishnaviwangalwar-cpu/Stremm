import math

import pytest

from stremm import (
    Config,
    Item,
    Registry,
    ValidationSetError,
    Validator,
    default_validation_size,
    delta_for_decision,
    hoeffding_radius,
    minimum_validation_size,
)


class FixedLoss:
    """Adapter stub whose loss is looked up by item id."""

    def __init__(self, losses):
        self.losses = losses

    def loss(self, x, y):
        return self.losses[x]


def items(n):
    return [Item(id=i, x=i, y=0) for i in range(n)]


def test_radius_matches_closed_form():
    # R = 2, n = 200, delta = 0.05: eps = 2 * sqrt(2 * ln(20) / 200)
    expected = 2.0 * math.sqrt(2.0 * math.log(20.0) / 200.0)
    assert hoeffding_radius(2.0, 200, 0.05) == pytest.approx(expected)
    assert hoeffding_radius(2.0, 200, 0.05) == pytest.approx(0.34616, abs=1e-4)


def test_radius_is_twice_the_single_loss_radius_form():
    # Paired differences have range 2R, so the radius is R*sqrt(2 ln(1/d)/n), which equals
    # (2R) * sqrt(ln(1/d) / (2n)). A single loss in [0, R] would give R*sqrt(ln(1/d)/(2n)).
    R, n, d = 1.0, 500, 0.1
    single = R * math.sqrt(math.log(1 / d) / (2 * n))
    assert hoeffding_radius(R, n, d) == pytest.approx(2.0 * single)


def test_delta_allocation_sums_to_at_most_delta():
    total = sum(delta_for_decision(0.05, j) for j in range(1, 10_001))
    assert total <= 0.05
    assert delta_for_decision(0.05, 1) == pytest.approx(6 * 0.05 / math.pi**2)


def test_minimum_validation_size_matches_prd_figures():
    R = 1.0
    g = 0.05 * R
    assert minimum_validation_size(R, g, 0.05) == 2397  # about 2,400 (single decision)
    assert minimum_validation_size(R, g, delta_for_decision(0.05, 1)) == 2795  # about 2,800
    # epsilon at n_min is at most g
    n = minimum_validation_size(R, g, 0.05)
    assert hoeffding_radius(R, n, 0.05) <= g + 1e-12


def test_default_validation_size_uses_config():
    assert default_validation_size(Config(validation_size=123)) == 123
    assert default_validation_size(Config()) == 2795


def test_decision_on_constructed_loss_vectors():
    cfg = Config(delta=0.2, loss_bound=1.0)
    n = 400
    V = items(n)
    champion = FixedLoss({i: 0.9 for i in range(n)})
    better = FixedLoss({i: 0.1 for i in range(n)})   # mean difference 0.8
    barely = FixedLoss({i: 0.88 for i in range(n)})  # mean difference 0.02
    worse = FixedLoss({i: 0.95 for i in range(n)})

    v = Validator(cfg)
    r1 = v.evaluate(champion, better, V)
    assert r1.promote and r1.mean_difference == pytest.approx(0.8)
    assert r1.radius == pytest.approx(hoeffding_radius(1.0, n, delta_for_decision(0.2, 1)))
    assert not v.evaluate(champion, barely, V).promote  # improvement below the radius
    assert not v.evaluate(champion, worse, V).promote
    assert v.decisions == 3


def test_second_decision_uses_smaller_delta():
    cfg = Config(delta=0.2)
    V = items(100)
    champion = FixedLoss({i: 0.5 for i in range(100)})
    cand = FixedLoss({i: 0.4 for i in range(100)})
    v = Validator(cfg)
    r1, r2 = v.evaluate(champion, cand, V), v.evaluate(champion, cand, V)
    assert r2.delta_j < r1.delta_j and r2.radius > r1.radius


def test_losses_are_clipped_before_the_test():
    cfg = Config(delta=0.2, loss_bound=1.0)
    V = items(50)
    champion = FixedLoss({i: 1e9 for i in range(50)})   # clipped to R = 1
    candidate = FixedLoss({i: float("nan") for i in range(50)})  # clipped to R = 1
    r = Validator(cfg).evaluate(champion, candidate, V)
    assert r.mean_difference == 0.0 and not r.promote


def test_validation_must_be_disjoint_from_training_and_delta():
    cfg = Config()
    V = items(5)
    overlap = [Item(id=3, x=3, y=0)]
    champion = FixedLoss({i: 0.5 for i in range(5)})
    with pytest.raises(ValidationSetError):
        Validator(cfg).evaluate(champion, champion, V, training=overlap)
    with pytest.raises(ValidationSetError):
        Validator(cfg).evaluate(champion, champion, V, delta_log=overlap)


def test_empty_validation_set_defers():
    champion = FixedLoss({})
    with pytest.raises(ValidationSetError):
        Validator(Config()).evaluate(champion, champion, [])


def test_decision_is_logged():
    reg = Registry()
    cfg = Config(delta=0.2)
    V = items(100)
    a, b = FixedLoss({i: 0.9 for i in range(100)}), FixedLoss({i: 0.1 for i in range(100)})
    Validator(cfg, reg).evaluate(a, b, V, champion_version="v1", candidate_version="shadow-1")
    (event,) = list(reg.events("validation"))
    p = event["payload"]
    assert event["candidate_version"] == "shadow-1" and p["promote"] is True
    assert {"mean_difference", "radius", "n", "delta_j", "n_min_for_g", "test"} <= p.keys()


def test_config_and_validator_reject_invalid_bounds():
    from stremm import BlockBootstrapTest, MeanOnlyTest, PairedHoeffdingTest

    for kwargs in (
        {"validation_size": 0},
        {"min_train_items": 0},
        {"g_fraction": 0.0},
        {"window_size": 0},
        {"buffer_cap": 50, "window_size": 100},
        {"q": 1.5},
        {"replay_size": -1},
    ):
        with pytest.raises(ValueError):
            Config(**kwargs)
    for test in (PairedHoeffdingTest(), MeanOnlyTest(), BlockBootstrapTest()):
        with pytest.raises(ValueError):
            test.decide([], 1.0, 0.05)
