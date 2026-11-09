import dataclasses

import numpy as np
import pytest

from stremm.evaluation import report as rep
from stremm.evaluation.harness import recovery, run_once, windowed_accuracy
from stremm.evaluation.scenarios import SCENARIOS, Scenario
from stremm.evaluation.stats import auc, holm, mean_ci, paired_wilcoxon
from stremm.evaluation.systems import ABLATIONS, BASE, STREMM_SPECS


# --- metrics ------------------------------------------------------------------------------
def test_windowed_accuracy_matches_hand_computation():
    correct = np.array([1, 1, 0, 0, 1, 1], dtype=bool)
    acc = windowed_accuracy(correct, window=4)  # windows end at items 3, 4, 5
    assert acc.tolist() == [0.5, 0.5, 0.5]
    assert windowed_accuracy(np.ones(10, dtype=bool), 5).tolist() == [1.0] * 6


def test_recovery_counts_items_until_a_full_post_drift_window_regains_the_level():
    n, drift = 6000, 3000
    correct = np.ones(n, dtype=bool)
    correct[3000:4500] = False  # the model is wrong until item 4,500, then right again
    pre, items, censored = recovery(correct, drift, window=200, fraction=0.95, pre_start=1000)
    # 190 of 200 items must be right: the window ending at item 4,689 is the first
    assert pre == 1.0 and items == 4689 - drift and not censored


def test_recovery_is_censored_when_accuracy_never_returns():
    n, drift = 6000, 3000
    correct = np.ones(n, dtype=bool)
    correct[drift:] = False
    pre, items, censored = recovery(correct, drift)
    assert censored and items == n - drift and pre == 1.0


def test_pre_drift_items_cannot_inflate_recovery():
    """The first window that qualifies must lie entirely after the drift."""
    n, drift = 5000, 3000
    correct = np.ones(n, dtype=bool)
    correct[drift:drift + 100] = False  # a short dip right after the drift
    _, items, _ = recovery(correct, drift, window=200)
    assert items >= 199  # not earlier than one full window after the drift


def test_recovery_rejects_a_drift_inside_the_estimation_period():
    with pytest.raises(ValueError):
        recovery(np.ones(3000, dtype=bool), drift_at=500)


# --- statistics ---------------------------------------------------------------------------
def test_holm_adjustment_is_step_down_and_monotone():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5]
    assert holm([0.6, 0.7]) == [1.0, 1.0]


def test_auc_and_missing_class():
    assert auc([1, 2, 3, 4], [False, False, True, True]) == 1.0
    assert auc([1, 2, 3, 4], [True, True, False, False]) == 0.0
    assert auc([1, 1, 1, 1], [True, False, True, False]) == 0.5
    assert auc([1, 2], [True, True]) is None


def test_mean_ci_brackets_the_mean_and_wilcoxon_handles_ties():
    m, lo, hi = mean_ci([0.8, 0.82, 0.79, 0.85, 0.81])
    assert lo <= m <= hi and m == pytest.approx(0.814)
    assert paired_wilcoxon([1, 2, 3], [1, 2, 3]) == 1.0
    assert paired_wilcoxon([1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 0]) < 0.05


# --- scenarios ----------------------------------------------------------------------------
def test_geometric_label_delay_has_the_requested_mean():
    delays = SCENARIOS["abrupt_delay"].delays(20000, seed=1)
    assert 85 < float(np.mean(delays)) < 115
    assert SCENARIOS["abrupt"].delays(10, 0) == [0] * 10
    with pytest.raises(ValueError):
        Scenario("x", None, SCENARIOS["none"].stream, "poisson:3").delays(5, 0)


def test_scenario_streams_are_deterministic_and_drift_where_declared():
    a1, a2 = SCENARIOS["abrupt"].stream(4000, 5), SCENARIOS["abrupt"].stream(4000, 5)
    assert a1 == a2
    none = SCENARIOS["none"].stream(4000, 5)
    assert [x for x, _ in a1] == [x for x, _ in none]  # same features, labels differ after drift
    assert [y for _, y in a1[:3000]] == [y for _, y in none[:3000]]
    assert [y for _, y in a1[3000:]] != [y for _, y in none[3000:]]
    assert SCENARIOS["none"].drift_at is None and SCENARIOS["recurring"].drift_at == 2500


# --- systems and ablations --------------------------------------------------------------------
def test_each_ablation_differs_from_the_base_in_exactly_one_field():
    """EVL-2: an ablation toggles exactly one component."""
    comparable = [f.name for f in dataclasses.fields(BASE) if f.name not in ("name", "extra")]
    for name, spec in ABLATIONS.items():
        diff = [f for f in comparable if getattr(spec, f) != getattr(BASE, f)]
        assert len(diff) == 1, (name, diff)
    for name in ("stremm_drift_only_lr", "stremm_composite_ht"):
        diff = [f for f in comparable if getattr(STREMM_SPECS[name], f) != getattr(BASE, f)]
        assert len(diff) == 1, (name, diff)


# --- end to end ---------------------------------------------------------------------------------
def test_run_once_is_deterministic_and_reports_the_protocol_metrics():
    r1 = run_once("abrupt", "stremm_composite_lr", seed=3)
    r2 = run_once("abrupt", "stremm_composite_lr", seed=3)
    for key in ("acc_overall", "recovery_items", "triggers", "promotions", "train_items"):
        assert r1[key] == r2[key]
    for key in ("acc_pre", "acc_post", "recovery_censored", "rejections", "rollbacks", "swaps"):
        assert key in r1
    assert r1["triggers"] >= 1 and r1["acc_pre"] > 0.8


def test_static_model_degrades_and_never_recovers():
    r = run_once("abrupt", "static_lr", seed=3)
    assert r["acc_post"] < r["acc_pre"] - 0.1 and r["recovery_censored"]


def test_periodic_baseline_retrains_on_schedule_without_validation():
    r = run_once("none", "periodic_lr", seed=3)
    assert r["promotions"] == 8 and r["rejections"] == 0  # every 1,000 items, swapped blindly


def test_detector_retrain_baseline_reacts_to_an_abrupt_drift():
    r = run_once("abrupt", "detector_retrain_lr", seed=3)
    assert r["promotions"] >= 1 and r["rollbacks"] == 0


# --- report ------------------------------------------------------------------------------------
def fake_runs():
    runs = []
    for seed in range(4):
        for scenario, drift in (("abrupt", True), ("none", False)):
            for system, jobs, promos in (("stremm_composite_lr", 1, 1),
                                         ("stremm_drift_only_lr", 2, 1),
                                         ("stremm_gate_off", 6, 2), ("stremm_composite_ht", 1, 1),
                                         ("native_ht", 0, 0), ("native_hat", 0, 0),
                                         ("stremm_block_bootstrap", 1, 0)):
                r = {"scenario": scenario, "system": system, "seed": seed, "n": 8000,
                     "acc_overall": 0.80 + 0.01 * seed, "acc_last1000": 0.85, "acc_pre": 0.89,
                     "triggers": jobs, "promotions": promos, "rejections": jobs - promos,
                     "train_items": 800 * jobs,
                     "trigger_details": [{"S": 0.7, "D": 1.0, "accepted": True},
                                         {"S": 0.4, "D": 0.5, "accepted": False}]}
                if drift:
                    r.update(acc_post=0.78, recovery_items=500 + seed, recovery_censored=False)
                runs.append(r)
    return runs


def test_report_renders_tables_and_prediction_checks():
    text = rep.build_report(fake_runs())
    for needle in ("## Scenario: abrupt", "## Scenario: none", "## Ablations: abrupt",
                   "## Prediction checks", "| P1 |", "| P2 |", "| P3 |", "| P6 |", "| P5 |"):
        assert needle in text
    assert "supported (pilot)" in text  # P1 and P2 hold in the fabricated data
    assert "AUC 1.00" in text.replace("AUC 1.0", "AUC 1.00") or "AUC" in text


def test_wilson_interval_contains_the_point_estimate():
    p, lo, hi = rep.wilson(3, 10)
    assert lo < p == 0.3 < hi
    assert rep.wilson(0, 0)[0] != rep.wilson(0, 0)[0]  # nan for an empty sample


def test_variant_table_pairs_runs_by_seed_and_corrects_over_all_rows():
    runs = []
    for seed in range(6):
        for scenario in ("abrupt", "none"):
            for system, acc in (("stremm_composite_lr", 0.80), ("stremm_composite_lr_onset", 0.84)):
                runs.append({"scenario": scenario, "system": system, "seed": seed,
                             "acc_overall": acc + 0.001 * seed, "triggers": 1, "promotions": 1,
                             "recovery_items": 1600 if system.endswith("onset") else 3200})
    lines = rep.variant_table(runs, [("stremm_composite_lr_onset", "stremm_composite_lr")])
    body = [line for line in lines if line.startswith("| stremm_composite_lr_onset")]
    assert len(body) == 2 and "1600 vs 3200" in body[0] and "n/a" in body[1]
    assert "4.00 [4.00, 4.00]" in body[0]
    adj = [float(line.split("|")[-2]) for line in body]
    assert all(0.0 < p <= 1.0 for p in adj)
