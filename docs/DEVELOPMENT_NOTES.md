# Stremm development notes (milestones M0 to M3)

These are the working notes kept while building. The README is the user-facing summary. The
PRD in this folder describes the original gate (GATE-1); the gate was later changed to the
sustained CUSUM loss signal described below, so where they differ these notes are current.

Model-agnostic gated and validated model updates from data streams without serving
interruption. M0 delivered the foundations; M1 the learning loop (ingestion, gate, budget
controller, shadow trainer with delta replay, validator, promotion by pointer swap); M2 adds
promotion safety: warm-up before the swap, rollback monitoring, operator controls, and a
swap-latency benchmark; M3 adds the evaluation harness and a 720-run pilot (see
`results/pilot/report.md`).

## What M0 contains

| PRD requirement | Module |
|---|---|
| ADP-1 adapter contract, ADP-2 bounded loss | `adapter.py` |
| ADP-3 shared, versioned encoder | `encoder.py` |
| PRM-1 (pointer only), PRM-3 version tags, SRV-2 | `serving.py` |
| REG-1 to REG-3 append-only registry, artefacts, export, seeds | `registry.py`, `config.py` |
| Reference wrappers: incremental (River), batch-only (scikit-learn) | `wrappers/` |
| Static model served with versioned responses | `api.py`, `examples/serve_static.py` |

## What M1 adds

| PRD requirement | Module |
|---|---|
| ING-1..3 windows, bounded buffer, delayed-label joins, V and delta routing | `ingestion.py` |
| GATE-1..3, GATE-5 signals D, U, N, composite S, persistence k | `gate.py` |
| BUD-1, BUD-2 one job at a time, cool-down k * 2^r | `budget.py` |
| TRN-1..4 isolated worker process, delta replay, abort rules, A_max | `trainer.py`, `runtime.py` |
| VAL-1..4 disjoint V, paired Hoeffding test, delta_j allocation, deferral | `validator.py` |
| EVL-1 (started) SEA drift streams | `streams.py` |
| Orchestration (Algorithm 1 without rollback) | `runtime.py` |

## What M2 adds

| PRD requirement | Where |
|---|---|
| PRM-1 warm the candidate on recent inputs, then one atomic swap | `Runtime._warm_up`, `_apply_promotion`, `Predictor.recent_inputs` |
| PRM-2 retain the previous champion and shadow-score it for n_m post-swap items; revert if worse beyond the radius | `Runtime._finish_monitor`, `Validator.evaluate_rollback` |
| PRM-4 freeze updates, force rollback, require approval | `Runtime.set_frozen`, `force_rollback`, `approve`, `reject_pending` |
| Operator API (`/control/freeze`, `/control/rollback`, `/control/approve`), off unless an operator key is set | `api.py` |
| NFR-1 measurement: open-loop load generator and the three-phase benchmark | `loadtest.py`, `benchmarks/swap_latency.py` |

Behaviour to know about: no new job starts while a swap is being monitored or while updates
are frozen; a candidate that passes validation while frozen is discarded; the rollback check
uses the next delta_j of the same error allocation as promotion decisions; the retained model is
kept after monitoring so an operator can still force a rollback, and is released on the next
promotion or after a rollback.

Not yet built: the evaluation harness and baselines (M3); label-free gate mode is implemented
but untested on real streams; Kafka, other statistical tests, tiered promotion (v1).

## What M3 adds

| PRD requirement | Where |
|---|---|
| EVL-1 SEA scenarios: abrupt, gradual, recurring, no-drift, label delay | `evaluation/scenarios.py`, `streams.py` |
| EVL-2 primary competitor, baselines, ablations (a) to (k), one switch each | `evaluation/systems.py` |
| EVL-3 prequential metrics under delayed labels; recovery time | `evaluation/harness.py` |
| EVL-4 per-run record: jobs, promotions, rejections, rollbacks, training items, accuracy | `Runtime.stats`, `evaluation/run.py` |
| EVL-5 CIs, paired Wilcoxon, Holm, AUC, prediction checks | `evaluation/stats.py`, `report.py` |
| Block-bootstrap and mean-only promotion tests (VAL-5 started) | `validator.py` |
| Synchronous trainer for deterministic runs | `InlineTrainer` in `trainer.py` |

Run it: `python -m stremm.evaluation.run --seeds 10 --out results/pilot`, then
`python -m stremm.evaluation.report results/pilot` (about 13 minutes on one core).

Not done (EVL-6): real tabular streams and the image and text streams, which need network
access, and the continual-learning and test-time-adaptation baselines. Predictions P4 (hardware)
and P5 (non-tabular) are therefore not tested here.

## Pilot results (10 seeds, synthetic SEA only; read the caveats in the report)

* **P1 refuted, for a specific reason, then partly repaired.** Stremm around a Hoeffding tree
  never recovered at first: its candidate (a clone updated on the last 800 items) improved loss by
  only 0.03 to 0.07, below the 0.11 to 0.14 radius, so every candidate was rejected. Two changes
  followed (next section). With both, recovery fell from "never" to a median of 1,654 items, but P1
  stays refuted: the best native learner recovers in 603 (ratio 2.7, threshold 1.1).
* **The guard costs recovery time.** On abrupt drift with the logistic-regression model, median
  recovery was 3,241 items for Stremm against 1,704 for detector plus blind retrain, 1,170
  for periodic retraining, and 603 for a native Hoeffding tree. In this benchmark blind retraining
  was rarely harmful (0.1 bad promotions per no-drift run for the detector baseline), so the
  validation step bought little here. Training cost was lower: about 1,400 items processed against
  about 7,000 for periodic retraining.
* **P2 supported, but the validator did the work.** The composite gate triggered no jobs on
  no-drift streams (gate-off triggered 4) and accuracy was identical, but with the gate off the
  validator rejected every candidate, so the gate saved compute and did not protect accuracy.
* **P3 refuted.** The composite gate wasted slightly fewer jobs than the drift-only gate (0.88 vs
  1.16 per run) but S was no better than chance at predicting validator acceptance (AUC 0.44 over
  75 triggers). Composite and drift-only ended within about 1 percentage point of each other.
* **The label-free gate misses this drift entirely** (4.4 points of accuracy lost, Holm p = 0.018),
  because no signal other than the loss responds to a change in the label rule.
* **Block bootstrap and mean-only promotion behaved identically** here and were more eager than the
  Hoeffding test: slightly better after an abrupt drift (+0.3 pp, not significant), worse on
  recurring drift (-1.9 pp, Holm p = 0.035).
* **Ablation (e), delta replay, is uninformative.** The synchronous trainer finishes instantly, so
  no items arrive during training and the delta log is empty. It needs the worker-process trainer
  and a paced stream to test.
* **P6 is inconclusive.** No run promoted on a no-drift stream (0/10 for every test), which is
  consistent with delta = 0.1 but has a 95% upper bound of 0.28 at n = 10.

## Changes made after the first pilot, and what they did

Both are options, off by default, and each was evaluated on the same seeds (report section
"Design changes after the first pilot"; Holm correction over all 15 comparisons).

1. **`candidate_init="fresh"`** trains the candidate from scratch for models that provide `fresh()`
   (River and scikit-learn wrappers do). For the Hoeffding tree it turned "never promotes" into
   promotions in 6 of 10 abrupt-drift runs (+2.8 pp accuracy, not significant after correction).
2. **`training_window="since_onset"`** trains on the data since the estimated change, not on the
   whole buffer. The estimate is the likelihood-ratio start of the recent window z-scores
   (`gate.glr_onset`). My first version, "the last time the CUSUM was zero", was misled by a noise
   excursion and pointed 600 items too early; a test now guards the replacement. With it the first
   candidate is accepted in every abrupt-drift run, recovery roughly halves (logistic regression
   3,241 to 1,686 items; HT with fresh 3,396 to 1,654) and accuracy rises 2.6 pp (Holm p = 0.029)
   and 3.7 pp (p = 0.13, not significant).

Costs and limits found by the same experiments:

* **It hurts on recurring drift** (accuracy -3.5 pp for logistic regression, Holm p = 0.055, and
  -3.7 pp for HT, p = 0.16): adapting to a short-lived regime and then having to adapt back, while
  the 1,000-item monitoring window blocks new jobs. The static model was best on that scenario.
* **It hurt with delayed labels for the incremental model** (-1.7 pp, recovery 4,256 vs 1,979):
  late labels leave few labelled items since the onset. Not significant after correction.
* **The remaining gap is the validation step.** Detector plus blind retrain with the same onset
  window recovers in about 550 to 560 items and reaches 0.87 accuracy on abrupt drift, against 0.85
  and 1,650 to 1,690 items for the validated version. The roughly 1,100-item difference is the time
  to collect 1,000 validation labels. The guard bought safety this benchmark never needed: the
  blind retrainers made at most 0.1 harmful promotions per no-drift run.

## Findings from building M1 (read before running experiments)

1. **The gate's loss signal is now sustained (changed after M1 review).** The first version
   used a one-shot ADWIN on the loss, diluted as 1 of 4 monitored statistics. On a SEA stream
   whose features do not change it produced a single spike (S about 0.33 at best), and the
   default k = 3, tau = 0.5 never triggered. D now takes the larger of D_feat (ADWIN on the
   features) and D_loss, a one-sided CUSUM over window z-scores of the champion's loss against
   a baseline seeded from held-out data (`Gate.seed_loss_baseline`). With default settings it
   triggers 7 windows after a theta 8 to 4 drift, stays saturated while the drift lasts, and
   raised no false trigger in 28 stationary runs (tests plus a 20-run probe). **Limit:** a
   single 100-item window carries about 2.5 standard errors of evidence for that drift, so
   smaller changes (theta 8 to 7, accuracy 0.89 to 0.86) are not detected at all. Window
   size, CUSUM allowance `loss_cusum_k`, and level `loss_cusum_h` are untuned design defaults.
2. **The loss baseline must follow the champion.** The monitored loss describes the current
   champion, so after a promotion the baseline is re-seeded from the new champion's losses on
   the validation set (`Gate.on_model_change`), which also avoids a warm-up gap. A test checks
   that a stale baseline reads a weaker model as drift and a fresh one does not.
3. **The Hoeffding test is conservative at realistic sizes.** In a probe, a candidate that
   improved log loss by 0.20 was rejected at n = 600 because the radius was 0.29. Promotion
   needed a smaller loss bound R and n = 1,000. The default n of about 2,800 would need a
   stream with that many labelled items per decision.
4. **Replay convergence depends on the stream speed.** The abort rule counts replay rounds as
   a proxy for "replay throughput must exceed the arrival rate". A stream that outruns the
   worker aborts the job. Tests pace the stream while the worker trains.

5. **The rollback check is conservative.** In a probe where the concept reverted right after a
   promotion, the promoted model was worse by 0.02 to 0.06 log-loss, well inside the 0.137
   radius, so no rollback fired. The check reliably catches large regressions (tests use a
   model that is wrong on every item) and misses moderate ones, which is the same power
   limit as the promotion test. The tests exercise rollback with stub models for that reason.
6. **NFR-1 is not met in-process, and the swap is not the cause.** On the one-core sandbox the
   p99 request latency was 1.45 ms idle, 11.8 ms while ingesting a stationary stream, and
   10.4 ms during a drift-triggered update, 7 to 8 times idle. The 250 ms around the swap was no
   worse than ingest-only. The cost comes from the control plane (gate scoring, ingestion) sharing
   the serving process's GIL and core, not from training or the pointer swap. Lowering
   `sys.setswitchinterval` to 0.5 ms cut absolute p99 to 3.6 to 4.2 ms but the ratio stayed at 5
   (the idle baseline also fell to 0.75 ms). No request failed in any phase. See the notes on
   what this means for the requirement.

## Running the demo

```bash
python benchmarks/swap_latency.py       # latency idle / ingest / update (report `cpus`)
python examples/drift_demo.py sklearn   # promotion
python examples/drift_demo.py river     # repeated rejections: the incremental tree adapts too little,
                                        # so the drift persists and the cool-down grows (6, 12, 24 windows)
```

## Quick start

```bash
pip install -e ".[dev]"
ruff check . && pytest
python examples/serve_static.py
```

## Exit criteria

* M0: serve a static model with versioned responses, with contract tests green
  (`tests/test_api.py`, `tests/test_adapter_contract.py`).
* M1: an end-to-end shadow job on a synthetic stream (`tests/test_runtime.py`) and validator
  unit tests that match the closed form (`tests/test_validator.py`).

## Design notes

- A request reads the serving pointer once, so it finishes on one model. Model, version, and
  encoder travel in one immutable `ServedModel`, which is why a response cannot pair one
  model's output with another model's version (`test_no_mixed_version_responses...`).
- The registry rejects `UPDATE` and `DELETE` with database triggers.
- Artefacts are pickled. Load only from a registry directory you trust.
- Defaults in `Config` come from the manuscript design, except `delta = 0.05`, which is a PRD
  assumption. They are starting points, not validated recommendations.
