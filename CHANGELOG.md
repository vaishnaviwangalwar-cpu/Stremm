# Changelog

## 0.3.0 (first public release)

* Adapter contract, bounded loss, shared encoder, versioned serving pointer, append-only registry.
* Learning loop: ingestion with delayed labels, gate (feature drift, sustained loss CUSUM,
  uncertainty, novelty), budget controller with cool-down, isolated shadow trainer with delta
  replay, paired Hoeffding validator with repeated-decision allocation.
* Promotion safety: warm-up, atomic swap, rollback monitoring, operator controls, approval mode.
* Options: `candidate_init="fresh"`, `training_window="since_onset"`, block-bootstrap and
  mean-only promotion tests, fixed or sequenced error allocation, cool-down and delta-replay switches.
* Evaluation harness: SEA scenarios, baselines, ablations, statistics, report generator, and a
  swap-latency benchmark.
* 135 tests.

Known gaps: synthetic data only; no poisoning defence; control plane shares the serving
process; no non-tabular streams yet.
