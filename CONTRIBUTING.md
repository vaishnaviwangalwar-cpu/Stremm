# Contributing

Thanks for your interest. Stremm is a research prototype, and honest results matter more
than flattering ones.

## Setup

```bash
pip install -e ".[dev]"
ruff check . && pytest
```

Both must pass before a pull request is merged. CI runs them on Python 3.11 and 3.12.

## Good first contributions

* A wrapper for another model family (implement `predict`, `clone`, `loss`, and `update` or `fit`;
  add `fresh` if the model cannot adapt from a clone). Run `validate_contract` in a test.
* A benchmark where blind retraining does real harm (label-noise bursts, poisoned items). This is
  the most valuable missing experiment.
* Real-data streams for the evaluation harness (`src/stremm/evaluation/scenarios.py`).
* A serving process separate from the control plane, to remove the latency interference found in
  the benchmark.

## Ground rules

* New behaviour needs a test. Statistical code needs a test against a closed form or a known case.
* Do not weaken a test to make it pass. If a result is negative, report it.
* Keep experiments reproducible: seeds in, JSON lines out, one switch per ablation.
* Report the hardware for any latency number.
