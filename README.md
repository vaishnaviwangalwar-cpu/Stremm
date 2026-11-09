# Stremm

Keep a deployed machine learning model up to date as its data drifts, **without stopping it from
answering requests**.

Stremm watches a stream of data. When it sees the model getting worse, it trains a copy of
the model on the side, tests whether the copy is really better, and only then swaps it in with a
single pointer change. It can roll back, and it keeps a tamper-resistant log of every decision.

> **Status: research prototype (v0.3.0).** It has been tested on synthetic streams only. It is
> not production-ready. See "What the evidence says" before relying on it.

## Install

```bash
pip install -e ".[dev]"     # Python 3.11 or later
pytest                      # 135 tests
```

## Quick start

```bash
python examples/drift_demo.py sklearn   # a drifting stream triggers a shadow model and a swap
python examples/serve_static.py         # serve a model over HTTP with version-tagged responses
```

```python
from stremm import (BoundedAdapter, Config, Gate, IdentityEncoder, Item, NoveltyReference,
                         Registry, Runtime, ServedModel, ServingPointer)
from stremm.wrappers import SklearnBatchAdapter

# wrap any model that has predict / clone / loss and either update (online) or fit (batch)
model = BoundedAdapter(SklearnBatchAdapter(my_sklearn_model), upper=1.5)
pointer = ServingPointer(ServedModel("v1", model, IdentityEncoder()))
runtime = Runtime(pointer, Registry("registry.db"), Config(), Gate(Config(), NoveltyReference().fit(X), 3))

pointer.current().model.predict(x)          # serving never waits for learning
runtime.feed(Item(id=1, x=x))               # new data
runtime.attach_label(1, y)                  # its label, whenever it arrives
```

## What is in it

| Part | What it does |
|---|---|
| Adapter contract | Any model with `predict`, `clone`, `loss`, and `update` or `fit` can be wrapped |
| Gate | Decides when an update is worth trying (loss drift, uncertainty, novelty) |
| Shadow trainer | Trains the copy in a separate process; replays data that arrived meanwhile |
| Validator | Promotes only if the copy is better by a statistical margin; allows rollback |
| Serving | One atomic pointer swap, warm-up first, version tag on every response |
| Registry | Append-only SQLite log of every trigger, version, and decision |
| Operator controls | Freeze, force rollback, require approval (HTTP API, key-protected) |
| Evaluation harness | Drift scenarios, baselines, ablations, statistics, reports |

## What the evidence says

A 10-seed pilot on synthetic SEA streams (`results/pilot/report.md`) found:

* Stremm recovers from drift **more slowly** than simply retraining right away, because
  collecting validation labels takes time. After an abrupt drift it needed about 1,650 items, against
  about 550 for detector plus blind retrain and about 600 for a native Hoeffding tree.
* The safety check did not pay for itself on this benchmark, because blind retraining was
  rarely harmful here. Its value should show where bad updates are costly (noisy or poisoned
  labels). **That has not been tested yet.**
* Two options help a lot after drift and are off by default: `candidate_init="fresh"` and
  `training_window="since_onset"`. The second hurts on short-lived (recurring) drift.
* On one CPU core, request latency during updates was 7 to 8 times the idle p99, caused by the
  control plane sharing the serving process, not by the swap. Run `benchmarks/swap_latency.py`
  on your own hardware.

Full details, caveats, and every negative result are in `docs/DEVELOPMENT_NOTES.md` and the
pilot report. Please do not cite the pilot as evidence about real-world streams.

## Limits

* Needs a stream of labelled data (labels may arrive late). Not designed for very large models.
* The statistical guarantee assumes independent data; streams are not. Treat it as a guard, not a
  proof.
* Model artefacts are stored with `pickle`. Only load from a registry directory you trust.
* No defence against poisoned data yet. The operator API is a development-grade key check.

## Reproduce the experiments

```bash
python -m stremm.evaluation.run --seeds 10 --out results/pilot      # about 15 minutes
python -m stremm.evaluation.report results/pilot
```

## Contributing, security, citing

See `CONTRIBUTING.md`, `SECURITY.md`, and `CITATION.cff`. Licensed under Apache-2.0.
