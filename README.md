# Stremm

[![CI](https://github.com/vaishnaviwangalwar-cpu/Stremm/actions/workflows/ci.yml/badge.svg)](https://github.com/vaishnaviwangalwar-cpu/Stremm/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

**Keep deployed ML models accurate under concept drift—without interrupting live predictions.**

Stremm separates **serving** from **learning**:

1. **Serve continuously** behind an atomic pointer (`ServingPointer`), tagging every response with its model and encoder version.
2. **Watch for drift** using a multi-signal gate (feature drift via ADWIN, sustained champion excess-loss CUSUM, predictive uncertainty, and micro-cluster novelty).
3. **Train in isolation** (`ShadowTrainer`) on a separate process with delta replay for labels that arrive mid-training—never touching the live model.
4. **Validate before swapping** using a paired statistical test (`PairedHoeffdingTest`, `BlockBootstrapTest`, or `MeanOnlyTest`), warm up the candidate, swap atomically, and monitor post-swap for automatic rollback.
5. **Audit everything** in an append-only SQLite registry (`Registry`) with content-hashed model snapshots (`ArtifactStore`).

> **Status: Research Prototype (`v0.3.0`)**
> Stremm has been evaluated on synthetic streams only and is **not production-hardened**. See [What the evidence says](#what-the-evidence-says) and [Known limits](#known-limits) before deploying on real workloads.

---

## Architecture at a glance

```text
  Incoming x ──▶ Predictor (lock-free ServingPointer) ──▶ Prediction + version tags
       │
       ▼
   Ingestion ──▶ Gate (D_feat, D_loss CUSUM, U, N)
                     │ triggered
                     ▼
               ShadowTrainer (separate worker process + delta replay)
                     │
                     ▼
               Validator (paired Hoeffding / block bootstrap on disjoint V)
                     │ passed
                     ▼
               Warm-up ──▶ Atomic Swap ──▶ Post-swap Monitor (auto-rollback)
                                                │
                                                ▼
                                     Append-only SQLite Registry
```

---

## Installation

Requires **Python 3.11+** (tested in CI on 3.11 and 3.12 across Linux, and verified locally on Windows):

```bash
git clone https://github.com/vaishnaviwangalwar-cpu/Stremm.git
cd Stremm
pip install -e ".[dev]"
```

Run lint and tests (`145` tests):

```bash
ruff check .
pytest
```

---

## Quick Start

### 1. Watch concept drift trigger a validated swap
```bash
python examples/drift_demo.py sklearn   # batch LogisticRegression retraining + swap
python examples/drift_demo.py river     # incremental HoeffdingTree shadow updates
```

### 2. Serve predictions & inspect the HTTP API
Start the server (keep this terminal running; press `Ctrl+C` to stop):
```bash
python examples/serve_static.py
```

Then open **`http://127.0.0.1:8000/docs`** in your browser, or query it from a second terminal:

- **Linux / macOS (`curl`)**:
  ```bash
  curl http://127.0.0.1:8000/status
  curl -X POST http://127.0.0.1:8000/predict \
    -H "content-type: application/json" \
    -d '{"x": [0.5, 0.2, -0.1]}'
  ```
- **Windows PowerShell**:
  ```powershell
  Invoke-RestMethod http://127.0.0.1:8000/status
  Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict `
    -ContentType "application/json" `
    -Body '{"x": [0.5, 0.2, -0.1]}' | ConvertTo-Json
  ```

### 3. Embed in Python
```python
from sklearn.linear_model import LogisticRegression
from stremm import (
    BoundedAdapter, Config, Gate, IdentityEncoder, Item,
    NoveltyReference, Predictor, Registry, Runtime, ServedModel, ServingPointer,
)
from stremm.wrappers import SklearnBatchAdapter

cfg = Config(
    window_size=100,
    loss_bound=1.5,
    validation_size=1000,
    candidate_init="clone",    # use "fresh" for incremental trees (e.g. River)
    training_window="buffer",  # or "since_onset" to focus on post-drift data
)

base = SklearnBatchAdapter(LogisticRegression(max_iter=300))
base.fit(initial_train_pairs)
model = BoundedAdapter(base, upper=cfg.loss_bound)

pointer = ServingPointer(ServedModel("v1", model, IdentityEncoder()))
predictor = Predictor(pointer)

gate = Gate(cfg, NoveltyReference(q=cfg.q).fit(X_ref), n_features=len(X_ref[0]))
gate.seed_loss_baseline([model.loss(x, y) for x, y in holdout_pairs])

with Registry("registry.db", config_hash=cfg.hash(), seed=cfg.seed) as registry:
    runtime = Runtime(pointer, registry, cfg, gate, predictor=predictor)
    try:
        pred = predictor.predict(x_new)          # non-blocking inference
        runtime.feed(Item(id=item_id, x=x_new))  # stream ingestion
        runtime.attach_label(item_id, y_true)    # delayed labels supported
        runtime.poll()
    finally:
        runtime.shutdown()
```

---

### Incremental PyTorch classification

Install the optional dependency with `pip install -e ".[torch]"`. Use a CPU float32
module that takes a batch of flat feature vectors and returns raw logits shaped
(batch size, number of classes). Labels are zero-based integer class indices.

```python
import torch
from stremm.adapter import validate_contract
from stremm.wrappers.torch_classifier import TorchClassifierAdapter

adapter = TorchClassifierAdapter(torch.nn.Linear(2, 2), lr=0.1)
batch = [([1., 0.], 1), ([0., 1.], 0)]
adapter.update(batch)
validate_contract(adapter, [1., 0.], 1, train_batch=batch)
```

Each update takes one SGD step. Prediction uses the highest logit and loss is
cross-entropy. Cloning copies the module so candidate training leaves the live
model alone. Use batches large enough for any training-time layers in your module.
Train a clone when serving predictions concurrently. The serving module stays in
evaluation mode while the clone updates.

## HTTP Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/predict` | Open | Predict on `{"x": [...]}` with version & latency tags |
| `GET` | `/status` | Open | Champion/retained version, swap count, runtime stats |
| `GET` | `/registry/export` | Open | Export append-only audit log as JSONL |
| `POST` | `/control/freeze` | `X-Operator-Key` | Pause or resume automated promotions |
| `POST` | `/control/rollback` | `X-Operator-Key` | Immediately revert to the retained previous champion |
| `POST` | `/control/approve` | `X-Operator-Key` | Approve or reject a candidate when `require_approval=True` |

---

## Core Modules

| Module | Responsibility |
|---|---|
| `adapter.py` & `wrappers/` | `ModelAdapter` contract (`predict`, `clone`, `loss`, `update`/`fit`, optional `uncertainty`/`fresh`), `BoundedAdapter`, and scikit-learn / River wrappers |
| `encoder.py` | Versioned shared feature representation (`Encoder`, `IdentityEncoder`) |
| `ingestion.py` | Windowing, bounded FIFO buffer, delayed-label join, disjoint `B` / `V` / `delta` routing, `ReplayReservoir` |
| `gate.py` | Composite drift gate (`D_feat` ADWIN, `D_loss` CUSUM, `U`, `N`) and `glr_onset` change-point estimator |
| `budget.py` | Concurrency limit and exponential cool-down backoff after failed/rolled-back cycles |
| `trainer.py` | Cross-platform isolated worker process (`ShadowTrainer`) and deterministic `InlineTrainer` |
| `validator.py` | Paired Hoeffding, block-bootstrap, and mean-only promotion & rollback tests |
| `serving.py` | Lock-free `ServingPointer`, `ServedModel`, and thread-safe `Predictor` |
| `registry.py` | Append-only SQLite `Registry` (trigger-enforced) and SHA-256-verified `ArtifactStore` |
| `evaluation/` | Drift scenarios, baselines, ablations, Wilcoxon/Holm statistics, and report generator |

---

## What the evidence says

A 10-seed pilot on synthetic SEA streams ([results/pilot/report.md](results/pilot/report.md)) found:

* **Validation trades speed for safety:** After abrupt drift, Stremm took ~1,650 items to recover (due to collecting validation labels) vs. ~550 for detector + blind retrain and ~600 for a native Hoeffding tree.
* **Blind retraining wasn't penalized on SEA:** On clean synthetic SEA streams, blind retraining rarely harmed accuracy, so the validation guard's value remains untested on noisy or poisoned label bursts.
* **Post-drift options matter:** `candidate_init="fresh"` and `training_window="since_onset"` substantially improved abrupt-drift recovery, though `since_onset` hurt on short-lived recurring drift.
* **In-process control plane latency:** On 1 CPU core, p99 serving latency rose 7–8× during updates due to GIL contention with the control plane—not the pointer swap itself.

See [docs/DEVELOPMENT_NOTES.md](docs/DEVELOPMENT_NOTES.md) for full details and negative results.

### Reproduce experiments & benchmarks
```bash
python -m stremm.evaluation.run --seeds 10 --out results/pilot   # ~15 min
python -m stremm.evaluation.report results/pilot
python benchmarks/swap_latency.py --rate 300 --threads 4
```

---

## Known limits

* **Labelled stream required:** Needs labelled feedback (delayed labels are supported). Not built for large deep-learning checkpoints.
* **Statistical assumptions:** The Hoeffding bound assumes i.i.d. differences; streams have temporal dependence, so treat the bound as a guard rather than a formal guarantee.
* **Serialization:** `ArtifactStore` uses `pickle` (verified by SHA-256 against the registry). Load only from directories you control.
* **Security & poisoning:** No adversarial/poisoning defence yet; `/control/*` uses a shared header key (`X-Operator-Key`) intended for development behind real auth/TLS.

---

## How to Contribute

Contributions, benchmarks, bug reports, and honest negative results are very welcome! Check [CONTRIBUTING.md](CONTRIBUTING.md) for ground rules.

High-impact areas looking for contributors:
- **Real-world & non-tabular drift benchmarks** (beyond synthetic SEA streams)
- **Label-noise / data-poisoning benchmarks** where blind retraining fails and validated promotion proves its value
- **New model adapters** (PyTorch, XGBoost/LightGBM, Vowpal Wabbit, etc.) validated with `validate_contract()`
- **Out-of-process control plane** separating gate/ingestion from the serving process to eliminate GIL interference

Workflow:
1. Fork the repo and create a feature branch from `main`.
2. Add tests for new behavior (and closed-form/known-case checks for statistical code).
3. Ensure `ruff check .` and `pytest` pass cleanly.
4. Open a pull request using the PR template.

---

## Citation & License

Licensed under [Apache-2.0](LICENSE). If you use Stremm in research, please cite [CITATION.cff](CITATION.cff).
