"""M1 demo: a SEA stream drifts at item 3,000 and Stremm trains and validates a shadow model.

Run:  python examples/drift_demo.py [sklearn|river]

The gate uses its default weights, threshold, and persistence. Its loss baseline is seeded
from held-out data, as it should be in practice.
"""

import sys
import time
from pathlib import Path

from sklearn.linear_model import LogisticRegression

from stremm import (
    BoundedAdapter,
    Config,
    Gate,
    IdentityEncoder,
    Item,
    NoveltyReference,
    Registry,
    Runtime,
    ServedModel,
    ServingPointer,
    sea_stream,
)
from stremm.wrappers import RiverAdapter, SklearnBatchAdapter


def main(kind: str = "sklearn") -> None:
    cfg = Config(window_size=100, loss_bound=1.5, buffer_cap=800, min_train_items=200,
                 validation_size=1000, delta=0.1, replay_size=100)
    train = list(sea_stream(2000, [(0, 8.0)], seed=1))
    if kind == "sklearn":
        model = SklearnBatchAdapter(LogisticRegression(max_iter=300))
        model.fit(train)
    else:
        from river import tree

        model = RiverAdapter(tree.HoeffdingTreeClassifier())
        model.update(train)
    model = BoundedAdapter(model, cfg.loss_bound)
    db = Path(f"drift_demo_{kind}.db")
    db.unlink(missing_ok=True)  # the registry is append-only, so start each demo run afresh
    registry = Registry(db, config_hash=cfg.hash(), seed=cfg.seed)
    registry.record("run_started", cfg.to_dict())
    pointer = ServingPointer(ServedModel("v1", model, IdentityEncoder()))
    gate = Gate(cfg, NoveltyReference().fit([x for x, _ in train]), n_features=3)
    holdout = list(sea_stream(1000, [(0, 8.0)], seed=7))
    gate.seed_loss_baseline([model.loss(x, y) for x, y in holdout])
    runtime = Runtime(pointer, registry, cfg, gate)
    start = time.time()
    for i, (x, y) in enumerate(sea_stream(9000, [(0, 8.0), (3000, 4.0)], seed=2)):
        while runtime.training_in_flight:  # a stream slower than training, as the design assumes
            runtime.poll()
            time.sleep(0.001)
        runtime.feed(Item(id=i, x=x, y=None))
        runtime.attach_label(i, y)  # labels arrive right after the item in this demo
    runtime.wait_idle()
    print(f"{kind}: champion {pointer.current().version}, stats {runtime.stats}, "
          f"{time.time() - start:.1f}s")
    for e in registry.events():
        if e["type"] in ("trigger", "validation", "promotion", "rejection", "job_aborted"):
            print(" ", e["type"], {k: v for k, v in e["payload"].items()
                                    if k in ("window", "mean_difference", "radius", "promote",
                                             "reason")})
    runtime.shutdown()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sklearn")
