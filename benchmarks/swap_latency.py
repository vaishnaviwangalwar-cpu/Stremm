"""Serving latency while the runtime ingests, trains, and swaps (NFR-1, prediction P4).

Three phases, each with the same open-loop request load (Poisson arrivals, timed from the
scheduled arrival):

  idle      requests only
  ingest    requests while a stationary stream is ingested and scored (no job)
  update    requests while a drifting stream triggers a job, a promotion, and the swap

NFR-1 asks for the p99 during training and swap to be at most 20% above idle. The number
depends on the machine: with one core, the serving threads, the control thread, and the
worker process all compete. Always report ``cpus`` with the result.

Run:  python benchmarks/swap_latency.py [--rate 300] [--threads 4] [--switch-interval 0.005]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

from river import tree  # noqa: F401  (imported so a spawned worker can unpickle River models)
from sklearn.linear_model import LogisticRegression

from stremm import (
    BoundedAdapter,
    Config,
    Gate,
    IdentityEncoder,
    Item,
    NoveltyReference,
    Predictor,
    Registry,
    Runtime,
    ServedModel,
    ServingPointer,
    sea_stream,
)
from stremm.loadtest import LoadGenerator, summarise
from stremm.wrappers import SklearnBatchAdapter

PROBE = [3.0, 2.0, 1.0]


def build():
    cfg = Config(window_size=100, loss_bound=1.5, buffer_cap=800, min_train_items=200,
                 validation_size=1000, delta=0.1, replay_size=100, rollback_window=0)
    train = list(sea_stream(2000, [(0, 8.0)], seed=1))
    model = SklearnBatchAdapter(LogisticRegression(max_iter=300))
    model.fit(train)
    model = BoundedAdapter(model, cfg.loss_bound)
    gate = Gate(cfg, NoveltyReference().fit([x for x, _ in train]), n_features=3)
    gate.seed_loss_baseline([model.loss(x, y) for x, y in sea_stream(1000, [(0, 8.0)], seed=7)])
    registry = Registry()
    pointer = ServingPointer(ServedModel("v1", model, IdentityEncoder()))
    predictor = Predictor(pointer)
    runtime = Runtime(pointer, registry, cfg, gate, predictor=predictor)
    return runtime, predictor, registry


def stream(runtime, thetas, n, items_per_s, stop_when=None):
    """Feed a paced labelled stream; wait while the worker trains (a slow stream)."""
    for i, (x, y) in enumerate(sea_stream(n, thetas, seed=2)):
        while runtime.training_in_flight:
            runtime.poll()
            time.sleep(0.001)
        runtime.feed(Item(id=i, x=x, y=None))
        runtime.attach_label(i, y)
        if i % 100 == 99:
            time.sleep(100 / items_per_s)
            if stop_when and stop_when():
                return


def run_phase(name, rate, threads, work):
    runtime, predictor, registry = build()
    gen = LoadGenerator(lambda: predictor.predict(PROBE), rate, threads).start()
    time.sleep(0.5)  # let the generator reach steady state
    work(runtime, registry)
    samples = gen.stop()
    runtime.shutdown()
    return samples, registry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=300.0, help="requests per second, total")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--idle-seconds", type=float, default=5.0)
    ap.add_argument("--items-per-s", type=float, default=2000.0)
    ap.add_argument("--switch-interval", type=float, default=None,
                    help="sys.setswitchinterval value in seconds (default: Python's 0.005)")
    ap.add_argument("--out", default="swap_latency_results.json")
    args = ap.parse_args()
    if args.switch_interval:
        sys.setswitchinterval(args.switch_interval)

    results: dict = {
        "env": {"cpus": os.cpu_count(), "python": platform.python_version(),
                "platform": platform.platform(), "rate": args.rate, "threads": args.threads,
                "switch_interval": sys.getswitchinterval()},
    }

    idle, _ = run_phase("idle", args.rate, args.threads,
                        lambda rt, reg: time.sleep(args.idle_seconds))
    results["idle"] = summarise(idle).__dict__

    ingest, _ = run_phase("ingest", args.rate, args.threads,
                          lambda rt, reg: stream(rt, [(0, 8.0)], 6000, args.items_per_s))
    results["ingest"] = summarise(ingest).__dict__

    holder: dict = {}

    def update_work(rt, reg):
        stream(rt, [(0, 8.0), (3000, 4.0)], 12000, args.items_per_s,
               stop_when=lambda: rt.stats["promotions"] > 0)
        rt.wait_idle()
        time.sleep(1.0)
        holder["promotion_ts"] = next(reg.events("promotion"))["ts"] if reg.count(
            "promotion") else None
        holder["stats"] = dict(rt.stats)

    update, _ = run_phase("update", args.rate, args.threads, update_work)
    results["update"] = summarise(update).__dict__
    results["update_runtime_stats"] = holder.get("stats")
    ts = holder.get("promotion_ts")
    if ts:
        results["swap_window_pm250ms"] = summarise(update, ts - 0.25, ts + 0.25).__dict__

    base = results["idle"]["p99_ms"]
    for key in ("ingest", "update", "swap_window_pm250ms"):
        if key in results:
            results[key]["p99_vs_idle"] = results[key]["p99_ms"] / base
    results["nfr1_target_p99_ratio_max"] = 1.20
    results["nfr1_met_during_update"] = results["update"]["p99_vs_idle"] <= 1.20

    print(f"cpus={results['env']['cpus']} python={results['env']['python']} "
          f"switch_interval={results['env']['switch_interval']}")
    print(f"{'phase':22s}{'n':>7s}{'err':>5s}{'p50 ms':>9s}{'p99 ms':>9s}{'p99.9':>9s}"
          f"{'max':>9s}{'p99/idle':>10s}")
    for key in ("idle", "ingest", "update", "swap_window_pm250ms"):
        if key in results:
            r = results[key]
            ratio = r.get("p99_vs_idle", 1.0)
            print(f"{key:22s}{r['count']:7d}{r['errors']:5d}{r['p50_ms']:9.2f}{r['p99_ms']:9.2f}"
                  f"{r['p999_ms']:9.2f}{r['max_ms']:9.2f}{ratio:10.2f}")
    print("update runtime stats:", results["update_runtime_stats"])
    print("NFR-1 (p99 within 20% of idle during update):",
          "met" if results["nfr1_met_during_update"] else "NOT met")
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
