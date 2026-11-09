"""Run the pilot experiments and write ``runs.jsonl`` incrementally (resumable).

    python -m stremm.evaluation.run --seeds 10 --out results/pilot

Then:  python -m stremm.evaluation.report results/pilot
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .harness import run_once
from .scenarios import SCENARIOS
from .systems import ABLATIONS, REGISTRY

MAIN_SYSTEMS = ["static_lr", "periodic_lr", "detector_retrain_lr", "stremm_drift_only_lr",
                "stremm_composite_lr", "static_ht", "native_ht", "native_hat",
                "stremm_composite_ht",
                "stremm_composite_ht_fresh", "periodic_ht_fresh", "detector_retrain_ht_fresh",
                "stremm_composite_lr_onset", "stremm_composite_ht_fresh_onset",
                "detector_retrain_lr_onset", "detector_retrain_ht_fresh_onset"]
ABLATION_SYSTEMS = list(ABLATIONS)
ABLATION_SCENARIOS = ["abrupt", "none", "recurring"]


def plan(scenarios: list[str], systems: list[str] | None) -> list[tuple[str, str]]:
    out = []
    for sc in scenarios:
        names = systems or (MAIN_SYSTEMS + (ABLATION_SYSTEMS if sc in ABLATION_SCENARIOS else []))
        out.extend((sc, name) for name in names)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--out", default="results/pilot")
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    ap.add_argument("--systems", nargs="*", default=None)
    args = ap.parse_args(argv)
    for name in args.systems or []:
        if name not in REGISTRY:
            raise SystemExit(f"unknown system {name!r}; choose from {sorted(REGISTRY)}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "runs.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["scenario"], r["system"], r["seed"]))
    jobs = plan(args.scenarios, args.systems)
    total = len(jobs) * args.seeds
    count = 0
    started = time.time()
    with path.open("a") as fh:
        for seed in range(args.seed_offset, args.seed_offset + args.seeds):
            for scenario, system in jobs:
                count += 1
                if (scenario, system, seed) in done:
                    continue
                record = run_once(scenario, system, seed)
                fh.write(json.dumps(record) + "\n")
                fh.flush()
            print(f"seed {seed} done ({count}/{total}, {time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
