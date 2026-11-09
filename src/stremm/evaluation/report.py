"""Summarise ``runs.jsonl`` into ``report.md``: tables, ablations, and prediction checks.

    python -m stremm.evaluation.report results/pilot
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .stats import auc, holm, mean_ci, paired_wilcoxon
from .systems import ABLATIONS

# (variant, reference) pairs for the design changes made after the first pilot
VARIANT_PAIRS = [
    ("stremm_composite_ht_fresh", "stremm_composite_ht"),  # train an incremental model afresh
    ("stremm_composite_lr_onset", "stremm_composite_lr"),  # train on data since the onset
    ("stremm_composite_ht_fresh_onset", "stremm_composite_ht_fresh"),
]
SCENARIO_ORDER = ("abrupt", "gradual", "recurring", "none", "abrupt_delay")

DELTA = 0.1  # error budget used by the pilot


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def by(runs: list[dict], scenario: str, system: str) -> dict[int, dict]:
    return {r["seed"]: r for r in runs if r["scenario"] == scenario and r["system"] == system}


def vals(rs: dict[int, dict], key: str, default: float = 0.0) -> list[float]:
    return [float(rs[s].get(key, default)) for s in sorted(rs)]


def fmt_ci(values: list[float], digits: int = 3, scale: float = 1.0) -> str:
    if not values:
        return "n/a"
    m, lo, hi = mean_ci([v * scale for v in values])
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, centre - half), min(1.0, centre + half)


def systems_in(runs: list[dict], scenario: str) -> list[str]:
    seen: list[str] = []
    for r in runs:
        if r["scenario"] == scenario and r["system"] not in seen:
            seen.append(r["system"])
    return seen


def main_table(runs: list[dict], scenario: str, systems: list[str]) -> list[str]:
    drift = scenario != "none"
    head = ["| system | seeds | accuracy overall | accuracy last 1000 |"]
    if drift:
        head[0] += " recovery items, median (censored) |"
    head[0] += " jobs | promotions | train items |"
    lines = head + ["|" + "---|" * (head[0].count("|") - 1)]
    for name in systems:
        rs = by(runs, scenario, name)
        if not rs:
            continue
        row = f"| {name} | {len(rs)} | {fmt_ci(vals(rs, 'acc_overall'))} | " \
              f"{fmt_ci(vals(rs, 'acc_last1000'))} |"
        if drift:
            rec = vals(rs, "recovery_items")
            cens = sum(1 for s in rs if rs[s].get("recovery_censored"))
            row += f" {np.median(rec):.0f} ({cens}/{len(rs)}) |"
        row += f" {np.mean(vals(rs, 'triggers')):.2f} | {np.mean(vals(rs, 'promotions')):.2f} |" \
               f" {np.mean(vals(rs, 'train_items')):.0f} |"
        lines.append(row)
    return lines


def ablation_table(runs: list[dict], scenario: str, base: str) -> list[str]:
    base_rs = by(runs, scenario, base)
    names = [n for n in ABLATIONS if by(runs, scenario, n)]
    rows, pvals = [], []
    for n in names:
        rs = by(runs, scenario, n)
        common = sorted(set(base_rs) & set(rs))
        p = paired_wilcoxon([base_rs[s]["acc_overall"] for s in common],
                            [rs[s]["acc_overall"] for s in common])
        pvals.append(p)
        rows.append((n, rs, common))
    adj = holm(pvals) if pvals else []
    lines = ["| ablation | seeds | d accuracy vs base (pp) | jobs | promotions | train items |"
             " Holm p |", "|---|---|---|---|---|---|---|"]
    for (n, rs, common), p_adj in zip(rows, adj, strict=True):
        d = [100 * (rs[s]["acc_overall"] - base_rs[s]["acc_overall"]) for s in common]
        lines.append(f"| {n} | {len(common)} | {fmt_ci(d, 2)} | {np.mean(vals(rs, 'triggers')):.2f}"
                     f" | {np.mean(vals(rs, 'promotions')):.2f} |"
                     f" {np.mean(vals(rs, 'train_items')):.0f} | {p_adj:.3f} |")
    b = base_rs
    lines.append(f"| *{base} (base)* | {len(b)} | 0 | {np.mean(vals(b, 'triggers')):.2f} |"
                 f" {np.mean(vals(b, 'promotions')):.2f} |"
                 f" {np.mean(vals(b, 'train_items')):.0f} | |")
    return lines


def variant_table(runs: list[dict], pairs: list[tuple[str, str]]) -> list[str]:
    """Paired accuracy and recovery differences, with Holm correction over all rows."""
    rows, pvals = [], []
    for variant, ref in pairs:
        for sc in SCENARIO_ORDER:
            v, r = by(runs, sc, variant), by(runs, sc, ref)
            common = sorted(set(v) & set(r))
            if not common:
                continue
            pvals.append(paired_wilcoxon([v[s_]["acc_overall"] for s_ in common],
                                         [r[s_]["acc_overall"] for s_ in common]))
            rows.append((variant, ref, sc, v, r, common))
    adj = holm(pvals) if pvals else []
    lines = ["| variant | vs | scenario | d accuracy (pp) | recovery median: variant vs reference |"
             " jobs | promotions | Holm p |", "|---|---|---|---|---|---|---|---|"]
    for (variant, ref, sc, v, r, common), p_adj in zip(rows, adj, strict=True):
        d = [100 * (v[s_]["acc_overall"] - r[s_]["acc_overall"]) for s_ in common]
        if sc == "none":
            rec = "n/a"
        else:
            rec = (f"{np.median([v[s_]['recovery_items'] for s_ in common]):.0f} vs "
                   f"{np.median([r[s_]['recovery_items'] for s_ in common]):.0f}")
        lines.append(f"| {variant} | {ref} | {sc} | {fmt_ci(d, 2)} | {rec} |"
                     f" {np.mean(vals(v, 'triggers')):.2f} vs {np.mean(vals(r, 'triggers')):.2f} |"
                     f" {np.mean(vals(v, 'promotions')):.2f} vs"
                     f" {np.mean(vals(r, 'promotions')):.2f} | {p_adj:.3f} |")
    return lines


def prediction_checks(runs: list[dict]) -> list[str]:
    out = ["| id | prediction (pilot threshold) | measured | status |", "|---|---|---|---|"]

    # P1: recovery of Stremm (incremental model) within 10% of the best specialised learner
    variants = {n: by(runs, "abrupt", n) for n in (
        "stremm_composite_ht", "stremm_composite_ht_fresh", "stremm_composite_ht_fresh_onset")}
    variants = {n: r for n, r in variants.items() if r}
    nat = {n: by(runs, "abrupt", n) for n in ("native_ht", "native_hat")}
    if variants and all(nat.values()):
        med = {n: float(np.median(vals(r, "recovery_items"))) for n, r in nat.items()}
        best = min(med.values())
        parts, ratios = [], []
        for n, r in variants.items():
            m = float(np.median(vals(r, "recovery_items")))
            cens = sum(1 for s in r if r[s].get("recovery_censored"))
            parts.append(f"{n} median {m:.0f} items ({cens}/{len(r)} censored), ratio "
                         f"{m / best if best > 0 else float('inf'):.2f}")
            ratios.append(m / best if best > 0 else float("inf"))
        status = "supported" if min(ratios) <= 1.10 else "refuted"
        out.append("| P1 | recovery within 10% of the best specialised learner | "
                   f"{'; '.join(parts)}; best native {best:.0f} "
                   f"({', '.join(f'{k} {v:.0f}' for k, v in med.items())}) | "
                   f"{status} (pilot, best variant) |")

    # P2: gating cuts updates by >= 50% with < 1 pp accuracy loss on the no-drift control
    gated, off = by(runs, "none", "stremm_composite_lr"), by(runs, "none", "stremm_gate_off")
    if gated and off:
        j_g, j_o = np.mean(vals(gated, "triggers")), np.mean(vals(off, "triggers"))
        common = sorted(set(gated) & set(off))
        loss_pp = 100 * np.mean([off[s]["acc_overall"] - gated[s]["acc_overall"] for s in common])
        cut = 1 - j_g / j_o if j_o > 0 else float("nan")
        ok = cut >= 0.5 and loss_pp < 1.0
        verdict = "supported" if ok else "refuted"
        out.append("| P2 | gating cuts jobs by >= 50% with < 1 pp accuracy loss (no-drift) | "
                   f"jobs {j_g:.2f} vs {j_o:.2f} gate-off (cut {100 * cut:.0f}%); accuracy of "
                   f"gated minus gate-off {-loss_pp:+.2f} pp | {verdict} (pilot) |")

    # P3: composite wastes fewer jobs than drift-only; AUC of S for validator acceptance >= 0.70
    scen = [s for s in ("abrupt", "gradual", "recurring", "none", "abrupt_delay")]
    comp_w, drift_w = [], []
    for sc in scen:
        c, d = by(runs, sc, "stremm_composite_lr"), by(runs, sc, "stremm_drift_only_lr")
        common = sorted(set(c) & set(d))
        comp_w += [c[s]["triggers"] - c[s]["promotions"] for s in common]
        drift_w += [d[s]["triggers"] - d[s]["promotions"] for s in common]
    scores, acc = [], []
    for r in runs:
        if r["system"] == "stremm_composite_lr":
            for t in r.get("trigger_details", []):
                scores.append(t["S"])
                acc.append(bool(t["accepted"]))
    a = auc(scores, acc)
    if comp_w:
        a_txt = "n/a (one class only)" if a is None else f"{a:.2f}"
        fewer = np.mean(comp_w) < np.mean(drift_w)
        ok = fewer and a is not None and a >= 0.70
        status = "supported" if ok else ("inconclusive" if a is None else "refuted")
        out.append("| P3 | composite gate wastes fewer jobs than drift-only and S has AUC >= 0.70 |"
                   f" wasted jobs per run {np.mean(comp_w):.2f} vs {np.mean(drift_w):.2f} "
                   f"(n={len(comp_w)}); AUC {a_txt} over {len(scores)} triggers "
                   f"({sum(acc)} accepted) | {status} (pilot) |")

    # P6: false-promotion rate on no-drift streams (compare tests)
    cells = []
    for name in ("stremm_composite_lr", "stremm_block_bootstrap", "stremm_no_bound",
                 "stremm_fixed_delta"):
        rs = by(runs, "none", name)
        if rs:
            k = sum(1 for s in rs if rs[s]["promotions"] > 0)
            p, lo, hi = wilson(k, len(rs))
            cells.append(f"{name} {k}/{len(rs)} = {p:.2f} [{lo:.2f}, {hi:.2f}]")
    if cells:
        out.append(f"| P6 | false-promotion rate near delta = {DELTA} on weakly dependent no-drift "
                   f"streams, above delta under strong dependence | runs with a promotion: "
                   f"{'; '.join(cells)}. Strong temporal dependence was not tested | "
                   f"inconclusive (pilot) |")

    out.append("| P4 | p99 latency within 20% of idle during update | measured by "
               "`benchmarks/swap_latency.py` (not in this report) | see README |")
    out.append("| P5 | non-incremental model, non-tabular stream | no non-tabular stream was run "
               "(no network access in the pilot environment) | not tested |")
    return out


def build_report(runs: list[dict]) -> str:
    seeds = sorted({r["seed"] for r in runs})
    lines = [
        "# Stremm pilot evaluation",
        "",
        f"Runs: {len(runs)} over {len(seeds)} seeds. Synthetic SEA streams only, 8,000 items, "
        "drift at item 3,000 (theta 8 to 4). Shadow training is synchronous in the harness, so "
        "T_t is zero and delays are in stream items. Pilot settings (delta 0.1, n = 1,000, "
        "R = 1.5) differ from the PRD defaults because an 8,000-item stream cannot supply "
        "about 2,800 validation labels per decision. Intervals are 95% bootstrap CIs over seeds. "
        "These are pilot results on one synthetic benchmark and are not evidence about real "
        "streams.",
        "",
        "Recovery = items after the drift until windowed accuracy (200 items) regains 95% of the "
        "pre-drift level; censored runs never recovered and are counted at the remaining "
        "stream length.",
        "",
    ]
    scenarios = [s for s in SCENARIO_ORDER if any(r["scenario"] == s for r in runs)]
    for sc in scenarios:
        names = systems_in(runs, sc)
        main = [n for n in names if n not in ABLATIONS]
        lines += [f"## Scenario: {sc}", ""] + main_table(runs, sc, main) + [""]
    for sc in ("abrupt", "none", "recurring"):
        if by(runs, sc, "stremm_composite_lr") and any(by(runs, sc, n) for n in ABLATIONS):
            lines += [f"## Ablations: {sc} (base = stremm_composite_lr)", ""]
            lines += ablation_table(runs, sc, "stremm_composite_lr") + [""]
    if any(by(runs, "abrupt", v) for v, _ in VARIANT_PAIRS):
        lines += ["## Design changes after the first pilot (paired, same seeds)", ""]
        lines += variant_table(runs, VARIANT_PAIRS) + [""]
    lines += ["## Prediction checks", ""] + prediction_checks(runs) + [""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    out_dir = Path(argv[0] if argv else "results/pilot")
    runs = load(out_dir / "runs.jsonl")
    text = build_report(runs)
    (out_dir / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
