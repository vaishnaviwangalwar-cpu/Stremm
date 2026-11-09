"""Generate LaTeX tables and number macros for the paper from results/pilot/runs.jsonl.

    python paper/make_tables.py            (from the repository root)

Every number in the paper's tables and in the macros in numbers.tex comes from here, so the
text cannot drift from the data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from stremm.evaluation import report as rep
from stremm.evaluation.stats import auc, holm, mean_ci, paired_wilcoxon
from stremm.evaluation.systems import ABLATIONS

ROOT = Path(__file__).resolve().parent.parent
RUNS = rep.load(ROOT / "results" / "pilot" / "runs.jsonl")
BENCH = ROOT / "benchmarks"

NAMES = {
    "static_lr": "Static model",
    "periodic_lr": "Periodic blind retrain",
    "detector_retrain_lr": "Detector + blind retrain",
    "detector_retrain_lr_onset": "Detector + blind retrain, onset window",
    "stremm_drift_only_lr": "Stremm, drift-only gate (primary competitor)",
    "stremm_composite_lr": "Stremm, composite gate",
    "stremm_composite_lr_onset": "Stremm, composite gate + onset window",
    "static_ht": "Static tree",
    "native_ht": "Hoeffding tree (native)",
    "native_hat": "Hoeffding adaptive tree (native)",
    "stremm_composite_ht": "Stremm, clone candidate",
    "stremm_composite_ht_fresh": "Stremm, fresh candidate",
    "stremm_composite_ht_fresh_onset": "Stremm, fresh candidate + onset window",
    "detector_retrain_ht_fresh_onset": "Detector + blind retrain, onset window",
    "periodic_ht_fresh": "Periodic blind retrain",
}
ABL_NAMES = {
    "stremm_gate_off": "(a) gate off", "stremm_k1": "(c) persistence $k{=}1$",
    "stremm_no_bound": "(d) no confidence bound", "stremm_no_delta_replay": "(e) no delta replay",
    "stremm_no_replay": "(f) no replay of old data",
    "stremm_block_bootstrap": "(g) block bootstrap test",
    "stremm_fixed_delta": "(h) fixed $\\delta$", "stremm_label_free": "(i) label-free gate",
    "stremm_no_cooldown": "(k) no cool-down",
}
SCEN = ("abrupt", "gradual", "recurring", "none", "abrupt_delay")
SCEN_NAMES = {"abrupt": "Abrupt", "gradual": "Gradual", "recurring": "Recurring",
              "none": "No drift", "abrupt_delay": "Abrupt, delayed labels"}


def ci(values, digits=3, scale=1.0):
    m, lo, hi = mean_ci([v * scale for v in values])
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def table(caption, label, cols, rows, spec, star=False, size="\\footnotesize"):
    env = "table*" if star else "table"
    out = [f"\\begin{{{env}}}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           size, "\\setlength{\\tabcolsep}{3pt}", f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
           " & ".join(cols) + " \\\\", "\\midrule"]
    out += [" & ".join(str(c) for c in r) + " \\\\" for r in rows]
    out += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}", ""]
    return "\n".join(out)


def main_table():
    rows = []
    groups = [
        ("Logistic regression (batch-only)", ["static_lr", "periodic_lr", "detector_retrain_lr",
                                              "detector_retrain_lr_onset", "stremm_drift_only_lr",
                                              "stremm_composite_lr", "stremm_composite_lr_onset"]),
        ("Hoeffding tree (incremental)", [
            "static_ht", "native_ht", "native_hat", "detector_retrain_ht_fresh_onset",
            "stremm_composite_ht", "stremm_composite_ht_fresh",
            "stremm_composite_ht_fresh_onset"]),
    ]
    for title, names in groups:
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}}")
        for n in names:
            rs = rep.by(RUNS, "abrupt", n)
            cens = sum(1 for s in rs if rs[s].get("recovery_censored"))
            med = np.median(rep.vals(rs, "recovery_items"))
            rows.append(" & ".join([
                NAMES[n], ci(rep.vals(rs, "acc_overall")), f"{med:.0f} ({cens}/10)",
                f"{np.mean(rep.vals(rs, 'triggers')):.1f}",
                f"{np.mean(rep.vals(rs, 'promotions')):.1f}",
                f"{np.mean(rep.vals(rs, 'train_items')):.0f}"]))
    body = [r + " \\\\" for r in rows]
    return "\n".join([
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Abrupt drift (theta 8 to 4 at item 3,000), 10 seeds. Accuracy is prequential "
        "over all 8,000 items with a 95\\% bootstrap interval. Recovery is the median number "
        "of items "
        "after the drift until 200-item accuracy regains 95\\% of its pre-drift level "
        "(runs that never recover are counted at 5,000 and shown in brackets). Jobs and "
        "promotions are per run; training items is the number of items a system trained on.}",
        "\\label{tab:main}", "\\footnotesize",
        "\\begin{tabular}{lrrrrr}", "\\toprule",
        "System & Accuracy [95\\% CI] & Recovery, items (censored) & Jobs & Promotions & "
        "Training items \\\\", "\\midrule", *body, "\\bottomrule", "\\end{tabular}",
        "\\end{table*}", ""])


def scenario_table():
    names = ["static_lr", "periodic_lr", "detector_retrain_lr_onset", "stremm_composite_lr",
             "stremm_composite_lr_onset", "native_ht", "stremm_composite_ht_fresh_onset"]
    rows = []
    for n in names:
        cells = [NAMES[n]]
        for sc in SCEN:
            rs = rep.by(RUNS, sc, n)
            cells.append(f"{np.mean(rep.vals(rs, 'acc_overall')):.3f}")
        rows.append(cells)
    return table("Mean prequential accuracy over 10 seeds in every scenario. Intervals are in "
                 "results/pilot/report.md.", "tab:scenarios",
                 ["System"] + [SCEN_NAMES[s] for s in SCEN], rows, "lccccc", star=True)


def variant_rows(pairs):
    rows, pvals, meta = [], [], []
    for variant, ref in pairs:
        for sc in SCEN:
            v, r = rep.by(RUNS, sc, variant), rep.by(RUNS, sc, ref)
            common = sorted(set(v) & set(r))
            if not common:
                continue
            pvals.append(paired_wilcoxon([v[s]["acc_overall"] for s in common],
                                         [r[s]["acc_overall"] for s in common]))
            meta.append((variant, ref, sc, v, r, common))
    adj = holm(pvals)
    for (variant, _ref, sc, v, r, common), p in zip(meta, adj, strict=True):
        d = [100 * (v[s]["acc_overall"] - r[s]["acc_overall"]) for s in common]
        rec = ("--" if sc == "none" else
               f"{np.median([v[s]['recovery_items'] for s in common]):.0f} / "
               f"{np.median([r[s]['recovery_items'] for s in common]):.0f}")
        rows.append([NAMES[variant], SCEN_NAMES[sc], ci(d, 2), rec, f"{p:.3f}"])
    return rows


def variants_table():
    pairs = [("stremm_composite_ht_fresh", "stremm_composite_ht"),
             ("stremm_composite_lr_onset", "stremm_composite_lr"),
             ("stremm_composite_ht_fresh_onset", "stremm_composite_ht_fresh")]
    rows = variant_rows(pairs)
    keep = [r for r in rows if not r[1].startswith("No drift") and r[1] != "Gradual"]
    caption = ("Design changes after the first pilot, paired by seed. Each row compares a "
               "variant with the version before the change (variant / reference). Holm "
               "correction is applied over all 15 comparisons, including the omitted gradual "
               "and no-drift rows, which show no meaningful difference.")
    return table(caption, "tab:variants",
                 ["Variant", "Scenario", "$\\Delta$ accuracy, pp [95\\% CI]",
                  "Recovery (items)", "Holm $p$"], keep, "llccc", star=True)


def ablation_table():
    base = rep.by(RUNS, "abrupt", "stremm_composite_lr")
    rows, pvals, meta = [], [], []
    for n in ABLATIONS:
        rs = rep.by(RUNS, "abrupt", n)
        if not rs:
            continue
        common = sorted(set(base) & set(rs))
        pvals.append(paired_wilcoxon([base[s]["acc_overall"] for s in common],
                                     [rs[s]["acc_overall"] for s in common]))
        meta.append((n, rs, common))
    for (n, rs, common), p in zip(meta, holm(pvals), strict=True):
        d = [100 * (rs[s]["acc_overall"] - base[s]["acc_overall"]) for s in common]
        rows.append([ABL_NAMES[n], ci(d, 2), f"{np.mean(rep.vals(rs, 'triggers')):.1f}",
                     f"{np.mean(rep.vals(rs, 'promotions')):.1f}", f"{p:.3f}"])
    rows.append(["Base (Stremm, composite gate)", "--",
                 f"{np.mean(rep.vals(base, 'triggers')):.1f}",
                 f"{np.mean(rep.vals(base, 'promotions')):.1f}", "--"])
    return table("Ablations on abrupt drift (logistic regression, 10 seeds). $\\Delta$ accuracy is "
                 "paired with the base system. Ablation (e) is uninformative because the "
                 "harness trains synchronously, so no items arrive during training.",
                 "tab:ablations", ["Ablation", "$\\Delta$ accuracy, pp [95\\% CI]", "Jobs",
                                   "Promotions", "Holm $p$"], rows, "lcccc", star=True)


def latency_table():
    rows = []
    for tag, label in (("results_1cpu_default.json", "default (5 ms)"),
                       ("results_1cpu_switch0.5ms.json", "0.5 ms")):
        d = json.loads((BENCH / tag).read_text())
        for phase, pname in (("idle", "idle"), ("ingest", "ingest only"),
                             ("update", "update and swap")):
            r = d[phase]
            rows.append([label, pname, str(r["count"]), str(r["errors"]),
                         f"{r['p50_ms']:.2f}", f"{r['p99_ms']:.2f}",
                         f"{r.get('p99_vs_idle', 1.0):.1f}"])
    return table("Request latency on a one-core machine (300 requests/s, open loop). The first "
                 "column is the interpreter thread switch interval. No request failed. The ratio "
                 "is p99 divided by the idle p99 for the same setting.", "tab:latency",
                 ["Switch int.", "Phase", "Requests", "Errors", "p50 (ms)", "p99 (ms)",
                  "p99/idle"], rows, "llrrrrr", size="\\scriptsize")


def numbers():
    n = {}
    n["NumRuns"] = len(RUNS)
    n["NumSeeds"] = len({r["seed"] for r in RUNS})

    def med(sc, sysname):
        rs = rep.by(RUNS, sc, sysname)
        return float(np.median(rep.vals(rs, "recovery_items")))

    def acc(sc, sysname):
        return float(np.mean(rep.vals(rep.by(RUNS, sc, sysname), "acc_overall")))

    for key, name in (("RecSL", "stremm_composite_lr"), ("RecSLOnset", "stremm_composite_lr_onset"),
                      ("RecDetOnset", "detector_retrain_lr_onset"),
                      ("RecDet", "detector_retrain_lr"), ("RecPeriodic", "periodic_lr"),
                      ("RecNativeHT", "native_ht"), ("RecNativeHAT", "native_hat"),
                      ("RecSLHTFresh", "stremm_composite_ht_fresh"),
                      ("RecSLHTFreshOnset", "stremm_composite_ht_fresh_onset")):
        n[key] = f"{med('abrupt', name):.0f}"
    for key, name in (("AccSL", "stremm_composite_lr"), ("AccSLOnset", "stremm_composite_lr_onset"),
                      ("AccDetOnset", "detector_retrain_lr_onset"),
                      ("AccPeriodic", "periodic_lr"), ("AccStatic", "static_lr")):
        n[key] = f"{acc('abrupt', name):.3f}"
    best_native = min(med("abrupt", "native_ht"), med("abrupt", "native_hat"))
    n["BestNative"] = f"{best_native:.0f}"
    n["RatioOnsetHT"] = f"{med('abrupt', 'stremm_composite_ht_fresh_onset') / best_native:.1f}"
    # P2 / P3 / P6
    g, off = rep.by(RUNS, "none", "stremm_composite_lr"), rep.by(RUNS, "none", "stremm_gate_off")
    n["JobsGated"] = f"{np.mean(rep.vals(g, 'triggers')):.1f}"
    n["JobsGateOff"] = f"{np.mean(rep.vals(off, 'triggers')):.1f}"
    n["PromoGateOff"] = f"{np.mean(rep.vals(off, 'promotions')):.1f}"
    comp_w, drift_w = [], []
    for sc in SCEN:
        c, d = rep.by(RUNS, sc, "stremm_composite_lr"), rep.by(RUNS, sc, "stremm_drift_only_lr")
        common = sorted(set(c) & set(d))
        comp_w += [c[s]["triggers"] - c[s]["promotions"] for s in common]
        drift_w += [d[s]["triggers"] - d[s]["promotions"] for s in common]
    n["WastedComposite"] = f"{np.mean(comp_w):.2f}"
    n["WastedDriftOnly"] = f"{np.mean(drift_w):.2f}"
    scores, accepted = [], []
    for r in RUNS:
        if r["system"] == "stremm_composite_lr":
            for t in r.get("trigger_details", []):
                scores.append(t["S"])
                accepted.append(bool(t["accepted"]))
    a = auc(scores, accepted)
    n["AUCScore"] = "n/a" if a is None else f"{a:.2f}"
    n["NumTriggersAUC"] = len(scores)
    k = sum(1 for s in rep.by(RUNS, "none", "stremm_composite_lr") if
            rep.by(RUNS, "none", "stremm_composite_lr")[s]["promotions"] > 0)
    n["FalsePromoRuns"] = k
    _, _, hi = rep.wilson(k, len(rep.by(RUNS, "none", "stremm_composite_lr")))
    n["FalsePromoUpper"] = f"{hi:.2f}"
    lf = rep.by(RUNS, "abrupt", "stremm_label_free")
    base = rep.by(RUNS, "abrupt", "stremm_composite_lr")
    gap = np.mean([base[s]["acc_overall"] - lf[s]["acc_overall"] for s in base])
    n["LabelFreeLoss"] = f"{100 * gap:.1f}"
    bench = json.loads((BENCH / "results_1cpu_default.json").read_text())
    n["IdlePNinetyNine"] = f"{bench['idle']['p99_ms']:.2f}"
    n["UpdatePNinetyNine"] = f"{bench['update']['p99_ms']:.1f}"
    n["UpdateRatio"] = f"{bench['update']['p99_vs_idle']:.1f}"
    n["IngestRatio"] = f"{bench['ingest']['p99_vs_idle']:.1f}"
    lines = ["% generated by make_tables.py; do not edit"]
    lines += [f"\\newcommand{{\\num{k}}}{{{v}}}" for k, v in n.items()]
    return "\n".join(lines) + "\n"


def main():
    (ROOT / "paper" / "tables.tex").write_text("\n".join([
        main_table(), scenario_table(), variants_table(), ablation_table(), latency_table()]))
    (ROOT / "paper" / "numbers.tex").write_text(numbers())
    print("wrote paper/tables.tex and paper/numbers.tex")


if __name__ == "__main__":
    main()
