"""Phase 3 report: per-task dev/test comparison of GeneLens-Multi vs k-mer baseline vs published, rules R1-R3.

    python ml/multitask/make_comparison.py --split dev      # dev table (decisions R1/R2 are read from this)
    python ml/multitask/make_comparison.py --split test     # final table (after the single test pass)

Inputs : benchmarks/reports/multi/raw_<split>/{<split>_metrics.json,<split>_predictions_<task>.csv}
         benchmarks/reports/multi/baselines_kmer_<split>.json (+ baseline_kmer_<split>_<task>_predictions.csv)
         experiments/finetuning/run1_seed3407/run_manifest.json (R1 reference), tasks.json
Outputs: benchmarks/reports/multi/multi_comparison[_dev].{json,md}

Verdict vs published (pre-registered): published numbers are point values (mean of 3 seeds, no SD printed), so
  better  = our 95% CI lower bound  > the published DNABERT-2 value
  worse   = our 95% CI upper bound  < the published DNABERT-2 value
  on par  = otherwise
and the best published value among the 7 listed models is shown next to it.
R1: multi dev MCC on prom_core_all >= run1 dev MCC - 0.01.
R2: reported for every task (delta vs k-mer baseline with paired bootstrap CI), losses included.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mt_metrics import paired_delta_ci  # noqa: E402
from prompts_multi import load_registry  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "benchmarks" / "reports" / "multi"
R1_MARGIN = 0.01


def verdict(lo, hi, ref):
    return "better" if lo > ref else ("worse" if hi < ref else "on par")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    a = ap.parse_args()
    sp = a.split
    met = json.loads((REP / f"raw_{sp}" / f"{sp}_metrics.json").read_text())
    base = json.loads((REP / f"baselines_kmer_{sp}.json").read_text())
    run1 = json.loads((ROOT / "experiments" / "finetuning" / "run1_seed3407" / "run_manifest.json").read_text())
    run1_dev = run1["results_dev"]["qwen_lora_tuned"]["mcc"]
    rows, wins = [], {"better": 0, "on par": 0, "worse": 0}
    for t in load_registry()["tasks"]:
        tid, nc = t["id"], t["n_classes"]
        if tid not in met:
            rows.append({"task": tid, "status": "not evaluated / not in training scope"})
            continue
        m, b = met[tid], base.get(tid, {})
        pub = t["published_reference"]["values"]
        d2, best = pub["DNABERT2"] / 100, max(pub.values()) / 100
        lo, hi = m["ci95"]["mcc"]
        row = {"task": tid, "n": m["n"], "class_balance": t["class_balance"][sp],
               "multi_mcc": m["mcc"], "multi_mcc_ci95": [lo, hi], "multi_macro_f1": m["macro_f1"],
               "kmer_mcc": b.get("kmer_full_pool", {}).get("mcc"),
               "kmer_mcc_ci95": b.get("kmer_full_pool", {}).get("ci95", {}).get("mcc"),
               "published_dnabert2_mcc": d2, "published_best_listed_mcc": best,
               "published_NT2500M_multi_mcc": pub["NT_2500M_multi"] / 100,
               "delta_vs_dnabert2": m["mcc"] - d2, "delta_vs_best_listed": m["mcc"] - best,
               "verdict_vs_published": verdict(lo, hi, d2)}
        wins[row["verdict_vs_published"]] += 1
        pm = REP / f"raw_{sp}" / f"{sp}_predictions_{tid}.csv"
        pb = REP / f"baseline_kmer_{sp}_{tid}_predictions.csv"
        if b and pm.exists() and pb.exists():
            ours, theirs = pd.read_csv(pm), pd.read_csv(pb)
            assert list(ours.sequence) == list(theirs.sequence), tid
            dd = paired_delta_ci(ours.label, theirs.pred, ours.pred, nc, reps=1000)
            row["delta_vs_kmer"] = dd["delta_b_minus_a"]
            row["delta_vs_kmer_ci95"] = dd["ci95"]
            row["R2_vs_kmer"] = "better" if dd["ci95"][0] > 0 else ("worse" if dd["ci95"][1] < 0 else "on par")
        if tid == "prom_core_all":
            row["run1_dev_mcc"] = run1_dev
            row["R1_threshold"] = run1_dev - R1_MARGIN
            if sp == "dev":
                row["R1_pass"] = bool(m["mcc"] >= run1_dev - R1_MARGIN)
        rows.append(row)
    out = {"split": sp, "rules": {"R1_margin": R1_MARGIN, "verdict": "CI vs published DNABERT-2 point value"},
           "verdict_counts": wins, "tasks": rows}
    suffix = "" if sp == "test" else "_dev"
    (REP / f"multi_comparison{suffix}.json").write_text(json.dumps(out, indent=1))
    lines = [f"# GeneLens-Multi vs k-mer baseline vs published ({sp} split)", "",
             "MCC (multiclass for splice). Published = DNABERT-2 paper Table 6 (x0.01); point values, mean of 3 seeds, "
             "no SD printed. Verdict compares our 95% CI with the published DNABERT-2 value. Research use only.", "",
             "| task | n | balance | k-mer MCC | multi MCC [95% CI] | d vs k-mer [CI] | DNABERT-2 | best listed | d vs DNABERT-2 | verdict |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "multi_mcc" not in r:
            lines.append(f"| {r['task']} | - | - | - | - | - | - | - | - | {r['status']} |")
            continue
        bal = "/".join(str(v) for _, v in sorted(r["class_balance"].items()))
        dk = (f"{r['delta_vs_kmer']:+.3f} [{r['delta_vs_kmer_ci95'][0]:+.3f},{r['delta_vs_kmer_ci95'][1]:+.3f}]"
              if "delta_vs_kmer" in r else "-")
        km = f"{r['kmer_mcc']:.3f}" if r["kmer_mcc"] is not None else "-"
        lines.append(f"| {r['task']} | {r['n']} | {bal} | {km} | {r['multi_mcc']:.3f} [{r['multi_mcc_ci95'][0]:.3f},"
                     f"{r['multi_mcc_ci95'][1]:.3f}] | {dk} | {r['published_dnabert2_mcc']:.3f} | "
                     f"{r['published_best_listed_mcc']:.3f} | {r['delta_vs_dnabert2']:+.3f} | {r['verdict_vs_published']} |")
    lines += ["", f"Verdict counts vs DNABERT-2: {wins}"]
    core = next((r for r in rows if r["task"] == "prom_core_all" and "multi_mcc" in r), None)
    if core:
        lines.append(f"R1 (prom_core_all): multi {core['multi_mcc']:.4f} vs run1 dev {core['run1_dev_mcc']:.4f} "
                     f"(threshold {core['R1_threshold']:.4f})"
                     + (f" -> {'PASS' if core.get('R1_pass') else 'FAIL'}" if sp == "dev" else ""))
    (REP / f"multi_comparison{suffix}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
