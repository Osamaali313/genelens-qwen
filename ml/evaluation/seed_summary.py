"""Seed-to-seed variability of the tuned model on the frozen test split.

Reads every benchmarks/reports/hf/tuned_test*_metrics.json (the pre-declared primary seed 3407 is `tuned_test`,
replicates are `tuned_test_s<seed>`), reports each run, the mean and sample standard deviation of MCC, and the
pairwise prediction agreement between runs. All runs are reported; nothing is selected or dropped.
"""
import itertools
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "benchmarks" / "reports" / "hf"
PRED = ROOT / "benchmarks" / "predictions" / "hf"

runs = {}
for f in sorted(REP.glob("tuned_test*_metrics.json")):
    j = json.loads(f.read_text())
    name = j["name"]
    seed = "3407 (primary)" if name == "tuned_test" else name.rsplit("_s", 1)[1]
    runs[name] = {"seed": seed, "metrics": j["metrics"], "pred": pd.read_csv(PRED / f"{name}_predictions.csv")}

if len(runs) < 2:
    sys.exit("need at least two tuned_test*_metrics.json files")

mccs = [r["metrics"]["mcc"] for r in runs.values()]
aurocs = [r["metrics"]["auroc"] for r in runs.values()]
accs = [r["metrics"]["accuracy"] for r in runs.values()]

base = next(iter(runs.values()))["pred"]
for r in runs.values():
    if not (r["pred"]["sequence"].tolist() == base["sequence"].tolist()):
        sys.exit("prediction files are not row-aligned; refusing to compare")

pairs = []
for a, b in itertools.combinations(runs, 2):
    agree = float((runs[a]["pred"]["pred"].values == runs[b]["pred"]["pred"].values).mean())
    pairs.append({"a": a, "b": b, "prediction_agreement": agree})

out = {
    "generatedAt": datetime.now(timezone.utc).isoformat(),
    "n_runs": len(runs),
    "primary": "tuned_test (seed 3407, declared before any test scoring)",
    "runs": [{"name": n, "seed": r["seed"], "mcc": r["metrics"]["mcc"], "ci95_mcc": r["metrics"]["ci95"]["mcc"],
              "accuracy": r["metrics"]["accuracy"], "auroc": r["metrics"]["auroc"]} for n, r in runs.items()],
    "mcc_mean": statistics.mean(mccs),
    "mcc_sd_sample": statistics.stdev(mccs),
    "mcc_min": min(mccs),
    "mcc_max": max(mccs),
    "accuracy_mean": statistics.mean(accs),
    "auroc_mean": statistics.mean(aurocs),
    "pairwise": pairs,
    "note": "Few seeds: the SD is a rough indication of training variability, not a precise estimate.",
}
(ROOT / "benchmarks" / "reports" / "seed_summary.json").write_text(json.dumps(out, indent=2))

lines = ["# Seed variability (frozen test split, tuned model)", "",
         f"{len(runs)} training runs, same configuration, different seeds. All runs are listed; none were dropped.", "",
         "| Run | Seed | Test MCC [95% CI] | Accuracy | AUROC |", "|---|---|---|---|---|"]
for r in out["runs"]:
    lo, hi = r["ci95_mcc"]
    lines.append(f"| {r['name']} | {r['seed']} | {r['mcc']:.4f} [{lo:.3f}, {hi:.3f}] | {r['accuracy']:.4f} | {r['auroc']:.4f} |")
lines += ["", f"MCC mean **{out['mcc_mean']:.4f}**, sample SD {out['mcc_sd_sample']:.4f}, range "
              f"{out['mcc_min']:.4f} to {out['mcc_max']:.4f}.", "", "Pairwise prediction agreement:", ""]
for p in pairs:
    lines.append(f"* {p['a']} vs {p['b']}: {p['prediction_agreement']*100:.1f}%")
lines += ["", out["note"], ""]
(ROOT / "benchmarks" / "reports" / "seed_summary.md").write_text("\n".join(lines))
print("\n".join(lines))
