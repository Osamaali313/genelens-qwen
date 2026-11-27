"""Seed-to-seed variability of the v2-spaced model on the frozen test split, and its paired comparison with run1.

Reads benchmarks/reports/hf/{tuned_v2_test,tuned_v2_test_s1,tuned_v2_test_s2}_metrics.json (v2-spaced, seeds 3407/1/2;
the pre-registered primary is `tuned_v2_test`) and the matching run1 files {tuned_test,tuned_test_s1,tuned_test_s2}
(seeds 3407/1/2). Reports each run, the mean and sample SD of MCC, pairwise prediction agreement, the paired
stratified bootstrap of the MCC difference v2 - run1 for each matching seed, and for the pooled mean (mean MCC of the
three v2 seeds minus mean MCC of the three run1 seeds, all six prediction vectors resampled with the SAME rows in each
replicate, as in ml/genelens/metrics.py). All runs are reported; nothing is selected or dropped.

The names `tuned_v2_test*` are deliberately NOT matched by the `tuned_test*_metrics.json` glob used by seed_summary.py.
Only the three v2 names listed below are read, so unrelated files can never leak in.
"""
import itertools
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
from genelens.metrics import _count_metrics, _stratified_indices, mcnemar_exact, paired_bootstrap_delta  # noqa: E402

REP = ROOT / "benchmarks" / "reports" / "hf"
PRED = ROOT / "benchmarks" / "predictions" / "hf"
EXP = ROOT / "experiments" / "finetuning"

V2 = [("tuned_v2_test", "3407"), ("tuned_v2_test_s1", "1"), ("tuned_v2_test_s2", "2")]
RUN1 = {"3407": "tuned_test", "1": "tuned_test_s1", "2": "tuned_test_s2"}
MANIFESTS = {"tuned_v2_test": "run_v2_spaced", "tuned_v2_test_s1": "run_v2_spaced_seed1",
             "tuned_v2_test_s2": "run_v2_spaced_seed2", "tuned_test": "run1_seed3407",
             "tuned_test_s1": "run_seed1", "tuned_test_s2": "run_seed2"}
REPS, SEED = 2000, 3407


def load(name):
    j = json.loads((REP / f"{name}_metrics.json").read_text())
    assert j["name"] == name, (name, j["name"])
    p = pd.read_csv(PRED / f"{name}_predictions.csv")
    mf = EXP / MANIFESTS[name] / "run_manifest.json"
    gpu = json.loads(mf.read_text()).get("gpu", "not recorded") if mf.exists() else "manifest not found"
    return {"metrics": j["metrics"], "pred": p, "gpu": gpu}


v2 = {n: {**load(n), "seed": s} for n, s in V2}
run1 = {n: {**load(n), "seed": s} for s, n in RUN1.items()}
everything = {**v2, **run1}

base = next(iter(v2.values()))["pred"]
for n, r in everything.items():
    if r["pred"]["sequence"].tolist() != base["sequence"].tolist() or r["pred"]["label"].tolist() != base["label"].tolist():
        sys.exit(f"{n}: prediction file is not row-aligned with the others; refusing to compare")
y = base["label"].to_numpy(dtype=int)


def preds(name):
    return everything[name]["pred"]["pred"].to_numpy(dtype=int)


mccs = [r["metrics"]["mcc"] for r in v2.values()]
run1_mccs = [r["metrics"]["mcc"] for r in run1.values()]

pairwise = [{"a": a, "b": b, "prediction_agreement": float((preds(a) == preds(b)).mean())}
            for a, b in itertools.combinations(v2, 2)]
cross = [{"v2": n, "run1": RUN1[r["seed"]], "prediction_agreement": float((preds(n) == preds(RUN1[r["seed"]])).mean())}
         for n, r in v2.items()]

per_seed = []
for n, r in v2.items():
    r1 = RUN1[r["seed"]]
    d = paired_bootstrap_delta(y, preds(r1), preds(n), "mcc", reps=REPS, seed=SEED)
    mc = mcnemar_exact(y, preds(r1), preds(n))
    per_seed.append({"seed": r["seed"], "v2": n, "run1": r1, "v2_mcc": r["metrics"]["mcc"],
                     "run1_mcc": run1[r1]["metrics"]["mcc"], "delta_v2_minus_run1": d["delta_b_minus_a"],
                     "ci95": d["ci95"], "reps": d["reps"], "mcnemar_p": mc["p_value"],
                     "run1_only_correct": mc["a_only_correct"], "v2_only_correct": mc["b_only_correct"]})

# pooled: same stratified resample applied to all six vectors in each replicate
rng = np.random.default_rng(SEED)
v2_p = [preds(n) for n in v2]
r1_p = [preds(n) for n in run1]
deltas = []
for _ in range(REPS):
    i = _stratified_indices(y, rng)
    deltas.append(np.mean([_count_metrics(y[i], p[i])["mcc"] for p in v2_p])
                  - np.mean([_count_metrics(y[i], p[i])["mcc"] for p in r1_p]))
pooled_point = float(np.mean([_count_metrics(y, p)["mcc"] for p in v2_p])
                     - np.mean([_count_metrics(y, p)["mcc"] for p in r1_p]))
lo, hi = np.percentile(deltas, [2.5, 97.5])
pooled = {"v2_mean_mcc": statistics.mean(mccs), "run1_mean_mcc": statistics.mean(run1_mccs),
          "delta_v2_mean_minus_run1_mean": pooled_point, "ci95": [float(lo), float(hi)], "reps": REPS,
          "recomputed_point_matches_reported_means": bool(abs(pooled_point - (statistics.mean(mccs)
                                                                           - statistics.mean(run1_mccs))) < 1e-9)}

# most conservative single comparison: weakest v2 seed vs strongest run1 seed (descriptive, not a selection)
worst_v2 = min(v2, key=lambda n: v2[n]["metrics"]["mcc"])
best_r1 = max(run1, key=lambda n: run1[n]["metrics"]["mcc"])
wd = paired_bootstrap_delta(y, preds(best_r1), preds(worst_v2), "mcc", reps=REPS, seed=SEED)
conservative = {"weakest_v2": worst_v2, "strongest_run1": best_r1, "delta": wd["delta_b_minus_a"], "ci95": wd["ci95"]}

out = {
    "generatedAt": datetime.now(timezone.utc).isoformat(),
    "n_rows": int(len(y)),
    "primary": "tuned_v2_test (seed 3407, accepted on dev by the pre-registered rule, then scored once on test)",
    "runs": [{"name": n, "seed": r["seed"], "model": "v2-spaced", "gpu": r["gpu"], "mcc": r["metrics"]["mcc"],
              "ci95_mcc": r["metrics"]["ci95"]["mcc"], "accuracy": r["metrics"]["accuracy"],
              "auroc": r["metrics"]["auroc"]} for n, r in v2.items()],
    "run1_runs": [{"name": n, "seed": r["seed"], "model": "run1 (raw)", "gpu": r["gpu"], "mcc": r["metrics"]["mcc"],
                   "ci95_mcc": r["metrics"]["ci95"]["mcc"], "accuracy": r["metrics"]["accuracy"],
                   "auroc": r["metrics"]["auroc"]} for n, r in run1.items()],
    "mcc_mean": statistics.mean(mccs), "mcc_sd_sample": statistics.stdev(mccs),
    "mcc_min": min(mccs), "mcc_max": max(mccs),
    "run1_mcc_mean": statistics.mean(run1_mccs), "run1_mcc_sd_sample": statistics.stdev(run1_mccs),
    "accuracy_mean": statistics.mean(r["metrics"]["accuracy"] for r in v2.values()),
    "auroc_mean": statistics.mean(r["metrics"]["auroc"] for r in v2.values()),
    "pairwise_v2": pairwise, "agreement_v2_vs_run1_same_seed": cross,
    "paired_vs_run1_same_seed": per_seed, "paired_pooled_mean": pooled, "conservative": conservative,
    "note": "Three seeds: the SD is a rough indication of training variability, not a precise estimate. The paired "
            "bootstrap resamples test rows only (it does not capture training-seed variance except through the "
            "three seeds themselves). The GPU column shows where each run was trained (run1 on L4; v2 seed 3407 on "
            "A100), so v2 vs run1 is not hardware-matched.",
}
(ROOT / "benchmarks" / "reports" / "seed_summary_v2.json").write_text(json.dumps(out, indent=2))

L = ["# Seed variability of v2-spaced (frozen test split) and paired comparison with run1", "",
     f"{len(v2)} v2-spaced training runs (`--seq_format spaced`, seeds 3407 / 1 / 2, same configuration), scored once each on "
     f"the frozen test split ({len(y)} rows). All runs are listed; none were dropped.", "",
     "| Run | Seed | GPU | Test MCC [95% CI] | Accuracy | AUROC |", "|---|---|---|---|---|---|"]
for r in out["runs"] + out["run1_runs"]:
    a, b = r["ci95_mcc"]
    L.append(f"| {r['name']} ({r['model']}) | {r['seed']} | {r['gpu']} | {r['mcc']:.4f} [{a:.3f}, {b:.3f}] "
             f"| {r['accuracy']:.4f} | {r['auroc']:.4f} |")
L += ["", f"v2 MCC mean **{out['mcc_mean']:.4f}**, sample SD {out['mcc_sd_sample']:.4f}, range {out['mcc_min']:.4f} "
          f"to {out['mcc_max']:.4f} (run1: mean {out['run1_mcc_mean']:.4f}, SD {out['run1_mcc_sd_sample']:.4f}).", "",
      "Pairwise prediction agreement between v2 seeds:", ""]
L += [f"* {p['a']} vs {p['b']}: {p['prediction_agreement'] * 100:.1f}%" for p in pairwise]
L += ["", "Prediction agreement, v2 vs run1 with the same seed:", ""]
L += [f"* {c['v2']} vs {c['run1']}: {c['prediction_agreement'] * 100:.1f}%" for c in cross]
L += ["", f"Paired bootstrap of test MCC (v2 minus run1), {REPS} stratified replicates, seed {SEED}, same rows:", "",
      "| Comparison | v2 MCC | run1 MCC | delta [95% CI] | McNemar p |", "|---|---|---|---|---|"]
for d in per_seed:
    L.append(f"| seed {d['seed']}: {d['v2']} - {d['run1']} | {d['v2_mcc']:.4f} | {d['run1_mcc']:.4f} | "
             f"{d['delta_v2_minus_run1']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | {d['mcnemar_p']:.2g} |")
L.append(f"| pooled: v2 mean - run1 mean | {pooled['v2_mean_mcc']:.4f} | {pooled['run1_mean_mcc']:.4f} | "
         f"{pooled['delta_v2_mean_minus_run1_mean']:+.4f} [{pooled['ci95'][0]:+.4f}, {pooled['ci95'][1]:+.4f}] | n/a |")
L.append(f"| weakest v2 ({conservative['weakest_v2']}) - strongest run1 ({conservative['strongest_run1']}) | "
         f"{v2[conservative['weakest_v2']]['metrics']['mcc']:.4f} | {run1[conservative['strongest_run1']]['metrics']['mcc']:.4f} | "
         f"{conservative['delta']:+.4f} [{conservative['ci95'][0]:+.4f}, {conservative['ci95'][1]:+.4f}] | n/a |")
L += ["", out["note"], ""]
(ROOT / "benchmarks" / "reports" / "seed_summary_v2.md").write_text("\n".join(L))
print("\n".join(L))
