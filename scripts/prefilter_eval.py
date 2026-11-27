"""Workstream H: how much LLM work can a cheap k-mer prefilter skip, at what loss? (offline study, deterministic)

CASCADE: a 1-6-mer logistic regression (the repo baseline, ml/genelens/baselines.py, fitted ONLY on data/clean/train.csv)
scores every window; windows scoring below a threshold are rejected (predicted 0, never sent to the LLM); the rest keep
their STORED LLM score (dev: experiments/finetuning/run1_seed3407/dev_predictions_tuned.csv; test:
benchmarks/predictions/hf/tuned_test_predictions.csv). No model is scored here: the LLM numbers are read from disk.

PROTOCOL (phases keep test untouched until the very end)
  --phase dev     fit on train, sweep thresholds on dev, apply RULE_TEXT to pick the operating point, write
                  benchmarks/reports/prefilter_eval.dev_selection.json.  The test split is NOT read in this phase.
  --phase final   'prefilter final evaluation': reads the frozen selection (refuses if the rule text changed), then evaluates
                  the stored test predictions ONCE with the dev-derived thresholds, writes prefilter_eval.json/.md + figure.
                  (Evaluation of stored predictions; does not touch benchmarks/reports/hf/test_access_log.jsonl.)
  --phase figure  redraw the figure from prefilter_eval.json.

    source ~/genelens-venv/bin/activate
    python scripts/prefilter_eval.py --phase dev
    python scripts/prefilter_eval.py --phase final
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from genelens.baselines import fit_baselines  # noqa: E402
from genelens.data import sha256_file  # noqa: E402
from genelens.metrics import _stratified_indices, classification_metrics  # noqa: E402

REPORTS = ROOT / "benchmarks" / "reports"
FIGS = ROOT / "benchmarks" / "figures"
SELECTION = REPORTS / "prefilter_eval.dev_selection.json"
TRAIN = ROOT / "data" / "clean" / "train.csv"
DEV = ROOT / "data" / "clean" / "dev.csv"
TEST = ROOT / "data" / "clean" / "test.csv"
LLM_DEV = ROOT / "experiments" / "finetuning" / "run1_seed3407" / "dev_predictions_tuned.csv"
LLM_TEST = ROOT / "benchmarks" / "predictions" / "hf" / "tuned_test_predictions.csv"
BASE_DEV = ROOT / "benchmarks" / "predictions" / "baselines_dev.csv"
BASE_TEST = ROOT / "benchmarks" / "predictions" / "baselines_test.csv"

KEEP_GRID = [100, 80, 60, 50, 40, 30, 20, 10, 5]  # keep the top q% of windows by prefilter score
PREVALENCES = [0.5, 0.1, 0.02, 0.005]
RECALL_TARGETS = [0.5, 0.7, 0.8, 0.9]
SEC_PER_WINDOW = (2.8, 4.8)  # CPU LLM cost per 70 bp window, as stated in the task brief / README
BOOT_REPS = 1000
SEED = 3407

# Written BEFORE any test number was looked at (this file's first save precedes the first run of --phase dev).
RULE_TEXT = (
    "OPERATING POINT: the smallest keep-fraction q in {100,80,60,50,40,30,20,10,5}% whose DEV recall of LLM-positive "
    "windows (windows with stored LLM pred = 1) is >= 0.95; the threshold is the dev score midpoint that keeps exactly "
    "that fraction of dev windows and is then applied unchanged to test. "
    "SHIP CRITERIA (all three, evaluated on TEST at that point): (a) LLM work saved on the balanced test set >= 20%; "
    "(b) paired bootstrap delta MCC vs LLM alone has 95% CI lower bound >= -0.02 (non-inferiority margin 0.02 MCC); "
    "(c) end-to-end recall of true promoters >= 0.95 x the LLM-alone recall. "
    "Low-prevalence precision (analytic re-weighting + 20 seeded subsamples) is reported, not part of the criteria."
)
RULE_SHA256 = hashlib.sha256(RULE_TEXT.encode()).hexdigest()
ALPHABET = "ACGT"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ prefilter fit (shared with export_prefilter.py)
def fit_prefilter():
    """Fit the repo's 1-6-mer count logistic regression on the TRAIN split only. Returns (pipeline, info)."""
    train = pd.read_csv(TRAIN)
    pipe = fit_baselines(list(train.sequence), list(train.label))["kmer1-6_logreg"]
    info = {"train_file": "data/clean/train.csv", "train_sha256": sha256_file(TRAIN), "train_rows": int(len(train))}
    return pipe, info


def dense_tables(pipe):
    """Map the sklearn vocabulary to dense per-k tables indexed by base-4 code (A0 C1 G2 T3, first base most significant)."""
    cv, lr = pipe.named_steps["countvectorizer"], pipe.named_steps["logisticregression"]
    coef = lr.coef_[0]
    tabs = {k: np.zeros(4 ** k) for k in range(1, 7)}
    assert len(cv.vocabulary_) == int(coef.size)
    for gram, j in cv.vocabulary_.items():
        assert set(gram) <= set(ALPHABET), f"non-ACGT n-gram in vocabulary: {gram}"
        code = 0
        for ch in gram:
            code = code * 4 + ALPHABET.index(ch)
        tabs[len(gram)][code] = coef[j]
    return tabs, float(lr.intercept_[0])


def logit_dense(tabs, intercept, seq: str) -> float:
    """Pure-python re-implementation of the scorer (what the TypeScript does): overlapping counts, N/other breaks k-mers."""
    z = intercept
    for k in range(1, 7):
        for i in range(len(seq) - k + 1):
            code = 0
            for ch in seq[i:i + k]:
                p = ALPHABET.find(ch)
                if p < 0:
                    code = -1
                    break
                code = code * 4 + p
            if code >= 0:
                z += tabs[k][code]
    return z


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


# ------------------------------------------------------------------ metrics helpers
def auroc_fast(y: np.ndarray, s: np.ndarray) -> float:
    r = rankdata(s)
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def counts(y, p):
    tp = int(np.sum((y == 1) & (p == 1)))
    tn = int(np.sum((y == 0) & (p == 0)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    return tp, tn, fp, fn


def mcc_from(tp, tn, fp, fn) -> float:
    d = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if d == 0 else float((tp * tn - fp * fn) / d)


def system_metrics(y, z, llm_pred, keep) -> dict:
    """All metrics for one cascade (keep = bool mask of windows sent to the LLM)."""
    pred = (llm_pred == 1) & keep
    tp, tn, fp, fn = counts(y, pred.astype(int))
    zmin = float(z.min())
    score = np.where(keep, z, zmin - 1.0)
    pos = y == 1
    llm_pos = llm_pred == 1
    return {
        "keep_fraction": float(keep.mean()),
        "prefilter_recall_true_promoters": float(keep[pos].mean()),
        "prefilter_recall_llm_positives": float(keep[llm_pos].mean()) if llm_pos.any() else float("nan"),
        "prefilter_fpr_true_negatives": float(keep[~pos].mean()),
        "mcc": mcc_from(tp, tn, fp, fn),
        "auroc": auroc_fast(y, score),
        "recall": tp / max(1, int(pos.sum())),
        "precision": tp / max(1, tp + fp),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def thresholds_from_dev(pf_dev: np.ndarray) -> dict[int, float]:
    s = np.sort(pf_dev)[::-1]
    n = len(s)
    out = {}
    for q in KEEP_GRID:
        if q == 100:
            out[q] = -1.0  # below every probability: keeps everything
        else:
            k = int(round(q / 100 * n))
            out[q] = float((s[k - 1] + s[k]) / 2)  # midpoint between adjacent dev scores keeps exactly k windows
    return out


def sweep(y, z, llm_pred, pf, thr: dict[int, float], reps=BOOT_REPS, seed=SEED) -> list[dict]:
    """Point estimates + paired stratified bootstrap (same resamples for LLM alone and every cascade)."""
    keeps = {q: pf >= t for q, t in thr.items()}
    point = {q: system_metrics(y, z, llm_pred, k) for q, k in keeps.items()}
    base = point[100]
    gather = {q: {m: [] for m in ("mcc", "auroc", "d_mcc", "d_auroc", "recall", "d_recall", "keep_fraction",
                                  "prefilter_recall_true_promoters", "prefilter_recall_llm_positives", "precision")}
              for q in KEEP_GRID}
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        i = _stratified_indices(y, rng)
        yi, zi, pi = y[i], z[i], llm_pred[i]
        b = system_metrics(yi, zi, pi, np.ones(len(yi), bool))
        for q in KEEP_GRID:
            m = b if q == 100 else system_metrics(yi, zi, pi, keeps[q][i])
            g = gather[q]
            for k in ("mcc", "auroc", "recall", "keep_fraction", "prefilter_recall_true_promoters",
                      "prefilter_recall_llm_positives", "precision"):
                g[k].append(m[k])
            g["d_mcc"].append(m["mcc"] - b["mcc"])
            g["d_auroc"].append(m["auroc"] - b["auroc"])
            g["d_recall"].append(m["recall"] - b["recall"])
    rows = []
    for q in KEEP_GRID:
        row = {"keep_percent_target": q, "threshold": thr[q], **point[q],
               "d_mcc": point[q]["mcc"] - base["mcc"], "d_auroc": point[q]["auroc"] - base["auroc"],
               "d_recall": point[q]["recall"] - base["recall"],
               "llm_work_saved": 1.0 - point[q]["keep_fraction"],
               "saved_minutes_per_1000_windows": [round(1000 * (1 - point[q]["keep_fraction"]) * s / 60, 1)
                                                  for s in SEC_PER_WINDOW]}
        ci = {m: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for m, v in gather[q].items()}
        row["ci95"] = ci
        rows.append(row)
    return rows


# ------------------------------------------------------------------ low-prevalence study
def prec_at_recall(y, s, R):
    """Highest score threshold whose recall >= R (ties taken whole). s = -inf means 'never reaches the LLM'."""
    order = np.argsort(-s, kind="stable")
    ss, yy = s[order], y[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    last = np.r_[ss[1:] != ss[:-1], True] & np.isfinite(ss)
    rec = tp / max(1, int(y.sum()))
    ok = np.flatnonzero(last & (rec >= R - 1e-12))
    if len(ok) == 0:
        return None
    i = ok[0]
    return {"precision": float(tp[i] / (tp[i] + fp[i])), "recall": float(rec[i]),
            "fpr": float(fp[i] / max(1, int((1 - y).sum())))}


def prevalence_study(y, z, llm_pred, pf, thr) -> dict:
    out = {"definition": "balanced test windows re-weighted to prevalence pi. 'analytic': precision = pi*R/(pi*R+(1-pi)*FPR) "
                         "with R, FPR measured on ALL test windows at the score threshold reaching recall >= target. "
                         "'subsample': keep ALL negatives, draw positives without replacement so that pos/(pos+neg)=pi, "
                         "20 repeats with seeds [3407, prevalence_index, repeat], threshold re-chosen per repeat.",
           "recall_targets": RECALL_TARGETS, "systems": {}, "prevalences": PREVALENCES}
    keeps = {q: pf >= t for q, t in thr.items()}
    pos_idx, neg_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for q in KEEP_GRID:
        k = keeps[q]
        sc = np.where(k, z, -np.inf)
        sysd = {"keep_percent_target": q, "by_prevalence": {}}
        pred_all = (llm_pred == 1) & k
        tpr_dec = float(pred_all[y == 1].mean())
        fpr_dec = float(pred_all[y == 0].mean())
        tpr_keep = float(k[y == 1].mean())
        fpr_keep = float(k[y == 0].mean())
        for pi_idx, pi in enumerate(PREVALENCES):
            d = {"expected_llm_fraction_sent": pi * tpr_keep + (1 - pi) * fpr_keep,
                 "analytic_ppv_default_decision": (pi * tpr_dec) / (pi * tpr_dec + (1 - pi) * fpr_dec)
                 if (pi * tpr_dec + (1 - pi) * fpr_dec) > 0 else None,
                 "analytic_precision_at_recall": {}, "subsample_precision_at_recall": {}}
            for R in RECALL_TARGETS:
                r = prec_at_recall(y, sc, R)
                d["analytic_precision_at_recall"][str(R)] = None if r is None else {
                    **r, "precision_at_pi": float(pi * r["recall"] / (pi * r["recall"] + (1 - pi) * r["fpr"]))
                    if (pi * r["recall"] + (1 - pi) * r["fpr"]) > 0 else None}
            reps = 1 if pi == 0.5 else 20
            n_pos = len(pos_idx) if pi == 0.5 else int(round(pi / (1 - pi) * len(neg_idx)))
            vals = {str(R): [] for R in RECALL_TARGETS}
            ppv, keepf = [], []
            for rep in range(reps):
                rng = np.random.default_rng([SEED, pi_idx, rep])
                pi_sel = pos_idx if pi == 0.5 else rng.choice(pos_idx, size=n_pos, replace=False)
                idx = np.concatenate([pi_sel, neg_idx])
                ys, ss_, pa, ks = y[idx], sc[idx], pred_all[idx], k[idx]
                keepf.append(float(ks.mean()))
                tp = int(np.sum(pa & (ys == 1)))
                fp = int(np.sum(pa & (ys == 0)))
                ppv.append(tp / (tp + fp) if tp + fp else float("nan"))
                for R in RECALL_TARGETS:
                    r = prec_at_recall(ys, ss_, R)
                    vals[str(R)].append(float("nan") if r is None else r["precision"])
            d["n_pos_per_subsample"] = int(n_pos)
            d["n_neg_per_subsample"] = int(len(neg_idx))
            d["repeats"] = reps
            d["subsample_llm_fraction_sent_mean"] = float(np.mean(keepf))
            d["subsample_ppv_default_mean"] = float(np.nanmean(ppv)) if not np.all(np.isnan(ppv)) else None
            for R in RECALL_TARGETS:
                v = np.array(vals[str(R)])
                n_ok = int(np.sum(~np.isnan(v)))
                d["subsample_precision_at_recall"][str(R)] = {
                    "mean": float(np.nanmean(v)) if n_ok else None,
                    "sd": float(np.nanstd(v, ddof=1)) if n_ok > 1 else (0.0 if n_ok == 1 else None),
                    "repeats_reaching_recall": n_ok}
            sysd["by_prevalence"][str(pi)] = d
        out["systems"][str(q)] = sysd
    return out


# ------------------------------------------------------------------ data loading
def load_split(name: str):
    if name == "dev":
        seq, llm, base = pd.read_csv(DEV), pd.read_csv(LLM_DEV), pd.read_csv(BASE_DEV)
    else:
        seq, llm, base = pd.read_csv(TEST), pd.read_csv(LLM_TEST), pd.read_csv(BASE_TEST)
    assert (seq.sequence == llm.sequence).all() and (seq.label == llm.label).all(), f"{name}: LLM rows misaligned"
    assert (seq.sequence == base.sequence).all(), f"{name}: baseline rows misaligned"
    assert (((llm.z > 0).astype(int)) == llm.pred).all(), f"{name}: pred != (z>0)"
    return seq, llm, base


def score_split(pipe, seq):
    return pipe.predict_proba(list(seq.sequence))[:, 1]


# ------------------------------------------------------------------ phases
def phase_dev():
    pipe, info = fit_prefilter()
    seq, llm, base = load_split("dev")
    pf = score_split(pipe, seq)
    drift = float(np.max(np.abs(pf - base["kmer1-6_logreg_score"].to_numpy())))
    y, z, lp = seq.label.to_numpy(), llm.z.to_numpy(), llm.pred.to_numpy()
    thr = thresholds_from_dev(pf)
    rows = sweep(y, z, lp, pf, thr)
    chosen = None
    for r in sorted(rows, key=lambda r: r["keep_percent_target"]):
        if r["prefilter_recall_llm_positives"] >= 0.95:
            chosen = r
            break
    rho = spearmanr(pf, z).correlation
    sel = {"rule_text": RULE_TEXT, "rule_sha256": RULE_SHA256, "selection_time_utc": utcnow(),
           "test_split_read_in_this_phase": False,
           "chosen_keep_percent": chosen["keep_percent_target"], "chosen_threshold": chosen["threshold"],
           "dev_rows_at_chosen": {k: v for k, v in chosen.items() if k != "ci95"},
           "dev_sweep": rows, "prefilter_info": info,
           "refit_vs_stored_baselines_dev_max_abs_score_diff": drift,
           "dev_spearman_prefilter_vs_llm_z": float(rho),
           "dev_prefilter_metrics": classification_metrics(y, (pf >= 0.5).astype(int), pf),
           "dev_llm_metrics": classification_metrics(y, lp, z)}
    SELECTION.write_text(json.dumps(sel, indent=1))
    print(f"dev: refit vs stored baseline score max|diff|={drift:.2e}")
    print(f"dev: prefilter MCC={sel['dev_prefilter_metrics']['mcc']:.4f} AUROC={sel['dev_prefilter_metrics']['auroc']:.4f}; "
          f"LLM MCC={sel['dev_llm_metrics']['mcc']:.4f}; spearman={rho:.3f}")
    print(f"{'q%':>4} {'keep':>6} {'rec_pos':>8} {'rec_LLMpos':>10} {'MCC':>7} {'dMCC':>8} {'AUROC':>7}")
    for r in rows:
        print(f"{r['keep_percent_target']:>4} {r['keep_fraction']:6.3f} {r['prefilter_recall_true_promoters']:8.3f} "
              f"{r['prefilter_recall_llm_positives']:10.3f} {r['mcc']:7.4f} {r['d_mcc']:+8.4f} {r['auroc']:7.4f}")
    print(f"CHOSEN (rule fixed before test): keep {sel['chosen_keep_percent']}%, threshold {sel['chosen_threshold']:.6g}")


def fmt_ci(v, ci, d=3):
    return f"{v:.{d}f} [{ci[0]:.{d}f}, {ci[1]:.{d}f}]"


def phase_final():
    sel = json.loads(SELECTION.read_text())
    if sel["rule_sha256"] != RULE_SHA256:
        sys.exit("RULE_TEXT changed since the dev selection was frozen; refusing to run the final evaluation")
    t_start = utcnow()
    pipe, info = fit_prefilter()
    assert info["train_sha256"] == sel["prefilter_info"]["train_sha256"]
    thr = {int(r["keep_percent_target"]): r["threshold"] for r in sel["dev_sweep"]}
    # ---- the single final evaluation of stored test predictions ----
    seq, llm, base = load_split("test")
    pf = score_split(pipe, seq)
    drift = float(np.max(np.abs(pf - base["kmer1-6_logreg_score"].to_numpy())))
    y, z, lp = seq.label.to_numpy(), llm.z.to_numpy(), llm.pred.to_numpy()
    rows = sweep(y, z, lp, pf, thr)
    prev = prevalence_study(y, z, lp, pf, thr)
    llm_m = classification_metrics(y, lp, z)
    assert abs(rows[0]["mcc"] - llm_m["mcc"]) < 1e-9 and abs(rows[0]["auroc"] - llm_m["auroc"]) < 1e-9
    q = sel["chosen_keep_percent"]
    ch = next(r for r in rows if r["keep_percent_target"] == q)
    base_row = rows[0]
    crit = {"a_work_saved_ge_0.20": bool(ch["llm_work_saved"] >= 0.20),
            "b_delta_mcc_ci_lower_ge_-0.02": bool(ch["ci95"]["d_mcc"][0] >= -0.02),
            "c_recall_ge_0.95x_llm": bool(ch["recall"] >= 0.95 * base_row["recall"])}
    crit["ship_by_pre_registered_criteria"] = all(crit.values())
    result = {
        "title": "GeneLens prefilter cascade (workstream H)",
        "rule": {"text": RULE_TEXT, "sha256": RULE_SHA256, "frozen_at_utc": sel["selection_time_utc"]},
        "final_evaluation_log": {"name": "prefilter final evaluation", "started_utc": t_start,
                                 "finished_utc": utcnow(), "split": "test",
                                 "what": "stored LLM test predictions + k-mer prefilter scores (fitted on train); no LLM "
                                         "scoring; benchmarks/reports/hf/test_access_log.jsonl NOT modified",
                                 "refit_vs_stored_baselines_test_max_abs_score_diff": drift},
        "prefilter": {**info, "model": "CountVectorizer(char 1-6-mers, lowercase=False) + LogisticRegression(C=0.1)",
                      "dev_spearman_with_llm_z": sel["dev_spearman_prefilter_vs_llm_z"],
                      "dev_metrics": sel["dev_prefilter_metrics"],
                      "test_metrics": classification_metrics(y, (pf >= 0.5).astype(int), pf)},
        "llm_alone": {"dev": sel["dev_llm_metrics"], "test": llm_m},
        "assumptions": {"seconds_per_window_cpu": list(SEC_PER_WINDOW), "bootstrap_reps": BOOT_REPS, "seed": SEED,
                        "bootstrap": "stratified percentile, paired across systems; thresholds fixed (selected on dev)"},
        "operating_point": {"keep_percent_target": q, "threshold": sel["chosen_threshold"],
                            "dev": sel["dev_rows_at_chosen"], "test": {k: v for k, v in ch.items() if k != "ci95"},
                            "test_ci95": ch["ci95"], "criteria": crit},
        "dev_sweep": sel["dev_sweep"],
        "test_sweep": rows,
        "prevalence_study_test": prev,
        "limits": [
            "GUE negatives are not a genome background: the prefilter false-positive rate on real intergenic/exonic/CpG-island "
            "DNA is unmeasured here, and GC content separates the two classes in this benchmark (0.54 vs 0.63 mean GC).",
            "About 28% of test windows share a 24-mer with training windows (data/DATASET_AUDIT.md): in-distribution benchmark.",
            "LLM dev scores come from the seed-3407 run whose checkpoint was chosen by dev loss (mild optimism for the LLM on dev).",
            "Prefilter thresholds were set from dev score quantiles; the kept fraction on test differs slightly from the target.",
            "Windows are scored independently; overlap between sliding windows and strand are not modelled.",
        ],
    }
    (REPORTS / "prefilter_eval.json").write_text(json.dumps(result, indent=1))
    write_markdown(result)
    make_figure(result)
    print("final: rule hash", RULE_SHA256[:12], "| chosen q", q, "| criteria", crit)
    print(f"test: LLM MCC={llm_m['mcc']:.4f}; cascade@{q}% MCC={ch['mcc']:.4f} dMCC={ch['d_mcc']:+.4f} "
          f"CI{ch['ci95']['d_mcc']} saved={ch['llm_work_saved']:.3f}")


def write_markdown(res: dict) -> None:
    L = []
    op = res["operating_point"]
    L += ["# Prefilter cascade evaluation (workstream H)", "",
          f"Generated by `scripts/prefilter_eval.py`. Final evaluation logged as **'prefilter final evaluation'** "
          f"({res['final_evaluation_log']['started_utc']} UTC): stored LLM test predictions plus k-mer prefilter scores; "
          f"no new LLM scoring; the test access log was not modified.", "",
          "## Rule fixed before looking at test numbers", "",
          f"Frozen at {res['rule']['frozen_at_utc']} UTC (SHA-256 `{res['rule']['sha256'][:16]}...`), selection file written "
          f"by the dev phase, which does not read the test split.", "", f"> {res['rule']['text']}", ""]
    for name, sweep_rows in (("dev", res["dev_sweep"]), ("test (final)", res["test_sweep"])):
        L += [f"## Sweep on {name}", "",
              "Keep top q% of windows by prefilter score (thresholds from dev quantiles). Rejected windows are predicted 0; "
              "kept windows use the stored LLM score. CIs: paired stratified bootstrap, 1,000 resamples.", "",
              "| q% | kept | LLM work saved | recall true promoters kept by prefilter | recall of LLM-positives kept | "
              "end-to-end recall | cascade MCC [95% CI] | dMCC vs LLM [95% CI] | cascade AUROC [95% CI] | dAUROC [95% CI] |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in sweep_rows:
            c = r["ci95"]
            L.append(f"| {r['keep_percent_target']} | {r['keep_fraction']:.3f} | {r['llm_work_saved']:.1%} | "
                     f"{fmt_ci(r['prefilter_recall_true_promoters'], c['prefilter_recall_true_promoters'])} | "
                     f"{fmt_ci(r['prefilter_recall_llm_positives'], c['prefilter_recall_llm_positives'])} | "
                     f"{r['recall']:.3f} | {fmt_ci(r['mcc'], c['mcc'])} | {fmt_ci(r['d_mcc'], c['d_mcc'], 4)} | "
                     f"{fmt_ci(r['auroc'], c['auroc'])} | {fmt_ci(r['d_auroc'], c['d_auroc'], 4)} |")
        L.append("")
    t = op["test"]
    L += ["## Recommended operating point", "",
          f"Rule picked keep-fraction **{op['keep_percent_target']}%** (threshold {op['threshold']:.6g} on P(promoter)). "
          f"Dev recall of LLM-positives {op['dev']['prefilter_recall_llm_positives']:.3f}. "
          f"Test: kept {t['keep_fraction']:.3f}, LLM work saved {t['llm_work_saved']:.1%}, prefilter recall of true promoters "
          f"{t['prefilter_recall_true_promoters']:.3f}, recall of LLM-positives {t['prefilter_recall_llm_positives']:.3f}, "
          f"cascade MCC {t['mcc']:.4f} vs LLM alone {res['test_sweep'][0]['mcc']:.4f} "
          f"(delta {t['d_mcc']:+.4f}, 95% CI [{op['test_ci95']['d_mcc'][0]:+.4f}, {op['test_ci95']['d_mcc'][1]:+.4f}]).", "",
          "Pre-registered ship criteria on test: " + "; ".join(f"{k} = {v}" for k, v in op["criteria"].items()) + ".", ""]
    prev = res["prevalence_study_test"]
    L += ["## Low-prevalence regime (test set re-weighted)", "", prev["definition"], ""]
    for R in ("0.5", "0.8"):
        L += [f"### Precision at recall >= {R} (analytic / mean over 20 subsamples)", "",
              "| system | " + " | ".join(f"pi={p}" for p in prev["prevalences"]) + " |",
              "|---|" + "---|" * len(prev["prevalences"])]
        for q, s in prev["systems"].items():
            cells = []
            for p in prev["prevalences"]:
                d = s["by_prevalence"][str(p)]
                a = d["analytic_precision_at_recall"][R]
                sub = d["subsample_precision_at_recall"][R]
                if a is None:
                    cells.append("unreachable")
                else:
                    sm = "n/a" if sub["mean"] is None else f"{sub['mean']:.3f}"
                    cells.append(f"{a['precision_at_pi']:.3f} / {sm}")
            L.append(f"| {'LLM alone' if q == '100' else 'cascade q=' + q + '%'} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["### Expected fraction of windows that still reach the LLM (analytic)", "",
          "| system | " + " | ".join(f"pi={p}" for p in prev["prevalences"]) + " |", "|---|" + "---|" * len(prev["prevalences"])]
    for q, s in prev["systems"].items():
        L.append(f"| {'LLM alone' if q == '100' else 'cascade q=' + q + '%'} | " + " | ".join(
            f"{s['by_prevalence'][str(p)]['expected_llm_fraction_sent']:.3f}" for p in prev["prevalences"]) + " |")
    L += ["", "### PPV of the default decision (LLM pred = 1, after the prefilter), analytic", "",
          "| system | " + " | ".join(f"pi={p}" for p in prev["prevalences"]) + " |", "|---|" + "---|" * len(prev["prevalences"])]
    for q, s in prev["systems"].items():
        L.append(f"| {'LLM alone' if q == '100' else 'cascade q=' + q + '%'} | " + " | ".join(
            f"{s['by_prevalence'][str(p)]['analytic_ppv_default_decision']:.3f}" for p in prev["prevalences"]) + " |")
    L += ["", "## Limits", ""] + [f"* {x}" for x in res["limits"]] + [""]
    (REPORTS / "prefilter_eval.md").write_text("\n".join(L), encoding="utf-8")


# ------------------------------------------------------------------ figure
def make_figure(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
    TEAL, BLUE, ORANGE, PURPLE = "#0b8a63", "#257de0", "#f47230", "#6a4ce2"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold", "svg.fonttype": "none"})
    dev, test = res["dev_sweep"], res["test_sweep"]
    q_op = res["operating_point"]["keep_percent_target"]
    fig, axs = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)

    def style(ax):
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    # A: recall retained vs LLM work saved
    ax = axs[0, 0]
    style(ax)
    for rows, ls, tag in ((dev, "--", "dev"), (test, "-", "test")):
        sv = [100 * r["llm_work_saved"] for r in rows]
        ax.plot(sv, [r["prefilter_recall_llm_positives"] for r in rows], ls, color=TEAL, marker="o", ms=4,
                label=f"recall of LLM-positives ({tag})")
        ax.plot(sv, [r["prefilter_recall_true_promoters"] for r in rows], ls, color=BLUE, marker="s", ms=4,
                label=f"recall of true promoters ({tag})")
    ax.axhline(0.95, color=INK2, lw=0.8, ls=":")
    ax.text(93, 0.965, "0.95 rule", color=INK2, fontsize=8, ha="right")
    ax.set_xlabel("LLM work saved on the balanced set (% of windows rejected)")
    ax.set_ylabel("recall retained by the prefilter")
    ax.set_title("A  What the prefilter keeps as it rejects more")
    ax.set_ylim(0, 1.03)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")

    # B: cascade MCC with CI
    ax = axs[0, 1]
    style(ax)
    sv = np.array([100 * r["llm_work_saved"] for r in test])
    m = np.array([r["mcc"] for r in test])
    lo = np.array([r["ci95"]["mcc"][0] for r in test])
    hi = np.array([r["ci95"]["mcc"][1] for r in test])
    ax.fill_between(sv, lo, hi, color=TEAL, alpha=0.18, lw=0)
    ax.plot(sv, m, "-o", color=TEAL, ms=4, label="cascade MCC, test (95% CI band)")
    ax.plot([100 * r["llm_work_saved"] for r in dev], [r["mcc"] for r in dev], "--", color=BLUE, marker="s", ms=3.5,
            label="cascade MCC, dev")
    ax.axhline(test[0]["mcc"], color=INK, lw=1, ls=":")
    ax.text(sv[-1], test[0]["mcc"] + 0.008, f"LLM alone (test) {test[0]['mcc']:.3f}", color=INK2, fontsize=8, ha="right")
    ax.axhline(test[0]["mcc"] - 0.02, color=ORANGE, lw=0.9, ls=":", label="non-inferiority margin (LLM MCC - 0.02)")
    i = [r["keep_percent_target"] for r in test].index(q_op)
    ax.plot([sv[i]], [m[i]], "o", ms=10, mfc="none", mec=INK, mew=1.4)
    ax.annotate(f"rule-selected q={q_op}%", (sv[i], m[i]), textcoords="offset points", xytext=(14, -62), fontsize=8,
                color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.set_xlabel("LLM work saved on the balanced set (%)")
    ax.set_ylabel("end-to-end MCC")
    ax.set_title("B  End-to-end MCC of the cascade")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")

    prev = res["prevalence_study_test"]
    pis = prev["prevalences"]
    sysd = (("100", INK, "o", "LLM alone"), ("80", TEAL, "s", "cascade q=80% (rule-selected)"),
            ("60", ORANGE, "^", "cascade q=60%"), ("40", PURPLE, "D", "cascade q=40%"))
    # C: precision at recall 0.8 vs prevalence
    ax = axs[1, 0]
    style(ax)
    ax.axhline(1.0, color=INK, lw=1, ls=":")
    ax.text(0.04, 1.006, "LLM alone = 1", color=INK2, fontsize=8, ha="left", va="bottom")
    for q, color, mk, lab in (("80", TEAL, "s", "cascade q=80%"), ("60", ORANGE, "^", "cascade q=60%"),
                              ("40", PURPLE, "D", "cascade q=40%")):
        for R, ls in (("0.5", "-"), ("0.8", "--")):
            ys = []
            for p in pis:
                a = prev["systems"][q]["by_prevalence"][str(p)]["analytic_precision_at_recall"][R]
                b = prev["systems"]["100"]["by_prevalence"][str(p)]["analytic_precision_at_recall"][R]
                ys.append(np.nan if a is None else a["precision_at_pi"] / b["precision_at_pi"])
            if not np.all(np.isnan(ys)):
                ax.plot(range(len(pis)), ys, ls, marker=mk, color=color, ms=5, label=f"{lab}, recall {R}")
    ax.set_xticks(range(len(pis)))
    ax.set_xticklabels([f"{100 * p:g}%" for p in pis])
    ax.set_ylim(0.8, 1.06)
    ax.set_xlabel("promoter prevalence among scanned windows")
    ax.set_ylabel("precision(cascade) / precision(LLM alone)")
    ax.set_title("C  Precision at fixed recall, relative to LLM alone")
    ax.text(0, 0.815, "q <= 50% cannot reach recall 0.8; q <= 20% cannot reach 0.5 (shown as missing)", fontsize=7.5,
            color=INK2)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 0.06))

    # D: expected LLM fraction vs prevalence
    ax = axs[1, 1]
    style(ax)
    for q, color, mk, lab in sysd:
        ys = [prev["systems"][q]["by_prevalence"][str(p)]["expected_llm_fraction_sent"] for p in pis]
        ax.plot(range(len(pis)), ys, "-" + mk, color=color, ms=5, label=lab)
    ax.set_xticks(range(len(pis)))
    ax.set_xticklabels([f"{100 * p:g}%" for p in pis])
    ax.set_ylim(0, 1.32)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("promoter prevalence among scanned windows")
    ax.set_ylabel("fraction of windows still sent to the LLM")
    ax.set_title("D  LLM work remaining vs prevalence")
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", ncol=2)

    fig.suptitle("k-mer prefilter in front of the LLM: measured tradeoff (thresholds from dev; test evaluated once)",
                 fontsize=11, fontweight="bold")
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "prefilter_tradeoff.png", dpi=200)
    fig.savefig(FIGS / "prefilter_tradeoff.svg")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["dev", "final", "figure"], required=True)
    a = ap.parse_args()
    if a.phase == "dev":
        phase_dev()
    elif a.phase == "final":
        phase_final()
    else:
        make_figure(json.loads((REPORTS / "prefilter_eval.json").read_text()))


if __name__ == "__main__":
    main()
