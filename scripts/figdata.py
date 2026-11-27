"""Measured-data layer shared by scripts/make_figures.py (static figures) and scripts/make_benchmarks_json.py (in-app charts).

Every number returned here is computed from files already on disk; nothing is invented and the frozen test split is
never scored again (only existing prediction CSVs are read). Where a stored metric exists (final_comparison.json,
reports/hf/*.json, reports/gguf/*.json, seed_summary_v2.json, the v2 run manifests) the independently recomputed value is
ASSERTED against it, so the charts cannot drift from the audited reports.

Two recipes, both fine-tuned identically (Unsloth bf16 LoRA r=32, 2 epochs, lr 2e-4):
  v1 = the DNA written as one string (raw input)        ids tuned, tuned_s1, tuned_s2
  v2 = the DNA written one token per base (spaced)      ids tuned_v2, tuned_v2_s1, tuned_v2_s2   (the headline)
Optional hardware control (v1 recipe retrained on an A100, scored once as `tuned_raw_a100_test`): picked up automatically
when benchmarks/predictions/hf/tuned_raw_a100_test_predictions.csv AND benchmarks/reports/hf/tuned_raw_a100_test_metrics.json
exist; otherwise every consumer says 'control pending'. Its result is never guessed.

Run through the WSL venv (numpy, pandas, scikit-learn, scipy):
    source ~/genelens-venv/bin/activate && python scripts/make_figures.py
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import statistics
import sys
from bisect import bisect_left
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, matthews_corrcoef, precision_recall_curve,
                             roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from genelens.metrics import _count_metrics, _stratified_indices, mcnemar_exact, paired_bootstrap_delta  # noqa: E402

PRED = ROOT / "benchmarks" / "predictions"
REP = ROOT / "benchmarks" / "reports"
EXP = ROOT / "experiments" / "finetuning"
EVID = Path(os.environ.get("GENELENS_EVIDENCE_DIR", ROOT / "releases" / "evidence" / "windows"))  # override only for testing
QUANTS = ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"]  # file size, largest first (v1 only; v2 exists as Q5_K_M only)
MAX_CURVE_POINTS = 300
BOOT_REPS = 1000
BOOT_SEED = 3407
PAIR_REPS = 2000  # same as ml/evaluation/seed_summary_v2.py

CONTROL_NAME = "tuned_raw_a100_test"  # the hardware-matched control, optional
CONTROL_ID = "tuned_raw_a100"

# prediction file stem (benchmarks/predictions/hf/<stem>_predictions.csv, benchmarks/reports/hf/<stem>_metrics.json) per system id
STEMS = {"zeroshot": "base_test", "tuned": "tuned_test", "tuned_s1": "tuned_test_s1", "tuned_s2": "tuned_test_s2",
         "tuned_v2": "tuned_v2_test", "tuned_v2_s1": "tuned_v2_test_s1", "tuned_v2_s2": "tuned_v2_test_s2", CONTROL_ID: CONTROL_NAME}
V1_IDS = ["tuned", "tuned_s1", "tuned_s2"]
V2_IDS = ["tuned_v2", "tuned_v2_s1", "tuned_v2_s2"]
SEED_OF = {"tuned": 3407, "tuned_s1": 1, "tuned_s2": 2, "tuned_v2": 3407, "tuned_v2_s1": 1, "tuned_v2_s2": 2, CONTROL_ID: 3407}
RUN_DIRS = {"tuned": "run1_seed3407", "tuned_s1": "run_seed1", "tuned_s2": "run_seed2",
            "tuned_v2": "run_v2_spaced", "tuned_v2_s1": "run_v2_spaced_seed1", "tuned_v2_s2": "run_v2_spaced_seed2"}

# Display names + the key each system has in benchmarks/reports/final_comparison.json (None: per-run report in reports/hf)
SYSTEMS = [
    ("majority", "Majority class", "baseline", "majority"),
    ("gc", "GC-content logistic regression", "baseline", "gc_logreg"),
    ("kmer", "1-6-mer logistic regression", "baseline", "kmer1-6_logreg"),
    ("zeroshot", "Qwen3-4B-Base, zero-shot (same prompt)", "base", "qwen3-4b-base (zero-shot)"),
    ("tuned", "v1 raw input, seed 3407", "tuned", "qwen3-4b + LoRA (HF bf16)"),
    ("tuned_s1", "v1 raw input, seed 1", "seed", None),
    ("tuned_s2", "v1 raw input, seed 2", "seed", None),
    ("tuned_v2", "v2 spaced input, seed 3407 (primary)", "v2", None),
    ("tuned_v2_s1", "v2 spaced input, seed 1", "v2seed", None),
    ("tuned_v2_s2", "v2 spaced input, seed 2", "v2seed", None),
] + [(f"gguf_{q}", f"v1 GGUF {q}", "gguf", f"GGUF {q}") for q in QUANTS]
CONTROL_ROW = (CONTROL_ID, "v1 recipe retrained on an A100 (hardware control)", "control", None)

# Literature reference (NOT measured here): research/GENOMICS_RESEARCH.md section 1.2/1.3, MCC x100 on prom_core_all.
LITERATURE = {"low": 0.6409, "high": 0.7267, "source": "research/GENOMICS_RESEARCH.md (published specialist DNA models, "
              "third-party re-runs included; protocols differ slightly)"}


# --------------------------------------------------------------------------------------------- pure helpers
def downsample_curve(points: list[list[float]], max_points: int = MAX_CURVE_POINTS) -> list[list[float]]:
    """Keep <= max_points rows of a polyline, evenly spaced by arc length (x, y = first two columns), endpoints kept.

    Mirrored exactly by downsampleCurve() in desktop/src/renderer/components/chartMath.ts (same output on same input).
    """
    n = len(points)
    if n <= max_points:
        return [list(p) for p in points]
    d = [0.0]
    for i in range(1, n):
        d.append(d[-1] + math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]))
    total = d[-1]
    if total == 0:
        return [list(points[0]), list(points[-1])]
    idx = {0, n - 1}
    for k in range(1, max_points - 1):
        idx.add(min(n - 1, bisect_left(d, total * k / (max_points - 1))))
    return [list(points[i]) for i in sorted(idx)]


def trapz(points: list[list[float]]) -> float:
    return float(sum((points[i][0] - points[i - 1][0]) * (points[i][1] + points[i - 1][1]) / 2 for i in range(1, len(points))))


def mcc_from_counts(tp: float, tn: float, fp: float, fn: float) -> float | None:
    d = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return None if d == 0 else (tp * tn - fp * fn) / d


def boot_mcc(y: np.ndarray, pred: np.ndarray, reps: int = BOOT_REPS, seed: int = BOOT_SEED):
    """MCC and a percentile bootstrap 95% CI (rows resampled with replacement). None when MCC is undefined."""
    code = (y * 2 + pred).astype(np.int64)  # 0 tn, 1 fp, 2 fn, 3 tp
    c = np.bincount(code, minlength=4)
    point = mcc_from_counts(c[3], c[0], c[1], c[2])
    if point is None or len(y) < 5:
        return point, None
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        cb = np.bincount(code[rng.integers(0, len(code), len(code))], minlength=4)
        m = mcc_from_counts(cb[3], cb[0], cb[1], cb[2])
        if m is not None:
            out.append(m)
    if len(out) < reps * 0.9:
        return point, None
    return point, [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def reliability_bins(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Equal-width bins on [0,1] with scikit-learn's edge convention (edge_i = i * (1 + 1e-8) / n, so a score of exactly 0.5
    falls in the lower-middle bin and 1.0 in the last). Mirrors reliabilityBins() in chartMath.ts."""
    edges = np.arange(1, n_bins) * ((1.0 + 1e-8) / n_bins)
    idx = np.digitize(p, edges)
    bins = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        bins.append({"lo": b / n_bins, "hi": (b + 1) / n_bins, "n": n,
                     "meanP": float(p[m].mean()) if n else None, "fracPos": float(y[m].mean()) if n else None})
    return bins


def ece_from_bins(bins: list[dict]) -> float:
    total = sum(b["n"] for b in bins)
    return float(sum(b["n"] / total * abs(b["fracPos"] - b["meanP"]) for b in bins if b["n"]))


def r4(x) -> float:
    return round(float(x), 4)


def _read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else None


def _near(a: float, b: float, tol: float, what: str) -> None:
    assert abs(a - b) <= tol, f"{what}: recomputed {a} != stored {b}"


# --------------------------------------------------------------------------------------------- loading
def load_test() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "clean" / "test.csv")


def control_present() -> bool:
    """True only when BOTH the control's prediction file and its metrics report exist (a half-written control is 'pending')."""
    return (PRED / "hf" / f"{CONTROL_NAME}_predictions.csv").exists() and (REP / "hf" / f"{CONTROL_NAME}_metrics.json").exists()


def system_specs() -> list[tuple]:
    specs = list(SYSTEMS)
    if control_present():
        i = next(k for k, s in enumerate(specs) if s[0] == "tuned_v2")
        specs.insert(i, CONTROL_ROW)  # between the v1 runs and the v2 runs
    return specs


def load_predictions(test: pd.DataFrame) -> dict[str, dict]:
    """id -> {pred, score, z, p1}. Every file is asserted row-aligned with data/clean/test.csv."""
    y = test.label.values
    seqs = list(test.sequence)
    out: dict[str, dict] = {}
    base = pd.read_csv(PRED / "baselines_test.csv")
    assert list(base.sequence) == seqs and (base.label.values == y).all(), "baselines_test.csv not aligned"
    out["majority"] = {"pred": base["majority_pred"].values, "score": None}
    out["gc"] = {"pred": base["gc_logreg_pred"].values, "score": base["gc_logreg_score"].values}
    out["kmer"] = {"pred": base["kmer1-6_logreg_pred"].values, "score": base["kmer1-6_logreg_score"].values}
    files = {sid: f"hf/{stem}_predictions.csv" for sid, stem in STEMS.items() if sid != CONTROL_ID}
    if control_present():
        files[CONTROL_ID] = f"hf/{STEMS[CONTROL_ID]}_predictions.csv"
    files.update({f"gguf_{q}": f"gguf/gguf_{q}_test_predictions.csv" for q in QUANTS})
    for k, f in files.items():
        df = pd.read_csv(PRED / f)
        assert list(df.sequence) == seqs and (df.label.values == y).all(), f"{f} not row-aligned with test.csv"
        out[k] = {"pred": df.pred.values, "score": df.z.values, "z": df.z.values, "p1": df.p1.values}
    return out


# --------------------------------------------------------------------------------------------- systems table
def systems_table(y: np.ndarray, P: dict[str, dict]) -> list[dict]:
    fc = json.loads((REP / "final_comparison.json").read_text(encoding="utf-8-sig"))["systems"]
    rows = []
    for sid, label, group, fckey in system_specs():
        pred, score = P[sid]["pred"], P[sid]["score"]
        mcc = float(matthews_corrcoef(y, pred)) if pred.min() != pred.max() else 0.0
        c = np.bincount((y * 2 + pred).astype(int), minlength=4)
        conf = {"tn": int(c[0]), "fp": int(c[1]), "fn": int(c[2]), "tp": int(c[3])}
        auroc = None if score is None else float(roc_auc_score(y, score))
        auprc = None if score is None else float(average_precision_score(y, score))
        if fckey is not None:
            stored = fc[fckey]
        else:  # per-run report written by score_split.py / score_split_variant.py
            stored = _read_json(REP / "hf" / f"{STEMS[sid]}_metrics.json")["metrics"]
        ci = stored["ci95"]["mcc"]
        # independent recomputation must equal the audited report
        assert abs(mcc - stored["mcc"]) < 1e-9, (sid, mcc, stored["mcc"])
        assert conf == stored["confusion"], (sid, conf, stored["confusion"])
        if auroc is not None:
            assert abs(auroc - stored["auroc"]) < 1e-9, (sid, "auroc", auroc, stored["auroc"])
            assert abs(auprc - stored["auprc"]) < 1e-9, (sid, "auprc", auprc, stored["auprc"])
        recipe = "v1" if sid in V1_IDS or sid == CONTROL_ID or sid.startswith("gguf_") else ("v2" if sid in V2_IDS else None)
        rows.append({"id": sid, "label": label, "group": group, "recipe": recipe, "seed": SEED_OF.get(sid), "n": int(len(y)), "mcc": mcc,
                     "mccCi": [float(ci[0]), float(ci[1])], "accuracy": float((pred == y).mean()), "auroc": auroc, "auprc": auprc,
                     "confusion": conf, "aurocCi": stored["ci95"].get("auroc"), "auprcCi": stored["ci95"].get("auprc")})
    return rows


# --------------------------------------------------------------------------------------------- ROC / PR
CURVE_IDS = [("tuned_v2", "v2 spaced input"), ("tuned", "v1 raw input"), ("kmer", "1-6-mer LR"), ("gc", "GC-content LR"), ("zeroshot", "Qwen3-4B zero-shot")]
LLM_SCORE_IDS = ("tuned", "tuned_v2", "zeroshot")  # these scores are logits z; baseline scores are probabilities


def _display_thr(sid: str, t: float) -> float:
    """LLM scores are logits (z); show them as the p1 they correspond to. Baseline scores are already probabilities."""
    return 1 / (1 + math.exp(-t)) if sid in LLM_SCORE_IDS else t


def curves(y: np.ndarray, P: dict[str, dict]) -> dict:
    roc, pr, areas = {}, {}, {}
    for sid, _ in CURVE_IDS:
        s = P[sid]["score"]
        fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
        auc_full = trapz([[float(a), float(b)] for a, b in zip(fpr, tpr)])
        assert abs(auc_full - roc_auc_score(y, s)) < 1e-9, "ROC polyline area != sklearn AUROC"
        pts = [[float(fpr[i]), float(tpr[i]), (None if not np.isfinite(thr[i]) else _display_thr(sid, float(thr[i])))] for i in range(len(fpr))]
        small = downsample_curve(pts)
        assert abs(trapz(small) - auc_full) < 2e-3, f"downsampled ROC area drifts for {sid}"
        roc[sid] = [[r4(a), r4(b), None if c is None else round(c, 4)] for a, b, c in small]
        pre, rec, thr_p = precision_recall_curve(y, s)  # recall descending; last point (rec 0, prec 1) has no threshold
        pts = []
        for i in range(len(pre)):
            t = None if i >= len(thr_p) else _display_thr(sid, float(thr_p[i]))
            pts.append([float(rec[i]), float(pre[i]), t])
        pts = pts[::-1]  # recall ascending
        full_area = trapz([[a, b] for a, b, _ in pts])
        small = downsample_curve(pts)
        assert abs(trapz([[a, b] for a, b, _ in small]) - full_area) < 2e-3, f"downsampled PR area drifts for {sid}"
        pr[sid] = [[r4(a), r4(b), None if c is None else round(c, 4)] for a, b, c in small]
        areas[sid] = {"auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s))}
    assert all(len(v) <= MAX_CURVE_POINTS for v in list(roc.values()) + list(pr.values()))
    return {"labels": dict(CURVE_IDS), "roc": roc, "pr": pr, "areas": areas, "prevalence": float(y.mean())}


# --------------------------------------------------------------------------------------------- calibration
def calibration(y: np.ndarray, P: dict[str, dict], sid: str = "tuned") -> dict:
    p = np.clip(np.asarray(P[sid]["p1"], dtype=float), 0.0, 1.0)
    assert np.abs(p - 1 / (1 + np.exp(-P[sid]["z"]))).max() < 1e-6, f"{sid}: p1 is not sigmoid(z)"
    bins = reliability_bins(p, y, 10)
    ece = ece_from_bins(bins)
    brier = float(np.mean((p - y) ** 2))
    assert abs(brier - brier_score_loss(y, p)) < 1e-12
    # cross-check the binning against scikit-learn (it drops empty bins)
    frac, mean = calibration_curve(y, p, n_bins=10, strategy="uniform")
    ne = [b for b in bins if b["n"]]
    assert len(ne) == len(frac) and np.allclose([b["fracPos"] for b in ne], frac) and np.allclose([b["meanP"] for b in ne], mean)
    pred = (p > 0.5).astype(int)
    edges = np.linspace(0, 1, 21)
    hn, _ = np.histogram(p[y == 0], bins=edges)
    hp, _ = np.histogram(p[y == 1], bins=edges)
    return {"nBins": 10, "bins": bins, "ece": ece, "brier": brier, "brierConstantHalf": 0.25,
            "brierBaseRate": float(np.mean((y.mean() - y) ** 2)), "meanConfidence": float(np.maximum(p, 1 - p).mean()),
            "accuracy": float((pred == y).mean()),
            "hist": {"edges": [float(e) for e in edges], "neg": [int(v) for v in hn], "pos": [int(v) for v in hp]},
            "note": "p1 is a two-way softmax over the label tokens '1' and '0'. It is a model score, not a calibrated probability."}


# --------------------------------------------------------------------------------------------- quantization parity
def parity(y: np.ndarray, P: dict[str, dict], systems: list[dict]) -> dict:
    """The five v1 GGUF files vs the v1 HF model on all 5,920 test rows."""
    zh = np.asarray(P["tuned"]["z"], dtype=float)
    ph = P["tuned"]["pred"]
    by = {s["id"]: s for s in systems}
    out, scatter = [], {}
    order = np.argsort(zh, kind="stable")
    sel = np.unique(np.round(np.linspace(0, len(zh) - 1, MAX_CURVE_POINTS)).astype(int))
    for q in QUANTS:
        rep = _read_json(REP / "gguf" / f"gguf_{q}_test_metrics.json")
        zg = np.asarray(P[f"gguf_{q}"]["z"], dtype=float)
        r = float(np.corrcoef(zh, zg)[0, 1])
        agree = float((ph == P[f"gguf_{q}"]["pred"]).mean())
        dz = float(np.abs(zh - zg).max())
        pv = rep["parity_vs_hf"]
        assert abs(r - pv["z_pearson"]) < 1e-9, (q, r, pv["z_pearson"])
        assert abs(agree - pv["prediction_agreement"]) < 1e-12, (q, agree)
        assert abs(dz - pv["max_abs_dz"]) < 1e-9, (q, dz)
        out.append({"quant": q, "sizeBytes": int(rep["gguf_bytes"]), "mcc": by[f"gguf_{q}"]["mcc"], "mccCi": by[f"gguf_{q}"]["mccCi"],
                    "agreement": agree, "pearsonZ": r, "maxAbsDz": dz, "hfMcc": float(pv["hf_mcc"]),
                    "meanAbsDz": float(np.abs(zh - zg).mean())})
        scatter[q] = [[round(float(zh[order[i]]), 3), round(float(zg[order[i]]), 3)] for i in sel]
    return {"hfMcc": by["tuned"]["mcc"], "hfMccCi": by["tuned"]["mccCi"], "rows": out, "scatter": scatter, "scatterNote":
            f"v1 raw model, {len(sel)}-point systematic sample (every k-th row sorted by HF logit); all 5,920 test rows are used for r and agreement."}


def parity_v2() -> dict | None:
    """What exists for v2: ONE quantization (Q5_K_M), checked on 300 DEV rows, not the 5,920 test rows used for v1's five files.

    Two independent checks are bundled, each labelled with its own sample:
      engine  : the app's real llama-server on Windows, 300 stratified dev rows (releases/evidence/windows/engine_eval_v2spaced_dev300.json)
      colab   : llama-server on CPU, first 300 dev rows; RECOMPUTED here from the two prediction CSVs and asserted equal to its report.
    """
    eng = _read_json(EVID / "engine_eval_v2spaced_dev300.json")
    gj = EXP / "run_v2_spaced" / "gguf" / "gguf_v2_Q5_K_M_dev_metrics.json"
    gp = EXP / "run_v2_spaced" / "gguf" / "gguf_v2_Q5_K_M_dev_predictions.csv"
    hfp = EXP / "run_v2_spaced" / "dev_predictions_tuned.csv"
    if not eng and not gj.exists():
        return None
    out: dict = {"quant": "Q5_K_M", "otherQuantizations": "not exported (F16, Q8_0, Q6_K and Q4_K_M exist for v1 only)", "sample": "dev rows, not the test split"}
    if eng:
        out["engine"] = {"n": eng["n"], "sample": f"{eng['sample']} dev rows ({eng.get('positives')} positive)", "agreement": eng["agreementWithHf"], "pearsonZ": eng["zPearsonWithHf"],
                         "maxAbsDz": eng["maxAbsDzVsHf"], "meanAbsDz": eng["meanAbsDzVsHf"], "mcc": eng["mcc"], "hfMccOnSubset": eng["hfMccOnSubset"],
                         "promptTokens": eng.get("promptTokens"), "truncated": eng.get("truncatedRequests"), "msPerSeq": eng.get("msPerSeq"),
                         "threads": eng.get("threads"), "concurrency": eng.get("concurrency"), "platform": eng.get("platform"), "file": "engine_eval_v2spaced_dev300.json"}
    if gj.exists() and gp.exists() and hfp.exists():
        rep = _read_json(gj)
        g = pd.read_csv(gp)
        h = pd.read_csv(hfp).iloc[: len(g)]
        assert list(g.sequence) == list(h.sequence) and (g.label.values == h.label.values).all(), "v2 gguf dev rows not aligned with HF dev rows"
        zg, zh = g.z.values.astype(float), h.z.values.astype(float)
        agree = float((g.pred.values == h.pred.values).mean())
        r = float(np.corrcoef(zg, zh)[0, 1])
        dz = float(np.abs(zg - zh).max())
        pv = rep["parity_vs_hf"]
        _near(agree, pv["prediction_agreement"], 1e-12, "v2 gguf agreement")
        _near(r, pv["z_pearson"], 1e-9, "v2 gguf z pearson")
        _near(dz, pv["max_abs_dz"], 1e-9, "v2 gguf max dz")
        yy = g.label.values.astype(int)
        gm = float(matthews_corrcoef(yy, g.pred.values))
        hm = float(matthews_corrcoef(yy, h.pred.values))
        _near(gm, rep["metrics"]["mcc"], 1e-9, "v2 gguf dev mcc")
        _near(hm, pv["hf_mcc"], 1e-9, "v2 hf mcc on the same 300 rows")
        out["colab"] = {"n": int(len(g)), "sample": "first 300 dev rows", "agreement": agree, "pearsonZ": r, "maxAbsDz": dz, "mcc": gm, "hfMccOnSubset": hm,
                        "sizeBytes": int(rep["gguf_bytes"]), "msPerSeq": rep.get("ms_per_seq"), "where": "CPU llama-server on the training VM (GPU hidden)"}
    out["sizeBytes"] = (out.get("colab") or {}).get("sizeBytes")
    return out


# --------------------------------------------------------------------------------------------- training logs
_DICT = re.compile(r"\{'(?:loss|eval_loss)'[^{}]*\}")


def parse_train_log(path: Path) -> dict:
    train, ev = [], []
    for m in _DICT.finditer(path.read_text(errors="replace")):
        d = ast.literal_eval(m.group(0))
        if "eval_loss" in d:
            ev.append([float(d["epoch"]), float(d["eval_loss"])])
        else:
            train.append([float(d["epoch"]), float(d["loss"]), float(d.get("learning_rate", float("nan")))])
    return {"train": train, "eval": ev}


def training() -> dict:
    runs = []
    spec = [("v1 raw, seed 3407", "v1", "run1_seed3407", 3407, "train.log"), ("v1 raw, seed 1", "v1", "run_seed1", 1, "train.log"),
            ("v1 raw, seed 2", "v1", "run_seed2", 2, "train.log"),
            ("v2 spaced, seed 3407", "v2", "run_v2_spaced", 3407, "train_v2.log"), ("v2 spaced, seed 1", "v2", "run_v2_spaced_seed1", 1, "train.log"),
            ("v2 spaced, seed 2", "v2", "run_v2_spaced_seed2", 2, "train.log")]
    for name, recipe, folder, seed, fn in spec:
        p = EXP / folder / fn
        if not p.exists():
            continue
        d = parse_train_log(p)
        assert len(d["train"]) <= MAX_CURVE_POINTS and len(d["eval"]) >= 1, (name, len(d["train"]), len(d["eval"]))
        mf = _read_json(EXP / folder / "run_manifest.json") or {}
        runs.append({"name": name, "recipe": recipe, "seed": seed, "train": [[r4(e), r4(l)] for e, l, _ in d["train"]],
                     "eval": [[r4(e), r4(l)] for e, l in d["eval"]], "finalTrainLoss": (mf.get("train_metrics") or {}).get("train_loss")})
    return {"runs": runs, "note": "Training loss is logged every 10 optimiser steps (raw, noisy). Eval loss is on the dev split. "
            "The best checkpoint was chosen by dev loss."}


# --------------------------------------------------------------------------------------------- seeds + paired comparisons
def seeds() -> dict:
    """v1 three-seed summary (benchmarks/reports/seed_summary.json), unchanged."""
    return _read_json(REP / "seed_summary.json")


def seeds_v2() -> dict:
    """v2 three-seed summary and the paired comparison with v1 (benchmarks/reports/seed_summary_v2.json)."""
    return _read_json(REP / "seed_summary_v2.json")


def paired() -> dict:
    """v1 tuned minus best non-LLM baseline (paired bootstrap + McNemar), copied from final_comparison.json."""
    p = _read_json(REP / "final_comparison.json")["paired_vs_tuned"]["qwen3-4b + LoRA (HF bf16) vs kmer1-6_logreg"]
    return {"vs": "1-6-mer logistic regression", "mccDelta": p["mcc_delta"]["delta_b_minus_a"], "ci": p["mcc_delta"]["ci95"],
            "mcnemarP": p["mcnemar"]["p_value"]}


def pooled_delta(y: np.ndarray, preds_a: list[np.ndarray], preds_b: list[np.ndarray], reps: int = PAIR_REPS, seed: int = BOOT_SEED) -> dict:
    """mean MCC(B vectors) - mean MCC(A vectors); every vector resampled with the SAME stratified rows in each replicate
    (identical to the pooled computation in ml/evaluation/seed_summary_v2.py)."""
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(reps):
        i = _stratified_indices(y, rng)
        deltas.append(np.mean([_count_metrics(y[i], p[i])["mcc"] for p in preds_b]) - np.mean([_count_metrics(y[i], p[i])["mcc"] for p in preds_a]))
    point = float(np.mean([_count_metrics(y, p)["mcc"] for p in preds_b]) - np.mean([_count_metrics(y, p)["mcc"] for p in preds_a]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"delta": point, "ci": [float(lo), float(hi)], "reps": reps}


def paired_v2(y: np.ndarray, P: dict[str, dict]) -> dict:
    """v2 (primary seed, and the mean of three seeds) minus the best classical baseline, plus the stored v2-vs-v1 comparison
    re-derived here and asserted equal to benchmarks/reports/seed_summary_v2.json."""
    sd = seeds_v2()
    pr = lambda sid: P[sid]["pred"].astype(int)  # noqa: E731
    d = paired_bootstrap_delta(y, pr("kmer"), pr("tuned_v2"), "mcc", reps=PAIR_REPS, seed=BOOT_SEED)
    mc = mcnemar_exact(y, pr("kmer"), pr("tuned_v2"))
    vs_kmer = {"vs": "1-6-mer logistic regression", "mccDelta": d["delta_b_minus_a"], "ci": d["ci95"], "mcnemarP": mc["p_value"]}
    pooled_k = pooled_delta(y, [pr("kmer")] * 3, [pr(s) for s in V2_IDS])
    vs_kmer["meanOfSeeds"] = {"delta": pooled_k["delta"], "ci": pooled_k["ci"], "reps": pooled_k["reps"]}
    # re-derive the stored v2-vs-v1 deltas
    per = []
    for row, v2id, v1id in zip(sd["paired_vs_run1_same_seed"], V2_IDS, V1_IDS):
        dd = paired_bootstrap_delta(y, pr(v1id), pr(v2id), "mcc", reps=row["reps"], seed=BOOT_SEED)
        _near(dd["delta_b_minus_a"], row["delta_v2_minus_run1"], 1e-9, f"paired delta seed {row['seed']}")
        _near(dd["ci95"][0], row["ci95"][0], 1e-9, f"paired ci lo seed {row['seed']}")
        _near(dd["ci95"][1], row["ci95"][1], 1e-9, f"paired ci hi seed {row['seed']}")
        per.append({"seed": int(row["seed"]), "v2Mcc": row["v2_mcc"], "v1Mcc": row["run1_mcc"], "delta": row["delta_v2_minus_run1"], "ci": row["ci95"],
                    "mcnemarP": row["mcnemar_p"], "v1OnlyCorrect": row["run1_only_correct"], "v2OnlyCorrect": row["v2_only_correct"]})
    pooled = pooled_delta(y, [pr(s) for s in V1_IDS], [pr(s) for s in V2_IDS], reps=sd["paired_pooled_mean"]["reps"])
    _near(pooled["delta"], sd["paired_pooled_mean"]["delta_v2_mean_minus_run1_mean"], 1e-9, "pooled delta")
    _near(pooled["ci"][0], sd["paired_pooled_mean"]["ci95"][0], 1e-9, "pooled ci lo")
    _near(pooled["ci"][1], sd["paired_pooled_mean"]["ci95"][1], 1e-9, "pooled ci hi")
    cons = sd["conservative"]
    cd = paired_bootstrap_delta(y, pr("tuned_s2"), pr("tuned_v2_s2"), "mcc", reps=PAIR_REPS, seed=BOOT_SEED)
    assert cons["weakest_v2"] == "tuned_v2_test_s2" and cons["strongest_run1"] == "tuned_test_s2", cons
    _near(cd["delta_b_minus_a"], cons["delta"], 1e-9, "conservative delta")
    _near(cd["ci95"][0], cons["ci95"][0], 1e-9, "conservative ci lo")
    return {"vsKmer": vs_kmer, "perSeed": per, "pooled": {"v2Mean": sd["paired_pooled_mean"]["v2_mean_mcc"], "v1Mean": sd["paired_pooled_mean"]["run1_mean_mcc"],
                                                         "delta": pooled["delta"], "ci": pooled["ci"], "reps": pooled["reps"]},
            "weakestV2VsStrongestV1": {"v2": "seed 2", "v1": "seed 2", "delta": cons["delta"], "ci": cons["ci95"]},
            "agreementV2VsV1SameSeed": [c["prediction_agreement"] for c in sd["agreement_v2_vs_run1_same_seed"]],
            "agreementV2Seeds": [p["prediction_agreement"] for p in sd["pairwise_v2"]]}


def dev_acceptance(y_dummy=None) -> dict:
    """Dev-split comparison on which v2 was accepted by the pre-registered rule (delta >= +0.015 with CI excluding 0). Recomputed from the
    two dev prediction files and asserted equal to the run manifests; the paired delta uses the same call as the report (2,000 reps)."""
    a = pd.read_csv(EXP / "run1_seed3407" / "dev_predictions_tuned.csv")
    b = pd.read_csv(EXP / "run_v2_spaced" / "dev_predictions_tuned.csv")
    assert list(a.sequence) == list(b.sequence) and (a.label.values == b.label.values).all(), "dev prediction files not aligned"
    yy = a.label.values.astype(int)
    m1, m2 = float(matthews_corrcoef(yy, a.pred.values)), float(matthews_corrcoef(yy, b.pred.values))
    st1 = _read_json(EXP / "run1_seed3407" / "run_manifest.json")["results_dev"]["qwen_lora_tuned"]
    st2 = _read_json(EXP / "run_v2_spaced" / "run_manifest.json")["results_dev"]["qwen_lora_tuned"]
    _near(m1, st1["mcc"], 1e-9, "v1 dev mcc")
    _near(m2, st2["mcc"], 1e-9, "v2 dev mcc")
    d = paired_bootstrap_delta(yy, a.pred.values.astype(int), b.pred.values.astype(int), "mcc", reps=PAIR_REPS, seed=BOOT_SEED)
    # model_v2_report.md states +0.0496 [+0.0343, +0.0646]; the recomputation must round to the same four decimals
    assert round(d["delta_b_minus_a"], 4) == 0.0496 and [round(x, 4) for x in d["ci95"]] == [0.0343, 0.0646], d
    return {"n": int(len(yy)), "v1Mcc": m1, "v1Ci": st1["ci95"]["mcc"], "v2Mcc": m2, "v2Ci": st2["ci95"]["mcc"], "delta": d["delta_b_minus_a"], "deltaCi": d["ci95"],
            "rule": "accepted if the paired MCC delta is >= +0.015 and its 95% CI excludes 0 (written before any v2 run: experiments/finetuning/run_v2_PREREGISTRATION.md)",
            "accepted": bool(d["delta_b_minus_a"] >= 0.015 and d["ci95"][0] > 0)}


# --------------------------------------------------------------------------------------------- hardware control (pending-aware)
def hardware_control(y: np.ndarray, P: dict[str, dict], systems: list[dict]) -> dict:
    """The v1 recipe retrained on an A100 and scored once. Pending until its files exist; never guessed."""
    expected = [f"benchmarks/predictions/hf/{CONTROL_NAME}_predictions.csv", f"benchmarks/reports/hf/{CONTROL_NAME}_metrics.json"]
    base = {"id": CONTROL_NAME, "question": "Is the v2 gain a property of the spaced input, or of training on an A100 instead of an L4? The control is the v1 recipe "
            "(raw input) retrained on an A100 and scored once on the same frozen test split.", "expectedFiles": expected}
    if not control_present():
        return {**base, "status": "pending", "result": None, "hardwareEffect": None, "recipeEffectOnMatchedHardware": None,
                "statement": "Control pending: the hardware-matched run (v1 raw recipe on an A100) has not been scored yet. v2 was trained on an A100 and v1 on an L4, "
                             "so the v2 gain is not yet separated from a possible hardware effect."}
    s = {x["id"]: x for x in systems}[CONTROL_ID]
    pr = lambda sid: P[sid]["pred"].astype(int)  # noqa: E731
    he = paired_bootstrap_delta(y, pr("tuned"), pr(CONTROL_ID), "mcc", reps=PAIR_REPS, seed=BOOT_SEED)
    re_ = paired_bootstrap_delta(y, pr(CONTROL_ID), pr("tuned_v2"), "mcc", reps=PAIR_REPS, seed=BOOT_SEED)
    mf = None
    for p in sorted(EXP.glob("*a100*/run_manifest.json")) + sorted(EXP.glob("*raw*/run_manifest.json")):
        mf = _read_json(p)
        if mf and mf.get("args", {}).get("seq_format", "raw") == "raw" and "A100" in str(mf.get("gpu", "")):
            break
        mf = None
    excl = bool(re_["ci95"][0] > 0)
    return {**base, "status": "present", "seed": 3407, "gpu": (mf or {}).get("gpu", "A100 (as specified for the control; no run manifest found)"),
            "result": {"systemId": CONTROL_ID, "mcc": s["mcc"], "ci": s["mccCi"], "accuracy": s["accuracy"], "auroc": s["auroc"]},
            "hardwareEffect": {"what": "control minus v1 on the L4, same seed 3407 and same recipe", "delta": he["delta_b_minus_a"], "ci": he["ci95"], "reps": he["reps"]},
            "recipeEffectOnMatchedHardware": {"what": "v2 minus control, both on an A100, seed 3407", "delta": re_["delta_b_minus_a"], "ci": re_["ci95"], "reps": re_["reps"],
                                              "ciExcludesZero": excl},
            "statement": (f"Hardware-matched control (v1 recipe on an A100, seed 3407): test MCC {s['mcc']:.4f}. v2 minus control on matched hardware: "
                          f"{re_['delta_b_minus_a']:+.4f} [{re_['ci95'][0]:+.4f}, {re_['ci95'][1]:+.4f}] ({'CI excludes 0' if excl else 'CI includes 0'}); "
                          f"control minus the L4 v1 run: {he['delta_b_minus_a']:+.4f} [{he['ci95'][0]:+.4f}, {he['ci95'][1]:+.4f}]. One control seed only.")}


# --------------------------------------------------------------------------------------------- where it fails
_LUT = np.full(256, 255, np.uint8)
for _i, _c in enumerate("ACGT"):
    _LUT[ord(_c)] = _i


def _encode(seqs) -> np.ndarray:
    a = np.frombuffer("".join(seqs).encode(), dtype=np.uint8).reshape(len(seqs), -1)
    x = _LUT[a]
    assert (x < 4).all(), "non-ACGT base found"
    return x.astype(np.uint64)


def _kmers(x: np.ndarray, k: int = 24) -> np.ndarray:
    n = x.shape[1] - k + 1
    out = np.zeros((x.shape[0], n), np.uint64)
    for j in range(k):
        out = (out << np.uint64(2)) | x[:, j:j + n]
    return out


def overlap_features(test: pd.DataFrame) -> dict:
    """For each test window: number of its 47 24-mers found in train (either strand) and which train labels carry them.
    Matches the audit in data/DATASET_AUDIT.md (1,649 test windows share a 24-mer with train)."""
    tr = pd.read_csv(ROOT / "data" / "clean" / "train.csv")
    xtr = _encode(list(tr.sequence))
    k_f = _kmers(xtr)
    k_r = _kmers((3 - xtr[:, ::-1].astype(np.int64)).astype(np.uint64))  # reverse complement: A<->T (0<->3), C<->G (1<->2)
    flat = np.concatenate([k_f.ravel(), k_r.ravel()])
    lab = np.concatenate([np.repeat(tr.label.values, k_f.shape[1]), np.repeat(tr.label.values, k_r.shape[1])])
    order = np.argsort(flat, kind="stable")
    fs, ls = flat[order], lab[order]
    uniq, start = np.unique(fs, return_index=True)
    has0 = np.add.reduceat((ls == 0).astype(np.int64), start) > 0
    has1 = np.add.reduceat((ls == 1).astype(np.int64), start) > 0
    kte = _kmers(_encode(list(test.sequence)))
    pos = np.searchsorted(uniq, kte)
    pos[pos >= len(uniq)] = 0
    hit = uniq[pos] == kte
    n_shared = hit.sum(1)
    h0 = (hit & has0[pos]).any(1)
    h1 = (hit & has1[pos]).any(1)
    audit = int(re.findall(r'"test_seqs_sharing_24mer_with_train": (\d+)', (ROOT / "data" / "DATASET_AUDIT.md").read_text())[-1])
    assert int((n_shared > 0).sum()) == audit, f"recomputed overlap {(n_shared > 0).sum()} != audit {audit}"
    return {"n_shared": n_shared, "has0": h0, "has1": h1, "audit": audit}


def _group_rows(y, preds: dict[str, np.ndarray], groups) -> list[dict]:
    """preds: {'tuned': v1 pred, 'kmer': ..., 'v2': ...}; each row carries one GroupStat per system."""
    rows = []
    for key, label, mask in groups:
        yt = y[mask]
        row = {"key": key, "label": label, "n": int(mask.sum()), "positiveRate": float(yt.mean()) if mask.any() else None}
        for name, pr in preds.items():
            m, c = boot_mcc(yt, pr[mask])
            row[name] = {"mcc": m, "ci": c, "accuracy": float((pr[mask] == yt).mean())}
        rows.append(row)
    return rows


def failure(test: pd.DataFrame, P: dict[str, dict]) -> dict:
    y = test.label.values
    preds = {"tuned": P["tuned"]["pred"], "v2": P["tuned_v2"]["pred"], "kmer": P["kmer"]["pred"]}
    f = overlap_features(test)
    ns = f["n_shared"]
    ov = [("0", "none shared", ns == 0), ("1-6", "1-6 of 47", (ns >= 1) & (ns <= 6)), ("7-15", "7-15 of 47", (ns >= 7) & (ns <= 15)),
          ("16-47", "16-47 of 47", ns >= 16)]
    shared = ns > 0
    same = np.where(y == 1, f["has1"] & ~f["has0"], f["has0"] & ~f["has1"]) & shared
    opp = np.where(y == 1, f["has0"] & ~f["has1"], f["has1"] & ~f["has0"]) & shared
    both = f["has0"] & f["has1"] & shared
    assert int(same.sum() + opp.sum() + both.sum()) == int(shared.sum())
    nb = [("none", "none shared", ns == 0), ("same", "same label", same), ("opposite", "opposite label", opp),
          ("both", "both labels", both)]
    gc = (test.sequence.str.count("[GC]") / test.sequence.str.len()).values
    edges = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0001]
    gcg = [(f"{a:.1f}-{min(b, 1.0):.1f}", f"GC {a:.0%}-{min(b, 1.0):.0%}", (gc >= a) & (gc < b)) for a, b in zip(edges[:-1], edges[1:])]
    assert sum(int(m.sum()) for _, _, m in gcg) == len(y)
    return {"k": 24, "windowsPerSequence": 47, "testSharing": int(shared.sum()), "testN": int(len(y)), "shareFraction": float(shared.mean()),
            "overlap": _group_rows(y, preds, ov), "neighbour": _group_rows(y, preds, nb), "gc": _group_rows(y, preds, gcg),
            "note": "Strand-aware 24-mer match against data/clean/train.csv (any of a window's 47 24-mers, forward or reverse complement), "
                    "the same definition as data/DATASET_AUDIT.md. 'tuned' = v1 raw model, 'v2' = spaced model (seed 3407 each). "
                    "MCC CIs: percentile bootstrap, 1,000 resamples; a bin with one class has no MCC."}


# --------------------------------------------------------------------------------------------- optional evidence
CONTROL_LABELS = {"orig": "Original dev rows", "shuffled": "Bases shuffled within window", "revcomp": "Reverse complement",
                  "n5": "5% of bases replaced by N", "trim60": "Trimmed to 60 bp (5 bp off each end)"}


def controls(fname: str = "model_robustness.json") -> dict | None:
    j = _read_json(EVID / fname)
    if not j:
        return None
    res = []
    for key in CONTROL_LABELS:
        r = j["results"].get(key)
        if r:
            res.append({"key": key, "label": CONTROL_LABELS[key], "n": r["n"], "mcc": r["mcc"], "ci": r.get("mccCi95"), "accuracy": r["accuracy"],
                        "fractionPredictedPositive": r.get("fractionPredictedPositive"), "agreementWithOrig": r.get("agreementWithOrig"),
                        "meanP1ForLabel0": r.get("meanP1ForLabel0"), "meanP1ForLabel1": r.get("meanP1ForLabel1")})
    return {"generatedAt": j.get("generatedAt"), "model": j.get("model"), "promptVersion": j.get("promptVersion"), "source": j.get("source"), "perClass": j.get("perClass"),
            "results": res, "checks": j.get("checks", []), "passed": j.get("passed")}


def engine() -> dict | None:
    cpu, stress = _read_json(EVID / "engine_eval_q5km_tuned.json"), _read_json(EVID / "stress_engine.json")
    cpu2, stress2 = _read_json(EVID / "engine_eval_v2spaced_dev300.json"), _read_json(EVID / "stress_engine_v2spaced.json")
    if not (cpu or stress or cpu2 or stress2):
        return None

    def _stress(s):
        m = s.get("metrics", {})
        return {"generatedAt": s.get("generatedAt"), "threads": s.get("threads"), "note": s.get("note"), "passed": s.get("passed"), "model": s.get("model"),
                "promptVersion": s.get("promptVersion"),
                "checks": [{"name": c["name"], "ok": bool(c["ok"]), "detail": c.get("detail", "")} for c in s.get("results", [])],
                "sustained": m.get("sustained"), "rssGrowthMbPerRequestSecondHalf": m.get("rssGrowthMbPerRequestSecondHalf"),
                "tokensFor70bpPrompt": m.get("tokensFor70bpPrompt"), "maxLengthPrompts": m.get("maxLengthPrompts")}

    out: dict = {}
    if cpu:
        out["cpu"] = {k: cpu.get(k) for k in ("model", "n", "platform", "threads", "mcc", "accuracy", "agreementWithHf", "hfMccOnSubset", "msPerSeq", "generatedAt")}
    if stress:
        out["stress"] = _stress(stress)
    if cpu2:
        out["cpuV2"] = {k: cpu2.get(k) for k in ("model", "n", "platform", "threads", "mcc", "accuracy", "agreementWithHf", "hfMccOnSubset", "msPerSeq", "generatedAt")}
    if stress2:
        out["stressV2"] = _stress(stress2)
    return out


def adaptation() -> dict | None:
    return _read_json(REP / "adaptation_eval.json")


# --------------------------------------------------------------------------------------------- speed and tokens
def speed() -> dict | None:
    """Measured per-window cost of the spaced prompt relative to the raw one (releases/evidence/windows/speed_comparison_v2spaced_vs_run1.json)."""
    j = _read_json(EVID / "speed_comparison_v2spaced_vs_run1.json")
    if not j:
        return None
    pairs = [j["ratioV2OverRun1"]["adjacentPairA"], j["ratioV2OverRun1"]["adjacentPairB"]]
    # re-derive the ratios from the per-run times so the derived numbers cannot drift from the runs
    r = j["runs"]
    _near(r["v2_a"]["msPerSeq"] / r["run1_a"]["msPerSeq"], pairs[0], 1e-9, "speed pair A")
    _near(r["v2_b"]["msPerSeq"] / r["run1_b"]["msPerSeq"], pairs[1], 1e-9, "speed pair B")
    _near(j["meanMsPerSeq"]["v2"] / j["meanMsPerSeq"]["run1"], j["ratioV2OverRun1"]["meanOfMeans"], 1e-9, "speed ratio of means")
    return {"ratio": j["ratioV2OverRun1"]["meanOfMeans"], "low": min(pairs), "high": max(pairs), "adjacentPairs": pairs, "pairs": len(pairs),
            "meanMsPerSeq": {"v1": j["meanMsPerSeq"]["run1"], "v2": j["meanMsPerSeq"]["v2"]},
            "runsMsPerSeq": {k: v["msPerSeq"] for k, v in r.items()}, "promptTokenMedian": {"v1": r["run1_a"]["promptTokensMedian"], "v2": r["v2_a"]["promptTokensMedian"]},
            "promptTokenRatio": j["promptTokenRatio"], "n": r["run1_a"]["n"], "cpu": "4 threads, 2 slots (the app's flags), Windows x64",
            "note": "Two back-to-back pairs of 100 stratified dev rows on a machine shared with other work: absolute times vary by up to 1.5x between runs, "
                    "only the ratio inside an adjacent pair is meaningful. Measured on CPU; GPU speed was not measured.",
            "file": "releases/evidence/windows/speed_comparison_v2spaced_vs_run1.json"}


def tokens() -> dict | None:
    """Real token counts from scripts/token_counts.py (tokenizers on the v2 adapter's tokenizer.json), cross-checked with engine-reported counts."""
    j = _read_json(REP / "token_counts_v2.json")
    if not j:
        return None
    sp = _read_json(EVID / "speed_comparison_v2spaced_vs_run1.json")
    if sp:  # the engine's own prompt-token medians must equal the tokenizer's
        assert sp["runs"]["run1_a"]["promptTokensMedian"] == j["formats"]["raw"]["promptTokens"]["median"], "engine vs tokenizer raw median"
        assert sp["runs"]["v2_a"]["promptTokensMedian"] == j["formats"]["spaced"]["promptTokens"]["median"], "engine vs tokenizer spaced median"
    return j


# --------------------------------------------------------------------------------------------- what did not work
def did_not_work(systems: list[dict]) -> dict:
    """Negative and trade-off results with their measured deltas and CIs, from incontext_eval.json and prefilter_eval.json.
    NOTE: both studies were run on the v1 (raw input) model; they were not repeated for v2."""
    out: dict = {}
    j = _read_json(REP / "incontext_eval.json")
    if j:
        st = j["models"]["tuned"]["strategies"]
        names = {"rand_k4_s1": ("Random exemplars, k = 4 (draw 1)", "exemplars"), "rand_k4_s2": ("Random exemplars, k = 4 (draw 2)", "exemplars"),
                 "rand_k4_s3": ("Random exemplars, k = 4 (draw 3)", "exemplars"), "nn_k2": ("Nearest-neighbour exemplars, k = 2", "exemplars"),
                 "nn_k4": ("Nearest-neighbour exemplars, k = 4", "exemplars"), "blend_k5": ("Model score + kNN vote blend, k = 5", "blend"),
                 "blend_k10": ("Model score + kNN vote blend, k = 10", "blend"), "blend_k25": ("Model score + kNN vote blend, k = 25", "blend")}
        arms = []
        for k, (label, kind) in names.items():
            a = st[k]
            tk = a.get("tokens")
            arms.append({"id": k, "label": label, "kind": kind, "mcc": a["mcc"], "ci": a["mcc_ci95"], "delta": a["delta_mcc"], "deltaCi": a["delta_mcc_ci95"],
                         "excludesZero": bool(a["delta_ci_excludes_0"]), "medianTokens": tk["median"] if tk else None, "fractionOver256": tk["frac_over_256"] if tk else None})
        knn = [{"id": f"knn_{k}", "label": f"kNN vote alone (no model), k = {k[1:]}", "mcc": v["mcc"], "ci": v["mcc_ci95"]} for k, v in j["knn_vote"].items()]
        z = st["zero"]
        out["incontext"] = {"model": "v1 raw-input model (run1 adapter); NOT repeated for v2", "set": f"{j['design']['n']} dev rows (500 per class, seed {j['design']['sample_seed']}), test split untouched",
                            "reference": {"label": "Model alone, no exemplars", "mcc": z["mcc"], "ci": z["mcc_ci95"]}, "arms": arms, "knn": knn,
                            "verdict": "No arm gained: every exemplar and blend arm lost MCC against the model alone, and every delta CI excludes 0 on the negative side.",
                            "allNegative": all(a["delta"] < 0 and a["deltaCi"][1] < 0 for a in arms),
                            "notRun": "Not run (budget): base-model arm, random exemplars k = 2, 8, 16, nearest-neighbour exemplars k = 8, 16. Nothing is claimed about them.",
                            "caution": "The k = 4 arms exceed the 256-token length the model was trained on (training prompts were at most "
                                       f"{j['design']['train_max_prompt_tokens_run1']} tokens), so they mix 'exemplar information' with 'unfamiliar length'; the k = 2 nearest-neighbour arm stays inside it and still loses."}
        assert out["incontext"]["allNegative"], "in-context arms are no longer all negative: the verdict text must be revisited"
    pj = _read_json(REP / "prefilter_eval.json")
    if pj:
        v1 = {s["id"]: s for s in systems}["tuned"]
        _near(pj["llm_alone"]["test"]["mcc"], v1["mcc"], 1e-9, "prefilter study base model = v1 seed 3407")
        sweep = []
        for r in pj["test_sweep"]:
            _near(r["mcc"] - pj["llm_alone"]["test"]["mcc"], r["d_mcc"], 1e-9, "prefilter d_mcc")
            sweep.append({"keepPercent": r["keep_percent_target"], "keepFraction": r["keep_fraction"], "mcc": r["mcc"], "mccCi": r["ci95"]["mcc"], "dMcc": r["d_mcc"],
                          "dMccCi": r["ci95"]["d_mcc"], "recall": r["recall"], "workSaved": r["llm_work_saved"], "minutesSavedPer1000": r["saved_minutes_per_1000_windows"],
                          "recallOfTruePromoters": r["prefilter_recall_true_promoters"]})
        op = pj["operating_point"]
        out["prefilter"] = {"model": "v1 raw-input model predictions; NOT repeated for v2", "set": "frozen test split, thresholds chosen on dev", "sweep": sweep,
                            "operatingPercent": op["keep_percent_target"], "shipByCriteria": bool(op["criteria"]["ship_by_pre_registered_criteria"]),
                            "rule": pj["rule"]["text"], "secondsPerWindowCpu": pj["assumptions"]["seconds_per_window_cpu"], "limits": pj["limits"],
                            "verdict": (f"At the pre-registered operating point ({op['keep_percent_target']}% of windows kept) the k-mer pre-filter saves {op['test']['llm_work_saved']:.1%} "
                                        f"of the model's work for {op['test']['d_mcc']:+.4f} MCC (95% CI {op['test_ci95']['d_mcc'][0]:+.4f} to {op['test_ci95']['d_mcc'][1]:+.4f}); "
                                        f"keeping fewer windows loses accuracy quickly (at {sweep[3]['keepPercent']}% kept: {sweep[3]['dMcc']:+.3f}). It is a trade-off, not a free gain.")}
    return out or {}


# --------------------------------------------------------------------------------------------- the models section
def models(y: np.ndarray, P: dict[str, dict], systems: list[dict], pv2: dict, tok: dict | None, spd: dict | None,
           ctrl: dict, dev: dict, ctrls_v1: dict | None, ctrls_v2: dict | None, share_fraction: float) -> dict:
    S = {s["id"]: s for s in systems}
    sd2 = seeds_v2()
    sd1 = seeds()
    # per-seed rows are the system rows, asserted equal to the stored seed summaries
    for rid, run in zip(V2_IDS, sd2["runs"]):
        _near(S[rid]["mcc"], run["mcc"], 1e-9, f"seed_summary_v2 {rid}")
    for rid, run in zip(V1_IDS, sd2["run1_runs"]):
        _near(S[rid]["mcc"], run["mcc"], 1e-9, f"seed_summary_v2 run1 {rid}")
    for rid, run in zip(V1_IDS, sd1["runs"]):
        _near(S[rid]["mcc"], run["mcc"], 1e-9, f"seed_summary {rid}")
    for rid, ids in (("v2", V2_IDS), ("v1", V1_IDS)):
        m = [S[i]["mcc"] for i in ids]
        _near(statistics.mean(m), sd2["mcc_mean" if rid == "v2" else "run1_mcc_mean"], 1e-12, f"{rid} mean")
        _near(statistics.stdev(m), sd2["mcc_sd_sample" if rid == "v2" else "run1_mcc_sd_sample"], 1e-12, f"{rid} sd")

    def manifest(folder: str) -> dict:
        m = _read_json(EXP / folder / "run_manifest.json")
        tm = m["train_metrics"]
        return {"gpu": m["gpu"], "trainMinutes": round(tm["train_runtime"] / 60, 1), "peakVramGb": m["peak_vram_gb"], "trainableParams": m["trainable_params"],
                "finalTrainLoss": tm["train_loss"], "epochs": m["args"]["epochs"], "learningRate": m["args"]["lr"], "loraRank": m["args"]["rank"], "batch": m["args"]["batch"],
                "seqFormat": m["args"].get("seq_format", "raw")}

    def recipe(rid: str, label: str, fmt: str, pver: str, ids: list[str], sdv: dict, folder: str) -> dict:
        runs = [{"seed": SEED_OF[i], "systemId": i, "mcc": S[i]["mcc"], "ci": S[i]["mccCi"], "accuracy": S[i]["accuracy"], "auroc": S[i]["auroc"],
                 "gpu": _read_json(EXP / RUN_DIRS[i] / "run_manifest.json")["gpu"]} for i in ids]
        m = [r["mcc"] for r in runs]
        return {"id": rid, "label": label, "inputFormat": fmt, "promptVersion": pver, "runs": runs, "mccMean": statistics.mean(m), "mccSd": statistics.stdev(m),
                "mccMin": min(m), "mccMax": max(m), "accuracyMean": statistics.mean(r["accuracy"] for r in runs), "aurocMean": statistics.mean(r["auroc"] for r in runs),
                "trainedOn": runs[0]["gpu"], "primarySeedRun": manifest(folder)}

    v1 = recipe("v1", "v1: raw input", "raw", "genelens-prompt-v2-raw", V1_IDS, sd1, "run1_seed3407")
    v2 = recipe("v2", "v2: spaced input", "spaced", "genelens-prompt-v2-spaced", V2_IDS, sd2, "run_v2_spaced")
    pr = paired_v2(y, P)
    zs, km = S["zeroshot"], S["kmer"]
    # sanity: the three seeds differ only in a seed and a GPU, so every other training setting must be identical
    for k in ("epochs", "learningRate", "loraRank", "batch", "trainableParams"):
        assert v1["primarySeedRun"][k] == v2["primarySeedRun"][k], f"recipes differ in {k}"
    lit = LITERATURE
    pos = (v2["mccMean"] - lit["low"]) / (lit["high"] - lit["low"])
    # robustness comparison used in the caveats (dev subset, shipped Q5_K_M GGUF of each recipe)
    trim = {}
    if ctrls_v1 and ctrls_v2:
        t1 = next((r for r in ctrls_v1["results"] if r["key"] == "trim60"), None)
        t2 = next((r for r in ctrls_v2["results"] if r["key"] == "trim60"), None)
        if t1 and t2:
            trim = {"v1": t1["mcc"], "v2": t2["mcc"], "n": t1["n"], "v1Agreement": t1.get("agreementWithOrig"), "v2Agreement": t2.get("agreementWithOrig")}
    if ctrl["status"] == "pending":
        hw = ("v2 was trained on an A100 and v1 on an L4: a hardware-matched control (the v1 recipe retrained on an A100, scored once as tuned_raw_a100_test) is pending, "
              "so the gain is not yet separated from a hardware effect.")
    else:
        he, rc = ctrl["hardwareEffect"], ctrl["recipeEffectOnMatchedHardware"]
        hw_none = he["ci"][0] <= 0 <= he["ci"][1]
        hw = (f"v2 was trained on an A100 and v1 on an L4, so a hardware-matched control was run (the v1 recipe retrained on an A100, seed 3407, one run): test MCC {ctrl['result']['mcc']:.4f}. "
              f"Control minus the L4 run: {he['delta']:+.4f} [{he['ci'][0]:+.4f}, {he['ci'][1]:+.4f}] ({'no detectable hardware effect' if hw_none else 'a detectable hardware effect'}); "
              f"v2 minus the control on the same A100: {rc['delta']:+.4f} [{rc['ci'][0]:+.4f}, {rc['ci'][1]:+.4f}] ({'CI excludes 0' if rc['ciExcludesZero'] else 'CI includes 0'}). "
              + ("On this benchmark the gain is attributable to the input format, not the GPU (one control seed)." if (hw_none and rc["ciExcludesZero"]) else "The control does not cleanly separate the input format from the GPU (one control seed)."))
    caveats = [
        hw,
        "v2 needs the spaced prompt (one token per base). A raw-format prompt on a v2 file, or the reverse, silently gives worse scores; the app ties the prompt format to the model file.",
        (f"v2 degrades more on input that is not 70 bp: with 5 bp trimmed from each end, dev MCC is {trim['v2']:.3f} for v2 vs {trim['v1']:.3f} for v1 "
         f"(n = {trim['n']}, shipped Q5_K_M GGUFs)." if trim else "v2 may degrade more than v1 on input that is not 70 bp (control files not bundled)."),
        (f"v2 prompts are about {spd['ratio']:.1f}x slower per window on CPU (measured {spd['low']:.2f}x to {spd['high']:.2f}x over two back-to-back pairs on a shared machine; "
         f"prompts are {spd['promptTokenRatio']:.2f}x longer)." if spd else "v2 prompts are longer, so each window costs more compute (speed ratio not bundled)."),
        f"Everything is on an in-distribution benchmark: about {share_fraction:.0%} of test windows share an exact 24-mer with a training window.",
        f"v2 sits at the upper end of the published band ({lit['low']:.2f} to {lit['high']:.2f} MCC), about {pos:.0%} of the way up it, not clearly above it; the band is literature, not measured here.",
        f"Three seeds per recipe: the SDs ({v2['mccSd']:.4f} for v2, {v1['mccSd']:.4f} for v1) are rough, and the paired intervals resample test rows only.",
    ]
    return {"primary": "v2", "recipes": [v2, v1], "paired": pr, "devAcceptance": dev, "control": ctrl, "speed": spd, "tokens": tok, "quantizationV2": pv2,
            "robustnessTrim60": trim or None,
            "baselines": {"zeroShot": {"mcc": zs["mcc"], "ci": zs["mccCi"]}, "kmer": {"mcc": km["mcc"], "ci": km["mccCi"]}, "majority": {"mcc": S["majority"]["mcc"]}},
            "literature": lit, "bandPosition": pos,
            "stages": [{"id": "zeroshot", "label": "General-purpose language model, same prompt", "sub": "Qwen3-4B-Base, zero-shot", "mcc": zs["mcc"]},
                       {"id": "v1", "label": "Fine-tuned, raw input (v1)", "sub": "mean of three seeds", "mcc": v1["mccMean"]},
                       {"id": "v2", "label": "Fine-tuned, spaced input (v2)", "sub": "mean of three seeds", "mcc": v2["mccMean"]}],
            "caveats": caveats}


# --------------------------------------------------------------------------------------------- everything
def build() -> dict:
    test = load_test()
    y = test.label.values
    P = load_predictions(test)
    systems = systems_table(y, P)
    ctrl = hardware_control(y, P, systems)
    ctrls_v1, ctrls_v2 = controls("model_robustness.json"), controls("model_robustness_v2spaced.json")
    pv2 = parity_v2()
    tok, spd = tokens(), speed()
    fail = failure(test, P)
    mdl = models(y, P, systems, pv2, tok, spd, ctrl, dev_acceptance(), ctrls_v1, ctrls_v2, fail["shareFraction"])
    pv2_paired = mdl["paired"]["vsKmer"]
    return {
        "_arrays": {"y": y, "P": P, "test": test},  # plotting only, never serialised
        "systems": systems, "literature": LITERATURE, "seeds": seeds(), "paired": paired(), "pairedV2": pv2_paired, "curves": curves(y, P),
        "calibration": calibration(y, P, "tuned"), "calibrationV2": calibration(y, P, "tuned_v2"),
        "parity": parity(y, P, systems), "parityV2": pv2, "training": training(), "failure": fail,
        "controls": ctrls_v1, "controlsV2": ctrls_v2, "engine": engine(), "adaptation": adaptation(),
        "models": mdl, "didNotWork": did_not_work(systems),
    }


def serialisable(D: dict) -> dict:
    return {k: v for k, v in D.items() if not k.startswith("_")}
