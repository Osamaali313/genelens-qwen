"""Metrics, bootstrap confidence intervals and paired significance tests."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)


def classification_metrics(y_true, pred, score=None) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y)),
        "mcc": float(matthews_corrcoef(y, p)),
        "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
        "f1_class0": float(f1_score(y, p, pos_label=0, zero_division=0)),
        "f1_class1": float(f1_score(y, p, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y, p, zero_division=0)),
        "recall": float(recall_score(y, p, zero_division=0)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if score is not None and np.unique(y).size == 2:
        s = np.asarray(score, dtype=float)
        out["auroc"] = float(roc_auc_score(y, s))
        out["auprc"] = float(average_precision_score(y, s))
    return out


def _stratified_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    parts = []
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        parts.append(rng.choice(idx, size=len(idx), replace=True))
    return np.concatenate(parts)


def _count_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """MCC, accuracy and macro-F1 straight from confusion counts (exact, ~1000x faster than sklearn)."""
    tp = float(np.sum((y == 1) & (p == 1)))
    tn = float(np.sum((y == 0) & (p == 0)))
    fp = float(np.sum((y == 0) & (p == 1)))
    fn = float(np.sum((y == 1) & (p == 0)))
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = 0.0 if denom == 0 else (tp * tn - fp * fn) / denom
    f1_1 = 0.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)
    f1_0 = 0.0 if (2 * tn + fn + fp) == 0 else 2 * tn / (2 * tn + fn + fp)
    return {"mcc": mcc, "accuracy": (tp + tn) / (tp + tn + fp + fn), "macro_f1": (f1_0 + f1_1) / 2}


def bootstrap_ci(y_true, pred, score=None, reps: int = 1000, seed: int = 3407,
                 metrics=("mcc", "macro_f1", "accuracy", "auroc", "auprc")) -> dict:
    """Stratified percentile bootstrap 95% CIs (count-based metrics; sklearn only for AUROC/AUPRC)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(pred, dtype=int)
    s = None if score is None else np.asarray(score, dtype=float)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {m: [] for m in metrics}
    want_rank = s is not None and np.unique(y).size == 2 and any(k in metrics for k in ("auroc", "auprc"))
    for _ in range(reps):
        i = _stratified_indices(y, rng)
        cm = _count_metrics(y[i], p[i])
        for k in ("mcc", "macro_f1", "accuracy"):
            if k in samples:
                samples[k].append(cm[k])
        if want_rank:
            if "auroc" in samples:
                samples["auroc"].append(float(roc_auc_score(y[i], s[i])))
            if "auprc" in samples:
                samples["auprc"].append(float(average_precision_score(y[i], s[i])))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in samples.items() if v}


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Exact two-sided McNemar test on paired correctness (A vs B)."""
    y = np.asarray(y_true, dtype=int)
    a_ok = np.asarray(pred_a, dtype=int) == y
    b_ok = np.asarray(pred_b, dtype=int) == y
    b01 = int(np.sum(a_ok & ~b_ok))  # A right, B wrong
    b10 = int(np.sum(~a_ok & b_ok))  # A wrong, B right
    n = b01 + b10
    pval = 1.0 if n == 0 else float(binomtest(min(b01, b10), n, 0.5).pvalue)
    return {"a_only_correct": b01, "b_only_correct": b10, "p_value": pval}


def paired_bootstrap_delta(y_true, pred_a, pred_b, metric: str = "mcc",
                           reps: int = 2000, seed: int = 3407) -> dict:
    """Paired stratified bootstrap of metric(B) - metric(A)."""
    y = np.asarray(y_true, dtype=int)
    pa = np.asarray(pred_a, dtype=int)
    pb = np.asarray(pred_b, dtype=int)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(reps):
        i = _stratified_indices(y, rng)
        deltas.append(_count_metrics(y[i], pb[i])[metric] - _count_metrics(y[i], pa[i])[metric])
    point = _count_metrics(y, pb)[metric] - _count_metrics(y, pa)[metric]
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"metric": metric, "delta_b_minus_a": float(point),
            "ci95": [float(lo), float(hi)], "reps": reps}


def agreement(pred_a, pred_b) -> float:
    return float(np.mean(np.asarray(pred_a) == np.asarray(pred_b)))
