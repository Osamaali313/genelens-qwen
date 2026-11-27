"""Metrics for binary and 3-class tasks with stratified bootstrap CIs (multiclass-safe; CPU, numpy only)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score


def _mcc_from_conf(c: np.ndarray) -> float:
    """Multiclass MCC (Gorodkin) from a confusion matrix c[true, pred]; equals sklearn's matthews_corrcoef."""
    t = c.sum(axis=1).astype(float)
    p = c.sum(axis=0).astype(float)
    n = float(c.sum())
    cov = np.trace(c) * n - float(t @ p)
    den = np.sqrt(n * n - float(p @ p)) * np.sqrt(n * n - float(t @ t))
    return 0.0 if den == 0 else float(cov / den)


def _macro_f1_from_conf(c: np.ndarray) -> float:
    tp = np.diag(c).astype(float)
    den = c.sum(axis=0) + c.sum(axis=1)
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def _conf(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)


def task_metrics(y_true, pred, n_classes: int, score=None) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(pred, dtype=int)
    out = {"n": int(len(y)), "mcc": float(matthews_corrcoef(y, p)), "accuracy": float(accuracy_score(y, p)),
           "macro_f1": float(f1_score(y, p, average="macro", labels=list(range(n_classes)), zero_division=0))}
    if n_classes == 2 and score is not None and np.unique(y).size == 2:
        out["auroc"] = float(roc_auc_score(y, np.asarray(score, dtype=float)))
    return out


def bootstrap_ci(y_true, pred, n_classes: int, reps: int = 1000, seed: int = 3407) -> dict:
    """Class-stratified percentile bootstrap, 95% CIs for mcc / macro_f1 / accuracy."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(pred, dtype=int)
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == c) for c in range(n_classes)]
    by_class = [i for i in by_class if len(i)]
    res = {"mcc": [], "macro_f1": [], "accuracy": []}
    for _ in range(reps):
        idx = np.concatenate([rng.choice(i, size=len(i), replace=True) for i in by_class])
        c = _conf(y[idx], p[idx], n_classes)
        res["mcc"].append(_mcc_from_conf(c))
        res["macro_f1"].append(_macro_f1_from_conf(c))
        res["accuracy"].append(float(np.trace(c) / c.sum()))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in res.items()}


def paired_delta_ci(y_true, pred_a, pred_b, n_classes: int, metric: str = "mcc", reps: int = 1000,
                    seed: int = 3407) -> dict:
    """Paired stratified bootstrap of metric(B) - metric(A)."""
    y = np.asarray(y_true, dtype=int)
    pa, pb = np.asarray(pred_a, dtype=int), np.asarray(pred_b, dtype=int)
    f = _mcc_from_conf if metric == "mcc" else _macro_f1_from_conf
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in range(n_classes)]
    groups = [g for g in groups if len(g)]
    d = []
    for _ in range(reps):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        d.append(f(_conf(y[idx], pb[idx], n_classes)) - f(_conf(y[idx], pa[idx], n_classes)))
    pt = f(_conf(y, pb, n_classes)) - f(_conf(y, pa, n_classes))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"metric": metric, "delta_b_minus_a": float(pt), "ci95": [float(lo), float(hi)], "reps": reps}
