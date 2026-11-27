"""Generate tests/fixtures/adapt_sklearn.json: reference numbers from scikit-learn / scipy / ml.genelens.metrics.

Run from the project root inside the WSL venv (Python is needed ONLY to make these test fixtures; the app is pure TypeScript):

    source ~/genelens-venv/bin/activate
    PYTHONPATH=. python desktop/tests/fixtures/adapt_make_fixtures.py

Everything is synthetic and seeded. The TypeScript tests (tests/adapt_numerics.test.ts) assert that src/shared/adapt/*
reproduces these numbers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binomtest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler

from ml.genelens.metrics import bootstrap_ci, mcnemar_exact, paired_bootstrap_delta

OUT = Path(__file__).with_name("adapt_sklearn.json")
rng = np.random.default_rng(20261126)


def lr_case(n, d, C, class_weight, seed):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, d)) * r.uniform(0.5, 3, size=d) + r.uniform(-2, 2, size=d)
    w = r.normal(size=d)
    y = (r.random(n) < 1 / (1 + np.exp(-(X @ w) / 3))).astype(int)
    Xs = StandardScaler().fit_transform(X)  # population std (ddof=0), same as the TypeScript scaler
    m = LogisticRegression(C=C, penalty="l2", solver="lbfgs", tol=1e-12, max_iter=100000, class_weight=class_weight).fit(Xs, y)
    return {
        "X": X.tolist(), "y": y.tolist(), "C": C, "class_weight": class_weight or "none",
        "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]), "proba": m.predict_proba(Xs)[:, 1].tolist(),
    }


def masked_case(n, d, C, pen0, seed):
    """Column 0 is (almost) unpenalised, as the model score z is in the app; no sklearn equivalent, so use scipy."""
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, d))
    y = (r.random(n) < 1 / (1 + np.exp(-(1.5 * X[:, 0] + 0.5 * X[:, 1])))).astype(int)
    pen = np.ones(d)
    pen[0] = pen0

    def f(b):
        w, b0 = b[:d], b[d]
        e = X @ w + b0
        loss = np.sum(np.logaddexp(0, e) - y * e)
        return 0.5 * np.sum(pen * w * w) + C * loss

    def g(b):
        w, b0 = b[:d], b[d]
        e = X @ w + b0
        p = 1 / (1 + np.exp(-e))
        gw = pen * w + C * (X.T @ (p - y))
        return np.concatenate([gw, [C * np.sum(p - y)]])

    res = minimize(f, np.zeros(d + 1), jac=g, method="BFGS", options={"gtol": 1e-11, "maxiter": 10000})
    return {"X": X.tolist(), "y": y.tolist(), "C": C, "pen0": pen0, "coef": res.x[:d].tolist(), "intercept": float(res.x[d])}


def ece10(y, p):
    bins = np.minimum((p * 10).astype(int), 9)
    n = len(y)
    e = 0.0
    for b in range(10):
        m = bins == b
        if m.any():
            e += m.sum() / n * abs(y[m].mean() - p[m].mean())
    return float(e)


def main():
    out = {}
    out["logistic"] = [
        lr_case(120, 12, 0.1, None, 1),
        lr_case(120, 12, 1.0, "balanced", 2),
        lr_case(150, 100, 0.03, None, 3),
    ]
    out["logistic_masked"] = [masked_case(200, 8, 1.0, 1e-4, 4), masked_case(150, 30, 0.1, 1e-4, 5)]

    # Platt: unpenalised logistic on the single raw score.
    z = rng.normal(0, 3, 300).clip(-15, 15)
    y = (rng.random(300) < 1 / (1 + np.exp(-(0.4 * z - 0.7)))).astype(int)
    pm = LogisticRegression(C=1e6, tol=1e-12, max_iter=100000).fit(z.reshape(-1, 1), y)
    out["platt"] = {"z": z.tolist(), "y": y.tolist(), "a": float(pm.coef_[0][0]), "b": float(pm.intercept_[0]),
                    "p": pm.predict_proba(z.reshape(-1, 1))[:, 1].tolist()}

    # Isotonic with ties and out-of-range queries (sklearn clips outside the fitted range).
    xi = np.round(rng.normal(0, 2, 200), 1)
    yi = (rng.random(200) < 1 / (1 + np.exp(-xi))).astype(int)
    iso = IsotonicRegression(out_of_bounds="clip").fit(xi, yi)
    grid = np.linspace(-9, 9, 73)
    out["isotonic"] = {"x": xi.tolist(), "y": yi.tolist(), "x_thresholds": iso.X_thresholds_.tolist(),
                       "y_thresholds": iso.y_thresholds_.tolist(), "grid": grid.tolist(), "pred": iso.predict(grid).tolist()}

    # Metrics (probabilities with ties, none at 0/1 so log-loss clipping is irrelevant).
    pm_y = rng.integers(0, 2, 400)
    pm_p = np.clip(np.round(0.5 + (pm_y - 0.5) * rng.uniform(0, 0.8, 400) + rng.normal(0, 0.2, 400), 2), 0.01, 0.99)
    pred = (pm_p > 0.5).astype(int)
    out["metrics"] = {"y": pm_y.tolist(), "p": pm_p.tolist(), "mcc": float(matthews_corrcoef(pm_y, pred)),
                      "accuracy": float((pm_y == pred).mean()), "auroc": float(roc_auc_score(pm_y, pm_p)),
                      "brier": float(brier_score_loss(pm_y, pm_p)), "log_loss": float(log_loss(pm_y, pm_p)), "ece": ece10(pm_y, pm_p)}

    # McNemar (exact, two-sided) and the paired / plain bootstraps from the project's own Python module.
    cases = []
    for k in range(6):
        yy = rng.integers(0, 2, 150)
        a = np.where(rng.random(150) < 0.7, yy, 1 - yy)
        b = np.where(rng.random(150) < 0.7 + 0.04 * k, yy, 1 - yy)
        cases.append({"y": yy.tolist(), "a": a.tolist(), "b": b.tolist(), **mcnemar_exact(yy, a, b)})
    cases.append({"y": [0, 1], "a": [0, 1], "b": [0, 1], "a_only_correct": 0, "b_only_correct": 0, "p_value": 1.0})
    out["mcnemar"] = cases
    out["scipy_binom_check"] = [{"k": k, "n": n, "p": float(binomtest(k, n, 0.5).pvalue)} for k, n in [(3, 10), (0, 12), (40, 100), (200, 421)]]

    yb = rng.integers(0, 2, 1500)
    pa = np.where(rng.random(1500) < 0.68, yb, 1 - yb)
    pb = np.where(rng.random(1500) < 0.74, yb, 1 - yb)
    out["bootstrap"] = {"y": yb.tolist(), "a": pa.tolist(), "b": pb.tolist(),
                        "paired_mcc": paired_bootstrap_delta(yb, pa, pb, "mcc", reps=4000, seed=7),
                        "ci_mcc": bootstrap_ci(yb, pb, reps=4000, seed=7, metrics=("mcc",))["mcc"]}

    # Feature fixtures: independently implemented in Python (k-mer frequencies, canonical RC pooling).
    def feats(s, kmax, rc):
        comp = {"A": "T", "C": "G", "G": "C", "T": "A"}
        rcs = lambda t: "".join(comp[c] for c in reversed(t))
        gc = (s.count("G") + s.count("C")) / len(s)
        f = [gc, float(np.log(len(s) / 70))]
        import itertools
        for k in range(1, kmax + 1):
            kmers = ["".join(t) for t in itertools.product("ACGT", repeat=k)]
            cnt = {t: 0 for t in kmers}
            for i in range(len(s) - k + 1):
                cnt[s[i:i + k]] += 1
            n = len(s) - k + 1
            if rc:
                slot, order = {}, []
                for t in kmers:
                    if t in slot:
                        continue
                    slot[t] = slot[rcs(t)] = len(order)
                    order.append(t)
                acc = [0.0] * len(order)
                for t in kmers:
                    acc[slot[t]] += cnt[t] / n
                f += acc
            else:
                f += [cnt[t] / n for t in kmers]
        return f

    seqs = ["".join(rng.choice(list("ACGT"), 70)) for _ in range(3)] + ["".join(rng.choice(list("ACGT"), 41))]
    out["features"] = [{"seq": s, "plain": feats(s, 4, False), "rc": feats(s, 4, True), "plain2": feats(s, 2, False)} for s in seqs]

    OUT.write_text(json.dumps(out))
    print("wrote", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    sys.exit(main())
