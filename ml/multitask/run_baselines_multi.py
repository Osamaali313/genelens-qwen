"""Per-task 1-6-mer count logistic-regression baseline (same pipeline as ml/genelens/baselines.py, extended to 3 classes).

    python ml/multitask/run_baselines_multi.py --split dev [--tasks a,b]          # dev, any time
    python ml/multitask/run_baselines_multi.py --split test --final               # once per task (logged, R3)

Trains on (a) the full leakage-filtered train pool (primary comparator, R2) and (b) the same capped rows the
multi-task model saw (needs --mix DIR).  Majority-class is reported too.  CPU only; run with nice.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mt_metrics import bootstrap_ci, task_metrics  # noqa: E402
from prompts_multi import load_registry  # noqa: E402
from access_gate import log_access  # noqa: E402

MT = Path(__file__).resolve().parent
OUT = MT.parents[1] / "benchmarks" / "reports" / "multi"


def fit_kmer(seqs, y, seed=3407):
    m = make_pipeline(CountVectorizer(analyzer="char", ngram_range=(1, 6), lowercase=False),
                      LogisticRegression(max_iter=2000, C=0.1, random_state=seed))
    return m.fit(seqs, y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--mix", default="", help="mixture dir (for the capped-train variant)")
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("test split is frozen: pass --final")
    want = set(a.tasks.split(",")) - {""}
    mix = pd.read_csv(Path(a.mix) / "train.csv") if a.mix else None
    OUT.mkdir(parents=True, exist_ok=True)
    res_path = OUT / f"baselines_kmer_{a.split}.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    for t in load_registry()["tasks"]:
        tid, nc = t["id"], t["n_classes"]
        if want and tid not in want:
            continue
        if tid in results:
            print("skip (done)", tid, flush=True)
            continue
        pool = pd.read_csv(MT / "data" / "prepared" / tid / "train_pool.csv")
        path = MT / "data" / ("prepared" if a.split == "dev" else "prepared_test") / tid / f"{a.split}.csv"
        ev = pd.read_csv(path)
        if a.split == "test":
            log_access(tid, "kmer1-6_logreg_full_pool", len(ev), "R3 final evaluation (baseline)")
        r = {"n": len(ev), "n_train_full_pool": len(pool)}
        m = fit_kmer(list(pool.sequence), pool.label)
        pred = m.predict(list(ev.sequence)).astype(int)
        r["kmer_full_pool"] = task_metrics(ev.label, pred, nc, m.predict_proba(list(ev.sequence))[:, 1] if nc == 2 else None)
        r["kmer_full_pool"]["ci95"] = bootstrap_ci(ev.label, pred, nc)
        maj = int(pool.label.mode()[0])
        r["majority"] = task_metrics(ev.label, np.full(len(ev), maj), nc)
        if mix is not None and tid in set(mix.task):
            sub = mix[mix.task == tid]
            m2 = fit_kmer(list(sub.sequence), sub.label)
            p2 = m2.predict(list(ev.sequence)).astype(int)
            r["kmer_capped_train"] = task_metrics(ev.label, p2, nc)
            r["kmer_capped_train"]["ci95"] = bootstrap_ci(ev.label, p2, nc)
            r["n_train_capped"] = len(sub)
        pd.DataFrame({"sequence": ev.sequence, "label": ev.label, "pred": pred}).to_csv(
            OUT / f"baseline_kmer_{a.split}_{tid}_predictions.csv", index=False)
        results[tid] = r
        res_path.write_text(json.dumps(results, indent=1))
        print(tid, a.split, "kmer MCC", round(r["kmer_full_pool"]["mcc"], 4), flush=True)


if __name__ == "__main__":
    main()
