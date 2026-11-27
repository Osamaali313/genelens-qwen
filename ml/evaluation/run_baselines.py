"""Fit non-LLM baselines on the frozen train split and score dev (or test with --final).

    python ml/evaluation/run_baselines.py            # dev only
    python ml/evaluation/run_baselines.py --final    # frozen test; run ONCE per protocol
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

from genelens.baselines import fit_baselines, predict_baseline  # noqa: E402
from genelens.metrics import bootstrap_ci, classification_metrics  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="score the frozen test split")
    ap.add_argument("--reps", type=int, default=1000)
    args = ap.parse_args()
    split = "test" if args.final else "dev"

    train = pd.read_csv(ROOT / "data" / "clean" / "train.csv")
    ev = pd.read_csv(ROOT / "data" / "clean" / f"{split}.csv")
    models = fit_baselines(list(train.sequence), list(train.label))

    report, preds = {}, ev[["sequence", "label"]].copy()
    for name, model in models.items():
        pred, score = predict_baseline(name, model, list(ev.sequence))
        report[name] = classification_metrics(ev.label, pred, score if name != "majority" else None)
        report[name]["ci95"] = bootstrap_ci(ev.label, pred, score if name != "majority" else None,
                                            reps=args.reps)
        preds[f"{name}_pred"], preds[f"{name}_score"] = pred, score

    (ROOT / "benchmarks" / "reports").mkdir(parents=True, exist_ok=True)
    (ROOT / "benchmarks" / "predictions").mkdir(parents=True, exist_ok=True)
    (ROOT / "benchmarks" / "reports" / f"baselines_{split}.json").write_text(json.dumps(
        {"split": split, "n_train": len(train), "n_eval": len(ev), "results": report}, indent=2))
    preds.to_csv(ROOT / "benchmarks" / "predictions" / f"baselines_{split}.csv", index=False)
    for name, m in report.items():
        print(f"{split:5s} {name:16s} MCC={m['mcc']:.4f} acc={m['accuracy']:.4f} "
              f"F1={m['macro_f1']:.4f} AUROC={m.get('auroc', float('nan')):.4f} "
              f"MCC95%CI={m['ci95']['mcc']}")


if __name__ == "__main__":
    main()
