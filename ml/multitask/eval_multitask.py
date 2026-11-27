"""Score every task of GeneLens-Multi with the final adapter (runs on the Colab GPU).

    python ml/multitask/eval_multitask.py --adapter /content/multi_run1/adapter --split dev --data /content/mix --out /content/eval_dev
    python ml/multitask/eval_multitask.py --adapter ... --split test --final --data /content/testdata --out /content/eval_test

dev : reads <data>/dev/<task>.csv
test: reads <data>/<task>/test.csv ; requires --final; the authoritative test-access log is the LOCAL
      benchmarks/reports/multi/test_access_log.jsonl (entries are appended before this is launched, rule R3);
      this script additionally keeps its own append-only copy in --out.
Output per task: <split>_predictions_<task>.csv (sequence,label,l0,l1,l2,pred) ; <split>_metrics.json
(MCC, macro-F1, accuracy [, AUROC] with stratified bootstrap 95% CIs).
"""
from __future__ import annotations

import unsloth  # noqa: F401,I001
from unsloth import FastLanguageModel

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mt_metrics import bootstrap_ci, task_metrics  # noqa: E402
from mt_scoring import predict, score_of, score_rows  # noqa: E402
from prompts_multi import PROMPT_VERSION, get_task, task_ids  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("test split is frozen: pass --final")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    want = [t for t in (a.tasks.split(",") if a.tasks else task_ids()) if t]
    model, tok = FastLanguageModel.from_pretrained(a.adapter, max_seq_length=a.max_len, dtype=None, load_in_4bit=False)
    metrics_path = out / f"{a.split}_metrics.json"
    results = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for tid in want:
        if tid in results:
            print("skip (done)", tid, flush=True)
            continue
        path = Path(a.data) / ("dev" if a.split == "dev" else tid) / (f"{tid}.csv" if a.split == "dev" else "test.csv")
        if not path.exists():
            print("MISSING", path, flush=True)
            continue
        df = pd.read_csv(path)
        nc = get_task(tid)["n_classes"]
        if a.split == "test":
            with open(out / "test_access_log_vm.jsonl", "a") as f:  # append-only
                f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "task": tid,
                                    "n_rows": len(df), "adapter": a.adapter}) + "\n")
        t0 = time.time()
        z = score_rows(model, tok, [tid] * len(df), list(df.sequence), bs=a.bs)
        pred = predict(z, nc)
        m = task_metrics(df.label, pred, nc, score_of(z, nc) if nc == 2 else None)
        m["ci95"] = bootstrap_ci(df.label, pred, nc, reps=a.reps)
        m["seconds"] = round(time.time() - t0, 1)
        pd.DataFrame({"sequence": df.sequence, "label": df.label, "l0": z[:, 0], "l1": z[:, 1],
                      "l2": z[:, 2], "pred": pred}).to_csv(out / f"{a.split}_predictions_{tid}.csv", index=False)
        results[tid] = m
        results["_meta"] = {"prompt_version": PROMPT_VERSION, "adapter": a.adapter, "split": a.split}
        metrics_path.write_text(json.dumps(results, indent=1))
        print(tid, a.split, {k: round(v, 4) for k, v in m.items() if isinstance(v, float)}, flush=True)
    print("EVAL DONE", a.split, flush=True)


if __name__ == "__main__":
    main()
