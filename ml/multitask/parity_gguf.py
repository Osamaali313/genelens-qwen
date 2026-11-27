"""GGUF-vs-HF prediction parity for GeneLens-Multi through llama-server, using the desktop app's request shape.

    python ml/multitask/parity_gguf.py --gguf X.gguf --server /content/llama.cpp/build/bin/llama-server \
        --hf_preds /content/eval_dev --data /content/mix --out /content/parity --n_per_task 300

For each task: a label-stratified sample (seed 3407) of >= n_per_task DEV rows (all rows if the dev split is
smaller); the HF side is read from eval_multitask.py's dev predictions (same rows, same prompts); the GGUF side
POSTs /completion exactly like desktop/src/main/sidecar.ts (n_predict=1, cache_prompt=false, temperature 1,
samplers [temperature], logit_bias +100 on the task's digit tokens, n_probs = n_classes, post_sampling_probs).
Rule: >= 98% prediction agreement per task.  Dev only; the test split is never touched here.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mt_metrics import task_metrics  # noqa: E402
from prompts_multi import build_prompt, get_task, label_token_ids, task_ids  # noqa: E402


def probs_of(base: str, task: str, seq: str) -> np.ndarray:
    ids = label_token_ids(task)
    body = {"prompt": build_prompt(task, seq), "n_predict": 1, "cache_prompt": False, "temperature": 1.0,
            "samplers": ["temperature"], "logit_bias": [[i, 100] for i in ids],
            "n_probs": len(ids), "post_sampling_probs": True}
    r = requests.post(f"{base}/completion", json=body, timeout=900)
    r.raise_for_status()
    top = {t["id"]: t["prob"] for t in r.json()["completion_probabilities"][0]["top_probs"]}
    p = np.array([top.get(i, 0.0) for i in ids], dtype=float)
    if p.sum() <= 0:
        raise RuntimeError(f"label tokens missing from top_probs for {task}: {top}")
    return p / p.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--hf_preds", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_per_task", type=int, default=300)
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--tasks", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([a.server, "-m", a.gguf, "--port", str(a.port), "-ngl", "99", "-c", "2048", "-np", "4",
                            "--no-webui"], stdout=open(out / "server.log", "w"), stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{a.port}"
    res = {}
    try:
        for _ in range(180):
            try:
                if requests.get(f"{base}/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        else:
            raise RuntimeError("llama-server did not become healthy")
        if srv.poll() is not None:
            raise RuntimeError("our llama-server exited; another process may own this port")
        for tid in [t for t in (a.tasks.split(",") if a.tasks else task_ids()) if t]:
            dev_path = Path(a.data) / "dev" / f"{tid}.csv"
            hf_path = Path(a.hf_preds) / f"dev_predictions_{tid}.csv"
            if not dev_path.exists() or not hf_path.exists():
                print("MISSING", tid, flush=True)
                continue
            dev = pd.read_csv(dev_path)
            hf = pd.read_csv(hf_path)
            assert list(hf.sequence) == list(dev.sequence), f"{tid}: HF predictions not in dev row order"
            nc = get_task(tid)["n_classes"]
            rng = np.random.default_rng(3407)
            n = min(a.n_per_task, len(dev))
            frac = n / len(dev)
            lab = dev.label.values
            idx = np.sort(np.concatenate([
                rng.choice(np.flatnonzero(lab == c), size=min(max(1, round(frac * (lab == c).sum())), (lab == c).sum()),
                           replace=False) for c in range(nc)]))
            sub = dev.iloc[idx].reset_index(drop=True)
            t0 = time.time()
            with ThreadPoolExecutor(4) as ex:
                P = np.array(list(ex.map(lambda s: probs_of(base, tid, s), sub.sequence)))
            pred = P.argmax(axis=1)
            hfp = hf.pred.values[idx]
            agree = float(np.mean(pred == hfp))
            res[tid] = {"n": int(len(sub)), "agreement": agree,
                        "gguf_metrics": task_metrics(sub.label, pred, nc),
                        "hf_metrics_same_rows": task_metrics(sub.label, hfp, nc),
                        "seconds": round(time.time() - t0, 1), "pass_98pct": bool(agree >= 0.98)}
            pd.DataFrame({"sequence": sub.sequence, "label": sub.label, "gguf_pred": pred, "hf_pred": hfp,
                          **{f"p{c}": P[:, c] for c in range(nc)}}).to_csv(out / f"parity_{tid}.csv", index=False)
            (out / "parity_summary.json").write_text(json.dumps(res, indent=1))
            print(tid, "n", len(sub), "agreement", round(agree, 4), "gguf mcc", round(res[tid]["gguf_metrics"]["mcc"], 4),
                  "hf mcc", round(res[tid]["hf_metrics_same_rows"]["mcc"], 4), flush=True)
    finally:
        srv.terminate()
        srv.wait(timeout=30)
    print("PARITY DONE", flush=True)


if __name__ == "__main__":
    main()
