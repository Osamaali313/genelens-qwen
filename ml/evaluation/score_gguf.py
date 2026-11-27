"""Score a split with a GGUF via a llama-server sidecar; compare with HF predictions.

Uses the exact scoring API verified in research/LOCAL_INFERENCE.md: /completion with n_predict=1,
logit_bias on the two label tokens, post-sampling probabilities. p1 = P("1") among {"0","1"}.

    python ml/evaluation/score_gguf.py --gguf X.gguf --split dev --name gguf_q8_dev --out DIR \
        --server /content/llama.cpp/build/bin/llama-server --n 1000 --compare hf_predictions.csv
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

from genelens.metrics import classification_metrics  # noqa: E402
from genelens.prompts import PROMPT_VERSION, PROMPT_VERSIONS, build_prompt  # noqa: E402

ID0, ID1 = 15, 16  # Qwen3 tokenizer: "0" and "1" (verified at training time via label_token_ids)


def p1_of(base: str, seq: str) -> float:
    body = {"prompt": build_prompt(seq), "n_predict": 1, "cache_prompt": False, "temperature": 1.0,
            "samplers": ["temperature"], "logit_bias": [[ID0, 100], [ID1, 100]],
            "n_probs": 2, "post_sampling_probs": True}
    r = requests.post(f"{base}/completion", json=body, timeout=900)
    r.raise_for_status()
    top = r.json()["completion_probabilities"][0]["top_probs"]
    probs = {t["id"]: t["prob"] for t in top}
    if ID1 not in probs and ID0 not in probs:
        raise RuntimeError(f"label tokens missing from top_probs: {top}")
    p1 = probs.get(ID1, 0.0)
    p0 = probs.get(ID0, 0.0)
    return p1 / (p0 + p1) if (p0 + p1) > 0 else 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "clean"))
    ap.add_argument("--n", type=int, default=0, help="first-N rows (0 = all)")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--compare", help="HF predictions CSV (same split) for parity stats")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--prompt-version", choices=PROMPT_VERSIONS, default=PROMPT_VERSION,
                    help="prompt format the GGUF was trained with (default: the shipped raw prompt)")
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("test split is frozen: pass --final")
    if a.prompt_version != PROMPT_VERSION:
        # Only for a non-default version: score_gguf_variant.py replaces the module-level build_prompt itself and
        # never passes this flag, so its one-argument replacement is left alone.
        global build_prompt
        _base_build_prompt, _version = build_prompt, a.prompt_version
        build_prompt = lambda s: _base_build_prompt(s, _version)  # noqa: E731
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(Path(a.data) / f"{a.split}.csv")
    if a.n:
        df = df.iloc[:a.n].reset_index(drop=True)

    srv = subprocess.Popen([a.server, "-m", a.gguf, "--port", str(a.port), "-ngl", str(a.ngl), "-c", "2048",
                            "-np", "4", "--no-webui"], stdout=open(out / f"{a.name}_server.log", "w"),
                           stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{a.port}"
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
        # Guard against a stale server on the same port answering for the wrong model.
        if srv.poll() is not None:
            raise RuntimeError("our llama-server exited; another process may own this port")
        props = requests.get(f"{base}/props", timeout=10).json()
        served = str(props.get("model_path") or props.get("model_alias") or "")
        if served and Path(a.gguf).name not in served:
            raise RuntimeError(f"port {a.port} serves {served!r}, expected {Path(a.gguf).name!r}")
        t0 = time.time()
        with ThreadPoolExecutor(4) as ex:
            p1 = np.array(list(ex.map(lambda s: p1_of(base, s), df.sequence)))
        dt = time.time() - t0
    finally:
        srv.terminate()
        srv.wait(timeout=30)

    eps = 1e-6
    z = np.log(np.clip(p1, eps, 1 - eps) / (1 - np.clip(p1, eps, 1 - eps)))
    pred = (p1 > 0.5).astype(int)
    m = classification_metrics(df.label, pred, p1)
    res = {"name": a.name, "gguf": a.gguf, "gguf_bytes": Path(a.gguf).stat().st_size, "split": a.split, "n": len(df),
           "seconds_total": round(dt, 1), "ms_per_seq": round(1000 * dt / len(df), 2), "metrics": m,
           "prompt_version": a.prompt_version}
    if a.compare:
        hf = pd.read_csv(a.compare).iloc[:len(df)].reset_index(drop=True)
        # align by row position (test has duplicated sequences, so a join on sequence text would multiply rows)
        assert list(hf["sequence"]) == list(df["sequence"]), "HF predictions are not in the same row order"
        res["parity_vs_hf"] = {
            "prediction_agreement": float(np.mean(hf["pred"].values == pred)),
            "z_pearson": float(np.corrcoef(hf["z"].values, z)[0, 1]),
            "max_abs_dz": float(np.max(np.abs(hf["z"].values - z))),
            "hf_mcc": classification_metrics(df.label, hf["pred"].values, hf["z"].values)["mcc"],
        }
    pd.DataFrame({"sequence": df.sequence, "label": df.label, "z": z, "p1": p1, "pred": pred}).to_csv(
        out / f"{a.name}_predictions.csv", index=False)
    (out / f"{a.name}_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("name", "n", "ms_per_seq")}),
          {k: round(v, 4) for k, v in m.items() if isinstance(v, float)}, res.get("parity_vs_hf"))


if __name__ == "__main__":
    main()
