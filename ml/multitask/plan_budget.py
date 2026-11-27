"""Measure real prompt token lengths per task (Qwen3 tokenizer, v3 prompt) and size each pre-registered tier.

    python ml/multitask/plan_budget.py [--throughput 1800]

Writes benchmarks/reports/multi/token_budget.json.  Throughput default 1,800 tokens/s is the figure measured for
this LoRA on an L4 (run1 trained 47,073 rows x ~110 tokens x 2 epochs in 5,047 s of Trainer time = about 2,050
tokens/s incl. padding; 1,800 is used as the conservative planning number).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_mixture import cap_for  # noqa: E402
from prompts_multi import build_prompt, load_registry  # noqa: E402

MT = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--throughput", type=float, default=1800.0)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("unsloth/Qwen3-4B-Base")
    cfg = json.loads((MT / "mixture_config.json").read_text())
    per_task = {}
    for t in load_registry()["tasks"]:
        pool = pd.read_csv(MT / "data" / "prepared" / t["id"] / "train_pool.csv")
        samp = pool.sample(n=min(len(pool), 400), random_state=3407)
        L = np.array([len(tok(build_prompt(t["id"], s), add_special_tokens=False).input_ids) + 1 for s in samp.sequence])
        per_task[t["id"]] = {"pool": len(pool), "mean_tokens": float(L.mean()), "max_tokens_in_sample": int(L.max())}
    rep = {"throughput_tokens_per_s": a.throughput, "tasks": per_task, "tiers": {}}
    for name, tier in cfg["tiers"].items():
        rows = tok_ep = 0
        for t in load_registry()["tasks"]:
            cap = cap_for(t, tier["caps"])
            n = min(per_task[t["id"]]["pool"], cap) if cap else 0
            rows += n
            tok_ep += n * per_task[t["id"]]["mean_tokens"]
        hours = tok_ep * tier["epochs"] / a.throughput / 3600
        rep["tiers"][name] = {"rows": int(rows), "tokens_per_epoch": int(tok_ep), "epochs": tier["epochs"],
                              "est_train_hours_at_throughput": round(hours, 2),
                              "est_compute_units_l4_2.3cu_per_h": round(hours * 2.3, 1)}
    out = MT.parents[1] / "benchmarks" / "reports" / "multi" / "token_budget.json"
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["tiers"], indent=1))
    print("max prompt tokens in sample per task:", {k: v["max_tokens_in_sample"] for k, v in per_task.items()})


if __name__ == "__main__":
    main()
