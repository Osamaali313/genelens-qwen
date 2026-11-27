"""Assemble ml/multitask/tasks.json (single source of truth for Python AND the desktop app).

    python ml/multitask/build_tasks_json.py

Merges task_spec.SPECS (hand-authored) with measured sizes/class balance (prepared_manifest + leakage_report)
and raw-file SHA-256 (raw_manifest.json).  Re-run after prep_data.py.  Training scope (`in_training`, caps) is
added by build_mixture.py from the pre-registered config, so it is not here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task_spec import MODELS, PAPER, PROMPT_VERSION, PUB, SPECS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MT = ROOT / "ml" / "multitask"
TEMPLATE = "Task: {description}\nResearch use only; not a medical diagnosis.\nSequence: {sequence}\nLabel:"
ANSWER_IDS = {"0": 15, "1": 16, "2": 17}  # Qwen3 tokenizer, verified: encode("0")==[15], "1"->[16], "2"->[17]


def main() -> None:
    rep = json.loads((ROOT / "benchmarks" / "reports" / "multi" / "leakage_report.json").read_text())["per_task"]
    raw = json.loads((MT / "data" / "raw_manifest.json").read_text())
    tasks = []
    for sp in SPECS:
        t = sp["id"]
        r = rep[t]
        n = sp["n_classes"]
        pub = dict(zip(MODELS, PUB[t]))
        tasks.append({
            "id": t, "name": sp["name"], "gue_source": f"GUE/{sp['gue']}", "group": sp["group"],
            "expected_length_bp": sp["length"], "n_classes": n,
            "labels": sp["labels"], "description": sp["description"],
            "prompt_template": TEMPLATE.format(description=sp["description"], sequence="{sequence}"),
            "label_token_ids": {k: ANSWER_IDS[k] for k in map(str, range(n))},
            "primary_metric": "mcc" + (" (multiclass)" if n > 2 else ""),
            "secondary_metrics": ["macro_f1", "accuracy"] + (["auroc"] if n == 2 else []),
            "sizes": {"train_raw": r["cleaning"]["train"]["input_rows"], "train_pool_after_leakage_removal": r["train_pool"],
                      "dev": r["dev"], "test": r["test"]},
            "class_balance": {"train_pool": r["train_pool_label_counts"], "dev": r["dev_label_counts"],
                              "test": r["test_label_counts"]},
            "published_reference": {
                "metric": "MCC x100 as printed (paper Table 12: metric = mcc)", "scale": "0-100",
                "source": PAPER + "; per-dataset column '" + t + "'", "values": pub,
                "verification": "extracted programmatically from the arXiv HTML by a sub-agent; no standard "
                                "deviations printed in the paper (mean of 3 seeds); see tasks.json top-level notes",
            },
            "caveats": sp["caveats"],
            "raw_sha256": {s: raw["files"][f"{sp['gue']}/{s}.csv"]["sha256"] for s in ("train", "dev", "test")},
        })
    out = {
        "prompt_version": PROMPT_VERSION,
        "prompt_template": TEMPLATE,
        "answer_token_ids": ANSWER_IDS,
        "answer_protocol": "next token after 'Label:' is the digit; score = logits over the task's n_classes digit "
                           "tokens (ids 15,16,17); prediction = argmax; binary tasks use ids 15,16 only.",
        "tokenizer": "Qwen3 (unsloth/Qwen3-4B-Base)",
        "dataset": {"repo": raw["repo"], "revision": raw["revision"],
                    "licence_note": "GUE licence unstated: raw data must not be redistributed"},
        "notes": ["Published numbers: DNABERT-2 paper Table 6 (appendix), mean of 3 seeds, printed on a 0-100 scale. "
                  "Table 9 of the same paper prints DIFFERENT DNABERT-2 values for human/mouse TF tasks; Table 6 is used.",
                  "Genuine comparison caveat: published numbers use GUE test splits with their own seeds/training; "
                  "GeneLens-Multi trains one shared adapter on capped, leakage-filtered subsets."],
        "tasks": tasks,
    }
    (MT / "tasks.json").write_text(json.dumps(out, indent=1))
    print("tasks.json:", len(tasks), "tasks")


if __name__ == "__main__":
    main()
