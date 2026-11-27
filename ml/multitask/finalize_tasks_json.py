"""Add the measured outcome of the final run to ml/multitask/tasks.json (additive fields only).

    python ml/multitask/finalize_tasks_json.py

Adds, per task: "training" {in_training, train_rows, epochs} and "results" {dev/test MCC with CI, k-mer baseline,
verdict vs published, GGUF parity agreement}; top level: "model" {adapter, gguf files + sha256, run manifest facts}.
Reads only files that exist; missing pieces are simply left out (never invented).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MT = ROOT / "ml" / "multitask"
REP = ROOT / "benchmarks" / "reports" / "multi"
RUN = ROOT / "experiments" / "finetuning" / "multi_run1"
GGUF = ROOT / "models" / "gguf_multi"


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    reg = json.loads((MT / "tasks.json").read_text())
    manifest = load(RUN / "run_manifest.json")
    mix = load(MT / "data" / "mix_full" / "mixture_manifest.json")
    dev = load(REP / "multi_comparison_dev.json")
    test = load(REP / "multi_comparison.json")
    parity = load(REP / "parity_summary.json")
    dev_by = {r["task"]: r for r in (dev or {}).get("tasks", []) if "multi_mcc" in r}
    test_by = {r["task"]: r for r in (test or {}).get("tasks", []) if "multi_mcc" in r}
    for t in reg["tasks"]:
        tid = t["id"]
        m = (mix or {}).get("tasks", {}).get(tid)
        t["training"] = {"in_training": bool(m), "train_rows": m["train_rows"] if m else 0,
                         "epochs": (mix or {}).get("config", {}).get("epochs")}
        res = {}
        for name, by in (("dev", dev_by), ("test", test_by)):
            r = by.get(tid)
            if r:
                res[name] = {"mcc": r["multi_mcc"], "mcc_ci95": r["multi_mcc_ci95"], "kmer_baseline_mcc": r.get("kmer_mcc"),
                             "published_dnabert2_mcc": r["published_dnabert2_mcc"]}
                if name == "test":  # published numbers are TEST numbers: a verdict on dev would compare unlike splits
                    res[name]["verdict_vs_published"] = r["verdict_vs_published"]
        if parity and tid in parity:
            res["gguf_q5_k_m_parity"] = {"agreement": parity[tid]["agreement"], "n": parity[tid]["n"],
                                         "pass_98pct": parity[tid]["pass_98pct"]}
        if res:
            t["results"] = res
    model = {"base_model": "unsloth/Qwen3-4B-Base", "prompt_version": reg["prompt_version"]}
    if manifest:
        model.update({"lora_r": manifest["args"]["rank"], "lr": manifest["args"]["lr"], "epochs": manifest["args"]["epochs"],
                      "adapter_sha256": manifest.get("adapter_sha256"), "train_rows": manifest.get("train_rows"),
                      "gpu": manifest.get("gpu"), "packages": manifest.get("packages")})
    sums = GGUF / "SHA256SUMS.txt"
    if sums.exists():
        model["gguf_sha256"] = {line.split()[1].lstrip("*"): line.split()[0] for line in sums.read_text().splitlines() if line.strip()}
    reg["model"] = model
    (MT / "tasks.json").write_text(json.dumps(reg, indent=1))
    print("tasks.json updated:", len(reg["tasks"]), "tasks; dev results", len(dev_by), "test results", len(test_by))


if __name__ == "__main__":
    main()
