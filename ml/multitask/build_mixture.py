"""Deterministic training mixture from the leakage-filtered train pools, per pre-registered tier.

    python ml/multitask/build_mixture.py --tier full --out ml/multitask/data/mix_full

Each task pool is capped by a class-stratified sample (seed 3407); caps come from mixture_config.json
(task cap > group cap > default).  Output: train.csv (task,sequence,label; shuffled), dev_monitor.csv (a fixed
stratified sample of each task's dev, used only for monitoring eval loss), dev/<task>.csv (full dev),
mixture_manifest.json.  No test file is read or written here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts_multi import load_registry  # noqa: E402

MT = Path(__file__).resolve().parent


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stratified_cap(df: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    if cap is None or len(df) <= cap:
        return df
    frac = cap / len(df)
    parts = [g.sample(n=max(1, round(len(g) * frac)), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts)


def cap_for(task: dict, caps: dict):
    if task["id"] in caps:
        return caps[task["id"]]
    if f"group:{task['group']}" in caps:
        return caps[f"group:{task['group']}"]
    return caps["default"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(MT / "mixture_config.json"))
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    tier, seed = cfg["tiers"][a.tier], cfg["seed"]
    out = Path(a.out)
    (out / "dev").mkdir(parents=True, exist_ok=True)
    rows, mon, man = [], [], {"tier": a.tier, "config": tier, "tasks": {}}
    for t in load_registry()["tasks"]:
        tid = t["id"]
        cap = cap_for(t, tier["caps"])
        if cap == 0:
            continue
        pool = pd.read_csv(MT / "data" / "prepared" / tid / "train_pool.csv")
        dev = pd.read_csv(MT / "data" / "prepared" / tid / "dev.csv")
        samp = stratified_cap(pool, cap, seed).assign(task=tid)
        rows.append(samp)
        m = stratified_cap(dev, cfg["monitor_per_task"], seed).assign(task=tid)
        mon.append(m)
        dev.to_csv(out / "dev" / f"{tid}.csv", index=False)
        man["tasks"][tid] = {"pool": len(pool), "cap": cap, "train_rows": len(samp),
                             "train_label_counts": {int(k): int(v) for k, v in samp.label.value_counts().sort_index().items()},
                             "dev_rows": len(dev), "monitor_rows": len(m)}
    train = pd.concat(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)[["task", "sequence", "label"]]
    monitor = pd.concat(mon).reset_index(drop=True)[["task", "sequence", "label"]]
    train.to_csv(out / "train.csv", index=False)
    monitor.to_csv(out / "dev_monitor.csv", index=False)
    man["totals"] = {"train_rows": len(train), "monitor_rows": len(monitor), "epochs": tier["epochs"]}
    man["sha256"] = {"train.csv": sha(out / "train.csv"), "dev_monitor.csv": sha(out / "dev_monitor.csv")}
    (out / "mixture_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["totals"]), "tasks:", len(man["tasks"]))


if __name__ == "__main__":
    main()
