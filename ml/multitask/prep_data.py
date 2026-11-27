"""Phase 0 data prep: clean, leakage-audit (within and across tasks) and write train pools / dev / test.

    python ml/multitask/prep_data.py

Inputs : ml/multitask/data/raw/<gue>/{train,dev,test}.csv (download_tasks.py)
Outputs: ml/multitask/data/prepared/<task>/{train_pool,dev}.csv      (these are the only files shipped to the GPU box)
         ml/multitask/data/prepared_test/<task>/test.csv             (kept apart: never uploaded for training)
         benchmarks/reports/multi/leakage_report.json, prepared_manifest.json
GUE provides train/dev/test for every task used, so no dev is carved from train.  Train/dev are cleaned
(invalid chars, conflicting labels, duplicates removed); test is only validated and left intact (as for run1).
Any train row that matches (equal / revcomp / substring on either strand) a dev or test row of ANY task is removed.
The leakage audit reads the test files for sequence matching only; no model ever sees them here.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mt_data import ROOT, Leakage, clean_frame_mc  # noqa: E402
from task_spec import SPECS  # noqa: E402

BASE = ROOT / "ml" / "multitask" / "data"
OUT_REP = ROOT / "benchmarks" / "reports" / "multi"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    OUT_REP.mkdir(parents=True, exist_ok=True)
    frames, clean_rep, classes = {}, {}, {}
    for sp in SPECS:
        t, g = sp["id"], sp["gue"]
        cls = tuple(range(sp["n_classes"]))
        classes[t] = cls
        frames[t], clean_rep[t] = {}, {}
        for split in ("train", "dev", "test"):
            df = pd.read_csv(BASE / "raw" / g / f"{split}.csv")
            x, rep = clean_frame_mc(df, cls, dedupe=(split != "test"))
            if sp["group"] != "epigenetic_yeast":
                assert x.sequence.str.len().nunique() == 1 and len(x.sequence.iloc[0]) == sp["length"], (t, split)
            else:  # yeast marks: 500 bp with a handful of shorter rows (min 290); checked via exact match only
                assert x.sequence.str.len().max() == sp["length"], (t, split)
            assert set(x.label) == set(cls), (t, split)
            frames[t][split], clean_rep[t][split] = x, rep
    # dev rows identical to a row of the SAME task's test split are dropped (as for run1's data/clean) so that
    # dev stays decision-safe; cross-task dev/test matches are only reported by the leakage audit.
    for sp in SPECS:
        t = sp["id"]
        before = len(frames[t]["dev"])
        frames[t]["dev"] = frames[t]["dev"][~frames[t]["dev"].sequence.isin(set(frames[t]["test"].sequence))].reset_index(drop=True)
        clean_rep[t]["dev"]["dropped_overlapping_own_test"] = before - len(frames[t]["dev"])
        clean_rep[t]["dev"]["output_rows"] = len(frames[t]["dev"])
    # continuity with run1: prom_core_all dev/test must equal data/clean exactly (R1 compares on the same dev rows)
    for split in ("dev", "test"):
        ref = pd.read_csv(ROOT / "data" / "clean" / f"{split}.csv")
        mine = frames["prom_core_all"][split]
        assert len(ref) == len(mine) and list(ref.sequence) == list(mine.sequence) and             list(ref.label) == list(mine.label), f"prom_core_all {split} differs from data/clean"
    print("prom_core_all dev/test identical to data/clean (run1 dev rows: R1 is like-for-like)", flush=True)

    # rows whose length differs from the task's nominal length cannot go through the fixed-width window hashing;
    # they are checked by exact / reverse-complement string matching against every held-out row of every task.
    odd = {t: {sp_: (frames[t][sp_].sequence.str.len() != next(q["length"] for q in SPECS if q["id"] == t)).values
               for sp_ in ("train", "dev", "test")} for t in frames}
    n_odd = {t: {k: int(v.sum()) for k, v in odd[t].items()} for t in frames}
    modal = {t: {sp_: frames[t][sp_][~odd[t][sp_]].reset_index(drop=True) for sp_ in ("train", "dev", "test")}
             for t in frames}
    res0 = Leakage(modal).run()
    held_all = set()
    for t in frames:
        for sp_ in ("dev", "test"):
            held_all.update(frames[t][sp_].sequence)
    from mt_data import reverse_complement  # noqa: E402
    res = {"matrix": res0["matrix"], "train_flag": {}, "reason": {}}
    for t in frames:
        n = len(frames[t]["train"])
        f_modal, r_cross, r_same = res0["train_flag"][t], res0["reason"][t]["cross_length"], res0["reason"][t]["same_length"]
        flag, cross, same = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        mi = np.flatnonzero(~odd[t]["train"])
        flag[mi], cross[mi], same[mi] = f_modal, r_cross, r_same
        seqs = frames[t]["train"].sequence.values
        for i in np.flatnonzero(odd[t]["train"]):
            if seqs[i] in held_all or reverse_complement(seqs[i]) in held_all:
                flag[i] = same[i] = True
        res["train_flag"][t] = flag
        res["reason"][t] = {"cross_length": cross, "same_length": same}
    summary, manifest = {}, {"files": {}}
    for sp in SPECS:
        t = sp["id"]
        flag = res["train_flag"][t]
        tr = frames[t]["train"]
        pool = tr[~flag].reset_index(drop=True)
        n_same = int(res["reason"][t]["same_length"].sum())
        n_cross = int(res["reason"][t]["cross_length"].sum())
        own = {s: res["matrix"][s][t][t]["a_rows_matching_b_train"] for s in ("dev", "test")}
        summary[t] = {
            "train_after_clean": int(len(tr)), "train_removed_total": int(flag.sum()),
            "train_removed_same_length_match": n_same, "train_removed_cross_length_match": n_cross,
            "train_pool": int(len(pool)), "own_dev_rows_in_own_train": own["dev"],
            "own_test_rows_in_own_train": own["test"],
            "odd_length_rows": n_odd[t], "dev": int(len(frames[t]["dev"])), "test": int(len(frames[t]["test"])),
            "train_pool_label_counts": {int(k): int(v) for k, v in pool.label.value_counts().sort_index().items()},
            "dev_label_counts": {int(k): int(v) for k, v in frames[t]["dev"].label.value_counts().sort_index().items()},
            "test_label_counts": {int(k): int(v) for k, v in frames[t]["test"].label.value_counts().sort_index().items()},
            "cleaning": clean_rep[t]}
        d = BASE / "prepared" / t
        dt = BASE / "prepared_test" / t
        d.mkdir(parents=True, exist_ok=True)
        dt.mkdir(parents=True, exist_ok=True)
        pool.to_csv(d / "train_pool.csv", index=False)
        frames[t]["dev"].to_csv(d / "dev.csv", index=False)
        frames[t]["test"].to_csv(dt / "test.csv", index=False)
        for p in (d / "train_pool.csv", d / "dev.csv", dt / "test.csv"):
            manifest["files"][str(p.relative_to(BASE))] = {"sha256": sha(p), "rows": int(len(pd.read_csv(p)))}
    report = {
        "match_rule": "equal, reverse-complement, or contiguous substring (either direction/strand) via 64-bit rolling hashes",
        "per_task": summary,
        "cross_task_matrix": res["matrix"],
        "note": "matrix[split][A][B] = {a_rows_matching_b_train: #rows of A's held-out split matching any row of B's TRAIN "
                "split (before removal); b_train_rows_matching_a: #B train rows matching A's held-out split}",
    }
    (OUT_REP / "leakage_report.json").write_text(json.dumps(report, indent=1))
    (BASE / "prepared_manifest.json").write_text(json.dumps(manifest, indent=1))
    for t, s in summary.items():
        print(t, {k: v for k, v in s.items() if not isinstance(v, dict)}, flush=True)


if __name__ == "__main__":
    main()
