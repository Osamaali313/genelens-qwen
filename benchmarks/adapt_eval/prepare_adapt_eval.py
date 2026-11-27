"""Download extra public GUE subsets (pinned mirror revision) and audit them. CPU only.

    python benchmarks/adapt_eval/prepare_adapt_eval.py            # download + audit -> _raw/ + audit.json

Writes (all git-ignored; the GUE data licence is unstated, so raw data is never committed):
    benchmarks/adapt_eval/_raw/<task>/{train,test}.csv    raw downloads (sequence,label)
    benchmarks/adapt_eval/audit.json                      sizes, SHA-256, class balance, lengths,
                                                          token lengths, exact / reverse-complement overlap

Scoring with the run1 adapter is a separate GPU step: benchmarks/adapt_eval/score_adapt_eval.py.
This script reads data/clean/test.csv only to count exact/RC overlap against it (no scores).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "ml"))

REPO = "leannmlindsey/GUE"
REVISION = "240df51a2cd2c0fb1d88efffaf86e8d1e477f932"  # same pinned revision as data/gue_prom_core_all
TASKS = ["prom_core_tata", "prom_core_notata", "human_tf_0", "mouse_0"]
COMP = str.maketrans("ACGT", "TGCA")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def download() -> None:
    from huggingface_hub import hf_hub_download
    for t in TASKS:
        (HERE / "_raw" / t).mkdir(parents=True, exist_ok=True)
        for split in ("train", "test"):
            dst = HERE / "_raw" / t / f"{split}.csv"
            if dst.exists():
                continue
            p = hf_hub_download(REPO, f"GUE/{t}/{split}.csv", repo_type="dataset", revision=REVISION)
            shutil.copyfile(p, dst)


def token_lengths(seqs) -> dict:
    try:
        from transformers import AutoTokenizer
        from genelens.prompts import build_prompt
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Base")
    except Exception as e:  # tokenizer is optional locally; the GPU scorer re-checks
        return {"available": False, "reason": repr(e)[:200]}
    n = [len(tok(build_prompt(s), add_special_tokens=False).input_ids) + 1 for s in seqs]
    return {"available": True, "min": int(min(n)), "max": int(max(n)), "n_over_256": int(sum(x > 256 for x in n))}


def main() -> None:
    download()
    clean_train = pd.read_csv(ROOT / "data" / "clean" / "train.csv")
    clean_dev = pd.read_csv(ROOT / "data" / "clean" / "dev.csv")
    clean_test = pd.read_csv(ROOT / "data" / "clean" / "test.csv")
    sets = {"clean_train": set(clean_train.sequence), "clean_dev": set(clean_dev.sequence),
            "frozen_test": set(clean_test.sequence)}
    rc_sets = {k: {revcomp(s) for s in v} for k, v in sets.items()}
    out = {"repo": REPO, "revision": REVISION, "tasks": {}}
    for t in TASKS:
        rec = {}
        for split in ("train", "test"):
            p = HERE / "_raw" / t / f"{split}.csv"
            df = pd.read_csv(p)
            assert {"sequence", "label"}.issubset(df.columns), df.columns.tolist()
            seq = df.sequence.astype(str)
            lens = seq.str.len()
            r = {"rows": int(len(df)), "sha256": sha256(p), "bytes": p.stat().st_size,
                 "label_counts": {str(k): int(v) for k, v in df.label.value_counts().sort_index().items()},
                 "positive_fraction": float((df.label == 1).mean()),
                 "length_min_median_max": [int(lens.min()), int(lens.median()), int(lens.max())],
                 "rows_not_70bp": int((lens != 70).sum()),
                 "rows_non_ACGT": int((~seq.str.fullmatch(r"[ACGT]+")).sum()),
                 "duplicate_sequences_within_split": int(seq.duplicated().sum()),
                 "conflicting_label_sequences": int((df.groupby("sequence").label.nunique() > 1).sum()),
                 "tokens": token_lengths(list(seq))}
            ov = {}
            for k in sets:
                ex = seq.isin(sets[k])
                rc = seq.isin(rc_sets[k])  # row equals the reverse complement of a row in that set
                ov[k] = {"exact_rows": int(ex.sum()), "exact_frac": float(ex.mean()),
                         "revcomp_rows": int(rc.sum()), "revcomp_frac": float(rc.mean())}
            r["overlap_vs"] = ov
            if split == "test":  # label agreement where the exact sequence is in clean_train
                lab = clean_train.groupby("sequence").label.agg(lambda x: int(round(x.mean())))
                m = df[seq.isin(lab.index)]
                r["exact_in_clean_train_label_agrees"] = int((m.label.values == lab.loc[m.sequence].values).sum())
            rec[split] = r
        out["tasks"][t] = rec
    (HERE / "audit.json").write_text(json.dumps(out, indent=2))
    for t, rec in out["tasks"].items():
        for s, r in rec.items():
            print(t, s, r["rows"], r["label_counts"], r["length_min_median_max"], "tok", r["tokens"],
                  "ov_clean_train", r["overlap_vs"]["clean_train"], "ov_frozen_test", r["overlap_vs"]["frozen_test"])


if __name__ == "__main__":
    main()
