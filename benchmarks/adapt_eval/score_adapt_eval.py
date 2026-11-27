"""Score extra public GUE subsets with the EXISTING run1 adapter and assemble <task>_{train,test}_z.csv.

    python benchmarks/adapt_eval/score_adapt_eval.py score    --adapter /content/run1/adapter   # GPU (Colab)
    python benchmarks/adapt_eval/score_adapt_eval.py assemble                                   # CPU

z = logit("1") - logit("0") on the single answer token after the unchanged training prompt
(ml/genelens/hf_scoring.py, ml/genelens/prompts.py); p1 = sigmoid(z).  Sequences are never truncated; the
scorer refuses to run if any prompt exceeds the training max_len of 256 tokens (none do for these tasks).

FROZEN-TEST RULE: any sequence that appears in the frozen prom_core_all test split (data/clean/test.csv) is NOT
scored again.  Its z is copied from the already-logged primary scoring (benchmarks/predictions/hf/tuned_test_predictions.csv,
run1 adapter), so no GPU pass touches frozen test sequences and the test access log is unchanged.  This
covers prom_core_tata/notata `test` (their rows ARE the prom_core_all test rows) and the few train rows
that happen to equal a frozen test sequence.  The prom_core_all test split itself is never a task here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "ml"))

TASKS = ["prom_core_tata", "prom_core_notata", "human_tf_0", "mouse_0"]
SPLITS = ["train", "test"]
FROZEN_Z = ROOT / "benchmarks" / "predictions" / "hf" / "tuned_test_predictions.csv"
FROZEN_TEST = ROOT / "data" / "clean" / "test.csv"
MAX_LEN = 256


def frozen_lookup() -> dict:
    f = pd.read_csv(FROZEN_Z)
    t = pd.read_csv(FROZEN_TEST)
    assert (f.sequence.values == t.sequence.values).all(), \
        "stored frozen predictions are not aligned to data/clean/test.csv"
    return dict(zip(f.sequence, f.z))


def score(a) -> None:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel

    from genelens.hf_scoring import label_token_ids, score_sequences
    from genelens.prompts import build_prompt
    frozen = frozen_lookup()
    model, tok = FastLanguageModel.from_pretrained(a.adapter, max_seq_length=MAX_LEN, dtype=None,
                                                   load_in_4bit=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    ids01 = label_token_ids(tok)
    report = {}
    for t in TASKS:
        for s in SPLITS:
            raw = HERE / "_raw" / t / f"{s}.csv"
            out = HERE / "_raw" / f"zscored_{t}_{s}.csv"
            if out.exists():
                print("skip", out.name, flush=True)
                continue
            df = pd.read_csv(raw)
            need = df[~df.sequence.isin(frozen)].sequence.drop_duplicates().tolist()
            n_tok = [len(tok(build_prompt(q), add_special_tokens=False).input_ids) + 1 for q in need]
            over = int(sum(n > MAX_LEN for n in n_tok))
            assert over == 0, f"{t}/{s}: {over} prompts exceed {MAX_LEN} tokens; flag instead of truncating"
            z = score_sequences(model, tok, need, ids01, bs=64)[0] if need else np.array([])
            pd.DataFrame({"sequence": need, "z": z}).to_csv(out, index=False)
            report[f"{t}/{s}"] = {"scored": len(need), "reused_frozen": int(df.sequence.isin(frozen).sum()),
                                  "tokens_max": int(max(n_tok)) if n_tok else None, "over_256": over}
            print(t, s, report[f"{t}/{s}"], flush=True)
    (HERE / "_raw" / "score_report.json").write_text(json.dumps(report, indent=2))
    print("SCORE_DONE", flush=True)


def assemble() -> None:
    frozen = frozen_lookup()
    for t in TASKS:
        for s in SPLITS:
            raw = pd.read_csv(HERE / "_raw" / t / f"{s}.csv")
            zf = HERE / "_raw" / f"zscored_{t}_{s}.csv"
            zmap = dict(frozen)
            if zf.exists():
                z = pd.read_csv(zf)
                zmap.update(dict(zip(z.sequence, z.z)))
            raw["z"] = raw.sequence.map(zmap)
            missing = int(raw.z.isna().sum())
            if missing:
                print(f"{t}/{s}: {missing}/{len(raw)} rows still need GPU scoring; not written", flush=True)
                continue
            raw["p1"] = 1.0 / (1.0 + np.exp(-raw.z))
            raw[["sequence", "label", "z", "p1"]].to_csv(HERE / f"{t}_{s}_z.csv", index=False)
            print(f"{t}/{s}: wrote {len(raw)} rows; reused frozen z for {int(raw.sequence.isin(frozen).sum())}",
                  flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["score", "assemble"])
    ap.add_argument("--adapter", default="/content/run1/adapter")
    args = ap.parse_args()
    score(args) if args.stage == "score" else assemble()
