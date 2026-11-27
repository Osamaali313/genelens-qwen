"""score_split.py equivalent for input-format variants (--seq_format), same frozen-test protocol.

    python ml/training/score_split_variant.py --model /content/run_v2/adapter --split test --final \
        --name tuned_v2_test --out /content/eval --seq_format spaced

Identical to ml/evaluation/score_split.py except that the sequence is passed through
ml/training/seqformat.format_sequence before the (unchanged) prompt is built.  The frozen TEST split needs
--final; every test access is appended to <out>/test_access_log.jsonl and a second run under the same --name
is refused unless --allow-repeat is given.  Predictions keep the RAW sequence so they align with the other runs.
"""
from __future__ import annotations

import unsloth  # noqa: F401,I001
from unsloth import FastLanguageModel

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

from genelens.hf_scoring import label_token_ids, score_sequences  # noqa: E402
from genelens.metrics import bootstrap_ci, classification_metrics  # noqa: E402
from seqformat import FORMATS, format_sequence  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "clean"))
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--seq_format", choices=FORMATS, default="raw")
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--allow-repeat", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.split == "test":
        if not a.final:
            raise SystemExit("test split is frozen: pass --final once the protocol is fixed")
        log = out / "test_access_log.jsonl"
        prior = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        if any(p["name"] == a.name for p in prior) and not a.allow_repeat:
            raise SystemExit(f"test already scored under name {a.name!r}; refusing to re-roll")
        with log.open("a") as f:
            f.write(json.dumps({"name": a.name, "model": a.model, "split": "test",
                                "time": dt.datetime.now(dt.timezone.utc).isoformat()}) + "\n")

    df = pd.read_csv(Path(a.data) / f"{a.split}.csv")
    model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length=a.max_len, dtype=None,
                                                   load_in_4bit=a.load_4bit)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    ids01 = label_token_ids(tok)
    seqs = [format_sequence(s, a.seq_format) for s in df.sequence]
    z, p1 = score_sequences(model, tok, seqs, ids01, bs=64)
    pred = (z > 0).astype(int)
    m = classification_metrics(df.label, pred, z)
    m["ci95"] = bootstrap_ci(df.label, pred, z, reps=1000)
    pd.DataFrame({"sequence": df.sequence, "label": df.label, "z": z, "p1": p1, "pred": pred}).to_csv(
        out / f"{a.name}_predictions.csv", index=False)
    (out / f"{a.name}_metrics.json").write_text(json.dumps(
        {"name": a.name, "model": a.model, "split": a.split, "seq_format": a.seq_format,
         "label_token_ids": ids01, "metrics": m}, indent=2))
    print(a.name, {k: round(v, 4) for k, v in m.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
