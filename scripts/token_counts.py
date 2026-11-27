"""Measure how many tokens the raw and the spaced prompt need, with the REAL Qwen3 tokenizer shipped with the v2 adapter.

Needs only the `tokenizers` package (no torch / transformers). Writes benchmarks/reports/token_counts_v2.json, which
scripts/figdata.py reads for the 'what changed' figure and the app's models section. Deterministic (no timestamps).

    python scripts/token_counts.py     # any interpreter that has `tokenizers` (WSL venv: `uv pip install tokenizers`)

What it counts, for every window of data/clean/dev.csv (5,903 rows) and one fixed example window:
  * promptTokens : the whole prompt string built by ml/genelens/prompts.py (the string the model actually reads)
  * dnaTokens    : prompt tokens minus the tokens of the same prompt with an empty sequence (what the DNA itself costs)
No special tokens are added. The counts are cross-checked against the engine-reported prompt tokens in releases/evidence
by scripts/figdata.py (median raw 77 / spaced 110 in the engine files).
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from genelens.prompts import PROMPT_VERSION_RAW, PROMPT_VERSION_SPACED, build_prompt, format_sequence_for_version  # noqa: E402

TOK = ROOT / "experiments" / "finetuning" / "run_v2_spaced" / "adapter" / "tokenizer.json"
DEV = ROOT / "data" / "clean" / "dev.csv"
OUT = ROOT / "benchmarks" / "reports" / "token_counts_v2.json"
EXAMPLE = "GGCGCGCCCGGCCCGGCGCCCTATAAAAGGCGCGGGCCGGCGCGGGCCCGCGCGGGGCCCGGGCGCGCGC"  # the window used in docs/PROMPT_FORMATS.md


def stats(v: list[int]) -> dict:
    return {"min": min(v), "median": statistics.median(v), "mean": round(sum(v) / len(v), 4), "max": max(v)}


def main() -> None:
    from tokenizers import Tokenizer  # imported late so a missing package gives a clear error

    tk = Tokenizer.from_file(str(TOK))
    with DEV.open(newline="") as f:
        seqs = [r["sequence"] for r in csv.DictReader(f)]
    assert len(seqs) == 5903, len(seqs)
    assert all(len(s) == 70 for s in seqs), "dev windows are not all 70 bp"
    out: dict = {"tokenizer": str(TOK.relative_to(ROOT)).replace("\\", "/"), "set": "data/clean/dev.csv", "n": len(seqs),
                 "formats": {}, "example": {}}
    for key, ver in (("raw", PROMPT_VERSION_RAW), ("spaced", PROMPT_VERSION_SPACED)):
        empty = len(tk.encode(build_prompt("", ver), add_special_tokens=False).ids)
        prompt = [len(tk.encode(build_prompt(s, ver), add_special_tokens=False).ids) for s in seqs]
        dna = [p - empty for p in prompt]
        hist: dict[int, int] = {}
        for p in prompt:
            hist[p] = hist.get(p, 0) + 1
        out["formats"][key] = {"promptVersion": ver, "templateTokens": empty, "promptTokens": stats(prompt), "dnaTokens": stats(dna),
                               "basesPerDnaToken": round(sum(len(s) for s in seqs) / sum(dna), 4),
                               "promptTokenHistogram": [[k, hist[k]] for k in sorted(hist)]}
        text = build_prompt(EXAMPLE, ver)
        enc = tk.encode(text, add_special_tokens=False)
        a = text.index("Sequence:") + len("Sequence:")
        b = a + 1 + len(format_sequence_for_version(EXAMPLE, ver))
        pieces = [text[s:e].strip() for s, e in enc.offsets if s >= a and e <= b]
        assert "".join(p.replace(" ", "") for p in pieces) == EXAMPLE, (key, pieces)
        out["example"][key] = {"promptTokens": len(enc.ids), "dnaPieces": pieces}
    r, s = out["formats"]["raw"]["promptTokens"], out["formats"]["spaced"]["promptTokens"]
    out["ratioSpacedOverRawMean"] = round(s["mean"] / r["mean"], 4)
    out["exampleWindow"] = EXAMPLE
    out["note"] = ("Counted with the `tokenizers` package on the Qwen3 tokenizer.json saved with the v2 adapter; special tokens not added. "
                   "Raw DNA is cut by byte-pair merges into pieces of 1-3 bases whose boundaries depend on the sequence; spaced DNA is one "
                   "token per base. Hypothesis (no ablation was run): one stable token per base is easier to learn from.")
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", OUT, "raw mean", r["mean"], "spaced mean", s["mean"])


if __name__ == "__main__":
    main()
