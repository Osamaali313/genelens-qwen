"""Input-sequence formats for training/scoring variants (pure Python, no torch/unsloth import).

"raw"    the sequence string as in the primary run (default; Qwen BPE merges 1-3 bases into arbitrary pieces)
"spaced" bases separated by single spaces, so every base is exactly one token (70 bp -> 70 tokens)

The primary code path always uses "raw"; "spaced" is the single pre-registered v2 candidate
(experiments/finetuning/run_v2_PREREGISTRATION.md).
"""
from __future__ import annotations

FORMATS = ("raw", "spaced")


def format_sequence(seq: str, fmt: str = "raw") -> str:
    if fmt == "raw":
        return seq
    if fmt == "spaced":
        return " ".join(seq)
    raise ValueError(f"unknown sequence format {fmt!r}; choose from {FORMATS}")


def unformat_sequence(seq: str, fmt: str = "raw") -> str:
    if fmt == "raw":
        return seq
    if fmt == "spaced":
        return seq.replace(" ", "")
    raise ValueError(f"unknown sequence format {fmt!r}; choose from {FORMATS}")
