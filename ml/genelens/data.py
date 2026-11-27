"""Dataset loading, cleaning and leakage audit for GUE prom_core_all."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

DNA_RE = re.compile(r"^[ACGTN]+$")
_RC = str.maketrans("ACGTN", "TGCAN")


def reverse_complement(seq: str) -> str:
    return seq.translate(_RC)[::-1]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if not {"sequence", "label"}.issubset(df.columns):
        raise ValueError(f"{path}: unexpected columns {df.columns.tolist()}")
    return df[["sequence", "label"]]


def clean_frame(df: pd.DataFrame, name: str = "") -> tuple[pd.DataFrame, dict]:
    """Validate characters/labels, drop conflicting-label and duplicate sequences."""
    report = {"input_rows": int(len(df))}
    x = df.dropna().copy()
    x["sequence"] = x["sequence"].astype(str).str.upper().str.strip()
    x["label"] = pd.to_numeric(x["label"], errors="coerce")
    x = x[x["label"].isin((0, 1))]
    bad_chars = ~x["sequence"].map(lambda s: bool(DNA_RE.fullmatch(s)))
    report["invalid_character_rows"] = int(bad_chars.sum())
    x = x[~bad_chars]
    x["label"] = x["label"].astype(int)
    nun = x.groupby("sequence")["label"].nunique()
    conflicts = set(nun[nun > 1].index)
    report["conflicting_label_sequences"] = len(conflicts)
    x = x[~x["sequence"].isin(conflicts)]
    before = len(x)
    x = x.drop_duplicates(subset=["sequence"]).reset_index(drop=True)
    report["within_split_duplicates_removed"] = int(before - len(x))
    report["output_rows"] = int(len(x))
    return x, report


def kmer_index(seqs, k: int = 24):
    idx = defaultdict(set)
    for i, s in enumerate(seqs):
        for j in range(len(s) - k + 1):
            idx[s[j:j + k]].add(i)
    return idx


def near_duplicate_pairs(query_seqs, ref_seqs, k: int = 24, min_shared: int = 1,
                         include_revcomp: bool = True) -> int:
    """Count query sequences sharing >= min_shared exact k-mers with any ref sequence
    (a conservative proxy for >= (k + min_shared - 1)bp local identity).
    Reverse-complement matches are included."""
    idx = kmer_index(ref_seqs, k)
    hits = 0
    for s in query_seqs:
        variants = [s, reverse_complement(s)] if include_revcomp else [s]
        shared = 0
        for v in variants:
            for j in range(len(v) - k + 1):
                if v[j:j + k] in idx:
                    shared += 1
        if shared >= min_shared:
            hits += 1
    return hits


def audit_splits(frames: dict[str, pd.DataFrame], k: int = 24) -> dict:
    """Exact, reverse-complement and k-mer overlap between splits."""
    out: dict = {"k": k, "pairs": {}}
    seq = {n: list(f.sequence) for n, f in frames.items()}
    sets = {n: set(s) for n, s in seq.items()}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        rc_b = {reverse_complement(s) for s in sets[b]}
        out["pairs"][f"{a}_vs_{b}"] = {
            "exact_overlap": len(sets[a] & sets[b]),
            "revcomp_overlap": len(sets[a] & rc_b),
            f"{b}_seqs_sharing_{k}mer_with_{a}": near_duplicate_pairs(seq[b], seq[a], k),
        }
    return out
