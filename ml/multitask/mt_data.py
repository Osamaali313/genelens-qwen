"""Deterministic data preparation and cross-task leakage audit for GeneLens-Multi.

Match definition used everywhere: sequence a "matches" sequence b if a == b, a == revcomp(b), or one of them is
a contiguous substring of the other on either strand (different-length tasks, e.g. a 70 bp core-promoter window
inside a 300 bp promoter window).  Substring matching uses 64-bit polynomial rolling hashes (collision
probability ~1e-7 for the set sizes here; verified against string search in the tests).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
from genelens.data import DNA_RE, reverse_complement  # noqa: E402

_LUT = np.zeros(256, dtype=np.uint64)
for _i, _c in enumerate("ACGTN"):
    _LUT[ord(_c)] = _i + 1
_BASE = np.uint64(0x9E3779B97F4A7C15)


def clean_frame_mc(df: pd.DataFrame, classes: tuple[int, ...], dedupe: bool = True) -> tuple[pd.DataFrame, dict]:
    """Validate characters/labels; optionally drop conflicting-label and duplicate sequences (train/dev only)."""
    rep = {"input_rows": int(len(df))}
    x = df.dropna().copy()
    x["sequence"] = x["sequence"].astype(str).str.upper().str.strip()
    x["label"] = pd.to_numeric(x["label"], errors="coerce")
    x = x[x["label"].isin(classes)]
    bad = ~x["sequence"].map(lambda s: bool(DNA_RE.fullmatch(s)))
    rep["invalid_character_rows"] = int(bad.sum())
    x = x[~bad]
    x["label"] = x["label"].astype(int)
    rep["rows_with_N"] = int(x["sequence"].str.contains("N").sum())
    if dedupe:
        nun = x.groupby("sequence")["label"].nunique()
        conflicts = set(nun[nun > 1].index)
        rep["conflicting_label_sequences"] = len(conflicts)
        x = x[~x["sequence"].isin(conflicts)]
        before = len(x)
        x = x.drop_duplicates(subset=["sequence"])
        rep["duplicates_removed"] = int(before - len(x))
    rep["output_rows"] = int(len(x))
    return x.reset_index(drop=True), rep


def _codes(seqs: list[str]) -> np.ndarray:
    L = len(seqs[0])
    assert all(len(s) == L for s in seqs), "ragged sequences"
    return _LUT[np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8)].reshape(len(seqs), L)


def window_hashes(seqs: list[str], w: int, chunk: int = 4096) -> np.ndarray:
    """uint64 rolling hashes of every width-w window, shape (n, L-w+1)."""
    if not seqs:
        return np.zeros((0, 0), dtype=np.uint64)
    L = len(seqs[0])
    assert L >= w
    powb = np.uint64(1)
    outs = []
    with np.errstate(over="ignore"):
        for _ in range(w):
            powb = powb * _BASE
        for s in range(0, len(seqs), chunk):
            c = _codes(seqs[s:s + chunk])
            P = np.zeros((len(c), L + 1), dtype=np.uint64)
            for j in range(L):
                P[:, j + 1] = P[:, j] * _BASE + c[:, j]
            outs.append(P[:, w:] - P[:, :L - w + 1] * powb)
    return np.concatenate(outs, axis=0)


def full_hash(seqs: list[str]) -> np.ndarray:
    return window_hashes(seqs, len(seqs[0]))[:, 0] if seqs else np.zeros(0, dtype=np.uint64)


def rc_list(seqs: list[str]) -> list[str]:
    return [reverse_complement(s) for s in seqs]


def _member(x: np.ndarray, sorted_unique: np.ndarray) -> np.ndarray:
    """bool per element of x: present in the sorted array (binary search; fast for small x, huge sorted set)."""
    if len(sorted_unique) == 0 or len(x) == 0:
        return np.zeros(len(x), dtype=bool)
    pos = np.searchsorted(sorted_unique, x)
    pos[pos == len(sorted_unique)] = 0
    return sorted_unique[pos] == x


def rows_hit(win: np.ndarray, hashes: np.ndarray) -> np.ndarray:
    """bool per row of `win`: any window hash is in `hashes`."""
    if win.size == 0 or hashes.size == 0:
        return np.zeros(len(win), dtype=bool)
    u = np.unique(hashes)
    return _member(win.ravel(), u).reshape(win.shape).any(axis=1)


class Leakage:
    """Cross-task match audit. frames[task][split] = DataFrame with `sequence`, for splits train/dev/test.

    For every ordered pair (A, B) and held-out split s in (dev, test): number of A_s rows that match some B_train
    row (equal / reverse complement / substring either direction), plus the union of B_train rows to remove.
    """

    def __init__(self, frames: dict[str, dict[str, pd.DataFrame]]):
        self.frames = frames
        self.tasks = list(frames)
        self.len = {t: len(frames[t]["train"].sequence.iloc[0]) for t in self.tasks}
        self._wcache: dict = {}

    def _win(self, task: str, split: str, w: int) -> np.ndarray:
        key = (task, split, w)
        if key not in self._wcache:
            self._wcache[key] = window_hashes(list(self.frames[task][split].sequence), w)
        return self._wcache[key]

    def _both_strands(self, task: str, split: str) -> np.ndarray:
        seqs = list(self.frames[task][split].sequence)
        return np.concatenate([full_hash(seqs), full_hash(rc_list(seqs))])

    def run(self) -> dict:
        tr = {t: list(self.frames[t]["train"].sequence) for t in self.tasks}
        flag = {t: np.zeros(len(tr[t]), dtype=bool) for t in self.tasks}
        reason = {t: {"same_length": np.zeros(len(tr[t]), bool), "cross_length": np.zeros(len(tr[t]), bool)}
                  for t in self.tasks}
        matrix = {s: {a: {} for a in self.tasks} for s in ("dev", "test")}
        both = {(a, s): self._both_strands(a, s) for a in self.tasks for s in ("dev", "test")}
        held = {(a, s): list(self.frames[a][s].sequence) for a in self.tasks for s in ("dev", "test")}
        qf = {k: full_hash(v) for k, v in held.items()}
        qr = {k: full_hash(rc_list(v)) for k, v in held.items()}
        for b in self.tasks:
            lb = self.len[b]
            print("  leakage: train of", b, flush=True)
            hb_f, hb_r = full_hash(tr[b]), full_hash(rc_list(tr[b]))
            for w in sorted({self.len[a] for a in self.tasks if self.len[a] <= lb}):
                wb = window_hashes(tr[b], w)           # (n, lb-w+1), once per (b, w)
                allw = np.unique(wb)                   # sorted unique train windows
                kind = "same_length" if w == lb else "cross_length"
                a_list = [a for a in self.tasks if self.len[a] == w]
                union = np.unique(np.concatenate([both[(a, s)] for a in a_list for s in ("dev", "test")]))
                flagged = rows_hit(wb, union)          # one pass per (b, w) for the removal flags
                flag[b] |= flagged
                reason[b][kind] |= flagged
                for a in a_list:
                    for s in ("dev", "test"):
                        a_hit = _member(qf[(a, s)], allw) | _member(qr[(a, s)], allw)
                        matrix[s][a][b] = {"a_rows_matching_b_train": int(a_hit.sum()), "a_n": len(held[(a, s)]),
                                           "kind": kind}
                del wb, allw
            for a in [a for a in self.tasks if self.len[a] > lb]:    # long held-out rows containing short train rows
                for s in ("dev", "test"):
                    wa = self._win(a, s, lb)
                    a_hit = rows_hit(wa, np.concatenate([hb_f, hb_r]))
                    allw = np.unique(wa)
                    flagged = _member(hb_f, allw) | _member(hb_r, allw)
                    flag[b] |= flagged
                    reason[b]["cross_length"] |= flagged
                    matrix[s][a][b] = {"a_rows_matching_b_train": int(a_hit.sum()), "a_n": len(held[(a, s)]),
                                       "kind": "cross_length"}
        return {"matrix": matrix, "train_flag": flag, "reason": reason}
