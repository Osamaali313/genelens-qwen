import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genelens.baselines import fit_baselines, predict_baseline
from genelens.data import audit_splits, clean_frame, reverse_complement
from genelens.metrics import (bootstrap_ci, classification_metrics, mcnemar_exact,
                              paired_bootstrap_delta)
from genelens.prompts import build_prompt, label_to_text


def test_reverse_complement_involution():
    s = "ACGTNACGGT"
    assert reverse_complement(reverse_complement(s)) == s
    assert reverse_complement("AAAC") == "GTTT"


def test_clean_frame_drops_bad_rows():
    df = pd.DataFrame({"sequence": ["ACGT", "acgt", "ACXT", "AAAA", "AAAA", "CCCC"],
                       "label": [0, 0, 1, 0, 1, 1]})
    out, rep = clean_frame(df)
    assert rep["invalid_character_rows"] == 1
    assert rep["conflicting_label_sequences"] == 1  # AAAA has 0 and 1
    assert set(out.sequence) == {"ACGT", "CCCC"}  # acgt uppercased then deduped
    assert out.sequence.is_unique


def test_audit_detects_revcomp_leakage():
    tr = pd.DataFrame({"sequence": ["A" * 30 + "C" * 30], "label": [0]})
    dev = pd.DataFrame({"sequence": [reverse_complement("A" * 30 + "C" * 30)], "label": [0]})
    te = pd.DataFrame({"sequence": ["G" * 3 + "T" * 57], "label": [1]})
    res = audit_splits({"train": tr, "dev": dev, "test": te})
    assert res["pairs"]["train_vs_dev"]["revcomp_overlap"] == 1
    assert res["pairs"]["train_vs_dev"]["exact_overlap"] == 0


def test_prompt_is_deterministic_and_ends_before_answer():
    p = build_prompt("ACGT")
    assert p.endswith("Label:") and "Sequence: ACGT\n" in p  # no trailing space
    assert build_prompt("ACGT") == p
    assert label_to_text(1) == "1" and label_to_text(0) == "0"
    with pytest.raises(ValueError):
        label_to_text(2)


def test_metrics_perfect_and_random():
    y = np.array([0, 1] * 50)
    assert classification_metrics(y, y, y.astype(float))["mcc"] == 1.0
    m = classification_metrics(y, 1 - y, 1 - y.astype(float))
    assert m["mcc"] == -1.0 and m["auroc"] == 0.0
    ci = bootstrap_ci(y, y, y.astype(float), reps=50)
    assert ci["mcc"][0] == 1.0


def test_fast_count_metrics_match_sklearn():
    from genelens.metrics import _count_metrics
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 500)
    p = np.where(rng.random(500) < 0.25, 1 - y, y)
    fast, slow = _count_metrics(y, p), classification_metrics(y, p)
    for k in ("mcc", "accuracy", "macro_f1"):
        assert abs(fast[k] - slow[k]) < 1e-12, k
    assert _count_metrics(y, np.zeros_like(y))["mcc"] == 0.0  # degenerate predictor


def test_paired_tests_direction():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    good = y.copy()
    bad = np.where(rng.random(400) < 0.3, 1 - y, y)
    r = mcnemar_exact(y, bad, good)
    assert r["b_only_correct"] > r["a_only_correct"] and r["p_value"] < 0.01
    d = paired_bootstrap_delta(y, bad, good, reps=200)
    assert d["delta_b_minus_a"] > 0 and d["ci95"][0] > 0


def test_baselines_learn_gc_signal():
    rng = np.random.default_rng(1)

    def seq(gc):
        return "".join(rng.choice(list("GC") if rng.random() < gc else list("AT")) for _ in range(70))

    tr = [seq(0.8) for _ in range(150)] + [seq(0.2) for _ in range(150)]
    y = [1] * 150 + [0] * 150
    models = fit_baselines(tr, y)
    pred, _ = predict_baseline("gc_logreg", models["gc_logreg"], tr)
    assert classification_metrics(y, pred)["accuracy"] > 0.9
    pmaj, _ = predict_baseline("majority", models["majority"], tr)
    assert len(set(pmaj)) == 1
