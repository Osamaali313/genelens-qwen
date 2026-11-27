"""Tests for the GeneLens-Multi data prep, leakage audit, prompt builder, metrics and test-access gate."""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MT = Path(__file__).resolve().parents[1] / "multitask"
sys.path.insert(0, str(MT))
sys.path.insert(0, str(MT.parent))

import mt_data  # noqa: E402
import mt_metrics  # noqa: E402
import prompts_multi as pm  # noqa: E402
import access_gate  # noqa: E402
from genelens import prompts as v2  # noqa: E402
from genelens.data import reverse_complement  # noqa: E402

RNG = np.random.default_rng(0)


def rand_seq(n):
    return "".join(RNG.choice(list("ACGT"), size=n))


# ---------------- data prep ----------------
def test_clean_frame_mc_three_class_and_conflicts():
    df = pd.DataFrame({"sequence": ["AAAA", "aaaa", "CCCC", "CCCC", "GGGG", "TTTX", "ACGT"],
                       "label": [0, 0, 1, 2, 2, 1, 7]})
    out, rep = mt_data.clean_frame_mc(df, (0, 1, 2))
    # AAAA dup collapsed, CCCC conflicting labels dropped, TTTX invalid char dropped, label 7 invalid
    assert sorted(out.sequence) == ["AAAA", "GGGG"]
    assert rep["conflicting_label_sequences"] == 1 and rep["invalid_character_rows"] == 1
    out_t, _ = mt_data.clean_frame_mc(df, (0, 1, 2), dedupe=False)
    assert len(out_t) == 5  # test-style: validate only, keep duplicates/conflicts


def test_window_hash_substring_property():
    s = rand_seq(120)
    full = mt_data.window_hashes([s], 30)[0]
    for i in (0, 17, 90):
        assert full[i] == mt_data.full_hash([s[i:i + 30]])[0]
    assert len(set(full.tolist())) == len(full)


def _frames(trains, devs, tests):
    return {t: {"train": pd.DataFrame({"sequence": trains[t]}), "dev": pd.DataFrame({"sequence": devs[t]}),
                "test": pd.DataFrame({"sequence": tests[t]})} for t in trains}


def test_leakage_exact_revcomp_and_containment():
    a_train = [rand_seq(70) for _ in range(30)]
    long_train = [rand_seq(300) for _ in range(30)]
    a_test = [rand_seq(70) for _ in range(5)]
    a_dev = [rand_seq(70) for _ in range(5)]
    long_test = [rand_seq(300) for _ in range(5)]
    long_dev = [rand_seq(300) for _ in range(5)]
    # plant leaks: exact, reverse complement, 70bp window inside a 300bp train row, 70bp train row inside long test row
    a_train[0] = a_test[0]
    a_train[1] = reverse_complement(a_test[1])
    long_train[2] = rand_seq(100) + reverse_complement(a_test[2]) + rand_seq(130)
    a_train[3] = long_test[3][50:120]
    res = mt_data.Leakage(_frames({"a": a_train, "L": long_train}, {"a": a_dev, "L": long_dev},
                                  {"a": a_test, "L": long_test})).run()
    fa, fl = res["train_flag"]["a"], res["train_flag"]["L"]
    assert fa[0] and fa[1] and fa[3] and fa.sum() == 3
    assert fl[2] and fl.sum() == 1
    m = res["matrix"]["test"]
    assert m["a"]["a"]["a_rows_matching_b_train"] == 2           # own task: exact + revcomp
    assert m["a"]["L"]["a_rows_matching_b_train"] == 1           # short test row contained in long train row
    assert m["L"]["a"]["a_rows_matching_b_train"] == 1           # long test row containing a short train row
    assert res["reason"]["a"]["same_length"][0] and res["reason"]["a"]["cross_length"][3]


def test_leakage_clean_when_disjoint():
    t = {"a": [rand_seq(70) for _ in range(20)]}
    res = mt_data.Leakage(_frames(t, {"a": [rand_seq(70)]}, {"a": [rand_seq(70)]})).run()
    assert res["train_flag"]["a"].sum() == 0


# ---------------- prompts ----------------
def test_registry_prompt_v3_matches_v2_for_original_task():
    seq = rand_seq(70)
    assert pm.build_prompt("prom_core_all", seq) == v2.build_prompt(seq)
    assert pm.PROMPT_VERSION == "genelens-prompt-v3-multitask"


def test_every_prompt_ends_with_label_and_has_one_sequence_slot():
    reg = pm.load_registry()
    assert len(reg["tasks"]) >= 17
    for t in reg["tasks"]:
        tpl = t["prompt_template"]
        assert tpl.endswith("\nLabel:") and tpl.count("{sequence}") == 1 and "Research use only" in tpl
        p = pm.build_prompt(t["id"], "ACGT")
        assert p.endswith("Sequence: ACGT\nLabel:")
        assert pm.label_token_ids(t["id"]) == [15, 16, 17][:t["n_classes"]]
        assert t["primary_metric"].startswith("mcc")


def test_splice_is_three_class_and_labels_texts():
    t = pm.get_task("splice_reconstructed")
    assert t["n_classes"] == 3 and t["expected_length_bp"] == 400
    assert pm.label_to_text("splice_reconstructed", 2) == "2"
    with pytest.raises(ValueError):
        pm.label_to_text("prom_core_all", 2)
    with pytest.raises(KeyError):
        pm.get_task("nope")


def test_prompt_fixture_roundtrip():
    fx = json.loads((MT / "prompt_fixture.json").read_text(encoding="utf-8"))
    assert len(fx) >= 4 * 17
    for r in fx:
        assert pm.build_prompt(r["task"], r["sequence"]) == r["prompt"]
    assert {r["task"] for r in fx} == set(pm.task_ids())


def test_published_numbers_have_source_and_all_models():
    for t in pm.load_registry()["tasks"]:
        pub = t["published_reference"]
        assert "arXiv:2306.15006" in pub["source"] and len(pub["values"]) == 7
        assert all(0 < v < 100 for v in pub["values"].values())


# ---------------- metrics ----------------
def test_multiclass_mcc_matches_sklearn():
    from sklearn.metrics import f1_score, matthews_corrcoef
    y = RNG.integers(0, 3, 500)
    p = np.where(RNG.random(500) < 0.7, y, RNG.integers(0, 3, 500))
    c = mt_metrics._conf(y, p, 3)
    assert mt_metrics._mcc_from_conf(c) == pytest.approx(matthews_corrcoef(y, p))
    assert mt_metrics._macro_f1_from_conf(c) == pytest.approx(f1_score(y, p, average="macro"))
    ci = mt_metrics.bootstrap_ci(y, p, 3, reps=200)
    assert ci["mcc"][0] < matthews_corrcoef(y, p) < ci["mcc"][1]


def test_binary_metrics_and_paired_delta():
    y = RNG.integers(0, 2, 400)
    good = np.where(RNG.random(400) < 0.9, y, 1 - y)
    bad = np.where(RNG.random(400) < 0.6, y, 1 - y)
    d = mt_metrics.paired_delta_ci(y, bad, good, 2, reps=200)
    assert d["delta_b_minus_a"] > 0 and d["ci95"][0] > 0
    assert mt_metrics.task_metrics(y, good, 2, score=good.astype(float))["mcc"] > 0.5


# ---------------- test-access gate ----------------
def test_access_gate_logs_once_and_appends(tmp_path):
    log = tmp_path / "log.jsonl"
    access_gate.log_access("t1", "sysA", 10, "unit", log)
    access_gate.log_access("t1", "sysB", 10, "unit", log)
    access_gate.log_access("t2", "sysA", 5, "unit", log)
    with pytest.raises(RuntimeError):
        access_gate.log_access("t1", "sysA", 10, "unit", log)
    assert len(log.read_text().splitlines()) == 3


# ---------------- training script hygiene ----------------
def test_training_script_never_reads_test_and_parses():
    src = (MT / "train_multitask.py").read_text()
    ast.parse(src)
    assert "prepared_test" not in src and "test.csv" not in src
    assert "resume_from_checkpoint" in src and "no silent truncation" in src
