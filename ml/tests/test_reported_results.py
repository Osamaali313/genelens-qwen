"""Independent re-verification of every reported number from the raw prediction files.

These tests do not trust the pipeline's own reports: they recompute metrics with scikit-learn straight from the
saved per-row predictions and check them against the stored metrics, check row alignment with the frozen test set,
check internal consistency (z / p1 / pred), check split hygiene, and sanity-check the metric code with a label
permutation. They skip (not fail) when the data or predictions are absent, because the dataset is not redistributed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data" / "clean"
HF_P = ROOT / "benchmarks" / "predictions" / "hf"
HF_R = ROOT / "benchmarks" / "reports" / "hf"
GG_P = ROOT / "benchmarks" / "predictions" / "gguf"
GG_R = ROOT / "benchmarks" / "reports" / "gguf"

have_data = all((CLEAN / f"{s}.csv").exists() for s in ("train", "dev", "test"))
pytestmark = pytest.mark.skipif(not have_data, reason="data/clean not present (dataset is not redistributed)")


def _runs():
    out = []
    for f in sorted(HF_P.glob("*_test*_predictions.csv")) if HF_P.exists() else []:
        name = f.name[: -len("_predictions.csv")]
        out.append((name, f, HF_R / f"{name}_metrics.json"))
    for f in sorted(GG_P.glob("gguf_*_test_predictions.csv")) if GG_P.exists() else []:
        name = f.name[: -len("_predictions.csv")]
        out.append((name, f, GG_R / f"{name}_metrics.json"))
    return out


RUNS = _runs()
IDS = [r[0] for r in RUNS]


@pytest.fixture(scope="module")
def test_df():
    return pd.read_csv(CLEAN / "test.csv")


def test_found_prediction_files():
    assert len(RUNS) >= 8, f"expected base + 3 tuned + 5 GGUF prediction files, found {IDS}"


@pytest.mark.parametrize("name,pred_path,metrics_path", RUNS, ids=IDS)
def test_rows_align_with_frozen_test_set(name, pred_path, metrics_path, test_df):
    p = pd.read_csv(pred_path)
    assert len(p) == len(test_df) == 5920
    assert p["sequence"].tolist() == test_df["sequence"].tolist(), "row order/content differs from frozen test.csv"
    assert p["label"].tolist() == test_df["label"].tolist(), "labels differ from frozen test.csv"


@pytest.mark.parametrize("name,pred_path,metrics_path", RUNS, ids=IDS)
def test_stored_metrics_match_independent_recomputation(name, pred_path, metrics_path):
    p = pd.read_csv(pred_path)
    m = json.loads(metrics_path.read_text())["metrics"]
    y, pr = p["label"].to_numpy(), p["pred"].to_numpy()
    assert matthews_corrcoef(y, pr) == pytest.approx(m["mcc"], abs=1e-9)
    assert accuracy_score(y, pr) == pytest.approx(m["accuracy"], abs=1e-9)
    assert roc_auc_score(y, p["z"].to_numpy()) == pytest.approx(m["auroc"], abs=1e-6)


@pytest.mark.parametrize("name,pred_path,metrics_path", RUNS, ids=IDS)
def test_prediction_columns_are_self_consistent(name, pred_path, metrics_path):
    p = pd.read_csv(pred_path)
    assert set(p["pred"].unique()) <= {0, 1}
    assert np.isfinite(p["z"]).all() and p["p1"].between(0, 1).all()
    sig = 1 / (1 + np.exp(-p["z"].to_numpy()))
    assert np.abs(sig - p["p1"].to_numpy()).max() < 1e-5, "p1 is not sigmoid(z)"
    assert ((p["z"] > 0).astype(int).to_numpy() == p["pred"].to_numpy()).mean() > 0.9995, "pred is not sign(z)"


def test_frozen_test_set_has_no_exact_overlap_with_train_or_dev():
    tr, dv, te = (pd.read_csv(CLEAN / f"{s}.csv")["sequence"] for s in ("train", "dev", "test"))
    assert not (set(te) & set(tr)), "test sequences found in train"
    assert not (set(te) & set(dv)), "test sequences found in dev"
    assert not (set(dv) & set(tr)), "dev sequences found in train"


def test_test_set_shape_and_balance(test_df):
    assert len(test_df) == 5920
    assert set(test_df["label"].unique()) == {0, 1}
    assert 0.45 < test_df["label"].mean() < 0.55
    assert test_df["sequence"].str.len().eq(70).all()
    assert test_df["sequence"].str.fullmatch("[ACGT]+").all()


def test_metric_code_gives_chance_under_label_permutation():
    """If labels are shuffled the tuned model's MCC must collapse to ~0: guards against a metric that rewards anything."""
    f = HF_P / "tuned_test_predictions.csv"
    if not f.exists():
        pytest.skip("tuned predictions absent")
    p = pd.read_csv(f)
    rng = np.random.default_rng(0)
    mccs = [matthews_corrcoef(rng.permutation(p["label"].to_numpy()), p["pred"].to_numpy()) for _ in range(200)]
    assert abs(np.mean(mccs)) < 0.01 and max(abs(x) for x in mccs) < 0.06
    assert matthews_corrcoef(p["label"], p["pred"]) > 10 * np.std(mccs), "real MCC not far above the permutation null"


def test_tuned_models_beat_base_and_baselines_by_a_wide_margin():
    base = json.loads((HF_R / "base_test_metrics.json").read_text())["metrics"]["mcc"]
    tuned = [json.loads(f.read_text())["metrics"]["mcc"] for f in sorted(HF_R.glob("tuned_test*_metrics.json"))]
    assert len(tuned) >= 3
    assert min(tuned) > base + 0.5
    assert min(tuned) > 0.60


def test_seed_spread_is_small():
    tuned = [json.loads(f.read_text())["metrics"]["mcc"] for f in sorted(HF_R.glob("tuned_test*_metrics.json"))]
    assert max(tuned) - min(tuned) < 0.02, f"seed-to-seed MCC range too large: {tuned}"


def test_gguf_quantizations_stay_close_to_the_hf_model():
    hf = pd.read_csv(HF_P / "tuned_test_predictions.csv")["pred"].to_numpy()
    for f in sorted(GG_P.glob("gguf_*_test_predictions.csv")):
        g = pd.read_csv(f)["pred"].to_numpy()
        assert (g == hf).mean() >= 0.98, f"{f.name}: agreement with HF below the pre-declared 98% rule"


def test_access_log_shows_each_test_scoring_once():
    log = [json.loads(line) for line in (HF_R / "test_access_log.jsonl").read_text().splitlines() if line.strip()]
    names = [r["name"] for r in log]
    assert len(names) == len(set(names)), f"a test scoring name repeats: {names}"
    assert all(r["split"] == "test" for r in log)
