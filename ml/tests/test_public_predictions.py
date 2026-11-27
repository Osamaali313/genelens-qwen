"""The sequence-free prediction files (benchmarks/predictions_public) are what a third party can verify without the GUE data.

* no file contains a benchmark sequence;
* MCC, accuracy and AUROC recomputed from them match the stored metrics for every scored system;
* if the GUE data is present locally, the hashes align row by row with data/clean/test.csv.
Runs from the public files only (no data download needed), except for the alignment check which skips without data.
"""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PUB = ROOT / "benchmarks" / "predictions_public"
HF_R = ROOT / "benchmarks" / "reports" / "hf"
GG_R = ROOT / "benchmarks" / "reports" / "gguf"

pytestmark = pytest.mark.skipif(not PUB.exists(), reason="benchmarks/predictions_public not generated")


def _scored():
    out = []
    for f in sorted((PUB / "hf").glob("*_test*_predictions.csv")) if (PUB / "hf").exists() else []:
        name = f.name[: -len("_predictions.csv")]
        out.append((name, f, HF_R / f"{name}_metrics.json"))
    for f in sorted((PUB / "gguf").glob("gguf_*_test_predictions.csv")) if (PUB / "gguf").exists() else []:
        name = f.name[: -len("_predictions.csv")]
        out.append((name, f, GG_R / f"{name}_metrics.json"))
    return out


SCORED = _scored()


def test_public_set_is_complete():
    assert len(SCORED) >= 12, [s[0] for s in SCORED]


def test_no_sequences_in_public_files():
    pat = re.compile(r"[ACGT]{40,}")
    for f in PUB.rglob("*.csv"):
        df = pd.read_csv(f, nrows=5)
        assert "sequence" not in df.columns, f"{f.name} still has a sequence column"
        assert not pat.search(f.read_text(errors="ignore")), f"{f.name} contains a DNA string"


@pytest.mark.parametrize("name,pred_path,metrics_path", SCORED, ids=[s[0] for s in SCORED])
def test_metrics_recomputed_from_public_files_match_stored(name, pred_path, metrics_path):
    if not metrics_path.exists():
        pytest.skip("stored metrics not present")
    p = pd.read_csv(pred_path)
    m = json.loads(metrics_path.read_text())["metrics"]
    assert len(p) == 5920
    assert matthews_corrcoef(p["label"], p["pred"]) == pytest.approx(m["mcc"], abs=1e-9)
    assert accuracy_score(p["label"], p["pred"]) == pytest.approx(m["accuracy"], abs=1e-9)
    assert roc_auc_score(p["label"], p["z"]) == pytest.approx(m["auroc"], abs=1e-6)


def test_hashes_align_with_the_data_when_present():
    t = ROOT / "data" / "clean" / "test.csv"
    if not t.exists():
        pytest.skip("GUE data not downloaded")
    seqs = pd.read_csv(t)["sequence"].astype(str).tolist()
    want = [hashlib.sha256(s.encode()).hexdigest()[:32] for s in seqs]
    for name, pred_path, _ in SCORED:
        got = pd.read_csv(pred_path)["seq_sha256"].tolist()
        assert got == want, f"{name}: rows do not align with data/clean/test.csv"
