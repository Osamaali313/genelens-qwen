"""Export the fitted k-mer prefilter for the desktop scan pipeline (workstream H).

Writes  desktop/resources/prefilter.json          (weights as float32, threshold, training hash, operating points)
        desktop/tests/fixtures/prefilter_fixture.json   (500 SYNTHETIC seeded windows + edge cases with the ORIGINAL sklearn
                                                         scores; no dataset sequence; checked for 60-mer overlap with
                                                         data/clean and ml/multitask/data/raw)
        --fixture-only regenerates just the fixture and leaves prefilter.json untouched.

The model is refitted from data/clean/train.csv with the same code as the evaluation (deterministic; the refit is asserted to
reproduce the dev threshold selection frozen in benchmarks/reports/prefilter_eval.dev_selection.json). It verifies that
rounding the coefficients to float32 does not change a single keep/reject decision on train, dev or test windows (inputs
only: no labels or LLM scores are used).

    source ~/genelens-venv/bin/activate
    python scripts/prefilter_eval.py --phase dev && python scripts/prefilter_eval.py --phase final
    python scripts/export_prefilter.py
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prefilter_eval as pe  # noqa: E402

OUT = ROOT / "desktop" / "resources" / "prefilter.json"
FIXTURE = ROOT / "desktop" / "tests" / "fixtures" / "prefilter_fixture.json"
FORMAT = "genelens-kmer-prefilter"


def f32(x: float) -> float:
    """Shortest decimal that round-trips to the same float32 (so the JSON stays small and exact in float32)."""
    return float(np.format_float_scientific(np.float32(x), unique=True))


def integrity_sha256(intercept: float, tabs32: list[list[float]], threshold: float, op_thresholds: list[float]) -> str:
    """SHA-256 over every decision-relevant number: little-endian float32 intercept, float32 weights k=1..6 in code order,
    then float64 threshold and the float64 thresholds of the operating points in file order."""
    h = hashlib.sha256()
    h.update(struct.pack("<f", intercept))
    for tab in tabs32:
        h.update(np.asarray(tab, dtype="<f4").tobytes())
    h.update(struct.pack("<d", threshold))
    for t in op_thresholds:
        h.update(struct.pack("<d", t))
    return h.hexdigest()


def main() -> None:
    sel = json.loads(pe.SELECTION.read_text())
    final = json.loads((pe.REPORTS / "prefilter_eval.json").read_text())
    pipe, info = pe.fit_prefilter()
    assert info["train_sha256"] == sel["prefilter_info"]["train_sha256"], "training data changed since the selection"
    tabs, intercept = pe.dense_tables(pipe)

    # --- float32 weights (exactly what is shipped) ---
    tabs32 = [[f32(v) for v in tabs[k]] for k in range(1, 7)]
    intercept32 = f32(intercept)
    n_nonzero = int(sum(np.count_nonzero(t) for t in tabs32))
    assert n_nonzero == len(pipe.named_steps["countvectorizer"].vocabulary_), "vocabulary / dense table mismatch"

    # --- verify encoding: independent pure-python scorer on 1,500 windows == sklearn ---
    dev = pd.read_csv(pe.DEV)
    rng = np.random.default_rng(3407)
    chk = rng.choice(len(dev), size=1500, replace=False)
    sk = pipe.decision_function(list(dev.sequence.iloc[chk]))
    mine = np.array([pe.logit_dense(tabs, intercept, s) for s in dev.sequence.iloc[chk]])
    enc_err = float(np.max(np.abs(sk - mine)))
    assert enc_err < 1e-9, enc_err

    # --- decisions unchanged by float32 rounding, on every window of every split (inputs only) ---
    cv = pipe.named_steps["countvectorizer"]
    lr = pipe.named_steps["logisticregression"]
    coef = lr.coef_[0]
    coef32 = np.zeros_like(coef)
    for g, j in cv.vocabulary_.items():
        code = 0
        for ch in g:
            code = code * 4 + pe.ALPHABET.index(ch)
        coef32[j] = tabs32[len(g) - 1][code]
    thr = float(sel["chosen_threshold"])
    thr_logit = float(np.log(thr / (1 - thr)))
    flips, min_margin, max_logit_diff, n_total = {}, np.inf, 0.0, 0
    for name, path in (("train", pe.TRAIN), ("dev", pe.DEV), ("test", pe.TEST)):
        seqs = list(pd.read_csv(path).sequence)
        X = cv.transform(seqs)
        z64 = X @ coef + lr.intercept_[0]
        z32 = X @ coef32 + intercept32
        z32_f32acc = (X.astype(np.float32) @ coef32.astype(np.float32)).astype(np.float64) + intercept32
        flips[name] = {"float32_weights_float64_acc": int(np.sum((z64 >= thr_logit) != (z32 >= thr_logit))),
                       "float32_weights_float32_acc": int(np.sum((z64 >= thr_logit) != (z32_f32acc >= thr_logit))),
                       "windows": len(seqs)}
        min_margin = min(min_margin, float(np.min(np.abs(z64 - thr_logit))))
        max_logit_diff = max(max_logit_diff, float(np.max(np.abs(z64 - z32))))
        n_total += len(seqs)
    assert all(v["float32_weights_float64_acc"] == 0 for v in flips.values()), flips

    # --- reproduce the frozen dev selection with the refit model ---
    pf_dev = pipe.predict_proba(list(dev.sequence))[:, 1]
    kept = int(np.sum(pf_dev >= thr))
    assert kept == int(round(sel["chosen_keep_percent"] / 100 * len(dev))), kept

    # --- operating points (thresholds from dev; measured numbers from the single final evaluation) ---
    test_by_q = {r["keep_percent_target"]: r for r in final["test_sweep"]}
    ops = []
    for r in sel["dev_sweep"]:
        q = r["keep_percent_target"]
        t = test_by_q[q]
        ops.append({
            "keepPercentTarget": q, "threshold": r["threshold"],
            "recommended": q == sel["chosen_keep_percent"],
            "dev": {"keptFraction": r["keep_fraction"], "recallTruePromoters": r["prefilter_recall_true_promoters"],
                    "recallLlmPositives": r["prefilter_recall_llm_positives"], "deltaMcc": r["d_mcc"]},
            "test": {"keptFraction": t["keep_fraction"], "llmWorkSaved": t["llm_work_saved"],
                     "recallTruePromoters": t["prefilter_recall_true_promoters"],
                     "recallLlmPositives": t["prefilter_recall_llm_positives"],
                     "cascadeMcc": t["mcc"], "deltaMcc": t["d_mcc"], "deltaMccCi95": t["ci95"]["d_mcc"],
                     "endToEndRecall": t["recall"]}})
    llm_test = final["llm_alone"]["test"]
    doc = {
        "format": FORMAT, "formatVersion": 1,
        "id": f"kmer1-6-logreg-{info['train_sha256'][:8]}",
        "features": {
            "kind": "kmer-counts", "kmin": 1, "kmax": 6, "alphabet": "ACGT", "encodingId": "base4-acgt-msb-v1",
            "counting": "overlapping k-mers at every start position for every k in 1..6; raw integer counts; no length "
                        "normalisation (sklearn CountVectorizer analyzer=char ngram_range=(1,6) lowercase=False)",
            "encoding": "weights[k-1][code], code = base-4 number of the k-mer with A=0 C=1 G=2 T=3, first base most significant",
            "unknownCharacters": "after upper-casing, any character outside ACGT (N, IUPAC codes) contributes nothing "
                                 "and breaks every k-mer that spans it",
            "standardisation": "none (raw counts into the logistic regression, as in ml/genelens/baselines.py)",
            "score": "probability of promoter = 1 / (1 + exp(-(intercept + sum(count * weight))))",
        },
        "model": {"type": "logistic-regression", "regularisation": "L2, C=0.1", "intercept": intercept32,
                  "weights": tabs32, "weightsPrecision": "float32",
                  "integritySha256": integrity_sha256(intercept32, tabs32, thr, [o["threshold"] for o in ops])},
        "training": {"file": info["train_file"], "sha256": info["train_sha256"], "rows": info["train_rows"],
                     "fittedOn": "train split only"},
        "threshold": thr,
        "decision": "keep (send to the LLM) when score >= threshold; windows scoring below are rejected and reported as "
                    "'prefilter-rejected', not as a model prediction",
        "operatingPoints": ops,
        "meta": {
            "sourceReport": "benchmarks/reports/prefilter_eval.json",
            "ruleSha256": sel["rule_sha256"], "ruleFrozenAtUtc": sel["selection_time_utc"],
            "thresholdSelectedOn": "data/clean/dev.csv",
            "llmAloneTest": {"mcc": llm_test["mcc"], "auroc": llm_test["auroc"], "recall": llm_test["recall"]},
            "prefilterAlone": {"devMcc": sel["dev_prefilter_metrics"]["mcc"], "devAuroc": sel["dev_prefilter_metrics"]["auroc"]},
            "float32Verification": {"windowsChecked": n_total, "decisionFlips": flips,
                                    "minAbsLogitMarginToThreshold": min_margin, "maxAbsLogitDiff": max_logit_diff},
            "researchUseOnly": True,
            "caveat": "Measured on GUE prom_core_all (balanced, 70 bp). False-positive behaviour on real genomic background "
                      "is not measured; see docs/PREFILTER_CASCADE.md.",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KiB); encoding error {enc_err:.2e}; float32 decision flips {flips}; "
          f"min logit margin {min_margin:.2e}; max |logit diff| {max_logit_diff:.2e}")

    write_fixture(pipe, thr, doc["id"])


# ------------------------------------------------------------------ synthetic parity fixture (no real data inside)
FIXTURE_SEED = 20261127
SYN_PREFIX = "syn-"


def _random_window(rng, gc: float, n: int = 70) -> str:
    p = np.array([(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2])  # A C G T
    return "".join(pe.ALPHABET[i] for i in rng.choice(4, size=n, p=p))


def _low_complexity_window(rng, n: int = 70) -> str:
    unit = "".join(pe.ALPHABET[i] for i in rng.choice(4, size=int(rng.integers(1, 5))))
    s = list((unit * (n // len(unit) + 1))[:n])
    for pos in rng.choice(n, size=int(rng.integers(0, 3)), replace=False):  # a few point mutations
        s[pos] = pe.ALPHABET[int(rng.integers(0, 4))]
    # Three forced substitutions at distinct positions inside 10..59, which lies in every 60-mer of a 70 bp window, so no 60-mer
    # is a pure repeat and each carries an unlikely combination of substitutions (microsatellites, even with one substitution,
    # also occur in real genomes and would defeat the no-overlap check).
    for pos in rng.choice(np.arange(10, 60), size=3, replace=False):
        s[pos] = pe.ALPHABET[(pe.ALPHABET.index(s[pos]) + int(rng.integers(1, 4))) % 4]
    return "".join(s)


def synthetic_cases(rng) -> list[dict]:
    """Seeded synthetic windows only. Names starting with 'syn-' are the 500 parity windows; the rest are edge cases."""
    cases = []
    for _ in range(200):
        cases.append({"name": "syn-random", "sequence": _random_window(rng, 0.5)})
    for _ in range(100):
        cases.append({"name": "syn-gc-rich", "sequence": _random_window(rng, 0.8)})
    for _ in range(100):
        cases.append({"name": "syn-at-rich", "sequence": _random_window(rng, 0.2)})
    for _ in range(100):
        cases.append({"name": "syn-low-complexity", "sequence": _low_complexity_window(rng)})
    seqs = [c["sequence"] for c in cases]
    base = _random_window(rng, 0.55)
    for i in range(30):  # sprinkled N on synthetic windows
        s = list(seqs[i * 16 % 500])
        for pos in rng.choice(70, size=int(rng.integers(1, 8)), replace=False):
            s[pos] = "N"
        cases.append({"name": "with-N", "sequence": "".join(s)})
    cases += [{"name": "all-N", "sequence": "N" * 70}, {"name": "iupac", "sequence": base[:30] + "RYKM" + base[34:]},
              {"name": "N-at-ends", "sequence": "N" + base[1:-1] + "N"}]
    for n in (0, 1, 2, 3, 5, 6, 7, 10, 20, 35):
        cases.append({"name": f"short-{n}", "sequence": base[:n]})
    cases += [{"name": "long-210", "sequence": _random_window(rng, 0.5, 210)},
              {"name": "long-700", "sequence": _random_window(rng, 0.45, 700)},
              {"name": "long-2100", "sequence": _random_window(rng, 0.55, 2100)}]
    cases += [{"name": "lowercase", "sequence": base.lower(), "scoreAs": base},
              {"name": "mixed-case", "sequence": base[:35].lower() + base[35:], "scoreAs": base}]
    return cases


def write_fixture(pipe, thr: float, prefilter_id: str) -> None:
    """Reference scores from the ORIGINAL sklearn pipeline (float64 coefficients) for synthetic windows."""
    rng = np.random.default_rng(FIXTURE_SEED)
    cases = synthetic_cases(rng)
    for c in cases:
        ref = c.get("scoreAs", c["sequence"])
        c["probability"] = float(pipe.predict_proba([ref])[:, 1][0])
        c["logit"] = float(pipe.decision_function([ref])[0])
        c["keep"] = bool(c["probability"] >= thr)
        c.pop("scoreAs", None)
    margins = np.array([abs(c["probability"] - thr) for c in cases])
    assert margins.min() > 1e-4, f"a synthetic window is too close to the threshold ({margins.min():.2e}); change FIXTURE_SEED"
    n_syn = sum(c["name"].startswith(SYN_PREFIX) for c in cases)
    FIXTURE.write_text(json.dumps({
        "about": "Reference scores from the original sklearn pipeline (float64 coefficients) fitted on data/clean/train.csv; "
                 "generated by scripts/export_prefilter.py from SYNTHETIC seeded windows only (random, GC-rich, AT-rich, "
                 "low-complexity repeats, N, IUPAC, short, long, lowercase). No GUE or other dataset sequence is included.",
        "synthetic": True, "seed": FIXTURE_SEED,
        "prefilterId": prefilter_id, "threshold": thr, "cases": cases}, separators=(",", ":")))
    print(f"wrote {FIXTURE} ({len(cases)} cases, {n_syn} synthetic parity windows); "
          f"min |p - threshold| over fixture = {margins.min():.3e}; "
          f"keep fraction of parity windows = {np.mean([c['keep'] for c in cases if c['name'].startswith(SYN_PREFIX)]):.3f}")
    check_fixture_not_dataset(FIXTURE)


def check_fixture_not_dataset(path: Path, min_len: int = 60) -> dict:
    """Fail if any ACGT run of >= min_len characters in the fixture (either strand) shares a min_len-mer with any sequence in
    data/clean/*.csv or ml/multitask/data/raw/*/*.csv. File side is scanned with 30-mer anchors at every 30th position (any shared
    60-mer contains one); an anchor hit triggers a full 60-mer comparison of that sequence."""
    import re

    comp = str.maketrans("ACGT", "TGCA")
    k, half = min_len, min_len // 2
    fx = json.loads(Path(path).read_text())
    runs = []
    for c in fx["cases"]:
        for m in re.finditer(r"[ACGT]{%d,}" % k, c["sequence"].upper()):
            runs.append(m.group(0))
    kmers: set[str] = set()
    anchors: set[str] = set()
    for r in runs:
        for s in (r, r.translate(comp)[::-1]):
            for i in range(len(s) - k + 1):
                kmers.add(s[i:i + k])
            for i in range(len(s) - half + 1):
                anchors.add(s[i:i + half])
    files = sorted((ROOT / "data" / "clean").glob("*.csv")) + sorted((ROOT / "ml" / "multitask" / "data" / "raw").glob("*/*.csv"))
    n_seq, hits, hit_files = 0, 0, []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            next(fh, None)
            for line in fh:
                seq = line.split(",", 1)[0].strip().upper()
                n_seq += 1
                if len(seq) < k or not any(seq[p:p + half] in anchors for p in range(0, len(seq) - half + 1, half)):
                    continue
                if any(seq[i:i + k] in kmers for i in range(len(seq) - k + 1)):
                    hits += 1
                    hit_files.append(f.name)
    out = {"fixture_runs_checked": len(runs), "fixture_60mers_both_strands": len(kmers), "files_scanned": len(files),
           "sequences_scanned": n_seq, "sequences_sharing_a_60mer": hits}
    print("fixture-vs-dataset check:", out)
    if hits:
        raise SystemExit(f"FAIL: {hits} dataset sequences share a {k}-mer with the fixture (files: {sorted(set(hit_files))[:5]})")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture-only", action="store_true", help="regenerate only the synthetic fixture (prefilter.json untouched)")
    ap.add_argument("--check-fixture", metavar="PATH", help="only run the fixture-vs-dataset overlap check on PATH")
    a = ap.parse_args()
    if a.check_fixture:
        check_fixture_not_dataset(Path(a.check_fixture))
    elif a.fixture_only:
        sel_ = json.loads(pe.SELECTION.read_text())
        pipe_, info_ = pe.fit_prefilter()
        assert info_["train_sha256"] == sel_["prefilter_info"]["train_sha256"]
        write_fixture(pipe_, float(sel_["chosen_threshold"]), f"kmer1-6-logreg-{info_['train_sha256'][:8]}")
    else:
        main()
