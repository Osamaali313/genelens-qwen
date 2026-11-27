"""Publishable, sequence-free copies of the per-row prediction files.

The full prediction files contain the GUE benchmark sequences (licence unstated, so they are not committed). This script writes
benchmarks/predictions_public/<same relative path> with the `sequence` column replaced by `seq_sha256` (first 32 hex chars of the
SHA-256 of the sequence), keeping every other column. Anyone can recompute MCC / accuracy / AUROC from these files; anyone who
legitimately holds the GUE data can verify that the rows align with it (hash each sequence and compare, in order).

    python scripts/make_public_predictions.py
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "benchmarks" / "predictions"
DST = ROOT / "benchmarks" / "predictions_public"
EXTRA = [ROOT / "benchmarks" / "reports" / "multi"]   # per-task multi-task predictions, if present

HASH_CHARS = 32


def h(seq: str) -> str:
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()[:HASH_CHARS]


def convert(src: Path, rel: Path) -> dict | None:
    df = pd.read_csv(src)
    if "sequence" not in df.columns:
        return None
    out = df.copy()
    out.insert(0, "seq_sha256", out["sequence"].astype(str).map(h))
    out = out.drop(columns=["sequence"])
    dst = DST / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False, float_format="%.9g")
    return {"file": str(rel).replace("\\", "/"), "rows": int(len(out)), "columns": list(out.columns),
            "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest()}


manifest = {"hash": f"sha256 of the sequence string, first {HASH_CHARS} hex chars", "files": []}
roots = [(SRC, Path(""))] + [(p, Path("multi")) for p in EXTRA if p.exists()]
for root, prefix in roots:
    for f in sorted(root.rglob("*predictions*.csv")):
        m = convert(f, prefix / f.relative_to(root))
        if m:
            manifest["files"].append(m)

DST.mkdir(parents=True, exist_ok=True)
(DST / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
(DST / "README.md").write_text(
    "# Sequence-free prediction files\n\n"
    "Per-row model outputs for every scored system, with the benchmark sequence replaced by `seq_sha256` (the first "
    f"{HASH_CHARS} hex characters of the SHA-256 of the sequence string). The original files contain GUE benchmark sequences "
    "(no stated licence) and are not committed.\n\n"
    "* Recompute MCC, accuracy and AUROC from `label`, `pred`, `z`: `ml/tests/test_public_predictions.py` does it for every file and "
    "compares with the stored `*_metrics.json`.\n"
    "* Verify alignment with the data (if you downloaded GUE with `scripts/download_dataset.py`): hash each sequence of "
    "`data/clean/test.csv` in order and compare with `seq_sha256`.\n"
    "* `MANIFEST.json` lists every file, its row count and the SHA-256 of the sequence-bearing source file it was derived from.\n")
print(f"wrote {len(manifest['files'])} files to {DST}")
