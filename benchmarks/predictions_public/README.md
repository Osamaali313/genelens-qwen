# Sequence-free prediction files

Per-row model outputs for every scored system, with the benchmark sequence replaced by `seq_sha256` (the first 32 hex characters of the SHA-256 of the sequence string). The original files contain GUE benchmark sequences (no stated licence) and are not committed.

* Recompute MCC, accuracy and AUROC from `label`, `pred`, `z`: `ml/tests/test_public_predictions.py` does it for every file and compares with the stored `*_metrics.json`.
* Verify alignment with the data (if you downloaded GUE with `scripts/download_dataset.py`): hash each sequence of `data/clean/test.csv` in order and compare with `seq_sha256`.
* `MANIFEST.json` lists every file, its row count and the SHA-256 of the sequence-bearing source file it was derived from.
