# adapt_eval: z-scored public GUE subsets (run1 adapter) for the local-adaptation study

Workstream D. Status (2026-11-27): **all eight `*_z.csv` files are written.** Scored on a Colab A100 40 GB with the
unchanged run1 adapter (run1 itself was trained on an L4; z differs from an L4 run only by floating-point noise, and the
tuned `zero` readout agreed with stored run1 dev z on 99.7% of rows in a separate check). The two tata/notata TEST files and
45 train rows come from the stored frozen-test scoring (see below); every other row was scored in this job
(`_raw/score_report.json`: tata train 4,831 scored + 16 reused, notata train 42,309 + 29 reused, human_tf_0 32,370 train + 1,000 test,
mouse_0 6,478 train + 810 test; the counts are unique sequences).

| file | rows | origin of z |
|---|---|---|
| `prom_core_tata_test_z.csv` | 613 | copied from the logged frozen-test scoring (no new scoring) |
| `prom_core_notata_test_z.csv` | 5,307 | same |
| `prom_core_tata_train_z.csv` | 4,904 | scored here (16 rows reused from the frozen log) |
| `prom_core_notata_train_z.csv` | 42,452 | scored here (29 rows reused) |
| `human_tf_0_{train,test}_z.csv` | 32,378 / 1,000 | scored here |
| `mouse_0_{train,test}_z.csv` | 6,478 / 810 | scored here |

Descriptive behaviour of z (pred = z > 0; for tf/mouse the 0/1 label is the ORIGINAL task label, not "promoter", so these are
descriptive, not accuracies of a promoter classifier):

| task / split | fraction z > 0 | acc / MCC vs label | AUROC of z | mean z label 0 / label 1 |
|---|---|---|---|---|
| prom_core_tata train (in-sample) | 0.461 | 0.867 / 0.737 | 0.941 | -1.79 / +2.29 |
| prom_core_tata test (= frozen rows) | 0.437 | 0.825 / 0.657 | 0.901 | -1.64 / +2.02 |
| prom_core_notata train (in-sample) | 0.491 | 0.875 / 0.750 | 0.946 | -2.28 / +2.27 |
| prom_core_notata test (= frozen rows) | 0.482 | 0.837 / 0.674 | 0.918 | -2.20 / +2.08 |
| human_tf_0 train | 0.798 | 0.441 / -0.146 | 0.404 | +2.20 / +1.49 |
| human_tf_0 test | 0.819 | 0.441 / -0.153 | 0.415 | +2.38 / +1.72 |
| mouse_0 train | 0.480 | 0.552 / 0.104 | 0.575 | -0.36 / +0.20 |
| mouse_0 test | 0.516 | 0.577 / 0.153 | 0.588 | -0.23 / +0.42 |

On the shifted tasks the adapter behaves very differently from in-distribution: on human TF-binding windows it calls about 80%
of rows "promoter" (z > 0) and ranks the label-0 rows slightly HIGHER (AUROC 0.40); on mouse windows it is close to chance with a
small positive association (AUROC about 0.58). These are the honest "shifted-distribution" numbers for the adaptation study.

Columns: `sequence,label,z,p1`; z = logit("1") - logit("0") on the single answer token after the unchanged training prompt
(`ml/genelens/prompts.py`, `hf_scoring.py`), p1 = sigmoid(z) (a model preference score, not a calibrated probability).
The prompt text still says "70 bp ... core promoter" even for the 101 bp tf/mouse tasks, so z there means
"how promoter-like does the model find this", not the original task label.

## IMPORTANT: the tata/notata test files ARE the frozen test split

`prom_core_tata/test` (613) + `prom_core_notata/test` (5,307) = 5,920 rows, and **100% of them (613/613 and 5,307/5,307) are
exact sequences of the frozen `prom_core_all` test split** (`data/clean/test.csv`). They are the same rows partitioned by
TATA status, not a shifted distribution. To keep the frozen-test rule, they were NOT re-scored: z is copied from the
already-logged primary scoring (`benchmarks/predictions/hf/tuned_test_predictions.csv`, run1 adapter), the test access log is
unchanged, and any other row (train files) whose sequence equals a frozen test sequence is reused from the same file instead of
being scored again (16 rows in tata train, 29 in notata train). Do not use these two files for selecting or tuning anything:
they carry test labels.

## Source and integrity

Mirror `leannmlindsey/GUE`, pinned revision `240df51a2cd2c0fb1d88efffaf86e8d1e477f932` (same as `data/gue_prom_core_all`),
files `GUE/<task>/{train,test}.csv`, header `sequence,label`, alphabet ACGT only (0 non-ACGT rows everywhere).
Regenerate everything: `python benchmarks/adapt_eval/prepare_adapt_eval.py` (download + audit, writes `audit.json`), then the GPU
step `score_adapt_eval.py score` and `score_adapt_eval.py assemble`. Raw data is not committed (GUE licence unstated); `_raw/` and
`*_z.csv` are in `.gitignore`.

| task / split | rows | SHA-256 of the downloaded CSV | label 0 / 1 | pos. frac. | length (bp) | within-split dup. / conflicting-label seqs |
|---|---|---|---|---|---|---|
| prom_core_tata train | 4,904 | `199b6cd02bf506d534dbf02d4e929d9a085589b17a0a6860a060ed037add1f25` | 2,455 / 2,449 | 0.499 | 70 | 57 / 12 |
| prom_core_tata test | 613 | `7fd1ddc64cce21a511fa97082139f90491647f3348f90610615d0df7295b0e67` | 304 / 309 | 0.504 | 70 | 2 / 1 |
| prom_core_notata train | 42,452 | `9c1d494d5b2bee344ff10a3990e3880c530a360f0192ea2e4830b80330aecf9d` | 21,284 / 21,168 | 0.499 | 70 | 114 / 34 |
| prom_core_notata test | 5,307 | `c0bd6e427440c6452e6609679adb7bfe803dac83803a1c32990cb520f173d50e` | 2,648 / 2,659 | 0.501 | 70 | 2 / 0 |
| human_tf_0 train | 32,378 | `b321f8be18bb7a3d02286794c109254f07f55dd8e98be8fdd0cd3339c4321585` | 16,206 / 16,172 | 0.500 | 101 | 8 / 0 |
| human_tf_0 test | 1,000 | `3945b6c6a93c21b550b742af8aa9587dd228fa0f4e5a90ea598a5ddb7afb6f69` | 500 / 500 | 0.500 | 101 | 0 / 0 |
| mouse_0 train | 6,478 | `af189e0538d90725b5c9c7850f0a91389c73209da238932bcf24cdda51c1a1ac` | 3,229 / 3,249 | 0.502 | 101 | 0 / 0 |
| mouse_0 test | 810 | `3e2776df8591fd261fc34d6326b5219e4464b6eeaf45c93cee114825c523e364` | 405 / 405 | 0.500 | 101 | 0 / 0 |

Why these tasks: `prom_core_tata/notata` (same biology, subsets; in-distribution); `human_tf_0` (human transcription-factor
binding, 101 bp; different task, same species); `mouse_0` (mouse, 101 bp; species and task shift). Other 70-100 bp tasks were
not used: `prom_300_*` are 300 bp, `emp_*` 500 bp, `splice_reconstructed` and EPI/virus/fungi sets are longer or multi-class. No
class balance problem anywhere (all 0.499-0.504).

Prompt length: with the training prompt the longest prompt is 103 tokens (tf/mouse) versus the 256 max_len: **no row exceeds
256 tokens** (tokenizer counts in `audit.json`; the scorer asserts this and refuses to truncate). Training prompts were at most 85
tokens, so 101 bp rows are slightly longer than anything seen in training (up to 103 vs 85).

## Overlap audit of each task's TEST rows against `data/clean/train.csv` (exact and reverse-complement)

| task test split | exact in clean train | revcomp of a clean-train row | exact in clean dev | exact in frozen test |
|---|---|---|---|---|
| prom_core_tata (613) | 0 | 0 | 0 | **613 (100%)** |
| prom_core_notata (5,307) | 0 | 0 | 0 | **5,307 (100%)** |
| human_tf_0 (1,000) | 0 | 0 | 0 | 0 |
| mouse_0 (810) | 0 | 0 | 0 | 0 |

The zero train overlap for tata/notata test is by construction (the cleaning step removed cross-split exact overlaps with the
frozen test), not evidence of novelty. Train-side audit (not hidden): of the tata/notata **train** rows, 4,332/4,904 (88.3%) and
37,631/42,452 (88.6%) are exact rows of `data/clean/train.csv`, i.e. the adapter was trained on them; their z-scores are
in-sample. About 10% of those train rows (503 in tata, 4,685 in notata; both classes alike) are sequences that are NOT in the raw
`prom_core_all` train file, so the sub-task train files are not an exact partition of the `all` train file (cause unknown; test
files are an exact partition). Reverse-complement overlap is 0 everywhere. Exact-row overlap is not a homology audit: the
earlier 24-mer audit (`data/DATASET_AUDIT.md`) shows about 28% of prom_core_all test windows share a 24-mer with train.

## What was NOT done

No zero-shot base-model z (not requested); no k-mer/homology audit for the new tasks beyond exact and reverse-complement
matches; labels of tf/mouse tasks were not checked against their biology (the 0/1 columns are taken as given); the files were
scored once on an A100, not re-scored on an L4. Full audit numbers: `audit.json`. Regenerate: `prepare_adapt_eval.py`, then
`score_adapt_eval.py score` (GPU) and `score_adapt_eval.py assemble`.
