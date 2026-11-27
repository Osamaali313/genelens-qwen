# In-context learning evaluation (dev only)

Queries: 1000 dev rows, stratified {'0': 500, '1': 500}, seed 3407. Memory pool: `data/clean/train.csv`. The frozen test split was NOT touched. Readout = z = logit('1') - logit('0') on the single answer token; pred = z > 0. 95% CIs are stratified percentile bootstrap (1000 reps); deltas are paired stratified bootstrap (2000 reps) vs strategy `zero` of the same model. A delta counts as a gain only if its CI excludes 0 and is positive.

Training prompts were at most 85 tokens (max_len 256); any exemplar prompt above 256 tokens is outside what the tuned model ever saw.

**Arms NOT run:** base-model arm (adapter disabled); random exemplars k=2, 8, 16; nearest-neighbour exemplars k=8, 16 (budget cut by the lead: they exceed the 256-token max_len and cost about 44M prompt tokens).

## (c) kNN vote, no LLM (cosine on 3-6-mer counts, similarity-weighted)

| k | MCC [95% CI] | accuracy [95% CI] | AUROC |
|---|---|---|---|
| 5 | 0.239 [0.184, 0.297] | 0.593 [0.571, 0.618] | 0.616 |
| 10 | 0.297 [0.243, 0.352] | 0.613 [0.590, 0.637] | 0.680 |
| 25 | 0.307 [0.253, 0.358] | 0.615 [0.593, 0.637] | 0.745 |

## tuned model

Reference (`zero`) source: gpu rescoring. Not yet scored: none.

| strategy | MCC [95% CI] | acc [95% CI] | dMCC vs zero [95% CI] | dAcc | tokens median/max | rows >256 tok |
|---|---|---|---|---|---|---|
| zero | 0.658 [0.610, 0.705] | 0.829 [0.804, 0.852] | - | - | 77/83 | 0% |
| rand_k4_s1 | 0.392 [0.344, 0.434] | 0.648 [0.627, 0.670] | -0.266 [-0.319, -0.214] | -0.181 | 391/402 | 100% |
| rand_k4_s2 | 0.398 [0.359, 0.438] | 0.647 [0.627, 0.669] | -0.260 [-0.311, -0.208] | -0.182 | 392/405 | 100% |
| rand_k4_s3 | 0.359 [0.309, 0.405] | 0.638 [0.615, 0.661] | -0.299 [-0.351, -0.247] | -0.191 | 392/405 | 100% |
| nn_k2 | 0.549 [0.497, 0.600] | 0.774 [0.748, 0.800] | -0.109 [-0.148, -0.067] | -0.055 | 235/250 | 0% |
| nn_k4 | 0.512 [0.458, 0.564] | 0.755 [0.728, 0.781] | -0.146 [-0.185, -0.105] | -0.074 | 392/418 | 100% |
| blend_k5 | 0.391 [0.333, 0.443] | 0.679 [0.651, 0.705] | -0.267 [-0.321, -0.216] | -0.150 | - | - |
| blend_k10 | 0.441 [0.391, 0.492] | 0.696 [0.671, 0.721] | -0.217 [-0.267, -0.164] | -0.133 | - | - |
| blend_k25 | 0.468 [0.418, 0.517] | 0.707 [0.683, 0.732] | -0.190 [-0.239, -0.141] | -0.122 | - | - |

## base model

NOT RUN (no scores available)


## Findings (written by hand after the GPU run, 2026-11-27; numbers are the table above)

* **Hardware / run:** tuned model = the run1 adapter, A100 40 GB (run1 itself was trained on an L4), n = 1,000 dev rows
  (500 per class, seed 3407). The `zero` row was re-scored on the GPU and agrees with the stored run1 dev z on 99.7% of rows
  (corr 0.9996). Its MCC on this subsample (0.658) is lower than the full-dev 0.670 only because of subsampling.
* **In-prompt exemplars hurt, in every arm that was run.** Random k=4 (3 seeds): MCC delta -0.260 to -0.299, every CI excludes 0
  on the negative side. Nearest-neighbour k=2: -0.109 [-0.148, -0.067]; nearest-neighbour k=4: -0.146 [-0.185, -0.105]. No arm gained.
* **Context length is not the whole story, but it confounds k=4.** The nearest-neighbour k=2 prompts stay inside the 256-token
  training max_len (median 235, max 250 tokens) and still lose 0.109 MCC; all k=4 prompts (median about 392 tokens) exceed 256 and
  the tuned model never saw more than 85 tokens in training, so the k=4 numbers mix "exemplar information" with
  "out-of-distribution length".
* AUROC of the exemplar arms stays high (0.853 to 0.864 versus 0.902 for zero-shot) while MCC drops a lot, so part of the loss is
  at the fixed z > 0 threshold; no recalibration was tried, so this is an observation, not a diagnosis.
* **kNN vote alone** (no LLM): MCC 0.24 / 0.30 / 0.31 for k = 5 / 10 / 25, far below the tuned model and below the 1-6-mer
  logistic regression (about 0.56 on the benchmark). The equal-weight blend of vote and z (weight fixed in advance, not tuned) is
  worse than the tuned model alone by 0.19 to 0.27 MCC, all CIs exclude 0.
* **Verdict for workstream C:** the condition "held-out gain whose CI excludes 0" is NOT met by any strategy. Do not wire exemplar
  prompting or kNN blending into the app for this model.
* **Not run (budget cut by the lead):** the base-model arm, random exemplars k = 2, 8, 16, nearest-neighbour exemplars k = 8, 16.
  Nothing is claimed about them or about the base model. Per-row scores: `benchmarks/adapt_eval/incontext/tuned__*.csv`.
