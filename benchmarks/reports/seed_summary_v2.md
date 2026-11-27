# Seed variability of v2-spaced (frozen test split) and paired comparison with run1

3 v2-spaced training runs (`--seq_format spaced`, seeds 3407 / 1 / 2, same configuration), scored once each on the frozen test split (5920 rows). All runs are listed; none were dropped.

| Run | Seed | GPU | Test MCC [95% CI] | Accuracy | AUROC |
|---|---|---|---|---|---|
| tuned_v2_test (v2-spaced) | 3407 | NVIDIA A100-SXM4-40GB | 0.7139 [0.695, 0.731] | 0.8569 | 0.9339 |
| tuned_v2_test_s1 (v2-spaced) | 1 | NVIDIA A100-SXM4-40GB | 0.7127 [0.694, 0.730] | 0.8562 | 0.9351 |
| tuned_v2_test_s2 (v2-spaced) | 2 | NVIDIA A100-SXM4-40GB | 0.7055 [0.685, 0.723] | 0.8527 | 0.9338 |
| tuned_test (run1 (raw)) | 3407 | NVIDIA L4 | 0.6721 [0.652, 0.690] | 0.8356 | 0.9164 |
| tuned_test_s1 (run1 (raw)) | 1 | NVIDIA L4 | 0.6742 [0.654, 0.693] | 0.8368 | 0.9181 |
| tuned_test_s2 (run1 (raw)) | 2 | NVIDIA L4 | 0.6783 [0.658, 0.696] | 0.8390 | 0.9164 |

v2 MCC mean **0.7107**, sample SD 0.0045, range 0.7055 to 0.7139 (run1: mean 0.6749, SD 0.0031).

Pairwise prediction agreement between v2 seeds:

* tuned_v2_test vs tuned_v2_test_s1: 95.8%
* tuned_v2_test vs tuned_v2_test_s2: 95.4%
* tuned_v2_test_s1 vs tuned_v2_test_s2: 95.7%

Prediction agreement, v2 vs run1 with the same seed:

* tuned_v2_test vs tuned_test: 91.5%
* tuned_v2_test_s1 vs tuned_test_s1: 91.4%
* tuned_v2_test_s2 vs tuned_test_s2: 91.1%

Paired bootstrap of test MCC (v2 minus run1), 2000 stratified replicates, seed 3407, same rows:

| Comparison | v2 MCC | run1 MCC | delta [95% CI] | McNemar p |
|---|---|---|---|---|
| seed 3407: tuned_v2_test - tuned_test | 0.7139 | 0.6721 | +0.0418 [+0.0266, +0.0564] | 2.2e-08 |
| seed 1: tuned_v2_test_s1 - tuned_test_s1 | 0.7127 | 0.6742 | +0.0384 [+0.0236, +0.0530] | 4.1e-07 |
| seed 2: tuned_v2_test_s2 - tuned_test_s2 | 0.7055 | 0.6783 | +0.0273 [+0.0128, +0.0425] | 0.00048 |
| pooled: v2 mean - run1 mean | 0.7107 | 0.6749 | +0.0358 [+0.0243, +0.0479] | n/a |
| weakest v2 (tuned_v2_test_s2) - strongest run1 (tuned_test_s2) | 0.7055 | 0.6783 | +0.0273 [+0.0128, +0.0425] | n/a |

Three seeds: the SD is a rough indication of training variability, not a precise estimate. The paired bootstrap resamples test rows only (it does not capture training-seed variance except through the three seeds themselves). The GPU column shows where each run was trained (run1 on L4; v2 seed 3407 on A100), so v2 vs run1 is not hardware-matched.
