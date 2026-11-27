# Seed variability (frozen test split, tuned model)

3 training runs, same configuration, different seeds. All runs are listed; none were dropped.

| Run | Seed | Test MCC [95% CI] | Accuracy | AUROC |
|---|---|---|---|---|
| tuned_test | 3407 (primary) | 0.6721 [0.652, 0.690] | 0.8356 | 0.9164 |
| tuned_test_s1 | 1 | 0.6742 [0.654, 0.693] | 0.8368 | 0.9181 |
| tuned_test_s2 | 2 | 0.6783 [0.658, 0.696] | 0.8390 | 0.9164 |

MCC mean **0.6749**, sample SD 0.0031, range 0.6721 to 0.6783.

Pairwise prediction agreement:

* tuned_test vs tuned_test_s1: 94.4%
* tuned_test vs tuned_test_s2: 94.4%
* tuned_test_s1 vs tuned_test_s2: 94.9%

Few seeds: the SD is a rough indication of training variability, not a precise estimate.
