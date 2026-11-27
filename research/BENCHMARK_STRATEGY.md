# GeneLens-Qwen: Evaluation and Benchmark Protocol (Workstream D)

Date: 2026-11-26. Task: binary core-promoter classification, GUE `prom_core_all`, original train/dev/test splits (47,356 / 5,920 / 5,920 rows).
Systems: majority baseline, GC/motif heuristic, char n-gram logistic regression (LR), base Qwen, fine-tuned (FT) Qwen (score = P('1') from the two label-token logits), GGUF Qwen (Q4_K_M / Q5_K_M / Q6_K / Q8_0), optional DNABERT-2.

Legend for evidence status used throughout:
- **[V]** = I fetched and read the primary source in this session (URL given).
- **[M]** = cited from memory; the claim is standard but I did not open the source. Verify before it goes into a paper (see section 12).
- **[L]** = measured by me on the local data files in this kit (ad-hoc script, not part of the kit; section 4.6).
- **[D]** = design decision / recommendation of this protocol, not a literature fact.

---

## 0. Executive summary of decisions

1. **Primary metric: MCC on hard labels from argmax over the two label logits (equivalently score >= 0.5), on the untouched GUE test split.** Secondary: macro-F1 (this is what the GUE code computes), accuracy, sensitivity/specificity, AUROC, AUPRC (average precision), and for probabilistic claims only: Brier, ECE, reliability diagrams.
2. **Uncertainty: stratified (by label) paired nonparametric bootstrap, B = 10,000 (20,000 for the confirmatory family), percentile CIs, one shared saved index matrix for all systems.** Paired tests: exact McNemar (on correctness) + paired permutation/bootstrap for MCC difference + DeLong for AUROC. Bootstrap CIs capture test-sampling noise only; seed variance is reported separately.
3. **Multiplicity:** a pre-registered confirmatory family of 3 superiority hypotheses (Holm) + a fixed-sequence non-inferiority chain for the 4 quantization levels. Everything else is labelled exploratory.
4. **Calibration claims** only after post-hoc scaling fitted on a dev-only calibration split; the raw 2-logit softmax is "a model score / renormalised token probability", not a calibrated probability, until reliability diagrams and ECE/Brier on test say otherwise.
5. **Leakage:** measured, not assumed. On the local mirror I already see exact cross-split duplicates (42 train/test) and, more importantly, 1,768 of 5,920 test sequences (29.9%) sharing an exact 20-mer with a training sequence, 93% of those with a label-discordant training neighbour [L]. This is consistent with negatives being built from positives (section 4.1/4.6). The GUE original test remains the primary number; novelty-stratified and cleaned test results are mandatory secondary reports.
6. **Shortcut baseline is strong:** a one-feature GC-count threshold gets test MCC 0.410, AUROC 0.725 [L]. Any claim of "learned promoter biology" must be backed by the perturbation diagnostics in section 5.
7. **Quantization parity:** compare every GGUF level to the F16 GGUF (itself checked against the HF checkpoint). Non-inferiority on MCC with margin delta = max(0.01, seed SD of the FP reference), plus flip-rate and logit-agreement sanity thresholds. Run for every seed.
8. **Run discipline:** pre-registration file committed before first test access, test-set access only through one gated script, append-only run log, all seeds and failed runs reported, no best-seed selection.

---

## 1. Primary and secondary metrics, and GUE comparability

### 1.1 What GUE actually does [V]

- DNABERT-2 paper (arXiv 2306.15006, read via https://ar5iv.labs.arxiv.org/html/2306.15006): "we utilize F1-Score and Matthews Correlation Coefficient (MCC)", MCC for most tasks, F1 for the Covid variant task (Table 12). The paper gives no formulas.
- Code (https://raw.githubusercontent.com/MAGICS-LAB/DNABERT_2/main/finetune/train.py) [V]: predictions are `torch.argmax(logits, dim=-1)` (hard labels, no threshold tuning); metrics are `accuracy_score`, `f1_score(..., average="macro", zero_division=0)`, `matthews_corrcoef`, plus precision and recall (their averaging argument was not captured in my fetch; read the file before claiming equivalence). Defaults: `evaluation_strategy="steps"`, `eval_steps=100`, `load_best_model_at_end=True`, `seed=42`; `metric_for_best_model` is not set in the file, so Hugging Face falls back to eval loss (Trainer behaviour [M]; confirm on the pinned transformers version). The test set is evaluated once after training (`trainer.evaluate(eval_dataset=test_dataset)`).
- Paper protocol [V]: "We train each model using three different random seeds and report the average results"; "save the model that yields the smallest loss on the validation set, and report its evaluation results on the test set"; hyperparameters mostly fixed across datasets, not tuned per dataset. NB: the public script `finetune/scripts/run_dnabert2.sh` loops over a single seed (42) [V]; the paper's 3-seed average is therefore not what the script alone reproduces.
- `prom_core_*`: 70 bp, 2 classes; sizes per Table 12 (as extracted) tata 4904/613/613, notata 42452/5307/5307, all 47356/5920/5920 [V]. The local `prom_core_all` has exactly 47,356 / 5,920 / 5,920 rows, all length 70, alphabet {A,C,G,T} [L].
- Table 12 as extracted lists the same split sizes for core-promoter (70 bp) and 300 bp promoter detection. Unverified inference [D]: the 70 bp set may be a center crop of the same underlying records as the 300 bp set. Check by reading the official files.

### 1.2 Comparability rules

To call a number "GUE-comparable" ALL of the following must hold:

| Item | Rule |
|---|---|
| Data | Original train/dev/test. Verify our mirror against the official GUE release (row counts match Table 12; hash against the official zip linked from the DNABERT_2 README). Local mirror: `leannmlindsey/GUE` revision `240df51a...` (see `data/gue_prom_core_all/source_manifest.json`), sha256 train `74bfa02b...`, dev `1218d082...`, test `c8948bba...`. A community mirror is not the authoritative source. Also assert `dev.csv != test.csv` (the DNABERT_2 README permits dev=test for custom data [V]; ours differ [L]). |
| Decision rule | argmax of the two class logits (score >= 0.5). Thresholds tuned on dev are reported as a SEPARATE row. |
| MCC | `sklearn.metrics.matthews_corrcoef(y_true, y_pred)` [V: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.matthews_corrcoef.html]. Binary: MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)), range [-1, 1]. When the denominator is 0 (all predictions one class) sklearn returns 0.0 (the doc page does not state this; I recall the implementation does; add a unit test on the pinned version). |
| F1 | `f1_score(average="macro", zero_division=0)` as in GUE; additionally report positive-class binary F1, labelled as such. |
| Scale | Present MCC on [-1, 1]. If the GUE tables are scaled x100 (I believe they are, not verified), convert explicitly and state it. |
| Seeds | >= 3 seeds, mean reported (section 7). |
| Checkpoint rule | Lowest dev loss (GUE). Our own variant (dev-A/dev-B split, section 3.4) is allowed but must be reported as "GUE-style" vs "ours". |
| Published numbers | Quote DNABERT-2 published numbers only with the table/page cited; if we re-run DNABERT-2 ourselves, use the official script with 3+ seeds and report ours next to theirs. |

### 1.3 Metric definitions we report (all computed from the saved prediction file, never inside the training loop)

| Metric | Call | Notes |
|---|---|---|
| MCC (primary) | `matthews_corrcoef` | Chicco and Jurman 2020 (BMC Genomics, doi:10.1186/s12864-019-6413-7) [M] argue MCC is informative under imbalance; here classes are ~50/50 (train 49.9% positive, dev 50.3%, test 50.1% [L]), so MCC ~ 2*accuracy-1 when errors are symmetric. MCC is chosen for GUE comparability, not because of imbalance. |
| Accuracy, balanced accuracy | `accuracy_score`, `balanced_accuracy_score` | Near-identical here; report both. |
| Macro-F1 and positive-class F1 | `f1_score(average="macro")`, `f1_score(pos_label=1, average="binary")` | |
| Sensitivity (recall of 1), specificity (recall of 0), precision | from the confusion matrix | Always print the 2x2 confusion matrix. |
| AUROC | `roc_auc_score(y, score)` | Threshold-free; score = logit difference z = l1 - l0 (monotone in P('1')). Ties matter for quantized/constant scores. |
| AUPRC | `average_precision_score(y, score)` | Non-interpolated step sum AP = sum_n (R_n - R_{n-1}) P_n; sklearn explicitly says this differs from the trapezoid rule, which "can be too optimistic" [V: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html]. Chance level = prevalence (~0.50), so AUPRC adds little on balanced data; report but do not headline. |
| Brier, ECE, NLL | section 3 | Only for systems whose score is claimed to be a probability. |

Majority baseline: predicts the train majority class (label 0: 23,705 vs 23,651 positives, i.e. 47,356 - 23,651 = 23,705 negatives [L]); MCC = 0 by the convention above, AUROC 0.5 (constant score). Report it as the floor; its CI is degenerate.

---

## 2. Uncertainty and comparisons

Test n = 5,920 (2,968 positive, 2,952 negative [L]). All procedures below consume ONE saved file per run: `preds/{system}/{seed}.parquet` with columns `id, y, l0, l1` (raw logits; for non-LLM systems a score and the derived 0/1 label).

### 2.1 What the intervals mean

A bootstrap over test items estimates sampling noise of the test set for a FIXED trained model. It does not include training variance (seed, data order, LoRA init), nor hyperparameter-selection variance. Report two separate things: (a) test-sampling CI for each frozen run, (b) between-seed mean/SD/range (section 7). Bouthillier et al. 2021 (arXiv 2103.03098; abstract read [V]) show data sampling, initialisation and hyperparameter choice each contribute variance and recommend randomising more sources rather than fixing them; we cannot re-split GUE for the primary result but we do vary seeds.

### 2.2 Stratified paired bootstrap (CIs for MCC, F1, AUROC, AUPRC)

- Resample positives and negatives separately (keeps n_pos, n_neg fixed; stabilises class counts), with replacement.
- Draw the index matrix ONCE (`rng = np.random.default_rng(20261126)`), store it (int32), and reuse it for every system. That makes differences between systems paired for free.
- B = 10,000 for reporting CIs; B = 20,000 for the confirmatory family (Holm threshold alpha/3 = 0.0167 needs stable tails; Efron and Tibshirani 1993, "An Introduction to the Bootstrap" [M] suggest >= 1,000 for percentile intervals and more for tails).
- Interval: percentile (2.5th, 97.5th). Sensitivity check with BCa; `scipy.stats.bootstrap(..., paired=True, method='BCa')` exists (signature verified [V: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html]) but the page does not mention any stratification option, so the stratified loop below is our primary and scipy's is a cross-check. BCa issues a `DegenerateDataWarning` and may return NaN on degenerate distributions [V]; the majority baseline will do that, so report it as exactly [0, 0] without bootstrap.

```python
import numpy as np
from scipy.stats import rankdata

def make_strata_idx(y, B=10_000, seed=20261126):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    ip = rng.choice(pos, (B, len(pos)), replace=True).astype(np.int32)
    ineg = rng.choice(neg, (B, len(neg)), replace=True).astype(np.int32)
    return ip, ineg                      # save both; positives are the first n_pos columns

def mcc_f1_boot(yhat, ip, ineg, chunk=1000):
    npos, nneg = ip.shape[1], ineg.shape[1]
    out_mcc, out_f1m = [], []
    for s in range(0, ip.shape[0], chunk):
        tp = yhat[ip[s:s+chunk]].sum(1).astype(np.float64); fn = npos - tp
        fp = yhat[ineg[s:s+chunk]].sum(1).astype(np.float64); tn = nneg - fp
        den = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        out_mcc.append(np.where(den > 0, (tp*tn - fp*fn) / np.where(den > 0, den, 1), 0.0))
        f1p = 2*tp / np.maximum(2*tp+fp+fn, 1)
        f1n = 2*tn / np.maximum(2*tn+fn+fp, 1)
        out_f1m.append((f1p + f1n) / 2)   # macro-F1 as in GUE
    return np.concatenate(out_mcc), np.concatenate(out_f1m)

def auroc_boot(score, ip, ineg, chunk=500):
    n1, n0 = ip.shape[1], ineg.shape[1]; out = []
    for s in range(0, ip.shape[0], chunk):
        idx = np.concatenate([ip[s:s+chunk], ineg[s:s+chunk]], 1)
        r = rankdata(score[idx], axis=1)            # average ranks, handles ties
        out.append((r[:, :n1].sum(1) - n1*(n1+1)/2) / (n1*n0))
    return np.concatenate(out)

ci = lambda b: np.percentile(b, [2.5, 97.5])
```

AUPRC bootstrap: loop `average_precision_score(y[idx], score[idx])` over B (about 10^4 x a few ms); acceptable. Use the same index matrix.

Planning rule of thumb (approximation, assumes balanced classes and symmetric errors so MCC ~ 2*acc-1) [D]: SE(delta accuracy) ~ sqrt(d)/n where d = number of discordant items; SE(delta MCC) ~ 2*sqrt(d)/n; 95% half-width ~ 1.96 x that:

| discordant fraction d/n | d | SE(dMCC) | 95% half-width |
|---|---|---|---|
| 1% | 59 | 0.0026 | +/-0.005 |
| 3% | 178 | 0.0045 | +/-0.009 |
| 10% | 592 | 0.0083 | +/-0.016 |
| 20% | 1,184 | 0.0116 | +/-0.023 |

Consequence: two substantially different models (d ~ 20%) cannot be separated on this test set unless their MCC differs by more than ~0.02-0.025; quantization-level differences (d ~ 1-3%) are resolvable at ~0.005-0.01.

### 2.3 Paired comparisons

Define for models A and B on the same items: a = both correct, b = A correct and B wrong, c = A wrong and B correct, d = both wrong.

1. **Exact McNemar (accuracy / error-rate difference, on correctness, not on predicted label).** H0: b and c come from Binomial(b + c, 0.5).
   ```python
   from scipy.stats import binomtest
   p = binomtest(b, b + c, 0.5, alternative="two-sided").pvalue      # exact, scipy [V]
   # or statsmodels.stats.contingency_tables.mcnemar([[a, b], [c, d]], exact=True)  [V]
   ```
   statsmodels: `mcnemar(table, exact=True, correction=True)`; exact=True uses the binomial and the statistic is min(b, c); `correction` only matters for the chi-square branch [V: https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html]. The scipy page does not explain how the two-sided p-value is formed; for p = 0.5 the binomial is symmetric so it equals min(1, 2*P(X <= min(b, c))). Caveats: (i) tests accuracy, not MCC; (ii) conditional on the trained models, so it ignores training variance (Dietterich 1998, Neural Computation 10(7):1895, doi:10.1162/089976698300017197 [M] found McNemar to have acceptable Type I error and recommends it when only one train/test run is affordable, while warning it does not measure training variability); (iii) if b + c < ~25 report the exact p only and no strong claims. Also run McNemar separately within positives and within negatives (sensitivity and specificity differences).
2. **Paired bootstrap of delta-MCC (primary for MCC claims).** For the same B index draws compute `mcc_A - mcc_B`; report the percentile 95% CI of the difference and the point estimate on the full test set. "Significant" = CI excludes 0. Do not quote a p-value from the bootstrap alone.
3. **Paired permutation (swap) test for delta-MCC (gives a valid p-value).** Under H0 (A and B exchangeable) the two predictions on each item can be swapped; only discordant items matter. Draw 100,000 random swap vectors over the discordant items, recompute delta-MCC, p = (1 + #{|delta*| >= |delta_obs|}) / (1 + 100,000).
4. **DeLong test for correlated AUROCs** (DeLong, DeLong and Clarke-Pearson 1988, Biometrics 44:837 [M]; fast O(n log n) midrank version by Sun and Xu 2014, IEEE Signal Process. Lett. 21(11):1389 [M]). Structural components V10_i (per positive) and V01_j (per negative); S = S10/m + S01/n (m positives, n negatives); z = (AUC_A - AUC_B)/sqrt(S_AA + S_BB - 2 S_AB); p = 2*(1 - Phi(|z|)). scipy has no DeLong; use this implementation and validate it once against R `pROC::roc.test(method="delong")` and against the paired bootstrap on the dev set.
   ```python
   from scipy.stats import norm
   def delong_paired(y, sA, sB):
       o = np.argsort(-y, kind="stable"); y = y[o]
       S = np.vstack([sA, sB])[:, o]; m = int(y.sum()); n = len(y) - m
       tx = np.array([rankdata(s[:m]) for s in S]); ty = np.array([rankdata(s[m:]) for s in S])
       tz = np.array([rankdata(s) for s in S])
       auc = tz[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
       v01 = (tz[:, :m] - tx) / n; v10 = 1 - (tz[:, m:] - ty) / m
       cov = np.cov(v01) / m + np.cov(v10) / n
       var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
       z = (auc[0] - auc[1]) / np.sqrt(var)
       return auc, z, 2 * norm.sf(abs(z))
   ```
   Caveats: the variance estimate degenerates as AUC -> 1 or with heavy score ties (majority baseline, coarse quantized scores): use the paired bootstrap of delta-AUROC there. Asymptotic normal approximation; n = 5,920 is ample.
5. **AUPRC differences**: paired bootstrap only (no standard analytic test; Boyd, Eng and Page 2013 (ECML-PKDD) [M] discuss AUPRC point estimates and intervals).

Do NOT compare CI overlap ("CIs overlap so no difference"); with shared test items the paired-difference CI is much tighter.

### 2.4 Multiple comparisons

Pre-register the following in the freeze manifest (section 7.1) before touching test:

- **Family F1 (confirmatory superiority, MCC, Holm-Bonferroni (Holm 1979, Scand. J. Stat. 6:65 [M]) at family-wise alpha = 0.05):**
  - H1: FT-Qwen vs the best non-LLM baseline chosen ON DEV among {GC/motif heuristic, char n-gram LR} (and DNABERT-2 if run).
  - H2: FT-Qwen vs base Qwen.
  - H3: FT-Qwen vs the char n-gram LR specifically (kept explicit so it is not hidden by the "best of" choice).
  - Decision: pooled-over-seeds delta-MCC CI (all seeds evaluated on the same bootstrap draws; compute mean-over-seeds MCC per draw) excludes 0 after Holm adjustment, AND the worst seed's delta-MCC is > 0. Holm-adjusted p-values come from the permutation test (item 3).
- **Family F2 (quantization non-inferiority):** fixed-sequence testing (Wiens 2003, Pharm. Stat. 2:211 [M]) in the a-priori order Q8_0, Q6_K, Q5_K_M, Q4_K_M, each at one-sided alpha = 0.025 (= lower bound of the two-sided 95% CI), stop at the first failure; all later levels are reported descriptively. No alpha penalty is paid because the order is fixed before data.
- **Everything else** (per-motif diagnostics, subgroup analyses, secondary metrics, DNABERT-2 vs others, AUROC/AUPRC/F1 comparisons) is EXPLORATORY: report effect sizes and unadjusted CIs, state "exploratory", and where p-values are shown use Benjamini-Hochberg FDR (1995, JRSS-B 57:289 [M]) over the exploratory set of that table.
- Demsar 2006 (JMLR 7:1) [M] covers multi-dataset comparisons; irrelevant here with a single dataset, which is why we avoid Friedman/Nemenyi.

---

## 3. Calibration

### 3.1 Is the 2-logit softmax a probability?

- Mathematically, p = softmax([l0, l1])[1] = sigmoid(z), z = l1 - l0, is a valid distribution over {'0','1'}: the model's next-token distribution renormalised on the two label tokens. Its argmax equals the GUE decision rule.
- "Valid distribution" is not "calibrated probability". Calibration is an empirical property tested on held-out data. Guo et al. 2017 (arXiv 1706.04599 [V abstract]) report modern networks are poorly calibrated and that temperature scaling, "a single-parameter variant of Platt Scaling", is often effective.
- FT-Qwen: trained with cross-entropy (ideally restricted to the two label tokens) so the score is a plausible probability, but it must still be verified. If the SFT loss was over the full vocabulary, log the captured mass P_mass = (e^{l0} + e^{l1}) / sum_v e^{l_v} per example; P_mass < ~0.99 on many items signals format/prompt problems and weakens the probability reading.
- Base Qwen (zero/few-shot): the two-token score is NOT a calibrated probability. LLM label-token probabilities are biased toward certain answers depending on prompt, examples and order (Zhao et al. 2021, "Calibrate Before Use", arXiv 2102.09690 [V abstract]). Expect hard-label MCC near 0 at threshold 0.5 and a better AUROC (hypothesis, to be measured). Report base Qwen at (a) threshold 0.5 (GUE-style) and (b) dev-tuned threshold; AUROC is unaffected by the threshold.
- Quantized models: logits shift slightly; do not recalibrate for parity tests (section 6); report calibration drift as a separate result.
- Wording rule: call the raw value `score` or `P_model(1)`; use "probability" / "calibrated" only for post-hoc-scaled scores that pass the checks in 3.3, on test, with CIs.

### 3.2 When ECE and Brier are valid / informative

- Only for probabilistic claims, on a held-out set (test), after any scaling is fitted on a different set.
- Brier = mean (y - p)^2. For binary labels sklearn's `brier_score_loss` returns this (range [0, 1]; the documented [0, 2] multiclass formula is halved for binary under `scale_by_half="auto"` in recent versions) [V: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html]. Pin the sklearn version or compute `np.mean((y - p)**2)` yourself. Reference: constant p = 0.5 gives 0.25. Brier mixes calibration with discrimination and "a lower Brier loss ... does not necessarily mean a better calibrated model" [V: https://scikit-learn.org/stable/modules/calibration.html]; pair it with a reliability diagram. Report NLL (log loss) too.
- ECE is binning-dependent and biased; sklearn's calibration page does not define ECE [V]. Nixon et al. 2019 (arXiv 1904.01685 [V abstract]) say ECE "has numerous flaws", rankings change with the number of bins, and recommend adaptive (equal-mass) binning, class-conditional evaluation and the L2 norm. Kumar, Liang and Ma 2019 (arXiv 1909.10155 [V abstract]) show scaling methods are "less calibrated than reported" under plug-in estimators. Our protocol [D]:
  - Primary: top-label ECE with 15 equal-mass bins (about 395 test items per bin) + the same with 15 equal-width bins (Guo-style, for comparability; the 15-bin convention is from my memory of Guo et al., not confirmed in the abstract) + the L2 variant; print the bin count. Bootstrap CIs on ECE using the stratified draws. Treat ECE differences smaller than the bootstrap half-width as noise.
  - Do not compute ECE on dev data that was used to fit the scaler.
  - ECE/Brier are not comparable across models at different accuracy without the reliability diagram and a discrimination metric alongside.
- Heuristic / LR baselines: LR (log-loss trained) yields probabilities evaluated the same way; the GC/motif rule and majority baseline do not (report only if the heuristic emits a score).

### 3.3 Post-hoc scaling (dev only)

- Fit on the calibration split (dev-B, see 3.4); the TEST set is never touched.
- **Temperature scaling:** p = sigmoid(z / T), T > 0, minimise NLL on dev-B:
  ```python
  from scipy.optimize import minimize_scalar
  sig = lambda x: 1 / (1 + np.exp(-x))
  nll = lambda logT: -np.mean(y*np.log(sig(z/np.exp(logT))+1e-12) + (1-y)*np.log(1-sig(z/np.exp(logT))+1e-12))
  T = np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x)
  ```
  Preserves the argmax at 0.5 (hard-label MCC unchanged) and AUROC; one parameter, safe with ~3k points. sklearn's page states T "does not alter the accuracy" of the calibrating estimator [V].
- **Platt scaling:** p = sigmoid(a*z + b), `LogisticRegression(penalty=None)` on the single feature z. With b != 0 the 0.5 cut moves, so hard-label MCC changes; report MCC both at the original rule and at the Platt rule. sklearn: sigmoid is "most effective for small sample sizes or when the un-calibrated model is under-confident", is monotone (keeps ranking/AUC), and calibration data should be disjoint from classifier-fitting data [V]. Isotonic is OK above ~1,000 samples but can overfit and creates ties (breaks AUROC strictness): sensitivity analysis only.
- Choice rule [D]: Platt only if it lowers dev-B NLL by more than 2 SE of the paired per-item NLL difference; else temperature.
- Reporting: raw vs scaled ECE/Brier/NLL on test; reliability diagram before/after; fitted T (or a, b) per seed. Scaling parameters are frozen artefacts in the manifest.

### 3.4 The dev-split problem

GUE selects the checkpoint by dev loss [V], so dev is slightly optimistic for that model afterwards. [D] Recommended own protocol: deterministic stratified 50/50 split of dev: dev-A (2,960; checkpoint/early stopping, hyperparameters, prompt choice) and dev-B (2,960; threshold and calibration fitting only; never used to choose among configurations). Store the split by `id` hash. One extra "pure GUE" run (selection on the full dev) can be reported as a sensitivity check.

---

## 4. Leakage controls

### 4.1 What the sources say

- The DNABERT-2 paper does not discuss deduplication within GUE or against pretraining data [V]. Its negatives for promoter detection are described as "equal-sized randomly selected sequences outside of promoter regions" with TATA-set negatives containing a TATA motif [V, via extractor summary]; it also states dataset selection was partly based on baseline results [V].
- The 300 bp promoter sets originate from DeePromoter (Oubounyt et al. 2019, Front. Genet., https://www.frontiersin.org/journals/genetics/articles/10.3389/fgene.2019.00286/full) [V]: sequences are from EPDnew, -249..+50 around the TSS; "Each positive sequence generates one negative sequence"; the positive is divided into 20 subsequences, 12 are picked randomly and substituted randomly, 8 are kept in place, so TATA-box and TSS motifs are shared between positive and negative sets. The paper says nothing about whether negatives were generated before or after the data split [V].
- Hypothesis H-DERIV [D]: GUE `prom_core_*` negatives are derived from positives this way (center-cropped to 70 bp). If true: (i) every negative has a "parent" positive sharing ~40% of positions in contiguous runs; (ii) if parent and child land in different splits that is label-discordant cross-split near-duplication; (iii) negatives have a distinct composition (substituted segments are random: less GC/CpG-rich than real core promoters). I could not confirm GUE's exact generation procedure (the GUE text and DeePromoter's differ in wording); section 4.6 shows local evidence consistent with H-DERIV.

### 4.2 Exact and reverse-complement duplicates

```python
comp = str.maketrans("ACGT", "TGCA")
rc = lambda s: s.translate(comp)[::-1]
canon = lambda s: min(s, rc(s))
```
Normalise first (strip, uppercase, assert alphabet ACGT; count Ns). Compute: within-split duplicate groups; train-dev, train-test, dev-test overlaps for exact `s` and for `canon(s)` (reverse-complement-aware); label conflicts (same canonical sequence, different labels) within and across splits. Report counts and the fraction of each split affected. Primary decision: do NOT remove anything from the official train/test for the primary result; produce `test_clean_exact` (test minus any exact/RC match in train or dev) as a secondary result and the delta MCC between full and clean.

### 4.3 Near-duplicates (70 bp)

Brute force is feasible for this size: 5,920 x 47,356 = 280M test-train pairs (plus dev-train 280M, dev-test 35M) [D estimate; benchmark first]. Use:
- **Edit distance** (indels allowed) with a cutoff, both strands: e.g. `rapidfuzz.process.cdist(..., scorer=Levenshtein.distance, score_cutoff=14, workers=-1)` on the 70-mer and on its reverse complement [M: library API; benchmark on 100 queries before the full run]. Report counts at distance <= 0, 2, 5, 7 (>= 90% identity), 14 (>= 80%). Hamming distance as the substitution-only special case.
- **Pigeonhole seeding** as an exact-recall accelerator: if edit distance <= d, then splitting a sequence into d+1 segments leaves at least one segment matching exactly; index all train segments (for d = 7: 8 segments of 8-9 bp) and verify candidates with exact edit distance. Cap postings of low-complexity seeds.
- **k-mer Jaccard / MinHash** (Broder 1997, "On the resemblance and containment of documents" [M]) as an independent cross-check, not the sole filter. Worked values for 70 bp, k = 8 (63 k-mers): one substitution gives Jaccard = 55/71 = 0.775; two well-separated substitutions 47/79 = 0.595; so a Jaccard threshold of ~0.5 corresponds to only ~2-3 substitutions, far stricter than 90% identity. With k = 6 (65 k-mers) one substitution gives 59/71 = 0.83. Validate recall of any MinHash-LSH setting (e.g. `datasketch`, 128 permutations) against the brute-force result on a 500-query sample.
- **Shift / partial-overlap duplicates:** nearby TSSs of one promoter give windows that are shifted copies; a shift of s bp costs 2s edits, so edit distance misses them. Also compute the longest shared exact substring (both strands) per test-train pair, and flag >= 20 bp and >= 35 bp (half the window). Local result for >= 20 bp in section 4.6.
- **Cross-label near-duplicates:** for every item list its nearest neighbours in each other split with their labels. Under H-DERIV these are positive/negative parent-child pairs.

### 4.4 Using the results

Define the "novelty" of each test item = max identity (1 - normalised edit distance, both strands) to any train item, plus longest shared substring. Report, for every system: (a) full test (primary), (b) test restricted to items with no exact/RC match, (c) stratified by novelty bins (e.g. <60%, 60-70%, 70-80%, 80-90%, >=90% identity), (d) accuracy and MCC on items WITH a label-discordant near neighbour vs without. A model that memorises train sequences will look best on high-similarity concordant items and worst on discordant ones; a model exploiting parent-child structure will behave differently again. Report all groups' bootstrap CIs.

### 4.5 Grouped holdout feasibility for 70 bp windows

- A group-aware re-split is computationally easy: connect items with edit distance <= 7 (or sharing >= 20 bp, both strands), take connected components (union-find), then `sklearn.model_selection.StratifiedGroupKFold` on components. Check the component-size distribution first: under H-DERIV parent and child merge into one group (what we want); if one giant component holds > 5% of the data, tighten the threshold and state it.
- This yields a SECONDARY, non-GUE-comparable benchmark ("GUE-grouped"): retrain the key systems (LR, FT-Qwen) with the same seeds. The primary table stays on the original split.
- Chromosome/locus holdout (the standard strong guard against positional leakage) is NOT feasible directly: the CSVs hold only `sequence,label`, no coordinates. It would require re-mapping positives to the genome (assembly not stated in the sources I read) and substitution-built negatives will not map. Out of scope; say so in the limitations.
- LLM pretraining contamination: Qwen's pretraining data are not documented well enough to rule out exposure; unverifiable, so state it as a limitation.

### 4.6 Local audit of the kit's data mirror [L]

Ad-hoc script (not in the kit), run 2026-11-26 on `data/gue_prom_core_all/`:

| Check | Result |
|---|---|
| Rows (train/dev/test) | 47,356 / 5,920 / 5,920; all length 70; alphabet ACGT only |
| Positives (train/dev/test) | 23,651 / 2,979 / 2,968 (49.9% / 50.3% / 50.1%) |
| Within-split duplicated sequences | train 146, dev 6, test 4 |
| Exact cross-split overlap | train-dev 54, train-test 42, dev-test 8 |
| Reverse-complement-aware overlap | identical to exact counts (no RC-only duplicates) |
| Canonical sequences with conflicting labels (all splits pooled) | 64 |
| Test items sharing an exact 20-mer (either strand) with any train item | 1,768 / 5,920 (29.9%) |
| ... of which have a train neighbour with the opposite label | 1,646 (93% of those; 27.8% of test) |
| Mean GC content by label (train) | negatives 0.542, positives 0.629 |
| GC-count-only AUROC (test / dev) | 0.725 / 0.716 |
| GC-count threshold tuned on dev (>= 46 G/C of 70): MCC dev / test | 0.397 / 0.410 |

Reading: 20-mer sharing is far above what random 70-mers would give (4^20 is ~10^12) but low-complexity repeats can inflate it; the full pipeline must confirm with edit distance and exclude repeats. The concentration on label-discordant neighbours is the signature predicted by H-DERIV, but it is only consistent with it, not proof. Consequences: (1) a memorising model is penalised on these items, a "contrastive" model may gain; (2) the near-duplicate analysis in 4.4 is mandatory in the paper; (3) the GC-only baseline sets a floor that every "learned biology" claim must clear by more than the CI.

---

## 5. Shortcut diagnostics

All diagnostics use the frozen models on dev (development) and then once on test (reporting). Perturbation experiments on the quantized models are optional; run them on FP FT-Qwen and the best baseline.

### 5.1 Composition-only baselines (train on train, tune on dev, report on test with CIs)

| Baseline | Features | Purpose |
|---|---|---|
| GC-only | GC count (threshold; and 1-feature logistic) | measured: test MCC 0.410, AUROC 0.725 [L] |
| GC + CpG o/e | GC fraction, CpG observed/expected | core promoters are expected to be CpG-rich (hypothesis, test it) |
| Mono/di-nucleotide LR | 4 + 16 frequencies, no positional info | composition ceiling |
| Position-specific base LR | one-hot 70x4 | how far positional composition alone goes |
| Length | constant 70 (all rows) | length is NOT a usable cue in this dataset [L]; re-verify on any new subset and check N content |

Interpretation rule [D]: the gap (FT-Qwen MCC - best composition baseline MCC) with a paired-bootstrap CI is the evidence of added signal. Also report model accuracy within bins of GC count (e.g. 8 equal-mass bins): a model accurate only where GC separates the classes is a GC detector.

### 5.2 Motif perturbation (sufficiency and necessity)

Do not hard-code coordinates: first verify the TSS-relative index convention of the window. The core window is "-34..+35" around the TSS in the paper's wording [V, extractor summary]; there is no position 0 in TSS-relative numbering, so the exact index must be checked by scanning positives with PWMs and plotting motif-position histograms.

Expected locations from the core-promoter literature (Juven-Gershon and Kadonaga 2010, Dev. Biol.; Haberle and Stark 2018, Nat. Rev. Mol. Cell Biol.) [M, to be verified]: TATA box ~ -31/-30 to -24 (consensus TATAWAWR), initiator Inr (YYANWYY) around the TSS (-2..+4), BRE just upstream of the TATA, DPE around +28..+32 (RGWYV). The CAAT box (~ -75..-60) and GC boxes (GGGCGG/CCGCCC, mostly -110..-40) lie largely OUTSIDE a -34..+35 window, so they act as negative controls: perturbing them should barely change a correct model, and a large effect would be a shortcut flag.

Protocol (per motif M in {TATA, Inr, DPE, BRE, GC box, CAAT}):
1. Detect occurrences with a PWM/regex (fix thresholds on train only; list matrices used with version).
2. **Necessity (ablation):** in positives containing M, replace the occurrence by (a) a GC-matched random sequence of the same length, (b) a dinucleotide-preserving shuffle of the window (Altschul and Erickson 1985 algorithm [M], or `ushuffle`), 10 random draws each. Measure delta-score (logit difference), P(flip to 0), and delta-MCC on the affected subset.
3. **Random control:** perturb the same number of nucleotides at random non-motif positions with the same GC-matched replacement. Motif-specific effect = effect(M) - effect(random control), with paired bootstrap CI over items (and draws).
4. **Sufficiency (insertion):** insert the consensus M at its canonical position into negatives lacking M (GC-matched flanks), measure P(flip to 1) against a control inserting a scrambled motif.
5. Expectation [D]: a model using promoter logic shows large TATA/Inr effects on positives containing them and small CAAT effects; a composition shortcut shows small motif-specific effects but large effects from GC-altering perturbations, and "dinucleotide-shuffled positives still predicted 1".

### 5.3 Reverse-complement protocol

- Orientation matters biologically (windows are oriented 5'->3' on the sense strand), so RC invariance is NOT an expected property of a good promoter classifier; do not treat RC sensitivity as a defect.
- Use RC for: (a) leakage (section 4); (b) a diagnostic: score(RC(x)) vs score(x). GC content is strand-symmetric, so a composition-driven model gives high agreement (hard-label agreement, Spearman of z) while an oriented-motif model scores RC(positives) lower than positives. Report mean z for RC(positives), agreement rate, and an exploratory "strand-specificity" AUROC treating RC(positives) as negatives, labelled as exploratory (the true label of an RC window is undefined).
- Never evaluate on an RC-augmented test for the primary result; RC augmentation during training is allowed but must be declared per system (affects comparability to GUE).

### 5.4 Single-nucleotide perturbation

1. **In-silico saturation mutagenesis (SSM):** for a fixed random subset (e.g. 500 per class, drawn once with a seed and stored), generate all 70 x 3 = 210 single-substitution variants; record delta z per variant. Outputs: mean |delta z| per position (saliency profile), mean signed delta z per position and alternative base. Cost: 500 x 2 x 210 = 210,000 forward passes per model; use the HF model once, quantized models optionally on a smaller subset.
2. **Robustness curve:** k random substitutions (k = 1, 2, 3, 5, 10), 5 draws per item; report the hard-label flip rate and delta z vs k. Always include a GC-preserving variant (substitute within {A,T} or within {C,G}) to separate GC from sequence.
3. **Localisation check:** overlay the saliency profile on motif positions (5.2). High saliency in TATA/Inr/TSS-proximal regions supports promoter logic; flat or edge-dominated profiles, or saliency tracking local GC, flag shortcuts.
4. Statistics: per-position CIs by bootstrap over items; do not claim positional peaks without CIs. All of 5.2-5.4 are exploratory (section 2.4); no p-value hunting.

---

## 6. Quantization parity protocol (GGUF)

### 6.1 Setup

- Reference chain [D]: HF checkpoint (bf16/fp32) -> merged -> GGUF F16 (conversion check) -> {Q8_0, Q6_K, Q5_K_M, Q4_K_M}. The parity reference for quantization is the F16 GGUF; additionally report HF-vs-F16-GGUF as a "conversion parity" row (differences there are conversion/kernel noise, not quantization).
- Same prompt string, same tokenizer; assert token-id equality between HF and llama.cpp for ALL 5,920 test + 5,920 dev prompts before any parity claim (BOS/EOS handling and BPE differences are common failure points). Same two label token ids. Read raw logits at the answer position (float32), compute z = l1 - l0. Log: llama.cpp commit/build, backend (CPU/CUDA), threads, batch size, GGUF sha256, quantization command. Run each GGUF twice to check determinism (report max |z| difference between runs).
- Run for every fine-tuning seed (4 quant levels x S seeds x 5,920 short prompts is cheap) and report seed-wise and pooled results.
- Do NOT recalibrate or retune thresholds on the quantized model for the parity test; use the decision rule frozen from the FP reference.

### 6.2 Metrics (quantized q vs reference r on the same test items)

| Metric | Definition / call | Notes |
|---|---|---|
| Hard-label agreement | mean(yhat_q == yhat_r); CI via `scipy.stats.binomtest(k, n).proportion_ci(method="exact")` [V] | flip rate = 1 - agreement |
| Flip decomposition | counts of correct->wrong (harmful) and wrong->correct (helpful) | Dutta et al. 2024, "Accuracy is Not All You Need" (arXiv 2407.09141 [V abstract]): matching accuracy can hide many answer flips; they propose KL divergence and flips as additional metrics. |
| Score agreement | Pearson and Spearman of z_q vs z_r; mean/max absolute difference of z; Bland-Altman limits of agreement | Also regress z_q on z_r (slope, intercept) |
| Distribution divergence | mean KL(Bernoulli(p_r) \|\| Bernoulli(p_q)) over items; optionally mean KL over the full-vocab next-token distribution if logged | analogous to llama.cpp's `--kl-divergence` mode (KL divergence, "same top p", delta p, RMS) [V: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/perplexity/README.md]; that tool works on text perplexity runs with saved base logits, so use it only as an optional extra check; our binary KL is computed from our own logits |
| delta-MCC (primary) | MCC_q - MCC_r, paired stratified bootstrap CI (shared draws) | |
| delta-AUROC | DeLong (or paired bootstrap) | |
| delta-ECE, delta-Brier | on raw scores, bootstrap CI | descriptive |
| McNemar exact | on correctness | descriptive; conventional |
| Size/latency | file size, tokens/s, RAM | for the Pareto plot |

### 6.3 Tolerance and decision rule [D]

Rationale: with discordant (flip) rate f the SE of delta-MCC is about 2*sqrt(f/n) (table in 2.2): f = 1% gives a 95% half-width ~0.005; f = 3% gives ~0.009. A margin below ~0.005 is therefore unresolvable on 5,920 items, and a margin much above the between-seed SD would let quantization hide inside accepted run-to-run noise.

- **Non-inferiority margin** delta = max(0.01, SD of FP-reference MCC over seeds). Level q PASSES if the lower 95% bound of paired-bootstrap delta-MCC (q - r) > -delta (pooled over seeds as in F2, 2.4), AND
- **Agreement sanity:** upper 95% bound of the flip rate <= 2% (<= 5% for Q4_K_M, which may be reported as "pass with caveat"), AND
- **Score fidelity sanity:** Spearman(z_q, z_r) >= 0.99 and delta-AUROC lower bound > -0.005.
- Report the two-sided equivalence version (both bounds within +/-delta) for completeness.
- Reference scale: also report |MCC(seed i) - MCC(seed j)| for the FP model; if quantization changes are of the same order as seed-to-seed changes, state that quantization cost is indistinguishable from retraining noise.
- Expectation (not a result): Q8_0 and Q6_K near-lossless; Q4_K_M most at risk. The fixed-sequence chain handles the multiplicity.
- Also show the flip rate as a function of |z_r|: flips concentrated at small |z_r| are benign.

---

## 7. Run protocol, seeds, logging, anti-cherry-picking

### 7.1 Stages and access control

1. **Dev-only phase:** all model development, prompt design (base Qwen), hyperparameters, threshold and calibration fitting, and validation of bootstrap/DeLong code use dev (dev-A / dev-B). Test files live outside the working data path, readable only by `scripts/evaluate_test.py`.
2. **Freeze:** write `freeze_manifest.json` and tag the git commit (`freeze-YYYYMMDD`). Contents: git SHA (clean tree required), sha256 of train/dev/test CSVs, dev-A/dev-B split ids hash, prompt templates and label-token ids, chosen hyperparameters and their search space with the NUMBER of configurations tried (Dodge et al. 2019, arXiv 1909.03004 [V abstract]: report dev performance as a function of the search budget), checkpoint rule, decision rule and thresholds, scaling parameters, bootstrap seed and B, family F1/F2 definitions, margin delta, software versions (`pip freeze` hash), model revisions (HF commit SHAs), GGUF hashes, llama.cpp commit.
3. **Test evaluation:** `evaluate_test.py` refuses to run unless the manifest hash matches the tag; it writes predictions once to an append-only location and appends a line to `test_access_log.jsonl`. No reruns "to fix a bug" without a logged deviation record; if a bug fix is applied after seeing test results, report both pre- and post-fix numbers.
4. **Analysis:** all tables/plots are generated from stored prediction files by one script (`make_report.py`); no numbers typed by hand; the report embeds the manifest hash.

### 7.2 Seeds

- GUE: three seeds, mean reported [V]. Our minimum is 3; recommended 5 for FT-Qwen (seeds 42-46 fixed in advance; 42 matches the public script [V]), 3 for DNABERT-2 via the official script; seeds control LoRA/head init, data order and dropout. Non-trainable baselines (majority, heuristic) have no seeds; LR is deterministic given solver settings (record solver and `random_state`).
- Always report: per-seed MCC (dots), mean, sample SD (ddof = 1), min-max. With 3 seeds a t-interval is very wide (t_0.975,2 = 4.30), so show the range, not a "95% CI over seeds". With 5 seeds (t_0.975,4 = 2.78) a t-interval can be shown, labelled clearly.
- Headline per system = mean over seeds of test MCC at the frozen decision rule, with: the test-sampling CI computed on the seed-averaged MCC per bootstrap draw (reflects test noise given the trained seeds) and the between-seed SD alongside. A separate, clearly labelled row for a "logit-averaged seed ensemble" is allowed; never use it in place of the mean.
- Never select "the best seed", "the best checkpoint by test", or "the best prompt by test". The run used for qualitative analysis (saliency etc.) is the seed with the MEDIAN dev MCC, fixed before looking at test.
- Determinism: set `torch.manual_seed`, `numpy`, `random`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)` where supported; residual GPU nondeterminism is expected, so the seed is a variance source, not an exact replay guarantee. Record whether it was enabled.
- Base Qwen: report the distribution over K pre-registered prompts (min/median/max on dev, and the frozen prompt on test); few-shot examples drawn from train with a fixed seed; the headline prompt is chosen on dev-A only; all K prompts' test results go in an appendix after the freeze.

### 7.3 Logging every run

Append-only `runs/registry.jsonl`, one record per run attempt (including crashed, diverged and abandoned runs, which count in "n attempted / n reported"):

```json
{"run_id": "...", "ts": "2026-11-26T00:00:00Z", "system": "ft_qwen", "seed": 42, "git_sha": "...", "git_dirty": false,
 "config_hash": "...", "data_sha256": {"train": "...", "dev": "...", "test": "..."},
 "model_id": "...", "model_revision": "<hf sha>", "tokenizer_hash": "...", "prompt_hash": "...",
 "peft": {"r": 0, "alpha": 0, "targets": []}, "lr": 0, "epochs": 0, "batch": 0, "label_token_ids": [0, 0],
 "ckpt_rule": "min_dev_loss", "ckpt_step": 0, "dev": {"mcc": 0, "auroc": 0, "loss": 0},
 "test_accessed": false, "preds_path": "...", "gguf_sha256": null, "llama_cpp_commit": null,
 "hardware": "...", "libs_hash": "...", "status": "ok|failed|abandoned", "notes": ""}
```
Test metrics appear only in records written by `evaluate_test.py`. Keep training logs (loss curves, eval-step metrics) in a tracker of choice (Trackio/W&B/MLflow) linked by `run_id`.

### 7.4 Anti-cherry-picking checklist

- Primary metric, decision rule, comparison family, margins, seeds, and bootstrap configuration fixed before test access.
- All seeds and all attempted configurations reported; hyperparameter search budget disclosed (Dodge et al. [V]).
- Test never used for: checkpoint choice, threshold, prompt choice, calibration, early stopping, filtering of items.
- Any item removal (cleaned test) is a secondary analysis defined in the manifest; it never replaces the primary number.
- Deviations from the manifest are listed in the report's "Deviations" table.
- Exploratory analyses are labelled; unadjusted p-values are not described as significant.
- Report negative results (e.g. FT-Qwen not significantly above char n-gram LR) with the same prominence.

---

## 8. Required plots

All plots show test-set results from stored predictions, with 95% bootstrap bands/whiskers where stated; one colour per system, consistent across figures; light and dark safe.

1. **Headline forest plot:** MCC (and macro-F1, AUROC, AUPRC in small multiples) per system with test-sampling 95% CI; per-seed dots overlaid; reference lines at majority (0) and GC-only (0.41 [L]).
2. **ROC and PR curves** for all systems with bootstrap bands (stratified draws); chance lines (diagonal; prevalence).
3. **Paired-difference forest plot:** delta-MCC (and delta-AUROC) vs the reference system for each comparison with CI, Holm-adjusted p annotated for F1, "exploratory" markers elsewhere.
4. **Score distributions by class:** histograms/violins of z = l1 - l0 per system and class with the decision threshold marked.
5. **Reliability diagrams:** raw vs scaled (temperature/Platt) for FT-Qwen and LR, equal-mass bins, per-bin bootstrap error bars, count histogram underneath; ECE and Brier in the legend with CIs; base Qwen shown to document bias.
6. **Confusion matrices** (counts and row-normalised) per system.
7. **Seed spread:** strip plot of per-seed test MCC (and dev MCC) per trained system; dev-vs-test scatter per run (visualises selection effects).
8. **Leakage plots:** (a) histogram of each test item's max identity to train (both strands); (b) bars of exact, RC and near-dup overlaps; (c) MCC/accuracy by novelty bin and by concordant-vs-discordant neighbour, per system; (d) full vs cleaned test MCC.
9. **Shortcut plots:** accuracy vs GC-content bin per system with the GC-only baseline; composition-baseline ladder (GC, GC+CpG, di-nucleotide LR, positional LR, FT-Qwen).
10. **Perturbation plots:** SSM saliency profile (mean |delta z| by position, motif regions shaded, class-wise); motif ablation/insertion effect bars vs random control with CIs; flip rate vs number of substitutions (and GC-preserving variant); RC agreement scatter.
11. **Quantization parity:** (a) scatter z_ref vs z_q per level with identity line and flipped points highlighted; (b) Bland-Altman; (c) bar chart of flip rate split into harmful/helpful flips with CIs; (d) delta-MCC forest with the +/-delta margin band (non-inferiority view); (e) Pareto: MCC (with CI) vs file size and tokens/s; (f) flip rate vs |z_ref|.
12. **Budget/tuning disclosure:** best dev score vs number of configurations tried (Dodge et al. style).

---

## 9. Concrete evaluation order (checklist)

1. Verify data against official GUE; write dataset hashes; assert dev != test; run leakage audit v1 (exact, RC, edit distance, shared substrings, cross-label neighbours); compute dev-A/dev-B.
2. Build baselines on dev: majority, GC-only, GC+CpG, motif heuristic, char n-gram LR (C and n-gram range tuned on dev-A; vectorizer e.g. `CountVectorizer(analyzer="char", ngram_range=(3, 6))` fitted on train only).
3. Develop FT-Qwen and prompts on dev-A; fit thresholds/scaling on dev-B; build quantized models; run parity on dev (not test) to debug tokenization and logit extraction.
4. Validate stats code on dev (bootstrap vs scipy BCa, DeLong vs R, McNemar vs statsmodels, permutation test sanity).
5. Freeze manifest and tag. Run `evaluate_test.py` once per frozen system/seed.
6. Generate report; list deviations; publish prediction files and manifests.

---

## 10. Known limitations to state in the paper

- Single dataset and a single test split: test-sampling CIs are not between-benchmark generalisation CIs.
- Likely construction artefacts (negatives derived from positives; composition difference; cross-split near-duplicates) bound what the benchmark can say about biology.
- No coordinates, so no chromosome-level holdout.
- Qwen pretraining exposure cannot be audited.
- Quantization parity is specific to llama.cpp builds, backends and these GGUF types; re-run when the build changes.
- Calibration claims depend on binning and on the dev-B split size (~2,960).

---

## 11. Sources

Fetched and read this session [V]:
- DNABERT-2 / GUE paper (via ar5iv): https://ar5iv.labs.arxiv.org/html/2306.15006 (arXiv 2306.15006; the direct PDF fetch returned unreadable binary, so details come from the ar5iv HTML as summarised by the fetch tool; check Table 12 and the metric tables yourself)
- DNABERT_2 repo: https://github.com/MAGICS-LAB/DNABERT_2 ; `finetune/train.py` and `finetune/scripts/run_dnabert2.sh` on raw.githubusercontent.com (MAGICS-LAB/DNABERT_2, main branch)
- scikit-learn: matthews_corrcoef, brier_score_loss, average_precision_score, calibration user guide (URLs in text)
- SciPy: `stats.bootstrap`, `stats.binomtest` (https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html); statsmodels `mcnemar` (URL in text)
- Guo et al. 2017 https://arxiv.org/abs/1706.04599 (abstract); Nixon et al. 2019 https://arxiv.org/abs/1904.01685 (abstract); Kumar et al. 2019 https://arxiv.org/abs/1909.10155 (abstract); Zhao et al. 2021 https://arxiv.org/abs/2102.09690 (abstract)
- Bouthillier et al. 2021 https://arxiv.org/abs/2103.03098 (abstract); Dodge et al. 2019 https://arxiv.org/abs/1909.03004 (abstract)
- Dutta et al. 2024 https://arxiv.org/abs/2407.09141 (abstract)
- llama.cpp perplexity tool README https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/perplexity/README.md
- DeePromoter (Oubounyt et al. 2019) https://www.frontiersin.org/journals/genetics/articles/10.3389/fgene.2019.00286/full

## 12. Verification ledger: items cited from memory [M] that must be checked before publication

- DeLong, DeLong, Clarke-Pearson 1988, Biometrics 44(3):837-845.
- Sun and Xu 2014, "Fast Implementation of DeLong's Algorithm for Comparing the Areas Under Correlated ROC Curves", IEEE Signal Processing Letters 21(11):1389-1393 (the code in 2.3 follows that algorithm from my recollection; validate it numerically).
- Dietterich 1998, Neural Computation 10(7):1895-1923 (doi:10.1162/089976698300017197).
- Holm 1979 (Scand. J. Stat. 6:65-70); Benjamini and Hochberg 1995 (JRSS-B 57:289-300); Wiens 2003 (Pharmaceutical Statistics 2:211-215); Demsar 2006 (JMLR 7:1-30).
- Efron and Tibshirani 1993 (bootstrap book); Chicco and Jurman 2020 (BMC Genomics 21:6); Boyd, Eng, Page 2013 (AUPRC intervals); the 15-bin ECE convention in Guo et al.
- Broder 1997 (MinHash); Altschul and Erickson 1985 (dinucleotide shuffling, Mol. Biol. Evol. 2:526); Juven-Gershon and Kadonaga 2010 (Dev. Biol.) and Haberle and Stark 2018 (Nat. Rev. Mol. Cell Biol.) for motif positions.
- Hugging Face Trainer default `metric_for_best_model="loss"` when `load_best_model_at_end=True`; sklearn's MCC returning 0 on a zero denominator; rapidfuzz `cdist` API and speed (benchmark before relying on the runtime estimate).
- Whether GUE reports MCC/F1 scaled x100; whether the GUE core-promoter negatives are generated exactly like DeePromoter's (H-DERIV).
