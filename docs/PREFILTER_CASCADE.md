# Prefilter cascade: a cheap k-mer screen in front of the LLM

Workstream H. Research use only. Every number below is produced by `scripts/prefilter_eval.py` and stored in
`benchmarks/reports/prefilter_eval.json` / `.md` (figure: `benchmarks/figures/prefilter_tradeoff.png`, `.svg`).

## Question

Scanning a long sequence costs one LLM call per 70 bp window (about 2.8 to 4.8 s on a CPU, so 1,000 windows is roughly 47 to
80 minutes). Can a microsecond-cost classical model reject the easy windows first, so the LLM only sees the rest? How much work
is skipped, at what loss of true promoters and of end-to-end MCC, and is it worth shipping?

## Method

* **Prefilter**: the repo's 1-6-mer count logistic regression (`ml/genelens/baselines.py`, C=0.1, 5,460 features), refitted on
  `data/clean/train.csv` only (47,072 rows, SHA-256 `73474c4f...`). Standalone it scores test MCC 0.560, AUROC 0.860. The refit
  reproduces the stored `baselines_dev.csv` / `baselines_test.csv` scores exactly (max difference 0.0).
* **Cascade**: keep the top q% of windows by prefilter score; rejected windows are predicted 0 and never reach the LLM; kept
  windows use the **stored** LLM score (`dev_predictions_tuned.csv`, `tuned_test_predictions.csv`). Nothing was re-scored by a
  model. Cascade AUROC gives rejected windows a score below every LLM score.
* **Thresholds** come from dev score quantiles (midpoint between adjacent dev scores) and are applied unchanged to test, so the
  kept fraction on test differs slightly from the target (e.g. 79.0% for q=80).
* **Statistics**: stratified percentile bootstrap, 1,000 resamples, seed 3407; the LLM-alone and cascade metrics share each
  resample, so the deltas are paired.
* **Low prevalence**: the balanced test set is re-weighted to prevalence 50%, 10%, 2%, 0.5%. Two estimates: *analytic*
  (`precision = pi*R / (pi*R + (1-pi)*FPR)` with R and FPR measured on all test windows) and *subsample* (all negatives, positives
  drawn without replacement to reach the prevalence, 20 repeats with seeds `[3407, prevalence_index, repeat]`). The analytic
  numbers are the reliable ones; at 0.5% a subsample holds only 15 positives.

### Protocol and the rule fixed in advance

The script has separate phases. `--phase dev` fits, sweeps, applies the rule and writes
`benchmarks/reports/prefilter_eval.dev_selection.json` without reading the test split. `--phase final` refuses to run if the rule
text changed, then evaluates the stored test predictions once. The rule (SHA-256 `98f48c48e218...`) was written into the script
before either phase was run:

> **Operating point**: the smallest keep-fraction q in {100, 80, 60, 50, 40, 30, 20, 10, 5}% whose **dev** recall of
> LLM-positive windows is >= 0.95. **Ship criteria** (all three, on test at that point): (a) LLM work saved on the balanced test
> set >= 20%; (b) paired-bootstrap delta MCC vs LLM alone has a 95% CI lower bound >= -0.02; (c) end-to-end recall of true
> promoters >= 0.95 x the LLM-alone recall.

* Rule frozen (dev selection written): **2026-11-26T20:59:57 UTC**.
* **'prefilter final evaluation'** (stored test predictions plus prefilter scores): **2026-11-26T21:00:06 to 21:00:59 UTC**.
  This evaluates stored predictions; it is not a new model scoring. `benchmarks/reports/hf/test_access_log.jsonl` was not modified
  (4 lines, last write before this work).

Two honest notes on the rule. The grid has nothing between 100 and 80, so the "smallest q" lands on the first non-trivial point
and ship criterion (a) (>= 20% saved) is close to guaranteed by construction (21.0% measured). Dev recall of LLM-positives at
q=80 was 0.992 and at q=60 was 0.921, so the 0.95 frontier sits near q of about 70 (interpolated, not measured). Using that would
need a new dev selection and a new test evaluation, so it is not done here. The 20% / 0.02 / 0.95x thresholds in the ship criteria
are my choices, not an external standard.

## Results

### Sweep, test split (final; thresholds from dev)

| q% | kept | LLM work saved | true promoters kept by prefilter | LLM-positives kept | end-to-end recall | cascade MCC | delta MCC vs LLM [95% CI] | delta AUROC [95% CI] |
|---|---|---|---|---|---|---|---|---|
| 100 (LLM alone) | 1.000 | 0% | 1.000 | 1.000 | 0.812 | 0.672 | 0 | 0 (AUROC 0.916) |
| **80** | 0.790 | **21.0%** | 0.957 | 0.985 | 0.804 | 0.669 | **-0.0028 [-0.0072, +0.0017]** | -0.0146 [-0.0188, -0.0108] |
| 60 | 0.585 | 41.5% | 0.852 | 0.924 | 0.766 | 0.657 | -0.0155 [-0.0253, -0.0060] | -0.0471 [-0.0534, -0.0406] |
| 50 | 0.488 | 51.2% | 0.767 | 0.840 | 0.709 | 0.629 | -0.0430 [-0.0553, -0.0302] | -0.0786 |
| 40 | 0.389 | 61.1% | 0.652 | 0.721 | 0.620 | 0.581 | -0.0907 [-0.1074, -0.0739] | -0.1237 |
| 30 | 0.292 | 70.8% | 0.518 | 0.575 | 0.503 | 0.514 | -0.1578 | -0.1780 |
| 20 | 0.197 | 80.3% | 0.369 | 0.401 | 0.363 | 0.437 | -0.2353 | -0.2407 |
| 10 | 0.096 | 90.4% | 0.185 | 0.199 | 0.184 | 0.303 | -0.3687 | -0.3269 |
| 5 | 0.053 | 94.7% | 0.102 | 0.110 | 0.101 | 0.221 | -0.4513 | -0.3670 |

Dev numbers (same layout, in `prefilter_eval.md`) agree closely: at q=80 dev delta MCC -0.0036, at q=60 -0.0239.

**Reading.** The prefilter is a weak filter. Its scores correlate with the LLM's only at Spearman 0.84 (dev), and its AUROC is
0.860, so the windows it is confident about are not much easier than the rest. It rejects a fifth of the windows almost for free
(at q=80 it removes 26 of the LLM's 2,411 true-positive calls and 16 of its 416 false-positive calls), but past that the
true-promoter loss is steep: at q=60 about 15% of true promoters are rejected and the MCC drop is statistically clear. q=60 already
misses the pre-registered margin (CI lower bound -0.0253 < -0.02), and so does every more aggressive setting.

### Rule outcome at q=80 (test)

(a) saved 21.0% >= 20%: **met**. (b) delta MCC CI lower bound -0.0072 >= -0.02: **met**; the delta is not distinguishable from
zero. (c) end-to-end recall 0.804 >= 0.95 x 0.812 = 0.772: **met**. AUROC does drop measurably (-0.0146 [-0.0188, -0.0108]) because
rejected windows lose their ranking; that matters if anyone ranks windows by score instead of thresholding.

### Low-prevalence regime (a genome scan; test re-weighted, analytic)

Fraction of windows that still reach the LLM (this is the cost, and it is the one place the prefilter looks better than on the
balanced set, because at low prevalence nearly all windows are negatives and the prefilter rejects about 38% of those):

| system | pi=50% | 10% | 2% | 0.5% |
|---|---|---|---|---|
| LLM alone | 1.000 | 1.000 | 1.000 | 1.000 |
| cascade q=80 | 0.789 | 0.655 | 0.628 | 0.623 |
| cascade q=60 | 0.584 | 0.370 | 0.327 | 0.319 |
| cascade q=40 | 0.388 | 0.177 | 0.135 | 0.127 |

At q=80 and 0.5% prevalence that is about 37.7% of LLM work saved, i.e. roughly 17.6 to 30.2 minutes per 1,000 windows
(at 2.8 to 4.8 s per window), against 9.8 to 16.8 minutes on the balanced set. This assumes real genomic background is rejected
at the same rate as the GUE negatives, which is **not measured** (see Limits).

**Does the cascade raise precision? Not at fixed recall.** Precision at recall >= 0.8 (analytic):

| system | pi=50% | 10% | 2% | 0.5% |
|---|---|---|---|---|
| LLM alone | 0.862 | 0.410 | 0.113 | 0.030 |
| cascade q=80 | 0.856 | 0.397 | 0.108 | 0.029 |
| cascade q=60 | 0.844 | 0.375 | 0.099 | 0.026 |

(q <= 50% cannot reach recall 0.8 at all: the prefilter has already discarded more than 20% of true promoters.) At recall >= 0.5
the cascade equals the LLM to within 0.005 for q >= 50 (e.g. 0.089 vs 0.089 at 0.5% prevalence) and is worse at q=30 (0.054).
The expectation that the prefilter helps precision by removing easy negatives is **not borne out here**: at matched recall
precision is flat to slightly lower. The **PPV of the default decision** does rise with aggressive q (0.028 for the LLM alone to
0.054 at q=30 and 0.138 at q=10, at 0.5% prevalence), but that is the cascade moving along the precision-recall curve to a much
lower recall (end-to-end recall 0.503 at q=30, 0.184 at q=10), not an improvement of the curve. Subsample estimates agree with
the analytic ones within noise; at 0.5% the subsample SD is 0.04 on a precision of about 0.05, so differences between systems
there are not resolvable by subsampling.

A finding independent of the prefilter, and important for the mission: **at 0.5% prevalence the LLM alone has precision about 0.03
at recall 0.8, i.e. about 97% of its positive calls would be false**, if the benchmark's false-positive rate carries over to genome
background. GeneLens scan results should be presented as candidates for follow-up, never as promoter annotations.

## Limits (read before relying on any number)

* **GUE negatives are not a genome background.** The prefilter's false-positive rate on real intergenic, exonic, repeat or
  CpG-island DNA is unmeasured. The two classes differ in GC content (0.54 vs 0.63), a shortcut the prefilter exploits, so on
  GC-rich non-promoter DNA it may keep far more than the benchmark suggests, and the 38% saving at low prevalence could be much
  smaller. Measuring it needs a genomic negative set that is not in this repository.
* In-distribution benchmark: about 28% of test windows share a 24-mer with training windows (`data/DATASET_AUDIT.md`).
* The LLM dev scores come from the run whose checkpoint was chosen on dev loss (mild optimism for the LLM on dev).
* The prefilter was fitted and evaluated on forward-strand 70 bp windows. F applies it to the exact string sent to the LLM
  (the reverse complement for the minus strand); the k-mer model is not strand-invariant, and its behaviour on reverse-complement
  windows was **not measured**.
* Windows are treated independently; sliding-window overlap is not modelled.
* One LLM (seed 3407) and one prefilter fit were evaluated; seed variability of the cascade was not studied.

## Conclusion and recommendation

* It works as designed and the tradeoff is now measured: **one fifth of the LLM work (about 10 to 17 minutes per 1,000 windows)
  can be skipped at a cost statistically indistinguishable from zero in MCC (-0.003 [-0.007, +0.002]), losing 4.3% of true
  promoters at the prefilter stage (1.1% of the LLM's true-positive calls)**. All three pre-registered ship criteria are met.
* **It is a modest win, not a game changer.** More aggressive settings cost real accuracy quickly (q=60 saves 41.5% but loses
  15% of true promoters and 0.016 MCC). It does not raise precision at fixed recall. The larger low-prevalence saving (about 38%)
  rests on an unvalidated assumption about genomic background.
* **Recommendation: ship it as an opt-in "fast screen", off by default, with only the q=80 preset exposed (more aggressive
  presets behind an explicit "exploratory, loses true promoters" label).** Do not make it the default and do not describe it as
  accuracy-neutral on genome scans until its false-positive and recall behaviour has been checked on real genomic windows. If
  that check cannot be done, the honest alternative is to not enable it: the code and file are small, tested and inert until F
  passes `ScanOptions.prefilter`.

## What shipped

* `desktop/resources/prefilter.json` (70 KiB): float32 weights for k = 1..6 (dense tables indexed by base-4 code, A0 C1 G2 T3,
  first base most significant), intercept, no standardisation (raw counts), training-set SHA-256 and row count, the fitted
  threshold 0.10323 (= q=80), the full menu of nine measured operating points, and an integrity SHA-256 over the coefficients and
  every threshold. Written by `scripts/export_prefilter.py`.
* `desktop/src/shared/scan/prefilter.ts`: `loadKmerPrefilter(json)` returns `{ id, scoreWindow(seq), threshold, meta }`, validated
  by a strict zod schema (`KmerPrefilterJsonSchema`) plus the integrity hash; throws `PrefilterFormatError` on any tampering. It is
  structurally a `Prefilter` as F defines it. Also: `prefilterAtOperatingPoint(pf, q)` (same scorer, another measured
  threshold), `prefilterReportFor(pf, q)` (shaped like F's `PrefilterReport`), `operatingPointFor`. Scoring is O(L), allocation
  free: 100,000 windows of 70 bp took 181 ms (1.8 us per window) in the unit test, measured while the machine was busy with
  another suite. Case-insensitive; N, IUPAC codes and other characters add nothing and break k-mers; short and empty input is
  fine.
* Float32 check: rounding the coefficients to float32 changed **0 of 58,895** keep/reject decisions (train, dev and test windows;
  inputs only), also with float32 accumulation; the smallest distance of any window to the threshold in logit units is 6e-5
  against a maximum logit change of 3.7e-7.
* Tests: `desktop/tests/prefilter.test.ts`, 51 tests: SHA-256 against `node:crypto`; the TS scorer reproduces the original sklearn
  scores on 500 fixed **synthetic** 70 bp windows (200 random, 100 GC-rich, 100 AT-rich, 100 low-complexity repeats; seeded,
  generated by `scripts/export_prefilter.py`) and 48 edge cases (N, IUPAC, short, 210 to 2,100 bp, lowercase), all synthetic, to
  within 1e-5 with identical keep/reject decisions; over 25 distinct tampered or malformed inputs are rejected; operating-point
  helpers; speed. The fixture contains no GUE or other dataset sequence (GUE has no stated licence and is not redistributed):
  `python scripts/export_prefilter.py --check-fixture desktop/tests/fixtures/prefilter_fixture.json` verified that no 60-mer of
  any ACGT run of 60+ characters in it (either strand) occurs in any of the 867,038 sequences of `data/clean/*.csv` and
  `ml/multitask/data/raw/*/*.csv` (the same check flags the earlier real-window fixture: 2,715 hits).

## How workstream F should surface it

The contract is `ScanOptions.prefilter?: { id, scoreWindow, threshold }`; windows with `scoreWindow(seq) < threshold` are skipped.

1. **Opt-in, off by default**, labelled "Fast screen (k-mer prefilter)". Load once in the main process or bundle the JSON
   (`import prefilterJson from "../../resources/prefilter.json"`): `electron-builder.yml` currently lists only
   `resources/benchmarks.json` under `extraResources`, so a runtime file read would need
   `- from: resources/prefilter.json / to: prefilter.json` added there (not my file; not verified in a packaged build).
2. **Show the measured tradeoff before the scan starts**, from `prefilterReportFor(pf, 80)` and `pf.meta.operatingPoints`, in plain
   words, for example: "Skips about 21% of windows on benchmark data (up to about 38% on sparse sequence, if background resembles
   the benchmark). Keeps 95.7% of true promoters and 98.5% of the windows the model would call positive. Benchmark MCC change:
   -0.003 (95% CI -0.007 to +0.002). Measured on 70 bp benchmark windows, not on genomic background." Always show the caveat line.
3. **One preset by default** (q=80). Other presets (60, 50, 40, ...) only behind an "exploratory" disclosure that prints the
   measured recall of true promoters and delta MCC for the selected preset (60: 85.2% kept, -0.016 MCC; 40: 65.2% kept, -0.091 MCC).
   Hide q <= 20 entirely.
4. **Never present a skipped window as a negative prediction.** Keep the status `skipped_prefilter` distinct from "scored" and from
   "skipped for N" in the counts, the track view and the CSV/JSON export (F already has the status and a `prefilter_score` column).
   Promoter counts and any summary must say "among scored windows".
5. **Do not display the prefilter score as a promoter probability** (it is uncalibrated outside the balanced benchmark); show it only
   as a diagnostic column.
6. After the scan, report the **actual** skipped count and estimated time saved from that count, labelled as an estimate, and offer
   "re-score skipped windows in this region with the full model" (a resume with the prefilter off) for any region the user cares
   about.
7. Disable the option, with a one-line reason, if the file fails validation (`PrefilterFormatError`).

## Reproduce

```bash
source ~/genelens-venv/bin/activate
python scripts/prefilter_eval.py --phase dev     # fit on train, sweep on dev, apply the rule (no test access)
python scripts/prefilter_eval.py --phase final   # single evaluation of stored test predictions; writes json, md, figure
python scripts/export_prefilter.py               # prefilter.json + synthetic test fixture, with the float32 decision check
python scripts/export_prefilter.py --fixture-only  # regenerate only the synthetic fixture (prefilter.json untouched)
cd desktop && npx tsc --noEmit -p tsconfig.json && npx vitest run
```

## Not verified

Behaviour on real genomic background and on reverse-complement windows; a packaged-installer build with `prefilter.json`; the
Python reference's speed; seed variability of the cascade; the interpolated q of about 70 point.
