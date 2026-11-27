# Local adaptation: the learning loop

Status: implemented and tested; evidence below is measured by `desktop/scripts/adapt-eval.mjs`. Research use only.

## What it is, in one paragraph

GeneLens can improve its **outputs** on a user's own labelled data, on the user's own machine, **without changing the
model's weights** and without any data leaving the computer. It works like the feedback loops people build around hosted
LLM APIs: remember the answers the user marked right or wrong, learn how those labels relate to the model's raw score,
and only keep the change if it provably does better on data it was not fitted on. In the app this is the **Learn** tab
("Local adaptation (calibration + learned head on your data)"); a badge in the header shows the active strategy and how
many labelled examples it learned from.

## What it does

The model returns a raw score `z = logit(p1)` (p1 is a two-way softmax over the label tokens). The loop fits small
models on top of that, all in TypeScript in the Electron main process, seeded and deterministic:

| Strategy | What is learned |
|---|---|
| Platt calibration | 2 numbers: `p = sigmoid(a z + b)` |
| Isotonic calibration | a monotone step function of `z` (pool-adjacent-violators) |
| Retrieval memory (kNN) | nearest labelled neighbours of a new sequence (cosine on 6-mer counts); a similarity-weighted vote is blended with the score, **blend weight learned** by logistic regression, never hand-set |
| Learned head | L2-regularised logistic regression over `[z, GC fraction, log length ratio, 1-4-mer frequencies]` (optional reverse-complement pooling); `z` and the intercept are unpenalised, so a strongly regularised head degrades to Platt |
| Head + retrieval | both |

A new result can be marked **Correct / Wrong / true label 0|1** (or a labelled CSV/FASTA can be imported). Every label is
appended to a local memory together with the raw score. An **Optimize** button (or automatic, every N new labels) tries
the fixed candidate list above (10 candidates: 2 calibrators, 2 kNN sizes, head and head+kNN at 3 regularisation
strengths), and adopts one **only if the guard passes**.

### The protocol and the guard (declared before any data is seen)

1. Stratified 70/30 split, seeded. Windows that share an exact 24-mer (either strand) are kept on the same side, so
   near-copies cannot inflate the held-out score (the GUE benchmark itself has this property).
2. Every candidate is 5-fold cross-validated on the **fitting** 70% only. The winner is the lowest cross-validated
   log-loss, with a one-standard-error simplicity rule (a more complex strategy must beat a simpler one by more than its
   paired standard error and by 0.002). The held-out 30% is never used to choose anything.
3. The winner is fitted on the 70% and compared with the unadapted model on the 30%, once, with paired-bootstrap 95% CIs.
4. Adoption requires one of:
   * **accuracy route**: held-out MCC gain at least +0.01 and the paired-bootstrap CI of the MCC delta above 0;
   * **calibration route**: held-out log-loss improves by at least 0.01 with the whole CI below 0, ECE improves by at
     least 0.01, and MCC is not worse (not lower by more than 0.01).
   and, for either route, the improvement must **replicate in cross-validation on the fitting rows** (that paired CI
   must also exclude 0).
5. Otherwise the app says **"No improvement found, keeping the base model"** and changes nothing.

Two of these conditions were added because the null-data test failed without them (see "What the tests found" below).
The adopted model is exactly the one that was measured; it is not refit on the held-out rows afterwards. Minimum data:
40 labelled examples with at least 10 of each class, otherwise the optimizer refuses to run. The input cap is 20,000 rows.
At the measured CPU speed (about 2.8 s per sequence) scoring 300 rows takes about 14 minutes; the UI shows this
estimate before starting and lets the user cap the rows.

## What it cannot do

* It does **not** change the LLM's weights, and it cannot teach the model a task its representation cannot support. It
  improves outputs on patterns the user has already labelled.
* It cannot make the base model understand biology it does not. Retrieval alone is a weak classifier on this task
  (workstream D measured dev MCC 0.27-0.35 for a plain kNN vote against 0.686 for the tuned model; an equal-weight blend
  was 0.20-0.26 MCC worse). That is why the blend weight is learned and the guard compares against the base model.
* The head and the retrieval memory can overfit small memories. The guard and the learning curves exist to show that;
  with few labels the correct and expected answer is "keeping the base model".
* The verdict is a statement about the user's own held-out data, not about other data. A label set that is mostly
  noise is not rescued by any of this.
* Prompt-level strategies (retrieved examples placed inside the model prompt) are **not** built into the product: the
  in-context study (`benchmarks/reports/incontext_eval.md`) shows no held-out gain with a CI excluding 0 (its tuned-model
  exemplar strategies were not scored; the kNN-blend rows are significantly worse than zero-shot). The orchestration has a
  typed extension point (`PromptStrategy` in `src/shared/adapt/strategy.ts`) so one can be added as another optimizer
  candidate if a study ever shows a gain.

## Privacy model

* All computation is in the Electron **main process**; the renderer only sends validated (zod) requests. No network:
  the app's offline guard blocks everything except local files, and the adaptation code makes no network calls.
* Everything is stored under `app.getPath("userData")/profiles`:
  * `<id>.json` profiles: small, versioned, schema-validated. They contain **only** learned parameters, held-out metrics,
    counts and a SHA-256 of the training set. **Never sequences** (a test scans the saved JSON for DNA runs and for the
    training sequences).
  * `memory/<model-id>.jsonl`: the feedback memory. **This necessarily contains the user's sequences** (retrieval needs
    them), with their labels, raw scores and timestamps. It is append-only (a later label for the same sequence
    supersedes the earlier one when read). It is not encrypted at rest. The UI says so, offers "Export everything stored"
    and one-click wipe ("Wipe memory", "Reset everything"), and exporting a profile never includes it.
  * `decision-log.json`: what the optimizer tried, cross-validated and held-out numbers, adopted or not, and why.
* A profile is bound to the SHA-256 of the exact GGUF it was fitted on. Applying it to a different model is refused
  (it is flagged as incompatible, cannot be activated, and is never applied to scores). Memory is also kept per model,
  because stored raw scores only mean something for the model that produced them.
* Profiles can be exported and imported as JSON. Import validates the schema, never overwrites an existing profile and
  never activates automatically. A kNN profile imported on another machine has no memory to consult, so its vote is 0.
* The base GGUF is never opened for writing by this code (a test hashes a stand-in model file around a full run).

## Optional: true LoRA fine-tuning on your own NVIDIA GPU (documentation only; not built into the app)

If you have an NVIDIA GPU and want to change the weights themselves, the original training recipe is reproducible offline:

1. Install Python 3.12, a CUDA build of PyTorch and the pinned stack from `ml/` (Unsloth, transformers, trl, peft; see
   the versions in the README "Method" section).
2. Put your labelled windows in the `sequence,label` CSV format used by `data/clean/{train,dev,test}.csv`, keep a test file
   you will score once, and run `python ml/training/train_sft.py --data <your folder> --out <output folder>` (defaults:
   `--model unsloth/Qwen3-4B-Base`, LoRA rank 32, 2 epochs, seed 3407; see `--help`). That script trains from the base model;
   starting from the merged GeneLens weights instead is possible by passing them as `--model`, but has not been tried here.
3. Merge the adapter, convert with llama.cpp `convert_hf_to_gguf.py`, quantise with `llama-quantize`, and import the new
   GGUF in the Models tab. It has a new SHA-256, so existing adaptation profiles will (correctly) refuse to apply to it.

The app does not run this, and it requires Python and a GPU, which end-user machines are not assumed to have.

## Using it from the app

1. **Learn** tab: paste or open a labelled CSV/FASTA (`sequence,label` or `>id|label=1`). The app shows class balance,
   length distribution, duplicates, reverse-complement duplicates and overlap warnings, and an honest time estimate.
2. "Score and add to memory" scores the rows with the engine (progress, cancel, resume-safe, scored rows saved as they
   finish, each distinct sequence scored once).
3. "Optimize" runs the protocol and shows the before/after table with CIs, a reliability diagram, the verdict in plain
   language and the candidates it tried. Adopted profiles are activated; activate/deactivate/delete/export/import are in
   the Profiles list.
4. From a result card, `FeedbackControls` records one example at a time. With a profile active, results carry both the
   raw model score and the adapted probability (`AdaptedScoreNote`), plus the closest labelled examples.

## Measured evidence

All numbers below are copied from `benchmarks/reports/adaptation_eval.md` / `.json`, which `desktop/scripts/adapt-eval.mjs`
generates from stored scores (fit side: dev rows; the frozen test split is used only as the final held-out set and never to
fit or choose anything; seeded, 20 repetitions per point; 38.7 minutes on this machine). It replays the **shipped optimizer**
on the tuned model's stored scores. "Loop" = the optimizer with its guard (the user keeps the base model when nothing is
adopted). The shifted scenarios are **synthetic modifications of the user's labels built from existing data** and are not real
distribution shifts. **Real cross-task evidence is not available**: workstream D's GPU-scored cross-task sets were not
produced, and `benchmarks/adapt_eval/prom_core_{tata,notata}_test_z.csv` are exact rows of the frozen test split (checked: 613 +
5,307 = 5,920 exact matches in test, 0 in train or dev), so they are neither shifted nor unseen and were not used for fitting.
Exact-sequence overlap of dev and test with train is 0 (the audit's de-duplication); that says nothing about near-duplicates
(about 28% of test windows share a 24-mer with training).

### In-distribution (real benchmark labels): the loop changes nothing, and that is the correct result

* Fit on all of dev (n = 5,903), evaluated on the whole test split (n = 5,920): base MCC 0.672 [0.653, 0.690], ECE 0.025,
  log-loss 0.371. Platt calibration: MCC +0.001 [-0.005, +0.008] (no change), ECE 0.025 to 0.011 (-0.014 [-0.020, -0.004]),
  log-loss -0.004. That calibration gain is real but below the guard's 0.01 margin on log-loss, so the optimizer's decision
  on dev was **not adopted**. The learned head, used unguarded, is **worse**: MCC -0.016 [-0.028, -0.005]. A kNN vote
  alone (no model score) scores MCC 0.196 [0.174, 0.221] with dev as memory (workstream D measured 0.27-0.35 with train
  as memory); head+kNN is indistinguishable from the head alone, i.e. **retrieval adds nothing in-distribution**.
* Learning curve (n = 10, 25, 50, 100, 250, 500, 1000; 20 repetitions each, evaluated on a fixed 3,000-row subset of the
  test split): the loop adopted **0 of 20** at every n, so its change vs base is exactly 0 everywhere. Unguarded, the
  head's MCC change vs base is -0.029 [-0.037, -0.021] at n = 100, -0.047 at n = 250 and -0.056 [-0.063, -0.048] at
  n = 500 (CIs exclude 0, all negative): the head overfits and the guard is what keeps it out.
* Honest reading: on data like the training distribution the tuned model is already well calibrated, and the loop's
  correct behaviour is "No improvement found, keeping the base model".

### Synthetic shift: the user's labels follow a different rule (`gc_rule`)

User label = 1 iff (2 x benchmark label - 1) + 2 x z-scored GC > 0, so about 30% of labels differ from the benchmark.
Base MCC on the 3,000-row evaluation subset is 0.586.

| n labelled | adopted (of 20) | loop minus base, MCC [95% CI of the mean] | ECE change |
|---|---|---|---|
| 10, 25 | 0, 0 | 0 | 0 |
| 50 | 1 | +0.005 [-0.006, +0.017] | +0.001 |
| 100 | 5 | +0.036 [+0.005, +0.066] | -0.008 |
| 250 | 16 | +0.129 [+0.097, +0.161] | -0.029 |
| 500 | 19 | +0.168 [+0.149, +0.188] | -0.031 |
| 1000 | 20 | +0.192 [+0.189, +0.195] | -0.036 |

Fit on all of dev and evaluated on the whole test split: base 0.590 [0.569, 0.610], loop (head) 0.804 [0.788, 0.818], change
+0.215 [+0.194, +0.236]. Retrieval alone gives +0.109 [+0.091, +0.127]; head+kNN equals head (+0.211 vs +0.210): the
head carries the gain. The gain needs a few hundred labels; below about 100 the guard correctly adopts rarely or never.
This shows what the loop can do when labels follow a pattern the base score does not contain and the head can express
(here, linear in GC); it does not show that real label shifts behave this way.

### Synthetic shifts that calibration can fix

* `label_noise` (20% of labels flipped at random): base MCC 0.420, ECE 0.148. The loop never improves MCC meaningfully
  (+0.004 [+0.002, +0.006] at n = 1000) and the unguarded head is worse (-0.038 [-0.055, -0.024] on the full fit). It does improve
  calibration: adopted in 1, 7, 9, 13 of 20 runs at n = 100, 250, 500, 1000, with ECE change -0.005, -0.033, -0.046, -0.075
  [-0.101, -0.048] and log-loss change -0.107 [-0.144, -0.069] at n = 1000. Nothing is adopted at n of 50 or fewer.
* `prior_shift` (about 10% positives instead of about 50%): base ECE 0.165. The loop adopts calibration in 3, 9, 13, 18 of 20
  runs at n = 100, 250, 500, 1000; ECE change at n = 1000 is -0.140 [-0.162, -0.117], accuracy +0.066 [+0.055, +0.076],
  MCC +0.020 [+0.012, +0.027]. At n = 100 the MCC change is +0.003 [-0.001, +0.008], no claim.

Bootstrap percentile CIs of ECE are biased when ECE is near 0 (the point value can sit outside its own interval, e.g. the
loop's ECE 0.006 [0.007, 0.016] in `gc_rule`); that is a known property of the estimator, not a result.

### What the tests found (and what was changed because of it)

* Without the practical-significance margins and the replication requirement, the guard adopted about 14% of pure-noise runs
  (random labels, near-0.5 score) instead of under 5%: a calibrator that only learned the sample's class prior produced a
  "significant" gain of about 0.001 because the paired CI of two nearly identical predictions is razor-thin, and a chance
  anticorrelation in a 47-row held-out slice was confirmed by a 95% CI about 8% of the time. Both fixes are now in the guard.
* Standardising the kNN vote amplified the noise of far-away neighbours to unit variance and let the fit chase it; the vote
  now keeps its natural [-1, 1] scale with a ridge penalty.
* With very small held-out slices (for example 140 labelled rows give 42 held-out rows) the guard cannot prove a real
  improvement and does not adopt. That is the intended behaviour, not a defect; more labelled data is the remedy.

### Engine check: is z recovered from the engine the same z the adaptation was fitted on?

`desktop/scripts/adapt-engine-check.mjs` starts the shipped llama-server exactly as the app does (`-c 8192 -np 2 -cram 0`,
Q5_K_M GGUF, 4 threads), runs 60 dev rows (30 per class, fixed seed) through the real `AdaptService.importLabels` path and compares
the z it stored with the z stored from the Hugging Face scoring run (`benchmarks/reports/adaptation_eval.engine_check.json`):
max |dz| 0.207, mean |dz| 0.081, Pearson 0.9996, Spearman 0.9993, sign agreement 60/60. Scoring took 4.8 s per row in that
run (2 parallel slots), slower than the 2.8 s per sequence quoted elsewhere; the UI therefore measures the speed on the
user's machine and uses the measured value for its estimate once it has one. The stored HF values are bf16-rounded, so
differences of this size are expected.

### Null-data and determinism tests

`desktop/tests/adapt_guard.test.ts` (see the test file for the exact generators), 50 seeds each, n = 160 rows, kmax 3:

* calibrated base (labels drawn from the model's own probability, sequences irrelevant): adopted **0 of 50**;
* random labels with an uninformative near-0.5 score: adopted **0 of 50** (the first version of the guard adopted 7 of 50,
  then 4 of 50 after the margins, before the replication requirement: see above);
* random labels with an overconfident uninformative score: adopted for calibration in **27 of 50** (a real gain: the score
  really is overconfident) and by the accuracy route in **0 of 50**.

With 50 seeds, 0 of 50 only bounds the false-adoption rate to roughly 7% at 95% confidence (rule of three); the tests
assert under 5% observed. A k-mer driven label the base score cannot explain (n = 300, shipped defaults) is adopted via the
accuracy route with held-out MCC gain above +0.3 and a CI above 0. The optimizer is deterministic for a given data set and
seed (same decision and same parameters on repeat; a different seed gives a different, equally reproducible split).
