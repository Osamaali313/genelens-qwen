# Model v2 / workstream D report (2026-11-27)

## Headline

* **v2-spaced was ACCEPTED by the pre-registered rule.** One input-format change (one token per base) with every other
  hyper-parameter identical to run1 raised dev MCC from 0.6702 to **0.7198**, paired delta **+0.0496 [95% CI +0.0343, +0.0646]**
  (rule: delta >= +0.015 and CI excludes 0; written down before any v2 run in
  `experiments/finetuning/run_v2_PREREGISTRATION.md`).
* As pre-registered, the frozen test split was then scored **once**: test MCC **0.7139 [0.6954, 0.7311]**, AUROC 0.9339, accuracy
  0.8569 (run1: 0.6721; seed replicates 0.6742 and 0.6783). One seed only for v2 (seed 3407).
* **Shipping caveat, stated in the pre-registration:** v2 needs the spaced input format (`A C G T ...`). The app, `ml/genelens/prompts.py`,
  `score_gguf.py` and the desktop runtime all build the raw prompt, so using v2 needs a prompt-version change owned by other
  workstreams. Nothing in `models/gguf` or `models/adapter` was replaced.
* In-context exemplars (Job 1b) did not help the tuned model; they hurt in every arm that was run.

## Compute, hardware, VM state

* Hardware: **v2 and all GPU jobs ran on a Colab A100 40 GB; run1 was trained on an L4.** Same package versions as run1
  (unsloth 2026.11.12, transformers 4.57.6, trl 0.22.2, peft 0.21.2, torch 2.14.1+cu130, per manifests). A100 vs L4 can change
  numerics slightly, so v2-vs-run1 is not a perfectly hardware-matched comparison; the size of the gain (+0.05 dev, +0.04 test,
  about 10 seed SDs of 0.003) is far above that kind of noise, but no L4 replicate of v2 was run.
* v2 training: 29.4 min of training (train_runtime 1,761 s; 1,859 s including dev scoring), peak VRAM 9.11 GB, final train loss 0.398;
  run1 took 84 min on the L4.
* **Colab cost and VM state (final):** all GPU work used session `gl2` on an A100 (about 8.2 CU/h; L4 and one A100 allocation attempt
  were refused once because of capacity / concurrent-session limits while workstream E's `gl3` ran). Billed time: an aborted first
  A100 session of about 13 minutes (23:15-23:28, upload and install only, no results) plus the working session 23:37:47-01:07:08
  (about 89 minutes: upload/bootstrap 3 min, v2 smoke + training 29 min, Job 1 and Job 1b about 7 min, test scoring 2 min,
  llama.cpp build 14 min, GGUF export, CPU parity 6 min, GGUF download 6 min). **Estimated spend about 14 CU** (derived from the
  usage rate of 10.49/hr with E's L4 at 2.33/hr, i.e. 8.16/hr for the A100, times billed minutes; the balance display lags and mixes in
  E's usage, so this is an estimate, inside the 15 CU cap). Balance 86.57 at the start of the GPU work and 68.26 after `colab stop`
  (both workstreams combined).
  Final check after `colab stop -s gl2`: `Current balance: 68.26 compute units`, no `gl2` session in `colab status`; the one remaining
  active assignment is workstream E's `gl3`. **VM stopped: yes.** (An earlier `colab usage` read "Active assignments: 0" right after
  the stop, before E started a new session.)
* Wasted/avoided cost, for honesty: my first upload bundle accidentally included workstream E's `ml/multitask` (401 MB, read only, never
  changed) and the single-file 253 MB upload failed through the Colab proxy; both are fixed in `scripts/colab/gl2_jobs.sh` (parts upload,
  directory pre-creation, excludes). The first session's 13 minutes produced nothing and were lost.

## Job 2: v2-spaced (the single pre-registered candidate)

| item | value |
|---|---|
| change vs run1 | `--seq_format spaced` only (bases separated by spaces; exactly 70 tokens per sequence, 111-token prompt) |
| fixed | Qwen3-4B-Base, Unsloth bf16 LoRA r=32 alpha=32, 2 epochs, lr 2e-4 cosine, batch 32, seed 3407, same train/dev files, same prompt and label-token loss |
| smoke run | 30 steps passed (`smoke_v2.log`); the smoke dev score (MCC 0.0 after 30 steps) is a pipeline check and was not used for any decision |
| gates | LoRA weights moved, adapter reload agreement 1.0, 66,060,288 trainable params (same as run1), loss finite |

Dev results (5,903 rows, pred = z > 0; CIs: stratified percentile bootstrap, 1,000 reps):

| | MCC [95% CI] | accuracy [95% CI] | AUROC [95% CI] |
|---|---|---|---|
| run1 (raw) | 0.6702 [0.6494, 0.6895] | 0.8350 | 0.9127 |
| v2-spaced | **0.7198 [0.7022, 0.7396]** | 0.8599 [0.8511, 0.8698] | 0.9337 [0.9272, 0.9400] |
| paired delta (v2 - run1), 2,000 reps, seed 3407 | **+0.0496 [+0.0343, +0.0646]** | +0.025 (CI [+0.017, +0.032]) | |

Decision: both criteria met (>= +0.015 and CI lower bound > 0): **accepted**. The two runs agree on 91.0% of dev predictions.

Frozen test (scored once as `tuned_v2_test`; access log now has 5 entries, the 4 earlier ones unchanged; the test split was
never used for selection; the following is reporting only):

| model | test MCC | paired delta v2 - model (2,000 reps) | McNemar p |
|---|---|---|---|
| run1 seed 3407 | 0.6721 [0.653, 0.691] | +0.0418 [+0.0266, +0.0564] | 2.2e-8 |
| seed 1 | 0.6742 | +0.0396 [+0.0253, +0.0545] | 1.3e-7 |
| seed 2 | 0.6783 | +0.0356 [+0.0214, +0.0508] | 2.8e-6 |
| **v2-spaced** | **0.7139 [0.6954, 0.7311]** | | |

Context from `research/GENOMICS_RESEARCH.md` (its figures are fetch-tool summaries, not verified against PDFs): published
`prom_core_all` MCC x100 includes DNABERT-2 69.37, NT-2500M-multi 70.33, DNABERT 3-mer 70.92, U-Net 71.04 (single run),
ConvNova human-only pretraining 72.67 (single run). So 71.4 is inside the published band, above most of it, and below the
best figure there; it is in-distribution (about 28% of test windows share a 24-mer with training), so it is not evidence of
out-of-distribution generalisation. v2 is one seed, so its own seed variance is unmeasured.

Why it probably worked (a hypothesis, not tested by an ablation): raw BPE turns a 70-mer into 32-41 irregular 1-3 base pieces
whose boundaries shift with the offset; spaced input gives one stable token per base.

### GGUF Q5_K_M and parity (v2-spaced)

* File: `models/gguf_v2/genelens-qwen3-4b-promoter-v2-spaced-Q5_K_M.gguf`, 2,889,509,056 bytes, SHA-256
  `7a74b48ad784b129de5616b399591d0836bdec7740c203e34e1fa3a49e698038` (re-verified after download; also in `SHA256SUMS.txt`).
  Converted from the merged 16-bit v2 model with the same llama.cpp build (b12359) used for run1's GGUFs. Only Q5_K_M was exported
  (not F16/Q8_0/Q6_K/Q4_K_M; `GL_QUANTS` env var added to `scripts/colab/convert_quantize.py`, default unchanged).
* **First parity attempt failed to run:** `llama-server did not become healthy`. `scripts/colab/build_llamacpp.py` compiles CUDA for
  `sm_89` (the L4); this VM was an A100 (`sm_80`), so the GPU server could not run. This is a tooling/hardware mismatch, not a model
  result. To rebuild for an A100 set `-DCMAKE_CUDA_ARCHITECTURES=80`.
* **Parity actually run (CPU llama-server, GPU hidden, `--ngl 0`, spaced prompt via `ml/training/score_gguf_variant.py`, first
  300 dev rows only, reduced from the planned 1,000 to save compute):** prediction agreement with the HF v2 model **98.67%**
  (296/300; rule: >= 98%), z Pearson 0.9994, max |dz| 0.37. GGUF MCC on those 300 rows 0.7303 versus HF 0.7044 on the same rows
  (a 300-row subset has wide error; this is not a claim that the GGUF is better). 1,268 ms per sequence on the VM CPU.
  The agreement estimate from 300 rows is coarse (a 95% interval would be roughly +-1.3 points), so "passes the 98% bar" is
  the supported statement, nothing stronger. Not done: parity on the frozen test split, the other quantisation levels.
* Files: `experiments/finetuning/run_v2_spaced/gguf/` (`gguf_v2_Q5_K_M_dev_{metrics.json,predictions.csv}`, `parity_v2b.log`).

## Job 1: cross-task z-scores (`benchmarks/adapt_eval/`)

All eight files `<task>_{train,test}_z.csv` exist (columns `sequence,label,z,p1`), scored with the run1 adapter on the A100:
`prom_core_tata`, `prom_core_notata`, `human_tf_0`, `mouse_0`. Mirror revision `240df51a`, SHA-256, counts, class balance (0.499-0.504
positive) and the exact / reverse-complement overlap audit are in `benchmarks/adapt_eval/README.md` and `audit.json`.

* The tata/notata TEST files are 100% exact rows of the frozen prom_core_all test split, so they were not re-scored (z copied from the
  logged primary scoring; 45 train rows that equal frozen test sequences were handled the same way). No frozen-test sequence was
  scored in this job.
* No test row of any task is an exact or reverse-complement duplicate of `data/clean/train.csv`; about 88% of tata/notata train rows
  are in `data/clean/train.csv` (in-sample); about 10% of those train rows are not in the raw `prom_core_all` train file (cause unknown).
* No prompt exceeded 256 tokens (max 103).
* What z does on shifted data: tata/notata test MCC 0.66 / 0.67 (AUROC 0.90 / 0.92); on human TF-binding windows the adapter calls
  about 80% of rows "promoter" and its z ranks label 0 slightly higher than label 1 (AUROC 0.40-0.42); on mouse windows it is near
  chance (AUROC 0.58-0.59). Table in the adapt_eval README.

## Job 1b: in-context learning (dev only; `benchmarks/reports/incontext_eval.{md,json}`)

Minimal version agreed with the lead: tuned model only, 1,000 dev rows (500 per class, seed 3407), pool = `data/clean/train.csv`.
Reference (zero-shot training prompt) MCC 0.658 on this subsample (reproduces stored run1 dev z on 99.7% of rows).

| arm | MCC | delta vs zero-shot [95% CI] | prompts > 256 tokens |
|---|---|---|---|
| random exemplars k=4, seeds 1/2/3 | 0.392 / 0.398 / 0.359 | -0.266 / -0.260 / -0.299 (all CIs exclude 0) | 100% |
| nearest-neighbour k=2 | 0.549 | -0.109 [-0.148, -0.067] | 0% (median 235 tokens) |
| nearest-neighbour k=4 | 0.512 | -0.146 [-0.185, -0.105] | 100% |
| kNN vote alone, k=5/10/25 (no LLM) | 0.239 / 0.297 / 0.307 | n/a | n/a |
| z + kNN vote blend (equal weight, fixed in advance), k=5/10/25 | 0.391 / 0.441 / 0.468 | -0.267 / -0.217 / -0.190 | n/a |

No strategy gained; exemplars hurt the tuned model. The k=2 nearest-neighbour arm stays inside the 256-token training length and still
loses 0.109 MCC, so the damage is not only a context-length artefact; the k=4 arms mix both effects. **Not run:** base-model arm,
random k=2/8/16, nearest-neighbour k=8/16 (budget cut by the lead). Verdict for workstream C: the "held-out gain whose CI excludes 0"
condition is not met; do not wire this into the app for this model.

## What was NOT done

* No L4 replicate of v2 and no second seed (so v2's seed variance is unknown); no ablation separating "one token per base" from
  other effects of the longer prompt.
* v2 is a spaced-format model: no app integration, no change to `models/gguf` / `models/adapter`, no HF/GitHub upload.
* Job 1b: base-model arm and the k=2/8/16-random and k=8/16-nearest-neighbour arms were skipped; no threshold recalibration tested.
* No other candidates (Qwen3-8B-Base, 3 epochs / lr 1e-4 / r=64, auxiliary losses, reverse-complement augmentation) were run, per
  the one-candidate limit.
* `python -m pytest ml/tests ml/training`: 59 passed (run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` because a locally broken `langsmith`
  pytest plugin crashes collection; environment issue). The new wrappers (`score_split_variant.py`, `score_gguf_variant.py`) have no
  unit tests; `score_split_variant.py` was exercised by the single real test scoring.

## Replicates (workstream D2, 2026-11-27): v2-spaced seeds 1 and 2

Purpose: check that the accepted v2-spaced headline is not a lucky seed, the same way the run1 replicates were done. These are replicates of an
already-accepted pre-registered model, not new selections; their test numbers were not used to pick anything.

* **Hardware: Colab A100-SXM4-40GB for both replicates** (granted on the first request; same GPU as the accepted seed-3407 run; run1 and its
  replicates were trained on an L4). Session `gl4`, one VM session, seed 1 then seed 2, sequentially.
* **Same recipe as the accepted run:** `train_sft.py --seq_format spaced --epochs 2 --lr 2e-4 --rank 32 --alpha 32 --batch 32 --skip_base_eval`, only
  `--seed 1` / `--seed 2` differ. The code (`ml/genelens/*`, `ml/training/{train_sft,seqformat}.py`) and `data/clean/{train,dev,test}.csv` were
  byte-identical to the bundle of the accepted run (SHA-256 prefixes compared); the manifests show the identical pinned stack (unsloth/unsloth_zoo
  2026.11.12, transformers 4.57.6, trl 0.22.2, peft 0.21.2, bitsandbytes 0.50.2, accelerate 1.15.0, torch 2.14.1+cu130) and identical train/dev SHA-256.
  No smoke run was done for the replicates (the code path is unchanged).
* **Gates (the script's own):** both runs passed: LoRA weights moved (lora_B abs-sum 118,169 / 120,724), adapter reload agreement 1.0, no truncation,
  66,060,288 trainable params, loss finite (final train loss 0.4032 / 0.4004; accepted run 0.3982). Train runtime 1,780 s / 1,762 s (accepted 1,762 s).
* Test scoring: `score_split_variant.py --final`, once per name (`tuned_v2_test_s1`, `tuned_v2_test_s2`). The access log now has 7 lines: the 5 earlier lines
  unchanged and exactly one new line per replicate; no name was repeated and `--allow-repeat` was never used.

| v2-spaced run | seed | GPU | dev MCC [95% CI] | test MCC [95% CI] | test accuracy | test AUROC |
|---|---|---|---|---|---|---|
| tuned_v2_test | 3407 | A100 | 0.7198 [0.7022, 0.7396] | 0.7139 [0.6954, 0.7311] | 0.8569 | 0.9339 |
| tuned_v2_test_s1 | 1 | A100 | 0.7134 [0.6951, 0.7317] | 0.7127 [0.694, 0.730] | 0.8562 | 0.9351 |
| tuned_v2_test_s2 | 2 | A100 | 0.7114 [0.6923, 0.7295] | 0.7055 [0.685, 0.723] | 0.8527 | 0.9338 |

* v2 test MCC over the three seeds: **mean 0.7107, sample SD 0.0045, range 0.7055 to 0.7139** (run1: mean 0.6749, SD 0.0031, range 0.6721 to 0.6783).
  Seed 3407 is 0.0032 above the three-seed mean, so it was not an outlier. The v2 prediction agreement between seeds is 95.4 to 95.8%
  (run1 seeds: 94.4 to 94.9%); v2 vs run1 with the same seed agrees on 91.1 to 91.5% of test rows.
* Paired bootstrap on test MCC over the shared 5,920 rows (v2 minus run1; 2,000 stratified replicates, seed 3407; `ml/evaluation/seed_summary_v2.py`):
  seed 3407 **+0.0418 [+0.0266, +0.0564]**; seed 1 **+0.0384 [+0.0236, +0.0530]**; seed 2 **+0.0273 [+0.0128, +0.0425]** (McNemar p 2.2e-8, 4.1e-7, 4.8e-4);
  pooled v2 mean vs run1 mean **+0.0358 [+0.0243, +0.0479]**; weakest v2 seed (s2) vs strongest run1 seed (s2) +0.0273 [+0.0128, +0.0425].
  Full table: `benchmarks/reports/seed_summary_v2.{md,json}`.

**Verdict: the replicates support the accepted result.** All three v2 seeds are above all three run1 seeds on test (lowest v2 0.7055 vs highest run1 0.6783),
every per-seed paired CI excludes 0, and the three-seed gain is about +0.036 MCC. The gain is smaller than the single-seed +0.042 (seed 2 gives +0.027), so
the honest size of the effect is "about +0.03 to +0.04 test MCC", not +0.05 (the +0.0496 was the dev delta of one seed). v2's own seed SD (0.0045) is
slightly larger than run1's (0.0031); with three seeds both SDs are rough. Dev MCC of the replicates (0.7134, 0.7114) also sits close to the accepted 0.7198.

Caveats: (1) v2 (A100) vs run1 (L4) remains not hardware-matched; the replicates were trained on the same A100 as the accepted v2 run, so they do not
address that, and no L4 v2 run exists. (2) The paired bootstrap resamples test rows only; training-seed variance enters only through the three seeds.
(3) Same in-distribution test split as before, so this is not evidence of out-of-distribution generalisation. (4) Using v2 still requires the spaced
input format (prompt-version change owned by other workstreams); nothing in `models/gguf` or `models/adapter` was touched. (5) I did not re-derive
the replicates' metrics independently of the repository code beyond `ml/tests/test_reported_results.py`, which recomputes MCC, accuracy and AUROC from the raw
prediction files with scikit-learn and checks row alignment (it covers the new files via its `*_test*_predictions.csv` glob).

Cost and VM state: Colab compute units, balance 68.26 before start (01:08 local) to 55.16 after (02:27 local); that drop includes the concurrently running
gl3 session (L4, 2.33 CU/h, roughly 3 CU over the same time), so the D2 / gl4 cost is **about 10 CU (an estimate: A100 about 8.2 CU/h from 01:10 to about
02:25), under the 12 CU cap**. The chain finished at about 02:20 local; results were pulled; when `colab stop -s gl4` was issued the CLI answered
"Session 'gl4' not found", i.e. the session was already gone (I did not see who or what ended it). Final `colab usage` (02:27): balance 55.16, usage
rate 2.33/hr, Active assignments 1 (gl3 only; gl4 not listed). Checks: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest ml/tests`: 75 passed.
