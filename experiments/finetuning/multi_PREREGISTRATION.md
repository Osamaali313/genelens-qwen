# GeneLens-Multi pre-registration

Written: **2026-11-26 22:36:10 local (PKT)**, BEFORE any training and before any multi-task model has produced a dev or test number.
Author: workstream E. GPU status at writing: the Colab login is expired (see `benchmarks/reports/multi_STATUS.md`); nothing has been trained.
File hashes at registration. Data, caps, tiers, hyperparameters and decision rules are frozen by this document. The code has never run on a GPU, so pure bug fixes found by the smoke run
(code defects that do not change data, caps, hyperparameters, rules or metrics) are allowed and will be listed in an "Amendments" section at the end of this file with new hashes and the reason; nothing else may change after training starts:
* `ml/multitask/tasks.json` sha256 `e666f56c00c199b9a711f03b594dbeec216346aecfc90a51f746cf6706c7ace0`
* `ml/multitask/mixture_config.json` sha256 `7406578619cbcee4d331f90ccc7b6ed84d69d51e4512d35a654cd36287bd1d1a`
* `ml/multitask/train_multitask.py` sha256 `ba14d32f79adc1e1eef8942f83209363a120491015d7c66f95bc15e6c2e347a3`
* `ml/multitask/prompts_multi.py` sha256 `bb57ad93477960f37cc4649c6ae68bdd719c0d0ebc12de8b8eeb7042045920dd`
* `ml/multitask/mt_scoring.py` sha256 `34a07a047aab316c4c2fce5925a9543f595ea7c06f75048ae96e455ec75ab161`
* `ml/multitask/mt_metrics.py` sha256 `beed7cd516113629c692b30bf50035f741a0fd509dc6c8bf38948f33a74616f7`
* `ml/multitask/eval_multitask.py` sha256 `51ca5914f3603a8620aef474bfc3e46beb08f8a467e9434d83420b770b3a278b`
* `ml/multitask/make_comparison.py` sha256 `6743e1bb3355627ccf4d85bafd001acb3e8e8e342b72eea6190ac9d2b9e8a8c7`
* `ml/multitask/data/mix_full/train.csv` sha256 `b1f5c29b3a99cd7317f18b4840b9ee91f43c8dfa3e56ecb67aaa6fa63b339bba`
* `ml/multitask/data/mix_full/dev_monitor.csv` sha256 `f97e7b9ecad46e19a49ed5ef1a2a7d401cf90ee1c17a85ed105d511287123fbb`
* `ml/multitask/data/prepared_manifest.json` sha256 `5b09a858c98d07cb4c4da443bffd89d674faa04ea99d7c7a4b06beb31f1c9519`

## 1. Question and scope
One Qwen3-4B-Base LoRA adapter, prompt `genelens-prompt-v3-multitask` (task-conditioned raw prompt, answer = one digit token 0/1/2,
loss on the answer token only, prompt masked), served by the same llama.cpp engine. 27 tasks from the GUE mirror `leannmlindsey/GUE` @ `240df51a`:
prom_core_{all,tata,notata} (70 bp), prom_300_{all,tata,notata} (300 bp), human_tf_0..4 (101 bp), mouse_0..4 (101 bp),
splice_reconstructed (400 bp, 3 classes; label meaning inferred from canonical AG/GT dinucleotides), and, under the lead's 10-GPU-hour
authorisation, the 10 yeast epigenetic-mark tasks emp_* (500 bp, binary). Not covered: virus_covid (1000 bp, 9 classes), species/phage/fungi tasks, EPI_* tasks.
Primary metric on every task is MCC (multiclass MCC for splice; the DNABERT-2 paper's Table 12 lists `mcc` for all of them). Macro-F1, accuracy, AUROC are secondary.

## 2. Data, leakage rule and sizes (measured; `benchmarks/reports/multi/leakage_report.json`)
GUE ships train/dev/test for every task, so no dev was carved from train. Cleaning: invalid characters, conflicting-label and duplicate sequences removed from train and dev;
test only validated and left intact (as for run1); dev rows identical to a row of the same task's test are dropped. prom_core_all dev/test are identical to `data/clean`
(run1's rows), so R1 is like-for-like.
**Leakage rule (applied before training):** a train row of ANY task is removed if it equals, reverse-complements, or is a substring/superstring (either strand) of any dev or test row of ANY task
(substring matching is needed because the 70 bp core-promoter windows sit inside the 300 bp promoter windows). Workstream D's finding holds by construction:
prom_core_tata + prom_core_notata test = prom_core_all test, so those three test numbers are NOT independent. The 10 EMP tasks reuse the same 500 bp yeast windows across marks
(about 70% of one mark's test rows are exact train rows of another mark), so the rule removes 74-79% of their train rows.

| task | classes | bp | train after clean | removed by rule | train pool | rows in `full` mixture | mean tokens/row | dev | test |
|---|---|---|---|---|---|---|---|---|---|
| prom_core_all | 2 | 70 | 47168 | 18424 | 28744 | 28744 | 78 | 5903 | 5920 |
| prom_core_tata | 2 | 70 | 4835 | 1917 | 2918 | 2918 | 82 | 611 | 613 |
| prom_core_notata | 2 | 70 | 42304 | 16478 | 25826 | 6000 | 83 | 5304 | 5307 |
| prom_300_all | 2 | 300 | 47231 | 18686 | 28545 | 6000 | 196 | 5918 | 5920 |
| prom_300_tata | 2 | 300 | 4838 | 1973 | 2865 | 2865 | 200 | 612 | 613 |
| prom_300_notata | 2 | 300 | 42388 | 16708 | 25680 | 6000 | 201 | 5303 | 5307 |
| human_tf_0 | 2 | 101 | 32370 | 1667 | 30703 | 6000 | 106 | 1000 | 1000 |
| human_tf_1 | 2 | 101 | 30672 | 1458 | 29214 | 6000 | 106 | 1000 | 1000 |
| human_tf_2 | 2 | 101 | 18815 | 1262 | 17553 | 6000 | 106 | 999 | 1000 |
| human_tf_3 | 2 | 101 | 27274 | 378 | 26896 | 6000 | 105 | 1000 | 1000 |
| human_tf_4 | 2 | 101 | 15211 | 992 | 14219 | 6000 | 106 | 985 | 1000 |
| mouse_0 | 2 | 101 | 6478 | 2 | 6476 | 6000 | 105 | 810 | 810 |
| mouse_1 | 2 | 101 | 53952 | 4 | 53948 | 6000 | 102 | 6745 | 6745 |
| mouse_2 | 2 | 101 | 2620 | 0 | 2620 | 2620 | 104 | 328 | 328 |
| mouse_3 | 2 | 101 | 1904 | 1 | 1903 | 1903 | 104 | 239 | 239 |
| mouse_4 | 2 | 101 | 15064 | 2 | 15062 | 6000 | 105 | 1883 | 1883 |
| splice_reconstructed | 3 | 400 | 35715 | 1032 | 34683 | 6000 | 258 | 4512 | 4562 |
| emp_H3 | 2 | 500 | 11971 | 9226 | 2745 | 2745 | 308 | 1497 | 1497 |
| emp_H3K14ac | 2 | 500 | 26438 | 19707 | 6731 | 3000 | 312 | 3305 | 3305 |
| emp_H3K36me3 | 2 | 500 | 27904 | 20386 | 7518 | 3000 | 313 | 3488 | 3488 |
| emp_H3K4me1 | 2 | 500 | 25341 | 18513 | 6828 | 3000 | 312 | 3168 | 3168 |
| emp_H3K4me2 | 2 | 500 | 24545 | 18002 | 6543 | 3000 | 312 | 3069 | 3069 |
| emp_H3K4me3 | 2 | 500 | 29439 | 21543 | 7896 | 3000 | 312 | 3680 | 3680 |
| emp_H3K79me3 | 2 | 500 | 23069 | 17075 | 5994 | 3000 | 313 | 2884 | 2884 |
| emp_H3K9ac | 2 | 500 | 22224 | 16705 | 5519 | 3000 | 311 | 2779 | 2779 |
| emp_H4 | 2 | 500 | 11679 | 8922 | 2757 | 2757 | 307 | 1461 | 1461 |
| emp_H4ac | 2 | 500 | 27275 | 20282 | 6993 | 3000 | 309 | 3410 | 3410 |

Pair-by-pair overlap matrices (dev/test of A vs train of B; equal, revcomp, containment) are in the leakage report. Known limit: partial overlaps (shared k-mers,
adjacent tiled windows) are not removed, so these are in-distribution benchmark numbers, not out-of-distribution evidence.

## 3. Training design and compute plan
* Mixture: class-stratified cap per task from the leakage-filtered pool (seed 3407), shuffled; flat caps (no temperature sampling): default 6,000 rows/task,
  prom_core_all 30,000 (its whole pool of 28,744, so the original task is not starved), EMP 3,000/task. Caps and tiers: `ml/multitask/mixture_config.json`.
* Hyperparameters: LoRA r=64, alpha=64, dropout 0, all attention and MLP projections; lr 2e-4 cosine, 3% warmup; weight decay 0.01; AdamW 8-bit; batch 32; 2 epochs (1 for `minimal`);
  seed 3407; bf16; Unsloth gradient checkpointing; length-grouped batches; max_len 384 (longest prompt in a 400-row sample per task: 335 tokens for emp_*, 271 splice, 213 prom_300;
  the trainer raises instead of truncating). Same pinned stack as run1 (unsloth 2026.11.12, transformers 4.57.6, trl 0.22.2, peft 0.21.2, torch 2.14.1+cu130).
* Final model = the LAST step (no best-checkpoint selection on dev). Checkpoint every 500 steps (about 25 min); adapter checkpoints pulled to this machine at least every 2 GPU hours.
  If the lead cuts the run early, the latest pulled checkpoint is evaluated under the same rules and labelled a partial-schedule checkpoint (the cosine schedule will not have finished).
* Token budget (real Qwen3 tokenizer on the v3 prompts; planning throughput 1,800 tokens/s, run1 measured about 2,050 on this LoRA; `benchmarks/reports/multi/token_budget.json`):
  `full` 140,552 rows, 22.1M tokens/epoch x 2 epochs = **6.84 GPU h (about 15.7 CU)**;
  `core` (no EMP) 4.01 h; `reduced` 4.02 h (about 9.2 CU); `minimal` 2.01 h.
  The core scope (everything except EMP) alone is about 4.01 GPU h, inside the 6 h requested; EMP is added in the same single run only because the full estimate stays inside the 10 GPU-hour authorisation.
* **Tier is chosen by the wall-clock time at which training starts, never by a result:** start on or before Fri 2026-11-27 08:00 local -> `full`; 08:00-11:00 -> `reduced`; 11:00-14:00 -> `minimal`;
  later than 14:00 -> no training, report to the lead. (The lead needs final artefacts by Fri 22:00; after training come dev eval, test eval, merge, GGUF export and parity, about 3-4 GPU hours.)
* Compute cap: 45 CU for this workstream (L4 about 2.3 CU/h). Planned: training 15.7 CU + eval/export/parity about 8 CU + one smoke run and one contingency restart.
  Stop and report if my own accounting (GPU hours x 2.3) reaches 40 CU. Colab balance is shared with workstream D so balance deltas cannot be attributed to this workstream alone.
* Pre-declared single fallback (no other hyperparameter search): if training diverges (NaN loss, or train loss at step 500 higher than at step 100) restart once with lr 1e-4; if it OOMs restart once with batch 16 x grad_accum 2
  (effective batch unchanged). A fallback, if used, is reported with its reason.
* Correctness gates (from `train_sft.py`): LoRA B weights verified changed; saved adapter reloaded, prediction agreement >= 98% on a mixed sample (6 rows per task); no silent truncation;
  test never read or uploaded during training; `run_manifest.json` with package versions, data SHA-256, token counts, GPU, duration. A 30-step smoke run on the VM precedes the main run.

## 4. Decision rules
* **R1 (non-inferiority on the original task).** Multi-task dev MCC on prom_core_all (5,903 rows, identical to run1's dev rows) must be >= run1 dev MCC - 0.01 = **0.6702 - 0.01 = 0.6602**
  (run1 dev MCC 0.6702, `experiments/finetuning/run1_seed3407/run_manifest.json`). If not met, the multi-task adapter does not replace the single-task adapter for prom_core_all; both are reported and may ship together.
  Note: the multi-task model sees 28,744 prom_core_all rows after leakage removal versus 47,073 for run1, so a miss is plausible and will be reported as such.
* **R2 (per-task comparison).** For every task in the final mixture, report dev and test MCC [stratified bootstrap 95% CI, 1,000 resamples] of the multi-task adapter against (a) the 1-6-mer count logistic regression
  (same pipeline as `ml/genelens/baselines.py`, C=0.1, trained on the task's full leakage-filtered pool) with a paired-bootstrap delta CI, and (b) the published DNABERT-2 paper Table 6 values.
  Verdict vs published (point values, mean of 3 seeds, no SD printed): `better` = our CI lower bound > DNABERT-2's value; `worse` = our CI upper bound < it; `on par` otherwise; the best of the 7 listed published models is shown beside it.
  Every task is reported, including losses; none is dropped after seeing results.
* **R3 (test discipline).** The frozen TEST split of each task is scored exactly once for the final adapter (system `multitask_lora_final`) and once for the k-mer baseline (`kmer1-6_logreg_full_pool`),
  only after the dev results are recorded in `benchmarks/reports/multi/multi_comparison_dev.*`. Every access is appended to `benchmarks/reports/multi/test_access_log.jsonl` (append-only; `ml/multitask/access_gate.py` refuses a second access of the same task and system).
  The prom_core_all entry is a NEW access under a new system name; earlier run1/seed/GGUF test accesses are neither repeated nor reused.
  The leakage audit reads test files for sequence matching only (no model sees them) and is not an evaluation.
* **GGUF parity (Phase 4).** Q5_K_M (Q4_K_M if time) must agree with the HF adapter on >= 98% of predictions on a label-stratified dev sample of >= 300 rows per task (all rows if smaller),
  through llama-server with the app's request shape (logit_bias on the digit tokens, n_probs, post_sampling_probs). A task that fails is reported and the pipeline continues.

## 5. Caveats stated in advance
* Published numbers come from different training protocols (per-task specialists, 3 seeds); the comparison is indicative, not a controlled study.
* Test numbers of prom_core_tata/notata are not independent of prom_core_all (same windows); prom_300_* and prom_core_* share TSS neighbourhoods; EMP marks share windows.
* Splice class meanings are inferred from the data; EMP tasks are yeast, not human; the human/mouse TF index-to-experiment mapping is the paper's listed order, unconfirmed for the mirror.
* A multi-task model may lose to per-task specialists on several tasks; that will be reported as measured.

## Amendments
* 2026-11-26 22:36: disclosure, not an amendment. The k-mer baseline DEV numbers (no neural model, no tuning; `benchmarks/reports/multi/baselines_kmer_dev.json`) were being computed on this machine while this file was written; they cannot influence the design above, which contains no k-mer-dependent choices.
* 2026-11-26 23:00 (machine local time): clarification, not a design change. All clock times in this file are the machine's local time, which is UTC+3 (`date` prints TST), not PKT (UTC+5); the tier start-time thresholds (Fri 08:00 / 11:00 / 14:00) are in that same local time, the same clock the lead's Fri 22:00 deadline is read from. Training started 2026-11-26 22:58 local (19:58 UTC) on an L4 (A100 was requested once and returned Service Unavailable), i.e. tier `full`, mixture `ml/multitask/data/mix_full` (train.csv sha256 as listed above).
* Smoke run (30 steps, all correctness gates passed: reload agreement 1.0, peak VRAM 11.5 GB) preceded the main run; no code change was needed after registration.
* **Amendment A1 (2026-11-26 23:50-23:56 local, UTC+3): pre-declared fallback triggered, and tier lowered because of the compute cap.**
  (a) Attempt 1 (tier `full`, lr 2e-4, started 22:58) met the divergence rule of section 3: logged train loss 0.698 at step 100 and 0.704 at step 500 (higher), then it stayed at or above ln 2 = 0.693 with spikes
  (0.967 at step 380, 1.19 later), eval loss at step 500 = 0.7276 (monitor set), through about step 1,100 of 8,786 (grad-norm spikes 5.5, 2.6). It was killed at about 23:52 (about 55 min of GPU time). Its step-500 adapter checkpoint
  (`checkpoints_pulled/ckpt_500.tgz`, sha256 `39cdec553da3d37cd2a27fe2e2e930d6f6b7a1d3670f1f5e08724b2336d3a50e`) and log are kept as evidence; it is not used for any result.
  Fallback applied exactly as declared: restart once with lr 1e-4, everything else unchanged (r=64, alpha=64, batch 32, seed 3407).
  (b) Compute: `colab usage` at 22:42 showed balance 86.57; at 23:53 balance 81.17 with usage rate 10.49 CU/h and 2 active assignments (mine and workstream D's). That is about 5 CU/h per L4 VM, not the 2.3 CU/h in the plan.
  At 5 CU/h the `full` run (about 7.7 h) would cost about 38 CU and leave no room for the 2.5 h of dev eval, test eval, merge, export and parity inside the 45 CU hard cap. Rule applied: the compute cap overrides the start-time tier rule, so the run is restarted
  as tier `reduced` (2 epochs, 87,306 train rows, 5,456 steps, estimated about 4.5 h, about 23 CU). `reduced` and its caps were already registered above; the mixture is built by the same script
  (`ml/multitask/data/mix_reduced/train.csv` sha256 `be38647560cd9bc298b9c279ac01b7a2006230b4cdf4875f6d327e4f290e5d6f`; `dev_monitor.csv` identical to the `full` one). Attempt 2 started 23:56 local (20:56 UTC).
  Any further divergence is reported as a failure of the multi-task recipe; no second fallback exists.
* **Amendment A2 (written 2026-11-27 00:34 local, UTC+3; attempt 3 started 00:35): the pre-registered recipe failed twice; a data-ordering fix is registered before any multi-task dev/test number exists.**
  Attempt 2 (fallback, lr 1e-4, tier `reduced`, started 23:56) was also stuck at chance: logged loss 0.69-0.74 for 500 steps (one spike to 1.00), eval loss at step 500 = 0.7039; it was stopped at about 00:25 (about 35 min GPU).
  Diagnostic (loss only, no dev/test metric): the same code on the three prom_core tasks alone (200 steps, lr 1e-4, r=64) learns normally (loss 0.51 -> 0.45 by step 200, like run1), so the pipeline (prompts, labels, masking, scoring path) is sound
  and the failure is specific to the 27-task mixture. Likely cause: HF `group_by_length` sorts each 1,600-row mega-batch by length, which emits long runs of ONE task family (70 bp / 101 bp / 300 bp / 400 bp / 500 bp tasks have disjoint lengths), so consecutive
  optimizer steps pull the adapter towards one family at a time (a block-ordered curriculum), and the near-chance families (EMP, TF) dominate the noise.
  Change (an ordering/batching fix, not a search over hyperparameters, no result informed it beyond training loss): new `--sampler bucket` in `train_multitask.py` keeps micro-batches homogeneous in token length (cheap padding) but shuffles the micro-batch order globally,
  and each optimizer step accumulates 4 micro-batches (batch 16 x grad_accum 4 = effective batch 64), so every step mixes families. Everything else unchanged: tier `reduced` (same mixture sha256), r=64, alpha=64, lr 1e-4, cosine, 2 epochs, seed 3407, final-step model.
  Stopping rule for this attempt: it is judged by the logged train loss only; if the average loss over steps 100-300 is still >= 0.69 the multi-task recipe is declared failed, GPU use stops, and the failure is reported (no further attempt).
  Attempts 1 and 2 are reported as failed runs. Compute so far (my estimate at 5 CU/h): about 10 CU of the 45 CU cap.
* **Amendment A3 (2026-11-27 01:12 local, UTC+3): VM lost, compute rate corrected, tier restored to `full`.**
  (a) The gl3 VM disappeared from Colab at about 01:00 during attempt 3 (`colab usage` showed only workstream D's A100 as an assignment; the CLI reported "Session 'gl3' not found"). Attempt 3 had run about 26 minutes
  (about step 230 of 2,730) and left no readable loss history; everything on that VM, including the attempt-1/2 logs, is gone (attempt-1's step-500 checkpoint and the loss numbers quoted in A1/A2 survive locally).
  (b) The compute claim in A1(b)/A2 was WRONG and is withdrawn: an L4 costs about 2.33 CU/h (the lead's `colab usage` at 01:07 with only gl3 active: 2.33/hr). The 10.49 CU/h seen earlier was gl3 (2.33) plus workstream D's A100 (about 8.2).
  So the 45 CU cap is about 19 L4 hours, and the compute-based reason for lowering the tier disappears. The original start-time rule (start on or before Fri 08:00 -> `full`) applies again.
  (c) Attempt 3b = tier `full` (mixture `mix_full`, train.csv sha256 as listed at the top), same recipe as A2: `--sampler bucket`, batch 16 x grad_accum 4, lr 1e-4, r=64, alpha=64, 2 epochs (4,392 optimizer steps), seed 3407, final-step model.
  Started 01:12 local (22:12 UTC) on a fresh L4. Stopping rule unchanged: mean training loss over steps 100-300 >= 0.69 -> recipe declared failed, GPU use stops, failure reported.
  Checkpoints every 300 steps, now pulled complete (adapter + optimizer + scheduler + RNG) so a lost VM can resume on a new one (`multi_colab.sh resume-up`).
  Not tried for the multi-task model: one-token-per-base DNA formatting ('A C G T ...'), which workstream D found raises single-task prom_core_all MCC; it would roughly double tokens on the 300-500 bp tasks.
* **Amendment A3b (2026-11-27 01:50 local, UTC+3): second VM loss; same recipe restarted.** Attempt 3b (started 01:12) was lost at about 01:40 (VM reclaimed by Colab, probably because nothing touched the session while I waited; no checkpoint had been written, it was before step 300).
  Attempt 3c: identical recipe and data to A3(c), started 01:49 (22:49 UTC) on a fresh L4 with a detached keepalive (`C:	mp\lead_keepalive.sh gl3 14`) and full checkpoint pulls about every 30 minutes. No parameter changed.
* **Outcome record (2026-11-27 11:30 local, UTC+3), not a design change.** Attempt 3c finished at 10:14 (4,392 steps, final-step model, no checkpoint selection). Dev was scored once for the final adapter on every task
  (`benchmarks/reports/multi/multi_comparison_dev.*`). **R1 FAILED**: multi-task dev MCC on prom_core_all 0.6533 [0.634, 0.672] < threshold 0.6602 (run1 0.6702); the multi-task adapter does not replace the single-task adapter for that task.
  R2 on dev versus the k-mer baseline: better on 17 tasks, on par on 7, worse on 3 (human_tf_2, mouse_0, mouse_3). GGUF Q5_K_M parity: >= 98% on 15 of 27 tasks (lowest 93.0%, emp_H3K4me3).
  **R3: the test split has NOT been scored for any task or system.** The lead's instruction of 2026-11-27 ("test eval only if the dev gates pass") was applied literally after R1 failed; this differs from section 4 above, which scores test once regardless of R1,
  so the single test pass awaits the lead's decision. `test_access_log.jsonl` therefore does not exist yet. When it runs, the rules of section 4 (once per task and system, logged first) apply unchanged.
