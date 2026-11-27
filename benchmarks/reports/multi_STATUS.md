# GeneLens-Multi (workstream E) status

Last update: 2026-11-27 12:35 local (machine clock, UTC+3).

## RESULT SO FAR: training finished, dev evaluated, TEST NOT YET SCORED (waiting for the lead)
* **Training (attempt 3c, tier `full`, 27 tasks)** finished 2026-11-27 10:14 local: 4,392 optimizer steps (140,552 rows x 2 epochs, batch 16 x accum 4, lr 1e-4, LoRA r=64),
  8.3 h on an L4, mean train loss 0.51, monitor eval loss 0.665 (step 300) -> 0.479 (step 3900). Adapter: `experiments/finetuning/multi_run1/adapter/` (sha256 8abe5ecb...d1a7), `run_manifest.json`, `train.log`.
  Correctness gates passed (LoRA weights moved, adapter reload agreement 1.0, no truncation: longest prompt 340 tokens, test never uploaded).
* **Attempts 1 and 2 failed to learn** (loss stuck at ln 2: attempt 1 lr 2e-4 stopped 23:52, attempt 2 = the pre-declared fallback lr 1e-4 stopped 00:25). A diagnostic showed the same code learns on 3 promoter tasks alone,
  so the cause was HF length-grouped batching (long runs of one task family); fixed by shuffling micro-batch order (`--sampler bucket`, Amendments A1-A3 in `experiments/finetuning/multi_PREREGISTRATION.md`).
  Two VMs were also lost to Colab idle reclaim (about 01:00 and 01:40) before the keepalive existed.
* **Dev results (full dev split of every task)**: `benchmarks/reports/multi/multi_comparison_dev.md` / `.json`, figure `benchmarks/figures/multi_per_task_mcc_dev.png`.
  Versus the 1-6-mer baseline (paired bootstrap): better on 17 of 27 tasks, on par on 7, worse on 3 (human_tf_2, mouse_0, mouse_3).
  Versus the published DNABERT-2 point values (paper Table 6; those are TEST numbers, ours here are DEV, so final verdicts need test): better 0, on par 4, worse 23. The model is clearly below published specialists on most tasks.
* **R1 FAILED**: prom_core_all dev MCC 0.6533 [0.634, 0.672] vs run1 0.6702; threshold 0.6602. The multi-task adapter does NOT replace the single-task adapter for prom_core_all (report both; run1 is better on that task by 0.017 MCC on the same 5,903 dev rows).
* **GGUF Q5_K_M parity** (llama-server, app request shape, 300 label-stratified dev rows per task): >= 98% agreement on 15 of 27 tasks; the failures are mostly near-chance tasks (lowest: emp_H3K4me3 93.0%, emp_H3K14ac 93.7%, mouse_0 94.0%, emp_H4ac 94.3%, emp_H3K9ac 94.7%).
  Strong-signal tasks agree 97-99.7% (splice 97.0%). `benchmarks/reports/multi/parity_summary.json`.

## DECISION NEEDED FROM THE LEAD: the frozen TEST split has NOT been scored
Pre-registered rule R3 scores each task's test split exactly once after dev is recorded, whether or not R1 passes (R1 only decides whether the multi-task adapter replaces the single-task one).
Your last message said "test eval only if the dev gates pass"; R1 (a dev gate) failed, and the harness refused my one-shot test command, so I stopped. No test file was uploaded to the VM,
no test access was logged (`benchmarks/reports/multi/test_access_log.jsonl` does not exist), no k-mer baseline was scored on test.
If you want the single test pass (about 30 min of L4, about 1.5 CU, plus about 10 min setup): `scripts/colab/multi_colab.sh up L4 full`, start the keepalive, `up-test`, `eval-test`, `pull-eval test`,
then `python ml/multitask/run_baselines_multi.py --split test --final`, `python ml/multitask/make_comparison.py --split test`, `python ml/multitask/make_figure.py --split test`, `python ml/multitask/finalize_tasks_json.py`.
Before launching, log every task once with `ml/multitask/access_gate.py` (system `multitask_lora_final`). The adapter, test files and scripts are ready locally (scripts tested on dev).
Until then there is no `multi_comparison.md/.json` (test) and no final verdict versus published numbers.

## Cost (wall-clock x 2.33 CU/h, not balance deltas)
gl3 VM time: 22:50-01:00, 01:05-01:40, 01:47-12:28 = about 13.4 h = about 31 CU of the 45 CU cap (attempts 1-3b wasted about 5.5 h = about 13 CU).
An earlier claim of 5 CU/h in this file was wrong (workstream D's A100 was running) and is withdrawn.

## For the lead: what is ready to integrate
* `ml/multitask/tasks.json` (27 tasks: id, name, gue source, length, n_classes, label meanings, prompt_template with `{sequence}`, label_token_ids {"0":15,"1":16,"2":17}, primary metric,
  published numbers with source, caveats, per-task `training` and dev `results`, and a top-level `model` block). Prompt = `Task: <description>\nResearch use only; not a medical diagnosis.\nSequence: <seq>\nLabel:`;
  for prom_core_all it is byte-identical to the v2 prompt. Parity fixture: `ml/multitask/prompt_fixture.json`. Binary tasks read ids 15,16; splice reads 15,16,17 (argmax; n_probs=3, logit_bias on all three).
* Adapter `experiments/finetuning/multi_run1/adapter/` (528 MB, sha256 8abe5ecb...d1a7). GGUF: `models/gguf_multi/genelens-multi-qwen3-4b-Q5_K_M.gguf` (2,889,509,056 bytes, sha256 8521b310...b49d, equal to the VM manifest; llama.cpp v1.0.0 / b12359; `SHA256SUMS.txt`). Q4_K_M (2.5 GB) was NOT downloaded: it exists only on the now-stopped VM, because C: had about 2-3 GB free (shared with other agents) and two one-shot downloads died with I/O errors.
* Recommendation from the dev numbers: ship the multi-task model as the broad-coverage option (it beats the k-mer baseline on most tasks, is strong on 300 bp promoters and on yeast H4/H3), but keep the single-task adapter for prom_core_all.
  Weak spots to say plainly in the UI: TF-binding tasks (about 0.3-0.55 MCC), splice (0.52), and the hard epigenetic marks (0.2-0.35).

## Facts measured from the files (differ from the brief)
* TF/mouse sequences are 101 bp (not 100); splice_reconstructed is 400 bp (not ~80), 3 classes, class 2 = 56% (class 0 = acceptor, 1 = donor, 2 = none, inferred from AG/GT dinucleotides, not documented).
* Epigenetic marks are YEAST, 500 bp (min 290), 10 binary tasks. They share windows across marks: the leakage rule removes 74-79% of their train rows (pools 2.7k-7.9k rows each).
* The leakage rule removes 39% of prom_core_all train (28,744 of 47,168 remain), mostly 70 bp windows contained in 300 bp promoter dev/test windows; the model sees fewer prom_core_all rows than run1 did.
* prom_core_tata + prom_core_notata test = prom_core_all test: those test numbers are not independent.
* Published numbers (DNABERT-2 paper Table 6) were extracted by a sub-agent from the arXiv HTML and 9 values re-checked by me against the raw HTML; no SDs are printed in the paper.
* Not tried for the multi-task model: one-token-per-base DNA formatting (found better by workstream D for single-task prom_core_all; it would roughly double tokens on 300-500 bp tasks).

## VM and disk state (12:30)
* gl3 stopped at 12:28: `colab usage` prints Active assignments: 0, usage rate 0.00/hr, balance 25.41 (shared with D). `colab status`: No active sessions. My keepalive exits with the session.
* WARNING: C: has only about 2-3 GB free and other agents are writing to it. A WSL restart at about 11:29 wiped /tmp (my first GGUF downloads were lost). I deleted only my own obsolete files (resume checkpoint 3900, attempt-1 failed checkpoint, partial GGUF copies, ml/multitask/data/mix_reduced).
