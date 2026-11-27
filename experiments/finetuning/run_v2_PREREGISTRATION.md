# run_v2 pre-registration (one candidate, dev-only selection)

Written 2026-11-26 21:43 +03:00 (18:43 UTC), BEFORE any v2 training, scoring or smoke run exists. Workstream D.
Nothing below may be edited after the first v2 run starts; deviations go into the report as deviations.

## Reference

run1 (`experiments/finetuning/run1_seed3407`, seed 3407, 2 epochs, lr 2e-4, r=32, raw sequence): full clean dev
(5,903 rows) MCC **0.670197**, accuracy 0.834999, AUROC 0.912687 (recomputed today from `dev_predictions_tuned.csv`,
pred = z > 0). Seed replicates on the frozen test split differ by SD about 0.003 MCC (`benchmarks/reports/seed_summary.md`).

## Budget and scope (revised by the lead: ONE candidate)

* Workstream D hard cap: **25 CU in total** for everything (Job 1 + Job 1b + Job 2 + any follow-up). Planned split:
  Job 1 <= 2 CU, Job 1b <= 7 CU, Job 2 <= 8 CU, accepted-candidate follow-up (test scoring, GGUF, parity) <= 4 CU,
  reserve 4 CU. `colab usage` is checked before and after every phase; any phase that would exceed its share is stopped.
* Job 2 training is aborted if its wall time passes 3.0 h on an L4 (run1 took 88 min at ~78 tokens per example; this
  candidate has ~111 tokens, so about 2 h is expected).
* VM is released (`colab stop -s gl2`) between jobs. Workstream E's paths are not touched.
* One run, seed 3407, no tuning, no second attempt, no checkpoint picking beyond the existing lowest-dev-loss rule.

## The single candidate: "v2-spaced" (one token per base)

Identical to run1 in every hyper-parameter (Qwen3-4B-Base, Unsloth bf16 LoRA r=32 alpha=32, 2 epochs, lr 2e-4 cosine,
batch 32, 7 target modules, seed 3407, max_len 256, same train/dev files, same prompt template and label-token loss).
The ONLY change is `--seq_format spaced`: the sequence field is written as `A C G T ...` (bases separated by single
spaces) in training and scoring. Implemented in `ml/training/seqformat.py` and the `--seq_format` flag of
`ml/training/train_sft.py` (default `raw`, so the primary code path keeps its behaviour; the 43 existing tests still pass).

Evidence for choosing it (measured today with the Qwen3-4B-Base tokenizer):

* Raw BPE turns a 70 bp window into 32-41 tokens (mean 36.5) of arbitrary 1-3 base pieces (`CAT|AT|AT|AT|GT|G|AT|...`),
  and the split of the same motif depends on its offset. Spaced input gives exactly 70 tokens, one per base, in every row
  (full prompt 111 tokens, far below max_len 256).
* `research/GENOMICS_RESEARCH.md` section 5.2: "Tokenisation is the main risk ... Avoid default BPE of raw DNA strings";
  nucleotide-level tokenisation of the same architectures scored about 69-71 MCC versus 44-48 with BPE (arXiv 2606.30140,
  [PAGE] tag in that file, i.e. summarised by a fetch tool, not verified against the PDF). Caveat: those are from-scratch
  small models, so transfer to a pretrained LLM is unproven.
* run1's eval loss has flattened (0.381 at epoch 1.5, 0.380 at 1.75, 0.379 at 2.0; train loss about 0.31) with no
  overfitting signal, so more epochs or a lower lr have no supporting evidence (this rules out the "3 epochs, lr 1e-4,
  r=64" variant for now).
* Published results saturate at 63-73 MCC across very different sizes (HybriDNA 300M 68.4 / 3B 69.0 / 7B 66.5), so scale
  alone is not expected to help.

Not chosen and not run: Qwen3-8B-Base (bf16 needs about 22 GB on a 22.5 GB L4 per Unsloth's own table, so it would need
4-bit, changing two factors at once, at roughly 2x the cost); (b) 3 epochs / lr 1e-4 / r=64; (c) label-only/auxiliary-loss
variants; reverse-complement augmentation. On RC augmentation: `data/DATASET_AUDIT.md` and `research/GENOMICS_RESEARCH.md`
section 3.2 find ZERO exact reverse-complement duplicates within or across splits; the "opposite-label neighbours" finding is
about forward-strand 35-mer siblings (negatives derived from positives), not reverse complements. The conclusion still
holds (promoter signals are strand-specific, so RC is not label-preserving) and RC augmentation is NOT used.

Consequence if accepted (stated now so it cannot be a surprise): the model would require the spaced input format. The
app, `ml/genelens/prompts.py`, `score_gguf.py`, and the desktop runtime all build the raw prompt, so shipping it needs a
prompt-version change owned by other workstreams. Accepting here means "better on dev by the rule below", not "ready to ship".

## Acceptance rule (single, not loosenable)

v2-spaced is **accepted** only if BOTH hold on the full clean dev split (5,903 rows, `dev_predictions_tuned.csv`-style
output of the same `train_sft.py` run, pred = z > 0):

1. dev MCC(v2) - dev MCC(run1) >= **+0.015**, with run1 fixed at 0.670197 (so v2 dev MCC >= 0.685197); and
2. the paired stratified bootstrap 95% CI of the dev MCC delta (`ml/genelens/metrics.py paired_bootstrap_delta`,
   reps 2000, seed 3407, run1 as A and v2 as B) has a lower bound > 0.

Tightening beyond the suggested rule: the run must also pass the existing training gates (LoRA weights moved, adapter
reload agreement >= 98%, loss finite); a run that fails a gate is rejected, not repeated. Otherwise it is **rejected**,
and that is reported as a valid outcome. No rule change after seeing any v2 number.

## What happens in each case

* Rejected: the frozen test split is NOT scored for v2 (no entry is added to `test_access_log.jsonl`); the run, its log and
  predictions are kept; the report says so.
* Accepted: score the frozen test split ONCE under the unique name `tuned_v2_test` (all earlier access-log entries remain;
  `score_split.py` has no format option and is not mine, so a wrapper in `ml/training/` applying `seqformat` with the same
  logging/refusal logic is used); then export GGUF Q5_K_M, score through llama-server on a dev subset for parity (agreement
  >= 98% with the HF model; the server prompt must use the spaced format), and download only adapter, run manifest, train
  log, predictions and the Q5_K_M GGUF to `experiments/finetuning/run_v2*/` and `models/gguf_v2/`. Nothing in `models/gguf`
  or `models/adapter` is replaced; the lead decides.

## Pre-flight

A 30-step smoke run (`--smoke`, `--seq_format spaced`) precedes the real run to check memory and that spaced tokens are
as measured; it is a pipeline check, not a result, and is not used for any decision.

## Status at time of writing

Colab CLI authentication in WSL has expired ("Reauthentication is needed"); no GPU session exists. The pre-registration
is written first so that whatever is run later is bound by it.
