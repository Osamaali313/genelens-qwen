---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Base
library_name: peft
pipeline_tag: text-classification
language: en
tags:
  - genomics
  - dna
  - promoter
  - qwen3
  - unsloth
  - lora
  - gguf
  - llama.cpp
---

# GeneLens-Qwen: Qwen3-4B-Base LoRA for human DNA core-promoter classification

**Research use only. Not a medical diagnostic device.**

A specialist model, not a chatbot: LoRA adapters (and merged GGUF exports) that classify a **70 bp human DNA window** as a
core promoter (1) or not (0), trained on the GUE `prom_core_all` benchmark. It runs fully offline in the GeneLens desktop
app (no sequence ever leaves the machine). Built for the Qwen Pakistan Local Hackathon 2026.

## Two variants (same recipe, different input format)

| Variant | Input format | Test MCC, 3 seeds (mean) | Files |
|---|---|---|---|
| **spaced (recommended)** | DNA written one token per base: `A C G T ...` (`genelens-prompt-v2-spaced`) | 0.714 / 0.713 / 0.706 (**0.711**) | adapter `models/adapter_v2_spaced/`, GGUF `genelens-qwen3-4b-promoter-v2-spaced-Q5_K_M.gguf` (+ `.manifest.json`) |
| raw (baseline) | DNA written as one string (`genelens-prompt-v2-raw`) | 0.672 / 0.674 / 0.678 (0.675) | adapter `models/adapter/`, GGUF Q5_K_M |

The only difference is how the sequence is written into the prompt. Everything else (data, LoRA settings, steps) is identical.
Pooled test difference +0.036 [+0.024, +0.048]; a hardware-matched control (one seed) found no detectable hardware effect, so
the gain is attributable to the input format (see Evaluation).

## Intended use and scope

* Benchmark research on promoter classification with a small open LLM, offline local inference demos, and exploring
  promoter-like sequence in the desktop app.
* **Not** for clinical use, variant interpretation, disease prediction, or as evidence of experimental promoter activity.
* Trained and evaluated on one task and one input length (70 bp, ACGT). Other lengths and ambiguous bases are out of
  distribution, and the spaced variant degrades more than the raw one off its training length.

## How to use

Prompt (raw text, no chat template), then read the next token. Both variants share one template; only the `Sequence:` field
differs:

```
Task: classify a 70 bp human DNA sequence. 1 = core promoter, 0 = not a core promoter.
Research use only; not a medical diagnosis.
Sequence: <SEQUENCE FIELD>
Label:
```

* raw: `<SEQUENCE FIELD>` = `GGCGCGCCCGGC...` (the 70 bp string)
* spaced: `<SEQUENCE FIELD>` = `G G C G C G C C C G G C ...` (bases separated by single spaces)

There is no trailing space or newline after `Label:`. The model answers with one token, `0` (id 15) or `1` (id 16). The score is
the softmax over those two logits (a model preference score; on the benchmark it is roughly calibrated, ECE 0.025 for the raw
variant, but it is **not a fitted probability** and should not be expected to hold off-distribution). Using the wrong format
for a variant silently destroys accuracy, so the desktop app records the prompt version in a small manifest next to each model
file and refuses a model whose format it cannot determine. Exact scoring code and a worked example:
`docs/PROMPT_FORMATS.md`, `ml/genelens/prompts.py`, `ml/genelens/hf_scoring.py`.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Base", torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "OsamaAli313/genelens-qwen3-4b-promoter", subfolder="spaced/adapter").eval()
```

The weights live on Hugging Face (`OsamaAli313/genelens-qwen3-4b-promoter`: `spaced/` and `raw/` folders, each with `adapter/`
and `gguf/`); this repository holds the code, evidence and the local copies of the adapters.

## Training

| | |
|---|---|
| Base model | `Qwen/Qwen3-4B-Base` (via `unsloth/Qwen3-4B-Base`) |
| Method | Unsloth bf16 LoRA, rank 32, alpha 32, dropout 0, all 7 attention/MLP projections (66.1M trainable of 4.09B) |
| Loss | cross-entropy on the single answer token (prompt masked) |
| Data | GUE `prom_core_all`, train split after removing exact overlaps with dev/test: 47,072 windows |
| Optimiser | `adamw_8bit`, lr 2e-4 cosine, warmup 5%, weight decay 0.01, batch 32, 2 epochs (2,942 steps), seed 3407 |
| Hardware | raw: Google Colab NVIDIA L4, 84 minutes. spaced: NVIDIA A100 40 GB, about 30 minutes (and a raw control on the same A100) |
| Software | Unsloth 2026.11.12, transformers 4.57.6, trl 0.22.2, peft 0.21.2, torch 2.14.1+cu130 |

The spaced format was a single pre-registered candidate (`experiments/finetuning/run_v2_PREREGISTRATION.md`, written before any
run), accepted on the dev split by a rule fixed in advance (at least +0.015 MCC with the paired interval excluding 0) and then
scored once per seed on the frozen test split.

## Evaluation (frozen published test split, 5,920 windows, each model scored once)

Primary metric: Matthews correlation coefficient (MCC), stratified bootstrap 95% CIs.

| System | MCC [95% CI] | Accuracy | AUROC |
|---|---|---|---|
| Majority class | 0.000 | 0.499 | - |
| GC-content logistic regression | 0.363 [0.339, 0.386] | 0.681 | 0.725 |
| 1-6-mer logistic regression | 0.560 [0.539, 0.581] | 0.780 | 0.860 |
| Qwen3-4B-Base zero-shot (this prompt, a general-purpose LM) | 0.092 [0.069, 0.115] | 0.512 | 0.609 |
| LoRA, raw input (seed 3407) | 0.672 [0.653, 0.691] | 0.836 | 0.916 |
| **LoRA, spaced input (seed 3407)** | **0.714 [0.695, 0.731]** | **0.857** | **0.934** |

Seeds (each scored once): raw 0.672 / 0.674 / 0.678; spaced 0.714 / 0.713 / 0.706 (mean 0.711, SD 0.005). Every spaced seed beats
every raw seed; paired differences +0.042, +0.038, +0.027 (all intervals exclude 0), pooled +0.036 [+0.024, +0.048].
**Hardware-matched control:** the raw recipe retrained on the same A100 scores 0.679 (+0.007 versus the L4 run, interval
-0.003 to +0.018); spaced beats that control by +0.035 [+0.021, +0.049]. Published specialist DNA models score roughly 64-73
MCC on this task, so the spaced variant is at the **upper end of that range, not clearly above it**; published protocols
differ. Details: `benchmarks/reports/seed_summary_v2.md`, `benchmarks/reports/model_v2_report.md`.

Behavioural controls (120 dev windows, shipped GGUF): shuffling the bases inside each window drops MCC from 0.734 to 0.250
(spaced) and from 0.651 to 0.349 (raw), so the model uses sequence order and not only composition.

### GGUF exports (llama.cpp v1.0.0 / b12359)

**Spaced, Q5_K_M (the only quantization produced for this variant):** 2.89 GB, SHA-256
`7a74b48ad784b129de5616b399591d0836bdec7740c203e34e1fa3a49e698038`. Through the app's own `llama-server` request on 300
stratified dev windows: 98.67% agreement with the full-precision model (the bar fixed in advance was 98%), z correlation
0.9995. The sample is small, so this supports "passes the bar" and nothing stronger. Costs: each window is about 1.2x slower
than the raw variant (110 prompt tokens against 72-81; measured range 1.11-1.36x).

**Raw, five quantizations**, scored on the full frozen test split (HF bf16 MCC 0.6721; rule: MCC drop <= 0.01 and >= 98%
agreement):

| File | Size | Test MCC | Agreement with HF | Passes |
|---|---|---|---|---|
| F16 | 8.05 GB | 0.6727 | 99.3% | yes |
| Q8_0 | 4.28 GB | 0.6737 | 99.5% | yes |
| Q6_K | 3.31 GB | 0.6723 | 99.0% | yes |
| Q5_K_M (recommended) | 2.89 GB | 0.6769 | 99.1% | yes |
| Q4_K_M | 2.50 GB | 0.6752 | 98.4% | yes |

## Limitations and risks

* **In-distribution benchmark**: about 28% of test windows share an exact 24-mer with a training window, and near-duplicate
  neighbours are usually labelled oppositely. The model is actually *worse* on windows that resemble the training set (raw:
  MCC 0.71 with no shared 24-mer, 0.52 with 16 or more), so the overlap does not inflate the score, but this is not evidence of
  generalisation to new genomic loci, species, or assay-defined promoters.
* **Not validated on genome scans.** It was trained and tested on balanced 70 bp windows (50% promoters). At genome-scale base
  rates expect many false positives (the long-sequence Scan view in the app says so).
* **Weak slices:** windows above 70% GC (MCC 0.40, undefined above 80%); input off the training length; garbage input
  (for example 2000 N's) is scored confidently, which is why the app flags out-of-distribution input.
* **A specialist, not a general model:** a transcription-factor binding window is called "promoter" about 80% of the time
  (AUROC about 0.40) and mouse windows are near chance; the model does not transfer to other genomic tasks.
* The spaced variant needs its own input format, is about 1.2x slower per window, and has only a Q5_K_M export.
* Showing the model labelled examples inside the prompt made it worse in every arm tested (-0.11 to -0.30 MCC): do not do it.
* Zero-shot baseline uses a prompt the base model was not trained for; it is a floor, not a tuned baseline. Frontier chat
  models were not evaluated.
* **Data licence:** GUE has no stated licence; the data is not redistributed and no training data is included here. Resolve
  this before any commercial use.

## Licence and attribution

Apache-2.0, inherited from Qwen3-4B-Base. This repository's weights are a **modified derivative** (LoRA fine-tunes; merged
GGUF exports) of Qwen3-4B-Base; keep the Apache-2.0 notice. Cite DNABERT-2 (Zhou et al., 2023) for the GUE benchmark and
EPDnew for the promoter annotations.
