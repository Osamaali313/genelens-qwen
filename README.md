<div align="center">

# GeneLens-Qwen

### A DNA specialist you can run on your own laptop, offline.

**Qwen3-4B-Base, fine-tuned with Unsloth LoRA to recognise human core promoters, shipped as a quantized GGUF and a private Electron desktop app.**

![License](https://img.shields.io/badge/license-Apache--2.0-059669)
![Base model](https://img.shields.io/badge/base-Qwen3--4B--Base-10B981)
![Test MCC](https://img.shields.io/badge/test%20MCC-0.711%20(3%20seeds)-059669)
![Zero-shot MCC](https://img.shields.io/badge/zero--shot%20MCC-0.092-94A3B8)
![Offline](https://img.shields.io/badge/runs-100%25%20offline-0F172A)
![Research use only](https://img.shields.io/badge/use-research%20only-B45309)

[Model on Hugging Face](https://huggingface.co/OsamaAli313/genelens-qwen3-4b-promoter) ·
[Windows installer](https://github.com/Osamaali313/genelens-qwen/releases) ·
[Results](#3-results) ·
[Architecture](#5-architecture) ·
[Testing](#11-testing-and-evidence) ·
[Limitations](#13-limitations-stated-plainly)

*Built for the Qwen Pakistan Local Hackathon 2026.*

</div>

> **Research use only. Not a medical device.** The model solves one benchmark task: is a 70 bp window of human DNA a core
> promoter or not? It says nothing about disease, variants or experimental promoter activity.

---

## Contents

1. [At a glance](#1-at-a-glance)
2. [Why a specialist, and why local](#2-why-a-specialist-and-why-local)
3. [Results](#3-results)
4. [Before and after, on sequences the model never saw](#4-before-and-after-on-sequences-the-model-never-saw)
5. [Architecture](#5-architecture)
6. [The desktop app](#6-the-desktop-app)
7. [Use cases and user stories](#7-use-cases-and-user-stories)
8. [Flows](#8-flows)
9. [Models and files](#9-models-and-files)
10. [Quickstart](#10-quickstart)
11. [Testing and evidence](#11-testing-and-evidence)
12. [Security and privacy](#12-security-and-privacy)
13. [Limitations, stated plainly](#13-limitations-stated-plainly)
14. [Roadmap](#14-roadmap)
15. [Repository map](#15-repository-map)
16. [FAQ](#16-faq)
17. [Licence, citations, credits](#17-licence-citations-credits)

---

## 1. At a glance

| | |
|---|---|
| **What it is** | A fine-tuned Qwen3-4B-Base that reads a 70 bp human DNA window and answers `1` (core promoter) or `0`. A desktop app wraps it with long-sequence scanning, batch analysis and a local learning loop. |
| **The headline number** | Test MCC **0.711** (3 seeds, DNA written one token per base) against **0.092** for the same base model used zero-shot, and 0.560 for the best classical k-mer baseline. Frozen test split, scored once per model. |
| **Where that sits** | The upper end of the published specialist range (about 0.64 to 0.73 MCC). **Not clearly above it.** This is not a state-of-the-art claim. |
| **Privacy** | No sequence ever leaves the machine. No telemetry, no cloud fallback, no model downloads from inside the app. The shipped engine listens on loopback only. |
| **Size and speed** | 2.89 GB (Q5_K_M). About 3 to 6 seconds per 70 bp window on a 4 to 6 thread laptop CPU. No GPU needed. |
| **Training** | Unsloth bf16 LoRA (r=32, 66.1M trainable of 4.09B parameters), 2 epochs on 47,072 windows, Google Colab (L4 and A100). |
| **Tested** | 447 TypeScript tests, 97 Python tests, a 28-check engine stress suite, real-window UI, layout and failure-mode suites on the installed Windows build, and an independent security review with findings fixed. |
| **Platforms** | Windows installer built and verified. macOS build is defined in CI and has **never been run**. The installer is unsigned. |
| **Where things live** | **This repo (GitHub):** the desktop app, source, tests, benchmarks, evidence, installer on [Releases](https://github.com/Osamaali313/genelens-qwen/releases/tag/v0.1.0). **[Hugging Face](https://huggingface.co/OsamaAli313/genelens-qwen3-4b-promoter):** the model itself (LoRA adapters and Q5_K_M GGUF, spaced and raw) with its model card. |
| **Mission** | This is the prototype of a pipeline for sequences longer than 2,000 bp. See the [roadmap](#14-roadmap). |

![Test MCC with 95% confidence intervals](docs/figures/fig01_test_mcc.png)

---

## 2. Why a specialist, and why local

**The problem.** Someone exploring genomic sequence often wants a quick, private second opinion on a stretch of DNA: does
this look like a promoter? General chat assistants are excellent at general work, but this narrow task is not what they were
trained for, and pasting unpublished sequence into a hosted service is not always allowed.

**The idea.** Do one job precisely and do it where the data lives. GeneLens is not a chatbot and is not a competitor to
general-purpose assistants. It is a small specialist with a measured scorecard.

### Background for readers new to the field

| Term | Plain meaning |
|---|---|
| **DNA window (bp)** | A short stretch of DNA written as the letters A, C, G, T. Here, 70 base pairs. |
| **Core promoter** | The short DNA region around where a gene starts being read. Finding these is a standard sequence-analysis task. |
| **GUE `prom_core_all`** | A public benchmark of 70 bp windows labelled promoter or not, from the DNABERT-2 benchmark suite. Balanced 50/50. |
| **MCC** | Matthews correlation coefficient: 0 is chance, 1 is perfect. Used because it stays honest on any class balance. |
| **LoRA** | A way to fine-tune a large model by training small add-on matrices instead of all the weights. |
| **GGUF / Q5_K_M** | A single-file model format for llama.cpp, compressed to about 5 bits per weight so it fits on a laptop. |
| **Frozen test split** | Rows set aside and never used for training or tuning. Here each model is scored on it **once**, and the access log is checked by a test. |

---

## 3. Results

Measured on the GUE `prom_core_all` published test split (5,920 windows). Primary metric MCC with stratified bootstrap 95%
intervals. Source: [`benchmarks/reports/final_comparison.md`](benchmarks/reports/final_comparison.md).

| System | MCC [95% CI] | Accuracy | AUROC |
|---|---|---|---|
| Majority class | 0.000 | 0.499 | - |
| GC-content logistic regression | 0.363 [0.339, 0.386] | 0.681 | 0.725 |
| 1 to 6-mer logistic regression | 0.560 [0.539, 0.581] | 0.780 | 0.860 |
| Qwen3-4B-Base, zero-shot (the "before") | 0.092 [0.069, 0.115] | 0.512 | 0.609 |
| Qwen3-4B-Base + LoRA, raw string input (seed 3407) | 0.672 [0.653, 0.691] | 0.836 | 0.916 |
| **Qwen3-4B-Base + LoRA, spaced input (seed 3407, recommended)** | **0.714 [0.695, 0.731]** | **0.857** | **0.934** |

Three seeds per recipe, each scored once: raw 0.672 / 0.674 / 0.678 (mean 0.675), **spaced 0.714 / 0.713 / 0.706 (mean 0.711,
SD 0.005)**.

### The one change that mattered: write the DNA one token per base

Both recipes use the same data, the same LoRA settings and the same number of steps. Only the way the sequence is written into
the prompt differs:

| Raw string | Spaced (recommended) |
|---|---|
| `GGCGCGCCCGGC...` | `G G C G C G C C C G G C ...` |

The change was a single candidate **pre-registered before any run** ([`run_v2_PREREGISTRATION.md`](experiments/finetuning/run_v2_PREREGISTRATION.md)).

| Evidence | Result |
|---|---|
| Dev split (selection rule fixed in advance) | MCC 0.7198 vs 0.6702, paired difference +0.050 [+0.034, +0.065]; rule met |
| Frozen test, 3 seeds each | every spaced seed beats every raw seed; pooled **+0.036 [+0.024, +0.048]** |
| Hardware control | the raw recipe retrained on the **same A100** scores 0.679 (+0.007 vs the L4 run, no detectable hardware effect); spaced beats that control by **+0.035 [+0.021, +0.049]** |
| GGUF export, through the app's own request | 98.67% agreement with the full-precision model on 300 dev windows (bar: 98%) |

![Hardware-matched control](docs/figures/fig14_hardware_control.png)

*Hypothesis, not proof:* the tokenizer splits a raw 70 bp string into about 36 irregular pieces, while the spaced form gives
exactly one token per base. The data show the effect, not the mechanism. Cost: about 1.2x slower per window, and the model is
worse off its training length.

### Where this sits in the literature

Published specialist DNA models score roughly **64 to 73 MCC** on this task (DNABERT-2 69.4, Nucleotide Transformer 70.3,
DNABERT 70.9, HyenaDNA and Caduceus 64 to 66; see [`research/GENOMICS_RESEARCH.md`](research/GENOMICS_RESEARCH.md)). GeneLens is
**in that band, at its upper end, not clearly above it**, and published protocols differ slightly. Frontier chat models were
**not tested**, and nothing here makes a claim about them.

### Quantization

Every GGUF was scored through `llama-server` with the exact request the app sends. Rule fixed in advance: MCC drop of at most
0.01 and at least 98% agreement with the full-precision model.

| GGUF (raw recipe) | Size | Full-test MCC | Agreement with HF |
|---|---|---|---|
| F16 | 8.05 GB | 0.6727 | 99.3% |
| Q8_0 | 4.28 GB | 0.6737 | 99.5% |
| Q6_K | 3.31 GB | 0.6723 | 99.0% |
| **Q5_K_M (shipped)** | **2.89 GB** | **0.6769** | **99.1%** |
| Q4_K_M | 2.50 GB | 0.6752 | 98.4% |

Only Q5_K_M is retained and published for each variant; the rest lived on a temporary Colab VM and can be regenerated with
[`scripts/colab/convert_quantize.py`](scripts/colab/convert_quantize.py).

### Where it is weak (on the record)

![Where the model is weaker](docs/figures/fig09_where_it_fails.png)

* About 28% of test windows share an exact 24-mer with a training window, and the model is actually **worse** on those
  (MCC 0.52 with 16 or more shared 24-mers vs 0.71 with none). The overlap does not flatter the score, but this is still an
  in-distribution benchmark.
* Windows above 70% GC score MCC 0.40.
* Shuffling the bases inside a window drops MCC from 0.651 to 0.349: the model uses order, not just composition.

All figures are regenerated from measured files by `scripts/make_figures.py`; see [`docs/FIGURES.md`](docs/FIGURES.md).

---

## 4. Before and after, on sequences the model never saw

The benchmark numbers above use a held-out split. To show the same thing on a concrete case, we used **public sequence from
outside GUE**: 70 bp windows from the human reference genome (GRCh38, fetched from Ensembl), checked to share **no 24-mer** with
any training, dev or test window. Same prompt, same readout; only the weights differ.

| Window | Truth (by construction) | Base Qwen3-4B-Base | GeneLens (spaced Q5_K_M) |
|---|---|---|---|
| FOXP2 promoter: annotated transcription start site, -34 to +35 | promoter | says `0`, P("1") = 0.41 (wrong) | **`1`, P("1") = 0.64 (right)** |
| FOXP2 intron: 3 kb inside the gene | not a promoter | says `0`, P("1") = 0.35 (right) | **`0`, P("1") = 0.08 (right)** |
| SOX2 promoter: annotated transcription start site | promoter | says `0`, P("1") = 0.41 (wrong) | `0`, P("1") = 0.27 (**wrong**) |

What this shows: the base model's two-way score barely moves (0.35 to 0.41 for every window), while the tuned model's score
separates the cases. In plain generation the base model writes `0` every time and, on two of the three windows, keeps going
by repeating the prompt template (another `Sequence:` line): it is continuing a pattern, not answering. What it does not show: three windows are an illustration, not evidence. The
tuned model misses the SOX2 promoter, and we leave that in. The "truth" labels are annotation-based (the intron could in
principle host an alternative promoter). The evidence is the 5,920-window benchmark above. Scripts and raw outputs:
[`docs/BEFORE_AFTER.md`](docs/BEFORE_AFTER.md).

---

## 5. Architecture

![System architecture](docs/diagrams/01-architecture.svg)

| Layer | Technology | Responsibility |
|---|---|---|
| Renderer | React 19, TypeScript, Tailwind 4 | UI only. Sandboxed, context-isolated, CSP with `connect-src 'none'`. |
| Bridge | Typed IPC, 31 methods, zod schemas | The only way the UI reaches the system. Every payload is validated. |
| Main process | Electron 45, TypeScript | Model manager (SHA-256 and manifest checks), scan engine, batch, learning loop, CSV export. |
| Engine | llama.cpp (b12359) `llama-server` | Runs the GGUF on CPU, bound to `127.0.0.1` with a per-launch API key. |
| Model | Qwen3-4B-Base + LoRA, Q5_K_M GGUF | One-token answer (`0` or `1`); score is a softmax over those two logits. |

![Privacy and trust boundary](docs/diagrams/05-privacy-boundary.svg)

### A request, step by step

```mermaid
sequenceDiagram
    participant U as You
    participant R as Renderer (sandboxed)
    participant M as Main process
    participant L as llama-server (127.0.0.1)
    U->>R: paste a 70 bp sequence
    R->>M: analyze(sequence) over typed IPC
    M->>M: validate, read the model manifest, build the prompt
    M->>L: POST /completion (logit bias on tokens "0" and "1")
    L-->>M: probabilities for the two answer tokens
    M-->>R: label, score, latency, out-of-distribution flags
    R-->>U: result card with caveats
```

### How the model was built

![Training and evaluation pipeline](docs/diagrams/02-training-eval-pipeline.svg)

---

## 6. The desktop app

**GeneLens Desktop** is the product around the model: a private, offline Windows app. This repository holds the app, its tests and
its source; the **model weights live on Hugging Face**.

> **Connected pieces:** 🧬 [Model, adapters and GGUF on Hugging Face](https://huggingface.co/OsamaAli313/genelens-qwen3-4b-promoter) ·
> 💻 [Windows installer on GitHub Releases](https://github.com/Osamaali313/genelens-qwen/releases/tag/v0.1.0) ·
> 📂 source in [`desktop/`](desktop/)
>
> Install the app, download the GGUF **and its `.manifest.json`** from Hugging Face, then use **Models > Import**. The app verifies
> the checksum and never downloads anything itself.

| Analyze: label, score, latency | Composition: GC content and base counts |
|---|---|
| ![Analyze view with a scored sequence](docs/screenshots/model-loaded_analyze-result-score-1280x820.png) | ![Composition tab](docs/screenshots/model-loaded_analyze-result-composition-1280x820.png) |

| Scan: any length, cost shown first | Scan result: score track and called regions |
|---|---|
| ![Scan view](docs/screenshots/app_scan_form_1280x646.png) | ![Scan result](docs/screenshots/scan_result.png) |

| Learn: a local loop that never changes the weights | Models: checksum-verified import |
|---|---|
| ![Learn view](docs/screenshots/app_learn_1280x646.png) | ![Models view](docs/screenshots/models_1280x820.png) |

| Benchmarks: interactive, measured charts | Privacy and scope: what it is and is not |
|---|---|
| ![Benchmarks view](docs/screenshots/benchmarks_1280x820_top.png) | ![Privacy and scope view](docs/screenshots/app_privacy_1280x646.png) |

| View | What it does | Evidence |
|---|---|---|
| **Analyze** | Score one 70 bp window: label, score, latency, GC composition, out-of-distribution flags, an explicit "score the reverse complement" step. | UI end-to-end 10/10 |
| **Batch** | FASTA or pasted list, up to 5,000 sequences, progress, CSV export with formula-injection protection. | unit and fuzz tests |
| **Scan** | Any sequence length: tiled into 70 bp windows, cost shown **before** running, cancel and resume, score track with called regions, export BED, bedGraph and CSV. | verified in the real window on 2,100 bp |
| **Learn** | A local learning loop around the frozen model (see below). | [`docs/LOCAL_ADAPTATION.md`](docs/LOCAL_ADAPTATION.md) |
| **Models** | Import a GGUF, verify its SHA-256, read its manifest, switch models. The app never downloads anything. | stress suite |
| **Benchmarks** | Interactive charts drawn from the same measured files as this README. | `bench_measured.test.ts` |
| **About / Privacy and scope** | What the tool is, what it is not, and the network policy. | UI tests |

**Local learning loop.** The model's weights never change. The app learns from your corrections with calibration (Platt or
isotonic), a learned head over k-mer features and a nearest-labelled-examples memory, and it **adopts a change only if it
beats the original on held-out data from you**. Otherwise it says "No improvement found, keeping the base model".

| Scenario (20 repetitions each) | Result |
|---|---|
| Same distribution as the benchmark | adopted 0 of 20: nothing to improve |
| Your labels follow a different rule (synthetic shift) | MCC +0.036 at 100 labelled examples, +0.129 at 250, +0.192 at 1,000 |
| Pure noise labels (50 seeds, two null tests) | 0 false adoptions |

The shifts are synthetic. Details and caveats: [`docs/LOCAL_ADAPTATION.md`](docs/LOCAL_ADAPTATION.md).

---

## 7. Use cases and user stories

### Personas

| Persona | Context | What they need |
|---|---|---|
| **Maya, student** | Learning regulatory genomics, laptop only. | A quick, explainable way to see what a promoter-like sequence looks like, with honest caveats. |
| **Dr. Tariq, lab bioinformatician** | Triaging a candidate region around a gene of interest. | Scan a few kilobases, see where the model gets interested, export to a genome browser. |
| **Sana, privacy-constrained researcher** | Unpublished or sensitive sequence that cannot go to a hosted service. | Proof that nothing leaves the machine, and a tool that admits its limits. |

The personas are illustrative composites used to frame requirements; they are not real users.

### User stories

| # | As a... | I want to... | So that... | Status |
|---|---|---|---|---|
| 1 | student | paste a 70 bp sequence and get a label and score | I can see how a specialist model reads DNA | Done, UI end-to-end tested |
| 2 | student | see GC content and out-of-distribution warnings | I know when not to trust the answer | Done |
| 3 | bioinformatician | scan a sequence of any length in 70 bp windows | I can find promoter-like regions in a candidate locus | Done (CPU speed is the limit) |
| 4 | bioinformatician | see the cost and time before a scan starts, and cancel or resume | I do not lose an afternoon to a bad run | Done |
| 5 | bioinformatician | export regions as BED or bedGraph | I can load them in a genome browser | Done |
| 6 | researcher | process a FASTA of up to 5,000 sequences | I can score a whole candidate set | Done |
| 7 | researcher | run everything offline, with no telemetry | sensitive sequence stays on my machine | Done, socket-level no-network test |
| 8 | researcher | import a model and have its checksum verified | I know the weights are the ones published | Done |
| 9 | any user | correct the model and have it improve **only if it really helps** | I benefit from my data without silent regressions | Done, held-out adoption guard |
| 10 | any user | read plainly where the model is weak | I do not over-trust a score | Done (Benchmarks and About views) |
| 11 | platform team | scale to genome-length input | one pipeline serves large projects | **Planned** (GPU offload, longer context) |

### Use-case map

| Use case | Supported today | Notes |
|---|---|---|
| Classify a single 70 bp human window | Yes | The trained task. |
| Explore a longer region by tiling | Yes | Illustrative: expect many false positives at genome-scale base rates. |
| Batch triage of candidate windows | Yes | Up to 5,000 per run. |
| Private analysis of unpublished sequence | Yes | No network, no telemetry. |
| Clinical or variant interpretation | **No** | Out of scope and labelled so everywhere. |
| Other species, other tasks (TF binding, splicing, epigenetic marks) | **No** | A multi-task research model exists but is not in the app; see below. |

---

## 8. Flows

### Long-sequence scan

![Scan pipeline](docs/diagrams/03-scan-pipeline.svg)

### Local learning loop

![Local learning loop](docs/diagrams/04-learning-loop.svg)

### User journey

![User journey](docs/diagrams/06-user-journey.svg)

### Which model should I import?

```mermaid
flowchart TD
    A[Start] --> B{Input is exactly 70 bp?}
    B -- yes --> C[Use the spaced model<br/>highest accuracy]
    B -- no --> D{Mostly other lengths or trimmed windows?}
    D -- yes --> E[Use the raw model<br/>degrades less off its training length]
    D -- no --> C
    C --> F[Import the GGUF and its .manifest.json]
    E --> F
    F --> G[App verifies SHA-256 and selects the prompt format]
```

---

## 9. Models and files

![Model lineage](docs/diagrams/07-model-lineage.svg)

| Variant | Input format | Test MCC (3 seeds, mean) | Adapter | GGUF | SHA-256 of the GGUF |
|---|---|---|---|---|---|
| **spaced (recommended)** | `A C G T ...` | **0.711** | [`models/adapter_v2_spaced/`](models/adapter_v2_spaced/) | `genelens-qwen3-4b-promoter-v2-spaced-Q5_K_M.gguf` | `7a74b48a...e698038` |
| raw (baseline) | `ACGT...` | 0.675 | [`models/adapter/`](models/adapter/) | `genelens-qwen3-4b-promoter-Q5_K_M.gguf` | `f0ce6b8f...a0f48` |

Weights are on Hugging Face, not in this repository: **[OsamaAli313/genelens-qwen3-4b-promoter](https://huggingface.co/OsamaAli313/genelens-qwen3-4b-promoter)**.
Full model card: [`models/MODEL_CARD.md`](models/MODEL_CARD.md).

**A multi-task research model** (27 GUE tasks: promoters, transcription-factor binding, splice sites, yeast epigenetic marks) was
trained as well. On the **dev split only** it beats a k-mer baseline on 17 of 27 tasks, ties on 7 and loses on 3, and is clearly
below published specialists on most tasks. It **failed its own pre-registered non-inferiority rule** on the 70 bp promoter task
(dev MCC 0.653 vs 0.670), so it is **not** in the app and its test split was deliberately **not scored**. Details:
[`benchmarks/reports/multi_STATUS.md`](benchmarks/reports/multi_STATUS.md).

---

## 10. Quickstart

### A. Use the app (Windows)

1. Download `GeneLens Setup 0.1.0.exe` from the [Releases page](https://github.com/Osamaali313/genelens-qwen/releases). It is
   **unsigned**, so Windows SmartScreen will warn; check the SHA-256 on the release page.
2. Download the GGUF **and** its `.manifest.json` from [Hugging Face](https://huggingface.co/OsamaAli313/genelens-qwen3-4b-promoter) (folder `spaced/gguf/`).
3. In the app open **Models**, choose **Import**, and select the GGUF. The app verifies the checksum and reads the manifest.
4. Open **Analyze**, paste a 70 bp sequence, press send.

### B. Use the model without the app

```bash
hf download OsamaAli313/genelens-qwen3-4b-promoter --include "spaced/gguf/*" --local-dir genelens
llama-server -m genelens/spaced/gguf/genelens-qwen3-4b-promoter-v2-spaced-Q5_K_M.gguf -c 2048 --port 8080
```

The prompt (no chat template; no trailing space or newline after `Label:`):

```
Task: classify a 70 bp human DNA sequence. 1 = core promoter, 0 = not a core promoter.
Research use only; not a medical diagnosis.
Sequence: G G C G C G C C C G G C ...   <- one token per base for the spaced model
Label:
```

Request one token, bias the two answer tokens (`0` is id 15, `1` is id 16) and read their probabilities:

```bash
curl http://127.0.0.1:8080/completion -d '{"prompt":"<the prompt above>","n_predict":1,"temperature":1.0,
  "samplers":["temperature"],"logit_bias":[[15,100],[16,100]],"n_probs":2,"post_sampling_probs":true}'
```

Exact code and a worked example: [`docs/PROMPT_FORMATS.md`](docs/PROMPT_FORMATS.md), [`ml/genelens/prompts.py`](ml/genelens/prompts.py).

### C. Build and test from source

```bash
cd desktop
npm ci
npm run typecheck && npm test          # 447 tests
npm run build && npm run dist:win      # NSIS installer (unsigned)
cd .. && python -m pytest ml/tests ml/training   # 97 tests
```

### D. Reproduce the training

Notebook and scripts: [`GeneLens_Qwen_End_to_End_Colab.ipynb`](GeneLens_Qwen_End_to_End_Colab.ipynb),
[`ml/training/train_sft.py`](ml/training/train_sft.py), [`scripts/colab/`](scripts/colab/). The GUE data is **not** redistributed
(its licence is unstated); [`scripts/audit_dataset.py`](scripts/audit_dataset.py) and the download scripts rebuild it from the public source.

| Setting | Value |
|---|---|
| Base | `Qwen/Qwen3-4B-Base` (via `unsloth/Qwen3-4B-Base`) |
| Method | Unsloth bf16 LoRA, r=32, alpha=32, dropout 0, 7 projection modules |
| Optimiser | `adamw_8bit`, lr 2e-4 cosine, warmup 5%, weight decay 0.01, batch 32, 2 epochs (2,942 steps), seed 3407 |
| Data | 47,072 training windows after removing exact overlaps with dev and test |
| Hardware | raw: Colab L4, 84 min. spaced: A100 40 GB, about 30 min |
| Software | Unsloth 2026.11.12, transformers 4.57.6, trl 0.22.2, peft 0.21.2, torch 2.14.1 |

---

## 11. Testing and evidence

Full write-up: [`docs/TESTING.md`](docs/TESTING.md). Every number in this README comes from a file under `benchmarks/` or
`releases/evidence/`.

| Layer | What is checked | Result |
|---|---|---|
| Metrics | MCC, accuracy and AUROC re-derived independently from raw predictions for every run | pass (`ml/tests`) |
| Frozen test discipline | access log shows each model scored once; enforced by a test | pass |
| Public verifiability | per-row predictions published with a SHA-256 prefix instead of the sequence; metrics recomputed from them | pass |
| Python | `pytest ml/tests ml/training` | 97 passed |
| App unit, property and fuzz | Vitest, including 5,000 random strings and 3,000 random IPC payloads | 447 passed, 1 skipped (opt-in) |
| Engine stress | auth, loopback only, determinism, hostile requests, 300 sustained requests with flat memory | 28 of 28 (spaced model) |
| Real-window UI | the installed build, the 31-method bridge | 10 of 10 |
| Layout | five real window sizes | 23 of 23 |
| Failure modes | crash recovery, socket-level no-network proof, large inputs | 24 of 24 |
| Security review | independent review; CSV formula injection, missing production CSP, orphaned engines, model-import overwrite, over-wide engine bundle, Electron fuses | all findings fixed and re-tested |
| Publication hygiene | every tracked file scanned against all GUE sequences held locally | 0 genuine overlaps |

**Honest failures kept on the record:** two multi-task training attempts that never learned (stopped by a rule fixed in advance),
a test that misread a literal apostrophe, a zero-shot comparison that first overstated "verified", and a window-glitch that
turned out to be test-automation viewport emulation. See `docs/TESTING.md` and `docs/IMPLEMENTATION_STATUS.md`.

---

## 12. Security and privacy

| Control | How |
|---|---|
| No network from the UI | CSP `connect-src 'none'` injected at build time; non-loopback requests blocked in the main process |
| Engine exposure | `llama-server` bound to `127.0.0.1`, API key from a per-launch environment variable, proxy variables scrubbed |
| No telemetry, no auto-update, no cloud fallback | none exists; the app never downloads models |
| Model integrity | SHA-256 check on import; a manifest selects the prompt format; unknown formats are refused |
| Safe import | temporary file then atomic rename, same-file guard, hash check |
| Process hardening | sandbox, context isolation, Electron fuses (`runAsNode` off, Node options and inspect off, load app only from asar) |
| Output safety | CSV cells that begin with `=`, `+`, `-`, `@` are neutralised |
| Data handling | the GUE data is not redistributed; published prediction files carry hashes, not sequences |

---

## 13. Limitations, stated plainly

| Limitation | Why it matters | What we do about it |
|---|---|---|
| In-distribution benchmark | Scores measure this benchmark, not new loci or species | Reported, with the overlap analysis; no generalisation claim |
| Scores are not calibrated probabilities | A softmax over two tokens | Labelled as a preference score everywhere; optional local calibration |
| Balanced 70 bp windows only | At genome-scale base rates expect many false positives. Measured on two real 2,100 bp gene loci: 64% (FOXP2) and 47% (SOX2) of windows scored 0.5 or more, and the SOX2 start-site windows scored 0.05 ([`docs/BEFORE_AFTER.md`](docs/BEFORE_AFTER.md)) | The Scan view says so on screen; calls are candidates, not annotations |
| CPU speed | 3 to 6 s per window: a 100,000-window scan takes days | Cost is shown before every scan; GPU offload is on the roadmap |
| Spaced model is off-distribution at other lengths | A 60 bp trimmed window scores MCC 0.455 vs 0.567 for raw | Out-of-distribution flag in the app; raw model supported |
| Garbage input can be scored confidently | 2,000 N's scored 0.99 | The app flags N-containing and non-70 bp input |
| Specialist, not general | TF-binding windows are called "promoter" about 80% of the time | Scope stated in the app |
| GUE data licence unstated | Commercial use of a model trained on it needs clearance | Data not redistributed; resolve before any commercial release |
| Unsigned installer, no macOS run | SmartScreen warning; macOS untested | Documented; CI workflow written |
| Frontier chat models not tested | No claim about them | None made |

---

## 14. Roadmap

| Horizon | Item | State |
|---|---|---|
| **Today** | Single windows, FASTA batches, long-sequence tiling, BED export, local learning loop, offline Windows app | Implemented and tested |
| **Next** | GPU offload and batching for the engine; a calibrated model with longer context; a genomic negative set and an independent locus set for realistic precision | Planned |
| **Later** | Encoding and decoding sequences longer than 2,000 bp at scale; multi-task models in the app (needs the 70 bp task to stay non-inferior); signed installers and a macOS build | Mission |

The prefilter work ([`docs/PREFILTER_CASCADE.md`](docs/PREFILTER_CASCADE.md)) is the first step toward scale: an opt-in k-mer fast
screen saves 21% of model work at -0.003 MCC, but does not raise precision at low promoter rates, so it stays off by default.

---

## 15. Repository map

| Path | Contents |
|---|---|
| [`desktop/`](desktop/) | Electron app: `src/main`, `src/renderer`, `src/shared`, tests, e2e suites, installer config |
| [`ml/`](ml/) | Prompts, metrics, data, training script, evaluation, baselines, multi-task code, Python tests |
| [`benchmarks/`](benchmarks/) | Reports, per-run metrics, public prediction files, figures |
| [`experiments/`](experiments/) | Pre-registrations and run manifests (every run kept, failures included) |
| [`models/`](models/) | Model card, adapters, manifests (GGUF weights are on Hugging Face) |
| [`docs/`](docs/) | Testing, scan pipeline, prompt formats, local adaptation, figures, diagrams, screenshots, demo script |
| [`scripts/`](scripts/) | Colab automation, dataset audit, figure generation, public-prediction export |
| [`releases/evidence/`](releases/evidence/) | JSON evidence from the Windows end-to-end runs |
| [`research/`](research/) | Literature and technical research notes |

---

## 16. FAQ

**Is this better than ChatGPT or Claude?** It is not a competitor. A general assistant is better at general work. This is a small
specialist for one genomics task, with a measured scorecard, that runs privately on your computer. Frontier models were not tested.

**Is 0.711 MCC state of the art?** No. It is at the upper end of the published 64 to 73 range, not clearly above it.

**Does it learn from my data? Does my data leave the machine?** It learns outputs (calibration, a small head, nearest examples)
from your labels, adopts a change only if it beats the original on held-out data, and never changes the weights. Nothing leaves
the machine.

**Can I use it for diagnosis?** No. Research use only.

**Why does the app refuse my GGUF?** The prompt format must be known. Keep the `.manifest.json` next to the GGUF.

**Can I use it commercially?** The model and tools are Apache-2.0 or MIT, but the GUE training data has no stated licence.
Resolve that first.

---

## 17. Licence, citations, credits

* **Licence:** Apache-2.0 ([`LICENSE`](LICENSE)). The weights are a modified derivative of Qwen3-4B-Base (Apache-2.0); keep the
  notice. Third-party notices: [`LICENSES/THIRD_PARTY_NOTICES.md`](LICENSES/THIRD_PARTY_NOTICES.md).
* **Data:** GUE benchmark from DNABERT-2 (Zhou et al., 2023); promoter annotations from EPDnew. Not redistributed.
* **Tools:** [Qwen3](https://huggingface.co/Qwen/Qwen3-4B-Base), [Unsloth](https://github.com/unslothai/unsloth),
  [llama.cpp](https://github.com/ggml-org/llama.cpp), [Electron](https://www.electronjs.org/), React, Vite, Vitest.
* **Event:** Qwen Pakistan Local Hackathon 2026.
* **Author:** Syed Osama Ali Shah ([@Osamaali313](https://github.com/Osamaali313)).

<div align="center">

*Research use only. Not a medical device. Every number here is measured and sourced; where something was not tested, this page says so.*

</div>
