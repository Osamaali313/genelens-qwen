# Initial project audit

Audited 2026-11-26. Scope: every file in the supplied kit, plus the one UI reference image. Resolution
status is updated as work lands; see `IMPLEMENTATION_STATUS.md`.

## 1. Artifact inventory (what was actually supplied)

| Artifact | Present | Notes |
|---|---|---|
| `GeneLens_Qwen_Claude_Code_Master_Prompt.md` | yes | master instructions, read in full |
| `GeneLens_Qwen_End_to_End_Colab.ipynb` | yes | 30 cells, read in full |
| `README.md`, `docs/DSPY_WEIGHT_SPACE_FEASIBILITY.md`, `docs/SOURCES.md`, `data/DATASET_CATALOG.md` | yes | read in full |
| `scripts/download_dataset.py`, `scripts/dspy_prompt_optimization.py` | yes | read in full |
| `data/synthetic_smoke_only.csv` | yes | synthetic fixture, never used for science |
| Briefing / blueprint PDFs and DOCX | yes | present; not parsed (the Markdown docs cover the same content) |
| `Qwen_Genome_Unsloth_Colab_Starter.ipynb` | **no** | named in the master prompt, not in the kit |
| `GeneLens_Qwen_Complete_Implementation_Kit.zip` | **no** | kit arrived already extracted |
| UI reference images | **1 of N** | one screenshot ("AI-Fufgo" chat/code-generator UI). It is a generic chatbot layout; design tokens are derived from it but no genomics-specific screens were supplied |

## 2. Findings

Severity: **H** blocks correctness or reproducibility, **M** degrades quality, **L** polish.

| # | Sev | Finding (evidence) | Resolution |
|---|---|---|---|
| 1 | H | Notebook installs `pip install -U unsloth ...` with no pins (cell 2). Unsloth, transformers (v4 vs v5) and trl change quickly, so results are not reproducible. | New notebook pins versions (see MODEL_SELECTION). |
| 2 | H | `tokenizer.apply_chat_template(..., tokenize=True)` is wrapped in `list(ids)` (cell 11). Under transformers v5 that can return a `BatchEncoding`, and `list()` would silently return dict keys. | Prompt is a hard-coded ChatML string in `ml/genelens/prompts.py`; tokenized explicitly. |
| 3 | H | Training budget: `MAX_STEPS=400`, batch 1 x 8 accumulation = 3,200 examples seen, about 7% of one epoch of the 47k-row train split, even with `FAST_DEV_RUN=False`. A "full" run would not be a real experiment. | Epoch-based training on the full frozen train split. |
| 4 | H | Evaluation uses one forward pass per example at batch size 1 (cell 11 `score_llm_binary`), which is very slow on 5,920 test rows. | Batched, left-padded scoring. |
| 5 | M | Test is capped and class-balanced in smoke mode via `capped_balanced`, so smoke numbers are not comparable with published ones. | Smoke subset is clearly labelled; final test is the full published test. |
| 6 | M | Only macro-F1 and accuracy get bootstrap CIs; no MCC (the primary GUE metric), AUPRC, paired tests. | `ml/genelens/metrics.py`: MCC/AUROC/AUPRC CIs, exact McNemar, paired bootstrap. |
| 7 | M | Only one baseline (2-3-mer LR). No majority or GC-only baseline, though classes differ in GC (0.54 vs 0.63 measured). | `ml/genelens/baselines.py` with majority, GC-only, 1-6-mer. |
| 8 | M | Dedup removes exact duplicates only; reverse-complement and near-duplicate overlap are not measured. | Measured (see section 3). |
| 9 | M | GGUF export (cell 23) is one `save_pretrained_gguf` call with no quality-parity check against the unquantized model. | Export + quantization parity pipeline (planned, tracked in status). |
| 10 | M | `EXPORT_GGUF` path would merge a 4-bit base; training-time QLoRA quantization is not the same artifact as GGUF quantization. | Documented; merge from 16-bit weights. |
| 11 | L | DSPy script uses `BootstrapFewShot` against Ollama; the README correctly says this is prompt-space only. Under DSPy 3.5.0 it also needs `model_type="chat"` and `cache=False` (see research). | Kept; weight-space status documented in `research/DSPY_WEIGHT_OPTIMIZATION.md`. |
| 12 | L | No persisted split manifest; each notebook run re-derives the splits. | `data/SPLIT_MANIFEST.json` with hashes. |
| 13 | M | The kit README says the hackathon's build week is Nov 23-28 and older work does not qualify; `docs/SOURCES.md` was checked Nov 21. | Rules re-verified (research/QUALITY_AND_RELEASE.md). |

## 3. Data audit results (measured, GUE `prom_core_all`, mirror revision `240df51a`)

* Rows: train 47,356, dev 5,920, test 5,920 (all 70 bp, ACGT only, near 50/50 classes).
* Exact cross-split overlap: train/dev 54, train/test 42, dev/test 8. Reverse-complement overlap: 0.
* Conflicting-label sequences: 40 train, 3 dev, 1 test.
* **~28% of test sequences share an exact 24-mer with a training sequence** (1,647 of 5,915). The
  benchmark research agent measured 29.9% at k=20 and found 93% of such neighbours carry the opposite label,
  which fits negatives being built from positives; unconfirmed for GUE. Treat scores as in-distribution
  benchmark scores, not proof of generalisation.
* GC content differs by class (0.5418 vs 0.6292 in train), so a GC-only classifier is informative:
  dev MCC 0.34 (measured in this repo). 1-6-mer logistic regression reaches dev MCC 0.54.
* Licence of GUE and of the mirror: not stated. Data is not redistributed; scripts download it.
* Frozen splits used for modelling: train 47,072, dev 5,903, test 5,920 (published test kept verbatim).

## 4. Environment audit

* Local: Windows 11, Quadro T2000 (4 GB), Python 3.14, Node 24, WSL2 Ubuntu 24.04. 4 GB is far below
  what a 4B-parameter fine-tune needs, so training runs on Colab.
* Colab: authenticated through the official Colab CLI (Linux/macOS only, run in WSL); balance at audit
  time 100.00 compute units.
* macOS DMG cannot be built or tested on this machine (needs a macOS runner).
