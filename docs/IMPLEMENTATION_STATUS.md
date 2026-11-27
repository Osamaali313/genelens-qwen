# Implementation status

Honest, continuously updated. Legend: **Done+Tested** (run, evidence path given), **Done** (written, not yet run on the real
target), **In progress**, **Blocked**, **Not started**. Last updated: 2026-11-27.

Hackathon deadline (verified from the event page, see `research/QUALITY_AND_RELEASE.md`):
**Sat 28 Nov 2026, 11:59 PM Pakistan time (UTC+5)**. Registration closed 20 Nov; the user reports (2026-11-26) that they ARE
registered. Not independently verifiable from here.

Submission needs (from the event page): public weights/adapter + quantized version on HF or ModelScope, public GitHub repo with
README (base model, data, method, hardware, before/after results), and a 2-3 minute local-demo video. Publishing and recording
need the user's accounts; see `docs/COMPETITION_SUBMISSION.md`.

## Measured results

Frozen GUE `prom_core_all` test split (5,920 rows, each model scored once; access log `benchmarks/reports/hf/test_access_log.jsonl`).

| System | Test MCC [95% CI] | AUROC |
|---|---|---|
| Majority class | 0.000 | - |
| GC-content logistic regression | 0.363 [0.339, 0.386] | 0.725 |
| 1-6-mer logistic regression | 0.560 [0.539, 0.581] | 0.860 |
| Qwen3-4B-Base zero-shot (a general-purpose LM, same prompt) | 0.092 [0.069, 0.115] | 0.609 |
| LoRA, raw input, seed 3407 (declared primary before any test scoring) | 0.672 [0.653, 0.691] | 0.916 |
| **LoRA, spaced input (recommended), seed 3407** | **0.714 [0.695, 0.731]** | **0.934** |

Three seeds each: raw 0.672 / 0.674 / 0.678 (mean 0.675); spaced 0.714 / 0.713 / 0.706 (mean 0.711, SD 0.005). Pooled paired
difference +0.036 [+0.024, +0.048]. A hardware-matched control (raw recipe retrained on the spaced runs' A100: 0.679) shows no
detectable hardware effect; spaced beats it by +0.035 [+0.021, +0.049] (one control seed). The spaced variant is at the upper end
of the published 64-73 band, **not clearly above it**; the benchmark is in-distribution (about 28% of test windows share an exact
24-mer with training), so this is not evidence of out-of-distribution generalisation. Sources: `benchmarks/reports/seed_summary.md`,
`seed_summary_v2.md`, `model_v2_report.md`.

## Status by area

| Area | Status | Evidence / notes |
|---|---|---|
| Initial audit, research workstreams | Done | `docs/INITIAL_PROJECT_AUDIT.md`, `research/*.md` |
| Real GUE download, audit, frozen splits | Done+Tested | `data/DATASET_AUDIT.md`, `SPLIT_MANIFEST.json`, `DATA_PROVENANCE.json` |
| Baselines (non-LLM) | Done+Tested | `benchmarks/reports/baselines_{dev,test}.json` |
| Fine-tuning, raw input (3 seeds) | Done+Tested | `experiments/finetuning/run1_seed3407`, `run_seed{1,2}` |
| Fine-tuning, spaced input (3 seeds, pre-registered, accepted on dev) | Done+Tested | `experiments/finetuning/run_v2_spaced*`, `run_v2_PREREGISTRATION.md` |
| Hardware-matched control | Done+Tested | `experiments/finetuning/run_raw_a100_control`, `benchmarks/reports/model_v2_report.md` |
| Independent re-derivation of every reported metric from raw predictions | Done+Tested | `ml/tests/test_reported_results.py` |
| GGUF exports + parity | Done+Tested | raw: five quantizations on the full test split; spaced: Q5_K_M, 98.67% agreement on 300 dev windows (small sample), `models/gguf*/` |
| Prompt-format support (raw and spaced) in app and tools, manifests | Done+Tested | `docs/PROMPT_FORMATS.md`, byte-for-byte parity fixtures |
| Desktop app: chat-style workspace, Batch, Scan, Learn, Models, Benchmarks | Done+Tested | 447 unit tests; real-window suites UI 10/10, scan 38/38, stress 24/24, layout, all on the recommended model (`docs/TESTING.md`) |
| Long-sequence Scan (any length, BED/bedGraph/CSV, cancel/resume, cost estimate) | Done+Tested | `docs/SCAN_PIPELINE.md`; largest scan run through the engine: 59 windows; 100,000 windows prepared in the UI in 1.4 s; live scoring at that scale not feasible on CPU |
| k-mer fast screen (opt-in) | Done+Tested | `docs/PREFILTER_CASCADE.md`: 21% less model work at -0.003 MCC |
| Learning loop (calibration, learned head, retrieval memory, guard) | Done+Tested | `docs/LOCAL_ADAPTATION.md`, `benchmarks/reports/adaptation_eval.md`; helps only under label shift (synthetic), adopts nothing on the benchmark's own distribution |
| Evidence charts (static and in-app) | Done+Tested | `docs/FIGURES.md`, `docs/figures/` |
| Engine stress, behavioural controls, security review, dependency audit | Done+Tested | `docs/TESTING.md` |
| Windows installer (unsigned), installed-build checks | Done+Tested | 130.9 MB; smoke test, 10/10 UI on the installed exe, clean uninstall (`docs/TESTING.md`) |
| In-context exemplars, kNN blend | Done+Tested (negative) | every arm hurt (-0.11 to -0.30 MCC): not used; `benchmarks/reports/incontext_eval.md` |
| Multi-task model (27 GUE tasks) | **Trained and dev-evaluated; test not scored; not in the app** | third attempt trained (4,392 steps, L4); dev: beats k-mer baseline on 17/27 tasks, below published DNABERT-2 on most; failed the pre-registered non-inferiority rule on prom_core_all (0.653 vs 0.670), so the single-task adapter stays recommended; Q5_K_M GGUF parity at least 98% on 15/27 tasks; `benchmarks/reports/multi_STATUS.md` |
| Frontier chat models as a comparison | Not done | not tested; nothing claimed |
| DSPy proof of concept | Not started | feasibility only: `research/DSPY_WEIGHT_OPTIMIZATION.md` |
| macOS DMG (arm64, x64) | Blocked | needs macOS runners; workflow written in `.github/workflows/desktop-build.yml`, never executed |
| Code signing | Not done | installer is unsigned (SmartScreen warns) |
| GPU offload of the shipped engine | Not done | the engine bundle is CPU-only |

## Known blockers / risks

* macOS artefacts cannot be produced or tested locally.
* Installer is unsigned: Windows SmartScreen and macOS Gatekeeper will warn.
* **GUE licence is unstated:** the data must not be redistributed, and commercial use of a model trained on it needs the data
  owners' clearance.
* Results are in-distribution benchmark scores, not validated on genome-scale scans (expect many false positives at genome base rates).
* The spaced model is about 1.2x slower per window, worse off its training length, and has only a Q5_K_M export.
* Scan speed on CPU (about 3-6 s per window) makes genome-scale scans impractical until GPU offload exists.
