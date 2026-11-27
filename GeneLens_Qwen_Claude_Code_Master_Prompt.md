# GeneLens-Qwen — Claude Code Master Execution Prompt

**Project:** Genomics-specialized Qwen model, reproducible scientific benchmarks, optimized local inference, and production-grade Electron desktop application.

**Operating mode:** Research → architect → implement → test → optimize → package → verify.

> This document is an implementation assignment for Claude Code, not a request to generate another plan. The user will provide the existing GeneLens project archive and UI reference images alongside it. Inspect those actual files before making assumptions.

---

## 1. Mission, roles, and hard constraints

Act as an integrated team of AI/ML researchers, computational biologists, Unsloth/Qwen specialists, DSPy researchers, quantization engineers, Electron/TypeScript engineers, security engineers, and QA/release specialists. Use Claude Code's available tools and parallel sub-agents, make evidence-based architectural choices, and carry through executable implementation.

Build **GeneLens-Qwen**, a privacy-first, offline-capable desktop genomics intelligence system based on a fine-tuned **Qwen** model. The **initial measurable scientific task is DNA core-promoter classification**, using the GUE `prom_core_all` benchmark. The product should provide sequence validation, FASTA import, local model inference, transparent predictions and analysis, batch processing, export, and a polished Electron UI, packaged for macOS (`.dmg`) and Windows (`.exe`).

The goal is the strongest **reproducible** result within available compute and deployment constraints. Do not claim it outperforms all models or all metrics without controlled evidence. Do not fabricate training results, benchmarks, model files, installer artifacts, or hardware validation. If compute, credentials, images, or target-OS runners are unavailable, implement and test what is possible, record the blocker, and supply exact remaining commands.

**Priorities:** (1) genuine fine-tuned model, (2) valid benchmark improvement, (3) verified GGUF inference, (4) working Electron app, (5) installer validation, (6) optional DSPy weight optimization and research extensions. A complete working vertical slice beats an ambitious but unfinished framework.

## 2. Audit ALL provided project materials and UI references

Locate and inspect the actual supplied archives, notebooks, documents, and source code. Earlier artifacts may be named:

- `GeneLens_Qwen_Complete_Implementation_Kit.zip`
- `GeneLens_Qwen_Complete_Kit/`
- `GeneLens_Qwen_End_to_End_Colab.ipynb`
- `GeneLens_Qwen_Hackathon_Research_Blueprint.pdf` / `.docx`
- `GeneLens_Qwen_Project_Brief_and_Setup_Guide.pdf`
- `Qwen_Genome_Unsloth_Colab_Starter.ipynb`
- `README.md`, dataset scripts, benchmark tools, DSPy experiments, and other supporting files.

Discover the actual locations; do not assume paths. Inspect the ZIP manifest before extracting and preserve originals. Review every relevant notebook cell, data URL, dependency, checkpoint, prompt, evaluation routine, and export step. Identify broken or outdated code, scientifically questionable labels/splits, compatibility gaps, and missing implementation. Produce `docs/INITIAL_PROJECT_AUDIT.md` with evidence, severity, recommendations, and resolution status.

The user will provide visual UI references. Analyze every provided image for layout, typography, color, spacing, navigation, component patterns, and screen composition. Establish reusable design tokens. Do not say images were analyzed if they were not supplied; keep the design system ready for later adaptation if necessary. Avoid generic chatbot UI and placeholder-heavy dashboards.

## 3. Parallel specialist research — dispatch sub-agents

Use available sub-agent/task mechanisms to research independently and reconcile findings into a single decision record. Delegate at least these workstreams:

**A. Genomics:** promoter prediction, sequence representations, biological leakage/homology risks, task suitability, GUE `prom_core_all`, DNABERT-2, Evo 2, GenomeQA, BEND/BEND 2.0. Output `research/GENOMICS_RESEARCH.md`.

**B. Qwen + Unsloth:** current supported Qwen variants/checkpoint types, architectures, tokenizer/chat-template constraints, quantized loading, LoRA/QLoRA support, 16-bit LoRA where required, VRAM and Colab feasibility. Output `research/MODEL_SELECTION.md`.

**C. DSPy:** actual semantics and compatibility of `GEPA`, `MIPROv2`, `BootstrapFinetune`, `BetterTogether`, weight updates versus prompt-only updates, providers, and viability with Unsloth. Output `research/DSPY_WEIGHT_OPTIMIZATION.md`.

**D. Evaluation:** baselines, scientific split methodology, sequence leakage, statistical tests, calibration, metrics, reproducibility, quantization parity. Output `research/BENCHMARK_STRATEGY.md`.

**E. Inference:** GGUF, llama.cpp, node-llama-cpp, Electron native packaging, Q4_K_M/Q5_K_M/Q6_K/Q8_0, Metal/CPU/CUDA compatibility, memory and latency. Output `research/LOCAL_INFERENCE.md`.

**F. Desktop:** Electron main/preload/renderer architecture, React/TypeScript/Vite, secure IPC, installers, native module packaging, macOS signing/notarization, Windows installer and signing, CI. Output `research/DESKTOP_ARCHITECTURE.md`.

**G. QA/security/release:** test strategy, privacy, dependencies/model licenses/dataset rights, integrity verification, real installer smoke tests, release evidence. Output `research/QUALITY_AND_RELEASE.md`.

Research through official docs, primary papers and repositories, official model cards, and reproducible code. For every important recommendation record URL, version/date, evidence, limitations, and conflicting findings. Verify official Qwen Pakistan Hackathon rules, eligibility, allowed work, submission artifacts, scoring criteria, and deadline; adapt schedule accordingly. Do not use unverified assumptions as rules.

Starting research links (verify current versions):

- https://unsloth.ai/docs/
- https://huggingface.co/Qwen
- https://github.com/QwenLM/Qwen3
- https://github.com/MAGICS-LAB/DNABERT_2
- https://huggingface.co/datasets/leannmlindsey/GUE/tree/main/GUE/prom_core_all
- https://dspy.ai/
- https://github.com/ggml-org/llama.cpp
- https://node-llama-cpp.withcat.ai/guide/electron
- https://www.electronjs.org/docs/latest/tutorial/security
- https://www.electron.build/
- https://luma.com/zymwkh7c

## 4. Define objective and evidence-based acceptance criteria

The *hackathon scientific objective* is **binary core-promoter classification from DNA sequences**. Freeze primary validation and final-test protocols before optimization. Define one primary scientific metric (strong default: MCC) and complementary macro-F1, balanced accuracy, AUROC, AUPRC, precision/recall, CIs, and per-class results. The general product vision can extend to broader genomics later, but do not falsely imply a promoter classifier is a general disease/variant diagnostician.

The desktop application must run locally after model setup, support DNA text/FASTA, show structured results with a clearly defined score and limitations, offer deterministic GC content, nucleotide composition and reverse complement, support CSV/JSON export, and provide model version/provenance. No external sequence uploads, hidden telemetry, or silent cloud fallback. Explain that it is a **research tool, not a medical diagnostic device**.

## 5. Model selection and hardware research

Evaluate at least Qwen3-1.7B, Qwen3-4B, Qwen3.5-2B, and Qwen3.5-4B, plus any materially better current candidate. Verify that each **specific checkpoint and architecture** supports the selected Unsloth training precision and a tested GGUF/llama.cpp export. Do **not** assume Qwen3 and Qwen3.5 use interchangeable APIs, tokenizer rules, or QLoRA paths.

**Starting candidate:** Qwen3-4B using Unsloth 4-bit QLoRA for T4-class Colab. Test supported 16-bit LoRA for Qwen3.5 on suitable higher-memory GPUs if feasible. Compare base versus instruct checkpoint where relevant. Research minimal supported hardware rather than guessing. Validate hardware needs and user-space memory for both training and deployment.

Create a decision matrix with genomic validation quality, training feasibility, license, RAM/VRAM, GGUF compatibility, quantized size, tokens/sec, latency, macOS/Windows support, packaging complexity, and maintainability. Choose a final model from tested Pareto tradeoffs. Optionally support Lite and Performance variants, but identify **one primary hackathon model**.

## 6. Real dataset pipeline and contamination control

Primary dataset: GUE `prom_core_all`; locate the original source, verify available train/dev/test files and labels, and use actual published examples. Implement reproducible download, hashes, parsing, validation, profiling, duplicate detection, reverse-complement duplicate inspection, sequence similarity/homology risk review, split-integrity checks, and manifest generation. Keep original benchmark protocol visible; if repaired/decontaminated splits are created, clearly distinguish them from published test results.

Implement:

`Download → checksum/source verification → parse → label audit → duplicate/similarity checks → preprocessing → frozen split manifests → tokenize → train → validate → final evaluation`.

Record source, license, accession/source version where possible, genomic assembly where applicable, classes, sequence lengths, ambiguous nucleotide policy, and audit findings. Never silently replace missing downloads with synthetic examples. Additional datasets may be used only after verifying their labels, rights, relevance, biological relatedness, and non-overlap with final test material. Freeze the final test data before hyperparameter selection and DSPy optimization.

Deliver `data/DATASET_CATALOG.md`, `data/DATASET_AUDIT.md`, `data/DATA_PROVENANCE.json`, and `data/SPLIT_MANIFEST.json` plus executable download/audit scripts.

## 7. Unsloth fine-tuning — actually run when resources allow

Build a reproducible Google Colab notebook plus reusable Python modules/configs covering: environment installation and pinning; GPU check; dataset acquisition; train/validation/test discipline; initial base-model evaluation; tokenizer/chat-template validation; LoRA setup; supervised training; validation/early stopping; checkpoint selection; structured inference; saved adapter; merge/export; and evaluation/report generation.

Compare scientific experiments:

- **A:** frozen base Qwen and simple prompt baseline.
- **B:** Unsloth QLoRA where architecture supports it.
- **C:** 16-bit LoRA where supported/affordable.
- **D:** response-only SFT loss, calibrated prompt design, and cleaner task data.
- **E:** DSPy-assisted prompt/program optimization, measured separately.
- **F:** optional continued domain pretraining or verifiable-reward optimization **only** if justified by a measurable weakness and appropriate compute.

Starting QLoRA search space (not a claim of optimum): LoRA rank 16/32; alpha 16/32; learning rates `5e-5`, `1e-4`, `2e-4`; effective batch size adjusted via gradient accumulation; context 1024–2048; 1–3 epochs; seeds logged. Use architecture-appropriate optimizer, checkpointing, padding, attention kernels, and precision. Include a small smoke-test preset and a full experiment preset. Do not perform unbounded expensive sweeps.

**Correctness gates:** verify special-token handling, label encoding, output format, tokenizer provenance, instruction/prompt masking, intended trainable parameters, actual adapter weight changes, checkpoint reload, absence of test contamination, and reproducible inference. Verify Qwen thinking/non-thinking configurations as relevant; avoid classification output drift. Save full run manifest: exact model revision, package versions, dataset hashes, train config, seeds, GPU type, peak VRAM, duration, validation results, checkpoint/export hashes.

## 8. DSPy and actual weight-space optimization — research and test

The user specifically wants genuine **DSPy weight-space programming**, not just prompt tuning. Inspect the current implementations of `BootstrapFinetune`, `BetterTogether`, `GEPA`, and `MIPROv2`; verify their API, supported provider backends, and whether a native local Unsloth/Qwen fine-tuning integration genuinely exists.

Run a minimum proof of concept where environment supports it, distinguishing:

1. Base Qwen.
2. Qwen after Unsloth SFT.
3. Base Qwen with DSPy prompt/program optimization only.
4. SFT Qwen with DSPy prompt/program optimization.
5. DSPy-assisted data selection/distillation plus Unsloth SFT.
6. True DSPy-managed weight updates through verified provider/custom adapter, **only when working**.

Record which optimizer actually updates model weights. Do not call generated examples or a changed system prompt “weight optimization.” Keep DSPy validation examples separate from final test data; ensure any prompts selected by DSPy can be compiled into local runtime configuration **without installing DSPy/Python for desktop users**. If native weight optimization is incompatible or too expensive, document it as optional rather than blocking the submission. Deliver runnable experiment code and measured comparisons where possible.

## 9. Benchmark science and anti-gaming safeguards

Required baselines: majority class; GC/motif heuristic; character n-gram logistic regression; base Qwen; tuned Qwen; tuned+quantized Qwen; optionally DNABERT-2 or another specialist model using a genuinely comparable protocol; DSPy variants when implemented.

Report accuracy, balanced accuracy, macro/per-class F1, precision, recall, MCC, AUROC, AUPRC, confusion matrix, bootstrap/appropriate 95% CIs, and paired comparisons as appropriate. Calibration/Brier/ECE only when classification scores have a valid and interpretable probability basis. Never present model-generated verbal confidence as a calibrated probability.

Evaluate label imbalance, GC-content shortcut learning, reverse-complement effects (do not assume strand invariance without biological justification), motif perturbation, single-nucleotide changes, OOD examples, near-duplicate leakage, invalid/long sequences, and grouped or homology-aware holdouts where possible.

Select settings on train/validation; **evaluate the frozen final test exactly once per final model-selection protocol**. Preserve every run, including failures; do not cherry-pick best seeds or test cases. Include plots of performance, training curves, sensitivity, quantization quality retention, latency, and RAM/VRAM. Clearly disclose limitations and scientific interpretability.

## 10. Export and quantization for offline desktop inference

Implement and test the full pipeline:

`SFT checkpoint → adapter verification → merge if required → compatible GGUF conversion → quantization → load in selected runtime → evaluate quantized model → desktop integration`.

Verify the **training-time QLoRA quantization is not the same artifact as runtime GGUF quantization**. Benchmark supported `Q4_K_M`, `Q5_K_M`, and `Q8_0` (and `Q6_K` if useful). Compare accuracy/MCC/F1 versus full-precision/adapter inference, model size, memory peak, cold startup, prefill speed, decode speed, and end-to-end classification latency. Pick the smallest quantization that passes agreed scientific and UX tolerances.

Check tokenizer metadata, chat template, adapter application, structured outputs, classification consistency, checksum, model architecture support, and offline loading. A successful conversion command does not equal verified deployed inference. Record converter and llama.cpp revisions and exact parameters in a machine-readable manifest.

## 11. Production-quality Electron architecture

Prefer **Electron + React + TypeScript + Vite** with a coherent component library and styling system aligned to user UI references. Separate the Electron main process, secure preload bridge, renderer, native inference service, sequence utilities, storage, and model-management subsystem. Validate all IPC and file operations, use `contextIsolation`, renderer sandboxing, restrictive CSP, and no unsafe Node integration in renderer. Never execute user-provided sequence/file contents as code.

Research **node-llama-cpp**'s actual Electron integration first; compare with bundled `llama.cpp`/`llama-server` loopback sidecar. Select after a proof of concept covering native binaries, ASAR resources, GPU backend initialization, security, crash recovery, and packaging.

Core screens and features:

- Onboarding and first-run hardware requirements.
- Model manager: installed/available GGUF, version/hash, sizes, download/import, backend controls.
- Sequence analysis: DNA input, FASTA files, local classification, cancel/progress, structured results.
- Sequence explorer: GC %, base composition, length, reverse complement, informative visualization.
- Batch analysis: status, per-sequence results, CSV/JSON export.
- Benchmark dashboard showing **only genuinely measured metrics** with method/version context.
- Settings, privacy disclosures, offline-state, app/version info, error reporting.

The app must remain responsive during inference; support graceful low-memory errors, no-network mode, missing/corrupt model detection, user-controlled first-run downloads with SHA-256 verification, and an offline model-import pathway. It must not require Python installed on end-user machines, nor send any DNA sequences to cloud APIs.

## 12. True cross-platform installers and release readiness

Target real **macOS ARM64 DMG**, macOS x64 DMG where supported, and **Windows x64 EXE installer** (e.g., NSIS). Research CPU baseline and platform GPU backends: Apple Metal, Windows CPU and tested CUDA/other support. Verify native module architecture, ASAR unpacking, model/resource paths, GPU detection, startup permissions, application logs, crash handling, and uninstall lifecycle.

Compare bundling a quantized model in an offline installer with an app-plus-verified-first-run-download approach. Consider disk size, distribution limits, update strategy, and hackathon offline demonstrations. Provide optional fully offline import/bundle where practical.

Set up macOS signing/notarization and Windows Authenticode configuration without placing secrets in repo. If certificates/build machines are absent, output unsigned development artifacts and exact build/signing instructions, clearly marked **unverified** until built and smoke-tested on each real OS. Do not rename archives to `.dmg`/`.exe` or claim an installer works without execution.

Use platform-specific CI where access allows. Verify install → launch → model load → sample prediction → offline use → export → clean exit → uninstall, and capture evidence.

## 13. Test coverage, privacy, licensing, and safety

Create unit, integration, and end-to-end tests using pytest, Vitest, Playwright/Electron as appropriate. Include dataset checks, label normalization, leakage tests, training configs, checkpoint loading, metric calculations, export validity, GGUF load, typed IPC, FASTA parsing, batch jobs, cancellation, memory pressure, missing files, corruption, no-network behavior, and installer smoke tests.

Use mocked inference **only** for isolated UI/unit tests, never as proof the full product operates. Create at least one genuine end-to-end workflow via the actual local model. Validate model weights and dataset redistribution licenses, package licenses, signed asset integrity, and supply-chain hygiene. Do not store secrets in code. Label system as **research-use**, not clinical diagnosis; distinguish measured predictions from deterministic statistics and LLM-generated explanations.

## 14. Work phases and exit gates

**Phase 0 — Audit.** Inspect project/archive/images and verify hackathon rules. Exit: written audit and source inventory.

**Phase 1 — Focused research.** Dispatch agents, reconcile claims, choose a model shortlist, dataset protocol, and runtime. Exit: evidence-backed architecture and decisions. Do not research indefinitely.

**Phase 2 — Working vertical slice.** Real GUE data → base Qwen evaluation → Unsloth SFT → tuned evaluation → GGUF → local inference → prediction displayed inside Electron. Exit: actual working inference and provenance.

**Phase 3 — Scientific optimization.** Compare SFT settings, statistical baselines, robust evaluation, DSPy optional variants, and quantizations. Exit: reproducible results and final selected model.

**Phase 4 — Product.** Complete reference-faithful UI, model manager, offline usage, FASTA, batch processing, and export. Exit: end-to-end app tests.

**Phase 5 — Packaging.** Build DMG/EXE on suitable platforms, test runtimes and installs, prepare signing/notarization. Exit: evidence-backed artifact status, no false claims.

**Phase 6 — Competition release.** Model card, reproducibility, documentation, short demo narrative, benchmark visualization, and official submission checklist. Exit: fully documented hackathon entry.

Keep `docs/IMPLEMENTATION_STATUS.md` continuously updated with accomplished work, commands, checks, results, failures, blockers, and next steps. Make reasonable engineering decisions without repeated approval requests. Ask only about genuinely essential credentials, paid compute, missing artifacts, or irreversible external actions.

## 15. Recommended repository layout

```text
genelens-qwen/
  README.md
  CLAUDE.md
  LICENSE
  .env.example
  docs/
    INITIAL_PROJECT_AUDIT.md
    IMPLEMENTATION_STATUS.md
    PROJECT_PRD.md
    SYSTEM_ARCHITECTURE.md
    MODEL_SELECTION.md
    DATASET_STRATEGY.md
    TRAINING_GUIDE.md
    BENCHMARK_METHODOLOGY.md
    DSPY_RESEARCH.md
    QUANTIZATION_GUIDE.md
    DESKTOP_ARCHITECTURE.md
    BUILD_AND_RELEASE.md
    COMPETITION_SUBMISSION.md
    REPRODUCIBILITY.md
    LIMITATIONS.md
  research/
  data/
    DATASET_CATALOG.md
    DATASET_AUDIT.md
    DATA_PROVENANCE.json
    SPLIT_MANIFEST.json
  notebooks/
    GeneLens_Complete_Unsloth_Training.ipynb
    GeneLens_Benchmark_Analysis.ipynb
    DSPy_Optimization_Experiments.ipynb
  ml/
    configs/
    datasets/
    training/
    evaluation/
    optimization/
    export/
    inference/
    tests/
  experiments/
    baseline/
    finetuning/
    dspy/
    quantization/
    results/
  desktop/
    src/main/
    src/preload/
    src/renderer/
    src/components/
    src/features/
    src/services/
    src/styles/
    assets/
    tests/
    package.json
    electron-builder.yml
  scripts/
    setup/
    download/
    train/
    evaluate/
    export/
    build/
    verify/
  models/manifests/
  benchmarks/reports/
  benchmarks/figures/
  benchmarks/predictions/
  releases/
  .github/workflows/
```

Improve the layout when justified, but avoid unnecessary microservices. Maintain explicit contracts linking dataset versions, training checkpoints, exported GGUFs, benchmark outputs, and desktop model manifests.

## 16. Mandatory deliverables

1. **Initial audit** with verified artifact inventory and blocker list.
2. **Evidence-backed research** from specialized agents, citations, and decision records.
3. **PRD and architecture** including ML, IPC/security, inference, and release diagrams.
4. **Executable Colab notebook + reusable training scripts** with clear T4 and higher-memory presets.
5. **Real dataset downloader and audit** including source licenses, hashes, split/leakage controls.
6. **Actual trained checkpoint/adapter** when GPU access allows; otherwise tested execution path and exact blocker.
7. **Benchmark system** with all true baselines, per-example outputs, confidence intervals, plots, and reproducibility files.
8. **DSPy feasibility analysis and executable proof of concept** distinguishing prompt optimization from actual weight changes.
9. **Verified GGUF conversion and quantized-run comparison** where runtime supports execution.
10. **Functional offline Electron app** built around the supplied reference designs and real local inference.
11. **macOS DMG and Windows EXE build configurations + tested artifacts** where platform/signing access permits.
12. **Automated tests, model card, release checklist, demo script, installation and troubleshooting guides**.

Documentation must describe what was **actually built and tested**, not hypothetical features. Avoid fake data in final benchmark dashboards. All noteworthy claims should be traceable to code, tests, logs, or primary references.

## 17. Definition of done

The core system is complete only when a real GUE sample has passed through a genuinely fine-tuned Qwen model, its held-out performance has been measured against the original model and simple baselines, the exported quantized model has been loaded locally, and the Electron UI displays a real structured prediction **offline**. The final product must have robust errors, provenance, data privacy, maintainable architecture, and executable setup instructions. Platform installer claims require genuine builds and tests; if these cannot occur, mark the limitation explicitly.

**Final report format:** Provide a concise completion table for each deliverable with `Implemented / Tested / Blocked`, evidence paths, real measured results, known caveats, and reproducible commands. No unverified "state-of-the-art" claims.

## 18. First actions — begin immediately

1. Locate and read every attached archive, document, notebook, code file, and UI reference.
2. Write `docs/INITIAL_PROJECT_AUDIT.md` and create/maintain `docs/IMPLEMENTATION_STATUS.md`.
3. Delegate the seven independent research assignments to sub-agents.
4. Verify the official hackathon constraints and lock the smallest valid competition deliverable.
5. Choose an evidence-backed Qwen + Unsloth + GGUF + Electron path.
6. **Implement the smallest complete working vertical slice first.**
7. Iterate on validation, DSPy feasibility, robustness, performance, UI quality, and packaging.
8. Finish with evidence-backed deliverables and honest verification status.

**Do not stop after creating plans or scaffolding. Execute, test, fix, and validate what your environment allows.**
