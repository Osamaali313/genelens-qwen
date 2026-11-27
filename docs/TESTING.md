# Testing and verification

Every claim below points at a file or command. Nothing here is aspirational: items that were not run are listed
under "Not done". Last updated 2026-11-26.

## 1. Accuracy and statistics (model)

| Check | Result | Evidence |
|---|---|---|
| Frozen test split scored once per model | access log shows each name once | `benchmarks/reports/hf/test_access_log.jsonl`, enforced by `ml/tests/test_reported_results.py` |
| Three training seeds | test MCC 0.6721 / 0.6742 / 0.6783 (mean 0.675, SD 0.003) | `benchmarks/reports/seed_summary.md` |
| Independent recomputation of every reported metric | MCC, accuracy and AUROC recomputed with scikit-learn from the raw prediction files match the stored values for all 9 prediction files | `ml/tests/test_reported_results.py` (`python -m pytest ml/tests`: 43 passed) |
| Row alignment with the frozen test set, z/p1/pred consistency | all 9 files | same file |
| Split hygiene | no exact overlap train/dev/test | same file; `data/DATASET_AUDIT.md` |
| Metric code vs chance | permuted labels give MCC about 0 (200 permutations) | same file |
| Quantization parity | 5 GGUF files within 0.005 MCC of the HF model, 98.4-99.5% agreement | `benchmarks/reports/gguf/` |

## 2. Behavioural controls (does the model use sequence structure?)

Run on a stratified sample of 120 dev windows (60 per class) through the shipped Q5_K_M GGUF and llama-server. The pass
rules were written in the script header before running (`desktop/scripts/robustness-model.mjs`). Evidence:
`releases/evidence/windows/model_robustness.json`. Confidence intervals are wide because n is small.

| Input | MCC [95% CI] | Reading |
|---|---|---|
| original | 0.651 [0.514, 0.784] | consistent with the reported test MCC 0.672 (pre-declared rule: within 0.10) |
| bases shuffled inside each window | 0.349 [0.197, 0.495] | collapses to the GC-content-only level (that baseline scores 0.36 on test): the model uses order, not just composition (pre-declared rule: below 0.40, passed) |
| reverse complement | 0.519 [0.369, 0.664] | not strand-invariant, so the app scores the reverse complement only as a separate, explicit action |
| 5% of bases replaced by N | 0.624 [0.492, 0.753] | barely affected |
| 5 bases trimmed from each end (60 bp) | 0.567 [0.417, 0.702] | moderate loss, as expected for an untrained length |

Also measured: garbage input is scored confidently (2000 N's gives p1 = 0.99), which is why the app flags N-containing and
non-70-bp inputs as out of distribution instead of trusting the score.

## 3. Engine stress (shipped llama-server + tuned GGUF, CPU)

`desktop/scripts/stress-engine.mjs`, evidence `releases/evidence/windows/stress_engine.json`. 23 of 23 checks passed on the
final run (a first run found two real defects, fixed and re-run; see "Defects found by testing").

* Authentication: requests without or with a wrong key get 401. Listens on 127.0.0.1 only (checked with netstat).
* Determinism: 10 sequences x 3 repeats give bit-identical scores; 2-way concurrency flips no label.
* Hostile requests: invalid JSON, empty object, 20,000- and 400,000-character prompts, control/unicode characters, negative
  n_predict and huge n_probs all leave the engine healthy.
* Maximum length: five worst-case 2000 bp inputs (up to 1,087 prompt tokens) all score.
* 20 aborted requests leave the engine healthy; killing the engine makes requests fail in milliseconds, not hang.
* Sustained load: 300 requests, 0 errors, latency flat (6.2 s then 6.0 s per request pair), memory flat
  (4056 MB to 4057 MB, 0.01 MB per request).

## 4. Application tests

| Suite | Result |
|---|---|
| Unit, property and render tests (Vitest): sequence utilities, prompt parity, IPC schemas, CSV export, fuzz (5,000 random strings, 3,000 random IPC payloads), learning-loop numerics against scikit-learn fixtures, charts and Benchmarks view | 419 passed, 1 skipped (20 files; the skipped one is an opt-in test on a real model file) |
| Typecheck (`tsc --noEmit`) | clean |
| Python (pytest) | 97 passed (`ml/tests` and `ml/training`: metric re-derivation from raw predictions for every run, the same from the sequence-free public files, prompt-format parity, data prep) |
| Real-window UI end-to-end on the tuned model (`desktop/tests/e2e/ui.e2e.mjs`), 31-method typed bridge | 10/10 |
| Real-window layout end-to-end (`layout.e2e.mjs`): the real OS window resized to 1280x820, minimum 980x640, maximized, restored, 1600x1000; page fills the window, no overflow, nothing clipped | 23/23 |
| Real-window stress and failure-mode end-to-end (`stress.e2e.mjs`, tuned model, no mocks) | 24/24 (see below) |
| Installer lifecycle on the FINAL build (silent install, packaged smoke test with the recommended model, 10-check UI suite against the installed exe, uninstall) | verified, see "The installed build" below |

### App-level stress and failure modes (24 checks, `releases/evidence/windows/stress_app_e2e.json`)

CSP effective on the file:// page; 6 hostile inputs (script tags, SQL, path traversal, control characters, spreadsheet
formulas, emoji) leave the UI responsive with nothing injected; a 5 MB pasted sequence is rejected in about 2 s; a 6,000-record
paste loads as 5,000 with an explicit truncation notice in about 4 s and the UI stays responsive; cancelling a running batch
stops it (4 of 40 scored) and nothing is scored afterwards; the engine still scores correctly after a cancel; 6 simultaneous
engine starts leave exactly one engine process; killing the engine makes the next request fail in milliseconds, the UI shows
"Engine error", a restart works and exactly one engine child remains; all 5 sockets of the app's process tree are loopback, all
listeners are on 127.0.0.1 and no UDP sockets are bound; memory does not grow; closing the window leaves no llama-server.

### The recommended model (spaced input) through the real app

Every real-window suite was re-run with the spaced-input GGUF as the loaded model (separately tagged evidence files, the
first model's files untouched): UI 10/10 (`ui_e2e_v2spaced.json`), scan pipeline 37/37 (`scan_e2e_v2spaced.json`:
2,100 bp = 59 windows, cancel and resume, BED/bedGraph/CSV checked, scan scores within 0.04 of the full-precision model,
fast screen, 100,000 windows prepared in 1.4 s), stress and failure modes 24/24 (`stress_app_e2e_v2spaced.json`), layout
at five window sizes, and a regression run of the first model through the hash-match fallback (UI 10/10,
`ui_e2e_v1recheck.json`). Engine level, v2 GGUF: stress 28/28 (`stress_engine_v2spaced.json`), parity 98.67% on 300
dev windows with z correlation 0.9995 (`engine_eval_v2spaced_dev300.json`), a 2,000 bp prompt is 2,040 tokens in a 4,096
token slot, behavioural controls original 0.734 vs shuffled 0.250 (`model_robustness_v2spaced.json`), speed 1.2x slower
per window than the first model (range 1.11-1.36x, `speed_comparison_v2spaced_vs_run1.json`).

### The installed build (Windows x64, unsigned)

`desktop/release/GeneLens Setup 0.1.0.exe`, 130.9 MB, SHA-256 `b56a241b1a6a293dc9ce1318535d0ba7504baa1e5cda5fdc9130fce2135578f9`
(the FINAL build: it includes the app icon, the single-executable engine bundle and the disabled fuses). Silent install into a
clean folder takes about 16 s. The packaged `GeneLens.exe --smoke-test` with the recommended (spaced-input) model reached
"ready", identified the model by its hash prefix `7a74b48a`, scored deterministically (repeat identical) and exited 0
(`smoke_installed_final.json`). The same 10-check UI suite then drove the **installed executable** in a real window: 10/10
(`ui_e2e_final_installed.json`: no Node access in the renderer, 31-method typed bridge, internet blocked, UI score 0.0061 vs
0.0046 from the full-precision model, out-of-distribution and invalid-input handling, FASTA batch). Uninstalling removed the
install folder, and no GeneLens or engine process remained (an earlier identical run also confirmed the registry entry is
removed). Unit tests on this build: 447 passed, 1 skipped (22 files); typecheck clean. Not tested: a machine without the build
tools (this machine is the only Windows target used), code signing (unsigned: SmartScreen will warn), macOS.

## 5. Security review and dependency audit

An independent reviewer (a separate agent that did not write the code) read the main process, preload, IPC schemas and views.
Confirmed findings and their status:

| Finding | Status |
|---|---|
| Production CSP not enforced for file:// pages | fixed (CSP meta tag injected at build time); verified in the real app: policy is `script-src 'self'` only, an injected inline script does not run, `connect-src 'none'` (stress e2e) |
| CSV formula injection through FASTA headers | fixed (`src/shared/csv.ts`), covered by tests |
| Concurrent engine starts could orphan a llama-server | fixed (serialised start); verified in the real app: 6 simultaneous start requests leave exactly one llama-server child (stress e2e) |
| Model import could overwrite or truncate the active model | fixed (temp file, hash check, atomic rename; same-file guard) |
| Whole llama.cpp bundle shipped (about 20 unused executables incl. an RPC server) | fixed and verified in the packaged output: 25 files, 45.5 MB (was 53 files, 62 MB), `llama-server.exe` is the only executable |
| Electron fuses (RunAsNode, NODE_OPTIONS, inspect) left on | fixed and verified with `@electron/fuses read` on the packaged exe: RunAsNode, EnableNodeOptionsEnvironmentVariable and EnableNodeCliInspectArguments Disabled; OnlyLoadAppFromAsar Enabled |
| Unbounded FASTA input in the renderer | fixed: parser bounded, 16 MB file cap, explicit truncation notice |
| Loopback allowed in the packaged build; dead `shell.openExternal` handler; unhandled preload import error; API key in argv | fixed |
| Not fixed (documented) | binary hash checked only at fetch time; the model checksum is trust-on-first-use; installer unsigned; port-race hardening |

`npm audit`: 0 vulnerabilities in production dependencies. 6 moderate advisories in `electron-builder` (a minimatch
denial-of-service, build-time only, not shipped); the suggested fix is a major-version downgrade, so it is accepted.
No secrets found in the tree (pattern scan for tokens, keys and bearer headers).

## 6. Publication hygiene (what `git add .` would publish)

Checked by pointing git at a scratch directory (no `.git` is created in the project): 511 files, 45.3 MB, largest file under
1 MB. Findings and fixes: the multi-task raw data (hundreds of MB), two checkpoint archives (730 MB and 490 MB) and every
per-row prediction file that carries benchmark **sequences** would have been committed; they are now ignored in `.gitignore`.
Sequence-free replacements are generated by `scripts/make_public_predictions.py` into `benchmarks/predictions_public/` (45 files,
sequence replaced by a SHA-256 prefix; `ml/tests/test_public_predictions.py`: every system's MCC, accuracy and AUROC recomputed from
them match the stored metrics, and the hashes align row by row with `data/clean/test.csv` when the data is present). One test
fixture held 500 real GUE windows and was regenerated from synthetic windows (the shipped pre-filter data is unchanged; 51
pre-filter tests pass). Final scan of every file that would be committed against all 437,256 GUE sequences held locally: 0 files
contain an exact benchmark sequence (13 files contain synthetic example DNA). No email addresses, usernames or local
user paths remain in those files.

## Defects found by testing (kept on record)

1. The 2000 bp maximum the app advertised failed in the engine: the context was 2048 tokens split over 2 slots (1024 each)
   and long DNA needs up to about 1,100 tokens. Fixed by `-c 8192`.
2. Memory grew without bound at about 2.5 MB per request: llama.cpp's host prompt cache (default 8 GB) kept every request.
   Fixed with `-cram 0`; growth is now 0.01 MB per request.
3. Test bugs (not product bugs), found and corrected: a CSV round-trip test that confused a literal leading apostrophe with the
   escape; an `eval()` CSP probe that cannot work through the DevTools protocol (replaced by an assertion on the policy text plus
   a real injected-script probe); and Playwright's `page.fill` freezing the page for about 6 minutes on a 450 KB paste (the app
   itself takes 13 ms to set that value and 1.8 s to load it; large inputs are now delivered with the native value setter).
4. Test windows opened by early UI automation used viewport emulation, which left a smaller page inside a bigger window on the
   user's desktop. The layout tests now resize the real OS window instead.

## Not done

* macOS build and tests (CI workflow written, never executed).
* GPU offload on this machine's Quadro T2000 (the shipped engine is CPU-only).
* Native file-dialog automation (open/save dialogs) in the UI end-to-end tests.
* The installer is unsigned.
