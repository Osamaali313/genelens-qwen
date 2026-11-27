# Windows evidence

Machine: Windows 11 x64, Intel i5-10400H class CPU (4 threads used), 31 GB RAM, Quadro T2000 (not used by the engine).
All runs are unsigned builds. Timestamps inside the JSON files come from this machine's clock (UTC).

| File | What was run | Model used | What it proves | What it does NOT prove |
|---|---|---|---|---|
| `smoke1.json` | Built app (unpackaged) `--smoke-test` | **base** Qwen3-1.7B Q4_K_M (plumbing file) | main process -> import + checksum -> `llama-server` spawn -> health -> scoring -> repeat identical -> exit 0 | anything about our tuned model |
| `smoke_pkg.json` | Packaged `win-unpacked/GeneLens.exe --smoke-test` | same base 1.7B file | the engine binary inside the package is found and works | tuned-model quality |
| `smoke_installed.json` | App launched from the **NSIS-installed** location, then uninstalled | same base 1.7B file | install -> launch -> model load -> score -> clean exit (no leftover engine process) -> uninstall (install dir and registry entry removed) | tuned-model quality |
| `engine_eval_q5km_tuned.json` | `desktop/scripts/eval-engine.mjs`: shipped Windows `llama-server` + the **tuned Q5_K_M GGUF**, first 200 dev rows | **tuned** Q5_K_M (SHA-256 verified against the VM export) | the tuned GGUF scores correctly on this CPU: MCC 0.670, 97.0% agreement with the HF model on those 200 rows; **2.8 s per sequence** on 4 threads | statistical precision (n=200) |
| `ui_e2e.json` | `desktop/tests/e2e/ui.e2e.mjs`: real Electron window driven over the DevTools protocol | **tuned** Q5_K_M | engine reaches ready; renderer has no Node access; only the typed 14-method API is exposed; the renderer cannot reach the internet; a real dev sequence scores 0.0098 in the UI vs 0.0086 from the HF model; GC content shown; a 71 bp input is flagged out of distribution; invalid characters are rejected; a 3-record FASTA batch scores all records | native file dialogs (open/save) are not exercised; macOS |

## Failures and corrections (kept on record)

* The first `ui_e2e` run passed 9 of 10 checks. The failing check was a wrong assertion in the test (it expected a 13-method
  API; the real, intended API has 14). The test was corrected and re-run: 10 of 10 passed. The app code was not changed for that check.
* The very first `eval-engine` attempt failed ("engine not ready") because the script passed a relative model path to a server
  launched from its own folder; the script now resolves the path first.
* The three `smoke*` JSON files originally contained a hard-coded `"offline": true` field that nothing verified; the field was removed from the
  app afterwards. Those files predate the removal and still carry it: ignore it. Offline behaviour is tested by the
  `renderer cannot reach the internet` check in `ui_e2e.json`.

## Known limitations

* Speed: about 2.8 s per sequence on a 4-thread CPU, so a 5,000-sequence batch takes hours. GPU offload was not evaluated.
* The installer is unsigned: Windows SmartScreen will show a warning (More info -> Run anyway).
* macOS has not been built or run.
