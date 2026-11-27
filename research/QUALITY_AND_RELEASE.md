# GeneLens-Qwen: Competition Rules, Licensing, Security and Release QA

Workstream G. Researched 2026-11-26. Legend: [VERIFIED] = fetched from the cited page today; [SECONDARY] = reported by a non-primary source; [GENERAL] = from general knowledge, not fetched today; [UNVERIFIED] = could not confirm.

---

## 1. Official hackathon rules (Qwen Local Hackathon 2026, Qwen Pakistan)

Source: https://luma.com/zymwkh7c (the only rules page; the page itself lists no Discord, Devpost or separate rules document) [VERIFIED].

| Item | What the page says | Status |
|---|---|---|
| Name / organizer | "Qwen Local Hackathon 2026", organized by Qwen Pakistan, hosted on Luma by Junaid Shaukat; ~375 going | VERIFIED |
| Format | Virtual, one week, fully online, free. "You don't need a big GPU" (laptop, Apple Silicon Mac, or free Colab/Kaggle is enough) | VERIFIED |
| Registration | Closed: "is not currently taking registrations". Closed Fri 20 Nov, 11:59 PM | VERIFIED. **GAP: if your team did not register before 20 Nov, eligibility is unconfirmed. Ask the organizers (WhatsApp community) today.** |
| Kickoff | Mon 23 Nov, 7:00 PM, live on Google Meet | VERIFIED |
| Build week | Mon 23 Nov to Sat 28 Nov, help via WhatsApp. Kit README's "Nov 23-28" is correct | VERIFIED |
| **Submission deadline** | **Sat 28 Nov, 11:59 PM, Pakistan time** (PKT = UTC+5, so 18:59 UTC) | VERIFIED. The year is not printed on the page, but 23 Nov = Monday and 28 Nov = Saturday match 2026. |
| Results | Sun 29 Nov, 8:00 PM (Pakistan time) | VERIFIED |
| Team size | "Solo or teams of up to 3." | VERIFIED |
| Models | "Use any small open-weight Qwen model and follow its license." Models are not trained from scratch. Page examples: Unsloth, LLaMA-Factory, MLX for fine-tuning; llama.cpp, Ollama, MLX, vLLM for running | VERIFIED. Qwen3-4B and Qwen3.5 small models both qualify as "small open-weight Qwen". |
| Required technique | Do at least one of: fine-tune (LoRA/QLoRA), quantize for everyday hardware, run locally (llama.cpp/Ollama/MLX/vLLM); then build a small demo. "If it runs on your machine and solves a real problem, it counts." | VERIFIED |
| Eligibility on freshness | "Build during the hackathon week; older projects don't qualify." | VERIFIED. Do all adaptation work (training, eval, packaging) from 23 Nov onward and keep git history/timestamps that show it. Pre-existing kit scaffolding is preparation, as the kit README already says. |
| Data | "Use only datasets you're allowed to use, and never include private or personal data." | VERIFIED. GUE is a public genomic benchmark but its license is unstated (section 2a). |
| **Submission artifacts (3)** | (1) "Your model: fine-tuned weights or adapter, plus the quantized version if you made one, published on ModelScope or Hugging Face." (2) "A public GitHub repo with a README covering the base model, data, method, hardware, and before-and-after results." (3) "A 2 to 3 minute demo video of the model running locally." | VERIFIED |
| Judging criteria | Usefulness, technical work, measured results, performance on modest hardware, write-up/demo clarity. "Judges' decisions are final." | VERIFIED. **GAP: no weights or percentages published.** Treat all five as roughly equal. |
| Prizes | Qwen API credits and official Qwen swag; exact prizes announced at kickoff. Winners need a free ModelScope account | VERIFIED |
| Local/offline inference rule | No explicit "offline-only" rule. The demo must show the model "running locally" | VERIFIED. Showing airplane-mode/offline in the video is a strong signal. |
| Open-sourcing | Public GitHub repo and public model on ModelScope or HF required | VERIFIED |

Note: the page summary was obtained through a fetch tool that paraphrases; quoted fragments above are as returned. Re-read the live page once yourself to confirm exact wording.

### Gaps to close with organizers (not on the page)
1. Where/how to submit (form, WhatsApp, email) and whether a registration confirmation is required. [UNVERIFIED]
2. Whether the deadline is enforced to the minute in PKT, and whether repo/model edits after the deadline are allowed. [UNVERIFIED]
3. Judging weights, judge panel, tie-break rules. [UNVERIFIED]
4. Video constraints beyond length (hosting, resolution, language). [UNVERIFIED]
5. Whether a desktop app (Electron) is acceptable as the "small demo" or judges also want a notebook/CLI reproduction path. Safe approach: ship both.
6. WhatsApp community link on the page: https://chat.whatsapp.com/KJ7NTEU86UKEdphUQI2vOP (login-gated, not fetched).

### Submission-day checklist derived from the rules
- [ ] Model repo public on HF and/or ModelScope with adapter + GGUF (quantized) and a model card (section 3).
- [ ] Public GitHub repo; README has: base model, data, method, hardware, before/after results (the five items the page lists, use those exact headings).
- [ ] 2-3 min video (stay under 3:00), shows local run, ideally offline.
- [ ] Submit with a buffer of several hours; target 18:00 PKT (13:00 UTC) Sat 28 Nov.
- [ ] Create a ModelScope account now (needed to receive credits).

---

## 2. Licensing and redistribution

### 2a. GUE dataset and the leannmlindsey mirror
- HF mirror https://huggingface.co/datasets/leannmlindsey/GUE: card says "This is a copy of the Genome Understanding Evaluation (GUE) that was presented in" the DNABERT-2 paper, points to https://github.com/MAGICS-LAB/DNABERT_2, and asks users to cite DNABERT-2 (arXiv:2306.15006). **No license field or license text on the card.** [VERIFIED]
- Upstream DNABERT-2 repo is Apache-2.0 (LICENSE file present). Its README distributes GUE through a Google Drive link and states **no separate data license or usage terms**; it does not say whether Apache-2.0 covers the data. [VERIFIED]
- The DNABERT-2 arXiv page is CC BY 4.0 (covers the paper only) and does not state GUE source licenses. [VERIFIED]
- Provenance of `prom_core_all`: [GENERAL / UNVERIFIED] the human promoter sets are believed to derive from the Eukaryotic Promoter Database (EPDnew). The EPD page fetched today shows **no license, terms or copyright for data**; a search found no explicit data license either (Wikipedia infobox says "Free without registration", secondary). The last EPDnew release (Nov 2023) is archived on Zenodo; its license field was not checked. [UNVERIFIED]
- **Conclusion:** GUE has no verifiable license. Safe practice:
  1. Do not copy GUE CSVs into the GitHub repo, installer, or HF model repo. Ship `scripts/download_dataset.py` (the kit's approach).
  2. Cite DNABERT-2 (arXiv:2306.15006), the leannmlindsey mirror, and EPDnew (Dreos et al., NAR 2017, 45:D51-55, the reference listed on the EPD page) in README and model card.
  3. State in the model card: "Training data: GUE prom_core_all (public benchmark; license not stated by authors or mirror); data not redistributed here."
  4. Demo/app sample sequences: a handful of snippets or generated examples, not the dataset.
  5. Optionally ask the DNABERT-2 authors (MAGICS-LAB) for license clarification and mention it in the README. Releasing adapter weights trained on public research data without a stated license is common but is a disclosed risk, not a guarantee.
- Personal data: public reference promoter sequences are not private human data. Never add user-supplied individual genomes to training; the app must not upload anything.

### 2b. Qwen3 / Qwen3.5 model licenses
- Qwen3-0.6B, Qwen3-4B and Qwen3.5-4B cards each show `license: apache-2.0`. The cards embed no license text and state no extra redistribution or naming conditions. VentureBeat reports Qwen3.5 small models (0.8B/2B/4B/9B) as Apache 2.0 on HF and ModelScope. [VERIFIED cards / SECONDARY news]. Confirm the LICENSE file in the official repo (Qwen/ namespace; many community re-uploads exist) before release.
- Qwen3.5-4B is multimodal ("Causal Language Model with Vision Encoder"). Check llama.cpp support for the architecture and GGUF conversion before choosing it; the card gives no llama.cpp requirements. [UNVERIFIED]
- Apache-2.0 obligations for fine-tuned weights, adapters and GGUF (derivative works) [GENERAL]:
  - Include a copy of the Apache-2.0 license (LICENSE file in each HF/ModelScope repo and in the installer's third-party notices).
  - Retain upstream copyright/NOTICE text; state that you modified the model (fine-tuned and quantized).
  - Simplest: release your adapter/GGUF under Apache-2.0 too.
  - No trademark grant: name it "GeneLens-Qwen, fine-tuned from Qwen/Qwen3-4B"; do not imply Alibaba/Qwen endorsement. Use `base_model:` metadata for attribution.
  - Keep the Apache warranty disclaimer and add the research-use disclaimer (section 3).
- If you reuse a community GGUF instead of converting your own merged weights, check that repo's license too. Prefer converting yourself with llama.cpp.
- Unsloth (training only, not shipped): core is Apache-2.0; optional components such as the Unsloth Studio UI are AGPL-3.0. Do not vendor Studio code into the app. [VERIFIED]

### 2c. Software licenses for the desktop app
| Component | License | Status |
|---|---|---|
| Electron | MIT. Packaged apps also contain Chromium and Node.js, hence many more licenses (Chromium ships `LICENSES.chromium.html`) | MIT VERIFIED; Chromium file [GENERAL] |
| node-llama-cpp | MIT; ships prebuilt binaries for macOS/Linux/Windows; if none match, it falls back to downloading llama.cpp and building with cmake (disable download with `NODE_LLAMA_CPP_SKIP_DOWNLOAD=true`) | VERIFIED |
| llama.cpp | MIT; bundles cpp-httplib (MIT), nlohmann/json (MIT), stb and miniaudio (public domain), sheredom/subprocess.h (public domain) | VERIFIED |
| React / react-dom | MIT | [GENERAL]; confirm with a license scanner |
| electron-builder | MIT; its NSIS installer toolkit is under a permissive zlib-style license | [GENERAL] |
| Vite, Tailwind and similar | MIT typical | [GENERAL] |

All permissive, as far as checked. Verify the full production dependency tree rather than assuming.

Attribution needed in a release:
1. `THIRD_PARTY_NOTICES.txt` shipped in the app (and linked in About) listing each shipped dependency, version, license and copyright. MIT and Apache-2.0 require the license text and copyright notice to accompany binary distributions.
2. Keep Electron's `LICENSE` and `LICENSES.chromium.html` in the packaged output (electron-builder normally includes them; verify in the unpacked folder).
3. Include Qwen's Apache-2.0 LICENSE and a modification statement beside the model file.
4. Automate: `npx license-checker-rseidelsohn --production --json`, or generate notices from the SBOM; fail CI on GPL/AGPL/unknown licenses in production deps. [GENERAL]
5. Electron's README asks that use of Electron logos follow the OpenJS Foundation trademark policy. [VERIFIED]

---

## 3. Responsible-use language and model card

Place in: app first-run dialog (acknowledge before use), About screen, every exported report/CSV/JSON header, README top, HF/ModelScope model card.

Suggested text:

> **GeneLens-Qwen is a research and educational prototype. It is not a medical device and is not intended for diagnosis, treatment, screening, risk assessment, or any clinical or patient-care decision.** It predicts whether a short DNA sequence resembles a human core promoter, using a fine-tuned language model evaluated on a public benchmark (GUE prom_core_all). Outputs are model preferences, not calibrated biological probabilities, and may be wrong, especially on sequences unlike the training data. Do not use it to interpret an individual's genome or variants. Validate results with independent experimental or established bioinformatic methods. All processing happens on your device; no sequence is uploaded.

Also:
- Privacy: warn users not to paste identifiable human genomic data; exports may contain sequences and must be handled under the user's local data-protection rules. No telemetry; state it.
- State model limits: binary task, fixed short sequence length, human only, benchmark-specific, possible homology leakage, comparison with the GC/char n-gram logistic-regression baseline, confidence intervals.
- Avoid "clinically validated", "diagnostic", "FDA/CE". Use "research use only". [GENERAL: software intended for diagnosis is regulated as a device; RUO labelling plus disclaimer is the standard mitigation.]

### HF model card requirements (https://huggingface.co/docs/hub/model-cards) [VERIFIED]
The model card is the repo `README.md` with YAML metadata. It "should describe": the model; its intended uses and potential limitations, including biases and ethical considerations; training params and experimental info; datasets used; evaluation results.

Metadata to set:
```yaml
---
license: apache-2.0
base_model: Qwen/Qwen3-4B          # Hub infers adapter/finetune/quantized relation
base_model_relation: adapter       # use "quantized" for the GGUF repo
library_name: peft                 # set explicitly; not auto-detected for new repos
pipeline_tag: text-generation
tags: [genomics, dna, promoter, lora, qlora, unsloth, gguf, research-use-only]
datasets: [leannmlindsey/GUE]
language: [en]
# optional: model-index (structured eval results)
---
```
Body sections: Model description; Intended use and out-of-scope use (clinical); Limitations and bias; Training data (with the license caveat); Training procedure (LoRA rank/alpha, LR, epochs, seed, hardware, library versions); Evaluation (validation vs single frozen test run, base vs tuned, CIs, baseline); How to run locally (llama.cpp command); Files with a SHA-256 table; Citation (DNABERT-2, Qwen3, your repo); License and acknowledgements. Upload `LICENSE`. Mirror the card on ModelScope.

---

## 4. Supply-chain hygiene

**npm**
- Commit `package-lock.json`; use `npm ci` in CI so versions and integrity hashes are enforced. Pin Electron and electron-builder exactly (no `^`). Consider `ignore-scripts=true` for CI installs, then run only the needed scripts (Electron, node-llama-cpp binary setup) and review what they download. [GENERAL]
- `npm audit --omit=dev --audit-level=high`: exit is non-zero at or above the threshold; the option "does not filter the report output, it simply changes the command's failure threshold." Also run a full `npm audit` for the report. [VERIFIED]
- `npm audit signatures` verifies registry signatures and provenance attestations of downloaded packages; use the latest npm CLI. [VERIFIED]
- Record accepted risks (dev-only findings) in `SECURITY.md`.
- Electron hardening (renderer is untrusted) [GENERAL]: `contextIsolation: true`, `nodeIntegration: false`, `sandbox: true`, strict CSP, no remote content, block `will-navigate` and new windows, validate IPC arguments and file paths. Electron Fuses: disable `RunAsNode` and `EnableNodeCliInspectArguments`, enable `OnlyLoadAppFromAsar`. Enforce offline: cancel all non-`file://` requests in `session.webRequest.onBeforeRequest`.
- ASAR packaging with `asarUnpack` for native `.node`/llama.cpp binaries; confirm they exist for each shipped OS/arch in the built artifact.

**Model integrity (SHA-256)**
- Produce `SHA256SUMS.txt` for adapter, merged safetensors, GGUF and installers (`sha256sum`, `shasum -a 256`, or PowerShell `Get-FileHash -Algorithm SHA256`).
- The app embeds the expected GGUF SHA-256 and verifies by streaming hash before loading; refuse on mismatch and show a clear message. If the model is fetched on first run, download only from the pinned HF/ModelScope HTTPS URL and verify before use. That conflicts with a strictly offline install, so prefer bundling the model or supporting side-loading.
- Load only safetensors/GGUF in the app; never pickle (`.bin`/`.pt`). Publish hashes in README, model card and GitHub Release body.
- Optional: sign the checksum file (minisign/gpg) or use GitHub artifact attestations. [GENERAL]

**SBOM options**
- CycloneDX for npm: `npx @cyclonedx/cyclonedx-npm --omit dev --of JSON -o sbom.cdx.json --sv 1.7`. Flags: `--output-format`/`--of` (JSON or XML), `--output-file`/`-o`, `--omit dev`, `--spec-version`/`--sv` (1.2 to 1.7), `--package-lock-only`, `--validate`. Needs Node >= 20.18 and npm >= 9. [VERIFIED]
- Alternatives: `syft dir:<unpacked app> -o cyclonedx-json` (also sees bundled native libs) and SPDX output from syft; `npm sbom` on npm 9+. [GENERAL]
- An npm SBOM will not list the model or llama.cpp binaries: add manual entries (base model, adapter, GGUF with hashes, llama.cpp version, Electron/Chromium version). Attach the SBOM to the GitHub Release.

**Python/training side:** pin versions and save `pip freeze` from the Colab run; record Unsloth, transformers, peft, trl versions in the README.

---

## 5. Release checklist (Windows NSIS + macOS DMG)

Pre-release
- [ ] Hackathon artifacts ready: HF/ModelScope models, public GitHub repo, under-3-minute video (section 1).
- [ ] Work done after 23 Nov; git history shows build-week timestamps.
- [ ] Frozen test set evaluated once; metrics, baseline and CIs in README and model card; no unsupported claims.
- [ ] Version bump, CHANGELOG, git tag, clean tree, reproducible build from the tag.
- [ ] `npm ci`, `npm audit --omit=dev --audit-level=high`, `npm audit signatures` clean or documented.
- [ ] Lint, typecheck, unit tests pass; Electron security settings reviewed; zero network calls at runtime (section 6).
- [ ] No secrets or local paths in repo or `app.asar` (extract with `npx asar extract` and grep; run gitleaks).
- [ ] LICENSE (app), THIRD_PARTY_NOTICES, Qwen Apache-2.0 license plus modification statement, model card, `SECURITY.md`, responsible-use text in README/app/exports.
- [ ] SBOM generated; `SHA256SUMS.txt` covers installers and model files.
- [ ] Dataset files not in repo or installer; only download script and citations.

Build
- [ ] Build each OS on that OS (or CI runner): Windows `nsis` x64; macOS `dmg` for arm64 (plus x64 if feasible; node-llama-cpp binaries are per-arch). A mac DMG cannot be built properly from Windows.
- [ ] `asarUnpack` includes node-llama-cpp native binaries; GGUF placed in `extraResources`, not inside ASAR (large file, needs a real path for mmap). Check installer size; a multi-GB bundled model can hit NSIS packaging limits, in which case ship the model as a separate download/side-load file. [GENERAL]
- [ ] Windows: test on a machine without dev tools in case the VC++ runtime is missing. [GENERAL]
- [ ] macOS Apple Silicon: native code needs at least an ad-hoc signature to run; check with `codesign -dv --verbose=4 GeneLens.app`. [GENERAL]

Publish
- [ ] Draft GitHub Release with installers, SHA256SUMS, SBOM, notes (known issues, unsigned-install instructions from section 7).
- [ ] Download the published artifacts back, re-verify hashes, and smoke-test those copies (not local build output).
- [ ] README top: demo video link, research-use-only notice, quick start, hardware requirements, results table.
- [ ] Tag model repos with the same version and link the Release.

---

## 6. Installer smoke-test checklist

Use a clean VM or machine per platform (Windows 11 VM/Sandbox snapshot; a macOS machine not used for development, Apple Silicon and Intel if both are shipped). Test the downloaded Release artifact with the browser's Mark-of-the-Web/quarantine flag intact, so you see what users see. Record OS build, RAM, CPU/GPU, pass/fail, time to first prediction.

| # | Step | Windows NSIS | macOS DMG | Pass criteria |
|---|---|---|---|---|
| 1 | Verify download | `Get-FileHash -Algorithm SHA256 .\GeneLens-Setup.exe` | `shasum -a 256 GeneLens.dmg` | Matches SHA256SUMS |
| 2 | Install | Run installer; expect SmartScreen (section 7). Check install dir, shortcuts, no unnecessary admin prompt | Open DMG, drag to Applications, eject | Correct name, icon, version; sane size |
| 3 | Launch | Start menu | Open from Applications; Gatekeeper prompt expected if not notarized | Window within ~10 s, no crash, responsible-use dialog shows |
| 4 | Model load | GGUF located, SHA-256 verified | same | Progress UI; RAM as expected; clear error and recovery if file missing/corrupt (rename it to test) |
| 5 | Prediction | Known positive and negative promoter sequences; invalid input (non-ACGT, empty, too long, lowercase, N) | same | Labels match the Colab golden examples; invalid input rejected with message; deterministic; latency recorded; UI responsive; cancel works |
| 6 | Offline | Disable network adapter/airplane mode, restart, repeat step 5; check with `netstat`/Resource Monitor or a firewall block rule | Wi-Fi off; check with `nettop` or Little Snitch | Works with no network; zero outbound attempts (no update checks, CDN fonts, telemetry) |
| 7 | Export | Export CSV/JSON/report to a path with spaces/unicode | same | File opens; has responsible-use header, model version, hash, timestamp; no unexpected data |
| 8 | Persistence | Close/reopen; settings and history as designed | same | Data under `%APPDATA%\GeneLens` / `~/Library/Application Support/GeneLens`; nothing written to the install dir |
| 9 | Exit | Close window and tray/menu quit | Cmd+Q and red button | No orphan processes; memory released (Task Manager/Activity Monitor) |
| 10 | Upgrade | Install new version over old | Replace app | Settings preserved |
| 11 | Uninstall | Settings > Apps uninstall; check install dir, shortcuts, registry uninstall entry, user data policy | Drag to Trash; document that Application Support data remains | Clean removal; no leftover processes; behavior documented |
| 12 | Edge cases | 4-8 GB RAM, spaces and non-ASCII in paths, non-admin user, Defender active | Low RAM, quarantine flag, different macOS versions, Rosetta if x64 | Graceful errors, no hard crash, no antivirus false positive |

Also record installer size, cold/warm start, sequences/sec on CPU and on GPU/Metal, and peak RAM; these feed the "performance on modest hardware" criterion and the video.

---

## 7. Unsigned builds: what happens and what to tell users

### Windows (NSIS)
- SmartScreen checks downloaded installers against lists of known-unsafe and well-known files. Per Microsoft: "If a URL, a file, an app, or a certificate has an established reputation, users don't see any warnings. If there's no reputation, the item is marked as a higher risk and presents a warning to the user." [VERIFIED]
- Electron docs: without signing "Windows will treat your app as completely unsigned and display the equivalent warning dialogs." EV certificates must sit on FIPS 140 Level 2 hardware; Azure Artifact Signing is the cheapest route and "gets rid of SmartScreen warnings" but is limited to developers in certain countries. [VERIFIED] Eligibility for a Pakistan-based team is unconfirmed [UNVERIFIED] and onboarding will not finish before 28 Nov.
- Typical dialog: "Windows protected your PC" with "Unknown publisher". [GENERAL]
- Maintainer follow-up: report false positives at https://www.microsoft.com/wdsi/filesubmission/ and choose Microsoft Defender SmartScreen. [VERIFIED]

User instructions:
1. Download only from the official GitHub Release and compare the SHA-256 in the release notes (`Get-FileHash`).
2. Run the installer. On "Windows protected your PC", click **More info**, check the file name, then **Run anyway**.
3. Alternative: right-click the file > Properties > tick **Unblock** > OK, then run.
4. If antivirus quarantines it, verify the hash and report it; false positives are common for unsigned Electron apps with native binaries.

### macOS (DMG)
- Electron docs: macOS needs code signing plus notarization (Apple Developer Program annual fee; Xcode on a Mac). Unsigned or improperly signed apps can show "The app is damaged" on Sonoma. "Squirrel.Mac requires the app to be signed for automatic updates to work at all", so the unsigned build must not rely on auto-update. [VERIFIED]
- Apple's documented path for apps from an unidentified developer: System Settings > Privacy & Security > Security section > **Open Anyway**, then enter your login password. The button is available for about an hour after the blocked launch. Apple warns: "Overriding security settings to open an app is the most common way that a Mac gets infected with malware." [VERIFIED]
- [GENERAL] Since macOS Sequoia (15) Control-click > Open no longer bypasses Gatekeeper; use the Privacy & Security route. Apple Silicon needs at least an ad-hoc signature. For an app wrongly reported as "damaged", users who have verified the SHA-256 can run `xattr -dr com.apple.quarantine /Applications/GeneLens.app`.

User instructions:
1. Drag GeneLens to Applications (do not run from inside the DMG).
2. Double-click it; if blocked, dismiss the dialog.
3. System Settings > Privacy & Security > scroll to Security > **Open Anyway** next to GeneLens > enter password > Open.
4. If it says "damaged", verify the hash first, then use the `xattr` command above.

### Disclosure text for README and Release notes
> This build is **not code-signed or notarized** because it is a hackathon prototype, so your OS will warn you. Verify the SHA-256 listed below and follow the install steps for Windows (SmartScreen: More info > Run anyway) or macOS (System Settings > Privacy & Security > Open Anyway). The app makes no network connections. Full source and build instructions are in this repository so you can build it yourself.

Give judges a low-friction alternative: a portable Windows zip, plus the Colab notebook and a plain `llama.cpp` command in the README.

---

## 8. Priority actions before the 28 Nov 23:59 PKT deadline
1. Confirm registration status and the submission channel with organizers (largest unverified risk).
2. Publish adapter and GGUF with a complete model card (YAML, limitations, research-use-only text, SHA-256 table, dataset citation) on HF and/or ModelScope.
3. Public GitHub README with the five required items; do not commit GUE data.
4. Record the 2-3 minute demo showing the model loading from a local file with hash check, a prediction, and airplane mode.
5. Run the section 6 smoke test on at least one clean Windows and one macOS machine; ship unsigned with the section 7 instructions.
6. Attach `SHA256SUMS.txt`, SBOM and THIRD_PARTY_NOTICES to the GitHub Release.

## Sources
- https://luma.com/zymwkh7c
- https://huggingface.co/datasets/leannmlindsey/GUE
- https://github.com/MAGICS-LAB/DNABERT_2 ; https://arxiv.org/abs/2306.15006
- https://epd.expasy.org/epd/EPDnew_database.php
- https://huggingface.co/Qwen/Qwen3-4B ; https://huggingface.co/Qwen/Qwen3-0.6B ; https://huggingface.co/Qwen/Qwen3.5-4B
- https://venturebeat.com/technology/alibabas-small-open-source-qwen3-5-9b-beats-openais-gpt-oss-120b-and-can-run
- https://github.com/withcatai/node-llama-cpp ; https://github.com/ggml-org/llama.cpp ; https://github.com/electron/electron ; https://github.com/unslothai/unsloth
- https://www.electronjs.org/docs/latest/tutorial/code-signing
- https://support.apple.com/guide/mac-help/open-a-mac-app-from-an-unidentified-developer-mh40616/mac
- https://learn.microsoft.com/en-us/windows/security/operating-system-security/virus-and-threat-protection/microsoft-defender-smartscreen/
- https://huggingface.co/docs/hub/model-cards
- https://docs.npmjs.com/cli/v10/commands/npm-audit
- https://github.com/CycloneDX/cyclonedx-node-npm
