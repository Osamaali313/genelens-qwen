# Competition submission guide (Qwen Pakistan Local Hackathon 2026)

Deadline: **Sat 28 Nov 2026, 11:59 PM Pakistan time (UTC+5)** = 18:59 UTC. Source: the event page
https://luma.com/zymwkh7c, as read by the research agent (re-read the live page once to confirm wording).

## What must be submitted (from the event page)

1. Weights or adapter **plus** the quantized version, public on Hugging Face or ModelScope.
2. A public GitHub repo whose README covers base model, data, method, hardware, and before/after results.
3. A 2-3 minute demo video of the model running locally.

The submission channel itself is not stated on the page: confirm with the organizers where to post links.

## What is automated here vs what needs your accounts

| Step | Who | Status |
|---|---|---|
| Train, evaluate, quantize, benchmark | this repo + Colab | see `IMPLEMENTATION_STATUS.md` |
| Model card, README, results tables | this repo | generated from measured files only |
| Upload adapter + GGUF to Hugging Face | **you** (needs your HF token) | commands below |
| Create public GitHub repo, push | **you** | commands below |
| Record 2-3 min demo | **you** | script in `docs/DEMO_SCRIPT.md` |
| Post links to the organizers | **you** | |

## Hugging Face upload (run on your machine; never paste the token into chat)

There are two variants (see `models/MODEL_CARD.md`): **spaced** (recommended, `models/adapter_v2_spaced`, GGUF in `models/gguf_v2`)
and **raw** (baseline, `models/adapter`, GGUF in `models/gguf`). Upload both, in separate folders, so the card's numbers can
be reproduced; the spaced one is the headline. Upload the `.manifest.json` files together with each GGUF: the desktop app
reads it to know which prompt format a model needs and refuses a model without one (for the raw file it also recognises the
shipped file by its SHA-256).

```bash
pip install -U "huggingface_hub[cli]"
hf auth login                      # paste your token locally
hf repo create <you>/genelens-qwen3-4b-promoter --type model
hf upload <you>/genelens-qwen3-4b-promoter models/adapter_v2_spaced spaced
hf upload <you>/genelens-qwen3-4b-promoter models/adapter raw
hf upload <you>/genelens-qwen3-4b-promoter models/MODEL_CARD.md README.md
hf repo create <you>/genelens-qwen3-4b-promoter-gguf --type model
hf upload <you>/genelens-qwen3-4b-promoter-gguf models/gguf_v2 spaced   # GGUF + .manifest.json + SHA256SUMS.txt
hf upload <you>/genelens-qwen3-4b-promoter-gguf models/gguf raw         # raw Q5_K_M + gguf_manifest.json
```

Check the GGUF hashes after the upload against `models/gguf_v2/SHA256SUMS.txt` (spaced Q5_K_M:
`7a74b48ad784b129de5616b399591d0836bdec7740c203e34e1fa3a49e698038`). Before uploading, check `models/` for stray `RESCUE_*` or
partial files and delete them: only complete, hash-verified files should go up.

**Installer:** attach `desktop/release/GeneLens Setup <version>.exe` (Windows, unsigned: SmartScreen will warn) to a GitHub
Release, not to the git tree. Users install it, download the GGUF and its manifest from Hugging Face on a networked machine,
then import them in the app's **Models** tab (the app itself never downloads anything).

Licence notes: Qwen3 is Apache-2.0 (include the licence text and a modification notice). The GUE data has
no stated licence, so the data is NOT uploaded; the repo ships the download script only.

## GitHub

```bash
git init && git add . && git commit -m "GeneLens-Qwen"
gh repo create <you>/genelens-qwen --public --source=. --push
```

Before pushing: confirm `.gitignore` excludes `data/gue_prom_core_all`, `data/clean`, model weights and
`node_modules`, and that no token or key is in the tree.

## Honest-claims checklist

* Every number in the README comes from a file under `benchmarks/reports/`.
* Say that results are in-distribution GUE scores (about 28% of test sequences share an exact 24-mer
  with training) and that this is a research tool, not a diagnostic.
* Do not claim state-of-the-art: published MCC on this task is roughly 64-73 for specialist DNA models.
* If any build (macOS DMG, Windows EXE) was not executed and smoke-tested, say so.
