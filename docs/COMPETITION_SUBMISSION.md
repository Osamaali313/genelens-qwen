# Competition submission guide (Qwen Pakistan Local Hackathon 2026)

Deadline: **Sat 28 Nov 2026, 23:59 Pakistan time (UTC+5)** = 18:59 UTC. A pull request created at or after 19:00:00 UTC is
labelled `late` and not judged; editing a PR later does not change its creation time.

## What counts as submitted

All three, or it does not count:

1. **A pull request** to [junaiddshaukat/finetune-anywhere](https://github.com/junaiddshaukat/finetune-anywhere) adding one folder,
   `showcase/qwen-local-hackathon-2026/genelens-qwen/`, with `model.yaml`, `README.md` and small assets (each file under 5 MB, no weights).
2. **A demo post** on LinkedIn or X (1 to 3 minutes of video) that tags M Junaid (@junaiddshaukat) and Qwen Pakistan and uses
   `#QwenLocalHackathon`. Its URL goes into `demo_video` in `model.yaml`, which the schema **requires** for hackathon entries.
3. **The submission form** (https://forms.gle/YXAUgFyoJ8TstaGeA), one per team, with the PR link and the demo post link.

Because we fine-tuned, `model.yaml` also needs `model_link` (a public Hugging Face model), a real `before_after`, and the
`dataset` block. The entry validator is `scripts/validate_showcase.py` in the organizers' repo.

## Where each artefact lives

| Artefact | Location |
|---|---|
| Weights, adapters, GGUF (spaced and raw) | Hugging Face: `OsamaAli313/genelens-qwen3-4b-promoter` (folders `spaced/` and `raw/`) |
| Code, desktop app, tests, benchmarks, diagrams | GitHub: `Osamaali313/genelens-qwen` |
| Windows installer (unsigned) | GitHub Releases of the same repo, not the git tree |
| Entry folder for the hackathon | the PR above |

## Hugging Face upload

Run once with a **write** token, entered locally (`hf auth login`); never paste a token into a chat or a file.

```bash
hf repo create OsamaAli313/genelens-qwen3-4b-promoter --type model
hf upload OsamaAli313/genelens-qwen3-4b-promoter <staging>/README.md README.md
hf upload OsamaAli313/genelens-qwen3-4b-promoter <staging>/assets assets
hf upload OsamaAli313/genelens-qwen3-4b-promoter models/adapter_v2_spaced spaced/adapter --exclude "README.md"
hf upload OsamaAli313/genelens-qwen3-4b-promoter models/gguf_v2 spaced/gguf
hf upload OsamaAli313/genelens-qwen3-4b-promoter models/adapter raw/adapter --exclude "README.md"
hf upload OsamaAli313/genelens-qwen3-4b-promoter models/gguf raw/gguf
```

Check the uploaded GGUF hashes against `models/gguf_v2/SHA256SUMS.txt` (spaced Q5_K_M
`7a74b48ad784b129de5616b399591d0836bdec7740c203e34e1fa3a49e698038`) and `models/gguf/gguf_manifest.json` (raw Q5_K_M
`f0ce6b8f280f54d4ae459fbafd368db0ebdb8f3a0ddf0584831c001e3dca0f48`). Only complete, hash-verified files go up. Upload each GGUF
together with its manifest: the desktop app reads it to pick the prompt format and refuses a model without one.

## Licence notes

Qwen3 is Apache-2.0 (the weights are a modified derivative; keep the notice). The GUE data has no stated licence, so the data is
**not** uploaded anywhere; the repository ships rebuild scripts only, and published prediction files carry SHA-256 prefixes in
place of sequences.

## Honest-claims checklist

* Every number comes from a file under `benchmarks/reports/`.
* State that results are in-distribution GUE scores (about 28% of test windows share a 24-mer with training) and that this is a
  research tool, not a diagnostic.
* Do not claim state of the art: published MCC on this task is roughly 64 to 73 for specialist DNA models.
* The macOS build was never executed, the Windows installer is unsigned, and frontier chat models were not tested: say so.
