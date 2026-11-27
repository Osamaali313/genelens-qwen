# Third-party notices

GeneLens-Qwen bundles or depends on the following. Licence names are from the projects' own
repositories or model cards as read during research (see `research/QUALITY_AND_RELEASE.md`);
re-verify before a public release and include each project's full licence text.

| Component | Licence | Notes |
|---|---|---|
| Qwen3-4B-Base (base weights) | Apache-2.0 | Fine-tuned LoRA-merged weights and GGUF derivatives must carry the Apache-2.0 text and a modification notice: this repo's model is a derivative of Qwen3-4B-Base |
| llama.cpp (`llama-server`, release b12359 = v1.0.0) | MIT | Bundled unmodified as a separate process |
| Electron | MIT (Chromium and bundled components carry their own licences, shipped in the app's `LICENSE.electron.txt`/`LICENSES.chromium.html`) | |
| React, react-dom, Vite, Tailwind CSS, zod, lucide-react | MIT / ISC (check each package's LICENSE) | |
| Plus Jakarta Sans and JetBrains Mono fonts (latin subsets, via the Fontsource packages, version 5.3.0, bundled in the renderer) | SIL Open Font License 1.1 | Full licence texts: `desktop/src/renderer/assets/fonts/OFL-PlusJakartaSans.txt` and `OFL-JetBrainsMono.txt`; fonts are bundled locally, nothing is fetched at runtime |
| Unsloth (training only, not shipped) | Apache-2.0 for the core library | Unsloth Studio UI is AGPL and is not used |
| GUE benchmark data (training/evaluation only, not shipped) | No licence stated on the mirror or the DNABERT-2 repository | Data is not redistributed; download script only. Cite DNABERT-2 (Zhou et al., 2023) and EPDnew |

Research use only. Not a medical device.
