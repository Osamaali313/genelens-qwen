# Prompt formats: raw and spaced

GeneLens (research use only; not a medical diagnosis) classifies a 70 bp human DNA window with a fine-tuned Qwen3-4B-Base
served as a GGUF. The model reads a fixed text prompt and answers with one label token. **A model is only accurate with the
prompt format it was trained with, and a wrong format raises no error: the scores are simply worse.** This document
describes the two formats the app supports, the evidence for the newer one, how the app knows which one a model needs, and
how to add a third without breaking anything.

## The two formats

Both share one template. Only the "Sequence:" field differs.

```
Task: classify a 70 bp human DNA sequence. 1 = core promoter, 0 = not a core promoter.
Research use only; not a medical diagnosis.
Sequence: <SEQUENCE FIELD>
Label:
```

(no trailing space or newline after `Label:`; the next token is the answer `0` or `1`, ids 15 and 16 in the Qwen3 vocabulary.)

| | `genelens-prompt-v2-raw` | `genelens-prompt-v2-spaced` |
|---|---|---|
| Sequence field | the string as is | one base, one space: `" ".join(seq)` |
| Model | shipped run1 (`models/gguf`, Q5_K_M) | v2-spaced (`experiments/finetuning/run_v2_spaced`, `models/gguf_v2`) |
| Python | `build_prompt(seq)` or `build_prompt(seq, PROMPT_VERSION_RAW)` | `build_prompt(seq, PROMPT_VERSION_SPACED)` |
| Training/scoring flag | `seq_format raw` (default) | `seq_format spaced` (`ml/training/seqformat.py`) |

Worked example, the first 12 bases of a 70 bp window (the full window used for these counts is
`GGCGCGCCCGGCCCGGCGCCCTATAAAAGGCGCGGGCCGGCGCGGGCCCGCGCGGGGCCCGGGCGCGCGC`):

```
raw:     Sequence: GGCGCGCCCGGC...                ->  tokens " GG" "CG" "CG" "CC" "CG" "GCC" ...
spaced:  Sequence: G G C G C G C C C G G C ...    ->  tokens " G" " G" " C" " G" " C" " G" " C" " C" " C" " G" " G" " C" ...
```

Tokens as returned by the engine's `/tokenize` endpoint for the full 70 bp example (Qwen3 tokenizer, measured with
`llama-server` on this machine): the raw prompt is **75 tokens** (the DNA part is 35 irregular pieces of 1 to 3 bases:
`GG CG CG CC CG GCC CG G CG CC CT ATA AA AG G ...`), the spaced prompt is **110 tokens** (the DNA part is 70 tokens, exactly one
per base). Over the first 200 dev windows: raw 72 to 81 tokens (mean 76.84), spaced 110 in every row.

## Why spaced (and how much to claim)

What the data support:

* **Accuracy.** With every other hyper-parameter identical (Qwen3-4B-Base, LoRA r=32, 2 epochs, lr 2e-4, seed 3407, same
  data, same prompt template), changing only the sequence field from raw to spaced raised dev MCC from 0.6702 to **0.7198**
  (paired delta +0.0496, 95% CI [+0.0343, +0.0646]) and, scored once on the frozen test split as pre-registered, test MCC from
  0.6721 (run1; seed replicates 0.6742 and 0.6783) to **0.7139**. Source: `benchmarks/reports/model_v2_report.md`,
  `experiments/finetuning/run_v2_PREREGISTRATION.md` (acceptance rule written before any v2 run).
* **Mechanism (a hypothesis, not an ablation).** The BPE tokenizer cuts a raw DNA string into irregular pieces of one to
  three bases whose boundaries depend on where a motif sits (see the example above), so the model sees the same motif as
  different tokens at different offsets. A spaced base is always one token. This is the reason the variant was chosen; nothing
  in the data separates it from other effects of the longer prompt, and no ablation was run.

What the data do **not** support: v2 is one seed (its seed variance is unmeasured), it was trained on an A100 while run1 was
trained on an L4, the test windows are in-distribution (about 28% share a 24-mer with training), and nothing here says spaced
input helps other tasks or models.

Cost: the spaced prompt is about 1.4 times longer (110 vs about 77 tokens per 70 bp window), so each window costs more compute.
The measured per-window times on the Windows CPU are in the "Measured evidence" section below.

## How the app knows which format a model needs

```
model file  ->  prompt version  ->  Sidecar.start(modelPath, modelId, promptVersion)  ->  buildPrompt(seq, version) on every score
```

* **Registry** (`desktop/src/shared/prompt.ts`): `PROMPT_VERSIONS = [raw, spaced]`, `isKnownPromptVersion`,
  `assertKnownPromptVersion` (throws `UnknownPromptVersionError`). `buildPrompt(seq)` with one argument is the raw prompt
  (every old caller is unchanged); `buildPrompt(seq, version)` requires a known version, and an explicit `undefined`, `null`,
  `"raw"` or any unknown string throws instead of silently becoming raw. Python (`ml/genelens/prompts.py`,
  `build_prompt(seq, version)`) and the Node tools (`desktop/scripts/lib/prompt.mjs`) follow the same rules.
* **Per model, not global.** `Sidecar.start()` takes the prompt version of the model it loads; `score()` builds every prompt
  from the version of the model that is ready right now. A model whose version this build does not know never starts: no process
  is spawned and the status says `unknown prompt version: import the manifest next to the file` (or names the unsupported
  version). The learning loop (`adapt*.ts`) never builds a prompt: it calls the engine's `score()` (a test asserts this).
* **Where the version comes from** (`desktop/src/main/model-manifest.ts`, checked in this order when a `.gguf` is imported):
  1. `<name>.manifest.json` next to `<name>.gguf` (below). If it exists it must be valid and describe this very file
     (SHA-256 equal), otherwise the import is refused; it is never papered over by a guess.
  2. a shared `gguf_manifest.json` in the same folder that lists this file's SHA-256 **and** declares `promptVersion`
     (the current export script writes such a file without a prompt field, so on its own it proves nothing).
  3. **only** if the file's SHA-256 is one of the five shipped run1 GGUFs (F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, listed in
     `models/gguf/gguf_manifest.json` and pinned in `RUN1_SHA256` by a test): `genelens-prompt-v2-raw`.
  4. otherwise the import is refused with `unknown prompt version: import the manifest next to the file`. Nothing is copied
     into the model store and an installed model of the same name is not touched.
* A manifest that says "spaced" for a run1 file, or names a version this build does not support, is refused.
* **Registry entries from older builds** recorded the raw prompt for any file. They are re-derived with the same rules when
  read: run1 files stay raw, a file with a valid manifest next to it in the model folder gets that version, anything else
  becomes `unknown` and will not start until its manifest is placed next to it.

### Sidecar manifest format

`<name>.manifest.json`, validated with zod (`SidecarManifest`); extra fields are ignored, all five below are required:

```json
{
  "promptVersion": "genelens-prompt-v2-spaced",
  "quant": "Q5_K_M",
  "baseModel": "Qwen3-4B-Base (fine-tuned, LoRA merged)",
  "sha256": "<64 hex characters: SHA-256 of the .gguf>",
  "createdAt": "2026-11-27T10:15:00Z"
}
```

Create it with `python scripts/make_model_manifest.py <file.gguf> --prompt-version genelens-prompt-v2-spaced
[--expect-sha256 <hash from SHA256SUMS.txt>]` (computes the hash itself; writes next to the file). Keep the `.manifest.json` with the
`.gguf`: the app copies it into the model store on import.

## Tools

| Tool | Flag | Writes |
|---|---|---|
| `desktop/scripts/eval-engine.mjs` | `--prompt raw\|spaced` (default raw), `--sample first\|stratified`, `--hf <csv>`, `--concurrency N`, `--name X` | `releases/evidence/windows/engine_eval_X.json` |
| `desktop/scripts/stress-engine.mjs` | `--prompt raw\|spaced`, `--name X` | `stress_engine_X.json` (default `stress_engine.json`) |
| `desktop/scripts/robustness-model.mjs` | `--prompt raw\|spaced`, `--name X`, `--reported-mcc M` | `model_robustness_X.json` (default `model_robustness.json`) |
| `ml/evaluation/score_gguf.py` | `--prompt-version genelens-prompt-v2-raw\|genelens-prompt-v2-spaced` | unchanged files, plus `prompt_version` in the metrics JSON |

The Node tools reject an unknown `--prompt` value (and a missing value); default is raw so existing invocations are unchanged.

## Parity tests (byte for byte)

`scripts/gen_prompt_fixture.py` builds every prompt with the Python module (and asserts equality with
`seqformat.format_sequence` + the raw builder, which is what `score_split_variant.py` and `score_gguf_variant.py` feed the model)
and writes `desktop/tests/fixtures/prompt_formats_parity.json`: 25 cases x 2 versions: normal 70 bp, N-containing, all N,
lowercase (builders do not uppercase; the app does before building), 1 bp, 2 bp, empty, 71 bp, three 2,000 bp sequences,
template-looking text (`{sequence}`, braces, `Label:` lines, JavaScript `$&` patterns), tabs/CRLF, already-spaced input, non-ASCII,
a non-BMP character and a lone surrogate. Checked by `ml/tests/test_prompt_versions.py` (the committed fixture equals what Python
produces now; `python scripts/gen_prompt_fixture.py --check`), `desktop/tests/prompt.test.ts` (TypeScript),
`desktop/tests/prompt_lib.test.ts` (the Node tools' module). The pre-existing `prompt_parity.json` (raw only) is kept untouched as
an independent regression anchor, and a frozen copy of the old TypeScript builder is compared on every sequence.

## Adding a new prompt version

1. Python: add the constant and the formatter to `ml/genelens/prompts.py` (`PROMPT_VERSIONS`, `format_sequence_for_version`).
   Do not change an existing version: a changed raw prompt is a different model.
2. Add the new key to `VERSION_BY_KEY` in `scripts/gen_prompt_fixture.py` (plus any new edge cases), run it, commit the fixture.
3. TypeScript: add the formatter to `FORMATTERS` in `desktop/src/shared/prompt.ts` and to `desktop/scripts/lib/prompt.mjs`
   (and the flag name in `PROMPT_FLAGS`); update the expected lists in the tests.
4. Train/score with exactly that prompt; export the GGUF; write its manifest with `scripts/make_model_manifest.py`.
5. Run `eval-engine` with `--prompt <new>` against the HF predictions: agreement must be at least 98% before the model is offered.
6. The engine context (`-c 8192 -np 2`, 4,096 tokens per slot) must hold the 2,000 bp maximum: `stress-engine` checks it.

## The failure mode to avoid

Loading a model with the wrong prompt format does not crash, does not warn, and returns plausible-looking probabilities. The
protections: the version travels with the model (manifest, hash fallback, refusal), `score()` uses only the loaded model's version,
`buildPrompt` throws on anything it does not know (including an accidental `undefined`), and the parity fixture fails on a
one-character difference between Python, the app and the tools. Do **not** add "if no manifest, assume raw" anywhere: the only
safe fallback is the exact SHA-256 of a model known to need raw.

## Measured evidence (v2-spaced through the app's real engine)

All runs: Windows 11, 4 CPU threads, the bundled `llama-server`, the app's flags (`-c 8192 -np 2 -cram 0`), the
`genelens-qwen3-4b-promoter-v2-spaced-Q5_K_M.gguf` (SHA-256 `7a74b48a...a698038`, equal to the export's `SHA256SUMS.txt`), DEV rows only
(the frozen test split was not read). **The machine was shared with other agents while these ran, so absolute times are noisy.**
Files are in `releases/evidence/windows/`.

| Check | Result | File |
|---|---|---|
| Label tokens in this GGUF | `"0"` = [15], `"1"` = [16] (asked of the model's own tokenizer) | `engine_eval_v2spaced_dev300.json` |
| Parity with the HF model, 300 stratified dev rows (150 per class), spaced prompt | **agreement 296/300 = 98.67%** (bar: 98%); engine MCC 0.7000 vs HF MCC 0.6737 on the same rows; z Pearson 0.99954; max abs dz 0.411 (mean 0.116); every prompt 110 tokens, 0 truncated | `engine_eval_v2spaced_dev300.json` |
| Stress, `--sustained 150` | all 28 checks pass: auth, loopback only, deterministic, 2-way concurrency flips 0 labels, hostile requests survived, 20 aborts, 150 requests 0 errors (median 7,192 -> 7,249 ms), RSS 4,058 -> 4,059 MB, killed engine fails in 2 ms | `stress_engine_v2spaced.json` |
| Maximum length (2,000 bp), real requests | **2,040 tokens** for all five 2,000 bp inputs (tokenizer count = server `tokens_evaluated`), `truncated: false`, slot size 4,096 | `stress_engine_v2spaced.json` |
| Behavioural controls, 60 per class | orig MCC 0.734 [0.601, 0.850] (within 0.10 of the reported 0.7139: pass); shuffled 0.250 [0.086, 0.419] (< 0.40: pass); informational: revcomp 0.430, 5% N 0.691, 5 bp trimmed from each end 0.455 | `model_robustness_v2spaced.json` |
| Cost vs run1, same 100 stratified rows, run1(a) v2(a) run1(b) v2(b) back to back | per window at 2 slots: run1 4,132 and 2,833 ms, v2 4,575 and 3,846 ms; adjacent-pair ratios **1.11x and 1.36x**, ratio of the two means 1.21x. Prompt tokens 77 (median) vs 110 = 1.43x | `speed_comparison_v2spaced_vs_run1.json` (from `engine_eval_speed_*.json`) |

Reading these honestly:

* The 300-row agreement clears the 98% bar, but a 100-row stratified subset gave 97% (3 flips) in each of two runs: flips occur
  on rows near the decision boundary (the largest |dz| is 0.41), so the agreement figure on small samples is noisy.
* On these 300 rows the engine's MCC (0.700) is higher than the HF model's (0.674); that is a property of which rows flipped on a
  small sample, not evidence that the GGUF is better than the HF model. The reported dev MCC of v2 over all 5,903 rows is 0.7198.
* **v2 is more sensitive than run1 to input that is not 70 bp.** With 5 bp cut from each end (60 bp) MCC falls to 0.455 (run1: 0.567), and it
  agrees with its own unchanged-input predictions on only 74% of rows (run1: 88%); reverse complement 0.430 (run1: 0.519). Both models
  were trained on 70 bp windows only; for v2 the warning that out-of-scope lengths are unreliable matters even more. No threshold in
  the controls was set to demand otherwise: these three are informational.
* The cost is real: about 1.1x to 1.4x more time per window on this CPU (the spaced prompt is 1.43x more tokens; the measured time ratio is
  smaller than the token ratio, and two pairs on a shared machine are too few to say more). A genome scan of N windows takes
  correspondingly longer.
* A separate check of the Python path (`ml/evaluation/score_gguf.py --prompt-version genelens-prompt-v2-spaced`, first 40 dev
  rows, its own server on `-c 2048 -np 4`) gave 97.5% agreement (39/40), z Pearson 0.99937, max abs dz 0.287; it is a wiring check
  of the new flag, not an additional parity claim.
