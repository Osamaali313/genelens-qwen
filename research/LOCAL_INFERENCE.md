# LOCAL_INFERENCE.md - Workstream E: offline GGUF inference for GeneLens-Qwen

Research date: 2026-11-26. Scope: run a fine-tuned Qwen (GGUF, 1.7B-4B) offline inside an Electron app (macOS arm64/x64, Windows x64) and return a probability-like score = softmax over the logits of label tokens `0` and `1` at the first answer position (one forward pass, no free-text generation).

Evidence labels used below: **[verified-here]** = I ran it on this Windows box on 2026-11-26 (llama.cpp build b12732, i5-10400H 4C/8T, 31.6 GB RAM); **[source]** = read from an official page/repo/registry at the stated version; **[estimate]** = my extrapolation, flagged so it can be re-measured.

---

## 0. Decisions in one screen

| Question | Answer |
|---|---|
| Current node-llama-cpp | **3.22.4** (npm `latest`, GitHub release 2026-11-25). Bundles llama.cpp release **v1.0.0** (tag dated 2026-11-13). llama.cpp's newest tag today is **b12732** (2026-11-25). |
| Qwen3 / Qwen3.5 | Both supported. llama.cpp v1.0.0 registers archs `qwen3` and `qwen35` (hybrid Gated-DeltaNet + attention). node-llama-cpp added Qwen 3 in v3.8.0 (2025-05-17) and Qwen 3.5 in v3.18.0 (2026-03-15). Qwen3.5 sizes on HF: 0.8B, 2B, 4B, 9B. |
| Label-token probabilities (in-process) | `LlamaContextSequence.controlledEvaluate()` with `generateNext.logits.filter.tokens = [tok0, tok1]` (raw logits, added in v3.22.0, 2026-09-27). Softmax the two numbers yourself. `evaluate`/`LlamaChatSession` do **not** expose per-token logits for chosen ids. |
| Label-token probabilities (server fallback) | `POST /completion` with `n_predict:1`, `logit_bias:[[15,100],[16,100]]`, `samplers:["temperature"]`, `temperature:1.0`, `n_probs:2`, `post_sampling_probs:true`. Returns exactly the 2-way renormalised probabilities. **[verified-here]** on Qwen3-1.7B and Qwen3.5-2B. |
| Runtime recommendation | **Bundled `llama-server` sidecar** (pinned llama.cpp build, loopback + API key), with node-llama-cpp `controlledEvaluate` kept as the in-process alternative / dev-eval harness. Rationale in section 3. |
| Quant default | Q8_0 as "reference-quality shipping" candidate, Q6_K/Q5_K_M as size/quality candidates, Q4_K_M only if it passes an AUROC/calibration gate on held-out data. Decide by task metrics, not perplexity (section 4). |
| Token ids | Qwen3 and Qwen3.5 tokenizers: `0`=15, `1`=16, `<|im_start|>`=151644 / 248045, `<|im_end|>`=151645 / 248046, `<think>`=151667 / 248068, `</think>`=151668 / 248069. Confirmed from HF `tokenizer_config.json`/`tokenizer.json`; ids 15/16 also confirmed by `llama-tokenize` and by server output. |
| Biggest practical risk | CPU prefill speed. Measured here: Qwen3-1.7B Q4_K_M = **~60 tok/s prefill** on a 4-core laptop CPU. Random DNA tokenizes at ~**0.52 tokens/base** (Qwen3 vocab), so a 1,000-base prompt is ~570 tokens, roughly 10 s for 1.7B and ~25 s for 4B on that class of CPU. Metal/Vulkan/CUDA offload or shorter windows are needed for good UX. |

---

## 1. Versions, bundled llama.cpp, architecture support

### 1.1 node-llama-cpp
- `npm view node-llama-cpp` (2026-11-26): `version = 3.22.4`, dist-tags `latest: 3.22.4`, `beta: 3.0.0-beta.47`, modified 2026-11-25, `engines.node >=20`. **[source]** https://www.npmjs.com/package/node-llama-cpp
- Release table, from `gh api repos/withcatai/node-llama-cpp/releases` **[source]** https://github.com/withcatai/node-llama-cpp/releases :

| node-llama-cpp | date | "Shipped with llama.cpp release" | notes |
|---|---|---|---|
| 3.22.4 | 2026-11-25 | v1.0.0 | bug fixes (grammar control chars, logger routing, BOS for `ugm` vocab, embedding batch size) |
| 3.22.3 | 2026-11-05 | v0.9.0 | |
| 3.22.2 | 2026-10-17 | v0.7.0 | "adapt to breaking llama.cpp changes" |
| 3.22.1 | 2026-09-28 | v0.5.0 | |
| 3.22.0 | 2026-09-27 | v0.5.0 | **structured decisions** + **`controlledEvaluate` raw `logits` support** |
| 3.20.0 | 2026-08-11 | - | Qwen chat wrapper thought-segment fixes |
| 3.18.0 | 2026-03-15 | - | `QwenChatWrapper` Qwen 3.5 support + Qwen 3.5 memory estimation |
| 3.8.0 | 2025-05-17 | - | Qwen 3 support, `thoughts: "discourage"` |

- llama.cpp now has two tag families: milestone tags (`v1.0.0`, 2026-11-13, "removes the deprecated public API, ... hardens llama-server (SSRF, CORS, DNS rebinding)") and rolling build tags (`b12732`, 2026-11-25). node-llama-cpp can fetch newer upstream via `npx -n node-llama-cpp source download --release latest` (then builds from source), per each release's footer. **[source]** https://github.com/ggml-org/llama.cpp/releases
- Arch check at tag v1.0.0, `src/llama-arch.cpp`: `LLM_ARCH_QWEN3 "qwen3"`, `QWEN3MOE`, `QWEN3NEXT`, `QWEN3VL`, `QWEN35 "qwen35"`, `QWEN35MOE`. **[source]** https://github.com/ggml-org/llama.cpp/blob/v1.0.0/src/llama-arch.cpp
- node-llama-cpp's `QwenChatWrapper` has `variation: "3" | "3.5"` and `_checkModelCompatibility` accepts `qwen2/qwen2moe/qwen2vl/qwen3/qwen3moe/qwen3vl/qwen3vlmoe/qwen35/qwen35moe`. **[source]** https://github.com/withcatai/node-llama-cpp/blob/v3.22.4/src/chatWrappers/QwenChatWrapper.ts
- Qwen3.5 models (HF, 2026-03-02): `Qwen3_5ForConditionalGeneration`, `model_type qwen3_5`; 4B text config = 32 layers, 3 of every 4 are `linear_attention` (Gated DeltaNet) and every 4th is full attention (`full_attention_interval: 4`), `hidden 2560`, `num_key_value_heads 4`, `head_dim 256`, `vocab_size 248320`, tied embeddings. **[source]** https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json
- Qwen3 dense: 1.7B (28 layers, 8 KV heads, head_dim 128, vocab 151936) and 4B (36 layers, 8 KV heads, head_dim 128). **[source]** https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json
- `convert_hf_to_gguf.py` (now a thin script over a `conversion/` package) registers `Qwen3ForCausalLM`/`Qwen3Model` and `Qwen3_5ForConditionalGeneration`/`Qwen3_5ForCausalLM`/`Qwen3_5TextModel`. **[source]** https://github.com/ggml-org/llama.cpp/blob/b12732/conversion/qwen.py
- **Qwen3.5 caveats found in the node-llama-cpp tracker** (hybrid arch = recurrent state): #630 / #631 deterministic SIGSEGV on Metal in sequence-checkpoint init and a context.dispose() race, both **fixed in 3.19.1** (closed 2026-07-19); #652 `InputLookupTokenPredictor` corrupts hybrid state (open, only relevant to speculative decoding, which we do not use); #571 Qwen3.5-4B failed with GPU layers on Apple M4 in March 2026 (closed 2026-03-15). **[source]** https://github.com/withcatai/node-llama-cpp/issues/630 , /631 , /652 , /571
  Implication: hybrid models need "checkpoints" for partial context erase; for scoring, always **clear the whole sequence** per request (`sequence.clearHistory()`) and do not rely on prefix-cache tricks.

### 1.2 Does node-llama-cpp 3.22.4 work with Qwen3.5 GGUF in practice?
By source, yes (arch in bundled llama.cpp, chat wrapper, memory estimator). I did **not** run node-llama-cpp itself (instruction: no installs into project dirs); I ran the same llama.cpp generation via the official `llama-server` build, and Qwen3.5-2B Q4_K_M loaded and scored correctly (section 2.3).

---

## 2. Getting label-token probabilities

### 2.1 Surface of node-llama-cpp 3.22.4 (checked in source, tag v3.22.4)
| API | Per-token probabilities/logits of chosen ids? |
|---|---|
| `LlamaChatSession.prompt()` / `LlamaChat` / `LlamaCompletion` | **No.** Only sampling controls (`temperature`, `topK`, `tokenBias`, ...). `session.decide()` / `LlamaChat.generateDecisions()` (3.22.0, "structured decisions": `noul`/`choice`/`score` questions) return probabilities but wrap the question in their own prompt format, so they cannot reproduce a fixed fine-tuning prompt. https://node-llama-cpp.withcat.ai/guide/structured-decisions |
| `sequence.evaluate(tokens, opts)` | Yields sampled tokens only. |
| `sequence.evaluateWithMetadata(tokens, {confidence:true, probabilities:true}, opts)` | `probabilities` is a `Map<Token,number>` over the **whole vocabulary** (151,936 or 248,320 entries, sorted). Works for "probability of chosen label" but is slow/heavy; only post-sampler-chain. |
| **`sequence.controlledEvaluate(input, opts)`** | **Yes.** Per input token you can attach `[token, {generateNext: {...}}]` where `generateNext` accepts `probabilities`, `confidence`, `token`, `totalLogitWeight`, and (since 3.22.0) **`logits: boolean | {filter: {tokens, includeMax, includeMin, includeSelected, includeTop}}`**. Output index `i` holds `{next: {logits?: Map<Token,number>, totalLogitWeight?, probabilities?, confidence?, token?}}`; indexes without `generateNext` are `undefined`. Types: `ControlledEvaluateInputItem`, `ControlledEvaluateIndexOutput` in `src/evaluator/LlamaContext/types.ts`. |

Doc page for the method: https://node-llama-cpp.withcat.ai/api/classes/LlamaContextSequence#controlledevaluate

Raw vs processed logits: the sampler chain built from `generateNext.options` is applied before logits are read. With **no `options` supplied** the chain is greedy only (`llama_sampler_init_greedy`; no top-k/top-p/penalties/bias), so the returned logits are the model's raw logits. Do not pass `tokenBias`, `repeatPenalty`, `temperature>0`, etc. **[source]** `llama/addon/AddonSampler.cpp`, `AddonContext.cpp` @ v3.22.4. The docs also warn logits "might be slightly different when evaluated on different GPUs and configurations".

### 2.2 Exact calls (node-llama-cpp, ESM, main process or an isolated child)
```ts
import {getLlama} from "node-llama-cpp";

const llama = await getLlama();                         // gpu auto: metal / cuda / vulkan / cpu
const model = await llama.loadModel({modelPath, gpuLayers: "auto"});
const context = await model.createContext({
    contextSize: 2048, sequences: 1, batchSize: 512, flashAttention: "auto"
});
const seq = context.getSequence();

const [t0] = model.tokenize("0");        // Qwen3 / Qwen3.5: 15
const [t1] = model.tokenize("1");        // Qwen3 / Qwen3.5: 16
// assert each tokenizes to exactly one token and equals the ids in the training tokenizer

export async function scoreLabel1(promptText: string): Promise<number> {
    await seq.clearHistory();                           // required for hybrid (qwen35) models; also keeps runs independent
    const toks = model.tokenize(promptText, true);      // true => "<|im_start|>" etc. parsed as special tokens
    const last = toks.length - 1;
    const input = toks.map((t, i) => i < last ? t : [t, {
        generateNext: {logits: {filter: {tokens: [t0, t1]}}}   // no `options` => raw logits
    }] as const);
    const out = await seq.controlledEvaluate(input as any);
    const lg = out[last]!.next.logits!;                 // Map<Token, number>
    const l0 = lg.get(t0)!, l1 = lg.get(t1)!;
    const m = Math.max(l0, l1);
    const e0 = Math.exp(l0 - m), e1 = Math.exp(l1 - m);
    return e1 / (e0 + e1);                              // == 1 / (1 + exp(l0 - l1))
}
```
Optional full-vocabulary probability (to log "how much mass is on the labels"): add `totalLogitWeight: true` and `includeMax: true` to the request; `p_full(label) = exp(l_label - l_max) / totalLogitWeight`.

Notes: do not tokenize the prompt with the label appended; the label token is what the model predicts. `model.tokenize(text, specialTokens=true)` is the documented way to parse special-token text. https://node-llama-cpp.withcat.ai/guide/tokens

### 2.3 Fallback / sidecar: `llama-server` `/completion` (README at tag v1.0.0)
Documented behaviour **[source]** https://github.com/ggml-org/llama.cpp/blob/v1.0.0/tools/server/README.md :
- `n_probs` > 0 returns the top-N tokens per generated token; by default these are a plain softmax of the **raw logits** ("without considering any other sampler settings"). Result is in `completion_probabilities[i].top_logprobs[]` (`id`, `token`, `logprob`).
- `post_sampling_probs: true` returns probabilities **after the sampler chain** (`top_probs[]` with `prob`).
- `logit_bias` is a sampler: it does **not** affect the pre-sampling `n_probs` values (confirmed in `server-context.cpp populate_token_probs`).
- `prompt` may be a string or an array of token ids; BOS is inserted only for string prompts when `tokenizer.ggml.add_bos_token` is true (Qwen: false). `cache_prompt` defaults to true; the README warns it can cause non-bit-identical logits, so set `cache_prompt:false` for scoring.

Two ways to get the 2-way softmax; both **[verified-here]** (llama.cpp b12732, CPU, 4 threads):

**A. Guaranteed-2-token trick (recommended).** Add the same large bias to both labels so they become the only two candidates; the *difference* of logits is preserved, so the renormalised probability is exactly the 2-way softmax.
```json
POST /completion
{
  "prompt": "<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
  "n_predict": 1, "cache_prompt": false,
  "temperature": 1.0, "samplers": ["temperature"],
  "logit_bias": [[15, 100], [16, 100]],
  "n_probs": 2, "post_sampling_probs": true
}
```
`p1 = completion_probabilities[0].top_probs.find(t => t.id === 16).prob`. Pitfalls I observed: with default samplers or `temperature:0` the chain is top-k=1 and only one token is returned with prob 1.0 (wrong); a bias too small (+20 on an un-tuned model whose top token had logit 30 above the labels) did not promote the labels. +100 is safe. The sampled `content` is irrelevant (random between 0 and 1 at temperature 1).

**B. Plain top-N.** `n_probs: 200` (pre-sampling), read `logprob` for ids 15 and 16, `p1 = 1/(1+exp(lp15 - lp16))`. If a label is missing from the returned list it is outside the top-N, so treat it as a model failure and log it (a well-tuned classifier puts both labels in the top few).

Verification output (this machine, same prompt):
- Qwen3-1.7B Q4_K_M: raw `l1-l0 = 1.5300`, sigmoid = 0.82200; trick A returned `(16, 0.822), (15, 0.178)`.
- Qwen3.5-2B Q4_K_M (arch `qwen35`, loaded fine on build b12732): top tokens `'1' -0.03, '0' -4.15, '<think>' -4.5`; sigmoid(4.1179) = 0.98398; trick A returned `(16, 0.98398), (15, 0.01602)`; three repeats identical to 7 digits.
- `llama-tokenize` on `<|im_start|>assistant\n<think>\n\n</think>\n\n0 1 ACGT...` produced `[151644, 77091, 198, 151667, 271, 151668, 271, 15, 220, 16, ...]`, i.e. `\n\n` = 271, `0` = 15, `1` = 16.

Server flags relevant to scoring (all in the README option table at v1.0.0): `--host` (default 127.0.0.1; also accepts UNIX-socket paths), `--port`, `--api-key` / `--api-key-file` / env `LLAMA_API_KEY`, `-np/--parallel`, `--no-webui`, `-c`, `-t`, `-ngl`, `--cache-ram`, `--cache-prompt/--no-cache-prompt`.

---

## 3. node-llama-cpp in Electron vs bundled llama-server sidecar

### 3.1 Facts
| Topic | node-llama-cpp 3.22.4 in Electron | llama-server sidecar |
|---|---|---|
| Process model | Docs: use it **only in the main process**; renderer use crashes the app. Running it in `utilityProcess` is plausible (utilityProcess = Node + MessagePort) but is not documented by either project; I did not test it. https://node-llama-cpp.withcat.ai/guide/electron , https://www.electronjs.org/docs/latest/api/utility-process | Separate OS process by construction (spawn with `child_process`, health-check `/health`). |
| Native binaries | npm optional deps per platform: `@node-llama-cpp/mac-arm64-metal` (19.5 MB unpacked), `mac-x64` (34.2 MB), `win-x64` (34.6 MB), `win-x64-vulkan` (76.3 MB), `win-x64-cuda` (203.7 MB) + `win-x64-cuda-ext` (315.8 MB); core package 41.2 MB. N-API (`node-addon-api`), so no Electron-ABI rebuild. | Release assets of llama.cpp b12732: `macos-arm64` 16 MB, `macos-x64` 12 MB, `win-cpu-x64` 25 MB, `win-vulkan-x64` 39 MB, `win-cuda-12.4-x64` 358 MB (+ cudart 391 MB). The Windows CPU zip ships multiple `ggml-cpu-<isa>.dll` (haswell, alderlake, cascadelake, ...) picked at runtime: ship the whole folder. |
| ASAR | Native files **must not** be inside the asar. The scaffold's `electron-builder.ts` (template `electron-typescript-react`) uses `asar: true`, `asarUnpack: ["node_modules/node-llama-cpp/bins","node_modules/node-llama-cpp/llama/localBuilds","node_modules/@node-llama-cpp/*"]` and `files` globs `node_modules/@node-llama-cpp/${os}-${arch}*/bins/**/*` to include only the target platform's binaries. Mark `node-llama-cpp` external when bundling (Electron Vite). When running from asar, build-from-source is always disabled. https://github.com/withcatai/node-llama-cpp/blob/master/templates/electron-typescript-react/electron-builder.ts | Put the sidecar under `extraResources` (outside asar). Electron docs: `child_process.spawn/exec` cannot run binaries inside an asar; only `execFile` is special-cased and it extracts to a temp dir. https://www.electronjs.org/docs/latest/tutorial/asar-archives |
| Cross-packaging | **Not supported** (npm only downloads the host platform's binaries): build each OS/arch on a matching runner; arm64-on-x64 is OK, x64-on-arm64 is not. The doc's sample CI uses `macos-13`; GitHub is retiring that label, so use whichever Intel macOS runner is currently offered. | Trivial: CI downloads the right release asset per target; no dependency on host arch. |
| GPU | Metal on by default on Apple Silicon (Intel Macs: manual); CUDA/Vulkan used when detected; auto-selected. https://node-llama-cpp.withcat.ai/guide/ | Metal in macOS build; Windows: pick `cpu`, `vulkan`, or `cuda-12.4`/`cuda-13.5` zip. Vulkan zip needs no CUDA runtime. |
| Crash isolation | Native fault kills the host process (main process, unless isolated). History: #630/#631 SIGSEGV on Metal for hybrid Qwen3.5 (fixed 3.19.1); open: Vulkan prebuilt segfault on incompatible CPU fallback (#554), Windows CUDA VMM abort (#580), Vulkan VRAM underflow on Intel iGPU/Windows (#653). | Crash = child exit; app restarts it and retries. |
| Upgrade cadence | Tied to the llama.cpp release node-llama-cpp tested (v1.0.0 today vs rolling b12732); newer upstream needs a source build. | Swap the pinned binary; arch fixes in rolling releases are available immediately. Must re-run the parity suite on each bump. |
| Security | In-process, no network surface. | Needs loopback TCP (or UNIX socket via `--host *.sock`, untested on Windows): bind 127.0.0.1, random free port, API key passed via env `LLAMA_API_KEY` or `--api-key-file` (not on the command line, where other local processes can read it), `--no-webui`. v1.0.0 release notes list SSRF/CORS/DNS-rebinding hardening. |
| Signing/AV | Prebuilt `.node`/dylibs signed with the app. | Extra executables need Developer ID + hardened-runtime signing/notarization on macOS (electron-builder `mac.binaries` lists extra files to sign; verify) and an Authenticode signature on Windows to avoid SmartScreen/AV noise. Official tarballs are not signed with your identity. |
| Raw logits control | Exact: ask for any token ids. | Top-N or the bias trick (2.3); fully sufficient but indirect. |
| Overheads | None. | HTTP + JSON on loopback: negligible next to seconds of prefill. |

### 3.2 Recommendation
**Ship `llama-server` as a pinned sidecar** (start with the verified llama.cpp b12732 or a later build that passes the parity suite), spawned and supervised by the Electron main process. Justification: (1) the score is one forward pass, so HTTP overhead is irrelevant; (2) Qwen3.5 is a hybrid recurrent architecture whose runtime bugs have already caused native crashes in-process, so crash isolation and the ability to move the llama.cpp pin independently matter more than API elegance; (3) per-arch packaging becomes a CI download rather than npm-optional-dependency/host-arch coupling, avoiding the "x64 mac app from arm64 host" restriction; (4) I verified the exact scoring request end to end on both Qwen3 and Qwen3.5. Keep `controlledEvaluate` (section 2.2) as (a) the in-process alternative if you later want zero IPC/port, ideally inside an isolated child, and (b) a second implementation for cross-checking the sidecar in CI. Both paths read the same ggml logits, so expect agreement to ~1e-3 in probability on the same hardware and larger drift across CPU/Metal/CUDA.

---

## 4. Quantization

### 4.1 Pipeline (llama.cpp docs at b12732)
```bash
# 0. Merge LoRA into the base model first (HF safetensors dir with config.json + tokenizer files)
# 1. HF -> GGUF (keep bf16 as the source of truth; Qwen weights are bf16)
python convert_hf_to_gguf.py <merged_hf_dir> --outfile GeneLens-bf16.gguf --outtype bf16
#    --outtype choices: f32 | f16 | bf16 | q8_0 | tq1_0 | tq2_0 | auto  (auto = keep the 16-bit dtype)
#    No --mmproj => LLM-only GGUF; vision tower of Qwen3.5 is not needed.
# 2. (optional) importance matrix on task-shaped text
llama-imatrix -m GeneLens-bf16.gguf -f calib_prompts.txt --parse-special -o imatrix.gguf -ngl 99
# 3. quantize
llama-quantize [--imatrix imatrix.gguf] GeneLens-bf16.gguf GeneLens-Q8_0.gguf   Q8_0
llama-quantize [--imatrix imatrix.gguf] GeneLens-bf16.gguf GeneLens-Q6_K.gguf   Q6_K
llama-quantize [--imatrix imatrix.gguf] GeneLens-bf16.gguf GeneLens-Q5_K_M.gguf Q5_K_M
llama-quantize [--imatrix imatrix.gguf] GeneLens-bf16.gguf GeneLens-Q4_K_M.gguf Q4_K_M
```
Useful flags: `--output-tensor-type`, `--token-embedding-type`, `--leave-output-tensor`, `--tensor-type <regex>=<type>`, `--pure`. Requirements: `requirements/requirements-convert_hf_to_gguf.txt` pins CPU `torch==2.11.0`; README notes newer models may need `pip install -U transformers`. Sources: https://github.com/ggml-org/llama.cpp/blob/b12732/tools/quantize/README.md , https://github.com/ggml-org/llama.cpp/blob/b12732/tools/imatrix/README.md

### 4.2 Sizes (real files, HF API 2026-11-26) and RAM
| Model | BF16 | Q8_0 | Q6_K | Q5_K_M | Q4_K_M | Source repo |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 3.45 GB | 1.83 GB | 1.42 GB | 1.26 GB | 1.11 GB | unsloth/Qwen3-1.7B-GGUF (Q8_0 also Qwen/Qwen3-1.7B-GGUF) |
| Qwen3-4B | ~8.0 GB (4.02B x 2 B) | 4.28 GB | 3.31 GB | 2.89 GB | 2.50 GB | Qwen/Qwen3-4B-GGUF |
| Qwen3.5-2B | 3.78 GB | 2.01 GB | 1.58 GB | 1.44 GB | 1.28 GB | unsloth/Qwen3.5-2B-GGUF |
| Qwen3.5-4B | 8.42 GB | 4.48 GB | 3.53 GB | 3.14 GB | 2.74 GB | unsloth/Qwen3.5-4B-GGUF |
(Qwen3.5 files are larger than same-class Qwen3 mainly because of the 248k vocab embedding. The separate `mmproj-*.gguf` files, 0.67-1.3 GB, are vision-only and are not needed.)

Working RAM ~= file size (mmap) + KV/state + compute buffers (**[estimate]** 100-300 MB). KV cache per token at f16, computed from the configs above:
- Qwen3-1.7B: 2 x 28 x 8 x 128 x 2 B = **114,688 B/token** (2,048 ctx ~ 235 MB).
- Qwen3-4B: 2 x 36 x 8 x 128 x 2 B = **147,456 B/token** (2,048 ctx ~ 302 MB; 4,096 ~ 604 MB).
- Qwen3.5-4B: only 8 of 32 layers are full attention: 2 x 8 x 4 x 256 x 2 B = **32,768 B/token** (4,096 ctx ~ 134 MB) plus a fixed recurrent state for 24 Gated-DeltaNet layers, roughly 2 MiB x 24 ~ 50 MB (derived from `linear_num_value_heads 32 x key_dim 128 x value_dim 128 x 4 B`).
So: 1.7B Q4_K_M-Q8_0 ~ 1.6-2.4 GB RAM; 4B Q4_K_M ~ 3.1 GB, 4B Q8_0 ~ 5 GB at 2k context.

### 4.3 Quality evidence
llama.cpp's own scoreboard (Llama-3-8B, KL divergence vs F16; lower is better) **[source]** https://github.com/ggml-org/llama.cpp/blob/b12732/tools/perplexity/README.md : Q8_0 0.0014, Q6_K 0.0055, Q5_K_M 0.0108, Q4_K_M 0.0313 (no imatrix) / 0.0282 (wikitext imatrix, 10M tokens). RMS change of the correct-token probability: 1.2 %, 2.3 %, 3.2 %, 5.5 %. These are LM-wide numbers on an 8B model; small models are typically more sensitive, and our task reads two logits, so **do not rely on them for the go/no-go**.

Bits per weight (Llama-3.1-8B, same README family): Q4_K_M 4.89, Q5_K_M 5.70, Q6_K 6.56, Q8_0 8.50 (https://github.com/ggml-org/llama.cpp/blob/b12732/tools/quantize/README.md).

### 4.4 imatrix for a tiny-vocabulary DNA task (judgment, not a cited finding)
- The README's own examples use generic text (wikitext); the importance matrix only helps if the calibration activations resemble deployment. For DNA prompts (a handful of letters, long repeats, very different activation statistics from prose), a prose imatrix may mis-prioritize channels. Build the calibration file from **real task prompts rendered in the exact chat template** (several hundred to a few thousand, stratified across classes) and run `llama-imatrix --parse-special` so `<|im_start|>`/`<think>` are treated as special tokens (documented flag).
- imatrix benefit shrinks as bits grow: in the scoreboard Q4_K_M gains ~10 % of its KLD, higher quants are normally run without it. By default `llama-imatrix` does not collect stats for the output/tied-embedding tensor (`--process-output` off) because "it is better not to utilize the importance matrix" there.
- Because only two logits matter and embeddings are tied, test keeping the head precise: `--token-embedding-type q8_0` (and `--output-tensor-type q8_0`) on Q4_K_M/Q5_K_M costs ~150-300 MB on 1.7B/4B (151k-248k vocab) and may tighten logit margins. Treat as an experiment.
- Selection metric: do **not** pick the quant by perplexity or full-vocab KLD (dominated by tokens that never matter). Run the real scorer over a held-out labelled set for BF16/F16 vs each quant and compare AUROC, ECE/Brier (calibration), Spearman/Pearson of p vs the BF16 reference, and max |dp|. A suggested gate: |dAUROC| <= 0.005 and mean |dp| <= 0.02 versus BF16, else step up one quant. `llama-perplexity --kl-divergence` can still be a cheap first screen on prompt text (it records full-vocab logits to a file that can be very large).

### 4.5 CPU speed class (what to expect)
Credible anchors:
- **Desktop, 20-thread Intel Core Ultra 7 265K, CPU only, llama.cpp build 8809 (2026-04-16): Qwen3 4B Q4_K_M pp512 = 212.7 t/s, tg128 = 26.6 t/s; Qwen3.5 4B Q4_K_M pp512 = 192.6 t/s, tg128 = 21.1 t/s.** **[source]** https://github.com/ggml-org/llama.cpp/issues/22001
- **[verified-here]** i5-10400H (4C/8T, AVX2, no AVX-512), llama-bench b12732, Qwen3-1.7B Q4_K_M: pp512 = **60.0 +- 6.8 t/s at 4 threads**, 50.7 +- 4.4 at 8 threads (hyper-threads hurt); tg = 14.2 / 11.6 t/s. Machine was not idle, so treat as +-20 %.
- Apple Silicon (Metal) reference: llama-bench Llama-2-7B Q4_0 pp512 / tg128 = M1 108 / 14, M2 146-180 / 22, M1 Pro 233-266 / 35-36, M2 Max 537-671 / 61-66, M4 221 / 24. **[source]** https://github.com/ggml-org/llama.cpp/discussions/4167 (figures from commit 8e672ef, 2023; discussion updated 2026-08-25 for M5). Scaling by parameter count to a 4B Q4_K_M gives **[estimate]** roughly 1.5-2x those prefill numbers, i.e. a few hundred t/s on base M-series, which makes a 600-token prompt a ~1-3 s job on Metal.
- Cost model for scoring: time ~= prompt_tokens / pp_rate (one token of generation is negligible). Measured token density: **1,000 random bases = 519 tokens** with the Qwen3 tokenizer (`llama-tokenize`); real genomic text may differ; Qwen3.5's tokenizer pre-tokenizer regex differs slightly (not measured). So on a mid laptop CPU: ~10 s (1.7B) / ~25 s (4B) for a 1 kb prompt **[estimate from the 60 t/s measurement and ~2.3x model-size scaling]**; plan GPU offload (Metal, Vulkan, CUDA) or shorter windows, and a progress UI.

---

## 5. Windows 11 + Quadro T2000 (4 GB) + WSL2 Ubuntu 24.04: easiest route

This box (verified): Windows 11 Pro 10.0.26200, i5-10400H 4C/8T, 31.6 GB RAM.

**Easiest: no compiling, use the official Windows binaries.**
1. Download `llama-b12732-bin-win-cpu-x64.zip` (25 MB) from https://github.com/ggml-org/llama.cpp/releases/tag/b12732 into a fresh folder and unzip. **[verified-here]** it contains `llama-quantize.exe`, `llama-imatrix.exe`, `llama-perplexity.exe`, `llama-bench.exe`, `llama-server.exe`, `llama-tokenize.exe`, `llama-gguf-split.exe`, `llama-cli.exe` (plus per-ISA `ggml-cpu-*.dll`; `--version` printed `1.0.0-dev (build 12732, commit 62d6c8cb3)`).
2. Conversion needs Python: `git clone` llama.cpp at the same tag, `python -m venv`, `pip install -r requirements/requirements-convert_hf_to_gguf.txt` (CPU torch 2.11.0 via the PyTorch CPU index; `pip install -U transformers` if the model needs it), then `python convert_hf_to_gguf.py <merged_dir> --outfile x-bf16.gguf --outtype bf16`. With 31.6 GB RAM a 4B bf16 conversion (8-9 GB) is comfortable. Run it either natively or in WSL2, whichever Python environment is less painful; **in WSL keep files under `~/` (ext4), not `/mnt/c`**, and raise memory in `%UserProfile%\.wslconfig` if needed (default WSL cap is a fraction of host RAM).
3. `llama-quantize.exe x-bf16.gguf x-Q5_K_M.gguf Q5_K_M` etc. (CPU, minutes for 4B).
4. Eval: run the production scorer (section 2.3 request or the Node script in 2.2) against each GGUF on the held-out set. `llama-perplexity.exe` is only a side screen (text perplexity / `--kl-divergence`), not the task metric.
5. T2000 (Turing, 4 GB): GPU offload for faster eval/prefill. Easiest is the **Vulkan** zip `llama-b12732-bin-win-vulkan-x64.zip` (39 MB, no CUDA runtime), or CUDA `llama-b12732-bin-win-cuda-12.4-x64.zip` (358 MB) + `cudart-llama-bin-win-cuda-12.4-x64.zip` (391 MB); check the NVIDIA driver with `nvidia-smi` first (CUDA 13.5 builds need a newer driver). 4 GB fits Qwen3-1.7B up to Q8_0 and 4B Q4_K_M/Q5_K_M with a small context; 4B Q8_0 (4.3 GB) needs partial offload (`-ngl`). I did not run GPU tests; numbers above are CPU-only.
6. Build from source only if needed (e.g. a custom CUDA arch or WSL2 GPU): `cmake -B build` then `cmake --build build --config Release -j` (CUDA: `-DGGML_CUDA=ON`, add `-DGGML_NATIVE=OFF` for a portable build). https://github.com/ggml-org/llama.cpp/blob/b12732/docs/build.md . In WSL2, GPU CUDA needs the Windows NVIDIA driver plus the WSL-specific CUDA toolkit packages; since the Windows binaries already work, WSL is optional (useful mainly for Linux-only tooling, e.g. matching the CI environment).

Model downloads I used for verification (kept only in the session scratchpad): Qwen3-1.7B Q4_K_M (1.1 GB) and Qwen3.5-2B Q4_K_M (1.3 GB).

---

## 6. Deterministic scoring with the Qwen chat template

### 6.1 What the official templates emit (HF `tokenizer_config.json` / `chat_template.jinja`)
- **Qwen3** (`Qwen/Qwen3-4B`, `-1.7B`): with `add_generation_prompt` it ends `<|im_start|>assistant\n`; with `enable_thinking=false` it appends `<think>\n\n</think>\n\n`. With thinking on (default) nothing is appended.
- **Qwen3.5** (`Qwen/Qwen3.5-4B`): thinking is **on by default**; the template appends `<think>\n` when `enable_thinking` is not false and `<think>\n\n</think>\n\n` when it is `false`.
Sources: https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/tokenizer_config.json , https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/chat_template.jinja . Neither model defines a BOS token (`add_bos_token: false`); EOS is `<|im_end|>`.

### 6.2 What node-llama-cpp does
- `QwenChatWrapper({variation: "3" | "3.5", thoughts: "auto" | "discourage" | "modelInitiated"})` builds `<|im_start|>system/user ...<|im_end|>\n<|im_start|>assistant\n` itself. For a history ending in a user turn it emits only the `assistant\n` header; the empty `<think>\n\n</think>\n\n` block is **not** added by `generateContextState` in that case (thought segments are handled at generation time by `LlamaChat`: `openOnResponseStart` when `thoughts === "auto"`). So the wrapper cannot be trusted to reproduce the `enable_thinking=false` suffix; and `generateContextState` returns a `LlamaText` that you would still have to tokenize. `JinjaTemplateChatWrapper` accepts `additionalRenderParameters` (e.g. `{enable_thinking: false}`) but supports only part of Jinja. https://node-llama-cpp.withcat.ai/guide/chat-wrapper , source at v3.22.4.
- llama-server `/v1/chat/completions` renders the GGUF's embedded Jinja template (`--jinja` default on, `--chat-template-kwargs '{"enable_thinking":false}'`, `--reasoning off`), which is another way to get the official rendering, but then you do not control the exact token stream for `/completion`-style scoring.

### 6.3 Recommended: hardcode the exact training string, test it against the official template
1. At training time, render every prompt with HF `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)` (match what the fine-tune used) and **freeze** the resulting prefix/suffix as constants. For the usual single-turn case:
```
<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{USER_WITH_DNA}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
```
(omit the system block if training had none). The next token must be `0` or `1`; make sure the training target was that single digit immediately after `</think>\n\n`, not ` 0` or `0\n`.
2. At runtime, send the string to the server (`/completion` prompt string, special tokens are parsed) or tokenize with `model.tokenize(text, true)` in node-llama-cpp. Verified token stream for the suffix (Qwen3 vocab): `<|im_start|>`=151644, `assistant`=77091, `\n`=198, `<think>`=151667, `\n\n`=271, `</think>`=151668, `\n\n`=271.
3. Golden tests in CI: for ~20 prompts compare (a) token ids from HF `tokenizers` vs `llama-tokenize`/`model.tokenize` (must be identical), (b) p1 from the Python/Transformers reference (bf16/fp32) vs GGUF-BF16/Q8_0 via the runtime (tolerance e.g. |dp| < 0.01 for Q8_0 on the same hardware class).
4. Determinism knobs: one sequence per request and clear it (`clearHistory()` or a fresh slot); `cache_prompt:false` on the server (README warns batch-size-dependent logits); fixed `-c`, `-b/-ub` / `batchSize`, fixed thread count; no sampler beyond the ones shown; same hardware class for any claim of bit-reproducibility (CPU vs Metal vs CUDA produce slightly different logits; the docs say so). Do not truncate DNA prompts silently: cap context explicitly and surface the window length.
5. Qwen3.5 thinking-disabled is mandatory: if the prompt ended at `<think>\n` (default) the model starts reasoning and the first token is not a label. If you ever fine-tune with thinking on, the label is no longer the first answer token and this whole scoring contract changes.

---

## 7. Open items / verification checklist
- [ ] Run `controlledEvaluate` (section 2.2) in a scratch project against the final GGUF and diff against the sidecar request; I did not execute node-llama-cpp (no installs allowed).
- [ ] Test node-llama-cpp inside `utilityProcess` if the in-process path is ever chosen (undocumented).
- [ ] Measure GPU prefill on the T2000 (Vulkan and CUDA) and on an M-series Mac; all CPU numbers here are from one 4-core laptop.
- [ ] Measure Qwen3.5 tokens-per-base for real genomic input and re-derive latency.
- [ ] Verify `--host <path>.sock` on Windows before relying on UNIX sockets; otherwise loopback + API key.
- [ ] Re-pin llama.cpp deliberately: v1.0.0 (what node-llama-cpp 3.22.4 ships) is the conservative choice; b12732 (what I verified) is current; run the parity suite on any bump.

## Sources
- https://www.npmjs.com/package/node-llama-cpp (npm view, 3.22.4) ; https://github.com/withcatai/node-llama-cpp/releases ; https://node-llama-cpp.withcat.ai/guide/electron ; https://node-llama-cpp.withcat.ai/guide/structured-decisions ; https://node-llama-cpp.withcat.ai/guide/tokens ; https://node-llama-cpp.withcat.ai/guide/chat-wrapper ; https://node-llama-cpp.withcat.ai/api/classes/LlamaContextSequence
- node-llama-cpp source @ v3.22.4: `src/evaluator/LlamaContext/types.ts`, `LlamaContext.ts` (`controlledEvaluate`), `llama/addon/AddonContext.cpp`, `AddonSampler.cpp`, `src/chatWrappers/QwenChatWrapper.ts`, `templates/electron-typescript-react/electron-builder.ts`
- node-llama-cpp issues #554, #571, #580, #630, #631, #652, #653
- https://github.com/ggml-org/llama.cpp/releases (v1.0.0, b12732) ; `tools/server/README.md`, `tools/server/server-context.cpp` @ v1.0.0 ; `tools/quantize/README.md`, `tools/imatrix/README.md`, `tools/perplexity/README.md`, `docs/build.md`, `conversion/qwen.py` @ b12732 ; discussion #4167 ; issue #22001
- https://huggingface.co/Qwen/Qwen3-4B , /Qwen3-1.7B , /Qwen3.5-4B , /Qwen3.5-2B (configs, tokenizers, chat templates) ; https://huggingface.co/Qwen/Qwen3-4B-GGUF , https://huggingface.co/unsloth/Qwen3-1.7B-GGUF , /Qwen3.5-2B-GGUF , /Qwen3.5-4B-GGUF (file sizes)
- https://www.electronjs.org/docs/latest/api/utility-process ; https://www.electronjs.org/docs/latest/tutorial/asar-archives ; Electron latest on npm 45.5.0 (2026-11-24); the node-llama-cpp Electron scaffold pins `electron ^40.4.1`.
