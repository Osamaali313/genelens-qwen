# GeneLens-Qwen: Model, Unsloth recipe, Colab GPU, classification design (Workstream B)

Research date: 2026-11-26. All "accessed" dates are 2026-11-26 unless stated.

## Method and evidence quality (read first)

- **Verified directly (machine-read raw data):** Hugging Face model API / `config.json` / `tokenizer_config.json` / `chat_template.jinja` (huggingface.co/api/models/..., huggingface.co/Qwen/.../raw/main/...), PyPI JSON metadata (pypi.org/pypi/<pkg>/json), npm registry, GitHub raw notebooks from `unslothai/notebooks`, the llama.cpp converter source (`conversion/qwen.py` on master), GitHub issue/release API. Tokenizer behaviour was tested by loading the official `tokenizer.json` files locally.
- **Read through a summarising fetch tool (treat as "reported", re-check if it matters):** unsloth.ai/docs pages, mccormickml.com, Colab FAQ, arXiv pages, TRL / transformers docs, node-llama-cpp docs. Where a number comes from one of these it is marked **(summarised)**.
- **My own arithmetic / judgement** is marked **[estimate]** or **[judgement]**. No Colab throughput was measured by me.
- **Not verifiable from official sources today:** Colab's current default torch/CUDA, Colab H100 availability and compute-unit rate, system RAM per Colab VM. Marked **UNVERIFIED**.

---

## 0. Recommendation in one table

| Item | Recommendation | Why (short) |
|---|---|---|
| Primary model | `Qwen/Qwen3-4B-Base` (train from `unsloth/Qwen3-4B-Base`) | Plain dense `qwen3` arch, Apache-2.0, no thinking/VLM baggage, mature in Unsloth + llama.cpp + node-llama-cpp, works on transformers 4.57.6 (Unsloth's Colab pin for Qwen3), no chat template needed |
| Challenger (A/B) | `Qwen/Qwen3.5-4B-Base` (train from `unsloth/Qwen3.5-4B-Base`) | Newer hybrid Gated-DeltaNet arch; Unsloth + llama.cpp support it, but needs transformers 5.x, T4 is unusable, QLoRA not recommended, VLM wrapper arch |
| Cheap smoke test | `Qwen/Qwen3-1.7B-Base` | Same recipe, ~2.3x less compute |
| Readout | Next-token readout through the (tied) LM head on a raw (non-chat) prompt; label tokens `"0"`=id 15 and `"1"`=id 16 (verified in both tokenizers); score = softmax over the two logits | Survives GGUF with zero conversion risk; matches how llama.cpp/node-llama-cpp "decision" features work |
| Precision | bf16 LoRA, **not** 4-bit QLoRA | Unsloth says QLoRA not recommended for Qwen3.5; 4B bf16 LoRA fits easily |
| GPU | **Colab A100 40GB** (5.40 units/h); L4 (1.71 units/h) as cheaper fallback; avoid T4 | ~4-5x faster than L4 for ~3x the unit rate, so cheaper per run; whole job costs roughly 5-15 units **[estimate]** |
| Export | Merge to 16-bit, convert with pinned llama.cpp `convert_hf_to_gguf.py`, ship **Q8_0 (or F16)**, not Q4_K_M, and gate release on an HF-vs-GGUF logit-parity test | Two-logit softmax is sensitive; export bugs have existed (Section 5) |

---

## 1. Which Qwen checkpoints exist and which are candidates

### 1.1 What exists now (verified)

Source: HF API `https://huggingface.co/api/models?author=Qwen&sort=createdAt&direction=-1` (accessed 2026-11-26), plus per-model API calls.

- Newest Qwen language families: **Qwen3.8** (Aug 2026: `Qwen3.8-27B`, `Qwen3.8-Flash-Next`, `Qwen3.8-2.4T-A95B`), **Qwen3.6** (Apr 2026: `Qwen3.6-27B`, `Qwen3.6-35B-A3B`), **Qwen3.5** (Feb-Mar 2026).
- **No Qwen3.6 or Qwen3.8 model exists below 27B.** The newest checkpoints in the 0.8B-9B range are still **Qwen3.5-0.8B/2B/4B/9B (+ `-Base`), created 2026-02-26 to 2026-02-28**. Qwen3.8 27B is the smallest of that family (HF API listing above; the unsloth.ai/docs model catalog agrees: Qwen3.8 = 27B, Flash-Next, 2.4T-A95B).
- The previous generations, Qwen3 (Apr 2025) and Qwen3-2507 (Aug 2025), remain available (API checks below).
- `Qwen/Qwen-Drive-1.0-4B` (Aug 2026, image-text-to-text) exists but is a driving model, not relevant.

### 1.2 Candidate matrix (all values from HF API/config unless stated)

| Model id | Created | Arch (`model_type`) | Params | Layers / hidden / FFN | Attention | Vocab (padded) | Ctx | License | Tied emb |
|---|---|---|---|---|---|---|---|---|---|
| `Qwen/Qwen3-1.7B-Base` | 2025-04-28 | `qwen3` (`Qwen3ForCausalLM`) | 1.72B | 28 / 2048 / 6144 | GQA 16q/8kv, head_dim 128 | 151,936 | 32,768 | Apache-2.0 (API of sibling 1.7B) | yes |
| `Qwen/Qwen3-1.7B` (hybrid think) | 2025-04-27 | `qwen3` | 2.03B | same | same | 151,936 | 40,960 | Apache-2.0 | yes |
| `Qwen/Qwen3-4B-Base` | 2025-04-28 | `qwen3` | 4.02B (3.6B non-emb, model card) | 36 / 2560 / 9728 | GQA 32q/8kv, head_dim 128 | 151,936 | 32,768 | Apache-2.0 | yes |
| `Qwen/Qwen3-4B` (hybrid think/no-think) | 2025-04-27 | `qwen3` | 4.02B | same | same | 151,936 | 40,960 | Apache-2.0 | yes |
| `Qwen/Qwen3-4B-Instruct-2507` (non-thinking only) | 2025-08-05 | `qwen3` | 4.02B | same | same | 151,936 | 262,144 | Apache-2.0 | yes |
| `Qwen/Qwen3.5-0.8B(-Base)` | 2026-02-28 | `qwen3_5` (`Qwen3_5ForConditionalGeneration`, VLM wrapper) | ~0.8B (not read) | - | hybrid | 248,320 | 262,144 | not read | yes |
| `Qwen/Qwen3.5-2B(-Base)` | 2026-02-28 | `qwen3_5` | 2.27B (incl. vision tower) | 24 / 2048 / 6144 | 3x Gated DeltaNet : 1x Gated Attention; GA = 8q/2kv, head_dim 256 | 248,320 | 262,144 | Apache-2.0 | yes |
| `Qwen/Qwen3.5-4B(-Base)` | 2026-02-27 | `qwen3_5` | 4.66B total (incl. vision encoder; text LM ~4B per card) | 32 / 2560 / 9216 | 3x Gated DeltaNet (32 V heads, 16 QK heads, dim 128) : 1x Gated Attention (16q/4kv, dim 256) | 248,320 | 262,144 | Apache-2.0 | yes |
| `Qwen/Qwen3.5-9B(-Base)` | 2026-02-26/27 | `qwen3_5` | not read | not read | hybrid | 248,320 | 262,144 | not read | not read |

Sources (all accessed 2026-11-26):
- `https://huggingface.co/api/models/Qwen/<id>` and `https://huggingface.co/Qwen/<id>/raw/main/config.json` for dates, params, dims, vocab, tying, `layer_types` (`linear_attention` x3 then `full_attention`).
- Model cards `https://huggingface.co/Qwen/Qwen3.5-4B`, `.../Qwen3.5-2B`, `.../Qwen3-4B-Base` (summarised) for the attention description, 262,144 ctx, Apache-2.0, "latest transformers from main required" (Qwen3.5), and "<4.51.0 fails with KeyError 'qwen3'" (Qwen3).
- `Qwen3.5-*` `config.json` still says `transformers_version 4.57.0.dev0`, but Unsloth's docs say **transformers v5 is required** (see 1.4 / 2.1).

### 1.3 Tokenizer and chat-template quirks (verified by reading templates and loading `tokenizer.json`)

| Model | Tokenizer class / eos / pad | Chat template behaviour |
|---|---|---|
| `Qwen3-4B-Base` | `Qwen2Tokenizer`; eos `<|endoftext|>`, pad `<|endoftext|>` | Ships a ChatML template that references `enable_thinking`; with `add_generation_prompt` it only appends `<think>\n\n</think>\n\n` when `enable_thinking=False`. A base model has not been post-trained on this format. **For our task: do not use the chat template at all.** |
| `Qwen3-4B` (hybrid) | eos `<|im_end|>` | `enable_thinking` default True (nothing prepended; the model decides); `False` appends the empty `<think>\n\n</think>\n\n` block (template tail read directly). |
| `Qwen3-4B-Instruct-2507` | eos `<|im_end|>` | No `enable_thinking` anywhere in the template (non-thinking model). |
| `Qwen3.5-0.8B`, `Qwen3.5-2B` | - | Default generation prompt = **empty think block (thinking OFF)** unless `enable_thinking is true` (templates read). |
| `Qwen3.5-4B`, `Qwen3.5-9B`, and `unsloth/Qwen3.5-4B` | eos `<|im_end|>` (unsloth mirror pad `<|vision_pad|>`) | Default generation prompt = **`<think>\n` (thinking ON)** unless `enable_thinking is false`. This **contradicts** the Unsloth docs sentence "0.8B, 2B, 4B, 9B have reasoning off by default" (unsloth.ai/docs/models/qwen3.5, summarised). The templates are authoritative: 4B/9B think by default, 0.8B/2B do not. Qwen3.5 also does **not** support `/think` `/nothink` soft switches (Qwen3.5-4B card). |
| `Qwen3.5-4B-Base` | eos `<|endoftext|>`, pad `<|endoftext|>` | Has a template in `tokenizer_config.json`; irrelevant for us. |

**Label tokens (tested locally with `tokenizers` 0.22.2 on the official `tokenizer.json` of Qwen3-4B-Base and Qwen3.5-4B-Base):**
- `"0"` -> id **15**, `"1"` -> id **16** (single tokens, identical ids in both vocabularies).
- `" 0"` -> `[220, 15]` (two tokens). `"Label: 0"` -> `[2476, 25, 220, 15]` (Qwen3) . `"Label:1"` -> `[2476, 25, 16]`. So **end the prompt with `Label:` (no trailing space) so that the next token is the bare digit**, and read ids 15/16.
- DNA tokenisation: a random 300 bp string becomes ~153-154 tokens (irregular BPE chunks such as `TT`, `AG`, `GCC`); space-separating nucleotides gives 300 tokens. Your "~100 tokens per example" is consistent with ~200 bp raw. Token boundaries are arbitrary with respect to biology; treat "raw string vs spaced bases vs fixed k-mer split" as an ablation (hypothesis, no source).

### 1.4 Support matrix

| Item | Qwen3-4B (Base/Instruct) | Qwen3.5-4B (Base) |
|---|---|---|
| Unsloth support | Yes. Many notebooks (e.g. `Qwen3_(4B)-Instruct.ipynb`), HF mirrors `unsloth/Qwen3-4B-Base`, `...-unsloth-bnb-4bit` (last modified 2025-05-13) | Yes. Docs page `unsloth.ai/docs/models/qwen3.5/fine-tune`: sizes 0.8B/2B/4B/9B/27B/35B-A3B/122B-A10B; notebooks for 0.8B/2B/4B (all "Vision" notebooks); mirrors `unsloth/Qwen3.5-4B`, `unsloth/Qwen3.5-4B-Base` (2026-03-02) |
| transformers needed | 4.57.6 is what Unsloth's Colab Qwen3 notebooks install (`Qwen3_(4B)-Instruct.ipynb`, `Qwen3_(1.7B)-Classification.ipynb`); >=4.51 per model card | **v5**: docs say "Use transformers v5. Older versions will not work"; Unsloth's Qwen3.5 Colab notebook installs `transformers==5.2.0` |
| 4-bit QLoRA | Supported; fine, but unnecessary for 4B | Docs: "4-bit QLoRA is not recommended for Qwen3.5 ... higher-than-normal quantization differences" (summarised). Use bf16 |
| bf16 LoRA VRAM | **[estimate]** ~10-12 GB at short sequences (8.0 GB weights + LoRA/optimizer + activations; no Unsloth figure for Qwen3 4B in the pages I read) | Unsloth docs: 0.8B 3 GB, 2B 5 GB, **4B 10 GB**, 9B 22 GB, 27B 56 GB (summarised) |
| T4 (no bf16) | Works (fp16) | **Bad**: Unsloth notebook text: "T4 has no bfloat16 and Qwen3.5 gives NaNs in pure float16, so Unsloth trains it in float32 there, which is why the T4 is slow" (about 2 h for 60 steps on T4 vs 12 min on an RTX PRO 6000, and about 25 min for 70 steps on A100, in `Qwen3_5_(4B)-Decision.ipynb`; a different task, so only the ratios are informative) |
| llama.cpp converter | `Qwen3ForCausalLM` -> `MODEL_ARCH.QWEN3` (`conversion/qwen.py` L173) | `Qwen3_5ForConditionalGeneration` / `Qwen3_5ForCausalLM` -> `MODEL_ARCH.QWEN35` (L734); linear-attention V-head reordering handled; text-only conversion works, vision needs a separate `mmproj` |
| node-llama-cpp | 3.22.4 (2026-11-25) ships llama.cpp **v1.0.0** (2026-11-13); Qwen3 is old and stable | Same runtime; node-llama-cpp's own "structured decisions" doc recommends Qwen 3.5 (2B, 0.8B) and Gemma 4 E2B as starting models (https://node-llama-cpp.withcat.ai/guide/structured-decisions, summarised) |
| Training speed/stability risks | Standard kernels | "Custom Mamba Triton kernels; compilation can take longer, especially on T4" (docs); needs `unsloth install-kernels`; BFD-packed batches of recurrent/conv models are flattened regardless of `padding_free` (TRL SFT docs) |
| Export history | Mature | Issue #4534 "GGUF export broken for Qwen3.5-9B merged checkpoint (text-only fine-tune)" opened 2026-03-23, closed 2026-06-17 by a maintainer ("should be fixed now"; https://github.com/unslothai/unsloth/issues/4534). Regression risk exists; verify |

### 1.5 Base vs hybrid vs Instruct for a label-token classifier **[judgement]**

- Our output is a single digit. We do not want thinking, a system prompt, or a chat template; we want a clean next-token distribution after a fixed prompt. A **Base** model has no post-training preference to emit `<think>` or chat boilerplate, and the same fixed prompt is used in training and in GGUF inference, which removes the largest class of export bugs (Unsloth's GGUF docs: the most common cause of garbage output is a chat template that differs from the one used in training).
- `Qwen3-4B-Instruct-2507` is the second-best choice (non-thinking, no `enable_thinking` branch). The hybrid `Qwen3-4B` is the worst fit (the think/no-think switch is dead weight).
- Qwen3.5 hybrids: stronger general model, but nothing in the sources suggests it helps on DNA (neither family reports DNA pre-training). Long-context linear attention gives no benefit for ~150-token inputs. Hence the A/B role, not the default.

---

## 2. Current working Unsloth install recipe on Colab

### 2.1 Version facts (PyPI JSON, accessed 2026-11-26)

| Package | Latest on PyPI | Date | Constraint declared by `unsloth 2026.11.12` / `unsloth_zoo 2026.11.12` |
|---|---|---|---|
| unsloth | 2026.11.12 | 2026-11-25 | `torch>=2.4.0,<2.15.0`; `transformers>=4.52.4,<=5.17.0` excluding 4.53.0, 4.54.0, 4.55.0, 4.55.1, 4.57.0, 4.57.4, 4.57.5, 5.0.0, 5.1.0; `trl>=0.18.2,<=1.15.0` (!=0.19.0); `peft>=0.18.0`; `bitsandbytes>=0.45.5` excl. 0.46.0, 0.48.0; `datasets>=3.4.1,<5.0.0` excl. 4.0.*, 4.1.0, 4.4.*, 4.5.0; `xformers>=0.0.27.post2` |
| unsloth_zoo | 2026.11.12 | 2026-11-25 | `transformers<=5.18.0`, `trl<=1.18.2`, `datasets<=5.2.0`, `torch<2.16.0`, `torchao>=0.13.0` |
| transformers | 5.24.1 | 2026-11-24 | newer than Unsloth allows (<=5.17.0) |
| trl | 1.19.0 | 2026-11-25 | newer than Unsloth allows (PR "Lift the TRL cap to 1.18.2" closed 2026-11-21, not yet in the 2026.11.12 `unsloth` metadata) |
| peft | 0.22.0 | 2026-11-19 | OK; Unsloth release v0.1.922 (2026-11-20) notes "PEFT 0.22 support" |
| bitsandbytes | 0.50.2 | 2026-08-27 | OK |
| torch | 2.15.0 | 2026-10-28 | **outside Unsloth's `<2.15.0`** |
| xformers | 0.0.36 | 2026-11-13 | - |
| torchao | 0.18.0 | 2026-08-03 | Unsloth notebooks use `>=0.16.0` |
| datasets | 5.2.0 | 2026-11-09 | Unsloth wants `<5.0.0`; notebooks pin `4.3.0` |

Colab side: the Colab runtime moved to **Python 3.12** (consumer release notes dated 2025-08-27, found by search of https://developers.google.com/colab/release-notes; that page returned 404 to my direct fetch). The current default torch/CUDA on Colab is **UNVERIFIED**; the only hint is open issue `googlecolab/colabtools#6191` "Upgrading PyTorch v2.15.0, torchvision v0.29.2, torchaudio v2.11.1" (opened 2026-10-28; title only). If Colab moves to torch 2.15 it is outside Unsloth's declared `<2.15.0`, so **do not rely on the preinstalled torch**: either pin torch (the Qwen3.5 notebook does) or run `import torch; print(torch.__version__)` first and stop if >=2.15.

Unsloth's docs state "Unsloth uses transformers v5 by default, except in Colab environments" (unsloth.ai/docs/models/qwen3.5/fine-tune, summarised). That matches the notebooks: the Qwen3 Colab cells install `transformers==4.57.6`; the Qwen3.5 cell installs `transformers==5.2.0`.

### 2.2 Recipe A (primary, Qwen3 family): verbatim from Unsloth's maintained notebooks

Source: `unslothai/notebooks` `nb/Qwen3_(1.7B)-Classification.ipynb` (last commit 2026-11-15) and `nb/Qwen3_(4B)-Instruct.ipynb` (last commit 2026-10-03, "Colab installs: CUDA 13 xformers, transformers 4.57.6, prebuilt causal_conv1d"). Read via raw.githubusercontent.com on 2026-11-26.

```python
%%capture
import os, re
if "COLAB_" not in "".join(os.environ.keys()):
    !pip install unsloth  # Do this in local & cloud setups
else:
    !pip install sentencepiece protobuf "datasets==4.3.0" "huggingface_hub>=0.34.0" hf_transfer
    !pip install --no-deps unsloth_zoo bitsandbytes accelerate peft trl triton unsloth
    !unsloth install-kernels
    !pip install --no-deps --upgrade "torchao>=0.16.0"
!pip install transformers==4.57.6
!pip install --no-deps trl==0.22.2
```

This recipe does not pin torch, unsloth, unsloth_zoo, peft or bitsandbytes (they float to latest and ride on Colab's torch). **Reproducibility advice [judgement]:** after the first green run, `!pip freeze > requirements-colab-<date>.txt` and commit it. Explicit pins that satisfy the declared constraints (not tested by me as a combination): `unsloth==2026.11.12 unsloth_zoo==2026.11.12 transformers==4.57.6 trl==0.22.2 peft==0.22.0 datasets==4.3.0 bitsandbytes==0.50.2 torchao>=0.16.0`, with a guard that `torch<2.15`.

### 2.3 Recipe B (challenger, Qwen3.5): verbatim from `nb/Qwen3_5_(4B)_Vision.ipynb` (last commit 2026-10-07)

```python
%%capture
import os, importlib.util
!pip install --upgrade -qqq uv
if importlib.util.find_spec("torch") is None or "COLAB_" in "".join(os.environ.keys()):
    try: import numpy, PIL; _numpy = f"numpy=={numpy.__version__}"; _pil = f"pillow=={PIL.__version__}"
    except: _numpy = "numpy"; _pil = "pillow"
    !uv pip install -qqq \
        "torch==2.8.0" "triton>=3.3.0" {_numpy} {_pil} torchvision "torchaudio==2.8.0" bitsandbytes xformers==0.0.32.post2 \
        "unsloth_zoo[base] @ git+https://github.com/unslothai/unsloth-zoo" \
        "unsloth[base] @ git+https://github.com/unslothai/unsloth"
    !uv pip install -qqq --no-deps "torchcodec==0.7.0"
elif importlib.util.find_spec("unsloth") is None:
    !uv pip install -qqq unsloth
!uv pip install --upgrade --no-deps "tokenizers>=0.22.0,<=0.23.0" trl==0.22.2 unsloth unsloth_zoo
!uv pip install transformers==5.2.0
!unsloth install-kernels
!uv pip install --no-deps --upgrade "torchao>=0.16.0"
```

So the Qwen3.5 Colab pin set is: **torch 2.8.0, torchaudio 2.8.0, xformers 0.0.32.post2, triton>=3.3.0, transformers 5.2.0, trl 0.22.2, tokenizers 0.22.x, torchao>=0.16.0, torchcodec 0.7.0**, plus `unsloth install-kernels` (installs xformers/causal_conv1d kernels, per the notebook commit message). Do not mix: after Recipe B you cannot run Qwen3 on `transformers 4.57.6` in the same session without reinstalling.

### 2.4 Known breaking issues and gotchas

1. **`apply_chat_template` returns a `BatchEncoding` in transformers 5** (official migration guide: https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md, summarised; corroborated by several downstream bug reports found by search). Symptoms: `len()` returns 2, `.shape` AttributeError, passing the dict as `input_ids` to `generate`. Fix: `tokenize=False` then call the tokenizer, or `return_dict=False` / index `["input_ids"]`. **For GeneLens avoid the chat template entirely** so this cannot bite. I found no Unsloth-specific issue about it.
2. **Custom Trainer vs SFTTrainer.** Unsloth's own classification notebook uses plain HF `Trainer` + `DataCollatorWithPadding` (not SFTTrainer) and passes `processing_class=tokenizer` (the v5 name; the `tokenizer=` kwarg was renamed per the migration guide). The Unsloth Qwen3-4B notebook uses `SFTTrainer(... tokenizer=tokenizer ...)` with trl 0.22.2 (older API). In the TRL docs, `SFTConfig.max_length` (default 1024) is the length knob and `processing_class` the tokenizer argument; `compute_loss_func` is deprecated in favour of subclassing `compute_loss` (removal in v2.0); `completion_only_loss` defaults to True for prompt/completion datasets (https://huggingface.co/docs/trl/main/en/sft_trainer, summarised). Pin trl (**0.22.2 plus `tokenizer=`**, notebook style) or move everything to TRL 1.x names; do not mix.
3. **`train_on_responses_only`** (Unsloth, used in `Qwen3_(4B)-Instruct.ipynb`) matches literal `instruction_part`/`response_part` strings in the rendered chat template. It is brittle for templates that inject text into the assistant turn (Qwen3.5 inserts `<think>\n\n</think>\n\n`; Unsloth PR #7062 "fix the manual response-template markers that never match their rendered templates"). **We do not need it**: use a prompt/completion dataset (loss only on the completion by default in TRL) or a custom loss on the last-prompt position.
4. **Packing default flipped.** Unsloth release v0.1.918/919 (2026-11-16/17): "SFT now packs text datasets by default on epoch-based runs" (GitHub releases page, summarised). Set `packing=False` explicitly; packing is incompatible with a "last token of each example" readout unless the collator is boundary-aware.
5. **Padding side.** A last-token readout needs the position of the last real prompt token. With left padding it is index -1; with right padding it is `attention_mask.sum(1)-1`. Unsloth issue #18950 "Left padded training: fully masked pad queries attend only their own key" was closed 2026-11-22, so left-padding fixes are very recent; pin versions and unit-test that logits are identical for a padded vs unpadded copy of one example.
6. **`SFTConfig.pad_to_multiple_of` silently dropped with padded batches**: open issue #19567 (2026-11-25, unsloth-zoo 2026.11.12). Harmless for us, but do not rely on it.
7. **Qwen3.5 on T4**: fp32 fallback (see 1.4). Use L4/A100 only.
8. **Qwen3.5 + vLLM**: not supported for RL (docs); irrelevant to SFT.
9. **PeftModel wrapper bug**: `save_pretrained_gguf` / `save_pretrained_merged` on a model re-wrapped with `PeftModel.from_pretrained` silently exports the **base** model (issue #11698, opened 2026-09-23, closed 2026-09-26). Reload adapters with `FastLanguageModel.from_pretrained(<adapter_dir>)`, never raw PEFT, before exporting.
10. **Dataset library**: `datasets>=5` is outside Unsloth's range; use 4.3.0 as in the notebooks.

---

## 3. Colab GPU choice

### 3.1 Measured/published sources

- mccormickml.com "Colab GPUs Features & Pricing" (published 2024-04-23, updated March 2026; table values "checked 2026-03-10"; https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/, summarised):

| GPU | Usable VRAM | Units/hour | $/hour (at $10 per 100 units) | Author's LLM fine-tuning speed relative to T4 |
|---|---|---|---|---|
| T4 | 15 GB | 1.19 | 0.12 | 1x (65 FP16 TFLOPS) |
| L4 | 22.5 GB | 1.71 | 0.17 | ~2.2x (reduced settings), ~2.8x (desired settings) |
| A100 40GB | 40 GB | 5.40 | 0.54 | ~6x / ~13x |
| A100 80GB | 80 GB | 7.52 | 0.75 | not separately benchmarked |
| G4 (RTX PRO 6000 Blackwell) | ~96 GB | 8.71 | 0.87 | not benchmarked |
| H100 | 80 GB | not listed | not listed | author could not access/check it. **UNVERIFIED on consumer Colab** |

  The author notes the A100 can be set to 40 or 80 GB via the "High RAM" slider, V100 is gone, units cost $10 per 100 ($0.10/unit, no bulk discount), and prices fluctuate. Another source (spheron.network, 2026, via search snippet) gives T4 1.76 units/h, so **rates are not stable; read the live rate in the Colab resource panel**.
- Colab FAQ (https://research.google.com/colaboratory/faq.html, summarised): Colab does **not** publish hourly burn rates or GPU model lists ("vary over time"); paid runtimes run up to 12 h (Pro+ up to 24 h with sufficient units); high-memory machines are available on paid plans subject to availability; running out of units reverts you to free-tier limits. The pricing page (colab.research.google.com/pricing) returned HTTP 403 to my fetch.
- Unsloth measured data points (`Qwen3_5_(4B)-Decision.ipynb`, Qwen3.5-4B, different task): 60 steps = ~2 h on T4 (fp32 fallback), 12 min on RTX PRO 6000; the full 70-step run ~25 min on A100. Ratios: A100 about 5x faster than T4 on Qwen3.5; RTX PRO 6000 about 10x.

### 3.2 VRAM expectations for 4B bf16 LoRA

- Unsloth docs: Qwen3.5-4B bf16 LoRA **10 GB** (summarised). Qwen3-4B has a similar or slightly lower footprint **[estimate]**: 8.0 GB weights (4.02B x 2 B) + LoRA r=32 params/optimizer (<0.5 GB) + activations.
- Short sequences (~200 tokens): even at per-device batch 32 with Unsloth gradient checkpointing, activations are small. The main spike is the logits tensor if computed for all positions: 32 x 200 x 151,936 x 2 B = ~1.9 GB in bf16 (Qwen3.5's 248,320 vocab: ~3.2 GB; an fp32 upcast doubles it). **Compute logits only at the last position** (see 4.3).
- Fit: T4 15 GB (tight, Qwen3 only), **L4 22.5 GB comfortable**, A100 40 GB very comfortable, 80/96 GB wasteful.

### 3.3 Throughput and compute-unit burn for 47k examples x ~175 tokens (incl. prompt), 1-3 epochs **[estimate]**

- Tokens per epoch ~ 47,000 x 175 = 8.2 M. LoRA + gradient checkpointing costs roughly 6N FLOPs/token (forward 2N, recompute 2N, activation-gradient backward 2N; no weight-gradient pass for frozen weights), so 2.4e10 x 8.2e6 = ~2e17 FLOPs/epoch.
- A100 at 30-45% of 312 TFLOPS bf16 gives 20-45 min/epoch. L4 is ~4.6x slower than A100 by mccormickml's ratios (13x vs 2.8x vs T4), so 1.5-3 h/epoch.
- 3 epochs: A100 ~1-2.3 h x 5.40 = **5-12 units (~$0.5-1.2)**; L4 ~4.5-9 h x 1.71 = **8-15 units (~$0.8-1.5)**. Cost is about equal; the A100 finishes 4-5x sooner (less exposure to disconnects, idle timeouts and the 12 h cap).
- **Do a 100-step benchmark first**, read it/s and units burn on the actual runtime, and replace these estimates with the measured numbers.

### 3.4 Recommendation

1. **A100 40GB** (5.40 u/h) for the real run(s) and for GGUF export (the "High RAM" setting exists per mccormickml). If the A100 is unavailable, **L4** (1.71 u/h, 22.5 GB) is a good bf16-LoRA GPU for 4B at this sequence length, just slower.
2. **Avoid T4** for the real run: no bf16; for Qwen3.5 it forces fp32 and is ~5x slower than A100 per Unsloth's numbers.
3. **Skip H100 / G4 / A100-80GB**: no VRAM need, higher unit rate (G4 8.71, A100-80 7.52), H100 rate unverified.
4. Run experiments (1.7B smoke test, sweeps on 10% of the data) on L4 at ~1.7 units/h; the final 4B run on A100.

### 3.5 RAM/disk for merge + GGUF export (4B)

- Merged 16-bit HF folder: ~8.0 GB (Qwen3-4B) / ~9.3 GB (Qwen3.5-4B incl. vision tower). F16 GGUF ~8 GB (Qwen3-4B); Q8_0 ~4.3 GB; Q4_K_M ~2.5 GB **[estimates from param counts]**. Unsloth's own Qwen3.5 GGUF *running* guidance for 4B: 4.5 GB (3-bit) to 14 GB (BF16) of RAM+VRAM (summarised).
- Peak CPU RAM during merge+save: **[estimate]** ~16-20 GB. Unsloth's save path has `maximum_memory_usage=0.75` (docs: lower to 0.5 on OOM). Use a **High-RAM runtime** for the export step (availability not guaranteed). System RAM per Colab VM type is **UNVERIFIED**.
- Disk: budget ~35-40 GB for merged + F16 + Q8_0 + llama.cpp build **[estimate]**. Data point from Unsloth release v0.1.925 (2026-11-25): a 17.5 GB q4_k_m export of a 26B model needs ~150 GB free disk (~8.5x the output), so 8.5-10x the final file is a safe ceiling for temp space.
- **Save the LoRA adapter to Google Drive / HF immediately after training**, before any export attempt, so that a failed export never costs a re-train.

---

## 4. Classification design

### 4.1 Options

| Option | How | Accuracy evidence | Survives GGUF -> llama.cpp / node-llama-cpp? | Unsloth support |
|---|---|---|---|---|
| **A. Next-token label readout via LM head** (prompt ends `Label:`, answer = `0`/`1`; score = softmax over logits of ids 15, 16) | Standard causal-LM SFT or a custom loss | At 4B+, equal to a classification head (see 4.2); at <3B the head is 1-3 points better | **Yes, trivially.** The model is an ordinary `Qwen3ForCausalLM` / `Qwen3_5ForConditionalGeneration` GGUF; llama.cpp and node-llama-cpp expose next-token logits. llama.cpp's own decision-style GGUFs work this way (OpenJev: letter option, temperature-calibrated, `conversion/qwen.py` L816-L855) | Yes (all standard notebooks) |
| **B. `AutoModelForSequenceClassification` + LoRA** (new `score` linear head on the last token) | Unsloth: pass `num_labels`, `id2label`, `label2id` to `FastLanguageModel.from_pretrained` (see `Qwen3_(1.7B)-Classification.ipynb`, added 2026-11-15; `transformers==4.57.6`, `trl==0.22.2`, HF `Trainer`, LoRA r=16, lr 2e-4, bs 32, 2 epochs; head in `modules_to_save`, trained in full; pad token must be set) | Best at small scale, parity at 4B+ (below) | **No (inference from converter source; not executed by me).** The notebook only shows `save_pretrained` (adapter + head + `labels.json`). In llama.cpp `conversion/qwen.py`, a `Qwen3Model` checkpoint whose architecture string contains "SequenceClassification" (or whose dir name/README says qwen3-reranker) is treated as a **Qwen3-Reranker**: it takes the `yes`/`no` rows from the (tied) embedding matrix as `cls.output` with `PoolingType.RANK`; a trained `score.weight` is only mapped for the special `MiniCPMOCRForSequenceClassification` arch. So a generic Qwen3 seq-cls checkpoint would convert to a model whose "classifier" is not your trained head unless the converter is patched | Yes for Qwen3 (notebook above). No evidence of seq-cls for Qwen3.5 in Unsloth docs/notebooks |
| **C. Restricted vocabulary** (slice `lm_head` / vocab to two tokens) | Edit model + vocab | No evidence it improves accuracy; a softmax over 2 chosen logits already is the restricted distribution | Poor: changes vocab/embedding shapes; breaks tokenizer/GGUF vocab consistency | Not offered |
| C'. Restricted-**loss** variant of A | Train with CE over `[logit_0, logit_1]` only (2-way), weights untouched | Same spirit as a 2-class head tied to the LM-head rows; the paper below attributes the head's small-model advantage to supervising each candidate directly | Yes (weights unchanged, tied embeddings untouched) | Needs a small custom `compute_loss` |

Related Unsloth/node-llama-cpp features: `FastDecisionModel` (Qwen3.5-4B example; a head over several questions; includes calibration; `save_pretrained` saves adapters + head + calibration; `merged_16bit` export; **no GGUF cell** in `Qwen3_5_(4B)-Decision.ipynb`) and node-llama-cpp "structured decisions" (3.22.2+, works "with any model"; scoring mechanism not documented on the page I read).

### 4.2 Evidence on accuracy

- arXiv:2607.03801 (4 Jul 2026), "Punching Above Their Weight: Classification-Head Fine-Tuning of Tiny Language Models" (https://arxiv.org/html/2607.03801v1, summarised). Qwen3 0.6B-8B, LoRA r=16 alpha=32, 2 epochs, lr 2e-4, bf16, five multiple-choice benchmarks. Classification head vs answer-letter generation (label-gen): at 0.6B/1.7B the head wins by roughly +1 to +3 points (HellaSwag 1.7B 90.81 vs 89.33; PIQA 1.7B 85.04 vs 82.59; WinoGrande 0.6B 70.80 vs 67.80); at **4B and 8B the gap closes with no significant difference** (HellaSwag 4B 94.24 vs 93.90, p=.105; ARC-Challenge 4B/8B label-gen ahead by ~1.4 points, n.s.). Authors' caveats: English multiple-choice only, Qwen3 only, small datasets. Transfer to binary DNA classification is **[judgement]**, not evidenced.
- arXiv:2512.12677 (submitted 14 Dec 2025, v3 25 May 2026), "Fine-Tuning Causal LLMs for Text Classification: Embedding-Based vs. Instruction-Based Approaches" (https://arxiv.org/abs/2512.12677, summarised). With 4-bit LoRA up to 8B: a classification head on the final-token embedding matched/exceeded fine-tuned BERT on single-label patent classification; instruction-style fine-tuning was competitive only for multi-label and with >=100M trainable parameters. No accuracy numbers on the abstract page.
- Net: for **binary** classification at 4B with 47k examples, expect A, B and C' to be within noise of each other; B helps most at 0.6-2B. The deciding factor is therefore **deployment**: A/C' ship through the standard GGUF path, B does not.

### 4.3 Design choice and implementation notes **[judgement unless sourced]**

- Use **A with the C' loss** (plain SFT as the baseline): prompt = fixed raw text, e.g. `"<task header>\nSequence: <DNA>\nLabel:"`, supervise the next token (`0`/`1`, ids 15/16).
- Compute logits **only at the final prompt position** to save memory (`logits_to_keep=1` with left padding, or `hidden_states[:, -1] @ lm_head.weight[[15,16]].T`). Whether Unsloth's fused forward honours `logits_to_keep` in the pinned versions is **UNVERIFIED**; test it.
- Keep embeddings/lm_head frozen (no `modules_to_save` for them) so the exported weights equal base + merged LoRA and the tied head is unchanged.
- Downstream score: `z = logit_1 - logit_0`; `p(promoter) = sigmoid(z / T)`; fit `T` on a held-out validation split (Unsloth's decision notebook does a similar calibration; it reports ece 0.02-0.06). Report AUROC and MCC alongside accuracy.
- Run the seq-cls variant (B) only as an **offline upper-bound comparison** on Qwen3-1.7B/4B using the Unsloth notebook; do not ship it.
- Do not use `enable_thinking`, chat templates or `train_on_responses_only` (nothing to think about; see 1.3 and 2.4).

---

## 5. GGUF export

### 5.1 Unsloth built-in (documented)

From https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf (summarised) and the notebooks:

```python
model.save_pretrained_gguf("out_dir", tokenizer, quantization_method="q8_0")   # also "f16", "q4_k_m", "q5_k_m", ...
# several at once: quantization_method=["q4_k_m","q8_0","q5_k_m"] (push_to_hub_gguf)
```
Unsloth builds llama.cpp inside the VM (CMake, `-DGGML_CUDA=ON`), merges the LoRA to 16-bit, converts and quantizes.

### 5.2 Manual path (recommended for a release artefact)

1. `model.save_pretrained_merged("merged16", tokenizer, save_method="merged_16bit")` (docs). If the adapter was loaded with raw PEFT, reload it with `FastLanguageModel.from_pretrained` first (issue #11698).
2. Clone llama.cpp at the **release that node-llama-cpp bundles** (node-llama-cpp 3.22.4 -> llama.cpp **v1.0.0**, 2026-11-13; per the `withcatai/node-llama-cpp` v3.22.4 release body). Install the converter requirements (`gguf`, torch, transformers), then
   `python convert_hf_to_gguf.py merged16 --outtype f16 --outfile genelens-f16.gguf`
   (the converter registers `Qwen3ForCausalLM` -> `QWEN3` and `Qwen3_5ForConditionalGeneration` -> `QWEN35`; Unsloth docs list `--outtype` f16/bf16/q8_0 and `--split-max-size`).
3. `llama-quantize genelens-f16.gguf genelens-q8_0.gguf Q8_0` (build `llama-quantize` from the same tag).
4. **Parity gate [judgement]:** run 500-1000 validation examples through (a) HF/Unsloth in bf16 and (b) the GGUF via llama.cpp or node-llama-cpp; compare `z = logit_1 - logit_0` (F16 should correlate >0.999; report the Q8_0 delta) and final accuracy/AUROC. Ship Q8_0 only if the AUROC delta is negligible; keep F16 as the fallback. Q4_K_M only if size forces it, and only after the same gate.

### 5.3 Caveats for the chosen model

- Qwen3 (plain): no known caveats beyond the generic ones. Tied embeddings (`tie_word_embeddings: true`) are handled by the converter.
- Prompt/tokeniser parity is the real risk: llama.cpp adds a BOS only if the GGUF says so (Qwen has no BOS; Unsloth docs warn to check "whether the inference engine adds or omits a start-of-sequence token" and the EOS token). Make the node-llama-cpp prompt string byte-identical to training, tokenise with special-token parsing off, and verify the prompt's last token id is `:` (25) and that the next-token candidates are 15/16.
- Qwen3.5: vision needs a separate `mmproj-F16.gguf` (Unsloth docs); not needed for text-only use. Docs also suggest `--cache-type-k bf16 --cache-type-v bf16` when output is gibberish, and say no Qwen3.5 GGUF works in Ollama yet because of the separate mmproj files (summarised; node-llama-cpp is a different runtime). The Unsloth `save_pretrained_gguf` bug for text-only Qwen3.5 was fixed 2026-06-17 (#4534). Prefer the manual path.
- Unsloth's `save_pretrained_gguf` has historically failed on llama.cpp build/CMake changes (issues #5832, #4557, #2581, older); another reason to prefer the manual path with a pinned llama.cpp tag.
- Quantization sensitivity of a 2-logit readout has not been measured by any source I found; the parity gate is the mitigation.

---

## 6. Recommended hyperparameters

Unsloth docs baseline (https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide, summarised):
- LR 2e-4 for LoRA/QLoRA (range 2e-4 to 5e-6; RL 5e-6); epochs 1-3 (>3 raises overfit risk); rank 16 or 32; alpha = r or 2r; batch 2 x GA 8 = effective 16 (acceptable 4-16); weight decay 0.01 (to 0.1); warmup 5-10% of steps; scheduler linear or cosine; target modules q,k,v,o,gate,up,down; dropout 0 (up to 0.1 if overfitting); bias none; rsLoRA optional; training loss <0.2 is an overfitting warning; "reduce to 2e-5 for long training runs" (comment in the Qwen3-4B notebook).
- Unsloth's classification notebook (1.7B, 128 tokens): r=16, alpha=16, dropout 0, bs 32, GA 1, lr 2e-4, linear, warmup_ratio 0.05, wd 0.01, 2 epochs, `adamw_8bit`, `use_gradient_checkpointing="unsloth"`, seed 3407.

Proposed starting config for GeneLens (4B, A100 40GB) **[judgement, adapted from the above]**:

| Setting | Value | Note |
|---|---|---|
| Load | `FastLanguageModel.from_pretrained("unsloth/Qwen3-4B-Base", max_seq_length=256, load_in_4bit=False)` (bf16) | Check the p99 token length of your prompts; ~175 expected. Qwen3.5: `unsloth/Qwen3.5-4B-Base`, `load_in_16bit=True` (per Unsloth docs) |
| LoRA | r=32, alpha=32 (or 64), dropout 0, bias none, all 7 linear modules, `use_gradient_checkpointing="unsloth"` (try `False` on A100 for speed) | r=16 is the docs default; 32 gives headroom for a domain far from pre-training (DNA) |
| LR / schedule | 2e-4 (fallback 1e-4 if loss spikes), cosine or linear, warmup 5-10% | |
| Batch | per-device 32, GA 1 (effective 32) | slightly above Unsloth's 4-16 guidance; matches the classification notebook; drop to 16 if training is noisy |
| Epochs | 2 (eval each epoch, keep best); max 3 | 47k examples; watch train loss <0.2 and val AUROC |
| Optimizer | `adamw_8bit`, wd 0.01, seed 3407, `packing=False` | |
| Context | `max_length` 256, assert no example is truncated | |
| Eval | per-epoch val AUROC / MCC / accuracy + calibration temperature T | |

Qwen3.5 variant: same, but `transformers==5.2.0`, A100/L4 only, no 4-bit, expect more compile/startup time; run the 100-step benchmark first.

---

## 7. Source list (accessed 2026-11-26 unless noted)

- HF API/model pages: https://huggingface.co/api/models?author=Qwen ; https://huggingface.co/api/models/Qwen/Qwen3-4B-Base ; .../Qwen3-4B ; .../Qwen3-4B-Instruct-2507 ; .../Qwen3-1.7B-Base ; .../Qwen3.5-4B ; .../Qwen3.5-4B-Base ; .../Qwen3.5-2B ; model cards https://huggingface.co/Qwen/Qwen3.5-4B , https://huggingface.co/Qwen/Qwen3.5-2B , https://huggingface.co/Qwen/Qwen3-4B-Base ; Unsloth mirrors https://huggingface.co/unsloth/Qwen3-4B-Base , https://huggingface.co/unsloth/Qwen3.5-4B-Base
- Unsloth docs: https://unsloth.ai/docs/models/qwen3.5/fine-tune ; https://unsloth.ai/docs/models/qwen3.5 ; https://unsloth.ai/docs/get-started/unsloth-model-catalog ; https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide ; https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf ; https://unsloth.ai/docs/models/tutorials/qwen3-how-to-run-and-fine-tune ; https://unsloth.ai/docs/get-started/install/google-colab (gives no pins)
- Unsloth repo/notebooks: https://github.com/unslothai/notebooks (nb/Qwen3_(1.7B)-Classification.ipynb ; nb/Qwen3_(4B)-Instruct.ipynb ; nb/Qwen3_5_(4B)_Vision.ipynb ; nb/Qwen3_5_(4B)-Decision.ipynb) ; https://github.com/unslothai/unsloth/releases ; issues #4534, #11698, #18950, #19567
- PyPI: https://pypi.org/pypi/unsloth/json (and unsloth_zoo, transformers, trl, peft, bitsandbytes, torch, xformers, torchao, datasets) ; npm https://registry.npmjs.org/node-llama-cpp
- llama.cpp: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/conversion/qwen.py ; https://github.com/ggml-org/llama.cpp/releases (v1.0.0, 2026-11-13) ; node-llama-cpp: https://github.com/withcatai/node-llama-cpp/releases (v3.22.4) , https://node-llama-cpp.withcat.ai/guide/structured-decisions
- transformers v5: https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md ; TRL: https://huggingface.co/docs/trl/main/en/sft_trainer
- Colab: https://research.google.com/colaboratory/faq.html ; https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/ (updated Mar 2026) ; https://github.com/googlecolab/colabtools/issues (#6191)
- Papers: https://arxiv.org/html/2607.03801v1 ; https://arxiv.org/abs/2512.12677

## 8. Open items / not verified

1. Colab's current default torch/CUDA version and whether torch 2.15 has rolled out (Unsloth requires `<2.15`).
2. Colab H100 availability and rate; system RAM of each Colab VM type; current exact unit rates (the mccormickml numbers are from 2026-03-10).
3. Actual 4B throughput/VRAM on our data (the figures above are estimates); whether `logits_to_keep` is honoured by Unsloth's fast forward.
4. Whether Qwen3.5 sequence-classification works in Unsloth (no source) and whether Unsloth's `save_pretrained_gguf` could carry a seq-cls head (no source; the converter source says it would not use it).
5. How node-llama-cpp's decision API scores options internally (docs silent); for GeneLens, read raw next-token logits for ids 15/16 and verify with the parity test.
6. Quantization sensitivity of a 2-token readout (no published measurement found).
