# DSPy weight-space optimization for GeneLens-Qwen (Workstream C)

Research date: 2026-11-26.

## 0. Method and evidence labels

* I installed `dspy==3.5.0` (current PyPI release; GitHub releases page: "3.5.0 (10 Nov)") into a throw-away venv outside the project and read the installed source. Paths below are relative to `site-packages/dspy/`; line numbers refer to that wheel.
* I ran small experiments against a local stub OpenAI-compatible HTTP server (no GPU, no real model). Labels: **[VERIFIED-RUN]** = executed; **[SOURCE]** = read in source only; **[UNVERIFIED]** = design proposal not executed (anything needing a GPU, Unsloth, llama.cpp or Arbor).
* Web sources: dspy.ai `/current/tutorials/classification_finetuning/`, github.com/stanfordnlp/dspy (`dspy/clients` tree, releases), github.com/Ziems/arbor (README), pypi.org/pypi/dspy.
* Wheel metadata: `Requires-Python <3.16,>=3.10`; Colab Python 3.12 is fine. `gepa` is a dependency only for Python < 3.15 (`teleprompt/__init__.py` L17-34).

Project context read from the kit: the training/inference prompt is a hard-coded ChatML string in `ml/genelens/prompts.py` (`SYSTEM_PROMPT`, `USER_TEMPLATE`, Qwen3 non-thinking prefix `<think>\n\n</think>\n\n`, target `"0"/"1"` + `<|im_end|>`); data are GUE `prom_core_all` train/dev/test CSVs; `scripts/dspy_prompt_optimization.py` already exists (BootstrapFewShot; written for pre-3.5 defaults, see Section 3.1). `docs/DSPY_WEIGHT_SPACE_FEASIBILITY.md` already concluded "provider needed"; this document adds the exact 3.5.0 mechanics.

---

## 1. Current DSPy version and what each optimizer changes

**Version: `dspy 3.5.0`.** Changes in 3.5 that matter here:

1. **Default adapter is now `XMLAdapter`**, not `ChatAdapter`: `adapters/utils.py` L24-29 `_get_adapter()` returns `settings.adapter or XMLAdapter(use_native_function_calling=True)`. **[VERIFIED-RUN]** with no adapter configured, a reply `[[ ## label ## ]]\n1 ...` raised `AdapterParseError (XMLAdapter ...)`.
2. **LM layer rewritten on a vendored "lm15" engine**; LiteLLM and the `openai` package are optional extras. `dspy.LM("openai/<name>", api_base=...)` with `model_type="auto"` calls **`/v1/responses`**. **[VERIFIED-RUN]** the stub saw `POST /v1/responses` for `auto` and `POST /v1/chat/completions` only after `model_type="chat"`. For llama.cpp/vLLM pass `model_type="chat"`.
3. Legacy custom-LM `forward()`/`messages=` style removed in 3.5; custom backends are `engine=` objects implementing `complete(Request) -> Response` (`clients/engines/base.py`, `clients/base_lm.py` L62-82).
4. `adapter.format(...)` returns a `Prompt(messages, system)` (`adapters/base.py` L32-44), not a list of dicts; `prompt_to_openai_messages(prompt)` (L52) converts. **[VERIFIED-RUN]**
5. **Arbor is no longer in the DSPy tree**: zero hits for "arbor" in the installed package; the GitHub `dspy/clients` listing shows `databricks.py, lm_local.py, openai.py, provider.py, utils_finetune.py` and no arbor file. The Arbor repo is "archived by the owner on Jun 10, 2026" (read-only).
6. Providers are **not** re-exported at top level: `hasattr(dspy, X)` is False for `OpenAIProvider, LocalProvider, DatabricksProvider, ArborProvider, GRPO` **[VERIFIED-RUN]**; only `dspy.Provider` and `dspy.TrainingJob` exist. Import from `dspy.clients.openai`, `dspy.clients.lm_local`, `dspy.clients.databricks`, `dspy.teleprompt.grpo`.
7. `dspy.settings.experimental = True` (still shown in the dspy.ai finetuning tutorial) is not referenced in 3.5.0 teleprompt/clients source; harmless.

### Optimizer semantics

| Optimizer | Source | What it changes | Weights? |
|---|---|---|---|
| **GEPA** | `teleprompt/gepa/gepa.py` (`compile` L542); candidate builder `gepa_utils.py` L209-223 | Per predictor `pred.signature = pred.signature.with_instructions(candidate[name])`; also rewrites `dspy.Flex` module source if present. **Instructions only: no demos, no weights.** Reflective evolution from traces + textual feedback, Pareto selection over per-example val scores, optional merge. Needs `reflection_lm` or a custom `instruction_proposer` (assert L320). Exactly one of `auto`/`max_full_evals`/`max_metric_calls`. Rejects `teacher` (L565). Metric must accept 5 args `(gold, pred, trace, pred_name, pred_trace)` (L296-301). | No |
| **MIPROv2** | `teleprompt/mipro_optimizer_v2.py` | Per predictor: instruction candidates (written by `prompt_model` via `GroundedProposer`) **and** few-shot demo sets (bootstrapped + labeled), searched jointly with Optuna (optional extra `pip install dspy[optuna]`, L28-37). `task_model` = LM being tuned, `prompt_model` = proposer. `auto` in light/medium/heavy, or `auto=None` with explicit `num_candidates` + `num_trials`. Zero demos (`max_bootstrapped_demos=max_labeled_demos=0`) = instruction-only. | No |
| **BootstrapFewShot / +RandomSearch** | `teleprompt/bootstrap.py` | Only `pred.demos`. | No |
| **BootstrapFinetune** | `teleprompt/bootstrap_finetune.py` L35-192 | **Weights, through `lm.finetune()`.** (1) run teacher (default = the student itself) over trainset with `bootstrap_trace_data` (L75); (2) keep traces whose metric score is truthy (L172); (3) render each call as chat messages with `adapter.format_finetune_data` (L180-185; `infer_data_format` accepts only `ChatAdapter` instances/subclasses, `utils_finetune.py` L58-61); (4) call `lm.kill()` (L153) then `lm.finetune()`; (5) replace `pred.lm` with the returned LM and clear demos unless `exclude_demos=False` (L119-129). **SFT targets are the model's own predictions that passed the metric, not gold labels.** With a binary gold metric this is rejection-sampling self-distillation: it cannot learn from examples the teacher gets wrong. Also needs `num_threads >= #finetune jobs` (L105), and a provider with `finetunable=True` (`clients/lm.py` L425-433). | Yes, if a finetunable provider exists |
| **BetterTogether** | `teleprompt/bettertogether.py` | Meta-optimizer `BetterTogether(metric, p=<prompt opt>, w=<weight opt>)`; `compile(student, trainset=, valset=, strategy="p -> w -> p")` (default). Evaluates baseline and after each step on valset, returns best (ties favour earlier), attaches `.candidate_programs`. Calls `launch_lms` first and `kill_lms` last, so provider `launch`/`kill` are exercised. **If no `valset`, it silently carves `valset_ratio=0.1` out of trainset.** Defaults if none given: `p=BootstrapFewShotWithRandomSearch`, `w=BootstrapFinetune`. Every predictor must have an explicit LM. | Yes, if `w` is a weight optimizer and the provider finetunes |
| **GRPO** | `teleprompt/grpo.py` (`class GRPO(FinetuneTeleprompter)` L25) | RL via `lm.reinforce()` (`clients/lm.py` L452-466), which needs `provider.reinforceable`. **Not exported** from `dspy.teleprompt`, and **no in-tree provider sets `reinforceable=True`** (grep). Dead code in 3.5.0 without a custom `ReinforceJob`. | Only with custom provider |
| SIMBA, COPRO, AvatarOptimizer, InferRules, KNNFewShot, LabeledFewShot | `teleprompt/` | Prompt side only. | No |

GEPA budget (**[VERIFIED-RUN]** `GEPA.auto_budget`, 1 predictor, valset 200): light 1,180 metric calls, medium 1,690, heavy 2,435.

---

## 2. Finetune providers, interface, custom Unsloth provider

### 2.1 Providers in 3.5.0

| Provider | File | Notes |
|---|---|---|
| `OpenAIProvider` | `clients/openai.py` L43 | Hosted OpenAI fine-tuning. Irrelevant for open weights. **It is also inferred as the default provider for any `openai/...` model string** (`clients/lm.py` L485-488), so a local llama.cpp model named `openai/qwen...` gets an OpenAIProvider unless you pass `provider=`. |
| `DatabricksProvider` | `clients/databricks.py` L42 | Databricks Foundation-Model fine-tuning + endpoint deploy; never auto-selected; cloud only. |
| `LocalProvider` | `clients/lm_local.py` L22-188, `train_sft_locally` L200-323 | **Only native local-GPU path.** `launch()` spawns `python -m sglang.launch_server`, sets `lm.kwargs["api_base"]` and `lm.process`; `kill()` terminates; `finetune()` runs plain HF/TRL `SFTTrainer` (optional PEFT LoRA hard-coded r=32/alpha=64, `all-linear`, merged to fp16 afterwards), `CHAT` format only, returns `openai/local:<output_dir>`. No Unsloth, no 4-bit/QLoRA, SGLang for serving; on a Colab T4 (no bf16; SGLang/flashinfer wheels) a poor fit; I could not verify it there. Best template to copy. |
| `ArborProvider` | absent | Arbor (`arbor-ai`) documented only GRPO (`ArborGRPO`) with LoRA on multi-GPU (README example: 4 GPUs, 3 train + 1 inference). Repo archived 2026-06-10. **Not a viable dependency; there is no maintained single-GPU DSPy-native weight-training path except `LocalProvider`.** |
| others | none | No Together/Fireworks/etc. fine-tune providers in `dspy/clients`. |

dspy.ai's classification-finetuning tutorial (fetched today) uses `from dspy.clients.lm_local import LocalProvider`, `dspy.LM("openai/local:meta-llama/Llama-3.2-1B-Instruct", provider=LocalProvider())`, teacher `openai/gpt-4o-mini`, SGLang inference and `torch transformers trl peft` training; no Arbor.

### 2.2 Interface (`clients/provider.py`)

* `TrainingJob(concurrent.futures.Future)` L12-78: ctor `(thread, model, train_data, train_data_format, train_kwargs)`; override `cancel()` (then `super().cancel()`); abstract `status()`.
* `ReinforceJob` L81-177: `initialize, step, terminate, save_checkpoint, cancel, status`.
* `Provider` L180-292: attrs `finetunable`, `reinforceable`, `TrainingJob`, `ReinforceJob`; **static** `is_provider_model(model)`, `launch(lm, launch_kwargs=None)`, `kill(lm, launch_kwargs=None)`, `finetune(job, model, train_data, train_data_format, train_kwargs=None) -> str`.
* Orchestration `clients/lm.py`: `LM.finetune()` L417-450 starts a thread and `provider.TrainingJob`; `_run_finetune_job` L468-483 calls `provider.finetune(...)`, then **`lm = self.copy(model=returned_id); job.set_result(lm)`**; exceptions are stored as the result and re-raised by the optimizer. The finetuned LM is a shallow copy of the original (same `api_base`, provider, kwargs, `__dict__`) with only `model` replaced. `LM.launch()/kill()` forward to the provider (L411-415). Data format: `TrainDataFormat.CHAT` = `{"messages":[{role,content},...]}` (`utils_finetune.py` L23-26, L147).

### 2.3 Minimal custom provider for a local Unsloth LoRA run **[UNVERIFIED design; interface facts from SOURCE]**

Constraints: `finetune()` is blocking inside a worker thread; `BootstrapFinetune` calls `lm.kill()` right before (L153); `BetterTogether` calls `launch` at start and after steps and `kill` at end; the returned string becomes `lm.model` of a *copy*, so `launch()` must re-point `lm.kwargs["api_base"]` and serve the new adapter.

```python
# genelens_dspy_provider.py  (sketch, not executed)
import hashlib, pathlib, subprocess, sys
from dspy.clients.provider import Provider, TrainingJob
from dspy.clients.utils_finetune import TrainDataFormat, TrainingStatus, save_data
REG = pathlib.Path("/content/genelens_runs")

class UnslothJob(TrainingJob):
    proc = None
    _status = TrainingStatus.pending
    def status(self): return self._status
    def cancel(self):
        if self.proc and self.proc.poll() is None: self.proc.terminate()
        self._status = TrainingStatus.cancelled
        super().cancel()

class UnslothLlamaCppProvider(Provider):
    def __init__(self):
        super().__init__(); self.finetunable = True; self.TrainingJob = UnslothJob
    @staticmethod
    def finetune(job, model, train_data, train_data_format, train_kwargs=None):
        assert train_data_format == TrainDataFormat.CHAT
        path = save_data(train_data)                       # jsonl of {"messages": [...]}
        tag = hashlib.sha1(path.encode()).hexdigest()[:8]
        out = REG / tag; out.mkdir(parents=True, exist_ok=True)
        job._status = TrainingStatus.running
        # fresh process => GPU memory fully released (Colab T4 16 GB)
        job.proc = subprocess.Popen([sys.executable, "ml/train_unsloth_from_jsonl.py",
                    "--data", path, "--out", str(out), "--base", train_kwargs["base_model"]])
        if job.proc.wait() != 0:
            job._status = TrainingStatus.failed; raise RuntimeError("Unsloth training failed")
        subprocess.run([sys.executable, "llama.cpp/convert_lora_to_gguf.py", str(out/"adapter"),
                        "--base", train_kwargs["base_model"], "--outfile", str(out/"lora.gguf")], check=True)
        job._status = TrainingStatus.succeeded
        return f"openai/genelens-{tag}"                    # becomes lm.model of the copy
    @staticmethod
    def launch(lm, launch_kwargs=None):
        if getattr(lm, "process", None) and lm.process.poll() is None and lm.kwargs.get("_served") == lm.model:
            return                                         # LM.copy() clones `process`: compare model ids
        UnslothLlamaCppProvider.kill(lm)
        tag = lm.model.rsplit("genelens-", 1)[-1]
        cmd = ["llama-server", "-m", BASE_GGUF, "--port", "8081", "-ngl", "99", "-c", "2048"]
        if (REG/tag/"lora.gguf").exists(): cmd += ["--lora", str(REG/tag/"lora.gguf")]
        lm.process = subprocess.Popen(cmd); wait_http("http://127.0.0.1:8081/health")
        lm.kwargs["api_base"] = "http://127.0.0.1:8081/v1"; lm.kwargs["_served"] = lm.model
    @staticmethod
    def kill(lm, launch_kwargs=None):
        p = getattr(lm, "process", None)
        if p and p.poll() is None: p.terminate(); p.wait(30)
        if hasattr(lm, "process"): del lm.process
```

Gotchas from the source:

* **`LM.copy` clones `process`** (`LM.__copy__` copies `__dict__`, `lm.py` L380-389). `LocalProvider.launch` only checks `hasattr(lm, "process")` (L38) and works because `BootstrapFinetune` kills first. A provider whose `launch()` is idempotent on that attribute alone can skip serving the new adapter after `BetterTogether` relaunches; compare served model ids as above.
* `llama-server --lora <gguf>` hot-loading and `convert_lora_to_gguf.py` on a quantized base were **not tested** here; the fallback is merge-to-16-bit then re-quantize each iteration (minutes on Colab, deterministic).
* **Training format must be the project's.** `ChatAdapter.format_finetune_data` (`adapters/chat_adapter.py` L274-292) writes `prompt_to_openai_messages(prompt) + [assistant]`; with default adapters the assistant turn is `[[ ## label ## ]]\n1\n\n[[ ## completed ## ]]` and the system prompt is DSPy boilerplate, so the result would not match the desktop app. Use the parity adapter (5.1) so rows are system=`SYSTEM_PROMPT`, user=`USER_TEMPLATE.format(...)`, assistant=`"0"|"1"` **[VERIFIED-RUN: `format_finetune_data` returned system / user / assistant:'1' messages]**. In the trainer rebuild the ChatML text with `prompts.build_prompt/build_target` (not `apply_chat_template`) and use response-only loss.
* Effort: roughly 150-250 lines of provider glue + a CLI wrapper around the existing Unsloth notebook code + a dummy 8-example smoke test; 1-2 working days to be reliable. Feasible on one Colab GPU **only because phases are strictly sequential** (serve, kill, train in subprocess, serve): 4B QLoRA training and a llama-server do not co-reside comfortably on 16 GB.
* DSPy adds only data plumbing and orchestration here; `BootstrapFinetune` has no learning signal beyond "filter by metric". Word claims as "DSPy-orchestrated, metric-filtered SFT".

---

## 3. Local llama.cpp / vLLM for GEPA / MIPROv2 with a 4B model

### 3.1 Mechanics **[VERIFIED-RUN against a stub OpenAI-compatible server]**

```python
lm = dspy.LM("openai/genelens-qwen3-4b", api_base="http://127.0.0.1:8080/v1", api_key="x",
             temperature=0.0, max_tokens=2, cache=False, model_type="chat")
dspy.configure(lm=lm, adapter=GeneLensAdapter())      # or dspy.ChatAdapter()
```

* `model_type="chat"` is mandatory (else `/v1/responses`). The stub received exactly one `POST /v1/chat/completions` with the rendered messages.
* `cache=False` (or distinct model ids): DSPy caches by request; swapping served weights under the same model name + api_base returns stale cached answers.
* Parsing: a model answering bare `1` fails `ChatAdapter`/`XMLAdapter` parsing; DSPy retries once with `JSONAdapter` (`chat_adapter.py` L91-94) then raises `AdapterParseError`. The existing `scripts/dspy_prompt_optimization.py` calls `dspy.configure(lm=lm)` only, which under 3.5.0 means XMLAdapter + `/v1/responses`; it needs `model_type="chat"` and an explicit adapter.
* Qwen3 non-thinking prefix: the chat endpoint lets the *server* apply its template, which may differ from `prompts.build_prompt()` in the think-block tokens. For exact parity, write a tiny custom engine (`complete(Request)->Response`, `clients/engines/base.py`) that calls raw `/completion` with `build_prompt()` and `n_predict=1` **[UNVERIFIED; interface SOURCE]**. `clients/requests.py` L149 recognises `chat_template_kwargs`/`enable_thinking` as provider controls; passing them through LM kwargs was not tested.
* Reflection/proposer LM: GEPA requires `reflection_lm` (L320), MIPROv2 requires `prompt_model`. These are long free-text generations; docs recommend a strong model (GEPA docstring suggests `gpt-5`, temperature 1.0). A 4B local model can be passed but I would not rely on it. Use a different, stronger model than the task model, in a separate phase or via API; it sees only train/dev rows.

### 3.2 Is prompt optimization sensible for a 1-token DNA classifier?

Reasoned assessment (not measured):

* A prompt cannot add sequence knowledge. For the **base** 4B model, wording may move accuracy a few points around a low level; for the **SFT** model prompt changes are expected to be ~0 or negative (LoRA trained on one exact template).
* Few-shot demos cost context (each demo is a full DNA string); prefix KV-cache reuse in llama.cpp mitigates latency since demos are a static prefix.
* A hard 0/1 metric gives GEPA almost no text signal ("This trajectory got a score of 0.0"). To use GEPA properly return `ScoreWithFeedback` (e.g. predicted/true label plus sequence features). The feedback text is evolved into instructions, so features must be computable in the app.
* Compute is small: GEPA light on 200 val examples is ~1.2k student calls plus tens of reflection calls; statistical power is the limit, not compute. A 40-example dev set (current script) has 2.5-pt granularity per example: noise swamps any prompt effect. Use >= 300 dev rows.
* Also record AUROC from logprobs when available (`lm15_boundary.py` L112, L247-259 parse OpenAI-style logprobs) because 0/1 text metrics hide small real gains.

**Verdict:** technically yes (plumbing verified); scientifically a weak lever for this task. Run it as a bounded ablation.

---

## 4. Six experiment arms

Common to all arms: same GUE `prom_core_all` train/dev/test; optimizers see only train (data) and dev (selection); test touched once per frozen final artifact; greedy decoding, `max_tokens` 1-2; the same rendering code (`prompts.py` or the parity adapter) so only the factor under test differs; same served artifact (same quantization) for reported numbers; >= 3 training seeds for SFT arms; paired bootstrap/McNemar on test; report balanced accuracy, macro-F1, MCC, AUROC, parse rate.

| # | Arm | Definition | Tooling | One Colab GPU? | Verdict |
|---|---|---|---|---|---|
| 1 | Base | Qwen3-4B + `prompts.py` prompt, no training | llama.cpp/HF | Yes | Feasible, trivial |
| 2 | SFT | Unsloth QLoRA on train, select on dev | existing notebook | Yes (T4, 4B 4-bit QLoRA) | Feasible, primary |
| 3 | Base + DSPy prompt | Frozen base; `dspy.Predict` + parity adapter; GEPA (instructions) and MIPROv2 (instructions +/- demos); controls: hand prompt, random instruction, random demos | DSPy 3.5.0 + llama-server (base GGUF) + separate strong reflection/prompt model | Yes (task model ~3-5 GB Q4; reflection LM via API or separate phase) | Feasible |
| 4 | SFT + DSPy prompt | Same optimizers with SFT checkpoint served; plus template-robustness test (hand vs optimized vs paraphrase prompt) | same | Yes | Feasible; expect null/negative effect; must be allowed to return the original prompt |
| 5 | DSPy-assisted data selection + SFT | DSPy used as scoring/tracing harness over train to pick SFT subset, then ordinary Unsloth SFT; controls at equal N: random, class-balanced random, loss/hard-example selection without DSPy, full train | DSPy `Evaluate`/`bootstrap_trace_data` + Unsloth | Yes (sequential) | Feasible; scientifically thin; must be cross-fitted |
| 6 | True DSPy-managed weight update | `BootstrapFinetune` or `BetterTogether(p=..., w=BootstrapFinetune)` with the custom provider (2.3) and parity adapter | custom Provider + Unsloth subprocess + llama-server | Yes only with strict phase sequencing | Feasible as 1-2 day engineering demo; not native (Arbor gone; `LocalProvider` is HF+SGLang) |

**Arm 3/4 protocol.** Sets: optimizer trainset = few hundred balanced train rows; optimizer valset = disjoint dev subset (>= 300); `dev_holdout` never shown to any optimizer, used to choose between optimizer families. `GEPA(metric=feedback_metric, reflection_lm=<strong>, auto="light"|"medium", track_stats=True, log_dir=<fresh dir>, seed=0)`; `MIPROv2(metric, prompt_model=<strong>, task_model=lm, auto="light", max_bootstrapped_demos/max_labeled_demos in {0,4})`. Margin rule: keep the original prompt unless the candidate beats it by >= 1 SE on `dev_holdout` (winner's curse). Arm 4: optimize with the SFT model as `task_model`, and also evaluate it under hand / optimized / paraphrased prompts.

**Arm 5 protocol.** Cross-fit: K=3-5 folds of train; score fold k with a model not trained on fold k (base model, or SFT checkpoint trained on the other folds). Scoring with a model that already trained on the example yields "memorised = easy". Candidate signals: correctness under the DSPy program, logprob margin, disagreement across prompt variants, per-example scores across GEPA Pareto candidates (`DspyGEPAResult.val_subscores`, `gepa.py` ~L60-130; "hard for every candidate" as a curriculum set).

**Arm 6 protocol.** `student = dspy.Predict(ClassifyPromoter); student.set_lm(dspy.LM("openai/genelens-base", api_base=..., model_type="chat", cache=False, provider=UnslothLlamaCppProvider(), finetuning_model="unsloth/Qwen3-4B", train_kwargs={...}))` (`finetuning_model` exists for "inference id != trainable id", `lm.py` L208, L440). Teacher choice matters: `teacher=None` makes the base model's *correct* guesses the SFT data (about base-accuracy x N rows, biased toward what it already outputs). A **gold-oracle teacher** `dspy.Module` (same predictor names, no shared predictors, `bootstrap_finetune.py` L294-331) turns every train row into an SFT row, which should reproduce arm 2 and is the best sanity check that the provider is correct **[UNVERIFIED]**. Compare `w`, `p -> w`, `w -> p`, `p -> w -> p`; always pass `valset=` so BetterTogether does not carve 10% from train; log `candidate_programs`. BootstrapFinetune shuffles with `random.Random(0)` (L190).

---

## 5. Compiling the DSPy prompt into a static prompt for a no-Python desktop app

### 5.1 Parity adapter **[VERIFIED-RUN on the stub, including demos and format_finetune_data]**

Default adapters add `[[ ## field ## ]]` markers the SFT model never saw. Subclass `ChatAdapter` (so `BootstrapFinetune` still accepts it):

```python
import re, dspy
from dspy.adapters.base import Prompt, user_message
class GeneLensAdapter(dspy.ChatAdapter):
    def format(self, signature, demos, inputs):
        msgs = []
        for d in demos:
            msgs += [user_message(USER_TEMPLATE.format(sequence=d["sequence"])),
                     dspy.lm15.Message.assistant(str(d["label"]))]
        msgs.append(user_message(USER_TEMPLATE.format(sequence=inputs["sequence"])))
        return Prompt(messages=tuple(msgs), system=signature.instructions)   # instructions = SYSTEM_PROMPT
    def parse(self, signature, completion):
        m = re.search(r"(?<!\d)[01](?!\d)", completion)
        if not m: raise ValueError("no label")
        return {"label": m.group(0)}
    def format_assistant_message_content(self, signature, outputs, missing_field_message=None):
        return str(outputs["label"])
```

Stub output: `[system: instructions][user: demo][assistant: "1"][user: "ACGT"]`, parsed `"1"`. (My stub test used the raw sequence as the user text; the sketch above wraps it in `USER_TEMPLATE`, a one-line change that was not separately run.) Remaining gap: server-side Qwen3 chat template vs `build_prompt()`; close it with the raw `/completion` engine (3.1) or a test asserting equal token ids on 200 dev rows.

### 5.2 Extraction

`program.save("x.json")` writes plain JSON: `signature.instructions`, `demos`, `traces`, `train`, `lm`, `metadata` **[VERIFIED-RUN]**. Static artifacts:

1. **Instruction string** becomes the new `SYSTEM_PROMPT` (bump `PROMPT_VERSION`, e.g. `genelens-prompt-v2-<hash>`). Train arms 2/6 with the same string if that model ships with it; a checkpoint trained with v1 must keep v1 in the app (arm 4 quantifies the mismatch).
2. **Demos** become pre-rendered ChatML turns between the system block and the final user turn, e.g. `<|im_start|>user\n{USER_TEMPLATE}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{label}<|im_end|>\n`, stored as static JSON/constants mirrored in the Electron/node-llama-cpp code. A fixed prefix keeps latency near zero-shot via KV prefix reuse.

Build step (pure `json`, no `dspy` import): `python scripts/export_static_prompt.py outputs/dspy_promoter_prompt.json --out ml/genelens/prompt_v2.json` producing `{"version","system","demos":[{"sequence","label"}],"sha256"}`. Add a parity test that renders (a) the exported JSON via `build_prompt()` and (b) the original program via `GeneLensAdapter.format` + `prompt_to_openai_messages`, on 200 dev sequences, asserting identical text. Do not ship `traces`/`train` (training sequences, bloat). Keep GEPA instructions short (`InstructionProposer(max_chars=...)`) and strip advice the app cannot compute.

---

## 6. Pitfalls

### 6.1 Test leakage

1. **Test never in any optimizer call.** GEPA with `valset=None` silently uses trainset as valset (`gepa.py` L587-591); BetterTogether carves 10% from train. Always pass explicit disjoint sets.
2. **Overlapping/duplicate windows across splits** (GUE promoter windows; reverse complements). Run `scripts/audit_dataset.py` plus exact + reverse-complement (+ k-mer similarity) checks between train/dev/test; DSPy-bootstrapped demos that are near-duplicates of test rows leak into the shipped static prompt.
3. **Reflection/proposer LMs see data** (GEPA failing examples + feedback; MIPROv2 data-aware proposer). Only train/dev may flow there; log which rows; API models mean sequences leave the machine.
4. **Dev peeking / winner's curse** over many trials on small dev sets; use optimizer-val / dev_holdout / test, a margin rule, and report the optimizer's own val score separately.
5. **Cache and resume:** the DSPy disk LM cache can replay answers from another model/prompt version; GEPA `log_dir` resumes a prior run if reused (docstring). Use per-run dirs and `cache=False`.
6. **BootstrapFinetune trains on the trainset you pass**; passing train+dev removes dev as held-out for arms 5-6.
7. **BetterTogether picks "best" on its valset**; reporting on that set is optimistic.
8. **Checkpoint selection on dev only**, rule frozen before the single test pass.

### 6.2 Circular / degenerate metrics

1. No LLM-judged correctness; gold labels exist.
2. `BootstrapFinetune(metric=None)` keeps every trace (`_prepare_finetune_data` filters only `if self.metric`, L169; `bootstrap_trace_data` scores `True` without a metric), i.e. trains on unfiltered self-output: confirmation bias. Always pass the gold-label metric.
3. Accuracy on the bootstrapped/filtered set is 100% by construction; only held-out numbers count.
4. Format-failure artefacts: a prompt that merely fixes parsing "improves accuracy". Report `parse_rate` separately and accuracy both with parse failure = wrong and over parsed rows.
5. Class-collapse: majority-class predictions look good on imbalanced data; optimize/report balanced accuracy or MCC; keep metric in [0,1] (GEPA `perfect_score=1.0`).
6. GEPA feedback text may embed gold-label-correlated rules that the app cannot compute at inference time.
7. Optimize and report on the same served artifact (fp16 vs Q4 GGUF changes effect sizes).
8. Draw demos only from the optimizer trainset, never from a pool overlapping dev/test.
9. Report mean +/- sd over seeds and paired tests on identical test rows; single-run prompt gains are usually within seed noise.

---

## 7. Summary

| Arm | Feasible on one Colab GPU? | Effort | Expected benefit | Main risk |
|---|---|---|---|---|
| 1 Base | Yes | trivial | baseline | none |
| 2 SFT | Yes (existing) | done | large vs base | split duplicates |
| 3 Base + DSPy prompt | Yes | 0.5-1 d | small | dev overfit, formatting-only gains |
| 4 SFT + DSPy prompt | Yes | reuses 3 | ~0 or negative | template shift |
| 5 DSPy-assisted selection + SFT | Yes | 1-2 d | uncertain, likely within noise | circular scoring unless cross-fitted |
| 6 DSPy-managed weights | Yes via custom provider; not native | 1-2 d | ~ arm 2 at best | GPU sequencing, self-output SFT, template mismatch |

Key files: DSPy 3.5.0 `clients/provider.py`, `clients/lm.py` (L417-483), `clients/lm_local.py`, `teleprompt/bootstrap_finetune.py`, `teleprompt/bettertogether.py`, `teleprompt/gepa/gepa.py`, `teleprompt/mipro_optimizer_v2.py`, `adapters/utils.py` (L24-29), `adapters/chat_adapter.py` (L274-292). Project: `ml/genelens/prompts.py`, `scripts/dspy_prompt_optimization.py`, `docs/DSPY_WEIGHT_SPACE_FEASIBILITY.md`. Disposable test scripts: `<local scratch>/work/stub.py` and `...\adapter_test.py`.
