# DSPy weight-space optimization: GeneLens-Qwen feasibility note

**Decision:** viable in principle, but **not plug-and-play with the specific Unsloth 4-bit Colab T4 pipeline**.

**Verified official documentation**
- https://dspy.ai/current/api/optimizers/BootstrapFinetune/
- https://dspy.ai/current/api/optimizers/BetterTogether/
- https://github.com/stanfordnlp/dspy/blob/main/docs/docs/tutorials/classification_finetuning/index.ipynb

## Distinguish three approaches

| Track | Does it update Qwen weights? | Technical path | Hackathon recommendation |
|---|---|---|---|
| Unsloth QLoRA | **Yes** | PEFT adapter via Unsloth + Transformers Trainer | Primary, included in the Colab notebook |
| DSPy BootstrapFewShot | **No** | Optimize prompt demonstrations against locally served model | Optional, included as `scripts/dspy_prompt_optimization.py` |
| DSPy BootstrapFinetune or BetterTogether | **Yes, with supported LM fine-tune provider** | DSPy provider must expose training, resulting model and serving; separate integration may be necessary | Post-hackathon experimental track |

## Weight-optimizer API shape (illustrative only, not runnable without a compatible provider)

```python
# The DSPy program, metric, trainset, valset and `finetunable_lm` need to be
# configured for a provider supporting .finetune(). Do not point this at an
# arbitrary Ollama model or the current Unsloth PeftModel and assume it works.
import dspy
student = dspy.Predict(ClassifyPromoter)
student.set_lm(finetunable_lm)
optimizer = dspy.BetterTogether(
    metric=metric,
    p=dspy.BootstrapFewShot(metric=metric),
    w=dspy.BootstrapFinetune(metric=metric),
)
compiled = optimizer.compile(
    student, trainset=trainset, valset=valset,
    strategy='p -> w',
)
```

This uses the documented `p` and `w` strategy names; success depends on the **finetuning provider**. It is **not** wired to the provided Unsloth notebook and is not claimed as tested.

## Production-quality experiment design

1. Establish a fixed base model plus prompt/label schema.
2. Tune **weights only** with Unsloth and record base-vs-LoRA metrics.
3. Independently compile **prompts only** using DSPy BootstrapFewShot on the same checkpoint and dev split.
4. Compare base, LoRA, and LoRA+DSPy on a frozen test set once; control model, context and inference precision.
5. In a later study implement DSPy provider integration for weight-space training; log trace provenance, filter successful teacher traces against real labeled ground truth, avoid circular self-grading, and ablate `p -> w`, `w -> p`, `p -> w -> p`.

## Common traps

- A more elaborate prompt may raise scores without model weight improvements. Report them separately.
- Reward/metric functions that score a generated answer against itself can produce meaningless “gains.” Use real held-out labels.
- A local llama.cpp/Ollama server can provide inference, but its OpenAI-compatible API alone does **not** confer fine-tuning capability.
- DSPy automatic teacher traces may include incorrect biological rationales. Do not treat them as verified explanations.
- Running a local inference server, DSPy optimizer, Unsloth trainer and GGUF conversion simultaneously on a 16 GB Colab GPU is likely to exhaust memory; separate phases and restart environments.
