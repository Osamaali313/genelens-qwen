"""Single source of truth for the GeneLens classification prompt.

The SAME string is used for (a) HF/Unsloth training + scoring, (b) llama.cpp /
node-llama-cpp runtime, (c) the Electron app. It is a raw text prompt (no chat
template, no thinking tokens) for the Qwen3 *Base* model, so training and desktop
inference cannot drift apart because of template/library-version differences.

The model is fine-tuned to emit one label token ("0" or "1") right after "Label:".
The score is softmax over the two label-token logits at that position.
"""
from __future__ import annotations

PROMPT_VERSION = "genelens-prompt-v2-raw"  # the shipped run1 model; unchanged

# "v2-spaced": identical template, the DNA is written one token per base ("A C G T ...").
# Required by the model trained with ml/training/seqformat.py --seq_format spaced (experiments/finetuning/run_v2_spaced).
# It must equal build_prompt(seqformat.format_sequence(seq, "spaced")); ml/tests/test_prompt_versions.py asserts this.
PROMPT_VERSION_RAW = PROMPT_VERSION
PROMPT_VERSION_SPACED = "genelens-prompt-v2-spaced"
PROMPT_VERSIONS = (PROMPT_VERSION_RAW, PROMPT_VERSION_SPACED)

PROMPT_TEMPLATE = (
    "Task: classify a 70 bp human DNA sequence. 1 = core promoter, 0 = not a core promoter.\n"
    "Research use only; not a medical diagnosis.\n"
    "Sequence: {sequence}\n"
    "Label:"
)


def format_sequence_for_version(sequence: str, version: str) -> str:
    """The sequence field exactly as the model of this prompt version was trained and scored with."""
    if version == PROMPT_VERSION_RAW:
        return sequence
    if version == PROMPT_VERSION_SPACED:
        return " ".join(sequence)
    raise ValueError(f"unknown prompt version {version!r}; known: {PROMPT_VERSIONS}")


def build_prompt(sequence: str, version: str = PROMPT_VERSION_RAW) -> str:
    """Full prompt text; the next token is the answer ('0' or '1'), no leading space.

    `version` defaults to the raw prompt, so every existing one-argument caller is unchanged. An unknown version
    raises: a silently wrong prompt format would destroy accuracy without any error.
    """
    return PROMPT_TEMPLATE.format(sequence=format_sequence_for_version(sequence, version))


def label_to_text(label: int) -> str:
    if label not in (0, 1):
        raise ValueError(f"label must be 0 or 1, got {label!r}")
    return str(label)
