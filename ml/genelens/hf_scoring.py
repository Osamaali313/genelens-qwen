"""Batched label-token scoring for HF/Unsloth causal LMs (GPU side; imports torch lazily).

score z = logit("1") - logit("0") at the position right after the prompt ("Label:").
pred = z > 0.  sigmoid(z) is the two-way softmax probability of label 1: a model
preference score, NOT a calibrated biological probability.
"""
from __future__ import annotations

import numpy as np

from .prompts import build_prompt


def label_token_ids(tok) -> dict[int, int]:
    ids = {}
    for lab in (0, 1):
        t = tok.encode(str(lab), add_special_tokens=False)
        assert len(t) == 1, f"label {lab} must be ONE token, got {t}"
        ids[lab] = t[0]
    assert ids[0] != ids[1]
    return ids


def score_sequences(model, tok, seqs, ids01, bs: int = 64):
    """Return (z, p1) numpy arrays aligned with `seqs`. Left-pads; never truncates."""
    import torch

    model.eval()
    try:
        from unsloth import FastLanguageModel
        FastLanguageModel.for_inference(model)
    except Exception:
        pass
    device = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    enc = [tok(build_prompt(s), add_special_tokens=False).input_ids for s in seqs]
    order = np.argsort([len(e) for e in enc])
    z = np.zeros(len(seqs), dtype=np.float64)
    with torch.inference_mode():
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            L = max(len(enc[j]) for j in idx)
            x = torch.full((len(idx), L), pad, dtype=torch.long)
            m = torch.zeros((len(idx), L), dtype=torch.long)
            for r, j in enumerate(idx):
                x[r, L - len(enc[j]):] = torch.tensor(enc[j])
                m[r, L - len(enc[j]):] = 1
            logits = model(input_ids=x.to(device), attention_mask=m.to(device)).logits[:, -1, :]
            lz = (logits[:, ids01[1]].float() - logits[:, ids01[0]].float()).cpu().numpy()
            z[idx] = lz
    return z, 1.0 / (1.0 + np.exp(-z))
