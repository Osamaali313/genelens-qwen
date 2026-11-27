"""Batched answer-digit scoring for the multi-task HF/Unsloth model (GPU side; torch imported lazily).

For each (task, sequence): logits at the position right after 'Label:' restricted to the task's digit tokens.
Returns an array (n, 3) of digit logits (column 2 is NaN for binary tasks). Left-pads, never truncates.
"""
from __future__ import annotations

import numpy as np

from prompts_multi import build_prompt, get_task, label_token_ids


def score_rows(model, tok, tasks: list[str], seqs: list[str], bs: int = 32) -> np.ndarray:
    import torch

    model.eval()
    try:
        from unsloth import FastLanguageModel
        FastLanguageModel.for_inference(model)
    except Exception:
        pass
    device = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    enc = [tok(build_prompt(t, s), add_special_tokens=False).input_ids for t, s in zip(tasks, seqs)]
    order = np.argsort([len(e) for e in enc], kind="stable")
    out = np.full((len(seqs), 3), np.nan, dtype=np.float64)
    ids_all = {t: label_token_ids(t) for t in set(tasks)}
    with torch.inference_mode():
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            L = max(len(enc[j]) for j in idx)
            x = torch.full((len(idx), L), pad, dtype=torch.long)
            m = torch.zeros((len(idx), L), dtype=torch.long)
            for r, j in enumerate(idx):
                x[r, L - len(enc[j]):] = torch.tensor(enc[j])
                m[r, L - len(enc[j]):] = 1
            logits = model(input_ids=x.to(device), attention_mask=m.to(device)).logits[:, -1, :].float().cpu()
            for r, j in enumerate(idx):
                ids = ids_all[tasks[j]]
                out[j, :len(ids)] = logits[r, ids].numpy()
    return out


def predict(logits: np.ndarray, n_classes: int) -> np.ndarray:
    """argmax over the task's digit logits (binary: logit1 > logit0)."""
    return np.argmax(logits[:, :n_classes], axis=1).astype(int)


def score_of(logits: np.ndarray, n_classes: int) -> np.ndarray:
    """binary: z = logit1 - logit0 (ranking score); multiclass: max digit logit minus logsumexp."""
    if n_classes == 2:
        return logits[:, 1] - logits[:, 0]
    l = logits[:, :n_classes]
    mx = l.max(axis=1)
    return mx - (mx + np.log(np.exp(l - mx[:, None]).sum(axis=1)))
