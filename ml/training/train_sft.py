"""Unsloth bf16-LoRA fine-tune of Qwen3-4B-Base for promoter classification.

Runs on a Colab GPU (A100/L4). Uses train + dev only: the frozen TEST split is never
read here (see ml/evaluation/score_split.py for the gated test scoring).

    python ml/training/train_sft.py --out /content/run1 --epochs 2
    python ml/training/train_sft.py --out /content/smoke --smoke
"""
from __future__ import annotations

import unsloth  # noqa: F401,I001  (must be imported before transformers/peft)
from unsloth import FastLanguageModel

import argparse
import hashlib
import importlib.metadata as im
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import Trainer, TrainingArguments

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

from genelens.hf_scoring import label_token_ids, score_sequences  # noqa: E402
from genelens.metrics import bootstrap_ci, classification_metrics  # noqa: E402
from genelens.prompts import PROMPT_VERSION, build_prompt  # noqa: E402
from seqformat import FORMATS, format_sequence  # noqa: E402  (script dir is on sys.path)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3-4B-Base")
    ap.add_argument("--data", default=str(ROOT / "data" / "clean"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny pipeline check, not a result")
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--skip_base_eval", action="store_true")
    ap.add_argument("--seq_format", choices=FORMATS, default="raw",
                    help="raw = primary run (default, unchanged); spaced = one token per base (v2 candidate)")
    return ap.parse_args()


class PromoterDataset(torch.utils.data.Dataset):
    """prompt tokens (loss masked) + one label token (supervised)."""

    def __init__(self, df, tok, ids01, max_len):
        self.rows = []
        for r in df.itertuples(index=False):
            p = tok(build_prompt(r.sequence), add_special_tokens=False).input_ids
            ans = ids01[int(r.label)]
            if len(p) + 1 > max_len:
                raise ValueError(f"prompt of {len(p)} tokens exceeds max_len={max_len}; no silent truncation")
            self.rows.append((p + [ans], [-100] * len(p) + [ans]))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return {"input_ids": self.rows[i][0], "labels": self.rows[i][1]}


def make_collate(pad_id):
    def collate(batch):
        x = pad_sequence([torch.tensor(b["input_ids"]) for b in batch], batch_first=True, padding_value=pad_id)
        y = pad_sequence([torch.tensor(b["labels"]) for b in batch], batch_first=True, padding_value=-100)
        lengths = torch.tensor([len(b["input_ids"]) for b in batch])
        attn = (torch.arange(x.shape[1])[None, :] < lengths[:, None]).long()
        return {"input_ids": x, "labels": y, "attention_mask": attn}
    return collate


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    a = parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    t0 = time.time()

    train = pd.read_csv(Path(a.data) / "train.csv")
    dev = pd.read_csv(Path(a.data) / "dev.csv")
    if a.smoke:
        train = train.sample(n=2000, random_state=a.seed).reset_index(drop=True)
        dev = dev.sample(n=500, random_state=a.seed).reset_index(drop=True)
        a.max_steps = 30 if a.max_steps < 0 else a.max_steps
    assert set(train.label) == {0, 1} and set(dev.label) == {0, 1}
    dev_raw_sequences = dev.sequence.copy()  # predictions are always written with the raw sequence
    if a.seq_format != "raw":
        train = train.assign(sequence=[format_sequence(s, a.seq_format) for s in train.sequence])
        dev = dev.assign(sequence=[format_sequence(s, a.seq_format) for s in dev.sequence])
        print("sequence format:", a.seq_format, "| example:", train.sequence.iloc[0], flush=True)

    model, tok = FastLanguageModel.from_pretrained(
        a.model, max_seq_length=a.max_len, dtype=None, load_in_4bit=a.load_4bit)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    ids01 = label_token_ids(tok)  # asserts "0" and "1" are single tokens
    print("label token ids:", ids01, flush=True)

    results = {"dev": {}}
    if not a.skip_base_eval:
        z, _ = score_sequences(model, tok, list(dev.sequence), ids01, bs=64)
        results["dev"]["qwen_base_zero_shot"] = classification_metrics(dev.label, (z > 0).astype(int), z)
        print("BASE zero-shot dev:", {k: round(v, 4) for k, v in results["dev"]["qwen_base_zero_shot"].items()
                                       if isinstance(v, float)}, flush=True)

    model = FastLanguageModel.get_peft_model(
        model, r=a.rank, lora_alpha=a.alpha, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=a.seed)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable params {n_train:,} / {n_all:,} ({100 * n_train / n_all:.3f}%)", flush=True)

    train_ds = PromoterDataset(train, tok, ids01, a.max_len)
    dev_ds = PromoterDataset(dev, tok, ids01, a.max_len)
    lens = [len(r[0]) for r in train_ds.rows]
    print("train token length min/median/max:", min(lens), int(np.median(lens)), max(lens), flush=True)
    steps_per_epoch = max(1, len(train_ds) // (a.batch * a.grad_accum))
    eval_every = 15 if a.smoke else max(20, steps_per_epoch // 4)

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"), per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=64, gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr,
        lr_scheduler_type="cosine", warmup_ratio=0.05, weight_decay=0.01, optim="adamw_8bit",
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=10, eval_strategy="steps", eval_steps=eval_every,
        save_strategy="steps", save_steps=eval_every, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        report_to="none", remove_unused_columns=False, seed=a.seed, data_seed=a.seed,
        dataloader_num_workers=2)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
                      data_collator=make_collate(tok.pad_token_id))
    torch.cuda.reset_peak_memory_stats()
    train_out = trainer.train()
    peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3
    print("train metrics:", train_out.metrics, "| peak VRAM GB", round(peak_gb, 2), flush=True)

    # correctness gate: LoRA B matrices start at zero, so any non-zero proves the weights moved
    b_abs = sum(p.detach().float().abs().sum().item() for n, p in model.named_parameters() if "lora_B" in n)
    assert b_abs > 0, "LoRA weights did not change"

    adapter_dir = out / "adapter"
    model.save_pretrained(str(adapter_dir)); tok.save_pretrained(str(adapter_dir))
    z, _ = score_sequences(model, tok, list(dev.sequence), ids01, bs=64)
    pred = (z > 0).astype(int)
    results["dev"]["qwen_lora_tuned"] = classification_metrics(dev.label, pred, z)
    results["dev"]["qwen_lora_tuned"]["ci95"] = bootstrap_ci(dev.label, pred, z, reps=500)
    pd.DataFrame({"sequence": dev_raw_sequences, "label": dev.label, "z": z, "pred": pred}).to_csv(
        out / "dev_predictions_tuned.csv", index=False)
    print("TUNED dev:", {k: round(v, 4) for k, v in results["dev"]["qwen_lora_tuned"].items()
                         if isinstance(v, float)}, flush=True)

    # correctness gate: reload the saved adapter and confirm the same dev scores on a subset
    del model, trainer
    torch.cuda.empty_cache()
    m2, t2 = FastLanguageModel.from_pretrained(str(adapter_dir), max_seq_length=a.max_len,
                                               dtype=None, load_in_4bit=a.load_4bit)
    z2, _ = score_sequences(m2, t2, list(dev.sequence[:128]), ids01, bs=64)
    reload_delta = float(np.max(np.abs(z2 - z[:128])))
    reload_agree = float(np.mean((z2 > 0) == (z[:128] > 0)))
    print("adapter reload max |dz| on 128 dev rows:", reload_delta, "| prediction agreement:", reload_agree,
          "| z corr:", float(np.corrcoef(z2, z[:128])[0, 1]), flush=True)
    assert reload_agree >= 0.98, "reloaded adapter disagrees with in-memory model"

    m2.save_pretrained_merged(str(out / "merged_16bit"), t2, save_method="merged_16bit")

    manifest = {
        "prompt_version": PROMPT_VERSION, "args": vars(a), "label_token_ids": ids01,
        "trainable_params": n_train, "total_params": n_all, "lora_B_abs_sum_after_training": b_abs,
        "adapter_reload_max_abs_dz": reload_delta, "adapter_reload_prediction_agreement": reload_agree,
        "train_metrics": train_out.metrics,
        "peak_vram_gb": round(peak_gb, 2), "duration_s": round(time.time() - t0, 1),
        "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
        "packages": {p: im.version(p) for p in ("unsloth", "unsloth_zoo", "transformers", "trl", "peft",
                                                "bitsandbytes", "torch", "accelerate")},
        "data_sha256": {s: sha256(Path(a.data) / f"{s}.csv") for s in ("train", "dev")},
        "adapter_sha256": {f.name: sha256(f) for f in adapter_dir.glob("*.safetensors")},
        "results_dev": results["dev"],
        "note": "smoke run: pipeline check only, not a result" if a.smoke else "dev results; test untouched",
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
