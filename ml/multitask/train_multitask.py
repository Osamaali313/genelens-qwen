"""Unsloth bf16-LoRA multi-task fine-tune of Qwen3-4B-Base (GeneLens-Multi). Runs on a Colab GPU.

Reads ONLY the mixture dir (train.csv, dev_monitor.csv); the frozen TEST splits are never read here (they are not
even uploaded; see eval_multitask.py for the gated test scoring).

    python ml/multitask/train_multitask.py --data /content/mix --out /content/multi_run1 --epochs 2
    python ml/multitask/train_multitask.py ... --resume        # continue from the latest checkpoint after a VM death
    python ml/multitask/train_multitask.py ... --smoke         # tiny pipeline check, not a result

Single answer-token loss (prompt masked): the label digit 0/1/2 right after "Label:".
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mt_metrics import task_metrics  # noqa: E402
from mt_scoring import predict, score_rows  # noqa: E402
from prompts_multi import PROMPT_VERSION, build_prompt, get_task, label_token_ids, task_ids  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3-4B-Base")
    ap.add_argument("--data", required=True, help="mixture dir: train.csv, dev_monitor.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--save_steps", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no_merge", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--sampler", choices=["group", "bucket"], default="group",
                    help="group = HF length-grouped (sorted runs of one task family); "
                         "bucket = homogeneous-length micro-batches in globally random order")
    return ap.parse_args()


class BucketShuffleSampler(torch.utils.data.Sampler):
    """Micro-batches are homogeneous in token length (cheap padding) but their ORDER is globally random, so
    consecutive optimizer steps see different task families (HF's length grouping emits long runs of one family)."""

    def __init__(self, lengths, batch_size, seed, bucket_width=16):
        self.lengths = np.asarray(lengths)
        self.bs, self.seed, self.bw, self.epoch = batch_size, seed, bucket_width, 0

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        order = rng.permutation(len(self.lengths))
        order = order[np.argsort(self.lengths[order] // self.bw, kind="stable")]
        batches = [order[i:i + self.bs] for i in range(0, len(order), self.bs)]
        rng.shuffle(batches)
        return iter(int(i) for b in batches for i in b)


class MultiDataset(torch.utils.data.Dataset):
    """Prompt tokens (loss masked) + one answer digit (supervised). Raises instead of truncating."""

    def __init__(self, df, tok, max_len):
        self.rows = []
        for r in df.itertuples(index=False):
            p = tok(build_prompt(r.task, r.sequence), add_special_tokens=False).input_ids
            ans = label_token_ids(r.task)[int(r.label)]
            if len(p) + 1 > max_len:
                raise ValueError(f"{r.task}: prompt of {len(p)} tokens exceeds max_len={max_len}; no silent truncation")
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
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def latest_checkpoint(d: Path):
    cks = sorted((p for p in d.glob("checkpoint-*") if (p / "trainer_state.json").exists()),
                 key=lambda p: int(p.name.split("-")[1]))
    return str(cks[-1]) if cks else None


def main():
    a = parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    t0 = time.time()
    data = Path(a.data)
    assert not list(data.rglob("test*")), "test files must not be present in the training data dir"

    train = pd.read_csv(data / "train.csv")
    monitor = pd.read_csv(data / "dev_monitor.csv")
    if a.smoke:
        train = pd.concat([g.sample(n=min(len(g), 60), random_state=a.seed) for _, g in train.groupby("task")])
        monitor = pd.concat([g.sample(n=min(len(g), 10), random_state=a.seed) for _, g in monitor.groupby("task")])
        train, monitor = train.reset_index(drop=True), monitor.reset_index(drop=True)
        a.max_steps = 30 if a.max_steps < 0 else a.max_steps
    known = set(task_ids())
    assert set(train.task) <= known and set(monitor.task) <= known

    model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length=a.max_len, dtype=None, load_in_4bit=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    for k, v in {"0": 15, "1": 16, "2": 17}.items():  # the registry's digit ids must equal this tokenizer's
        assert tok.encode(k, add_special_tokens=False) == [v], f"digit {k} tokenizes differently from tasks.json"
    model = FastLanguageModel.get_peft_model(
        model, r=a.rank, lora_alpha=a.alpha, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=a.seed)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable params {n_train:,} / {n_all:,} ({100 * n_train / n_all:.3f}%)", flush=True)

    train_ds = MultiDataset(train, tok, a.max_len)
    mon_ds = MultiDataset(monitor, tok, a.max_len)
    lens = np.array([len(r[0]) for r in train_ds.rows])
    tok_stats = {t: {"rows": int((train.task == t).sum()),
                     "mean_tokens": float(lens[(train.task == t).values].mean()),
                     "max_tokens": int(lens[(train.task == t).values].max())} for t in sorted(set(train.task))}
    total_tokens = int(lens.sum())
    print("train rows", len(train_ds), "| total tokens/epoch", total_tokens, "| max len", int(lens.max()), flush=True)
    steps_per_epoch = max(1, len(train_ds) // (a.batch * a.grad_accum))
    total_steps = int(steps_per_epoch * a.epochs) if a.max_steps < 0 else a.max_steps
    print("steps/epoch", steps_per_epoch, "total steps", total_steps, flush=True)

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"), per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=32, gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr,
        lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.01, optim="adamw_8bit",
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=20, eval_strategy="steps", eval_steps=a.save_steps if not a.smoke else 15,
        save_strategy="steps", save_steps=a.save_steps if not a.smoke else 15, save_total_limit=3,
        load_best_model_at_end=False,  # final model = last step (pre-registered; no dev-based selection)
        group_by_length=(a.sampler == "group"), report_to="none", remove_unused_columns=False, seed=a.seed,
        data_seed=a.seed, dataloader_num_workers=2)

    class MixedTrainer(Trainer):
        def _get_train_sampler(self, *args_, **kwargs_):
            if a.sampler == "bucket":
                return BucketShuffleSampler(lens, a.batch, a.seed)
            return super()._get_train_sampler(*args_, **kwargs_)

    trainer = MixedTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=mon_ds,
                           data_collator=make_collate(tok.pad_token_id))
    resume_ck = latest_checkpoint(out / "checkpoints") if a.resume else None
    print("resume from:", resume_ck, flush=True)
    torch.cuda.reset_peak_memory_stats()
    train_out = trainer.train(resume_from_checkpoint=resume_ck)
    peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3
    print("train metrics:", train_out.metrics, "| peak VRAM GB", round(peak_gb, 2), flush=True)

    # correctness gate: LoRA B matrices start at zero, so any non-zero proves the weights moved
    b_abs = sum(p.detach().float().abs().sum().item() for n, p in model.named_parameters() if "lora_B" in n)
    assert b_abs > 0, "LoRA weights did not change"
    adapter_dir = out / "adapter"
    model.save_pretrained(str(adapter_dir)); tok.save_pretrained(str(adapter_dir))

    # correctness gate: reload the saved adapter and compare predictions on a fixed mixed sample
    chk = pd.concat([g.head(6) for _, g in monitor.groupby("task")]).reset_index(drop=True)
    z1 = score_rows(model, tok, list(chk.task), list(chk.sequence), bs=32)
    del model, trainer
    torch.cuda.empty_cache()
    m2, t2 = FastLanguageModel.from_pretrained(str(adapter_dir), max_seq_length=a.max_len, dtype=None, load_in_4bit=False)
    z2 = score_rows(m2, t2, list(chk.task), list(chk.sequence), bs=32)
    ncs = [get_task(t)["n_classes"] for t in chk.task]
    agree = float(np.mean([predict(z1[i:i + 1], n)[0] == predict(z2[i:i + 1], n)[0] for i, n in enumerate(ncs)]))
    max_dz = float(np.nanmax(np.abs(z1 - z2)))
    print("adapter reload: prediction agreement", agree, "| max |dlogit|", max_dz, flush=True)
    assert agree >= 0.98, "reloaded adapter disagrees with in-memory model"

    # monitor-set metrics per task (full per-task dev scoring is eval_multitask.py)
    zm = score_rows(m2, t2, list(monitor.task), list(monitor.sequence), bs=32)
    mon = {}
    for t in sorted(set(monitor.task)):
        mk = (monitor.task == t).values
        nc = get_task(t)["n_classes"]
        mon[t] = task_metrics(monitor.label[mk], predict(zm[mk], nc), nc)
    if not a.no_merge and not a.smoke:
        m2.save_pretrained_merged(str(out / "merged_16bit"), t2, save_method="merged_16bit")

    manifest = {
        "prompt_version": PROMPT_VERSION, "args": vars(a), "trainable_params": n_train, "total_params": n_all,
        "lora_B_abs_sum_after_training": b_abs, "adapter_reload_prediction_agreement": agree,
        "adapter_reload_max_abs_dlogit": max_dz, "train_metrics": train_out.metrics,
        "train_rows": int(len(train_ds)), "total_tokens_per_epoch": total_tokens, "total_steps": total_steps,
        "resumed_from": resume_ck, "token_stats_per_task": tok_stats, "max_prompt_tokens": int(lens.max()),
        "peak_vram_gb": round(peak_gb, 2), "duration_s_this_invocation": round(time.time() - t0, 1),
        "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
        "packages": {p: im.version(p) for p in ("unsloth", "unsloth_zoo", "transformers", "trl", "peft",
                                                "bitsandbytes", "torch", "accelerate")},
        "data_sha256": {f: sha256(data / f) for f in ("train.csv", "dev_monitor.csv")},
        "adapter_sha256": {f.name: sha256(f) for f in adapter_dir.glob("*.safetensors")},
        "monitor_dev_metrics": mon,
        "note": "smoke run: pipeline check only, not a result" if a.smoke else "monitor-dev only; test untouched",
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
