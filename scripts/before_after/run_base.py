"""Run the BASE Qwen3-4B-Base (no adapter) on the same three prompts, offline, CPU bf16.
Reports (a) what the base model writes after "Label:" with plain greedy decoding, and (b) the same constrained
0/1 readout the tuned model uses (softmax over the logits of tokens "0" and "1"). Writes base_out.json."""
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"
sys.path.insert(0, str(ROOT / "ml"))
from genelens.prompts import PROMPT_VERSION_SPACED, build_prompt  # noqa: E402

SEQS = json.load(open(str(OUT / "windows.json")))
NAME = "Qwen/Qwen3-4B-Base"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
model.eval()
id0 = tok.encode("0", add_special_tokens=False)
id1 = tok.encode("1", add_special_tokens=False)
assert id0 == [15] and id1 == [16], (id0, id1)

out = []
for w in SEQS:
    prompt = build_prompt(w["seq"], PROMPT_VERSION_SPACED)
    enc = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits[0, -1].float()
        two = torch.softmax(logits[[15, 16]], dim=0)
        gen = model.generate(**enc, max_new_tokens=24, do_sample=False)
    text = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    out.append({"name": w["name"], "free_text": text, "p1": float(two[1])})
    print(w["name"], "| free text:", repr(text), "| p1:", round(float(two[1]), 4), flush=True)
json.dump(out, open(str(OUT / "base_out.json"), "w"), indent=1)
