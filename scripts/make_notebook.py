"""Generate notebooks/GeneLens_Complete_Unsloth_Training.ipynb (valid nbformat 4 JSON).

The notebook drives the SAME scripts that were run on Colab through the Colab CLI
(ml/training/train_sft.py, ml/evaluation/score_split.py, scripts/colab/*.py), so the notebook and the
recorded runs cannot diverge.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "id": f"cell-{len(cells):02d}", "metadata": {},
                  "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "id": f"cell-{len(cells):02d}", "metadata": {}, "execution_count": None,
                  "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# GeneLens-Qwen | Unsloth bf16-LoRA fine-tune of Qwen3-4B-Base for DNA core-promoter classification

Task: binary core-promoter classification of 70 bp windows, GUE `prom_core_all` (original train/dev/test).
Research use only; not a medical diagnostic. **No result is claimed in this notebook**: every number
comes from cells you run, and the frozen test split is scored once, behind a gate.

**Runtime**: choose **Runtime > Change runtime type > A100 GPU** (best; bf16, 40 GB) or **L4** (fallback, 22 GB;
what the recorded run used when no A100 was available). T4 has no bf16 and is only suitable for the smoke preset.
""")
code("""
import subprocess, torch
print(torch.__version__, torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30,1), "GB")
assert torch.cuda.is_available(), "enable a GPU runtime"
major_minor = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
assert major_minor < (2, 15), "torch >= 2.15 is outside Unsloth's declared range"
HAS_BF16 = torch.cuda.is_bf16_supported()
print("bf16 supported:", HAS_BF16)
""")
md("## 1. Install pinned dependencies (Unsloth's maintained Qwen3 recipe)")
code("""
%%capture
!pip install sentencepiece protobuf "datasets==4.3.0" "huggingface_hub>=0.34.0" hf_transfer scikit-learn scipy
!pip install --no-deps unsloth_zoo bitsandbytes accelerate peft trl triton unsloth
!unsloth install-kernels
!pip install --no-deps --upgrade "torchao>=0.16.0"
!pip install transformers==4.57.6
!pip install --no-deps trl==0.22.2
""")
md("""
## 2. Get the project code
Either upload `genelens_bundle.tgz` (made by `scripts/colab/run_on_colab.sh up`, contains `ml/`, `scripts/`)
or clone your public repository: set `REPO_URL`.
""")
code("""
import os, subprocess
REPO_URL = ""  # e.g. "https://github.com/<you>/genelens-qwen"
if REPO_URL:
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "/content/genelens"], check=True)
else:
    from google.colab import files
    up = files.upload()  # choose genelens_bundle.tgz
    os.makedirs("/content/genelens", exist_ok=True)
    subprocess.run(["tar", "xzf", list(up)[0], "-C", "/content/genelens"], check=True)
%cd /content/genelens
""")
md("## 3. Download the real GUE data, audit leakage, freeze splits, run non-LLM baselines")
code("""
!pip -q install huggingface_hub pandas scikit-learn
!python scripts/download_dataset.py --subset prom_core_all
!python scripts/audit_dataset.py | tail -40
!python ml/evaluation/run_baselines.py --reps 300
""")
md("""
## 4. Fine-tune (train + dev only; the test split is never read here)

Presets: A100 40GB / L4 22GB use the same recipe (bf16 LoRA r=32, lr 2e-4, 2 epochs, batch 32, peak about 9 GB VRAM
measured on L4). `SMOKE=True` runs 30 steps on 2,000 rows to check the pipeline only.
""")
code("""
SMOKE = True   # set False for the real run
args = "--out /content/run1 --epochs 2 --lr 2e-4 --rank 32 --alpha 32 --batch 32"
if SMOKE:
    args = "--out /content/smoke --smoke"
if not HAS_BF16:
    args += " --load_4bit"  # T4 fallback: 4-bit QLoRA, smoke/diagnostics only
!python ml/training/train_sft.py {args}
""")
md("""
## 5. Read the dev results
`run_manifest.json` records package versions, GPU, peak VRAM, data hashes, adapter hash, the LoRA weight-change
check and the adapter-reload agreement check.
""")
code("""
import json
run = "/content/smoke" if SMOKE else "/content/run1"
m = json.load(open(f"{run}/run_manifest.json"))
print({k: m[k] for k in ("gpu", "peak_vram_gb", "duration_s", "trainable_params", "adapter_reload_prediction_agreement", "note")})
print(json.dumps({k: {x: round(v, 4) for x, v in d.items() if isinstance(v, float)} for k, d in m["results_dev"].items()}, indent=1))
""")
md("""
## 6. Frozen test: run ONCE, after the protocol is fixed
`--final` is required and every access is appended to `test_access_log.jsonl`; a repeated name is refused.
Score the base model and the tuned model with the same prompt and code.
""")
code("""
RUN_FINAL_TEST = False   # flip to True once, and only after you stopped changing anything
if RUN_FINAL_TEST:
    !python ml/evaluation/score_split.py --model unsloth/Qwen3-4B-Base --split test --final --name base_test --out /content/eval
    !python ml/evaluation/score_split.py --model /content/run1/adapter --split test --final --name tuned_test --out /content/eval
else:
    print("FINAL TEST LOCKED")
""")
md("""
## 7. GGUF export + quantization parity (llama.cpp v1.0.0 = b12359, the version the desktop app ships)
Merged 16-bit weights -> F16 GGUF -> Q8_0 / Q6_K / Q5_K_M / Q4_K_M. Then score dev with each file through
`llama-server` using the exact API the app uses, and compare with the HF scores. This needs a CUDA llama.cpp
build (about 15-25 minutes) and a High-RAM runtime.
""")
code("""
!python scripts/colab/build_llamacpp.py
!python scripts/colab/convert_quantize.py /content/run1/merged_16bit /content/gguf
""")
code("""
import json
man = json.load(open("/content/gguf/gguf_manifest.json"))
for q, f in man["files"].items():
    !python ml/evaluation/score_gguf.py --gguf {f["path"]} --split dev --name gguf_{q}_dev --out /content/eval --server /content/llama.cpp/build/bin/llama-server --n 1000 --compare /content/run1/dev_predictions_tuned.csv
""")
md("""
## 8. Keep your outputs
Colab storage is ephemeral: copy the adapter, the manifests and the GGUF files to Google Drive or download them.
Publish the adapter and GGUF on Hugging Face (see `docs/COMPETITION_SUBMISSION.md`). The GUE data is **not** redistributed.
""")
code("""
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/GeneLens && cp -r {run}/adapter {run}/run_manifest.json /content/drive/MyDrive/GeneLens/
""")

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
                   "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}}
out = ROOT / "notebooks" / "GeneLens_Complete_Unsloth_Training.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out, len(cells), "cells")
