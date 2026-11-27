"""Runs ON the Colab VM (via `colab exec -f`). Unpacks the bundle and installs pinned deps.

Pins follow Unsloth's maintained Qwen3 Colab notebooks (Recipe A in research/MODEL_SELECTION.md).
"""
import os
import subprocess
import sys
import tarfile

BUNDLE = "/content/genelens_bundle.tgz"
DEST = "/content/genelens"


def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-6:]
    print("\n".join(tail), flush=True)
    if r.returncode != 0:
        raise SystemExit(f"FAILED ({r.returncode}): {cmd}")


os.makedirs(DEST, exist_ok=True)
with tarfile.open(BUNDLE) as t:
    t.extractall(DEST)
print("bundle unpacked:", sorted(os.listdir(DEST)))

import torch  # noqa: E402

print("preinstalled torch", torch.__version__, "cuda", torch.version.cuda,
      "gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
major_minor = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
if major_minor >= (2, 15):
    raise SystemExit("torch >= 2.15 is outside Unsloth's declared range; pin torch before continuing")

sh('pip install -q sentencepiece protobuf "datasets==4.3.0" "huggingface_hub>=0.34.0" hf_transfer scikit-learn scipy')
sh("pip install -q --no-deps unsloth_zoo bitsandbytes accelerate peft trl triton unsloth")
sh("unsloth install-kernels")
sh('pip install -q --no-deps --upgrade "torchao>=0.16.0"')
sh("pip install -q transformers==4.57.6")
sh("pip install -q --no-deps trl==0.22.2")
sh("pip freeze > /content/requirements-colab-freeze.txt")
print("BOOTSTRAP OK", flush=True)
