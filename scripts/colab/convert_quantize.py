"""Runs ON the Colab VM: merged 16-bit HF model -> F16 GGUF -> quantized GGUFs.

    python convert_quantize.py /content/run1/merged_16bit /content/gguf
"""
import hashlib
import json
import os
import subprocess
import sys

LCPP = "/content/llama.cpp"
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
QUANTS = os.environ.get("GL_QUANTS", "Q8_0,Q6_K,Q5_K_M,Q4_K_M").split(",")  # default unchanged; e.g. GL_QUANTS=Q5_K_M


def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    print("\n".join((r.stdout + r.stderr).strip().splitlines()[-4:]), flush=True)
    if r.returncode != 0:
        raise SystemExit(f"FAILED ({r.returncode}): {cmd}")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


f16 = f"{out}/genelens-qwen3-4b-promoter-F16.gguf"
sh(f"python {LCPP}/convert_hf_to_gguf.py {src} --outfile {f16} --outtype f16")
files = {"F16": f16}
for q in QUANTS:
    dst = f"{out}/genelens-qwen3-4b-promoter-{q}.gguf"
    sh(f"{LCPP}/build/bin/llama-quantize {f16} {dst} {q}")
    files[q] = dst
commit = subprocess.run(f"cd {LCPP} && git rev-parse HEAD", shell=True, capture_output=True, text=True).stdout.strip()
manifest = {"llama_cpp_tag": "v1.0.0", "llama_cpp_commit": commit, "source": src,
            "files": {k: {"path": v, "bytes": os.path.getsize(v), "sha256": sha(v)} for k, v in files.items()}}
with open(f"{out}/gguf_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)
print(json.dumps({k: v["bytes"] for k, v in manifest["files"].items()}, indent=2))
print("CONVERT OK", flush=True)
