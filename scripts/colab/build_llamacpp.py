"""Runs ON the Colab VM: build llama.cpp (pinned tag) with CUDA for GGUF conversion + eval.

Pinned to the milestone tag v1.0.0 (commit b1b770d), the release bundled by node-llama-cpp 3.22.4.
Low priority (nice) so a concurrent training job is not starved.
"""
import os
import subprocess

TAG = "v1.0.0"
DEST = "/content/llama.cpp"


def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    print("\n".join((r.stdout + r.stderr).strip().splitlines()[-5:]), flush=True)
    if r.returncode != 0:
        raise SystemExit(f"FAILED ({r.returncode}): {cmd}")


if not os.path.isdir(DEST):
    sh(f"git clone --depth 1 --branch {TAG} https://github.com/ggml-org/llama.cpp {DEST}")
sh(f"cd {DEST} && git rev-parse HEAD")
sh("pip install -q --no-deps gguf")
# A shallow clone has no tag history, so CMake would derive build number 1 and fetch a stale UI bundle.
# Pin the build number to the release this tag corresponds to (b12359) and start from a clean build dir.
import shutil
shutil.rmtree(f"{DEST}/build", ignore_errors=True)
os.environ["HF_UI_VERSION"] = "b12359"
sh(f"cd {DEST} && nice -n 19 cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 "
   "-DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_NUMBER=12359 -DLLAMA_BUILD_COMMIT=b1b770d90")
sh(f"cd {DEST} && nice -n 19 cmake --build build --config Release -j 4 "
   "--target llama-server llama-quantize")
sh(f"ls -la {DEST}/build/bin | head -20")
print("LLAMACPP BUILD OK", flush=True)
