"""Score the three public windows with the shipped recommended GGUF (spaced format) through llama-server,
using the exact request shape the desktop app uses. Writes tuned_out.json."""
import json
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"
sys.path.insert(0, str(ROOT / "ml"))
from genelens.prompts import PROMPT_VERSION_SPACED, build_prompt  # noqa: E402

SEQS = json.load(open(str(OUT / "windows.json")))
GGUF = ROOT / "models/gguf_v2/genelens-qwen3-4b-promoter-v2-spaced-Q5_K_M.gguf"
SERVER = ROOT / "desktop/resources/llama/win32-x64/llama-server.exe"
PORT = 8099

proc = subprocess.Popen([str(SERVER), "-m", str(GGUF), "--host", "127.0.0.1", "--port", str(PORT), "-c", "2048", "-np", "1",
                         "-cram", "0", "--no-webui", "-t", "6", "-ngl", "0"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    base = f"http://127.0.0.1:{PORT}"
    for _ in range(180):
        try:
            if requests.get(base + "/health", timeout=2).status_code == 200:
                break
        except Exception:
            pass
        time.sleep(2)
    out = []
    for w in SEQS:
        prompt = build_prompt(w["seq"], PROMPT_VERSION_SPACED)
        body = {"prompt": prompt, "n_predict": 1, "cache_prompt": False, "temperature": 1.0, "samplers": ["temperature"],
                "logit_bias": [[15, 100], [16, 100]], "n_probs": 2, "post_sampling_probs": True}
        t0 = time.time()
        r = requests.post(base + "/completion", json=body, timeout=900).json()
        dt = time.time() - t0
        top = {t["id"]: t["prob"] for t in r["completion_probabilities"][0]["top_probs"]}
        p0, p1 = top.get(15, 0.0), top.get(16, 0.0)
        out.append({"name": w["name"], "prompt": prompt, "text": r["content"], "p1": p1 / (p0 + p1), "seconds": round(dt, 1)})
        print(w["name"], "text=", repr(r["content"]), "p1=", round(p1 / (p0 + p1), 4), "sec", round(dt, 1), flush=True)
    json.dump(out, open(str(OUT / "tuned_out.json"), "w"), indent=1)
finally:
    proc.terminate()
