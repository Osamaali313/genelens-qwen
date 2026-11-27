"""Scan two real human gene loci (public GRCh38, outside GUE) the way the app's Scan view does.

For FOXP2 and SOX2: fetch 2,100 bp from Ensembl REST (-1000..+1099 around the annotated canonical TSS, gene strand), check
the locus against all 24-mers of the GUE train/dev/test files, tile it into 70 bp windows at stride 35 (59 windows, last window
right-aligned, exactly shared/scan tiling), score each window with the shipped spaced Q5_K_M GGUF through llama-server with the
app's request shape, and call regions at threshold 0.5 (merge overlapping windows, minimum width 70).
Outputs (in scripts/before_after/out/): *_locus_2100bp.fasta and loci_scan.json. Nothing here is a benchmark.
"""
import csv
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"
sys.path.insert(0, str(ROOT / "ml"))
from genelens.prompts import PROMPT_VERSION_SPACED, build_prompt  # noqa: E402

GENES = ["FOXP2", "SOX2"]
UP, DOWN, WIN, STRIDE, THRESH, K = 1000, 1099, 70, 35, 0.5, 24
GGUF = ROOT / "models/gguf_v2/genelens-qwen3-4b-promoter-v2-spaced-Q5_K_M.gguf"
SERVER = ROOT / "desktop/resources/llama/win32-x64/llama-server.exe"
PORT = 8098


def get(url):
    req = urllib.request.Request(url, headers={"Content-Type": "application/json", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def revcomp(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def kmers(s):
    return {s[i:i + K] for i in range(len(s) - K + 1)}


def gue_kmers():
    allk = set()
    for sp in ("train", "dev", "test"):
        with open(ROOT / "data" / "clean" / f"{sp}.csv", newline="") as f:
            for row in csv.DictReader(f):
                s = row["sequence"].upper()
                allk |= kmers(s) | kmers(revcomp(s))
    return allk


def tile(n):
    count = math.ceil((n - WIN) / STRIDE) + 1
    starts = [i * STRIDE for i in range(count)]
    starts[-1] = n - WIN  # last window right-aligned
    return starts


def regions(starts, p1):
    runs, cur = [], None
    for s, p in zip(starts, p1):
        if p >= THRESH:
            if cur and s <= cur["end"]:
                cur["end"] = max(cur["end"], s + WIN); cur["max"] = max(cur["max"], p); cur["n"] += 1
            else:
                cur = {"start": s, "end": s + WIN, "max": p, "n": 1}; runs.append(cur)
    return [r for r in runs if r["end"] - r["start"] >= WIN]


def main():
    OUT.mkdir(exist_ok=True)
    guek = gue_kmers()
    loci = []
    for g in GENES:
        info = get(f"https://rest.ensembl.org/lookup/symbol/homo_sapiens/{g}")
        assert info["strand"] == 1, "script assumes + strand genes"
        tx = get(f"https://rest.ensembl.org/lookup/id/{info['canonical_transcript'].split('.')[0]}")
        tss = tx["start"]
        a, b = tss - UP, tss + DOWN
        chrom = info["seq_region_name"]
        seq = get(f"https://rest.ensembl.org/sequence/region/human/{chrom}:{a}..{b}:1?coord_system_version=GRCh38")["seq"].upper()
        assert len(seq) == UP + DOWN + 1 == 2100 and set(seq) <= set("ACGT"), (g, len(seq))
        (OUT / f"{g.lower()}_locus_2100bp.fasta").write_text(f">{g}_GRCh38_chr{chrom}:{a}-{b}_plus TSS_at_position_{UP + 1}\n{seq}\n")
        loci.append({"gene": g, "chrom": chrom, "start": a, "end": b, "tss_pos_1based": UP + 1, "seq": seq,
                     "shared_24mers_with_gue": len(kmers(seq) & guek), "n24": len(kmers(seq))})
        print(g, chrom, a, b, "shared 24-mers with GUE:", loci[-1]["shared_24mers_with_gue"], "of", loci[-1]["n24"], flush=True)

    proc = subprocess.Popen([str(SERVER), "-m", str(GGUF), "--host", "127.0.0.1", "--port", str(PORT), "-c", "2048", "-np", "1",
                             "-cram", "0", "--no-webui", "-t", "6", "-ngl", "0"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = f"http://127.0.0.1:{PORT}"
        for _ in range(180):
            try:
                if requests.get(base + "/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(2)
        for L in loci:
            starts = tile(len(L["seq"])); p1 = []
            t0 = time.time()
            for s in starts:
                body = {"prompt": build_prompt(L["seq"][s:s + WIN], PROMPT_VERSION_SPACED), "n_predict": 1, "cache_prompt": False,
                        "temperature": 1.0, "samplers": ["temperature"], "logit_bias": [[15, 100], [16, 100]], "n_probs": 2,
                        "post_sampling_probs": True}
                r = requests.post(base + "/completion", json=body, timeout=900).json()
                top = {t["id"]: t["prob"] for t in r["completion_probabilities"][0]["top_probs"]}
                p0, pp = top.get(15, 0.0), top.get(16, 0.0)
                p1.append(pp / (p0 + pp))
            L["window_starts"], L["p1"], L["regions"] = starts, p1, regions(starts, p1)
            L["seconds"] = round(time.time() - t0, 1)
            tss0 = L["tss_pos_1based"] - 1
            near = [p for s, p in zip(starts, p1) if s <= tss0 < s + WIN]
            print(L["gene"], "windows", len(starts), "| sec", L["seconds"], "| windows covering TSS:", [round(x, 3) for x in near],
                  "| regions >=0.5:", [(r["start"] + 1, r["end"], round(r["max"], 3)) for r in L["regions"]], flush=True)
    finally:
        proc.terminate()
    json.dump([{k: v for k, v in L.items() if k != "seq"} for L in loci], open(OUT / "loci_scan.json", "w"), indent=1)


if __name__ == "__main__":
    main()
