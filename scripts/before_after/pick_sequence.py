"""Pick a public, non-GUE example for the before/after demo.

Fetch GRCh38 sequence from Ensembl REST for the 70 bp window around the annotated transcription start site
(-34..+35 on the gene strand) of a few well-known genes, plus one negative window from the same gene's body
(an intron far from any TSS). Keep only candidates that share NO 24-mer (either strand) with any row of the
GUE-derived train/dev/test files, so the example really is held out.
"""
import csv
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"
GENES = sys.argv[1].split(",")
K = 24


def get(url):
    req = urllib.request.Request(url, headers={"Content-Type": "application/json", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def revcomp(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def kmers(s):
    return {s[i:i + K] for i in range(len(s) - K + 1)}


def load_all():
    allk = set()
    for sp in ("train", "dev", "test"):
        with open(ROOT / "data" / "clean" / f"{sp}.csv", newline="") as f:
            for row in csv.DictReader(f):
                s = row["sequence"].upper()
                allk |= kmers(s)
                allk |= kmers(revcomp(s))
    return allk


def region(chrom, a, b, strand):
    d = get(f"https://rest.ensembl.org/sequence/region/human/{chrom}:{a}..{b}:{strand}?coord_system_version=GRCh38")
    return d["seq"].upper()


def main():
    train_k = load_all()
    out = []
    for g in GENES:
        info = get(f"https://rest.ensembl.org/lookup/symbol/homo_sapiens/{g}")
        chrom, strand = info["seq_region_name"], info["strand"]
        # canonical transcript TSS
        tx = get(f"https://rest.ensembl.org/lookup/id/{info['canonical_transcript'].split('.')[0]}")
        tss = tx["start"] if strand == 1 else tx["end"]
        if strand == 1:
            a, b = tss - 34, tss + 35
        else:
            a, b = tss - 35, tss + 34
        pos = region(chrom, a, b, strand)
        # negative: window 3 kb inside the gene body from the TSS, on the gene strand
        if strand == 1:
            na, nb = tss + 3000, tss + 3069
        else:
            na, nb = tss - 3069, tss - 3000
        neg = region(chrom, na, nb, strand)
        for tag, seq, loc in (("tss", pos, f"{chrom}:{a}-{b}({strand})"), ("body", neg, f"{chrom}:{na}-{nb}({strand})")):
            overlap = len(kmers(seq) & train_k)
            out.append({"gene": g, "kind": tag, "loc": loc, "seq": seq, "len": len(seq), "shared_24mers": overlap,
                        "has_N": "N" in seq})
    for o in out:
        print(json.dumps(o))
    json.dump(out, open(str(OUT / "candidates.json"), "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
