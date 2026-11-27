# Before and after on public, non-GUE sequence

This is a small, concrete illustration. **It is not a benchmark.** The benchmark is the 5,920-window frozen test split in the
README. Three windows cannot establish anything about accuracy; they exist so a reader can see the two models side by side on
sequence neither has ever seen.

## How the windows were chosen

1. `scripts/before_after/pick_sequence.py` fetches GRCh38 sequence from the Ensembl REST service for the annotated canonical
   transcription start site (TSS) of a list of well-known genes: the 70 bp window from -34 to +35 on the gene strand, plus a
   70 bp window 3 kb inside the same gene.
2. Every window is checked against all 24-mers (both strands) of the GUE train, dev and test files used for training and
   evaluation. Windows of the genes ACTB, GAPDH, MYC, HBB, TP53, BRCA2, CFTR, APOE, INS and many others share 42 to 46 of their
   47 24-mers with GUE: those promoters are in the benchmark and so **cannot** serve as a held-out example.
3. Two genes had promoter windows sharing **zero** 24-mers: FOXP2 and SOX2. The choice of what to show was fixed before any model
   was run: the FOXP2 promoter and FOXP2 intron pair, plus the SOX2 promoter. No window was dropped after seeing a result.
   (SOX2 is a single-exon gene, so it has no usable intronic negative.)

| Window | Location (GRCh38) | Shared 24-mers with GUE | Truth by construction |
|---|---|---|---|
| FOXP2 promoter | chr7:114414781-114414850 (+) | 0 | promoter (annotated TSS window) |
| FOXP2 intron | chr7:114417815-114417884 (+) | 0 | not a promoter (3 kb into the gene) |
| SOX2 promoter | chr3:181711891-181711960 (+) | 0 | promoter (annotated TSS window) |

"Truth" here is annotation-based, not experimental. An intron can host an alternative promoter, and an annotated TSS window is
not guaranteed to match the way the benchmark defined its positives.

## The prompt

Identical for both models (spaced input format, the recommended recipe); only the sequence changes:

```
Task: classify a 70 bp human DNA sequence. 1 = core promoter, 0 = not a core promoter.
Research use only; not a medical diagnosis.
Sequence: T G T C C T A A T A A G G G A A G C A A G A A G T G T A T T T A T C A C A G A C A T G A A A G C T A A C C G A G G A C T T G A G A G A C T C
Label:
```

## Outputs (measured)

* **Base:** `Qwen/Qwen3-4B-Base`, bf16 on CPU, no adapter, offline. Two readouts: plain greedy generation (24 tokens), and the same
  constrained readout the tuned model uses (softmax over the logits of tokens `0` and `1`).
* **Tuned:** the shipped Q5_K_M GGUF of the spaced model through `llama-server` with the request the desktop app sends.

| Window | Base: plain generation | Base: P("1") | Tuned: answer | Tuned: P("1") | Tuned correct? |
|---|---|---|---|---|---|
| FOXP2 promoter | `0` then it repeats the template (`Sequence: T G T C C ...`) | 0.4073 | `1` | 0.6433 | yes |
| FOXP2 intron | `0` then it repeats the template (`Sequence: T T T A G ...`) | 0.3486 | `0` | 0.0760 | yes |
| SOX2 promoter | `0` | 0.4073 | `0` | 0.2665 | **no** |

Reading it honestly:

* The base model's constrained score sits between 0.35 and 0.41 for every window: it has no usable signal for this task. (The
  FOXP2 and SOX2 promoter values are identical to four digits; the base model ran in bf16 on CPU, which quantises logits, so ties
  are possible.) In plain generation it is not answering the question, it is continuing a pattern.
* The tuned model separates the promoter from the intron in the FOXP2 pair and **misses the SOX2 promoter**. Two of three
  correct is consistent with the benchmark accuracy (0.857) but proves nothing on its own.
* The base model's "right" answer on the intron is a coin-flip default, not skill: it also says `0` for both promoters.

## A negative result: scanning two real gene loci

We also tiled two real 2,100 bp gene regions (GRCh38, annotated canonical TSS at position 1,001, 59 windows at stride 35, exactly as
the app's Scan view does) and scored every window with the shipped spaced Q5_K_M model, threshold 0.5. The SOX2 region shares no
24-mer with GUE; the FOXP2 region shares 95 of its 2,077 24-mers (4.6%) with GUE, away from the TSS window. Both loci are reported;
neither was dropped.

| Locus | Windows scoring 0.5 or more | Windows over the annotated TSS | Strongest window |
|---|---|---|---|
| FOXP2 | 38 of 59 (64%), 6 called regions | 0.60 and 0.59 (no peak at the TSS) | 0.999 at 1,051 to 1,120, after the TSS |
| SOX2 | 28 of 59 (47%), 9 called regions | **0.05 and 0.06 (a miss)** | 0.986 at 1,331 to 1,400, far from the TSS |

**What this means:** the model was trained and tested on balanced 70 bp windows (50% promoters). On a real locus, where almost
every window is not a core promoter, it fires on a large share of windows and its score does not single out the annotated start
site. This is the "false positives at genome-scale base rates" limitation, measured on two loci. It is why the Scan view labels
calls as candidates, and why precision on realistic data is listed as unmeasured and as roadmap work (a genomic negative set and a
calibrated model). Two loci are an illustration, not an evaluation. Raw per-window scores: `scripts/before_after/out/loci_scan.json`.

## Reproduce

```bash
python scripts/before_after/pick_sequence.py "FOXP2,SOX2"   # needs data/clean/*.csv rebuilt locally (GUE is not redistributed)
python scripts/before_after/run_tuned.py                    # needs the Q5_K_M GGUF and the app's llama-server
python scripts/before_after/run_base.py                     # downloads Qwen/Qwen3-4B-Base once (about 8 GB); CPU is enough
```

Raw outputs of the run described here are in `scripts/before_after/out/`.
