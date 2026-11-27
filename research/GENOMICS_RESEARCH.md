# GENOMICS_RESEARCH.md - GUE `prom_core_all` (Workstream A)

Date of research: 2026-11-26. Scope: GUE core-promoter binary classification, for fine-tuning Qwen with a causal-LM label token.

## Evidence legend (read this first)

Every figure has a URL and one of these tags.

- **[DIRECT]** I computed it myself from files I downloaded in this session (hashes, counts, baselines). Scripts are described in section 8.
- **[PAGE]** Read from a fetched page. The fetch tool returns a model-generated extraction of the page, not raw text. Numbers were cross-checked across two or more fetches where noted, but they are not copied from a raw PDF (the PDF fetches returned binary). Re-verify against the PDF before quoting in a paper.
- **[SNIPPET]** Seen only in a web-search result summary. Treat as a lead, not a fact.
- **[NOT FOUND]** I looked and the primary source does not say.

No number below is from memory.

---

## 0. Bottom line for the project

1. The metric is **MCC (x100)** on the **official GUE split** (train 47,356 / dev 5,920 / test 5,920; 70 bp; ~50/50 balance). Reference scores: DNABERT-2 **69.37**, NT-2500M-multi **70.33**, DNABERT 3-mer **70.92**. The best figures I found from models on the standard split are ConvNova with human-only pretraining at **72.67** and VQDNA at **71.02** (copied into MergeDNA's table). Protocol: three seeds averaged, checkpoint chosen by lowest dev loss.
2. The HF mirror `leannmlindsey/GUE` is **byte-identical (SHA-256) to the original GUE zips for all three `prom_core_all` CSVs** [DIRECT]. The original is on Google Drive (two zips, section 2.4).
3. **Cheap baselines are already strong.** A GC-content threshold gets test MCC 0.41, and a logistic regression on 1-4-mer counts gets 0.57 [DIRECT]. Report both. A Qwen run below ~0.57 has learned little beyond composition.
4. **Leakage is real but modest.** There are 42 exact train/test duplicate sequences, and about 8% of test sequences share a 35 bp stretch with a train sequence. Most of those neighbours have the *opposite* label (section 3). Keep the official split for comparison and add a grouped split as a secondary result.
5. **No prior work fine-tuning Qwen or Llama as a causal LM on GUE was found.** The closest evidence is decoder-only DNA models (HybriDNA) fine-tuned with a last-token head: 66.5-69.0 on this task. A general LLM without DNA pretraining should be expected to land at or below that unless tokenisation is handled carefully (section 5).

---

## 1. Published reference results on `prom_core_all`

### 1.1 Original GUE protocol (DNABERT-2 paper)

Source: Zhou et al., DNABERT-2, ICLR 2024, arXiv 2306.15006. https://arxiv.org/html/2306.15006v2 and https://arxiv.org/html/2306.15006v1 [PAGE].

- Metric for core promoter detection: **MCC** (the dataset-size table lists `mcc` for this task) [PAGE].
- Split: the fixed official train/dev/test CSVs.
- Seeds: "We train each model using three different random seeds and report the average results." The result tables I saw show single averaged values without standard deviations [PAGE].
- Model selection: "save the model that yields the smallest loss on the validation set, and report its evaluation results on the test set" [PAGE].
- Fine-tuning (Appendix A.3) [PAGE]:
  - DNABERT and DNABERT-2: full fine-tuning, AdamW, lr 3e-5, batch 32, 50 warmup steps, weight decay 0.01.
  - Nucleotide Transformer: LoRA, lr 1e-4, rank 8, alpha 16, dropout 0.05.
- Repo README adds: evaluation every 200 steps, best checkpoint by dev loss, "to replicate paper results, keep the global batch size at 32", custom-data example uses 5 epochs and max length = 0.25 x nucleotide length for BPE [PAGE]. https://github.com/MAGICS-LAB/DNABERT_2
- The paper's training-length table gives 4 for core promoter "all". The caption says "training steps" but the row says "Epochs", so the unit is ambiguous [PAGE].

### 1.2 Results table (MCC x100, `prom_core_all`)

| Model | prom_core_all | notata | tata | Source / how obtained |
|---|---|---|---|---|
| DNABERT 3-mer | **70.92** | 69.82 | 78.15 | DNABERT-2 paper Table 6 [PAGE, 3 fetches agree] |
| DNABERT 4-mer | 69.00 | 70.04 | 74.25 | same |
| DNABERT 5-mer | 69.48 | 69.81 | 76.79 | same |
| DNABERT 6-mer | 68.90 | 70.47 | 76.06 | same |
| NT-500M-human | 63.45 | 64.82 | 71.34 | same (LoRA) |
| NT-500M-1000g | 66.70 | 67.17 | 73.52 | same |
| NT-2500M-1000g | 67.39 | 67.46 | 69.66 | same |
| NT-2500M-multi | **70.33** | 71.58 | 72.97 | same |
| DNABERT-2 (117M) | 69.37 | 68.04 | 74.17 | same (Table 6) |
| DNABERT-2 + further pretraining | 67.50 | 69.53 | 76.18 | same |
| HyenaDNA (as run by DNABERT-2 authors) | 36.95 | 35.38 | 72.87 | DNABERT-2 Table 9, App. A.5 [PAGE] |
| CNN baseline | 58.07 | 60.09 | 69.33 | same |
| DNABERT-2 without pretraining | 54.58 | 58.26 | 47.15 | same |

Caveats:

- DNABERT-2 "all" appears as 69.37 in Table 6 and 69.47 in Table 9 of the same paper [PAGE]. Cite 69.37.
- **HyenaDNA has two very different numbers.** The DNABERT-2 authors got 36.95 with the HF checkpoint. They note the HF checkpoint "does not achieve the same level of performance" as HyenaDNA's own paper on another task (EMP) and suggest the HF trainer may "not train the model properly" [PAGE]. A later re-run (HybriDNA, below) reports HyenaDNA-160k at 66.18. Do not put 36.95 in a headline table without this caveat.
- I found no GUE `prom_core_all` number in the HyenaDNA, Caduceus, GENA-LM or Evo 2 papers themselves. For Caduceus, MergeDNA's table has "-" for core promoter [PAGE]. Figures for these models come from third-party re-runs.

### 1.3 Newer models (third-party tables)

| Model | prom_core_all (MCC x100) | Source | Re-run or copied | Tag |
|---|---|---|---|---|
| DNABERT-2 | 69.97 (notata 69.62, tata 75.83) | HybriDNA Table 10, https://arxiv.org/html/2502.10807 | re-run (differs from 69.37) | [PAGE] |
| NT-2.5B-MS | 70.28 | same | re-run | [PAGE] |
| NT-500M-human | 63.36 | same | re-run | [PAGE] |
| Caduceus-Ph-131k | 64.09 | same | re-run | [PAGE] |
| HyenaDNA-160k | 66.18 | same | re-run | [PAGE] |
| HybriDNA-300M / 3B / 7B (decoder-only, last-token head) | 68.40 / 68.98 / 66.50 | same | re-run; seeds not reported | [PAGE] |
| MergeDNA | 70.78 | MergeDNA Table A3, https://arxiv.org/html/2511.14806 | baselines "taken from DNABERT-2 or the original papers" | [PAGE] |
| VQDNA | 71.02 | same table (original: https://arxiv.org/pdf/2405.10812, not fetched) | copied | [PAGE] |
| U-Net, nucleotide-level, 30 epochs | 71.04 (no pretraining 69.96) | https://arxiv.org/html/2606.30140v1 Tables 3 and 10 | single run, no seeds stated | [PAGE] |
| ConvNova | 68.87 (human-only pretraining 72.67; none 69.21) | same | single run | [PAGE] |
| DNABERT-2 without pretraining | 48.80 | same | | [PAGE] |

Observations that matter for the project:

- The spread among serious models is about 63-72 MCC. The task saturates near 70-72, and a 1 point difference is probably within seed noise. No paper I read reports a standard deviation.
- A small CNN/U-Net trained from scratch reaches ~70, so DNA pretraining is **not required** at 70 bp. This is mildly encouraging for a non-DNA-pretrained Qwen, provided tokenisation exposes single nucleotides.
- MergeDNA states that GUE uses "its official 70/15/15 train/valid/test split" [PAGE]. That does not match this dataset: the real split is 47,356 / 5,920 / 5,920, about 80/10/10 [DIRECT]. Do not copy that sentence.
- Third-party tables mix re-runs and copied values, so leaderboard aggregators ([SNIPPET] only, not used) are unreliable.
- Evo 2: I found **no** published GUE number (section 4.2).

---

## 2. Dataset facts

### 2.1 Sizes, length, balance

All [DIRECT], computed from `leannmlindsey/GUE/GUE/prom_core_all/{train,dev,test}.csv`.

| Split | Rows | Label 1 | Label 0 | Positive fraction | Length |
|---|---|---|---|---|---|
| train | 47,356 | 23,651 | 23,705 | 0.4994 | 70 bp (every row) |
| dev | 5,920 | 2,979 | 2,941 | 0.5032 | 70 bp |
| test | 5,920 | 2,968 | 2,952 | 0.5014 | 70 bp |

- Header is `sequence,label`. The alphabet is only A/C/G/T (no N, no lowercase).
- Matches the paper's size table (47,356 / 5,920 / 5,920) [PAGE] and the HF viewer's "59.2k" rows (https://huggingface.co/datasets/leannmlindsey/GUE, [PAGE]). The paper's Table 1 gives length 70 [PAGE]. The split is 80% / 10% / 10% [DIRECT, arithmetic].
- Mean GC in train: label 0 = 0.542, label 1 = 0.629; dev and test are almost identical [DIRECT].
- Dev and test are different files but share 8 exact sequences [DIRECT].

### 2.2 How labels were built

Only partial information is public.

- The paper says core promoter detection gives "a much shorter context window (center -34 +35 bp around TSS)" than proximal promoter detection, "the central region closest to the TSS and start codon" [PAGE, https://arxiv.org/html/2306.15006v2].
- The proximal promoter task is described as -249 to +50 bp around the TSS of TATA and non-TATA promoters "downloaded from Eukaryotic Promoter Database (EPDnew)", with negatives "equal-sized randomly selected sequences outside of promoter regions" [PAGE]. The paper never repeats this for the core task, so **EPD as the source of core positives is implied, not stated.**
- Negative construction for the core task: **[NOT FOUND]**. For the proximal task, the paper mentions TATA-motif-containing non-promoter sequences for the TATA set and "random substituted sequences" for non-TATA [PAGE]. `all` = TATA + non-TATA (47,356 = 4,904 + 42,452 and 5,920 = 613 + 5,307; sizes from the paper's table [PAGE], sums are my arithmetic).
- **Genome assembly for the core promoter data: [NOT FOUND].** The only assembly named in the paper is Ensembl GRCh38, for the splice-site dataset [PAGE]. The CSVs carry no coordinates, so assembly cannot be recovered from the files. Do not claim hg38 for this task without confirmation from the authors.
- Split procedure (random or by chromosome): **[NOT FOUND]**. Section 3 gives circumstantial evidence for a random sequence-level split.
- Positive count check [DIRECT arithmetic]: 23,651 + 2,979 + 2,968 = **29,598** positives. The EPDnew page lists "Homo sapiens 29598 promoters" [PAGE, https://epd.expasy.org/epd/EPDnew_database.php]. The exact match suggests (inference, not stated by the authors) that the positives are the full EPDnew human promoter set with one 70 bp window per promoter. The same page says TSS evidence comes from CAGE and oligocapping and does not name an assembly [PAGE].
- EPD has reached "end of its operational life"; the last EPDnew release is archived on Zenodo, DOI 10.5281/zenodo.10149385 [SNIPPET, https://www.expasy.org/archives/epd].

### 2.3 Licence and terms

- GUE data: **no explicit data licence found.**
  - HF mirror: licence field empty in the API response and not stated on the card [DIRECT + PAGE; https://huggingface.co/api/datasets/leannmlindsey/GUE]. The card calls it "a copy" of GUE from the DNABERT-2 paper and points to the original repo.
  - Original repo: Apache-2.0 for the repository [PAGE, https://github.com/MAGICS-LAB/DNABERT_2]. It does not say whether the data is covered.
  - DNABERT-2 paper: CC BY 4.0, which covers the paper text only [PAGE].
- Upstream EPDnew: no licence or terms of use on the EPDnew page [PAGE]; I could not confirm a Creative Commons licence [SNIPPET]. Cite Dreos et al. and treat it as academic use.
- Practical rule for the kit: cite DNABERT-2 (Zhou et al., ICLR 2024) and EPD, do not redistribute the CSVs inside the kit, and download at run time with a hash check.
- Models: NT checkpoints are CC BY-NC-SA 4.0, non-commercial [SNIPPET, https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-500m-multi-species]. The DNABERT-2 model card states no licence [PAGE, https://huggingface.co/zhihan1996/DNABERT-2-117M]. Evo 2 is Apache-2.0 [PAGE, https://github.com/ArcInstitute/evo2].

### 2.4 Mirror vs original: byte-identical?

**Yes for `prom_core_all`** [DIRECT]. I downloaded both original archives from the Google Drive links in the official README (https://raw.githubusercontent.com/MAGICS-LAB/DNABERT_2/main/README.md) and the three CSVs from the HF mirror, then compared SHA-256.

| File | Bytes | SHA-256 (same in HF mirror, `GUE_v2.zip` and `GUE.zip`) |
|---|---|---|
| train.csv | 3,504,360 | `74bfa02bdf23995915b13500112ee92c241a688c4a04b16a9c7ee9aba4c26fd6` |
| dev.csv | 438,096 | `1218d0828cf5bb6de3a4f281a6b5814746f1fa5572e8478bbe5eb49930367c90` |
| test.csv | 438,096 | `c8948bbae0f45411ab19f340d79288f2fe564465ae21336524a63e5912ae43b4` |

Original locations (both public Google Drive files):

- README section 6.1 link: https://drive.google.com/file/d/1uOrwlf07qGQuruXqGXWMpPn8avBoW7T-/view. Served as `GUE_v2.zip`, 298,086,189 bytes, Last-Modified 2024-05-28, zip SHA-256 `581BA5A69843769F4CBC34470E2FE970F8EE371280914BD66574AF01EE60CD79`. It has 173 entries, with `prom_core_all` at `GUE/prom/prom_core_all/` plus `*_6mer.json` files.
- Second link in README section 2.1: https://drive.google.com/file/d/1GRtbzTe3UXYF1oW27ASNhYX3SZ16D7N2/view. Served as `GUE.zip`, 82,284,522 bytes, zip SHA-256 `3C6E206471E52293A28FC0D34AB6747822FFB4B90897F28A0CAFB8CB7730FB38`, 124 entries including `__MACOSX`.
- README line 45 contains a malformed markdown link that nests both URLs; section 6.1 uses the `1uOrwlf...` file [PAGE].
- HF mirror: dataset `leannmlindsey/GUE`, commit `240df51a2cd2c0fb1d88efffaf86e8d1e477f932`, last modified 2025-05-16, created 2024-05-14 [DIRECT, HF API]. The path is `GUE/prom_core_all/` (no `prom/` level), so folder layout differs from the zip but file bytes do not. The mirror omits the `*_6mer.json` files.
- I compared only `prom_core_all`. Other GUE tasks in the mirror were not checked.
- Dataset counts: README says 28 datasets over 7 tasks [PAGE]; the arXiv abstract says "36 datasets ... 9 tasks" (GUE plus the extra GUE+ sets) [PAGE]. Cite "28 datasets, 7 tasks" for GUE proper. The HF card lists 37 subsets [PAGE].

---

## 3. Leakage, homology, duplication, shortcut risks

All numbers in this section are [DIRECT] on the official CSVs.

### 3.1 Exact duplicates

- Within train: 148 duplicate rows; **40 sequences appear with both labels** (label noise).
- Within dev: 6 duplicates (3 conflicting). Within test: 4 duplicates (1 conflicting).
- Across splits (exact match): train-dev **54**, train-test **42**, dev-test **8**.
- 43 test rows have their exact sequence in train; the train label agrees on 37 and disagrees on 6. Memorising exact matches therefore does not help much.
- Action: report results with and without the 42 train-test exact matches, and drop or keep the 40 conflicting train sequences consistently.

### 3.2 Reverse-complement (RC)

- No sequence in any split has its reverse complement in the same split (0 in train, dev and test), and there are no cross-split RC duplicates (0 for train-dev, train-test, dev-test). **RC leakage is absent.**
- Only 11 of 5,920 test sequences share a 35-mer with the RC of a train sequence, versus 486 on the forward strand. All windows appear strand-oriented (sense strand at the TSS).
- Consequence for a causal LM: **do not use RC as a label-preserving augmentation** for positives. Promoter signals such as the TATA box about 30 bp upstream are strand-specific. Among train positives, a TATA-box-like motif is found in 4.1% forward vs 2.4% reverse-complement. RC is better used as a diagnostic (the score of an RC'd positive should drop) or as extra hard negatives. This is my design suggestion, not from the literature.

### 3.3 Near-duplicates and sibling structure

- 3,945 of 47,356 train sequences (8.3%) share a 35 bp exact stretch with another train sequence.
- **486 of 5,920 test sequences (8.2%) share a 35 bp stretch with a train sequence; for dev the figure is 487 of 5,920.** For test: label-0 rows with a train neighbour: 214 have only opposite-label neighbours, 8 only same-label, 1 both. Label-1 rows: 177 opposite only, 78 same only, 8 both.
- Neighbours are overwhelmingly **opposite-label**. Within train, of 30,302 pairs sharing a 35-mer, 21,698 are positive-negative, 7,759 positive-positive and only 845 negative-negative.
- Interpretation (inference, not stated by the authors): many negatives appear derived from positives by partial substitution, which fits the "random substituted sequences" wording for non-TATA negatives [PAGE]. About 28% of train negatives (6,677 of 23,705) share an exact 20-mer with some train positive; the median offset-0 Hamming distance to the best match is 24 of 70.
- Why it matters: a random split puts siblings on both sides. A model that memorises train positives will be misled on their negative siblings in test. This may be part of why the ceiling is near 70 MCC, but that explanation is unproven.

### 3.4 GC-content and composition shortcuts

- GC alone: the best single threshold fitted on train (0.655) gives MCC **0.398 train / 0.397 dev / 0.410 test**. Positives are GC-richer.
- GC + CpG + GpC + TATA counts, logistic regression: test MCC **0.421**.
- Bag-of-k-mer logistic regression (counts, standardised, C=0.5, no position information): test MCC **0.351** (k=1), **0.517** (k=1-2), **0.568** (k=1-4), **0.540** (k=3-6). Single fit each, no tuning.
- So composition alone reaches about 0.57 of the ~0.70 benchmark level. Always show these baselines in the same table.
- Positional artefact: in train negatives the first `TATA` starts at index 2 in 607 rows (2.6% of negatives) versus 244 positives (1.0% of positives); positives peak at index 3-4. This looks like a planted motif position in TATA-matched negatives. It touches only the ~10% TATA subset but a positional model can learn it.
- GenomeQA also reports that general LLMs "can exploit local signals such as GC content and short motifs" [PAGE, https://arxiv.org/html/2604.05774].

### 3.5 Grouped holdout ideas (secondary evaluation)

Keep the official split as the headline number because every published figure uses it. Add:

1. **Sequence-cluster grouped split.** Cluster all 59,196 sequences by shared 35-mer (union-find, forward and RC) and assign whole clusters to train/dev/test. Clusters are small (sibling pairs and triples), so this is cheap and preserves the 80/10/10 ratio.
2. **Edit-distance clustering** (Hamming or Levenshtein, up to ~20% divergence) for a stricter version.
3. **Dedup-only split**: remove the 42 train-test exact matches and the 40 conflicting-label train sequences.
4. **Sibling breakdown**: report accuracy separately for test rows with an opposite-label train sibling (about 391 rows) and those without.
5. **GC-matched evaluation**: reweight or subsample test so the GC distributions of the classes match, then report MCC.
6. **Chromosome holdout** is not possible with the released CSVs (no coordinates). It would require rebuilding from the EPDnew archive with a chosen assembly; future work only.

BEND provides the methodological precedent: chromosome-based splits, and an 80% sequence-identity split via GraphPart for gene finding [PAGE, https://arxiv.org/html/2311.12570v4]. Add bootstrap confidence intervals over the 5,920 test rows; none of the sources I read gives CIs or standard deviations.

---

## 4. Short notes on related resources

### 4.1 DNABERT-2

- 117M-parameter BERT-style encoder with BPE tokenisation and ALiBi. arXiv 2306.15006, ICLR 2024; authors Zhou, Ji, Li, Dutta, Davuluri, Liu [PAGE, https://arxiv.org/abs/2306.15006]. Loading requires `trust_remote_code=True` [PAGE, https://huggingface.co/zhihan1996/DNABERT-2-117M].
- It is the benchmark's reference model and defines the protocol (section 1.1). Direct comparison is possible: same data, same split, MCC, 3 seeds.
- Re-run DNABERT-2 ourselves with the official script on the identical CSVs. Third parties got 69.37 (original) and 69.97 (HybriDNA re-run), a 0.6 point swing from setup alone.

### 4.2 Evo 2

- Genome language model, 1B / 7B / 20B / 40B, single-nucleotide tokens, up to 1M context, Apache-2.0. Published in Nature 2026 (vol 652, pp. 1349-1361; bioRxiv Feb 2025) [PAGE + SNIPPET, https://github.com/ArcInstitute/evo2 , https://pubmed.ncbi.nlm.nih.gov/41781614/].
- The 1B, 20B and 40B checkpoints need an NVIDIA Hopper GPU (FP8/Transformer Engine); 7B runs in bf16 on other supported GPUs. Linux/CUDA 12.1+; Windows only via WSL2 with limited support [PAGE].
- **No published GUE `prom_core_all` number** [NOT FOUND].
- Can compare: our own linear/MLP probe on Evo 2 7B embeddings using the identical split (the repo notes intermediate-layer embeddings work better than final ones [PAGE]). Cannot do: quote a literature number or claim Evo 2 beats DNABERT-2 here. Optional and costly.

### 4.3 GenomeQA

- ACL 2026, arXiv 2604.05774 (Long et al., submitted 2026-04-07). 5,200 questions, six task families, sequences 6-1,000 bp, CC BY 4.0 [PAGE, https://arxiv.org/abs/2604.05774 , https://arxiv.org/html/2604.05774].
- Evaluates *frozen frontier LLMs* with a fixed prompt, no fine-tuning: Claude-Sonnet-4.5, GPT-5.1, Gemini-3-Pro (Preview), Grok-4.1 (Fast), Llama-4-Maverick, Qwen3-Max (Preview). Metric is accuracy.
- Its promoter/enhancer task uses EPDnew promoters (-299 to +100 bp, 400 bp) versus ENCODE SCREEN enhancers, and does **not** use GUE [PAGE]. Binary-question accuracy (random 50%): GPT-5.1 70.6, Claude-Sonnet-4.5 69.0, Gemini-3-Pro 67.8, Grok-4.1 67.6, Qwen3-Max 60.6, Llama-4 55.4 [PAGE].
- Not comparable to GUE MCC (different task, window, negatives, metric). Useful only as motivation, a zero-shot LLM baseline recipe, and evidence that Qwen-family models lean on GC and motifs.

### 4.4 BEND and BEND 2.0

- BEND (Marin et al., arXiv 2311.12570, ICLR 2024): seven tasks, none of them promoter classification: gene finding (GENCODE, GRCh38, MCC), enhancer annotation (AUPRC), chromatin accessibility, histone modification, CpG methylation (AUROC), and two variant-effect tasks. It trains lightweight probes on frozen embeddings [PAGE, https://arxiv.org/html/2311.12570v4]. GUE is mentioned only in related-work discussion.
- BEND 2.0 (arXiv 2611.03806, submitted 2026-11-02): eight tasks on five datasets about variant-effect prediction and sequence design [PAGE, https://arxiv.org/abs/2611.03806]. I could not read its task list, so I cannot say whether any task resembles promoter classification.
- Nothing transfers numerically to GUE `prom_core_all`. Use them as methodology references only (grouped splits, probe-versus-fine-tune reporting).

---

## 5. Can a causal LM with a label token be competitive? Prior LLM work on GUE

### 5.1 Prior work found

- **Qwen/Llama fine-tuned on GUE:** none found. Two extended searches (naming Qwen, Llama, Mistral, GUE, causal LM, LoRA, raw nucleotides) returned only DNA-specific models [SNIPPET]. This is absence of search evidence, not proof.
- **Decoder-only DNA models, last-token head** (closest analogue): HybriDNA (hybrid Transformer-Mamba2, 300M / 3B / 7B) scored 68.40 / 68.98 / 66.50 MCC on `prom_core_all`, full fine-tuning, last-token hidden state, lr 5e-5 / 3e-5 / 1e-5, remaining settings as DNABERT-2 [PAGE, https://arxiv.org/html/2502.10807]. The 7B model did worse than 300M, so the task looks capacity-saturated or noisy rather than data-starved.
- **Other decoder-style DNA models:** HyenaDNA-160k 66.18 and Caduceus-Ph-131k 64.09, both re-run by HybriDNA [PAGE]. GENERator (decoder-only, 6-mer tokens) reports NT/Genomic Benchmarks/own tasks; I found no GUE core-promoter number [SNIPPET, https://arxiv.org/html/2502.07272v5].
- **Frozen general LLMs on genomic QA:** GenomeQA (section 4.3), accuracy only.
- **Pretraining ablations:** DNABERT-2 without pretraining 54.58 (original) or 48.80 (later run); U-Net/ConvNova without pretraining 69-70 [PAGE]. On this 70 bp task, architecture and tokenisation matter more than DNA pretraining.

### 5.2 Assessment (my inference, not from a source)

- **Plausible target:** with LoRA or full fine-tuning and a label token, Qwen could plausibly reach the 60-68 MCC range if the tokenisation exposes single nucleotides. 69-72 is possible but unproven, and a "beats DNABERT-2" claim would sit inside likely seed noise (about 1 point; unverified because no source reports variance).
- **Tokenisation is the main risk.** Qwen's BPE merges DNA letters into arbitrary multi-character pieces, so the same motif tokenises differently depending on offset. Options: separate every base so each 70-mer is exactly 70 tokens, or add dedicated A/C/G/T tokens. Evidence for the risk: DNABERT-2 without pretraining scored 54.58, and BPE-tokenised U-Net/ConvNova dropped to 44.17 / 48.39 versus ~69-71 at nucleotide level [PAGE, https://arxiv.org/html/2606.30140v1]. **Avoid default BPE of raw DNA strings.**
- **Label token vs classification head:** no published comparison on GUE. Run both, three seeds each. HybriDNA's last-token head is the nearest published analogue to a label token.
- **Floors to report next to the Qwen number:** GC threshold 0.41, k-mer logistic regression 0.57 [DIRECT]. A from-scratch CNN/U-Net at ~0.70 shows a competitive model needs no DNA pretraining.
- **Compute:** inputs are 70 tokens (with single-base tokenisation). One epoch is 47,356 / 32 = 1,480 steps at batch 32, so a 0.5B-1.5B Qwen with LoRA is cheap. DNABERT-2's custom-data example uses 5 epochs, and the paper table says 4 for core promoter.

---

## 6. Recommended protocol for the kit

1. **Data**: download from the original Drive zip (`GUE_v2.zip`) or the HF mirror and assert the three SHA-256 values in section 2.4 before training.
2. **Split**: official train/dev/test, unchanged. Headline metric: MCC x100 on test, mean and standard deviation over 3 seeds, checkpoint = lowest dev loss (mirrors DNABERT-2).
3. **Baselines in the same table**: GC threshold, 1-4-mer logistic regression, a DNABERT-2 re-run with the official script, optionally NT-500M (LoRA, non-commercial licence).
4. **Secondary evaluations**: cluster-grouped split, dedup-only split, sibling breakdown, GC-matched MCC, bootstrap CIs.
5. **Do not** use RC as a label-preserving augmentation, and do not use default BPE tokenisation of the raw sequence.
6. **Cite** DNABERT-2 (Zhou et al., ICLR 2024) and EPD (Dreos et al.); mention the HF mirror as a convenience copy.

---

## 7. Open items I could not resolve

- Genome assembly (hg19 vs hg38) and EPDnew version for the core windows; needs the authors or generation scripts (none found in the README).
- How core negatives were generated, and whether the split was random. Section 3.3 is circumstantial.
- A data licence for GUE, and EPDnew's licence (the Zenodo record was not checked).
- Raw-PDF verification of the DNABERT-2 Table 6 / Table 9 values (only HTML extractions were readable).
- BEND 2.0 task list; original VQDNA table (the 71.02 is a copied value in MergeDNA).
- Whether any Qwen/Llama GUE fine-tune exists outside what search indexes (workshop papers, repos).
- Seed-to-seed standard deviation on `prom_core_all`; no source reports it.

---

## 8. Reproducibility of my own measurements

My analysis scripts were temporary files in the session scratchpad (not part of the kit). They ran on CSVs downloaded from `https://huggingface.co/datasets/leannmlindsey/GUE/resolve/main/GUE/prom_core_all/{train,dev,test}.csv` and the two Drive zips. They computed: split statistics, GC statistics, duplicates, 35-mer and 20-mer neighbour overlap (forward and RC), GC and k-mer logistic baselines (scikit-learn 1.8.0, numpy 2.4.1, default settings), and file/zip SHA-256 hashes. The baselines are single fits with no hyperparameter search or seed averaging, so they are floors, not tuned upper bounds. Re-implement them in the kit's `ml/` code if you want them in the repo.

## 9. Source list

- DNABERT-2 paper: https://arxiv.org/abs/2306.15006 , https://arxiv.org/html/2306.15006v1 , https://arxiv.org/html/2306.15006v2 (the PDF fetch returned binary)
- DNABERT-2 repo and data links: https://github.com/MAGICS-LAB/DNABERT_2 , https://raw.githubusercontent.com/MAGICS-LAB/DNABERT_2/main/README.md
- Original data: https://drive.google.com/file/d/1uOrwlf07qGQuruXqGXWMpPn8avBoW7T-/view , https://drive.google.com/file/d/1GRtbzTe3UXYF1oW27ASNhYX3SZ16D7N2/view
- HF mirror: https://huggingface.co/datasets/leannmlindsey/GUE ; API https://huggingface.co/api/datasets/leannmlindsey/GUE
- DNABERT-2 model card: https://huggingface.co/zhihan1996/DNABERT-2-117M
- HybriDNA: https://arxiv.org/html/2502.10807
- MergeDNA: https://arxiv.org/html/2511.14806 ; VQDNA: https://arxiv.org/pdf/2405.10812 (not fetched)
- Pretraining assessment (U-Net/ConvNova): https://arxiv.org/html/2606.30140v1
- GenomeQA: https://arxiv.org/abs/2604.05774 , https://arxiv.org/html/2604.05774
- BEND: https://arxiv.org/abs/2311.12570 , https://arxiv.org/html/2311.12570v4 ; BEND 2.0: https://arxiv.org/abs/2611.03806
- Evo 2: https://github.com/ArcInstitute/evo2 , https://pubmed.ncbi.nlm.nih.gov/41781614/
- GENERator: https://arxiv.org/html/2502.07272v5 (search snippet only)
- EPDnew: https://epd.expasy.org/epd/EPDnew_database.php ; archive notice https://www.expasy.org/archives/epd (snippet)
- NT licence: https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-500m-multi-species (snippet)
