"""Hand-authored task definitions for GeneLens-Multi (input to build_tasks_json.py -> tasks.json).

tasks.json is the single source of truth for the app and for prompts_multi.py; this file only holds what
cannot be measured from data (descriptions, label meanings, published numbers WITH source).

Published numbers: DNABERT-2 paper (Zhou et al. 2023, arXiv 2306.15006), Appendix Table 6, printed on a 0-100
scale (the paper does not label the scale; values are MCC x100 per its Table 12 metric column). They were
extracted by a sub-agent from https://arxiv.org/html/2306.15006 and spot-checked by the workstream lead
(see tasks.json "verification"). The paper averages three seeds and prints no standard deviations.
"""
from __future__ import annotations

PROMPT_VERSION = "genelens-prompt-v3-multitask"
PAPER = "Zhou et al. 2023, DNABERT-2, arXiv:2306.15006, Appendix A.1 Table 6 (https://arxiv.org/html/2306.15006)"
MODELS = ["DNABERT_3mer", "NT_500M_human", "NT_500M_1000g", "NT_2500M_1000g", "NT_2500M_multi",
          "DNABERT2", "DNABERT2_further_pretrained"]

# rows: model order as MODELS; one list per task.  (values as printed, 0-100)
PUB = {
    "prom_300_all":     [90.44, 87.71, 89.76, 90.95, 91.01, 86.77, 88.31],
    "prom_300_notata":  [93.61, 90.75, 91.75, 93.07, 94.00, 94.27, 94.34],
    "prom_300_tata":    [69.83, 78.07, 78.23, 75.80, 79.43, 71.59, 68.79],
    "prom_core_all":    [70.92, 63.45, 66.70, 67.39, 70.33, 69.37, 67.50],
    "prom_core_notata": [69.82, 64.82, 67.17, 67.46, 71.58, 68.04, 69.53],
    "prom_core_tata":   [78.15, 71.34, 73.52, 69.66, 72.97, 74.17, 76.18],
    "human_tf_0": [67.95, 61.59, 63.64, 66.31, 66.64, 71.99, 69.12],
    "human_tf_1": [70.90, 66.75, 70.17, 68.30, 70.28, 76.06, 71.87],
    "human_tf_2": [60.51, 53.58, 52.73, 58.70, 58.72, 66.52, 62.96],
    "human_tf_3": [53.03, 42.95, 45.24, 49.08, 51.65, 58.54, 55.35],
    "human_tf_4": [69.76, 60.81, 62.82, 67.59, 69.34, 77.43, 74.94],
    "mouse_0": [42.31, 31.04, 39.26, 48.31, 63.31, 56.76, 64.23],
    "mouse_1": [79.10, 75.04, 75.49, 80.02, 83.76, 84.77, 86.28],
    "mouse_2": [69.90, 61.67, 64.70, 70.14, 71.52, 79.32, 81.28],
    "mouse_3": [55.40, 29.17, 33.07, 42.25, 69.44, 66.47, 73.49],
    "mouse_4": [41.97, 29.27, 34.01, 43.40, 47.07, 52.66, 50.80],
    "splice_reconstructed": [84.14, 79.71, 80.97, 85.78, 89.35, 84.99, 85.93],
    "emp_H3":       [74.15, 69.67, 72.52, 74.61, 78.77, 78.27, 80.17],
    "emp_H3K14ac":  [42.07, 33.55, 39.37, 44.08, 56.20, 52.57, 57.42],
    "emp_H3K36me3": [48.49, 44.14, 45.58, 50.86, 61.99, 56.88, 61.90],
    "emp_H3K4me1":  [42.95, 37.15, 40.45, 43.10, 55.30, 50.52, 53.00],
    "emp_H3K4me2":  [31.34, 30.87, 31.05, 30.28, 36.49, 31.13, 39.89],
    "emp_H3K4me3":  [28.92, 24.06, 26.16, 30.87, 40.34, 36.27, 41.20],
    "emp_H3K79me3": [60.12, 58.35, 59.33, 61.20, 64.70, 67.39, 65.46],
    "emp_H3K9ac":   [50.48, 45.81, 49.29, 52.36, 56.01, 55.63, 57.07],
    "emp_H4":       [78.27, 76.17, 76.29, 79.76, 81.67, 80.71, 81.86],
    "emp_H4ac":     [38.60, 33.74, 36.79, 41.46, 49.13, 50.43, 50.35],
}

CORE = "70 bp human DNA sequence"
P300 = "300 bp human DNA sequence"


def _bin(task, gue, name, length, desc, pos, neg, caveats, group):
    return dict(id=task, name=name, gue=gue, group=group, length=length, n_classes=2,
                labels={"0": neg, "1": pos}, description=desc, caveats=caveats)


SPECS = [
    _bin("prom_core_all", "prom_core_all", "Human core promoter (all)", 70,
         f"classify a {CORE}. 1 = core promoter, 0 = not a core promoter.",
         "core promoter", "not a core promoter",
         ["Original GeneLens task; this description is byte-identical to the single-task prompt v2.",
          "GUE core-promoter windows are -34..+35 bp around the TSS (per the DNABERT paper lineage); not re-verified here."],
         "promoter"),
    _bin("prom_core_tata", "prom_core_tata", "Human core promoter (TATA-box)", 70,
         f"classify a {CORE}. 1 = core promoter containing a TATA box, 0 = not a core promoter.",
         "TATA-box core promoter", "not a core promoter",
         ["Small task (4,904 train rows). Rows are a subset of prom_core_all positives in GUE."], "promoter"),
    _bin("prom_core_notata", "prom_core_notata", "Human core promoter (no TATA)", 70,
         f"classify a {CORE}. 1 = core promoter without a TATA box, 0 = not a core promoter.",
         "non-TATA core promoter", "not a core promoter",
         ["Rows are a subset of prom_core_all positives in GUE."], "promoter"),
    _bin("prom_300_all", "prom_300_all", "Human promoter 300 bp (all)", 300,
         f"classify a {P300}. 1 = promoter, 0 = not a promoter.", "promoter", "not a promoter",
         ["Paper describes promoter windows as -249..+50 bp around the TSS. 300 bp train split is subsampled in GeneLens-Multi."],
         "promoter"),
    _bin("prom_300_tata", "prom_300_tata", "Human promoter 300 bp (TATA-box)", 300,
         f"classify a {P300}. 1 = promoter containing a TATA box, 0 = not a promoter.", "TATA promoter",
         "not a promoter", ["Small task (4,904 train rows)."], "promoter"),
    _bin("prom_300_notata", "prom_300_notata", "Human promoter 300 bp (no TATA)", 300,
         f"classify a {P300}. 1 = promoter without a TATA box, 0 = not a promoter.", "non-TATA promoter",
         "not a promoter", ["300 bp train split is subsampled in GeneLens-Multi."], "promoter"),
]
for i in range(5):
    SPECS.append(_bin(
        f"human_tf_{i}", f"human_tf_{i}", f"Human TF binding, set {i}", 101,
        f"classify a 101 bp human DNA sequence for transcription factor binding (ChIP-seq set human_tf_{i}). "
        "1 = bound, 0 = not bound.", "bound by the factor", "not bound",
        ["Sequences are 101 bp (not 100). The mapping of index i to the ENCODE experiment (wgEncodeEH000552, "
         "-606, -1546, -1776, -2829 in listed order) is the paper's Table 12 order but not confirmed for the mirror."],
        "tf_human"))
for i in range(5):
    SPECS.append(_bin(
        f"mouse_{i}", f"mouse_{i}", f"Mouse TF binding, set {i}", 101,
        f"classify a 101 bp mouse DNA sequence for transcription factor binding (ChIP-seq set mouse_{i}). "
        "1 = bound, 0 = not bound.", "bound by the factor", "not bound",
        ["Sequences are 101 bp (not 100). Index-to-experiment mapping (Ch12Nrf2Iggrab, Ch12Znf384hpa004051Iggrab, "
         "MelJundIggrab, MelMafkDm2p5dStd, MelNelfeIggrab in listed order) is the paper's Table 12 order, "
         "not confirmed for the mirror."] + (["Very small task (1,904 train rows, 239 test rows): wide CI."] if i == 3 else []),
        "tf_mouse"))

SPECS.append(dict(
    id="splice_reconstructed", name="Human splice site (3-class)", gue="splice_reconstructed", group="splice",
    length=400, n_classes=3,
    labels={"0": "acceptor splice site", "1": "donor splice site", "2": "not a splice site"},
    description="classify a 400 bp human DNA sequence for splice sites. 0 = acceptor site, 1 = donor site, "
                "2 = not a splice site.",
    caveats=["Sequences are 400 bp (not ~80) and classes are imbalanced (class 2 about 56%).",
             "Label meaning is INFERRED from the data, not documented in the mirror: class 0 rows carry AG at "
             "positions 198-199 (99.3% of train rows), class 1 rows carry GT at positions 200-201 (98.2%), class 2 "
             "rows mostly neither (acceptor AG then donor GT canonical dinucleotides).",
             "Primary metric is multiclass MCC (DNABERT-2 paper Table 12 lists mcc for Splice); macro-F1 is reported as secondary."]))

EMP_MARKS = ["H3", "H3K14ac", "H3K36me3", "H3K4me1", "H3K4me2", "H3K4me3", "H3K79me3", "H3K9ac", "H4", "H4ac"]
for m in EMP_MARKS:
    SPECS.append(_bin(
        f"emp_{m}", f"emp_{m}", f"Yeast histone mark {m}", 500,
        f"classify a 500 bp yeast (S. cerevisiae) DNA sequence for the histone mark {m}. "
        f"1 = mark present, 0 = mark absent.", f"{m} mark present", f"{m} mark absent",
        ["Added in the 10 GPU-hour scope (epigenetic marks). Species is yeast per the DNABERT-2 paper Table 1, "
         "not human; sequences are 500 bp.", "Capped subsample of the train split (see pre-registration)."],
        "epigenetic_yeast"))

PUBLISHED_KEY = {m: m for m in MODELS}
