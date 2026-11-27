"""Bar chart: per-task MCC of GeneLens-Multi (with 95% CI) vs k-mer baseline vs published DNABERT-2 / best listed.

    python ml/multitask/make_figure.py --split test      # writes benchmarks/figures/multi_per_task_mcc.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    a = ap.parse_args()
    suffix = "" if a.split == "test" else "_dev"
    d = json.loads((ROOT / "benchmarks" / "reports" / "multi" / f"multi_comparison{suffix}.json").read_text())
    rows = [r for r in d["tasks"] if "multi_mcc" in r]
    x = np.arange(len(rows))
    w = 0.2
    fig, ax = plt.subplots(figsize=(max(12, 0.75 * len(rows)), 5.6))
    mm = np.array([r["multi_mcc"] for r in rows])
    ci = np.array([r["multi_mcc_ci95"] for r in rows])
    ax.bar(x - 1.5 * w, [r["kmer_mcc"] or 0 for r in rows], w, label="k-mer 1-6 LR (full train pool)", color="#9aa5b1")
    ax.bar(x - 0.5 * w, mm, w, yerr=[mm - ci[:, 0], ci[:, 1] - mm], capsize=2, label="GeneLens-Multi (95% CI)", color="#1f77b4")
    ax.bar(x + 0.5 * w, [r["published_dnabert2_mcc"] for r in rows], w, label="DNABERT-2 (paper Table 6)", color="#ff7f0e")
    ax.bar(x + 1.5 * w, [r["published_best_listed_mcc"] for r in rows], w, label="best of 7 listed published", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels([r["task"].replace("_", "\n", 1) for r in rows], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("MCC")
    ax.set_title(f"GeneLens-Multi per-task MCC ({a.split} split) vs k-mer baseline vs published specialists")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    fig.tight_layout()
    out = ROOT / "benchmarks" / "figures" / f"multi_per_task_mcc{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print("wrote", out)


if __name__ == "__main__":
    main()
