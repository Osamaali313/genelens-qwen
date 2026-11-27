"""Static, publication-quality evidence figures for GeneLens-Qwen (PNG @ 200 dpi + SVG).

Re-runnable and deterministic. Reads ONLY files already on disk (prediction CSVs, reports, training logs, evidence JSON) via
scripts/figdata.py, which also asserts every recomputed metric against the stored audited report. The frozen test split is
never scored again.

    source ~/genelens-venv/bin/activate
    python scripts/make_figures.py            # writes docs/figures/ and benchmarks/figures/

Headline = v2 (spaced input, one token per base); baseline recipe = v1 (raw input). The hardware-matched control
(`tuned_raw_a100_test`) is drawn when its files exist and shown as 'control pending' otherwise; it is never guessed.
Figures that depend on optional files (stress_engine*.json, model_robustness*.json, token_counts_v2.json, ...) are skipped
with a message when absent and drawn automatically on the next run.
"""
from __future__ import annotations

import math
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata  # noqa: E402

ROOT = figdata.ROOT
OUT_DIRS = [ROOT / "docs" / "figures", ROOT / "benchmarks" / "figures"]
DPI = 200

# ---- palette (light surface; every figure also labels series directly, never colour alone) ----
INK, INK2, GRID, AXIS = "#191919", "#5c5c5c", "#e7e7e7", "#c2c2c2"
C = {"kmer": "#257de0", "gc": "#f47230", "zeroshot": "#6a4ce2", "majority": "#9aa7a1"}
V2, V2_LIGHT, V2_PALE = "#0b8a63", "#7cc9b0", "#d3f1e3"      # v2 spaced input (headline)
V1, V1_LIGHT, V1_PALE = "#9c6b1f", "#d9b878", "#f3e6cc"      # v1 raw input (baseline recipe)
CTRL = "#44546a"                                               # hardware control
NEG = "#8a9a93"
BAND = "#eef3f0"
RED = "#b3261e"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 11.5,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.8, "figure.facecolor": "white",
    "axes.facecolor": "white", "svg.hashsalt": "genelens", "svg.fonttype": "path", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
})


def style(ax, grid="y"):
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(length=3, width=0.8, colors=INK2)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8, linestyle="-")
        ax.set_axisbelow(True)


def wrap_sub(text: str, fig) -> str:
    """Wrap the subtitle to the figure width. Explicit newlines in `text` are kept as paragraph breaks."""
    width = int(fig.get_figwidth() * 11.2)
    return "\n".join(textwrap.fill(" ".join(par.split()), width) for par in text.split("\n"))


def header(fig, title: str, subtitle: str, bottom: float = 0.0) -> None:
    """Left-aligned title + wrapped subtitle; reserves exactly the space they need above the plots."""
    sub = wrap_sub(subtitle, fig)
    tw = textwrap.fill(title, int(fig.get_figwidth() * 8.6))  # titles are bold 13.5 pt: ~8.6 characters per inch
    h = fig.get_figheight()
    t_lines = tw.count("\n") + 1
    fig.text(0.012, 1 - 0.12 / h, tw, ha="left", va="top", fontsize=13.5, fontweight="bold", color=INK, linespacing=1.25)
    top = 0.12 + 0.235 * t_lines + 0.08
    fig.text(0.012, 1 - top / h, sub, ha="left", va="top", fontsize=10, color=INK2, linespacing=1.38)
    used = top + 0.19 * (sub.count(chr(10)) + 1) + 0.14
    fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - used / h - bottom))


def save(fig, name: str) -> None:
    import io
    png, svg = io.BytesIO(), io.BytesIO()  # render once, write the same bytes to every output folder
    fig.savefig(png, format="png", dpi=DPI, metadata={"Software": None})
    fig.savefig(svg, format="svg", metadata={"Date": None, "Creator": None})
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.png").write_bytes(png.getvalue())
        (d / f"{name}.svg").write_bytes(svg.getvalue())
    plt.close(fig)
    print("wrote", name)


def finish(fig, name: str, title: str, subtitle: str, bottom: float = 0.0):
    header(fig, title, subtitle, bottom)
    save(fig, name)


def wilson(k: float, n: int, z: float = 1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def sysmap(D):
    return {s["id"]: s for s in D["systems"]}


def rec(D, rid):
    return next(r for r in D["models"]["recipes"] if r["id"] == rid)


def paras(ax, items, width, size=10, gap=8, x=0.0, y=1.0):
    """Stack paragraphs top-down in an invisible axes. Each next paragraph is anchored to the bounding box of the previous one
    (annotate with xycoords=<artist>), so spacing is exact whatever the final layout is. items: (text, is_heading[, color])."""
    prev = None
    for it in items:
        txt, bold = it[0], it[1]
        colr = it[2] if len(it) > 2 else (INK if bold else INK2)
        kw = dict(fontsize=size + 1 if bold else size, fontweight="bold" if bold else "normal", color=colr, va="top", ha="left", linespacing=1.35)
        w = textwrap.fill(txt, width)
        if prev is None:
            prev = ax.text(x, y, w, transform=ax.transAxes, **kw)
        else:
            prev = ax.annotate(w, xy=(0, 0), xycoords=prev, xytext=(0, -(gap if not bold else gap + 4)), textcoords="offset points", **kw)
    return prev


def ci_bar(ax, y, lo, hi, color=INK, half=0.14, lw=1.3):
    ax.plot([lo, hi], [y, y], color=color, linewidth=lw, zorder=3, solid_capstyle="butt")
    for e in (lo, hi):
        ax.plot([e, e], [y - half, y + half], color=color, linewidth=lw, zorder=3)


def ctrl_status(D):
    return D["models"]["control"]["status"]


def pend_note(D) -> str:
    return ("Hardware control pending (v1 recipe retrained on an A100, not scored yet): v2 was trained on an A100 and v1 on an L4, so the gain is not yet separated from a hardware effect."
            if ctrl_status(D) == "pending" else D["models"]["control"]["statement"])


# ---------------------------------------------------------------------------------------------------- 1. MCC + CIs
def fig_mcc(D):
    S = sysmap(D)
    M = D["models"]
    v1, v2 = rec(D, "v1"), rec(D, "v2")
    pend = ctrl_status(D) == "pending"
    order = ["majority", "gc", "kmer", "zeroshot", "|", "tuned", "tuned_s1", "tuned_s2", "control", "tuned_v2", "tuned_v2_s1", "tuned_v2_s2", "|"] + [f"gguf_{q}" for q in figdata.QUANTS]
    names = {"majority": "Majority class", "gc": "GC-content logistic regression", "kmer": "1-6-mer logistic regression", "zeroshot": "Qwen3-4B-Base, zero-shot",
             "tuned": "v1 raw input, seed 3407 (L4)", "tuned_s1": "v1 raw input, seed 1 (L4)", "tuned_s2": "v1 raw input, seed 2 (L4)",
             "control": "v1 recipe on an A100 (hardware control)", "tuned_v2": "v2 spaced input, seed 3407 (A100)", "tuned_v2_s1": "v2 spaced input, seed 1 (A100)",
             "tuned_v2_s2": "v2 spaced input, seed 2 (A100)"}
    names.update({f"gguf_{q}": f"v1 shipped-format GGUF {q}" for q in figdata.QUANTS})
    col = {"majority": C["majority"], "gc": C["gc"], "kmer": C["kmer"], "zeroshot": C["zeroshot"], "tuned": V1, "tuned_s1": V1_LIGHT, "tuned_s2": V1_LIGHT,
           "control": CTRL, "tuned_v2": V2, "tuned_v2_s1": V2_LIGHT, "tuned_v2_s2": V2_LIGHT}
    col.update({f"gguf_{q}": V1_PALE for q in figdata.QUANTS})
    ys, rows, y = [], [], 0.0
    for sid in order:
        if sid == "|":
            y += 0.55
            continue
        ys.append(y); rows.append(sid); y += 1.0
    ymax = ys[-1]
    ypos = {sid: ymax - yy for sid, yy in zip(rows, ys)}
    fig, ax = plt.subplots(figsize=(10.8, 8.6), layout="constrained")
    lit = D["literature"]
    ax.axvspan(lit["low"], lit["high"], color=BAND, zorder=0, linewidth=0)
    for sid in rows:
        yi = ypos[sid]
        if sid == "control":
            if pend:
                ax.add_patch(Rectangle((0, yi - 0.26), 0.62, 0.52, fill=False, edgecolor=CTRL, linestyle=(0, (4, 3)), linewidth=1.2, zorder=2))
                ax.text(0.015, yi, "control pending: not scored yet", va="center", ha="left", fontsize=9.5, color=CTRL, style="italic")
                continue
            s = S[figdata.CONTROL_ID]
        else:
            s = S[sid]
        ax.barh(yi, s["mcc"], height=0.55, color=col[sid], zorder=2, linewidth=0, hatch="///" if sid == "control" else None, edgecolor="white")
        lo, hi = s["mccCi"]
        ci_bar(ax, yi, lo, hi)
        ax.text(hi + 0.012, yi, f"{s['mcc']:.3f}", va="center", ha="left", fontsize=10, color=INK, fontweight="bold" if sid in ("tuned_v2",) else "normal")
    ax.set_yticks([ypos[s] for s in rows])
    ax.set_yticklabels([names[s] for s in rows], fontsize=10)
    for t, sid in zip(ax.get_yticklabels(), rows):
        if sid == "tuned_v2":
            t.set_fontweight("bold"); t.set_color(INK)
    # recipe means (marked as a dashed line across the three seed rows) with SD
    for rc, ids, colr in ((v1, ["tuned", "tuned_s1", "tuned_s2"], V1), (v2, ["tuned_v2", "tuned_v2_s1", "tuned_v2_s2"], V2)):
        top, bot = ypos[ids[0]] + 0.45, ypos[ids[-1]] - 0.45
        ax.plot([rc["mccMean"]] * 2, [bot, top], color=colr, linewidth=1.8, linestyle=(0, (4, 2)), zorder=4)
        ax.plot([rc["mccMean"]], [(top + bot) / 2], marker="D", markersize=7, markerfacecolor=colr, markeredgecolor="white", markeredgewidth=1.5, zorder=5)
        ax.text(0.86, (top + bot) / 2, f"{rc['label'].split(':')[0]} mean\n{rc['mccMean']:.3f}\nSD {rc['mccSd']:.4f}", va="center", ha="left", fontsize=10, color=colr, fontweight="bold", linespacing=1.3)
    ax.set_xlim(0, 1.0)
    ax.set_xticks(np.arange(0, 0.81, 0.1))
    ax.set_ylim(-0.7, ymax + 1.35)
    ax.set_xlabel("Test MCC; bars = estimate, whiskers = 95% bootstrap CI, axis starts at 0")
    style(ax, "x")
    for sid in ("zeroshot", "tuned_s2"):
        ax.axhline(ypos[sid] - 0.5, color=AXIS, linewidth=0.8)
    ax.axhline(ypos["tuned_v2_s2"] - 0.75, color=AXIS, linewidth=0.8)
    ax.text((lit["low"] + lit["high"]) / 2, ymax + 0.75, "published specialist models\n(literature, not measured here)", fontsize=9.5, color=INK2, va="bottom", ha="center")
    pp = M["paired"]["pooled"]
    cs = M["paired"]["weakestV2VsStrongestV1"]
    finish(fig, "fig01_test_mcc",
           f"Spaced input lifts the fine-tuned 4B model to MCC {v2['mccMean']:.3f}: the upper end of the published band, not clearly above it",
           f"Frozen GUE prom_core_all test split, n = 5,920, every model and seed scored once; the dashed line and diamond mark each recipe's three-seed mean. "
           f"v2 minus v1 (paired, pooled over seeds): {pp['delta']:+.3f} MCC [{pp['ci'][0]:+.3f}, {pp['ci'][1]:+.3f}]; weakest v2 seed minus strongest v1 seed: {cs['delta']:+.3f} [{cs['ci'][0]:+.3f}, {cs['ci'][1]:+.3f}]. "
           f"Shaded band = literature range {lit['low']:.2f}-{lit['high']:.2f}. In-distribution benchmark. {pend_note(D)}")


# ---------------------------------------------------------------------------------------------------- 2. ROC and PR
def fig_roc_pr(D):
    cv, S = D["curves"], sysmap(D)
    ids = ["zeroshot", "gc", "kmer", "tuned", "tuned_v2"]
    colr = {"tuned_v2": V2, "tuned": V1, "kmer": C["kmer"], "gc": C["gc"], "zeroshot": C["zeroshot"]}
    lw = {"tuned_v2": 2.6, "tuned": 2.0}
    ls = {"tuned": (0, (6, 3)), "gc": (0, (1, 2)), "zeroshot": (0, (8, 2, 2, 2))}
    labels = {"tuned_v2": "v2 spaced input", "tuned": "v1 raw input", "kmer": "1-6-mer logistic regression", "gc": "GC-content logistic regression", "zeroshot": "Qwen3-4B zero-shot"}
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.4), layout="constrained")
    for ax, kind in zip(axes, ("roc", "pr")):
        for sid in ids:
            pts = np.array([[p[0], p[1]] for p in cv[kind][sid]])
            ax.plot(pts[:, 0], pts[:, 1], color=colr[sid], linewidth=lw.get(sid, 1.7), linestyle=ls.get(sid, "-"), solid_joinstyle="round", zorder=4 if sid == "tuned_v2" else 2)
            c = S[sid]["confusion"]
            if kind == "roc":
                ox, oy = c["fp"] / (c["fp"] + c["tn"]), c["tp"] / (c["tp"] + c["fn"])
            else:
                ox, oy = c["tp"] / (c["tp"] + c["fn"]), (c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0)
            ax.plot([ox], [oy], marker="o", markersize=8, markerfacecolor=colr[sid], markeredgecolor="white", markeredgewidth=2, zorder=5, linestyle="none")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1.0, zorder=1)
            ax.text(0.62, 0.55, "chance", color=INK2, fontsize=9.5, rotation=33)
            ax.set_xlabel("False positive rate (1 - specificity)"); ax.set_ylabel("True positive rate (recall)")
            ax.set_title("ROC curve", loc="left", fontweight="bold", color=INK)
        else:
            prev = cv["prevalence"]
            ax.plot([0, 1], [prev, prev], color=AXIS, linewidth=1.0, zorder=1)
            ax.text(0.02, prev - 0.05, f"chance (prevalence {prev:.2f})", color=INK2, fontsize=9.5)
            ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
            ax.set_title("Precision-recall curve", loc="left", fontweight="bold", color=INK)
        ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.02); ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(np.arange(0, 1.01, 0.2)); ax.set_yticks(np.arange(0, 1.01, 0.2))
        style(ax, "both")
    handles = [Line2D([0], [0], color=colr[s], linewidth=lw.get(s, 1.7), linestyle=ls.get(s, "-"), label=f"{labels[s]}: AUROC {cv['areas'][s]['auroc']:.3f}, AUPRC {cv['areas'][s]['auprc']:.3f}")
               for s in ["tuned_v2", "tuned", "kmer", "gc", "zeroshot"]]
    handles.append(Line2D([0], [0], marker="o", markersize=8, color="none", markerfacecolor=INK2, markeredgecolor="white", markeredgewidth=2, label="dot = the system's actual decision (LLMs: p1 > 0.5)"))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.005))
    a2, a1 = cv["areas"]["tuned_v2"], cv["areas"]["tuned"]
    finish(fig, "fig02_roc_pr", "v2 ranks windows slightly better than v1 and clearly better than every baseline",
           f"Test split, n = 5,920; seed 3407 of each recipe. AUROC {a2['auroc']:.3f} (v2) vs {a1['auroc']:.3f} (v1) vs {cv['areas']['kmer']['auroc']:.3f} (1-6-mer baseline); the v1 and v2 curves are close, so read the paired MCC "
           f"result in figure 1 for the size of the gain. AUROC and AUPRC were recomputed with scikit-learn and asserted equal to the stored reports. LLM curves rank by the logit z; zero-shot has few distinct scores, hence its few steps.", bottom=0.175)


# ---------------------------------------------------------------------------------------------------- 3. calibration
def fig_calibration(D):
    c2, c1 = D["calibrationV2"], D["calibration"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.6), layout="constrained")
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1.2, zorder=1)
    ax.text(0.58, 0.47, "perfectly calibrated", color=INK2, fontsize=9.5, rotation=36)
    for cal, colr, lc, mk, z in ((c1, V1, V1_LIGHT, "s", 2), (c2, V2, V2_LIGHT, "o", 3)):
        xs, ys, lo, hi = [], [], [], []
        for b in cal["bins"]:
            if b["n"]:
                l, h = wilson(b["fracPos"] * b["n"], b["n"])
                xs.append(b["meanP"]); ys.append(b["fracPos"]); lo.append(b["fracPos"] - l); hi.append(h - b["fracPos"])
        ax.errorbar(xs, ys, yerr=[lo, hi], color=colr, linewidth=2 if cal is c2 else 1.6, linestyle="-" if cal is c2 else (0, (5, 2)), marker=mk, markersize=7.5 if cal is c2 else 6.5,
                    markerfacecolor=colr, markeredgecolor="white", markeredgewidth=1.6, ecolor=lc, elinewidth=1.4, capsize=2.5, zorder=z)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Mean model score p1 in bin (10 equal-width bins)"); ax.set_ylabel("Observed fraction of promoters in bin")
    ax.set_title("Reliability diagram (test split)", loc="left", fontweight="bold", color=INK)
    ax.legend(handles=[Line2D([0], [0], color=V2, marker="o", linewidth=2, label=f"v2 spaced: ECE {c2['ece']:.3f}, Brier {c2['brier']:.3f}"),
                       Line2D([0], [0], color=V1, marker="s", linewidth=1.6, linestyle=(0, (5, 2)), label=f"v1 raw: ECE {c1['ece']:.3f}, Brier {c1['brier']:.3f}")],
              loc="upper left", frameon=False, fontsize=9.5)
    ax.text(0.97, 0.03, f"Brier of a constant 0.5: {c2['brierConstantHalf']:.3f}\nv2 mean confidence {c2['meanConfidence']:.3f} vs accuracy {c2['accuracy']:.3f}", transform=ax.transAxes,
            va="bottom", ha="right", fontsize=9.5, color=INK, linespacing=1.4)
    style(ax, "both")
    ax = axes[1]
    e = np.array(c2["hist"]["edges"]); w = (e[1] - e[0])
    ax.bar(e[:-1] + w * 0.25, c2["hist"]["neg"], width=w * 0.46, color=NEG, label="true label 0", zorder=2, linewidth=0)
    ax.bar(e[:-1] + w * 0.75, c2["hist"]["pos"], width=w * 0.46, color=V2, label="true label 1 (promoter)", zorder=2, linewidth=0)
    ax.axvline(0.5, color=INK2, linewidth=1.0, zorder=1)
    ax.set_xlim(0, 1); ax.set_xlabel("v2 model score p1 = softmax over the label tokens '1' / '0'"); ax.set_ylabel("Test windows")
    ax.set_ylim(0, max(max(c2["hist"]["neg"]), max(c2["hist"]["pos"])) * 1.25)
    ax.text(0.51, ax.get_ylim()[1] * 0.56, "decision\nthreshold 0.5", fontsize=9.5, color=INK2, va="top")
    ax.set_title("v2 score distribution by true class", loc="left", fontweight="bold", color=INK)
    ax.legend(frameon=False, loc="upper left", fontsize=10, bbox_to_anchor=(0.06, 0.99))
    style(ax, "y")
    better = c2["ece"] < c1["ece"] and c2["brier"] < c1["brier"]
    worse = c2["ece"] > c1["ece"] and c2["brier"] > c1["brier"]
    verdict = "better calibrated than v1" if better else ("less well calibrated than v1" if worse else "mixed against v1 (ECE and Brier disagree)")
    finish(fig, "fig03_calibration", f"v2 is {verdict} on this split, but its score is still not a probability",
           f"In-distribution test split, ECE {c2['ece']:.3f} (v2) vs {c1['ece']:.3f} (v1) and Brier {c2['brier']:.3f} (v2) vs {c1['brier']:.3f} (v1); 10 equal-width bins, whiskers = 95% Wilson intervals. "
           "p1 is a softmax over two label tokens, not a fitted probability: do not read it as 'chance this is a promoter', and expect it to degrade off-distribution (see the 'where it fails' figure). "
           "Lower is better for both ECE and Brier.")


# ---------------------------------------------------------------------------------------------------- 4. confusion
def fig_confusion(D):
    S = sysmap(D)
    ids = [("tuned_v2", "v2 spaced input\n(HF bf16, seed 3407)"), ("tuned", "v1 raw input\n(HF bf16, seed 3407)"), ("gguf_Q5_K_M", "v1 shipped GGUF\nQ5_K_M"),
           ("kmer", "1-6-mer LR"), ("gc", "GC-content LR"), ("zeroshot", "Qwen3-4B\nzero-shot")]
    cmap = LinearSegmentedColormap.from_list("mint", ["#ffffff", "#bfe8d6", "#0b8a63"])
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 7.8), layout="constrained")
    for ax, (sid, label) in zip(axes.ravel(), ids):
        c = S[sid]["confusion"]
        m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], float)
        rate = m / m.sum(1, keepdims=True)
        ax.imshow(rate, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                dark = rate[i, j] > 0.62
                ax.text(j, i, f"{int(m[i, j]):,}\n{rate[i, j]:.1%}", ha="center", va="center", fontsize=11.5, color="white" if dark else INK, fontweight="bold" if i == j else "normal")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["pred 0", "pred 1"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["true 0", "true 1"])
        ax.set_title(f"{label}\nMCC {S[sid]['mcc']:.3f}", fontsize=10.5, fontweight="bold", color=V2 if sid == "tuned_v2" else INK)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_xticks([0.5], minor=True); ax.set_yticks([0.5], minor=True)
        ax.grid(which="minor", color="white", linewidth=3)
        ax.tick_params(which="minor", length=0)
    t, o = S["tuned_v2"]["confusion"], S["tuned"]["confusion"]
    finish(fig, "fig04_confusion", f"Where v2 errs: {t['fp']} false positives and {t['fn']} false negatives (v1: {o['fp']} and {o['fn']})",
           f"Counts and row-normalised rates on the test split (true class 0: 2,952; true class 1: 2,968). v2 is nearly balanced (recall {t['tp'] / (t['tp'] + t['fn']):.1%}, specificity {t['tn'] / (t['tn'] + t['fp']):.1%}); "
           f"v1 missed more promoters (recall {o['tp'] / (o['tp'] + o['fn']):.1%}, specificity {o['tn'] / (o['tn'] + o['fp']):.1%}). The shipped Q5_K_M file is the v1 model; only the v1 recipe has a test-split GGUF confusion matrix.")


# ---------------------------------------------------------------------------------------------------- 5. seeds
def fig_seeds(D):
    S = sysmap(D)
    v1, v2 = rec(D, "v1"), rec(D, "v2")
    ids = ["tuned", "tuned_s1", "tuned_s2", "tuned_v2", "tuned_v2_s1", "tuned_v2_s2"]
    xs = [0, 1, 2, 3.8, 4.8, 5.8]
    colr = [V1, V1, V1, V2, V2, V2]
    mk = ["o", "s", "^"] * 2
    fig = plt.figure(figsize=(11.2, 5.9), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 1.0])
    for k, zoom in enumerate((False, True)):
        ax = fig.add_subplot(gs[0, k])
        for x, sid, cl, m in zip(xs, ids, colr, mk):
            r = S[sid]
            ax.plot([x, x], r["mccCi"], color=INK, linewidth=1.4, zorder=2)
            ax.plot([x], [r["mcc"]], marker=m, markersize=9, markerfacecolor=cl, markeredgecolor="white", markeredgewidth=1.8, zorder=3, linestyle="none")
            if zoom:
                ax.text(x + 0.16, r["mccCi"][0] - 0.0015, f"{r['mcc']:.4f}", va="top", ha="left", fontsize=9, color=INK, rotation=90)
            else:
                ax.text(x, r["mccCi"][1] + 0.025, f"{r['mcc']:.3f}", va="bottom", ha="center", fontsize=9, color=INK)
        for rc, x0, x1, cl, pale in ((v1, -0.4, 2.45, V1, V1_PALE), (v2, 3.4, 6.25, V2, V2_PALE)):
            ax.plot([x0, x1], [rc["mccMean"]] * 2, color=cl, linewidth=1.4, zorder=1)
            ax.fill_between([x0, x1], rc["mccMean"] - rc["mccSd"], rc["mccMean"] + rc["mccSd"], color=pale, alpha=0.9, zorder=0, linewidth=0)
        ax.set_xticks(xs); ax.set_xticklabels(["3407", "1", "2", "3407", "1", "2"]); ax.set_xlim(-0.6, 6.5)
        ax.text(1, -0.09, "v1 raw (seed)", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10, color=V1, fontweight="bold")
        ax.text(4.8, -0.09, "v2 spaced (seed)", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10, color=V2, fontweight="bold")
        if zoom:
            ax.set_ylim(0.64, 0.74)
            ax.set_title("Zoomed axis (starts at 0.64, NOT zero)", loc="left", fontweight="bold", color=RED, fontsize=10.5)
            ax.set_yticks(np.arange(0.64, 0.741, 0.02))
        else:
            ax.set_ylim(0, 0.85)
            ax.axhline(S["kmer"]["mcc"], color=C["kmer"], linewidth=1.2, zorder=1)
            ax.text(6.45, S["kmer"]["mcc"] - 0.04, "1-6-mer LR baseline", color=INK2, fontsize=9, ha="right")
            ax.set_title("Full scale (axis starts at 0)", loc="left", fontweight="bold", color=INK, fontsize=10.5)
        ax.set_ylabel("Test MCC (95% CI whiskers)")
        style(ax, "y")
    # agreement matrix over all six runs, from the prediction files (same-recipe pairs asserted equal to the stored seed summaries)
    P = D["_arrays"]["P"]
    M = np.eye(6)
    for i in range(6):
        for j in range(6):
            if i != j:
                M[i, j] = float((P[ids[i]]["pred"] == P[ids[j]]["pred"]).mean())
    sd1, sd2 = D["seeds"], figdata.seeds_v2()
    for p in sd1["pairwise"]:
        a, b = (["tuned_test", "tuned_test_s1", "tuned_test_s2"].index(p["a"]), ["tuned_test", "tuned_test_s1", "tuned_test_s2"].index(p["b"]))
        assert abs(M[a, b] - p["prediction_agreement"]) < 1e-12
    for p in sd2["pairwise_v2"]:
        nm = ["tuned_v2_test", "tuned_v2_test_s1", "tuned_v2_test_s2"]
        assert abs(M[3 + nm.index(p["a"]), 3 + nm.index(p["b"])] - p["prediction_agreement"]) < 1e-12
    ax = fig.add_subplot(gs[0, 2])
    ax.imshow(M, cmap=LinearSegmentedColormap.from_list("mint", ["#ffffff", "#bfe8d6", "#0b8a63"]), vmin=0.9, vmax=1.0)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, "-" if i == j else f"{M[i, j] * 100:.0f}", ha="center", va="center", fontsize=9.5, color="white" if M[i, j] > 0.965 else INK)
    lab = ["v1\n3407", "v1\n1", "v1\n2", "v2\n3407", "v2\n1", "v2\n2"]
    ax.set_xticks(range(6)); ax.set_xticklabels(lab, fontsize=8.5); ax.set_yticks(range(6)); ax.set_yticklabels([l.replace("\n", " ") for l in lab], fontsize=8.5)
    ax.axhline(2.5, color="white", linewidth=3); ax.axvline(2.5, color="white", linewidth=3)
    ax.set_title("Agreement, % of windows\n(colour scale from 90%)", loc="left", fontweight="bold", color=INK, fontsize=10.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    within1 = [M[i, j] for i in range(3) for j in range(i + 1, 3)]
    within2 = [M[i, j] for i in range(3, 6) for j in range(i + 1, 6)]
    cross = [M[i, i + 3] for i in range(3)]
    finish(fig, "fig05_seed_spread", f"Three seeds of each recipe: v1 {v1['mccMean']:.3f} ± {v1['mccSd']:.3f}, v2 {v2['mccMean']:.3f} ± {v2['mccSd']:.4f} (mean, sample SD)",
           f"Each run scored once on the test split; none were dropped. The primary seed of v2 (3407) is {v2['runs'][0]['mcc'] - v2['mccMean']:+.4f} from its recipe mean, so it is not an outlier. The lowest v2 seed ({v2['mccMin']:.4f}) is above the highest v1 seed ({v1['mccMax']:.4f}). "
           f"Runs of one recipe agree on {min(within1 + within2):.1%}-{max(within1 + within2):.1%} of windows; v2 and v1 with the same seed agree on {min(cross):.1%}-{max(cross):.1%}. Shaded band = mean ± 1 SD. "
           "With three seeds each, the SDs are rough. v2 was trained on an A100 and v1 on an L4; see figure 14 for the matched-hardware control.")


# ---------------------------------------------------------------------------------------------------- 6. quantization (v1: five files; v2: what exists)
def fig_quant(D):
    pq = D["parity"]
    arr = D["_arrays"]["P"]
    zh = np.asarray(arr["tuned"]["z"], float)
    fig = plt.figure(figsize=(11.6, 7.8), layout="constrained")
    gs = fig.add_gridspec(2, 3)
    hb = None
    cm = LinearSegmentedColormap.from_list("mint", ["#e8d9bd", "#c79a52", "#9c6b1f", "#5a3b0c"])
    axs = []
    for k, r in enumerate(pq["rows"]):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        axs.append(ax)
        zg = np.asarray(arr[f"gguf_{r['quant']}"]["z"], float)
        lim = (math.floor(min(zh.min(), zg.min())), math.ceil(max(zh.max(), zg.max())))
        hb = ax.hexbin(zh, zg, gridsize=42, extent=(lim[0], lim[1], lim[0], lim[1]), bins="log", mincnt=1, cmap=cm, linewidths=0.2, edgecolors="white")
        ax.plot(lim, lim, color=INK, linewidth=1.0, zorder=3)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("HF bf16 logit z"); ax.set_ylabel(f"GGUF {r['quant']} logit z")
        ax.set_title(f"{r['quant']}   ({r['sizeBytes'] / 1e9:.2f} GB)", loc="left", fontweight="bold", color=INK)
        ax.text(0.03, 0.97, f"Pearson r = {r['pearsonZ']:.5f}\nagreement {r['agreement']:.2%}\nmax |Δz| = {r['maxAbsDz']:.2f}", transform=ax.transAxes, va="top", fontsize=9.5, color=INK, linespacing=1.4,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
        style(ax, "both")
    cb = fig.colorbar(hb, ax=axs, shrink=0.45, pad=0.01, location="bottom", aspect=40)
    cb.set_label("windows per hexagon (log scale)", color=INK2, fontsize=9.5)
    ax = fig.add_subplot(gs[1, 2])
    ax.axhspan(pq["hfMccCi"][0], pq["hfMccCi"][1], color=V1_PALE, zorder=0, linewidth=0)
    ax.axhline(pq["hfMcc"], color=V1, linewidth=1.2, zorder=1)
    ax.text(10.4, pq["hfMcc"] + 0.07, "v1 HF bf16 and its 95% CI band", fontsize=9, color=INK2, ha="right", va="bottom")
    for r in pq["rows"]:
        x = r["sizeBytes"] / 1e9
        ax.plot([x, x], r["mccCi"], color=INK, linewidth=1.2, zorder=2)
        ax.plot([x], [r["mcc"]], marker="o", markersize=8, markerfacecolor=V1, markeredgecolor="white", markeredgewidth=1.8, zorder=3, linestyle="none")
        ax.text(x, r["mccCi"][0] - 0.02, r["quant"], fontsize=8.5, ha="center", va="top", color=INK2, rotation=90)
    ax.set_xlim(1.5, 10.5); ax.set_ylim(0, 0.8)
    ax.set_xlabel("GGUF file size (GB)"); ax.set_ylabel("Test MCC (95% CI)")
    ax.set_title("MCC vs file size (axis starts at 0)", loc="left", fontweight="bold", color=INK)
    style(ax, "y")
    finish(fig, "fig06_quant_parity", "v1 raw model: quantizing to 2.5-8 GB does not change what it says",
           "HF bf16 logit vs GGUF logit for all 5,920 test windows of the v1 (raw input) model (hexbin; the line is y = x). r, agreement and max |Δz| are recomputed here and asserted equal to benchmarks/reports/gguf/*. "
           f"All five files stay within {max(abs(r['mcc'] - pq['hfMcc']) for r in pq['rows']):.4f} MCC of the HF model ({pq['hfMcc']:.4f}); Q4_K_M is the least faithful (agreement {pq['rows'][-1]['agreement']:.1%}, r = {pq['rows'][-1]['pearsonZ']:.4f}). "
           "v2 has only one quantization: see figure 6b.", bottom=0.0)


def fig_quant_v2(D):
    pv = D["parityV2"]
    if not pv or "colab" not in pv:
        print("skip fig06b: v2 GGUF parity files not present"); return
    co, en = pv["colab"], pv.get("engine")
    gp = figdata.EXP / "run_v2_spaced" / "gguf" / "gguf_v2_Q5_K_M_dev_predictions.csv"
    hp = figdata.EXP / "run_v2_spaced" / "dev_predictions_tuned.csv"
    import pandas as pd
    g = pd.read_csv(gp)
    h = pd.read_csv(hp).iloc[: len(g)]
    zg, zh = g.z.values.astype(float), h.z.values.astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.4), layout="constrained", gridspec_kw={"width_ratios": [1.0, 1.0]})
    ax = axes[0]
    lim = (math.floor(min(zh.min(), zg.min())), math.ceil(max(zh.max(), zg.max())))
    ax.scatter(zh, zg, s=22, color=V2, alpha=0.65, edgecolors="white", linewidths=0.4, zorder=3)
    ax.plot(lim, lim, color=INK, linewidth=1.0, zorder=2)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("v2 HF bf16 logit z"); ax.set_ylabel("v2 GGUF Q5_K_M logit z")
    ax.set_title(f"{co['n']} dev rows, one point per window", loc="left", fontweight="bold", color=INK)
    ax.text(0.03, 0.97, f"Pearson r = {co['pearsonZ']:.5f}\nagreement {co['agreement']:.2%}\nmax |Δz| = {co['maxAbsDz']:.2f}", transform=ax.transAxes, va="top", fontsize=10, color=INK, linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
    style(ax, "both")
    ax = axes[1]
    ax.axis("off")
    lines = [("What exists for v2", True), (f"One file: Q5_K_M, {co['sizeBytes'] / 1e9:.2f} GB.", False), ("F16, Q8_0, Q6_K, Q4_K_M were not exported for v2.", False), ("", False),
             ("Parity sample sizes (dev rows, not the test split)", True),
             (f"Training-VM CPU check, {co['sample']}: agreement {co['agreement']:.2%}, r {co['pearsonZ']:.5f} (recomputed here from the two CSVs).", False)]
    if en:
        lines.append((f"App engine on Windows, {en['sample']}: agreement {en['agreement']:.2%}, r {en['pearsonZ']:.5f}, max |Δz| {en['maxAbsDz']:.2f}, every prompt {en['promptTokens']['median']} tokens, {en['truncated']} truncated.", False))
    lines += [("", False), ("Reading it honestly", True),
              (f"Agreement {co['agreement']:.2%} is {round(co['agreement'] * co['n'])} of {co['n']} rows; with n = 300 a 95% interval is roughly ±1.3 points, so only 'clears the 98% bar' is supported.", False),
              ("Test-split parity for v2 and the other quantizations were not measured, so no five-file panel is drawn.", False)]
    paras(ax, [l for l in lines if l[0]], 56)
    finish(fig, "fig06b_quant_parity_v2", "v2 quantization: one file (Q5_K_M), checked on 300 dev rows",
           f"Unlike v1 (five GGUF files, all 5,920 test windows), v2 exists as Q5_K_M only, and its parity was measured on {co['n']} dev rows; the two samples are not comparable in size. "
           f"The engine's MCC on its sample ({en['mcc']:.3f}) and the HF model's ({en['hfMccOnSubset']:.3f}) differ because of which rows flipped on a small sample, not because the GGUF is better." if en else
           f"v2 exists as Q5_K_M only, checked on {co['n']} dev rows.")


# ---------------------------------------------------------------------------------------------------- 7. training
def fig_training(D):
    runs = D["training"]["runs"]
    if not runs:
        print("skip fig07: no training logs"); return
    r1 = next((r for r in runs if r["recipe"] == "v1"), None)
    r2 = next((r for r in runs if r["recipe"] == "v2"), None)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.4), layout="constrained")
    ax = axes[0]
    k = 15
    for r, cl, pale, lab in ((r1, V1, V1_LIGHT, "v1 raw"), (r2, V2, V2_LIGHT, "v2 spaced")):
        if not r:
            continue
        t = np.array(r["train"])
        sm = np.convolve(t[:, 1], np.ones(k) / k, mode="valid")
        ax.plot(t[:, 0], t[:, 1], color=pale, linewidth=0.9, alpha=0.75, zorder=1)
        ax.plot(t[k - 1:, 0], sm, color=cl, linewidth=2.3, zorder=2, label=f"{lab} ({k}-log moving average)")
    ax.set_yscale("log"); ax.set_ylim(0.2, 3)
    ax.set_yticks([0.2, 0.3, 0.5, 1, 2]); ax.set_yticklabels(["0.2", "0.3", "0.5", "1", "2"]); ax.minorticks_off()
    ax.set_xlim(0, 2.0); ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss (log scale)")
    ax.set_title("Training loss, primary seed (3407) of each recipe", loc="left", fontweight="bold", color=INK)
    ax.legend(frameon=False, loc="upper right", fontsize=9.5, title="thin lines: logged every 10 steps (raw)", title_fontsize=9)
    style(ax, "y")
    ax = axes[1]
    ls, mks = ["-", "--", ":"], ["o", "s", "^"]
    for r in runs:
        e = np.array(r["eval"])
        i = [3407, 1, 2].index(r["seed"])
        cl = {"v1": [V1, "#c08a3c", V1_LIGHT], "v2": [V2, "#3aa985", V2_LIGHT]}[r["recipe"]][i]
        ax.plot(e[:, 0], e[:, 1], color=cl, linestyle=ls[i], linewidth=2.0, marker=mks[i], markersize=7, markerfacecolor=cl, markeredgecolor="white", markeredgewidth=1.5, label=r["name"], zorder=4 - i)
    ax.set_xlim(0, 2.1); ax.set_ylim(0.25, 0.55); ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel("Epoch"); ax.set_ylabel("Dev (eval) loss, cross-entropy on the label token")
    ax.set_title("Dev loss, three seeds each (axis starts at 0.25, NOT zero)", loc="left", fontweight="bold", color=RED, fontsize=10.5)
    ax.legend(frameon=False, loc="upper right", fontsize=9, ncol=2)
    style(ax, "y")
    last = lambda r: r["eval"][-1][1]  # noqa: E731
    l1 = [last(r) for r in runs if r["recipe"] == "v1"]
    l2 = [last(r) for r in runs if r["recipe"] == "v2"]
    d1 = [r["eval"][-1][1] - r["eval"][-2][1] for r in runs if r["recipe"] == "v1"]
    d2 = [r["eval"][-1][1] - r["eval"][-2][1] for r in runs if r["recipe"] == "v2"]
    n_steps = len(r2["train"]) if r2 else 0
    finish(fig, "fig07_training_curves", "Both recipes train smoothly; v2 ends at a lower dev loss",
           f"Hugging Face trainer logs parsed from experiments/finetuning/*/train*.log ({n_steps} logged steps per run, {len(r2['eval']) if r2 else 0} dev evaluations; one training loss per 10 optimiser steps). Final dev loss: "
           f"v1 {min(l1):.3f}-{max(l1):.3f}, v2 {min(l2):.3f}-{max(l2):.3f} across seeds. Change over the last half epoch: v1 {min(d1):+.4f} to {max(d1):+.4f}, v2 {min(d2):+.4f} to {max(d2):+.4f} (negative = still falling). "
           "Longer training was not tried, so this does not say whether more epochs would help. Both losses are cross-entropy on the same label token, but the inputs differ, so the MCC comparison (figure 1) is the evidence for the gain, not the loss.")


# ---------------------------------------------------------------------------------------------------- 8. controls
def fig_controls(D):
    c1, c2 = D["controls"], D["controlsV2"]
    if not c2 or not c2["results"]:
        print("skip fig08: releases/evidence/windows/model_robustness_v2spaced.json not present yet"); return
    S = sysmap(D)
    keys = [r["key"] for r in c2["results"]]
    g1 = {r["key"]: r for r in (c1 or {"results": []})["results"]}
    g2 = {r["key"]: r for r in c2["results"]}
    fig, ax = plt.subplots(figsize=(10.6, 6.6), layout="constrained")
    ys = np.arange(len(keys))[::-1] * 2.4
    for yi, k in zip(ys, keys):
        for off, g, cl, lab in ((0.55, g2, V2, "v2"), (-0.55, g1, V1, "v1")):
            r = g.get(k)
            if not r:
                continue
            yy = yi + off
            ax.barh(yy, max(r["mcc"], 0), height=0.9, color=cl, zorder=2, linewidth=0)
            if r.get("ci"):
                ci_bar(ax, yy, r["ci"][0], r["ci"][1], half=0.22)
            hi = max(r["mcc"], (r["ci"] or [0, 0])[1])
            ax.text(hi + 0.012, yy, f"{r['mcc']:.3f}" + ("" if k == "orig" or r.get("agreementWithOrig") is None else f"   agrees {r['agreementWithOrig']:.0%}"), va="center", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels([textwrap.fill(g2[k]["label"], 22) + f"\n(n = {g2[k]['n']})" for k in keys], fontsize=10)
    ax.axvline(S["gc"]["mcc"], color=C["gc"], linewidth=1.3, zorder=1)
    ax.text(S["gc"]["mcc"] + 0.008, ys[0] + 1.55, f"GC-content logistic regression (test) {S['gc']['mcc']:.2f}", color=INK2, fontsize=9, va="bottom")
    ax.set_xlim(0, 1.05); ax.set_xticks(np.arange(0, 1.01, 0.2)); ax.set_ylim(-1.2, ys[0] + 2.3)
    ax.set_xlabel("MCC on the dev subset (95% CI); 'agrees' = same call as the original input")
    ax.legend(handles=[Patch(color=V2, label="v2 spaced input (Q5_K_M GGUF)"), Patch(color=V1, label="v1 raw input (shipped Q5_K_M GGUF)")], loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2, frameon=False, fontsize=10)
    style(ax, "x")
    t1, t2 = g1.get("trim60"), g2.get("trim60")
    s1, s2 = g1.get("shuffled"), g2.get("shuffled")
    sub = (f"Dev rows only ({c2['perClass']} per class, deterministic sample); the frozen test split is untouched. Small n: wide CIs, and the original-input MCC of each model on this subset (v1 {g1['orig']['mcc']:.3f}, v2 {g2['orig']['mcc']:.3f}) differs from its full-test MCC for that reason. "
           f"Shuffling bases drops v2 to {s2['mcc']:.3f} and v1 to {s1['mcc']:.3f}, near what base composition alone gives (GC-content baseline {S['gc']['mcc']:.2f}): the signal needs base order. "
           f"Trimming 5 bp off each end hurts v2 more: MCC {t2['mcc']:.3f} vs {t1['mcc']:.3f} for v1, and v2 agrees with its own full-length call on only {t2['agreementWithOrig']:.0%} of rows vs {t1['agreementWithOrig']:.0%}. "
           "Both models were trained on 70 bp windows only; reverse complement, N and trimming are informational, no pass/fail was declared.") if (t1 and t2 and s1 and s2) else "Dev rows only."
    finish(fig, "fig08_controls", "Scrambled input collapses both models; off-length input hurts v2 more than v1", sub)


# ---------------------------------------------------------------------------------------------------- 9. where it fails
def _grouped(ax, rows, title, ov1, ov2):
    x = np.arange(len(rows))
    w = 0.26
    for off, key, colr in ((-w, "v2", V2), (0, "tuned", V1), (w, "kmer", C["kmer"])):
        for xi, r in zip(x, rows):
            m = r[key]["mcc"]
            if m is None:
                ax.text(xi + off, 0.06, "n/a", ha="center", va="bottom", fontsize=8.5, color=INK2, rotation=90)
                continue
            ax.bar(xi + off, m, width=w * 0.94, color=colr, zorder=2, linewidth=0)
            if r[key]["ci"]:
                ax.plot([xi + off] * 2, r[key]["ci"], color=INK, linewidth=1.1, zorder=3)
                for e in r[key]["ci"]:
                    ax.plot([xi + off - 0.045, xi + off + 0.045], [e, e], color=INK, linewidth=1.1, zorder=3)
            if key == "v2":
                ax.text(xi + off, (r[key]["ci"][1] if r[key]["ci"] else m) + 0.012, f"{m:.2f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.axhline(ov2, color=V2, linewidth=1.0, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['label'].replace('GC ', '')}\nn = {r['n']:,}" + (f"\n{r['positiveRate']:.0%} pos." if r["positiveRate"] is not None else "") for r in rows], fontsize=9)
    lo = min(0, min((r[k]["ci"][0] if r[k]["ci"] else (r[k]["mcc"] or 0)) for r in rows for k in ("v2", "tuned", "kmer")) - 0.02)
    ax.set_ylim(lo, 0.98); ax.set_xlim(-0.6, len(rows) - 0.4); ax.set_ylabel("MCC (95% bootstrap CI)")
    ax.set_title(title, loc="left", fontweight="bold", color=INK, fontsize=10.5)
    ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
    style(ax, "y")


def fig_fail(D):
    F, S = D["failure"], sysmap(D)
    fig = plt.figure(figsize=(11.2, 8.6), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    ov1, ov2 = S["tuned"]["mcc"], S["tuned_v2"]["mcc"]
    _grouped(fig.add_subplot(gs[0, 0]), F["overlap"], "A. Shared 24-mers with training\n(how many of the window's 47)", ov1, ov2)
    _grouped(fig.add_subplot(gs[0, 1]), F["neighbour"], "B. Label of the training neighbours\n(windows sharing a 24-mer)", ov1, ov2)
    _grouped(fig.add_subplot(gs[1, 0]), F["gc"], "C. GC content of the window\n(pos. = share of true promoters)", ov1, ov2)
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    byk = {r["key"]: r for r in F["overlap"]}
    opp = next(r for r in F["neighbour"] if r["key"] == "opposite")
    nn = sum(r["n"] for r in F["neighbour"] if r["key"] != "none")
    hi_gc = F["gc"][-2]
    lines = [("Reading the panels", True),
             (f"{F['testSharing']:,} of {F['testN']:,} test windows ({F['shareFraction']:.1%}) share an exact 24-mer with a training window; {opp['n']:,} of the {nn:,} resemble only training windows of the OPPOSITE label.", False),
             (f"v2 MCC: {byk['0']['v2']['mcc']:.2f} with no shared 24-mer, {byk['16-47']['v2']['mcc']:.2f} with 16 or more (v1: {byk['0']['tuned']['mcc']:.2f} and {byk['16-47']['tuned']['mcc']:.2f}). Overlap does not inflate the score, but 'no shared 24-mer' is not proof of generalisation to new loci or species.", False),
             (f"GC {hi_gc['label'].replace('GC ', '')}: v2 {hi_gc['v2']['mcc']:.2f}, v1 {hi_gc['tuned']['mcc']:.2f}; above 80% GC MCC is undefined (almost all windows are promoters).", False),
             ("Small bins have wide CIs; n/a = MCC undefined. The thin green line is v2's overall test MCC.", False)]
    paras(ax, lines, 54)
    fig.legend(handles=[Patch(color=V2, label="v2 spaced input"), Patch(color=V1, label="v1 raw input"), Patch(color=C["kmer"], label="1-6-mer logistic regression")], loc="lower center", ncol=3, frameon=False, fontsize=10)
    a0, a16 = byk["0"], byk["16-47"]
    title = (f"v2's edge over v1 is on windows unlike the training set (MCC {a0['v2']['mcc']:.2f} vs {a0['tuned']['mcc']:.2f}); with 16+ shared 24-mers it is not better ({a16['v2']['mcc']:.2f} vs {a16['tuned']['mcc']:.2f})"
             if a0["v2"]["mcc"] > a0["tuned"]["mcc"] and a16["v2"]["mcc"] <= a16["tuned"]["mcc"] else
             "v2 is worse on windows that resemble the training set, and not perfect on any slice")
    finish(fig, "fig09_where_it_fails", title,
           f"Strand-aware 24-mer match against data/clean/train.csv (same definition as data/DATASET_AUDIT.md, recomputed and asserted); seed 3407 of each recipe; test split, 1,000-resample bootstrap CIs.", bottom=0.04)


# ---------------------------------------------------------------------------------------------------- 10. engine
def fig_engine(D):
    e = D["engine"]
    if not e or not e.get("stressV2"):
        print("skip fig10: releases/evidence/windows/stress_engine_v2spaced.json not present yet"); return
    s2, s1 = e["stressV2"], e.get("stress")
    sus2 = s2.get("sustained") or {}
    sus1 = (s1 or {}).get("sustained") or {}
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 5.2), layout="constrained", gridspec_kw={"width_ratios": [1.15, 0.9, 1.05]})
    ax = axes[0]
    ymax = 0
    for sus, cl, lab, mk in ((sus1, V1, "v1 raw", "s"), (sus2, V2, "v2 spaced", "o")):
        rss = sus.get("rssMb") or []
        if rss:
            xs = np.linspace(0, 1, len(rss))
            ax.plot(xs, rss, color=cl, linewidth=2, marker=mk, markersize=7, markerfacecolor=cl, markeredgecolor="white", markeredgewidth=1.5, label=f"{lab}: {rss[0]:,} → {rss[-1]:,} MB ({sus.get('requests')} requests)")
            ymax = max(ymax, max(rss))
    ax.set_ylim(0, ymax * 1.5 or 1); ax.set_xlim(-0.05, 1.05)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["start", "end of run"])
    ax.set_xlabel("Memory sample, spread across the sustained requests"); ax.set_ylabel("Engine resident memory (MB)")
    ax.set_title("Memory under sustained load", loc="left", fontweight="bold", color=INK)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    style(ax, "y")
    ax = axes[1]
    w = 0.36
    for k, (sus, cl, lab) in enumerate(((sus1, V1, "v1"), (sus2, V2, "v2"))):
        q = [sus.get("medianMsFirstQuarter"), sus.get("medianMsLastQuarter")]
        if all(v is not None for v in q):
            ax.bar(np.array([0, 1]) + (k - 0.5) * w, q, width=w * 0.92, color=cl, zorder=2, linewidth=0, label=lab)
            for i, v in enumerate(q):
                ax.text(i + (k - 0.5) * w, v + 150, f"{v / 1000:.1f}", ha="center", fontsize=9, color=INK)
    ax.set_ylim(0, 10500); ax.set_xticks([0, 1]); ax.set_xticklabels(["first\nquarter", "last\nquarter"]); ax.set_ylabel("Median request latency (ms)")
    ax.set_title("Latency does not degrade", loc="left", fontweight="bold", color=INK)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9.5)
    style(ax, "y")
    ax = axes[2]
    ax.axis("off")
    ok2, n2 = sum(c["ok"] for c in s2["checks"]), len(s2["checks"])
    txt = [(f"v2: {ok2} of {n2} stress checks passed", True)]
    bad = [c for c in s2["checks"] if not c["ok"]]
    txt.append(("FAILED: " + "; ".join(c["name"] for c in bad) if bad else "API key, loopback-only binding, determinism, 2-way concurrency, malformed and oversized input, 2,000 bp inputs, aborted requests, leak and drift checks.", False))
    ml = s2.get("maxLengthPrompts") or {}
    toks = sorted({v["tokensEvaluated"] for v in ml.values()})
    if toks:
        txt.append((f"A 70 bp prompt is {s2.get('tokensFor70bpPrompt')} tokens; a 2,000 bp input is {toks[0]:,} tokens in a 4,096-token slot, untruncated (all {len(ml)} cases).", False))
    if s1:
        ok1, n1 = sum(c["ok"] for c in s1["checks"]), len(s1["checks"])
        txt.append((f"v1 (raw): {ok1} of {n1} checks; v1 sustained {sus1.get('requests')} requests, v2 {sus2.get('requests')}. The runs were on a shared machine, so their absolute latencies are not comparable.", False))
    cpu = e.get("cpuV2") or {}
    if cpu.get("msPerSeq"):
        txt.append((f"v2 single-run CPU speed: {cpu['msPerSeq'] / 1000:.1f} s per window ({cpu.get('threads')} threads, n = {cpu.get('n')}); the dedicated v2/v1 speed ratio is in figure 12.", False))
    paras(ax, txt, 40, size=9.5)
    finish(fig, "fig10_engine_stress", "The v2 engine stays stable under load",
           f"Windows x64 evidence runs of the shipped engine with each model's own Q5_K_M file ({(s2.get('note') or '').strip()}). Sustained-load latency is the per-request time under 2-way concurrency, so it is higher than the single-sequence speed.")


# ---------------------------------------------------------------------------------------------------- 12. what changed (tokens)
def _token_strip(ax, pieces, y0, colr, n_per_row=14, title=""):
    """Draw tokens as boxes, wrapping into rows; box width is fixed so the count is visible at a glance."""
    ax.text(0, y0 + 0.32, title, fontsize=11, fontweight="bold", color=colr, va="bottom")
    bw, bh, gap = 1.0, 0.62, 0.08
    for i, p in enumerate(pieces):
        r, c = divmod(i, n_per_row)
        x, y = c * (bw + gap), y0 - r * (bh + gap)
        shade = V2_PALE if colr == V2 else V1_PALE
        ax.add_patch(Rectangle((x, y - bh), bw, bh, facecolor=shade, edgecolor=colr, linewidth=0.9))
        ax.text(x + bw / 2, y - bh / 2, p, ha="center", va="center", fontsize=10.5, color=INK, family="DejaVu Sans Mono")
    return y0 - (math.ceil(len(pieces) / n_per_row)) * (bh + gap)


def fig_what_changed(D):
    tk = D["models"]["tokens"]
    if not tk:
        print("skip fig12: benchmarks/reports/token_counts_v2.json not present (run scripts/token_counts.py)"); return
    raw, sp = tk["formats"]["raw"], tk["formats"]["spaced"]
    ex = tk["example"]
    fig = plt.figure(figsize=(10.8, 9.6), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[2.55, 3.95, 3.6])
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(-0.1, 14 * 1.08 + 0.2); ax.set_ylim(-1.5, 1.05); ax.axis("off")
    _token_strip(ax, ex["raw"]["dnaPieces"], 0.65, V1, title=f"v1 raw: the DNA string is cut into {len(ex['raw']['dnaPieces'])} irregular pieces of 1-3 bases ({ex['raw']['promptTokens']} tokens in the whole prompt)")
    ax2 = fig.add_subplot(gs[1, :])
    ax2.set_xlim(-0.1, 14 * 1.08 + 0.2); ax2.set_ylim(-2.9, 1.05); ax2.axis("off")
    _token_strip(ax2, ex["spaced"]["dnaPieces"], 0.65, V2, title=f"v2 spaced: one token per base, {len(ex['spaced']['dnaPieces'])} tokens for the DNA ({ex['spaced']['promptTokens']} in the whole prompt)")
    # histogram of prompt lengths over the dev set
    ax = fig.add_subplot(gs[2, 0])
    for f, cl, lab in ((raw, V1, "v1 raw"), (sp, V2, "v2 spaced")):
        h = np.array(f["promptTokenHistogram"])
        ax.bar(h[:, 0], h[:, 1], width=0.9, color=cl, alpha=0.9, zorder=2, linewidth=0, label=f"{lab}: mean {f['promptTokens']['mean']:.1f}, range {f['promptTokens']['min']}-{f['promptTokens']['max']}")
    ax.set_xlabel(f"Prompt length in tokens, all {tk['n']:,} dev windows"); ax.set_ylabel("Windows")
    ax.set_title("Measured prompt length", loc="left", fontweight="bold", color=INK)
    ax.legend(frameon=False, loc="upper left", fontsize=9.5, bbox_to_anchor=(0.0, 1.0))
    ax.set_xlim(55, 120)
    top = max(c for _, c in raw["promptTokenHistogram"]) * 1.35
    ax.set_ylim(0, top)
    ax.annotate(f"all {sp['promptTokenHistogram'][0][1]:,} windows\nhave exactly 110\n(bar cut off)", xy=(110, top), xytext=(100, top * 0.42), fontsize=9.5, color=V2, ha="right", va="center",
                arrowprops=dict(arrowstyle="->", color=V2))
    style(ax, "y")
    ax = fig.add_subplot(gs[2, 1])
    ax.axis("off")
    M = D["models"]
    spd = M["speed"]
    v1, v2 = rec(D, "v1"), rec(D, "v2")
    lines = [("Measured", True),
             (f"The same 70 bp window: {ex['raw']['promptTokens']} tokens raw, {ex['spaced']['promptTokens']} spaced (tokenizer of the v2 adapter).", False),
             (f"Dev mean: {raw['promptTokens']['mean']:.1f} vs {sp['promptTokens']['mean']:.1f} tokens per prompt ({tk['ratioSpacedOverRawMean']:.2f}x); {raw['basesPerDnaToken']:.2f} vs {sp['basesPerDnaToken']:.2f} bases per DNA token.", False),
             (f"Test MCC, mean of three seeds: {v1['mccMean']:.3f} raw, {v2['mccMean']:.3f} spaced.", False)]
    if spd:
        lines.append((f"CPU time per window: {spd['ratio']:.2f}x (range {spd['low']:.2f}x-{spd['high']:.2f}x, {spd['pairs']} adjacent pairs, shared machine).", False))
    lines += [("Hypothesis (not tested)", True),
              ("Byte-pair merging cuts the same motif into different pieces at different offsets; one token per base gives the model a stable alphabet. No ablation separates this from other effects of the longer prompt.", False)]
    paras(ax, [(t, b, V2) if t.startswith("Hypothesis") else (t, b) for t, b in lines], 52)
    finish(fig, "fig12_what_changed", "What changed between v1 and v2: the same window, written as one string vs one token per base",
           "Only the input format differs: Qwen3-4B-Base, LoRA r = 32, 2 epochs, lr 2e-4 and the prompt template are identical. Token counts are real (the `tokenizers` library on the tokenizer saved with the v2 adapter, "
           "scripts/token_counts.py), cross-checked against the token counts the app's engine reports (median 77 vs 110). v2 needs the spaced prompt; it must not be used with raw input.")


# ---------------------------------------------------------------------------------------------------- 13. what did not work
def fig_what_did_not_work(D):
    dn = D["didNotWork"]
    if not dn.get("incontext") and not dn.get("prefilter"):
        print("skip fig13: incontext_eval.json / prefilter_eval.json not present"); return
    ic, pf = dn.get("incontext"), dn.get("prefilter")
    fig = plt.figure(figsize=(11.2, 7.6), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0])
    if ic:
        ax = fig.add_subplot(gs[0, 0])
        arms = ic["arms"][::-1]
        ys = np.arange(len(arms))
        for yi, a in zip(ys, arms):
            cl = {"exemplars": V1, "blend": C["zeroshot"]}[a["kind"]]
            ax.barh(yi, a["delta"], height=0.55, color=cl, zorder=2, linewidth=0)
            ci_bar(ax, yi, a["deltaCi"][0], a["deltaCi"][1], half=0.16)
            ax.text(a["deltaCi"][0] - 0.01, yi, f"{a['delta']:+.3f}", va="center", ha="right", fontsize=9.5, color=INK, fontweight="bold")
        ax.axvline(0, color=INK, linewidth=1.0, zorder=3)
        ax.set_yticks(ys); ax.set_yticklabels([a["label"] for a in arms], fontsize=9.5)
        ax.set_xlim(-0.46, 0.04); ax.set_ylim(-0.7, len(arms) - 0.3)
        ax.set_xlabel("Change in MCC vs the model alone (95% CI)")
        ax.set_title("A. Examples in the prompt, kNN blends", loc="left", fontweight="bold", color=INK, fontsize=11)
        ax.legend(handles=[Patch(color=V1, label="exemplars in the prompt"), Patch(color=C["zeroshot"], label="model score + kNN vote blend")], loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=9.5)
        style(ax, "x")
    if pf:
        ax = fig.add_subplot(gs[0, 1])
        sw = [r for r in pf["sweep"] if r["keepPercent"] < 100]
        for r in sw:
            ax.plot([r["keepPercent"]] * 2, r["dMccCi"], color=INK, linewidth=1.3, zorder=2)
            for e in r["dMccCi"]:
                ax.plot([r["keepPercent"] - 1.2, r["keepPercent"] + 1.2], [e, e], color=INK, linewidth=1.3, zorder=2)
            op = r["keepPercent"] == pf["operatingPercent"]
            ax.plot([r["keepPercent"]], [r["dMcc"]], marker="o", markersize=10 if op else 8, markerfacecolor=V1 if op else V1_LIGHT, markeredgecolor="white", markeredgewidth=1.6, zorder=3, linestyle="none")
            if r["keepPercent"] == pf["operatingPercent"]:
                ax.text(r["keepPercent"], r["dMcc"] + 0.014, f"saves {r['workSaved']:.0%}", fontsize=9.5, color=INK2, va="bottom", ha="center")
            elif r["keepPercent"] >= 40:
                ax.text(r["keepPercent"] - 3, r["dMcc"], f"saves {r['workSaved']:.0%}", fontsize=9.5, color=INK2, va="center", ha="right")
        ax.axhline(0, color=INK, linewidth=1.0)
        ax.axhline(-0.02, color=RED, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.text(98, -0.027, "limit -0.02", fontsize=9.5, color=RED, ha="right", va="top")
        ax.set_xlim(0, 100); ax.set_xticks([5, 20, 40, 60, 80, 100]); ax.set_ylim(-0.5, 0.04)
        ax.set_xlabel("Windows passed to the model (%)")
        ax.set_ylabel("Change in MCC vs scoring all (95% CI)")
        ax.set_title("B. k-mer pre-filter trade-off", loc="left", fontweight="bold", color=INK, fontsize=11)
        style(ax, "y")
    finish(fig, "fig13_what_did_not_work", "What did not work: examples in the prompt and kNN blends lose accuracy; the pre-filter only trades it for speed",
           (f"Both studies were run on the v1 raw-input model and were NOT repeated for v2. (A) {ic['set']}; model alone MCC {ic['reference']['mcc']:.3f} [{ic['reference']['ci'][0]:.3f}, {ic['reference']['ci'][1]:.3f}], kNN vote alone "
            + ", ".join(f"{k['mcc']:.2f}" for k in ic["knn"]) + f" (k = 5, 10, 25). Every arm lost MCC and every CI excludes 0 on the negative side; random k = 4 loses {min(a['delta'] for a in ic['arms'] if a['id'].startswith('rand')):+.3f} to "
            f"{max(a['delta'] for a in ic['arms'] if a['id'].startswith('rand')):+.3f}, nearest-neighbour k = 2 {next(a['delta'] for a in ic['arms'] if a['id'] == 'nn_k2'):+.3f}. k = 4 prompts also exceed the training length, so that part mixes two effects. {ic['notRun']} " if ic else "")
           + (f"(B) Frozen test split, thresholds set on dev: {pf['verdict']}" if pf else ""))


# ---------------------------------------------------------------------------------------------------- 14. hardware control (pending-aware)
def fig_hardware_control(D):
    S = sysmap(D)
    ctrl = D["models"]["control"]
    pend = ctrl["status"] == "pending"
    fig = plt.figure(figsize=(10.8, 5.8), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0])
    ax = fig.add_subplot(gs[0, 0])
    rows = [("tuned", "v1 raw input, seed 3407", "L4", V1), ("control", "v1 raw input, seed 3407", "A100  (control)", CTRL), ("tuned_v2", "v2 spaced input, seed 3407", "A100", V2)]
    ys = [2.2, 1.1, 0.0]
    for yy, (sid, lab, gpu, cl) in zip(ys, rows):
        if sid == "control" and pend:
            ax.add_patch(Rectangle((0, yy - 0.3), 0.66, 0.6, fill=False, edgecolor=CTRL, linestyle=(0, (4, 3)), linewidth=1.3))
            ax.text(0.02, yy, "pending: not scored yet", fontsize=10.5, color=CTRL, style="italic", va="center")
            continue
        s = S[figdata.CONTROL_ID if sid == "control" else sid]
        ax.barh(yy, s["mcc"], height=0.6, color=cl, hatch="///" if sid == "control" else None, edgecolor="white", linewidth=0, zorder=2)
        ci_bar(ax, yy, s["mccCi"][0], s["mccCi"][1], half=0.16)
        ax.text(s["mccCi"][1] + 0.012, yy, f"{s['mcc']:.3f}", va="center", fontsize=10.5, fontweight="bold")
    ax.set_yticks(ys); ax.set_yticklabels([f"{lab}\ntrained on: {gpu}" for _, lab, gpu, _ in rows], fontsize=10)
    ax.set_xlim(0, 0.9); ax.set_ylim(-0.7, 2.8); ax.set_xlabel("Test MCC (95% bootstrap CI), bars start at 0")
    style(ax, "x")
    ax.set_title("Same frozen test split, each scored once", loc="left", fontweight="bold", color=INK)
    ax = fig.add_subplot(gs[0, 1])
    ax.axis("off")
    lines = [("The question", True),
             ("Is the v2 gain from the spaced input, or from training on an A100 instead of an L4?", False),
             ("The control", True),
             ("The v1 recipe (raw input, seed 3407) retrained on an A100 and scored once as tuned_raw_a100_test.", False)]
    if pend:
        lines += [("Status: pending", True), ("Its files are not in the repository yet, so no result is shown and none is assumed. Until it exists, the v2 gain is not separated from a hardware effect.", False)]
    else:
        he, re_ = ctrl["hardwareEffect"], ctrl["recipeEffectOnMatchedHardware"]
        lines += [("Result", True),
                  (f"v2 minus control (both A100): {re_['delta']:+.4f} [{re_['ci'][0]:+.4f}, {re_['ci'][1]:+.4f}]; the CI {'excludes' if re_['ciExcludesZero'] else 'includes'} 0.", False),
                  (f"control minus v1 (L4 vs A100, same recipe and seed): {he['delta']:+.4f} [{he['ci'][0]:+.4f}, {he['ci'][1]:+.4f}].", False),
                  ("One control seed only; the paired intervals resample test rows, not training runs.", False)]
    paras(ax, lines, 46)
    finish(fig, "fig14_hardware_control", "Hardware control: " + ("pending" if pend else "v2 against the v1 recipe on matched hardware"),
           "v2 was trained on an A100 and the v1 runs on an L4; A100 and L4 can change numerics slightly. The control removes that difference. " + ("This figure redraws automatically when the control's prediction and report files appear in benchmarks/." if pend else "Computed from benchmarks/predictions/hf/tuned_raw_a100_test_predictions.csv; paired bootstrap, 2,000 stratified resamples."))


def fig_adapt(D):
    if not D["adaptation"]:
        print("skip fig11: benchmarks/reports/adaptation_eval.json not present"); return
    print("adaptation_eval.json present; its schema is owned by workstream C, no static figure is drawn from it here")


def main():
    D = figdata.build()
    for f in (fig_mcc, fig_roc_pr, fig_calibration, fig_confusion, fig_seeds, fig_quant, fig_quant_v2, fig_training, fig_controls, fig_fail, fig_engine, fig_adapt,
              fig_what_changed, fig_what_did_not_work, fig_hardware_control):
        f(D)


if __name__ == "__main__":
    main()
