"""Job 1b: does in-context learning help the tuned (or base) model?  DEV ONLY, never the frozen test split.

Simulated "user memory" = labelled rows of data/clean/train.csv.  Queries = a fixed stratified sample of
data/clean/dev.csv (n=2000, seed 3407).  All LLM strategies use the SAME single-answer-token readout
z = logit("1") - logit("0") as training/scoring (ml/genelens/hf_scoring.py).

Strategies (pre-declared here, before any exemplar score was computed):
  zero            the training prompt, no exemplars (reference)
  rand_k{k}_s{s}  k in {2,4,8,16} random labelled exemplars (k/2 per class, order shuffled), seeds s in {1,2,3}
  nn_k{k}         k nearest-neighbour exemplars (cosine on 3-6-mer count vectors), most similar LAST, no balancing
  knn_vote_k{k}   k in {5,10,25}: similarity-weighted vote of neighbours' labels, NO LLM, no prompt change
  blend_k{k}      z/SD(z) + vote/SD(vote), vote = 2*weighted_vote-1 (equal weight, fixed before looking, no tuning)
Exemplar block = the normal prompt followed by its label token and a blank line, so the format is identical
to training; the query is the normal prompt ending in "Label:".

    python ml/evaluation/incontext_eval.py prepare     # CPU: sample, neighbours, prompt token lengths
    python ml/evaluation/incontext_eval.py score --adapter /content/run1/adapter --kind tuned   # GPU
    python ml/evaluation/incontext_eval.py score --adapter /content/run1/adapter --kind base    # GPU, adapter disabled
    python ml/evaluation/incontext_eval.py report      # CPU: benchmarks/reports/incontext_eval.{md,json}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

from genelens.metrics import bootstrap_ci, classification_metrics, paired_bootstrap_delta  # noqa: E402
from genelens.prompts import PROMPT_VERSION, build_prompt  # noqa: E402

OUT = ROOT / "benchmarks" / "adapt_eval" / "incontext"
REPORT = ROOT / "benchmarks" / "reports" / "incontext_eval"
DATA = ROOT / "data" / "clean"
RUN1_DEV = ROOT / "experiments" / "finetuning" / "run1_seed3407" / "dev_predictions_tuned.csv"
N, SAMPLE_SEED = 1000, 3407  # REVISED (lead, budget): n=1000; was 2000 in the first CPU-only draft
KS, SEEDS, KNN_KS = (2, 4, 8, 16), (1, 2, 3), (5, 10, 25)
TRAIN_MAX_LEN = 256
FULL_GRID = False
NOT_RUN = ("base-model arm (adapter disabled); random exemplars k=2, 8, 16; nearest-neighbour exemplars k=8, 16 "
           "(budget cut by the lead: they exceed the 256-token max_len and cost about 44M prompt tokens)")


# ---------------------------------------------------------------- design (CPU, deterministic)
def load():
    train = pd.read_csv(DATA / "train.csv")
    dev = pd.read_csv(DATA / "dev.csv")
    return train, dev


def sample_dev(dev: pd.DataFrame) -> np.ndarray:
    """Stratified (N/2 per class) fixed-seed sample; returns sorted dev row indices."""
    parts = [dev[dev.label == c].sample(N // 2, random_state=SAMPLE_SEED).index.values for c in (0, 1)]
    return np.sort(np.concatenate(parts))


def kmer_matrix(seqs, vec=None):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize
    if vec is None:
        vec = CountVectorizer(analyzer="char", ngram_range=(3, 6), lowercase=False, dtype=np.float32)
        x = vec.fit_transform(seqs)
    else:
        x = vec.transform(seqs)
    return vec, normalize(x)


def neighbours(train_seqs, query_seqs, kmax=max(KNN_KS), chunk=250):
    vec, xt = kmer_matrix(list(train_seqs))
    _, xq = kmer_matrix(list(query_seqs), vec)
    idx = np.zeros((len(query_seqs), kmax), dtype=np.int64)
    sim = np.zeros((len(query_seqs), kmax), dtype=np.float32)
    for a in range(0, len(query_seqs), chunk):
        s = (xq[a:a + chunk] @ xt.T).toarray()
        top = np.argpartition(-s, kmax, axis=1)[:, :kmax]
        o = np.argsort(-np.take_along_axis(s, top, 1), axis=1)
        top = np.take_along_axis(top, o, 1)
        idx[a:a + chunk], sim[a:a + chunk] = top, np.take_along_axis(s, top, 1)
    return idx, sim


def block(seq: str, label: int) -> str:
    return build_prompt(seq) + str(int(label)) + "\n\n"


def rand_ids(train_label: np.ndarray, k: int, seed: int, i: int) -> np.ndarray:
    rng = np.random.default_rng([seed, k, i])
    pos, neg = np.flatnonzero(train_label == 1), np.flatnonzero(train_label == 0)
    ids = np.concatenate([rng.choice(pos, k // 2, replace=False), rng.choice(neg, k // 2, replace=False)])
    rng.shuffle(ids)
    return ids


def strategies():
    # MINIMAL arm set (lead's budget revision): zero, random k=4 x 3 seeds, nearest-neighbour k=2 and k=4.
    # NOT run: random k=2/8/16, nearest-neighbour k=8/16 (k>=8 prompts are 700-1,300 tokens), and the base-model arm.
    if FULL_GRID:
        return (["zero"] + [f"rand_k{k}_s{sd}" for k in KS for sd in SEEDS] + [f"nn_k{k}" for k in KS])
    return ["zero"] + [f"rand_k4_s{sd}" for sd in SEEDS] + ["nn_k2", "nn_k4"]


def make_prompts(name, train, dev_rows, nn_idx):
    """Prompts for one LLM strategy; dev_rows = the sampled dev DataFrame rows (reset index 0..N-1)."""
    tseq, tlab = train.sequence.values, train.label.values
    out = []
    for i, q in enumerate(dev_rows.sequence.values):
        if name == "zero":
            ids = []
        elif name.startswith("rand_k"):
            k, sd = name[6:].split("_s")
            ids = rand_ids(tlab, int(k), int(sd), i)
        elif name.startswith("nn_k"):
            ids = nn_idx[i, :int(name[4:])][::-1]  # most similar closest to the query
        else:
            raise ValueError(name)
        out.append("".join(block(tseq[j], tlab[j]) for j in ids) + build_prompt(q))
    return out


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    train, dev = load()
    sel = sample_dev(dev)
    rows = dev.loc[sel].reset_index(drop=True)
    nn_idx, nn_sim = neighbours(train.sequence.values, rows.sequence.values)
    np.savez(OUT / "neighbours.npz", dev_idx=sel, nn_idx=nn_idx, nn_sim=nn_sim)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Base")
    stats = {}
    for name in strategies():
        pr = make_prompts(name, train, rows, nn_idx)
        n = np.array([len(tok(p, add_special_tokens=False).input_ids) for p in pr])
        over = (n + 1 > TRAIN_MAX_LEN)
        stats[name] = {"min": int(n.min()), "median": int(np.median(n)), "max": int(n.max()),
                       "n_over_256": int(over.sum()), "frac_over_256": float(over.mean())}
        print(name, stats[name], flush=True)
    design = {"prompt_version": PROMPT_VERSION, "n": int(len(sel)), "sample_seed": SAMPLE_SEED,
              "class_counts": {str(k): int(v) for k, v in rows.label.value_counts().sort_index().items()},
              "dev_idx": sel.tolist(), "token_lengths": stats, "train_max_prompt_tokens_run1": 85,
              "train_max_len": TRAIN_MAX_LEN, "pool": "data/clean/train.csv",
              "knn_features": "cosine, char 3-6-mer counts"}
    (OUT / "design.json").write_text(json.dumps(design))
    print("design written", OUT / "design.json")


# ---------------------------------------------------------------- GPU scoring
def score_prompts(model, tok, prompts, ids01, budget=20000, max_bs=64):
    import torch
    enc = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    order = np.argsort([len(e) for e in enc], kind="stable")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    dev_ = next(model.parameters()).device
    z = np.zeros(len(prompts))
    i = 0
    with torch.inference_mode():
        while i < len(order):
            j = i + 1
            while j < len(order) and j - i < max_bs and (j - i + 1) * len(enc[order[j]]) <= budget:
                j += 1
            idx = order[i:j]
            L = max(len(enc[t]) for t in idx)
            x = torch.full((len(idx), L), pad, dtype=torch.long)
            m = torch.zeros((len(idx), L), dtype=torch.long)
            for r, t in enumerate(idx):
                x[r, L - len(enc[t]):] = torch.tensor(enc[t])
                m[r, L - len(enc[t]):] = 1
            try:
                lg = model(input_ids=x.to(dev_), attention_mask=m.to(dev_), logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                lg = model(input_ids=x.to(dev_), attention_mask=m.to(dev_)).logits[:, -1, :]
            z[idx] = (lg[:, ids01[1]].float() - lg[:, ids01[0]].float()).cpu().numpy()
            i = j
    return z


def score(a):
    import contextlib

    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel

    from genelens.hf_scoring import label_token_ids
    OUT.mkdir(parents=True, exist_ok=True)
    train, dev = load()
    d = json.loads((OUT / "design.json").read_text())
    sel = np.array(d["dev_idx"])
    rows = dev.loc[sel].reset_index(drop=True)
    nn_idx = np.load(OUT / "neighbours.npz")["nn_idx"]
    model, tok = FastLanguageModel.from_pretrained(a.adapter, max_seq_length=a.max_seq, dtype=None,
                                                   load_in_4bit=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    ids01 = label_token_ids(tok)
    FastLanguageModel.for_inference(model)
    ctx = model.disable_adapter if a.kind == "base" else contextlib.nullcontext
    names = [s for s in strategies() if (a.only is None or s in a.only)]
    for name in names:
        f = OUT / f"{a.kind}__{name}.csv"
        if f.exists():
            print("skip (exists)", f.name, flush=True)
            continue
        t0 = time.time()
        pr = make_prompts(name, train, rows, nn_idx)
        with ctx():
            z = score_prompts(model, tok, pr, ids01)
        pd.DataFrame({"dev_idx": sel, "label": rows.label.values, "z": z}).to_csv(f, index=False)
        m = classification_metrics(rows.label, (z > 0).astype(int), z)
        print(f"{a.kind} {name}: mcc={m['mcc']:.4f} acc={m['accuracy']:.4f} auroc={m['auroc']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if name == "zero":  # sanity gates against stored measurements
            if a.kind == "tuned":
                ref = pd.read_csv(RUN1_DEV).z.values[sel]
                agree = float(np.mean((ref > 0) == (z > 0)))
                print("GATE tuned zero vs stored run1 dev z: agreement", agree,
                      "corr", float(np.corrcoef(ref, z)[0, 1]), flush=True)
                assert agree >= 0.98, "tuned zero-shot readout disagrees with stored run1 dev scores"
            else:
                print("GATE base zero-shot MCC on sample", m["mcc"], "(stored full-dev base MCC 0.087)", flush=True)
                assert abs(m["mcc"] - 0.087) < 0.06, "adapter-disabled base differs from stored base zero-shot"
    print("SCORE_DONE", a.kind, flush=True)


# ---------------------------------------------------------------- report (CPU)
def vote(nn_idx, nn_sim, tlab, k):
    w = nn_sim[:, :k].astype(float)
    return (w * tlab[nn_idx[:, :k]]).sum(1) / np.maximum(w.sum(1), 1e-12)


def metr(y, score_, thr):
    pred = (np.asarray(score_) > thr).astype(int)
    m = classification_metrics(y, pred, score_)
    ci = bootstrap_ci(y, pred, score_, reps=1000, metrics=("mcc", "accuracy"))
    return pred, {"mcc": m["mcc"], "mcc_ci95": ci["mcc"], "accuracy": m["accuracy"],
                  "acc_ci95": ci["accuracy"], "auroc": m["auroc"]}


def report():
    train, dev = load()
    d = json.loads((OUT / "design.json").read_text())
    sel = np.array(d["dev_idx"])
    y = dev.label.values[sel]
    npz = np.load(OUT / "neighbours.npz")
    tlab = train.label.values
    res: dict = {"design": {k: v for k, v in d.items() if k != "dev_idx"}, "models": {}, "knn_vote": {}}
    for k in KNN_KS:  # (c) non-LLM kNN vote
        _, m = metr(y, vote(npz["nn_idx"], npz["nn_sim"], tlab, k), 0.5)
        res["knn_vote"][f"k{k}"] = m
    for kind in ("tuned", "base"):
        zs: dict = {}
        for name in strategies():
            f = OUT / f"{kind}__{name}.csv"
            if f.exists():
                zs[name] = pd.read_csv(f).z.values
        src0 = "gpu rescoring"
        if "zero" not in zs and kind == "tuned" and RUN1_DEV.exists():
            zs["zero"] = pd.read_csv(RUN1_DEV).z.values[sel]
            src0 = "stored run1 dev_predictions_tuned.csv (no GPU rescoring yet)"
        if "zero" not in zs:
            res["models"][kind] = {"status": "NOT RUN (no scores available)"}
            continue
        for k in KNN_KS:  # (c) score blend, equal weight of standardised parts
            v = 2 * vote(npz["nn_idx"], npz["nn_sim"], tlab, k) - 1
            zs[f"blend_k{k}"] = zs["zero"] / zs["zero"].std() + v / v.std()
        ref_pred = (zs["zero"] > 0).astype(int)
        rec = {"zero_source": src0, "strategies": {}}
        for name, z in zs.items():
            pred, m = metr(y, z, 0.0)
            if name != "zero":
                dm = paired_bootstrap_delta(y, ref_pred, pred, "mcc")
                da = paired_bootstrap_delta(y, ref_pred, pred, "accuracy")
                m.update({"delta_mcc": dm["delta_b_minus_a"], "delta_mcc_ci95": dm["ci95"],
                          "delta_acc": da["delta_b_minus_a"], "delta_acc_ci95": da["ci95"],
                          "delta_ci_excludes_0": bool(dm["ci95"][0] > 0 or dm["ci95"][1] < 0)})
            m["tokens"] = d["token_lengths"].get(name)
            rec["strategies"][name] = m
        rec["missing"] = [s for s in strategies() if s not in zs]
        res["models"][kind] = rec
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.with_suffix(".json").write_text(json.dumps(res, indent=2))
    REPORT.with_suffix(".md").write_text(render(res))
    print("wrote", REPORT.with_suffix(".md"))


def ci_str(v, ci) -> str:
    return f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def render(res) -> str:
    d = res["design"]
    L = ["# In-context learning evaluation (dev only)", "",
         f"Queries: {d['n']} dev rows, stratified {d['class_counts']}, seed {d['sample_seed']}. "
         "Memory pool: `data/clean/train.csv`. The frozen test split was NOT touched. Readout = "
         "z = logit('1') - logit('0') on the single answer token; pred = z > 0. 95% CIs are stratified percentile "
         "bootstrap (1000 reps); deltas are paired stratified bootstrap (2000 reps) vs strategy `zero` of the same "
         "model. A delta counts as a gain only if its CI excludes 0 and is positive.", "",
         f"Training prompts were at most {d['train_max_prompt_tokens_run1']} tokens (max_len {d['train_max_len']}); "
         "any exemplar prompt above 256 tokens is outside what the tuned model ever saw.", "",
         f"**Arms NOT run:** {NOT_RUN}.", "",
         "## (c) kNN vote, no LLM (cosine on 3-6-mer counts, similarity-weighted)", "",
         "| k | MCC [95% CI] | accuracy [95% CI] | AUROC |", "|---|---|---|---|"]
    for k, m in res["knn_vote"].items():
        L.append(f"| {k[1:]} | {ci_str(m['mcc'], m['mcc_ci95'])} | {ci_str(m['accuracy'], m['acc_ci95'])} | "
                 f"{m['auroc']:.3f} |")
    for kind, rec in res["models"].items():
        L += ["", f"## {kind} model", ""]
        if "status" in rec:
            L += [rec["status"], ""]
            continue
        L += [f"Reference (`zero`) source: {rec['zero_source']}. Not yet scored: "
              f"{', '.join(rec['missing']) or 'none'}.", "",
              "| strategy | MCC [95% CI] | acc [95% CI] | dMCC vs zero [95% CI] | dAcc | tokens median/max | "
              "rows >256 tok |", "|---|---|---|---|---|---|---|"]
        for name, m in rec["strategies"].items():
            t = m.get("tokens") or {}
            dm = (f"{m['delta_mcc']:+.3f} [{m['delta_mcc_ci95'][0]:+.3f}, {m['delta_mcc_ci95'][1]:+.3f}]"
                  if "delta_mcc" in m else "-")
            da = f"{m['delta_acc']:+.3f}" if "delta_acc" in m else "-"
            tk = f"{t['median']}/{t['max']}" if t else "-"
            ov = f"{t['frac_over_256']:.0%}" if t else "-"
            L.append(f"| {name} | {ci_str(m['mcc'], m['mcc_ci95'])} | {ci_str(m['accuracy'], m['acc_ci95'])} | "
                     f"{dm} | {da} | {tk} | {ov} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "score", "report"])
    ap.add_argument("--adapter", default="/content/run1/adapter")
    ap.add_argument("--kind", choices=["tuned", "base"], default="tuned")
    ap.add_argument("--max_seq", type=int, default=2048)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    if a.stage == "prepare":
        prepare()
    elif a.stage == "report":
        report()
    else:
        score(a)


if __name__ == "__main__":
    main()
