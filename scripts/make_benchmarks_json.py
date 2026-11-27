"""Build desktop/resources/benchmarks.json from MEASURED report files only (schemaVersion 3).

Reads  benchmarks/reports/final_comparison.json, seed_summary{,_v2}.json, hf/*_metrics.json, gguf/*_metrics.json,
       benchmarks/predictions/** (through scripts/figdata.py, which re-computes and ASSERTS every metric),
       experiments/finetuning/run*/ (run manifests, train logs, dev predictions), releases/evidence/windows/*.json,
       benchmarks/reports/{incontext_eval,prefilter_eval,adaptation_eval}.json, benchmarks/reports/token_counts_v2.json.
Refuses to write measured=true if the required inputs are missing. Deterministic: no wall-clock time is written.

Schema v3 keeps every v1/v2-schema field the app reads (rows, quantization, systems, curves, calibration, parity, training,
failure, controls, engine ...; 'tuned*' ids still mean the v1 raw-input recipe) and ADDS:
  models        both recipes (per-seed rows, means, SD), paired deltas, dev acceptance, hardware-control status, speed ratio, tokens,
                v2 quantization (what exists), robustness, stages, caveats
  pairedV2, calibrationV2, controlsV2, parityV2, didNotWork, engine.{cpuV2,stressV2}; systems gain tuned_v2* (and the control when present);
  failure rows gain a `v2` stat; training runs gain `recipe`.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rep = ROOT / "benchmarks" / "reports"
src = rep / "final_comparison.json"
if not src.exists():
    sys.exit("final_comparison.json missing: run ml/evaluation/compare_final.py first")
if not (rep / "seed_summary_v2.json").exists():
    sys.exit("seed_summary_v2.json missing: run ml/evaluation/seed_summary_v2.py first")
fc = json.loads(src.read_text(encoding="utf-8-sig"))

rows = []
for name, m in fc["systems"].items():
    if name.startswith("GGUF"):
        continue
    rows.append({"model": name, "split": "test", "n": m["n"], "mcc": m["mcc"], "mccCi": m["ci95"]["mcc"],
                 "accuracy": m["accuracy"], "macroF1": m["macro_f1"], "auroc": m.get("auroc")})

# ---- chart data (curves <= 300 points, calibration bins, parity, loss curves, failure slices, optional evidence) ----
# Computed by scripts/figdata.py from the prediction CSVs / reports / logs; every recomputed metric is asserted equal to the
# stored report there. Needs numpy + pandas + scikit-learn + scipy (run through the WSL venv).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata  # noqa: E402

D = figdata.serialisable(figdata.build())


def slim_adaptation(a):
    """adaptation_eval.json is 700 KB (curves for every scenario); the app lists only its summary, so bundle the summary.
    Full file: benchmarks/reports/adaptation_eval.json. Its predictions are the v1 raw-input model's stored scores."""
    if not a:
        return a
    out = {k: v for k, v in a.items() if k != "scenarios"}
    out["scenarios"] = {name: {"synthetic": s.get("synthetic"), "description": s.get("description"), "curveEvalRows": s.get("curveEvalRows"),
                               "optimizer": {k: s["full"]["optimizer"].get(k) for k in ("status", "selected", "adopted", "mode", "verdict")}}
                        for name, s in a["scenarios"].items()}
    out["bundledAs"] = "summary only (curves omitted); the complete file is benchmarks/reports/adaptation_eval.json; evaluated on the v1 raw-input model's scores"
    return out


D["adaptation"] = slim_adaptation(D["adaptation"])

# legacy `rows` table also lists the v2 (and, when present, control) runs
for s in D["systems"]:
    if s["id"] in figdata.V2_IDS or s["id"] == figdata.CONTROL_ID:
        rows.append({"model": s["label"], "split": "test", "n": s["n"], "mcc": s["mcc"], "mccCi": s["mccCi"], "accuracy": s["accuracy"],
                     "macroF1": figdata._read_json(figdata.REP / "hf" / f"{figdata.STEMS[s['id']]}_metrics.json")["metrics"]["macro_f1"], "auroc": s["auroc"]})

quant = []
for f in sorted((rep / "gguf").glob("gguf_*_test_metrics.json")) if (rep / "gguf").exists() else []:
    j = json.loads(f.read_text(encoding="utf-8-sig"))
    q = f.name[len("gguf_"):-len("_test_metrics.json")]
    size = j.get("gguf_bytes")
    quant.append({"quant": q, "sizeMb": round(size / 2**20) if size else None, "mcc": j["metrics"]["mcc"],
                  "agreementWithHf": (j.get("parity_vs_hf") or {}).get("prediction_agreement"),
                  # Latency is deliberately omitted: the GPU runs shared an L4 with a training job and say nothing
                  # about the CPU latency users see (measured separately: ~2.8 s/sequence on 4 CPU threads).
                  "msPerSeq": None})
by_quant = {r["quant"]: r for r in D["parity"]["rows"]}
for q in quant:
    r = by_quant.get(q["quant"])
    if r:
        q.update({"sizeBytes": r["sizeBytes"], "mccCi": r["mccCi"], "pearsonZ": r["pearsonZ"], "maxAbsDz": r["maxAbsDz"]})
cpu = (D.get("engine") or {}).get("cpu")
for q in quant:
    # The only v1 CPU latency we have measured is the shipped Q5_K_M on Windows (releases/evidence/windows/engine_eval_q5km_tuned.json).
    if q["quant"] == "Q5_K_M" and cpu and cpu.get("msPerSeq"):
        q["msPerSeq"] = cpu["msPerSeq"]
        q["msPerSeqNote"] = f"CPU, {cpu.get('threads')} threads, n={cpu.get('n')}, Windows x64"

stamp = max(datetime.fromisoformat(fc["generatedAt"]), datetime.fromisoformat(figdata.seeds_v2()["generatedAt"])).isoformat()
M = D["models"]
v2, v1 = M["recipes"][0], M["recipes"][1]
out = {
    "schemaVersion": 3,
    "measured": True,
    "source": "benchmarks/reports/final_comparison.json, seed_summary.json, seed_summary_v2.json and reports/hf/*.json (frozen GUE prom_core_all test split)",
    "generatedAt": stamp,
    "protocol": "Primary metric MCC on the published GUE prom_core_all test split (5,920 rows), each model and seed scored once. Stratified bootstrap 95% CIs. "
                f"Headline: Qwen3-4B-Base + LoRA fed spaced input (v2, one token per base), three seeds, mean MCC {v2['mccMean']:.3f}. "
                f"Baseline recipe: the same model fed raw input (v1), three seeds, mean MCC {v1['mccMean']:.3f}.",
    "caveats": M["caveats"],
    "rows": rows,
    "quantization": quant,
    # --- chart sections (all optional for older readers) ---
    "systems": D["systems"],
    "literature": D["literature"],
    "paired": D["paired"],
    "pairedV2": D["pairedV2"],
    "seeds": D["seeds"],
    "curves": D["curves"],
    "calibration": D["calibration"],
    "calibrationV2": D["calibrationV2"],
    "parity": D["parity"],
    "parityV2": D["parityV2"],
    "training": D["training"],
    "failure": D["failure"],
    "controls": D["controls"],
    "controlsV2": D["controlsV2"],
    "engine": D["engine"],
    "adaptation": D["adaptation"],
    # --- schema v3 ---
    "models": M,
    "didNotWork": D["didNotWork"],
}
dst = ROOT / "desktop" / "resources" / "benchmarks.json"
dst.write_text(json.dumps(out, indent=1, sort_keys=False) + "\n", encoding="utf-8")
print("wrote", dst, len(rows), "rows,", len(quant), "quantizations; hardware control:", M["control"]["status"])
