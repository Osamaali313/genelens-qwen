/**
 * The bundled desktop/resources/benchmarks.json must equal the measured files it is generated from (scripts/make_benchmarks_json.py).
 * These tests read the report files on disk and compare; if a report changes (or the hardware-control files appear) and the bundle was not
 * regenerated, they fail and say which command to run. They read existing files only; nothing is scored.
 */
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(__dirname, "..", "..");
const read = (...p: string[]) => JSON.parse(readFileSync(path.join(ROOT, ...p), "utf8").replace(/^﻿/, ""));
const bundle = read("desktop", "resources", "benchmarks.json");
const hfMetrics = (stem: string) => read("benchmarks", "reports", "hf", `${stem}_metrics.json`).metrics;
const REGEN = "regenerate with: python scripts/make_figures.py && python scripts/make_benchmarks_json.py";

describe("benchmarks.json equals the measured report files", () => {
  it("is a measured, schema-v3 bundle with the models section", () => {
    expect(bundle.measured).toBe(true);
    expect(bundle.schemaVersion).toBe(3);
    expect(bundle.models.primary).toBe("v2");
    expect(bundle.models.recipes.map((r: { id: string }) => r.id)).toEqual(["v2", "v1"]);
  });
  it("every per-seed row equals its metrics report (MCC and CI), for both recipes", () => {
    const stems: Record<string, string> = { tuned: "tuned_test", tuned_s1: "tuned_test_s1", tuned_s2: "tuned_test_s2", tuned_v2: "tuned_v2_test", tuned_v2_s1: "tuned_v2_test_s1", tuned_v2_s2: "tuned_v2_test_s2" };
    for (const rc of bundle.models.recipes) {
      for (const run of rc.runs) {
        const m = hfMetrics(stems[run.systemId]!);
        expect(run.mcc, `${run.systemId}: ${REGEN}`).toBe(m.mcc);
        // The v1 primary run's interval is the one in final_comparison.json (the figures and README quote it); its per-run report holds a
        // second bootstrap of the same rows that differs in the third decimal. Every other run uses its own per-run report.
        const fc = read("benchmarks", "reports", "final_comparison.json").systems["qwen3-4b + LoRA (HF bf16)"];
        expect(run.ci).toEqual(run.systemId === "tuned" ? fc.ci95.mcc : m.ci95.mcc);
        const sys = bundle.systems.find((s: { id: string }) => s.id === run.systemId);
        expect(sys.confusion).toEqual(m.confusion);
      }
    }
  });
  it("recipe means, SDs and the pooled paired delta equal seed_summary_v2.json", () => {
    const sd = read("benchmarks", "reports", "seed_summary_v2.json");
    const [v2, v1] = bundle.models.recipes;
    expect(v2.mccMean).toBeCloseTo(sd.mcc_mean, 12);
    expect(v2.mccSd).toBeCloseTo(sd.mcc_sd_sample, 12);
    expect(v1.mccMean).toBeCloseTo(sd.run1_mcc_mean, 12);
    expect(v1.mccSd).toBeCloseTo(sd.run1_mcc_sd_sample, 12);
    expect(bundle.models.paired.pooled.delta).toBeCloseTo(sd.paired_pooled_mean.delta_v2_mean_minus_run1_mean, 12);
    expect(bundle.models.paired.pooled.ci).toEqual(sd.paired_pooled_mean.ci95);
    expect(bundle.models.paired.weakestV2VsStrongestV1.delta).toBeCloseTo(sd.conservative.delta, 12);
    bundle.models.paired.perSeed.forEach((p: { delta: number; ci: number[] }, i: number) => {
      expect(p.delta).toBeCloseTo(sd.paired_vs_run1_same_seed[i].delta_v2_minus_run1, 12);
      expect(p.ci).toEqual(sd.paired_vs_run1_same_seed[i].ci95);
    });
  });
  it("the speed block equals the speed-comparison evidence file", () => {
    const ev = read("releases", "evidence", "windows", "speed_comparison_v2spaced_vs_run1.json");
    expect(bundle.models.speed.ratio).toBe(ev.ratioV2OverRun1.meanOfMeans);
    expect(bundle.models.speed.adjacentPairs).toEqual([ev.ratioV2OverRun1.adjacentPairA, ev.ratioV2OverRun1.adjacentPairB]);
    expect(bundle.models.speed.promptTokenRatio).toBe(ev.promptTokenRatio);
  });
  it("the hardware control is bundled as present exactly when its prediction and report files exist, else as pending", () => {
    const files = [path.join(ROOT, "benchmarks", "predictions", "hf", "tuned_raw_a100_test_predictions.csv"), path.join(ROOT, "benchmarks", "reports", "hf", "tuned_raw_a100_test_metrics.json")];
    const present = files.every((f) => existsSync(f));
    expect(bundle.models.control.status, `${REGEN}`).toBe(present ? "present" : "pending");
    expect(bundle.systems.some((s: { id: string }) => s.id === "tuned_raw_a100")).toBe(present);
    if (present) {
      const m = hfMetrics("tuned_raw_a100_test");
      expect(bundle.models.control.result.mcc).toBe(m.mcc);
      expect(bundle.models.control.recipeEffectOnMatchedHardware.ci).toHaveLength(2);
    } else {
      expect(bundle.models.control.result).toBeNull();
      expect(bundle.models.control.hardwareEffect).toBeNull();
    }
  });
  it("the token counts equal benchmarks/reports/token_counts_v2.json and the engine's own medians (77 raw, 110 spaced)", () => {
    const tk = read("benchmarks", "reports", "token_counts_v2.json");
    expect(bundle.models.tokens.formats.raw.promptTokens).toEqual(tk.formats.raw.promptTokens);
    expect(bundle.models.tokens.formats.spaced.promptTokens.median).toBe(110);
    expect(bundle.models.tokens.formats.raw.promptTokens.median).toBe(77);
  });
  it("the bundle is small enough to ship (adaptation curves are summarised, not embedded)", () => {
    expect(readFileSync(path.join(ROOT, "desktop", "resources", "benchmarks.json")).length).toBeLessThan(400_000);
  });
});
