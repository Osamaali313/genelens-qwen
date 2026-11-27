import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { BenchSchema, parseBench } from "../src/renderer/components/benchSchema";
import {
  brierScore, downsampleCurve, eceFromBins, mccFromConfusion, nearestIndex, nearestXIndex, niceTicks, precisionAtRecall, reliabilityBins,
  scaleLinear, tprAtFpr, trapezoid, wilson
} from "../src/renderer/components/chartMath";

const bench = JSON.parse(readFileSync(path.resolve(__dirname, "..", "resources", "benchmarks.json"), "utf8"));

describe("scaleLinear / niceTicks", () => {
  it("maps domain to range and inverts", () => {
    const s = scaleLinear([0, 0.8], [40, 440]);
    expect(s(0)).toBe(40);
    expect(s(0.8)).toBe(440);
    expect(s(0.4)).toBeCloseTo(240, 9);
    expect(s.invert(240)).toBeCloseTo(0.4, 9);
  });
  it("supports an inverted (y) range and a log scale", () => {
    const y = scaleLinear([0, 1], [300, 20]);
    expect(y(0)).toBe(300);
    expect(y(1)).toBe(20);
    const l = scaleLinear([0.1, 10], [0, 200], true);
    expect(l(1)).toBeCloseTo(100, 9);
    expect(l.invert(100)).toBeCloseTo(1, 9);
  });
  it("does not divide by zero on a flat domain", () => {
    expect(scaleLinear([1, 1], [0, 100])(1)).toBe(50);
  });
  it("gives round ticks that stay inside the domain", () => {
    expect(niceTicks(0, 0.8, 4)).toEqual([0, 0.2, 0.4, 0.6, 0.8]);
    expect(niceTicks(0, 1, 5)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
    const t = niceTicks(0.64, 0.7, 6);
    expect(t[0]).toBeGreaterThanOrEqual(0.64);
    expect(t[t.length - 1]).toBeLessThanOrEqual(0.7 + 1e-9);
  });
});

describe("downsampleCurve", () => {
  const arc = Array.from({ length: 1000 }, (_, k) => [Math.cos((k / 999) * Math.PI / 2), Math.sin((k / 999) * Math.PI / 2)]);
  it("returns the input unchanged when it already fits", () => {
    const small = [[0, 0], [1, 1]];
    expect(downsampleCurve(small, 300)).toEqual(small);
  });
  it("keeps <= max points, both endpoints, and the original order", () => {
    const out = downsampleCurve(arc, 50);
    expect(out.length).toBeLessThanOrEqual(50);
    expect(out[0]).toEqual(arc[0]);
    expect(out[out.length - 1]).toEqual(arc[999]);
    const idx = out.map((p) => arc.indexOf(p));
    expect([...idx].sort((a, b) => a - b)).toEqual(idx);
  });
  it("selects exactly the rows scripts/figdata.py selects (cross-language parity)", () => {
    const expected = [0, 21, 41, 62, 82, 102, 123, 143, 164, 184, 204, 225, 245, 266, 286, 306, 327, 347, 367, 388, 408, 429, 449, 469, 490, 510, 531, 551, 571, 592, 612, 633, 653, 673, 694, 714, 734, 755, 775, 796, 816, 836, 857, 877, 898, 918, 938, 959, 979, 999];
    expect(downsampleCurve(arc, 50).map((p) => Math.round((Math.acos(p[0]!) / (Math.PI / 2)) * 999))).toEqual(expected);
  });
  it("preserves the area under a ROC-like curve", () => {
    const roc = Array.from({ length: 5000 }, (_, i) => { const x = i / 4999; return [x, Math.sqrt(x)]; });
    expect(Math.abs(trapezoid(downsampleCurve(roc, 300)) - trapezoid(roc))).toBeLessThan(2e-3);
  });
  it("handles a degenerate (zero-length) curve", () => {
    expect(downsampleCurve(Array.from({ length: 400 }, () => [1, 1]), 300)).toHaveLength(2);
  });
});

describe("nearest point + curve read-outs", () => {
  it("finds the closest point in 2D and by x", () => {
    expect(nearestIndex([0, 10, 20], [0, 10, 20], 12, 9)).toBe(1);
    expect(nearestIndex([], [], 1, 1)).toBe(-1);
    expect(nearestXIndex([0, 5, 9], 7)).toBe(1);
  });
  it("reads TPR at an FPR and precision at a recall from step curves", () => {
    const roc = [[0, 0], [0.1, 0.6], [0.1, 0.7], [0.3, 0.9], [1, 1]];
    expect(tprAtFpr(roc, 0.1)).toBe(0.7);
    expect(tprAtFpr(roc, 0.05)).toBe(0);
    const pr = [[0, 1], [0.5, 0.9], [0.8, 0.8], [1, 0.5]];
    expect(precisionAtRecall(pr, 0.6)).toBe(0.8);
  });
});

describe("reliability bins / ECE / Brier", () => {
  it("bins with the scikit-learn edge convention and computes ECE by hand", () => {
    const p = [0.05, 0.05, 0.5, 0.95, 0.95, 1.0];
    const y = [0, 1, 1, 1, 1, 1];
    const bins = reliabilityBins(p, y, 10);
    expect(bins).toHaveLength(10);
    expect(bins.reduce((s, b) => s + b.n, 0)).toBe(6);
    expect(bins[0]!.n).toBe(2);
    expect(bins[4]!.n).toBe(1); // exactly 0.5 falls in the lower-middle bin, as in scikit-learn
    expect(bins[9]!.n).toBe(3); // 1.0 stays in the last bin
    const ece = eceFromBins(bins);
    // bin0: |0.5-0.05|*2/6, bin4: |1-0.5|*1/6, bin9: |1-0.9667|*3/6
    expect(ece).toBeCloseTo((0.45 * 2 + 0.5 * 1 + (1 - (0.95 + 0.95 + 1) / 3) * 3) / 6, 9);
  });
  it("has zero ECE for a perfectly calibrated bin and ignores empty bins", () => {
    const bins = reliabilityBins([0.25, 0.25, 0.25, 0.25], [1, 0, 0, 0], 10);
    expect(eceFromBins(bins)).toBeCloseTo(0, 12);
    expect(bins.filter((b) => b.n === 0).every((b) => b.meanP === null)).toBe(true);
  });
  it("computes the Brier score", () => {
    expect(brierScore([0.5, 0.5], [1, 0])).toBeCloseTo(0.25, 12);
    expect(brierScore([1, 0], [1, 0])).toBe(0);
  });
  it("Wilson interval brackets the estimate and shrinks with n", () => {
    const [lo, hi] = wilson(50, 100);
    expect(lo).toBeLessThan(0.5);
    expect(hi).toBeGreaterThan(0.5);
    const [lo2, hi2] = wilson(500, 1000);
    expect(hi2 - lo2).toBeLessThan(hi - lo);
    expect(wilson(0, 0)).toEqual([0, 1]);
  });
  it("reproduces the bundled calibration summary from its own bins", () => {
    const cal = bench.calibration;
    expect(Math.abs(eceFromBins(cal.bins) - cal.ece)).toBeLessThan(1e-9);
  });
});

describe("mccFromConfusion", () => {
  it("matches the stored MCC of every bundled system", () => {
    for (const s of bench.systems) {
      const m = mccFromConfusion(s.confusion);
      expect(m === null ? 0 : m).toBeCloseTo(s.mcc, 9);
    }
  });
  it("is undefined (null) when a class is never predicted", () => {
    expect(mccFromConfusion({ tp: 0, fp: 0, tn: 5, fn: 5 })).toBeNull();
  });
});

describe("benchmarks.json schema", () => {
  it("parses the bundled file and keeps the v1 fields the app already reads", () => {
    const r = parseBench(bench);
    expect(r.ok, r.ok ? "" : r.error).toBe(true);
    expect(bench.measured).toBe(true);
    expect(bench.rows.length).toBeGreaterThan(0);
    expect(bench.quantization.length).toBe(5);
  });
  it("keeps every curve within 300 points and inside the unit square", () => {
    for (const kind of ["roc", "pr"] as const) {
      for (const pts of Object.values<number[][]>(bench.curves[kind])) {
        expect(pts.length).toBeLessThanOrEqual(300);
        for (const p of pts) { expect(p[0]).toBeGreaterThanOrEqual(0); expect(p[0]).toBeLessThanOrEqual(1); expect(p[1]).toBeGreaterThanOrEqual(0); expect(p[1]).toBeLessThanOrEqual(1); }
      }
    }
  });
  it("loss curves are logged within 2 epochs and every parity quant has a scatter", () => {
    for (const r of bench.training.runs) { expect(r.train.length).toBeLessThanOrEqual(300); expect(r.eval.at(-1)[0]).toBeLessThanOrEqual(2.0001); }
    for (const q of bench.parity.rows) expect(bench.parity.scatter[q.quant].length).toBeLessThanOrEqual(300);
  });
  it("an old v1-only bundle still validates (chart sections are optional)", () => {
    const v1 = { measured: true, rows: bench.rows, quantization: bench.quantization.map((q: Record<string, unknown>) => ({ quant: q.quant, sizeMb: q.sizeMb, mcc: q.mcc })) };
    expect(BenchSchema.safeParse(v1).success).toBe(true);
  });
  it("accepts the optional evidence sections when present (synthetic objects built here, never written to disk)", () => {
    const withEvidence = {
      ...bench,
      controls: { perClass: 60, passed: true, results: [{ key: "orig", label: "Original", n: 120, mcc: 0.5, ci: [0.4, 0.6], accuracy: 0.8, fractionPredictedPositive: 0.5 }, { key: "shuffled", label: "Shuffled", n: 120, mcc: 0.1, ci: null, accuracy: 0.55, fractionPredictedPositive: 0.6, agreementWithOrig: 0.5 }] },
      adaptation: { anything: 1, nested: { a: [1, 2] } }
    };
    expect(parseBench(withEvidence).ok).toBe(true);
    expect(parseBench({ ...bench, controls: null, engine: null, adaptation: null }).ok).toBe(true);
  });
  it("rejects malformed data instead of rendering it", () => {
    expect(parseBench({ measured: "yes" }).ok).toBe(false);
    expect(parseBench({ measured: true, curves: { labels: {}, roc: { a: [[0, "x", null]] }, pr: {}, areas: {}, prevalence: 0.5 } }).ok).toBe(false);
    expect(parseBench(null).ok).toBe(false);
  });
});
