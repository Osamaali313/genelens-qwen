/**
 * Numerical cross-checks of src/shared/adapt against scikit-learn / scipy / ml.genelens.metrics.
 * Reference numbers come from tests/fixtures/adapt_make_fixtures.py (committed output: adapt_sklearn.json).
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { applyIsotonic, applyPlatt, fitIsotonic, fitPlatt } from "../src/shared/adapt/calibration";
import { headFeatures } from "../src/shared/adapt/features";
import { applyScaler, decision, fitLogistic, fitScaler, sigmoid } from "../src/shared/adapt/logistic";
import { auroc, bootstrapCis, brier, ece, evaluateBinary, logLoss, mcnemarExact, pairedDeltas } from "../src/shared/adapt/metrics";
import { balancedWeights } from "../src/shared/adapt/logistic";

interface LrCase { X: number[][]; y: number[]; C: number; class_weight: string; coef: number[]; intercept: number; proba: number[] }
interface MaskedCase { X: number[][]; y: number[]; C: number; pen0: number; coef: number[]; intercept: number }
interface Fixtures {
  logistic: LrCase[];
  logistic_masked: MaskedCase[];
  platt: { z: number[]; y: number[]; a: number; b: number; p: number[] };
  isotonic: { x: number[]; y: number[]; x_thresholds: number[]; y_thresholds: number[]; grid: number[]; pred: number[] };
  metrics: { y: number[]; p: number[]; mcc: number; accuracy: number; auroc: number; brier: number; log_loss: number; ece: number };
  mcnemar: { y: number[]; a: number[]; b: number[]; a_only_correct: number; b_only_correct: number; p_value: number }[];
  scipy_binom_check: { k: number; n: number; p: number }[];
  bootstrap: { y: number[]; a: number[]; b: number[]; paired_mcc: { delta_b_minus_a: number; ci95: [number, number] }; ci_mcc: [number, number] };
  features: { seq: string; plain: number[]; rc: number[]; plain2: number[] }[];
}
const F = JSON.parse(readFileSync(path.join(__dirname, "fixtures", "adapt_sklearn.json"), "utf8")) as Fixtures;

const flat = (X: number[][]) => Float64Array.from(X.flat());
const maxAbsDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };

describe("logistic regression matches scikit-learn", () => {
  it.each(F.logistic.map((c, i) => [i, c] as const))("case %i: coefficients, intercept and probabilities", (_i, c) => {
    const n = c.X.length, d = c.X[0].length;
    const X = flat(c.X);
    const sc = fitScaler(X, n, d);
    const Xs = applyScaler(X, n, d, sc);
    const sw = c.class_weight === "balanced" ? balancedWeights(c.y) : undefined;
    const fit = fitLogistic(Xs, c.y, n, d, { C: c.C, pen: new Float64Array(d).fill(1), sampleWeight: sw });
    expect(fit.converged).toBe(true);
    expect(maxAbsDiff(fit.coef, c.coef)).toBeLessThan(1e-5);
    expect(Math.abs(fit.intercept - c.intercept)).toBeLessThan(1e-5);
    const p = decision(Xs, n, d, fit.coef, fit.intercept).map(sigmoid);
    expect(maxAbsDiff(p, c.proba)).toBeLessThan(1e-6);
  });
  it.each(F.logistic_masked.map((c, i) => [i, c] as const))("per-column penalty (nearly unpenalised score column) matches scipy BFGS, case %i", (_i, c) => {
    const n = c.X.length, d = c.X[0].length;
    const pen = new Float64Array(d).fill(1);
    pen[0] = c.pen0;
    const fit = fitLogistic(flat(c.X), c.y, n, d, { C: c.C, pen });
    expect(maxAbsDiff(fit.coef, c.coef)).toBeLessThan(1e-4);
    expect(Math.abs(fit.intercept - c.intercept)).toBeLessThan(1e-4);
  });
  it("is deterministic (bit-identical on repeat)", () => {
    const c = F.logistic[0];
    const n = c.X.length, d = c.X[0].length;
    const run = () => fitLogistic(flat(c.X), c.y, n, d, { C: 0.3, pen: new Float64Array(d).fill(1) });
    expect(Array.from(run().coef)).toEqual(Array.from(run().coef));
  });
});

describe("calibrators match scikit-learn", () => {
  it("Platt scaling = unpenalised logistic on z", () => {
    const f = fitPlatt(F.platt.z, F.platt.y);
    expect(Math.abs(f.a - F.platt.a)).toBeLessThan(1e-4);
    expect(Math.abs(f.b - F.platt.b)).toBeLessThan(1e-4);
    expect(maxAbsDiff(F.platt.z.map((z) => applyPlatt(f, z)), F.platt.p)).toBeLessThan(1e-5);
  });
  it("isotonic regression: thresholds and predictions (incl. ties and out-of-range clipping)", () => {
    const f = fitIsotonic(F.isotonic.x, F.isotonic.y);
    expect(f.x).toEqual(F.isotonic.x_thresholds);
    expect(maxAbsDiff(f.y, F.isotonic.y_thresholds)).toBeLessThan(1e-12);
    expect(maxAbsDiff(F.isotonic.grid.map((g) => applyIsotonic(f, g)), F.isotonic.pred)).toBeLessThan(1e-12);
  });
});

describe("metrics match scikit-learn", () => {
  const M = F.metrics;
  it("MCC, accuracy, AUROC (with ties), Brier, log-loss, ECE(10 bins)", () => {
    const e = evaluateBinary(M.y, M.p);
    expect(e.mcc).toBeCloseTo(M.mcc, 12);
    expect(e.accuracy).toBeCloseTo(M.accuracy, 12);
    expect(auroc(M.y, M.p)).toBeCloseTo(M.auroc, 12);
    expect(brier(M.y, M.p)).toBeCloseTo(M.brier, 12);
    expect(logLoss(M.y, M.p)).toBeCloseTo(M.log_loss, 10);
    expect(ece(M.y, M.p)).toBeCloseTo(M.ece, 12);
  });
  it("exact McNemar matches ml.genelens.metrics.mcnemar_exact", () => {
    for (const c of F.mcnemar) {
      const r = mcnemarExact(c.y, c.a, c.b);
      expect(r.aOnlyCorrect).toBe(c.a_only_correct);
      expect(r.bOnlyCorrect).toBe(c.b_only_correct);
      expect(r.pValue).toBeCloseTo(c.p_value, 10);
    }
  });
  it("binomial tail agrees with scipy.binomtest on direct cases", () => {
    // construct paired data with the required discordant counts: k a-only-correct, n-k b-only-correct
    for (const { k, n, p } of F.scipy_binom_check) {
      const y: number[] = [], a: number[] = [], b: number[] = [];
      for (let i = 0; i < n; i++) { y.push(1); const aOnly = i < k; a.push(aOnly ? 1 : 0); b.push(aOnly ? 0 : 1); }
      expect(mcnemarExact(y, a, b).pValue).toBeCloseTo(p, 10);
    }
  });
  it("paired bootstrap of the MCC delta: same point estimate, CI within Monte-Carlo error of the Python port", () => {
    const B = F.bootstrap;
    const d = pairedDeltas(B.y, B.a, B.b, { reps: 4000, seed: 7 }).mcc;
    expect(d.delta).toBeCloseTo(B.paired_mcc.delta_b_minus_a, 12);
    expect(Math.abs(d.lo - B.paired_mcc.ci95[0])).toBeLessThan(0.012);
    expect(Math.abs(d.hi - B.paired_mcc.ci95[1])).toBeLessThan(0.012);
  }, 60_000);
  it("stratified percentile bootstrap CI of MCC within Monte-Carlo error of the Python port", () => {
    const B = F.bootstrap;
    const r = bootstrapCis(B.y, B.b, { reps: 4000, seed: 7 }).ci.mcc;
    expect(Math.abs(r.lo - B.ci_mcc[0])).toBeLessThan(0.012);
    expect(Math.abs(r.hi - B.ci_mcc[1])).toBeLessThan(0.012);
  }, 60_000);
});

describe("features match an independent Python implementation", () => {
  it.each(F.features.map((f, i) => [i, f] as const))("sequence %i: plain, rc-pooled and kmax=2 vectors", (_i, f) => {
    expect(maxAbsDiff(headFeatures(f.seq, { kmax: 4, rcPool: false }), f.plain)).toBeLessThan(1e-12);
    expect(maxAbsDiff(headFeatures(f.seq, { kmax: 4, rcPool: true }), f.rc)).toBeLessThan(1e-12);
    expect(maxAbsDiff(headFeatures(f.seq, { kmax: 2, rcPool: false }), f.plain2)).toBeLessThan(1e-12);
  });
});
