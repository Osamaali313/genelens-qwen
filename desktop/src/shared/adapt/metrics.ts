/**
 * Metrics, stratified bootstrap CIs, exact McNemar and paired bootstrap of metric deltas.
 * Ported from ml/genelens/metrics.py (same estimators: stratified percentile bootstrap, exact two-sided McNemar,
 * paired stratified bootstrap of metric(B) - metric(A)) plus calibration metrics the Python module does not have.
 *
 * Conventions: probabilities are P(label = 1); the decision threshold is 0.5; ECE uses 10 equal-width bins on
 * [0, 1] (fixed in advance so it cannot be tuned); log-loss clips probabilities at 1e-15.
 */
import { deriveSeed, makeRng } from "./rng";

export const ECE_BINS = 10;
const LOG_EPS = 1e-15;

export interface BinaryMetrics {
  n: number;
  mcc: number;
  accuracy: number;
  auroc: number;
  ece: number;
  brier: number;
  logLoss: number;
}
export type MetricName = keyof Omit<BinaryMetrics, "n">;
export const METRIC_NAMES: MetricName[] = ["mcc", "accuracy", "auroc", "ece", "brier", "logLoss"];
/** For these, a decrease is an improvement. */
export const LOWER_IS_BETTER: Record<MetricName, boolean> = {
  mcc: false, accuracy: false, auroc: false, ece: true, brier: true, logLoss: true
};

export function confusion(y: ArrayLike<number>, p: ArrayLike<number>): { tp: number; tn: number; fp: number; fn: number } {
  let tp = 0, tn = 0, fp = 0, fn = 0;
  for (let i = 0; i < y.length; i++) {
    const pred = p[i] > 0.5 ? 1 : 0;
    if (y[i] === 1) { if (pred === 1) tp++; else fn++; }
    else if (pred === 1) fp++; else tn++;
  }
  return { tp, tn, fp, fn };
}

export function mccFromCounts(tp: number, tn: number, fp: number, fn: number): number {
  const denom = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
  return denom === 0 ? 0 : (tp * tn - fp * fn) / denom;
}

/** AUROC = P(score_pos > score_neg) + 0.5 P(tie), via mid-ranks (identical to sklearn's roc_auc_score). NaN if one class is empty. */
export function auroc(y: ArrayLike<number>, s: ArrayLike<number>): number {
  // Sort positives and negatives separately with the native typed-array sort (fast inside bootstrap loops), then count
  // concordant pairs with a two-pointer sweep; ties count one half. Equal to the mid-rank formula / sklearn.
  const n = y.length;
  let nPos = 0;
  for (let i = 0; i < n; i++) if (y[i] === 1) nPos++;
  const nNeg = n - nPos;
  if (nPos === 0 || nNeg === 0) return NaN;
  const pos = new Float64Array(nPos);
  const neg = new Float64Array(nNeg);
  let a = 0, b = 0;
  for (let i = 0; i < n; i++) { if (y[i] === 1) pos[a++] = s[i]; else neg[b++] = s[i]; }
  pos.sort();
  neg.sort();
  let less = 0; // negatives strictly below the current positive
  let lessEq = 0; // negatives at or below it
  let wins = 0;
  for (let i = 0; i < nPos; i++) {
    const v = pos[i];
    while (less < nNeg && neg[less] < v) less++;
    if (lessEq < less) lessEq = less;
    while (lessEq < nNeg && neg[lessEq] <= v) lessEq++;
    wins += less + 0.5 * (lessEq - less);
  }
  return wins / (nPos * nNeg);
}

export function brier(y: ArrayLike<number>, p: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < y.length; i++) s += (p[i] - y[i]) ** 2;
  return s / y.length;
}

export function logLoss(y: ArrayLike<number>, p: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < y.length; i++) {
    const q = Math.min(1 - LOG_EPS, Math.max(LOG_EPS, p[i]));
    s -= y[i] === 1 ? Math.log(q) : Math.log(1 - q);
  }
  return s / y.length;
}

export interface CalibrationBin {
  lo: number;
  hi: number;
  count: number;
  meanP: number;
  meanY: number;
}

export function calibrationBins(y: ArrayLike<number>, p: ArrayLike<number>, bins = ECE_BINS): CalibrationBin[] {
  const cnt = new Array<number>(bins).fill(0);
  const sp = new Array<number>(bins).fill(0);
  const sy = new Array<number>(bins).fill(0);
  for (let i = 0; i < y.length; i++) {
    const b = Math.min(bins - 1, Math.max(0, Math.floor(p[i] * bins)));
    cnt[b]++;
    sp[b] += p[i];
    sy[b] += y[i];
  }
  return cnt.map((c, b) => ({ lo: b / bins, hi: (b + 1) / bins, count: c, meanP: c ? sp[b] / c : 0, meanY: c ? sy[b] / c : 0 }));
}

export function ece(y: ArrayLike<number>, p: ArrayLike<number>, bins = ECE_BINS): number {
  const n = y.length;
  if (n === 0) return NaN;
  let s = 0;
  for (const b of calibrationBins(y, p, bins)) if (b.count) s += (b.count / n) * Math.abs(b.meanY - b.meanP);
  return s;
}

export function evaluateBinary(y: ArrayLike<number>, p: ArrayLike<number>): BinaryMetrics {
  const c = confusion(y, p);
  const n = y.length;
  return {
    n,
    mcc: mccFromCounts(c.tp, c.tn, c.fp, c.fn),
    accuracy: (c.tp + c.tn) / n,
    auroc: auroc(y, p),
    ece: ece(y, p),
    brier: brier(y, p),
    logLoss: logLoss(y, p)
  };
}

/** Stratified resample (with replacement within each class), written into `out` as row indices. */
function stratifiedResample(pos: Int32Array, neg: Int32Array, rng: () => number, out: Int32Array): void {
  let o = 0;
  for (let i = 0; i < pos.length; i++) out[o++] = pos[Math.floor(rng() * pos.length)];
  for (let i = 0; i < neg.length; i++) out[o++] = neg[Math.floor(rng() * neg.length)];
}

function classIndices(y: ArrayLike<number>): { pos: Int32Array; neg: Int32Array } {
  const pos: number[] = [];
  const neg: number[] = [];
  for (let i = 0; i < y.length; i++) (y[i] === 1 ? pos : neg).push(i);
  return { pos: Int32Array.from(pos), neg: Int32Array.from(neg) };
}

export function percentile(sorted: number[], q: number): number {
  // numpy default (linear interpolation) so CIs match the Python reports.
  if (!sorted.length) return NaN;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

export interface Interval {
  lo: number;
  hi: number;
}
export type MetricsWithCi = BinaryMetrics & { ci: Record<MetricName, Interval> };

function emptySamples(): Record<MetricName, number[]> {
  return { mcc: [], accuracy: [], auroc: [], ece: [], brier: [], logLoss: [] };
}

/** Stratified percentile bootstrap 95% CIs for every metric. */
export function bootstrapCis(y: ArrayLike<number>, p: ArrayLike<number>, opts: { reps?: number; seed?: number } = {}): MetricsWithCi {
  const reps = opts.reps ?? 1000;
  const seed = opts.seed ?? 3407;
  const point = evaluateBinary(y, p);
  const { pos, neg } = classIndices(y);
  const n = y.length;
  const rng = makeRng(deriveSeed(seed, 1));
  const idx = new Int32Array(n);
  const yy = new Float64Array(n);
  const pp = new Float64Array(n);
  const samples = emptySamples();
  for (let r = 0; r < reps; r++) {
    stratifiedResample(pos, neg, rng, idx);
    for (let i = 0; i < n; i++) { yy[i] = y[idx[i]]; pp[i] = p[idx[i]]; }
    const m = evaluateBinary(yy, pp);
    for (const k of METRIC_NAMES) samples[k].push(m[k]);
  }
  const ci = {} as Record<MetricName, Interval>;
  for (const k of METRIC_NAMES) {
    const v = samples[k].filter((x) => !Number.isNaN(x)).sort((a, b) => a - b);
    ci[k] = { lo: percentile(v, 0.025), hi: percentile(v, 0.975) };
  }
  return { ...point, ci };
}

export interface DeltaCi {
  delta: number; // metric(B) - metric(A)
  lo: number;
  hi: number;
}

/** Paired stratified bootstrap of metric(B) - metric(A): the same resampled rows are used for both systems. */
export function pairedDeltas(y: ArrayLike<number>, pA: ArrayLike<number>, pB: ArrayLike<number>, opts: { reps?: number; seed?: number } = {}): Record<MetricName, DeltaCi> {
  const reps = opts.reps ?? 1000;
  const seed = opts.seed ?? 3407;
  const a0 = evaluateBinary(y, pA);
  const b0 = evaluateBinary(y, pB);
  const { pos, neg } = classIndices(y);
  const n = y.length;
  const rng = makeRng(deriveSeed(seed, 2));
  const idx = new Int32Array(n);
  const yy = new Float64Array(n);
  const aa = new Float64Array(n);
  const bb = new Float64Array(n);
  const samples = emptySamples();
  for (let r = 0; r < reps; r++) {
    stratifiedResample(pos, neg, rng, idx);
    for (let i = 0; i < n; i++) { const j = idx[i]; yy[i] = y[j]; aa[i] = pA[j]; bb[i] = pB[j]; }
    const ma = evaluateBinary(yy, aa);
    const mb = evaluateBinary(yy, bb);
    for (const k of METRIC_NAMES) samples[k].push(mb[k] - ma[k]);
  }
  const out = {} as Record<MetricName, DeltaCi>;
  for (const k of METRIC_NAMES) {
    const v = samples[k].filter((x) => !Number.isNaN(x)).sort((a, b) => a - b);
    out[k] = { delta: b0[k] - a0[k], lo: percentile(v, 0.025), hi: percentile(v, 0.975) };
  }
  return out;
}

/** log of the binomial coefficient by summation (n is at most a few thousand). */
function logChoose(n: number, k: number): number {
  let s = 0;
  const kk = Math.min(k, n - k);
  for (let i = 1; i <= kk; i++) s += Math.log((n - kk + i) / i);
  return s;
}

/** Exact two-sided McNemar on paired correctness: scipy binomtest(min(b01, b10), n, 0.5).pvalue. */
export function mcnemarExact(y: ArrayLike<number>, pA: ArrayLike<number>, pB: ArrayLike<number>): { aOnlyCorrect: number; bOnlyCorrect: number; pValue: number } {
  let b01 = 0, b10 = 0;
  for (let i = 0; i < y.length; i++) {
    const aOk = (pA[i] > 0.5 ? 1 : 0) === y[i];
    const bOk = (pB[i] > 0.5 ? 1 : 0) === y[i];
    if (aOk && !bOk) b01++;
    else if (!aOk && bOk) b10++;
  }
  const n = b01 + b10;
  if (n === 0) return { aOnlyCorrect: b01, bOnlyCorrect: b10, pValue: 1 };
  const k = Math.min(b01, b10);
  // Two-sided p for p0 = 0.5 is min(1, 2 * P(X <= k)).
  let tail = 0;
  for (let j = 0; j <= k; j++) tail += Math.exp(logChoose(n, j) - n * Math.LN2);
  return { aOnlyCorrect: b01, bOnlyCorrect: b10, pValue: Math.min(1, 2 * tail) };
}
