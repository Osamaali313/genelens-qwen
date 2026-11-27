/**
 * Calibrators that map the model's raw logit z (z = logit(p1)) to a calibrated probability.
 *
 *  - Platt scaling: p = sigmoid(a*z + b), maximum likelihood (with a negligible ridge so a perfectly separable
 *    sample cannot send the slope to infinity). Two parameters, so it is the safest option for small samples.
 *  - Isotonic regression (pool-adjacent-violators): monotone step function, prediction by linear interpolation
 *    between block ends with clipping outside the fitted range, exactly like sklearn's IsotonicRegression
 *    (out_of_bounds="clip"). More flexible, needs more data; the optimizer decides between them on held-out folds.
 */
import { fitLogistic, sigmoid } from "./logistic";

export interface PlattParams {
  a: number;
  b: number;
}

/** z is clamped by the caller (|z| <= 15); here we only fit the two parameters. */
export function fitPlatt(z: ArrayLike<number>, y: ArrayLike<number>, opts: { C?: number } = {}): PlattParams {
  const n = z.length;
  const X = new Float64Array(n);
  for (let i = 0; i < n; i++) X[i] = z[i];
  // Fit on the raw z scale (no standardisation) so (a, b) are directly the Platt parameters.
  const fit = fitLogistic(X, y, n, 1, { C: opts.C ?? 1e6, pen: new Float64Array([1]) });
  return { a: fit.coef[0], b: fit.intercept };
}

export function applyPlatt(p: PlattParams, z: number): number {
  return sigmoid(p.a * z + p.b);
}

export interface IsotonicParams {
  /** Strictly increasing z thresholds. */
  x: number[];
  /** Non-decreasing calibrated probabilities at those thresholds. */
  y: number[];
}

/** Pool-adjacent-violators on points sorted by x with weights; returns block means expanded back per input point. */
function pav(values: number[], weights: number[]): number[] {
  const n = values.length;
  const mean: number[] = [];
  const wt: number[] = [];
  const cnt: number[] = [];
  for (let i = 0; i < n; i++) {
    mean.push(values[i]);
    wt.push(weights[i]);
    cnt.push(1);
    while (mean.length > 1 && mean[mean.length - 2] > mean[mean.length - 1]) {
      const m2 = mean.pop() as number, w2 = wt.pop() as number, c2 = cnt.pop() as number;
      const k = mean.length - 1;
      const w = wt[k] + w2;
      mean[k] = (mean[k] * wt[k] + m2 * w2) / w;
      wt[k] = w;
      cnt[k] += c2;
    }
  }
  const out: number[] = [];
  for (let b = 0; b < mean.length; b++) for (let c = 0; c < cnt[b]; c++) out.push(mean[b]);
  return out;
}

export function fitIsotonic(z: ArrayLike<number>, y: ArrayLike<number>): IsotonicParams {
  const n = z.length;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => z[a] - z[b] || a - b);
  // Tied z values are pooled first (their label mean, weighted by count), as sklearn does.
  const ux: number[] = [];
  const uy: number[] = [];
  const uw: number[] = [];
  for (const i of order) {
    const last = ux.length - 1;
    if (last >= 0 && ux[last] === z[i]) {
      uy[last] = (uy[last] * uw[last] + y[i]) / (uw[last] + 1);
      uw[last] += 1;
    } else {
      ux.push(z[i]);
      uy.push(y[i]);
      uw.push(1);
    }
  }
  const fitted = pav(uy, uw);
  // Keep only the ends of each constant run: interpolation between them reproduces the step function's ramps and
  // the profile stays small (this is also what sklearn stores in X_thresholds_/y_thresholds_).
  const x: number[] = [];
  const yy: number[] = [];
  const m = ux.length;
  for (let i = 0; i < m; i++) {
    const keep = i === 0 || i === m - 1 || fitted[i] !== fitted[i - 1] || fitted[i] !== fitted[i + 1];
    if (keep) { x.push(ux[i]); yy.push(fitted[i]); }
  }
  return { x, y: yy };
}

export function applyIsotonic(p: IsotonicParams, z: number): number {
  const { x, y } = p;
  const n = x.length;
  if (n === 0) return 0.5;
  if (z <= x[0]) return y[0];
  if (z >= x[n - 1]) return y[n - 1];
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (x[mid] <= z) lo = mid; else hi = mid;
  }
  const t = (z - x[lo]) / (x[hi] - x[lo]);
  return y[lo] + t * (y[hi] - y[lo]);
}
