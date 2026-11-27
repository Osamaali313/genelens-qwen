// Pure helpers for the Benchmarks charts (no React, no DOM): scales, ticks, curve downsampling, nearest-point search,
// reliability binning / ECE / Brier, Wilson intervals. Unit-tested in desktop/tests/charts.test.ts.
// downsampleCurve, reliabilityBins and eceFromBins mirror scripts/figdata.py exactly (same output on the same input).

export type Pt = readonly (number | null)[]; // [x, y, optional threshold | null]
const c = (p: Pt, k: number) => p[k] as number;

export interface Scale {
  (v: number): number;
  invert(px: number): number;
  domain: [number, number];
  range: [number, number];
}

/** Linear (or log10) scale from a data domain to a pixel range. A zero-width domain maps to the range midpoint. */
export function scaleLinear(domain: [number, number], range: [number, number], log = false): Scale {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const f = (v: number) => (log ? Math.log10(v) : v);
  const a = f(d0);
  const b = f(d1);
  const fn = ((v: number) => (b === a ? (r0 + r1) / 2 : r0 + ((f(v) - a) / (b - a)) * (r1 - r0))) as Scale;
  fn.invert = (px: number) => {
    const t = r1 === r0 ? 0 : (px - r0) / (r1 - r0);
    const v = a + t * (b - a);
    return log ? Math.pow(10, v) : v;
  };
  fn.domain = domain;
  fn.range = range;
  return fn;
}

/** Round-number ticks covering [min, max] with about `count` intervals (1/2/5 x 10^k steps). */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!(max > min)) return [min];
  const raw = (max - min) / Math.max(1, count);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3.5 ? 2 : norm < 7.5 ? 5 : 10) * mag;
  const start = Math.ceil(min / step - 1e-9) * step;
  const out: number[] = [];
  for (let v = start; v <= max + step * 1e-9; v += step) out.push(Number(v.toFixed(12)));
  return out;
}

function bisectLeft(arr: number[], x: number): number {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid]! < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Keep <= maxPoints rows of a polyline, evenly spaced by arc length over (x, y); endpoints are always kept. */
export function downsampleCurve<T extends Pt>(points: T[], maxPoints = 300): T[] {
  const n = points.length;
  if (n <= maxPoints) return points.slice();
  const d: number[] = [0];
  for (let i = 1; i < n; i++) d.push(d[i - 1]! + Math.hypot(c(points[i]!, 0) - c(points[i - 1]!, 0), c(points[i]!, 1) - c(points[i - 1]!, 1)));
  const total = d[n - 1]!;
  if (total === 0) return [points[0]!, points[n - 1]!];
  const idx = new Set<number>([0, n - 1]);
  for (let k = 1; k < maxPoints - 1; k++) idx.add(Math.min(n - 1, bisectLeft(d, (total * k) / (maxPoints - 1))));
  return [...idx].sort((p, q) => p - q).map((i) => points[i]!);
}

/** Trapezoid area under a polyline sorted by x. */
export function trapezoid(points: Pt[]): number {
  let s = 0;
  for (let i = 1; i < points.length; i++) s += ((c(points[i]!, 0) - c(points[i - 1]!, 0)) * (points[i]![1]! + points[i - 1]![1]!)) / 2;
  return s;
}

/** Index of the point closest (Euclidean, in pixel space) to (x, y), or -1 for an empty list. */
export function nearestIndex(px: number[], py: number[], x: number, y: number): number {
  let best = -1;
  let bd = Infinity;
  for (let i = 0; i < px.length; i++) {
    const d = (px[i]! - x) ** 2 + (py[i]! - y) ** 2;
    if (d < bd) { bd = d; best = i; }
  }
  return best;
}

/** Index of the point whose x is closest to `x` (crosshair snapping for line charts). */
export function nearestXIndex(px: number[], x: number): number {
  let best = -1;
  let bd = Infinity;
  for (let i = 0; i < px.length; i++) {
    const d = Math.abs(px[i]! - x);
    if (d < bd) { bd = d; best = i; }
  }
  return best;
}

/** Best (largest) TPR reachable at a false-positive rate <= fpr. ROC points are [fpr, tpr, ...]. */
export function tprAtFpr(points: Pt[], fpr: number): number {
  let best = 0;
  for (const p of points) if (c(p, 0) <= fpr + 1e-12 && c(p, 1) > best) best = c(p, 1);
  return best;
}

/** Best precision achievable at recall >= r. PR points are [recall, precision, ...]. */
export function precisionAtRecall(points: Pt[], r: number): number {
  let best = 0;
  for (const p of points) if (c(p, 0) >= r - 1e-12 && c(p, 1) > best) best = c(p, 1);
  return best;
}

export interface RelBin { lo: number; hi: number; n: number; meanP: number | null; fracPos: number | null }

/** Equal-width reliability bins on [0,1], scikit-learn edge convention (edge_i = i*(1+1e-8)/n; a score of 1.0 lands in the last bin). */
export function reliabilityBins(p: ArrayLike<number>, y: ArrayLike<number>, nBins = 10): RelBin[] {
  const cnt = new Array<number>(nBins).fill(0);
  const sp = new Array<number>(nBins).fill(0);
  const sy = new Array<number>(nBins).fill(0);
  const step = (1 + 1e-8) / nBins;
  for (let i = 0; i < p.length; i++) {
    let b = 0;
    for (let k = 1; k < nBins; k++) if (p[i]! >= k * step) b = k; // digitize
    cnt[b]!++; sp[b]! += p[i]!; sy[b]! += y[i]!;
  }
  return cnt.map((n, b) => ({ lo: b / nBins, hi: (b + 1) / nBins, n, meanP: n ? sp[b]! / n : null, fracPos: n ? sy[b]! / n : null }));
}

/** Expected calibration error: sum over bins of (n_b / N) * |fracPos - meanP|. */
export function eceFromBins(bins: RelBin[]): number {
  const total = bins.reduce((s, b) => s + b.n, 0);
  if (!total) return 0;
  return bins.reduce((s, b) => (b.n && b.fracPos !== null && b.meanP !== null ? s + (b.n / total) * Math.abs(b.fracPos - b.meanP) : s), 0);
}

export function brierScore(p: ArrayLike<number>, y: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < p.length; i++) s += (p[i]! - y[i]!) ** 2;
  return p.length ? s / p.length : 0;
}

/** Wilson score interval for k successes in n trials (95% by default). */
export function wilson(k: number, n: number, z = 1.96): [number, number] {
  if (!n) return [0, 1];
  const p = k / n;
  const den = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / den;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / den;
  return [c - h, c + h];
}

/** MCC from a confusion matrix; null when undefined (a row or column sums to zero). */
export function mccFromConfusion(c: { tp: number; tn: number; fp: number; fn: number }): number | null {
  const d = Math.sqrt((c.tp + c.fp) * (c.tp + c.fn) * (c.tn + c.fp) * (c.tn + c.fn));
  return d === 0 ? null : (c.tp * c.tn - c.fp * c.fn) / d;
}

export const fmt = (x: number | null | undefined, d = 3) => (x === null || x === undefined || Number.isNaN(x) ? "—" : x.toFixed(d));
export const pct = (x: number | null | undefined, d = 1) => (x === null || x === undefined ? "—" : `${(x * 100).toFixed(d)}%`);
