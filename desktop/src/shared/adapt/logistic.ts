/**
 * L2-regularised logistic regression by damped Newton (IRLS) with a Cholesky solve. Deterministic: no random
 * restarts, a fixed iteration order, strictly convex objective (so there is exactly one answer to converge to).
 *
 * Objective (the scikit-learn convention, so results are directly comparable):
 *     0.5 * sum_j pen_j * beta_j^2  +  C * sum_i sw_i * logloss_i
 * `pen_j` is a per-column penalty weight. Head features get 1; the model score z and the kNN score get a tiny value
 * (they are the "base" part of the model, not something to shrink); the intercept is never penalised.
 *
 * Why Newton and not L-BFGS: the problem is small (a few hundred columns), Newton converges in about 6-10 steps to
 * machine precision, and an exact optimum makes the scikit-learn cross-check in the tests meaningful.
 */

export interface LogisticFit {
  coef: Float64Array;
  intercept: number;
  iterations: number;
  converged: boolean;
}

export interface LogisticOptions {
  /** Inverse regularisation strength (larger = weaker penalty). */
  C: number;
  /** Per-column penalty weights, length d. */
  pen: Float64Array;
  /** Optional per-sample weights (class weights are expressed through this). */
  sampleWeight?: Float64Array;
  maxIter?: number;
  tol?: number;
}

/** sklearn's class_weight="balanced": n / (2 * n_c). */
export function balancedWeights(y: ArrayLike<number>): Float64Array {
  let n1 = 0;
  for (let i = 0; i < y.length; i++) if (y[i] === 1) n1++;
  const n0 = y.length - n1;
  const w = new Float64Array(y.length);
  for (let i = 0; i < y.length; i++) w[i] = y[i] === 1 ? y.length / (2 * Math.max(1, n1)) : y.length / (2 * Math.max(1, n0));
  return w;
}

export function sigmoid(x: number): number {
  return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
}

/** log(1+exp(x)) without overflow. */
function softplus(x: number): number {
  return x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x));
}

/** In-place Cholesky of a symmetric positive-definite matrix (lower triangle used); returns false if not PD. */
function cholesky(a: Float64Array, n: number): boolean {
  for (let j = 0; j < n; j++) {
    let s = a[j * n + j];
    for (let k = 0; k < j; k++) s -= a[j * n + k] * a[j * n + k];
    if (!(s > 0)) return false;
    const d = Math.sqrt(s);
    a[j * n + j] = d;
    for (let i = j + 1; i < n; i++) {
      let t = a[i * n + j];
      for (let k = 0; k < j; k++) t -= a[i * n + k] * a[j * n + k];
      a[i * n + j] = t / d;
    }
  }
  return true;
}

function choleskySolve(l: Float64Array, n: number, b: Float64Array): Float64Array {
  const x = new Float64Array(b);
  for (let i = 0; i < n; i++) {
    let s = x[i];
    for (let k = 0; k < i; k++) s -= l[i * n + k] * x[k];
    x[i] = s / l[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = x[i];
    for (let k = i + 1; k < n; k++) s -= l[k * n + i] * x[k];
    x[i] = s / l[i * n + i];
  }
  return x;
}

/**
 * X is row-major n*d. Returns coefficients for the d columns and the intercept.
 * The intercept is carried as an implicit extra column of ones at index d.
 */
export function fitLogistic(X: Float64Array, y: ArrayLike<number>, n: number, d: number, opts: LogisticOptions): LogisticFit {
  const { C, pen } = opts;
  const sw = opts.sampleWeight;
  const maxIter = opts.maxIter ?? 60;
  const tol = opts.tol ?? 1e-10;
  const m = d + 1;
  const beta = new Float64Array(m); // [coef..., intercept]
  const eta = new Float64Array(n);
  const p = new Float64Array(n);

  const penalty = (b: Float64Array) => {
    let s = 0;
    for (let j = 0; j < d; j++) s += pen[j] * b[j] * b[j];
    return 0.5 * s;
  };
  const margins = (b: Float64Array, out: Float64Array) => {
    for (let i = 0; i < n; i++) {
      let s = b[d];
      const row = i * d;
      for (let j = 0; j < d; j++) s += X[row + j] * b[j];
      out[i] = s;
    }
  };
  const objective = (e: Float64Array, b: Float64Array) => {
    let loss = 0;
    for (let i = 0; i < n; i++) loss += (sw ? sw[i] : 1) * (softplus(e[i]) - y[i] * e[i]);
    return penalty(b) + C * loss;
  };

  margins(beta, eta);
  let obj = objective(eta, beta);
  let converged = false;
  let iter = 0;
  const g = new Float64Array(m);
  const H = new Float64Array(m * m);
  const trial = new Float64Array(m);
  const etaTrial = new Float64Array(n);

  for (; iter < maxIter; iter++) {
    for (let i = 0; i < n; i++) p[i] = sigmoid(eta[i]);
    g.fill(0);
    H.fill(0);
    for (let i = 0; i < n; i++) {
      const w = sw ? sw[i] : 1;
      const r = C * w * (p[i] - y[i]);
      const h = C * w * p[i] * (1 - p[i]);
      const row = i * d;
      for (let a = 0; a < d; a++) {
        const xa = X[row + a];
        g[a] += r * xa;
        const ha = h * xa;
        const ra = a * m;
        for (let b = 0; b <= a; b++) H[ra + b] += ha * X[row + b];
      }
      g[d] += r;
      const rd = d * m;
      for (let b = 0; b < d; b++) H[rd + b] += h * X[row + b];
      H[rd + d] += h;
    }
    for (let j = 0; j < d; j++) {
      g[j] += pen[j] * beta[j];
      H[j * m + j] += pen[j];
    }
    let gnorm = 0;
    for (let j = 0; j < m; j++) gnorm = Math.max(gnorm, Math.abs(g[j]));
    if (gnorm < tol * Math.max(1, C * n)) { converged = true; break; }

    // Solve H step = g; add a tiny ridge if the factorisation fails (only happens with collinear unpenalised columns).
    let step: Float64Array | null = null;
    let jitter = 0;
    for (let attempt = 0; attempt < 6 && !step; attempt++) {
      const L = new Float64Array(H);
      for (let j = 0; j < m; j++) L[j * m + j] += jitter;
      if (cholesky(L, m)) step = choleskySolve(L, m, g);
      else jitter = jitter === 0 ? 1e-10 : jitter * 100;
    }
    if (!step) break;

    // Backtracking line search keeps the iteration monotone even from a poor starting point.
    let t = 1;
    let accepted = false;
    for (let ls = 0; ls < 30; ls++) {
      for (let j = 0; j < m; j++) trial[j] = beta[j] - t * step[j];
      margins(trial, etaTrial);
      const o2 = objective(etaTrial, trial);
      if (o2 <= obj + 1e-14 * Math.abs(obj)) {
        beta.set(trial);
        eta.set(etaTrial);
        obj = o2;
        accepted = true;
        break;
      }
      t /= 2;
    }
    if (!accepted) { converged = true; break; } // no further descent possible at machine precision
  }
  return { coef: beta.slice(0, d), intercept: beta[d], iterations: iter, converged };
}

/** Decision values (logits) for a row-major matrix. */
export function decision(X: Float64Array, n: number, d: number, coef: ArrayLike<number>, intercept: number): Float64Array {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = intercept;
    const row = i * d;
    for (let j = 0; j < d; j++) s += X[row + j] * coef[j];
    out[i] = s;
  }
  return out;
}

export interface Scaler {
  mean: number[];
  scale: number[];
}

/** Population mean/std per column (sklearn StandardScaler, ddof=0). Constant columns get scale 1 (centred, not blown up). */
export function fitScaler(X: Float64Array, n: number, d: number): Scaler {
  const mean = new Array<number>(d).fill(0);
  const scale = new Array<number>(d).fill(1);
  if (n === 0) return { mean, scale };
  for (let j = 0; j < d; j++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += X[i * d + j];
    const mu = s / n;
    let v = 0;
    for (let i = 0; i < n; i++) { const t = X[i * d + j] - mu; v += t * t; }
    const sd = Math.sqrt(v / n);
    mean[j] = mu;
    scale[j] = sd > 1e-12 ? sd : 1;
  }
  return { mean, scale };
}

export function applyScaler(X: Float64Array, n: number, d: number, sc: Scaler): Float64Array {
  const out = new Float64Array(n * d);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) out[i * d + j] = (X[i * d + j] - sc.mean[j]) / sc.scale[j];
  return out;
}
