/**
 * Output-improving strategies and how they are fitted and applied.
 *
 * None of these touch the LLM's weights. Each maps (sequence, raw logit z) to a probability, and all of the
 * logistic ones are the SAME model family over three optional column blocks:
 *     [ z | knn vote | head features (GC, length, 1-4-mer frequencies) ]
 *   platt      : z only (2 parameters)
 *   isotonic   : monotone step function of z
 *   knn        : z + retrieval vote          (blend weight learned)
 *   head       : z + head features           (z and intercept are unpenalised, head features are ridge-shrunk,
 *                so a strongly regularised head degrades gracefully to Platt scaling)
 *   head+knn   : all three
 * One family means one fitter, one serialisation and one guard path.
 */
import { applyIsotonic, applyPlatt, fitIsotonic, fitPlatt, type IsotonicParams, type PlattParams } from "./calibration";
import { DEFAULT_FEATURE_SPEC, headFeatureCount, headFeatures, type FeatureSpec } from "./features";
import { DEFAULT_KNN_SCORE, KmerIndex, knnScore, type Neighbour } from "./knn";
import { applyScaler, fitLogistic, fitScaler, sigmoid, type Scaler } from "./logistic";

export type Family = "platt" | "isotonic" | "knn" | "head" | "head+knn";

export interface StrategySpec {
  id: string;
  family: Family;
  /** Inverse ridge strength of the head (head families). */
  C?: number;
  /** Neighbours consulted (knn families). */
  k?: number;
}

export const Z_CLAMP = 15;
export function clampZ(z: number): number {
  return Math.max(-Z_CLAMP, Math.min(Z_CLAMP, z));
}
/** logit(p1) clamped to +-15 (p1 = 0 or 1 from float saturation would otherwise be infinite). */
export function zFromP1(p1: number): number {
  const p = Math.min(1 - 1e-12, Math.max(1e-12, p1));
  return clampZ(Math.log(p / (1 - p)));
}

export interface TrainRow {
  sequence: string;
  z: number;
  y: 0 | 1;
  /** Memoised head features (set by `withHead`), so the many candidate fits reuse one computation. */
  head?: Float64Array;
}

export function withHead(rows: readonly TrainRow[], spec: FeatureSpec): TrainRow[] {
  return rows.map((r) => (r.head ? r : { ...r, head: headFeatures(r.sequence, spec) }));
}

export interface KnnConfig {
  k: number;
  kmer: number;
  pow: number;
  tau: number;
}

export interface LinearParams {
  useKnn: boolean;
  useHead: boolean;
  featureSpec: FeatureSpec;
  scaler: Scaler;
  coef: number[];
  intercept: number;
  C: number;
}

/** Everything that is learned. Contains no sequences (checked by a test). */
export interface ModelParams {
  family: Family;
  platt?: PlattParams;
  isotonic?: IsotonicParams;
  linear?: LinearParams;
  knn?: KnnConfig;
}

/** The labelled examples a kNN strategy retrieves from. */
export interface Memory {
  index: KmerIndex;
  labels: Uint8Array;
  sequences: readonly string[];
}

export function buildMemory(rows: readonly { sequence: string; y: number }[], kmer = 6): Memory {
  const index = new KmerIndex(kmer);
  const labels = new Uint8Array(rows.length);
  const sequences: string[] = [];
  rows.forEach((r, i) => { index.add(r.sequence); labels[i] = r.y; sequences.push(r.sequence); });
  return { index, labels, sequences };
}

const PEN_BASE = 1e-4; // z and the kNN vote are the "base" signal: barely shrunk, but nonzero so separable samples stay finite.
const ISOTONIC_CLAMP = 1e-3;
const GENERAL_CLAMP = 1e-6;

function knnOf(spec: StrategySpec): KnnConfig {
  return { k: spec.k ?? 10, kmer: 6, pow: DEFAULT_KNN_SCORE.pow, tau: DEFAULT_KNN_SCORE.tau };
}

function columnCount(useKnn: boolean, useHead: boolean, fs: FeatureSpec): number {
  return 1 + (useKnn ? 1 : 0) + (useHead ? headFeatureCount(fs) : 0);
}

/** Build the raw (unscaled) feature row [z, knn?, head...]. */
function fillRow(out: Float64Array, o: number, z: number, vote: number | null, head: Float64Array | null): void {
  out[o] = z;
  let c = 1;
  if (vote !== null) out[o + c++] = vote;
  if (head) for (let j = 0; j < head.length; j++) out[o + c + j] = head[j];
}

export interface FitResult {
  params: ModelParams;
  /** The memory built over the training rows (kNN families), reusable to predict held-out rows. */
  memory: Memory | null;
}

export function fitStrategy(spec: StrategySpec, rows: readonly TrainRow[], featureSpec: FeatureSpec = DEFAULT_FEATURE_SPEC): FitResult {
  const n = rows.length;
  const z = rows.map((r) => r.z);
  const y = rows.map((r) => r.y);
  if (spec.family === "platt") return { params: { family: "platt", platt: fitPlatt(z, y) }, memory: null };
  if (spec.family === "isotonic") return { params: { family: "isotonic", isotonic: fitIsotonic(z, y) }, memory: null };

  const useKnn = spec.family === "knn" || spec.family === "head+knn";
  const useHead = spec.family === "head" || spec.family === "head+knn";
  const knn = useKnn ? knnOf(spec) : undefined;
  const memory = useKnn ? buildMemory(rows) : null;
  const d = columnCount(useKnn, useHead, featureSpec);
  const X = new Float64Array(n * d);
  for (let i = 0; i < n; i++) {
    let vote: number | null = null;
    if (useKnn && memory && knn) {
      // Leave-one-out: a row must never vote for itself, or the blend would learn to trust the memory blindly.
      const nb = memory.index.query(rows[i].sequence, knn.k, i);
      vote = knnScore(nb, memory.labels, knn);
    }
    const head = useHead ? rows[i].head ?? headFeatures(rows[i].sequence, featureSpec) : null;
    fillRow(X, i * d, rows[i].z, vote, head);
  }
  const scaler = fitScaler(X, n, d);
  // The kNN vote keeps its natural scale ([-1, 1]; 0 = "no close neighbour, no opinion"). Standardising it would blow
  // the tiny noise of far-away neighbours up to unit variance and let the fit chase chance patterns in it.
  if (useKnn) { scaler.mean[1] = 0; scaler.scale[1] = 1; }
  const Xs = applyScaler(X, n, d, scaler);
  const pen = new Float64Array(d).fill(PEN_BASE);
  const headStart = 1 + (useKnn ? 1 : 0);
  for (let j = headStart; j < d; j++) pen[j] = 1;
  if (useKnn) pen[1] = 1; // an ordinary ridge on the vote weight: the blend must earn its weight on held-out data
  const C = useHead ? spec.C ?? 0.03 : 1;
  const fit = fitLogistic(Xs, y, n, d, { C, pen });
  return {
    params: { family: spec.family, knn, linear: { useKnn, useHead, featureSpec, scaler, coef: Array.from(fit.coef), intercept: fit.intercept, C } },
    memory
  };
}

export interface Prediction {
  p: number;
  logit: number;
  /** Closest labelled examples consulted (kNN families only). */
  neighbours: Neighbour[];
}

/** Apply learned parameters to one sequence. `memory` may be null (e.g. a profile imported on another machine): the kNN vote is then 0. */
export function predictOne(params: ModelParams, sequence: string, z: number, memory: Memory | null, headFeat?: Float64Array): Prediction {
  if (params.family === "platt" && params.platt) {
    const p = Math.min(1 - GENERAL_CLAMP, Math.max(GENERAL_CLAMP, applyPlatt(params.platt, z)));
    return { p, logit: params.platt.a * z + params.platt.b, neighbours: [] };
  }
  if (params.family === "isotonic" && params.isotonic) {
    const p = Math.min(1 - ISOTONIC_CLAMP, Math.max(ISOTONIC_CLAMP, applyIsotonic(params.isotonic, z)));
    return { p, logit: Math.log(p / (1 - p)), neighbours: [] };
  }
  const lin = params.linear;
  if (!lin) throw new Error("profile has no parameters for its strategy");
  const d = lin.coef.length;
  let neighbours: Neighbour[] = [];
  let vote: number | null = null;
  if (lin.useKnn) {
    const knn = params.knn ?? knnOf({ id: "", family: "knn" });
    neighbours = memory && memory.index.size ? memory.index.query(sequence, knn.k) : [];
    vote = memory ? knnScore(neighbours, memory.labels, knn) : 0;
  }
  const head = lin.useHead ? headFeat ?? headFeatures(sequence, lin.featureSpec) : null;
  const raw = new Float64Array(d);
  fillRow(raw, 0, z, vote, head);
  let s = lin.intercept;
  for (let j = 0; j < d; j++) s += ((raw[j] - lin.scaler.mean[j]) / lin.scaler.scale[j]) * lin.coef[j];
  const p = Math.min(1 - GENERAL_CLAMP, Math.max(GENERAL_CLAMP, sigmoid(s)));
  return { p, logit: s, neighbours };
}

export function predictRows(params: ModelParams, rows: readonly TrainRow[], memory: Memory | null): Float64Array {
  const out = new Float64Array(rows.length);
  for (let i = 0; i < rows.length; i++) out[i] = predictOne(params, rows[i].sequence, rows[i].z, memory, rows[i].head).p;
  return out;
}

/** Search space declared in advance (also printed in the decision log). Ordered simplest first: ties go to the simpler strategy. */
export const DEFAULT_CANDIDATES: StrategySpec[] = [
  { id: "platt", family: "platt" },
  { id: "isotonic", family: "isotonic" },
  { id: "knn-k5", family: "knn", k: 5 },
  { id: "knn-k15", family: "knn", k: 15 },
  { id: "head-C0.003", family: "head", C: 0.003 },
  { id: "head-C0.03", family: "head", C: 0.03 },
  { id: "head-C0.3", family: "head", C: 0.3 },
  { id: "head+knn-C0.003", family: "head+knn", C: 0.003, k: 10 },
  { id: "head+knn-C0.03", family: "head+knn", C: 0.03, k: 10 },
  { id: "head+knn-C0.3", family: "head+knn", C: 0.3, k: 10 }
];

/**
 * Extension point for PROMPT-LEVEL strategies (e.g. retrieved k-shot exemplars placed in the model prompt).
 * A prompt strategy changes what the LLM is asked, so evaluating it needs the engine (seconds per row) rather than
 * a cheap refit. It is therefore NOT part of DEFAULT_CANDIDATES. It becomes one more optimizer candidate only if an
 * offline study shows a held-out gain with a CI excluding 0 (benchmarks/reports/incontext_eval.md); until then this
 * is only a typed seam, not a feature.
 */
export interface PromptStrategy {
  name: string;
  buildPrompt(sequence: string, memory: Memory | null): string;
}
