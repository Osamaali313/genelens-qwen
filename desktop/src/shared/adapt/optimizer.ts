/**
 * The optimizer: try a small, fixed, pre-declared set of strategies, pick one WITHOUT looking at the held-out data,
 * then let the guard decide on that held-out data.
 *
 * Protocol (all seeded, group-aware so overlapping windows never straddle a split):
 *   1. Split the labelled rows into fit (70%) and holdout (30%), stratified by label.
 *   2. For every candidate, K-fold cross-validate on the FIT rows only and record out-of-fold log-loss/MCC/ECE.
 *   3. Select the candidate with the lowest out-of-fold log-loss; a more complex candidate must beat a simpler one
 *      by `selectionMargin` (candidates are ordered simplest first). Only that single candidate is carried forward.
 *   4. Fit it on all FIT rows and compare it with the unadapted model on the HOLDOUT, once. The guard decides.
 * The holdout is never used to choose anything, so the guard's verdict is not subject to a winner's-curse bias.
 * The adopted model is exactly the one that was measured (it is not silently refit on the holdout afterwards).
 */
import { DEFAULT_FEATURE_SPEC, type FeatureSpec } from "./features";
import { DEFAULT_GUARD, decide, type GuardConfig, type GuardResult } from "./guard";
import { calibrationBins, evaluateBinary, pairedDeltas, type BinaryMetrics, type CalibrationBin } from "./metrics";
import { overlapGroups, kFolds, stratifiedSplit } from "./split";
import { DEFAULT_CANDIDATES, fitStrategy, predictRows, withHead, type ModelParams, type StrategySpec, type TrainRow } from "./strategy";
import { sigmoid } from "./logistic";

export interface OptimizerConfig {
  seed: number;
  holdoutFraction: number;
  folds: number;
  minRows: number;
  minPerClass: number;
  selectionMargin: number;
  candidates: StrategySpec[];
  featureSpec: FeatureSpec;
  guard: GuardConfig;
}

export const DEFAULT_OPTIMIZER: OptimizerConfig = {
  seed: 3407,
  holdoutFraction: 0.3,
  folds: 5,
  minRows: 40,
  minPerClass: 10,
  selectionMargin: 0.002,
  candidates: DEFAULT_CANDIDATES,
  featureSpec: DEFAULT_FEATURE_SPEC,
  guard: DEFAULT_GUARD
};

export interface OptimizeRow {
  sequence: string;
  /** Raw model logit, already clamped to +-15. */
  z: number;
  y: 0 | 1;
}

export interface CandidateResult {
  spec: StrategySpec;
  /** Out-of-fold metrics on the fit rows (the held-out rows are NOT involved). */
  oof: BinaryMetrics;
  seconds: number;
}

export interface OptimizeResult {
  status: "refused" | "completed";
  refusal?: string;
  nRows: number;
  nPos: number;
  nNeg: number;
  split?: { seed: number; fitRows: number; holdoutRows: number; folds: number };
  baseOof?: BinaryMetrics;
  candidates: CandidateResult[];
  selected?: StrategySpec;
  selectionNote?: string;
  guard?: GuardResult;
  holdoutBins?: { before: CalibrationBin[]; after: CalibrationBin[] };
  /** Parameters of the selected strategy (persist ONLY when guard.adopt). */
  params?: ModelParams;
  config: Pick<OptimizerConfig, "seed" | "holdoutFraction" | "folds" | "selectionMargin" | "guard"> & { candidateIds: string[] };
}

export type ProgressFn = (done: number, total: number, label: string) => void;
export interface StepProgress {
  done: number;
  total: number;
  label: string;
}

function refuse(rows: readonly OptimizeRow[], cfg: OptimizerConfig, why: string): OptimizeResult {
  const nPos = rows.filter((r) => r.y === 1).length;
  return {
    status: "refused", refusal: why, nRows: rows.length, nPos, nNeg: rows.length - nPos, candidates: [],
    config: { seed: cfg.seed, holdoutFraction: cfg.holdoutFraction, folds: cfg.folds, selectionMargin: cfg.selectionMargin, guard: cfg.guard, candidateIds: cfg.candidates.map((c) => c.id) }
  };
}

/** Run the whole protocol synchronously (tests, offline studies). */
export function optimize(input: readonly OptimizeRow[], partial: Partial<OptimizerConfig> = {}, onProgress?: ProgressFn): OptimizeResult {
  const it = optimizeSteps(input, partial);
  for (;;) {
    const r = it.next();
    if (r.done) return r.value;
    onProgress?.(r.value.done, r.value.total, r.value.label);
  }
}

/**
 * The same protocol as a generator that yields after every cross-validation fit. The Electron main process drives it
 * with an await between steps, so a 30-second optimisation never freezes the window, can report progress and can be
 * cancelled by simply not asking for the next step. Pure and deterministic either way.
 */
export function* optimizeSteps(input: readonly OptimizeRow[], partial: Partial<OptimizerConfig> = {}): Generator<StepProgress, OptimizeResult, void> {
  const cfg: OptimizerConfig = { ...DEFAULT_OPTIMIZER, ...partial };
  const nPos = input.filter((r) => r.y === 1).length;
  const nNeg = input.length - nPos;
  if (input.length < cfg.minRows) return refuse(input, cfg, `Need at least ${cfg.minRows} labelled examples (have ${input.length}).`);
  if (Math.min(nPos, nNeg) < cfg.minPerClass) return refuse(input, cfg, `Need at least ${cfg.minPerClass} examples of each class (have ${nPos} positive, ${nNeg} negative).`);

  const rows: TrainRow[] = withHead(input.map((r) => ({ sequence: r.sequence, z: r.z, y: r.y })), cfg.featureSpec);
  const y = rows.map((r) => r.y);
  const groups = overlapGroups(rows.map((r) => r.sequence), 24);
  const split = stratifiedSplit(y, groups, cfg.seed, cfg.holdoutFraction);
  const fitRows = split.fit.map((i) => rows[i]);
  const holdRows = split.holdout.map((i) => rows[i]);
  const fitPos = fitRows.filter((r) => r.y === 1).length;
  const holdPos = holdRows.filter((r) => r.y === 1).length;
  if (Math.min(fitPos, fitRows.length - fitPos) < 5 || Math.min(holdPos, holdRows.length - holdPos) < 3)
    return refuse(input, cfg, "After keeping overlapping sequences together, one side of the train/test split has too few examples of a class. Add more varied labelled data.");

  const folds = Math.max(2, Math.min(cfg.folds, Math.floor(Math.min(fitPos, fitRows.length - fitPos) / 3)));
  const fitIdx = fitRows.map((_, i) => i);
  const fitY = fitRows.map((r) => r.y);
  const fitGroups = split.fit.map((i) => groups[i]);
  const foldIdx = kFolds(fitY, fitGroups, fitIdx, folds, cfg.seed + 1);

  const total = cfg.candidates.length * folds + 1;
  let done = 0;
  const baseOofP = Float64Array.from(fitRows, (r) => sigmoid(r.z));
  const baseOof = evaluateBinary(fitY, baseOofP);

  const results: CandidateResult[] = [];
  const oofPreds: Float64Array[] = [];
  for (const spec of cfg.candidates) {
    const t0 = Date.now();
    const oofP = new Float64Array(fitRows.length);
    for (let f = 0; f < folds; f++) {
      const valid = foldIdx[f];
      const validSet = new Set(valid);
      const train = fitIdx.filter((i) => !validSet.has(i)).map((i) => fitRows[i]);
      const m = fitStrategy(spec, train, cfg.featureSpec);
      const preds = predictRows(m.params, valid.map((i) => fitRows[i]), m.memory);
      valid.forEach((i, j) => { oofP[i] = preds[j]; });
      yield { done: ++done, total, label: `cross-validating ${spec.id} (fold ${f + 1}/${folds})` };
    }
    results.push({ spec, oof: evaluateBinary(fitY, oofP), seconds: (Date.now() - t0) / 1000 });
    oofPreds.push(oofP);
  }

  // Selection on out-of-fold log-loss with a simplicity rule (candidates are ordered simplest first): a more complex
  // candidate replaces the current choice only if it is better by at least `selectionMargin` AND by more than one paired
  // standard error of the per-row loss difference (the "one-standard-error rule"), so noise-fitting candidates do not win.
  const rowLoss = (p: Float64Array) => Float64Array.from(p, (q, r) => { const c = Math.min(1 - 1e-15, Math.max(1e-15, q)); return fitY[r] === 1 ? -Math.log(c) : -Math.log(1 - c); });
  const losses = oofPreds.map(rowLoss);
  let best = 0;
  for (let i = 1; i < results.length; i++) {
    const n = fitY.length;
    let mean = 0;
    for (let r = 0; r < n; r++) mean += losses[best][r] - losses[i][r];
    mean /= n;
    let v = 0;
    for (let r = 0; r < n; r++) v += (losses[best][r] - losses[i][r] - mean) ** 2;
    const se = Math.sqrt(v / Math.max(1, n - 1) / n);
    if (mean > cfg.selectionMargin && mean > se) best = i;
  }
  const selected = results[best].spec;

  const final = fitStrategy(selected, fitRows, cfg.featureSpec);
  const holdY = holdRows.map((r) => r.y);
  const pBase = Float64Array.from(holdRows, (r) => sigmoid(r.z));
  const pAdapted = predictRows(final.params, holdRows, final.memory);
  // Replication evidence: paired comparison of the selected strategy with the base model on the out-of-fold predictions
  // of the fitting rows (disjoint from the held-out rows).
  const cvDeltas = pairedDeltas(fitY, baseOofP, oofPreds[best], { reps: cfg.guard.bootstrapReps, seed: cfg.seed + 2 });
  const guard = decide(holdY, pBase, pAdapted, cfg.guard, cfg.seed, { mcc: cvDeltas.mcc, logLoss: cvDeltas.logLoss });
  yield { done: ++done, total, label: "held-out comparison" };

  return {
    status: "completed", nRows: rows.length, nPos, nNeg,
    split: { seed: cfg.seed, fitRows: fitRows.length, holdoutRows: holdRows.length, folds },
    baseOof, candidates: results, selected,
    selectionNote: `Chosen on cross-validated log-loss over the fitting rows only (${selected.id}: ${results[best].oof.logLoss.toFixed(4)} vs base ${baseOof.logLoss.toFixed(4)}); the held-out rows were not used to choose.`,
    guard,
    holdoutBins: { before: calibrationBins(holdY, pBase), after: calibrationBins(holdY, pAdapted) },
    params: final.params,
    config: { seed: cfg.seed, holdoutFraction: cfg.holdoutFraction, folds: cfg.folds, selectionMargin: cfg.selectionMargin, guard: cfg.guard, candidateIds: cfg.candidates.map((c) => c.id) }
  };
}
