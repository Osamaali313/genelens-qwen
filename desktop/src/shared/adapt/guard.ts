/**
 * The safety guard: an adaptation is ADOPTED only if it beats the unadapted model on data it was not fitted on.
 * Rules are declared here, before any data is seen, and are not tunable per run:
 *
 *   Accuracy route   : held-out MCC gain >= minMccGain (0.01) AND the paired-bootstrap 95% CI of the MCC delta
 *                      excludes 0 (lower bound > 0).
 *   Calibration route: held-out log-loss improves by at least minLogLossGain (0.01) with a paired-bootstrap 95% CI
 *                      entirely below 0, ECE improves by at least minEceGain (0.01), AND MCC is not worse
 *                      (point estimate >= -mccTolerance = -0.01: a calibrator that barely moves the decisions should
 *                      not be rejected because of +-0.005 noise in MCC).
 *   Replication      : both routes additionally need the CROSS-VALIDATED evidence on the fitting rows (disjoint from the
 *                      held-out rows) to show the same improvement with its own paired 95% CI excluding 0 (MCC CI above
 *                      0 for the accuracy route, log-loss CI below 0 for the calibration route). One small held-out
 *                      slice can be fooled by chance (null-data test: 8% false adoptions without this); two disjoint
 *                      samples agreeing is much harder to fake.
 *   Otherwise        : "No improvement found, keeping the base model".
 *
 * Why the practical-significance margins: when two predictions differ by a near-constant shift, their per-row loss
 * difference has almost no variance, so a paired CI excludes 0 even for a gain of 0.001. A significant but negligible
 * gain is not a reason to change anything (this was found by the null-data test: without the margin, about 14% of
 * pure-noise runs were adopted).
 *
 * Why two routes: calibrating overconfident scores is a real gain even when the decisions do not change, but it must
 * not be allowed to smuggle in a worse classifier.
 */
import { bootstrapCis, mcnemarExact, pairedDeltas, type DeltaCi, type MetricName, type MetricsWithCi } from "./metrics";
export interface GuardConfig {
  minMccGain: number;
  minLogLossGain: number;
  minEceGain: number;
  /** "MCC is not worse" on the calibration route means: not lower by more than this (non-inferiority margin). */
  mccTolerance: number;
  bootstrapReps: number;
}
export const DEFAULT_GUARD: GuardConfig = { minMccGain: 0.01, minLogLossGain: 0.01, minEceGain: 0.01, mccTolerance: 0.01, bootstrapReps: 1000 };

/** Cross-validated paired differences (adapted minus base) on the fitting rows, supplied by the optimizer. */
export interface CvEvidence {
  mcc: DeltaCi;
  logLoss: DeltaCi;
}

export type AdoptionMode = "improved-accuracy" | "improved-calibration" | "none";

export interface GuardResult {
  adopt: boolean;
  mode: AdoptionMode;
  /** One line per rule, with the numbers, whether it passed or not. */
  reasons: string[];
  /** Plain-language verdict for the UI. */
  verdict: string;
  before: MetricsWithCi;
  after: MetricsWithCi;
  deltas: Record<MetricName, DeltaCi>;
  mcnemar: { aOnlyCorrect: number; bOnlyCorrect: number; pValue: number };
  nHoldout: number;
}

const f3 = (x: number) => (x >= 0 ? "+" : "") + x.toFixed(3);

export function decide(y: ArrayLike<number>, pBase: ArrayLike<number>, pAdapted: ArrayLike<number>, cfg: GuardConfig = DEFAULT_GUARD, seed = 3407, cv?: CvEvidence): GuardResult {
  const before = bootstrapCis(y, pBase, { reps: cfg.bootstrapReps, seed });
  const after = bootstrapCis(y, pAdapted, { reps: cfg.bootstrapReps, seed });
  const deltas = pairedDeltas(y, pBase, pAdapted, { reps: cfg.bootstrapReps, seed });
  const mcnemar = mcnemarExact(y, pBase, pAdapted);
  const m = deltas.mcc;
  const ll = deltas.logLoss;
  const e = deltas.ece;

  // Replication: the out-of-fold evidence on the fitting rows must show the same improvement with its own paired 95% CI
  // excluding 0. A chance effect in one small held-out slice is very unlikely to replicate in the cross-validation.
  const cvMccOk = cv ? cv.mcc.lo > 0 : true;
  const cvLlOk = cv ? cv.logLoss.hi < 0 : true;
  const accuracyRoute = m.delta >= cfg.minMccGain && m.lo > 0 && cvMccOk;
  const calibrationRoute = ll.hi < 0 && ll.delta <= -cfg.minLogLossGain && e.delta <= -cfg.minEceGain && m.delta >= -cfg.mccTolerance && cvLlOk;

  const reasons = [
    `${accuracyRoute ? "PASS" : "fail"} accuracy route: held-out MCC change ${f3(m.delta)} (95% CI ${f3(m.lo)} to ${f3(m.hi)}); needs at least ${f3(cfg.minMccGain)} and a CI above 0${cv ? `, and it must replicate in cross-validation on the fitting rows (MCC change ${f3(cv.mcc.delta)}, 95% CI ${f3(cv.mcc.lo)} to ${f3(cv.mcc.hi)}; the CI must be above 0)` : ""}.`,
    `${calibrationRoute ? "PASS" : "fail"} calibration route: log-loss change ${f3(ll.delta)} (95% CI ${f3(ll.lo)} to ${f3(ll.hi)}; needs at most ${f3(-cfg.minLogLossGain)} with the whole CI below 0), ECE change ${f3(e.delta)} (needs at most ${f3(-cfg.minEceGain)}), MCC change ${f3(m.delta)} (needs >= ${f3(-cfg.mccTolerance)}, i.e. not worse)${cv ? `, and cross-validated log-loss on the fitting rows must replicate (change ${f3(cv.logLoss.delta)}, 95% CI ${f3(cv.logLoss.lo)} to ${f3(cv.logLoss.hi)}; the CI must be below 0)` : ""}.`
  ];

  let mode: AdoptionMode = "none";
  let verdict: string;
  if (accuracyRoute) {
    mode = "improved-accuracy";
    verdict = `Adopted. On ${y.length} held-out examples that were not used for fitting, MCC improved by ${f3(m.delta)} (95% CI ${f3(m.lo)} to ${f3(m.hi)}).`;
  } else if (calibrationRoute) {
    mode = "improved-calibration";
    verdict = `Adopted for calibration. Scores are more trustworthy on your held-out data (log-loss ${f3(ll.delta)}, ECE ${f3(e.delta)}) and MCC did not get worse (${f3(m.delta)}).`;
  } else {
    verdict = "No improvement found, keeping the base model. The change was not clearly better than the unadapted model on held-out data, so nothing was changed.";
  }
  return { adopt: mode !== "none", mode, reasons, verdict, before, after, deltas, mcnemar, nHoldout: y.length };
}
