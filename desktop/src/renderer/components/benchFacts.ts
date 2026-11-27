// Numbers the Scan view and the "Why GeneLens" scorecard quote, derived ONLY from the bundled, validated benchmarks.json
// (never typed in here). Pure functions; unit-tested in tests/scorecard.test.tsx.
// Terminology: v1 = the same model fed the raw DNA string; v2 = fed one token per base ("spaced"), the headline recipe.
import type { Bench } from "./benchSchema";

export interface OperatingPoint {
  /** Which system the confusion matrix comes from (the shipped GGUF when present, else the HF tuned model). */
  id: string;
  label: string;
  /** Decision threshold of the benchmark: p1 >= 0.5 is called label 1. */
  threshold: 0.5;
  precision: number;
  recall: number;
  /** Fraction of true non-promoter windows that scored >= 0.5 (false positives / all negatives). */
  falsePositiveRate: number;
  tp: number; fp: number; fn: number; tn: number;
}

/** Precision, recall and false-positive rate of the shipped (v1 raw-input) model at the 0.5 threshold on the balanced test split. */
export function shippedOperatingPoint(data: Bench): OperatingPoint | null {
  const s = data.systems?.find((x) => x.id === "gguf_Q5_K_M") ?? data.systems?.find((x) => x.id === "tuned");
  if (!s) return null;
  const { tp, fp, fn, tn } = s.confusion;
  if (tp + fp === 0 || tp + fn === 0 || fp + tn === 0) return null;
  return { id: s.id, label: s.label, threshold: 0.5, precision: tp / (tp + fp), recall: tp / (tp + fn), falsePositiveRate: fp / (fp + tn), tp, fp, fn, tn };
}

export interface ControlFacts {
  status: "pending" | "present" | "unknown";
  /** One honest sentence about the hardware-matched control (A100 retrain of the v1 recipe). */
  line: string;
}

export interface Scorecard {
  zeroShotMcc: number;
  kmerMcc: number;
  /** v1 raw input: mean over its seeds (or the single run when only that is bundled). */
  v1Mcc: number;
  v1Seeds: number[] | null;
  /** v2 spaced input: mean of its seeds; null when the bundle has no v2. */
  v2Mcc: number | null;
  v2Seeds: number[] | null;
  /** v2 minus v1, paired and pooled over the seeds, with its 95% interval. */
  deltaV2V1: { value: number; ci: [number, number] } | null;
  /** The headline model (v2 mean, else v1 mean) minus the best classical baseline. */
  deltaVsKmer: { value: number; ci: [number, number]; vs: string; model: "v2" | "v1" } | null;
  literature: { low: number; high: number } | null;
  /** Fraction of test windows sharing an exact 24-mer with a training window (the in-distribution caveat), when bundled. */
  shareFraction: number | null;
  control: ControlFacts;
  /** Measured CPU time per window of v2 relative to v1, with the range over the measured pairs. */
  speed: { ratio: number; low: number; high: number } | null;
  /** 60 bp trimmed-input MCC on the dev subset (the off-length caveat). */
  trim60: { v1: number; v2: number } | null;
}

const mean = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length;
const s3 = (x: number) => `${x >= 0 ? "+" : ""}${x.toFixed(4)}`;

export function controlFacts(data: Bench): ControlFacts {
  const c = data.models?.control;
  if (!c) return { status: "unknown", line: "No hardware-matched control is bundled, so the gain is not separated from a possible A100-versus-L4 effect." };
  if (c.status === "pending" || !c.result || !c.recipeEffectOnMatchedHardware) return { status: "pending", line: "Hardware control pending: the v1 recipe retrained on an A100 (the GPU v2 used) has not been scored yet, so the gain is not yet separated from a possible hardware effect." };
  const r = c.recipeEffectOnMatchedHardware;
  const h = c.hardwareEffect;
  const noHw = !!h && h.ci[0] <= 0 && 0 <= h.ci[1];
  return {
    status: "present",
    line: `Hardware-matched control: the v1 recipe retrained on an A100 scores ${c.result.mcc.toFixed(3)}; v2 minus that control is ${s3(r.delta)} MCC (95% CI ${s3(r.ci[0])} to ${s3(r.ci[1])})${h ? `, and the GPU change alone moved v1 by ${s3(h.delta)} (${s3(h.ci[0])} to ${s3(h.ci[1])}${noHw ? ": no detectable hardware effect" : ""})` : ""}. ${noHw && r.ciExcludesZero ? "On this benchmark the gain is attributable to the input format (one control seed)." : "One control seed."}`
  };
}

/** null when the systems the comparison needs (zero-shot, a tuned model, k-mer baseline) are not in the bundle. */
export function scorecardFacts(data: Bench): Scorecard | null {
  const get = (id: string) => data.systems?.find((s) => s.id === id);
  const zs = get("zeroshot"), v1p = get("tuned"), kmer = get("kmer");
  if (!zs || !v1p || !kmer) return null;
  const m = data.models;
  const v1r = m?.recipes.find((r) => r.id === "v1");
  const v2r = m?.recipes.find((r) => r.id === "v2");
  const v1Seeds = v1r ? v1r.runs.map((r) => r.mcc) : data.seeds?.runs.length ? data.seeds.runs.map((r) => r.mcc) : null;
  const v2Seeds = v2r ? v2r.runs.map((r) => r.mcc) : null;
  const v1Mcc = v1r ? v1r.mccMean : v1Seeds && v1Seeds.length ? mean(v1Seeds) : v1p.mcc;
  const v2Mcc = v2r ? v2r.mccMean : null;
  const vk = data.pairedV2;
  let deltaVsKmer: Scorecard["deltaVsKmer"] = null;
  if (vk?.meanOfSeeds) deltaVsKmer = { value: vk.meanOfSeeds.delta, ci: vk.meanOfSeeds.ci, vs: vk.vs, model: "v2" };
  else if (data.paired) deltaVsKmer = { value: data.paired.mccDelta, ci: data.paired.ci, vs: data.paired.vs, model: "v1" };
  return {
    zeroShotMcc: zs.mcc,
    kmerMcc: kmer.mcc,
    v1Mcc, v1Seeds, v2Mcc, v2Seeds,
    deltaV2V1: m ? { value: m.paired.pooled.delta, ci: m.paired.pooled.ci } : null,
    deltaVsKmer,
    literature: data.literature ? { low: data.literature.low, high: data.literature.high } : null,
    shareFraction: data.failure ? data.failure.shareFraction : null,
    control: controlFacts(data),
    speed: m?.speed ? { ratio: m.speed.ratio, low: m.speed.low, high: m.speed.high } : null,
    trim60: m?.robustnessTrim60 ? { v1: m.robustnessTrim60.v1, v2: m.robustnessTrim60.v2 } : null
  };
}
