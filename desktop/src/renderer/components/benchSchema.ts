// Runtime schema for desktop/resources/benchmarks.json (written by scripts/make_benchmarks_json.py).
// The v1 fields (rows, quantization, caveats ...) stay required-compatible; every schema-v2 chart section is optional so an
// older bundle still renders its tables and the Benchmarks view says plainly which charts it cannot draw.
import { z } from "zod";

// The renderer CSP forbids eval; zod's JIT would try `new Function`, so run its interpreter instead.
z.config({ jitless: true });

const num = z.number();
const nnum = z.number().nullable();
const Ci = z.tuple([z.number(), z.number()]);
const Confusion = z.object({ tn: num, fp: num, fn: num, tp: num });
const CurvePoints = z.array(z.tuple([z.number(), z.number(), z.number().nullable()]));

export const Row = z.object({
  model: z.string(), split: z.string(), n: num, mcc: num, mccCi: Ci.optional(), accuracy: num.optional(), macroF1: num.optional(),
  auroc: nnum.optional(), note: z.string().optional()
});
export const QuantRow = z.object({
  quant: z.string(), sizeMb: nnum, mcc: num, agreementWithHf: nnum.optional(), msPerSeq: nnum.optional(), msPerSeqNote: z.string().optional(),
  sizeBytes: num.optional(), mccCi: Ci.optional(), pearsonZ: num.optional(), maxAbsDz: num.optional()
});
// Schema v3: ids `tuned`, `tuned_s1`, `tuned_s2` are the v1 raw-input recipe (unchanged); `tuned_v2*` are the v2 spaced-input recipe (the
// headline); `tuned_raw_a100` is the optional hardware-matched control (present only once its files exist).
export const SystemRow = z.object({
  id: z.string(), label: z.string(), group: z.enum(["baseline", "base", "tuned", "seed", "v2", "v2seed", "control", "gguf"]), n: num, mcc: num, mccCi: Ci,
  accuracy: num, auroc: nnum, auprc: nnum, confusion: Confusion, aurocCi: Ci.nullable().optional(), auprcCi: Ci.nullable().optional(),
  recipe: z.enum(["v1", "v2"]).nullish(), seed: nnum.optional()
});
const GroupStat = z.object({ mcc: nnum, ci: Ci.nullable(), accuracy: num });
/** `tuned` = v1 raw-input model, `v2` = spaced-input model (optional so a v1-only bundle still validates). */
export const FailureRow = z.object({ key: z.string(), label: z.string(), n: num, positiveRate: nnum, tuned: GroupStat, kmer: GroupStat, v2: GroupStat.nullish() });
const RelBin = z.object({ lo: num, hi: num, n: num, meanP: nnum, fracPos: nnum });
const TrainRun = z.object({
  name: z.string(), seed: num, recipe: z.enum(["v1", "v2"]).nullish(), train: z.array(z.tuple([num, num])), eval: z.array(z.tuple([num, num])), finalTrainLoss: nnum.optional()
});
const Calibration = z.object({
  nBins: num, bins: z.array(RelBin), ece: num, brier: num, brierConstantHalf: num, brierBaseRate: num, meanConfidence: num, accuracy: num,
  hist: z.object({ edges: z.array(num), neg: z.array(num), pos: z.array(num) }), note: z.string()
});
const StressBlock = z.object({
  generatedAt: z.string().nullish(), threads: nnum.optional(), note: z.string().nullish(), passed: z.boolean().nullish(), checks: z.array(z.object({ name: z.string(), ok: z.boolean(), detail: z.string().optional() })),
  sustained: z.object({ requests: num, errors: num, medianMsFirstQuarter: num, medianMsLastQuarter: num, rssMb: z.array(num) }).nullish(),
  rssGrowthMbPerRequestSecondHalf: nnum.optional(), model: z.string().nullish(), promptVersion: z.string().nullish(), tokensFor70bpPrompt: nnum.optional()
});
const CpuBlock = z.object({ model: z.string().nullish(), n: nnum, platform: z.string().nullish(), threads: nnum, mcc: nnum, accuracy: nnum.optional(), agreementWithHf: nnum, hfMccOnSubset: nnum, msPerSeq: nnum, generatedAt: z.string().nullish() });

// ---- models section (both recipes, paired deltas, hardware control, speed, tokens, caveats) ----
const Delta = z.object({ delta: num, ci: Ci });
const RecipeRun = z.object({ seed: num, systemId: z.string(), mcc: num, ci: Ci, accuracy: num, auroc: nnum, gpu: z.string() });
const Recipe = z.object({
  id: z.enum(["v1", "v2"]), label: z.string(), inputFormat: z.string(), promptVersion: z.string(), runs: z.array(RecipeRun), mccMean: num, mccSd: num, mccMin: num, mccMax: num,
  accuracyMean: num, aurocMean: nnum, trainedOn: z.string(),
  primarySeedRun: z.object({ gpu: z.string(), trainMinutes: nnum, peakVramGb: nnum, trainableParams: nnum, finalTrainLoss: nnum, epochs: nnum, learningRate: nnum, loraRank: nnum, batch: nnum, seqFormat: z.string() }).nullish()
});
const Control = z.object({
  id: z.string(), question: z.string(), expectedFiles: z.array(z.string()), status: z.enum(["pending", "present"]), seed: nnum.optional(), gpu: z.string().nullish(),
  result: z.object({ systemId: z.string(), mcc: num, ci: Ci, accuracy: num, auroc: nnum }).nullable(),
  hardwareEffect: z.object({ what: z.string(), delta: num, ci: Ci, reps: num }).nullable(),
  recipeEffectOnMatchedHardware: z.object({ what: z.string(), delta: num, ci: Ci, reps: num, ciExcludesZero: z.boolean() }).nullable(),
  statement: z.string()
});
const Speed = z.object({
  ratio: num, low: num, high: num, adjacentPairs: z.array(num), pairs: num, meanMsPerSeq: z.object({ v1: num, v2: num }), runsMsPerSeq: z.record(z.string(), num),
  promptTokenMedian: z.object({ v1: num, v2: num }), promptTokenRatio: num, n: num, cpu: z.string(), note: z.string(), file: z.string()
});
const TokStats = z.object({ min: num, median: num, mean: num, max: num });
const TokFormat = z.object({ promptVersion: z.string(), templateTokens: num, promptTokens: TokStats, dnaTokens: TokStats, basesPerDnaToken: num, promptTokenHistogram: z.array(z.tuple([num, num])) });
const Tokens = z.object({
  tokenizer: z.string(), set: z.string(), n: num, formats: z.object({ raw: TokFormat, spaced: TokFormat }),
  example: z.object({ raw: z.object({ promptTokens: num, dnaPieces: z.array(z.string()) }), spaced: z.object({ promptTokens: num, dnaPieces: z.array(z.string()) }) }),
  ratioSpacedOverRawMean: num, exampleWindow: z.string(), note: z.string()
});
const ParityOne = z.object({ n: num, sample: z.string(), agreement: num, pearsonZ: num, maxAbsDz: num, mcc: nnum, hfMccOnSubset: nnum, meanAbsDz: nnum.optional(), msPerSeq: nnum.optional(), where: z.string().optional(), sizeBytes: nnum.optional() });
const ParityV2 = z.object({ quant: z.string(), otherQuantizations: z.string(), sample: z.string(), engine: ParityOne.optional(), colab: ParityOne.optional(), sizeBytes: nnum.optional() });
const Models = z.object({
  primary: z.enum(["v1", "v2"]), recipes: z.array(Recipe),
  paired: z.object({
    vsKmer: z.object({ vs: z.string(), mccDelta: num, ci: Ci, mcnemarP: num, meanOfSeeds: Delta.extend({ reps: num }) }),
    perSeed: z.array(z.object({ seed: num, v2Mcc: num, v1Mcc: num, delta: num, ci: Ci, mcnemarP: num, v1OnlyCorrect: num, v2OnlyCorrect: num })),
    pooled: z.object({ v2Mean: num, v1Mean: num, delta: num, ci: Ci, reps: num }),
    weakestV2VsStrongestV1: z.object({ v2: z.string(), v1: z.string(), delta: num, ci: Ci }),
    agreementV2VsV1SameSeed: z.array(num), agreementV2Seeds: z.array(num)
  }),
  devAcceptance: z.object({ n: num, v1Mcc: num, v1Ci: Ci, v2Mcc: num, v2Ci: Ci, delta: num, deltaCi: Ci, rule: z.string(), accepted: z.boolean() }).nullish(),
  control: Control,
  speed: Speed.nullish(), tokens: Tokens.nullish(), quantizationV2: ParityV2.nullish(),
  robustnessTrim60: z.object({ v1: num, v2: num, n: num, v1Agreement: nnum.optional(), v2Agreement: nnum.optional() }).nullish(),
  baselines: z.object({ zeroShot: z.object({ mcc: num, ci: Ci }), kmer: z.object({ mcc: num, ci: Ci }), majority: z.object({ mcc: num }) }),
  literature: z.object({ low: num, high: num, source: z.string() }), bandPosition: num,
  stages: z.array(z.object({ id: z.string(), label: z.string(), sub: z.string(), mcc: num })),
  caveats: z.array(z.string())
});
const Arm = z.object({ id: z.string(), label: z.string(), kind: z.string(), mcc: num, ci: Ci, delta: num, deltaCi: Ci, excludesZero: z.boolean(), medianTokens: nnum, fractionOver256: nnum });
const DidNotWork = z.object({
  incontext: z.object({
    model: z.string(), set: z.string(), reference: z.object({ label: z.string(), mcc: num, ci: Ci }), arms: z.array(Arm), knn: z.array(z.object({ id: z.string(), label: z.string(), mcc: num, ci: Ci })),
    verdict: z.string(), allNegative: z.boolean(), notRun: z.string(), caution: z.string()
  }).nullish(),
  prefilter: z.object({
    model: z.string(), set: z.string(), operatingPercent: num, shipByCriteria: z.boolean(), rule: z.string(), secondsPerWindowCpu: z.array(num), limits: z.array(z.string()), verdict: z.string(),
    sweep: z.array(z.object({ keepPercent: num, keepFraction: num, mcc: num, mccCi: Ci, dMcc: num, dMccCi: Ci, recall: num, workSaved: num, minutesSavedPer1000: z.array(num), recallOfTruePromoters: num }))
  }).nullish()
});
const ControlRow = z.object({
  key: z.string(), label: z.string(), n: num, mcc: num, ci: Ci.nullable().optional(), accuracy: num,
  fractionPredictedPositive: nnum.optional(), agreementWithOrig: nnum.optional()
});
const Check = z.object({ name: z.string(), ok: z.boolean(), detail: z.string().optional() });
const Controls = z.object({
  generatedAt: z.string().nullish(), model: z.string().nullish(), promptVersion: z.string().nullish(), source: z.string().nullish(),
  perClass: nnum.optional(), results: z.array(ControlRow), checks: z.array(Check).optional(), passed: z.boolean().nullish()
});

export const BenchSchema = z.object({
  schemaVersion: num.optional(),
  measured: z.boolean(),
  source: z.string().optional(),
  generatedAt: z.string().optional(),
  protocol: z.string().optional(),
  caveats: z.array(z.string()).optional(),
  rows: z.array(Row).optional(),
  quantization: z.array(QuantRow).optional(),
  systems: z.array(SystemRow).optional(),
  literature: z.object({ low: num, high: num, source: z.string() }).optional(),
  paired: z.object({ vs: z.string(), mccDelta: num, ci: Ci, mcnemarP: num }).optional(),
  pairedV2: z.object({ vs: z.string(), mccDelta: num, ci: Ci, mcnemarP: num, meanOfSeeds: Delta.extend({ reps: num }).optional() }).nullish(),
  seeds: z.object({
    runs: z.array(z.object({ name: z.string(), seed: z.union([z.string(), num]), mcc: num, ci95_mcc: Ci, accuracy: num, auroc: num })),
    mcc_mean: num, mcc_sd_sample: num,
    pairwise: z.array(z.object({ a: z.string(), b: z.string(), prediction_agreement: num })),
    note: z.string().optional()
  }).optional(),
  curves: z.object({
    labels: z.record(z.string(), z.string()), roc: z.record(z.string(), CurvePoints), pr: z.record(z.string(), CurvePoints),
    areas: z.record(z.string(), z.object({ auroc: num, auprc: num })), prevalence: num
  }).optional(),
  calibration: Calibration.optional(),
  calibrationV2: Calibration.nullish(),
  parityV2: ParityV2.nullish(),
  parity: z.object({
    hfMcc: num, hfMccCi: Ci,
    rows: z.array(z.object({ quant: z.string(), sizeBytes: num, mcc: num, mccCi: Ci, agreement: num, pearsonZ: num, maxAbsDz: num, hfMcc: num, meanAbsDz: num })),
    scatter: z.record(z.string(), z.array(z.tuple([num, num]))), scatterNote: z.string()
  }).optional(),
  training: z.object({ runs: z.array(TrainRun), note: z.string() }).optional(),
  failure: z.object({
    k: num, windowsPerSequence: num, testSharing: num, testN: num, shareFraction: num,
    overlap: z.array(FailureRow), neighbour: z.array(FailureRow), gc: z.array(FailureRow), note: z.string()
  }).optional(),
  controls: Controls.nullish(),
  controlsV2: Controls.nullish(),
  engine: z.object({
    cpu: CpuBlock.optional(), stress: StressBlock.optional(), cpuV2: CpuBlock.optional(), stressV2: StressBlock.optional()
  }).nullish(),
  models: Models.nullish(),
  didNotWork: DidNotWork.nullish(),
  // Written by workstream C (local adaptation); its schema is owned there, so it is only checked for being an object here.
  adaptation: z.record(z.string(), z.unknown()).nullish()
});

export type Bench = z.infer<typeof BenchSchema>;
export type System = z.infer<typeof SystemRow>;
export type Failure = z.infer<typeof FailureRow>;
export type Models = z.infer<typeof Models>;
export type Recipe = z.infer<typeof Recipe>;
export type DidNotWork = z.infer<typeof DidNotWork>;
export type CalibrationData = z.infer<typeof Calibration>;
export type StressData = z.infer<typeof StressBlock>;

export function parseBench(data: unknown): { ok: true; data: Bench } | { ok: false; error: string } {
  const r = BenchSchema.safeParse(data);
  if (r.success) return { ok: true, data: r.data };
  return { ok: false, error: r.error.issues.slice(0, 3).map((i) => `${i.path.join(".")}: ${i.message}`).join("; ") };
}
