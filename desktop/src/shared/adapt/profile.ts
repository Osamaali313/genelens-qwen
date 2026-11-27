/**
 * Adaptation profile: a small, versioned JSON file holding ONLY learned parameters, held-out metrics, counts and the
 * SHA-256 of the training set. It never contains sequences (a test scans the serialised JSON for them) and it is
 * bound to the SHA-256 of the exact GGUF it was fitted on: applying it to a different model is refused, because the
 * learned mapping is only meaningful for the score distribution of that model.
 *
 * The retrieval memory used by kNN strategies is NOT part of the profile (it holds the user's sequences and lives
 * only in the local memory store); a profile imported on another machine simply has no neighbours to consult.
 */
import { z } from "zod";
import type { GuardResult } from "./guard";
import type { OptimizeResult } from "./optimizer";
import type { ModelParams, StrategySpec } from "./strategy";

export const PROFILE_FORMAT = "genelens-adaptation-profile";
export const PROFILE_VERSION = 1;
const MAX_PROFILE_BYTES = 8 * 1024 * 1024;

const num = z.number();
const nullableNum = z.number().nullable(); // NaN (e.g. AUROC with one class) serialises to null
const hex64 = z.string().regex(/^[0-9a-f]{64}$/, "expected a 64-character lowercase hex SHA-256");

const interval = z.object({ lo: nullableNum, hi: nullableNum });
const metricsCi = z.object({
  n: z.number().int().nonnegative(),
  mcc: nullableNum, accuracy: nullableNum, auroc: nullableNum, ece: nullableNum, brier: nullableNum, logLoss: nullableNum,
  ci: z.object({ mcc: interval, accuracy: interval, auroc: interval, ece: interval, brier: interval, logLoss: interval })
});
const delta = z.object({ delta: nullableNum, lo: nullableNum, hi: nullableNum });

const featureSpec = z.object({ kmax: z.union([z.literal(1), z.literal(2), z.literal(3), z.literal(4)]), rcPool: z.boolean() });
const params = z.object({
  family: z.enum(["platt", "isotonic", "knn", "head", "head+knn"]),
  platt: z.object({ a: num, b: num }).optional(),
  isotonic: z.object({ x: z.array(num).max(60000), y: z.array(num).max(60000) }).optional(),
  linear: z.object({
    useKnn: z.boolean(),
    useHead: z.boolean(),
    featureSpec,
    scaler: z.object({ mean: z.array(num).max(2000), scale: z.array(num).max(2000) }),
    coef: z.array(num).max(2000),
    intercept: num,
    C: num
  }).optional(),
  knn: z.object({ k: z.number().int().min(1).max(200), kmer: z.number().int().min(3).max(8), pow: num, tau: num }).optional()
});

export const ProfileSchema = z.object({
  format: z.literal(PROFILE_FORMAT),
  version: z.literal(PROFILE_VERSION),
  id: z.string().regex(/^[A-Za-z0-9_-]{1,64}$/),
  name: z.string().min(1).max(80),
  createdAt: z.string().max(40),
  model: z.object({ sha256: hex64, promptVersion: z.string().max(80) }),
  strategy: z.object({ id: z.string().max(64), family: z.enum(["platt", "isotonic", "knn", "head", "head+knn"]), C: num.optional(), k: num.optional() }),
  params,
  training: z.object({
    nRows: z.number().int().nonnegative(),
    nPos: z.number().int().nonnegative(),
    nNeg: z.number().int().nonnegative(),
    datasetSha256: hex64,
    fitRows: z.number().int().nonnegative(),
    holdoutRows: z.number().int().nonnegative(),
    seed: z.number().int()
  }),
  evaluation: z.object({
    mode: z.enum(["improved-accuracy", "improved-calibration"]),
    verdict: z.string().max(2000),
    reasons: z.array(z.string().max(1000)).max(10),
    before: metricsCi,
    after: metricsCi,
    deltas: z.object({ mcc: delta, accuracy: delta, auroc: delta, ece: delta, brier: delta, logLoss: delta }),
    mcnemarP: nullableNum
  }),
  notes: z.string().max(2000)
});
export type AdaptationProfile = z.infer<typeof ProfileSchema>;

export class ProfileError extends Error {}

export interface CreateProfileArgs {
  id: string;
  name: string;
  createdAt: string;
  modelSha256: string;
  promptVersion: string;
  datasetSha256: string;
  result: OptimizeResult;
}

/** Build a profile from an ADOPTED optimizer result. Throws if the guard did not adopt (a rejected run must change nothing). */
export function createProfile(a: CreateProfileArgs): AdaptationProfile {
  const g: GuardResult | undefined = a.result.guard;
  if (a.result.status !== "completed" || !g || !g.adopt || g.mode === "none" || !a.result.params || !a.result.selected || !a.result.split)
    throw new ProfileError("refusing to create a profile: the guard did not adopt this adaptation");
  const s: StrategySpec = a.result.selected;
  const p: ModelParams = a.result.params;
  const profile = {
    format: PROFILE_FORMAT, version: PROFILE_VERSION, id: a.id, name: a.name, createdAt: a.createdAt,
    model: { sha256: a.modelSha256, promptVersion: a.promptVersion },
    strategy: { id: s.id, family: s.family, ...(s.C !== undefined ? { C: s.C } : {}), ...(s.k !== undefined ? { k: s.k } : {}) },
    params: p,
    training: {
      nRows: a.result.nRows, nPos: a.result.nPos, nNeg: a.result.nNeg, datasetSha256: a.datasetSha256,
      fitRows: a.result.split.fitRows, holdoutRows: a.result.split.holdoutRows, seed: a.result.split.seed
    },
    evaluation: {
      mode: g.mode, verdict: g.verdict, reasons: g.reasons, before: g.before, after: g.after, deltas: g.deltas,
      mcnemarP: g.mcnemar.pValue
    },
    notes: "Research use only. Local adaptation (calibration + learned head + retrieval memory on your data); the model weights were not changed."
  };
  // Round-trip through JSON so NaN becomes null exactly as it will on disk, then validate.
  return ProfileSchema.parse(JSON.parse(JSON.stringify(profile)));
}

export function serializeProfile(p: AdaptationProfile): string {
  return JSON.stringify(ProfileSchema.parse(p), null, 2);
}

export function parseProfile(text: string): AdaptationProfile {
  if (text.length > MAX_PROFILE_BYTES) throw new ProfileError("profile file is too large");
  let raw: unknown;
  try { raw = JSON.parse(text); } catch { throw new ProfileError("profile is not valid JSON"); }
  const r = ProfileSchema.safeParse(raw);
  if (!r.success) throw new ProfileError(`not a valid GeneLens adaptation profile: ${r.error.issues[0]?.path.join(".") ?? ""} ${r.error.issues[0]?.message ?? ""}`.trim());
  return r.data;
}

export type Binding = { ok: true } | { ok: false; reason: string };

/** A profile may only ever be applied to the exact model file it was fitted on. */
export function checkModelBinding(p: AdaptationProfile, currentModelSha256: string | null): Binding {
  if (!currentModelSha256) return { ok: false, reason: "no model is loaded, so the profile cannot be checked against it" };
  if (p.model.sha256 !== currentModelSha256)
    return { ok: false, reason: `this profile was fitted on a different model (${p.model.sha256.slice(0, 12)}...), not the one loaded now (${currentModelSha256.slice(0, 12)}...); it was not applied` };
  return { ok: true };
}

export interface ProfileSummary {
  id: string;
  name: string;
  createdAt: string;
  strategyId: string;
  family: string;
  mode: "improved-accuracy" | "improved-calibration";
  nRows: number;
  modelSha16: string;
  mccBefore: number | null;
  mccAfter: number | null;
  verdict: string;
  /** Filled in by the main process: matches the loaded model / is the active profile. */
  compatible: boolean;
  incompatibleReason?: string;
  active: boolean;
  usesMemory: boolean;
}

export function summarizeProfile(p: AdaptationProfile, compatible: Binding, active: boolean): ProfileSummary {
  return {
    id: p.id, name: p.name, createdAt: p.createdAt, strategyId: p.strategy.id, family: p.strategy.family, mode: p.evaluation.mode,
    nRows: p.training.nRows, modelSha16: p.model.sha256.slice(0, 16),
    mccBefore: p.evaluation.before.mcc, mccAfter: p.evaluation.after.mcc, verdict: p.evaluation.verdict,
    compatible: compatible.ok, incompatibleReason: compatible.ok ? undefined : compatible.reason, active,
    usesMemory: p.strategy.family === "knn" || p.strategy.family === "head+knn"
  };
}
