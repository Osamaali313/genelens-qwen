import { z } from "zod";
import { MAX_BATCH, MAX_SEQUENCE_LENGTH } from "./sequence";
import type { DataSummary, ParseReport } from "./adapt/dataset";
import type { OptimizeResult } from "./adapt/optimizer";
import type { ProfileSummary } from "./adapt/profile";

/** Every renderer -> main message is validated with these schemas in the main process. */
export const Channels = {
  modelList: "model:list",
  modelImport: "model:import",
  modelSelect: "model:select",
  engineStatus: "engine:status",
  engineStart: "engine:start",
  engineStop: "engine:stop",
  score: "analysis:score",
  batchRun: "analysis:batch",
  batchCancel: "analysis:batch-cancel",
  batchProgress: "analysis:batch-progress",
  openFasta: "file:open-fasta",
  exportResults: "file:export",
  appInfo: "app:info",
  benchmarks: "app:benchmarks",
  // Local adaptation / learning loop (all computation in the main process; nothing leaves the machine)
  adaptState: "adapt:state",
  adaptOpenLabelFile: "adapt:open-label-file",
  adaptLoadData: "adapt:load-data",
  adaptImportLabels: "adapt:import-labels",
  adaptOptimize: "adapt:optimize",
  adaptCancel: "adapt:cancel",
  adaptProgress: "adapt:progress",
  adaptStateChanged: "adapt:state-changed",
  adaptFeedback: "adapt:feedback",
  adaptActivate: "adapt:activate",
  adaptDeleteProfile: "adapt:delete-profile",
  adaptExportProfile: "adapt:export-profile",
  adaptImportProfile: "adapt:import-profile",
  adaptSettings: "adapt:settings",
  adaptWipe: "adapt:wipe",
  adaptExportMemory: "adapt:export-memory",
  adaptLog: "adapt:log"
} as const;

const dna = z.string().min(1).max(MAX_SEQUENCE_LENGTH).regex(/^[ACGTN]+$/, "A/C/G/T/N only");

export const ScoreRequest = z.object({ sequence: dna });
export const BatchRequest = z.object({
  jobId: z.string().min(1).max(64),
  items: z.array(z.object({ id: z.string().max(256), sequence: dna })).min(1).max(MAX_BATCH)
});
export const BatchCancelRequest = z.object({ jobId: z.string().min(1).max(64) });
export const ModelSelectRequest = z.object({ id: z.string().min(1).max(128) });
export const ExportRequest = z.object({
  format: z.enum(["csv", "json"]),
  rows: z.array(z.object({
    id: z.string().max(256),
    length: z.number().int().nonnegative(),
    gc: z.number().min(0).max(1),
    label: z.number().int().min(0).max(1).nullable(),
    p1: z.number().min(0).max(1).nullable(),
    note: z.string().max(512).optional()
  })).max(MAX_BATCH)
});

const adaptId = z.string().regex(/^[A-Za-z0-9_-]{1,64}$/);
export const AdaptLoadRequest = z.object({ text: z.string().max(32 * 1024 * 1024), name: z.string().max(200).optional() });
export const AdaptImportRequest = z.object({ jobId: z.string().min(1).max(64), datasetId: adaptId, maxRows: z.number().int().min(1).max(20000) });
export const AdaptOptimizeRequest = z.object({ jobId: z.string().min(1).max(64), name: z.string().min(1).max(80).optional(), seed: z.number().int().min(0).max(2 ** 31).optional() });
export const AdaptCancelRequest = z.object({ jobId: z.string().min(1).max(64) });
export const AdaptFeedbackRequest = z.object({
  sequenceHash: z.string().regex(/^[0-9a-f]{64}$/),
  verdict: z.enum(["correct", "wrong", "label"]),
  label: z.union([z.literal(0), z.literal(1)]).optional()
}).refine((v) => v.verdict !== "label" || v.label !== undefined, { message: 'verdict "label" needs label 0 or 1' });
export const AdaptActivateRequest = z.object({ id: adaptId.nullable() });
export const AdaptIdRequest = z.object({ id: adaptId });
export const AdaptSettingsRequest = z.object({ autoOptimizeEvery: z.number().int().min(0).max(10000) });
export const AdaptWipeRequest = z.object({ what: z.enum(["memory", "profiles", "all"]), confirm: z.literal(true) });

export interface AdaptedScore {
  /** Probability from the active local profile (calibration / learned head / retrieval memory). */
  p: number;
  label: 0 | 1;
  profileId: string;
  profileName: string;
  strategy: string;
  /** Closest labelled examples from the user's own memory (kNN strategies only). */
  neighbours: { sequence: string; label: 0 | 1; similarity: number }[];
}

export type ScoreResult = {
  p1: number; // two-way softmax over label tokens "1" vs "0": a model score, NOT a calibrated probability
  label: 0 | 1;
  ms: number;
  /** SHA-256 of the scored sequence: the handle the feedback controls use (the sequence itself stays in the main process). */
  sequenceHash?: string;
  /** Raw logit z = logit(p1), clamped to +-15. */
  z?: number;
  /** Present only when a compatible local profile is active. p1/label above stay the unadapted model output. */
  adapted?: AdaptedScore;
};

export interface AdaptSettings {
  /** Run the optimizer automatically after this many new feedback examples (0 = never). */
  autoOptimizeEvery: number;
}
export interface AdaptActiveInfo {
  id: string;
  name: string;
  strategy: string;
  family: string;
  /** Number of labelled examples the active strategy was fitted on. */
  learnedFrom: number;
}
export interface AdaptState {
  modelSha16: string | null;
  profiles: ProfileSummary[];
  activeId: string | null;
  active: AdaptActiveInfo | null;
  memory: { count: number; pos: number; neg: number; sinceLastOptimize: number; bytes: number };
  settings: AdaptSettings;
  busy: { jobId: string; kind: "import" | "optimize" } | null;
}
export interface AdaptDatasetInfo {
  datasetId: string;
  name: string;
  parse: ParseReport;
  summary: DataSummary;
  /** Rows already present in the local memory with the same label and a stored score (they need no engine time). */
  alreadyKnown: number;
  /** Honest time estimate: rows still to score x measured (or default 2.8 s) seconds per row. */
  rowsToScore: number;
  secondsPerRow: number;
  secondsPerRowIsMeasured: boolean;
}
export interface AdaptProgress {
  jobId: string;
  kind: "import" | "optimize";
  phase: "scoring" | "protocol" | "done" | "cancelled" | "error";
  done: number;
  total: number;
  message: string;
  etaSeconds?: number;
}
export type AdaptReport = Omit<OptimizeResult, "params">;
export interface AdaptRunResult {
  jobId: string;
  adopted: boolean;
  profile: ProfileSummary | null;
  report: AdaptReport;
  /** Why nothing changed, when it did not. */
  message: string;
}
export interface AdaptImportResult {
  jobId: string;
  scored: number;
  skipped: number;
  failed: number;
  cancelled: boolean;
  memoryCount: number;
}
export interface AdaptFeedbackReceipt {
  ok: boolean;
  label: 0 | 1;
  memoryCount: number;
  autoOptimizeStarted: boolean;
}
export interface AdaptLogEntry {
  id: string;
  time: string;
  auto: boolean;
  nRows: number;
  status: "refused" | "completed";
  refusal?: string;
  candidates: { id: string; oofLogLoss: number; oofMcc: number; oofEce: number }[];
  base: { oofLogLoss: number; oofMcc: number; oofEce: number } | null;
  selected: string | null;
  selectionNote?: string;
  holdout: { n: number; mccBefore: number; mccAfter: number; mccDelta: number; mccLo: number; mccHi: number; eceBefore: number; eceAfter: number; logLossBefore: number; logLossAfter: number } | null;
  adopted: boolean;
  mode: string;
  verdict: string;
  reasons: string[];
  profileId?: string;
  seconds: number;
}
export type EngineState = "stopped" | "starting" | "ready" | "error";
export interface EngineStatus {
  state: EngineState;
  modelId: string | null;
  detail: string;
}
export interface ModelEntry {
  id: string;
  file: string;
  bytes: number;
  sha256: string;
  verified: boolean;
  quant: string;
  baseModel: string;
  promptVersion: string;
  selected: boolean;
}
export interface BatchProgress {
  jobId: string;
  done: number;
  total: number;
  result?: { id: string; p1: number | null; label: 0 | 1 | null; error?: string; sequenceHash?: string; adapted?: AdaptedScore };
  finished?: boolean;
  cancelled?: boolean;
}

export type GeneLensApi = {
  listModels(): Promise<ModelEntry[]>;
  importModel(): Promise<{ ok: boolean; message: string }>;
  selectModel(id: string): Promise<EngineStatus>;
  engineStatus(): Promise<EngineStatus>;
  startEngine(): Promise<EngineStatus>;
  stopEngine(): Promise<EngineStatus>;
  score(sequence: string): Promise<ScoreResult>;
  runBatch(jobId: string, items: { id: string; sequence: string }[]): Promise<void>;
  cancelBatch(jobId: string): Promise<void>;
  onBatchProgress(cb: (p: BatchProgress) => void): () => void;
  openFasta(): Promise<{ name: string; text: string } | null>;
  exportResults(req: z.infer<typeof ExportRequest>): Promise<{ saved: boolean; path?: string }>;
  appInfo(): Promise<{ version: string; platform: string; arch: string; offlineGuard: boolean }>;
  benchmarks(): Promise<unknown | null>;
  // --- local adaptation / learning loop ---
  adaptState(): Promise<AdaptState>;
  adaptOpenLabelFile(): Promise<{ name: string; text: string } | null>;
  adaptLoadData(text: string, name?: string): Promise<AdaptDatasetInfo>;
  adaptImportLabels(jobId: string, datasetId: string, maxRows: number): Promise<AdaptImportResult>;
  adaptOptimize(jobId: string, name?: string, seed?: number): Promise<AdaptRunResult>;
  adaptCancel(jobId: string): Promise<void>;
  onAdaptProgress(cb: (p: AdaptProgress) => void): () => void;
  onAdaptStateChange(cb: (s: AdaptState) => void): () => void;
  adaptSubmitFeedback(req: z.infer<typeof AdaptFeedbackRequest>): Promise<AdaptFeedbackReceipt>;
  adaptActivate(id: string | null): Promise<AdaptState>;
  adaptDeleteProfile(id: string): Promise<AdaptState>;
  adaptExportProfile(id: string): Promise<{ saved: boolean; path?: string }>;
  adaptImportProfile(): Promise<{ ok: boolean; message: string; state: AdaptState }>;
  adaptSetSettings(s: AdaptSettings): Promise<AdaptState>;
  adaptWipe(what: "memory" | "profiles" | "all"): Promise<AdaptState>;
  adaptExportMemory(): Promise<{ saved: boolean; path?: string; rows?: number }>;
  adaptLog(): Promise<AdaptLogEntry[]>;
};
