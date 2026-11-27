/**
 * Shared types and constants of the long-sequence scan pipeline (workstream F).
 *
 * COORDINATE CONVENTION (used everywhere in shared/scan, tests, exports and docs/SCAN_PIPELINE.md):
 *   - internal: 0-based, half-open [start, end). A window of length 70 at start s covers bases s .. s+69, end = s+70.
 *   - displayed to the user: 1-based, inclusive [start+1, end].
 *   - BED / bedGraph exports: 0-based, half-open (the formats' own convention), so internal == exported.
 */

/** The window the model was trained on (GUE prom_core_all). The scanner never pads and never uses another length. */
export const SCAN_WINDOW = 70;

/** Strand of a scored window. "-" means the reverse complement of the forward-strand interval was scored. */
export type Strand = "+" | "-";

/** Per-window status codes (stored in a Uint8Array, not in per-window objects). */
export const Status = {
  /** Not scored yet. */
  Pending: 0,
  /** Scored by the model. */
  Scored: 1,
  /** Skipped: more than the allowed fraction of N. Counted and reported, never silent. */
  SkippedN: 2,
  /** Skipped: below the optional cheap prefilter's threshold, so the model was not asked. Counted and reported. */
  SkippedPrefilter: 3,
  /** The engine returned an error for this window; it is retried on resume. */
  Error: 4
} as const;
export type StatusCode = (typeof Status)[keyof typeof Status];

/**
 * Optional cheap prefilter (workstream H plugs a real one in; this interface is the only contract).
 * Windows with `scoreWindow(seq) < threshold` are NOT scored by the language model and are reported as
 * "skipped by prefilter". `seq` is the exact string that would have been sent to the model (the reverse
 * complement for the "-" strand).
 */
export interface Prefilter {
  id: string;
  scoreWindow(seq: string): number;
  threshold: number;
}

/**
 * Optional measured trade-off of a prefilter (H's report). The UI shows these numbers only when supplied, next to the
 * skipped count; nothing is estimated here.
 */
export interface PrefilterReport {
  id: string;
  /** Fraction of true promoter windows that still reach the model at this threshold (measured by H). */
  recall: number;
  /** Fraction of windows skipped on the measured data set, if reported. */
  fractionSkipped?: number;
  /** Where the numbers come from (file or report name). */
  source: string;
  note?: string;
}

export interface ScanOptions {
  /** Distance between window starts in bases, an integer >= 1. Default 35 (50% overlap). */
  stride: number;
  /** Strands to score. "+" alone is the default; adding "-" is a separate, explicit second pass that doubles the cost. */
  strands: Strand[];
  /** Windows with MORE than this fraction of N are skipped and counted (default 0.05, the 5% level of the measured N control). */
  maxNFraction: number;
  prefilter?: Prefilter;
}

export const DEFAULT_STRIDE = 35;
export const STRIDE_CHOICES = [70, 35, 17, 10] as const;
export const DEFAULT_MAX_N_FRACTION = 0.05;

/** Default scan caps: windows per scan (all records and strands together). */
export const DEFAULT_WINDOW_CAP = 20_000;
export const HARD_WINDOW_CAP = 100_000;

/** One IPC batch call is capped at 5,000 items by the zod schema in ipc.ts (MAX_BATCH); chunks stay well below it. */
export const SCAN_CHUNK = 1_000;

/**
 * Per-window scoring time in ms (wall clock, engine on CPU, 4 threads, the engine's 2 parallel slots), used before the
 * session has measured anything:
 *  - 2,800: releases/evidence/windows/engine_eval_q5km_tuned.json (msPerSeq 2810, 200 dev sequences, Q5_K_M tuned model)
 *  - 4,800: a later run on a loaded machine (reported by the project lead; no evidence file is bundled for it)
 */
export const DEFAULT_MS_PER_WINDOW = { low: 2_800, high: 4_800 } as const;
