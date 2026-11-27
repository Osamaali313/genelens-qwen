/**
 * Scan planning: window counts, the cost shown BEFORE running, and the hard cap. Pure functions.
 *
 * Nothing is truncated silently: a scan above the cap is refused with a message, and can be raised (up to the hard
 * maximum) only after an explicit confirmation made by the caller.
 */
import { DEFAULT_MS_PER_WINDOW, DEFAULT_WINDOW_CAP, HARD_WINDOW_CAP, SCAN_WINDOW, type Strand } from "./types";
import { tooShortMessage, windowCount } from "./tiling";

export interface RecordPlan {
  name: string;
  length: number;
  /** Windows per strand: ceil((length - 70) / stride) + 1, or 0 when the record is shorter than one window. */
  windowsPerStrand: number;
  tooShort: boolean;
}

export interface ScanPlan {
  records: RecordPlan[];
  strands: Strand[];
  stride: number;
  /** Sum over records of windows per strand (one strand). */
  windowsPerStrand: number;
  /** windowsPerStrand x number of strands: what the engine would be asked to score (before N and prefilter skips). */
  totalWindows: number;
  /** One message per record that cannot be scanned (shorter than one window). */
  refusals: string[];
}

export function planScan(records: { name: string; length: number }[], opts: { stride: number; strands: Strand[] }): ScanPlan {
  const recs: RecordPlan[] = records.map((r) => {
    const n = windowCount(r.length, SCAN_WINDOW, opts.stride);
    return { name: r.name, length: r.length, windowsPerStrand: n, tooShort: n === 0 };
  });
  const windowsPerStrand = recs.reduce((a, r) => a + r.windowsPerStrand, 0);
  return {
    records: recs,
    strands: opts.strands,
    stride: opts.stride,
    windowsPerStrand,
    totalWindows: windowsPerStrand * opts.strands.length,
    refusals: recs.filter((r) => r.tooShort).map((r) => `${r.name}: ${tooShortMessage(r.length, SCAN_WINDOW)}`)
  };
}

export interface TimeEstimate {
  /** Total time range from the documented per-window range (ms). */
  lowMs: number;
  highMs: number;
  /** Total time at the per-window time measured earlier in THIS session, or null when nothing was measured yet. */
  measuredMs: number | null;
}

export function estimateTime(
  totalWindows: number,
  perWindow: { low: number; high: number } = DEFAULT_MS_PER_WINDOW,
  measuredMsPerWindow: number | null = null
): TimeEstimate {
  return {
    lowMs: totalWindows * perWindow.low,
    highMs: totalWindows * perWindow.high,
    measuredMs: measuredMsPerWindow === null ? null : totalWindows * measuredMsPerWindow
  };
}

// ---- prompt-format-aware per-window time -----------------------------------------------------------------------------
// The documented per-window range (DEFAULT_MS_PER_WINDOW) was measured with the v1 model, which reads the DNA as one raw string.
// The v2 model reads one token per base (about 1.43x more prompt tokens) and was MEASURED at 1.21x the time per window (range 1.11x to
// 1.36x over two back-to-back pairs; releases/evidence/windows/speed_comparison_v2spaced_vs_run1.json, bundled in benchmarks.json
// under models.speed). The ratio is never typed here: callers pass the bundled one, and without it the range is NOT scaled (said so).
export type PromptFormat = "raw" | "spaced" | "unknown";

export function promptFormatOf(version: string | null | undefined): PromptFormat {
  if (version === "genelens-prompt-v2-raw") return "raw";
  if (version === "genelens-prompt-v2-spaced") return "spaced";
  return "unknown";
}

export interface SpeedRatio { ratio: number; low: number; high: number }
export interface PerWindowRange {
  low: number;
  high: number;
  format: PromptFormat;
  /** True when the documented range was multiplied by the measured speed ratio. */
  scaled: boolean;
  ratio: SpeedRatio | null;
}

/** Per-window time range (ms) for the loaded model's prompt format. Raw and unknown formats keep the documented range. */
export function perWindowFor(
  format: PromptFormat, ratio: SpeedRatio | null, base: { low: number; high: number } = DEFAULT_MS_PER_WINDOW
): PerWindowRange {
  if (format === "spaced" && ratio && ratio.low > 0 && ratio.high >= ratio.low) {
    return { low: base.low * ratio.low, high: base.high * ratio.high, format, scaled: true, ratio };
  }
  return { low: base.low, high: base.high, format, scaled: false, ratio: format === "spaced" ? ratio : null };
}

/** Human duration for an estimate or an ETA ("45 s", "2.8 min", "15.6 h", "3.2 days"). Display only. */
export function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "unknown";
  const s = ms / 1000;
  if (s < 90) return `${Math.max(1, Math.round(s))} s`;
  const m = s / 60;
  if (m < 90) return `${m.toFixed(1)} min`;
  const h = m / 60;
  if (h < 48) return `${h.toFixed(1)} h`;
  return `${(h / 24).toFixed(1)} days`;
}

export type CapVerdict =
  | { kind: "ok" }
  /** Over the current cap but within the hard maximum: needs an explicit confirmation to raise the cap to `raiseTo`. */
  | { kind: "needs-confirmation"; cap: number; raiseTo: number; message: string }
  /** Over the hard maximum: cannot run in one scan. */
  | { kind: "refused"; cap: number; message: string };

export function capVerdict(totalWindows: number, cap: number = DEFAULT_WINDOW_CAP): CapVerdict {
  if (totalWindows <= cap) return { kind: "ok" };
  if (totalWindows <= HARD_WINDOW_CAP) {
    return {
      kind: "needs-confirmation",
      cap,
      raiseTo: totalWindows,
      message: `This scan needs ${totalWindows.toLocaleString("en-US")} windows, above the default cap of ${cap.toLocaleString("en-US")}. Nothing is truncated: it will not start unless you explicitly raise the cap.`
    };
  }
  return {
    kind: "refused",
    cap,
    message: `This scan needs ${totalWindows.toLocaleString("en-US")} windows, above the hard maximum of ${HARD_WINDOW_CAP.toLocaleString("en-US")} per scan. Nothing is truncated: use a larger stride, drop the reverse-complement pass, or split the input.`
  };
}
