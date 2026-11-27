// Loads workstream H's k-mer prefilter for the opt-in "Fast screen" in the Scan view. The JSON is imported through Vite (it is
// bundled into the renderer: no IPC, no file access, works offline), validated by H's strict zod schema plus its integrity
// checksum, and the feature FAILS CLOSED: any problem returns null and the toggle is not shown.
// Only the pre-registered operating point (keep 80% of windows) is offered; no free slider, no more aggressive presets.
import prefilterJson from "../../../resources/prefilter.json";
import { loadKmerPrefilter, operatingPointFor, prefilterReportFor, type KmerPrefilter, type PrefilterOperatingPoint } from "../../shared/scan/prefilter";
import type { PrefilterReport } from "../../shared/scan/types";

/** The only preset exposed: keep the top 80% of windows by prefilter score (the rule fixed before test scoring, see docs/PREFILTER_CASCADE.md). */
export const FAST_SCREEN_KEEP_PERCENT = 80;

/**
 * Low-prevalence precision, analytic re-weighting of the balanced test set, copied from benchmarks/reports/prefilter_eval.md
 * ("Precision at recall >= 0.8"): prevalence 50% / 10% / 2% / 0.5%. They are not in prefilter.json, so they are quoted here with
 * their source; keep them in sync with that report.
 */
export const LOW_PREVALENCE_PRECISION = {
  source: "benchmarks/reports/prefilter_eval.md",
  prevalence: ["50%", "10%", "2%", "0.5%"],
  llmAlone: ["0.862", "0.410", "0.113", "0.030"],
  withFastScreen: ["0.856", "0.397", "0.108", "0.029"],
  /** Share of model work skipped at 0.5% prevalence (analytic, "Expected fraction of windows that still reach the LLM": 0.623 kept). */
  savingAt0_5pct: "about 38%"
} as const;

export interface FastScreen {
  prefilter: KmerPrefilter;
  report: PrefilterReport;
  /** Measured numbers of the offered preset (test split, one final evaluation). */
  point: PrefilterOperatingPoint;
  /** Measured numbers of two more aggressive presets, quoted only to say they are NOT recommended. */
  keep60: PrefilterOperatingPoint | undefined;
  keep20: PrefilterOperatingPoint | undefined;
}

let cached: FastScreen | null | undefined;

/** Validate and build the Fast screen; null (feature hidden) if the file is missing, malformed or tampered with. */
export function loadFastScreen(json: unknown = prefilterJson): FastScreen | null {
  try {
    const pf = loadKmerPrefilter(json);
    const point = operatingPointFor(pf, FAST_SCREEN_KEEP_PERCENT);
    if (!point || point.threshold !== pf.threshold) return null;
    return {
      prefilter: pf,
      report: prefilterReportFor(pf, FAST_SCREEN_KEEP_PERCENT),
      point,
      keep60: operatingPointFor(pf, 60),
      keep20: operatingPointFor(pf, 20)
    };
  } catch {
    return null;
  }
}

/** The bundled prefilter, validated once. */
export function getFastScreen(): FastScreen | null {
  if (cached === undefined) cached = loadFastScreen();
  return cached;
}
