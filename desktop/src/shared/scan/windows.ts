/**
 * Per-window deterministic statistics and N handling. Results are typed arrays indexed by window number, never
 * per-window objects (a 100,000-window scan must stay cheap in memory).
 */
import { reverseComplement } from "../sequence";
import { Status } from "./types";

export interface WindowStats {
  /** GC fraction among A/C/G/T bases of each window (N excluded, like gcContent in sequence.ts); NaN when a window is all N. */
  gc: Float32Array;
  /** Fraction of N bases in each window (0..1). */
  nFraction: Float32Array;
}

/** Compute GC and N fraction for the windows starting at `starts`. `seq` must be upper-case A/C/G/T/N. */
export function windowStats(seq: string, starts: ArrayLike<number>, window: number): WindowStats {
  const n = starts.length;
  const gc = new Float32Array(n);
  const nFraction = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s = starts[i]!;
    let g = 0;
    let nn = 0;
    for (let p = s; p < s + window; p++) {
      const c = seq.charCodeAt(p);
      if (c === 71 /* G */ || c === 67 /* C */) g++;
      else if (c === 78 /* N */) nn++;
    }
    const acgt = window - nn;
    gc[i] = acgt > 0 ? g / acgt : Number.NaN;
    nFraction[i] = nn / window;
  }
  return { gc, nFraction };
}

/**
 * Initial status of every window: SkippedN when its N fraction is MORE than `maxNFraction`, otherwise Pending.
 * Returns the status array and the number of windows skipped for N (counted, reported, never silent).
 */
export function initialStatus(nFraction: Float32Array, maxNFraction: number): { status: Uint8Array; skippedN: number } {
  const status = new Uint8Array(nFraction.length);
  let skippedN = 0;
  // Float32 storage of k/70 is not exact; compare with a small epsilon so 0.05 behaves as "more than 5%".
  const limit = maxNFraction + 1e-6;
  for (let i = 0; i < nFraction.length; i++) {
    if (nFraction[i]! > limit) {
      status[i] = Status.SkippedN;
      skippedN++;
    }
  }
  return { status, skippedN };
}

/** Result of cleaning raw user text into the alphabet the engine accepts (A/C/G/T/N). */
export interface CleanedSequence {
  sequence: string;
  /** Characters that were not A/C/G/T/N and were replaced by N (counted, reported to the user). */
  replacedByN: number;
  /** Distinct offending characters (first 12), for the message. */
  replacedChars: string[];
}

/**
 * Whitespace and digits are removed, letters upper-cased (soft-masked lower-case FASTA is common), anything else that is
 * not A/C/G/T/N (IUPAC codes such as R/Y, U, gaps, ...) becomes N, and the count is reported.
 */
export function cleanSequence(raw: string): CleanedSequence {
  const up = raw.replace(/[\s\d]/g, "").toUpperCase();
  if (!/[^ACGTN]/.test(up)) return { sequence: up, replacedByN: 0, replacedChars: [] };
  const bad = new Set<string>();
  let replaced = 0;
  const out = up.replace(/[^ACGTN]/g, (c) => {
    replaced++;
    if (bad.size < 12) bad.add(c);
    return "N";
  });
  return { sequence: out, replacedByN: replaced, replacedChars: [...bad] };
}

/** The exact string sent to the engine for one window on one strand. */
export function windowSequence(seq: string, start: number, window: number, strand: "+" | "-"): string {
  const w = seq.slice(start, start + window);
  return strand === "+" ? w : reverseComplement(w);
}
