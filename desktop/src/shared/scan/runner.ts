/**
 * ScanRunner: owns one scan session (records, per-window typed arrays, progress) and drives scoring through the EXISTING
 * batch IPC (`runBatch` / `cancelBatch` / `onBatchProgress`) in chunks of SCAN_CHUNK windows (the IPC schema caps one call
 * at 5,000 items; ipc.ts is not changed).
 *
 * No DOM and no Electron import: the backend is injected, so the whole state machine is unit-tested with a fake backend.
 *
 * Memory: per record one Int32Array of starts, GC and N-fraction Float32Arrays; per strand a Float32Array of scores and a
 * Uint8Array of statuses. No per-window objects.
 *
 * Lifecycle:  idle -> (load) ready -> (start) running -> finished | paused (cancelled) | error
 *             paused/error -> (start) running again: only windows that are still Pending or Error are sent, so a
 *             cancelled scan resumes exactly where it stopped and never re-scores a scored window.
 */
import type { BatchProgress } from "../ipc";
import { aggregateTrack, type Aggregation } from "./track";
import { tileWindows, tooShortMessage } from "./tiling";
import { cleanSequence, initialStatus, windowSequence, windowStats } from "./windows";
import { SCAN_CHUNK, SCAN_WINDOW, Status, type ScanOptions, type Strand } from "./types";
import type { WindowTrack } from "./regions";

export interface ScoreBackend {
  runBatch(jobId: string, items: { id: string; sequence: string }[]): Promise<void>;
  cancelBatch(jobId: string): Promise<void>;
  onBatchProgress(cb: (p: BatchProgress) => void): () => void;
}

export interface StrandData {
  strand: Strand;
  /** Model score p1 per window; NaN until scored (and for skipped / error windows). */
  scores: Float32Array;
  status: Uint8Array;
  /** Prefilter score per window when a prefilter is configured, else null. */
  prefilterScore: Float32Array | null;
}

export interface ScanRecordData {
  name: string;
  length: number;
  /** Cleaned upper-case A/C/G/T/N text. */
  sequence: string;
  /** Characters that were not A/C/G/T/N and became N (reported, never silent). */
  replacedByN: number;
  tooShort: boolean;
  starts: Int32Array;
  gc: Float32Array;
  nFraction: Float32Array;
  strands: StrandData[];
}

export interface ScanCounts {
  /** Windows to consider: all records x all strands. */
  total: number;
  scored: number;
  skippedN: number;
  skippedPrefilter: number;
  errors: number;
  pending: number;
}

export type ScanPhase = "idle" | "ready" | "running" | "cancelling" | "paused" | "finished" | "error";

export interface ScanProgress {
  /** Windows scored in total (this and earlier runs of the same session). */
  scored: number;
  /** Windows that still need the engine (pending + error). */
  remaining: number;
  /** Windows scored since the current run started. */
  scoredThisRun: number;
  /** Wall-clock ms per window measured over the last ~20 results, or null before two results exist. */
  recentMsPerWindow: number | null;
  /** Wall-clock ms per window over the whole current run, or null before the first result. */
  runMsPerWindow: number | null;
  /** Estimated ms to finish at the recent rate, or null when unknown. */
  etaMs: number | null;
}

export type LoadResult = { ok: true } | { ok: false; message: string };

const RECENT = 20;
const ERROR_STREAK_LIMIT = 10;

export class ScanRunner {
  records: ScanRecordData[] = [];
  options: ScanOptions | null = null;
  phase: ScanPhase = "idle";
  message = "";
  counts: ScanCounts = { total: 0, scored: 0, skippedN: 0, skippedPrefilter: 0, errors: 0, pending: 0 };
  /** Bumped on every state change; views memoise on it. */
  version = 0;
  onChange: (() => void) | null = null;

  private jobId: string | null = null;
  private cancelRequested = false;
  private unsubscribe: (() => void) | null = null;
  private finishedWaiters = new Map<string, () => void>();
  private errorStreak = 0;
  private runStart = 0;
  private activeMs = 0;
  private scoredThisRun = 0;
  private recent: number[] = [];
  private trackCache = new Map<string, { version: number; at: number; track: Float32Array }>();
  private gcCache = new Map<number, Float32Array>();
  private statusCache = new Map<string, Float32Array>();
  private jobCounter = 0;

  constructor(private backend: ScoreBackend, private now: () => number = () => performance.now()) {}

  private phaseNow(): ScanPhase { return this.phase; }

  // ------------------------------------------------------------------------------------------------ loading
  /** Build the session arrays. Synchronous; for 100,000 windows this takes well under a second. */
  load(inputs: { name: string; sequence: string }[], options: ScanOptions): LoadResult {
    if (this.phase === "running" || this.phase === "cancelling") return { ok: false, message: "A scan is running: cancel it first." };
    try {
      const recs: ScanRecordData[] = [];
      for (const inp of inputs) {
        const cleaned = cleanSequence(inp.sequence);
        const seq = cleaned.sequence;
        const starts = tileWindows(seq.length, SCAN_WINDOW, options.stride);
        const { gc, nFraction } = windowStats(seq, starts, SCAN_WINDOW);
        const strands: StrandData[] = options.strands.map((strand) => {
          const { status } = initialStatus(nFraction, options.maxNFraction);
          const scores = new Float32Array(starts.length).fill(Number.NaN);
          let prefilterScore: Float32Array | null = null;
          if (options.prefilter) {
            const pf = options.prefilter;
            prefilterScore = new Float32Array(starts.length).fill(Number.NaN);
            for (let i = 0; i < starts.length; i++) {
              if (status[i] !== Status.Pending) continue;
              const s = pf.scoreWindow(windowSequence(seq, starts[i]!, SCAN_WINDOW, strand));
              prefilterScore[i] = s;
              if (s < pf.threshold) status[i] = Status.SkippedPrefilter;
            }
          }
          return { strand, scores, status, prefilterScore };
        });
        recs.push({
          name: inp.name, length: seq.length, sequence: seq, replacedByN: cleaned.replacedByN,
          tooShort: starts.length === 0, starts, gc, nFraction, strands
        });
      }
      this.records = recs;
      this.options = options;
      this.trackCache.clear();
      this.gcCache.clear();
      this.statusCache.clear();
      this.recount();
      this.phase = "ready";
      this.message = "";
      this.resetRunStats();
      this.bump();
      return { ok: true };
    } catch (e) {
      return { ok: false, message: (e as Error).message };
    }
  }

  /** Refusal messages for records shorter than one window (never padded). */
  refusals(): string[] {
    return this.records.filter((r) => r.tooShort).map((r) => `${r.name}: ${tooShortMessage(r.length, SCAN_WINDOW)}`);
  }

  reset(): void {
    if (this.phase === "running" || this.phase === "cancelling") return;
    this.records = [];
    this.options = null;
    this.phase = "idle";
    this.message = "";
    this.counts = { total: 0, scored: 0, skippedN: 0, skippedPrefilter: 0, errors: 0, pending: 0 };
    this.trackCache.clear();
    this.gcCache.clear();
      this.statusCache.clear();
    this.resetRunStats();
    this.bump();
  }

  // ------------------------------------------------------------------------------------------------ running
  /** Start, or resume, the scan. Resolves when the run ends (finished, paused by cancel, or error). */
  async start(): Promise<void> {
    if (!this.options || (this.phase !== "ready" && this.phase !== "paused" && this.phase !== "error")) return;
    this.cancelRequested = false;
    this.errorStreak = 0;
    this.phase = "running";
    this.message = "";
    this.resetRunStats();
    this.runStart = this.now();
    this.bump();
    this.unsubscribe = this.backend.onBatchProgress((p) => this.onProgress(p));
    const cursor = { ri: 0, si: 0, i: 0 };
    try {
      for (;;) {
        if (this.cancelRequested) break;
        const items = this.nextChunk(cursor, SCAN_CHUNK);
        if (!items.length) break;
        const jobId = `scan-${Date.now().toString(36)}-${++this.jobCounter}`;
        this.jobId = jobId;
        const done = new Promise<void>((resolve) => {
          const t = setTimeout(resolve, 5000); // a lost "finished" event must not hang the scan
          this.finishedWaiters.set(jobId, () => { clearTimeout(t); resolve(); });
        });
        await this.backend.runBatch(jobId, items);
        await done;
        this.finishedWaiters.delete(jobId);
      }
      this.activeMs += this.now() - this.runStart;
      const left = this.counts.pending + this.counts.errors;
      const was = this.phaseNow();
      if (left === 0) this.phase = "finished";
      else if (was === "error") this.phase = "error";
      else {
        this.phase = "paused";
        this.message = this.cancelRequested
          ? "Cancelled. Resume continues from where it stopped; scored windows are kept."
          : `${this.counts.errors.toLocaleString("en-US")} windows returned an engine error. Resume retries them.`;
      }
    } catch (e) {
      this.activeMs += this.now() - this.runStart;
      this.phase = "error";
      this.message = `The engine call failed: ${(e as Error).message}. Resume retries the remaining windows.`;
    } finally {
      this.unsubscribe?.();
      this.unsubscribe = null;
      this.jobId = null;
      this.bump();
    }
  }

  /** Ask the running scan to stop. In-flight windows (at most the engine's 2 slots) still arrive and are kept. */
  async cancel(): Promise<void> {
    if (this.phase !== "running") return;
    this.cancelRequested = true;
    this.phase = "cancelling";
    this.bump();
    if (this.jobId) {
      try { await this.backend.cancelBatch(this.jobId); } catch { /* the run loop reports a failing engine itself */ }
    }
  }

  private nextChunk(c: { ri: number; si: number; i: number }, max: number): { id: string; sequence: string }[] {
    const items: { id: string; sequence: string }[] = [];
    while (items.length < max && c.ri < this.records.length) {
      const rec = this.records[c.ri]!;
      const sd = rec.strands[c.si];
      if (!sd) { c.ri++; c.si = 0; c.i = 0; continue; }
      if (c.i >= rec.starts.length) {
        c.si++;
        c.i = 0;
        if (c.si >= rec.strands.length) { c.ri++; c.si = 0; }
        continue;
      }
      const st = sd.status[c.i]!;
      if (st === Status.Pending || st === Status.Error) {
        items.push({ id: `${c.ri}.${c.si}.${c.i}`, sequence: windowSequence(rec.sequence, rec.starts[c.i]!, SCAN_WINDOW, sd.strand) });
      }
      c.i++;
    }
    return items;
  }

  private onProgress(p: BatchProgress): void {
    if (p.jobId !== this.jobId) return;
    if (p.result) this.applyResult(p.result);
    if (p.finished) this.finishedWaiters.get(p.jobId)?.();
  }

  private applyResult(r: NonNullable<BatchProgress["result"]>): void {
    const parts = r.id.split(".");
    const ri = Number(parts[0]), si = Number(parts[1]), i = Number(parts[2]);
    const sd = this.records[ri]?.strands[si];
    if (!sd || !(i >= 0 && i < sd.status.length)) return;
    const prev = sd.status[i]!;
    if (prev === Status.Scored) return; // a window is never counted twice
    if (r.p1 === null || r.p1 === undefined || r.error) {
      if (prev !== Status.Error) { this.counts.errors++; if (prev === Status.Pending) this.counts.pending--; }
      sd.status[i] = Status.Error;
      if (++this.errorStreak >= ERROR_STREAK_LIMIT && !this.cancelRequested) {
        this.message = `The engine returned ${ERROR_STREAK_LIMIT} errors in a row (${r.error ?? "no score"}). The scan was paused: check the engine status, then Resume.`;
        this.phase = "error";
        this.cancelRequested = true;
        if (this.jobId) void this.backend.cancelBatch(this.jobId).catch(() => undefined);
      }
    } else {
      this.errorStreak = 0;
      if (prev === Status.Error) this.counts.errors--; else this.counts.pending--;
      sd.scores[i] = r.p1;
      sd.status[i] = Status.Scored;
      this.counts.scored++;
      this.scoredThisRun++;
      this.recent.push(this.now());
      if (this.recent.length > RECENT) this.recent.shift();
    }
    this.bump();
  }

  // ------------------------------------------------------------------------------------------------ derived data
  progress(): ScanProgress {
    const remaining = this.counts.pending + this.counts.errors;
    let recent: number | null = null;
    if (this.recent.length >= 2) recent = (this.recent[this.recent.length - 1]! - this.recent[0]!) / (this.recent.length - 1);
    const live = this.phase === "running" || this.phase === "cancelling";
    const elapsed = this.activeMs + (live ? this.now() - this.runStart : 0);
    const runMs = this.scoredThisRun > 0 ? elapsed / this.scoredThisRun : null;
    const rate = recent ?? runMs;
    return {
      scored: this.counts.scored,
      remaining,
      scoredThisRun: this.scoredThisRun,
      recentMsPerWindow: recent,
      runMsPerWindow: runMs,
      etaMs: rate !== null && live ? remaining * rate : null
    };
  }

  /** Windows of one record and strand as a WindowTrack for callRegions. */
  windowTrack(ri: number, si: number): WindowTrack {
    const rec = this.records[ri]!;
    return { starts: rec.starts, scores: rec.strands[si]!.scores, window: SCAN_WINDOW };
  }

  /**
   * Per-base aggregated score track. While a scan runs it is rebuilt at most once a second (a 100,000-window scan covers
   * millions of bases); once the run ends the next call returns the exact final track.
   */
  track(ri: number, si: number, mode: Aggregation): Float32Array {
    const key = `${ri}|${si}|${mode}`;
    const hit = this.trackCache.get(key);
    const live = this.phase === "running" || this.phase === "cancelling";
    const t = this.now();
    if (hit && (hit.version === this.version || (live && t - hit.at < 1000))) return hit.track;
    const rec = this.records[ri]!;
    const track = aggregateTrack(rec.length, rec.starts, rec.strands[si]!.scores, SCAN_WINDOW, mode);
    this.trackCache.set(key, { version: this.version, at: t, track });
    return track;
  }

  /** Per-base mean GC over the windows covering each base (deterministic, no model involved). */
  gcTrack(ri: number): Float32Array {
    let g = this.gcCache.get(ri);
    if (!g) {
      const rec = this.records[ri]!;
      g = aggregateTrack(rec.length, rec.starts, rec.gc, SCAN_WINDOW, "mean");
      this.gcCache.set(ri, g);
    }
    return g;
  }

  /**
   * Per-base marker (1, else NaN) of bases covered by at least one window with status `code` (for example
   * Status.SkippedPrefilter), so the track can show "skipped, NOT scored" instead of an empty or zero line.
   * Statuses of skipped windows are fixed at load time, so the result is cached per record and strand.
   */
  statusTrack(ri: number, si: number, code: number): Float32Array {
    const key = `${ri}|${si}|${code}`;
    let t = this.statusCache.get(key);
    if (!t) {
      const rec = this.records[ri]!;
      const sd = rec.strands[si]!;
      const flags = new Float32Array(rec.starts.length);
      for (let i = 0; i < flags.length; i++) flags[i] = sd.status[i] === code ? 1 : Number.NaN;
      t = aggregateTrack(rec.length, rec.starts, flags, SCAN_WINDOW, "max");
      this.statusCache.set(key, t);
    }
    return t;
  }

  // ------------------------------------------------------------------------------------------------ internals
  private recount(): void {
    const c: ScanCounts = { total: 0, scored: 0, skippedN: 0, skippedPrefilter: 0, errors: 0, pending: 0 };
    for (const rec of this.records) {
      for (const sd of rec.strands) {
        c.total += sd.status.length;
        for (let i = 0; i < sd.status.length; i++) {
          const s = sd.status[i]!;
          if (s === Status.Pending) c.pending++;
          else if (s === Status.Scored) c.scored++;
          else if (s === Status.SkippedN) c.skippedN++;
          else if (s === Status.SkippedPrefilter) c.skippedPrefilter++;
          else c.errors++;
        }
      }
    }
    this.counts = c;
  }

  private resetRunStats(): void {
    this.scoredThisRun = 0;
    this.recent = [];
    this.activeMs = 0;
  }

  private bump(): void {
    this.version++;
    this.onChange?.();
  }
}
