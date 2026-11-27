// Session store for the Scan view. A scan can run for hours, so its state must outlive the view: navigating to another tab
// must not lose the scan or stop it (views in this app are unmounted when you leave them). The store owns one ScanRunner,
// the user's inputs and settings, and notifies React through useSyncExternalStore with throttled updates.
//
// Runtime imports from shared/ are RELATIVE on purpose (the vitest config has no "@shared" alias).
import {
  DEFAULT_MAX_N_FRACTION, DEFAULT_STRIDE, DEFAULT_WINDOW_CAP, HARD_WINDOW_CAP, ScanRunner, capVerdict, planScan,
  type Aggregation, type CapVerdict, type Prefilter, type PrefilterReport, type ScanPlan, type ScoreBackend, type Strand
} from "../../shared/scan";

export interface ScanInput { name: string; sequence: string }

export interface ScanSettings {
  stride: number;
  reverseComplement: boolean;
  maxNFraction: number;
  aggregation: Aggregation;
  /** Score at or above which a window is called (default 0.5; an uncalibrated model preference, so it must be tuned). */
  threshold: number;
  /** Regions narrower than this many bases are dropped. */
  minWidth: number;
  /** Windows closer than this many bases are merged into one region. */
  mergeGap: number;
}

export const DEFAULT_SETTINGS: ScanSettings = {
  stride: DEFAULT_STRIDE, reverseComplement: false, maxNFraction: DEFAULT_MAX_N_FRACTION, aggregation: "max", threshold: 0.5, minWidth: 70, mergeGap: 0
};

/** Settings that change which windows exist; they can only change before a scan has started. */
const STRUCTURAL: (keyof ScanSettings)[] = ["stride", "reverseComplement", "maxNFraction"];

const windowBackend: ScoreBackend = {
  runBatch: (jobId, items) => window.genelens.runBatch(jobId, items),
  cancelBatch: (jobId) => window.genelens.cancelBatch(jobId),
  onBatchProgress: (cb) => window.genelens.onBatchProgress(cb)
};

export class ScanStore {
  readonly runner: ScanRunner;
  settings: ScanSettings = { ...DEFAULT_SETTINGS };
  inputs: ScanInput[] = [];
  plan: ScanPlan | null = null;
  /** Why nothing could be prepared (above the hard maximum, or nothing long enough to scan). */
  prepareError: string | null = null;
  /** The cap the user explicitly raised to (null = default cap). */
  capRaisedTo: number | null = null;
  /** Per-window wall time measured by the last real scan in this session. */
  measured: { msPerWindow: number; windows: number } | null = null;
  /** Optional cheap prefilter and its measured trade-off (workstream H). Not set by this workstream. */
  prefilter: Prefilter | undefined;
  prefilterReport: PrefilterReport | undefined;
  /** Bumped on every notification; the React snapshot. */
  tick = 0;

  private listeners = new Set<() => void>();
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(backend: ScoreBackend = windowBackend, now?: () => number) {
    this.runner = new ScanRunner(backend, now);
    this.runner.onChange = () => this.notify();
  }

  subscribe = (l: () => void): (() => void) => {
    this.listeners.add(l);
    return () => { this.listeners.delete(l); };
  };
  getSnapshot = (): number => this.tick;

  private emit(): void {
    this.tick++;
    for (const l of this.listeners) l();
  }

  /** Running scans emit at most about 6 times a second (100,000 results must not mean 100,000 renders). */
  private notify(): void {
    const live = this.runner.phase === "running" || this.runner.phase === "cancelling";
    if (!live) {
      if (this.timer) { clearTimeout(this.timer); this.timer = null; }
      this.emit();
      return;
    }
    if (this.timer) return;
    this.timer = setTimeout(() => { this.timer = null; this.emit(); }, 160);
  }

  get busy(): boolean { return this.runner.phase === "running" || this.runner.phase === "cancelling"; }
  get strands(): Strand[] { return this.settings.reverseComplement ? ["+", "-"] : ["+"]; }
  get cap(): number { return this.capRaisedTo ?? DEFAULT_WINDOW_CAP; }
  /** Cap verdict for the prepared plan (the cost gate shown before running). */
  get verdict(): CapVerdict | null { return this.plan ? capVerdict(this.plan.totalWindows, this.cap) : null; }

  /** Replace the input records and build the plan. Never truncates: too large or too short inputs give a message. */
  setInputs(inputs: ScanInput[]): void {
    if (this.busy) return;
    this.inputs = inputs;
    this.capRaisedTo = null;
    this.prepare();
  }

  /** (Re)build the plan and, when it is within the hard maximum, the per-window arrays. */
  prepare(): void {
    if (this.busy) return;
    this.prepareError = null;
    this.runner.reset();
    if (!this.inputs.length) { this.plan = null; this.notify(); return; }
    const lengths = this.inputs.map((r) => ({ name: r.name, length: r.sequence.replace(/[\s\d]/g, "").length }));
    const plan = planScan(lengths, { stride: this.settings.stride, strands: this.strands });
    this.plan = plan;
    if (plan.windowsPerStrand === 0) {
      this.prepareError = plan.refusals[0] ?? "Nothing to scan.";
      this.notify();
      return;
    }
    const v = capVerdict(plan.totalWindows, this.cap);
    if (v.kind === "refused") { this.prepareError = v.message; this.notify(); return; }
    const res = this.runner.load(this.inputs, { stride: this.settings.stride, strands: this.strands, maxNFraction: this.settings.maxNFraction, prefilter: this.prefilter });
    if (!res.ok) this.prepareError = res.message;
    this.notify();
  }

  update(patch: Partial<ScanSettings>): void {
    const structural = STRUCTURAL.some((k) => k in patch && patch[k] !== this.settings[k]);
    if (structural && !(this.runner.phase === "idle" || this.runner.phase === "ready")) return;
    this.settings = { ...this.settings, ...patch };
    if (structural && this.inputs.length) { this.capRaisedTo = null; this.prepare(); } else this.notify();
  }

  /** The user explicitly confirmed a scan above the default cap: raise it (never above the hard maximum). */
  confirmCap(): void {
    if (!this.plan) return;
    this.capRaisedTo = Math.min(HARD_WINDOW_CAP, Math.max(this.plan.totalWindows, DEFAULT_WINDOW_CAP));
    this.notify();
  }

  setPrefilter(pf: Prefilter | undefined, report?: PrefilterReport): void {
    this.prefilter = pf;
    this.prefilterReport = report;
    if (this.runner.phase === "ready" || this.runner.phase === "idle") this.prepare(); else this.notify();
  }

  async start(): Promise<void> {
    const v = this.verdict;
    if (!v || v.kind !== "ok") return;
    await this.runner.start();
    const p = this.runner.progress();
    if (p.scoredThisRun >= 5 && p.runMsPerWindow) this.measured = { msPerWindow: p.runMsPerWindow, windows: p.scoredThisRun };
    this.notify();
  }

  async cancel(): Promise<void> { await this.runner.cancel(); }

  /** Drop the current scan and its results (not allowed while running). */
  clear(): void {
    if (this.busy) return;
    this.inputs = [];
    this.plan = null;
    this.prepareError = null;
    this.capRaisedTo = null;
    this.runner.reset();
    this.notify();
  }
}

let singleton: ScanStore | null = null;
/** The app-wide store, created on first use (so server-side rendering in tests never touches `window`). */
export function getScanStore(): ScanStore {
  if (!singleton) singleton = new ScanStore();
  return singleton;
}
