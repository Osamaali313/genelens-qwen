/**
 * Orchestration of the local learning loop (main process only; no Electron imports so it is unit-testable).
 *
 * What "learning" means here, truthfully: the LLM's weights are never changed. The app (1) remembers the user's
 * labelled examples, (2) fits small models on top of the LLM's raw score z (calibration, a k-mer head, a
 * nearest-neighbour vote over the user's own examples), and (3) adopts the result only when a held-out comparison
 * shows it beats the unadapted model. All of it runs here, deterministically and seeded; nothing touches the network.
 *
 * Privacy: the feedback memory necessarily holds the user's sequences (retrieval needs them) under the local
 * profiles directory; profiles, decision logs and exports of profiles never contain sequences.
 */
import { createHash, randomBytes } from "node:crypto";
import { Channels, type AdaptActiveInfo, type AdaptDatasetInfo, type AdaptFeedbackReceipt, type AdaptImportResult, type AdaptLogEntry, type AdaptProgress, type AdaptRunResult, type AdaptSettings, type AdaptState, type AdaptedScore, type ScoreResult } from "../shared/ipc";
import { MAX_ADAPT_ROWS, dedupe, parseLabelled, summarize, type LabelledRow, type ParseReport } from "../shared/adapt/dataset";
import { optimizeSteps, type OptimizeResult } from "../shared/adapt/optimizer";
import { ProfileError, checkModelBinding, createProfile, parseProfile, serializeProfile, summarizeProfile, type AdaptationProfile } from "../shared/adapt/profile";
import { makeRng, shuffleInPlace } from "../shared/adapt/rng";
import { buildMemory, predictOne, zFromP1, type Memory, type ModelParams } from "../shared/adapt/strategy";
import { AdaptStore, type MemoryRecord, type MemorySource } from "./adapt-store";

/** The part of the sidecar this module needs (kept narrow so tests can fake it). */
export interface Scorer {
  score(sequence: string, signal?: AbortSignal): Promise<{ p1: number; label: 0 | 1; ms: number }>;
}

export interface AdaptDeps {
  /** Directory for everything this module persists (app.getPath("userData")/profiles). */
  root: string;
  scorer: Scorer;
  engineReady(): boolean;
  /** The model the engine is using: full SHA-256 of the GGUF plus the prompt version. null when none is installed. */
  getModel(): { sha256: string; promptVersion: string } | null;
  /** Broadcast to the renderer (progress, state changes). */
  emit(channel: string, payload: unknown): void;
  now?: () => Date;
}

export const DEFAULT_SECONDS_PER_ROW = 2.8; // measured on 4 CPU threads (docs/IMPLEMENTATION_STATUS.md)
const RECENT_CAP = 10000;
const PARALLEL = 2; // matches the sidecar's two slots

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const hex = (n: number) => randomBytes(n).toString("hex");

interface Recent {
  sequence: string;
  z: number;
  shownLabel: 0 | 1;
}
interface Job {
  id: string;
  kind: "import" | "optimize";
  cancelled: boolean;
  abort: AbortController;
}
interface Dataset {
  name: string;
  rows: LabelledRow[];
  parse: ParseReport;
  info: Omit<AdaptDatasetInfo, "datasetId" | "alreadyKnown" | "rowsToScore" | "secondsPerRow" | "secondsPerRowIsMeasured">;
}

export class AdaptService {
  readonly store: AdaptStore;
  private deps: AdaptDeps;
  private recent = new Map<string, Recent>();
  private datasets = new Map<string, Dataset>();
  private job: Job | null = null;
  private measuredSecondsPerRow: number | null = null;
  private memVersion = 0;
  private memCache: { sha16: string; version: number; records: MemoryRecord[] } | null = null;
  private memoryIndex: { sha16: string; version: number; memory: Memory } | null = null;
  private activeCache: AdaptationProfile | null = null;

  constructor(deps: AdaptDeps) {
    this.deps = deps;
    this.store = new AdaptStore(deps.root);
  }

  // ------------------------------------------------------------ helpers
  private now(): Date {
    return this.deps.now ? this.deps.now() : new Date();
  }
  private model(): { sha256: string; promptVersion: string; sha16: string } | null {
    const m = this.deps.getModel();
    return m ? { ...m, sha16: m.sha256.slice(0, 16) } : null;
  }
  private records(): MemoryRecord[] {
    const m = this.model();
    if (!m) return [];
    if (this.memCache && this.memCache.sha16 === m.sha16 && this.memCache.version === this.memVersion) return this.memCache.records;
    const records = this.store.readMemory(m.sha16);
    this.memCache = { sha16: m.sha16, version: this.memVersion, records };
    return records;
  }
  private memoryChanged(): void {
    this.memVersion++;
    this.memCache = null;
    this.memoryIndex = null;
  }
  private liveMemory(): Memory | null {
    const m = this.model();
    if (!m) return null;
    if (this.memoryIndex && this.memoryIndex.sha16 === m.sha16 && this.memoryIndex.version === this.memVersion) return this.memoryIndex.memory;
    const memory = buildMemory(this.records().map((r) => ({ sequence: r.seq, y: r.y })));
    this.memoryIndex = { sha16: m.sha16, version: this.memVersion, memory };
    return memory;
  }
  private remember(h: string, r: Recent): void {
    this.recent.delete(h);
    this.recent.set(h, r);
    if (this.recent.size > RECENT_CAP) this.recent.delete(this.recent.keys().next().value as string);
  }
  private progress(p: AdaptProgress): void {
    this.deps.emit(Channels.adaptProgress, p);
  }
  private notifyState(): void {
    this.deps.emit(Channels.adaptStateChanged, this.state());
  }
  private requireIdle(): void {
    if (this.job) throw new Error("another adaptation job is running; wait for it or cancel it first");
  }

  // ------------------------------------------------------------ state
  private activeProfile(): AdaptationProfile | null {
    const id = this.store.getActiveId();
    if (!id) return null;
    if (this.activeCache && this.activeCache.id === id) return this.activeCache;
    this.activeCache = this.store.getProfile(id);
    return this.activeCache;
  }

  state(): AdaptState {
    const m = this.model();
    const activeId = this.store.getActiveId();
    const profiles = this.store.listProfiles().map((p) => summarizeProfile(p, checkModelBinding(p, m?.sha256 ?? null), p.id === activeId));
    const ap = this.activeProfile();
    let active: AdaptActiveInfo | null = null;
    if (ap && checkModelBinding(ap, m?.sha256 ?? null).ok) active = { id: ap.id, name: ap.name, strategy: ap.strategy.id, family: ap.strategy.family, learnedFrom: ap.training.nRows };
    const recs = this.records();
    const pos = recs.filter((r) => r.y === 1).length;
    return {
      modelSha16: m?.sha16 ?? null,
      profiles, activeId, active,
      memory: { count: recs.length, pos, neg: recs.length - pos, sinceLastOptimize: m ? Math.max(0, recs.length - this.store.lastOptimizedAt(m.sha16)) : 0, bytes: this.store.memoryBytes() },
      settings: this.store.getSettings(),
      busy: this.job ? { jobId: this.job.id, kind: this.job.kind } : null
    };
  }

  // ------------------------------------------------------------ dataset loading (parsing happens here, in main)
  loadData(text: string, name = "pasted data"): AdaptDatasetInfo {
    const { rows, report } = parseLabelled(text, { maxRows: MAX_ADAPT_ROWS });
    const d = dedupe(rows);
    const summary = summarize(d.rows, d);
    const datasetId = `d${hex(6)}`;
    this.datasets.set(datasetId, { name, rows: d.rows, parse: report, info: { name, parse: report, summary } });
    while (this.datasets.size > 3) this.datasets.delete(this.datasets.keys().next().value as string);
    const known = this.knownCount(d.rows);
    const measured = this.measuredSecondsPerRow !== null;
    return {
      datasetId, name, parse: report, summary, alreadyKnown: known, rowsToScore: d.rows.length - known,
      secondsPerRow: this.measuredSecondsPerRow ?? DEFAULT_SECONDS_PER_ROW, secondsPerRowIsMeasured: measured
    };
  }
  private knownCount(rows: readonly LabelledRow[]): number {
    const byHash = new Map(this.records().map((r) => [r.h, r.y]));
    let n = 0;
    for (const r of rows) if (byHash.get(sha256(r.sequence)) === r.label) n++;
    return n;
  }

  // ------------------------------------------------------------ job: import labelled rows into the memory (scores them)
  async importLabels(jobId: string, datasetId: string, maxRows: number): Promise<AdaptImportResult> {
    this.requireIdle();
    const ds = this.datasets.get(datasetId);
    if (!ds) throw new Error("dataset not found: load the data again");
    const m = this.model();
    if (!m) throw new Error("no model installed");
    const job: Job = { id: jobId, kind: "import", cancelled: false, abort: new AbortController() };
    this.job = job;
    this.notifyState();
    try {
      // The cap picks a seeded random subset, not the first rows: labelled files are often sorted by class.
      const rows = shuffleInPlace(ds.rows.slice(), makeRng(3407)).slice(0, Math.min(maxRows, MAX_ADAPT_ROWS));
      const existing = new Map(this.records().map((r) => [r.h, r]));
      const out: MemoryRecord[] = [];
      const flush = () => { if (out.length) { this.store.appendMemory(m.sha16, out.splice(0)); this.memoryChanged(); } };
      const todo: { row: LabelledRow; h: string }[] = [];
      let skipped = 0;
      for (const row of rows) {
        const h = sha256(row.sequence);
        const have = existing.get(h) ?? (this.recent.has(h) ? { z: this.recent.get(h)!.z, y: -1 as number } : undefined);
        if (have && have.y === row.label) { skipped++; continue; }
        if (have) {
          // Known sequence (stored score) with a different label: re-label without re-scoring.
          out.push({ v: 1, h, seq: row.sequence, y: row.label, z: have.z, ts: this.now().toISOString(), src: "import" });
          continue;
        }
        todo.push({ row, h });
      }
      flush();

      let done = 0;
      let failed = 0;
      let scored = 0;
      let consecutiveFailures = 0;
      const t0 = Date.now();
      let next = 0;
      const worker = async () => {
        while (!job.cancelled) {
          const i = next++;
          if (i >= todo.length) return;
          const { row, h } = todo[i];
          try {
            const s = await this.deps.scorer.score(row.sequence, AbortSignal.any([job.abort.signal, AbortSignal.timeout(120_000)]));
            const z = zFromP1(s.p1);
            out.push({ v: 1, h, seq: row.sequence, y: row.label, z, ts: this.now().toISOString(), src: "import" });
            this.remember(h, { sequence: row.sequence, z, shownLabel: s.label });
            scored++;
            consecutiveFailures = 0;
          } catch (e) {
            if (job.cancelled) return;
            failed++;
            if (++consecutiveFailures >= 3) { job.cancelled = true; job.abort.abort(); this.progress({ jobId, kind: "import", phase: "error", done, total: todo.length, message: `Scoring failed: ${(e as Error).message}` }); }
          }
          done++;
          if (out.length >= 20) flush(); // resume-safe: whatever is scored is already on disk
          const elapsed = (Date.now() - t0) / 1000;
          this.measuredSecondsPerRow = elapsed / Math.max(1, done);
          this.progress({ jobId, kind: "import", phase: "scoring", done, total: todo.length, message: `Scoring ${done} of ${todo.length}`, etaSeconds: Math.round((todo.length - done) * (elapsed / Math.max(1, done))) });
        }
      };
      await Promise.all(Array.from({ length: PARALLEL }, () => worker()));
      flush();
      const cancelled = job.cancelled;
      this.progress({ jobId, kind: "import", phase: cancelled ? "cancelled" : "done", done, total: todo.length, message: cancelled ? "Stopped. Rows already scored were kept." : "Done." });
      return { jobId, scored, skipped, failed, cancelled, memoryCount: this.records().length };
    } finally {
      this.job = null;
      this.notifyState();
    }
  }

  // ------------------------------------------------------------ job: optimize on the memory
  async optimizeNow(jobId: string, name?: string, seed?: number, auto = false): Promise<AdaptRunResult> {
    this.requireIdle();
    const m = this.model();
    if (!m) throw new Error("no model installed");
    const job: Job = { id: jobId, kind: "optimize", cancelled: false, abort: new AbortController() };
    this.job = job;
    this.notifyState();
    const t0 = Date.now();
    try {
      const recs = this.records();
      const rows = recs.map((r) => ({ sequence: r.seq, z: r.z, y: r.y }));
      const it = optimizeSteps(rows, seed === undefined ? {} : { seed });
      let result: OptimizeResult | null = null;
      for (;;) {
        const step = it.next();
        if (step.done) { result = step.value; break; }
        this.progress({ jobId, kind: "optimize", phase: "protocol", done: step.value.done, total: step.value.total, message: step.value.label });
        await new Promise<void>((r) => setImmediate(r)); // let the window breathe between fits
        if (job.cancelled) {
          this.progress({ jobId, kind: "optimize", phase: "cancelled", done: step.value.done, total: step.value.total, message: "Cancelled. Nothing was changed." });
          throw new Error("cancelled");
        }
      }
      let profileId: string | undefined;
      let summary = null as AdaptRunResult["profile"];
      if (result.guard?.adopt) {
        const id = `p-${this.now().getTime().toString(36)}-${hex(3)}`;
        const profile = createProfile({
          id,
          name: name?.trim() || `Learning loop ${this.now().toISOString().slice(0, 16).replace("T", " ")}`,
          createdAt: this.now().toISOString(),
          modelSha256: m.sha256, promptVersion: m.promptVersion,
          datasetSha256: sha256(recs.map((r) => `${r.h}:${r.y}`).sort().join("\n")),
          result
        });
        this.store.saveProfile(profile);
        this.store.setActiveId(id);
        this.activeCache = profile;
        profileId = id;
        summary = summarizeProfile(profile, { ok: true }, true);
      }
      if (result.status === "completed" || result.status === "refused") this.store.setLastOptimizedAt(m.sha16, recs.length);
      this.store.appendLog(this.logEntry(result, jobId, auto, rows.length, profileId, (Date.now() - t0) / 1000));
      const { params: _drop, ...report } = result;
      void _drop;
      const message = result.status === "refused"
        ? result.refusal ?? "Not enough data."
        : result.guard?.adopt ? result.guard.verdict : "No improvement found, keeping the base model.";
      this.progress({ jobId, kind: "optimize", phase: "done", done: 1, total: 1, message });
      return { jobId, adopted: !!result.guard?.adopt, profile: summary, report, message };
    } finally {
      this.job = null;
      this.notifyState();
    }
  }

  private logEntry(r: OptimizeResult, jobId: string, auto: boolean, nRows: number, profileId: string | undefined, seconds: number): AdaptLogEntry {
    const g = r.guard;
    const o = (x: { logLoss: number; mcc: number; ece: number }) => ({ oofLogLoss: x.logLoss, oofMcc: x.mcc, oofEce: x.ece });
    return {
      id: jobId, time: this.now().toISOString(), auto, nRows, status: r.status, refusal: r.refusal,
      candidates: r.candidates.map((c) => ({ id: c.spec.id, ...o(c.oof) })),
      base: r.baseOof ? o(r.baseOof) : null,
      selected: r.selected?.id ?? null, selectionNote: r.selectionNote,
      holdout: g ? {
        n: g.nHoldout, mccBefore: g.before.mcc, mccAfter: g.after.mcc, mccDelta: g.deltas.mcc.delta, mccLo: g.deltas.mcc.lo, mccHi: g.deltas.mcc.hi,
        eceBefore: g.before.ece, eceAfter: g.after.ece, logLossBefore: g.before.logLoss, logLossAfter: g.after.logLoss
      } : null,
      adopted: !!g?.adopt, mode: g?.mode ?? "none", verdict: g?.verdict ?? r.refusal ?? "", reasons: g?.reasons ?? [], profileId, seconds
    };
  }

  cancel(jobId: string): void {
    if (this.job && this.job.id === jobId) { this.job.cancelled = true; this.job.abort.abort(); }
  }

  // ------------------------------------------------------------ feedback
  submitFeedback(req: { sequenceHash: string; verdict: "correct" | "wrong" | "label"; label?: 0 | 1 }): AdaptFeedbackReceipt {
    const m = this.model();
    if (!m) throw new Error("no model installed");
    const rec = this.recent.get(req.sequenceHash);
    if (!rec) throw new Error("that result is no longer available to the learning loop: analyse the sequence again, then give feedback");
    let label: 0 | 1;
    if (req.verdict === "label") label = req.label as 0 | 1;
    else label = req.verdict === "correct" ? rec.shownLabel : ((1 - rec.shownLabel) as 0 | 1);
    const src: MemorySource = req.verdict === "correct" ? "feedback-correct" : req.verdict === "wrong" ? "feedback-wrong" : "feedback-label";
    this.store.appendMemory(m.sha16, [{ v: 1, h: req.sequenceHash, seq: rec.sequence, y: label, z: rec.z, ts: this.now().toISOString(), src }]);
    this.memoryChanged();
    const count = this.records().length;
    const every = this.store.getSettings().autoOptimizeEvery;
    let started = false;
    if (every > 0 && !this.job && count - this.store.lastOptimizedAt(m.sha16) >= every) {
      started = true;
      void this.optimizeNow(`auto-${hex(4)}`, undefined, undefined, true).catch(() => undefined);
    }
    this.notifyState();
    return { ok: true, label, memoryCount: count, autoOptimizeStarted: started };
  }

  // ------------------------------------------------------------ applying the active profile to new scores
  private applyActive(sequence: string, z: number, withNeighbours: boolean): AdaptedScore | null {
    const m = this.model();
    const profile = this.activeProfile();
    if (!m || !profile || !checkModelBinding(profile, m.sha256).ok) return null; // never apply to a different model
    const memory = profile.strategy.family === "knn" || profile.strategy.family === "head+knn" ? this.liveMemory() : null;
    const pred = predictOne(profile.params as ModelParams, sequence, z, memory);
    const neighbours = withNeighbours && memory
      ? pred.neighbours.slice(0, 3).map((n) => ({ sequence: memory.sequences[n.index], label: memory.labels[n.index] as 0 | 1, similarity: n.similarity }))
      : [];
    return { p: pred.p, label: pred.p > 0.5 ? 1 : 0, profileId: profile.id, profileName: profile.name, strategy: profile.strategy.id, neighbours };
  }

  /** Called by the score and batch paths: adds the sequence handle, the raw logit and (when a profile is active) the adapted result. */
  decorate(sequence: string, s: { p1: number; label: 0 | 1; ms: number }, withNeighbours = true): ScoreResult {
    const h = sha256(sequence);
    const z = zFromP1(s.p1);
    let adapted: AdaptedScore | null = null;
    try { adapted = this.applyActive(sequence, z, withNeighbours); } catch { adapted = null; } // a broken profile must never break plain scoring
    this.remember(h, { sequence, z, shownLabel: adapted?.label ?? s.label });
    return adapted ? { ...s, sequenceHash: h, z, adapted } : { ...s, sequenceHash: h, z };
  }

  // ------------------------------------------------------------ profiles
  activate(id: string | null): AdaptState {
    if (id !== null) {
      const p = this.store.getProfile(id);
      if (!p) throw new Error("profile not found");
      const b = checkModelBinding(p, this.model()?.sha256 ?? null);
      if (!b.ok) throw new Error(b.reason);
      this.activeCache = p;
    } else this.activeCache = null;
    this.store.setActiveId(id);
    const s = this.state();
    this.deps.emit(Channels.adaptStateChanged, s);
    return s;
  }
  deleteProfile(id: string): AdaptState {
    this.store.deleteProfile(id);
    this.activeCache = null;
    const s = this.state();
    this.deps.emit(Channels.adaptStateChanged, s);
    return s;
  }
  exportProfile(id: string): { fileName: string; text: string } {
    const p = this.store.getProfile(id);
    if (!p) throw new Error("profile not found");
    return { fileName: `${p.name.replace(/[^A-Za-z0-9._-]+/g, "_")}.genelens-profile.json`, text: serializeProfile(p) };
  }
  importProfile(text: string): { ok: boolean; message: string; state: AdaptState } {
    try {
      const p = parseProfile(text);
      // Never overwrite an existing profile with the same id; imported profiles are never auto-activated.
      const id = this.store.getProfile(p.id) ? `p-${this.now().getTime().toString(36)}-${hex(3)}` : p.id;
      this.store.saveProfile({ ...p, id });
      const b = checkModelBinding(p, this.model()?.sha256 ?? null);
      const s = this.state();
      this.deps.emit(Channels.adaptStateChanged, s);
      return { ok: true, message: b.ok ? `Imported "${p.name}". Activate it to use it.` : `Imported "${p.name}", but it cannot be activated: ${b.reason}`, state: s };
    } catch (e) {
      return { ok: false, message: e instanceof ProfileError ? e.message : `could not import: ${(e as Error).message}`, state: this.state() };
    }
  }

  setSettings(s: AdaptSettings): AdaptState {
    this.store.setSettings(s);
    const st = this.state();
    this.deps.emit(Channels.adaptStateChanged, st);
    return st;
  }
  wipe(what: "memory" | "profiles" | "all"): AdaptState {
    this.requireIdle();
    this.store.wipe(what);
    this.memoryChanged();
    this.activeCache = null;
    if (what !== "memory") this.recent.clear();
    const s = this.state();
    this.deps.emit(Channels.adaptStateChanged, s);
    return s;
  }
  exportMemory(): { text: string; rows: number } {
    return this.store.exportMemoryCsv();
  }
  log(): AdaptLogEntry[] {
    return this.store.readLog();
  }
}
