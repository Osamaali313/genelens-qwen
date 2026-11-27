/**
 * Local persistence for the learning loop. Everything lives under ONE directory (app.getPath("userData")/profiles,
 * chosen by the caller), nothing is ever sent anywhere, and the base GGUF is never touched.
 *
 *   <root>/<profileId>.json        small versioned profiles (parameters + metrics only, no sequences)
 *   <root>/active.json             which profile is active
 *   <root>/settings.json           auto-optimise setting and per-model "optimised at N examples" counters
 *   <root>/decision-log.json       what the optimizer tried and why it adopted or rejected (newest last, capped)
 *   <root>/memory/<modelSha16>.jsonl   the feedback memory: append-only, one JSON object per line
 *
 * The memory necessarily contains the user's sequences (retrieval needs them); profiles never do. Memory is kept per
 * model because the stored raw scores z are only meaningful for the model that produced them.
 */
import { appendFileSync, existsSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseProfile, serializeProfile, type AdaptationProfile } from "../shared/adapt/profile";
import type { AdaptLogEntry, AdaptSettings } from "../shared/ipc";

export const MEMORY_CAP = 20000;
const LOG_CAP = 100;
const ID_RE = /^[A-Za-z0-9_-]{1,64}$/;

export type MemorySource = "feedback-correct" | "feedback-wrong" | "feedback-label" | "import";
export interface MemoryRecord {
  v: 1;
  /** SHA-256 of the (uppercase) sequence. */
  h: string;
  seq: string;
  y: 0 | 1;
  /** Raw model logit, clamped to +-15, from the model identified by the file name. */
  z: number;
  ts: string;
  src: MemorySource;
}

interface SettingsFile {
  autoOptimizeEvery: number;
  /** modelSha16 -> number of memory examples at the last optimizer run. */
  lastOptimizedAt: Record<string, number>;
}

function atomicWrite(file: string, text: string): void {
  const tmp = `${file}.${process.pid}.tmp`;
  writeFileSync(tmp, text);
  renameSync(tmp, file);
}

function validRecord(x: unknown): x is MemoryRecord {
  if (typeof x !== "object" || x === null) return false;
  const r = x as Record<string, unknown>;
  return r["v"] === 1 && typeof r["h"] === "string" && /^[0-9a-f]{64}$/.test(r["h"]) && typeof r["seq"] === "string" && /^[ACGTN]+$/.test(r["seq"]) &&
    (r["y"] === 0 || r["y"] === 1) && typeof r["z"] === "number" && Number.isFinite(r["z"]) && typeof r["ts"] === "string" && typeof r["src"] === "string";
}

export class AdaptStore {
  readonly root: string;
  private memoryDir: string;

  constructor(root: string) {
    this.root = root;
    this.memoryDir = path.join(root, "memory");
    mkdirSync(root, { recursive: true });
  }

  // ---------------------------------------------------------------- profiles
  private profilePath(id: string): string {
    if (!ID_RE.test(id)) throw new Error("invalid profile id");
    return path.join(this.root, `${id}.json`);
  }
  listProfiles(): AdaptationProfile[] {
    const out: AdaptationProfile[] = [];
    for (const f of readdirSync(this.root)) {
      if (!f.endsWith(".json") || ["active.json", "settings.json", "decision-log.json"].includes(f)) continue;
      try { out.push(parseProfile(readFileSync(path.join(this.root, f), "utf8"))); } catch { /* skip unreadable or foreign files */ }
    }
    return out.sort((a, b) => a.createdAt.localeCompare(b.createdAt));
  }
  getProfile(id: string): AdaptationProfile | null {
    const p = this.profilePath(id);
    if (!existsSync(p)) return null;
    try { return parseProfile(readFileSync(p, "utf8")); } catch { return null; }
  }
  saveProfile(p: AdaptationProfile): void {
    atomicWrite(this.profilePath(p.id), serializeProfile(p));
  }
  deleteProfile(id: string): boolean {
    const p = this.profilePath(id);
    if (!existsSync(p)) return false;
    rmSync(p, { force: true });
    if (this.getActiveId() === id) this.setActiveId(null);
    return true;
  }
  getActiveId(): string | null {
    try {
      const j = JSON.parse(readFileSync(path.join(this.root, "active.json"), "utf8")) as { id?: unknown };
      return typeof j.id === "string" && ID_RE.test(j.id) ? j.id : null;
    } catch { return null; }
  }
  setActiveId(id: string | null): void {
    atomicWrite(path.join(this.root, "active.json"), JSON.stringify({ id }));
  }

  // ---------------------------------------------------------------- memory
  private memoryFile(modelSha16: string): string {
    if (!/^[0-9a-f]{16}$/.test(modelSha16)) throw new Error("invalid model id");
    return path.join(this.memoryDir, `${modelSha16}.jsonl`);
  }
  /** Append-only. Later records for the same sequence supersede earlier ones when read (the user changed their mind). */
  appendMemory(modelSha16: string, recs: readonly MemoryRecord[]): void {
    if (!recs.length) return;
    mkdirSync(this.memoryDir, { recursive: true });
    appendFileSync(this.memoryFile(modelSha16), recs.map((r) => JSON.stringify(r)).join("\n") + "\n");
  }
  /** Current memory: last record per sequence wins; capped at MEMORY_CAP most recent distinct sequences. */
  readMemory(modelSha16: string): MemoryRecord[] {
    const f = this.memoryFile(modelSha16);
    if (!existsSync(f)) return [];
    const byHash = new Map<string, MemoryRecord>();
    for (const line of readFileSync(f, "utf8").split("\n")) {
      if (!line) continue;
      try {
        const o: unknown = JSON.parse(line);
        if (validRecord(o)) { byHash.delete(o.h); byHash.set(o.h, o); } // delete+set keeps recency order
      } catch { /* a torn last line from a crash is ignored */ }
    }
    const all = [...byHash.values()];
    return all.length > MEMORY_CAP ? all.slice(all.length - MEMORY_CAP) : all;
  }
  memoryBytes(): number {
    if (!existsSync(this.memoryDir)) return 0;
    return readdirSync(this.memoryDir).reduce((s, f) => s + statSync(path.join(this.memoryDir, f)).size, 0);
  }
  /** Everything stored, for the user's own export (all models). */
  exportMemoryCsv(): { text: string; rows: number } {
    const lines = ["sequence,label,raw_z,timestamp,source,sequence_sha256,model_sha16"];
    let rows = 0;
    if (existsSync(this.memoryDir)) {
      for (const f of readdirSync(this.memoryDir).sort()) {
        if (!f.endsWith(".jsonl")) continue;
        const sha16 = f.slice(0, -6);
        if (!/^[0-9a-f]{16}$/.test(sha16)) continue;
        for (const r of this.readMemory(sha16)) { lines.push([r.seq, r.y, r.z, r.ts, r.src, r.h, sha16].join(",")); rows++; }
      }
    }
    return { text: lines.join("\n") + "\n", rows };
  }

  // ---------------------------------------------------------------- settings and decision log
  private readSettings(): SettingsFile {
    try {
      const j = JSON.parse(readFileSync(path.join(this.root, "settings.json"), "utf8")) as Partial<SettingsFile>;
      return {
        autoOptimizeEvery: typeof j.autoOptimizeEvery === "number" && j.autoOptimizeEvery >= 0 ? Math.floor(j.autoOptimizeEvery) : 0,
        lastOptimizedAt: j.lastOptimizedAt && typeof j.lastOptimizedAt === "object" ? j.lastOptimizedAt : {}
      };
    } catch { return { autoOptimizeEvery: 0, lastOptimizedAt: {} }; }
  }
  getSettings(): AdaptSettings {
    return { autoOptimizeEvery: this.readSettings().autoOptimizeEvery };
  }
  setSettings(s: AdaptSettings): void {
    const cur = this.readSettings();
    atomicWrite(path.join(this.root, "settings.json"), JSON.stringify({ ...cur, autoOptimizeEvery: s.autoOptimizeEvery }, null, 2));
  }
  lastOptimizedAt(modelSha16: string): number {
    return this.readSettings().lastOptimizedAt[modelSha16] ?? 0;
  }
  setLastOptimizedAt(modelSha16: string, count: number): void {
    const cur = this.readSettings();
    cur.lastOptimizedAt[modelSha16] = count;
    atomicWrite(path.join(this.root, "settings.json"), JSON.stringify(cur, null, 2));
  }
  readLog(): AdaptLogEntry[] {
    try {
      const j: unknown = JSON.parse(readFileSync(path.join(this.root, "decision-log.json"), "utf8"));
      return Array.isArray(j) ? (j as AdaptLogEntry[]) : [];
    } catch { return []; }
  }
  appendLog(e: AdaptLogEntry): void {
    const all = this.readLog().concat(e);
    atomicWrite(path.join(this.root, "decision-log.json"), JSON.stringify(all.slice(-LOG_CAP), null, 2));
  }

  // ---------------------------------------------------------------- wipe
  /** One-click delete. Only ever removes files inside `root`. */
  wipe(what: "memory" | "profiles" | "all"): void {
    if (what === "memory" || what === "all") {
      rmSync(this.memoryDir, { recursive: true, force: true });
      const cur = this.readSettings();
      if (what === "memory") atomicWrite(path.join(this.root, "settings.json"), JSON.stringify({ ...cur, lastOptimizedAt: {} }, null, 2));
    }
    if (what === "profiles" || what === "all") {
      for (const f of readdirSync(this.root)) {
        if (f === "memory") continue;
        if (f === "settings.json" && what === "profiles") continue; // settings are not profile data
        if (f.endsWith(".json") || f.endsWith(".tmp")) rmSync(path.join(this.root, f), { force: true });
      }
    }
  }
}
