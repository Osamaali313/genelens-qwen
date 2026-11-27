/**
 * Orchestration, persistence and privacy of the learning loop, with a fake scorer and a temp directory (no Electron,
 * no engine, no network). Covers: feedback capture, memory, resume-safe import with a per-sequence cache, adoption
 * and rejection, profile files contain no sequences, profiles bound to the model hash, export/import round trip,
 * one-click wipe, and the IPC schemas.
 */
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AdaptService, type Scorer } from "../src/main/adapt";
import { AdaptStore } from "../src/main/adapt-store";
import { AdaptActivateRequest, AdaptFeedbackRequest, AdaptIdRequest, AdaptWipeRequest, Channels } from "../src/shared/ipc";
import { makeRng } from "../src/shared/adapt/rng";
import { parseProfile, ProfileError } from "../src/shared/adapt/profile";

const MODEL_A = "a".repeat(64);
const MODEL_B = "b".repeat(64);
const gaussian = (rng: () => number) => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
function randSeq(rng: () => number, len = 70) { let s = ""; for (let i = 0; i < len; i++) s += "ACGT"[Math.floor(rng() * 4)]; return s; }

/** A fake engine: the raw logit of a sequence is whatever the test registered for it. */
class FakeScorer implements Scorer {
  z = new Map<string, number>();
  calls = 0;
  failAfter = Infinity;
  delayMs = 0;
  async score(sequence: string, signal?: AbortSignal) {
    if (this.calls >= this.failAfter) throw new Error("engine is not ready");
    this.calls++;
    if (this.delayMs) await new Promise((r) => setTimeout(r, this.delayMs));
    if (signal?.aborted) throw new Error("aborted");
    const z = this.z.get(sequence) ?? 0;
    const p1 = sigmoid(z);
    return { p1, label: (p1 > 0.5 ? 1 : 0) as 0 | 1, ms: 1 };
  }
}

let dir: string;
let modelSha = MODEL_A;
let scorer: FakeScorer;
let svc: AdaptService;
const events: { channel: string; payload: unknown }[] = [];
let clock = 0;

function make(): AdaptService {
  return new AdaptService({
    root: path.join(dir, "profiles"), scorer, engineReady: () => true,
    getModel: () => ({ sha256: modelSha, promptVersion: "genelens-prompt-v2-raw" }),
    emit: (channel, payload) => events.push({ channel, payload }),
    now: () => new Date(Date.UTC(2026, 10, 26, 12, 0, clock++))
  });
}
beforeEach(() => { dir = mkdtempSync(path.join(os.tmpdir(), "genelens-adapt-")); modelSha = MODEL_A; scorer = new FakeScorer(); events.length = 0; clock = 0; svc = make(); });
afterEach(() => rmSync(dir, { recursive: true, force: true }));

/** Informative but overconfident score (calibration has something real to fix). */
function overconfident(n: number, seed: number) {
  const rng = makeRng(seed);
  const rows: { sequence: string; label: 0 | 1 }[] = [];
  for (let i = 0; i < n; i++) {
    const sequence = randSeq(rng);
    const label = (rng() < 0.5 ? 1 : 0) as 0 | 1;
    scorer.z.set(sequence, 12 * ((label ? 0.8 : -0.8) + gaussian(rng)));
    rows.push({ sequence, label });
  }
  return rows;
}
const csv = (rows: { sequence: string; label: number }[]) => "sequence,label\n" + rows.map((r) => `${r.sequence},${r.label}`).join("\n");
async function importAll(rows: { sequence: string; label: 0 | 1 }[], name = "test") {
  const ds = svc.loadData(csv(rows), name);
  return { ds, res: await svc.importLabels("job-import", ds.datasetId, 20000) };
}

describe("feedback capture and the local memory", () => {
  it("decorate returns a handle + raw z; feedback (correct / wrong / explicit label) is appended; last label wins", async () => {
    const rng = makeRng(1);
    const seq = randSeq(rng);
    scorer.z.set(seq, 2); // base says 1
    const r = svc.decorate(seq, await scorer.score(seq));
    expect(r.sequenceHash).toBe(createHash("sha256").update(seq).digest("hex"));
    expect(r.z).toBeCloseTo(2, 6);
    expect(r.adapted).toBeUndefined(); // no active profile

    expect(svc.submitFeedback({ sequenceHash: r.sequenceHash!, verdict: "wrong" }).label).toBe(0);
    expect(svc.state().memory.count).toBe(1);
    expect(svc.submitFeedback({ sequenceHash: r.sequenceHash!, verdict: "correct" }).label).toBe(1);
    expect(svc.state().memory).toMatchObject({ count: 1, pos: 1, neg: 0 }); // same sequence: last wins
    svc.submitFeedback({ sequenceHash: r.sequenceHash!, verdict: "label", label: 0 });
    expect(svc.state().memory).toMatchObject({ count: 1, pos: 0, neg: 1 });
    const lines = readFileSync(path.join(dir, "profiles", "memory", `${MODEL_A.slice(0, 16)}.jsonl`), "utf8").trim().split("\n");
    expect(lines).toHaveLength(3); // append-only: history is kept
  });
  it("feedback on a result the app no longer holds is refused with a clear message", () => {
    expect(() => svc.submitFeedback({ sequenceHash: "0".repeat(64), verdict: "wrong" })).toThrow(/analyse the sequence again/);
  });
  it("export contains everything stored; wipe removes it", async () => {
    const rows = overconfident(30, 2);
    await importAll(rows);
    const ex = svc.exportMemory();
    expect(ex.rows).toBe(30);
    expect(ex.text).toContain(rows[0].sequence);
    svc.wipe("memory");
    expect(svc.state().memory.count).toBe(0);
    expect(svc.exportMemory().rows).toBe(0);
  });
});

describe("import job: per-sequence cache, cancel and resume", () => {
  it("scores each distinct sequence once; re-importing the same file scores nothing", async () => {
    const rows = overconfident(40, 3);
    const { res } = await importAll(rows.concat(rows.slice(0, 10))); // 10 exact duplicates
    expect(res.scored).toBe(40);
    expect(scorer.calls).toBe(40);
    const again = await importAll(rows);
    expect(again.res.scored).toBe(0);
    expect(again.res.skipped).toBe(40);
    expect(scorer.calls).toBe(40);
  });
  it("a changed label for a known sequence is re-labelled without re-scoring", async () => {
    const rows = overconfident(20, 4);
    await importAll(rows);
    const flipped = rows.map((r, i) => (i === 0 ? { ...r, label: (1 - r.label) as 0 | 1 } : r));
    const { res } = await importAll(flipped);
    expect(res.scored).toBe(0);
    expect(scorer.calls).toBe(20);
    const rec = svc.exportMemory().text.split("\n").find((l) => l.startsWith(rows[0].sequence))!;
    expect(rec.split(",")[1]).toBe(String(flipped[0].label));
  });
  it("cancel keeps what was scored; a second run resumes with only the remainder", async () => {
    const rows = overconfident(30, 5);
    scorer.delayMs = 5;
    const ds = svc.loadData(csv(rows));
    const p = svc.importLabels("job-c", ds.datasetId, 20000);
    await new Promise((r) => setTimeout(r, 60));
    svc.cancel("job-c");
    const first = await p;
    expect(first.cancelled).toBe(true);
    expect(first.memoryCount).toBeGreaterThan(0);
    expect(first.memoryCount).toBeLessThan(30);
    scorer.delayMs = 0;
    const second = await svc.importLabels("job-d", ds.datasetId, 20000);
    expect(second.cancelled).toBe(false);
    expect(second.memoryCount).toBe(30);
    expect(second.scored + first.memoryCount).toBeGreaterThanOrEqual(30);
    expect(scorer.calls).toBeLessThanOrEqual(30 + 4); // at most the couple of in-flight rows are scored twice
  });
  it("respects the user's row cap (a seeded random subset, not the first rows) and reports an honest time estimate", async () => {
    const rows = overconfident(50, 6);
    const ds = svc.loadData(csv(rows));
    expect(ds.secondsPerRow).toBe(2.8);
    expect(ds.secondsPerRowIsMeasured).toBe(false);
    const res = await svc.importLabels("job-cap", ds.datasetId, 20);
    expect(res.scored).toBe(20);
    expect(svc.loadData(csv(rows)).secondsPerRowIsMeasured).toBe(true);
  });
  it("stops with an error after repeated engine failures instead of hanging", async () => {
    const rows = overconfident(20, 7);
    scorer.failAfter = 0;
    const ds = svc.loadData(csv(rows));
    const res = await svc.importLabels("job-f", ds.datasetId, 20000);
    expect(res.cancelled).toBe(true);
    expect(res.failed).toBeGreaterThanOrEqual(3);
    expect(events.some((e) => e.channel === Channels.adaptProgress && (e.payload as { phase: string }).phase === "error")).toBe(true);
  });
});

describe("optimize: adoption, rejection, privacy", () => {
  it("adopts a real calibration gain, the profile holds no sequences, and the raw result is returned next to the adapted one", async () => {
    const rows = overconfident(200, 8);
    await importAll(rows);
    const run = await svc.optimizeNow("job-o", "my profile", 3407);
    expect(run.report.status).toBe("completed");
    expect(run.adopted).toBe(true);
    expect(run.profile?.name).toBe("my profile");
    expect(svc.state().active?.learnedFrom).toBe(200);

    // privacy: scan EVERYTHING persisted outside the memory directory for sequences
    const root = path.join(dir, "profiles");
    const training = rows.map((r) => r.sequence);
    const dna = /[ACGT]{16,}/;
    for (const f of readdirSync(root).filter((n) => n.endsWith(".json"))) {
      const text = readFileSync(path.join(root, f), "utf8");
      expect(dna.test(text), `${f} contains a DNA run`).toBe(false);
      for (const s of training) expect(text.includes(s.slice(10, 40)), `${f} leaks a training sequence`).toBe(false);
    }
    const exported = svc.exportProfile(run.profile!.id);
    expect(dna.test(exported.text)).toBe(false);
    const parsed = parseProfile(exported.text);
    expect(parsed.model.sha256).toBe(MODEL_A);
    expect(parsed.training.datasetSha256).toMatch(/^[0-9a-f]{64}$/);
    expect(JSON.stringify(parsed)).not.toMatch(/"(sequence|seq|sequences)"/);

    // applying: raw model output untouched, adapted result added
    const probe = rows[0].sequence;
    const out = svc.decorate(probe, await scorer.score(probe));
    expect(out.p1).toBeCloseTo(sigmoid(scorer.z.get(probe)!), 12);
    expect(out.adapted).toBeDefined();
    expect(out.adapted!.p).not.toBeCloseTo(out.p1, 3);
    expect(out.adapted!.profileName).toBe("my profile");

    const log = svc.log();
    expect(log).toHaveLength(1);
    expect(log[0].adopted).toBe(true);
    expect(log[0].candidates.length).toBeGreaterThan(5);
    expect(log[0].holdout?.n).toBeGreaterThan(20);
  }, 300_000);

  it("a calibrated base model is left alone: 'No improvement found, keeping the base model', nothing persisted or activated", async () => {
    const rng = makeRng(9);
    const rows: { sequence: string; label: 0 | 1 }[] = [];
    for (let i = 0; i < 200; i++) {
      const sequence = randSeq(rng);
      const z = gaussian(rng) * 2;
      scorer.z.set(sequence, z);
      rows.push({ sequence, label: (rng() < sigmoid(z) ? 1 : 0) as 0 | 1 });
    }
    await importAll(rows);
    const run = await svc.optimizeNow("job-n", undefined, 3407);
    expect(run.adopted).toBe(false);
    expect(run.message).toContain("No improvement found, keeping the base model");
    expect(run.profile).toBeNull();
    expect(svc.state().profiles).toHaveLength(0);
    expect(svc.state().activeId).toBeNull();
    expect(readdirSync(path.join(dir, "profiles")).filter((n) => /^p-.*\.json$/.test(n))).toHaveLength(0);
    expect(svc.log()[0].adopted).toBe(false); // the decision is still logged, with the reasons
    expect(svc.log()[0].reasons.length).toBeGreaterThan(0);
  }, 300_000);

  it("refuses (and changes nothing) with too little data", async () => {
    const rows = overconfident(12, 10);
    await importAll(rows);
    const run = await svc.optimizeNow("job-t");
    expect(run.report.status).toBe("refused");
    expect(run.adopted).toBe(false);
  });

  it("only one job at a time", async () => {
    const rows = overconfident(30, 11);
    scorer.delayMs = 5;
    const ds = svc.loadData(csv(rows));
    const p = svc.importLabels("job-1", ds.datasetId, 20000);
    await expect(svc.optimizeNow("job-2")).rejects.toThrow(/another adaptation job/);
    svc.cancel("job-1");
    await p;
  });

  it("auto-optimise starts after N new feedback items when enabled", async () => {
    svc.setSettings({ autoOptimizeEvery: 3 });
    const rng = makeRng(12);
    let started = 0;
    for (let i = 0; i < 3; i++) {
      const s = randSeq(rng);
      scorer.z.set(s, 1);
      const r = svc.decorate(s, await scorer.score(s));
      if (svc.submitFeedback({ sequenceHash: r.sequenceHash!, verdict: "label", label: (i % 2) as 0 | 1 }).autoOptimizeStarted) started++;
    }
    expect(started).toBe(1);
    await new Promise((r) => setTimeout(r, 200)); // let the (refused: too few rows) auto run finish
    expect(svc.log().some((e) => e.auto)).toBe(true);
  });
});

describe("profiles are bound to the model they were fitted on", () => {
  async function adoptedProfile() {
    const rows = overconfident(200, 13);
    await importAll(rows);
    const run = await svc.optimizeNow("job-b", "bound", 3407);
    expect(run.adopted).toBe(true);
    return { rows, id: run.profile!.id };
  }
  it("a different model: not applied, cannot be activated, flagged incompatible; switching back works", async () => {
    const { rows, id } = await adoptedProfile();
    modelSha = MODEL_B;
    const probe = rows[1].sequence;
    expect(svc.decorate(probe, await scorer.score(probe)).adapted).toBeUndefined();
    expect(svc.state().active).toBeNull();
    const sum = svc.state().profiles.find((p) => p.id === id)!;
    expect(sum.compatible).toBe(false);
    expect(sum.incompatibleReason).toMatch(/different model/);
    expect(() => svc.activate(id)).toThrow(/different model/);
    modelSha = MODEL_A;
    expect(svc.decorate(probe, await scorer.score(probe)).adapted).toBeDefined();
  }, 300_000);
  it("export then import round-trips exactly; importing never overwrites or auto-activates", async () => {
    const { id } = await adoptedProfile();
    const ex = svc.exportProfile(id);
    const original = parseProfile(ex.text);
    svc.activate(null);
    const imp = svc.importProfile(ex.text);
    expect(imp.ok).toBe(true);
    expect(imp.state.profiles).toHaveLength(2); // same id existed: stored under a fresh id
    expect(imp.state.activeId).toBeNull();
    const copy = svc.store.listProfiles().find((p) => p.id !== id)!;
    expect({ ...copy, id }).toEqual(original);
    // a profile fitted on another model imports fine but is flagged
    const foreign = JSON.parse(ex.text);
    foreign.model.sha256 = MODEL_B;
    const imp2 = svc.importProfile(JSON.stringify(foreign));
    expect(imp2.ok).toBe(true);
    expect(imp2.message).toMatch(/cannot be activated/);
  }, 300_000);
  it("rejects tampered or foreign files with a clear error", () => {
    expect(() => parseProfile("{not json")).toThrow(ProfileError);
    expect(() => parseProfile(JSON.stringify({ format: "something-else" }))).toThrow(/not a valid GeneLens adaptation profile/);
    const r = svc.importProfile(JSON.stringify({ format: "genelens-adaptation-profile", version: 1 }));
    expect(r.ok).toBe(false);
  });
  it("delete and one-click reset remove profiles, deactivate, and leave the base model file untouched", async () => {
    const models = path.join(dir, "models");
    mkdirSync(models);
    const gguf = path.join(models, "genelens.gguf");
    writeFileSync(gguf, Buffer.from("GGUF-pretend-weights"));
    const before = createHash("sha256").update(readFileSync(gguf)).digest("hex");
    const { id } = await adoptedProfile();
    expect(svc.deleteProfile(id).profiles).toHaveLength(0);
    expect(svc.state().activeId).toBeNull();
    await adoptedProfile();
    svc.wipe("all");
    const st = svc.state();
    expect(st.profiles).toHaveLength(0);
    expect(st.memory.count).toBe(0);
    expect(readdirSync(path.join(dir, "profiles"))).toEqual([]);
    expect(createHash("sha256").update(readFileSync(gguf)).digest("hex")).toBe(before);
  }, 300_000);
});

describe("store hardening", () => {
  it("rejects path-traversal ids and ignores a torn last line in the memory file", () => {
    const store = new AdaptStore(path.join(dir, "s"));
    expect(() => store.getProfile("../evil")).toThrow();
    const rng = makeRng(1);
    const seq = randSeq(rng);
    const h = createHash("sha256").update(seq).digest("hex");
    store.appendMemory("0123456789abcdef", [{ v: 1, h, seq, y: 1, z: 0.5, ts: "2026-11-26T00:00:00Z", src: "import" }]);
    writeFileSync(path.join(dir, "s", "memory", "0123456789abcdef.jsonl"), readFileSync(path.join(dir, "s", "memory", "0123456789abcdef.jsonl"), "utf8") + '{"v":1,"h":"tru');
    expect(store.readMemory("0123456789abcdef")).toHaveLength(1);
    expect(existsSync(path.join(dir, "s"))).toBe(true);
  });
});

describe("IPC schemas for the learning loop", () => {
  const h = "a".repeat(64);
  it("feedback: needs a SHA-256 handle, a known verdict, and a label when the verdict is 'label'", () => {
    expect(AdaptFeedbackRequest.parse({ sequenceHash: h, verdict: "wrong" }).verdict).toBe("wrong");
    expect(() => AdaptFeedbackRequest.parse({ sequenceHash: h, verdict: "label" })).toThrow();
    expect(AdaptFeedbackRequest.parse({ sequenceHash: h, verdict: "label", label: 1 }).label).toBe(1);
    expect(() => AdaptFeedbackRequest.parse({ sequenceHash: "ACGT", verdict: "wrong" })).toThrow();
    expect(() => AdaptFeedbackRequest.parse({ sequenceHash: h, verdict: "bogus" })).toThrow();
    expect(() => AdaptFeedbackRequest.parse({ sequenceHash: h, verdict: "label", label: 2 })).toThrow();
  });
  it("profile ids cannot escape the profiles directory; wipe needs explicit confirmation", () => {
    expect(() => AdaptIdRequest.parse({ id: "../x" })).toThrow();
    expect(() => AdaptIdRequest.parse({ id: "a/b" })).toThrow();
    expect(AdaptActivateRequest.parse({ id: null }).id).toBeNull();
    expect(() => AdaptWipeRequest.parse({ what: "all" })).toThrow();
    expect(() => AdaptWipeRequest.parse({ what: "all", confirm: false })).toThrow();
    expect(AdaptWipeRequest.parse({ what: "memory", confirm: true }).what).toBe("memory");
  });
});
