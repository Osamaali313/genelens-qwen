/**
 * ScanRunner against a fake scoring backend that speaks the real batch-IPC contract (BatchProgress events, jobId,
 * cancel, a "finished" event). Covers chunking under the 5,000-item IPC cap, progress/ETA, cancel and exact resume,
 * error retry, N and prefilter skips, the reverse-complement second pass, and a 100,000-window scan (timed).
 */
import { describe, expect, it } from "vitest";
import { makeRng } from "../src/shared/adapt/rng";
import type { BatchProgress } from "../src/shared/ipc";
import { MAX_BATCH, reverseComplement } from "../src/shared/sequence";
import { ScanRunner, type ScoreBackend } from "../src/shared/scan/runner";
import { callRegions } from "../src/shared/scan/regions";
import { aggregateTrack } from "../src/shared/scan/track";
import { regionsToBed, trackToBedGraph, windowsToCsv } from "../src/shared/scan/export";
import { SCAN_CHUNK, Status } from "../src/shared/scan/types";
import { tileWindows, windowCount } from "../src/shared/scan/tiling";

/** Deterministic score in (0,1) from the sequence text: lets a test recompute the expected score of any window. */
function scoreOf(seq: string): number {
  let h = 2166136261;
  for (let i = 0; i < seq.length; i++) h = Math.imul(h ^ seq.charCodeAt(i), 16777619) >>> 0;
  return Math.fround((h % 100000) / 100000);
}

class FakeBackend implements ScoreBackend {
  calls: { jobId: string; items: { id: string; sequence: string }[] }[] = [];
  sentIds: string[] = [];
  cancelled = new Set<string>();
  listener: ((p: BatchProgress) => void) | null = null;
  /** ids that fail on their first attempt only */
  failOnce = new Set<string>();
  failAlways = false;
  /** results emitted per event-loop yield, and an optional hook after each result (to cancel mid-run) */
  yieldEvery = 50;
  afterResult: ((n: number) => void) | null = null;
  emitted = 0;
  private attempts = new Map<string, number>();

  onBatchProgress(cb: (p: BatchProgress) => void) { this.listener = cb; return () => { this.listener = null; }; }
  async cancelBatch(jobId: string) { this.cancelled.add(jobId); }
  async runBatch(jobId: string, items: { id: string; sequence: string }[]) {
    this.calls.push({ jobId, items });
    let done = 0;
    for (const it of items) {
      if (this.cancelled.has(jobId)) break;
      this.sentIds.push(it.id);
      const n = (this.attempts.get(it.id) ?? 0) + 1;
      this.attempts.set(it.id, n);
      done++;
      const fail = this.failAlways || (this.failOnce.has(it.id) && n === 1);
      this.listener?.({ jobId, done, total: items.length, result: fail ? { id: it.id, p1: null, label: null, error: "engine error" } : { id: it.id, p1: scoreOf(it.sequence), label: scoreOf(it.sequence) >= 0.5 ? 1 : 0 } });
      this.emitted++;
      this.afterResult?.(this.emitted);
      if (done % this.yieldEvery === 0) await new Promise((r) => setImmediate(r));
    }
    this.listener?.({ jobId, done, total: items.length, finished: true, cancelled: this.cancelled.has(jobId) });
  }
}

const randSeq = (r: () => number, n: number, alpha = "ACGT") => Array.from({ length: n }, () => alpha[Math.floor(r() * alpha.length)]).join("");
const opts = (over: Partial<Parameters<ScanRunner["load"]>[1]> = {}) => ({ stride: 35, strands: ["+" as const], maxNFraction: 0.05, ...over });

describe("ScanRunner scoring", () => {
  it("scores every window of a 2,100 bp sequence (59 windows at stride 35) and every stored score equals the score of that window's text", async () => {
    const r = makeRng(20);
    const seq = randSeq(r, 2100);
    const be = new FakeBackend();
    const run = new ScanRunner(be);
    expect(run.load([{ name: "s", sequence: seq }], opts())).toEqual({ ok: true });
    expect(run.counts.total).toBe(59);
    expect(run.phase).toBe("ready");
    await run.start();
    expect(run.phase).toBe("finished");
    expect(run.counts).toMatchObject({ total: 59, scored: 59, pending: 0, errors: 0, skippedN: 0 });
    const rec = run.records[0]!;
    expect(rec.starts.length).toBe(windowCount(2100, 70, 35));
    for (let i = 0; i < rec.starts.length; i++) expect(rec.strands[0]!.scores[i]).toBe(scoreOf(seq.slice(rec.starts[i]!, rec.starts[i]! + 70)));
  });

  it("sends chunks of at most SCAN_CHUNK windows, far below the 5,000-item IPC cap, and each window exactly once", async () => {
    const r = makeRng(21);
    const seq = randSeq(r, 70 + 35 * 2499); // 2,500 windows
    const be = new FakeBackend();
    be.yieldEvery = 1000;
    const run = new ScanRunner(be);
    run.load([{ name: "s", sequence: seq }], opts());
    await run.start();
    expect(be.calls.length).toBe(Math.ceil(2500 / SCAN_CHUNK));
    for (const c of be.calls) expect(c.items.length).toBeLessThanOrEqual(SCAN_CHUNK);
    expect(SCAN_CHUNK).toBeLessThan(MAX_BATCH);
    expect(be.sentIds.length).toBe(2500);
    expect(new Set(be.sentIds).size).toBe(2500);
    expect(run.counts.scored).toBe(2500);
  });

  it("multi-record scans keep records apart (ids carry the record index) and the sequences sent never exceed 70 bp", async () => {
    const r = makeRng(22);
    const a = randSeq(r, 300), b = randSeq(r, 500);
    const be = new FakeBackend();
    const run = new ScanRunner(be);
    run.load([{ name: "a", sequence: a }, { name: "b", sequence: b }], opts({ stride: 70 }));
    await run.start();
    expect(run.records.map((x) => x.strands[0]!.scores.length)).toEqual([windowCount(300, 70, 70), windowCount(500, 70, 70)]);
    for (const c of be.calls) for (const it of c.items) expect(it.sequence.length).toBe(70);
    const rb = run.records[1]!;
    for (let i = 0; i < rb.starts.length; i++) expect(rb.strands[0]!.scores[i]).toBe(scoreOf(b.slice(rb.starts[i]!, rb.starts[i]! + 70)));
  });

  it("reverse-complement pass is a separate second strand: the engine receives reverse complements and the cost doubles", async () => {
    const r = makeRng(23);
    const seq = randSeq(r, 700);
    const be = new FakeBackend();
    const run = new ScanRunner(be);
    run.load([{ name: "s", sequence: seq }], opts({ strands: ["+", "-"] }));
    const n = windowCount(700, 70, 35);
    expect(run.counts.total).toBe(2 * n);
    await run.start();
    expect(run.counts.scored).toBe(2 * n);
    const rec = run.records[0]!;
    for (let i = 0; i < n; i++) {
      const w = seq.slice(rec.starts[i]!, rec.starts[i]! + 70);
      expect(rec.strands[0]!.scores[i]).toBe(scoreOf(w));
      expect(rec.strands[1]!.scores[i]).toBe(scoreOf(reverseComplement(w)));
    }
  });

  it("a sequence shorter than one window is refused with a message and does not crash; other records still scan", async () => {
    const r = makeRng(24);
    const be = new FakeBackend();
    const run = new ScanRunner(be);
    run.load([{ name: "tiny", sequence: "ACGT" }, { name: "ok", sequence: randSeq(r, 140) }], opts());
    expect(run.refusals().length).toBe(1);
    expect(run.refusals()[0]).toContain("tiny");
    await run.start();
    expect(run.phase).toBe("finished");
    expect(run.counts.scored).toBe(windowCount(140, 70, 35));
    const empty = new ScanRunner(new FakeBackend());
    expect(empty.load([], opts())).toEqual({ ok: true });
    await empty.start();
    expect(empty.counts.total).toBe(0);
  });

  it("windows with too many N are skipped, COUNTED, and never sent to the engine", async () => {
    const r = makeRng(25);
    const seq = randSeq(r, 400, "ACGT").slice(0, 150) + "N".repeat(100) + randSeq(r, 150);
    const be = new FakeBackend();
    const run = new ScanRunner(be);
    run.load([{ name: "s", sequence: seq }], opts());
    const { status } = run.records[0]!.strands[0]!;
    const skipped = Array.from(status).filter((s) => s === Status.SkippedN).length;
    expect(skipped).toBeGreaterThan(0);
    expect(run.counts.skippedN).toBe(skipped);
    await run.start();
    expect(run.counts.scored + skipped).toBe(run.counts.total);
    expect(run.phase).toBe("finished");
    for (const c of be.calls) for (const it of c.items) expect(it.sequence.split("N").length - 1).toBeLessThanOrEqual(3);
  });

  it("an optional prefilter skips windows below its threshold: counted, reported, not sent to the engine", async () => {
    const r = makeRng(26);
    const seq = randSeq(r, 1000);
    const be = new FakeBackend();
    const run = new ScanRunner(be);
    const prefilter = { id: "gc-test", scoreWindow: (s: string) => [...s].filter((c) => c === "G" || c === "C").length / s.length, threshold: 0.5 };
    run.load([{ name: "s", sequence: seq }], opts({ prefilter }));
    const rec = run.records[0]!;
    let expectSkipped = 0;
    for (let i = 0; i < rec.starts.length; i++) if (prefilter.scoreWindow(seq.slice(rec.starts[i]!, rec.starts[i]! + 70)) < 0.5) expectSkipped++;
    expect(expectSkipped).toBeGreaterThan(0);
    expect(run.counts.skippedPrefilter).toBe(expectSkipped);
    await run.start();
    expect(be.sentIds.length).toBe(rec.starts.length - expectSkipped);
    expect(run.counts.scored).toBe(rec.starts.length - expectSkipped);
    expect(rec.strands[0]!.prefilterScore).not.toBeNull();
    const csv = windowsToCsv([{ record: "s", strand: "+", window: 70, starts: rec.starts, scores: rec.strands[0]!.scores, status: rec.strands[0]!.status, gc: rec.gc, nFraction: rec.nFraction, prefilterScore: rec.strands[0]!.prefilterScore }]);
    expect(csv.split("\n").filter((l) => l.includes("skipped_prefilter")).length).toBe(expectSkipped);
  });

  it("non-ACGTN characters are turned into N, counted on the record, and the affected windows follow the N rule", () => {
    const run = new ScanRunner(new FakeBackend());
    run.load([{ name: "s", sequence: "ACGT".repeat(20) + "RYKM".repeat(10) }], opts());
    expect(run.records[0]!.replacedByN).toBe(40);
    expect(run.counts.skippedN).toBeGreaterThan(0);
  });
});

describe("cancel and resume", () => {
  it("cancel pauses; resume scores only what is left; no window is ever scored twice; final scores equal a clean run", async () => {
    const r = makeRng(30);
    const seq = randSeq(r, 70 + 35 * 299); // 300 windows
    const be = new FakeBackend();
    const run = new ScanRunner(be);
    run.load([{ name: "s", sequence: seq }], opts());
    let cancelled = false;
    be.afterResult = (n) => { if (n === 100 && !cancelled) { cancelled = true; void run.cancel(); } };
    await run.start();
    expect(run.phase).toBe("paused");
    expect(run.message).toContain("Resume");
    const scoredAtPause = run.counts.scored;
    expect(scoredAtPause).toBeGreaterThanOrEqual(100);
    expect(scoredAtPause).toBeLessThan(300);
    expect(run.counts.pending).toBe(300 - scoredAtPause);
    const sentBefore = be.sentIds.length;
    be.afterResult = null;
    await run.start(); // resume
    expect(run.phase).toBe("finished");
    expect(run.counts.scored).toBe(300);
    expect(be.sentIds.length - sentBefore).toBe(300 - scoredAtPause); // only the remainder was sent
    expect(new Set(be.sentIds).size).toBe(300);
    const rec = run.records[0]!;
    for (let i = 0; i < 300; i++) expect(rec.strands[0]!.scores[i]).toBe(scoreOf(seq.slice(rec.starts[i]!, rec.starts[i]! + 70)));
  });

  it("windows that errored are retried on resume and nothing else is re-sent", async () => {
    const r = makeRng(31);
    const seq = randSeq(r, 70 + 35 * 49); // 50 windows
    const be = new FakeBackend();
    be.failOnce = new Set(["0.0.3", "0.0.4", "0.0.20"]);
    const run = new ScanRunner(be);
    run.load([{ name: "s", sequence: seq }], opts());
    await run.start();
    expect(run.phase).toBe("paused");
    expect(run.counts).toMatchObject({ scored: 47, errors: 3, pending: 0 });
    expect(run.message).toContain("3 windows returned an engine error");
    await run.start();
    expect(run.phase).toBe("finished");
    expect(run.counts).toMatchObject({ scored: 50, errors: 0, pending: 0 });
    expect(be.sentIds.length).toBe(53);
  });

  it("ten consecutive engine errors pause the scan with a clear message instead of burning through every window", async () => {
    const r = makeRng(32);
    const be = new FakeBackend();
    be.failAlways = true;
    const run = new ScanRunner(be);
    run.load([{ name: "s", sequence: randSeq(r, 70 + 35 * 99) }], opts());
    await run.start();
    expect(run.phase).toBe("error");
    expect(run.message).toContain("10 errors in a row");
    expect(be.sentIds.length).toBeLessThan(100);
    be.failAlways = false;
    await run.start();
    expect(run.phase).toBe("finished");
  });

  it("a rejected engine call leaves a resumable error state", async () => {
    const r = makeRng(33);
    const be = new FakeBackend();
    const run = new ScanRunner(be);
    run.load([{ name: "s", sequence: randSeq(r, 300) }], opts());
    const orig = be.runBatch.bind(be);
    let first = true;
    be.runBatch = async (j, items) => { if (first) { first = false; throw new Error("engine stopped"); } return orig(j, items); };
    await run.start();
    expect(run.phase).toBe("error");
    expect(run.message).toContain("engine stopped");
    await run.start();
    expect(run.phase).toBe("finished");
  });
});

describe("progress and ETA", () => {
  it("reports the rate from the last results and an ETA while running, none after the run", async () => {
    const r = makeRng(40);
    let t = 0;
    const be = new FakeBackend();
    be.yieldEvery = 1;
    const run = new ScanRunner(be, () => t);
    run.load([{ name: "s", sequence: randSeq(r, 70 + 35 * 59) }], opts()); // 60 windows
    expect(run.progress().etaMs).toBeNull();
    const seen: { done: number; eta: number | null; rate: number | null }[] = [];
    be.afterResult = (n) => { t += 2000; if (n % 20 === 0) { const p = run.progress(); seen.push({ done: p.scored, eta: p.etaMs, rate: p.recentMsPerWindow }); } };
    await run.start();
    expect(seen.length).toBe(3);
    for (const s of seen) expect(s.rate).toBe(2000);
    expect(seen[0]!.eta).toBe((60 - 20) * 2000);
    expect(seen[1]!.eta).toBe((60 - 40) * 2000);
    expect(run.progress().etaMs).toBeNull();
    expect(run.progress().remaining).toBe(0);
  });
});

describe("100,000 windows (the largest allowed scan)", () => {
  it("prepares, scores through the chunked IPC path, aggregates, calls regions and builds exports; timings are measured and bounded", async () => {
    const r = makeRng(50);
    const len = 70 + 35 * 99_999; // exactly 100,000 windows at stride 35
    const parts: string[] = [];
    for (let i = 0; i < len; i += 100_000) parts.push(randSeq(r, Math.min(100_000, len - i)));
    const seq = parts.join("");
    expect(windowCount(len, 70, 35)).toBe(100_000);

    const be = new FakeBackend();
    be.yieldEvery = 500;
    const run = new ScanRunner(be);
    const t0 = performance.now();
    run.load([{ name: "big", sequence: seq }], opts());
    const tLoad = performance.now() - t0;
    expect(run.counts.total).toBe(100_000);

    // event-loop watchdog: the longest gap between ticks while results stream in is the longest UI freeze a user would see
    let maxGap = 0, last = performance.now();
    const timer = setInterval(() => { const now = performance.now(); maxGap = Math.max(maxGap, now - last); last = now; }, 5);
    const t1 = performance.now();
    await run.start();
    const tRun = performance.now() - t1;
    clearInterval(timer);
    expect(run.phase).toBe("finished");
    expect(run.counts.scored).toBe(100_000);
    expect(be.calls.length).toBe(100);
    expect(be.calls.every((c) => c.items.length <= SCAN_CHUNK)).toBe(true);

    const t2 = performance.now();
    const track = run.track(0, 0, "max");
    const tTrack = performance.now() - t2;
    const t3 = performance.now();
    const regions = callRegions(run.windowTrack(0, 0), 0.5, 70, 0);
    const tRegions = performance.now() - t3;
    const t4 = performance.now();
    const rec = run.records[0]!;
    const csv = windowsToCsv([{ record: "big", strand: "+", window: 70, starts: rec.starts, scores: rec.strands[0]!.scores, status: rec.strands[0]!.status, gc: rec.gc, nFraction: rec.nFraction }]);
    const bg = trackToBedGraph("big", track);
    const bed = regionsToBed("big", regions, "+");
    const tExport = performance.now() - t4;

    // correctness at scale against the independent per-window recomputation
    expect(track.length).toBe(len);
    expect(csv.split("\n").length).toBe(100_002);
    expect(bg.length).toBeGreaterThan(0);
    expect(regions.length).toBeGreaterThan(0);
    for (const g of regions) { expect(g.start).toBeGreaterThanOrEqual(0); expect(g.end).toBeLessThanOrEqual(len); }
    expect(bed.trim().split("\n").length).toBe(regions.length);
    const ref = aggregateTrack(len, tileWindows(len, 70, 35), rec.strands[0]!.scores, 70, "max");
    expect(track[12345]).toBe(ref[12345]);

    const typedBytes = rec.starts.byteLength + rec.gc.byteLength + rec.nFraction.byteLength + rec.strands[0]!.scores.byteLength + rec.strands[0]!.status.byteLength;
    // Printed so the figures can be quoted in the report; the assertions are generous bounds, not benchmarks.
    console.log(`[scan-100k] windows=100000 bases=${len} load=${tLoad.toFixed(0)}ms run(fake instant engine, 100 chunks)=${tRun.toFixed(0)}ms track(max)=${tTrack.toFixed(0)}ms regions=${tRegions.toFixed(0)}ms (${regions.length}) exports=${tExport.toFixed(0)}ms maxEventLoopGap=${maxGap.toFixed(0)}ms perWindowTypedArrays=${(typedBytes / 1e6).toFixed(2)}MB`);
    expect(tLoad).toBeLessThan(5000);
    expect(tRun).toBeLessThan(30_000);
    expect(tTrack).toBeLessThan(3000);
    expect(tRegions).toBeLessThan(1000);
    expect(maxGap).toBeLessThan(1500);
  }, 120_000);
});
