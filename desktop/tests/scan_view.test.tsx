/**
 * Static-render checks of the Scan view (server-side render: no DOM, no window.genelens, effects do not run) driven by a real
 * ScanStore + ScanRunner with a fake scoring backend, plus the zoom/pan maths and the Fast screen loader.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { makeRng } from "../src/shared/adapt/rng";
import type { BatchProgress } from "../src/shared/ipc";
import type { ScoreBackend } from "../src/shared/scan/runner";
import { MIN_VIEW_SPAN, clampView, ensureVisible, fitView, isFit, panView, viewOfRegion, zoomView } from "../src/shared/scan/view";
import { parseBench, type Bench } from "../src/renderer/components/benchSchema";
import { ScanStore } from "../src/renderer/components/scanStore";
import { loadFastScreen } from "../src/renderer/components/prefilterLoader";
import { Scan, recordsFromText } from "../src/renderer/views/Scan";

const res = path.resolve(__dirname, "..", "resources");
const benchRaw = JSON.parse(readFileSync(path.join(res, "benchmarks.json"), "utf8"));
const bench = (() => { const r = parseBench(benchRaw); if (!r.ok) throw new Error(r.error); return r.data as Bench; })();
const prefilterRaw = JSON.parse(readFileSync(path.join(res, "prefilter.json"), "utf8"));

const ready = { state: "ready", modelId: "x", detail: "model loaded" } as const;
const stopped = { state: "stopped", modelId: null, detail: "engine not started" } as const;
const text = (html: string) => html.replace(/<[^>]*>/g, " ").replace(/&#x27;/g, "'").replace(/\s+/g, " ");

class Backend implements ScoreBackend {
  listener: ((p: BatchProgress) => void) | null = null;
  sent = 0;
  onBatchProgress(cb: (p: BatchProgress) => void) { this.listener = cb; return () => { this.listener = null; }; }
  async cancelBatch() { /* never cancelled here */ }
  async runBatch(jobId: string, items: { id: string; sequence: string }[]) {
    let done = 0;
    for (const it of items) {
      let h = 7; for (let i = 0; i < it.sequence.length; i++) h = Math.imul(h ^ it.sequence.charCodeAt(i), 16777619) >>> 0;
      this.sent++; done++;
      this.listener?.({ jobId, done, total: items.length, result: { id: it.id, p1: (h % 1000) / 1000, label: 0 } });
    }
    this.listener?.({ jobId, done, total: items.length, finished: true });
  }
}
const seqOf = (n: number, seed = 1) => { const r = makeRng(seed); return Array.from({ length: n }, () => "ACGT"[Math.floor(r() * 4)]).join(""); };
const render = (store: ScanStore, status: typeof ready | typeof stopped = ready) => renderToStaticMarkup(<Scan status={status} store={store} bench={bench} />);

describe("Scan view: empty state and honesty banner", () => {
  const html = render(new ScanStore(new Backend()), stopped);
  const t = text(html);
  it("states the positioning, the honesty banner and the exact measured numbers (precision 0.85, recall 0.82 at 0.5)", () => {
    expect(t).toContain("specialist, not a general chatbot");
    expect(t).toContain("balanced 70 bp windows (50% promoters)");
    expect(t).toContain("expect many false positives");
    expect(t).toContain("uncalibrated model preferences, not probabilities");
    expect(t).toContain("not validated at genome scale");
    expect(t).toContain("Research use only");
    expect(t).toContain("precision 0.85 and recall 0.82");
    const q = bench.systems!.find((s) => s.id === "gguf_Q5_K_M")!.confusion;
    expect(t).toContain(`${((q.fp / (q.fp + q.tn)) * 100).toFixed(1)}% of non-promoter windows scored 0.5 or higher`);
  });
  it("offers paste, FASTA, all four strides, an explicit reverse-complement second pass that says it doubles the cost, and the N rule", () => {
    expect(html).toContain('aria-label="Scan sequence input"');
    expect(t).toContain("Open FASTA");
    for (const s of ["70 (no overlap)", "35 (50% overlap, default)", ">17<", ">10<"]) expect(html.includes(s) || t.includes(s)).toBe(true);
    expect(t).toContain("Also scan the reverse complement");
    expect(t).toContain("It doubles the cost");
    expect(t).toContain("never padded");
    expect(t).toContain("counted and listed, never dropped silently");
  });
  it("shows no results, cost or track before anything is loaded; the engine notice appears when it is stopped", () => {
    expect(t).not.toContain("Cost before you run");
    expect(t).not.toContain("Regions table");
    expect(t).toContain("The engine is not running");
  });
});

describe("Scan view: cost before running", () => {
  it("2,100 bp at stride 35: 59 windows, a time RANGE from 2.8 and 4.8 s per window, the formula, and a Start button", () => {
    const store = new ScanStore(new Backend());
    store.setInputs([{ name: "locus", sequence: seqOf(2100) }]);
    const t = text(render(store));
    expect(t).toContain("Cost before you run");
    expect(t).toContain("Windows to consider 59");
    expect(t).toContain("2.8 min to 4.7 min");
    expect(t).toContain("2.8 to 4.8 s per window");
    expect(t).toContain("ceil((length - 70) / stride) + 1");
    expect(t).toContain("Nothing has been measured in this session yet");
    expect(t).toContain("Start scan");
    expect(t).toContain("0-based half-open");
  });
  it("reverse-complement pass doubles the windows and says so", () => {
    const store = new ScanStore(new Backend());
    store.update({ reverseComplement: true });
    store.setInputs([{ name: "locus", sequence: seqOf(2100) }]);
    const t = text(render(store));
    expect(t).toContain("Windows to consider 118");
    expect(t).toContain("Reverse-complement pass included");
  });
  it("above the default cap of 20,000 windows: an explicit message, no truncation, the raise button, and Start is disabled", () => {
    const store = new ScanStore(new Backend());
    store.setInputs([{ name: "big", sequence: seqOf(70 + 35 * 20_999, 3) }]); // 21,000 windows
    expect(store.verdict?.kind).toBe("needs-confirmation");
    const html = render(store);
    const t = text(html);
    expect(t).toContain("21,000 windows, above the default cap of 20,000");
    expect(t).toContain("Nothing is truncated");
    expect(t).toContain("Raise the cap");
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>[^]*?Start scan/);
    store.confirmCap();
    expect(store.verdict?.kind).toBe("ok");
    expect(text(render(store))).toContain("Cap raised by you to 21,000 windows");
  });
  it("above the hard maximum of 100,000 windows: refused with a message, nothing is loaded", () => {
    const store = new ScanStore(new Backend());
    store.setInputs([{ name: "huge", sequence: seqOf(70 + 35 * 100_000, 4) }]); // 100,001 windows
    expect(store.runner.records.length).toBe(0);
    const t = text(render(store));
    expect(t).toContain("hard maximum of 100,000");
    expect(t).toContain("Nothing is truncated");
    expect(t).not.toContain("Start scan");
  });
  it("a sequence shorter than one window gets one refusal message, not a crash", () => {
    const store = new ScanStore(new Backend());
    store.setInputs([{ name: "tiny", sequence: "ACGTACGT" }]);
    const t = text(render(store));
    expect(t).toContain("shorter than one 70 bp window");
    expect(t).toContain("never padded");
  });
});

describe("Scan view: finished scan with regions, track, table and exports", () => {
  it("shows the threshold slider with the uncalibrated warning, the regions table, the track with a data-table toggle, and every export", async () => {
    const store = new ScanStore(new Backend());
    store.update({ reverseComplement: true, threshold: 0.7 });
    store.setInputs([{ name: "gene1", sequence: seqOf(2100, 5) }]);
    await store.start();
    expect(store.runner.phase).toBe("finished");
    const html = render(store);
    const t = text(html);
    expect(t).toContain("Scan finished");
    expect(html).toContain('aria-label="Score threshold"');
    expect(html).toContain('type="range"');
    expect(t).toContain("uncalibrated model preference");
    expect(t).toContain("precision 0.85 and recall 0.82");
    expect(t).toContain("Regions table");
    expect(t).toContain("Start-end (1-based)");
    expect(t).toContain("Model score along the sequence");
    expect(t).toContain("Show data table");
    expect(t).toContain("threshold 0.70");
    expect(html).toContain("Track view controls");
    for (const b of ["Regions (BED)", "Regions (CSV)", "Track (bedGraph)", "Reverse track (bedGraph)", "Per-window scores (CSV)"]) expect(t).toContain(b);
    expect(t).toContain("0-based half-open");
    expect(t).toContain("valid bedGraph");
    expect(t).not.toMatch(/NaN|undefined|\[object|Infinity/);
  });
  it("multi-record scans offer a record selector", async () => {
    const store = new ScanStore(new Backend());
    store.setInputs([{ name: "a", sequence: seqOf(300, 6) }, { name: "b", sequence: seqOf(500, 7) }]);
    await store.start();
    const html = render(store);
    expect(html).toContain('aria-label="Record"');
    expect(text(html)).toContain("b (500 bp)");
  });
  it("the measured per-window speed of the session replaces the estimate for the next scan", async () => {
    const store = new ScanStore(new Backend());
    store.setInputs([{ name: "a", sequence: seqOf(500, 8) }]);
    await store.start();
    expect(store.measured).not.toBeNull();
    store.clear();
    store.setInputs([{ name: "b", sequence: seqOf(2100, 9) }]);
    expect(text(render(store))).toContain("This session measured");
  });
});

describe("Fast screen (workstream H prefilter): opt-in, default off, measured numbers only", () => {
  const fast = loadFastScreen(prefilterRaw);
  it("the bundled file validates and exposes exactly the pre-registered preset", () => {
    expect(fast).not.toBeNull();
    expect(fast!.point.keepPercentTarget).toBe(80);
    expect(fast!.prefilter.threshold).toBe(fast!.point.threshold);
  });
  it("is shown OFF by default with the measured trade-off and every required caveat", () => {
    const store = new ScanStore(new Backend());
    expect(store.prefilter).toBeUndefined();
    const html = render(store);
    const t = text(html);
    expect(html).toMatch(/aria-label="Fast screen \(k-mer prefilter\)"/);
    expect(html).not.toMatch(/checked=""[^>]*aria-label="Fast screen/);
    expect(t).toContain("optional and off by default");
    expect(t).toContain("21.0% of the model's work");
    expect(t).toContain("95.7% of true promoters");
    expect(t).toContain("-0.003");
    expect(t).toContain("-0.007 to +0.002");
    expect(t).toContain("More aggressive settings are not recommended");
    expect(t).toContain("-0.0155 MCC");
    expect(t).toContain("threshold 0.10323");
    expect(t).toContain("36.9% of true promoters");
    expect(t).toContain("does not improve precision");
    expect(t).toContain("0.862 / 0.410 / 0.113 / 0.030 vs 0.856 / 0.397 / 0.108 / 0.029");
    expect(t).toContain("unmeasured");
    expect(t).toContain("reverse-complement windows");
    expect(t).toContain("never as a score of zero");
  });
  it("when on, skipped windows are COUNTED, never sent to the engine, shown as skipped in the cost card and marked in the track", async () => {
    const be = new Backend();
    const store = new ScanStore(be);
    store.setPrefilter(fast!.prefilter, fast!.report);
    store.setInputs([{ name: "locus", sequence: seqOf(3000, 10) }]);
    const { skippedPrefilter, pending, skippedN, total } = { ...store.runner.counts }; // copy: the live counts object is mutated while scanning
    expect(skippedPrefilter).toBeGreaterThan(0);
    expect(skippedPrefilter + pending + skippedN).toBe(total);
    let t = text(render(store));
    expect(t).toContain("skipped by prefilter");
    await store.start();
    expect(be.sent).toBe(pending);
    expect(store.runner.counts.scored).toBe(pending);
    const html = render(store);
    t = text(html);
    expect(t).toContain("Estimated model time saved");
    expect(t).toContain("an estimate");
    expect(t).toContain("skipped by prefilter (not scored, not zero)"); // track legend
    // statusTrack marks exactly the bases covered by skipped windows
    const mark = store.runner.statusTrack(0, 0, 3);
    expect(Array.from(mark).some((v) => v === 1)).toBe(true);
  });
  it("fails closed: a tampered or malformed file hides the feature (null), never a half-working prefilter", () => {
    const tampered = JSON.parse(JSON.stringify(prefilterRaw));
    tampered.model.intercept += 0.001;
    expect(loadFastScreen(tampered)).toBeNull();
    expect(loadFastScreen({})).toBeNull();
    expect(loadFastScreen(null)).toBeNull();
    const noOp = JSON.parse(JSON.stringify(prefilterRaw));
    noOp.operatingPoints = noOp.operatingPoints.filter((p: { keepPercentTarget: number }) => p.keepPercentTarget !== 80);
    expect(loadFastScreen(noOp)).toBeNull();
  });
});

describe("recordsFromText", () => {
  it("splits FASTA records, treats plain text as one record, and never truncates silently", () => {
    expect(recordsFromText(">a\nACGT\n>b\nGG").records.map((r) => r.name)).toEqual(["a", "b"]);
    expect(recordsFromText("ACGT ACGT").records).toEqual([{ name: "Pasted sequence", sequence: "ACGT ACGT" }]);
    expect(recordsFromText("   ").records).toEqual([]);
    expect(recordsFromText(">a\nACGT").tooMany).toBe(false);
  });
});

describe("track viewport maths", () => {
  it("fit, clamp, zoom, pan and ensureVisible keep an integer view inside the sequence", () => {
    const L = 2100;
    expect(fitView(L)).toEqual({ from: 0, to: L });
    expect(isFit(fitView(L), L)).toBe(true);
    const z = zoomView(fitView(L), 0.5, 1050, L);
    expect(z.to - z.from).toBe(1050);
    expect(z.from).toBe(525);
    const r = makeRng(77);
    const bad: string[] = [];
    for (let k = 0; k < 2000; k++) {
      let v = fitView(L);
      for (let s = 0; s < 6; s++) {
        const op = Math.floor(r() * 3);
        v = op === 0 ? zoomView(v, r() < 0.5 ? 0.5 : 2, v.from + r() * (v.to - v.from), L) : op === 1 ? panView(v, Math.round((r() - 0.5) * 3000), L) : ensureVisible(v, Math.floor(r() * L), L);
        if (!(Number.isInteger(v.from) && Number.isInteger(v.to) && v.from >= 0 && v.to <= L && v.to - v.from >= MIN_VIEW_SPAN)) bad.push(JSON.stringify(v));
      }
    }
    expect(bad).toEqual([]);
    expect(clampView({ from: -50, to: 10 }, 100)).toEqual({ from: 0, to: 60 });
    expect(clampView({ from: 5, to: 10 }, 100)).toEqual({ from: 5, to: 5 + MIN_VIEW_SPAN });
    expect(clampView({ from: 0, to: 10 }, 10)).toEqual({ from: 0, to: 10 }); // a sequence shorter than the minimum span
    const e = ensureVisible({ from: 100, to: 200 }, 250, L);
    expect(e.to).toBe(251);
    expect(viewOfRegion(500, 570, L).from).toBeLessThan(500);
  });
});
