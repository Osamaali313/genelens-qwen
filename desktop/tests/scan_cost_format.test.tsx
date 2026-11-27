/**
 * The Scan cost estimate scales with the loaded model's prompt format, using the MEASURED v2/v1 speed ratio bundled in benchmarks.json
 * (models.speed, derived from releases/evidence/windows/speed_comparison_v2spaced_vs_run1.json), shown with its range; and the Model
 * manager words the input format ("spaced (one token per base)" / "raw" / unknown: import the manifest).
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { makeRng } from "../src/shared/adapt/rng";
import type { ScoreBackend } from "../src/shared/scan/runner";
import { DEFAULT_MS_PER_WINDOW } from "../src/shared/scan/types";
import { estimateTime, formatDuration, perWindowFor, promptFormatOf } from "../src/shared/scan/plan";
import { parseBench, type Bench } from "../src/renderer/components/benchSchema";
import { ScanStore } from "../src/renderer/components/scanStore";
import { Scan } from "../src/renderer/views/Scan";
import { inputFormatLabel } from "../src/renderer/views/Models";

const RAW = "genelens-prompt-v2-raw";
const SPACED = "genelens-prompt-v2-spaced";
const benchRaw = JSON.parse(readFileSync(path.resolve(__dirname, "..", "resources", "benchmarks.json"), "utf8"));
const parse = (x: unknown): Bench => { const r = parseBench(x); if (!r.ok) throw new Error(r.error); return r.data; };
const bench = parse(benchRaw);
const speed = bench.models!.speed!;
const ratio = { ratio: speed.ratio, low: speed.low, high: speed.high };
const text = (html: string) => html.replace(/<[^>]*>/g, " ").replace(/&#x27;/g, "'").replace(/\s+/g, " ");
const ready = { state: "ready", modelId: "x", detail: "model loaded" } as const;

const idle: ScoreBackend = { onBatchProgress: () => () => undefined, cancelBatch: async () => undefined, runBatch: async () => undefined };
const seqOf = (n: number) => { const r = makeRng(1); return Array.from({ length: n }, () => "ACGT"[Math.floor(r() * 4)]).join(""); };
function scanText(promptVersion: string | null | undefined, b: Bench | null = bench): string {
  const store = new ScanStore(idle);
  store.setInputs([{ name: "locus", sequence: seqOf(2100) }]); // 59 windows at stride 35
  return text(renderToStaticMarkup(<Scan status={ready} store={store} bench={b} promptVersion={promptVersion} />));
}

describe("prompt format helpers", () => {
  it("maps the two known prompt versions and treats everything else as unknown (never as raw)", () => {
    expect(promptFormatOf(RAW)).toBe("raw");
    expect(promptFormatOf(SPACED)).toBe("spaced");
    for (const v of ["unknown", "", "raw", "spaced", "genelens-prompt-v3", null, undefined]) expect(promptFormatOf(v)).toBe("unknown");
  });
  it("the measured ratio in the bundle is the one in the evidence file: 1.21x, range 1.11x to 1.36x", () => {
    expect(speed.ratio.toFixed(2)).toBe("1.21");
    expect([speed.low.toFixed(2), speed.high.toFixed(2)]).toEqual(["1.11", "1.36"]);
    const ev = JSON.parse(readFileSync(path.resolve(__dirname, "..", "..", "releases", "evidence", "windows", "speed_comparison_v2spaced_vs_run1.json"), "utf8"));
    expect(speed.ratio).toBe(ev.ratioV2OverRun1.meanOfMeans);
    expect(speed.low).toBe(Math.min(ev.ratioV2OverRun1.adjacentPairA, ev.ratioV2OverRun1.adjacentPairB));
    expect(speed.high).toBe(Math.max(ev.ratioV2OverRun1.adjacentPairA, ev.ratioV2OverRun1.adjacentPairB));
  });
  it("raw and unknown keep the documented 2.8 to 4.8 s range; spaced multiplies it by the low and high of the measured range", () => {
    for (const f of ["raw", "unknown"] as const) {
      const p = perWindowFor(f, ratio);
      expect([p.low, p.high, p.scaled]).toEqual([DEFAULT_MS_PER_WINDOW.low, DEFAULT_MS_PER_WINDOW.high, false]);
    }
    const s = perWindowFor("spaced", ratio);
    expect(s.scaled).toBe(true);
    expect(s.low).toBeCloseTo(DEFAULT_MS_PER_WINDOW.low * speed.low, 6);
    expect(s.high).toBeCloseTo(DEFAULT_MS_PER_WINDOW.high * speed.high, 6);
    expect(s.low).toBeGreaterThan(DEFAULT_MS_PER_WINDOW.low);
    expect(s.high).toBeGreaterThan(DEFAULT_MS_PER_WINDOW.high);
  });
  it("spaced without a bundled ratio is NOT scaled (scaled=false), never silently multiplied by a made-up number", () => {
    const p = perWindowFor("spaced", null);
    expect([p.low, p.high, p.scaled, p.ratio]).toEqual([DEFAULT_MS_PER_WINDOW.low, DEFAULT_MS_PER_WINDOW.high, false, null]);
    expect(perWindowFor("spaced", { ratio: 1, low: 0, high: 1 }).scaled).toBe(false); // an invalid range is refused
  });
  it("59 windows: the total-time range follows the per-window range", () => {
    const raw = estimateTime(59, perWindowFor("raw", ratio));
    expect([formatDuration(raw.lowMs), formatDuration(raw.highMs)]).toEqual(["2.8 min", "4.7 min"]);
    const sp = estimateTime(59, perWindowFor("spaced", ratio));
    expect(sp.lowMs).toBeCloseTo(59 * DEFAULT_MS_PER_WINDOW.low * speed.low, 3);
    expect(sp.highMs).toBeCloseTo(59 * DEFAULT_MS_PER_WINDOW.high * speed.high, 3);
    expect([formatDuration(sp.lowMs), formatDuration(sp.highMs)]).toEqual(["3.0 min", "6.4 min"]);
  });
});

describe("Scan cost panel follows the loaded model's prompt format", () => {
  it("raw model: unchanged range, no scaling note", () => {
    const t = scanText(RAW);
    expect(t).toContain("2.8 min to 4.7 min");
    expect(t).toContain("2.8 to 4.8 s per window");
    expect(t).not.toContain("spaced input");
  });
  it("spaced model: the range is scaled by the measured ratio and the ratio and its range are shown", () => {
    const t = scanText(SPACED);
    expect(t).toContain("3.0 min to 6.4 min");
    expect(t).toContain("3.1 to 6.5 s per window");
    expect(t).toContain("spaced input");
    expect(t).toContain("1.21x the time per window");
    expect(t).toContain("1.11x to 1.36x");
    expect(t).not.toContain("2.8 min to 4.7 min");
    expect(t).not.toMatch(/NaN|undefined|\[object|Infinity/);
  });
  it("spaced model without a bundled speed ratio: the range is not scaled and the panel says so", () => {
    const b = JSON.parse(JSON.stringify(benchRaw));
    b.models.speed = null;
    const t = scanText(SPACED, parse(b));
    expect(t).toContain("2.8 min to 4.7 min");
    expect(t).toContain("NOT scaled and may be too low");
  });
  it("a model whose format is unknown is called out; no model information at all says nothing extra", () => {
    expect(scanText("unknown")).toContain("input format is unknown (import its manifest)");
    expect(scanText(null)).not.toContain("input format is unknown");
    expect(scanText(undefined, null)).toContain("2.8 min to 4.7 min"); // no bench either: documented range
  });
});

describe("Model manager wording of the input format", () => {
  it("spaced, raw and unknown are worded exactly", () => {
    expect(inputFormatLabel(SPACED)).toBe("Input format: spaced (one token per base)");
    expect(inputFormatLabel(RAW)).toBe("Input format: raw");
    expect(inputFormatLabel("unknown")).toBe("Input format: unknown: import the manifest next to the file");
    expect(inputFormatLabel(undefined)).toContain("unknown: import the manifest");
  });
});
