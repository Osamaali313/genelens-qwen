/**
 * Aggregation (per-base track), region calling and export text, each checked against an independent naive reference and
 * against hand-computed known answers on synthetic tracks.
 */
import { describe, expect, it } from "vitest";
import { makeRng } from "../src/shared/adapt/rng";
import { aggregateTrack, coveredBases, downsampleTrack } from "../src/shared/scan/track";
import { callRegions, type Region } from "../src/shared/scan/regions";
import { regionsToBed, regionsToCsv, sanitizeChrom, trackToBedGraph, windowsToCsv } from "../src/shared/scan/export";
import { fromDisplayRange, tileWindows } from "../src/shared/scan/tiling";
import { Status } from "../src/shared/scan/types";
import { capVerdict, estimateTime, formatDuration, planScan } from "../src/shared/scan/plan";

const W = 70;

function naiveTrack(len: number, starts: number[], scores: number[], mode: "mean" | "max"): number[] {
  const out: number[] = [];
  for (let p = 0; p < len; p++) {
    const vals: number[] = [];
    starts.forEach((s, i) => { if (s <= p && p < s + W && !Number.isNaN(scores[i]!)) vals.push(scores[i]!); });
    out.push(vals.length === 0 ? NaN : mode === "max" ? Math.max(...vals) : vals.reduce((a, b) => a + b, 0) / vals.length);
  }
  return out;
}

describe("aggregateTrack", () => {
  it("matches the naive per-base reference (mean and max) on random windows with NaN gaps", () => {
    const r = makeRng(10);
    for (let k = 0; k < 150; k++) {
      const len = 70 + Math.floor(r() * 500);
      const stride = [70, 35, 17, 10, 5][Math.floor(r() * 5)]!;
      const starts = Array.from(tileWindows(len, W, stride));
      const scores = starts.map(() => (r() < 0.25 ? NaN : r()));
      for (const mode of ["mean", "max"] as const) {
        const got = aggregateTrack(len, starts, scores, W, mode);
        const want = naiveTrack(len, starts, scores, mode);
        expect(got.length).toBe(len);
        for (let p = 0; p < len; p++) {
          if (Number.isNaN(want[p]!)) expect(Number.isNaN(got[p]!), `base ${p} should be NaN (${mode})`).toBe(true);
          else expect(got[p]).toBeCloseTo(want[p]!, 5);
        }
      }
    }
  });

  it("known answer: two overlapping windows", () => {
    // len 105, windows at 0 and 35 with scores 0.2 and 0.8: bases 0-34 only window A, 35-69 both, 70-104 only window B
    const starts = [0, 35];
    const t = aggregateTrack(105, starts, [0.2, 0.8], W, "mean");
    expect(t[0]).toBeCloseTo(0.2, 6);
    expect(t[34]).toBeCloseTo(0.2, 6);
    expect(t[35]).toBeCloseTo(0.5, 6);
    expect(t[69]).toBeCloseTo(0.5, 6);
    expect(t[70]).toBeCloseTo(0.8, 6);
    expect(t[104]).toBeCloseTo(0.8, 6);
    const m = aggregateTrack(105, starts, [0.2, 0.8], W, "max");
    expect(m[34]).toBeCloseTo(0.2, 6);
    expect(m[35]).toBeCloseTo(0.8, 6);
  });

  it("bases covered only by unscored windows stay NaN (no data), not 0", () => {
    const t = aggregateTrack(140, [0, 70], [0.9, NaN], W, "max");
    expect(t[10]).toBeCloseTo(0.9, 6);
    expect(Number.isNaN(t[100]!)).toBe(true);
    expect(coveredBases(t)).toBe(70);
  });

  it("downsampleTrack keeps per-column min and max, NaN for empty columns", () => {
    const t = new Float32Array([0.1, 0.9, NaN, NaN, 0.5, 0.5, 0.2, 0.4]);
    const d = downsampleTrack(t, 0, 8, 4);
    expect(Array.from(d.max).map((v) => (Number.isNaN(v) ? null : +v.toFixed(2)))).toEqual([0.9, null, 0.5, 0.4]);
    expect(Array.from(d.min).map((v) => (Number.isNaN(v) ? null : +v.toFixed(2)))).toEqual([0.1, null, 0.5, 0.2]);
  });
});

/** Independent reference for callRegions: build base coverage by above-threshold windows, bridge gaps, then collect stats. */
function naiveRegions(len: number, starts: number[], scores: number[], thr: number, minWidth: number, gap: number): Region[] {
  const above = starts.map((s, i) => ({ s, v: scores[i]! })).filter((x) => !Number.isNaN(x.v) && x.v >= thr);
  const cov = new Uint8Array(len);
  for (const a of above) for (let p = a.s; p < a.s + W; p++) cov[p] = 1;
  const runs: [number, number][] = [];
  for (let p = 0; p < len; p++) {
    if (!cov[p]) continue;
    let q = p;
    while (q < len && cov[q]) q++;
    runs.push([p, q]);
    p = q;
  }
  const merged: [number, number][] = [];
  for (const run of runs) {
    const last = merged[merged.length - 1];
    if (last && run[0] - last[1] <= gap) last[1] = run[1];
    else merged.push([run[0], run[1]]);
  }
  return merged
    .map(([a, b]) => {
      const members = above.filter((x) => x.s >= a && x.s + W <= b);
      return { start: a, end: b, maxScore: Math.max(...members.map((m) => m.v)), meanScore: members.reduce((s, m) => s + m.v, 0) / members.length, nWindows: members.length };
    })
    .filter((r) => r.end - r.start >= minWidth);
}

describe("callRegions", () => {
  it("matches the naive base-coverage reference on 600 random tracks, thresholds, minWidth and mergeGap values", () => {
    const r = makeRng(11);
    for (let k = 0; k < 600; k++) {
      const len = 70 + Math.floor(r() * 900);
      const stride = [70, 35, 17, 10][Math.floor(r() * 4)]!;
      const starts = Array.from(tileWindows(len, W, stride));
      // clustered scores so regions actually form
      const scores = starts.map((_, i) => (r() < 0.08 ? NaN : Math.min(1, Math.max(0, 0.5 + 0.5 * Math.sin(i / (2 + r() * 6)) + (r() - 0.5) * 0.3))));
      const thr = [0.3, 0.5, 0.7, 0.9][Math.floor(r() * 4)]!;
      const minWidth = [1, 70, 105, 150][Math.floor(r() * 4)]!;
      const gap = [0, 0, 1, 10, 35, 100][Math.floor(r() * 6)]!;
      const got = callRegions({ starts, scores, window: W }, thr, minWidth, gap);
      const want = naiveRegions(len, starts, scores, thr, minWidth, gap);
      expect(got.length).toBe(want.length);
      got.forEach((g, i) => {
        expect(g.start).toBe(want[i]!.start);
        expect(g.end).toBe(want[i]!.end);
        expect(g.nWindows).toBe(want[i]!.nWindows);
        expect(g.maxScore).toBeCloseTo(want[i]!.maxScore, 9);
        expect(g.meanScore).toBeCloseTo(want[i]!.meanScore, 9);
      });
    }
  });

  it("known answer on a synthetic track: two blobs separated by a dip", () => {
    // windows at 0,35,70,...: scores high at idx 1-3, low at 4-5, high at 6-7
    const starts = [0, 35, 70, 105, 140, 175, 210, 245, 280];
    const scores = [0.1, 0.9, 0.8, 0.7, 0.2, 0.1, 0.6, 0.95, 0.3];
    const regs = callRegions({ starts, scores, window: W }, 0.5, 1, 0);
    expect(regs).toEqual([
      { start: 35, end: 175, maxScore: 0.9, meanScore: (0.9 + 0.8 + 0.7) / 3, nWindows: 3 },
      { start: 210, end: 315, maxScore: 0.95, meanScore: (0.6 + 0.95) / 2, nWindows: 2 }
    ]);
    // the gap between the blobs is 175..210 = 35 bases: bridged by mergeGap >= 35, not by 34
    expect(callRegions({ starts, scores, window: W }, 0.5, 1, 34).length).toBe(2);
    const one = callRegions({ starts, scores, window: W }, 0.5, 1, 35);
    expect(one.length).toBe(1);
    expect(one[0]).toMatchObject({ start: 35, end: 315, maxScore: 0.95, nWindows: 5 });
    // threshold is inclusive (>=)
    expect(callRegions({ starts: [0], scores: [0.5], window: W }, 0.5, 1, 0).length).toBe(1);
    expect(callRegions({ starts: [0], scores: [0.4999], window: W }, 0.5, 1, 0).length).toBe(0);
    // minWidth drops narrow regions: the second blob is 105 wide
    expect(callRegions({ starts, scores, window: W }, 0.5, 106, 0).length).toBe(1);
    expect(callRegions({ starts, scores, window: W }, 0.5, 141, 0).length).toBe(0);
  });

  it("edge cases: empty track, all below, all above, all NaN", () => {
    expect(callRegions({ starts: [], scores: [], window: W }, 0.5, 1, 0)).toEqual([]);
    expect(callRegions({ starts: [0, 35], scores: [0.1, 0.2], window: W }, 0.5, 1, 0)).toEqual([]);
    expect(callRegions({ starts: [0, 35], scores: [NaN, NaN], window: W }, 0.0, 1, 0)).toEqual([]);
    const all = callRegions({ starts: [0, 35, 70], scores: [0.6, 0.7, 0.8], window: W }, 0.5, 1, 0);
    expect(all).toEqual([{ start: 0, end: 140, maxScore: 0.8, meanScore: (0.6 + 0.7 + 0.8) / 3, nWindows: 3 }]);
  });

  it("with max aggregation and mergeGap 0, called regions are exactly the runs of bases at or above the threshold", () => {
    const r = makeRng(12);
    for (let k = 0; k < 100; k++) {
      const len = 70 + Math.floor(r() * 600);
      const starts = Array.from(tileWindows(len, W, 35));
      const scores = starts.map(() => r());
      const thr = 0.6;
      const track = aggregateTrack(len, starts, scores, W, "max");
      const regs = callRegions({ starts, scores, window: W }, thr, 1, 0);
      const inRegion = new Uint8Array(len);
      for (const g of regs) for (let p = g.start; p < g.end; p++) inRegion[p] = 1;
      for (let p = 0; p < len; p++) expect(inRegion[p] === 1).toBe(track[p]! >= thr);
    }
  });
});

describe("export text", () => {
  const regs: Region[] = [
    { start: 35, end: 175, maxScore: 0.9, meanScore: 0.8, nWindows: 3 },
    { start: 210, end: 315, maxScore: 0.95, meanScore: 0.775, nWindows: 2 }
  ];
  it("BED is 6 tab-separated columns, 0-based half-open, and coordinates round-trip through the 1-based display form", () => {
    const seq = Array.from({ length: 400 }, (_, i) => "ACGT"[(i * 7 + (i >> 3)) % 4]).join("");
    const bed = regionsToBed("chr1 some description", regs, "+");
    const lines = bed.trim().split("\n");
    expect(lines.length).toBe(2);
    for (const [i, line] of lines.entries()) {
      const c = line.split("\t");
      expect(c.length).toBe(6);
      expect(c[0]).toBe("chr1");
      const start = Number(c[1]), end = Number(c[2]);
      expect(start).toBe(regs[i]!.start);
      expect(end).toBe(regs[i]!.end);
      expect(start).toBeLessThan(end);
      expect(end).toBeLessThanOrEqual(seq.length);
      expect(Number.isInteger(Number(c[4])) && Number(c[4]) >= 0 && Number(c[4]) <= 1000).toBe(true);
      expect(c[5]).toBe("+");
      // 0-based half-open -> 1-based inclusive -> back
      const first = start + 1, last = end;
      expect(fromDisplayRange(first, last)).toEqual({ start, end });
      expect(seq.slice(start, end)).toBe(seq.slice(first - 1, last));
    }
    expect(lines[0]!.split("\t")[4]).toBe("900");
    expect(regionsToBed("x", [], "-")).toBe("");
  });

  it("regions CSV carries both coordinate systems and full-precision scores; formulas in names are neutralised", () => {
    const csv = regionsToCsv([{ record: "=HYPERLINK(1)", strand: "-", region: regs[0]! }]).trim().split("\n");
    expect(csv[0]).toBe("record,strand,start_0based,end_0based_exclusive,start_1based,end_1based_inclusive,width_bp,max_score,mean_score,n_windows");
    expect(csv[1]).toBe("'=HYPERLINK(1),-,35,175,36,175,140,0.900000,0.800000,3");
  });

  it("bedGraph is run-length encoded, never overlaps, omits bases without data, and covers the track exactly", () => {
    const track = new Float32Array([NaN, 0.5, 0.5, 0.5, 0.25, 0.25, NaN, NaN, 0.9]);
    const bg = trackToBedGraph("s1", track).trim().split("\n").map((l) => l.split("\t"));
    expect(bg).toEqual([["s1", "1", "4", "0.500000"], ["s1", "4", "6", "0.250000"], ["s1", "8", "9", "0.900000"]]);
    let prevEnd = -1;
    for (const [, a, b] of bg) { expect(Number(a)).toBeGreaterThanOrEqual(prevEnd); prevEnd = Number(b); }
    expect(trackToBedGraph("s", new Float32Array(5).fill(NaN))).toBe("");
    // realistic track: bedGraph reproduces every base value to 6 decimals
    const r = makeRng(13);
    const len = 800;
    const starts = Array.from(tileWindows(len, W, 35));
    const t = aggregateTrack(len, starts, starts.map(() => r()), W, "max");
    const back = new Float32Array(len).fill(NaN);
    for (const line of trackToBedGraph("c", t).trim().split("\n")) { const [, a, b, v] = line.split("\t"); for (let p = Number(a); p < Number(b); p++) back[p] = Number(v); }
    for (let p = 0; p < len; p++) expect(back[p]).toBeCloseTo(t[p]!, 5);
  });

  it("per-window CSV has one row per window with both coordinate systems, empty cells for missing values, and status names", () => {
    const csv = windowsToCsv([{
      record: "r,1", strand: "+", window: W, starts: [0, 35, 70], scores: [0.75, NaN, NaN], status: [Status.Scored, Status.SkippedN, Status.Pending],
      gc: [0.5, NaN, 0.25], nFraction: [0, 1, 0]
    }]).trim().split("\n");
    expect(csv.length).toBe(4);
    expect(csv[1]).toBe('"r,1",+,0,0,70,1,70,0.5000,0.0000,scored,0.750000,');
    expect(csv[2]).toBe('"r,1",+,1,35,105,36,105,,1.0000,skipped_n,,');
    expect(csv[3]).toBe('"r,1",+,2,70,140,71,140,0.2500,0.0000,not_scored,,');
    for (const l of csv.slice(1)) expect(l.length).toBeGreaterThan(10);
  });

  it("sanitizeChrom keeps the first token and never emits tabs or empty names", () => {
    expect(sanitizeChrom("chr1 | gene X")).toBe("chr1");
    expect(sanitizeChrom("  ")).toBe("sequence");
    expect(sanitizeChrom("a\tb")).toBe("a");
  });
});

describe("cost plan and caps", () => {
  it("counts windows per record and strand, doubles for the reverse-complement pass, and refuses short records without a crash", () => {
    const one = planScan([{ name: "a", length: 2100 }, { name: "short", length: 40 }], { stride: 35, strands: ["+"] });
    expect(one.windowsPerStrand).toBe(59);
    expect(one.totalWindows).toBe(59);
    expect(one.refusals.length).toBe(1);
    expect(one.refusals[0]).toContain("short");
    expect(one.records[1]!.tooShort).toBe(true);
    const two = planScan([{ name: "a", length: 2100 }], { stride: 35, strands: ["+", "-"] });
    expect(two.totalWindows).toBe(118);
  });

  it("time estimate is a range from the documented per-window times; the measured value is separate", () => {
    const e = estimateTime(59);
    expect(e.lowMs).toBe(59 * 2800);
    expect(e.highMs).toBe(59 * 4800);
    expect(e.measuredMs).toBeNull();
    expect(estimateTime(100, undefined, 3000).measuredMs).toBe(300_000);
    expect(formatDuration(45_000)).toBe("45 s");
    expect(formatDuration(165_000)).toBe("2.8 min");
    expect(formatDuration(20_000 * 2800)).toBe("15.6 h");
    expect(formatDuration(100_000 * 4800)).toBe("5.6 days");
    expect(formatDuration(NaN)).toBe("unknown");
  });

  it("cap: ok up to 20,000; needs explicit confirmation up to 100,000; refused above; never truncates", () => {
    expect(capVerdict(20_000).kind).toBe("ok");
    const over = capVerdict(20_001);
    expect(over.kind).toBe("needs-confirmation");
    if (over.kind === "needs-confirmation") { expect(over.raiseTo).toBe(20_001); expect(over.message).toContain("Nothing is truncated"); }
    expect(capVerdict(100_000).kind).toBe("needs-confirmation");
    const refused = capVerdict(100_001);
    expect(refused.kind).toBe("refused");
    if (refused.kind === "refused") expect(refused.message).toContain("100,000");
    expect(capVerdict(50_000, 60_000).kind).toBe("ok"); // a raised cap
  });
});
