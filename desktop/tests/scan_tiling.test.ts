/**
 * Tiling, window statistics and N handling, verified against naive reference implementations and as properties over
 * thousands of random (length, window, stride) combinations. Deterministic PRNG: failures are reproducible.
 */
import { describe, expect, it } from "vitest";
import { makeRng } from "../src/shared/adapt/rng";
import { gcContent } from "../src/shared/sequence";
import { cleanSequence, initialStatus, windowSequence, windowStats } from "../src/shared/scan/windows";
import { fromDisplayRange, tileWindows, toDisplayRange, tooShortMessage, windowCount } from "../src/shared/scan/tiling";
import { Status } from "../src/shared/scan/types";

/** Naive reference: step by stride while the window fits, then append the right-aligned final window if it is missing. */
function naiveStarts(len: number, w: number, s: number): number[] {
  const out: number[] = [];
  if (len < w) return out;
  for (let p = 0; p + w <= len; p += s) out.push(p);
  if (out[out.length - 1] !== len - w) out.push(len - w);
  return out;
}

describe("tileWindows", () => {
  it("matches the naive reference on 5,000 random (length, window, stride) cases", () => {
    const r = makeRng(1);
    for (let k = 0; k < 5000; k++) {
      const w = 1 + Math.floor(r() * 90);
      const s = 1 + Math.floor(r() * 120);
      const len = Math.floor(r() * 600);
      const got = Array.from(tileWindows(len, w, s));
      expect(got).toEqual(naiveStarts(len, w, s));
      expect(got.length).toBe(windowCount(len, w, s));
    }
  });

  it("properties: first start is 0, strictly increasing, never reads past the end, last window right-aligned", () => {
    const r = makeRng(2);
    const violations: string[] = []; // collected, then asserted once: thousands of expect() calls would be slow
    for (let k = 0; k < 3000; k++) {
      const w = 70;
      const s = [70, 35, 17, 10, 1, 3, 69, 71, 140][Math.floor(r() * 9)]!;
      const len = 70 + Math.floor(r() * 3000);
      const st = tileWindows(len, w, s);
      const tag = `len=${len} stride=${s}`;
      if (st[0] !== 0) violations.push(`${tag}: first start ${st[0]}`);
      if (st[st.length - 1] !== len - w) violations.push(`${tag}: last window not right-aligned`);
      for (let i = 0; i < st.length; i++) {
        if (st[i]! + w > len) violations.push(`${tag}: window ${i} reads past the end`);
        if (i > 0 && !(st[i]! > st[i - 1]!)) violations.push(`${tag}: starts not strictly increasing at ${i}`);
        if (i > 0 && st[i]! - st[i - 1]! > s) violations.push(`${tag}: step larger than the stride at ${i}`);
      }
    }
    expect(violations).toEqual([]);
  });

  it("covers every base at least once whenever stride <= window (nothing silently dropped), including the tail", () => {
    const r = makeRng(3);
    for (let k = 0; k < 800; k++) {
      const w = 70;
      const s = 1 + Math.floor(r() * 70);
      const len = 70 + Math.floor(r() * 700);
      const cover = new Uint16Array(len);
      for (const p of tileWindows(len, w, s)) for (let q = p; q < p + w; q++) cover[q]!++;
      expect(Math.min(...cover)).toBeGreaterThanOrEqual(1);
    }
  });

  it("with stride 70 (no overlap) and a length that is a multiple of 70, every base is covered exactly once", () => {
    const st = tileWindows(700, 70, 70);
    expect(Array.from(st)).toEqual([0, 70, 140, 210, 280, 350, 420, 490, 560, 630]);
  });

  it("the 2,100 bp sequence used by the real-window e2e has 59 windows at stride 35 and 30 at stride 70", () => {
    expect(windowCount(2100, 70, 35)).toBe(59);
    expect(windowCount(2100, 70, 70)).toBe(30);
    expect(windowCount(2100, 70, 17)).toBe(Math.ceil((2100 - 70) / 17) + 1);
  });

  it("stride larger than the window is handled: a sampling with gaps, still never past the end, still ends at the tail", () => {
    const st = Array.from(tileWindows(1000, 70, 200));
    expect(st).toEqual([0, 200, 400, 600, 800, 930]);
    for (const p of st) expect(p + 70).toBeLessThanOrEqual(1000);
  });

  it("empty and short sequences give no windows (no padding, no crash) and one clear refusal message", () => {
    expect(tileWindows(0, 70, 35).length).toBe(0);
    expect(tileWindows(69, 70, 35).length).toBe(0);
    expect(windowCount(69, 70, 35)).toBe(0);
    expect(tileWindows(70, 70, 35).length).toBe(1);
    expect(Array.from(tileWindows(70, 70, 35))).toEqual([0]);
    const msg = tooShortMessage(45, 70);
    expect(msg).toContain("45 bp");
    expect(msg).toContain("never padded");
  });

  it("rejects non-positive or non-integer parameters instead of looping forever", () => {
    expect(() => tileWindows(100, 70, 0)).toThrow(RangeError);
    expect(() => tileWindows(100, 70, -5)).toThrow(RangeError);
    expect(() => tileWindows(100, 70, 2.5)).toThrow(RangeError);
    expect(() => tileWindows(100, 0, 10)).toThrow(RangeError);
    expect(() => tileWindows(-1, 70, 10)).toThrow(RangeError);
  });

  it("window count formula is ceil((len - 70) / stride) + 1 (the number shown before a scan)", () => {
    for (const [len, s, n] of [[70, 35, 1], [71, 35, 2], [105, 35, 2], [106, 35, 3], [2100, 35, 59], [3_500_035, 35, 100_000]] as const) {
      expect(windowCount(len, 70, s)).toBe(n);
    }
  });
});

describe("coordinate convention: 0-based half-open internally, 1-based inclusive for display", () => {
  it("round-trips for every interval, and both conventions select the same bases", () => {
    const r = makeRng(4);
    const seq = Array.from({ length: 500 }, () => "ACGT"[Math.floor(r() * 4)]).join("");
    for (let k = 0; k < 2000; k++) {
      const a = Math.floor(r() * 499);
      const b = a + 1 + Math.floor(r() * (500 - a - 1));
      const d = toDisplayRange(a, b);
      expect(fromDisplayRange(d.first, d.last)).toEqual({ start: a, end: b });
      expect(seq.slice(a, b)).toBe(seq.slice(d.first - 1, d.last));
      expect(d.last - d.first + 1).toBe(b - a);
    }
    expect(toDisplayRange(0, 70)).toEqual({ first: 1, last: 70 });
  });
});

describe("window statistics and N handling", () => {
  it("GC fraction per window equals gcContent of the window substring (naive reference); NaN only for an all-N window", () => {
    const r = makeRng(5);
    const seq = Array.from({ length: 1500 }, () => "ACGTN"[Math.floor(r() * 5)]).join("") + "N".repeat(70);
    const starts = tileWindows(seq.length, 70, 17);
    const { gc, nFraction } = windowStats(seq, starts, 70);
    for (let i = 0; i < starts.length; i++) {
      const sub = seq.slice(starts[i]!, starts[i]! + 70);
      const nn = [...sub].filter((c) => c === "N").length;
      expect(nFraction[i]).toBeCloseTo(nn / 70, 6);
      if (nn === 70) expect(Number.isNaN(gc[i]!)).toBe(true);
      else expect(gc[i]).toBeCloseTo(gcContent(sub), 6);
    }
    expect(Number.isNaN(gc[gc.length - 1]!)).toBe(true);
  });

  it("windows with MORE than the allowed N fraction are skipped and counted, never silently dropped", () => {
    const base = "ACGT".repeat(40); // 160 bp
    // two N clusters (3 N at the start, 4 N at position 55); the count of windows over the limit is checked against a naive count
    const seq = "NNN" + base.slice(3, 35 + 20) + "NNNN" + base.slice(35 + 24);
    const starts = tileWindows(seq.length, 70, 35);
    const { nFraction } = windowStats(seq, starts, 70);
    const { status, skippedN } = initialStatus(nFraction, 0.05);
    const naive = Array.from(starts).filter((s) => [...seq.slice(s, s + 70)].filter((c) => c === "N").length / 70 > 0.05).length;
    expect(skippedN).toBe(naive);
    expect(status.filter((s) => s === Status.SkippedN).length).toBe(skippedN);
    expect(status.filter((s) => s === Status.Pending).length + skippedN).toBe(starts.length);
    // exact boundary: 0 N allowed means any N skips; 0.05 allows 3 of 70
    expect(initialStatus(windowStats("N" + "A".repeat(69), [0], 70).nFraction, 0).skippedN).toBe(1);
    expect(initialStatus(windowStats("NNN" + "A".repeat(67), [0], 70).nFraction, 0.05).skippedN).toBe(0);
    expect(initialStatus(windowStats("NNNN" + "A".repeat(66), [0], 70).nFraction, 0.05).skippedN).toBe(1);
  });

  it("cleanSequence upper-cases, strips whitespace and digits, and COUNTS characters it had to turn into N", () => {
    expect(cleanSequence("acgt\nACGT 12")).toEqual({ sequence: "ACGTACGT", replacedByN: 0, replacedChars: [] });
    const c = cleanSequence("ACRYGU-*T");
    expect(c.sequence).toBe("ACNNGNNNT");
    expect(c.replacedByN).toBe(5);
    expect(c.replacedChars.sort()).toEqual(["*", "-", "R", "U", "Y"]);
  });

  it("windowSequence returns the forward window, or its reverse complement for the minus strand", () => {
    const seq = "AACCGGTT" + "A".repeat(70);
    expect(windowSequence(seq, 0, 8, "+")).toBe("AACCGGTT");
    expect(windowSequence(seq, 0, 8, "-")).toBe("AACCGGTT"); // palindromic reverse complement
    expect(windowSequence("ACGGN", 0, 5, "-")).toBe("NCCGT");
  });
});
