import { createHash } from "node:crypto";
import { statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import prefilterJson from "../resources/prefilter.json";
import fixture from "./fixtures/prefilter_fixture.json";
import {
  KmerPrefilterJsonSchema,
  PrefilterFormatError,
  integrityDigest,
  loadKmerPrefilter,
  operatingPointFor,
  prefilterAtOperatingPoint,
  prefilterReportFor,
  sha256Hex
} from "../src/shared/scan/prefilter";

const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x)) as T;
const pf = loadKmerPrefilter(prefilterJson);

describe("sha256Hex (pure implementation)", () => {
  it.each([0, 1, 3, 55, 56, 57, 63, 64, 65, 119, 120, 1000, 21844])("matches node:crypto for %i bytes", (n) => {
    const bytes = new Uint8Array(n);
    for (let i = 0; i < n; i++) bytes[i] = (i * 131 + 7) & 0xff;
    expect(sha256Hex(bytes)).toBe(createHash("sha256").update(bytes).digest("hex"));
  });
});

describe("prefilter.json", () => {
  it("is small, well-formed and loads", () => {
    const size = statSync(fileURLToPath(new URL("../resources/prefilter.json", import.meta.url))).size;
    expect(size).toBeLessThan(200_000);
    expect(pf.id).toMatch(/^kmer1-6-logreg-[0-9a-f]{8}$/);
    expect(pf.threshold).toBeGreaterThan(0);
    expect(pf.threshold).toBeLessThan(1);
    expect(pf.meta.training.rows).toBeGreaterThan(40_000);
    expect(pf.meta.training.sha256).toMatch(/^[0-9a-f]{64}$/);
  });

  it("is structurally compatible with F's Prefilter contract (id, scoreWindow, threshold)", () => {
    const contract: { id: string; scoreWindow(seq: string): number; threshold: number } = pf;
    expect(typeof contract.scoreWindow("ACGT")).toBe("number");
  });
});

describe("TypeScript scorer reproduces the Python (sklearn float64) scores", () => {
  const dev = fixture.cases.filter((c) => c.name.startsWith("syn-"));
  it("has 500 fixed synthetic 70 bp windows (random, GC-rich, AT-rich, low-complexity); no dataset sequence", () => {
    expect(dev).toHaveLength(500);
    expect(new Set(dev.map((c) => c.name))).toEqual(new Set(["syn-random", "syn-gc-rich", "syn-at-rich", "syn-low-complexity"]));
    expect((fixture as { synthetic?: boolean }).synthetic).toBe(true);
  });
  it("matches on the 500 windows to within 1e-5 (probability) and 1e-4 (logit)", () => {
    let worstP = 0;
    let worstL = 0;
    for (const c of dev) {
      const p = pf.scoreWindow(c.sequence);
      worstP = Math.max(worstP, Math.abs(p - c.probability));
      worstL = Math.max(worstL, Math.abs(Math.log(p / (1 - p)) - c.logit));
    }
    expect(worstP).toBeLessThan(1e-5);
    expect(worstL).toBeLessThan(1e-4);
  });
  it("makes the same keep/reject decision as Python on every fixture window", () => {
    for (const c of fixture.cases) {
      expect(pf.scoreWindow(c.sequence) >= pf.threshold, c.name).toBe(c.keep);
    }
  });
  it("the fixture was generated for this threshold", () => {
    expect(fixture.threshold).toBe(pf.threshold);
    expect(fixture.prefilterId).toBe(pf.id);
  });
});

describe("edge cases", () => {
  const byName = (prefix: string) => fixture.cases.filter((c) => c.name.startsWith(prefix));

  it("windows with N or IUPAC codes match Python and never throw", () => {
    const cases = [...byName("with-N"), ...byName("all-N"), ...byName("iupac"), ...byName("N-at-ends")];
    expect(cases.length).toBeGreaterThanOrEqual(33);
    for (const c of cases) {
      const p = pf.scoreWindow(c.sequence);
      expect(Number.isFinite(p)).toBe(true);
      expect(Math.abs(p - c.probability), c.name).toBeLessThan(1e-5);
    }
  });

  it("N breaks k-mers: an all-N window scores sigmoid(intercept)", () => {
    expect(pf.scoreWindow("N".repeat(70))).toBeCloseTo(1 / (1 + Math.exp(-pf.meta.intercept)), 12);
  });

  it("short windows (0 to 35 bp) match Python, including the empty string", () => {
    const cases = byName("short-");
    expect(cases.map((c) => c.sequence.length)).toEqual(expect.arrayContaining([0, 1, 5, 6, 7]));
    for (const c of cases) expect(Math.abs(pf.scoreWindow(c.sequence) - c.probability), c.name).toBeLessThan(1e-5);
  });

  it("long inputs (210, 700, 2,100 bp) match Python: the scorer is length-agnostic", () => {
    for (const c of byName("long-")) expect(Math.abs(pf.scoreWindow(c.sequence) - c.probability), c.name).toBeLessThan(1e-5);
  });

  it("is case-insensitive (soft-masked FASTA)", () => {
    for (const c of [...byName("lowercase"), ...byName("mixed-case")]) {
      expect(Math.abs(pf.scoreWindow(c.sequence) - c.probability), c.name).toBeLessThan(1e-5);
    }
  });

  it("non-ACGT garbage (gaps, digits, non-ASCII) is ignored, not fatal", () => {
    const p = pf.scoreWindow("AC-GT 12é中ACGT*");
    expect(p).toBeGreaterThan(0);
    expect(p).toBeLessThan(1);
  });

  it("scores are in (0, 1) and deterministic", () => {
    const s = "ACGTACGTTTGACCCGGGATATATCGCGCGAATT";
    expect(pf.scoreWindow(s)).toBe(pf.scoreWindow(s));
    expect(pf.scoreWindow(s)).toBeGreaterThan(0);
    expect(pf.scoreWindow(s)).toBeLessThan(1);
  });
});

describe("validation rejects tampered or malformed files", () => {
  it("accepts the shipped file and its text form", () => {
    expect(KmerPrefilterJsonSchema.safeParse(prefilterJson).success).toBe(true);
    expect(loadKmerPrefilter(JSON.stringify(prefilterJson)).id).toBe(pf.id);
  });

  it("recomputing the digest in-test agrees with the file (the hash is real, not decorative)", () => {
    const d = prefilterJson;
    expect(
      integrityDigest(d.model.intercept, d.model.weights, d.threshold, d.operatingPoints.map((p) => p.threshold))
    ).toBe(d.model.integritySha256);
  });

  it("rejects a single modified coefficient (checksum)", () => {
    const d = clone(prefilterJson);
    d.model.weights[5]![1234] = d.model.weights[5]![1234]! + 0.01;
    expect(() => loadKmerPrefilter(d)).toThrow(/checksum/);
  });

  it("rejects a modified intercept", () => {
    const d = clone(prefilterJson);
    d.model.intercept += 0.05;
    expect(() => loadKmerPrefilter(d)).toThrow(PrefilterFormatError);
  });

  it("rejects a moved threshold even when the recommended operating point is edited to match", () => {
    const d = clone(prefilterJson);
    d.threshold = 0.5;
    d.operatingPoints.find((p) => p.recommended)!.threshold = 0.5;
    expect(() => loadKmerPrefilter(d)).toThrow(/checksum/);
  });

  it("rejects a threshold that disagrees with the recommended operating point", () => {
    const d = clone(prefilterJson);
    d.threshold = d.threshold + 1e-3;
    expect(() => loadKmerPrefilter(d)).toThrow(PrefilterFormatError);
  });

  it("rejects an edited non-recommended operating-point threshold", () => {
    const d = clone(prefilterJson);
    const op = d.operatingPoints.find((p) => !p.recommended && p.keepPercentTarget !== 100)!;
    op.threshold += 0.01;
    expect(() => loadKmerPrefilter(d)).toThrow(/checksum/);
  });

  it("rejects truncated weight tables", () => {
    const d = clone(prefilterJson);
    d.model.weights[5]!.pop();
    expect(() => loadKmerPrefilter(d)).toThrow(/weights\[5\]|schema/);
  });

  it("rejects a missing table", () => {
    const d = clone(prefilterJson);
    d.model.weights.pop();
    expect(() => loadKmerPrefilter(d)).toThrow(PrefilterFormatError);
  });

  it("rejects unknown keys (strict schema)", () => {
    const d = clone(prefilterJson) as Record<string, unknown>;
    d.extra = 1;
    expect(() => loadKmerPrefilter(d)).toThrow(PrefilterFormatError);
  });

  it("rejects a wrong format tag, version, k range, encoding id and precision", () => {
    for (const mutate of [
      (d: any) => (d.format = "something-else"),
      (d: any) => (d.formatVersion = 2),
      (d: any) => (d.features.kmax = 7),
      (d: any) => (d.features.encodingId = "base4-acgt-lsb-v1"),
      (d: any) => (d.model.weightsPrecision = "float64")
    ]) {
      const d = clone(prefilterJson);
      mutate(d);
      expect(() => loadKmerPrefilter(d)).toThrow(PrefilterFormatError);
    }
  });

  it("rejects out-of-range thresholds, non-finite numbers and malformed hashes", () => {
    for (const mutate of [
      (d: any) => (d.threshold = 1.5),
      (d: any) => (d.threshold = 0),
      (d: any) => (d.model.weights[0][0] = Number.NaN),
      (d: any) => (d.model.weights[0][0] = Number.POSITIVE_INFINITY),
      (d: any) => (d.model.weights[0][0] = "0.1"),
      (d: any) => (d.model.integritySha256 = "abc"),
      (d: any) => (d.training.sha256 = "G".repeat(64)),
      (d: any) => (d.training.rows = -1),
      (d: any) => (d.meta.researchUseOnly = false)
    ]) {
      const d = clone(prefilterJson);
      mutate(d);
      expect(() => loadKmerPrefilter(d)).toThrow(PrefilterFormatError);
    }
  });

  it("rejects a file with no or two recommended operating points", () => {
    const none = clone(prefilterJson);
    none.operatingPoints.forEach((p) => (p.recommended = false));
    expect(() => loadKmerPrefilter(none)).toThrow(PrefilterFormatError);
    const two = clone(prefilterJson);
    two.operatingPoints.forEach((p) => (p.recommended = true));
    expect(() => loadKmerPrefilter(two)).toThrow(PrefilterFormatError);
  });

  it.each([null, undefined, 42, [], "not json", "{", {}])("rejects non-prefilter input %j", (bad) => {
    expect(() => loadKmerPrefilter(bad)).toThrow(PrefilterFormatError);
  });
});

describe("operating points (what F shows in the UI)", () => {
  it("exposes the measured menu with exactly one recommended point equal to the default threshold", () => {
    const rec = pf.meta.operatingPoints.filter((p) => p.recommended);
    expect(rec).toHaveLength(1);
    expect(rec[0]!.threshold).toBe(pf.threshold);
    expect(pf.meta.operatingPoints.map((p) => p.keepPercentTarget)).toEqual([100, 80, 60, 50, 40, 30, 20, 10, 5]);
  });

  it("thresholds rise as the keep fraction falls, and measured recall falls with them", () => {
    const ops = [...pf.meta.operatingPoints];
    for (let i = 1; i < ops.length; i++) {
      expect(ops[i]!.threshold).toBeGreaterThan(ops[i - 1]!.threshold);
      expect(ops[i]!.test.recallTruePromoters).toBeLessThanOrEqual(ops[i - 1]!.test.recallTruePromoters);
      expect(ops[i]!.test.llmWorkSaved).toBeGreaterThanOrEqual(ops[i - 1]!.test.llmWorkSaved);
    }
  });

  it("prefilterAtOperatingPoint swaps only the threshold; unknown presets throw", () => {
    const p40 = prefilterAtOperatingPoint(pf, 40);
    expect(p40.threshold).toBe(operatingPointFor(pf, 40)!.threshold);
    expect(p40.scoreWindow("ACGTACGTAC")).toBe(pf.scoreWindow("ACGTACGTAC"));
    expect(() => prefilterAtOperatingPoint(pf, 33)).toThrow(RangeError);
  });

  it("prefilterReportFor yields F's PrefilterReport shape with measured numbers", () => {
    const r = prefilterReportFor(pf, 80);
    expect(r.id).toBe(pf.id);
    expect(r.recall).toBeGreaterThan(0.9);
    expect(r.fractionSkipped).toBeGreaterThan(0.15);
    expect(r.source).toContain("prefilter_eval.json");
  });
});

describe("speed", () => {
  it("scores 100,000 70 bp windows well under a second (O(length), no per-call allocation)", () => {
    let seed = 123456789;
    const rnd = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
    const windows: string[] = [];
    for (let i = 0; i < 100_000; i++) {
      let s = "";
      for (let j = 0; j < 70; j++) s += "ACGT"[(rnd() * 4) | 0];
      windows.push(s);
    }
    pf.scoreWindow(windows[0]!); // warm up the JIT
    const t0 = performance.now();
    let acc = 0;
    for (const w of windows) acc += pf.scoreWindow(w);
    const ms = performance.now() - t0;
    console.log(`prefilter: 100,000 windows x 70 bp in ${ms.toFixed(0)} ms (${((ms * 1000) / 100_000).toFixed(2)} us/window)`);
    expect(Number.isFinite(acc)).toBe(true);
    expect(ms).toBeLessThan(1000);
  });
});
