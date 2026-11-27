/**
 * Behavioural tests of the adaptation protocol: the guard adopts a head that truly helps, rejects nulls across many
 * seeds with a low false-adoption rate, the optimizer is deterministic, retrieval/splitting/parsing behave.
 *
 * kmax is 3 in the many-seed null tests only to keep wall-clock reasonable (86 instead of 342 head columns); the
 * shipped default (kmax 4) is exercised in the "head truly helps" and determinism tests.
 */
import { describe, expect, it } from "vitest";
import { MAX_ADAPT_ROWS, dedupe, parseLabelled, summarize } from "../src/shared/adapt/dataset";
import { KmerIndex, knnScore } from "../src/shared/adapt/knn";
import { decide } from "../src/shared/adapt/guard";
import { optimize, type OptimizeResult, type OptimizeRow } from "../src/shared/adapt/optimizer";
import { makeRng } from "../src/shared/adapt/rng";
import { kFolds, overlapGroups, stratifiedSplit } from "../src/shared/adapt/split";
import { buildMemory, fitStrategy, predictOne } from "../src/shared/adapt/strategy";

function randSeq(rng: () => number, len = 70): string {
  let s = "";
  for (let i = 0; i < len; i++) s += "ACGT"[Math.floor(rng() * 4)];
  return s;
}
const gaussian = (rng: () => number) => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const count = (s: string, sub: string) => { let c = 0; for (let i = 0; i + sub.length <= s.length; i++) if (s.startsWith(sub, i)) c++; return c; };

/** Labels driven by sequence content (CpG-like dinucleotide count) that the base score z knows nothing about. */
function kmerDriven(seed: number, n: number): OptimizeRow[] {
  const rng = makeRng(seed);
  const rows: OptimizeRow[] = [];
  while (rows.length < n) {
    const s = randSeq(rng);
    const c = count(s, "CG") + count(s, "GC");
    const y = (c >= 9 ? 1 : 0) as 0 | 1; // about half the windows
    const flip = rng() < 0.05;
    rows.push({ sequence: s, z: gaussian(rng) * 1.5, y: flip ? ((1 - y) as 0 | 1) : y });
  }
  return rows;
}
const G = { minMccGain: 0.01, minLogLossGain: 0.01, minEceGain: 0.01, mccTolerance: 0.01, bootstrapReps: 400 };
const fastCfg = { featureSpec: { kmax: 3 as const, rcPool: false }, guard: G };

/** Strip wall-clock fields so two runs can be compared exactly. */
function stable(r: OptimizeResult) {
  return JSON.parse(JSON.stringify({ ...r, candidates: r.candidates.map((c) => ({ ...c, seconds: 0 })) }));
}

describe("guard: adopts a head that truly helps (shipped defaults)", () => {
  it("k-mer driven labels the base score cannot explain -> adopted, large held-out MCC gain, CI above 0", () => {
    const r = optimize(kmerDriven(11, 300));
    expect(r.status).toBe("completed");
    expect(r.guard?.adopt).toBe(true);
    expect(r.guard?.mode).toBe("improved-accuracy");
    expect(r.guard!.deltas.mcc.delta).toBeGreaterThan(0.3);
    expect(r.guard!.deltas.mcc.lo).toBeGreaterThan(0);
    expect(["head", "head+knn"]).toContain(r.selected!.family);
    expect(r.params).toBeDefined();
  }, 240_000);

  it("is deterministic: the same data and seed give the identical decision and parameters", () => {
    const rows = kmerDriven(5, 120);
    const a = optimize(rows, fastCfg);
    const b = optimize(rows, fastCfg);
    expect(stable(a)).toEqual(stable(b));
    const c = optimize(rows, { ...fastCfg, seed: 99 });
    expect(stable(c)).not.toEqual(stable(a)); // a different seed is a different (but equally reproducible) split
  }, 120_000);
});

describe("guard: nulls must be rejected (false-adoption rate under 5% over 50 seeds)", () => {
  const SEEDS = Array.from({ length: 50 }, (_, i) => 1000 + i);

  it("calibrated null: labels ~ Bernoulli(sigmoid(z)), sequences irrelevant -> base is already right", () => {
    let adopted = 0;
    for (const seed of SEEDS) {
      const rng = makeRng(seed);
      const rows: OptimizeRow[] = [];
      for (let i = 0; i < 160; i++) {
        const z = gaussian(rng) * 2;
        rows.push({ sequence: randSeq(rng), z, y: (rng() < sigmoid(z) ? 1 : 0) as 0 | 1 });
      }
      if (optimize(rows, { ...fastCfg, seed }).guard?.adopt) adopted++;
    }
    console.log(`calibrated null: adopted ${adopted}/50`);
    expect(adopted / SEEDS.length).toBeLessThan(0.05);
  }, 600_000);

  it("random labels with an uninformative, near-0.5 score (also calibrated) -> rejected", () => {
    let adopted = 0;
    for (const seed of SEEDS) {
      const rng = makeRng(seed + 5000);
      const rows: OptimizeRow[] = [];
      for (let i = 0; i < 160; i++) rows.push({ sequence: randSeq(rng), z: gaussian(rng) * 0.3, y: (rng() < 0.5 ? 1 : 0) as 0 | 1 });
      if (optimize(rows, { ...fastCfg, seed }).guard?.adopt) adopted++;
    }
    console.log(`random-label null: adopted ${adopted}/50`);
    expect(adopted / SEEDS.length).toBeLessThan(0.05);
  }, 600_000);

  it("random labels with an OVERCONFIDENT uninformative score: calibration may legitimately be adopted, an accuracy gain never should", () => {
    let accuracyRoute = 0;
    let calibrationRoute = 0;
    for (const seed of SEEDS) {
      const rng = makeRng(seed + 9000);
      const rows: OptimizeRow[] = [];
      for (let i = 0; i < 160; i++) rows.push({ sequence: randSeq(rng), z: gaussian(rng) * 4, y: (rng() < 0.5 ? 1 : 0) as 0 | 1 });
      const g = optimize(rows, { ...fastCfg, seed }).guard;
      if (g?.mode === "improved-accuracy") accuracyRoute++;
      if (g?.mode === "improved-calibration") calibrationRoute++;
    }
    console.log(`overconfident null: accuracy-route ${accuracyRoute}/50, calibration-route ${calibrationRoute}/50`);
    expect(accuracyRoute / SEEDS.length).toBeLessThan(0.05);
    // Overconfident scores ARE miscalibrated, so fixing that is a real, measured gain. The "MCC not worse" condition is a coin
    // flip on random labels, so only a substantial fraction (not all) of runs qualify.
    expect(calibrationRoute).toBeGreaterThanOrEqual(10);
  }, 600_000);
});

describe("guard unit behaviour", () => {
  it("identical predictions are never adopted", () => {
    const rng = makeRng(3);
    const y = Array.from({ length: 200 }, () => (rng() < 0.5 ? 1 : 0));
    const p = y.map((v) => (v ? 0.7 : 0.3));
    const g = decide(y, p, p, G);
    expect(g.adopt).toBe(false);
    expect(g.verdict).toContain("No improvement found, keeping the base model");
  });
  it("a clearly better system is adopted via the accuracy route; a clearly worse one is not", () => {
    const rng = makeRng(4);
    const y = Array.from({ length: 400 }, () => (rng() < 0.5 ? 1 : 0));
    const base = y.map((v) => (rng() < 0.6 ? (v ? 0.8 : 0.2) : (v ? 0.2 : 0.8)));
    const better = y.map((v) => (rng() < 0.9 ? (v ? 0.8 : 0.2) : (v ? 0.2 : 0.8)));
    expect(decide(y, base, better, G).mode).toBe("improved-accuracy");
    expect(decide(y, better, base, G).adopt).toBe(false);
    // a negligible but "significant" calibration gain (near-constant shift) is not adopted
    const nudged = base.map((p) => Math.min(0.99, p + 0.004));
    expect(decide(y, base, nudged, G).adopt).toBe(false);
    // the cross-validated evidence must agree: a held-out win with CV pointing the other way is rejected
    const cvBad = { mcc: { delta: -0.05, lo: -0.2, hi: 0.1 }, logLoss: { delta: 0.1, lo: -0.1, hi: 0.3 } };
    expect(decide(y, base, better, G, 3407, cvBad).adopt).toBe(false);
    const cvGood = { mcc: { delta: 0.2, lo: 0.1, hi: 0.3 }, logLoss: { delta: -0.2, lo: -0.3, hi: -0.1 } };
    expect(decide(y, base, better, G, 3407, cvGood).adopt).toBe(true);
  });
});

describe("optimizer refuses to run on too little data", () => {
  it("fewer than 40 rows, or fewer than 10 of a class", () => {
    const rng = makeRng(1);
    const few = Array.from({ length: 30 }, (_, i) => ({ sequence: randSeq(rng), z: 0, y: (i % 2) as 0 | 1 }));
    expect(optimize(few).status).toBe("refused");
    const skew = Array.from({ length: 60 }, (_, i) => ({ sequence: randSeq(rng), z: 0, y: (i < 5 ? 1 : 0) as 0 | 1 }));
    const r = optimize(skew);
    expect(r.status).toBe("refused");
    expect(r.refusal).toMatch(/each class/);
  });
});

describe("retrieval memory", () => {
  it("finds an identical sequence with similarity 1, excludes itself for leave-one-out, orders deterministically", () => {
    const rng = makeRng(8);
    const seqs = Array.from({ length: 50 }, () => randSeq(rng));
    const idx = new KmerIndex(6);
    seqs.forEach((s) => idx.add(s));
    const hit = idx.query(seqs[7], 3);
    expect(hit[0].index).toBe(7);
    expect(hit[0].similarity).toBeCloseTo(1, 12);
    expect(idx.query(seqs[7], 3, 7)[0].index).not.toBe(7);
    expect(idx.query(seqs[7], 5)).toEqual(idx.query(seqs[7], 5));
  });
  it("a close relative votes strongly, unrelated rows barely at all, an empty memory has no opinion", () => {
    const rng = makeRng(9);
    const base = randSeq(rng);
    const rel = base.slice(0, 60) + "ACGTACGTAC"; // shares 60 bp
    const seqs = [rel, ...Array.from({ length: 40 }, () => randSeq(rng))];
    const labels = Uint8Array.from([1, ...new Array(40).fill(0)]);
    const idx = new KmerIndex(6);
    seqs.forEach((s) => idx.add(s));
    const nb = idx.query(base, 10);
    expect(nb[0].index).toBe(0);
    expect(knnScore(nb, labels)).toBeGreaterThan(0.6);
    expect(Math.abs(knnScore(idx.query(randSeq(rng), 10), labels))).toBeLessThan(0.6);
    expect(knnScore([], labels)).toBe(0);
  });
  it("a kNN strategy applied with no memory (imported profile on another machine) degrades gracefully instead of failing", () => {
    const rows = kmerDriven(21, 80).map((r) => ({ ...r }));
    const m = fitStrategy({ id: "knn-k5", family: "knn", k: 5 }, rows);
    const withMem = predictOne(m.params, rows[0].sequence, rows[0].z, buildMemory(rows.map((r) => ({ sequence: r.sequence, y: r.y }))));
    const without = predictOne(m.params, rows[0].sequence, rows[0].z, null);
    expect(withMem.neighbours.length).toBeGreaterThan(0);
    expect(without.neighbours).toEqual([]);
    expect(Number.isFinite(without.p)).toBe(true);
  });
});

describe("leakage-aware splitting", () => {
  it("windows sharing a 24-mer (either strand) are kept on the same side; classes stay balanced", () => {
    const rng = makeRng(2);
    const seqs: string[] = [];
    const y: number[] = [];
    const comp: Record<string, string> = { A: "T", C: "G", G: "C", T: "A" };
    const rc = (s: string) => s.split("").reverse().map((c) => comp[c]).join("");
    for (let i = 0; i < 60; i++) {
      const s = randSeq(rng, 100);
      seqs.push(s.slice(0, 70), i % 3 === 0 ? rc(s.slice(30, 100)) : s.slice(30, 100)); // 40 bp overlap, sometimes on the other strand
      y.push(i % 2, i % 2);
    }
    const groups = overlapGroups(seqs, 24);
    for (let i = 0; i < 120; i += 2) expect(groups[i]).toBe(groups[i + 1]);
    const sp = stratifiedSplit(y, groups, 5, 0.3);
    const fitGroups = new Set(sp.fit.map((i) => groups[i]));
    for (const i of sp.holdout) expect(fitGroups.has(groups[i])).toBe(false);
    expect(sp.holdout.length).toBeGreaterThan(30);
    expect(sp.holdout.length).toBeLessThan(42);
    const folds = kFolds(y, groups, sp.fit, 4, 6);
    expect(folds.flat().sort((a, b) => a - b)).toEqual([...sp.fit].sort((a, b) => a - b)); // a true partition
  });
});

describe("labelled data parsing", () => {
  const s70 = "ACGT".repeat(17) + "AC";
  it("CSV with header in either column order, quoted cells and text labels", () => {
    const { rows, report } = parseLabelled(`label,sequence,id\n1,${s70},a\n"promoter","${s70.toLowerCase()}",b\n0,${s70.replace(/A/g, "T")},c\n`);
    expect(report.format).toBe("csv");
    expect(rows.map((r) => r.label)).toEqual([1, 1, 0]);
    expect(rows[1].sequence).toBe(s70); // uppercased
  });
  it("headerless two-column and tab-separated input", () => {
    expect(parseLabelled(`${s70},1\n${s70.replace(/A/g, "G")},0\n`).rows).toHaveLength(2);
    expect(parseLabelled(`sequence\tlabel\n${s70}\t1\n`).rows).toHaveLength(1);
  });
  it("FASTA with labels in headers", () => {
    const { rows, report } = parseLabelled(`>r1|label=1\n${s70}\n>r2 label=0\n${s70.replace(/A/g, "C")}\n>r3\n${s70}\n`);
    expect(report.format).toBe("fasta");
    expect(rows.map((r) => r.label)).toEqual([1, 0]);
    expect(report.rejectedByReason["no label in FASTA header (use >id|label=1)"]).toBe(1);
  });
  it("rejects bad rows with reasons instead of guessing", () => {
    const { rows, report } = parseLabelled(`sequence,label\n${s70},2\nACGU,1\n,1\n${s70},1\n`);
    expect(rows).toHaveLength(1);
    expect(report.rejected).toBe(3);
    expect(Object.keys(report.rejectedByReason).length).toBe(3);
  });
  it("caps at 20,000 rows and says so", () => {
    const lines = ["sequence,label"];
    const rng = makeRng(1);
    for (let i = 0; i < MAX_ADAPT_ROWS + 5; i++) lines.push(`${randSeq(rng, 30)},${i % 2}`);
    const { rows, report } = parseLabelled(lines.join("\n"));
    expect(rows).toHaveLength(MAX_ADAPT_ROWS);
    expect(report.truncated).toBe(true);
  });
  it("duplicates: identical copies collapse, conflicting copies are removed, and the summary says so", () => {
    const rng = makeRng(2);
    const a = randSeq(rng), b = randSeq(rng), c = randSeq(rng);
    const rows = [a, a, b, b, c].map((sequence, i) => ({ id: String(i), sequence, label: (sequence === b && i === 3 ? 0 : 1) as 0 | 1 }));
    const d = dedupe(rows);
    expect(d.rows.map((r) => r.sequence).sort()).toEqual([a, c].sort());
    expect(d.removedSame).toBe(1);
    expect(d.removedConflicting).toBe(2);
    expect(summarize(d.rows, d).warnings.join(" ")).toMatch(/conflicting/);
  });
});
