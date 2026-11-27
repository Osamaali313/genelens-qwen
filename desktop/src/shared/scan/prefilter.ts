/**
 * Cheap k-mer prefilter for the long-sequence scan (workstream H).
 *
 * What it is: the repo's 1-6-mer logistic regression (ml/genelens/baselines.py), fitted on the train split only and exported by
 * scripts/export_prefilter.py to resources/prefilter.json. It scores a window with P(core promoter) in microseconds; windows
 * scoring below `threshold` are not sent to the language model (workstream F reports them as "skipped by prefilter").
 *
 * What it is NOT: a promoter predictor of its own (test MCC 0.560 vs 0.672 for the LLM), and its false-positive rate on real
 * genomic background is unmeasured. See docs/PREFILTER_CASCADE.md before enabling it.
 *
 * Pure and dependency-free apart from zod (already a dependency): no I/O, no globals mutated, no allocation per window.
 *
 * Complexity. `scoreWindow` is O(L) for a window of L characters: one table lookup and six additions per position (k = 1..6 via
 * a rolling 12-bit code), no string slicing, no hashing, no per-call allocation. 100,000 windows of 70 bp are about 7e6
 * positions, i.e. tens of milliseconds. Memory: six Float64Array tables, 4+16+64+256+1024+4096 = 5,460 weights (about 44 KB).
 * `loadKmerPrefilter` is O(number of weights) once (zod validation, SHA-256 of 21.8 KB, table build).
 *
 * Scoring convention (must match sklearn CountVectorizer(analyzer="char", ngram_range=(1,6), lowercase=False)): every
 * overlapping k-mer at every start position, k = 1..6, raw counts, no normalisation; the logit is
 * intercept + sum(count * weight); score = 1 / (1 + exp(-logit)). Differences from sklearn, all deliberate: input is
 * case-insensitive (soft-masked lowercase genome FASTA is common), and any character outside ACGT (N, IUPAC codes) adds nothing
 * and breaks every k-mer spanning it. Windows shorter than k simply have no k-mers of that length (the empty string scores
 * sigmoid(intercept)).
 */
import { z } from "zod";

export const KMER_PREFILTER_FORMAT = "genelens-kmer-prefilter";
export const KMER_ENCODING_ID = "base4-acgt-msb-v1";
const KMAX = 6;

const Hex64 = z.string().regex(/^[0-9a-f]{64}$/, "expected 64 lowercase hex characters");
const Fraction = z.number().min(0).max(1);
const Finite = z.number();

const OperatingPointSchema = z.strictObject({
  keepPercentTarget: z.number().int().min(1).max(100),
  threshold: z.number().gte(-1).lt(1),
  recommended: z.boolean(),
  dev: z.strictObject({
    keptFraction: Fraction,
    recallTruePromoters: Fraction,
    recallLlmPositives: Fraction,
    deltaMcc: Finite
  }),
  test: z.strictObject({
    keptFraction: Fraction,
    llmWorkSaved: Fraction,
    recallTruePromoters: Fraction,
    recallLlmPositives: Fraction,
    cascadeMcc: Finite,
    deltaMcc: Finite,
    deltaMccCi95: z.tuple([Finite, Finite]),
    endToEndRecall: Fraction
  })
});

/** Schema of resources/prefilter.json. Strict: unknown keys, wrong table sizes, non-finite numbers and bad hashes are rejected. */
export const KmerPrefilterJsonSchema = z.strictObject({
  format: z.literal(KMER_PREFILTER_FORMAT),
  formatVersion: z.literal(1),
  id: z.string().min(1).max(80).regex(/^[A-Za-z0-9._-]+$/),
  features: z.strictObject({
    kind: z.literal("kmer-counts"),
    kmin: z.literal(1),
    kmax: z.literal(KMAX),
    alphabet: z.literal("ACGT"),
    encodingId: z.literal(KMER_ENCODING_ID),
    counting: z.string().max(1000),
    encoding: z.string().max(1000),
    unknownCharacters: z.string().max(1000),
    standardisation: z.string().max(1000),
    score: z.string().max(1000)
  }),
  model: z.strictObject({
    type: z.literal("logistic-regression"),
    regularisation: z.string().max(100),
    intercept: Finite,
    weights: z
      .array(z.array(Finite))
      .length(KMAX)
      .superRefine((w, ctx) => {
        w.forEach((table, i) => {
          if (table.length !== 4 ** (i + 1)) {
            ctx.addIssue({ code: "custom", message: `weights[${i}] must have ${4 ** (i + 1)} entries, got ${table.length}` });
          }
        });
      }),
    weightsPrecision: z.literal("float32"),
    /** SHA-256 over intercept, weights, the threshold and every operating-point threshold (see `integrityDigest`). */
    integritySha256: Hex64
  }),
  training: z.strictObject({
    file: z.string().max(200),
    sha256: Hex64,
    rows: z.number().int().positive(),
    fittedOn: z.string().max(100)
  }),
  threshold: z.number().gt(0).lt(1),
  decision: z.string().max(1000),
  operatingPoints: z.array(OperatingPointSchema).min(1).max(32),
  meta: z.strictObject({
    sourceReport: z.string().max(200),
    ruleSha256: Hex64,
    ruleFrozenAtUtc: z.string().max(64),
    thresholdSelectedOn: z.string().max(200),
    llmAloneTest: z.strictObject({ mcc: Finite, auroc: Finite, recall: Finite }),
    prefilterAlone: z.strictObject({ devMcc: Finite, devAuroc: Finite }),
    float32Verification: z.looseObject({}),
    researchUseOnly: z.literal(true),
    caveat: z.string().max(1000)
  })
});
export type KmerPrefilterJson = z.infer<typeof KmerPrefilterJsonSchema>;
export type PrefilterOperatingPoint = z.infer<typeof OperatingPointSchema>;

export type KmerPrefilterMeta = {
  formatVersion: 1;
  training: KmerPrefilterJson["training"];
  integritySha256: string;
  intercept: number;
  /** The measured menu of thresholds (dev-derived thresholds, numbers from the single final test evaluation). */
  operatingPoints: readonly PrefilterOperatingPoint[];
  llmAloneTest: KmerPrefilterJson["meta"]["llmAloneTest"];
  prefilterAlone: KmerPrefilterJson["meta"]["prefilterAlone"];
  ruleSha256: string;
  caveat: string;
};

/** Structurally compatible with workstream F's `Prefilter` interface (types.ts). */
export interface KmerPrefilter {
  id: string;
  scoreWindow(seq: string): number;
  threshold: number;
  meta: KmerPrefilterMeta;
}

export class PrefilterFormatError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PrefilterFormatError";
  }
}

// --- SHA-256 (pure; the renderer has no node:crypto). Checked against node:crypto in tests/prefilter.test.ts. ---
const K256 = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
  0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
  0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
  0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
  0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
  0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
]);

export function sha256Hex(data: Uint8Array): string {
  const h = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
  const len = data.length;
  const padded = ((len + 9 + 63) >> 6) << 6;
  const buf = new Uint8Array(padded);
  buf.set(data);
  buf[len] = 0x80;
  const dv = new DataView(buf.buffer);
  dv.setUint32(padded - 8, Math.floor((len * 8) / 4294967296));
  dv.setUint32(padded - 4, (len * 8) >>> 0);
  const w = new Uint32Array(64);
  const rotr = (x: number, n: number): number => (x >>> n) | (x << (32 - n));
  for (let off = 0; off < padded; off += 64) {
    for (let t = 0; t < 16; t++) w[t] = dv.getUint32(off + 4 * t);
    for (let t = 16; t < 64; t++) {
      const w15 = w[t - 15]!;
      const w2 = w[t - 2]!;
      const s0 = rotr(w15, 7) ^ rotr(w15, 18) ^ (w15 >>> 3);
      const s1 = rotr(w2, 17) ^ rotr(w2, 19) ^ (w2 >>> 10);
      w[t] = w[t - 16]! + s0 + w[t - 7]! + s1;
    }
    let a = h[0]!, b = h[1]!, c = h[2]!, d = h[3]!, e = h[4]!, f = h[5]!, g = h[6]!, hh = h[7]!;
    for (let t = 0; t < 64; t++) {
      const t1 = (hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K256[t]! + w[t]!) | 0;
      const t2 = ((rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) | 0;
      hh = g;
      g = f;
      f = e;
      e = (d + t1) | 0;
      d = c;
      c = b;
      b = a;
      a = (t1 + t2) | 0;
    }
    h[0] = (h[0]! + a) | 0;
    h[1] = (h[1]! + b) | 0;
    h[2] = (h[2]! + c) | 0;
    h[3] = (h[3]! + d) | 0;
    h[4] = (h[4]! + e) | 0;
    h[5] = (h[5]! + f) | 0;
    h[6] = (h[6]! + g) | 0;
    h[7] = (h[7]! + hh) | 0;
  }
  let out = "";
  for (let i = 0; i < 8; i++) out += h[i]!.toString(16).padStart(8, "0");
  return out;
}

/**
 * Integrity hash of every decision-relevant number: SHA-256 over little-endian float32 intercept and weights (k = 1..6 tables in
 * code order), then the float64 threshold and the float64 thresholds of the operating points in file order.
 */
export function integrityDigest(
  intercept: number,
  weights: readonly (readonly number[])[],
  threshold: number,
  operatingThresholds: readonly number[]
): string {
  let n = 4;
  for (const t of weights) n += 4 * t.length;
  n += 8 * (1 + operatingThresholds.length);
  const bytes = new Uint8Array(n);
  const dv = new DataView(bytes.buffer);
  let o = 0;
  dv.setFloat32(o, intercept, true);
  o += 4;
  for (const t of weights) {
    for (let i = 0; i < t.length; i++, o += 4) dv.setFloat32(o, t[i]!, true);
  }
  dv.setFloat64(o, threshold, true);
  o += 8;
  for (const t of operatingThresholds) {
    dv.setFloat64(o, t, true);
    o += 8;
  }
  return sha256Hex(bytes);
}

// --- scoring ---
/** char code -> base-4 digit (A0 C1 G2 T3), case-insensitive; -1 for everything else (N, IUPAC, gaps, non-ASCII). */
const BASE_LUT = (() => {
  const lut = new Int8Array(256).fill(-1);
  "ACGT".split("").forEach((ch, i) => {
    lut[ch.charCodeAt(0)] = i;
    lut[ch.toLowerCase().charCodeAt(0)] = i;
  });
  return lut;
})();

/**
 * Validate and load a prefilter. Accepts the parsed JSON object (or its text). Throws PrefilterFormatError when the schema, the
 * coefficient hash or the internal consistency checks fail, so a tampered or truncated file is never used silently.
 */
export function loadKmerPrefilter(json: unknown): KmerPrefilter {
  let raw = json;
  if (typeof raw === "string") {
    try {
      raw = JSON.parse(raw);
    } catch (e) {
      throw new PrefilterFormatError(`prefilter JSON is not parseable: ${(e as Error).message}`);
    }
  }
  const parsed = KmerPrefilterJsonSchema.safeParse(raw);
  if (!parsed.success) {
    const first = parsed.error.issues[0];
    throw new PrefilterFormatError(`prefilter schema violation at ${first?.path.join(".") || "(root)"}: ${first?.message}`);
  }
  const doc = parsed.data;

  const digest = integrityDigest(
    doc.model.intercept,
    doc.model.weights,
    doc.threshold,
    doc.operatingPoints.map((p) => p.threshold)
  );
  if (digest !== doc.model.integritySha256) {
    throw new PrefilterFormatError("prefilter integrity checksum mismatch (coefficients or thresholds modified or corrupted)");
  }
  const recommended = doc.operatingPoints.filter((p) => p.recommended);
  if (recommended.length !== 1) throw new PrefilterFormatError("exactly one operating point must be marked recommended");
  if (recommended[0]!.threshold !== doc.threshold) {
    throw new PrefilterFormatError("top-level threshold does not equal the recommended operating point's threshold");
  }

  // Float32 values, held as doubles (exactly what the checksum covers and what the Python verification used).
  const tables = doc.model.weights.map((t) => Float64Array.from(t, Math.fround));
  const intercept = Math.fround(doc.model.intercept);
  const w1 = tables[0]!, w2 = tables[1]!, w3 = tables[2]!, w4 = tables[3]!, w5 = tables[4]!, w6 = tables[5]!;
  const lut = BASE_LUT;

  function scoreWindow(seq: string): number {
    let logit = intercept;
    let h = 0; // last up to 6 bases, 2 bits each, most recent base in the low bits
    let run = 0; // consecutive valid bases ending here (capped at 6)
    for (let i = 0, n = seq.length; i < n; i++) {
      const c = seq.charCodeAt(i);
      const v = c < 256 ? lut[c]! : -1;
      if (v < 0) {
        h = 0;
        run = 0;
        continue;
      }
      h = ((h << 2) | v) & 0xfff;
      if (run < 6) run++;
      logit += w1[h & 3]!;
      if (run >= 2) logit += w2[h & 15]!;
      if (run >= 3) logit += w3[h & 63]!;
      if (run >= 4) logit += w4[h & 255]!;
      if (run >= 5) logit += w5[h & 1023]!;
      if (run >= 6) logit += w6[h]!;
    }
    return 1 / (1 + Math.exp(-logit));
  }

  return {
    id: doc.id,
    scoreWindow,
    threshold: doc.threshold,
    meta: {
      formatVersion: 1,
      training: doc.training,
      integritySha256: doc.model.integritySha256,
      intercept,
      operatingPoints: doc.operatingPoints,
      llmAloneTest: doc.meta.llmAloneTest,
      prefilterAlone: doc.meta.prefilterAlone,
      ruleSha256: doc.meta.ruleSha256,
      caveat: doc.meta.caveat
    }
  };
}

/** The measured operating point whose keep-percent target is `keepPercent` (e.g. 80), or undefined. */
export function operatingPointFor(pf: KmerPrefilter, keepPercent: number): PrefilterOperatingPoint | undefined {
  return pf.meta.operatingPoints.find((p) => p.keepPercentTarget === keepPercent);
}

/** Same scorer at another measured threshold (for a UI preset picker). Throws if the preset does not exist. */
export function prefilterAtOperatingPoint(pf: KmerPrefilter, keepPercent: number): KmerPrefilter {
  const op = operatingPointFor(pf, keepPercent);
  if (!op) throw new RangeError(`no measured operating point for keep-percent ${keepPercent}`);
  return { ...pf, threshold: op.threshold };
}

/**
 * The measured trade-off at an operating point, in the shape of F's `PrefilterReport` (types.ts): recall = fraction of true
 * promoter windows the prefilter keeps (test split, single final evaluation); fractionSkipped = measured on the balanced test set.
 * It is NOT the skipped fraction of a genome scan: at low promoter prevalence more windows are rejected (see the docs).
 */
export function prefilterReportFor(pf: KmerPrefilter, keepPercent: number): {
  id: string;
  recall: number;
  fractionSkipped: number;
  source: string;
  note: string;
} {
  const op = operatingPointFor(pf, keepPercent);
  if (!op) throw new RangeError(`no measured operating point for keep-percent ${keepPercent}`);
  return {
    id: pf.id,
    recall: op.test.recallTruePromoters,
    fractionSkipped: op.test.llmWorkSaved,
    source: "benchmarks/reports/prefilter_eval.json (GUE prom_core_all test, balanced 50/50)",
    note:
      `Keeps ${(100 * op.test.recallLlmPositives).toFixed(1)}% of windows the model would call positive; ` +
      `end-to-end MCC change ${op.test.deltaMcc >= 0 ? "+" : ""}${op.test.deltaMcc.toFixed(3)} on the benchmark. ` +
      "Measured on 70 bp benchmark windows, not on genomic background."
  };
}
