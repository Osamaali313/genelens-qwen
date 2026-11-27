/**
 * Sequence features for the learned head: GC fraction, log length ratio and length-normalised 1..kmax-mer
 * frequencies, optionally pooled over both strands. Pure and deterministic.
 *
 * Why frequencies, not counts: the head must behave the same for a 70 bp window and a 500 bp one.
 * Why optional reverse-complement pooling: the base model does not assume strand invariance, but a user's labels
 * often are strand-agnostic (e.g. "contains a TATA-like motif on either strand"); pooling halves the parameters
 * and removes strand noise when that is true. It is a switch, off by default, never silently on.
 */
import { TRAINING_LENGTH } from "../sequence";

export interface FeatureSpec {
  /** Largest k-mer size (1..4). 4 gives 4+16+64+256 = 340 k-mer features. */
  kmax: 1 | 2 | 3 | 4;
  /** Collapse each k-mer with its reverse complement (canonical k-mers). */
  rcPool: boolean;
}

export const DEFAULT_FEATURE_SPEC: FeatureSpec = { kmax: 4, rcPool: false };

const CODE: Record<string, number> = { A: 0, C: 1, G: 2, T: 3 };

/** Index of a k-mer string in base 4, or -1 if it contains N / other symbols. */
export function kmerIndex(s: string): number {
  let v = 0;
  for (let i = 0; i < s.length; i++) {
    const c = CODE[s[i]];
    if (c === undefined) return -1;
    v = v * 4 + c;
  }
  return v;
}

/** Reverse-complement index of a k-mer index (A<->T, C<->G is 3-x on this coding). */
export function rcIndex(idx: number, k: number): number {
  let out = 0;
  let v = idx;
  for (let i = 0; i < k; i++) {
    out = out * 4 + (3 - (v % 4));
    v = Math.floor(v / 4);
  }
  return out;
}

/** Raw counts of every k-mer over windows that contain only A/C/G/T. */
export function kmerCounts(seq: string, k: number): Float64Array {
  const counts = new Float64Array(4 ** k);
  let v = 0;
  let valid = 0; // number of consecutive valid bases ending here
  const mod = 4 ** k;
  for (let i = 0; i < seq.length; i++) {
    const c = CODE[seq[i]];
    if (c === undefined) {
      valid = 0;
      v = 0;
      continue;
    }
    v = (v * 4 + c) % mod;
    valid++;
    if (valid >= k) counts[v]++;
  }
  return counts;
}

/** Canonical (strand-collapsed) slot list for k: index -> slot. */
const canonCache = new Map<number, { slotOf: Int32Array; size: number }>();
function canonical(k: number): { slotOf: Int32Array; size: number } {
  const hit = canonCache.get(k);
  if (hit) return hit;
  const n = 4 ** k;
  const slotOf = new Int32Array(n).fill(-1);
  let size = 0;
  for (let i = 0; i < n; i++) {
    if (slotOf[i] >= 0) continue;
    const r = rcIndex(i, k);
    slotOf[i] = size;
    slotOf[r] = size;
    size++;
  }
  const out = { slotOf, size };
  canonCache.set(k, out);
  return out;
}

const KMER_ALPHABET = ["A", "C", "G", "T"];
function kmerString(idx: number, k: number): string {
  let s = "";
  let v = idx;
  for (let i = 0; i < k; i++) {
    s = KMER_ALPHABET[v % 4] + s;
    v = Math.floor(v / 4);
  }
  return s;
}

/** Names of the head features in the exact order `headFeatures` emits them. */
export function headFeatureNames(spec: FeatureSpec): string[] {
  const names = ["gc_fraction", "log_length_ratio"];
  for (let k = 1; k <= spec.kmax; k++) {
    if (spec.rcPool) {
      const { slotOf, size } = canonical(k);
      const seen = new Array<string>(size).fill("");
      for (let i = 0; i < 4 ** k; i++) if (!seen[slotOf[i]]) seen[slotOf[i]] = kmerString(i, k);
      for (const s of seen) names.push(`kmer${k}:${s}|rc`);
    } else {
      for (let i = 0; i < 4 ** k; i++) names.push(`kmer${k}:${kmerString(i, k)}`);
    }
  }
  return names;
}

export function headFeatureCount(spec: FeatureSpec): number {
  let n = 2;
  for (let k = 1; k <= spec.kmax; k++) n += spec.rcPool ? canonical(k).size : 4 ** k;
  return n;
}

/** GC fraction over unambiguous bases (same definition as shared/sequence.gcContent, kept local to stay dependency-light). */
function gcFraction(seq: string): number {
  let gc = 0;
  let acgt = 0;
  for (let i = 0; i < seq.length; i++) {
    const c = seq[i];
    if (c === "G" || c === "C") { gc++; acgt++; }
    else if (c === "A" || c === "T") acgt++;
  }
  return acgt ? gc / acgt : 0;
}

/**
 * Head feature vector (without the model score z, which the caller prepends). Frequencies are divided by the number
 * of windows (L-k+1) so that sequences with N runs get slightly smaller totals rather than a different scale.
 */
export function headFeatures(seq: string, spec: FeatureSpec = DEFAULT_FEATURE_SPEC): Float64Array {
  const out = new Float64Array(headFeatureCount(spec));
  out[0] = gcFraction(seq);
  out[1] = Math.log(Math.max(1, seq.length) / TRAINING_LENGTH);
  let o = 2;
  for (let k = 1; k <= spec.kmax; k++) {
    const counts = kmerCounts(seq, k);
    const windows = Math.max(1, seq.length - k + 1);
    if (spec.rcPool) {
      const { slotOf, size } = canonical(k);
      for (let i = 0; i < counts.length; i++) out[o + slotOf[i]] += counts[i] / windows;
      o += size;
    } else {
      for (let i = 0; i < counts.length; i++) out[o + i] = counts[i] / windows;
      o += counts.length;
    }
  }
  return out;
}
