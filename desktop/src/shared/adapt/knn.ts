/**
 * Retrieval memory: nearest labelled neighbours by cosine similarity of k-mer count vectors (default 6-mers), found
 * through an inverted index so a query touches only the rows that share at least one k-mer. Deterministic (ties are
 * broken by insertion order). Everything here runs locally on the sequences the user has labelled.
 *
 * Similarity choice: cosine over 6-mer counts is cheap, strand-specific (like the model), and gives about 0.015 for
 * unrelated 70 bp windows and above 0.5 for windows that share a long stretch, so a power transform of the
 * similarity cleanly separates "close relative" from "noise".
 */
import { kmerCounts } from "./features";

export interface Neighbour {
  /** Index of the neighbour in insertion order. */
  index: number;
  similarity: number;
}

export class KmerIndex {
  readonly k: number;
  private postings = new Map<number, number[]>(); // kmer -> [doc, count, doc, count, ...]
  private norms: number[] = [];

  constructor(k = 6) {
    this.k = k;
  }

  get size(): number {
    return this.norms.length;
  }

  add(seq: string): number {
    const id = this.norms.length;
    const counts = kmerCounts(seq, this.k);
    let sq = 0;
    for (let i = 0; i < counts.length; i++) {
      const c = counts[i];
      if (c === 0) continue;
      sq += c * c;
      const p = this.postings.get(i);
      if (p) p.push(id, c); else this.postings.set(i, [id, c]);
    }
    this.norms.push(Math.sqrt(sq));
    return id;
  }

  /** Top-`topK` most similar rows, most similar first. `exclude` removes one row (leave-one-out when scoring a stored row). */
  query(seq: string, topK: number, exclude = -1): Neighbour[] {
    const counts = kmerCounts(seq, this.k);
    let qsq = 0;
    for (let i = 0; i < counts.length; i++) qsq += counts[i] * counts[i];
    const qn = Math.sqrt(qsq);
    if (qn === 0 || this.size === 0) return [];
    const dot = new Float64Array(this.size);
    const touched: number[] = [];
    for (let i = 0; i < counts.length; i++) {
      const qc = counts[i];
      if (qc === 0) continue;
      const p = this.postings.get(i);
      if (!p) continue;
      for (let j = 0; j < p.length; j += 2) {
        const d = p[j];
        if (dot[d] === 0) touched.push(d);
        dot[d] += qc * p[j + 1];
      }
    }
    const cand: Neighbour[] = [];
    for (const d of touched) {
      if (d === exclude) continue;
      const dn = this.norms[d];
      if (dn === 0) continue;
      cand.push({ index: d, similarity: dot[d] / (qn * dn) });
    }
    cand.sort((a, b) => b.similarity - a.similarity || a.index - b.index);
    return cand.length > topK ? cand.slice(0, topK) : cand;
  }
}

export interface KnnScoreOptions {
  /** Similarity exponent: weight = similarity ** pow. */
  pow: number;
  /** Shrinkage constant: with no close neighbour the score tends to 0 (no opinion) instead of +-1. */
  tau: number;
}
export const DEFAULT_KNN_SCORE: KnnScoreOptions = { pow: 3, tau: 0.1 };

/**
 * Similarity-weighted vote in [-1, 1]: sum_i w_i (2 y_i - 1) / (sum_i w_i + tau). Exactly 0 with no neighbours.
 * This is a FEATURE for the logistic blend; how much it counts is learned on held-out data, never hand-set.
 */
export function knnScore(neighbours: readonly Neighbour[], labels: ArrayLike<number>, opts: KnnScoreOptions = DEFAULT_KNN_SCORE): number {
  let num = 0;
  let den = opts.tau;
  for (const n of neighbours) {
    const w = n.similarity ** opts.pow;
    num += w * (labels[n.index] === 1 ? 1 : -1);
    den += w;
  }
  return num / den;
}
