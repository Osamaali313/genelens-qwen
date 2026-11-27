/**
 * Deterministic, stratified, leakage-aware splitting and cross-validation folds.
 *
 * Why group-aware: if two labelled windows overlap (share an exact 24-mer, on either strand) and land on different
 * sides of a split, the held-out score is optimistic for any learner that can memorise (the head and the kNN
 * memory both can). The GUE benchmark itself has this property (about 28% of test windows share a 24-mer with
 * training), so the guard must not be fooled by it. Rows sharing a 24-mer are therefore kept on the same side.
 */
import { reverseComplement } from "../sequence";
import { deriveSeed, makeRng, shuffleInPlace } from "./rng";

/** Union-find over rows; two rows are joined when they share a canonical (strand-collapsed) k-mer. */
export function overlapGroups(seqs: readonly string[], k = 24): Int32Array {
  const n = seqs.length;
  const parent = new Int32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;
  const find = (x: number): number => {
    while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  };
  const owner = new Map<string, number>();
  for (let i = 0; i < n; i++) {
    const s = seqs[i];
    if (s.length < k) continue;
    const rc = reverseComplement(s);
    const L = s.length;
    for (let j = 0; j + k <= L; j++) {
      const fwd = s.substr(j, k);
      if (fwd.includes("N")) continue;
      const rev = rc.substr(L - j - k, k); // reverse complement of the same window
      const key = fwd < rev ? fwd : rev;
      const prev = owner.get(key);
      if (prev === undefined) owner.set(key, i);
      else {
        const a = find(prev), b = find(i);
        if (a !== b) parent[Math.max(a, b)] = Math.min(a, b);
      }
    }
  }
  const out = new Int32Array(n);
  for (let i = 0; i < n; i++) out[i] = find(i);
  return out;
}

/**
 * Assign every row to one of `fractions.length` folds so that (a) groups are never split, (b) each fold receives its
 * share of each class as closely as the group sizes allow. Greedy, seeded, deterministic: largest groups first, each
 * placed in the fold where it keeps the relative class loads lowest.
 */
export function assignGroups(y: ArrayLike<number>, groups: ArrayLike<number>, fractions: readonly number[], seed: number): Int32Array {
  const n = y.length;
  const members = new Map<number, number[]>();
  for (let i = 0; i < n; i++) {
    const g = groups[i];
    const m = members.get(g);
    if (m) m.push(i); else members.set(g, [i]);
  }
  const rng = makeRng(deriveSeed(seed, 7));
  const list = shuffleInPlace(Array.from(members.values()), rng);
  list.sort((a, b) => b.length - a.length); // stable: ties keep the seeded shuffle order

  const nClass = [0, 0];
  for (let i = 0; i < n; i++) nClass[y[i] === 1 ? 1 : 0]++;
  const total = fractions.reduce((a, b) => a + b, 0);
  const F = fractions.length;
  const target = fractions.map((f) => [nClass[0] * (f / total), nClass[1] * (f / total)]);
  const cur = fractions.map(() => [0, 0]);
  const fold = new Int32Array(n);

  for (const g of list) {
    const gc = [0, 0];
    for (const i of g) gc[y[i] === 1 ? 1 : 0]++;
    let best = 0;
    let bestLoad = Infinity;
    for (let f = 0; f < F; f++) {
      let load = 0;
      for (let c = 0; c < 2; c++) if (gc[c] > 0) load = Math.max(load, (cur[f][c] + gc[c]) / Math.max(1e-9, target[f][c]));
      if (load < bestLoad - 1e-12) { bestLoad = load; best = f; }
    }
    for (const i of g) fold[i] = best;
    cur[best][0] += gc[0];
    cur[best][1] += gc[1];
  }
  return fold;
}

export interface Split {
  fit: number[];
  holdout: number[];
}

/** Stratified, group-aware 70/30 style split (holdoutFraction defaults to 0.3). */
export function stratifiedSplit(y: ArrayLike<number>, groups: ArrayLike<number>, seed: number, holdoutFraction = 0.3): Split {
  const fold = assignGroups(y, groups, [1 - holdoutFraction, holdoutFraction], seed);
  const fit: number[] = [];
  const holdout: number[] = [];
  for (let i = 0; i < y.length; i++) (fold[i] === 0 ? fit : holdout).push(i);
  return { fit, holdout };
}

/** k stratified, group-aware folds over the given subset of rows (indices into the original arrays). */
export function kFolds(y: ArrayLike<number>, groups: ArrayLike<number>, subset: readonly number[], k: number, seed: number): number[][] {
  const ys = subset.map((i) => y[i]);
  const gs = subset.map((i) => groups[i]);
  const fold = assignGroups(ys, gs, new Array<number>(k).fill(1), seed);
  const out: number[][] = Array.from({ length: k }, () => []);
  for (let j = 0; j < subset.length; j++) out[fold[j]].push(subset[j]);
  return out;
}
