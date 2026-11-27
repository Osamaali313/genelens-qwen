/**
 * Smoothing / aggregation: turn per-window scores into a per-base track (mean or max of the windows that cover each base).
 *
 * O(seqLen + nWindows) time, O(seqLen) memory for the output only (Float32Array). Windows must be sorted by start (as
 * `tileWindows` returns them) and all have the same width. NaN scores (unscored, skipped, error) are ignored; a base
 * covered by no scored window is NaN ("no data"), not 0.
 */

export type Aggregation = "mean" | "max";

export function aggregateTrack(
  seqLen: number,
  starts: ArrayLike<number>,
  scores: ArrayLike<number>,
  window: number,
  mode: Aggregation
): Float32Array {
  const out = new Float32Array(seqLen).fill(Number.NaN);
  const n = starts.length;
  if (n === 0 || seqLen === 0) return out;
  let lo = 0; // first window still covering the current base
  let hi = 0; // first window starting after the current base
  let sum = 0;
  let cnt = 0;
  const dq = mode === "max" ? new Int32Array(n) : null; // indices of candidate maxima, scores decreasing from head to tail
  let head = 0;
  let tail = 0;
  for (let p = 0; p < seqLen; p++) {
    while (hi < n && starts[hi]! <= p) {
      const v = scores[hi]!;
      if (!Number.isNaN(v)) {
        if (dq) {
          while (tail > head && scores[dq[tail - 1]!]! <= v) tail--;
          dq[tail++] = hi;
        } else {
          sum += v;
          cnt++;
        }
      }
      hi++;
    }
    while (lo < hi && starts[lo]! + window <= p) {
      const v = scores[lo]!;
      if (!Number.isNaN(v)) {
        if (dq) {
          if (head < tail && dq[head] === lo) head++;
        } else {
          sum -= v;
          cnt--;
          if (cnt === 0) sum = 0; // reset accumulated rounding error whenever the active set empties
        }
      }
      lo++;
    }
    if (dq) {
      if (head < tail) out[p] = scores[dq[head]!]!;
    } else if (cnt > 0) {
      out[p] = sum / cnt;
    }
  }
  return out;
}

/** Number of bases that have a value (not NaN). */
export function coveredBases(track: Float32Array): number {
  let c = 0;
  for (let i = 0; i < track.length; i++) if (!Number.isNaN(track[i]!)) c++;
  return c;
}

/**
 * Column summary of a track slice for drawing: for each of `columns` equal slices of [from, to) the min and max of the
 * non-NaN values (NaN when the slice has none). Cost is O(to - from).
 */
export function downsampleTrack(track: Float32Array, from: number, to: number, columns: number): { min: Float32Array; max: Float32Array } {
  const min = new Float32Array(columns).fill(Number.NaN);
  const max = new Float32Array(columns).fill(Number.NaN);
  const a = Math.max(0, Math.floor(from));
  const b = Math.min(track.length, Math.ceil(to));
  const span = b - a;
  if (span <= 0 || columns <= 0) return { min, max };
  for (let p = a; p < b; p++) {
    const v = track[p]!;
    if (Number.isNaN(v)) continue;
    const c = Math.min(columns - 1, Math.floor(((p - a) * columns) / span));
    if (Number.isNaN(min[c]!) || v < min[c]!) min[c] = v;
    if (Number.isNaN(max[c]!) || v > max[c]!) max[c] = v;
  }
  return { min, max };
}
