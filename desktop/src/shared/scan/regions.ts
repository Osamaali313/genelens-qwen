/**
 * Region calling: merge neighbouring windows whose score is at or above a threshold into regions.
 *
 * Input is the WINDOW track (start positions, scores, common width). Coordinates are 0-based half-open.
 *
 * Rules (pinned by tests/scan_regions.test.ts):
 *  - a window is "above" when its score is not NaN and score >= threshold;
 *  - an above window joins the current region when its start <= region end + mergeGap (mergeGap = 0 merges windows that
 *    overlap or touch, so the region is a contiguous run of bases; a larger gap also bridges short stretches);
 *  - a region's span is the union of its member windows: start = first member start, end = last member end;
 *  - maxScore / meanScore / nWindows are taken over the member (above-threshold) windows only;
 *  - regions narrower than minWidth bases are dropped. With a single 70 bp window, minWidth <= 70 keeps it.
 */

export interface WindowTrack {
  starts: ArrayLike<number>;
  scores: ArrayLike<number>;
  window: number;
}

export interface Region {
  /** 0-based inclusive start. */
  start: number;
  /** 0-based exclusive end. */
  end: number;
  maxScore: number;
  meanScore: number;
  nWindows: number;
}

export function callRegions(track: WindowTrack, threshold: number, minWidth: number, mergeGap: number): Region[] {
  const { starts, scores, window } = track;
  const out: Region[] = [];
  let cur: { start: number; end: number; max: number; sum: number; n: number } | null = null;
  const flush = () => {
    if (cur && cur.end - cur.start >= minWidth) {
      out.push({ start: cur.start, end: cur.end, maxScore: cur.max, meanScore: cur.sum / cur.n, nWindows: cur.n });
    }
    cur = null;
  };
  for (let i = 0; i < starts.length; i++) {
    const v = scores[i]!;
    if (Number.isNaN(v) || v < threshold) continue;
    const s = starts[i]!;
    const e = s + window;
    if (cur && s <= cur.end + mergeGap) {
      if (e > cur.end) cur.end = e;
      if (v > cur.max) cur.max = v;
      cur.sum += v;
      cur.n++;
    } else {
      flush();
      cur = { start: s, end: e, max: v, sum: v, n: 1 };
    }
  }
  flush();
  return out;
}
