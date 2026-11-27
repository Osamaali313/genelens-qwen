/**
 * Window tiling. Pure functions (no DOM, no IPC).
 *
 * Coordinates: 0-based half-open internally (see types.ts). `tileWindows` returns window START positions; the window at
 * start s covers [s, s + window).
 *
 * Guarantees (property-tested in tests/scan_tiling.test.ts):
 *  - sequences shorter than one window yield no windows (the scanner never pads; callers show `tooShortMessage`);
 *  - starts are strictly increasing, the first is 0, and no window reads past the end (s + window <= seqLen);
 *  - the FINAL window is right-aligned (start = seqLen - window), so no base is silently dropped when
 *    (seqLen - window) is not a multiple of the stride;
 *  - with stride <= window every base is covered at least once; with stride > window the windows are a sampling and the
 *    gaps between them are expected (the UI only offers strides <= 70);
 *  - count = ceil((seqLen - window) / stride) + 1 (`windowCount`), the number shown in the cost estimate.
 */

function assertPositiveInt(name: string, v: number): void {
  if (!Number.isInteger(v) || v < 1) throw new RangeError(`${name} must be a positive integer, got ${v}`);
}

/** Number of windows `tileWindows` returns: 0 when the sequence is shorter than one window. */
export function windowCount(seqLen: number, window: number, stride: number): number {
  assertPositiveInt("window", window);
  assertPositiveInt("stride", stride);
  if (!Number.isInteger(seqLen) || seqLen < 0) throw new RangeError(`seqLen must be a non-negative integer, got ${seqLen}`);
  if (seqLen < window) return 0;
  return Math.ceil((seqLen - window) / stride) + 1;
}

/** Window start positions (0-based) covering the whole sequence, last window right-aligned. */
export function tileWindows(seqLen: number, window: number, stride: number): Int32Array {
  const n = windowCount(seqLen, window, stride);
  const starts = new Int32Array(n);
  if (n === 0) return starts;
  for (let i = 0; i < n - 1; i++) starts[i] = i * stride;
  starts[n - 1] = seqLen - window;
  return starts;
}

/** The single refusal message for input that cannot fill one window. Never pads, never crashes. */
export function tooShortMessage(seqLen: number, window: number): string {
  return `This sequence is ${seqLen} bp, shorter than one ${window} bp window, so there is nothing to scan (windows are never padded). Use the Analyze view for a single short sequence.`;
}

/** Internal 0-based half-open [start, end) to displayed 1-based inclusive [start + 1, end]. */
export function toDisplayRange(start: number, end: number): { first: number; last: number } {
  return { first: start + 1, last: end };
}

/** Displayed 1-based inclusive [first, last] back to internal 0-based half-open [start, end). */
export function fromDisplayRange(first: number, last: number): { start: number; end: number } {
  return { start: first - 1, end: last };
}
