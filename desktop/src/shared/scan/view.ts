/**
 * Viewport maths for the genome-browser-style track: a view is a half-open base interval [from, to) in 0-based
 * coordinates. Zoom and pan are pure functions so they are unit-tested without a DOM.
 */
export interface View { from: number; to: number }

/** The narrowest view the UI allows (bases). */
export const MIN_VIEW_SPAN = 20;

export const fitView = (length: number): View => ({ from: 0, to: length });

/** Integer view inside [0, length] with span between min(MIN_VIEW_SPAN, length) and length. */
export function clampView(v: View, length: number): View {
  const minSpan = Math.min(MIN_VIEW_SPAN, Math.max(1, length));
  const span = Math.min(Math.max(Math.round(v.to - v.from), minSpan), Math.max(1, length));
  const from = Math.min(Math.max(Math.round(v.from), 0), Math.max(0, length - span));
  return { from, to: from + span };
}

/** Scale the span by `factor` (0.5 = zoom in 2x, 2 = zoom out 2x) keeping `center` at the same relative position. */
export function zoomView(v: View, factor: number, center: number, length: number): View {
  const c = Math.min(Math.max(center, v.from), v.to);
  const from = c - (c - v.from) * factor;
  const to = c + (v.to - c) * factor;
  return clampView({ from, to }, length);
}

/** Shift the view by `delta` bases, keeping its span. */
export function panView(v: View, delta: number, length: number): View {
  return clampView({ from: v.from + delta, to: v.to + delta }, length);
}

/** Pan the minimum amount that brings `base` into the view. */
export function ensureVisible(v: View, base: number, length: number): View {
  if (base < v.from) return panView(v, base - v.from, length);
  if (base >= v.to) return panView(v, base - v.to + 1, length);
  return v;
}

/** View centred on a region with 25% context on each side (never narrower than MIN_VIEW_SPAN). */
export function viewOfRegion(start: number, end: number, length: number): View {
  const pad = Math.max(10, Math.round((end - start) * 0.25));
  return clampView({ from: start - pad, to: end + pad }, length);
}

export const isFit = (v: View, length: number): boolean => v.from <= 0 && v.to >= length;
