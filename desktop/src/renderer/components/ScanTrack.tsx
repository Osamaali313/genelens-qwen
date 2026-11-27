// Genome-browser-style track for the Scan view: model score along the sequence with the threshold line, called regions
// shaded, a thin GC-content track below, zoom/pan by brush or buttons, full keyboard operation and a data-table toggle.
// Hand-written SVG in the Benchmarks chart style (no charting dependency, no network). Marks are thin, colour is never the
// only channel (the reverse strand is dashed), and the keyboard read-out equals the hover read-out.
import { useId, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import { ChevronLeft, ChevronRight, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { downsampleTrack } from "../../shared/scan/track";
import type { Region } from "../../shared/scan/regions";
import { ensureVisible, fitView, isFit, panView, zoomView, type View } from "../../shared/scan/view";
import { COLORS, ChartFrame, DataTable, Legend, niceTicks, scaleLinear, useWidth, type LegendItem } from "./charts";
import { cx } from "./ui";

export interface TrackStrand {
  id: "+" | "-";
  /** Per-base aggregated score (NaN where no window was scored). */
  track: Float32Array;
  regions: Region[];
  /** Per-base marker (1, else NaN) of bases covered by a window skipped by the prefilter: drawn as "skipped, not scored". */
  skipped?: Float32Array;
}

export interface ScanTrackProps {
  recordName: string;
  length: number;
  strands: TrackStrand[];
  /** Per-base mean GC content of the covering windows (deterministic, not from the model). */
  gc: Float32Array;
  threshold: number;
  view: View;
  onView: (v: View) => void;
  aggregation: "mean" | "max";
  takeaway: ReactNode;
  /** Rows for the "Show data table" text alternative: windows overlapping the current view (already limited). */
  tableRows: (string | number)[][];
  tableNote?: string;
}

const M = { l: 52, r: 14, t: 12 };
const SCORE_H = 190;
const GAP = 10;
const GC_H = 46;
const AXIS_H = 34;
const MAX_SHADED = 1500;
const STRAND_COLOR = { "+": COLORS.tuned, "-": COLORS.kmer } as const;
const SHADE = { "+": COLORS.tunedPale, "-": "#d8e6fa" } as const;

const fmtPos = (n: number) => Math.round(n).toLocaleString("en-US");

/** Path of per-column values as horizontal steps; gaps (NaN) break the line. */
function stepPath(v: Float32Array, x0: number, colW: number, y: (value: number) => number): string {
  let d = "";
  let prev = false;
  for (let c = 0; c < v.length; c++) {
    const value = v[c]!;
    if (Number.isNaN(value)) { prev = false; continue; }
    const yy = y(value).toFixed(1);
    const xa = (x0 + c * colW).toFixed(1);
    const xb = (x0 + (c + 1) * colW).toFixed(1);
    d += prev ? `L${xa},${yy}H${xb}` : `M${xa},${yy}H${xb}`;
    prev = true;
  }
  return d;
}

/** Index of the region containing `base` (regions sorted by start, non-overlapping), or -1. */
function regionAt(regions: Region[], base: number): number {
  let lo = 0, hi = regions.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const r = regions[mid]!;
    if (base < r.start) hi = mid - 1;
    else if (base >= r.end) lo = mid + 1;
    else return mid;
  }
  return -1;
}

const tb = "inline-flex items-center gap-1.5 rounded-full border border-line bg-white px-3 py-1 text-xs font-semibold text-ink transition-colors hover:bg-mint-100 disabled:opacity-50";

export function ScanTrack(p: ScanTrackProps) {
  const [ref, cw] = useWidth();
  const svgRef = useRef<SVGSVGElement | null>(null);
  const hintId = useId();
  const [cursor, setCursor] = useState<number | null>(null);
  const [drag, setDrag] = useState<{ x0: number; x1: number } | null>(null);
  const { length, view, threshold } = p;

  const width = Math.max(300, cw);
  const plotW = width - M.l - M.r;
  const scoreTop = M.t;
  const scoreBot = M.t + SCORE_H;
  const gcTop = scoreBot + GAP;
  const gcBot = gcTop + GC_H;
  const height = gcBot + AXIS_H;
  const span = view.to - view.from;
  const sx = scaleLinear([view.from, view.to], [M.l, M.l + plotW]);
  const sy = scaleLinear([0, 1], [scoreBot, scoreTop]);
  const sg = scaleLinear([0, 1], [gcBot, gcTop]);
  const cols = Math.max(1, Math.min(Math.floor(plotW), Math.ceil(span)));
  const colW = plotW / cols;

  // At most two strands; each track array keeps its identity until the runner rebuilds it, so these are stable memo keys.
  const track0 = p.strands[0]?.track;
  const track1 = p.strands[1]?.track;
  const strandPaths = useMemo(
    () => p.strands.map((s) => ({ id: s.id, d: stepPath(downsampleTrack(s.track, view.from, view.to, cols).max, M.l, colW, sy) })),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [track0, track1, view.from, view.to, cols, colW]
  );
  // Runs of pixel columns covered by prefilter-skipped windows, per strand (strip at the bottom of the score panel).
  const skipTrack0 = p.strands[0]?.skipped;
  const skipTrack1 = p.strands[1]?.skipped;
  const skipRuns = useMemo(() => p.strands.map((s) => {
    if (!s.skipped) return { id: s.id, runs: [] as [number, number][] };
    const m = downsampleTrack(s.skipped, view.from, view.to, cols).max;
    const runs: [number, number][] = [];
    for (let c = 0; c < cols; c++) {
      if (Number.isNaN(m[c]!)) continue;
      const last = runs[runs.length - 1];
      if (last && last[1] === c) last[1] = c + 1; else runs.push([c, c + 1]);
    }
    return { id: s.id, runs };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }), [skipTrack0, skipTrack1, view.from, view.to, cols]);
  const anySkipped = skipRuns.some((s) => s.runs.length > 0);
  const gcPath = useMemo(() => {
    const d = downsampleTrack(p.gc, view.from, view.to, cols);
    const mid = new Float32Array(cols);
    for (let c = 0; c < cols; c++) mid[c] = (d.min[c]! + d.max[c]!) / 2; // NaN stays NaN
    return stepPath(mid, M.l, colW, sg);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.gc, view.from, view.to, cols, colW]);

  // regions overlapping the view
  const shaded: { id: "+" | "-"; r: Region }[] = [];
  let tooMany = false;
  for (const s of p.strands) {
    for (const r of s.regions) {
      if (r.end <= view.from || r.start >= view.to) continue;
      if (shaded.length >= MAX_SHADED) { tooMany = true; break; }
      shaded.push({ id: s.id, r });
    }
  }

  const ticks = niceTicks(view.from + 1, view.to, Math.max(2, Math.floor(plotW / 110)));
  const baseAtPx = (px: number) => Math.min(length - 1, Math.max(0, Math.floor(sx.invert(px))));
  const localX = (e: PointerEvent) => e.clientX - (svgRef.current as SVGSVGElement).getBoundingClientRect().left;

  const onDown = (e: PointerEvent<SVGSVGElement>) => {
    if (e.button !== 0) return;
    const x = localX(e);
    if (x < M.l || x > M.l + plotW) return;
    (e.currentTarget as SVGSVGElement).setPointerCapture(e.pointerId);
    setDrag({ x0: x, x1: x });
  };
  const onMove = (e: PointerEvent<SVGSVGElement>) => {
    const x = localX(e);
    if (drag) setDrag({ ...drag, x1: x });
    if (x >= M.l && x <= M.l + plotW) setCursor(baseAtPx(x));
  };
  const onUp = (e: PointerEvent<SVGSVGElement>) => {
    if (!drag) return;
    const x = localX(e);
    const a = Math.min(drag.x0, x), b = Math.max(drag.x0, x);
    setDrag(null);
    if (b - a >= 8) {
      const from = Math.max(0, Math.floor(sx.invert(Math.max(M.l, a))));
      const to = Math.min(length, Math.ceil(sx.invert(Math.min(M.l + plotW, b))));
      p.onView(zoomView({ from, to }, 1, from, length));
    } else setCursor(baseAtPx(x));
  };

  const step = Math.max(1, Math.round(span / 200));
  const onKey = (e: KeyboardEvent) => {
    const cur = cursor ?? Math.floor((view.from + view.to) / 2);
    const k = e.key;
    const move = (to: number) => {
      const c = Math.min(length - 1, Math.max(0, to));
      setCursor(c);
      p.onView(ensureVisible(view, c, length));
    };
    if (k === "ArrowRight") move(cur + step * (e.shiftKey ? 10 : 1));
    else if (k === "ArrowLeft") move(cur - step * (e.shiftKey ? 10 : 1));
    else if (k === "Home") move(view.from);
    else if (k === "End") move(view.to - 1);
    else if (k === "PageDown") p.onView(panView(view, Math.round(span / 2), length));
    else if (k === "PageUp") p.onView(panView(view, -Math.round(span / 2), length));
    else if (k === "+" || k === "=") p.onView(zoomView(view, 0.5, cur, length));
    else if (k === "-" || k === "_") p.onView(zoomView(view, 2, cur, length));
    else if (k === "0") p.onView(fitView(length));
    else if (k === "Escape") setCursor(null);
    else return;
    e.preventDefault();
  };

  // read-out for the cursor (hover and keyboard share it)
  const readout = cursor === null ? null : {
    pos: cursor,
    lines: [
      ...p.strands.map((s) => {
        const v = s.track[cursor]!;
        const ri = regionAt(s.regions, cursor);
        const skippedHere = s.skipped ? !Number.isNaN(s.skipped[cursor]!) : false;
        return [`${s.id === "+" ? "forward (+)" : "reverse complement (-)"} score (${p.aggregation} of covering windows)`, Number.isNaN(v) ? (skippedHere ? "skipped by prefilter, not scored" : "no score") : v.toFixed(4) + (ri >= 0 ? `, in called region ${ri + 1}` : "")] as [string, string];
      }),
      ["GC content (mean of covering windows)", Number.isNaN(p.gc[cursor]!) ? "n/a" : `${(p.gc[cursor]! * 100).toFixed(1)}%`] as [string, string]
    ]
  };
  const readText = readout ? `Position ${fmtPos(readout.pos + 1)}. ${readout.lines.map(([l, v]) => `${l}: ${v}`).join(". ")}` : "";
  const tipX = cursor === null ? 0 : sx(cursor + 0.5);
  const flip = tipX > width * 0.55;

  const legend: LegendItem[] = [
    ...p.strands.map((s) => ({ id: s.id, label: s.id === "+" ? "forward strand (+)" : "reverse complement (-)", color: STRAND_COLOR[s.id], dash: s.id === "-" ? "6 3" : undefined })),
    ...(anySkipped ? [{ id: "skip", label: "skipped by prefilter (not scored, not zero)", color: COLORS.majority, dash: "2 3" }] : []),
    { id: "gc", label: "GC content (deterministic)", color: COLORS.gc },
    { id: "thr", label: `threshold ${threshold.toFixed(2)}`, color: COLORS.ink2, dash: "6 4" }
  ];
  const nRegions = p.strands.reduce((a, s) => a + s.regions.length, 0);

  return (
    <ChartFrame
      title="Model score along the sequence"
      takeaway={p.takeaway}
      footnote={`Positions are 1-based and inclusive. Zoomed out, the line shows the highest value in each pixel column. Shaded bands are called regions (${nRegions.toLocaleString("en-US")} at this threshold).${tooMany ? ` Only the first ${MAX_SHADED.toLocaleString("en-US")} are shaded in this view: zoom in to see the rest.` : ""}`}
      table={<DataTable caption={`Windows overlapping the current view of ${p.recordName}`} head={["Window (1-based)", "Strand", "Model score", "GC"]} rows={p.tableRows} />}
    >
      <div className="mb-2 flex flex-wrap items-center gap-1.5" role="toolbar" aria-label="Track view controls">
        <button type="button" className={tb} onClick={() => p.onView(zoomView(view, 0.5, cursor ?? (view.from + view.to) / 2, length))} disabled={span <= 20}><ZoomIn size={14} aria-hidden /> Zoom in</button>
        <button type="button" className={tb} onClick={() => p.onView(zoomView(view, 2, cursor ?? (view.from + view.to) / 2, length))} disabled={isFit(view, length)}><ZoomOut size={14} aria-hidden /> Zoom out</button>
        <button type="button" className={tb} aria-label="Pan left" onClick={() => p.onView(panView(view, -Math.round(span / 2), length))} disabled={view.from <= 0}><ChevronLeft size={14} aria-hidden /> Left</button>
        <button type="button" className={tb} aria-label="Pan right" onClick={() => p.onView(panView(view, Math.round(span / 2), length))} disabled={view.to >= length}>Right <ChevronRight size={14} aria-hidden /></button>
        <button type="button" className={tb} onClick={() => p.onView(fitView(length))} disabled={isFit(view, length)}><RotateCcw size={14} aria-hidden /> Fit all</button>
        <span className="ml-auto text-xs text-muted" aria-live="polite">Viewing {fmtPos(view.from + 1)} to {fmtPos(view.to)} of {fmtPos(length)} bp</span>
      </div>
      <Legend items={legend} />
      <div ref={ref} className="relative min-w-0">
        <div
          tabIndex={0} role="group" aria-label={`Track of ${p.recordName}: model score along ${fmtPos(length)} bp, ${nRegions} called regions`} aria-describedby={hintId}
          onKeyDown={onKey} onBlur={() => setCursor(null)} className="rounded-md"
        >
          <svg
            ref={svgRef} width={width} height={height} role="presentation" style={{ touchAction: "none", cursor: "crosshair" }}
            onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerLeave={() => { if (!drag) setCursor(null); }}
          >
            {/* grid and axes */}
            {[0, 0.25, 0.5, 0.75, 1].map((t) => (
              <g key={t}><line x1={M.l} x2={M.l + plotW} y1={sy(t)} y2={sy(t)} stroke={COLORS.grid} /><text x={M.l - 8} y={sy(t) + 4} textAnchor="end" fontSize="11" fill={COLORS.ink2}>{t}</text></g>
            ))}
            <text transform={`translate(13 ${(scoreTop + scoreBot) / 2}) rotate(-90)`} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>Model score p1</text>
            <line x1={M.l} x2={M.l} y1={scoreTop} y2={scoreBot} stroke={COLORS.axis} />
            <line x1={M.l} x2={M.l + plotW} y1={scoreBot} y2={scoreBot} stroke={COLORS.axis} />

            {/* called regions */}
            <g aria-hidden="true">
              {shaded.map(({ id, r }, i) => {
                const x0 = Math.max(M.l, sx(r.start)), x1 = Math.min(M.l + plotW, sx(r.end));
                const w = Math.max(1, x1 - x0);
                return (
                  <g key={i}>
                    <rect x={x0} y={scoreTop} width={w} height={SCORE_H} fill={SHADE[id]} opacity={0.75} />
                    <rect x={x0} y={id === "+" ? scoreTop : scoreTop + 4} width={w} height={3} fill={STRAND_COLOR[id]} />
                  </g>
                );
              })}
            </g>

            {/* bases covered by prefilter-skipped windows: a hatched grey strip, so "not scored" is never read as a low score */}
            <defs>
              <pattern id={`${hintId}-hatch`} width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="5" stroke={COLORS.neg} strokeWidth="2" /></pattern>
            </defs>
            <g aria-hidden="true">
              {skipRuns.map((s, si) => s.runs.map(([a, b], i) => (
                <rect key={`${s.id}${i}`} x={M.l + a * colW} y={scoreBot - 12 + si * 6} width={Math.max(1, (b - a) * colW)} height={6} fill={`url(#${hintId}-hatch)`} stroke={COLORS.neg} strokeWidth="0.5" />
              )))}
            </g>

            {/* threshold */}
            <line x1={M.l} x2={M.l + plotW} y1={sy(threshold)} y2={sy(threshold)} stroke={COLORS.ink2} strokeWidth="1.2" strokeDasharray="6 4" />
            <text x={M.l + plotW - 4} y={sy(threshold) - 5} textAnchor="end" fontSize="10.5" fill={COLORS.ink2}>threshold {threshold.toFixed(2)}</text>

            {/* score lines */}
            {strandPaths.map((s) => (
              <path key={s.id} d={s.d} fill="none" stroke={STRAND_COLOR[s.id]} strokeWidth={s.id === "+" ? 1.8 : 1.5} strokeDasharray={s.id === "-" ? "6 3" : undefined} strokeLinejoin="round" />
            ))}

            {/* GC track */}
            <text x={M.l - 8} y={sg(1) + 4} textAnchor="end" fontSize="10" fill={COLORS.ink2}>100%</text>
            <text x={M.l - 8} y={sg(0) + 3} textAnchor="end" fontSize="10" fill={COLORS.ink2}>0%</text>
            <text x={M.l - 8} y={sg(0.5) + 3} textAnchor="end" fontSize="10" fill={COLORS.ink2}>GC</text>
            <line x1={M.l} x2={M.l + plotW} y1={sg(0.5)} y2={sg(0.5)} stroke={COLORS.grid} />
            <line x1={M.l} x2={M.l} y1={gcTop} y2={gcBot} stroke={COLORS.axis} />
            <line x1={M.l} x2={M.l + plotW} y1={gcBot} y2={gcBot} stroke={COLORS.axis} />
            <path d={gcPath} fill="none" stroke={COLORS.gc} strokeWidth="1.2" />

            {/* x axis (1-based positions) */}
            {ticks.map((t) => (
              <g key={t}>
                <line x1={sx(t - 1)} x2={sx(t - 1)} y1={gcBot} y2={gcBot + 4} stroke={COLORS.axis} />
                <text x={sx(t - 1)} y={gcBot + 17} textAnchor="middle" fontSize="11" fill={COLORS.ink2}>{fmtPos(t)}</text>
              </g>
            ))}
            <text x={M.l + plotW / 2} y={height - 3} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>Position in {p.recordName.length > 40 ? `${p.recordName.slice(0, 40)}...` : p.recordName} (bp, 1-based)</text>

            {/* brush and cursor */}
            {drag && <rect x={Math.min(drag.x0, drag.x1)} y={scoreTop} width={Math.abs(drag.x1 - drag.x0)} height={gcBot - scoreTop} fill={COLORS.tuned} opacity={0.12} stroke={COLORS.tuned} />}
            {cursor !== null && <line x1={tipX} x2={tipX} y1={scoreTop} y2={gcBot} stroke={COLORS.ink} strokeWidth="1" />}
            {cursor !== null && p.strands.map((s) => (Number.isNaN(s.track[cursor]!) ? null : <circle key={s.id} cx={tipX} cy={sy(s.track[cursor]!)} r={4.5} fill={STRAND_COLOR[s.id]} stroke={COLORS.surface} strokeWidth="2" />))}
          </svg>
        </div>
        {readout && (
          <div
            aria-hidden="true"
            className="pointer-events-none absolute z-10 max-w-[300px] rounded-lg border border-line bg-white px-3 py-2 text-xs shadow-md"
            style={{ left: tipX, top: scoreTop + 24, transform: `translate(${flip ? "calc(-100% - 12px)" : "12px"}, 0)` }}
          >
            <div className="mb-1 font-medium text-ink">Position {fmtPos(readout.pos + 1)}</div>
            {readout.lines.map(([l, v], i) => (
              <div key={i} className="flex items-baseline gap-2"><span className="whitespace-nowrap font-mono font-semibold text-ink">{v}</span><span className="text-muted">{l}</span></div>
            ))}
          </div>
        )}
        <p className="sr-only" aria-live="polite">{readText}</p>
        <p id={hintId} className={cx("mt-1 text-[11px] text-muted")}>
          Drag across the track to zoom to that range. Keyboard: Tab to focus, Left/Right to move the cursor (Shift for bigger steps), Page Up/Down to pan, + and - to zoom, 0 to fit, Esc to clear.
        </p>
        {p.tableNote && <p className="mt-1 text-[11px] text-muted">{p.tableNote}</p>}
      </div>
    </ChartFrame>
  );
}
