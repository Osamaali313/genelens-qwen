// Hand-written SVG charts for the Benchmarks view (no charting dependency, no network, no CDN).
// Conventions (dataviz skill): thin marks, 2px surface rings on dots, hairline recessive grid, axes honest (bars start at 0),
// colour never the only channel (dashes, markers, direct values), every chart keyboard-reachable with the same read-out as
// hover, and a data-table toggle as the text alternative. Pure maths lives in chartMath.ts.
import { useEffect, useId, useRef, useState, type KeyboardEvent, type ReactNode, type RefObject } from "react";
import { Card, cx } from "./ui";
import type { Failure } from "./benchSchema";
import { fmt, nearestIndex, nearestXIndex, niceTicks, pct, scaleLinear, wilson, type RelBin } from "./chartMath";

export * from "./chartMath";

// Validated for adjacent-pair CVD / normal-vision separation on a white surface (scripts: dataviz validate_palette.js).
export const COLORS = {
  ink: "#0f1f1a", ink2: "#5b6f67", grid: "#e3efe9", axis: "#b9cbc3", surface: "#ffffff", hover: "#e6f7ef",
  tuned: "#0b8a63", tunedLight: "#7cc9b0", tunedPale: "#d3f1e3", kmer: "#257de0", gc: "#f47230", zeroshot: "#6a4ce2",
  majority: "#9aa7a1", neg: "#8a9a93", band: "#eef3f0", warn: "#b3261e",
  // v1 = raw-input recipe (baseline), v2 = spaced-input recipe (headline, the emerald "tuned" colour), control = hardware-matched control
  v1: "#9c6b1f", v1Light: "#d9b878", v1Pale: "#f3e6cc", ctrl: "#44546a"
} as const;

// v2 keeps the emerald (headline); v1 is ochre; their extra seeds and the GGUF files use the lighter tint of the same hue.
const SYSTEM_COLOR: Record<string, string> = {
  majority: COLORS.majority, gc: COLORS.gc, kmer: COLORS.kmer, zeroshot: COLORS.zeroshot, tuned_v2: COLORS.tuned, tuned_v2_s1: COLORS.tunedLight, tuned_v2_s2: COLORS.tunedLight,
  tuned: COLORS.v1, tuned_s1: COLORS.v1Light, tuned_s2: COLORS.v1Light, tuned_raw_a100: COLORS.ctrl
};
export const systemColor = (id: string) => SYSTEM_COLOR[id] ?? (id.startsWith("gguf_") ? COLORS.v1Pale : COLORS.tunedLight);

export function useWidth(fallback = 560): [RefObject<HTMLDivElement | null>, number] {
  const ref = useRef<HTMLDivElement | null>(null);
  const [w, setW] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const set = () => setW(Math.max(260, Math.floor(el.clientWidth)));
    set();
    const ro = new ResizeObserver(set);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

// ------------------------------------------------------------------------------------------------ frame, table, tooltip
export function ChartFrame({ title, takeaway, children, table, footnote }: { title: string; takeaway: ReactNode; children: ReactNode; table?: ReactNode; footnote?: ReactNode }) {
  const [open, setOpen] = useState(false);
  const id = useId();
  return (
    <Card className="min-w-0 p-4">
      <figure aria-labelledby={`${id}-t`} className="m-0">
        <figcaption>
          <h2 id={`${id}-t`} className="text-base font-semibold">{title}</h2>
          <p className="mt-0.5 text-sm text-muted">{takeaway}</p>
        </figcaption>
        <div className="mt-3">{children}</div>
        {footnote && <p className="mt-2 text-xs text-muted">{footnote}</p>}
        {table && (
          <div className="mt-3">
            <button
              type="button" aria-expanded={open} aria-controls={`${id}-d`} onClick={() => setOpen((o) => !o)}
              className="rounded-full border border-line px-3 py-1 text-xs font-medium text-ink hover:bg-mint-100"
            >{open ? "Hide data table" : "Show data table"}</button>
            {open && <div id={`${id}-d`} className="mt-2 overflow-x-auto">{table}</div>}
          </div>
        )}
      </figure>
    </Card>
  );
}

export function DataTable({ caption, head, rows }: { caption: string; head: string[]; rows: (string | number)[][] }) {
  return (
    <table className="w-full text-left text-xs">
      <caption className="sr-only">{caption}</caption>
      <thead className="bg-mint-50 text-muted"><tr>{head.map((h) => <th key={h} scope="col" className="px-2 py-1.5 font-medium">{h}</th>)}</tr></thead>
      <tbody>
        {rows.map((r, i) => (
          <tr key={i} className="border-t border-line">{r.map((c, j) => (j === 0 ? <th key={j} scope="row" className="px-2 py-1 font-medium">{c}</th> : <td key={j} className="px-2 py-1 font-mono">{c}</td>))}</tr>
        ))}
      </tbody>
    </table>
  );
}

export interface Tip { x: number; y: number; title: string; lines: [string, string][] }

function TipBox({ tip, width }: { tip: Tip | null; width: number }) {
  if (!tip) return null;
  const flip = tip.x > width * 0.55;
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none absolute z-10 max-w-[260px] rounded-lg border border-line bg-white px-3 py-2 text-xs shadow-md"
      style={{ left: tip.x, top: tip.y, transform: `translate(${flip ? "calc(-100% - 12px)" : "12px"}, -50%)` }}
    >
      <div className="mb-1 font-medium text-ink">{tip.title}</div>
      {tip.lines.map(([label, value], i) => (
        <div key={i} className="flex items-baseline gap-2"><span className="whitespace-nowrap font-mono font-semibold text-ink">{value}</span><span className="text-muted">{label}</span></div>
      ))}
    </div>
  );
}

const tipText = (t: Tip | null) => (t ? `${t.title}. ${t.lines.map(([l, v]) => `${l}: ${v}`).join(". ")}` : "");

function Live({ tip }: { tip: Tip | null }) {
  return <p className="sr-only" aria-live="polite">{tipText(tip)}</p>;
}

export function ChipGroup<T extends string>({ label, options, value, onChange }: { label: string; options: { id: T; label: string }[]; value: T; onChange: (v: T) => void }) {
  return (
    <div role="group" aria-label={label} className="mb-3 flex flex-wrap gap-1">
      {options.map((o) => (
        <button
          key={o.id} type="button" aria-pressed={o.id === value} onClick={() => onChange(o.id)}
          className={cx("rounded-lg px-3 py-1 text-xs font-semibold transition-colors", o.id === value ? "bg-emerald-brand text-[#04281c]" : "border border-line text-ink hover:bg-mint-100")}
        >{o.label}</button>
      ))}
    </div>
  );
}

export interface LegendItem { id: string; label: string; color: string; dash?: string }
export function Legend({ items, active, onSelect }: { items: LegendItem[]; active?: string; onSelect?: (id: string) => void }) {
  return (
    <ul className="mb-2 flex flex-wrap gap-x-4 gap-y-1" aria-label="Legend">
      {items.map((it) => {
        const body = (
          <>
            <svg width="26" height="10" aria-hidden="true"><line x1="1" x2="25" y1="5" y2="5" stroke={it.color} strokeWidth="2.5" strokeDasharray={it.dash} strokeLinecap="round" /></svg>
            <span className={cx(active === it.id && "font-semibold")}>{it.label}</span>
          </>
        );
        return (
          <li key={it.id}>
            {onSelect ? (
              <button type="button" aria-pressed={active === it.id} onClick={() => onSelect(it.id)} className="inline-flex items-center gap-1.5 rounded-md px-1.5 py-0.5 text-xs text-ink hover:bg-mint-100">{body}</button>
            ) : (
              <span className="inline-flex items-center gap-1.5 px-1.5 py-0.5 text-xs text-ink">{body}</span>
            )}
          </li>
        );
      })}
    </ul>
  );
}

// ------------------------------------------------------------------------------------------------ horizontal bars with CIs
export interface BarRow {
  key: string; label: string; short?: string; value: number; ci?: [number, number] | null; color: string; bold?: boolean; sepBefore?: boolean;
  detail: [string, string][]; valueText?: string;
  /** A row whose measurement does not exist yet (e.g. the hardware control): drawn as an empty bar, announced as pending, never as MCC 0. */
  pending?: boolean;
}
export function HBarCI({ rows, max, band, refLine, xLabel, ariaLabel }: {
  rows: BarRow[]; max: number; band?: { lo: number; hi: number; label: string }; refLine?: { value: number; label: string; color: string }; xLabel: string; ariaLabel: string;
}) {
  const [ref, width] = useWidth();
  const [active, setActive] = useState<number | null>(null);
  const [tip, setTip] = useState<Tip | null>(null);
  const narrow = width < 520;
  const longest = Math.max(...rows.map((r) => (narrow ? (r.short ?? r.label) : r.label).length), 8);
  const left = Math.min(Math.round(width * (narrow ? 0.45 : 0.5)), Math.round(longest * 6.6 + 18));
  const rowH = 30;
  const top = band ? 30 : 8;
  const right = 46;
  const bottom = 40;
  const h = top + rows.length * rowH + bottom;
  const x = scaleLinear([0, max], [left, width - right]);
  const ticks = niceTicks(0, max, narrow ? 4 : 8);
  const show = (i: number, px: number) => {
    const r = rows[i]!;
    setActive(i);
    setTip({ x: px, y: top + i * rowH + rowH / 2, title: r.label, lines: r.pending ? [["status", r.valueText ?? "pending"], ...r.detail] : [[r.ci ? "MCC (95% CI)" : "value", `${fmt(r.value)}${r.ci ? ` [${fmt(r.ci[0])}, ${fmt(r.ci[1])}]` : ""}`], ...r.detail] });
  };
  const clear = () => { setActive(null); setTip(null); };
  return (
    <div ref={ref} className="relative min-w-0" role="group" aria-label={ariaLabel}>
      <svg width={width} height={h} role="presentation">
        {band && (
          <g>
            <rect x={x(band.lo)} y={top - 4} width={x(band.hi) - x(band.lo)} height={rows.length * rowH + 4} fill={COLORS.band} />
            <text x={(x(band.lo) + x(band.hi)) / 2} y={top - 12} textAnchor="middle" fontSize="10.5" fill={COLORS.ink2}>{band.label}</text>
          </g>
        )}
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={top} y2={top + rows.length * rowH} stroke={COLORS.grid} />
            <text x={x(t)} y={top + rows.length * rowH + 16} textAnchor="middle" fontSize="11" fill={COLORS.ink2}>{t.toFixed(t % 1 === 0 ? 0 : 1)}</text>
          </g>
        ))}
        <text x={(left + width - right) / 2} y={h - 6} textAnchor="middle" fontSize="11" fill={COLORS.ink2}>{xLabel}</text>
        {refLine && <line x1={x(refLine.value)} x2={x(refLine.value)} y1={top} y2={top + rows.length * rowH} stroke={refLine.color} strokeWidth="1.5"><title>{refLine.label}</title></line>}
        {rows.map((r, i) => {
          const cy = top + i * rowH + rowH / 2;
          return (
            <g
              key={r.key} tabIndex={0} role="img" aria-label={r.pending ? `${r.label}: ${r.valueText ?? "pending"}` : `${r.label}: MCC ${fmt(r.value)}${r.ci ? `, 95% interval ${fmt(r.ci[0])} to ${fmt(r.ci[1])}` : ""}`}
              onPointerMove={(e) => { const b = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect(); show(i, e.clientX - b.left); }}
              onPointerLeave={clear} onFocus={() => show(i, x(r.value))} onBlur={clear} style={{ outline: "none" }}
            >
              {r.sepBefore && <line x1={4} x2={width - 4} y1={top + i * rowH} y2={top + i * rowH} stroke={COLORS.axis} />}
              <rect x={0} y={top + i * rowH} width={width} height={rowH} fill={active === i ? COLORS.hover : "transparent"} />
              {active === i && <rect x={1} y={top + i * rowH + 1} width={width - 2} height={rowH - 2} fill="none" stroke={COLORS.tuned} strokeWidth="1.5" rx="6" />}
              <text x={left - 8} y={cy + 4} textAnchor="end" fontSize="11.5" fontWeight={r.bold ? 700 : 400} fill={COLORS.ink}>{narrow ? (r.short ?? r.label) : r.label}</text>
              {r.pending
                ? <rect x={x(0) + 1} y={cy - 7} width={Math.max(0, x(Math.min(max, 0.6)) - x(0))} height={14} fill="none" stroke={r.color} strokeDasharray="5 3" />
                : <rect x={x(0)} y={cy - 7} width={Math.max(0, x(Math.max(0, r.value)) - x(0))} height={14} fill={r.color} />}
              {r.ci && (
                <g stroke={COLORS.ink} strokeWidth="1.4">
                  <line x1={x(r.ci[0])} x2={x(r.ci[1])} y1={cy} y2={cy} />
                  <line x1={x(r.ci[0])} x2={x(r.ci[0])} y1={cy - 5} y2={cy + 5} />
                  <line x1={x(r.ci[1])} x2={x(r.ci[1])} y1={cy - 5} y2={cy + 5} />
                </g>
              )}
              <text x={r.pending ? x(0) + 8 : x(Math.max(r.value, r.ci?.[1] ?? 0)) + 6} y={cy + 4} fontSize="11.5" fontStyle={r.pending ? "italic" : "normal"} fontWeight={r.bold ? 700 : 400} fill={r.pending ? r.color : COLORS.ink}>{r.valueText ?? fmt(r.value)}</text>
            </g>
          );
        })}
        <line x1={x(0)} x2={x(0)} y1={top} y2={top + rows.length * rowH} stroke={COLORS.axis} />
      </svg>
      <TipBox tip={tip} width={width} />
      <Live tip={tip} />
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ generic line / scatter chart
export interface Series { id: string; label: string; color: string; width?: number; dash?: string; points: readonly (readonly (number | null)[])[]; markers?: boolean; noLine?: boolean; r?: number }
export interface Hit { s: Series; i: number }
export interface LineChartProps {
  series: Series[]; xDomain: [number, number]; yDomain: [number, number]; xTicks?: number[]; yTicks?: number[]; xLabel: string; yLabel: string;
  xFmt?: (v: number) => string; yFmt?: (v: number) => string; yLog?: boolean; aspect?: number; height?: number; maxWidth?: number;
  hover: "nearest" | "x"; readout: (hits: Hit[]) => { title: string; lines: [string, string][] }; activeId?: string; diagonal?: boolean;
  hLine?: { y: number; label: string }; marks?: { x: number; y: number; color: string; label: string }[]; ariaLabel: string; hint?: string;
}

export function LineChart(p: LineChartProps) {
  const [ref, cw] = useWidth();
  const hintId = useId();
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [hits, setHits] = useState<Hit[] | null>(null);
  const [cursor, setCursor] = useState<{ si: number; i: number } | null>(null);
  const m = { l: 54, r: 14, t: 10, b: 44 };
  const width = Math.min(cw, p.maxWidth ?? cw);
  const innerW = width - m.l - m.r;
  const height = p.aspect ? Math.round(innerW * p.aspect + m.t + m.b) : (p.height ?? 280);
  const sx = scaleLinear(p.xDomain, [m.l, width - m.r]);
  const sy = scaleLinear(p.yDomain, [height - m.b, m.t], p.yLog);
  const xt = p.xTicks ?? niceTicks(p.xDomain[0], p.xDomain[1], 5);
  const yt = p.yTicks ?? niceTicks(p.yDomain[0], p.yDomain[1], 5);
  const xf = p.xFmt ?? ((v: number) => String(+v.toFixed(2)));
  const yf = p.yFmt ?? ((v: number) => String(+v.toFixed(2)));
  const px = p.series.map((s) => s.points.map((q) => sx(q[0] as number)));
  const py = p.series.map((s) => s.points.map((q) => sy(q[1] as number)));
  const sIndex = (id: string) => p.series.findIndex((s) => s.id === id);

  const hitsAt = (si: number, i: number): Hit[] => {
    if (p.hover === "nearest") return [{ s: p.series[si]!, i }];
    const x0 = p.series[si]!.points[i]![0] as number;
    const out: Hit[] = [{ s: p.series[si]!, i }];
    p.series.forEach((s, k) => { if (k !== si) { const j = nearestXIndex(s.points.map((q) => q[0] as number), x0); if (j >= 0) out.push({ s, i: j }); } });
    return out;
  };

  const onMove = (e: React.PointerEvent) => {
    const b = svgRef.current!.getBoundingClientRect();
    const x = e.clientX - b.left;
    const y = e.clientY - b.top;
    setCursor(null);
    if (p.hover === "x") {
      let bi = -1; let bs = 0; let bd = Infinity;
      p.series.forEach((_, si) => { const j = nearestXIndex(px[si]!, x); if (j >= 0) { const d = Math.abs(px[si]![j]! - x); if (d < bd) { bd = d; bi = j; bs = si; } } });
      setHits(bi >= 0 && bd < 40 ? hitsAt(bs, bi) : null);
    } else {
      let best: Hit | null = null; let bd = Infinity;
      p.series.forEach((s, si) => { const j = nearestIndex(px[si]!, py[si]!, x, y); if (j >= 0) { const d = Math.hypot(px[si]![j]! - x, py[si]![j]! - y); if (d < bd) { bd = d; best = { s, i: j }; } } });
      setHits(best && bd < 36 ? [best] : null);
    }
  };

  const activeIdx = Math.max(0, sIndex(p.activeId ?? ""));
  const startCursor = () => ({ si: activeIdx, i: Math.floor(p.series[activeIdx]!.points.length / 2) });
  const onKey = (e: KeyboardEvent) => {
    const cur = cursor ?? startCursor();
    const n = p.series[cur.si]!.points.length;
    const step = e.shiftKey ? 10 : 1;
    let next = cur;
    if (e.key === "ArrowRight") next = { ...cur, i: Math.min(n - 1, cur.i + step) };
    else if (e.key === "ArrowLeft") next = { ...cur, i: Math.max(0, cur.i - step) };
    else if (e.key === "Home") next = { ...cur, i: 0 };
    else if (e.key === "End") next = { ...cur, i: n - 1 };
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      const si = (cur.si + (e.key === "ArrowDown" ? 1 : p.series.length - 1)) % p.series.length;
      next = { si, i: Math.min(cur.i, p.series[si]!.points.length - 1) };
    } else if (e.key === "Escape") { setCursor(null); setHits(null); return; } else return;
    e.preventDefault();
    setCursor(next);
    setHits(hitsAt(next.si, next.i));
  };

  const primary = hits?.[0];
  const pi = primary ? sIndex(primary.s.id) : -1;
  const tip: Tip | null = primary && pi >= 0 ? { x: px[pi]![primary.i]!, y: py[pi]![primary.i]!, ...p.readout(hits!) } : null;

  return (
    <div ref={ref} className="relative min-w-0" style={{ maxWidth: p.maxWidth }}>
      <div
        tabIndex={0} role="group" aria-label={p.ariaLabel} aria-describedby={hintId} onKeyDown={onKey}
        onFocus={() => { if (!cursor) { const c = startCursor(); setCursor(c); setHits(hitsAt(c.si, c.i)); } }}
        onBlur={() => { setCursor(null); setHits(null); }} className="rounded-md"
      >
        <svg ref={svgRef} width={width} height={height} onPointerMove={onMove} onPointerLeave={() => { if (!cursor) setHits(null); }} role="presentation">
          {yt.map((t) => (<g key={`y${t}`}><line x1={m.l} x2={width - m.r} y1={sy(t)} y2={sy(t)} stroke={COLORS.grid} /><text x={m.l - 8} y={sy(t) + 4} textAnchor="end" fontSize="11" fill={COLORS.ink2}>{yf(t)}</text></g>))}
          {xt.map((t) => (<g key={`x${t}`}>{p.aspect && <line x1={sx(t)} x2={sx(t)} y1={m.t} y2={height - m.b} stroke={COLORS.grid} />}<text x={sx(t)} y={height - m.b + 16} textAnchor="middle" fontSize="11" fill={COLORS.ink2}>{xf(t)}</text></g>))}
          <line x1={m.l} x2={width - m.r} y1={height - m.b} y2={height - m.b} stroke={COLORS.axis} />
          <line x1={m.l} x2={m.l} y1={m.t} y2={height - m.b} stroke={COLORS.axis} />
          <text x={(m.l + width - m.r) / 2} y={height - 6} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>{p.xLabel}</text>
          <text transform={`translate(13 ${(m.t + height - m.b) / 2}) rotate(-90)`} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>{p.yLabel}</text>
          {p.diagonal && <line x1={sx(p.xDomain[0])} y1={sy(p.yDomain[0])} x2={sx(p.xDomain[1])} y2={sy(p.yDomain[1])} stroke={COLORS.axis} strokeWidth="1.2" />}
          {p.hLine && (<g><line x1={m.l} x2={width - m.r} y1={sy(p.hLine.y)} y2={sy(p.hLine.y)} stroke={COLORS.axis} strokeWidth="1.2" /><text x={m.l + 6} y={sy(p.hLine.y) + 14} fontSize="10.5" fill={COLORS.ink2}>{p.hLine.label}</text></g>)}
          {p.series.map((s, si) => (
            <g key={s.id}>
              {!s.noLine && <polyline fill="none" stroke={s.color} strokeWidth={(s.width ?? 2) + (s.id === p.activeId ? 0.8 : 0)} strokeDasharray={s.dash} strokeLinejoin="round" strokeLinecap="round" points={px[si]!.map((x, i) => `${x.toFixed(1)},${py[si]![i]!.toFixed(1)}`).join(" ")} />}
              {(s.markers || s.noLine) && px[si]!.map((x, i) => <circle key={i} cx={x} cy={py[si]![i]} r={s.r ?? 4.5} fill={s.color} fillOpacity={s.noLine ? 0.55 : 1} stroke={s.noLine ? "none" : COLORS.surface} strokeWidth="2" />)}
            </g>
          ))}
          {p.marks?.map((mk, i) => (<circle key={i} cx={sx(mk.x)} cy={sy(mk.y)} r={5} fill={mk.color} stroke={COLORS.surface} strokeWidth="2"><title>{mk.label}</title></circle>))}
          {tip && p.hover === "x" && <line x1={tip.x} x2={tip.x} y1={m.t} y2={height - m.b} stroke={COLORS.ink2} strokeWidth="1" />}
          {tip && <circle cx={tip.x} cy={tip.y} r={7} fill="none" stroke={COLORS.ink} strokeWidth="2" />}
        </svg>
      </div>
      <TipBox tip={tip} width={width} />
      <Live tip={tip} />
      <p id={hintId} className="mt-1 text-[11px] text-muted">{p.hint ?? "Hover for values. Keyboard: Tab to focus, Left/Right to step, Shift for bigger steps, Up/Down to switch series, Esc to clear."}</p>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ reliability + histogram
export function ReliabilityChart({ bins, color = COLORS.tuned, lightColor = COLORS.tunedLight, compare }: {
  bins: RelBin[]; color?: string; lightColor?: string; compare?: { bins: RelBin[]; color: string; label: string };
}) {
  const [ref, cw] = useWidth();
  const [active, setActive] = useState<number | null>(null);
  const width = Math.min(cw, 460);
  const m = { l: 50, r: 14, t: 10, b: 42 };
  const side = width - m.l - m.r;
  const height = side + m.t + m.b;
  const sx = scaleLinear([0, 1], [m.l, width - m.r]);
  const sy = scaleLinear([0, 1], [height - m.b, m.t]);
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1];
  const pts = bins.map((b, i) => ({ b, i })).filter((q) => q.b.n > 0 && q.b.meanP !== null && q.b.fracPos !== null);
  const tipFor = (i: number): Tip => {
    const b = bins[i]!; const [lo, hi] = wilson(b.fracPos! * b.n, b.n);
    return { x: sx(b.meanP!), y: sy(b.fracPos!), title: `Score ${b.lo.toFixed(1)} to ${b.hi.toFixed(1)}`, lines: [["windows in bin", String(b.n)], ["mean score", fmt(b.meanP)], ["observed promoters", `${pct(b.fracPos)} [${pct(lo)}, ${pct(hi)}]`], ["gap (observed - score)", fmt(b.fracPos! - b.meanP!, 3)]] };
  };
  const tip = active !== null ? tipFor(active) : null;
  return (
    <div ref={ref} className="relative min-w-0" style={{ maxWidth: 460 }}>
      <svg width={width} height={height} role="presentation">
        {ticks.map((t) => (<g key={t}><line x1={m.l} x2={width - m.r} y1={sy(t)} y2={sy(t)} stroke={COLORS.grid} /><line x1={sx(t)} x2={sx(t)} y1={m.t} y2={height - m.b} stroke={COLORS.grid} /><text x={m.l - 8} y={sy(t) + 4} textAnchor="end" fontSize="11" fill={COLORS.ink2}>{t}</text><text x={sx(t)} y={height - m.b + 16} textAnchor="middle" fontSize="11" fill={COLORS.ink2}>{t}</text></g>))}
        <line x1={m.l} x2={m.l} y1={m.t} y2={height - m.b} stroke={COLORS.axis} /><line x1={m.l} x2={width - m.r} y1={height - m.b} y2={height - m.b} stroke={COLORS.axis} />
        <line x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)} stroke={COLORS.axis} strokeWidth="1.5" />
        <text x={sx(0.52)} y={sy(0.46)} fontSize="10.5" fill={COLORS.ink2} transform={`rotate(-45 ${sx(0.52)} ${sy(0.46)})`}>perfectly calibrated</text>
        <text x={(m.l + width - m.r) / 2} y={height - 6} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>Mean model score p1 in bin</text>
        <text transform={`translate(13 ${(m.t + height - m.b) / 2}) rotate(-90)`} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>Observed fraction of promoters</text>
        {compare && (
          <g aria-hidden="true">
            <polyline fill="none" stroke={compare.color} strokeWidth="1.5" strokeDasharray="6 3" points={compare.bins.filter((b) => b.n > 0 && b.meanP !== null && b.fracPos !== null).map((b) => `${sx(b.meanP!)},${sy(b.fracPos!)}`).join(" ")} />
            {compare.bins.filter((b) => b.n > 0 && b.meanP !== null && b.fracPos !== null).map((b, i) => <rect key={i} x={sx(b.meanP!) - 3.5} y={sy(b.fracPos!) - 3.5} width={7} height={7} fill={compare.color} stroke={COLORS.surface} strokeWidth="1.5" />)}
            <line x1={m.l + 8} x2={m.l + 30} y1={m.t + 10} y2={m.t + 10} stroke={compare.color} strokeWidth="1.5" strokeDasharray="6 3" /><text x={m.l + 36} y={m.t + 14} fontSize="11" fill={COLORS.ink}>{compare.label}</text>
          </g>
        )}
        <polyline fill="none" stroke={color} strokeWidth="2" points={pts.map((q) => `${sx(q.b.meanP!)},${sy(q.b.fracPos!)}`).join(" ")} />
        {pts.map((q) => {
          const [lo, hi] = wilson(q.b.fracPos! * q.b.n, q.b.n);
          return (
            <g key={q.i} tabIndex={0} role="img" aria-label={tipText(tipFor(q.i))} style={{ outline: "none" }} onPointerEnter={() => setActive(q.i)} onPointerLeave={() => setActive(null)} onFocus={() => setActive(q.i)} onBlur={() => setActive(null)}>
              <rect x={sx(q.b.meanP!) - 14} y={m.t} width={28} height={side} fill="transparent" />
              <line x1={sx(q.b.meanP!)} x2={sx(q.b.meanP!)} y1={sy(lo)} y2={sy(hi)} stroke={lightColor} strokeWidth="2" />
              <circle cx={sx(q.b.meanP!)} cy={sy(q.b.fracPos!)} r={active === q.i ? 7 : 5} fill={color} stroke={COLORS.surface} strokeWidth="2" />
              {active === q.i && <circle cx={sx(q.b.meanP!)} cy={sy(q.b.fracPos!)} r={9} fill="none" stroke={COLORS.ink} strokeWidth="1.5" />}
            </g>
          );
        })}
      </svg>
      <TipBox tip={tip} width={width} />
      <Live tip={tip} />
    </div>
  );
}

export function ScoreHistogram({ hist, posColor = COLORS.tuned }: { hist: { edges: number[]; neg: number[]; pos: number[] }; posColor?: string }) {
  const [ref, cw] = useWidth();
  const [active, setActive] = useState<number | null>(null);
  const width = Math.min(cw, 520);
  const m = { l: 50, r: 14, t: 28, b: 42 };
  const height = 300;
  const n = hist.neg.length;
  const maxV = Math.max(1, ...hist.neg, ...hist.pos);
  const base = niceTicks(0, maxV, 5);
  const stepV = base.length > 1 ? base[1]! - base[0]! : maxV;
  const ticks = base[base.length - 1]! < maxV ? [...base, base[base.length - 1]! + stepV] : base; // the top tick must cover the tallest bar
  const sx = scaleLinear([0, 1], [m.l, width - m.r]);
  const sy = scaleLinear([0, ticks[ticks.length - 1]!], [height - m.b, m.t]);
  const bw = (width - m.l - m.r) / n;
  const tip: Tip | null = active === null ? null : { x: m.l + (active + 0.5) * bw, y: m.t + 20, title: `Score ${hist.edges[active]!.toFixed(2)} to ${hist.edges[active + 1]!.toFixed(2)}`, lines: [["true label 1 (promoter)", String(hist.pos[active])], ["true label 0 (not promoter)", String(hist.neg[active])]] };
  return (
    <div ref={ref} className="relative min-w-0" style={{ maxWidth: 520 }}>
      <svg width={width} height={height} role="presentation">
        {ticks.map((t) => (<g key={t}><line x1={m.l} x2={width - m.r} y1={sy(t)} y2={sy(t)} stroke={COLORS.grid} /><text x={m.l - 8} y={sy(t) + 4} textAnchor="end" fontSize="11" fill={COLORS.ink2}>{t}</text></g>))}
        {[0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => <text key={t} x={sx(t)} y={height - m.b + 16} textAnchor="middle" fontSize="11" fill={COLORS.ink2}>{t}</text>)}
        <line x1={m.l} x2={width - m.r} y1={height - m.b} y2={height - m.b} stroke={COLORS.axis} />
        <text x={(m.l + width - m.r) / 2} y={height - 6} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>Model score p1</text>
        <text transform={`translate(13 ${(m.t + height - m.b) / 2}) rotate(-90)`} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>Test windows</text>
        <g aria-hidden="true">
          <rect x={m.l} y={4} width={10} height={10} fill={COLORS.neg} /><text x={m.l + 15} y={13} fontSize="11" fill={COLORS.ink}>label 0 (not promoter)</text>
          <rect x={m.l + 150} y={4} width={10} height={10} fill={posColor} /><text x={m.l + 165} y={13} fontSize="11" fill={COLORS.ink}>label 1 (promoter)</text>
        </g>
        {hist.neg.map((v, i) => (
          <g key={i} tabIndex={0} role="img" aria-label={`Score ${hist.edges[i]!.toFixed(2)} to ${hist.edges[i + 1]!.toFixed(2)}: ${hist.pos[i]} promoters, ${v} non-promoters`} style={{ outline: "none" }}
            onPointerEnter={() => setActive(i)} onPointerLeave={() => setActive(null)} onFocus={() => setActive(i)} onBlur={() => setActive(null)}>
            <rect x={m.l + i * bw} y={m.t} width={bw} height={height - m.b - m.t} fill={active === i ? COLORS.hover : "transparent"} />
            <rect x={m.l + i * bw + 1} y={sy(v)} width={Math.max(1, bw / 2 - 1.5)} height={height - m.b - sy(v)} fill={COLORS.neg} />
            <rect x={m.l + i * bw + bw / 2 + 0.5} y={sy(hist.pos[i]!)} width={Math.max(1, bw / 2 - 1.5)} height={height - m.b - sy(hist.pos[i]!)} fill={posColor} />
          </g>
        ))}
        <line x1={sx(0.5)} x2={sx(0.5)} y1={m.t} y2={height - m.b} stroke={COLORS.ink2} />
        <text x={sx(0.5) + 4} y={m.t + 70} fontSize="10.5" fill={COLORS.ink2}>decision threshold 0.5</text>
      </svg>
      <TipBox tip={tip} width={width} />
      <Live tip={tip} />
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ confusion matrix
export function ConfusionMatrix({ c, name }: { c: { tn: number; fp: number; fn: number; tp: number }; name: string }) {
  const [ref, cw] = useWidth();
  const [active, setActive] = useState<string | null>(null);
  const width = Math.min(cw, 420);
  const m = { l: 62, t: 42, r: 8, b: 8 };
  const cell = (width - m.l - m.r) / 2;
  const cells = [
    { k: "tn", t: 0, p: 0, v: c.tn, row: c.tn + c.fp, name: "true negative (0 called 0)" }, { k: "fp", t: 0, p: 1, v: c.fp, row: c.tn + c.fp, name: "false positive (0 called 1)" },
    { k: "fn", t: 1, p: 0, v: c.fn, row: c.fn + c.tp, name: "false negative (1 called 0)" }, { k: "tp", t: 1, p: 1, v: c.tp, row: c.fn + c.tp, name: "true positive (1 called 1)" }
  ];
  const shade = (r: number) => `rgb(${Math.round(255 - 244 * r)},${Math.round(255 - 117 * r)},${Math.round(255 - 156 * r)})`;
  const cur = cells.find((q) => q.k === active);
  const tip: Tip | null = cur ? { x: m.l + cur.p * cell + cell / 2, y: m.t + cur.t * cell + cell / 2, title: `${name}: ${cur.name}`, lines: [["windows", cur.v.toLocaleString()], ["of true class", pct(cur.v / cur.row)]] } : null;
  return (
    <div ref={ref} className="relative min-w-0" style={{ maxWidth: 420 }}>
      <svg width={width} height={m.t + 2 * cell + m.b} role="presentation">
        <text x={m.l + cell} y={14} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>Predicted class</text>
        {[0, 1].map((j) => <text key={j} x={m.l + j * cell + cell / 2} y={34} textAnchor="middle" fontSize="11.5" fill={COLORS.ink}>{j}</text>)}
        <text transform={`translate(12 ${m.t + cell}) rotate(-90)`} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>True class</text>
        {[0, 1].map((i) => <text key={i} x={m.l - 10} y={m.t + i * cell + cell / 2 + 4} textAnchor="end" fontSize="11.5" fill={COLORS.ink}>{i}</text>)}
        {cells.map((q) => {
          const r = q.v / q.row; const dark = r > 0.62;
          return (
            <g key={q.k} tabIndex={0} role="img" aria-label={`${q.name}: ${q.v} windows, ${pct(r)} of true class ${q.t}`} style={{ outline: "none" }}
              onPointerEnter={() => setActive(q.k)} onPointerLeave={() => setActive(null)} onFocus={() => setActive(q.k)} onBlur={() => setActive(null)}>
              <rect x={m.l + q.p * cell + 1.5} y={m.t + q.t * cell + 1.5} width={cell - 3} height={cell - 3} rx="8" fill={shade(r)} stroke={active === q.k ? COLORS.ink : "none"} strokeWidth="2" />
              <text x={m.l + q.p * cell + cell / 2} y={m.t + q.t * cell + cell / 2 - 2} textAnchor="middle" fontSize="18" fontWeight={q.p === q.t ? 700 : 500} fill={dark ? "#fff" : COLORS.ink}>{q.v.toLocaleString()}</text>
              <text x={m.l + q.p * cell + cell / 2} y={m.t + q.t * cell + cell / 2 + 18} textAnchor="middle" fontSize="12.5" fill={dark ? "#fff" : COLORS.ink}>{pct(r)}</text>
            </g>
          );
        })}
      </svg>
      <TipBox tip={tip} width={width} />
      <Live tip={tip} />
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ seed spread (dot + CI)
export function SeedDots({ runs, mean, sd, zoom, reference }: {
  runs: { name: string; mcc: number; ci: [number, number] }[]; mean: number; sd: number; zoom: boolean; reference?: { value: number; label: string };
}) {
  const [ref, cw] = useWidth();
  const [active, setActive] = useState<number | null>(null);
  const width = Math.min(cw, 560);
  const m = { l: 54, r: 14, t: 12, b: 44 };
  const height = 270;
  const dom: [number, number] = zoom ? [0.64, 0.7] : [0, 0.8];
  const sy = scaleLinear(dom, [height - m.b, m.t]);
  const xs = (i: number) => m.l + ((i + 0.5) * (width - m.l - m.r)) / runs.length;
  const ticks = zoom ? [0.64, 0.65, 0.66, 0.67, 0.68, 0.69, 0.7] : niceTicks(0, 0.8, 4);
  const tip: Tip | null = active === null ? null : { x: xs(active), y: sy(runs[active]!.mcc), title: runs[active]!.name, lines: [["test MCC", fmt(runs[active]!.mcc, 4)], ["95% CI", `[${fmt(runs[active]!.ci[0], 4)}, ${fmt(runs[active]!.ci[1], 4)}]`]] };
  return (
    <div ref={ref} className="relative min-w-0" style={{ maxWidth: 560 }}>
      {zoom && <p className="mb-1 text-xs font-semibold" style={{ color: COLORS.warn }}>Zoomed axis: starts at 0.64, not at zero.</p>}
      <svg width={width} height={height} role="presentation">
        {ticks.map((t) => (<g key={t}><line x1={m.l} x2={width - m.r} y1={sy(t)} y2={sy(t)} stroke={COLORS.grid} /><text x={m.l - 8} y={sy(t) + 4} textAnchor="end" fontSize="11" fill={COLORS.ink2}>{t.toFixed(zoom ? 2 : 1)}</text></g>))}
        <line x1={m.l} x2={m.l} y1={m.t} y2={height - m.b} stroke={COLORS.axis} /><line x1={m.l} x2={width - m.r} y1={height - m.b} y2={height - m.b} stroke={COLORS.axis} />
        <text transform={`translate(13 ${(m.t + height - m.b) / 2}) rotate(-90)`} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>Test MCC (95% CI)</text>
        <rect x={m.l} y={sy(mean + sd)} width={width - m.l - m.r} height={Math.max(1, sy(mean - sd) - sy(mean + sd))} fill={COLORS.tunedPale} opacity="0.85" />
        <line x1={m.l} x2={width - m.r} y1={sy(mean)} y2={sy(mean)} stroke={COLORS.tuned} strokeWidth="1.5" />
        {reference && !zoom && (<g><line x1={m.l} x2={width - m.r} y1={sy(reference.value)} y2={sy(reference.value)} stroke={COLORS.kmer} strokeWidth="1.5" /><text x={width - m.r - 4} y={sy(reference.value) + 15} textAnchor="end" fontSize="10.5" fill={COLORS.ink2}>{reference.label}</text></g>)}
        {runs.map((r, i) => (
          <g key={r.name} tabIndex={0} role="img" aria-label={`${r.name}: MCC ${fmt(r.mcc, 4)}, 95% interval ${fmt(r.ci[0], 4)} to ${fmt(r.ci[1], 4)}`} style={{ outline: "none" }}
            onPointerEnter={() => setActive(i)} onPointerLeave={() => setActive(null)} onFocus={() => setActive(i)} onBlur={() => setActive(null)}>
            <rect x={xs(i) - 30} y={m.t} width={60} height={height - m.b - m.t} fill={active === i ? COLORS.hover : "transparent"} />
            <line x1={xs(i)} x2={xs(i)} y1={sy(Math.min(dom[1], r.ci[1]))} y2={sy(Math.max(dom[0], r.ci[0]))} stroke={COLORS.ink} strokeWidth="1.5" />
            {i % 3 === 0 && <circle cx={xs(i)} cy={sy(r.mcc)} r={6} fill={COLORS.tuned} stroke={COLORS.surface} strokeWidth="2" />}
            {i % 3 === 1 && <rect x={xs(i) - 6} y={sy(r.mcc) - 6} width={12} height={12} fill={COLORS.tuned} stroke={COLORS.surface} strokeWidth="2" />}
            {i % 3 === 2 && <polygon points={`${xs(i)},${sy(r.mcc) - 7} ${xs(i) - 7},${sy(r.mcc) + 6} ${xs(i) + 7},${sy(r.mcc) + 6}`} fill={COLORS.tuned} stroke={COLORS.surface} strokeWidth="2" />}
            <text x={xs(i) + 12} y={sy(r.mcc) + 4} fontSize="11" fill={COLORS.ink}>{fmt(r.mcc, 4)}</text>
            <text x={xs(i)} y={height - m.b + 16} textAnchor="middle" fontSize="11" fill={COLORS.ink2}>{r.name}</text>
          </g>
        ))}
      </svg>
      <TipBox tip={tip} width={width} />
      <Live tip={tip} />
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ seed spread for several recipes
export interface SeedGroup { id: string; label: string; color: string; light: string; runs: { name: string; mcc: number; ci: [number, number] }[]; mean: number; sd: number }
export function SeedGroups({ groups, zoom, reference }: { groups: SeedGroup[]; zoom: boolean; reference?: { value: number; label: string } }) {
  const [ref, cw] = useWidth();
  const [active, setActive] = useState<string | null>(null);
  const width = Math.min(cw, 640);
  const m = { l: 54, r: 14, t: 12, b: 58 };
  const height = 290;
  const dom: [number, number] = zoom ? [0.64, 0.74] : [0, 0.85];
  const sy = scaleLinear(dom, [height - m.b, m.t]);
  const flat = groups.flatMap((g, gi) => g.runs.map((r, i) => ({ g, gi, r, i, key: `${g.id}-${r.name}` })));
  const slots = flat.length + Math.max(0, groups.length - 1) * 0.6;
  const slotW = (width - m.l - m.r) / Math.max(1, slots);
  const xOf = (gi: number, i: number) => {
    const before = groups.slice(0, gi).reduce((a, g) => a + g.runs.length, 0) + gi * 0.6;
    return m.l + (before + i + 0.5) * slotW;
  };
  const ticks = zoom ? [0.64, 0.66, 0.68, 0.7, 0.72, 0.74] : niceTicks(0, 0.8, 4);
  const cur = flat.find((q) => q.key === active);
  const tip: Tip | null = cur ? { x: xOf(cur.gi, cur.i), y: sy(cur.r.mcc), title: `${cur.g.label}, ${cur.r.name}`, lines: [["test MCC", fmt(cur.r.mcc, 4)], ["95% CI", `[${fmt(cur.r.ci[0], 4)}, ${fmt(cur.r.ci[1], 4)}]`], ["recipe mean ± SD", `${fmt(cur.g.mean, 4)} ± ${cur.g.sd.toFixed(4)}`]] } : null;
  return (
    <div ref={ref} className="relative min-w-0" style={{ maxWidth: 640 }}>
      {zoom && <p className="mb-1 text-xs font-semibold" style={{ color: COLORS.warn }}>Zoomed axis: starts at 0.64, not at zero.</p>}
      <svg width={width} height={height} role="presentation">
        {ticks.map((t) => (<g key={t}><line x1={m.l} x2={width - m.r} y1={sy(t)} y2={sy(t)} stroke={COLORS.grid} /><text x={m.l - 8} y={sy(t) + 4} textAnchor="end" fontSize="11" fill={COLORS.ink2}>{t.toFixed(zoom ? 2 : 1)}</text></g>))}
        <line x1={m.l} x2={m.l} y1={m.t} y2={height - m.b} stroke={COLORS.axis} /><line x1={m.l} x2={width - m.r} y1={height - m.b} y2={height - m.b} stroke={COLORS.axis} />
        <text transform={`translate(13 ${(m.t + height - m.b) / 2}) rotate(-90)`} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>Test MCC (95% CI)</text>
        {groups.map((g, gi) => {
          const x0 = xOf(gi, 0) - slotW / 2, x1 = xOf(gi, g.runs.length - 1) + slotW / 2;
          return (
            <g key={g.id}>
              <rect x={x0} y={sy(g.mean + g.sd)} width={x1 - x0} height={Math.max(1, sy(g.mean - g.sd) - sy(g.mean + g.sd))} fill={g.light} opacity="0.55" />
              <line x1={x0} x2={x1} y1={sy(g.mean)} y2={sy(g.mean)} stroke={g.color} strokeWidth="1.8" strokeDasharray="5 3" />
              <text x={(x0 + x1) / 2} y={height - m.b + 34} textAnchor="middle" fontSize="11.5" fontWeight={600} fill={g.color}>{g.label}</text>
            </g>
          );
        })}
        {reference && !zoom && (<g><line x1={m.l} x2={width - m.r} y1={sy(reference.value)} y2={sy(reference.value)} stroke={COLORS.kmer} strokeWidth="1.5" /><text x={width - m.r - 4} y={sy(reference.value) + 15} textAnchor="end" fontSize="10.5" fill={COLORS.ink2}>{reference.label}</text></g>)}
        {flat.map(({ g, gi, r, i, key }) => {
          const cx = xOf(gi, i);
          return (
            <g key={key} tabIndex={0} role="img" aria-label={`${g.label}, ${r.name}: MCC ${fmt(r.mcc, 4)}, 95% interval ${fmt(r.ci[0], 4)} to ${fmt(r.ci[1], 4)}`} style={{ outline: "none" }}
              onPointerEnter={() => setActive(key)} onPointerLeave={() => setActive(null)} onFocus={() => setActive(key)} onBlur={() => setActive(null)}>
              <rect x={cx - slotW / 2} y={m.t} width={slotW} height={height - m.b - m.t} fill={active === key ? COLORS.hover : "transparent"} />
              <line x1={cx} x2={cx} y1={sy(Math.min(dom[1], r.ci[1]))} y2={sy(Math.max(dom[0], r.ci[0]))} stroke={COLORS.ink} strokeWidth="1.5" />
              {i % 3 === 0 && <circle cx={cx} cy={sy(r.mcc)} r={6} fill={g.color} stroke={COLORS.surface} strokeWidth="2" />}
              {i % 3 === 1 && <rect x={cx - 6} y={sy(r.mcc) - 6} width={12} height={12} fill={g.color} stroke={COLORS.surface} strokeWidth="2" />}
              {i % 3 === 2 && <polygon points={`${cx},${sy(r.mcc) - 7} ${cx - 7},${sy(r.mcc) + 6} ${cx + 7},${sy(r.mcc) + 6}`} fill={g.color} stroke={COLORS.surface} strokeWidth="2" />}
              <text x={cx} y={height - m.b + 16} textAnchor="middle" fontSize="10.5" fill={COLORS.ink2}>{r.name}</text>
              {!zoom && <text x={cx} y={sy(Math.min(dom[1], r.ci[1])) - 6} textAnchor="middle" fontSize="10.5" fill={COLORS.ink}>{fmt(r.mcc, 3)}</text>}
            </g>
          );
        })}
      </svg>
      <TipBox tip={tip} width={width} />
      <Live tip={tip} />
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ change in MCC with CIs (negative results)
export interface DeltaRow { key: string; label: string; delta: number; ci: [number, number]; color: string; detail: [string, string][] }
export function DeltaBars({ rows, ariaLabel, xLabel }: { rows: DeltaRow[]; ariaLabel: string; xLabel: string }) {
  const [ref, width] = useWidth();
  const [active, setActive] = useState<number | null>(null);
  const narrow = width < 560;
  const left = Math.min(Math.round(width * 0.46), narrow ? 150 : 250);
  const rowH = 28, top = 8, bottom = 40, right = 14;
  const lo = Math.min(-0.05, ...rows.map((r) => r.ci[0])) - 0.02, hi = Math.max(0.05, ...rows.map((r) => r.ci[1])) + 0.1; // room right of zero for the value labels
  const x = scaleLinear([lo, hi], [left, width - right]);
  const ticks = niceTicks(lo, hi, narrow ? 4 : 6);
  const h = top + rows.length * rowH + bottom;
  const cur = active === null ? null : rows[active]!;
  const tip: Tip | null = cur ? { x: x(cur.delta), y: top + active! * rowH + rowH / 2, title: cur.label, lines: [["change in MCC", `${cur.delta >= 0 ? "+" : ""}${fmt(cur.delta, 3)} [${fmt(cur.ci[0], 3)}, ${fmt(cur.ci[1], 3)}]`], ...cur.detail] } : null;
  return (
    <div ref={ref} className="relative min-w-0" role="group" aria-label={ariaLabel}>
      <svg width={width} height={h} role="presentation">
        {ticks.map((t) => (<g key={t}><line x1={x(t)} x2={x(t)} y1={top} y2={top + rows.length * rowH} stroke={COLORS.grid} /><text x={x(t)} y={top + rows.length * rowH + 16} textAnchor="middle" fontSize="11" fill={COLORS.ink2}>{t.toFixed(1)}</text></g>))}
        <text x={(left + width - right) / 2} y={h - 6} textAnchor="middle" fontSize="11" fill={COLORS.ink2}>{xLabel}</text>
        {rows.map((r, i) => {
          const cy = top + i * rowH + rowH / 2;
          return (
            <g key={r.key} tabIndex={0} role="img" aria-label={`${r.label}: change in MCC ${fmt(r.delta, 3)}, 95% interval ${fmt(r.ci[0], 3)} to ${fmt(r.ci[1], 3)}`} style={{ outline: "none" }}
              onPointerEnter={() => setActive(i)} onPointerLeave={() => setActive(null)} onFocus={() => setActive(i)} onBlur={() => setActive(null)}>
              <rect x={0} y={top + i * rowH} width={width} height={rowH} fill={active === i ? COLORS.hover : "transparent"} />
              <text x={left - 8} y={cy + 4} textAnchor="end" fontSize="11.5" fill={COLORS.ink}>{r.label}</text>
              <rect x={Math.min(x(0), x(r.delta))} y={cy - 7} width={Math.abs(x(r.delta) - x(0))} height={14} fill={r.color} />
              <g stroke={COLORS.ink} strokeWidth="1.4"><line x1={x(r.ci[0])} x2={x(r.ci[1])} y1={cy} y2={cy} /><line x1={x(r.ci[0])} x2={x(r.ci[0])} y1={cy - 5} y2={cy + 5} /><line x1={x(r.ci[1])} x2={x(r.ci[1])} y1={cy - 5} y2={cy + 5} /></g>
              <text x={x(Math.max(0, r.ci[1])) + 8} y={cy + 4} textAnchor="start" fontSize="11" fontWeight={600} fill={COLORS.ink}>{`${r.delta >= 0 ? "+" : ""}${fmt(r.delta, 3)}`}</text>
            </g>
          );
        })}
        <line x1={x(0)} x2={x(0)} y1={top} y2={top + rows.length * rowH} stroke={COLORS.ink} />
      </svg>
      <TipBox tip={tip} width={width} />
      <Live tip={tip} />
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ pre-filter trade-off (change in MCC vs windows kept)
export interface KeepPoint { x: number; y: number; ci: [number, number]; op: boolean; saved: number; detail: [string, string][] }
export function KeepTradeoff({ points, margin, ariaLabel }: { points: KeepPoint[]; margin: number; ariaLabel: string }) {
  const [ref, cw] = useWidth();
  const [active, setActive] = useState<number | null>(null);
  const width = Math.min(cw, 560);
  const m = { l: 56, r: 14, t: 12, b: 44 };
  const height = 300;
  const lo = Math.min(-0.1, ...points.map((p) => p.ci[0])) - 0.02, hi = 0.04;
  const sx = scaleLinear([0, 100], [m.l, width - m.r]);
  const sy = scaleLinear([lo, hi], [height - m.b, m.t]);
  const yt = niceTicks(lo, hi, 6);
  const cur = active === null ? null : points[active]!;
  const tip: Tip | null = cur ? { x: sx(cur.x), y: sy(cur.y), title: `${cur.x}% of windows passed to the model`, lines: [["change in MCC", `${cur.y >= 0 ? "+" : ""}${fmt(cur.y, 4)} [${fmt(cur.ci[0], 4)}, ${fmt(cur.ci[1], 4)}]`], ["model work saved", pct(cur.saved, 1)], ...cur.detail] } : null;
  return (
    <div ref={ref} className="relative min-w-0" style={{ maxWidth: 560 }} role="group" aria-label={ariaLabel}>
      <svg width={width} height={height} role="presentation">
        {yt.map((t) => (<g key={t}><line x1={m.l} x2={width - m.r} y1={sy(t)} y2={sy(t)} stroke={COLORS.grid} /><text x={m.l - 8} y={sy(t) + 4} textAnchor="end" fontSize="11" fill={COLORS.ink2}>{t.toFixed(2)}</text></g>))}
        {[0, 20, 40, 60, 80, 100].map((t) => <text key={t} x={sx(t)} y={height - m.b + 16} textAnchor="middle" fontSize="11" fill={COLORS.ink2}>{t}</text>)}
        <line x1={m.l} x2={m.l} y1={m.t} y2={height - m.b} stroke={COLORS.axis} /><line x1={m.l} x2={width - m.r} y1={height - m.b} y2={height - m.b} stroke={COLORS.axis} />
        <line x1={m.l} x2={width - m.r} y1={sy(0)} y2={sy(0)} stroke={COLORS.ink} />
        <line x1={m.l} x2={width - m.r} y1={sy(margin)} y2={sy(margin)} stroke={COLORS.warn} strokeDasharray="5 3" />
        <text x={width - m.r - 4} y={sy(margin) + 14} textAnchor="end" fontSize="10.5" fill={COLORS.warn}>{`pre-registered limit ${margin.toFixed(2)}`}</text>
        <text x={(m.l + width - m.r) / 2} y={height - 6} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>Windows passed to the model (%)</text>
        <text transform={`translate(13 ${(m.t + height - m.b) / 2}) rotate(-90)`} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>Change in MCC vs scoring all (95% CI)</text>
        {points.map((p, i) => (
          <g key={p.x} tabIndex={0} role="img" aria-label={`${p.x}% passed: change in MCC ${fmt(p.y, 4)}, interval ${fmt(p.ci[0], 4)} to ${fmt(p.ci[1], 4)}, saves ${pct(p.saved, 0)} of the model's work`} style={{ outline: "none" }}
            onPointerEnter={() => setActive(i)} onPointerLeave={() => setActive(null)} onFocus={() => setActive(i)} onBlur={() => setActive(null)}>
            <rect x={sx(p.x) - 12} y={m.t} width={24} height={height - m.b - m.t} fill={active === i ? COLORS.hover : "transparent"} />
            <line x1={sx(p.x)} x2={sx(p.x)} y1={sy(p.ci[0])} y2={sy(p.ci[1])} stroke={COLORS.ink} strokeWidth="1.4" />
            <line x1={sx(p.x) - 4} x2={sx(p.x) + 4} y1={sy(p.ci[0])} y2={sy(p.ci[0])} stroke={COLORS.ink} strokeWidth="1.4" /><line x1={sx(p.x) - 4} x2={sx(p.x) + 4} y1={sy(p.ci[1])} y2={sy(p.ci[1])} stroke={COLORS.ink} strokeWidth="1.4" />
            <circle cx={sx(p.x)} cy={sy(p.y)} r={p.op ? 7 : 5.5} fill={p.op ? COLORS.v1 : COLORS.v1Light} stroke={COLORS.surface} strokeWidth="2" />
          </g>
        ))}
      </svg>
      <TipBox tip={tip} width={width} />
      <Live tip={tip} />
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ tokens (what changed)
export function TokenStrip({ pieces, color, pale, label }: { pieces: string[]; color: string; pale: string; label: string }) {
  return (
    <ol aria-label={label} className="flex flex-wrap gap-1" style={{ listStyle: "none", padding: 0, margin: 0 }}>
      {pieces.map((p, i) => (
        <li key={i} className="min-w-[2.2rem] rounded border px-1.5 py-0.5 text-center font-mono text-[12px]" style={{ borderColor: color, background: pale }}>{p}</li>
      ))}
    </ol>
  );
}

export function TokenHist({ raw, spaced, rawColor, spacedColor }: { raw: [number, number][]; spaced: [number, number][]; rawColor: string; spacedColor: string }) {
  const [ref, cw] = useWidth();
  const [active, setActive] = useState<string | null>(null);
  const width = Math.min(cw, 560);
  const m = { l: 64, r: 14, t: 14, b: 44 };
  const height = 250;
  const all = [...raw, ...spaced];
  const xmin = Math.min(...all.map((p) => p[0]), 60) - 2, xmax = Math.max(...all.map((p) => p[0]), 100) + 4;
  const rawMax = Math.max(1, ...raw.map((p) => p[1]));
  const ymax = Math.ceil((rawMax * 1.3) / 500) * 500;
  const sx = scaleLinear([xmin, xmax], [m.l, width - m.r]);
  const sy = scaleLinear([0, ymax], [height - m.b, m.t]);
  const bw = Math.max(3, (width - m.l - m.r) / (xmax - xmin) - 1);
  const items = [...raw.map((p) => ({ k: `r${p[0]}`, n: p[0], c: p[1], col: rawColor, who: "raw" })), ...spaced.map((p) => ({ k: `s${p[0]}`, n: p[0], c: p[1], col: spacedColor, who: "spaced" }))];
  const cur = items.find((q) => q.k === active);
  const tip: Tip | null = cur ? { x: sx(cur.n), y: Math.max(m.t + 10, sy(Math.min(cur.c, ymax))), title: `${cur.who} prompt, ${cur.n} tokens`, lines: [["windows", cur.c.toLocaleString()]] } : null;
  return (
    <div ref={ref} className="relative min-w-0" style={{ maxWidth: 560 }}>
      <svg width={width} height={height} role="presentation">
        {niceTicks(0, ymax, 4).map((t) => (<g key={t}><line x1={m.l} x2={width - m.r} y1={sy(t)} y2={sy(t)} stroke={COLORS.grid} /><text x={m.l - 8} y={sy(t) + 4} textAnchor="end" fontSize="11" fill={COLORS.ink2}>{t}</text></g>))}
        {[60, 70, 80, 90, 100, 110, 120].filter((t) => t >= xmin && t <= xmax).map((t) => <text key={t} x={sx(t)} y={height - m.b + 16} textAnchor="middle" fontSize="11" fill={COLORS.ink2}>{t}</text>)}
        <line x1={m.l} x2={width - m.r} y1={height - m.b} y2={height - m.b} stroke={COLORS.axis} />
        <text x={(m.l + width - m.r) / 2} y={height - 6} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>Prompt length in tokens (every dev window)</text>
        <text transform={`translate(13 ${(m.t + height - m.b) / 2}) rotate(-90)`} textAnchor="middle" fontSize="11.5" fill={COLORS.ink2}>Windows</text>
        {items.map((q) => (
          <g key={q.k} tabIndex={0} role="img" aria-label={`${q.who} prompt, ${q.n} tokens: ${q.c} windows`} style={{ outline: "none" }} onPointerEnter={() => setActive(q.k)} onPointerLeave={() => setActive(null)} onFocus={() => setActive(q.k)} onBlur={() => setActive(null)}>
            <rect x={sx(q.n) - bw / 2} y={sy(Math.min(q.c, ymax))} width={bw} height={Math.max(1, height - m.b - sy(Math.min(q.c, ymax)))} fill={q.col} stroke={active === q.k ? COLORS.ink : "none"} />
          </g>
        ))}
        {spaced.some((p) => p[1] > ymax) && <text x={sx(spaced[0]![0]) - 8} y={m.t + 14} textAnchor="end" fontSize="10.5" fill={COLORS.ink2}>{`all ${spaced.reduce((a, p) => a + p[1], 0).toLocaleString()} windows (bar cut off)`}</text>}
      </svg>
      <TipBox tip={tip} width={width} />
      <Live tip={tip} />
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ grouped bars (where it fails)
export function SliceBars({ rows, overall, title, ariaLabel }: { rows: Failure[]; overall: number; title: string; ariaLabel: string }) {
  const [ref, width] = useWidth();
  const [active, setActive] = useState<number | null>(null);
  const m = { l: 46, r: 10, t: 12, b: 64 };
  const height = 300;
  const hasV2 = rows.some((r) => r.v2);
  const all = rows.flatMap((r) => [r.tuned, r.kmer, ...(r.v2 ? [r.v2] : [])]);
  const lo = Math.min(0, ...all.map((s) => s.ci?.[0] ?? s.mcc ?? 0)) - 0.02;
  const hi = Math.max(0.9, ...all.map((s) => s.ci?.[1] ?? s.mcc ?? 0)) + 0.02;
  const sy = scaleLinear([lo, hi], [height - m.b, m.t]);
  const slot = (width - m.l - m.r) / rows.length;
  const per = hasV2 ? 3 : 2;
  const bw = Math.max(7, Math.min(26, slot / per - 4));
  const ticks = niceTicks(Math.max(0, lo), hi, 5);
  const bar = (s: Failure["tuned"], cx: number, color: string, key: string) => {
    if (s.mcc === null) return <text key={key} x={cx} y={sy(0) - 4} textAnchor="middle" fontSize="10" fill={COLORS.ink2}>n/a</text>;
    const y0 = sy(0), y1 = sy(s.mcc);
    return (
      <g key={key}>
        <rect x={cx - bw / 2} y={Math.min(y0, y1)} width={bw} height={Math.abs(y1 - y0)} fill={color} />
        {s.ci && <g stroke={COLORS.ink} strokeWidth="1.3"><line x1={cx} x2={cx} y1={sy(s.ci[0])} y2={sy(s.ci[1])} /><line x1={cx - 4} x2={cx + 4} y1={sy(s.ci[0])} y2={sy(s.ci[0])} /><line x1={cx - 4} x2={cx + 4} y1={sy(s.ci[1])} y2={sy(s.ci[1])} /></g>}
      </g>
    );
  };
  const r = active === null ? null : rows[active]!;
  const line = (s: Failure["tuned"]): string => (s.mcc === null ? "undefined (one class)" : `${fmt(s.mcc)}${s.ci ? ` [${fmt(s.ci[0])}, ${fmt(s.ci[1])}]` : ""}`);
  const tip: Tip | null = r ? { x: m.l + (active! + 0.5) * slot, y: m.t + 40, title: `${r.label} (n = ${r.n.toLocaleString()})`, lines: [...(r.v2 ? [["v2 spaced MCC", line(r.v2)] as [string, string]] : []), ["v1 raw MCC", line(r.tuned)], ["1-6-mer LR MCC", line(r.kmer)], ["true promoters in slice", pct(r.positiveRate, 0)]] } : null;
  return (
    <div ref={ref} className="relative min-w-0" role="group" aria-label={ariaLabel}>
      <h3 className="mb-1 text-sm font-semibold">{title}</h3>
      <svg width={width} height={height} role="presentation">
        {ticks.map((t) => (<g key={t}><line x1={m.l} x2={width - m.r} y1={sy(t)} y2={sy(t)} stroke={COLORS.grid} /><text x={m.l - 6} y={sy(t) + 4} textAnchor="end" fontSize="11" fill={COLORS.ink2}>{t.toFixed(1)}</text></g>))}
        <line x1={m.l} x2={width - m.r} y1={sy(0)} y2={sy(0)} stroke={COLORS.axis} />
        <line x1={m.l} x2={width - m.r} y1={sy(overall)} y2={sy(overall)} stroke={hasV2 ? COLORS.tuned : COLORS.v1} strokeWidth="1.2"><title>{`overall test MCC ${fmt(overall)}`}</title></line>
        <text transform={`translate(11 ${(m.t + height - m.b) / 2}) rotate(-90)`} textAnchor="middle" fontSize="11" fill={COLORS.ink2}>MCC (95% CI)</text>
        {rows.map((row, i) => {
          const cx = m.l + (i + 0.5) * slot;
          return (
            <g key={row.key} tabIndex={0} role="img" aria-label={`${row.label}, n ${row.n}: ${row.v2 ? `v2 spaced MCC ${line(row.v2)}; v1 raw` : "tuned"} MCC ${line(row.tuned)}; k-mer baseline MCC ${line(row.kmer)}`} style={{ outline: "none" }}
              onPointerEnter={() => setActive(i)} onPointerLeave={() => setActive(null)} onFocus={() => setActive(i)} onBlur={() => setActive(null)}>
              <rect x={cx - slot / 2} y={m.t} width={slot} height={height - m.b - m.t} fill={active === i ? COLORS.hover : "transparent"} />
              {row.v2 ? (
                <>
                  {bar(row.v2, cx - bw - 1, COLORS.tuned, "v")}
                  {bar(row.tuned, cx, COLORS.v1, "t")}
                  {bar(row.kmer, cx + bw + 1, COLORS.kmer, "k")}
                  {row.v2.mcc !== null && <text x={cx - bw - 1} y={sy(row.v2.ci?.[1] ?? row.v2.mcc) - 5} textAnchor="middle" fontSize="10.5" fill={COLORS.ink}>{fmt(row.v2.mcc, 2)}</text>}
                </>
              ) : (
                <>
                  {bar(row.tuned, cx - bw / 2 - 1, COLORS.v1, "t")}
                  {bar(row.kmer, cx + bw / 2 + 1, COLORS.kmer, "k")}
                  {row.tuned.mcc !== null && <text x={cx - bw / 2 - 1} y={sy(row.tuned.ci?.[1] ?? row.tuned.mcc) - 5} textAnchor="middle" fontSize="10.5" fill={COLORS.ink}>{fmt(row.tuned.mcc, 2)}</text>}
                </>
              )}
              <text x={cx} y={height - m.b + 14} textAnchor="middle" fontSize="10.5" fill={COLORS.ink}>{row.label}</text>
              <text x={cx} y={height - m.b + 28} textAnchor="middle" fontSize="10" fill={COLORS.ink2}>n = {row.n.toLocaleString()}</text>
              <text x={cx} y={height - m.b + 41} textAnchor="middle" fontSize="10" fill={COLORS.ink2}>{row.positiveRate === null ? "" : `${pct(row.positiveRate, 0)} pos.`}</text>
            </g>
          );
        })}
      </svg>
      <TipBox tip={tip} width={width} />
      <Live tip={tip} />
    </div>
  );
}
