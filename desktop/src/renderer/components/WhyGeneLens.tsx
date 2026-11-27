// "Why GeneLens": a compact, honest scorecard of how well the model is tailored to its one task, in three stages:
// general-purpose model with the same prompt -> fine-tuned on raw input (v1) -> fine-tuned on spaced input (v2), plus the best classical
// baseline and the published band. Every number comes from the bundled benchmarks.json (via scorecardFacts); nothing is typed in here.
// Not a frontier-chat comparison: the zero-shot row is a general-purpose language model given the same prompt, and frontier chat models were not tested.
import { useEffect, useState } from "react";
import { Cpu } from "lucide-react";
import { parseBench, type Bench } from "./benchSchema";
import { scorecardFacts } from "./benchFacts";
import { fmt } from "./chartMath";
import { COLORS } from "./charts";
import { Card, cx } from "./ui";

const sgn = (x: number) => `${x >= 0 ? "+" : ""}${x.toFixed(3)}`;
const SCALE_MAX = 0.8; // bars start at 0 and the scale ends at 0.8 MCC

export function WhyGeneLens({ data, className }: { data: Bench; className?: string }) {
  const f = scorecardFacts(data);
  if (!f) return null;
  const seeds = (a: number[] | null) => (a && a.length > 1 ? `mean of ${a.length} seeds: ${a.map((m) => fmt(m, 3)).join(" / ")}` : "Qwen3-4B-Base + LoRA");
  const rows = [
    { key: "zeroshot", label: "A general-purpose language model, same prompt", sub: "Qwen3-4B-Base, zero-shot", value: f.zeroShotMcc, color: COLORS.zeroshot, bold: false },
    { key: "v1", label: "Fine-tuned, raw input (v1)", sub: seeds(f.v1Seeds), value: f.v1Mcc, color: COLORS.v1, bold: f.v2Mcc === null },
    ...(f.v2Mcc !== null ? [{ key: "v2", label: "Fine-tuned, spaced input (v2)", sub: seeds(f.v2Seeds), value: f.v2Mcc, color: COLORS.tuned, bold: true }] : []),
    { key: "kmer", label: "Best classical baseline", sub: "1-6-mer logistic regression", value: f.kmerMcc, color: COLORS.kmer, bold: false }
  ];
  const lit = f.literature;
  const head = f.v2Mcc ?? f.v1Mcc;
  return (
    <section aria-labelledby="why-genelens-title" className={cx("min-w-0", className)}>
      <Card className="p-4 min-[1100px]:p-5">
        <h2 id="why-genelens-title" className="text-base font-semibold">Why GeneLens: a specialist, not a general chatbot</h2>
        <p className="mt-1 text-sm leading-relaxed text-muted">
          One fine-tuned model that does one job, scoring 70 bp human DNA windows as core-promoter-like or not, directly and entirely on this computer.
          It is not a competitor to general-purpose language models: it is a small, tailored tool for someone exploring genomics.
        </p>

        <figure className="m-0 mt-3" aria-label="Test MCC on the same 5,920 held-out windows">
          <figcaption className="text-xs font-medium text-muted">Test MCC on the same task and the same test windows (higher is better, bars start at 0)</figcaption>
          <ul className="mt-2 space-y-2.5">
            {rows.map((r) => (
              <li key={r.key} className="grid grid-cols-[minmax(0,42%)_minmax(0,1fr)_3rem] items-center gap-x-3">
                <div className="min-w-0 leading-tight">
                  <div className={cx("text-[13px]", r.bold && "font-semibold")}>{r.label}</div>
                  <div className="text-[11.5px] text-muted">{r.sub}</div>
                </div>
                <div role="img" aria-label={`${r.label}: test MCC ${fmt(r.value)}`} className="relative h-3 overflow-hidden rounded-full bg-mint-100">
                  {lit && <div aria-hidden className="absolute inset-y-0 bg-mint-300/80" style={{ left: `${(lit.low / SCALE_MAX) * 100}%`, width: `${((lit.high - lit.low) / SCALE_MAX) * 100}%` }} />}
                  <div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${Math.max(0, Math.min(1, r.value / SCALE_MAX)) * 100}%`, background: r.color }} />
                </div>
                <div className={cx("text-right font-mono text-sm", r.bold && "font-bold")}>{fmt(r.value)}</div>
              </li>
            ))}
          </ul>
          {lit && <p className="mt-1.5 text-[11.5px] text-muted">Shaded stripe: published specialist DNA models score about {fmt(lit.low, 2)} to {fmt(lit.high, 2)} MCC on this task (literature, not measured here).</p>}
        </figure>

        <ul className="mt-3 grid gap-x-6 gap-y-1.5 text-sm leading-snug min-[900px]:grid-cols-2">
          {f.deltaVsKmer && <li><b className="font-semibold">{sgn(f.deltaVsKmer.value)} MCC</b> over the best classical baseline ({f.deltaVsKmer.vs}), 95% CI {sgn(f.deltaVsKmer.ci[0])} to {sgn(f.deltaVsKmer.ci[1])}{f.deltaVsKmer.model === "v2" ? " (v2, mean of seeds)" : ""}.</li>}
          {f.deltaV2V1 && f.v2Mcc !== null && <li><b className="font-semibold">{sgn(f.deltaV2V1.value)} MCC</b> from spaced over raw input (paired, pooled over seeds), 95% CI {sgn(f.deltaV2V1.ci[0])} to {sgn(f.deltaV2V1.ci[1])}.</li>}
          {lit && <li>The {f.v2Mcc !== null ? "v2" : "model"} sits at the upper end of the published specialist band ({fmt(lit.low, 2)} to {fmt(lit.high, 2)}), <b className="font-semibold">not clearly above it</b>.</li>}
          <li className="flex items-start gap-1.5"><Cpu size={15} aria-hidden className="mt-0.5 shrink-0 text-emerald-ink" /><span>Runs <b className="font-semibold">100% on this computer</b>: no network, no cloud, no telemetry.</span></li>
          <li>Fine-tuning moved the same model from {fmt(f.zeroShotMcc)} to {fmt(f.v1Mcc)} MCC with raw input{f.v2Mcc !== null ? ` and to ${fmt(f.v2Mcc)} with spaced input` : ""} (mean of seeds; headline {fmt(head)}).</li>
        </ul>

        <div className="mt-3 space-y-1 rounded-xl bg-mint-50 px-3 py-2 text-[12.5px] leading-snug text-[#2c4139]">
          <p>Caveat: {f.control.line}</p>
          <p>Caveat: in-distribution benchmark{f.shareFraction !== null ? ` (about ${Math.round(f.shareFraction * 100)}% of test windows share an exact 24-mer with a training window)` : ""}, so it is not evidence of generalisation to new loci or species.</p>
          {f.v2Mcc !== null && (
            <p>
              Caveat: v2 needs the spaced prompt{f.speed ? `, takes about ${f.speed.ratio.toFixed(1)}x the time per window (measured ${f.speed.low.toFixed(2)}x to ${f.speed.high.toFixed(2)}x)` : ""}
              {f.trim60 ? `, and loses more on input that is not 70 bp (60 bp trimmed: MCC ${fmt(f.trim60.v2)} vs ${fmt(f.trim60.v1)} for v1)` : ""}.
            </p>
          )}
          <p>Caveat: the score is an uncalibrated model preference, not a probability.</p>
          <p>Frontier chat models were not tested; the first row is a general-purpose language model given the same prompt. Research use only.</p>
        </div>
      </Card>
    </section>
  );
}

/** Loads the bundled benchmarks itself (for the Analyze empty state); renders nothing when they are absent or invalid. */
export function WhyGeneLensLoader({ className }: { className?: string }) {
  const [data, setData] = useState<Bench | null>(null);
  useEffect(() => {
    let live = true;
    void window.genelens.benchmarks().then((raw) => {
      const r = raw ? parseBench(raw) : null;
      if (live && r && r.ok && r.data.measured) setData(r.data);
    }).catch(() => undefined);
    return () => { live = false; };
  }, []);
  return data ? <WhyGeneLens data={data} className={className} /> : null;
}
