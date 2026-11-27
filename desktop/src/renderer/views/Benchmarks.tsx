import { useEffect, useMemo, useState } from "react";
import { Card, RESEARCH_NOTICE, Stat } from "../components/ui";
import { parseBench, type Bench, type Recipe } from "../components/benchSchema";
import { WhyGeneLens } from "../components/WhyGeneLens";
import {
  COLORS, ChartFrame, ChipGroup, ConfusionMatrix, DataTable, DeltaBars, HBarCI, KeepTradeoff, Legend, LineChart, ReliabilityChart, ScoreHistogram, SeedDots, SeedGroups, SliceBars,
  TokenHist, TokenStrip, fmt, mccFromConfusion, pct, precisionAtRecall, systemColor, tprAtFpr, type BarRow, type DeltaRow, type Hit, type KeepPoint, type LegendItem, type SeedGroup, type Series
} from "../components/charts";

const sgn = (x: number, d = 3) => `${x >= 0 ? "+" : ""}${x.toFixed(d)}`;
const ci3 = (c: readonly [number, number], d = 3) => `[${sgn(c[0], d)}, ${sgn(c[1], d)}]`;
const gb = (bytes: number) => `${(bytes / 1e9).toFixed(2)} GB`;

const SHORT: Record<string, string> = {
  majority: "Majority class", gc: "GC-content LR", kmer: "1-6-mer LR", zeroshot: "Qwen3-4B zero-shot", tuned: "v1 raw, seed 3407", tuned_s1: "v1 raw, seed 1", tuned_s2: "v1 raw, seed 2",
  tuned_v2: "v2 spaced, seed 3407", tuned_v2_s1: "v2 spaced, seed 1", tuned_v2_s2: "v2 spaced, seed 2", tuned_raw_a100: "v1 on A100 (control)"
};
const CHIP: Record<string, string> = {
  tuned_v2: "v2 spaced", tuned: "v1 raw", gguf_Q5_K_M: "v1 shipped GGUF Q5_K_M", kmer: "1-6-mer LR", gc: "GC-content LR", zeroshot: "Zero-shot", tuned_raw_a100: "v1 on A100 (control)"
};

export function Benchmarks() {
  const [raw, setRaw] = useState<unknown>(undefined);
  useEffect(() => { void window.genelens.benchmarks().then((d) => setRaw(d)); }, []);
  const parsed = useMemo(() => (raw ? parseBench(raw) : null), [raw]);

  if (raw === undefined) return <p className="p-8 text-muted">Loading...</p>;
  if (!raw || !(raw as { measured?: boolean }).measured) {
    return (
      <div className="px-8 py-6">
        <h1 className="text-xl font-semibold">Benchmarks</h1>
        <Card className="mt-4 p-6 text-sm text-muted">
          This build contains no measured benchmark results, so none are shown. Results appear here only when a measured report from the training pipeline is bundled with the app: nothing is estimated or placeholder.
        </Card>
      </div>
    );
  }
  if (parsed && !parsed.ok) {
    return (
      <div className="px-8 py-6">
        <h1 className="text-xl font-semibold">Benchmarks</h1>
        <div role="alert"><Card className="mt-4 p-6 text-sm text-ink">
          The bundled benchmark file did not pass validation, so no charts are drawn rather than risk showing wrong numbers. <span className="font-mono text-xs text-muted">{parsed.error}</span>
        </Card></div>
      </div>
    );
  }
  return <Dashboard data={(parsed as { ok: true; data: Bench }).data} />;
}

/** Exported for the render tests (real benchmarks.json and null-laden synthetic bundles). */
export function Dashboard({ data }: { data: Bench }) {
  const S = data.systems;
  const M = data.models;
  const v1 = M?.recipes.find((r) => r.id === "v1");
  const v2 = M?.recipes.find((r) => r.id === "v2");
  const tuned = S?.find((s) => s.id === "tuned");
  const gguf = S?.find((s) => s.id === "gguf_Q5_K_M");
  const cal1 = data.calibration;
  return (
    <div className="h-full space-y-5 overflow-y-auto px-8 py-6">
      <div>
        <h1 className="text-xl font-semibold">Benchmarks (measured)</h1>
        <p className="mt-1 text-sm text-muted">{data.protocol} Source: {data.source}. {data.generatedAt && `Generated ${data.generatedAt}.`}</p>
      </div>

      <WhyGeneLens data={data} />

      {M && v1 && v2 ? (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-3 2xl:grid-cols-6" role="list" aria-label="Headline measured results">
          <div role="listitem"><Stat label="v2 spaced input, test MCC" value={fmt(v2.mccMean)} hint={`mean of ${v2.runs.length} seeds, SD ${v2.mccSd.toFixed(4)}`} /></div>
          <div role="listitem"><Stat label="v1 raw input, test MCC" value={fmt(v1.mccMean)} hint={`mean of ${v1.runs.length} seeds, SD ${v1.mccSd.toFixed(4)}`} /></div>
          <div role="listitem"><Stat label="v2 minus v1 (paired)" value={`${sgn(M.paired.pooled.delta)} MCC`} hint={`95% CI ${ci3(M.paired.pooled.ci)}`} /></div>
          <div role="listitem"><Stat label="v2 vs 1-6-mer LR" value={`${sgn(M.paired.vsKmer.meanOfSeeds.delta)} MCC`} hint={`95% CI ${ci3(M.paired.vsKmer.meanOfSeeds.ci)}`} /></div>
          <div role="listitem"><Stat label="Hardware control" value={M.control.status === "pending" ? "pending" : `${sgn(M.control.recipeEffectOnMatchedHardware?.delta ?? 0)} MCC`} hint={M.control.status === "pending" ? "v1 recipe on an A100 not scored yet" : "v2 minus v1 recipe, both on an A100"} /></div>
          <div role="listitem"><Stat label="Time per window" value={M.speed ? `${M.speed.ratio.toFixed(2)}x` : "not measured"} hint={M.speed ? `v2 vs v1 on CPU, range ${M.speed.low.toFixed(2)}x to ${M.speed.high.toFixed(2)}x` : "v2 prompts are longer"} /></div>
        </div>
      ) : (
        tuned && data.paired && cal1 && data.seeds && (
          <div className="grid grid-cols-2 gap-3 md:grid-cols-3 2xl:grid-cols-5" role="list" aria-label="Headline measured results">
            <div role="listitem"><Stat label="Test MCC" value={fmt(tuned.mcc)} hint={`95% CI [${fmt(tuned.mccCi[0])}, ${fmt(tuned.mccCi[1])}]`} /></div>
            <div role="listitem"><Stat label="AUROC" value={fmt(tuned.auroc)} hint={tuned.aurocCi ? `[${fmt(tuned.aurocCi[0])}, ${fmt(tuned.aurocCi[1])}]` : undefined} /></div>
            <div role="listitem"><Stat label="vs 1-6-mer LR" value={`${sgn(data.paired.mccDelta)} MCC`} hint={`[${sgn(data.paired.ci[0])}, ${sgn(data.paired.ci[1])}]`} /></div>
            <div role="listitem"><Stat label="Seed spread (3 runs)" value={`± ${data.seeds.mcc_sd_sample.toFixed(3)}`} hint={`mean MCC ${fmt(data.seeds.mcc_mean)}`} /></div>
            <div role="listitem"><Stat label="Calibration error (ECE)" value={fmt(cal1.ece)} hint="score is not a probability" /></div>
          </div>
        )
      )}

      {M ? (
        <section aria-label="Limits of these numbers" className="rounded-lg bg-amber-50 px-4 py-3 text-sm text-amber-900">
          <h2 className="text-sm font-semibold">Read the numbers with their limits</h2>
          <ul className="mt-1 list-disc space-y-1 pl-5">{M.caveats.map((c) => <li key={c}>{c}</li>)}</ul>
        </section>
      ) : null}

      <p className="rounded-lg bg-mint-100 px-3 py-2 text-sm text-ink">
        {data.literature
          ? `${v2 ? "v2" : "The tuned model"} sits ${v2 && M ? `at the upper end of` : "inside"} the published range for specialist DNA models (${data.literature.low.toFixed(2)} to ${data.literature.high.toFixed(2)} MCC on this task), not clearly above it. `
          : ""}
        Every number below is computed from prediction files and reports bundled with this build; the frozen test split was scored once per model and seed.
      </p>

      {S ? <McChart data={data} /> : <LegacyTables data={data} />}
      {M && <HardwareControl data={data} />}
      {M?.tokens && <WhatChanged data={data} />}
      {data.curves && S && <Curves data={data} />}
      {cal1 && <Calibration data={data} />}
      {S && <Confusion data={data} />}
      {data.seeds && S && <Seeds data={data} />}
      {data.parity && <Parity data={data} />}
      {data.parityV2 && <ParityV2 data={data} />}
      {data.training && data.training.runs.length > 0 && <Training data={data} />}
      {data.failure && tuned && <Failure data={data} />}
      <Controls data={data} />
      <Engine data={data} />
      {data.didNotWork?.incontext && <InContext data={data} />}
      {data.didNotWork?.prefilter && <Prefilter data={data} />}
      {data.adaptation && <Adaptation data={data} />}

      {gguf && <p className="text-xs text-muted">Shipped default (v1, raw input): GGUF Q5_K_M, test MCC {fmt(gguf.mcc)}.</p>}
      {!M && data.caveats?.map((c) => <p key={c} className="rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-900">{c}</p>)}
      <p className="text-xs text-muted">{RESEARCH_NOTICE}</p>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ MCC bars
function McChart({ data }: { data: Bench }) {
  const S = data.systems!;
  const M = data.models;
  const cls = (g: string) => (g === "baseline" || g === "base" ? 0 : g === "tuned" || g === "seed" ? 1 : g === "control" ? 2 : g === "v2" || g === "v2seed" ? 3 : 4);
  const rows: BarRow[] = [];
  const push = (r: BarRow) => rows.push(r);
  let lastCls = -1;
  const meanRow = (rc: Recipe, color: string): BarRow => ({ key: `${rc.id}_mean`, label: `${rc.label} (mean of ${rc.runs.length} seeds)`, short: `${rc.id} mean`, value: rc.mccMean, ci: null, color, bold: true,
    detail: [["SD (3 seeds, rough)", rc.mccSd.toFixed(4)], ["range", `${fmt(rc.mccMin, 4)} to ${fmt(rc.mccMax, 4)}`], ["trained on", rc.trainedOn]] });
  const v1r = M?.recipes.find((r) => r.id === "v1"), v2r = M?.recipes.find((r) => r.id === "v2");
  const hasControl = S.some((s) => s.group === "control");
  S.forEach((s, i) => {
    const c = cls(s.group);
    if (M && v1r && lastCls === 1 && c !== 1) push(meanRow(v1r, COLORS.v1));
    if (M && v2r && lastCls === 3 && c !== 3) push(meanRow(v2r, COLORS.tuned));
    if (M && c === 3 && lastCls === 1 && !hasControl && M.control.status === "pending") {
      push({ key: "control_pending", label: "v1 recipe on an A100 (hardware control)", short: "v1 on A100 (control)", value: 0, ci: null, color: COLORS.ctrl, pending: true, valueText: "control pending: not scored yet", sepBefore: true, detail: [["why", "separates the GPU from the input format"]] });
    }
    push({
      key: s.id, label: s.label, short: SHORT[s.id] ?? s.label, value: s.mcc, ci: s.mccCi, color: systemColor(s.id), bold: s.id === "tuned_v2",
      sepBefore: i > 0 && c !== lastCls,
      detail: [["accuracy", fmt(s.accuracy)], ["AUROC", fmt(s.auroc)], ...(s.recipe ? [["recipe", s.recipe === "v2" ? "v2 spaced input" : "v1 raw input"] as [string, string]] : [])]
    });
    lastCls = c;
  });
  if (M && v2r && lastCls === 3) push(meanRow(v2r, COLORS.tuned));
  if (M && v1r && lastCls === 1) push(meanRow(v1r, COLORS.v1));
  const lit = data.literature;
  const family = S.filter((s) => s.group === "gguf");
  const v1p = S.find((s) => s.id === "tuned");
  const overlapping = v1p ? family.filter((s) => s.mccCi[0] <= v1p.mccCi[1] && s.mccCi[1] >= v1p.mccCi[0]).length : 0;
  const zs = S.find((s) => s.id === "zeroshot");
  return (
    <ChartFrame
      title="Test MCC with 95% intervals"
      takeaway={M && v1r && v2r
        ? <>Zero-shot MCC is {fmt(zs?.mcc)}; fine-tuned on raw input the same model reaches {fmt(v1r.mccMean)} (mean of {v1r.runs.length} seeds) and on spaced input {fmt(v2r.mccMean)}. The lowest v2 seed ({fmt(v2r.mccMin, 4)}) is above the highest v1 seed ({fmt(v1r.mccMax, 4)}). {family.length ? `${overlapping} of ${family.length} v1 GGUF files have intervals that overlap the v1 primary run's.` : ""}</>
        : <>Zero-shot MCC is {fmt(zs?.mcc)}; the tuned model reaches {fmt(v1p?.mcc)}. {family.length ? `${overlapping} of ${family.length} variants have intervals that overlap the primary run's.` : ""}</>}
      footnote="Bars start at zero. Whiskers are stratified bootstrap 95% intervals; the rows marked 'mean' are the average of the three seeds (no interval). The shaded band is a literature range (not measured here). v2 was trained on an A100 and v1 on an L4; see the hardware control below."
      table={<DataTable caption="Test MCC by system" head={["System", "MCC", "95% CI", "Accuracy", "AUROC"]} rows={[
        ...S.map((s) => [s.label, fmt(s.mcc), `[${fmt(s.mccCi[0])}, ${fmt(s.mccCi[1])}]`, fmt(s.accuracy), fmt(s.auroc)]),
        ...(M ? M.recipes.map((r) => [`${r.label}: mean of ${r.runs.length} seeds`, fmt(r.mccMean, 4), `SD ${r.mccSd.toFixed(4)}`, fmt(r.accuracyMean), fmt(r.aurocMean)]) : []),
        ...(M && M.control.status === "pending" ? [["v1 recipe on an A100 (hardware control)", "pending", "", "", ""]] : [])
      ]} />}
    >
      <HBarCI rows={rows} max={0.85} ariaLabel="Test MCC for every system, bars with 95 percent confidence intervals, three seeds of each recipe and their means"
        band={lit ? { lo: lit.low, hi: lit.high, label: "published models (literature)" } : undefined} xLabel="Test MCC" />
    </ChartFrame>
  );
}

function LegacyTables({ data }: { data: Bench }) {
  return (
    <>
      <Card className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead className="bg-mint-50 text-xs uppercase tracking-wide text-muted"><tr><th className="px-4 py-2">Model</th><th className="px-4 py-2">Split</th><th className="px-4 py-2">N</th><th className="px-4 py-2">MCC (95% CI)</th><th className="px-4 py-2">Accuracy</th><th className="px-4 py-2">Macro-F1</th><th className="px-4 py-2">AUROC</th></tr></thead>
          <tbody>
            {data.rows?.map((r) => (
              <tr key={`${r.model}-${r.split}`} className="border-t border-line">
                <td className="px-4 py-2 font-medium">{r.model}</td><td className="px-4 py-2">{r.split}</td><td className="px-4 py-2">{r.n}</td>
                <td className="px-4 py-2 font-mono">{fmt(r.mcc)} {r.mccCi && <span className="text-muted">[{fmt(r.mccCi[0])}, {fmt(r.mccCi[1])}]</span>}</td>
                <td className="px-4 py-2 font-mono">{fmt(r.accuracy)}</td><td className="px-4 py-2 font-mono">{fmt(r.macroF1)}</td><td className="px-4 py-2 font-mono">{fmt(r.auroc)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
      <p className="text-sm text-muted">This bundle has no chart data (older format); regenerate it with scripts/make_benchmarks_json.py.</p>
    </>
  );
}

// ------------------------------------------------------------------------------------------------ hardware control (pending-aware)
function HardwareControl({ data }: { data: Bench }) {
  const M = data.models!;
  const c = M.control;
  const S = data.systems ?? [];
  const v1 = S.find((s) => s.id === "tuned"), v2 = S.find((s) => s.id === "tuned_v2"), ctl = S.find((s) => s.id === "tuned_raw_a100");
  const rows: BarRow[] = [];
  if (v1) rows.push({ key: "l4", label: "v1 raw input, L4", short: "v1 raw, L4", value: v1.mcc, ci: v1.mccCi, color: COLORS.v1, detail: [["seed", "3407"], ["trained on", "L4"]] });
  if (c.status === "present" && c.result && ctl) rows.push({ key: "ctl", label: "v1 raw input, A100 (control)", short: "v1 raw, A100 (control)", value: c.result.mcc, ci: c.result.ci, color: COLORS.ctrl, detail: [["seed", "3407"], ["trained on", c.gpu ?? "A100"]] });
  else rows.push({ key: "ctl", label: "v1 raw input, A100 (control)", short: "v1 raw, A100 (control)", value: 0, ci: null, color: COLORS.ctrl, pending: true, valueText: "pending: not scored yet", detail: [["expected files", c.expectedFiles.join(", ")]] });
  if (v2) rows.push({ key: "v2", label: "v2 spaced input, A100", short: "v2 spaced, A100", value: v2.mcc, ci: v2.mccCi, color: COLORS.tuned, bold: true, detail: [["seed", "3407"], ["trained on", "A100"]] });
  const he = c.hardwareEffect, re = c.recipeEffectOnMatchedHardware;
  return (
    <ChartFrame
      title="Hardware control: is the gain the input format or the GPU?"
      takeaway={c.status === "pending"
        ? <>Control pending. v2 was trained on an A100 and v1 on an L4; until the v1 recipe has been retrained on an A100 and scored, the v2 gain is not separated from a possible hardware effect. No result is assumed.</>
        : <>{c.statement}</>}
      footnote={`${c.question} Same frozen test split, each model scored once, paired bootstrap with 2,000 stratified resamples. This panel redraws from the bundled data: it shows 'pending' until the control's prediction and report files exist.`}
      table={<DataTable caption="Hardware control" head={["Comparison", "MCC or delta", "95% CI", "Note"]} rows={[
        ...rows.map((r) => [r.label, r.pending ? "pending" : fmt(r.value, 4), r.ci ? `[${fmt(r.ci[0], 4)}, ${fmt(r.ci[1], 4)}]` : "", r.pending ? "not scored yet" : ""]),
        ...(he ? [[he.what, sgn(he.delta, 4), ci3(he.ci, 4), "GPU effect on the v1 recipe"]] : []),
        ...(re ? [[re.what, sgn(re.delta, 4), ci3(re.ci, 4), re.ciExcludesZero ? "CI excludes 0" : "CI includes 0"]] : [])
      ]} />}
    >
      <HBarCI rows={rows} max={0.9} xLabel="Test MCC" ariaLabel="Test MCC of the v1 recipe on an L4, the v1 recipe on an A100 (control, may be pending) and v2 on an A100" />
      {c.status === "pending" && <p className="mt-2 rounded-lg bg-mint-50 px-3 py-2 text-sm text-ink" role="status">Control pending: the A100 retrain of the v1 recipe is not in this build's data.</p>}
    </ChartFrame>
  );
}

// ------------------------------------------------------------------------------------------------ what changed (tokens)
function WhatChanged({ data }: { data: Bench }) {
  const M = data.models!;
  const tk = M.tokens!;
  const v1 = M.recipes.find((r) => r.id === "v1"), v2 = M.recipes.find((r) => r.id === "v2");
  const raw = tk.formats.raw, sp = tk.formats.spaced;
  return (
    <ChartFrame
      title="What changed between v1 and v2: the same window, written two ways"
      takeaway={<>Only the input format differs. The same 70 bp window is {tk.example.raw.promptTokens} prompt tokens as a raw string and {tk.example.spaced.promptTokens} with one token per base (dev mean {fmt(raw.promptTokens.mean, 1)} vs {fmt(sp.promptTokens.mean, 1)} tokens, {tk.ratioSpacedOverRawMean.toFixed(2)}x){v1 && v2 ? `; test MCC rose from ${fmt(v1.mccMean)} to ${fmt(v2.mccMean)} (mean of seeds).` : "."}</>}
      footnote={<>{tk.note} Counted over all {tk.n.toLocaleString()} dev windows with the tokenizer saved with the v2 adapter. {M.speed ? `Measured CPU time per window: ${M.speed.ratio.toFixed(2)}x (range ${M.speed.low.toFixed(2)}x to ${M.speed.high.toFixed(2)}x over ${M.speed.pairs} adjacent pairs on a shared machine).` : ""}</>}
      table={<DataTable caption="Prompt tokens per 70 bp window" head={["Input", "Prompt tokens: min / median / mean / max", "DNA tokens (mean)", "Bases per DNA token", "Example window"]} rows={[
        ["raw (v1)", `${raw.promptTokens.min} / ${raw.promptTokens.median} / ${raw.promptTokens.mean.toFixed(1)} / ${raw.promptTokens.max}`, raw.dnaTokens.mean.toFixed(1), raw.basesPerDnaToken.toFixed(2), `${tk.example.raw.promptTokens} prompt tokens, ${tk.example.raw.dnaPieces.length} DNA tokens`],
        ["spaced (v2)", `${sp.promptTokens.min} / ${sp.promptTokens.median} / ${sp.promptTokens.mean.toFixed(1)} / ${sp.promptTokens.max}`, sp.dnaTokens.mean.toFixed(1), sp.basesPerDnaToken.toFixed(2), `${tk.example.spaced.promptTokens} prompt tokens, ${tk.example.spaced.dnaPieces.length} DNA tokens`]
      ]} />}
    >
      <div className="space-y-3">
        <div>
          <h3 className="mb-1 text-sm font-semibold" style={{ color: COLORS.v1 }}>v1 raw: the DNA string is cut into {tk.example.raw.dnaPieces.length} irregular pieces of 1 to 3 bases</h3>
          <TokenStrip pieces={tk.example.raw.dnaPieces} color={COLORS.v1} pale={COLORS.v1Pale} label={`Raw input: ${tk.example.raw.dnaPieces.length} tokens for the DNA of the example window`} />
        </div>
        <div>
          <h3 className="mb-1 text-sm font-semibold" style={{ color: COLORS.tuned }}>v2 spaced: one token per base, {tk.example.spaced.dnaPieces.length} tokens for the DNA</h3>
          <TokenStrip pieces={tk.example.spaced.dnaPieces} color={COLORS.tuned} pale={COLORS.tunedPale} label={`Spaced input: ${tk.example.spaced.dnaPieces.length} tokens for the DNA of the example window`} />
        </div>
        <div className="grid gap-5 min-[1180px]:grid-cols-2">
          <div className="min-w-0">
            <h3 className="mb-1 text-sm font-semibold">Measured prompt length</h3>
            <TokenHist raw={raw.promptTokenHistogram} spaced={sp.promptTokenHistogram} rawColor={COLORS.v1} spacedColor={COLORS.tuned} />
          </div>
          <div className="min-w-0 text-sm">
            <p className="rounded-lg bg-mint-50 px-3 py-2"><b className="font-semibold">Hypothesis, not tested:</b> byte-pair merging cuts the same motif into different pieces at different offsets, while one token per base gives the model a stable alphabet. No ablation separates this from other effects of the longer prompt.</p>
            <p className="mt-2 text-muted">v2 needs the spaced prompt: a raw-format prompt on a v2 file (or the reverse) does not raise an error, the scores are simply worse.</p>
          </div>
        </div>
      </div>
    </ChartFrame>
  );
}

// ------------------------------------------------------------------------------------------------ ROC / PR
const CURVE_ORDER = ["tuned_v2", "tuned", "kmer", "gc", "zeroshot"];
const DASH: Record<string, string | undefined> = { tuned_v2: undefined, tuned: "7 4", kmer: undefined, gc: "2 4", zeroshot: "10 4 2 4" };

function Curves({ data }: { data: Bench }) {
  const cv = data.curves!;
  const ids = CURVE_ORDER.filter((id) => cv.roc[id]);
  const [active, setActive] = useState(ids[0] ?? "tuned");
  const sys = (id: string) => data.systems?.find((s) => s.id === id);
  const mk = (kind: "roc" | "pr"): Series[] => ids.map((id) => ({ id, label: cv.labels[id] ?? id, color: systemColor(id), width: id === "tuned_v2" ? 2.8 : id === "tuned" ? 2.2 : 1.8, dash: DASH[id], points: cv[kind][id]! }));
  const legend: LegendItem[] = ids.map((id) => ({ id, label: `${cv.labels[id] ?? id} (AUROC ${fmt(cv.areas[id]?.auroc)})`, color: systemColor(id), dash: DASH[id] }));
  const marks = (kind: "roc" | "pr") => ids.flatMap((id) => {
    const c = sys(id)?.confusion;
    if (!c) return [];
    return [kind === "roc"
      ? { x: c.fp / (c.fp + c.tn), y: c.tp / (c.tp + c.fn), color: systemColor(id), label: `${cv.labels[id]}: actual decision` }
      : { x: c.tp / (c.tp + c.fn), y: c.tp + c.fp ? c.tp / (c.tp + c.fp) : 0, color: systemColor(id), label: `${cv.labels[id]}: actual decision` }];
  });
  const isLlm = (id: string) => id === "tuned" || id === "tuned_v2" || id === "zeroshot";
  const readout = (xName: string, yName: string) => (hits: Hit[]) => {
    const h = hits[0]!; const p = h.s.points[h.i]!;
    return { title: h.s.label, lines: [[xName, fmt(p[0])], [yName, fmt(p[1])], [isLlm(h.s.id) ? "p1 threshold (score >= t)" : "score threshold (>= t)", p[2] === null || p[2] === undefined ? "none" : p[2].toFixed(3)]] as [string, string][] };
  };
  const fprs = [0.01, 0.05, 0.1, 0.2];
  const recs = [0.5, 0.7, 0.8, 0.9];
  const a2 = cv.areas["tuned_v2"], a1 = cv.areas["tuned"];
  return (
    <ChartFrame
      title="ROC and precision-recall curves"
      takeaway={<>{a2 && a1 ? `v2 ranks windows slightly better than v1 (AUROC ${fmt(a2.auroc)} vs ${fmt(a1.auroc)}) and clearly better than the 1-6-mer baseline (${fmt(cv.areas["kmer"]?.auroc)}). ` : `The tuned model dominates every baseline (AUROC ${fmt(cv.areas["tuned"]?.auroc)} vs ${fmt(cv.areas["kmer"]?.auroc)} for the 1-6-mer baseline). `}Zero-shot is barely above chance; the v1 and v2 curves are close, so read the paired MCC result for the size of the gain.</>}
      footnote="Dots mark each system's actual decision (the language models: p1 above 0.5). Curves are down-sampled to at most 300 points; the areas shown are computed on the full curves. The zero-shot model has few distinct scores, so its curve has few steps. Seed 3407 of each recipe."
      table={(
        <DataTable caption="Operating points read from the curves" head={["System", "AUROC", "AUPRC", ...fprs.map((f) => `TPR at FPR ${pct(f, 0)}`), ...recs.map((r) => `Precision at recall ${pct(r, 0)}`)]}
          rows={ids.map((id) => [cv.labels[id] ?? id, fmt(cv.areas[id]?.auroc), fmt(cv.areas[id]?.auprc), ...fprs.map((f) => fmt(tprAtFpr(cv.roc[id]!, f))), ...recs.map((r) => fmt(precisionAtRecall(cv.pr[id]!, r)))])} />
      )}
    >
      <Legend items={legend} active={active} onSelect={setActive} />
      <div className="grid gap-4 min-[1180px]:grid-cols-2">
        <LineChart series={mk("roc")} activeId={active} xDomain={[0, 1]} yDomain={[0, 1]} aspect={1} maxWidth={440} hover="nearest" diagonal marks={marks("roc")}
          xLabel="False positive rate" yLabel="True positive rate (recall)" readout={readout("false positive rate", "true positive rate")} ariaLabel="ROC curves for v2, v1 and three baselines" />
        <LineChart series={mk("pr")} activeId={active} xDomain={[0, 1]} yDomain={[0, 1]} aspect={1} maxWidth={440} hover="nearest" marks={marks("pr")} hLine={{ y: cv.prevalence, label: `chance (prevalence ${cv.prevalence.toFixed(2)})` }}
          xLabel="Recall" yLabel="Precision" readout={readout("recall", "precision")} ariaLabel="Precision-recall curves for v2, v1 and three baselines" />
      </div>
    </ChartFrame>
  );
}

// ------------------------------------------------------------------------------------------------ calibration
function Calibration({ data }: { data: Bench }) {
  const c1 = data.calibration!;
  const c2 = data.calibrationV2 ?? null;
  const [which, setWhich] = useState<"v2" | "v1">(c2 ? "v2" : "v1");
  const c = which === "v2" && c2 ? c2 : c1;
  const other = c2 ? (which === "v2" ? c1 : c2) : null;
  const better = c2 ? (c2.ece < c1.ece && c2.brier < c1.brier ? "better calibrated than v1" : c2.ece > c1.ece && c2.brier > c1.brier ? "less well calibrated than v1" : "mixed against v1 (ECE and Brier disagree)") : null;
  return (
    <ChartFrame
      title="Calibration: how far the score is from a probability"
      takeaway={c2
        ? <>v2 is {better} on this in-distribution test split: ECE {fmt(c2.ece)} vs {fmt(c1.ece)} and Brier {fmt(c2.brier)} vs {fmt(c1.brier)} (lower is better; {fmt(c2.brierConstantHalf)} for a constant 0.5). It is still a softmax over two tokens, not a fitted probability.</>
        : <>On this in-distribution test split the score is roughly calibrated (ECE {fmt(c.ece)}, Brier {fmt(c.brier)} vs {fmt(c.brierConstantHalf)} for a constant 0.5), with mild overconfidence at the extremes. It is still a softmax over two tokens, not a fitted probability.</>}
      footnote={`${c.note} Mean confidence ${fmt(c.meanConfidence)} vs accuracy ${fmt(c.accuracy)} (${c2 ? (which === "v2" ? "v2" : "v1") : "tuned model"}). Whiskers are 95% Wilson intervals. The dashed line is the other recipe. Do not expect this calibration to hold off-distribution.`}
      table={<DataTable caption="Reliability bins" head={["Score bin", "Windows", "Mean score", "Observed promoters", ...(c2 ? ["Windows (other recipe)", "Observed (other recipe)"] : [])]}
        rows={c.bins.map((b, i) => [`${b.lo.toFixed(1)} to ${b.hi.toFixed(1)}`, b.n, fmt(b.meanP), fmt(b.fracPos), ...(other ? [other.bins[i]?.n ?? "—", fmt(other.bins[i]?.fracPos)] : [])])} />}
    >
      {c2 && <ChipGroup label="Recipe shown" options={[{ id: "v2" as const, label: "v2 spaced" }, { id: "v1" as const, label: "v1 raw" }]} value={which} onChange={setWhich} />}
      <div className="grid gap-5 min-[1180px]:grid-cols-2">
        <div className="min-w-0"><h3 className="mb-1 text-sm font-semibold">Reliability diagram ({c2 ? (which === "v2" ? "v2" : "v1") : "tuned model"}; ECE {fmt(c.ece)}, Brier {fmt(c.brier)})</h3>
          <ReliabilityChart bins={c.bins} color={which === "v2" ? COLORS.tuned : COLORS.v1} lightColor={which === "v2" ? COLORS.tunedLight : COLORS.v1Light}
            compare={other ? { bins: other.bins, color: which === "v2" ? COLORS.v1 : COLORS.tuned, label: `${which === "v2" ? "v1" : "v2"} (ECE ${fmt(other.ece)})` } : undefined} /></div>
        <div className="min-w-0"><h3 className="mb-1 text-sm font-semibold">Score distribution by true class</h3><ScoreHistogram hist={c.hist} posColor={which === "v2" ? COLORS.tuned : COLORS.v1} /></div>
      </div>
    </ChartFrame>
  );
}

// ------------------------------------------------------------------------------------------------ confusion
const CONF_IDS = ["tuned_v2", "tuned", "gguf_Q5_K_M", "kmer", "gc", "zeroshot", "tuned_raw_a100"];
function Confusion({ data }: { data: Bench }) {
  const present = CONF_IDS.filter((i) => data.systems!.some((s) => s.id === i));
  const [id, setId] = useState(present.includes("tuned_v2") ? "tuned_v2" : "tuned");
  const opts = present.map((i) => ({ id: i, label: CHIP[i] ?? i }));
  const s = data.systems!.find((x) => x.id === id) ?? data.systems![0]!;
  const c = s.confusion;
  const t = data.systems!.find((x) => x.id === "tuned_v2") ?? data.systems!.find((x) => x.id === "tuned");
  const o = data.systems!.find((x) => x.id === "tuned");
  const rec = (x: { tp: number; fn: number }) => x.tp / (x.tp + x.fn);
  return (
    <ChartFrame
      title="Confusion matrices"
      takeaway={t ? <>{t.id === "tuned_v2" ? "v2" : "The tuned model"} makes {t.confusion.fp} false positives and {t.confusion.fn} false negatives on 5,920 windows (recall {pct(rec(t.confusion))}){t.id === "tuned_v2" && o ? `; v1 made ${o.confusion.fp} and ${o.confusion.fn} (recall ${pct(rec(o.confusion))}), so v2's gain is mostly fewer missed promoters` : ""}.</> : "Confusion counts at the 0.5 threshold."}
      table={<DataTable caption="Confusion counts" head={["System", "TN", "FP", "FN", "TP"]} rows={present.map((i) => { const x = data.systems!.find((y) => y.id === i)!; return [x.label, x.confusion.tn, x.confusion.fp, x.confusion.fn, x.confusion.tp]; })} />}
    >
      <ChipGroup label="System" options={opts} value={id} onChange={setId} />
      <div className="flex flex-wrap items-start gap-6">
        <ConfusionMatrix c={c} name={s.label} />
        <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-sm">
          <dt className="text-muted">MCC</dt><dd className="font-mono font-semibold">{fmt(s.mcc)}</dd>
          <dt className="text-muted">Recall</dt><dd className="font-mono">{pct(c.tp / (c.tp + c.fn))}</dd>
          <dt className="text-muted">Specificity</dt><dd className="font-mono">{pct(c.tn / (c.tn + c.fp))}</dd>
          <dt className="text-muted">Precision</dt><dd className="font-mono">{c.tp + c.fp ? pct(c.tp / (c.tp + c.fp)) : "n/a"}</dd>
          <dt className="text-muted">MCC from counts</dt><dd className="font-mono">{fmt(mccFromConfusion(c))}</dd>
        </dl>
      </div>
    </ChartFrame>
  );
}

// ------------------------------------------------------------------------------------------------ seeds
function Seeds({ data }: { data: Bench }) {
  const sd = data.seeds!;
  const M = data.models;
  const [zoom, setZoom] = useState<"full" | "zoom">("full");
  const kmer = data.systems?.find((s) => s.id === "kmer");
  const label = (n: string) => (n === "tuned_test" ? "3407" : n.replace("tuned_test_s", ""));
  const ag = sd.pairwise.map((p) => p.prediction_agreement);
  const spread = ag.length ? `v1 runs disagree on ${pct(1 - Math.max(...ag))} to ${pct(1 - Math.min(...ag))} of windows even though MCC barely moves.` : "";
  if (M && M.recipes.length === 2) {
    const v1 = M.recipes.find((r) => r.id === "v1")!, v2 = M.recipes.find((r) => r.id === "v2")!;
    const groups: SeedGroup[] = [
      { id: "v1", label: "v1 raw", color: COLORS.v1, light: COLORS.v1Pale, mean: v1.mccMean, sd: v1.mccSd, runs: v1.runs.map((r) => ({ name: String(r.seed), mcc: r.mcc, ci: r.ci })) },
      { id: "v2", label: "v2 spaced", color: COLORS.tuned, light: COLORS.tunedPale, mean: v2.mccMean, sd: v2.mccSd, runs: v2.runs.map((r) => ({ name: String(r.seed), mcc: r.mcc, ci: r.ci })) }
    ];
    const p = M.paired;
    const tableRows: (string | number)[][] = [
      ...v2.runs.map((r) => [`v2 spaced, seed ${r.seed}`, fmt(r.mcc, 4), `[${fmt(r.ci[0], 4)}, ${fmt(r.ci[1], 4)}]`, fmt(r.accuracy, 4), fmt(r.auroc, 4)]),
      ...v1.runs.map((r) => [`v1 raw, seed ${r.seed}`, fmt(r.mcc, 4), `[${fmt(r.ci[0], 4)}, ${fmt(r.ci[1], 4)}]`, fmt(r.accuracy, 4), fmt(r.auroc, 4)]),
      ...p.perSeed.map((d) => [`paired v2 minus v1, seed ${d.seed}`, sgn(d.delta, 4), ci3(d.ci, 4), `McNemar p ${d.mcnemarP.toExponential(1)}`, ""]),
      ["paired, pooled over seeds", sgn(p.pooled.delta, 4), ci3(p.pooled.ci, 4), "", ""],
      [`weakest v2 (${p.weakestV2VsStrongestV1.v2}) minus strongest v1 (${p.weakestV2VsStrongestV1.v1})`, sgn(p.weakestV2VsStrongestV1.delta, 4), ci3(p.weakestV2VsStrongestV1.ci, 4), "", ""],
      ...p.agreementV2VsV1SameSeed.map((a, i) => [`prediction agreement v2 vs v1, seed ${v2.runs[i]?.seed ?? i}`, pct(a), "", "", ""]),
      ...p.agreementV2Seeds.map((a, i) => [`prediction agreement between v2 seeds (pair ${i + 1})`, pct(a), "", "", ""])
    ];
    return (
      <ChartFrame
        title="Seed-to-seed spread, both recipes"
        takeaway={<>Three seeds of each recipe: v1 {fmt(v1.mccMean)} ± {v1.mccSd.toFixed(4)}, v2 {fmt(v2.mccMean)} ± {v2.mccSd.toFixed(4)} (mean, sample SD). The lowest v2 seed ({fmt(v2.mccMin, 4)}) is above the highest v1 seed ({fmt(v1.mccMax, 4)}); paired, v2 minus v1 is {sgn(p.pooled.delta)} {ci3(p.pooled.ci)}, and weakest v2 against strongest v1 {sgn(p.weakestV2VsStrongestV1.delta)} {ci3(p.weakestV2VsStrongestV1.ci)}. None were dropped.</>}
        footnote={<>{sd.note} {spread} With three seeds each the SDs are rough, and the paired intervals resample test rows only. v2 was trained on an A100 and v1 on an L4.</>}
        table={<DataTable caption="Seed runs and paired comparisons" head={["Run or comparison", "MCC or delta", "95% CI", "Accuracy / note", "AUROC"]} rows={tableRows} />}
      >
        <ChipGroup label="Axis" options={[{ id: "full" as const, label: "Full scale (from 0)" }, { id: "zoom" as const, label: "Zoomed (from 0.64)" }]} value={zoom} onChange={setZoom} />
        <SeedGroups groups={groups} zoom={zoom === "zoom"} reference={kmer ? { value: kmer.mcc, label: "1-6-mer LR baseline" } : undefined} />
      </ChartFrame>
    );
  }
  const names = ["seed 3407 (primary)", "seed 1", "seed 2"];
  const runs = sd.runs.map((r, i) => ({ name: names[i] ?? r.name, mcc: r.mcc, ci: r.ci95_mcc }));
  const tableRows: (string | number)[][] = sd.runs.map((r, i) => [names[i] ?? r.name, fmt(r.mcc, 4), `[${fmt(r.ci95_mcc[0], 4)}, ${fmt(r.ci95_mcc[1], 4)}]`, fmt(r.accuracy, 4), fmt(r.auroc, 4)]);
  sd.pairwise.forEach((p) => tableRows.push([`prediction agreement, seed ${label(p.a)} vs ${label(p.b)}`, pct(p.prediction_agreement), "", "", ""]));
  return (
    <ChartFrame
      title="Seed-to-seed spread"
      takeaway={<>Three runs with identical settings give test MCC {fmt(sd.mcc_mean)} ± {sd.mcc_sd_sample.toFixed(3)} (sample SD). The primary seed was declared before any test scoring; none were dropped.</>}
      footnote={<>{sd.note} {spread}</>}
      table={<DataTable caption="Seed runs" head={["Run", "MCC", "95% CI", "Accuracy", "AUROC"]} rows={tableRows} />}
    >
      <ChipGroup label="Axis" options={[{ id: "full" as const, label: "Full scale (from 0)" }, { id: "zoom" as const, label: "Zoomed (from 0.64)" }]} value={zoom} onChange={setZoom} />
      <SeedDots runs={runs} mean={sd.mcc_mean} sd={sd.mcc_sd_sample} zoom={zoom === "zoom"} reference={kmer ? { value: kmer.mcc, label: "1-6-mer LR baseline" } : undefined} />
    </ChartFrame>
  );
}

// ------------------------------------------------------------------------------------------------ quantization parity
function Parity({ data }: { data: Bench }) {
  const pq = data.parity!;
  const quants = pq.rows.map((r) => r.quant);
  const [q, setQ] = useState(quants.includes("Q5_K_M") ? "Q5_K_M" : (quants[0] ?? ""));
  const row = pq.rows.find((r) => r.quant === q);
  if (!row || pq.rows.length === 0) return null;
  const pts = pq.scatter[q] ?? [];
  const all = pts.flat();
  const lo = all.length ? Math.floor(Math.min(...all)) : -8, hi = all.length ? Math.ceil(Math.max(...all)) : 8;
  const series: Series[] = [{ id: q, label: `GGUF ${q}`, color: COLORS.v1, points: pts, noLine: true, r: 3 }];
  const bars: BarRow[] = pq.rows.map((r) => ({ key: r.quant, label: `${r.quant}  (${gb(r.sizeBytes)})`, value: r.mcc, ci: r.mccCi, color: COLORS.v1Light, detail: [["agreement with HF", pct(r.agreement, 2)], ["Pearson r (logit)", fmt(r.pearsonZ, 5)]] }));
  const worst = pq.rows.reduce((a, b) => (b.agreement < a.agreement ? b : a));
  const cpu = data.engine?.cpu;
  return (
    <ChartFrame
      title="Quantization parity: v1 GGUF files vs the Hugging Face model"
      takeaway={<>For the v1 (raw input) model, all {pq.rows.length} GGUF files stay within {Math.max(...pq.rows.map((r) => Math.abs(r.mcc - pq.hfMcc))).toFixed(4)} MCC of the HF model ({fmt(pq.hfMcc, 4)}); the least faithful is {worst.quant} (agreement {pct(worst.agreement, 1)}). The v2 model has a single quantization, shown below.</>}
      footnote={`${pq.scatterNote} Per-file reports: benchmarks/reports/gguf/. ${cpu?.msPerSeq ? `The only measured v1 CPU speed is the shipped Q5_K_M: ${(cpu.msPerSeq / 1000).toFixed(1)} s per sequence on ${cpu.threads} threads (Windows, n = ${cpu.n}).` : ""}`}
      table={(
        <DataTable caption="GGUF quantizations vs HF (v1 raw input, 5,920 test windows)" head={["GGUF", "Size", "Test MCC", "95% CI", "Agreement with HF", "Pearson r (logit)", "Max |dz|", "ms / sequence (CPU)"]}
          rows={pq.rows.map((r) => [r.quant, gb(r.sizeBytes), fmt(r.mcc, 4), `[${fmt(r.mccCi[0], 3)}, ${fmt(r.mccCi[1], 3)}]`, pct(r.agreement, 2), fmt(r.pearsonZ, 5), fmt(r.maxAbsDz, 2),
            data.quantization?.find((x) => x.quant === r.quant)?.msPerSeq?.toFixed(0) ?? "not measured"])} />
      )}
    >
      <div className="grid gap-6 min-[1180px]:grid-cols-2">
        <div className="min-w-0">
          <ChipGroup label="Quantization" options={quants.map((x) => ({ id: x, label: x }))} value={q} onChange={setQ} />
          <LineChart series={series} xDomain={[lo, hi]} yDomain={[lo, hi]} aspect={1} maxWidth={420} hover="nearest" diagonal activeId={q}
            xLabel="HF bf16 logit z" yLabel={`GGUF ${q} logit z`} ariaLabel={`Scatter of HF logit against GGUF ${q} logit (v1)`}
            readout={(h) => { const p = h[0]!.s.points[h[0]!.i]!; return { title: `GGUF ${q} vs HF`, lines: [["HF logit z", fmt(p[0])], ["GGUF logit z", fmt(p[1])], ["difference", fmt((p[1] as number) - (p[0] as number))]] }; }} />
          <dl className="mt-2 grid grid-cols-3 gap-x-4 text-sm">
            <div><dt className="text-xs text-muted">Pearson r</dt><dd className="font-mono font-semibold">{fmt(row.pearsonZ, 5)}</dd></div>
            <div><dt className="text-xs text-muted">Agreement</dt><dd className="font-mono font-semibold">{pct(row.agreement, 2)}</dd></div>
            <div><dt className="text-xs text-muted">Max |dz|</dt><dd className="font-mono font-semibold">{fmt(row.maxAbsDz, 2)}</dd></div>
          </dl>
        </div>
        <div className="min-w-0">
          <h3 className="mb-1 text-sm font-semibold">MCC by file (bars start at 0)</h3>
          <HBarCI rows={bars} max={0.85} xLabel="Test MCC" ariaLabel="Test MCC for each v1 GGUF file with 95 percent intervals" refLine={{ value: pq.hfMcc, label: `HF bf16 ${fmt(pq.hfMcc, 4)}`, color: COLORS.v1 }} />
          <p className="text-[11px] text-muted">Vertical line: v1 HF bf16 MCC {fmt(pq.hfMcc, 4)}.</p>
        </div>
      </div>
    </ChartFrame>
  );
}

function ParityV2({ data }: { data: Bench }) {
  const p = data.parityV2!;
  const e = p.engine, c = p.colab;
  const rows: (string | number)[][] = [
    ...(e ? [["App engine on Windows", e.sample, e.n, pct(e.agreement, 2), fmt(e.pearsonZ, 5), fmt(e.maxAbsDz, 2), fmt(e.mcc, 3), fmt(e.hfMccOnSubset, 3)]] : []),
    ...(c ? [["Training-VM CPU", c.sample, c.n, pct(c.agreement, 2), fmt(c.pearsonZ, 5), fmt(c.maxAbsDz, 2), fmt(c.mcc, 3), fmt(c.hfMccOnSubset, 3)]] : [])
  ];
  const first = e ?? c;
  return (
    <ChartFrame
      title="Quantization of v2: one file, checked on 300 dev rows"
      takeaway={first ? <>Only {p.quant} exists for v2{p.sizeBytes ? ` (${gb(p.sizeBytes)})` : ""}. On {first.n} dev rows its predictions agree with the Hugging Face v2 model on {pct(first.agreement, 2)} (logit r {fmt(first.pearsonZ, 5)}). That is a different, much smaller sample than the 5,920 test windows used for v1's five files, so no five-file panel is drawn.</> : <>Only {p.quant} exists for v2; no parity result is bundled.</>}
      footnote={`${p.otherQuantizations}. With n = 300 the agreement has roughly a ±1.3 point interval, so the supported statement is only that it clears the 98% bar. MCC on such a small subset moves with which rows flip; it is not evidence that the GGUF is better than the HF model.`}
      table={<DataTable caption="v2 Q5_K_M parity (dev rows)" head={["Check", "Sample", "n", "Agreement with HF", "Pearson r (logit)", "Max |dz|", "GGUF MCC", "HF MCC, same rows"]} rows={rows} />}
    >
      <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-sm md:grid-cols-4">
        <div><dt className="text-xs text-muted">Quantizations of v2</dt><dd className="font-mono font-semibold">1 ({p.quant})</dd></div>
        {first && <div><dt className="text-xs text-muted">Sample</dt><dd className="font-mono font-semibold">{first.n} dev rows</dd></div>}
        {first && <div><dt className="text-xs text-muted">Agreement</dt><dd className="font-mono font-semibold">{pct(first.agreement, 2)}</dd></div>}
        {first && <div><dt className="text-xs text-muted">Pearson r</dt><dd className="font-mono font-semibold">{fmt(first.pearsonZ, 5)}</dd></div>}
      </dl>
    </ChartFrame>
  );
}

// ------------------------------------------------------------------------------------------------ training curves
function Training({ data }: { data: Bench }) {
  const all = data.training!.runs;
  const hasRecipes = all.some((r) => r.recipe === "v2") && all.some((r) => r.recipe === "v1");
  const [which, setWhich] = useState<"v2" | "v1">(hasRecipes ? "v2" : "v1");
  const runs = hasRecipes ? all.filter((r) => r.recipe === which) : all;
  const [active, setActive] = useState(runs[0]?.name ?? "");
  const prim = runs[0];
  if (!prim) return null;
  const base = which === "v2" && hasRecipes ? COLORS.tuned : COLORS.v1;
  const col = which === "v2" && hasRecipes ? [COLORS.tuned, "#3aa985", COLORS.tunedLight] : [COLORS.v1, "#c08a3c", COLORS.v1Light];
  const dash = [undefined, "7 4", "2 4"];
  const train: Series[] = [{ id: "train", label: "training loss", color: base, width: 1.6, points: prim.train }];
  const ev: Series[] = runs.map((r, i) => ({ id: r.name, label: r.name, color: col[i % 3]!, dash: dash[i % 3], width: 2.2, markers: true, points: r.eval }));
  const legend: LegendItem[] = runs.map((r, i) => ({ id: r.name, label: r.name, color: col[i % 3]!, dash: dash[i % 3] }));
  const last2 = prim.eval.slice(-2);
  const trend = last2.length === 2 ? (last2[1]![1] < last2[0]![1] - 0.001 ? "; dev loss is still edging down at the last evaluation" : "; dev loss has flattened at the last evaluation") : "";
  const best = runs.filter((r) => r.eval.length > 0).map((r) => r.eval.reduce((a, b) => (b[1] < a[1] ? b : a)));
  const finals = (rid: "v1" | "v2") => all.filter((r) => r.recipe === rid && r.eval.length).map((r) => r.eval[r.eval.length - 1]![1]);
  const f1 = finals("v1"), f2 = finals("v2");
  return (
    <ChartFrame
      title="Training and evaluation loss"
      takeaway={<>Loss falls fast, then flattens{trend}. {best.length ? `(lowest ${fmt(Math.min(...best.map((b) => b[1])))} to ${fmt(Math.max(...best.map((b) => b[1])))} across the seeds of ${hasRecipes ? (which === "v2" ? "v2" : "v1") : "this recipe"}) ` : ""}{f1.length && f2.length ? `Final dev loss: v1 ${fmt(Math.min(...f1))}-${fmt(Math.max(...f1))}, v2 ${fmt(Math.min(...f2))}-${fmt(Math.max(...f2))}. ` : ""}Longer training was not tried.</>}
      footnote={`${data.training!.note} Training loss is on a log scale; the evaluation panel's axis starts at zero. Both losses are cross-entropy on the same label token but the inputs differ: the MCC comparison, not the loss, is the evidence for the v2 gain.`}
      table={<DataTable caption={`Dev loss by epoch (${hasRecipes ? which : "runs"})`} head={["Epoch", ...runs.map((r) => r.name)]} rows={prim.eval.map((e, i) => [String(e[0]), ...runs.map((r) => fmt(r.eval[i]?.[1], 4))])} />}
    >
      {hasRecipes && <ChipGroup label="Recipe shown" options={[{ id: "v2" as const, label: "v2 spaced" }, { id: "v1" as const, label: "v1 raw" }]} value={which} onChange={(w) => { setWhich(w); setActive(""); }} />}
      <div className="grid gap-5 min-[1180px]:grid-cols-2">
        <div className="min-w-0">
          <h3 className="mb-1 text-sm font-semibold">Training loss, primary run (seed 3407)</h3>
          <LineChart series={train} xDomain={[0, 2]} yDomain={[0.2, 3]} yLog yTicks={[0.2, 0.3, 0.5, 1, 2]} xTicks={[0, 0.5, 1, 1.5, 2]} height={280} hover="x"
            xLabel="Epoch" yLabel="Training loss (log scale)" ariaLabel="Training loss against epoch for the primary run"
            readout={(h) => ({ title: `Epoch ${fmt(h[0]!.s.points[h[0]!.i]![0], 2)}`, lines: [["training loss", fmt(h[0]!.s.points[h[0]!.i]![1], 4)]] })} />
        </div>
        <div className="min-w-0">
          <h3 className="mb-1 text-sm font-semibold">Dev loss, three seeds</h3>
          <Legend items={legend} active={active} onSelect={setActive} />
          <LineChart series={ev} activeId={active} xDomain={[0, 2.1]} yDomain={[0, 0.6]} xTicks={[0, 0.5, 1, 1.5, 2]} height={256} hover="x"
            xLabel="Epoch" yLabel="Dev loss (cross-entropy)" ariaLabel="Evaluation loss on the dev split against epoch for three seeds"
            readout={(h) => ({ title: `Epoch ${fmt(h[0]!.s.points[h[0]!.i]![0], 2)}`, lines: h.map((x) => [x.s.label, fmt(x.s.points[x.i]![1], 4)] as [string, string]) })} />
        </div>
      </div>
    </ChartFrame>
  );
}

// ------------------------------------------------------------------------------------------------ where it fails
function Failure({ data }: { data: Bench }) {
  const f = data.failure!;
  const v2s = data.systems!.find((s) => s.id === "tuned_v2");
  const v1s = data.systems!.find((s) => s.id === "tuned")!;
  const hasV2 = f.overlap.some((r) => r.v2);
  const overall = (hasV2 && v2s ? v2s : v1s).mcc;
  const key = hasV2 ? "v2" : "tuned";
  const byKey = (k: string) => f.overlap.find((r) => r.key === k);
  const opp = f.neighbour.find((r) => r.key === "opposite");
  const nShared = f.neighbour.filter((r) => r.key !== "none").reduce((a, r) => a + r.n, 0);
  const none = byKey("0"), most = byKey("16-47");
  const cell = (s: { mcc: number | null; ci: [number, number] | null } | null | undefined) => (!s ? "—" : s.mcc === null ? "n/a (one class)" : `${fmt(s.mcc)}${s.ci ? ` [${fmt(s.ci[0])}, ${fmt(s.ci[1])}]` : ""}`);
  const all = [...f.overlap.map((r) => ["24-mer overlap", r] as const), ...f.neighbour.map((r) => ["neighbour label", r] as const), ...f.gc.map((r) => ["GC content", r] as const)];
  const a0 = none?.[key]?.mcc ?? null, a16 = most?.[key]?.mcc ?? null;
  const v1a0 = none?.tuned.mcc ?? null, v1a16 = most?.tuned.mcc ?? null;
  return (
    <ChartFrame
      title="Where it fails: the in-distribution caveat"
      takeaway={<>{f.testSharing.toLocaleString()} of {f.testN.toLocaleString()} test windows ({pct(f.shareFraction)}) share an exact 24-mer with a training window, and {opp?.n.toLocaleString()} of those {nShared.toLocaleString()} resemble only training windows of the opposite label. {hasV2 ? "v2" : "MCC"} is {fmt(a0, 2)} with no shared 24-mer and {fmt(a16, 2)} with 16 or more, {a0 != null && a16 != null ? (a0 > a16 ? "so overlap does not inflate the score. " : "so overlap may help the score. ") : ""}{hasV2 && v1a0 != null && v1a16 != null && a0 != null && a16 != null ? `Against v1 (${fmt(v1a0, 2)} and ${fmt(v1a16, 2)}), v2's edge is on windows unlike the training set; with 16 or more shared 24-mers it is ${a16 > v1a16 ? "ahead" : "not ahead"} (intervals overlap). ` : ""}But no shared 24-mer is not proof of generalisation to new loci or species.</>}
      footnote={`${f.note} Bars start at zero; n/a means MCC is undefined (one class present or predicted). Small slices have wide intervals.`}
      table={<DataTable caption="MCC by slice" head={["Slice", "Group", "n", "Promoters", ...(hasV2 ? ["v2 MCC (95% CI)"] : []), "v1 MCC (95% CI)", "1-6-mer LR MCC (95% CI)"]} rows={all.map(([g, r]) => [g, r.label, r.n, pct(r.positiveRate, 0), ...(hasV2 ? [cell(r.v2)] : []), cell(r.tuned), cell(r.kmer)])} />}
    >
      <Legend items={[...(hasV2 ? [{ id: "v", label: "v2 spaced input", color: COLORS.tuned }] : []), { id: "t", label: "v1 raw input", color: COLORS.v1 }, { id: "k", label: "1-6-mer logistic regression", color: COLORS.kmer }]} />
      <p className="mb-2 text-[11px] text-muted">Thin line in each panel: the {hasV2 ? "v2" : "v1"} model's overall test MCC ({fmt(overall)}).</p>
      <div className="grid gap-5 min-[1500px]:grid-cols-3">
        <SliceBars rows={f.overlap} overall={overall} title="A. Shared 24-mers with training (of 47)" ariaLabel="MCC by number of shared 24-mers with the training set" />
        <SliceBars rows={f.neighbour} overall={overall} title="B. Label of the training neighbours" ariaLabel="MCC by the label of training neighbours" />
        <SliceBars rows={f.gc} overall={overall} title="C. GC content of the window" ariaLabel="MCC by GC content" />
      </div>
    </ChartFrame>
  );
}

// ------------------------------------------------------------------------------------------------ controls (optional evidence): v2 next to v1
const CONTROL_SHORT: Record<string, string> = { orig: "Original", shuffled: "Shuffled", revcomp: "Rev. complement", n5: "5% N", trim60: "Trimmed 60 bp" };
function Controls({ data }: { data: Bench }) {
  const c1 = data.controls, c2 = data.controlsV2;
  const has1 = !!c1 && c1.results.length > 0, has2 = !!c2 && c2.results.length > 0;
  if (!has1 && !has2) {
    return (
      <ChartFrame title="Negative controls" takeaway="Not measured in this build." footnote="The shuffled, reverse-complement, N-substituted and trimmed controls on dev rows appear here as soon as releases/evidence/windows/model_robustness*.json is bundled. Nothing is estimated in the meantime.">
        <p className="text-sm text-muted">No control results are bundled.</p>
      </ChartFrame>
    );
  }
  const gc = data.systems?.find((s) => s.id === "gc");
  const keys = [...new Set([...(c2?.results ?? []), ...(c1?.results ?? [])].map((r) => r.key))];
  const get = (c: typeof c1, k: string) => c?.results.find((r) => r.key === k);
  const mkRow = (r: NonNullable<ReturnType<typeof get>>, tag: string, color: string): BarRow => ({
    key: `${tag}-${r.key}`, label: `${r.label} (n=${r.n}), ${tag}`, short: `${CONTROL_SHORT[r.key] ?? r.label}, ${tag}`, value: r.mcc, ci: r.ci ?? null, color, bold: r.key === "orig",
    sepBefore: false, detail: [["predicts positive", pct(r.fractionPredictedPositive, 0)], ...(r.agreementWithOrig != null ? [["same call as original", pct(r.agreementWithOrig, 0)] as [string, string]] : [])]
  });
  const rows: BarRow[] = [];
  keys.forEach((k, i) => {
    const a = get(c2, k), b = get(c1, k);
    const n0 = rows.length;
    if (a) rows.push(mkRow(a, "v2", COLORS.tuned));
    if (b) rows.push(mkRow(b, "v1", COLORS.v1));
    if (i > 0 && rows[n0]) rows[n0]!.sepBefore = true;
  });
  const o1 = get(c1, "orig"), o2 = get(c2, "orig"), s1 = get(c1, "shuffled"), s2 = get(c2, "shuffled"), t1 = get(c1, "trim60"), t2 = get(c2, "trim60");
  const checksFailed = [c1, c2].some((c) => c?.passed === false);
  const tableRows: (string | number)[][] = [];
  for (const [tag, c] of [["v2", c2], ["v1", c1]] as const) for (const r of c?.results ?? []) tableRows.push([`${tag}: ${r.label}`, r.n, fmt(r.mcc), r.ci ? `[${fmt(r.ci[0])}, ${fmt(r.ci[1])}]` : "n/a", fmt(r.accuracy), pct(r.fractionPredictedPositive, 0), pct(r.agreementWithOrig, 0)]);
  return (
    <ChartFrame
      title="Negative controls: v2 next to v1"
      takeaway={<>
        {s1 && s2 ? `Shuffling the bases drops MCC from ${fmt(o2?.mcc)} to ${fmt(s2.mcc)} for v2 and from ${fmt(o1?.mcc)} to ${fmt(s1.mcc)} for v1${gc && Math.max(s1.mcc, s2.mcc) <= gc.mcc + 0.05 ? `, about what base composition alone gives (GC-content baseline ${fmt(gc.mcc)}): the signal beyond composition needs base order. ` : ". "}` : ""}
        {t1 && t2 ? `With 5 bp trimmed from each end (60 bp) v2 falls further: MCC ${fmt(t2.mcc)} vs ${fmt(t1.mcc)} for v1${t2.agreementWithOrig != null && t1.agreementWithOrig != null ? `, and v2 keeps its own call on only ${pct(t2.agreementWithOrig, 0)} of rows vs ${pct(t1.agreementWithOrig, 0)}` : ""}. ` : ""}
        Reverse complement and N substitution are informational. {checksFailed ? "At least one pre-declared check failed; see the table." : ""}</>}
      footnote={`Dev rows only (${c2?.perClass ?? c1?.perClass ?? "?"} per class); the frozen test split is untouched. Small n gives wide intervals, and each model's original-input MCC on this subset differs from its full-test MCC for that reason. Both models were trained on 70 bp windows only. ${gc ? `Orange line: GC-content logistic regression on the test split (${fmt(gc.mcc)}).` : ""}`}
      table={<DataTable caption="Control results, v2 and v1" head={["Control", "n", "MCC", "95% CI", "Accuracy", "Predicts positive", "Same call as original"]} rows={tableRows} />}
    >
      <HBarCI rows={rows} max={1} xLabel="MCC on the dev subset" ariaLabel="MCC of v2 and v1 for the original and four altered inputs" refLine={gc ? { value: gc.mcc, label: `GC-content LR ${fmt(gc.mcc)}`, color: COLORS.gc } : undefined} />
    </ChartFrame>
  );
}

// ------------------------------------------------------------------------------------------------ engine stress (optional evidence)
function Engine({ data }: { data: Bench }) {
  const e = data.engine;
  const opts = [...(e?.stressV2 ? [{ id: "v2" as const, label: "v2 spaced" }] : []), ...(e?.stress ? [{ id: "v1" as const, label: "v1 raw" }] : [])];
  const [which, setWhich] = useState<"v2" | "v1">(e?.stressV2 ? "v2" : "v1");
  const st = which === "v2" ? e?.stressV2 : e?.stress;
  if (!st) {
    return (
      <ChartFrame title="Engine stability" takeaway="Not measured in this build." footnote="Stress-test evidence appears here when releases/evidence/windows/stress_engine*.json is bundled.">
        <p className="text-sm text-muted">No stress-test results are bundled.</p>
      </ChartFrame>
    );
  }
  const sus = st.sustained;
  const ok = st.checks.filter((c) => c.ok).length;
  const rss: Series[] = sus ? [{ id: "rss", label: "resident memory", color: which === "v2" ? COLORS.tuned : COLORS.v1, markers: true, points: sus.rssMb.map((v, i) => [i + 1, v]) }] : [];
  const cpu = which === "v2" ? e?.cpuV2 : e?.cpu;
  const failed = st.checks.filter((c) => !c.ok);
  return (
    <ChartFrame
      title="Engine stability under load"
      takeaway={<>{which === "v2" ? "v2" : "v1"}: {ok} of {st.checks.length} stress checks passed{sus ? `; ${sus.requests} sustained requests, ${sus.errors} errors, median latency ${sus.medianMsFirstQuarter} ms then ${sus.medianMsLastQuarter} ms (first and last quarter)` : ""}{st.tokensFor70bpPrompt ? `; a 70 bp prompt is ${st.tokensFor70bpPrompt} tokens` : ""}.</>}
      footnote={`${st.note ?? ""} Windows, CPU, ${st.threads ?? "?"} threads. ${cpu?.msPerSeq ? `Single-sequence speed measured separately: ${(cpu.msPerSeq / 1000).toFixed(1)} s per sequence (n = ${cpu.n ?? "?"}); the machine was shared, so compare v2 with v1 only through the dedicated speed ratio.` : ""}`}
      table={<DataTable caption={`Stress checks (${which})`} head={["Check", "Result", "Detail"]} rows={st.checks.map((c) => [c.name, c.ok ? "PASS" : "FAIL", c.detail ?? ""])} />}
    >
      {opts.length > 1 && <ChipGroup label="Model" options={opts} value={which} onChange={setWhich} />}
      {sus && sus.rssMb.length > 0 && (
        <div className="grid gap-4 min-[1180px]:grid-cols-2">
          <div className="min-w-0">
            <h3 className="mb-1 text-sm font-semibold">Engine memory (MB), samples across the run</h3>
            <LineChart series={rss} xDomain={[1, Math.max(2, sus.rssMb.length)]} yDomain={[0, Math.max(...sus.rssMb) * 1.25]} height={220} hover="x" xLabel="Memory sample" yLabel="Resident memory (MB)"
              ariaLabel="Engine resident memory across the sustained-load run" readout={(h) => ({ title: `Sample ${h[0]!.s.points[h[0]!.i]![0]}`, lines: [["resident memory (MB)", String(h[0]!.s.points[h[0]!.i]![1])]] })} />
          </div>
          <ul className="space-y-1 text-sm" aria-label="Failed or notable checks">
            {failed.length === 0 && <li>All {st.checks.length} checks passed: API key, loopback-only binding, determinism, concurrency, malformed and oversized input, 2,000 bp inputs, aborted requests, leak and drift.</li>}
            {failed.map((c) => <li key={c.name}><span className="font-semibold">FAIL</span> {c.name} {c.detail}</li>)}
          </ul>
        </div>
      )}
    </ChartFrame>
  );
}

// ------------------------------------------------------------------------------------------------ what did not work
function InContext({ data }: { data: Bench }) {
  const ic = data.didNotWork!.incontext!;
  const rows: DeltaRow[] = ic.arms.map((a) => ({
    key: a.id, label: a.label, delta: a.delta, ci: a.deltaCi, color: a.kind === "blend" ? COLORS.zeroshot : COLORS.v1,
    detail: [["arm MCC (95% CI)", `${fmt(a.mcc)} [${fmt(a.ci[0])}, ${fmt(a.ci[1])}]`], ...(a.medianTokens != null ? [["median prompt tokens", String(a.medianTokens)] as [string, string]] : [])]
  }));
  const rand = ic.arms.filter((a) => a.id.startsWith("rand")).map((a) => a.delta);
  return (
    <ChartFrame
      title="What did not work: examples in the prompt and kNN blends"
      takeaway={<>{ic.verdict} Random k = 4 changes MCC by {rand.length ? `${fmt(Math.min(...rand), 3)} to ${fmt(Math.max(...rand), 3)}` : "—"}. Measured on {ic.model}.</>}
      footnote={<>{ic.set}. Model alone on this sample: MCC {fmt(ic.reference.mcc)} [{fmt(ic.reference.ci[0])}, {fmt(ic.reference.ci[1])}]; kNN vote alone: {ic.knn.map((k) => `${k.label.replace("kNN vote alone (no model), ", "")} ${fmt(k.mcc, 2)}`).join(", ")}. {ic.caution} {ic.notRun}</>}
      table={<DataTable caption="In-context and kNN arms" head={["Arm", "MCC (95% CI)", "Change vs model alone (95% CI)", "CI excludes 0", "Median prompt tokens", "Prompts over 256 tokens"]}
        rows={[
          ["Model alone, no exemplars", `${fmt(ic.reference.mcc)} [${fmt(ic.reference.ci[0])}, ${fmt(ic.reference.ci[1])}]`, "—", "—", "77", "0%"],
          ...ic.arms.map((a) => [a.label, `${fmt(a.mcc)} [${fmt(a.ci[0])}, ${fmt(a.ci[1])}]`, `${sgn(a.delta)} ${ci3(a.deltaCi)}`, a.excludesZero ? "yes (worse)" : "no", a.medianTokens ?? "—", pct(a.fractionOver256, 0)]),
          ...ic.knn.map((k) => [k.label, `${fmt(k.mcc)} [${fmt(k.ci[0])}, ${fmt(k.ci[1])}]`, "not a paired arm", "—", "—", "—"])
        ]} />}
    >
      <DeltaBars rows={rows} xLabel="Change in MCC vs the model alone (95% CI); left of zero is worse" ariaLabel="Change in MCC for each in-context and blend arm, all negative" />
      <Legend items={[{ id: "e", label: "exemplars in the prompt", color: COLORS.v1 }, { id: "b", label: "model score + kNN vote blend", color: COLORS.zeroshot }]} />
    </ChartFrame>
  );
}

function Prefilter({ data }: { data: Bench }) {
  const pf = data.didNotWork!.prefilter!;
  const sweep = pf.sweep.filter((r) => r.keepPercent < 100);
  const pts: KeepPoint[] = sweep.map((r) => ({ x: r.keepPercent, y: r.dMcc, ci: r.dMccCi, op: r.keepPercent === pf.operatingPercent, saved: r.workSaved, detail: [["recall of true promoters", pct(r.recall, 1)], ["minutes saved per 1,000 windows", `${r.minutesSavedPer1000[0]?.toFixed(1) ?? "—"} to ${r.minutesSavedPer1000[1]?.toFixed(1) ?? "—"}`]] }));
  return (
    <ChartFrame
      title="Pre-filter trade-off: work saved vs accuracy lost"
      takeaway={<>{pf.verdict} Measured on {pf.model}; the 80% operating point was fixed on dev before the test split was read.</>}
      footnote={<>{pf.set}. {pf.rule} Limits: {pf.limits.join(" ")}</>}
      table={<DataTable caption="Pre-filter sweep on the test split" head={["Windows passed to the model", "MCC (95% CI)", "Change vs scoring all (95% CI)", "Model work saved", "Recall of true promoters"]}
        rows={pf.sweep.map((r) => [`${r.keepPercent}%`, `${fmt(r.mcc)} [${fmt(r.mccCi[0])}, ${fmt(r.mccCi[1])}]`, `${sgn(r.dMcc, 4)} ${ci3(r.dMccCi, 4)}`, pct(r.workSaved, 1), pct(r.recall, 1)])} />}
    >
      <KeepTradeoff points={pts} margin={-0.02} ariaLabel="Change in MCC against the share of windows passed on to the model, with the pre-registered non-inferiority limit" />
    </ChartFrame>
  );
}

// ------------------------------------------------------------------------------------------------ adaptation (workstream C, schema not fixed here)
function Adaptation({ data }: { data: Bench }) {
  const a = data.adaptation!;
  const rows = Object.entries(a).filter(([, v]) => typeof v === "number" || typeof v === "string" || typeof v === "boolean").map(([k, v]) => [k, String(v)]);
  return (
    <ChartFrame title="Local adaptation results" takeaway="Present in this build as raw values from benchmarks/reports/adaptation_eval.json." footnote="A dedicated chart for this file is added once its schema is final; only its top-level values are listed here."
      table={<DataTable caption="Adaptation evaluation values" head={["Key", "Value"]} rows={rows} />}>
      <p className="text-sm text-muted">{rows.length} top-level values; open the data table to read them.</p>
    </ChartFrame>
  );
}
