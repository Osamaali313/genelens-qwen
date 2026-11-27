import { useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { Download, Eraser, FileUp, Play, RefreshCw, ScanLine, Square } from "lucide-react";
import type { EngineStatus } from "../../shared/ipc";
import { HARD_WINDOW_CAP, STRIDE_CHOICES, DEFAULT_MS_PER_WINDOW, SCAN_WINDOW, Status, type PrefilterReport } from "../../shared/scan/types";
import { callRegions, type Region } from "../../shared/scan/regions";
import { estimateTime, formatDuration, perWindowFor, promptFormatOf } from "../../shared/scan/plan";
import { regionsToBed, regionsToCsv, trackToBedGraph, windowsToCsv, type RegionRow, type WindowRows } from "../../shared/scan/export";
import { clampView, fitView, viewOfRegion, type View } from "../../shared/scan/view";
import { toDisplayRange } from "../../shared/scan/tiling";
import { parseFasta, type FastaRecord } from "../../shared/sequence";
import { Bar, Button, Card, Halo, Notice, RESEARCH_NOTICE, Spinner, Stat, ViewHeader, cx } from "../components/ui";
import { ChipGroup } from "../components/charts";
import { ScanTrack } from "../components/ScanTrack";
import { parseBench, type Bench } from "../components/benchSchema";
import { shippedOperatingPoint } from "../components/benchFacts";
import { fmt, pct } from "../components/chartMath";
import { downloadText } from "../components/download";
import { getScanStore, type ScanInput, type ScanStore } from "../components/scanStore";
import { LOW_PREVALENCE_PRECISION, getFastScreen } from "../components/prefilterLoader";

const sgn3 = (x: number) => `${x >= 0 ? "+" : ""}${x.toFixed(3)}`;
const sgn4 = (x: number) => `${x >= 0 ? "+" : ""}${x.toFixed(4)}`;

const int = (n: number) => n.toLocaleString("en-US");
const MAX_REGION_ROWS = 200;
const MAX_TABLE_WINDOWS = 120;

/** Records from pasted text or an opened file: FASTA headers split records, plain text is one anonymous record. */
export function recordsFromText(text: string, defaultName = "Pasted sequence"): { records: ScanInput[]; tooMany: boolean } {
  if (text.includes(">")) {
    const recs: FastaRecord[] = parseFasta(text, HARD_WINDOW_CAP + 1);
    return { records: recs.slice(0, HARD_WINDOW_CAP).map((r) => ({ name: r.id, sequence: r.sequence })), tooMany: recs.length > HARD_WINDOW_CAP };
  }
  return { records: text.trim() ? [{ name: defaultName, sequence: text }] : [], tooMany: false };
}

function EngineNotice({ status, onRetry }: { status: EngineStatus; onRetry: () => Promise<void> | void }) {
  const [busy, setBusy] = useState(false);
  if (status.state === "ready") return null;
  if (status.state === "starting") return <Notice tone="info"><span className="inline-flex items-center gap-2"><Spinner size={15} /> Engine starting: {status.detail}. You can prepare a scan now and start it when the engine is ready.</span></Notice>;
  const isError = status.state === "error";
  return (
    <Notice
      tone={isError ? "error" : "info"}
      action={<Button tone="brand" disabled={busy} className="px-3.5 py-1.5" onClick={async () => { setBusy(true); try { await onRetry(); } finally { setBusy(false); } }}><RefreshCw size={14} aria-hidden /> {isError ? "Retry" : "Start engine"}</Button>}
    >
      <b className="font-semibold">{isError ? "The engine hit an error." : "The engine is not running."}</b>{isError ? ` ${status.detail}.` : ""} You can prepare a scan and see its cost; starting it needs a ready engine.
    </Notice>
  );
}

export function Scan({
  status, incoming, clearIncoming, onRetry, store: storeProp, bench: benchProp, prefilterReport, promptVersion: promptVersionProp
}: {
  status: EngineStatus;
  /** Prompt version of the loaded model (tests pass it; the app reads it from the model list). Decides how the time estimate scales. */
  promptVersion?: string | null;
  /** Records handed over from the Analyze view ("Scan this sequence in 70 bp windows"). */
  incoming?: FastaRecord[] | null;
  clearIncoming?: () => void;
  onRetry?: () => Promise<void> | void;
  store?: ScanStore;
  /** Parsed benchmarks (tests pass it; the app loads it itself). */
  bench?: Bench | null;
  /** Measured trade-off of the optional prefilter (workstream H), shown next to the skipped count when supplied. */
  prefilterReport?: PrefilterReport;
}) {
  const store = storeProp ?? getScanStore();
  const tick = useSyncExternalStore(store.subscribe, store.getSnapshot, store.getSnapshot);
  const runner = store.runner;
  const st = store.settings;
  const [text, setText] = useState("");
  const [note, setNote] = useState<string | null>(null);
  const [exportMsg, setExportMsg] = useState<string | null>(null);
  const [sel, setSel] = useState(0);
  const [views, setViews] = useState<Record<number, View>>({});
  const [raiseOpen, setRaiseOpen] = useState(false);
  const [loadedBench, setLoadedBench] = useState<Bench | null>(null);
  const bench = benchProp !== undefined ? benchProp : loadedBench;
  const op = useMemo(() => (bench ? shippedOperatingPoint(bench) : null), [bench]);
  const ready = status.state === "ready";
  // Opt-in Fast screen (workstream H). null when the bundled file fails validation: the toggle is then not shown.
  const fast = useMemo(() => getFastScreen(), []);
  const prefilterInfo = prefilterReport ?? store.prefilterReport;

  useEffect(() => {
    if (benchProp !== undefined) return;
    let live = true;
    void window.genelens.benchmarks().then((raw) => {
      const r = raw ? parseBench(raw) : null;
      if (live && r && r.ok && r.data.measured) setLoadedBench(r.data);
    }).catch(() => undefined);
    return () => { live = false; };
  }, [benchProp]);

  // Which prompt format the loaded model reads (raw or spaced): the cost estimate scales with it.
  const [loadedVersion, setLoadedVersion] = useState<string | null>(null);
  useEffect(() => {
    if (promptVersionProp !== undefined) return;
    const api = typeof window !== "undefined" ? window.genelens : undefined;
    if (!api || typeof api.listModels !== "function") return;
    let live = true;
    void api.listModels().then((ms) => {
      if (!live) return;
      const m = ms.find((x) => x.id === status.modelId) ?? ms.find((x) => x.selected);
      setLoadedVersion(m ? m.promptVersion : null);
    }).catch(() => undefined);
    return () => { live = false; };
  }, [promptVersionProp, status.modelId, status.state]);
  const version = promptVersionProp !== undefined ? promptVersionProp : loadedVersion;
  const sp = bench?.models?.speed ?? null;
  const pw = perWindowFor(promptFormatOf(version), sp ? { ratio: sp.ratio, low: sp.low, high: sp.high } : null);
  const secText = (ms: number) => (pw.scaled ? (ms / 1000).toFixed(1) : String(ms / 1000));
  const pwText = `${secText(pw.low)} to ${secText(pw.high)} s per window`;

  useEffect(() => {
    if (incoming && incoming.length) {
      setSel(0); setViews({}); setNote(null);
      store.setInputs(incoming.map((r) => ({ name: r.id, sequence: r.sequence })));
      clearIncoming?.();
    }
  }, [incoming]); // eslint-disable-line react-hooks/exhaustive-deps

  function load(records: ScanInput[], tooMany: boolean) {
    setSel(0); setViews({}); setExportMsg(null);
    if (!records.length) { setNote("No sequences found."); return; }
    setNote(tooMany ? `The input has more than ${int(HARD_WINDOW_CAP)} records: only the first ${int(HARD_WINDOW_CAP)} were loaded. Split the file to scan the rest.` : null);
    store.setInputs(records);
    setText("");
  }
  async function openFile() {
    try {
      const f = await window.genelens.openFasta();
      if (!f) return;
      const { records, tooMany } = recordsFromText(f.text, f.name);
      load(records, tooMany);
    } catch (e) { setNote((e as Error).message); }
  }

  const counts = runner.counts;
  const phase = runner.phase;
  const plan = store.plan;
  const verdict = store.verdict;
  const locked = !(phase === "idle" || phase === "ready");
  const prog = runner.progress();
  const hasInputs = store.inputs.length > 0;
  const live = phase === "running" || phase === "cancelling";
  const scoredAny = counts.scored > 0;

  const toScore = counts.pending + counts.errors;
  const est = estimateTime(toScore, pw, store.measured?.msPerWindow ?? null);
  const perStrand = plan ? plan.windowsPerStrand : 0;

  // ---- results for the selected record
  const ri = Math.min(sel, Math.max(0, runner.records.length - 1));
  const rec = runner.records[ri];
  const strandsData = useMemo(() => {
    if (!rec) return [];
    return rec.strands.map((sd, si) => ({
      id: sd.strand,
      track: runner.track(ri, si, st.aggregation),
      skipped: store.prefilter ? runner.statusTrack(ri, si, Status.SkippedPrefilter) : undefined,
      regions: callRegions(runner.windowTrack(ri, si), st.threshold, st.minWidth, st.mergeGap)
    }));
  }, [tick, ri, rec, st.threshold, st.minWidth, st.mergeGap, st.aggregation]); // eslint-disable-line react-hooks/exhaustive-deps
  const view = rec ? clampView(views[ri] ?? fitView(rec.length), rec.length) : { from: 0, to: 0 };

  const regionRows: { strand: "+" | "-"; region: Region }[] = useMemo(
    () => strandsData.flatMap((s) => s.regions.map((region) => ({ strand: s.id, region }))).sort((a, b) => a.region.start - b.region.start),
    [strandsData]
  );
  const scoredInRecord = rec ? rec.strands.reduce((a, sd) => a + sd.status.reduce((n, s) => n + (s === Status.Scored ? 1 : 0), 0), 0) : 0;
  const windowsAbove = rec ? rec.strands.reduce((a, sd) => { let n = 0; for (let i = 0; i < sd.scores.length; i++) if (sd.scores[i]! >= st.threshold) n++; return a + n; }, 0) : 0;

  const tableRows = useMemo(() => {
    if (!rec) return [] as (string | number)[][];
    const rows: (string | number)[][] = [];
    const lo = (() => { // first window that reaches into the view (starts are sorted)
      let a = 0, b = rec.starts.length;
      while (a < b) { const m = (a + b) >> 1; if (rec.starts[m]! + SCAN_WINDOW <= view.from) a = m + 1; else b = m; }
      return a;
    })();
    for (let i = lo; i < rec.starts.length && rec.starts[i]! < view.to && rows.length < MAX_TABLE_WINDOWS * rec.strands.length; i++) {
      for (const sd of rec.strands) {
        const s = rec.starts[i]!;
        const sc = sd.scores[i]!;
        const stt = sd.status[i]!;
        rows.push([`${int(s + 1)} to ${int(s + SCAN_WINDOW)}`, sd.strand, Number.isNaN(sc) ? (stt === Status.SkippedN ? "skipped (N)" : stt === Status.SkippedPrefilter ? "skipped (prefilter)" : stt === Status.Error ? "error" : "not scored") : sc.toFixed(4), Number.isNaN(rec.gc[i]!) ? "n/a" : `${(rec.gc[i]! * 100).toFixed(1)}%`]);
      }
    }
    return rows;
  }, [tick, rec, view.from, view.to]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- exports (built in the renderer; no IPC)
  function allRegionRows(): { rows: RegionRow[]; bed: string } {
    const rows: RegionRow[] = [];
    let bed = "";
    runner.records.forEach((r, i) => r.strands.forEach((sd, si) => {
      const regs = callRegions(runner.windowTrack(i, si), st.threshold, st.minWidth, st.mergeGap);
      bed += regionsToBed(r.name, regs, sd.strand);
      for (const region of regs) rows.push({ record: r.name, strand: sd.strand, region });
    }));
    return { rows, bed };
  }
  function doExport(kind: "bed" | "regionsCsv" | "bedgraph+" | "bedgraph-" | "windowsCsv") {
    let name = "", body = "", mime = "text/plain", lines = 0;
    if (kind === "bed") { const { bed } = allRegionRows(); name = "genelens_scan_regions.bed"; body = bed; lines = body ? body.trim().split("\n").length : 0; }
    else if (kind === "regionsCsv") { const { rows } = allRegionRows(); name = "genelens_scan_regions.csv"; body = regionsToCsv(rows); mime = "text/csv"; lines = rows.length; }
    else if (kind === "windowsCsv") {
      const blocks: WindowRows[] = [];
      runner.records.forEach((r) => r.strands.forEach((sd) => blocks.push({ record: r.name, strand: sd.strand, window: SCAN_WINDOW, starts: r.starts, scores: sd.scores, status: sd.status, gc: r.gc, nFraction: r.nFraction, prefilterScore: sd.prefilterScore })));
      name = "genelens_scan_windows.csv"; body = windowsToCsv(blocks); mime = "text/csv"; lines = blocks.reduce((a, b) => a + b.starts.length, 0);
    } else {
      const si = kind === "bedgraph+" ? 0 : 1;
      name = `genelens_scan_track_${si === 0 ? "forward" : "reverse"}.bedgraph`;
      body = runner.records.map((r, i) => (r.strands[si] ? trackToBedGraph(r.name, runner.track(i, si, st.aggregation)) : "")).join("");
      lines = body ? body.trim().split("\n").length : 0;
    }
    downloadText(name, body, mime);
    setExportMsg(`Download started: ${name} (${int(lines)} ${kind === "bed" || kind === "regionsCsv" ? "regions" : kind === "windowsCsv" ? "windows" : "intervals"}). A save dialog may appear.`);
  }

  const th = "px-3 py-2 font-semibold";
  const cellN = "px-3 py-1.5 tabular-nums";
  const lockedHint = locked ? "Locked while a scan exists: clear it to change." : undefined;

  return (
    // "relative" makes this scroller the containing block of the sr-only (absolutely positioned) captions and live regions inside it,
    // so they are clipped with the scroll area instead of stretching the document (measured: scrollHeight 2750 vs a 578 px viewport).
    <div className="relative h-full overflow-y-auto px-4 py-6 min-[1100px]:px-8">
      <div className="mx-auto w-full max-w-[980px] space-y-4">
        <ViewHeader title="Scan long sequences">
          <Button onClick={() => void openFile()} disabled={live}><FileUp size={16} aria-hidden /> Open FASTA</Button>
          <Button tone="ghost" disabled={live || (!hasInputs && !text)} onClick={() => { store.clear(); setText(""); setNote(null); setExportMsg(null); setSel(0); setViews({}); }}><Eraser size={16} aria-hidden /> Clear</Button>
        </ViewHeader>

        <p className="text-sm leading-relaxed text-[#2c4139]">
          GeneLens is a specialist, not a general chatbot. This view is a prototype of the long-sequence pipeline it is growing into: any sequence (a gene, a locus, a contig) is cut into overlapping {SCAN_WINDOW} bp windows, the exact length the model was trained on, and each window is scored by the fine-tuned model on this computer.
        </p>

        <Notice tone="warn">
          <b className="font-semibold">Read the scores with care.</b> The model was trained and tested on balanced {SCAN_WINDOW} bp windows (50% promoters). A genome scan has far fewer promoters, so expect many false positives.
          Scores are uncalibrated model preferences, not probabilities, and this scan is <b className="font-semibold">not validated at genome scale</b>.
          {op && <> On the balanced benchmark the shipped model at 0.5 had precision {fmt(op.precision, 2)} and recall {fmt(op.recall, 2)}, and {pct(op.falsePositiveRate)} of non-promoter windows scored 0.5 or higher.</>} {RESEARCH_NOTICE}
        </Notice>

        <EngineNotice status={status} onRetry={onRetry ?? (() => undefined)} />

        {/* ---------------------------------------------------------------- setup */}
        <Halo>
          <Card className="space-y-4 p-5">
            <div className="flex items-start gap-3">
              <span className="grid h-10 w-10 shrink-0 place-items-center rounded-full bg-emerald-brand text-[#04281c]"><ScanLine size={20} aria-hidden /></span>
              <p className="text-sm leading-relaxed text-muted">
                {hasInputs
                  ? `${int(store.inputs.length)} record${store.inputs.length === 1 ? "" : "s"} loaded, ${int(plan ? plan.records.reduce((a, r) => a + r.length, 0) : 0)} bp in total. Sequences of any length are accepted; windows are exactly ${SCAN_WINDOW} bp and are never padded.`
                  : `Paste a sequence or FASTA of any length (several records are scanned one by one), or open a FASTA file (up to 16 MB). Windows are exactly ${SCAN_WINDOW} bp and are never padded.`}
              </p>
            </div>
            {!hasInputs && (
              <div>
                <textarea
                  aria-label="Scan sequence input" value={text} onChange={(e) => setText(e.target.value)} rows={5}
                  className="w-full resize-y rounded-xl border border-line bg-mint-50 p-3 font-mono text-[13px] outline-none transition-shadow focus-visible:ring-2 focus-visible:ring-[#0a8a62]/60"
                  placeholder={">my_locus\nACGT... (any length, A/C/G/T/N)"}
                />
                <Button className="mt-3" tone="brand" disabled={!text.trim()} onClick={() => { const { records, tooMany } = recordsFromText(text); load(records, tooMany); }}>Prepare scan</Button>
              </div>
            )}

            <div className="grid gap-x-8 gap-y-3 min-[900px]:grid-cols-2" aria-label="Scan settings" role="group" title={lockedHint}>
              <div>
                <div className="mb-1 text-xs font-semibold">Stride between windows (bases)</div>
                <ChipGroup<string>
                  label="Stride" value={String(st.stride)} onChange={(v) => store.update({ stride: Number(v) })}
                  options={STRIDE_CHOICES.map((s) => ({ id: String(s), label: s === 70 ? "70 (no overlap)" : s === 35 ? "35 (50% overlap, default)" : String(s) }))}
                />
                <p className="-mt-1 text-[11.5px] text-muted">Smaller strides overlap more windows: finer positions, proportionally more time. The last window is right-aligned so no base is dropped.</p>
              </div>
              <div className="space-y-2">
                <label className="flex cursor-pointer items-start gap-2 text-sm">
                  <input type="checkbox" className="mt-1 accent-[#0a8a62]" checked={st.reverseComplement} disabled={locked} onChange={(e) => store.update({ reverseComplement: e.target.checked })} aria-label="Also scan the reverse complement" />
                  <span><b className="font-semibold">Also scan the reverse complement</b> (a separate second pass: promoter orientation matters, and the benchmark windows are strand-oriented). <b className="font-semibold">It doubles the cost.</b></span>
                </label>
                <label className="flex flex-wrap items-center gap-2 text-sm">
                  Skip windows with more than
                  <select aria-label="Maximum N fraction per window" disabled={locked} value={String(st.maxNFraction)} onChange={(e) => store.update({ maxNFraction: Number(e.target.value) })} className="rounded-lg border border-line bg-white px-2 py-1 text-sm">
                    <option value="0">0% N (any N)</option>
                    <option value="0.05">5% N (default)</option>
                    <option value="0.1">10% N</option>
                  </select>
                  <span className="text-[11.5px] text-muted">Skipped windows are counted and listed, never dropped silently. At 5% N the model's accuracy barely moved in the measured control.</span>
                </label>
              </div>
              {fast && (
                <div className="rounded-xl border border-line bg-mint-50 p-3 min-[900px]:col-span-2" aria-label="Fast screen (optional)">
                  <label className="flex cursor-pointer items-start gap-2 text-sm">
                    <input
                      type="checkbox" className="mt-1 accent-[#0a8a62]" checked={!!store.prefilter} disabled={locked} aria-label="Fast screen (k-mer prefilter)"
                      onChange={(e) => store.setPrefilter(e.target.checked ? fast.prefilter : undefined, e.target.checked ? fast.report : undefined)}
                    />
                    <span><b className="font-semibold">Fast screen (k-mer prefilter)</b>, optional and off by default. A quick classical model skips windows it finds unlikely, so the language model sees fewer of them.</span>
                  </label>
                  <details className="mt-1 pl-6" open={!!store.prefilter}>
                    <summary className="cursor-pointer text-[12.5px] font-semibold text-emerald-ink">Measured trade-off and caveats (read before enabling)</summary>
                  <ul className="mt-1 list-disc space-y-1 pl-5 text-[12.5px] leading-snug text-[#2c4139]">
                    <li>At its pre-registered setting (keeps 80% of windows, threshold {fast.prefilter.threshold.toFixed(5)}) it skipped <b className="font-semibold">{pct(fast.point.test.llmWorkSaved)}</b> of the model's work on the balanced benchmark, kept <b className="font-semibold">{pct(fast.point.test.recallTruePromoters)}</b> of true promoters, and changed end-to-end test MCC by <b className="font-semibold">{sgn3(fast.point.test.deltaMcc)}</b> (95% CI {sgn3(fast.point.test.deltaMccCi95[0])} to {sgn3(fast.point.test.deltaMccCi95[1])}).</li>
                    <li>Only this preset is offered. More aggressive settings are not recommended{fast.keep60 && fast.keep20 ? <>: keeping 60% of windows cost {sgn4(fast.keep60.test.deltaMcc)} MCC (a clear loss), and keeping 20% kept only {pct(fast.keep20.test.recallTruePromoters)} of true promoters</> : ""}.</li>
                    <li>It does <b className="font-semibold">not improve precision</b> at realistic low promoter prevalence. Precision at 80% recall, model alone vs with the fast screen, at {LOW_PREVALENCE_PRECISION.prevalence.join(" / ")} prevalence: {LOW_PREVALENCE_PRECISION.llmAlone.join(" / ")} vs {LOW_PREVALENCE_PRECISION.withFastScreen.join(" / ")}.</li>
                    <li>The larger saving at 0.5% prevalence ({LOW_PREVALENCE_PRECISION.savingAt0_5pct}) assumes genomic background behaves like the benchmark's negative windows, which is <b className="font-semibold">unmeasured</b>; it was also not measured on reverse-complement windows. Skipped windows are counted and shown as "skipped by prefilter", never as a score of zero.</li>
                  </ul>
                  </details>
                </div>
              )}
            </div>
          </Card>
        </Halo>

        {note && <Notice tone="warn">{note}</Notice>}
        {store.prepareError && <Notice tone="error">{store.prepareError}</Notice>}
        {plan && plan.refusals.length > 0 && !store.prepareError && (
          <Notice tone="warn">
            {plan.refusals.length} record{plan.refusals.length === 1 ? " is" : "s are"} shorter than one {SCAN_WINDOW} bp window and will not be scanned (windows are never padded): {plan.refusals.slice(0, 3).map((r) => r.split(":")[0]).join(", ")}{plan.refusals.length > 3 ? ` and ${plan.refusals.length - 3} more` : ""}.
          </Notice>
        )}
        {runner.records.some((r) => r.replacedByN > 0) && (
          <Notice tone="info">{int(runner.records.reduce((a, r) => a + r.replacedByN, 0))} characters that are not A, C, G, T or N (for example IUPAC codes) were treated as N.</Notice>
        )}

        {/* ---------------------------------------------------------------- cost before running */}
        {plan && !store.prepareError && runner.records.length > 0 && (
          <Halo>
            <Card className="space-y-3 p-5">
              <h2 className="text-base font-semibold">{phase === "ready" ? "Cost before you run" : "Scan size"}</h2>
              <div className="grid grid-cols-2 gap-3 min-[900px]:grid-cols-4">
                <Stat label="Windows to consider" value={int(plan.totalWindows)} hint={`${int(perStrand)} per strand x ${plan.strands.length} strand${plan.strands.length === 1 ? "" : "s"}`} />
                <Stat label="Skipped before scoring" value={int(counts.skippedN + counts.skippedPrefilter)} hint={`${int(counts.skippedN)} too many N${store.prefilter ? `, ${int(counts.skippedPrefilter)} by prefilter` : ""}`} />
                <Stat label="Windows for the model" value={int(toScore + counts.scored)} hint={`${int(counts.scored)} already scored`} />
                <Stat label="Predicted time" value={phase === "ready" || toScore > 0 ? `${formatDuration(est.lowMs)} to ${formatDuration(est.highMs)}` : "done"} hint={pwText} />
              </div>
              <ul className="list-disc space-y-1 pl-5 text-sm leading-relaxed text-muted">
                <li>Windows per record = ceil((length - {SCAN_WINDOW}) / stride) + 1, so a 2,100 bp sequence has 59 windows at stride 35. Coordinates are 0-based half-open inside the app and in BED files, and shown 1-based inclusive.</li>
                <li>Time per window is measured on CPU (4 threads): {DEFAULT_MS_PER_WINDOW.low / 1000} s in the engine evaluation, {DEFAULT_MS_PER_WINDOW.high / 1000} s in a later run on a loaded machine (raw-input model). {pw.format === "spaced"
                  ? (pw.scaled && pw.ratio
                    ? <>The loaded model reads <b className="font-semibold">spaced input</b> (one token per base, about 1.4x more prompt tokens), measured at {pw.ratio.ratio.toFixed(2)}x the time per window (range {pw.ratio.low.toFixed(2)}x to {pw.ratio.high.toFixed(2)}x over two back-to-back pairs on a shared machine), so the range above is scaled to {pwText}. </>
                    : <>The loaded model reads spaced input, which costs more time per window, but no measured speed ratio is bundled, so the range above is NOT scaled and may be too low. </>)
                  : pw.format === "unknown" && version ? <>The loaded model's input format is unknown (import its manifest), so the range is the raw-input one and may be too low for a spaced model. </> : null}{store.measured ? <>This session measured <b className="font-semibold">{(store.measured.msPerWindow / 1000).toFixed(2)} s per window</b> over {int(store.measured.windows)} windows, so the same scan would take about {formatDuration(est.measuredMs ?? 0)}.</> : "Nothing has been measured in this session yet; the range above is the only estimate."}</li>
                {plan.strands.length > 1 && <li><b className="font-semibold">Reverse-complement pass included:</b> {int(perStrand)} more windows and about twice the time of a forward-only scan.</li>}
                {store.prefilter && (
                  <li>Prefilter <b className="font-semibold">{store.prefilter.id}</b> (threshold {store.prefilter.threshold}) skipped {int(counts.skippedPrefilter)} windows; the language model is not asked about them.{" "}
                    {prefilterInfo ? <>Measured trade-off ({prefilterInfo.source}): {pct(prefilterInfo.recall)} of true promoter windows still reach the model{prefilterInfo.fractionSkipped !== undefined ? `, ${pct(prefilterInfo.fractionSkipped)} of windows skipped on the balanced benchmark` : ""}.</> : "No measured recall trade-off is bundled for this prefilter."}
                    {counts.skippedPrefilter > 0 && <> Skipped windows are marked "skipped by prefilter" (not scored, not zero) in the track and the exports. Estimated model time saved by this scan's {int(counts.skippedPrefilter)} skipped windows: about {formatDuration(counts.skippedPrefilter * (store.measured?.msPerWindow ?? pw.low))}{store.measured ? " at the measured speed" : ` at ${secText(pw.low)} s per window`} (an estimate).</>}</li>
                )}
              </ul>

              {verdict && verdict.kind === "needs-confirmation" && (
                <Notice
                  tone="warn"
                  action={!raiseOpen ? <Button className="px-3.5 py-1.5" onClick={() => setRaiseOpen(true)}>Raise the cap...</Button> : undefined}
                >
                  {verdict.message}
                  {raiseOpen && (
                    <span className="mt-2 block">
                      Confirm: raise the cap to {int(verdict.raiseTo)} windows (hard maximum {int(HARD_WINDOW_CAP)}). At {pwText} this scan takes about {formatDuration(est.lowMs)} to {formatDuration(est.highMs)}.
                      <span className="mt-2 flex flex-wrap gap-2">
                        <Button tone="brand" className="px-3.5 py-1.5" onClick={() => { store.confirmCap(); setRaiseOpen(false); }}>Yes, raise the cap</Button>
                        <Button className="px-3.5 py-1.5" onClick={() => setRaiseOpen(false)}>Keep the default cap</Button>
                      </span>
                    </span>
                  )}
                </Notice>
              )}
              {store.capRaisedTo !== null && store.capRaisedTo > 20_000 && <p className="text-xs text-muted">Cap raised by you to {int(store.capRaisedTo)} windows for this scan.</p>}

              {(phase === "ready" || phase === "paused" || phase === "error") && (
                <div className="flex flex-wrap items-center gap-2">
                  <Button tone="brand" disabled={!ready || !verdict || verdict.kind !== "ok" || toScore === 0} onClick={() => void store.start()}>
                    <Play size={16} aria-hidden /> {phase === "ready" ? "Start scan" : "Resume scan"}
                  </Button>
                  {!ready && <span className="text-xs text-muted">The engine must be ready to start.</span>}
                </div>
              )}
            </Card>
          </Halo>
        )}

        {/* ---------------------------------------------------------------- progress */}
        {(live || phase === "paused" || phase === "error" || phase === "finished") && (
          <Card className="space-y-3 px-5 py-4">
            <div className="flex flex-wrap items-center gap-2.5">
              <h2 className="mr-auto text-base font-semibold">
                {phase === "running" ? <span className="inline-flex items-center gap-2"><Spinner size={16} /> Scanning on this computer</span> : phase === "cancelling" ? "Cancelling" : phase === "paused" ? "Paused" : phase === "error" ? "Stopped by an error" : "Scan finished"}
              </h2>
              <Button disabled={phase !== "running"} onClick={() => void store.cancel()}><Square size={16} aria-hidden /> Cancel</Button>
            </div>
            <Bar value={counts.scored + toScore > 0 ? counts.scored / (counts.scored + toScore) : 0} label={`${counts.scored} of ${counts.scored + toScore} windows scored`} />
            <div role="status" className="grid grid-cols-2 gap-x-6 gap-y-1 text-sm min-[900px]:grid-cols-4" aria-live="polite">
              <div><span className="text-xs text-muted">Scored</span><div className="font-mono font-semibold">{int(counts.scored)} / {int(counts.scored + toScore)}</div></div>
              <div><span className="text-xs text-muted">Speed</span><div className="font-mono">{prog.recentMsPerWindow !== null ? `${(prog.recentMsPerWindow / 1000).toFixed(2)} s per window` : prog.runMsPerWindow !== null ? `${(prog.runMsPerWindow / 1000).toFixed(2)} s per window` : "measuring..."}</div></div>
              <div><span className="text-xs text-muted">Time left</span><div className="font-mono">{live ? (prog.etaMs !== null ? `about ${formatDuration(prog.etaMs)}` : "estimating...") : phase === "finished" ? "none" : "-"}</div></div>
              <div><span className="text-xs text-muted">Skipped / errors</span><div className="font-mono">{int(counts.skippedN)} N, {int(counts.skippedPrefilter)} prefilter, {int(counts.errors)} errors</div></div>
            </div>
            {runner.message && <p className={cx("text-sm", phase === "error" ? "text-danger" : "text-[#2c4139]")}>{runner.message}</p>}
            {phase === "cancelling" && <p className="text-sm text-muted">Finishing the windows already in flight; scored windows are kept and Resume continues from where it stopped.</p>}
          </Card>
        )}

        {/* ---------------------------------------------------------------- results */}
        {scoredAny && rec && (
          <>
            <Card className="space-y-3 p-5">
              <div className="flex flex-wrap items-center gap-3">
                <h2 className="mr-auto text-base font-semibold">Regions at your threshold</h2>
                {runner.records.length > 1 && (
                  <label className="flex items-center gap-2 text-sm">Record
                    <select aria-label="Record" value={ri} onChange={(e) => setSel(Number(e.target.value))} className="max-w-[16rem] rounded-lg border border-line bg-white px-2 py-1 text-sm">
                      {runner.records.map((r, i) => <option key={i} value={i}>{r.name} ({int(r.length)} bp)</option>)}
                    </select>
                  </label>
                )}
              </div>
              <div className="grid gap-x-8 gap-y-3 min-[900px]:grid-cols-[1.4fr_1fr]">
                <div>
                  <label className="flex items-center gap-3 text-sm" htmlFor="scan-threshold">
                    <span className="font-semibold">Score threshold</span>
                    <input
                      id="scan-threshold" type="range" min={0} max={1} step={0.01} value={st.threshold} aria-label="Score threshold"
                      onChange={(e) => store.update({ threshold: Number(e.target.value) })} className="min-w-0 flex-1 accent-[#0a8a62]"
                    />
                    <span className="w-12 text-right font-mono text-base font-semibold">{st.threshold.toFixed(2)}</span>
                    <button type="button" className="rounded-md px-2 py-0.5 text-xs font-medium text-emerald-ink hover:bg-mint-100" onClick={() => store.update({ threshold: 0.5 })} disabled={st.threshold === 0.5}>Reset to 0.50</button>
                  </label>
                  <p className="mt-2 text-xs leading-relaxed text-muted">
                    A window is called when its score is at or above the threshold. The score is an <b className="font-semibold">uncalibrated model preference</b>, so the threshold has to be tuned, not trusted.
                    {op ? <> On the balanced benchmark, 0.50 gave precision {fmt(op.precision, 2)} and recall {fmt(op.recall, 2)}. Real sequence has far fewer promoters than that benchmark, so precision will be lower here: raise the threshold to trade recall for fewer false calls.</> : " Real sequence has far fewer promoters than the training benchmark, so expect many false calls: raise the threshold to trade recall for fewer of them."}
                  </p>
                </div>
                <div className="space-y-2 text-sm">
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
                    <label className="flex items-center gap-2">Min width (bp)
                      <input type="number" min={1} max={100000} aria-label="Minimum region width in bases" value={st.minWidth} onChange={(e) => store.update({ minWidth: Math.max(1, Math.floor(Number(e.target.value) || 1)) })} className="w-20 rounded-lg border border-line bg-white px-2 py-1 font-mono text-sm" />
                    </label>
                    <label className="flex items-center gap-2">Merge gap (bp)
                      <input type="number" min={0} max={100000} aria-label="Merge gap in bases" value={st.mergeGap} onChange={(e) => store.update({ mergeGap: Math.max(0, Math.floor(Number(e.target.value) || 0)) })} className="w-20 rounded-lg border border-line bg-white px-2 py-1 font-mono text-sm" />
                    </label>
                  </div>
                  <div>
                    <div className="mb-1 text-xs font-semibold">Line shown in the track</div>
                    <ChipGroup<string> label="Track aggregation" value={st.aggregation} onChange={(v) => store.update({ aggregation: v as "mean" | "max" })} options={[{ id: "max", label: "max of overlapping windows" }, { id: "mean", label: "mean of overlapping windows" }]} />
                  </div>
                </div>
              </div>
              <p className="text-sm" aria-live="polite">
                <b className="font-semibold">{int(regionRows.length)}</b> region{regionRows.length === 1 ? "" : "s"} in {rec.name}: {int(windowsAbove)} of {int(scoredInRecord)} scored windows ({scoredInRecord ? pct(windowsAbove / scoredInRecord) : "-"}) are at or above {st.threshold.toFixed(2)}. Regions are merged windows at or above the threshold; the line above is for viewing.
              </p>
            </Card>

            <Halo>
              <ScanTrack
                recordName={rec.name} length={rec.length} strands={strandsData} gc={runner.gcTrack(ri)} threshold={st.threshold}
                view={view} onView={(v) => setViews((m) => ({ ...m, [ri]: v }))} aggregation={st.aggregation} tableRows={tableRows}
                tableNote={tableRows.length >= MAX_TABLE_WINDOWS ? `The table lists the first ${MAX_TABLE_WINDOWS} windows of this view; zoom in or export the per-window CSV for all.` : undefined}
                takeaway={<>{live ? "Partial result while the scan runs. " : ""}At threshold {st.threshold.toFixed(2)}, {int(windowsAbove)} of {int(scoredInRecord)} scored windows qualify and merge into {int(regionRows.length)} region{regionRows.length === 1 ? "" : "s"}. In a real scan most of these are expected to be false positives.</>}
              />
            </Halo>

            <Card className="overflow-hidden">
              <div className="flex items-center justify-between gap-2 border-b border-line px-4 py-2.5">
                <h2 className="text-base font-semibold">Regions table</h2>
                <span className="text-xs text-muted">{int(regionRows.length)} region{regionRows.length === 1 ? "" : "s"}{regionRows.length > MAX_REGION_ROWS ? `, first ${MAX_REGION_ROWS} shown (all are in the exports)` : ""}</span>
              </div>
              {regionRows.length === 0 ? (
                <p className="px-4 py-4 text-sm text-muted">No window reaches {st.threshold.toFixed(2)} with the current width and merge settings. Lower the threshold to see more.</p>
              ) : (
                <div className="max-h-[320px] overflow-auto">
                  <table className="w-full text-left text-sm">
                    <caption className="sr-only">Called regions of {rec.name}</caption>
                    <thead className="sticky top-0 bg-mint-50 text-xs text-muted">
                      <tr><th className={th}>Start-end (1-based)</th><th className={th}>Strand</th><th className={th}>Width (bp)</th><th className={th}>Max score</th><th className={th}>Mean score</th><th className={th}>Windows</th><th className={th}><span className="sr-only">Show</span></th></tr>
                    </thead>
                    <tbody>
                      {regionRows.slice(0, MAX_REGION_ROWS).map(({ strand, region: r }, i) => {
                        const d = toDisplayRange(r.start, r.end);
                        return (
                          <tr key={i} className="border-t border-line transition-colors hover:bg-mint-50/70">
                            <td className={cx(cellN, "font-mono")}>{int(d.first)}-{int(d.last)}</td>
                            <td className="px-3 py-1.5">{strand}</td>
                            <td className={cellN}>{int(r.end - r.start)}</td>
                            <td className={cx(cellN, "font-mono")}>{r.maxScore.toFixed(4)}</td>
                            <td className={cx(cellN, "font-mono")}>{r.meanScore.toFixed(4)}</td>
                            <td className={cellN}>{r.nWindows}</td>
                            <td className="px-3 py-1.5"><button type="button" className="rounded-md px-2 py-0.5 text-xs font-medium text-emerald-ink hover:bg-mint-100" onClick={() => setViews((m) => ({ ...m, [ri]: viewOfRegion(r.start, r.end, rec.length) }))}>Show</button></td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </Card>

            <Card className="space-y-2 p-5">
              <h2 className="text-base font-semibold">Export</h2>
              <div className="flex flex-wrap gap-2">
                <Button disabled={live} onClick={() => doExport("bed")}><Download size={16} aria-hidden /> Regions (BED)</Button>
                <Button disabled={live} onClick={() => doExport("regionsCsv")}><Download size={16} aria-hidden /> Regions (CSV)</Button>
                <Button disabled={live} onClick={() => doExport("bedgraph+")}><Download size={16} aria-hidden /> Track (bedGraph)</Button>
                {runner.records[0]?.strands[1] && <Button disabled={live} onClick={() => doExport("bedgraph-")}><Download size={16} aria-hidden /> Reverse track (bedGraph)</Button>}
                <Button disabled={live} onClick={() => doExport("windowsCsv")}><Download size={16} aria-hidden /> Per-window scores (CSV)</Button>
              </div>
              <p className="text-xs leading-relaxed text-muted">
                BED is 0-based half-open (its own convention, the same as the app's internal coordinates); CSV carries both 0-based half-open and 1-based inclusive columns.
                The bedGraph holds the per-base track (the {st.aggregation} of overlapping windows), written as non-overlapping intervals because overlapping windows would not be a valid bedGraph; every window's own score is in the CSV. The region exports use the threshold, minimum width and merge gap shown above.
              </p>
              {exportMsg && <p role="status" className="text-sm text-[#2c4139]">{exportMsg}</p>}
            </Card>
          </>
        )}

        <p className="pb-2 text-xs text-muted">{RESEARCH_NOTICE} Scores are uncalibrated model preferences. Nothing leaves this computer.</p>
      </div>
    </div>
  );
}
