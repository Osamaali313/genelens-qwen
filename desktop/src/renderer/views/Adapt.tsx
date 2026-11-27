import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Check, Download, FileUp, Play, ShieldCheck, Square, Trash2, Upload, X } from "lucide-react";
import type {
  AdaptDatasetInfo, AdaptLogEntry, AdaptProgress, AdaptReport, AdaptRunResult, AdaptState, AdaptedScore, EngineStatus, ScoreResult
} from "@shared/ipc";
import type { CalibrationBin, MetricName } from "@shared/adapt/metrics";
import { Bar, Button, Card, Panel, Stat, RESEARCH_NOTICE, cx } from "../components/ui";
import type { AnalysisItem, AnalyzeSlots } from "./Analyze";

/**
 * "Learning loop" (tab label "Learn"): local adaptation of the model's OUTPUTS to the user's own labelled data.
 * Copy rule: never claim the model weights change. What happens is calibration, a learned head on k-mer features, and
 * retrieval of the user's own labelled examples, adopted only if a held-out comparison says it beats the base model.
 */

const STRATEGY_LABEL: Record<string, string> = {
  platt: "Platt calibration", isotonic: "isotonic calibration", knn: "retrieval memory", head: "learned head", "head+knn": "learned head + retrieval memory"
};
export const strategyLabel = (family: string) => STRATEGY_LABEL[family] ?? family;

const f3 = (x: number | null | undefined) => (x === null || x === undefined || Number.isNaN(x) ? "n/a" : x.toFixed(3));
const signed = (x: number | null | undefined) => (x === null || x === undefined || Number.isNaN(x) ? "n/a" : (x >= 0 ? "+" : "") + x.toFixed(3));
function duration(sec: number): string {
  if (sec < 90) return `${Math.round(sec)} s`;
  if (sec < 5400) return `${Math.round(sec / 60)} min`;
  return `${(sec / 3600).toFixed(1)} h`;
}

// ------------------------------------------------------------------------------------------- shared state hook
export function useAdaptState(): AdaptState | null {
  const [state, setState] = useState<AdaptState | null>(null);
  useEffect(() => {
    let alive = true;
    const api = window.genelens;
    if (!api?.adaptState) return;
    void api.adaptState().then((s) => { if (alive) setState(s); }).catch(() => undefined);
    const off = api.onAdaptStateChange((s) => { if (alive) setState(s); });
    return () => { alive = false; off(); };
  }, []);
  return state;
}

// ------------------------------------------------------------------------------------------- header badge
/** Small pill for the app header: shows the active strategy and how many labelled examples it learned from. Renders nothing when none is active. */
export function ActiveProfileBadge({ className }: { className?: string }) {
  const s = useAdaptState();
  return <ActiveProfileBadgeView state={s} className={className} />;
}
export function ActiveProfileBadgeView({ state, className }: { state: AdaptState | null; className?: string }) {
  const a = state?.active;
  if (!a) return null;
  return (
    <span
      className={cx("inline-flex items-center gap-2 rounded-full border border-mint-300 bg-mint-100 px-3 py-1 text-xs font-medium text-emerald-ink", className)}
      title={`Learning loop "${a.name}" is active: outputs are adapted using ${strategyLabel(a.family)} fitted on ${a.learnedFrom} of your labelled examples. The model itself is unchanged.`}
      data-testid="active-profile-badge"
    >
      <span aria-hidden className="h-2 w-2 rounded-full bg-emerald-brand" />
      Learning loop: {strategyLabel(a.family)} · {a.learnedFrom} examples
    </span>
  );
}

// ------------------------------------------------------------------------------------------- single-score note
/** Shows the unadapted model score next to the adapted one, plus the user's closest labelled examples (if any). Renders nothing without an adapted result. */
export function AdaptedScoreNote({ result, showNeighbours = true }: { result: Pick<ScoreResult, "p1" | "label"> & { adapted?: AdaptedScore }; showNeighbours?: boolean }) {
  const a = result.adapted;
  if (!a) return null;
  return (
    <Panel className="p-4" >
      <div data-testid="adapted-note" className="space-y-3 text-sm">
        <div className="grid gap-3 sm:grid-cols-2">
          <div>
            <div className="text-xs uppercase tracking-wide text-muted">Raw model score (unadapted)</div>
            <div className="text-lg font-semibold">p1 = {result.p1.toFixed(3)} <span className="text-sm font-normal text-muted">label {result.label}</span></div>
          </div>
          <div>
            <div className="text-xs uppercase tracking-wide text-muted">Adapted to your data ({strategyLabel(a.strategy.split("-")[0])})</div>
            <div className="text-lg font-semibold">p = {a.p.toFixed(3)} <span className="text-sm font-normal text-muted">label {a.label}</span></div>
          </div>
        </div>
        <div className="text-xs text-muted">Adapted by your learning loop &ldquo;{a.profileName}&rdquo;; it was only adopted because it beat the unadapted model on held-out data of yours. It says nothing beyond what you have labelled. {RESEARCH_NOTICE}</div>
        {showNeighbours && <ClosestExamples result={result} />}
      </div>
    </Panel>
  );
}

/** "Closest labelled examples you gave me": the user's own neighbours behind a retrieval-based adapted score. Renders nothing without any. */
export function ClosestExamples({ result }: { result: { adapted?: AdaptedScore } }) {
  const nb = result.adapted?.neighbours ?? [];
  if (!nb.length) return null;
  return (
    <div data-testid="closest-examples">
      <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted">Closest labelled examples you gave me</div>
      <ul className="space-y-1">
        {nb.map((n, i) => (
          <li key={i} className="flex items-center gap-3 rounded-lg bg-white px-3 py-1.5">
            <code className="min-w-0 flex-1 truncate font-mono text-xs">{n.sequence}</code>
            <span className={cx("rounded-full px-2 py-0.5 text-xs font-semibold", n.label === 1 ? "bg-emerald-brand text-[#04281c]" : "bg-mint-200 text-ink")}>label {n.label}</span>
            <span className="w-14 text-right text-xs tabular-nums text-muted">{(n.similarity * 100).toFixed(0)}% similar</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/**
 * Ready-made props for workstream A's slot contract: `<App slots={learningLoopSlots} />`.
 * Each Analyze slot takes an AnalysisItem. Feedback needs the sequence hash the main process returned with the score, so
 * it appears only for items that were scored through the main process.
 */
export const learningLoopSlots: { headerBadge: ReactNode; analyze: Required<AnalyzeSlots> } = {
  headerBadge: <ActiveProfileBadge />,
  analyze: {
    feedbackSlot: (item: AnalysisItem) => (item.result?.sequenceHash ? <FeedbackControls sequenceHash={item.result.sequenceHash} rawZ={item.result.z ?? 0} /> : null),
    examplesSlot: (item: AnalysisItem) => (item.result ? <ClosestExamples result={item.result} /> : null),
    adaptedScoreSlot: (item: AnalysisItem) => (item.result ? <AdaptedScoreNote result={item.result} showNeighbours={false} /> : null)
  }
};

// ------------------------------------------------------------------------------------------- feedback controls
export type FeedbackVerdict = "correct" | "wrong" | "label";
export interface FeedbackSubmission {
  sequenceHash: string;
  rawZ: number;
  verdict: FeedbackVerdict;
  label?: 0 | 1;
}
/** Default sink: sends the feedback to the main process (local memory). Embedding UIs can pass their own onSubmit. */
export async function submitFeedbackToMain(fb: FeedbackSubmission): Promise<void> {
  await window.genelens.adaptSubmitFeedback({ sequenceHash: fb.sequenceHash, verdict: fb.verdict, ...(fb.label !== undefined ? { label: fb.label } : {}) });
}

/** "Was this right?" buttons for a result card. Needs only the sequence hash and the raw logit; the sequence stays in the main process. */
export function FeedbackControls({ sequenceHash, rawZ, onSubmit = submitFeedbackToMain, className }: {
  sequenceHash: string; rawZ: number; onSubmit?: (fb: FeedbackSubmission) => Promise<void> | void; className?: string;
}) {
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  async function send(verdict: FeedbackVerdict, label?: 0 | 1) {
    setBusy(true);
    try {
      await onSubmit({ sequenceHash, rawZ, verdict, ...(label !== undefined ? { label } : {}) });
      setMsg({ ok: true, text: "Saved to your local memory (this computer only)." });
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    } finally { setBusy(false); }
  }
  return (
    <div className={cx("flex flex-wrap items-center gap-2 text-sm", className)} data-testid="feedback-controls">
      <span className="text-muted">Was this right?</span>
      <Button disabled={busy} onClick={() => void send("correct")} aria-label="Mark this result correct"><Check size={14} /> Correct</Button>
      <Button disabled={busy} onClick={() => void send("wrong")} aria-label="Mark this result wrong"><X size={14} /> Wrong</Button>
      <span className="text-muted">or true label</span>
      <Button disabled={busy} onClick={() => void send("label", 0)}>0</Button>
      <Button disabled={busy} onClick={() => void send("label", 1)}>1</Button>
      {msg && <span role="status" className={cx("text-xs", msg.ok ? "text-emerald-ink" : "text-danger")}>{msg.text}</span>}
    </div>
  );
}

// ------------------------------------------------------------------------------------------- result pieces
const METRIC_ROWS: { key: MetricName; label: string; higherBetter: boolean }[] = [
  { key: "mcc", label: "MCC", higherBetter: true },
  { key: "accuracy", label: "Accuracy", higherBetter: true },
  { key: "auroc", label: "AUROC", higherBetter: true },
  { key: "ece", label: "Calibration error (ECE)", higherBetter: false },
  { key: "brier", label: "Brier score", higherBetter: false },
  { key: "logLoss", label: "Log-loss", higherBetter: false }
];

export function BeforeAfterTable({ report }: { report: AdaptReport }) {
  const g = report.guard;
  if (!g) return null;
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[640px] text-left text-sm" data-testid="before-after">
        <thead className="text-xs uppercase tracking-wide text-muted">
          <tr><th className="py-2 pr-3">Held-out metric ({g.nHoldout} examples)</th><th className="pr-3">Base model [95% CI]</th><th className="pr-3">Adapted [95% CI]</th><th>Change [95% CI]</th></tr>
        </thead>
        <tbody>
          {METRIC_ROWS.map((m) => {
            const d = g.deltas[m.key];
            const excl = d.lo !== null && d.hi !== null && (d.lo > 0 || d.hi < 0);
            const better = excl && (m.higherBetter ? d.delta > 0 : d.delta < 0);
            const worse = excl && !better;
            return (
              <tr key={m.key} className="border-t border-line">
                <td className="py-2 pr-3 font-medium">{m.label}</td>
                <td className="pr-3 tabular-nums">{f3(g.before[m.key])} <span className="text-muted">[{f3(g.before.ci[m.key].lo)}, {f3(g.before.ci[m.key].hi)}]</span></td>
                <td className="pr-3 tabular-nums">{f3(g.after[m.key])} <span className="text-muted">[{f3(g.after.ci[m.key].lo)}, {f3(g.after.ci[m.key].hi)}]</span></td>
                <td className={cx("tabular-nums", better && "font-semibold text-emerald-ink", worse && "font-semibold text-danger")}>
                  {signed(d.delta)} <span className="font-normal text-muted">[{signed(d.lo)}, {signed(d.hi)}]</span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="mt-2 text-xs text-muted">Evaluated once on rows that were not used to fit or to choose the strategy. A change is highlighted only when its paired-bootstrap 95% interval excludes 0.</p>
    </div>
  );
}

/** Reliability diagram: predicted probability vs observed frequency per bin, before (grey) and after (green). Perfect calibration is the diagonal. */
export function ReliabilityDiagram({ before, after }: { before: CalibrationBin[]; after: CalibrationBin[] }) {
  const S = 220, P = 28;
  const x = (v: number) => P + v * (S - 2 * P);
  const y = (v: number) => S - P - v * (S - 2 * P);
  const dots = (bins: CalibrationBin[], fill: string, key: string) =>
    bins.filter((b) => b.count > 0).map((b, i) => <circle key={`${key}${i}`} cx={x(b.meanP)} cy={y(b.meanY)} r={Math.max(2.5, Math.min(7, Math.sqrt(b.count) / 1.5))} fill={fill} fillOpacity={0.8} />);
  return (
    <figure className="m-0">
      <svg viewBox={`0 0 ${S} ${S}`} className="h-56 w-56" role="img" aria-label="Reliability diagram: observed frequency of label 1 against predicted probability, base model versus adapted">
        <rect x={P} y={P} width={S - 2 * P} height={S - 2 * P} fill="none" stroke="#e1eee8" />
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke="#52665f" strokeDasharray="4 3" />
        {dots(before, "#8a9a94", "b")}
        {dots(after, "#0fb883", "a")}
        <text x={S / 2} y={S - 6} textAnchor="middle" fontSize="9" fill="#52665f">predicted probability</text>
        <text x={9} y={S / 2} textAnchor="middle" fontSize="9" fill="#52665f" transform={`rotate(-90 9 ${S / 2})`}>observed frequency</text>
      </svg>
      <figcaption className="flex gap-3 text-xs text-muted"><span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-[#8a9a94]" />base</span><span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-emerald-deep" />adapted</span><span>dashed = perfectly calibrated</span></figcaption>
    </figure>
  );
}

function CandidateTable({ report }: { report: AdaptReport }) {
  if (!report.candidates.length) return null;
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[520px] text-left text-sm">
        <thead className="text-xs uppercase tracking-wide text-muted"><tr><th className="py-1 pr-3">Strategy tried</th><th className="pr-3">Cross-validated log-loss</th><th className="pr-3">Cross-validated MCC</th><th /></tr></thead>
        <tbody>
          {report.baseOof && <tr className="border-t border-line text-muted"><td className="py-1 pr-3">base model (no change)</td><td className="pr-3 tabular-nums">{f3(report.baseOof.logLoss)}</td><td className="pr-3 tabular-nums">{f3(report.baseOof.mcc)}</td><td /></tr>}
          {report.candidates.map((c) => (
            <tr key={c.spec.id} className={cx("border-t border-line", report.selected?.id === c.spec.id && "bg-mint-50 font-medium")}>
              <td className="py-1 pr-3">{c.spec.id}</td><td className="pr-3 tabular-nums">{f3(c.oof.logLoss)}</td><td className="pr-3 tabular-nums">{f3(c.oof.mcc)}</td>
              <td className="text-xs text-emerald-ink">{report.selected?.id === c.spec.id ? "chosen without looking at the held-out rows" : ""}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ResultCard({ run }: { run: AdaptRunResult }) {
  const g = run.report.guard;
  const adopted = run.adopted;
  return (
    <Card className="space-y-4 p-6" >
      <div data-testid="result-card" className={cx("rounded-xl px-4 py-3 text-sm font-medium", adopted ? "bg-mint-100 text-emerald-ink" : "bg-[#fff4e5] text-[#7a4a00]")}>
        {run.report.status === "refused" ? run.report.refusal : adopted ? run.message : "No improvement found, keeping the base model."}
        {!adopted && run.report.status !== "refused" && <div className="mt-1 font-normal">The change was not clearly better than the unadapted model on held-out data, so nothing was changed.</div>}
      </div>
      {g && run.report.split && (
        <>
          <div className="grid gap-3 sm:grid-cols-4">
            <Stat label="Labelled examples" value={run.report.nRows} hint={`${run.report.nPos} positive, ${run.report.nNeg} negative`} />
            <Stat label="Fitted on" value={run.report.split.fitRows} hint="70%, overlapping windows kept together" />
            <Stat label="Held-out test" value={run.report.split.holdoutRows} hint="never used to fit or choose" />
            <Stat label="Strategy" value={<span className="text-base">{run.report.selected ? strategyLabel(run.report.selected.family) : "none"}</span>} hint={run.report.selected?.id} />
          </div>
          <div className="flex flex-wrap items-start gap-6">
            <div className="min-w-0 flex-1"><BeforeAfterTable report={run.report} /></div>
            {run.report.holdoutBins && <ReliabilityDiagram before={run.report.holdoutBins.before} after={run.report.holdoutBins.after} />}
          </div>
          <details className="text-sm">
            <summary className="cursor-pointer font-medium">Why this verdict</summary>
            <ul className="mt-2 list-disc space-y-1 pl-5 text-muted">{g.reasons.map((r, i) => <li key={i}>{r}</li>)}</ul>
            <div className="mt-3"><CandidateTable report={run.report} /></div>
            {run.report.selectionNote && <p className="mt-2 text-xs text-muted">{run.report.selectionNote}</p>}
          </details>
        </>
      )}
    </Card>
  );
}

// ------------------------------------------------------------------------------------------- the view
function Section({ n, title, children }: { n: number; title: string; children: ReactNode }) {
  return (
    <section className="space-y-3">
      <h2 className="flex items-center gap-2 text-base font-semibold"><span className="grid h-6 w-6 place-items-center rounded-full bg-emerald-brand text-xs font-bold text-[#04281c]">{n}</span>{title}</h2>
      {children}
    </section>
  );
}

function ConfirmButton({ label, confirmLabel, onConfirm, disabled }: { label: string; confirmLabel: string; onConfirm: () => void; disabled?: boolean }) {
  const [armed, setArmed] = useState(false);
  useEffect(() => { if (!armed) return; const t = setTimeout(() => setArmed(false), 4000); return () => clearTimeout(t); }, [armed]);
  return (
    <Button disabled={disabled} tone={armed ? "brand" : "white"} onClick={() => { if (armed) { setArmed(false); onConfirm(); } else setArmed(true); }}>
      <Trash2 size={14} /> {armed ? confirmLabel : label}
    </Button>
  );
}

export function Adapt({ status }: { status: EngineStatus }) {
  const state = useAdaptState();
  const [text, setText] = useState("");
  const [fileName, setFileName] = useState<string | null>(null);
  const [ds, setDs] = useState<AdaptDatasetInfo | null>(null);
  const [cap, setCap] = useState(300);
  const [progress, setProgress] = useState<AdaptProgress | null>(null);
  const [run, setRun] = useState<AdaptRunResult | null>(null);
  const [log, setLog] = useState<AdaptLogEntry[]>([]);
  const [msg, setMsg] = useState<string | null>(null);
  const [name, setName] = useState("");
  const jobRef = useRef<string | null>(null);

  const busy = !!state?.busy;
  const ready = status.state === "ready";

  useEffect(() => window.genelens.onAdaptProgress((p) => { if (jobRef.current === null || p.jobId === jobRef.current || p.jobId.startsWith("auto-")) setProgress(p); }), []);
  const refreshLog = useCallback(() => { void window.genelens.adaptLog().then(setLog).catch(() => undefined); }, []);
  useEffect(refreshLog, [refreshLog, state?.profiles.length, state?.memory.count]);

  const estimate = useMemo(() => {
    if (!ds) return null;
    const n = Math.min(cap, ds.summary.n);
    const toScore = Math.min(n, ds.rowsToScore);
    return { n, seconds: toScore * ds.secondsPerRow };
  }, [ds, cap]);

  async function load(src: string, label: string) {
    setMsg(null); setRun(null);
    try {
      const info = await window.genelens.adaptLoadData(src, label);
      setDs(info);
      setCap(Math.max(1, Math.min(info.summary.n, 300)));
    } catch (e) { setMsg((e as Error).message); setDs(null); }
  }
  async function openFile() {
    const f = await window.genelens.adaptOpenLabelFile();
    if (f) { setFileName(f.name); setText(""); await load(f.text, f.name); }
  }
  async function importRows() {
    if (!ds) return;
    const jobId = crypto.randomUUID();
    jobRef.current = jobId; setProgress(null); setMsg(null);
    try {
      const r = await window.genelens.adaptImportLabels(jobId, ds.datasetId, cap);
      setMsg(`${r.cancelled ? "Stopped. " : ""}Scored ${r.scored} new, ${r.skipped} already in memory${r.failed ? `, ${r.failed} failed` : ""}. Memory now holds ${r.memoryCount} labelled examples.`);
    } catch (e) { setMsg((e as Error).message); }
  }
  async function optimize() {
    const jobId = crypto.randomUUID();
    jobRef.current = jobId; setProgress(null); setMsg(null);
    try {
      const r = await window.genelens.adaptOptimize(jobId, name.trim() || undefined);
      setRun(r); refreshLog();
    } catch (e) { setMsg((e as Error).message === "cancelled" ? "Cancelled. Nothing was changed." : (e as Error).message); }
  }
  const cancel = () => { if (jobRef.current) void window.genelens.adaptCancel(jobRef.current); };
  const mem = state?.memory;
  const running = busy && progress && progress.phase !== "done" && progress.phase !== "cancelled" && progress.phase !== "error";

  return (
    <div className="h-full overflow-y-auto px-8 py-6">
      <div className="mx-auto max-w-5xl space-y-8">
        <header className="space-y-1">
          <h1 className="text-xl font-semibold">Learning loop</h1>
          <p className="text-sm text-muted">Local adaptation (calibration + learned head on your data). Give the app labelled examples; it learns how your labels relate to the model&rsquo;s scores and only keeps what it can prove helps.</p>
        </header>

        <Panel className="flex gap-3 p-4" >
          <ShieldCheck className="mt-0.5 shrink-0 text-emerald-ink" size={20} aria-hidden />
          <div className="space-y-1 text-sm" data-testid="privacy-banner">
            <div className="font-semibold">Your data never leaves this computer.</div>
            <div className="text-muted">Everything here runs on this machine, with no network. Labelled examples you provide are kept in a local memory under this app&rsquo;s data folder (the sequences are stored so the app can find similar ones; you can export or wipe them below). Profiles you export contain only learned numbers and scores, never sequences. The model file and its weights are never changed. {RESEARCH_NOTICE}</div>
          </div>
        </Panel>

        <Section n={1} title="Add labelled examples">
          <Card className="space-y-3 p-5">
            <p className="text-sm text-muted">CSV with columns <code>sequence,label</code> (label 1 = promoter, 0 = not), or FASTA with headers like <code>&gt;id|label=1</code>. You can also give feedback one result at a time from the Analyze view.</p>
            <textarea
              value={text} onChange={(e) => { setText(e.target.value); setFileName(null); }} rows={5} spellCheck={false}
              placeholder={"sequence,label\nGCAATAAAAGGCTTAGCC...,1\nATTATATATGTCTATATT...,0"}
              className="w-full rounded-xl border border-line bg-white p-3 font-mono text-xs"
              aria-label="Paste labelled sequences"
            />
            <div className="flex flex-wrap items-center gap-2">
              <Button tone="brand" disabled={!text.trim() || busy} onClick={() => void load(text, "pasted data")}>Check data</Button>
              <Button disabled={busy} onClick={() => void openFile()}><FileUp size={16} /> Open file</Button>
              {fileName && <span className="text-xs text-muted">{fileName}</span>}
            </div>
            {ds && <DataSummaryView ds={ds} />}
            {ds && ds.summary.n > 0 && (
              <div className="space-y-2 rounded-xl bg-mint-50 p-4" data-testid="estimate">
                <div className="flex flex-wrap items-center gap-3 text-sm">
                  <label className="flex items-center gap-2">Rows to use
                    <input type="number" min={1} max={ds.summary.n} value={cap} onChange={(e) => setCap(Math.max(1, Math.min(ds.summary.n, Number(e.target.value) || 1)))} className="w-24 rounded-lg border border-line bg-white px-2 py-1" />
                  </label>
                  <span className="text-muted">of {ds.summary.n} (a random subset, fixed seed)</span>
                </div>
                {estimate && (
                  <div className="text-sm">
                    About <b>{duration(estimate.seconds)}</b> of scoring on this computer
                    <span className="text-muted"> ({Math.min(estimate.n, ds.rowsToScore)} rows to score at {ds.secondsPerRow.toFixed(1)} s each{ds.secondsPerRowIsMeasured ? ", measured here" : ", typical CPU speed; a GPU is much faster"}{ds.alreadyKnown ? `; ${ds.alreadyKnown} already in memory` : ""}). More labelled rows give a more reliable verdict; around 200 or more is a sensible start.</span>
                  </div>
                )}
                <div className="flex flex-wrap items-center gap-2">
                  <Button tone="brand" disabled={!ready || busy} onClick={() => void importRows()}><Play size={16} /> Score and add to memory</Button>
                  {!ready && <span className="text-xs text-muted">Start the engine first (a model must be loaded).</span>}
                </div>
              </div>
            )}
          </Card>
        </Section>

        {running && progress && (
          <Card className="space-y-2 p-5" >
            <div role="status" aria-live="polite" data-testid="progress" className="space-y-2 text-sm">
              <div className="flex items-center gap-3">
                <span className="font-medium">{progress.message}</span>
                {progress.etaSeconds !== undefined && <span className="text-muted">about {duration(progress.etaSeconds)} left</span>}
                <Button className="ml-auto" onClick={cancel}><Square size={14} /> Cancel</Button>
              </div>
              <Bar value={progress.total ? progress.done / progress.total : 0} label={`${progress.done} of ${progress.total}`} />
              <div className="text-xs text-muted">Scored rows are saved as they finish, so cancelling loses nothing and you can resume later.</div>
            </div>
          </Card>
        )}
        {msg && <div role="status" className="rounded-xl bg-mint-100 px-4 py-2 text-sm">{msg}</div>}

        <Section n={2} title="Memory and optimizer">
          <Card className="space-y-4 p-5">
            <div className="grid gap-3 sm:grid-cols-4">
              <Stat label="Labelled examples" value={mem?.count ?? 0} hint={`${mem?.pos ?? 0} positive, ${mem?.neg ?? 0} negative`} />
              <Stat label="New since last optimize" value={mem?.sinceLastOptimize ?? 0} />
              <Stat label="Stored on disk" value={`${((mem?.bytes ?? 0) / 1024).toFixed(1)} KB`} hint="includes your sequences" />
              <Stat label="Active" value={<span className="text-base">{state?.active ? strategyLabel(state.active.family) : "base model"}</span>} hint={state?.active ? `learned from ${state.active.learnedFrom}` : "no adaptation"} />
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <input value={name} onChange={(e) => setName(e.target.value)} maxLength={80} placeholder="Profile name (optional)" aria-label="Profile name" className="w-56 rounded-xl border border-line bg-white px-3 py-2 text-sm" />
              <Button tone="brand" disabled={busy || (mem?.count ?? 0) < 40} onClick={() => void optimize()}>Optimize</Button>
              <label className="flex items-center gap-2 text-sm">Auto-optimize
                <select
                  value={state?.settings.autoOptimizeEvery ?? 0} aria-label="Auto-optimize every N feedback examples"
                  onChange={(e) => void window.genelens.adaptSetSettings({ autoOptimizeEvery: Number(e.target.value) })}
                  className="rounded-lg border border-line bg-white px-2 py-1">
                  <option value={0}>off</option><option value={10}>every 10 new examples</option><option value={25}>every 25</option><option value={50}>every 50</option><option value={100}>every 100</option>
                </select>
              </label>
              <Button disabled={!mem?.count} onClick={() => void window.genelens.adaptExportMemory().then((r) => setMsg(r.saved ? `Exported ${r.rows} rows to ${r.path}` : "Export cancelled."))}><Download size={14} /> Export everything stored</Button>
              <ConfirmButton label="Wipe memory" confirmLabel="Click again to wipe" disabled={busy || !mem?.count} onConfirm={() => void window.genelens.adaptWipe("memory")} />
            </div>
            {(mem?.count ?? 0) < 40 && <p className="text-xs text-muted">The optimizer needs at least 40 labelled examples with 10 of each class; with fewer it refuses to run rather than guess.</p>}
          </Card>
        </Section>

        {run && <Section n={3} title="Result"><ResultCard run={run} /></Section>}

        <Section n={4} title="Profiles">
          <Card className="space-y-3 p-5">
            {state?.profiles.length ? (
              <ul className="divide-y divide-line">
                {state.profiles.map((p) => (
                  <li key={p.id} className="flex flex-wrap items-center gap-3 py-3 text-sm" data-testid="profile-row">
                    <div className="min-w-0 flex-1">
                      <div className="font-medium">{p.name} {p.active && <span className="ml-1 rounded-full bg-emerald-brand px-2 py-0.5 text-xs text-[#04281c]">active</span>}</div>
                      <div className="text-xs text-muted">{strategyLabel(p.family)} · {p.nRows} examples · held-out MCC {f3(p.mccBefore)} to {f3(p.mccAfter)} · {p.createdAt.slice(0, 10)}</div>
                      {!p.compatible && <div className="text-xs text-danger">{p.incompatibleReason}</div>}
                    </div>
                    {p.active
                      ? <Button onClick={() => void window.genelens.adaptActivate(null)}>Deactivate</Button>
                      : <Button disabled={!p.compatible} onClick={() => void window.genelens.adaptActivate(p.id).catch((e: Error) => setMsg(e.message))}>Activate</Button>}
                    <Button onClick={() => void window.genelens.adaptExportProfile(p.id).then((r) => setMsg(r.saved ? `Saved to ${r.path}` : "Export cancelled."))}><Download size={14} /> Export</Button>
                    <ConfirmButton label="Delete" confirmLabel="Confirm delete" onConfirm={() => void window.genelens.adaptDeleteProfile(p.id)} />
                  </li>
                ))}
              </ul>
            ) : <p className="text-sm text-muted">No profile yet. A profile is created only when an adaptation beats the base model on held-out data.</p>}
            <div className="flex flex-wrap gap-2">
              <Button onClick={() => void window.genelens.adaptImportProfile().then((r) => setMsg(r.message))}><Upload size={14} /> Import profile</Button>
              <ConfirmButton label="Reset everything" confirmLabel="Click again: delete all profiles and memory" disabled={busy} onConfirm={() => void window.genelens.adaptWipe("all")} />
            </div>
            <p className="text-xs text-muted">A profile is bound to the exact model file it was fitted on and is refused for any other model.</p>
          </Card>
        </Section>

        <Section n={5} title="Decision log">
          <Card className="p-5">
            {log.length === 0 ? <p className="text-sm text-muted">Nothing tried yet.</p> : (
              <ul className="space-y-2 text-sm" data-testid="decision-log">
                {[...log].reverse().slice(0, 8).map((e) => (
                  <li key={e.id} className="rounded-xl bg-mint-50 px-3 py-2">
                    <div className="flex flex-wrap items-center gap-2"><b>{e.time.slice(0, 16).replace("T", " ")}</b><span>{e.nRows} examples</span><span className={cx("rounded-full px-2 py-0.5 text-xs font-semibold", e.adopted ? "bg-emerald-brand text-[#04281c]" : "bg-white text-muted")}>{e.adopted ? "adopted" : "not adopted"}</span>{e.auto && <span className="text-xs text-muted">automatic</span>}</div>
                    <div className="text-muted">{e.verdict}</div>
                    {e.holdout && <div className="text-xs text-muted">Chosen: {e.selected} · held-out MCC {f3(e.holdout.mccBefore)} → {f3(e.holdout.mccAfter)} (change {signed(e.holdout.mccDelta)}, 95% CI {signed(e.holdout.mccLo)} to {signed(e.holdout.mccHi)}) · tried {e.candidates.length} strategies in {e.seconds.toFixed(0)} s</div>}
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </Section>

        <section className="space-y-2 text-xs text-muted" data-testid="limits">
          <h2 className="text-sm font-semibold text-ink">What this can and cannot do</h2>
          <ul className="list-disc space-y-1 pl-5">
            <li>It improves outputs on patterns you have already labelled. It cannot make the base model understand biology it does not, and it never changes the model&rsquo;s weights.</li>
            <li>The learned head and the retrieval memory can overfit small memories. That is what the held-out guard is for: if the gain is not clear, the answer is &ldquo;No improvement found, keeping the base model&rdquo;.</li>
            <li>Retrieval alone is a weak classifier on this task; it is only blended in when the held-out comparison says it helps.</li>
            <li>Want true LoRA fine-tuning of the weights and have an NVIDIA GPU? There is a documented offline path in docs/LOCAL_ADAPTATION.md (documentation only; the app does not do it).</li>
          </ul>
        </section>
      </div>
    </div>
  );
}

function DataSummaryView({ ds }: { ds: AdaptDatasetInfo }) {
  const s = ds.summary;
  return (
    <div className="space-y-3" data-testid="data-summary">
      <div className="grid gap-3 sm:grid-cols-4">
        <Stat label="Usable rows" value={s.n} hint={`${ds.parse.rejected} rejected of ${ds.parse.recordsSeen}`} />
        <Stat label="Class balance" value={`${(s.posFraction * 100).toFixed(0)}% positive`} hint={`${s.nPos} / ${s.nNeg}`} />
        <Stat label="Length (bp)" value={s.length.median} hint={`min ${s.length.min}, max ${s.length.max}`} />
        <Stat label="Sharing a 24-mer" value={`${(s.overlapFraction * 100).toFixed(0)}%`} hint="overlap between rows" />
      </div>
      <Bar value={s.posFraction} label={`${(s.posFraction * 100).toFixed(0)} percent positive`} />
      {ds.parse.truncated && <div className="text-sm text-danger">More than {ds.parse.maxRows} rows: only the first {ds.parse.maxRows} were read.</div>}
      {Object.keys(ds.parse.rejectedByReason).length > 0 && (
        <div className="text-xs text-muted">Rejected rows: {Object.entries(ds.parse.rejectedByReason).map(([k, v]) => `${v} × ${k}`).join("; ")}.
          {ds.parse.examples.length > 0 && <> First problems: {ds.parse.examples.slice(0, 3).map((e) => `line ${e.line}: ${e.reason}`).join("; ")}.</>}</div>
      )}
      {s.warnings.length > 0 && <ul className="list-disc space-y-1 pl-5 text-sm text-[#7a4a00]">{s.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>}
    </div>
  );
}
