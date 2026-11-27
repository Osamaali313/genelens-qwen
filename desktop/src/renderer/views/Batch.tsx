import { useEffect, useRef, useState } from "react";
import { Download, Eraser, FileUp, Layers, Play, RefreshCw, Square } from "lucide-react";
import type { BatchProgress, EngineStatus } from "@shared/ipc";
import { MAX_BATCH, gcContent, normalizeSequence, parseFasta, validateSequence, type FastaRecord } from "@shared/sequence";
import { Bar, Button, Card, Halo, Notice, RESEARCH_NOTICE, Spinner, ViewHeader, cx } from "../components/ui";

interface Row {
  id: string;
  sequence: string;
  p1: number | null;
  label: 0 | 1 | null;
  note?: string;
}

export function Batch({ status, incoming, clearIncoming, onRetry }: { status: EngineStatus; incoming: FastaRecord[] | null; clearIncoming: () => void; onRetry: () => Promise<void> | void }) {
  const [rows, setRows] = useState<Row[]>([]);
  const [text, setText] = useState("");
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState({ done: 0, total: 0 });
  const [msg, setMsg] = useState<string | null>(null);
  const [retrying, setRetrying] = useState(false);
  const jobRef = useRef<string | null>(null);

  function load(all: FastaRecord[]) {
    // Never truncate silently: a file with more than MAX_BATCH records loads the first MAX_BATCH and says so.
    const truncated = all.length > MAX_BATCH;
    const records = truncated ? all.slice(0, MAX_BATCH) : all;
    const next: Row[] = records.map((r) => {
      const { sequence } = normalizeSequence(r.sequence);
      const v = validateSequence(sequence);
      return { id: r.id, sequence, p1: null, label: null, note: v.ok ? undefined : `skipped: ${v.reason}` };
    });
    setRows(next);
    setProgress({ done: 0, total: 0 });
    setMsg(`${next.length} sequences loaded; ${next.filter((x) => x.note).length} invalid.` +
      (truncated ? ` The input has more than ${MAX_BATCH} records: only the first ${MAX_BATCH} were loaded, split the file to analyse the rest.` : ""));
  }

  function clearList() {
    setRows([]); setText(""); setProgress({ done: 0, total: 0 }); setMsg(null);
  }

  useEffect(() => {
    if (incoming) { load(incoming); clearIncoming(); }
  }, [incoming]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => window.genelens.onBatchProgress((p: BatchProgress) => {
    if (p.jobId !== jobRef.current) return;
    setProgress({ done: p.done, total: p.total });
    if (p.result) {
      const r = p.result;
      const idx = Number(r.id.split("#").pop());
      setRows((xs) => xs.map((x, i) => (i === idx ? { ...x, p1: r.p1, label: r.label, note: r.error } : x)));
    }
    if (p.finished) { setRunning(false); setMsg(p.cancelled ? "Cancelled." : "Finished."); }
  }), []);

  async function run() {
    const items = rows.map((r, i) => ({ r, i })).filter(({ r }) => !r.note?.startsWith("skipped")).map(({ r, i }) => ({ id: `${r.id}#${i}`, sequence: r.sequence }));
    if (!items.length) { setMsg("Nothing valid to score."); return; }
    const jobId = crypto.randomUUID();
    jobRef.current = jobId;
    setRunning(true);
    setProgress({ done: 0, total: items.length });
    try { await window.genelens.runBatch(jobId, items); } catch (e) { setMsg((e as Error).message); setRunning(false); }
  }

  async function exportAs(format: "csv" | "json") {
    const out = await window.genelens.exportResults({
      format,
      rows: rows.map((r) => ({ id: r.id, length: r.sequence.length, gc: gcContent(r.sequence), label: r.label, p1: r.p1, note: r.note }))
    });
    setMsg(out.saved ? `Saved to ${out.path}` : "Export cancelled.");
  }

  const ready = status.state === "ready";
  const th = "px-4 py-2.5 font-semibold";
  return (
    <div className="flex h-full min-h-0 flex-col gap-4 px-4 py-6 min-[1100px]:px-8">
      <ViewHeader title="Batch analysis">
        <Button onClick={async () => { const f = await window.genelens.openFasta(); if (f) load(parseFasta(f.text, MAX_BATCH + 1)); }}><FileUp size={16} aria-hidden /> Open FASTA</Button>
        <Button tone="brand" disabled={!ready || running || !rows.length} onClick={() => void run()}><Play size={16} aria-hidden /> Run</Button>
        <Button disabled={!running} onClick={() => jobRef.current && void window.genelens.cancelBatch(jobRef.current)}><Square size={16} aria-hidden /> Cancel</Button>
        <Button disabled={!rows.length} onClick={() => void exportAs("csv")}><Download size={16} aria-hidden /> CSV</Button>
        <Button disabled={!rows.length} onClick={() => void exportAs("json")}><Download size={16} aria-hidden /> JSON</Button>
        <Button tone="ghost" disabled={running || (!rows.length && !text)} onClick={clearList}><Eraser size={16} aria-hidden /> Clear list</Button>
      </ViewHeader>

      {!ready && (
        status.state === "starting" ? (
          <Notice tone="info"><span className="inline-flex items-center gap-2"><Spinner size={15} /> Engine starting: {status.detail}. You can load sequences now and run when it is ready.</span></Notice>
        ) : (
          <Notice
            tone={status.state === "error" ? "error" : "info"}
            action={<Button tone="brand" disabled={retrying} className="px-3.5 py-1.5" onClick={async () => { setRetrying(true); try { await onRetry(); } finally { setRetrying(false); } }}><RefreshCw size={14} aria-hidden /> {status.state === "error" ? "Retry" : "Start engine"}</Button>}
          >
            <b className="font-semibold">{status.state === "error" ? "The engine hit an error." : "The engine is not running."}</b>{status.state === "error" ? ` ${status.detail}.` : ""} Loading and exporting still work; Run needs a ready engine.
          </Notice>
        )
      )}

      {!rows.length && (
        <Halo>
          <Card className="p-5">
            <div className="mb-3 flex items-start gap-3">
              <span className="grid h-10 w-10 shrink-0 place-items-center rounded-full bg-emerald-brand text-[#04281c]"><Layers size={20} aria-hidden /></span>
              <p className="text-sm leading-relaxed text-muted">Paste FASTA (or one sequence per line) and load it, or open a FASTA file. Up to 5,000 sequences per run; everything is scored on this computer.</p>
            </div>
            <textarea
              aria-label="Batch FASTA input"
              value={text}
              onChange={(e) => setText(e.target.value)}
              rows={6}
              className="w-full resize-y rounded-xl border border-line bg-mint-50 p-3 font-mono text-[13px] outline-none transition-shadow focus-visible:ring-2 focus-visible:ring-[#0a8a62]/60"
              placeholder={">seq1\nACGT...\n>seq2\nGGCC..."}
            />
            <Button className="mt-3" tone="brand" disabled={!text.trim()} onClick={() => {
              const recs = text.includes(">") ? parseFasta(text, MAX_BATCH + 1) : text.split(/\r?\n/, MAX_BATCH + 1).filter((l) => l.trim()).map((l, i) => ({ id: `line_${i + 1}`, sequence: l }));
              load(recs);
            }}>Load sequences</Button>
          </Card>
        </Halo>
      )}

      {(running || progress.total > 0) && (
        <Card className="px-4 py-3">
          <Bar value={progress.total ? progress.done / progress.total : 0} label={`${progress.done} of ${progress.total} scored`} />
          <p className="mt-1.5 text-xs text-muted">{progress.done} / {progress.total} scored</p>
        </Card>
      )}
      {msg && <p role="status" className="text-sm text-[#2c4139]">{msg}</p>}

      {rows.length > 0 && (
        <Card className="min-h-0 flex-1 overflow-auto">
          <table className="w-full text-left text-sm">
            <caption className="sr-only">Batch results</caption>
            <thead className="sticky top-0 bg-mint-50 text-xs text-muted">
              <tr><th className={th}>ID</th><th className={th}>Length</th><th className={th}>GC %</th><th className={th}>Label</th><th className={th}>Model score</th><th className={th}>Note</th></tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={`${r.id}-${i}`} className="border-t border-line transition-colors hover:bg-mint-50/70">
                  <td className="max-w-[16rem] truncate px-4 py-2" title={r.id}>{r.id}</td>
                  <td className="px-4 py-2 tabular-nums">{r.sequence.length}</td>
                  <td className="px-4 py-2 tabular-nums">{(gcContent(r.sequence) * 100).toFixed(1)}</td>
                  <td className="px-4 py-2">{r.label === null ? "-" : <span className={cx("rounded-full px-2.5 py-0.5 text-xs font-semibold", r.label === 1 ? "bg-emerald-brand text-[#04281c]" : "bg-mint-200")}>{r.label}</span>}</td>
                  <td className="px-4 py-2 font-mono">{r.p1 === null ? "-" : r.p1.toFixed(4)}</td>
                  <td className="px-4 py-2 text-muted">{r.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
      <p className="text-xs text-muted">{RESEARCH_NOTICE} Scores are uncalibrated model preferences; exports contain only what is shown here.</p>
    </div>
  );
}
