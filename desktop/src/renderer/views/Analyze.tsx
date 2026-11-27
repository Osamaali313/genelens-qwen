import { useEffect, useRef, useState, type ReactNode } from "react";
import { ArrowUp, Dna, ExternalLink, Paperclip, RefreshCw, Shuffle } from "lucide-react";
import type { EngineStatus, ScoreResult } from "@shared/ipc";
import { MAX_BATCH, MAX_SEQUENCE_LENGTH, composition, gcContent, normalizeSequence, parseFasta, reverseComplement, scopeWarnings, validateSequence, TRAINING_LENGTH, type FastaRecord } from "@shared/sequence";
import { Bar, Button, Card, CopyButton, EmptyState, Halo, Notice, RESEARCH_NOTICE, SeqText, Spinner, Stat, Tab, cx } from "../components/ui";
import { WhyGeneLensLoader } from "../components/WhyGeneLens";

export interface AnalysisItem {
  id: string;
  name: string;
  sequence: string;
  createdAt: number;
  result?: ScoreResult;
  rcResult?: ScoreResult;
  error?: string;
}

/**
 * Optional slots for the learning loop. The lead plugs workstream C's components in here; every slot has an honest,
 * clearly disabled fallback until then (no placeholder numbers, no fake behaviour).
 *  - feedbackSlot:     "Was this right?" row under the score (Correct / Wrong / set true label 0 or 1)
 *  - examplesSlot:     "closest labelled examples you gave me" (Details tab, Evidence section)
 *  - adaptedScoreSlot: "adapted score vs raw score" (Details tab, Evidence section)
 */
export interface AnalyzeSlots {
  feedbackSlot?: (item: AnalysisItem) => ReactNode;
  examplesSlot?: (item: AnalysisItem) => ReactNode;
  adaptedScoreSlot?: (item: AnalysisItem) => ReactNode;
}

const BASES = ["A", "C", "G", "T"] as const;
const randomSequence = (n = TRAINING_LENGTH) => Array.from({ length: n }, () => BASES[Math.floor(Math.random() * 4)]).join("");
const labelText = (l: 0 | 1) => (l === 1 ? "core-promoter-like (1)" : "not promoter-like (0)");

type TabId = "score" | "composition" | "scope" | "details";
const TABS: { id: TabId; label: string }[] = [
  { id: "score", label: "Score" },
  { id: "composition", label: "Composition" },
  { id: "scope", label: "Scope and notes" },
  { id: "details", label: "Details" }
];

/** Plain-text summary used by the Copy action. Contains only values shown in the card. */
function summaryText(item: AnalysisItem): string {
  const seq = item.sequence;
  const lines = ["GeneLens analysis (research use only, not a medical device)", `Sequence: ${item.name}, ${seq.length} bp`, seq];
  if (item.result) {
    lines.push(`Label: ${labelText(item.result.label)}`);
    lines.push(`Model score for label 1: ${item.result.p1.toFixed(4)} (uncalibrated model preference, not a probability)`);
  }
  lines.push(`GC content: ${(gcContent(seq) * 100).toFixed(1)}% (deterministic)`);
  for (const w of scopeWarnings(seq)) lines.push(`Note: ${w}`);
  if (item.rcResult) lines.push(`Reverse complement, scored separately: ${labelText(item.rcResult.label)}, model score ${item.rcResult.p1.toFixed(4)}`);
  return lines.join("\n");
}

function FeedbackPlaceholder() {
  return (
    <div className="rounded-xl border border-dashed border-[#bfdccf] bg-mint-50/70 px-4 py-3" aria-label="Feedback (not enabled)">
      <div className="flex flex-wrap items-center gap-2">
        <span className="mr-1 text-sm font-semibold">Was this right?</span>
        <Button disabled className="px-3 py-1 text-xs">Correct</Button>
        <Button disabled className="px-3 py-1 text-xs">Wrong</Button>
        <span className="ml-1 text-xs text-muted">True label</span>
        <Button disabled className="px-3 py-1 text-xs">0</Button>
        <Button disabled className="px-3 py-1 text-xs">1</Button>
      </div>
      <p className="mt-2 text-xs text-muted">Learning loop not enabled</p>
    </div>
  );
}

function EvidenceBlock({ title, children, fallback }: { title: string; children?: ReactNode; fallback: string }) {
  return (
    <div className="rounded-xl bg-mint-50 px-4 py-3">
      <div className="text-xs font-semibold text-ink">{title}</div>
      <div className="mt-1.5 text-sm">{children ?? <span className="text-muted">{fallback}</span>}</div>
    </div>
  );
}

function ResultCard({ item, slots, onScoreRc, busyRc, canScore }: { item: AnalysisItem; slots: AnalyzeSlots; onScoreRc: () => void; busyRc: boolean; canScore: boolean }) {
  const [tab, setTab] = useState<TabId>("score");
  const seq = item.sequence;
  const comp = composition(seq);
  const rc = reverseComplement(seq);
  const warnings = scopeWarnings(seq);
  const r = item.result;
  const panelId = `panel-${item.id}`;

  function onKey(e: React.KeyboardEvent) {
    const i = TABS.findIndex((t) => t.id === tab);
    const next = e.key === "ArrowRight" ? (i + 1) % TABS.length : e.key === "ArrowLeft" ? (i + TABS.length - 1) % TABS.length : e.key === "Home" ? 0 : e.key === "End" ? TABS.length - 1 : -1;
    if (next < 0) return;
    e.preventDefault();
    setTab(TABS[next].id);
    (e.currentTarget.querySelectorAll('[role="tab"]')[next] as HTMLElement | undefined)?.focus();
  }

  return (
    <Halo className="anim-rise">
      <Card className="overflow-hidden">
        <div className="flex items-center justify-between gap-2 border-b border-line px-3 py-2.5 min-[1100px]:px-4">
          <div role="tablist" aria-label="Result sections" onKeyDown={onKey} className="flex min-w-0 gap-0.5 overflow-x-auto">
            {TABS.map((t) => (
              <Tab key={t.id} id={`${panelId}-${t.id}`} controls={panelId} active={tab === t.id} onClick={() => setTab(t.id)}>{t.label}</Tab>
            ))}
          </div>
          <CopyButton text={() => summaryText(item)} label="Copy summary" className="shrink-0" />
        </div>

        <div role="tabpanel" id={panelId} aria-labelledby={`${panelId}-${tab}`} className="p-4 min-[1100px]:p-5">
          {item.error && <p role="alert" className="text-sm text-danger">{item.error}</p>}

          {tab === "score" && r && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center gap-3">
                <span className={cx("rounded-full px-3.5 py-1 text-sm font-semibold", r.label === 1 ? "bg-emerald-brand text-[#04281c]" : "bg-mint-200 text-ink")}>
                  {r.label === 1 ? "Core-promoter-like (1)" : "Not promoter-like (0)"}
                </span>
                <span className="text-sm text-muted">{r.ms} ms on this device</span>
              </div>
              <div>
                <div className="mb-2 flex items-baseline justify-between gap-3 text-sm">
                  <span>Model score for label 1</span>
                  <span className="font-mono font-semibold text-2xl tracking-tight">{r.p1.toFixed(4)}</span>
                </div>
                <Bar value={r.p1} label={`model score ${r.p1.toFixed(4)}`} />
                <p className="mt-2.5 text-xs leading-relaxed text-muted">
                  Two-way softmax over the model's "1" vs "0" next-token logits. It is an uncalibrated model preference, not a probability.
                </p>
              </div>
              {warnings.map((w) => (
                <Notice key={w} tone="warn">{w}</Notice>
              ))}
              {slots.feedbackSlot ? slots.feedbackSlot(item) : <FeedbackPlaceholder />}
            </div>
          )}

          {tab === "composition" && (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <Stat label="Length" value={`${seq.length} bp`} />
                <Stat label="GC content" value={`${(gcContent(seq) * 100).toFixed(1)}%`} hint="deterministic" />
                <Stat label="A / T" value={`${comp.A} / ${comp.T}`} />
                <Stat label="C / G" value={`${comp.C} / ${comp.G}`} />
              </div>
              <div className="space-y-2">
                {BASES.map((b) => (
                  <div key={b} className="flex items-center gap-3">
                    <span className="w-4 font-mono text-sm">{b}</span>
                    <div className="flex-1"><Bar value={seq.length ? comp[b] / seq.length : 0} tone={b === "A" || b === "T" ? "muted" : "brand"} label={`${b} ${comp[b]} of ${seq.length}`} /></div>
                    <span className="w-10 text-right text-sm text-muted">{comp[b]}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {tab === "scope" && (
            <div className="space-y-3 text-sm leading-relaxed">
              {warnings.length === 0 ? (
                <Notice tone="info">This input is {seq.length} bp, the window length the model was trained on.</Notice>
              ) : warnings.map((w) => <Notice key={w} tone="warn">{w}</Notice>)}
              <ul className="list-disc space-y-1.5 pl-5 text-muted">
                <li>The model was fine-tuned on one benchmark task: human core-promoter windows (GUE prom_core_all, 70 bp). It says nothing about disease, variants or measured promoter activity.</li>
                <li>The score is a model preference, not a calibrated probability. Benchmark windows share local sequence with the training windows, so reported accuracy is an in-distribution figure.</li>
                <li>GC content, composition and the reverse complement are deterministic calculations, separate from the model. Reverse complements are scored only when you ask, because strand invariance is not assumed.</li>
              </ul>
              <p className="font-medium">{RESEARCH_NOTICE}</p>
            </div>
          )}

          {tab === "details" && (
            <div className="space-y-4 text-sm">
              <dl className="grid grid-cols-2 gap-x-6 gap-y-2 sm:grid-cols-4">
                <div><dt className="text-xs text-muted">Length</dt><dd>{seq.length} bp</dd></div>
                <div><dt className="text-xs text-muted">Ambiguous bases (N)</dt><dd>{comp.N}</dd></div>
                <div><dt className="text-xs text-muted">Latency</dt><dd>{r ? `${r.ms} ms` : "-"}</dd></div>
                <div><dt className="text-xs text-muted">Predicted label</dt><dd>{r ? r.label : "-"}</dd></div>
              </dl>
              <div>
                <div className="mb-1.5 flex items-center justify-between">
                  <span className="text-xs font-semibold">Reverse complement (calculated)</span>
                  <CopyButton text={rc} label="Copy reverse complement" />
                </div>
                <p className="break-all rounded-xl bg-mint-50 p-3 font-mono text-xs leading-relaxed"><SeqText seq={rc} /></p>
                {item.rcResult && <p className="mt-1.5 text-xs text-muted">Scored separately: {labelText(item.rcResult.label)}, model score {item.rcResult.p1.toFixed(4)}.</p>}
              </div>
              <div className="space-y-2">
                <h3 className="text-sm font-semibold">Evidence</h3>
                <EvidenceBlock title="Closest labelled examples you gave me" fallback="Not available: the learning loop is not enabled.">
                  {slots.examplesSlot?.(item)}
                </EvidenceBlock>
                <EvidenceBlock title="Adapted score vs raw score" fallback="Not available: the learning loop is not enabled.">
                  {slots.adaptedScoreSlot?.(item)}
                </EvidenceBlock>
              </div>
            </div>
          )}
        </div>
      </Card>

      {r && (
        <>
          <p className="px-2.5 pb-3.5 pt-4 text-[15px] leading-[1.7] text-[#2c4139]">
            The local model labelled this {seq.length} bp window <b className="font-semibold text-ink">{labelText(r.label)}</b> with a model score of {r.p1.toFixed(4)} for label 1.
            The score is an uncalibrated model preference, not a probability. {RESEARCH_NOTICE}
          </p>
          {item.rcResult ? (
            <div className="rounded-2xl bg-white px-4 py-3 text-sm">
              Reverse complement scored separately: <b className="font-semibold">{labelText(item.rcResult.label)}</b> ({item.rcResult.p1.toFixed(4)}). Strand invariance is not assumed.
            </div>
          ) : (
            <button
              type="button"
              onClick={onScoreRc}
              disabled={busyRc || !canScore}
              className="flex w-full items-center justify-between rounded-2xl bg-white px-4 py-3 text-left text-[14.5px] transition-colors hover:bg-mint-50 disabled:opacity-60"
            >
              <span>{busyRc ? "Scoring the reverse complement..." : "Score the reverse complement (separate, explicit action)"}</span>
              {busyRc ? <Spinner size={18} /> : <ExternalLink size={18} aria-hidden className="text-muted" />}
            </button>
          )}
        </>
      )}
    </Halo>
  );
}

function EngineNotice({ status, onRetry, onOpenModels }: { status: EngineStatus; onRetry: () => Promise<void> | void; onOpenModels: () => void }) {
  const [busy, setBusy] = useState(false);
  if (status.state === "ready") return null;
  const retry = async () => { setBusy(true); try { await onRetry(); } finally { setBusy(false); } };
  if (status.state === "starting") {
    return (
      <Notice tone="info">
        <span className="inline-flex items-center gap-2"><Spinner size={15} /> Starting the local engine. Verifying the checksum and loading the model can take a minute.</span>
      </Notice>
    );
  }
  const isError = status.state === "error";
  return (
    <Notice
      tone={isError ? "error" : "info"}
      action={
        <div className="flex gap-2">
          <Button tone="brand" disabled={busy} onClick={() => void retry()} className="px-3.5 py-1.5"><RefreshCw size={14} aria-hidden /> {isError ? "Retry" : "Start engine"}</Button>
          <Button onClick={onOpenModels} className="px-3.5 py-1.5">Models</Button>
        </div>
      }
    >
      <b className="font-semibold">{isError ? "The engine hit an error." : "The engine is not running."}</b>{isError ? ` ${status.detail}` : " Press Start engine, or import a model in the Models tab if none is installed."}
    </Notice>
  );
}

/** Offered when the input is longer than the single-window limit: the Scan view takes it instead of refusing outright. */
interface ScanOffer { records: FastaRecord[]; kind: "single" | "multi"; longCount: number }

export function Analyze({
  status, items, setItems, onBatch, onScan, onRetry, onOpenModels, onRecord, prefill, slots = {}
}: {
  status: EngineStatus;
  items: AnalysisItem[];
  setItems: React.Dispatch<React.SetStateAction<AnalysisItem[]>>;
  onBatch: (records: FastaRecord[]) => void;
  /** Opens the Scan view with these records prefilled (inputs longer than the single-window limit). */
  onScan?: (records: FastaRecord[]) => void;
  onRetry: () => Promise<void> | void;
  onOpenModels: () => void;
  /** Called with a validated sequence the user submitted, for local history. */
  onRecord: (name: string, sequence: string) => void;
  prefill: { text: string; nonce: number } | null;
  slots?: AnalyzeSlots;
}) {
  const [text, setText] = useState("");
  const [note, setNote] = useState<string | null>(null);
  const [scanOffer, setScanOffer] = useState<ScanOffer | null>(null);
  const [busy, setBusy] = useState(false);
  const [rcBusy, setRcBusy] = useState<string | null>(null);
  const taRef = useRef<HTMLTextAreaElement>(null);
  const ready = status.state === "ready";

  // A new question scrolls its own bubble to the top of the thread, so the answer appears below it.
  useEffect(() => {
    const last = items.at(-1);
    if (!last) return;
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    document.getElementById(`item-${last.id}`)?.scrollIntoView({ behavior: calm ? "auto" : "smooth", block: "start" });
  }, [items.length]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (prefill) { setText(prefill.text); setNote(null); taRef.current?.focus(); }
  }, [prefill]);

  useEffect(() => {
    const ta = taRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(ta.scrollHeight, 96)}px`;
  }, [text]);

  async function analyze(name: string, rawSeq: string) {
    const { sequence, invalidChars } = normalizeSequence(rawSeq);
    const v = validateSequence(sequence);
    if (!v.ok) {
      setNote(`${v.reason}${invalidChars.length ? ` (${invalidChars.slice(0, 12).join(" ")})` : ""}`);
      // Too long for the single-window path: keep the message above, and offer the long-sequence scan instead of a dead end.
      if (onScan && sequence.length > MAX_SEQUENCE_LENGTH) setScanOffer({ records: [{ id: name, sequence }], kind: "single", longCount: 1 });
      return;
    }
    const id = crypto.randomUUID();
    setItems((xs) => [...xs, { id, name, sequence, createdAt: Date.now() }]);
    onRecord(name, sequence);
    setBusy(true);
    try {
      const result = await window.genelens.score(sequence);
      setItems((xs) => xs.map((x) => (x.id === id ? { ...x, result } : x)));
    } catch (e) {
      setItems((xs) => xs.map((x) => (x.id === id ? { ...x, error: (e as Error).message } : x)));
    } finally { setBusy(false); }
  }

  /** A multi-record FASTA with a record above the single-window limit is offered to the Scan view instead of Batch (which would skip it). */
  function offerScanForLongRecords(recs: FastaRecord[]): boolean {
    const longCount = recs.filter((r) => r.sequence.length > MAX_SEQUENCE_LENGTH).length;
    if (!onScan || longCount === 0) return false;
    setScanOffer({ records: recs, kind: "multi", longCount });
    return true;
  }

  async function submit(raw: string) {
    setNote(null);
    setScanOffer(null);
    if (!raw.trim()) return;
    if (raw.includes(">")) {
      const recs = parseFasta(raw, MAX_BATCH + 1);
      if (recs.length > 1) { if (offerScanForLongRecords(recs)) return; onBatch(recs); setText(""); return; }
      if (recs.length === 1) { await analyze(recs[0].id, recs[0].sequence); setText(""); return; }
    }
    await analyze(`Sequence ${items.length + 1}`, raw);
    setText("");
  }

  async function attach() {
    const f = await window.genelens.openFasta();
    if (!f) return;
    setScanOffer(null);
    const recs = parseFasta(f.text, MAX_BATCH + 1);
    if (!recs.length) { setNote("No sequences found in that file."); return; }
    if (recs.length === 1) await analyze(recs[0].id, recs[0].sequence);
    else if (!offerScanForLongRecords(recs)) onBatch(recs);
  }

  async function scoreRc(item: AnalysisItem) {
    setRcBusy(item.id);
    try {
      const rcResult = await window.genelens.score(reverseComplement(item.sequence));
      setItems((xs) => xs.map((x) => (x.id === item.id ? { ...x, rcResult } : x)));
    } catch (e) { setNote((e as Error).message); } finally { setRcBusy(null); }
  }

  const typedLen = text.includes(">") ? null : text.replace(/[\s\d]/g, "").length;

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="min-h-0 flex-1 overflow-y-auto px-4 pb-0 pt-6 [mask-image:linear-gradient(to_bottom,#000_calc(100%-20px),transparent)] min-[1100px]:px-8">
        <div className="mx-auto w-full max-w-[740px] space-y-7">
          {items.length === 0 && (
            <>
              {!ready && <EngineNotice status={status} onRetry={onRetry} onOpenModels={onOpenModels} />}
              <EmptyState
                icon={<Dna size={28} aria-hidden />}
                title="Score a DNA sequence"
                action={<Button onClick={() => setText(randomSequence())}><Shuffle size={16} aria-hidden /> Insert a random 70 bp sequence</Button>}
              >
                Paste a 70 bp window (A/C/G/T/N) or attach a FASTA file. GeneLens runs a fine-tuned Qwen model entirely on this computer: no sequence ever leaves it.
                <span className="mt-4 block text-xs [@media(max-height:680px)]:hidden">{RESEARCH_NOTICE} The model was trained on one benchmark task (human core-promoter windows) and says nothing about disease or variants.</span>
              </EmptyState>
              <WhyGeneLensLoader />
            </>
          )}
          {items.map((item) => (
            <div key={item.id} id={`item-${item.id}`} className="scroll-mt-1 space-y-4">
              <div className="flex justify-end anim-rise">
                <div className="max-w-[80%] rounded-[10px] bg-emerald-brand px-4 py-2.5 text-[#04281c] glow-brand">
                  <div className="text-xs font-semibold opacity-80">{item.name} · {item.sequence.length} bp</div>
                  <div className="break-all font-mono text-[13px] leading-snug">{item.sequence.length > 72 ? `${item.sequence.slice(0, 72)}...` : item.sequence}</div>
                </div>
              </div>
              {item.result || item.error ? (
                <ResultCard item={item} slots={slots} onScoreRc={() => void scoreRc(item)} busyRc={rcBusy === item.id} canScore={ready} />
              ) : (
                <Halo><Card className="flex items-center gap-3 px-5 py-4 text-sm text-muted"><Spinner size={16} /> Scoring on this device...</Card></Halo>
              )}
            </div>
          ))}
          <div aria-hidden className="h-6" />
        </div>
      </div>

      <div className="px-4 pb-4 pt-1 min-[1100px]:px-8 min-[1100px]:pb-6">
        <div className="mx-auto w-full max-w-[740px] space-y-2">
          {note && (
            <Notice
              tone="error"
              action={scanOffer?.kind === "single" && onScan ? (
                <Button tone="brand" className="px-3.5 py-1.5" onClick={() => { onScan(scanOffer.records); setScanOffer(null); setNote(null); setText(""); }}>Scan this sequence in 70 bp windows</Button>
              ) : undefined}
            >
              {note}{scanOffer?.kind === "single" ? " The single-analysis path stops at that length, but GeneLens can scan it in overlapping 70 bp windows (cost shown before anything runs)." : ""}
            </Notice>
          )}
          {scanOffer?.kind === "multi" && onScan && (
            <Notice
              tone="warn"
              action={(
                <div className="flex flex-wrap gap-2">
                  <Button tone="brand" className="px-3.5 py-1.5" onClick={() => { onScan(scanOffer.records); setScanOffer(null); setText(""); }}>Scan these sequences in 70 bp windows</Button>
                  <Button className="px-3.5 py-1.5" onClick={() => { onBatch(scanOffer.records); setScanOffer(null); setText(""); }}>Send to Batch anyway</Button>
                </div>
              )}
            >
              {scanOffer.longCount} of {scanOffer.records.length} records are longer than {MAX_SEQUENCE_LENGTH} bp, the limit of a single analysis. Batch would skip them; Scan cuts every record into 70 bp windows.
            </Notice>
          )}
          {items.length > 0 && !ready && <EngineNotice status={status} onRetry={onRetry} onOpenModels={onOpenModels} />}
          <Halo className="!rounded-[30px] !p-2 min-[1100px]:!p-3">
            <div className="flex items-end gap-2 rounded-[24px] bg-white p-1.5 pl-2 shadow-[0_1px_2px_rgba(15,31,26,0.05)] focus-within:ring-2 focus-within:ring-[#0a8a62]/60">
              <button
                type="button"
                aria-label="Attach FASTA file"
                onClick={() => void attach()}
                className="grid h-10 w-10 shrink-0 place-items-center rounded-full bg-mint-100 text-[#2c4139] transition-colors hover:bg-mint-200"
              ><Paperclip size={18} aria-hidden /></button>
              <textarea
                ref={taRef}
                aria-label="DNA sequence input"
                rows={1}
                value={text}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (ready && !busy) void submit(text); } }}
                placeholder="Paste a DNA sequence or FASTA (A/C/G/T/N)..."
                className="max-h-24 min-h-10 min-w-0 flex-1 resize-none bg-transparent px-1.5 py-2.5 font-mono text-[13px] leading-5 outline-none placeholder:font-sans placeholder:text-sm placeholder:text-muted"
              />
              {typedLen !== null && typedLen > 0 && (
                <span aria-label={`${typedLen} characters typed`} className="mb-2.5 shrink-0 rounded-full bg-mint-100 px-2.5 py-0.5 text-xs font-medium text-[#2c4139]">{typedLen} bp</span>
              )}
              <button
                type="button"
                aria-label="Analyze"
                disabled={!ready || busy || !text.trim()}
                onClick={() => void submit(text)}
                className="grid h-10 w-10 shrink-0 place-items-center rounded-full bg-emerald-brand text-[#04281c] transition-colors glow-brand hover:bg-[#17d295] disabled:opacity-40 disabled:shadow-none"
              ><ArrowUp size={20} strokeWidth={2.4} aria-hidden /></button>
            </div>
          </Halo>
          <p className="px-3 text-center text-[11.5px] text-muted">Enter to analyze, Shift+Enter for a new line. {RESEARCH_NOTICE}</p>
        </div>
      </div>
    </div>
  );
}
