import { Component, useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { BadgeCheck, BarChart3, ChevronRight, Cpu, Dna, GraduationCap, Layers, PanelLeft, PenSquare, ScanLine, ShieldCheck, Trash2, WifiOff } from "lucide-react";
import type { EngineStatus, ModelEntry } from "@shared/ipc";
import type { FastaRecord } from "@shared/sequence";
import { Button, Notice, Panel, Pill, StatusDot, cx } from "./components/ui";
import { Analyze, type AnalysisItem, type AnalyzeSlots } from "./views/Analyze";
import { Batch } from "./views/Batch";
import { Scan } from "./views/Scan";
import { Adapt } from "./views/Adapt";
import { Models } from "./views/Models";
import { Benchmarks } from "./views/Benchmarks";
import { About } from "./views/About";

/**
 * Slots the lead can fill without touching the layout:
 *  - headerBadge: small badge area next to the offline/engine pills ("Learning loop: N examples learned, strategy X")
 *  - analyze:     feedbackSlot / examplesSlot / adaptedScoreSlot, forwarded to the Analyze result card
 */
export interface AppSlots {
  headerBadge?: ReactNode;
  analyze?: AnalyzeSlots;
}

// ---- local history (renderer localStorage only; contains nothing but what the user typed) ----
const HISTORY_KEY = "genelens.history.v1";
const HISTORY_CAP = 50;
export interface HistoryEntry { id: string; name: string; sequence: string; createdAt: number }

function loadHistory(): HistoryEntry[] {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((e): e is HistoryEntry => !!e && typeof e.id === "string" && typeof e.name === "string" && typeof e.sequence === "string" && typeof e.createdAt === "number")
      .slice(0, HISTORY_CAP);
  } catch { return []; }
}
function saveHistory(h: HistoryEntry[]) {
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(h)); } catch { /* storage unavailable: history simply is not kept */ }
}

type ViewId = "analyze" | "batch" | "scan" | "learn" | "models" | "benchmarks" | "about";

/** A view that throws while rendering must not blank the whole app: show a recoverable error instead. */
class ViewBoundary extends Component<{ name: string; children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) { return { error }; }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="px-4 py-6 min-[1100px]:px-8">
        <Notice
          tone="error"
          action={<Button tone="brand" className="px-3.5 py-1.5" onClick={() => this.setState({ error: null })}>Try again</Button>}
        >
          <b className="font-semibold">The {this.props.name} view hit an error.</b> {this.state.error.message}
        </Notice>
      </div>
    );
  }
}

export function App({ slots = {} }: { slots?: AppSlots }) {
  const [view, setView] = useState<ViewId>("analyze");
  const [status, setStatus] = useState<EngineStatus>({ state: "stopped", modelId: null, detail: "engine not started" });
  const [items, setItems] = useState<AnalysisItem[]>([]);
  const [incoming, setIncoming] = useState<FastaRecord[] | null>(null);
  const [scanIncoming, setScanIncoming] = useState<FastaRecord[] | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>(loadHistory);
  const [prefill, setPrefill] = useState<{ text: string; nonce: number } | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [version, setVersion] = useState<string | null>(null);
  const [models, setModels] = useState<ModelEntry[]>([]);

  const refreshStatus = useCallback(() => { void window.genelens.engineStatus().then(setStatus); }, []);
  const retryEngine = useCallback(async () => { setStatus(await window.genelens.startEngine()); }, []);

  useEffect(() => {
    refreshStatus();
    // Start automatically if a model is installed (first run: stays stopped until a model is imported).
    void window.genelens.startEngine().then(setStatus);
    void window.genelens.appInfo().then((i) => setVersion(i.version));
    const t = setInterval(refreshStatus, 3000);
    return () => clearInterval(t);
  }, [refreshStatus]);

  useEffect(() => { void window.genelens.listModels().then(setModels).catch(() => setModels([])); }, [status.state, status.modelId, view]);

  const record = useCallback((name: string, sequence: string) => {
    setHistory((h) => {
      const next = [{ id: crypto.randomUUID(), name, sequence, createdAt: Date.now() }, ...h.filter((e) => e.sequence !== sequence)].slice(0, HISTORY_CAP);
      saveHistory(next);
      return next;
    });
  }, []);
  const clearHistory = () => { setHistory([]); try { localStorage.removeItem(HISTORY_KEY); } catch { /* ignore */ } };

  const openModels = () => setView("models");

  /**
   * ROUTE TABLE. Order here = order in the top navigation and in the sidebar menu.
   * To add a view (the lead adds Learn and Adapt): insert one entry, e.g.
   *   { id: "learn", label: "Learn", icon: GraduationCap, nav: true, menu: true, render: () => <Learn /> }
   * and widen the ViewId union above. Nothing else needs to change.
   */
  const routes: { id: ViewId; label: string; icon: typeof Dna; nav: boolean; menu: boolean; render: () => ReactNode }[] = [
    {
      id: "analyze", label: "Analyze", icon: Dna, nav: true, menu: true,
      render: () => (
        <Analyze
          status={status} items={items} setItems={setItems} slots={slots.analyze}
          onBatch={(r) => { setIncoming(r); setView("batch"); }}
          onScan={(r) => { setScanIncoming(r); setView("scan"); }}
          onRetry={retryEngine} onOpenModels={openModels} onRecord={record} prefill={prefill}
        />
      )
    },
    { id: "batch", label: "Batch", icon: Layers, nav: true, menu: true, render: () => <Batch status={status} incoming={incoming} clearIncoming={() => setIncoming(null)} onRetry={retryEngine} /> },
    { id: "scan", label: "Scan", icon: ScanLine, nav: true, menu: true, render: () => <Scan status={status} incoming={scanIncoming} clearIncoming={() => setScanIncoming(null)} onRetry={retryEngine} /> },
    { id: "learn", label: "Learn", icon: GraduationCap, nav: true, menu: true, render: () => <Adapt status={status} /> },
    { id: "models", label: "Models", icon: Cpu, nav: true, menu: true, render: () => <Models status={status} refreshStatus={refreshStatus} onRetry={retryEngine} /> },
    { id: "benchmarks", label: "Benchmarks", icon: BarChart3, nav: true, menu: true, render: () => <Benchmarks /> },
    { id: "about", label: "Privacy and scope", icon: ShieldCheck, nav: false, menu: true, render: () => <About /> }
  ];
  const current = routes.find((r) => r.id === view) ?? routes[0];

  const selectedModel = useMemo(() => models.find((m) => m.selected) ?? null, [models]);
  const modelLine = selectedModel ? `${selectedModel.baseModel} · ${selectedModel.quant}` : "No model installed";
  const modelNote = status.state === "ready" && selectedModel ? "checksum verified" : status.state === "starting" ? "verifying checksum..." : selectedModel ? `engine ${status.state}` : "import one in Models";

  return (
    <div className="flex h-full flex-col gap-3 p-3 min-[1100px]:p-4">
      <header className="flex items-center gap-3 min-[1100px]:gap-4">
        <div className="flex items-center gap-2.5 min-[1100px]:gap-3">
          <div className="grid h-11 w-11 shrink-0 place-items-center rounded-full bg-emerald-brand text-[#04281c] glow-brand min-[1100px]:h-12 min-[1100px]:w-12"><Dna size={24} aria-hidden /></div>
          <span className="text-[22px] font-extrabold tracking-tight min-[1100px]:text-[26px]">GeneLens</span>
        </div>
        <button
          type="button"
          aria-label={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
          aria-expanded={sidebarOpen}
          onClick={() => setSidebarOpen((o) => !o)}
          className="hidden h-9 w-9 shrink-0 place-items-center rounded-lg border border-[#c9e6d8] text-[#2c4139] transition-colors hover:bg-mint-100 min-[900px]:grid"
        ><PanelLeft size={18} aria-hidden /></button>
        <nav aria-label="Primary" className="flex gap-0.5 rounded-full bg-mint-100 p-1.5">
          {routes.filter((r) => r.nav).map((r) => (
            <Pill key={r.id} active={view === r.id} onClick={() => setView(r.id)}>{r.label}</Pill>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-2">
          {slots.headerBadge}
          <span title="No network access: everything runs on this computer" className="inline-flex h-11 items-center gap-2 rounded-full bg-mint-100 px-3.5 text-sm font-medium min-[1100px]:h-[52px] min-[1100px]:px-5 min-[1100px]:text-[15px]">
            <WifiOff size={16} aria-hidden className="text-[#2c4139]" />
            <span className="max-[1099px]:sr-only">Offline · local only</span>
          </span>
          <button
            type="button"
            onClick={openModels}
            title={status.detail}
            className="inline-flex h-11 items-center gap-2 rounded-full bg-mint-100 px-3.5 text-sm font-medium transition-colors hover:bg-mint-200 min-[1100px]:h-[52px] min-[1100px]:px-5 min-[1100px]:text-[15px]"
          >
            <StatusDot state={status.state} /> Engine {status.state}
          </button>
        </div>
      </header>

      <div className="flex min-h-0 flex-1 gap-3 min-[1100px]:gap-3.5">
        {sidebarOpen && (
          <aside aria-label="Sidebar" className="surface-sidebar flex w-[232px] shrink-0 flex-col gap-3 overflow-hidden rounded-[var(--radius-panel)] p-3.5 min-[1100px]:w-[272px] min-[1100px]:p-4">
            <button
              type="button"
              onClick={() => { setItems([]); setPrefill(null); setView("analyze"); }}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-white py-3 text-sm font-semibold shadow-[0_1px_2px_rgba(15,31,26,0.06)] transition-colors hover:bg-mint-50"
            ><PenSquare size={16} aria-hidden /> New analysis</button>

            <nav aria-label="Menu">
              <div className="px-2 pb-1.5 text-xs font-medium text-muted">Menu</div>
              <ul className="space-y-0.5">
                {routes.filter((r) => r.menu).map(({ id, label, icon: Icon }) => (
                  <li key={id}>
                    <button
                      type="button"
                      aria-current={view === id ? "page" : undefined}
                      onClick={() => setView(id)}
                      className={cx(
                        "flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-sm transition-colors min-[1100px]:text-[15px] [@media(max-height:720px)]:py-1.5",
                        view === id ? "bg-white/80 font-semibold" : "font-medium text-[#2c4139] hover:bg-white/60"
                      )}
                    >
                      <Icon size={18} aria-hidden /> {label}
                    </button>
                  </li>
                ))}
              </ul>
            </nav>

            <section aria-label="Recent analyses" className="flex min-h-0 flex-1 flex-col border-t border-[#a9cdbd] pt-3">
              <div className="flex items-center justify-between px-2 pb-1.5">
                <h2 className="text-xs font-medium text-muted">Recent</h2>
                {history.length > 0 && (
                  <button
                    type="button"
                    aria-label="Clear history"
                    title="Clear history (stored only on this device)"
                    onClick={clearHistory}
                    className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-xs font-medium text-[#2c4139] transition-colors hover:bg-white/70 hover:text-danger"
                  ><Trash2 size={13} aria-hidden /> Clear history</button>
                )}
              </div>
              <div className="min-h-0 flex-1 overflow-y-auto">
                {history.length === 0 ? (
                  <p className="px-2 text-[13px] leading-snug text-muted">Sequences you analyze appear here. They are kept only on this device.</p>
                ) : (
                  <ul className="space-y-0.5">
                    {history.map((h) => (
                      <li key={h.id}>
                        <button
                          type="button"
                          title={`${h.name}: click to load this sequence into the input`}
                          onClick={() => { setView("analyze"); setPrefill({ text: h.sequence, nonce: Date.now() }); }}
                          className="block w-full truncate rounded-lg px-2 py-1.5 text-left text-sm text-ink/90 transition-colors hover:bg-white/60"
                        >
                          <span className="font-mono text-[12.5px]">{h.sequence.slice(0, 14)}{h.sequence.length > 14 ? "..." : ""}</span>
                          <span className="text-muted"> · {h.sequence.length} bp</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </section>

            <button
              type="button"
              aria-label={`Open model manager. GeneLens${version ? ` version ${version}` : ""}. ${modelLine}. ${modelNote}.`}
              onClick={openModels}
              className="flex items-center gap-3 rounded-2xl bg-white p-2.5 text-left shadow-[0_1px_2px_rgba(15,31,26,0.06)] transition-colors hover:bg-mint-50"
            >
              <span className="grid h-10 w-10 shrink-0 place-items-center rounded-full bg-mint-200 text-emerald-ink">
                {status.state === "ready" ? <BadgeCheck size={20} aria-hidden /> : <Cpu size={20} aria-hidden />}
              </span>
              <span className="min-w-0 flex-1">
                <span className="block truncate text-sm font-semibold">GeneLens{version ? ` v${version}` : ""}</span>
                <span className="block truncate text-[11.5px] text-muted">{modelLine}</span>
                <span className="block truncate text-[11.5px] text-muted">{modelNote}</span>
              </span>
              <ChevronRight size={16} aria-hidden className="shrink-0 text-muted max-[1099px]:hidden" />
            </button>
          </aside>
        )}

        <Panel className="min-h-0 min-w-0 flex-1 overflow-hidden">
          <main aria-label={current.label} className="h-full">
            <ViewBoundary key={current.id} name={current.label}>{current.render()}</ViewBoundary>
          </main>
        </Panel>
      </div>
    </div>
  );
}
