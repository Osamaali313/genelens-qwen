import { useEffect, useState } from "react";
import { BadgeCheck, Cpu, FolderInput, Play, Power, RefreshCw } from "lucide-react";
import type { EngineStatus, ModelEntry } from "@shared/ipc";
import { promptFormatOf } from "../../shared/scan/plan";
import { Button, Card, CopyButton, EmptyState, Halo, Notice, Spinner, StatusDot, ViewHeader } from "../components/ui";

const mb = (b: number) => `${(b / 1024 / 1024).toFixed(0)} MB`;

/** The prompt format a model file needs (from its manifest or the shipped-hash rule). A model reads only the format it was trained with. */
export function inputFormatLabel(promptVersion: string | null | undefined): string {
  const f = promptFormatOf(promptVersion);
  if (f === "spaced") return "Input format: spaced (one token per base)";
  if (f === "raw") return "Input format: raw";
  return "Input format: unknown: import the manifest next to the file";
}

export function Models({ status, refreshStatus, onRetry }: { status: EngineStatus; refreshStatus: () => void; onRetry: () => Promise<void> | void }) {
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = async () => { setModels(await window.genelens.listModels()); setLoaded(true); };
  useEffect(() => { void load(); }, []);

  async function importModel() {
    setBusy(true); setMsg("Importing and hashing (large files take a moment)...");
    try {
      const r = await window.genelens.importModel();
      setMsg(r.message);
      await load();
    } finally { setBusy(false); }
  }
  async function select(id: string) {
    setBusy(true); setMsg("Verifying checksum and loading model...");
    try { await window.genelens.selectModel(id); } finally { setBusy(false); }
    await load(); refreshStatus(); setMsg(null);
  }
  async function retry() {
    setBusy(true);
    try { await onRetry(); } finally { setBusy(false); refreshStatus(); }
  }

  return (
    <div className="h-full space-y-5 overflow-y-auto px-4 py-6 min-[1100px]:px-8">
      <ViewHeader title="Model manager">
        <Button onClick={() => void importModel()} disabled={busy}><FolderInput size={16} aria-hidden /> Import GGUF</Button>
        <Button tone="brand" disabled={busy || !models.length || status.state === "starting"} onClick={async () => { setBusy(true); await window.genelens.startEngine(); setBusy(false); refreshStatus(); }}><Play size={16} aria-hidden /> Start engine</Button>
        <Button disabled={status.state === "stopped"} onClick={async () => { await window.genelens.stopEngine(); refreshStatus(); }}><Power size={16} aria-hidden /> Stop</Button>
      </ViewHeader>

      <Halo>
        <Card className="flex flex-wrap items-center gap-4 p-5">
          {status.state === "starting" ? <Spinner size={18} className="text-amber-600" /> : <StatusDot state={status.state} className="h-3 w-3" />}
          <div className="min-w-0 flex-1">
            <div className="font-semibold capitalize">Inference engine: {status.state}</div>
            <div className="break-words text-sm text-muted">{status.detail}</div>
          </div>
          {status.state === "error" && (
            <Button tone="brand" disabled={busy} onClick={() => void retry()}><RefreshCw size={15} aria-hidden /> Retry</Button>
          )}
        </Card>
      </Halo>
      {status.state === "error" && <Notice tone="error">The engine could not start or stopped unexpectedly. Retry, or select the model again to re-verify its checksum. Nothing was sent anywhere.</Notice>}
      {msg && <p role="status" className="text-sm text-[#2c4139]">{msg}</p>}

      {loaded && models.length === 0 ? (
        <Halo>
          <Card>
            <EmptyState icon={<Cpu size={26} aria-hidden />} title="No model installed" action={<Button tone="brand" disabled={busy} onClick={() => void importModel()}><FolderInput size={16} aria-hidden /> Import GGUF</Button>}>
              Import the fine-tuned GGUF file (offline import: nothing is downloaded). The file is copied into the app's private data folder and its SHA-256 is recorded; it is re-verified every time the engine loads it.
            </EmptyState>
          </Card>
        </Halo>
      ) : (
        <div className="space-y-3">
          {models.map((m) => (
            <Halo key={m.id}>
              <Card className="p-5">
                <div className="flex flex-wrap items-center gap-3">
                  <div className="mr-auto min-w-0">
                    <div className="truncate font-semibold">{m.file}</div>
                    <div className="text-sm text-muted">{m.baseModel} · {m.quant} · {mb(m.bytes)} · <span data-testid="input-format">{inputFormatLabel(m.promptVersion)}</span></div>
                  </div>
                  {m.verified && <span className="inline-flex items-center gap-1 text-sm font-medium text-emerald-ink"><BadgeCheck size={16} aria-hidden /> present</span>}
                  <Button tone={m.selected ? "brand" : "white"} disabled={busy} onClick={() => void select(m.id)}>{m.selected ? "Selected (reload)" : "Use this model"}</Button>
                </div>
                <div className="mt-3 flex items-center gap-2 font-mono text-xs text-muted">
                  <span className="truncate">sha256 {m.sha256}</span>
                  <CopyButton text={m.sha256} label="Copy hash" className="shrink-0" />
                </div>
              </Card>
            </Halo>
          ))}
        </div>
      )}
    </div>
  );
}
