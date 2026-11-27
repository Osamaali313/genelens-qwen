import { app, BrowserWindow, dialog, ipcMain, session, type IpcMainInvokeEvent } from "electron";
import { existsSync, readFileSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import {
  BatchCancelRequest, BatchRequest, Channels, ExportRequest, ModelSelectRequest, ScoreRequest,
  type BatchProgress, type EngineStatus
} from "../shared/ipc";
import { csvCell } from "../shared/csv";
import { ModelStore } from "./models";
import { Sidecar } from "./sidecar";
import { AdaptService } from "./adapt";
import { LastStartError } from "./engine-status";
import {
  AdaptActivateRequest, AdaptCancelRequest, AdaptFeedbackRequest, AdaptIdRequest, AdaptImportRequest, AdaptLoadRequest,
  AdaptOptimizeRequest, AdaptSettingsRequest, AdaptWipeRequest
} from "../shared/ipc";

const isDev = !app.isPackaged && !!process.env["ELECTRON_RENDERER_URL"];
const resourcesRoot = app.isPackaged ? process.resourcesPath : path.join(app.getAppPath(), "resources");
const smoke = process.argv.includes("--smoke-test");

let win: BrowserWindow | null = null;
let store: ModelStore;
let engine: Sidecar;
let adapt: AdaptService;
const batches = new Map<string, { cancelled: boolean }>();

/** Only our own renderer may call IPC (blocks injected/navigated frames). */
function trusted(e: IpcMainInvokeEvent): boolean {
  const url = e.senderFrame?.url ?? "";
  return url.startsWith("file://") || (isDev && url.startsWith(process.env["ELECTRON_RENDERER_URL"]!));
}
function handle<T>(channel: string, fn: (e: IpcMainInvokeEvent, arg: unknown) => Promise<T> | T) {
  ipcMain.handle(channel, (e, arg) => {
    if (!trusted(e)) throw new Error("untrusted IPC sender");
    return fn(e, arg);
  });
}

function hardenSession() {
  const ses = session.defaultSession;
  // Offline guard: the renderer may load only its own files (or the dev server on localhost).
  ses.webRequest.onBeforeRequest((details, cb) => {
    const u = details.url;
    // Packaged builds: only the app's own files. Loopback http/ws is allowed solely for the Vite dev server.
    const ok = u.startsWith("file://") || u.startsWith("devtools://") || u.startsWith("data:") || u.startsWith("blob:") ||
      (isDev && (/^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?\//.test(u) || /^wss?:\/\/(localhost|127\.0\.0\.1)(:\d+)?\//.test(u)));
    cb({ cancel: !ok });
  });
  ses.webRequest.onHeadersReceived((details, cb) => {
    const csp = isDev
      ? "default-src 'self' http://localhost:* ws://localhost:*; script-src 'self' 'unsafe-inline' http://localhost:*; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; connect-src 'self' ws://localhost:* http://localhost:*"
      : "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'";
    cb({ responseHeaders: { ...details.responseHeaders, "Content-Security-Policy": [csp] } });
  });
  ses.setPermissionRequestHandler((_wc, _perm, cb) => cb(false));
  ses.setPermissionCheckHandler(() => false);
}

function createWindow() {
  win = new BrowserWindow({
    width: 1280, height: 820, minWidth: 980, minHeight: 640, backgroundColor: "#e9f7f0", title: "GeneLens",
    // Window/taskbar icon (the .exe itself is not re-signed or re-iconed in unsigned builds).
    ...(existsSync(path.join(resourcesRoot, "icon.png")) ? { icon: path.join(resourcesRoot, "icon.png") } : {}),
    webPreferences: {
      preload: path.join(__dirname, "../preload/index.js"),
      contextIsolation: true, sandbox: true, nodeIntegration: false, webSecurity: true,
      allowRunningInsecureContent: false, devTools: !app.isPackaged, spellcheck: false
    }
  });
  win.webContents.on("will-navigate", (e) => e.preventDefault());
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  if (isDev) void win.loadURL(process.env["ELECTRON_RENDERER_URL"]!);
  else void win.loadFile(path.join(__dirname, "../renderer/index.html"));
}

/** Remembers why the last start failed so the status poll does not replace it with the sidecar's bare "engine stopped". */
const startError = new LastStartError();

async function startEngine(): Promise<EngineStatus> {
  const sel = store.selectedPath();
  if (!sel) return startError.record({ state: "error", modelId: null, detail: "no model installed: import a GGUF in the Models tab" });
  const v = await store.verify(sel.id);
  if (!v.ok) return startError.record({ state: "error", modelId: sel.id, detail: v.detail });
  // The prompt format travels with the model (registry entry, from its manifest); the engine refuses an unknown one.
  return startError.record(await engine.start(sel.path, sel.id, sel.promptVersion));
}

function registerIpc() {
  handle(Channels.modelList, () => store.list());
  handle(Channels.modelImport, async () => {
    const r = await dialog.showOpenDialog(win!, { properties: ["openFile"], filters: [{ name: "GGUF model", extensions: ["gguf"] }] });
    if (r.canceled || !r.filePaths[0]) return { ok: false, message: "cancelled" };
    return store.importFile(r.filePaths[0]);
  });
  handle(Channels.modelSelect, async (_e, arg) => {
    const { id } = ModelSelectRequest.parse(arg);
    if (!store.select(id)) return startError.record({ state: "error", modelId: id, detail: "unknown model" });
    return startEngine();
  });
  handle(Channels.engineStatus, () => startError.view(engine.getStatus()));
  handle(Channels.engineStart, () => startEngine());
  handle(Channels.engineStop, () => { startError.clear(); return engine.stop(); });
  // The unadapted result is always returned as before; when a compatible local profile is active the adapted result rides along.
  handle(Channels.score, async (_e, arg) => {
    const { sequence } = ScoreRequest.parse(arg);
    return adapt.decorate(sequence, await engine.score(sequence));
  });
  handle(Channels.batchRun, async (e, arg) => {
    const req = BatchRequest.parse(arg);
    const job = { cancelled: false };
    batches.set(req.jobId, job);
    let done = 0;
    let next = 0;
    const worker = async () => {
      while (!job.cancelled) {
        const i = next++;
        if (i >= req.items.length) return;
        const it = req.items[i];
        let result: BatchProgress["result"];
        try {
          const s = await engine.score(it.sequence);
          const d = adapt.decorate(it.sequence, s, false);
          result = { id: it.id, p1: s.p1, label: s.label, sequenceHash: d.sequenceHash, adapted: d.adapted };
        } catch (err) {
          result = { id: it.id, p1: null, label: null, error: (err as Error).message };
        }
        done++;
        e.sender.send(Channels.batchProgress, { jobId: req.jobId, done, total: req.items.length, result } satisfies BatchProgress);
      }
    };
    await Promise.all([worker(), worker()]); // matches the sidecar's 2 parallel slots
    e.sender.send(Channels.batchProgress, { jobId: req.jobId, done, total: req.items.length, finished: true, cancelled: job.cancelled } satisfies BatchProgress);
    batches.delete(req.jobId);
  });
  handle(Channels.batchCancel, (_e, arg) => {
    const { jobId } = BatchCancelRequest.parse(arg);
    const j = batches.get(jobId);
    if (j) j.cancelled = true;
  });
  handle(Channels.openFasta, async () => {
    const r = await dialog.showOpenDialog(win!, { properties: ["openFile"], filters: [{ name: "FASTA / text", extensions: ["fa", "fasta", "fna", "txt"] }] });
    if (r.canceled || !r.filePaths[0]) return null;
    const p = r.filePaths[0];
    // 5,000 records x 2,000 bp is about 10 MB: anything beyond 16 MB is not a valid batch for this app.
    if (statSync(p).size > 16 * 1024 * 1024) throw new Error("file larger than 16 MB");
    return { name: path.basename(p), text: readFileSync(p, "utf8") };
  });
  handle(Channels.exportResults, async (_e, arg) => {
    const req = ExportRequest.parse(arg);
    const r = await dialog.showSaveDialog(win!, { defaultPath: `genelens-results.${req.format}` });
    if (r.canceled || !r.filePath) return { saved: false };
    const header = ["id", "length", "gc_fraction", "label", "p1_model_score", "note"];
    const body = req.format === "json"
      ? JSON.stringify({ tool: "GeneLens", note: "research use only; p1 is an uncalibrated model score", rows: req.rows }, null, 2)
      : [header.join(","), ...req.rows.map((x) => [x.id, x.length, x.gc.toFixed(4), x.label, x.p1?.toFixed(6) ?? "", x.note ?? ""].map(csvCell).join(","))].join("\n");
    writeFileSync(r.filePath, body);
    return { saved: true, path: r.filePath };
  });
  handle(Channels.appInfo, () => ({ version: app.getVersion(), platform: process.platform, arch: process.arch, offlineGuard: true }));
  handle(Channels.benchmarks, () => {
    const p = path.join(resourcesRoot, "benchmarks.json");
    return existsSync(p) ? JSON.parse(readFileSync(p, "utf8")) : null;
  });

  // ---- local adaptation / learning loop: every handler validates its payload; all work happens in this process ----
  handle(Channels.adaptState, () => adapt.state());
  handle(Channels.adaptOpenLabelFile, async () => {
    const r = await dialog.showOpenDialog(win!, { properties: ["openFile"], filters: [{ name: "Labelled sequences", extensions: ["csv", "tsv", "txt", "fa", "fasta"] }] });
    if (r.canceled || !r.filePaths[0]) return null;
    const p = r.filePaths[0];
    if (statSync(p).size > 32 * 1024 * 1024) throw new Error("file larger than 32 MB");
    return { name: path.basename(p), text: readFileSync(p, "utf8") };
  });
  handle(Channels.adaptLoadData, (_e, arg) => { const q = AdaptLoadRequest.parse(arg); return adapt.loadData(q.text, q.name); });
  handle(Channels.adaptImportLabels, (_e, arg) => { const q = AdaptImportRequest.parse(arg); return adapt.importLabels(q.jobId, q.datasetId, q.maxRows); });
  handle(Channels.adaptOptimize, (_e, arg) => { const q = AdaptOptimizeRequest.parse(arg); return adapt.optimizeNow(q.jobId, q.name, q.seed); });
  handle(Channels.adaptCancel, (_e, arg) => adapt.cancel(AdaptCancelRequest.parse(arg).jobId));
  handle(Channels.adaptFeedback, (_e, arg) => adapt.submitFeedback(AdaptFeedbackRequest.parse(arg)));
  handle(Channels.adaptActivate, (_e, arg) => adapt.activate(AdaptActivateRequest.parse(arg).id));
  handle(Channels.adaptDeleteProfile, (_e, arg) => adapt.deleteProfile(AdaptIdRequest.parse(arg).id));
  handle(Channels.adaptExportProfile, async (_e, arg) => {
    const out = adapt.exportProfile(AdaptIdRequest.parse(arg).id);
    const r = await dialog.showSaveDialog(win!, { defaultPath: out.fileName, filters: [{ name: "GeneLens profile", extensions: ["json"] }] });
    if (r.canceled || !r.filePath) return { saved: false };
    writeFileSync(r.filePath, out.text);
    return { saved: true, path: r.filePath };
  });
  handle(Channels.adaptImportProfile, async () => {
    const r = await dialog.showOpenDialog(win!, { properties: ["openFile"], filters: [{ name: "GeneLens profile", extensions: ["json"] }] });
    if (r.canceled || !r.filePaths[0]) return { ok: false, message: "cancelled", state: adapt.state() };
    if (statSync(r.filePaths[0]).size > 8 * 1024 * 1024) return { ok: false, message: "file larger than 8 MB", state: adapt.state() };
    return adapt.importProfile(readFileSync(r.filePaths[0], "utf8"));
  });
  handle(Channels.adaptSettings, (_e, arg) => adapt.setSettings(AdaptSettingsRequest.parse(arg)));
  handle(Channels.adaptWipe, (_e, arg) => adapt.wipe(AdaptWipeRequest.parse(arg).what));
  handle(Channels.adaptExportMemory, async () => {
    const out = adapt.exportMemory();
    const r = await dialog.showSaveDialog(win!, { defaultPath: "genelens-feedback-memory.csv", filters: [{ name: "CSV", extensions: ["csv"] }] });
    if (r.canceled || !r.filePath) return { saved: false };
    writeFileSync(r.filePath, out.text);
    return { saved: true, path: r.filePath, rows: out.rows };
  });
  handle(Channels.adaptLog, () => adapt.log());
}

/** Headless real-model check used by CI and installer smoke tests. Exit codes: 0 ok, 10 no engine, 11 no model, 12 start failed, 13 score failed. */
async function runSmokeTest() {
  const outArg = process.argv.find((a) => a.startsWith("--smoke-out="));
  const outPath = outArg ? outArg.slice("--smoke-out=".length) : path.join(app.getPath("userData"), "smoke-result.json");
  const result: Record<string, unknown> = { time: new Date().toISOString(), platform: process.platform, arch: process.arch };
  let code = 0;
  try {
    const modelEnv = process.env["GENELENS_MODEL"];
    if (modelEnv) await store.importFile(modelEnv);
    const sel = store.selectedPath();
    if (!sel) { code = 11; result["error"] = "no model installed"; }
    else {
      const st = await startEngine();
      result["engine"] = st;
      if (st.state !== "ready") code = st.detail.includes("binary missing") ? 10 : 12;
      else {
        const seq = "GGCGCGCCCGGCCCGGCGCCCTATAAAAGGCGCGGGCCGGCGCGGGCCCGCGCGGGGCCCGGGCGCGCGC".slice(0, 70);
        const a = await engine.score(seq);
        const b = await engine.score(seq);
        result["score"] = a; result["repeatIdentical"] = a.p1 === b.p1;
        if (!(a.p1 >= 0 && a.p1 <= 1)) code = 13;
      }
    }
  } catch (err) {
    code = 13; result["error"] = (err as Error).message;
  }
  result["exitCode"] = code;
  writeFileSync(outPath, JSON.stringify(result, null, 2));
  await engine.stop();
  app.exit(code);
}

// Never let an inherited proxy configuration reroute the main process's loopback calls to the engine.
for (const k of Object.keys(process.env)) if (/(^|_)proxy$/i.test(k) || k === "NODE_USE_ENV_PROXY") delete process.env[k];
process.env["NO_PROXY"] = "127.0.0.1,localhost";

app.whenReady().then(async () => {
  hardenSession();
  store = new ModelStore(path.join(app.getPath("userData"), "models"));
  engine = new Sidecar(resourcesRoot);
  adapt = new AdaptService({
    // Profiles, the feedback memory and the decision log live here and nowhere else.
    root: path.join(app.getPath("userData"), "profiles"),
    scorer: engine,
    engineReady: () => engine.getStatus().state === "ready",
    getModel: () => {
      const id = engine.getStatus().modelId ?? store.selectedPath()?.id ?? null;
      const m = id ? store.list().find((x) => x.id === id) : undefined;
      return m ? { sha256: m.sha256, promptVersion: m.promptVersion } : null;
    },
    emit: (channel, payload) => { if (win && !win.isDestroyed()) win.webContents.send(channel, payload); }
  });
  registerIpc();
  if (smoke) { void runSmokeTest(); return; }
  // Test/CI hook: import the GGUF named by GENELENS_MODEL when no model is installed yet (never network).
  const preload = process.env["GENELENS_MODEL"];
  if (preload && store.list().length === 0) {
    try { await store.importFile(preload); } catch (err) { console.error("GENELENS_MODEL import failed:", (err as Error).message); }
  }
  createWindow();
  app.on("activate", () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
});

app.on("web-contents-created", (_e, wc) => {
  wc.on("will-attach-webview", (ev) => ev.preventDefault());
  wc.setWindowOpenHandler(() => ({ action: "deny" })); // the app never opens external URLs
});
app.on("window-all-closed", () => { void engine?.stop(); if (process.platform !== "darwin") app.quit(); });
app.on("before-quit", () => { void engine?.stop(); });
