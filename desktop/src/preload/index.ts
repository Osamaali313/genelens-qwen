import { contextBridge, ipcRenderer } from "electron";
import { Channels, type AdaptProgress, type AdaptState, type BatchProgress, type GeneLensApi } from "../shared/ipc";

// The only surface exposed to the renderer. No Node, no fs, no raw ipcRenderer.
const api: GeneLensApi = {
  listModels: () => ipcRenderer.invoke(Channels.modelList),
  importModel: () => ipcRenderer.invoke(Channels.modelImport),
  selectModel: (id) => ipcRenderer.invoke(Channels.modelSelect, { id }),
  engineStatus: () => ipcRenderer.invoke(Channels.engineStatus),
  startEngine: () => ipcRenderer.invoke(Channels.engineStart),
  stopEngine: () => ipcRenderer.invoke(Channels.engineStop),
  score: (sequence) => ipcRenderer.invoke(Channels.score, { sequence }),
  runBatch: (jobId, items) => ipcRenderer.invoke(Channels.batchRun, { jobId, items }),
  cancelBatch: (jobId) => ipcRenderer.invoke(Channels.batchCancel, { jobId }),
  onBatchProgress: (cb) => {
    const handler = (_e: unknown, p: BatchProgress) => cb(p);
    ipcRenderer.on(Channels.batchProgress, handler);
    return () => ipcRenderer.removeListener(Channels.batchProgress, handler);
  },
  openFasta: () => ipcRenderer.invoke(Channels.openFasta),
  exportResults: (req) => ipcRenderer.invoke(Channels.exportResults, req),
  appInfo: () => ipcRenderer.invoke(Channels.appInfo),
  benchmarks: () => ipcRenderer.invoke(Channels.benchmarks),
  // --- local adaptation / learning loop (still no raw ipcRenderer exposure) ---
  adaptState: () => ipcRenderer.invoke(Channels.adaptState),
  adaptOpenLabelFile: () => ipcRenderer.invoke(Channels.adaptOpenLabelFile),
  adaptLoadData: (text, name) => ipcRenderer.invoke(Channels.adaptLoadData, { text, name }),
  adaptImportLabels: (jobId, datasetId, maxRows) => ipcRenderer.invoke(Channels.adaptImportLabels, { jobId, datasetId, maxRows }),
  adaptOptimize: (jobId, name, seed) => ipcRenderer.invoke(Channels.adaptOptimize, { jobId, name, seed }),
  adaptCancel: (jobId) => ipcRenderer.invoke(Channels.adaptCancel, { jobId }),
  onAdaptProgress: (cb) => {
    const handler = (_e: unknown, p: AdaptProgress) => cb(p);
    ipcRenderer.on(Channels.adaptProgress, handler);
    return () => ipcRenderer.removeListener(Channels.adaptProgress, handler);
  },
  onAdaptStateChange: (cb) => {
    const handler = (_e: unknown, s: AdaptState) => cb(s);
    ipcRenderer.on(Channels.adaptStateChanged, handler);
    return () => ipcRenderer.removeListener(Channels.adaptStateChanged, handler);
  },
  adaptSubmitFeedback: (req) => ipcRenderer.invoke(Channels.adaptFeedback, req),
  adaptActivate: (id) => ipcRenderer.invoke(Channels.adaptActivate, { id }),
  adaptDeleteProfile: (id) => ipcRenderer.invoke(Channels.adaptDeleteProfile, { id }),
  adaptExportProfile: (id) => ipcRenderer.invoke(Channels.adaptExportProfile, { id }),
  adaptImportProfile: () => ipcRenderer.invoke(Channels.adaptImportProfile),
  adaptSetSettings: (s) => ipcRenderer.invoke(Channels.adaptSettings, s),
  adaptWipe: (what) => ipcRenderer.invoke(Channels.adaptWipe, { what, confirm: true }),
  adaptExportMemory: () => ipcRenderer.invoke(Channels.adaptExportMemory),
  adaptLog: () => ipcRenderer.invoke(Channels.adaptLog)
};

contextBridge.exposeInMainWorld("genelens", api);
