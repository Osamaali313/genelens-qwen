/**
 * Offer text as a file download from the renderer (Blob + anchor). Used by the Scan exports: the existing exportResults IPC
 * only accepts rows of {id, length, gc, label, p1, note} (csv/json, at most 5,000), which cannot carry BED/bedGraph or
 * 100,000 per-window rows, and this workstream may not add IPC. In Electron the download opens the native save dialog.
 * blob: URLs are allowed by the offline guard in the main process (they never leave the process); no network is involved.
 */
export function downloadText(filename: string, text: string, mime = "text/plain"): void {
  const blob = new Blob([text], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
