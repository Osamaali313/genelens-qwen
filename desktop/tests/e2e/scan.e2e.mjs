// Real end-to-end test of the long-sequence Scan view: launches the built Electron app with the REAL tuned GGUF (no mocks),
// drives the actual window over the DevTools protocol, scans a 2,100 bp sequence (59 windows at stride 35) and checks progress,
// ETA, cancel, resume, regions, exports, the Analyze long-input notice, the Why-GeneLens scorecard, a 100,000-window plan in the
// real renderer, and the 980x640 layout. Large text is delivered with the native value setter + input event (never page.fill).
// The 2,100 bp sequence is 30 consecutive DEV windows (never the frozen test split), so windows at even indices are exactly the
// dev windows and can be compared with the Hugging Face model's stored dev scores.
//   npm run build && GENELENS_MODEL=<ROOT>\models\gguf\genelens-qwen3-4b-promoter-Q5_K_M.gguf node tests/e2e/scan.e2e.mjs
import { spawn, execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const require = createRequire(import.meta.url);
const electronPath = require("electron");
const here = path.dirname(fileURLToPath(import.meta.url));
const desktop = path.resolve(here, "..", "..");
const kit = path.resolve(desktop, "..");
const shots = path.join(kit, "docs", "screenshots");
mkdirSync(shots, { recursive: true });
const model = process.env.GENELENS_MODEL;
if (!model) { console.error("set GENELENS_MODEL to the tuned GGUF"); process.exit(2); }

const readCsv = (p) => readFileSync(p, "utf8").trim().split(/\r?\n/).slice(1).map((l) => l.split(","));
const dev = readCsv(path.join(kit, "data", "clean", "dev.csv")).slice(0, 30).map(([sequence, label]) => ({ sequence, label: Number(label) }));
// GENELENS_HF_DEV: reference dev predictions of the model under test (default: the first recipe's run).
const hf = new Map(readCsv(process.env.GENELENS_HF_DEV ?? path.join(kit, "experiments", "finetuning", "run1_seed3407", "dev_predictions_tuned.csv")).map((r) => [r[0], Number(r[2])]));
const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const seq2100 = dev.map((d) => d.sequence).join("");
if (seq2100.length !== 2100) throw new Error(`expected 2100 bp, got ${seq2100.length}`);

const profile = path.join(os.tmpdir(), "genelens_scan_profile");
rmSync(profile, { recursive: true, force: true });
mkdirSync(profile, { recursive: true });
const port = 9361;
const app = spawn(electronPath, [".", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`], {
  cwd: desktop, env: { ...process.env, GENELENS_MODEL: model, ELECTRON_RENDERER_URL: "" }, stdio: "ignore"
});

const results = [];
const measured = {};
const check = (name, ok, detail = "") => { results.push({ name, ok: !!ok, detail }); console.log(ok ? "PASS" : "FAIL", name, detail); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let browser;

/** Resize the real top-level window (same user32 approach as layout.e2e.mjs). */
function setWindow(pid, dpr, wDip, hDip) {
  const ps = `
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class W {
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int c);
  [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr a, int x, int y, int cx, int cy, uint f);
}
"@
[void][W]::SetProcessDPIAware()
$h = (Get-Process -Id ${pid}).MainWindowHandle
if ($h -eq 0) { Write-Output "NOWINDOW"; exit 0 }
[void][W]::ShowWindow($h, 9)
[void][W]::SetWindowPos($h, [IntPtr]::Zero, 40, 40, [int][math]::Round(${wDip} * ${dpr}), [int][math]::Round(${hDip} * ${dpr}), 0x0014)
Start-Sleep -Milliseconds 300
Write-Output "ok"`;
  const out = execFileSync("powershell", ["-NoProfile", "-Command", ps], { encoding: "utf8" }).trim();
  if (out !== "ok") throw new Error("could not resize the app window: " + out);
}

try {
  for (let i = 0; i < 600; i++) { try { if ((await fetch(`http://127.0.0.1:${port}/json/version`)).ok) break; } catch { /* not up yet */ } await sleep(1000); }
  browser = await chromium.connectOverCDP(`http://127.0.0.1:${port}`);
  let page;
  for (let i = 0; i < 120 && !page; i++) { page = browser.contexts()[0]?.pages().find((p) => p.url().startsWith("file://")); if (!page) await sleep(1000); }
  if (!page) throw new Error("app window not found");
  const pageErrors = [];
  page.on("pageerror", (e) => pageErrors.push(String(e)));
  const dpr = await page.evaluate(() => window.devicePixelRatio);

  const setLarge = (selector, value) => page.evaluate(({ selector, value }) => {
    const el = document.querySelector(selector);
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set.call(el, value);
    el.dispatchEvent(new Event("input", { bubbles: true }));
  }, { selector, value });
  const setRange = (selector, value) => page.evaluate(({ selector, value }) => {
    const el = document.querySelector(selector);
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(el, String(value));
    el.dispatchEvent(new Event("input", { bubbles: true }));
  }, { selector, value });
  const nav = (name) => page.click(`nav[aria-label="Primary"] button:has-text("${name}")`);
  const mainText = () => page.locator("main").innerText();
  const responsive = async () => { const t = Date.now(); await page.evaluate(() => 1); return Date.now() - t; };
  const scrollToText = (sel) => page.evaluate((sel) => { const el = [...document.querySelectorAll("main h2")].find((h) => h.textContent.includes(sel)); el?.scrollIntoView({ block: "start" }); }, sel);
  const shot = (name) => page.screenshot({ path: path.join(shots, `scan_${name}.png`) });
  const scored = async () => {
    const t = await page.locator("[role=status]").first().innerText().catch(() => "");
    const m = /(\d[\d,]*)\s*\/\s*(\d[\d,]*)/.exec(t);
    return m ? { done: Number(m[1].replace(/,/g, "")), total: Number(m[2].replace(/,/g, "")), text: t } : { done: 0, total: 0, text: t };
  };
  // Downloads: capture the Blob the app hands to the anchor (a native save dialog would block the test; it is not exercised).
  await page.evaluate(() => {
    window.__dl = [];
    const make = URL.createObjectURL.bind(URL);
    const blobs = new Map();
    URL.createObjectURL = (b) => { const u = make(b); blobs.set(u, b); return u; };
    const click = HTMLAnchorElement.prototype.click;
    HTMLAnchorElement.prototype.click = function () { if (this.download) { window.__dl.push({ name: this.download, blob: blobs.get(this.href) }); return; } return click.call(this); };
  });
  const exportText = async (button) => {
    await page.evaluate(() => { window.__dl.length = 0; });
    await page.click(`button:has-text("${button}")`);
    await page.waitForFunction(() => window.__dl.length === 1, null, { timeout: 30_000 });
    return page.evaluate(async () => ({ name: window.__dl[0].name, text: await window.__dl[0].blob.text() }));
  };

  await page.waitForFunction(() => document.body.innerText.includes("Engine ready"), null, { timeout: 480_000 });
  check("engine reaches ready with the tuned model", true);

  // ---------------------------------------------------------------- nav + scorecard + empty state
  const navItems = await page.locator('nav[aria-label="Primary"] button').allInnerTexts();
  check("Scan sits between Batch and Learn in the navigation", navItems.join(",") === "Analyze,Batch,Scan,Learn,Models,Benchmarks", navItems.join(","));
  const analyzeEmpty = await mainText();
  check("Analyze empty state shows the Why GeneLens scorecard with the exact zero-shot label", analyzeEmpty.includes("Why GeneLens") && analyzeEmpty.includes("A general-purpose language model, same prompt") && analyzeEmpty.includes("0.092") && analyzeEmpty.includes("0.672"));
  await nav("Scan");
  await page.waitForSelector('textarea[aria-label="Scan sequence input"]');
  const scanEmpty = await mainText();
  check("Scan empty state: honesty banner with measured numbers, reverse-complement cost note, positioning", /not validated at genome scale/.test(scanEmpty) && /precision 0\.85 and recall 0\.82/.test(scanEmpty) && /doubles the cost/.test(scanEmpty) && /specialist, not a general chatbot/.test(scanEmpty));
  check("Fast screen is offered, off by default, with its caveats", await page.locator('input[aria-label="Fast screen (k-mer prefilter)"]').isVisible() && !(await page.locator('input[aria-label="Fast screen (k-mer prefilter)"]').isChecked()) && /unmeasured/.test(await page.evaluate(() => document.querySelector("main").textContent)));
  await shot("empty");

  // ---------------------------------------------------------------- Analyze: long input notice
  await nav("Analyze");
  await page.waitForSelector('textarea[aria-label="DNA sequence input"]');
  await setLarge('textarea[aria-label="DNA sequence input"]', seq2100);
  await page.click('button[aria-label="Analyze"]');
  await page.waitForSelector('[role="alert"]', { timeout: 15_000 });
  const alertText = await page.locator('[role="alert"]').first().innerText();
  check("2,100 bp in Analyze keeps the existing limit message", /longer than 2000 bp \(no silent truncation\)/.test(alertText), alertText.slice(0, 90));
  check("...and offers the Scan button instead of a dead end", await page.locator('button:has-text("Scan this sequence in 70 bp windows")').isVisible());
  // multi-FASTA with one long record
  await setLarge('textarea[aria-label="DNA sequence input"]', `>short1\n${dev[0].sequence}\n>long_record\n${seq2100}\n`);
  await page.click('button[aria-label="Analyze"]');
  await page.waitForSelector('button:has-text("Scan these sequences in 70 bp windows")', { timeout: 15_000 });
  check("a multi-FASTA with a long record offers Scan (or Batch anyway) instead of silently skipping it", await page.locator('button:has-text("Send to Batch anyway")').isVisible());
  await setLarge('textarea[aria-label="DNA sequence input"]', seq2100);
  await page.click('button[aria-label="Analyze"]');
  await page.click('button:has-text("Scan this sequence in 70 bp windows")');
  await page.waitForSelector("text=Cost before you run", { timeout: 15_000 });
  const cost = await mainText();
  check("the button opens Scan with the sequence prefilled: 59 windows, a time range, the formula", /Windows to consider\s*59/.test(cost) && (/spaced/i.test(model) ? /3\.0 min to 6\.4 min/.test(cost) && /spaced input/.test(cost) && /1\.21x the time per window/.test(cost) : /2\.8 min to 4\.7 min/.test(cost)) && /ceil\(\(length - 70\) \/ stride\) \+ 1/.test(cost), cost.match(/Predicted time[^\n]*\n[^\n]*/)?.[0] ?? "");
  await scrollToText("Cost before you run");
  await sleep(300);
  await shot("cost");

  // ---------------------------------------------------------------- scan: progress, ETA, cancel, resume
  const t0 = Date.now();
  await page.click('button:has-text("Start scan")');
  await page.waitForSelector("text=Scanning on this computer", { timeout: 30_000 });
  await page.waitForFunction(() => /(\d+)\s*\/\s*59/.test(document.querySelector("[role=status]")?.innerText ?? "") && Number(/(\d+)\s*\/\s*59/.exec(document.querySelector("[role=status]").innerText)[1]) >= 6, null, { timeout: 240_000 });
  const midText = await page.locator("[role=status]").first().innerText();
  check("progress shows scored/total, a measured speed and an ETA while running", /s per window/.test(midText) && /about [\d.]+ (s|min)/.test(midText), midText.replace(/\s+/g, " "));
  // leave the view while scanning: the scan must keep running and the state must survive
  const before = (await scored()).done;
  await nav("Benchmarks");
  await page.waitForSelector("text=Benchmarks (measured)");
  const benchTop = await mainText();
  check("Benchmarks shows the Why GeneLens scorecard at the top", benchTop.indexOf("Why GeneLens") >= 0 && benchTop.indexOf("Why GeneLens") < benchTop.indexOf("Test MCC with 95% intervals") && benchTop.indexOf("Why GeneLens") < benchTop.indexOf("AUROC"), `scorecard at ${benchTop.indexOf("Why GeneLens")}, first chart at ${benchTop.indexOf("Test MCC with 95% intervals")}`);
  await sleep(8000);
  await nav("Scan");
  await page.waitForSelector("[role=status]");
  const after = (await scored()).done;
  check("the scan keeps running while another tab is open (progress advanced, state survived)", after > before, `${before} -> ${after}`);
  await scrollToText("Scanning on this computer");
  await sleep(500);
  await shot("running");
  await page.click('button:has-text("Cancel")');
  await page.waitForSelector("h2:has-text('Paused')", { timeout: 120_000 });
  const paused = await scored();
  check("cancel pauses the scan with scored windows kept and a Resume button", paused.done >= after && paused.done < 59 && await page.locator('button:has-text("Resume scan")').isVisible(), `${paused.done}/59 scored`);
  await sleep(3000);
  const pausedLater = await scored();
  check("nothing is scored after cancel (the engine stopped taking work)", pausedLater.done === paused.done, `${paused.done} -> ${pausedLater.done}`);
  const tResume = Date.now();
  await page.click('button:has-text("Resume scan")');
  await page.waitForSelector("h2:has-text('Scan finished')", { timeout: 600_000 });
  const tEnd = Date.now();
  const fin = await scored();
  check("resume finishes the scan: 59 of 59 windows scored, none skipped, none errored", fin.done === 59 && /0 N, 0 prefilter, 0 errors/.test(fin.text), fin.text.replace(/\s+/g, " "));
  measured.resumedWindows = 59 - paused.done;
  measured.resumeMsPerWindowWall = Math.round((tEnd - tResume) / Math.max(1, 59 - paused.done));
  measured.firstRunWindowsBeforeCancel = paused.done;
  measured.totalWallSecondsIncludingPause = ((tEnd - t0) / 1000).toFixed(1);

  // ---------------------------------------------------------------- results: regions, exports, correctness
  const resText = await mainText();
  check("results show the regions table, the track with a data-table toggle and the threshold slider", /Regions table/.test(resText) && /Show data table/.test(resText) && (await page.locator('input[aria-label="Score threshold"]').isVisible()));
  const csv = await exportText("Per-window scores (CSV)");
  const rows = csv.text.trim().split("\n").slice(1).map((l) => l.split(","));
  check("per-window CSV: header + 59 rows, all scored, 1-based and 0-based coordinates", csv.text.split("\n")[0].startsWith("record,strand,window_index,start_0based,end_0based_exclusive,start_1based,end_1based_inclusive") && rows.length === 59 && rows.every((r) => r[9] === "scored" && Number(r[10]) >= 0 && Number(r[10]) <= 1 && Number(r[4]) - Number(r[3]) === 70 && Number(r[5]) === Number(r[3]) + 1 && Number(r[6]) === Number(r[4])), `${rows.length} rows`);
  // dev windows sit at even window indices (start = 70 * k): compare with the HF model's stored dev scores
  let worst = 0;
  for (let k = 0; k < 30; k++) {
    const p = Number(rows[2 * k][10]);
    worst = Math.max(worst, Math.abs(p - sigmoid(hf.get(dev[k].sequence))));
  }
  check("the scan's score for each of the 30 dev windows agrees with the HF model (max |dp| < 0.2)", worst < 0.2, `max |dp| = ${worst.toFixed(4)}`);
  measured.devWindowsCalledCorrectly = `${dev.filter((d, k) => (Number(rows[2 * k][10]) >= 0.5 ? 1 : 0) === d.label).length}/30 (threshold 0.5, label from dev.csv)`;
  // regions: BED consistent with an independent recomputation from the CSV
  const bed = await exportText("Regions (BED)");
  const bedLines = bed.text.trim().split("\n").filter(Boolean).map((l) => l.split("\t"));
  const refRegions = [];
  { let cur = null; for (const r of rows) { const s = Number(r[3]), e = Number(r[4]), v = Number(r[10]); if (v < 0.5) continue; if (cur && s <= cur.end) { cur.end = Math.max(cur.end, e); } else { if (cur) refRegions.push(cur); cur = { start: s, end: e }; } } if (cur) refRegions.push(cur); }
  check("BED is well formed (6 columns, 0-based half-open, inside the sequence) and equals an independent recomputation from the CSV", bedLines.length >= 1 && bedLines.length === refRegions.length && bedLines.every((c, i) => c.length === 6 && Number(c[1]) === refRegions[i].start && Number(c[2]) === refRegions[i].end && Number(c[1]) < Number(c[2]) && Number(c[2]) <= 2100 && c[5] === "+" && Number.isInteger(Number(c[4]))), `${bedLines.length} regions; first: ${bedLines[0]?.join(" ")}`);
  const bg = await exportText("Track (bedGraph)");
  const bgl = bg.text.trim().split("\n").map((l) => l.split("\t"));
  check("bedGraph is non-overlapping, ordered and inside the sequence", bgl.length > 0 && bgl.every((c, i) => c.length === 4 && Number(c[1]) < Number(c[2]) && Number(c[2]) <= 2100 && (i === 0 || Number(c[1]) >= Number(bgl[i - 1][2]))), `${bgl.length} intervals`);
  const rcsv = await exportText("Regions (CSV)");
  check("regions CSV has both coordinate systems", rcsv.text.split("\n")[0].includes("start_0based,end_0based_exclusive,start_1based,end_1based_inclusive") && rcsv.text.trim().split("\n").length === bedLines.length + 1);
  const tableRows = await page.locator("table:has-text('Start-end') tbody tr").count();
  check("the regions table lists the called regions", tableRows === bedLines.length, `${tableRows} rows`);
  await scrollToText("Model score along the sequence");
  await sleep(500);
  await shot("result");

  // threshold slider and keyboard on the track
  await setRange("#scan-threshold", 0.99);
  await sleep(300);
  const hi = (await mainText()).match(/(\d+) regions? in/)?.[1];
  await setRange("#scan-threshold", 0.5);
  await sleep(300);
  const lo = (await mainText()).match(/(\d+) regions? in/)?.[1];
  check("the threshold slider re-calls regions live (0.99 gives no more regions than 0.50)", hi !== undefined && lo !== undefined && Number(hi) <= Number(lo) && Number(lo) === bedLines.length, `0.99: ${hi}, 0.50: ${lo}`);
  await page.focus('[role="group"][aria-label^="Track of"]');
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowRight");
  const live = await page.locator('p[aria-live="polite"].sr-only').first().innerText();
  check("the track is keyboard accessible: arrows move a cursor and announce position, scores and GC", /Position \d+/.test(live) && /GC content/.test(live), live.slice(0, 120));
  await page.keyboard.press("+");
  await page.keyboard.press("+");
  const zoomed = await page.locator("text=/Viewing [\\d,]+ to [\\d,]+ of 2,100 bp/").first().innerText();
  check("keyboard zoom narrows the viewed range", !/Viewing 1 to 2,100/.test(zoomed), zoomed);
  await page.keyboard.press("0");
  await page.click('button:has-text("Show data table")');
  check("Show data table reveals the windows as a table", (await page.locator("table:has-text('Window (1-based)') tbody tr").count()) > 0);

  // ---------------------------------------------------------------- reverse-complement second pass + short input
  await page.click('main button:has-text("Clear")');
  await page.waitForSelector('textarea[aria-label="Scan sequence input"]');
  await setLarge('textarea[aria-label="Scan sequence input"]', "ACGTACGTAC");
  await page.click('button:has-text("Prepare scan")');
  await page.waitForSelector("text=/shorter than one 70 bp window/");
  check("a sequence shorter than 70 bp gets one clear refusal (no crash, nothing to start)", !(await page.locator('button:has-text("Start scan")').count()));
  await page.click('main button:has-text("Clear")');
  await page.check('input[aria-label="Also scan the reverse complement"]');
  await page.click('button:has-text("70 (no overlap)")');
  await setLarge('textarea[aria-label="Scan sequence input"]', `>two_windows_rc\n${dev[1].sequence}${dev[2].sequence}\n`);
  await page.click('button:has-text("Prepare scan")');
  await page.waitForSelector("text=Reverse-complement pass included");
  check("reverse-complement pass is explicit and doubles the windows (2 windows x 2 strands = 4)", /Windows to consider\s*4/.test(await mainText()));
  await page.click('button:has-text("Start scan")');
  await page.waitForSelector("h2:has-text('Scan finished')", { timeout: 180_000 });
  const rcCsv = await exportText("Per-window scores (CSV)");
  const rcRows = rcCsv.text.trim().split("\n").slice(1).map((l) => l.split(","));
  check("both strands were scored separately and the reverse-strand rows are marked '-'", rcRows.length === 4 && rcRows.filter((r) => r[1] === "-").length === 2 && rcRows.every((r) => r[9] === "scored"), rcRows.map((r) => `${r[1]}:${r[10]}`).join(" "));
  check("the reverse-complement bedGraph export is offered", await page.locator('button:has-text("Reverse track (bedGraph)")').isVisible());

  // ---------------------------------------------------------------- Fast screen (H prefilter) end to end
  await page.click('main button:has-text("Clear")');
  await page.click('button:has-text("35 (50% overlap, default)")');
  await page.uncheck('input[aria-label="Also scan the reverse complement"]');
  await page.check('input[aria-label="Fast screen (k-mer prefilter)"]');
  await setLarge('textarea[aria-label="Scan sequence input"]', dev.slice(0, 10).map((d) => d.sequence).join(""));
  await page.click('button:has-text("Prepare scan")');
  await page.waitForSelector("text=Cost before you run");
  const fsCost = await mainText();
  const skippedPre = Number(/Skipped before scoring\s*(\d+)/.exec(fsCost)?.[1] ?? "-1");
  check("with the Fast screen on, skipped windows are counted before the scan and shown as skipped by prefilter", skippedPre > 0 && /skipped by prefilter/.test(fsCost), `skipped ${skippedPre} of 19`);
  await page.click('button:has-text("Start scan")');
  await page.waitForSelector("h2:has-text('Scan finished')", { timeout: 300_000 });
  const fsCsv = await exportText("Per-window scores (CSV)");
  const fsRows = fsCsv.text.trim().split("\n").slice(1).map((l) => l.split(","));
  const sk = fsRows.filter((r) => r[9] === "skipped_prefilter");
  check("exports mark prefilter-skipped windows explicitly (empty model score, prefilter score kept), never a score of 0", sk.length === skippedPre && sk.every((r) => r[10] === "" && r[11] !== "") && fsRows.filter((r) => r[9] === "scored").length === 19 - skippedPre, `${sk.length} skipped_prefilter rows`);
  check("the track legend names the skipped bases", /skipped by prefilter \(not scored, not zero\)/.test(await mainText()));

  // ---------------------------------------------------------------- 100,000-window plan in the REAL renderer (planning only, no scoring)
  await page.click('main button:has-text("Clear")');
  await page.uncheck('input[aria-label="Fast screen (k-mer prefilter)"]');
  let big = "";
  { let x = 12345; const parts = []; for (let i = 0; i < 3_500_035; i += 100_000) { let s = ""; for (let j = 0; j < Math.min(100_000, 3_500_035 - i); j++) { x = (Math.imul(x, 1664525) + 1013904223) >>> 0; s += "ACGT"[x >>> 30]; } parts.push(s); } big = parts.join(""); }
  await setLarge('textarea[aria-label="Scan sequence input"]', big);
  const tp = Date.now();
  await page.click('button:has-text("Prepare scan")');
  await page.waitForSelector("text=/above the default cap of 20,000/", { timeout: 120_000 });
  measured.prepare100kWindowsMs = Date.now() - tp;
  const bigText = await mainText();
  check("a 3.5 Mbp input (100,000 windows) is prepared in the real window and stopped by the cap with an explicit message", /100,000 windows, above the default cap of 20,000/.test(bigText) && /Raise the cap/.test(bigText) && (await page.locator('button:has-text("Start scan")').isDisabled()), `prepared in ${measured.prepare100kWindowsMs} ms`);
  measured.rendererRoundTripMsWith100kPrepared = await responsive();
  check("the renderer stays responsive with 100,000 windows prepared", measured.rendererRoundTripMsWith100kPrepared < 1000, `${measured.rendererRoundTripMsWith100kPrepared} ms round trip`);
  await page.click('button:has-text("Raise the cap")');
  check("raising the cap needs an explicit confirmation step", await page.locator('button:has-text("Yes, raise the cap")').isVisible());
  await page.click('button:has-text("Keep the default cap")');
  await page.click('main button:has-text("Clear")');

  // ---------------------------------------------------------------- 980x640: nothing clipped, no overflow; screenshots
  // reload a finished scan so the result view can be photographed at the minimum size
  await setLarge('textarea[aria-label="Scan sequence input"]', seq2100.slice(0, 700));
  await page.click('button:has-text("Prepare scan")');
  await page.click('button:has-text("Start scan")');
  await page.waitForSelector("h2:has-text('Scan finished')", { timeout: 300_000 });
  setWindow(app.pid, dpr, 980, 640);
  await sleep(700);
  const lay = await page.evaluate(() => {
    const vw = window.innerWidth, vh = window.innerHeight, de = document.documentElement;
    const sc = document.querySelector("main .overflow-y-auto");
    const clipped = [];
    document.querySelectorAll("header button, header nav, aside, main").forEach((el) => { const r = el.getBoundingClientRect(); if (r.width && (r.left < -0.5 || r.top < -0.5 || r.right > vw + 0.5 || r.bottom > vh + 0.5)) clipped.push(el.tagName + ":" + (el.textContent || "").trim().slice(0, 20)); });
    return { vw, vh, scrollW: de.scrollWidth, scrollH: de.scrollHeight, innerOverflowX: sc ? sc.scrollWidth - sc.clientWidth : 0, clipped };
  });
  check("Scan at 980x640: no document overflow, no horizontal overflow in the scroll area, header/sidebar/main not clipped", lay.scrollW <= lay.vw && lay.scrollH <= lay.vh && lay.innerOverflowX <= 1 && lay.clipped.length === 0, JSON.stringify(lay));
  await scrollToText("Model score along the sequence");
  await sleep(500);
  await shot("result_980x640");
  await page.click('main button:has-text("Clear")');
  await sleep(300);
  await shot("empty_980x640");
  setWindow(app.pid, dpr, 1280, 820);

  check("no uncaught page errors during the whole run", pageErrors.length === 0, pageErrors.join(" | ").slice(0, 200));
} catch (e) {
  check("test run completed without exception", false, String(e));
} finally {
  try { await browser?.close(); } catch { /* ignore */ }
  try { execFileSync("taskkill", ["/PID", String(app.pid), "/T", "/F"], { stdio: "ignore" }); } catch { app.kill(); }
}
const out = { generatedAt: new Date().toISOString(), model: path.basename(model), electron: "45.5.0", platform: `${process.platform}-${process.arch}`, measured, results, passed: results.every((r) => r.ok) };
const dir = path.join(kit, "releases", "evidence", "windows");
mkdirSync(dir, { recursive: true });
writeFileSync(path.join(dir, `scan_e2e${process.env.GENELENS_EVIDENCE_TAG ? "_" + process.env.GENELENS_EVIDENCE_TAG : ""}.json`), JSON.stringify(out, null, 2));
console.log(out.passed ? "ALL PASSED" : "FAILURES", JSON.stringify(measured));
process.exit(out.passed ? 0 : 1);
