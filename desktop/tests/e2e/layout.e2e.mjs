// Real-window layout test: launches the built Electron app (no model needed), resizes the REAL OS window with
// user32 (SetWindowPos / ShowWindow; Electron's CDP has no Browser.setWindowBounds, and device-metrics emulation
// would not test what users get), and asserts the layout fills the window at every size,
// including maximize and restore. Screenshots go to docs/screenshots/layout-*.png.
//   npm run build && node tests/e2e/layout.e2e.mjs
import { spawn, execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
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

const profile = path.join(os.tmpdir(), "genelens_layout_profile");
rmSync(profile, { recursive: true, force: true });
mkdirSync(profile, { recursive: true });
const port = 9357;
const app = spawn(electronPath, [".", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`], {
  cwd: desktop, env: { ...process.env, GENELENS_MODEL: "", ELECTRON_RENDERER_URL: "" }, stdio: "ignore"
});

const results = [];
const check = (name, ok, detail = "") => { results.push({ name, ok: !!ok, detail }); console.log(ok ? "PASS" : "FAIL", name, detail); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Everything measured inside the page, so it reflects what the user sees. */
function measure() {
  const vw = window.innerWidth, vh = window.innerHeight;
  const rr = document.getElementById("root").getBoundingClientRect();
  const de = document.documentElement;
  const clipped = [];
  const probe = (sel) => document.querySelectorAll(sel).forEach((el) => {
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) return;
    if (r.left < -0.5 || r.top < -0.5 || r.right > vw + 0.5 || r.bottom > vh + 0.5) clipped.push(`${sel}:${(el.getAttribute("aria-label") || el.textContent || "").trim().slice(0, 24)} ${Math.round(r.left)},${Math.round(r.top)},${Math.round(r.right)},${Math.round(r.bottom)}`);
  });
  probe("header button"); probe("header nav"); probe("header span"); probe("aside"); probe("main");
  probe('textarea[aria-label="DNA sequence input"]'); probe('button[aria-label="Analyze"]'); probe('button[aria-label="Attach FASTA file"]');
  return {
    vw, vh, ow: window.outerWidth, oh: window.outerHeight,
    root: { w: Math.round(rr.width), h: Math.round(rr.height), x: Math.round(rr.left), y: Math.round(rr.top) },
    scrollW: de.scrollWidth, scrollH: de.scrollHeight, bodyScrollW: document.body.scrollWidth, bodyScrollH: document.body.scrollHeight,
    clipped
  };
}


/** Resize/maximize/restore the real top-level window of `app` (physical pixels via a DPI-aware PowerShell). Returns the window size in CSS px. */
function setWindow(pid, op, dpr, wDip = 0, hDip = 0) {
  const ps = `
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class W {
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int c);
  [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr a, int x, int y, int cx, int cy, uint f);
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  public struct RECT { public int L, T, R, B; }
}
"@
[void][W]::SetProcessDPIAware()
$h = (Get-Process -Id ${pid}).MainWindowHandle
if ($h -eq 0) { Write-Output "NOWINDOW"; exit 0 }
if ("${op}" -eq "maximize") { [void][W]::ShowWindow($h, 3) }
else {
  [void][W]::ShowWindow($h, 9)
  [void][W]::SetWindowPos($h, [IntPtr]::Zero, 40, 40, [int][math]::Round(${wDip} * ${dpr}), [int][math]::Round(${hDip} * ${dpr}), 0x0014)
}
Start-Sleep -Milliseconds 200
$r = New-Object W+RECT
[void][W]::GetWindowRect($h, [ref]$r)
Write-Output ("{0},{1}" -f ($r.R - $r.L), ($r.B - $r.T))`;
  const out = execFileSync("powershell", ["-NoProfile", "-Command", ps], { encoding: "utf8" }).trim();
  if (out === "NOWINDOW") throw new Error("could not find the app's top-level window");
  const [pw, ph] = out.split(",").map(Number);
  return { width: Math.round(pw / dpr), height: Math.round(ph / dpr) };
}

let browser;
try {
  for (let i = 0; i < 120; i++) { try { if ((await fetch(`http://127.0.0.1:${port}/json/version`)).ok) break; } catch { /* not up yet */ } await sleep(500); }
  browser = await chromium.connectOverCDP(`http://127.0.0.1:${port}`);
  let page;
  for (let i = 0; i < 60 && !page; i++) { page = browser.contexts()[0]?.pages().find((p) => p.url().startsWith("file://")); if (!page) await sleep(500); }
  if (!page) throw new Error("app window not found");
  await page.waitForSelector('textarea[aria-label="DNA sequence input"]', { timeout: 30_000 });
  const dpr = await page.evaluate(() => window.devicePixelRatio);

  const steps = [
    { name: "normal-1280x820", state: "normal", w: 1280, h: 820 },
    { name: "minimum-980x640", state: "normal", w: 980, h: 640 },
    { name: "maximized", state: "maximized" },
    { name: "restored-1280x820", state: "normal", w: 1280, h: 820 },
    { name: "wide-1600x1000", state: "normal", w: 1600, h: 1000 }
  ];
  for (const s of steps) {
    const bounds = s.state === "maximized" ? setWindow(app.pid, "maximize", dpr) : setWindow(app.pid, "size", dpr, s.w, s.h);
    await sleep(500);
    const m = await page.evaluate(measure);
    // Window frame/title bar/menu take some pixels, but the page must fill the rest: a large gap means a stale viewport.
    const frameW = bounds.width - m.vw, frameH = bounds.height - m.vh;
    check(`${s.name}: page viewport fills the real window (frame ${frameW}x${frameH}px)`, frameW >= -2 && frameW <= 40 && frameH >= -2 && frameH <= 120, `window ${bounds.width}x${bounds.height}, inner ${m.vw}x${m.vh}, dpr ${dpr}`);
    check(`${s.name}: #root equals the viewport`, m.root.w === m.vw && m.root.h === m.vh && m.root.x === 0 && m.root.y === 0, JSON.stringify(m.root));
    check(`${s.name}: no document overflow or scrollbars`, m.scrollW <= m.vw && m.scrollH <= m.vh && m.bodyScrollW <= m.vw && m.bodyScrollH <= m.vh, `scroll ${m.scrollW}x${m.scrollH} vs ${m.vw}x${m.vh}`);
    check(`${s.name}: header, sidebar, panel and input bar are not clipped`, m.clipped.length === 0, m.clipped.join(" | ") || "all inside the viewport");
    await page.screenshot({ path: path.join(shots, `layout-${s.name}.png`) });
  }

  // Walk the other views at the smallest size: nothing may overflow horizontally.
  setWindow(app.pid, "size", dpr, 980, 640);
  await sleep(500);
  for (const view of ["Batch", "Scan", "Models", "Benchmarks"]) {
    await page.click(`nav[aria-label="Primary"] button:has-text("${view}")`);
    await sleep(400);
    const m = await page.evaluate(measure);
    // the view's own scroll area must not overflow horizontally either (it would hide content behind a scrollbar)
    const innerX = await page.evaluate(() => { const sc = document.querySelector("main .overflow-y-auto"); return sc ? sc.scrollWidth - sc.clientWidth : 0; });
    check(`minimum size, ${view} view: no overflow or clipping`, m.scrollW <= m.vw && m.scrollH <= m.vh && m.clipped.length === 0 && innerX <= 1, (m.clipped.join(" | ") || `inner ${m.vw}x${m.vh}`) + ` innerOverflowX ${innerX}`);
    if (view === "Scan") await page.screenshot({ path: path.join(shots, "scan_layout-minimum-980x640.png") });
  }
} catch (e) {
  check("layout run completed without exception", false, String(e));
} finally {
  try { await browser?.close(); } catch { /* ignore */ }
  try { execFileSync("taskkill", ["/PID", String(app.pid), "/T", "/F"], { stdio: "ignore" }); } catch { /* already gone */ }
}
const out = { generatedAt: new Date().toISOString(), electron: "45.5.0", platform: `${process.platform}-${process.arch}`, results, passed: results.every((r) => r.ok) };
const dir = path.join(kit, "releases", "evidence", "windows");
mkdirSync(dir, { recursive: true });
writeFileSync(path.join(dir, "layout_e2e.json"), JSON.stringify(out, null, 2));
console.log(out.passed ? "ALL PASSED" : "FAILURES");
process.exit(out.passed ? 0 : 1);
