// Stress / failure-mode end-to-end test of the real Electron app with a REAL tuned GGUF (no mocks).
//   npm run build && GENELENS_MODEL=<tuned.gguf> node tests/e2e/stress.e2e.mjs
// Covers: effective CSP, hostile input, input-size limits, rapid repeated actions, cancel, engine crash and recovery,
// concurrent engine starts (no orphan processes), memory growth, real network connections, and clean shutdown.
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
const model = process.env.GENELENS_MODEL;
if (!model) { console.error("set GENELENS_MODEL to the tuned GGUF"); process.exit(2); }

const dev = readFileSync(path.join(kit, "data", "clean", "dev.csv"), "utf8").trim().split(/\r?\n/).slice(1).map((l) => l.split(",")[0]);
const profile = path.join(os.tmpdir(), "genelens_stress_profile");
rmSync(profile, { recursive: true, force: true });
mkdirSync(profile, { recursive: true });
const port = 9344;
const app = spawn(electronPath, [".", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`], {
  cwd: desktop, env: { ...process.env, GENELENS_MODEL: model, ELECTRON_RENDERER_URL: "" }, stdio: "ignore"
});

const results = [];
const check = (name, ok, detail = "") => { results.push({ name, ok: !!ok, detail }); console.log(ok ? "PASS" : "FAIL", name, detail); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---- Windows process helpers
function processes() {
  const out = execFileSync("powershell", ["-NoProfile", "-Command",
    "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name,WorkingSetSize | ConvertTo-Json -Compress"], { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
  const j = JSON.parse(out); return Array.isArray(j) ? j : [j];
}
function descendants(rootPid) {
  const all = processes(); const set = new Set([rootPid]); let grew = true;
  while (grew) { grew = false; for (const p of all) if (!set.has(p.ProcessId) && set.has(p.ParentProcessId)) { set.add(p.ProcessId); grew = true; } }
  return all.filter((p) => set.has(p.ProcessId));
}
const servers = () => descendants(app.pid).filter((p) => /^llama-server/i.test(p.Name));
const allServersOnMachine = () => processes().filter((p) => /^llama-server/i.test(p.Name));
const rssMb = (procs) => procs.reduce((a, p) => a + (p.WorkingSetSize || 0), 0) / 1048576;

let browser, page;
try {
  for (let i = 0; i < 600; i++) { try { if ((await fetch(`http://127.0.0.1:${port}/json/version`)).ok) break; } catch { /* not up yet */ } await sleep(1000); }
  browser = await chromium.connectOverCDP(`http://127.0.0.1:${port}`);
  for (let i = 0; i < 120 && !page; i++) { page = browser.contexts()[0]?.pages().find((p) => p.url().startsWith("file://")); if (!page) await sleep(1000); }
  if (!page) throw new Error("app window not found");
  await page.waitForFunction(() => document.body.innerText.includes("Engine ready"), null, { timeout: 480_000 });
  check("engine reaches ready", true);

  // ---- 1. the CSP really is enforced in the packaged-style (file://) page
  const csp = await page.evaluate(async () => {
    const meta = document.querySelector('meta[http-equiv="Content-Security-Policy"]')?.getAttribute("content") ?? "";
    // NOTE: an eval() probe is meaningless here: code run through the DevTools protocol is allowed to bypass the eval
    // restriction. The policy text is asserted in Node below (no 'unsafe-eval'), plus a real injected-inline-script probe.
    let inlineBlocked = true; window.__x = 0; const s = document.createElement("script"); s.textContent = "window.__x = 1"; document.head.appendChild(s); inlineBlocked = window.__x === 0;
    let fetchBlocked = false; try { await fetch("http://127.0.0.1:1/", { mode: "no-cors" }); } catch { fetchBlocked = true; }
    return { meta, inlineBlocked, fetchBlocked };
  });
  check("CSP meta tag is present with connect-src 'none'", /connect-src 'none'/.test(csp.meta), csp.meta.slice(0, 60));
  const scriptSrc = (csp.meta.split(";").map((d) => d.trim()).find((d) => d.startsWith("script-src")) ?? "");
  check("CSP script-src is strict: 'self' only, no 'unsafe-eval' and no 'unsafe-inline'", /^script-src 'self'$/.test(scriptSrc), scriptSrc);
  check("an injected inline script does not run (CSP enforced on this file:// page)", csp.inlineBlocked);
  check("renderer cannot even reach loopback (fetch to 127.0.0.1 blocked)", csp.fetchBlocked);

  // ---- 2. hostile and oversized input must not freeze or crash the UI
  const ta = 'textarea[aria-label="DNA sequence input"]';
  const responsive = async () => { const t0 = Date.now(); const ok = await page.evaluate(() => 1 + 1) === 2; return { ok, ms: Date.now() - t0 }; };
  const hostile = ["<script>alert(1)</script>ACGT", "'; DROP TABLE x;--", "../../../etc/passwd", "ACGT".repeat(600) + "\u0000‮", "=HYPERLINK(\"http://evil\")", "🧬".repeat(500)];
  let hostileOk = true;
  for (const h of hostile) {
    await page.fill(ta, h); await page.click('button[aria-label="Analyze"]');
    await sleep(300);
    const r = await responsive();
    const body = await page.evaluate(() => document.body.innerHTML);
    if (!(r.ok && r.ms < 3000 && !body.includes("<script>alert(1)"))) { hostileOk = false; console.log("  hostile input problem:", JSON.stringify(h.slice(0, 20)), r); }
  }
  check("6 hostile inputs (script tags, SQL, path traversal, control chars, formulas, emoji): UI responsive, nothing injected", hostileOk);
  // Large text is delivered the way a browser paste delivers it (native value setter + input event). Playwright's
  // page.fill() pushes it through a DevTools editing command that takes minutes on hundreds of KB and freezes the page:
  // measured as a test-harness artefact (the app itself handles the same input in about 1 s).
  const setLarge = (selector, value) => page.evaluate(({ selector, value }) => {
    const el = document.querySelector(selector);
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set.call(el, value);
    el.dispatchEvent(new Event("input", { bubbles: true }));
  }, { selector, value });
  const huge = "ACGT".repeat(1_250_000); // 5 MB pasted into the single-sequence box
  const t0 = Date.now();
  await setLarge(ta, huge); await page.click('button[aria-label="Analyze"]');
  await page.waitForSelector('[role="alert"]', { timeout: 30_000 });
  const hugeMs = Date.now() - t0;
  check("5 MB pasted sequence is rejected quickly with an alert (no freeze)", hugeMs < 20_000 && (await responsive()).ok, `${hugeMs} ms`);

  // ---- 3. FASTA with 6,000 records: capped at 5,000 and the user is told
  await setLarge(ta, "");
  await page.click("text=Batch");
  const rec = ">r\n" + dev[0] + "\n";
  await setLarge('textarea[aria-label="Batch FASTA input"]', rec.repeat(6000));
  const tl = Date.now();
  await page.click("button:has-text('Load sequences')");
  await page.waitForSelector("[role=status]", { timeout: 60_000 });
  const statusMsg = await page.locator("[role=status]").first().innerText();
  check("6,000-record paste is loaded as 5,000 with an explicit truncation notice", /only the first 5000/.test(statusMsg), `${statusMsg.slice(0, 110)} (${Date.now() - tl} ms)`);
  check("UI remains responsive with 5,000 rows loaded", (await responsive()).ms < 3000);

  // ---- 4. cancel a running batch; the engine must stay usable
  await page.click("text=New analysis"); await page.click("text=Batch");
  const small = dev.slice(0, 40).map((s, i) => `>c${i}\n${s}`).join("\n");
  await page.fill('textarea[aria-label="Batch FASTA input"]', small);
  await page.click("button:has-text('Load sequences')");
  const rssBefore = rssMb(descendants(app.pid));
  await page.click("button:has-text('Run')");
  await sleep(6000);
  await page.click("button:has-text('Cancel')");
  await page.waitForSelector("text=Cancelled.", { timeout: 60_000 });
  const doneAtCancel = await page.locator("tbody tr td.font-mono").allInnerTexts();
  check("cancelling a 40-sequence batch stops it before completion", doneAtCancel.filter((s) => s !== "-").length < 40, `scored=${doneAtCancel.filter((s) => s !== "-").length}/40`);
  await sleep(4000); // let in-flight requests drain
  const afterCancel = (await page.locator("tbody tr td.font-mono").allInnerTexts()).filter((s) => s !== "-").length;
  await sleep(6000);
  const later = (await page.locator("tbody tr td.font-mono").allInnerTexts()).filter((s) => s !== "-").length;
  check("no further rows are scored after cancellation settles", later === afterCancel, `${afterCancel} -> ${later}`);
  const single = await page.evaluate((s) => window.genelens.score(s), dev[1]);
  check("engine still scores correctly after a cancelled batch", single.p1 >= 0 && single.p1 <= 1, `p1=${single.p1.toFixed(4)}`);

  // ---- 5. rapid repeated start requests must not leave orphan engines
  const before = servers().length;
  const starts = await Promise.all(Array.from({ length: 6 }, () => page.evaluate(() => window.genelens.startEngine())));
  await sleep(2000);
  const after = servers();
  check("6 concurrent engine starts leave exactly one llama-server child", before === 1 && after.length === 1, `before=${before} after=${after.length} states=${starts.map((s) => s.state).join(",")}`);
  const sc = await page.evaluate((s) => window.genelens.score(s), dev[2]);
  check("engine works after the start storm", sc.p1 >= 0 && sc.p1 <= 1);

  // ---- 6. engine crash: kill the child, expect a visible error and a working restart
  const victim = servers()[0];
  execFileSync("taskkill", ["/PID", String(victim.ProcessId), "/F"], { stdio: "ignore" });
  await sleep(1500);
  let failedFast = false; const tk = Date.now();
  try { await page.evaluate((s) => window.genelens.score(s), dev[3]); } catch { failedFast = true; }
  check("scoring after the engine was killed fails fast with an error (no hang)", failedFast && Date.now() - tk < 10_000, `${Date.now() - tk} ms`);
  await page.waitForFunction(() => /Engine error/i.test(document.body.innerText), null, { timeout: 15_000 }).then(() => check("UI shows 'Engine error' after the crash", true), () => check("UI shows 'Engine error' after the crash", false));
  const rs = await page.evaluate(() => window.genelens.startEngine());
  check("engine restarts after a crash", rs.state === "ready", rs.state + ": " + rs.detail);
  const sc2 = await page.evaluate((s) => window.genelens.score(s), dev[3]);
  check("scoring works again after restart", sc2.p1 >= 0 && sc2.p1 <= 1);
  check("still exactly one llama-server child after the crash cycle", servers().length === 1, `n=${servers().length}`);

  // ---- 7. real network connections made by the app's whole process tree
  const pids = new Set(descendants(app.pid).map((p) => String(p.ProcessId)));
  const ns = execFileSync("netstat", ["-ano", "-p", "tcp"], { encoding: "utf8" }).split(/\r?\n/).map((l) => l.trim().split(/\s+/)).filter((c) => c.length >= 5 && pids.has(c[4]));
  const nonLoop = ns.filter((c) => !/^(127\.0\.0\.1|\[::1\]|0\.0\.0\.0|\[::\])/.test(c[2]) && c[3] !== "LISTENING");
  const listeners = ns.filter((c) => c[3] === "LISTENING");
  check("no TCP connection from the app tree to any non-loopback address", nonLoop.length === 0, nonLoop.map((c) => `${c[1]}->${c[2]}`).join(",") || `${ns.length} sockets, all loopback`);
  check("all listening sockets are on 127.0.0.1", listeners.every((c) => c[1].startsWith("127.0.0.1:")), listeners.map((c) => c[1]).join(","));
  const udp = execFileSync("netstat", ["-ano", "-p", "udp"], { encoding: "utf8" }).split(/\r?\n/).map((l) => l.trim().split(/\s+/)).filter((c) => c.length >= 4 && pids.has(c[c.length - 1]) && !/^(127\.|\[::1\])/.test(c[1]));
  check("no UDP sockets bound beyond loopback by the app tree (no mDNS/QUIC/WebRTC)", udp.length === 0, udp.map((c) => c[1]).join(",") || "none");

  // ---- 8. memory after all of the above
  const rssAfter = rssMb(descendants(app.pid));
  check("total app-tree memory did not balloon (< +30% vs before the batch tests)", rssAfter < rssBefore * 1.3, `${Math.round(rssBefore)} MB -> ${Math.round(rssAfter)} MB`);

  // ---- 9. graceful shutdown leaves nothing behind
  await page.close().catch(() => {});
  for (let i = 0; i < 20 && allServersOnMachine().length; i++) await sleep(500);
  const left = allServersOnMachine().length;
  check("closing the window stops the app and leaves no llama-server process", left === 0, `remaining=${left}`);
} catch (e) {
  check("stress run completed without exception", false, String(e));
} finally {
  try { await browser?.close(); } catch { /* ignore */ }
  try { execFileSync("taskkill", ["/PID", String(app.pid), "/T", "/F"], { stdio: "ignore" }); } catch { /* already gone */ }
}
const out = { generatedAt: new Date().toISOString(), model: path.basename(model), electron: "45.5.0", platform: `${process.platform}-${process.arch}`, results, passed: results.every((r) => r.ok) };
const dir = path.join(kit, "releases", "evidence", "windows");
mkdirSync(dir, { recursive: true });
writeFileSync(path.join(dir, `stress_app_e2e${process.env.GENELENS_EVIDENCE_TAG ? "_" + process.env.GENELENS_EVIDENCE_TAG : ""}.json`), JSON.stringify(out, null, 2));
console.log(out.passed ? "ALL PASSED" : "FAILURES");
process.exit(out.passed ? 0 : 1);
