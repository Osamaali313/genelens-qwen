// Real-window screenshots + text checks of three views of the BUILT app with a model loaded:
//   Analyze empty state (the "Why GeneLens" scorecard), Models (input-format wording) and Scan (the cost panel with the prompt-format-aware estimate).
//   cd desktop && npm run build && GENELENS_MODEL=<gguf> node scripts/views-shots.mjs [--sizes 1280x820,980x640]
// Drives the REAL window (Playwright's Electron launcher resizes the BrowserWindow itself; no viewport emulation). Own debugging port (9367) and a
// throwaway profile. Only the app this script launched is closed, and it is closed on exit. Large text is set with the native value setter, not page.fill.
// Writes docs/screenshots/{scorecard_,models_,scan_cost_}<WxH>*.png and prints a JSON report; exits 1 on any failed check.
import { createRequire } from "node:module";
import { mkdirSync, readFileSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { _electron } from "playwright-core";

const require = createRequire(import.meta.url);
const electronPath = require("electron");
const here = path.dirname(fileURLToPath(import.meta.url));
const desktop = path.resolve(here, "..");
const kit = path.resolve(desktop, "..");
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const sizes = arg("sizes", "1280x820,980x640").split(",").map((s) => s.split("x").map(Number));
const model = process.env.GENELENS_MODEL;
if (!model) { console.error("set GENELENS_MODEL to a GGUF (a v2 spaced one shows the spaced-model estimate)"); process.exit(2); }
const spaced = /spaced/i.test(model);
const outDir = path.join(kit, "docs", "screenshots");
mkdirSync(outDir, { recursive: true });
const seq2100 = readFileSync(path.join(kit, "data", "clean", "dev.csv"), "utf8").trim().split(/\r?\n/).slice(1, 31).map((l) => l.split(",")[0]).join("");
if (seq2100.length !== 2100) throw new Error(`expected 2100 bp, got ${seq2100.length}`);

const profile = path.join(os.tmpdir(), "genelens_views_shots_profile");
rmSync(profile, { recursive: true, force: true });
mkdirSync(profile, { recursive: true });
const env = { ...process.env, ELECTRON_RENDERER_URL: "" };
let app;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const report = { sizes: [], checks: [], consoleErrors: [], shots: [] };
const check = (name, ok, detail = "") => { report.checks.push({ name, ok: !!ok, detail }); console.log(ok ? "PASS" : "FAIL", name, detail); };
async function capture(target, file) {
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      await app.evaluate(({ BrowserWindow }) => { const win = BrowserWindow.getAllWindows()[0]; if (win.isMinimized()) win.restore(); win.show(); });
      await target.screenshot({ path: file, timeout: 15000 });
      report.shots.push(path.basename(file));
      return;
    } catch (e) { if (attempt === 4) throw e; await sleep(1200); }
  }
}

try {
  app = await _electron.launch({ executablePath: electronPath, args: [".", `--remote-debugging-port=9367`, `--user-data-dir=${profile}`], cwd: desktop, env, timeout: 90000 });
  const page = await app.firstWindow();
  page.on("console", (m) => { if (m.type() === "error") report.consoleErrors.push(m.text()); });
  page.on("pageerror", (e) => report.consoleErrors.push(String(e)));
  const resize = async (w, h) => {
    await app.evaluate(({ BrowserWindow }, [ww, hh]) => { const win = BrowserWindow.getAllWindows()[0]; if (win.isMinimized()) win.restore(); win.show(); win.setSize(ww, hh); win.focus(); }, [w, h]);
    await sleep(900);
    return page.evaluate(() => ({ outerW: window.outerWidth, outerH: window.outerHeight }));
  };
  const nav = (name) => page.click(`nav[aria-label="Primary"] button:has-text("${name}")`);
  const mainText = () => page.locator("main").innerText();
  const noOverflow = async (tag, what) => {
    const o = await page.locator("main").evaluate((el) => {
      let worst = 0;
      for (const n of el.querySelectorAll("*")) { const r = n.getBoundingClientRect(); if (r.width && r.right > window.innerWidth + 1) worst = Math.max(worst, r.right - window.innerWidth); }
      return { worst, scrollW: el.scrollWidth, clientW: el.clientWidth };
    });
    check(`[${tag}] ${what}: nothing runs past the window edge`, o.worst <= 1 && o.scrollW <= o.clientW + 1, JSON.stringify(o));
  };

  await page.waitForSelector("nav[aria-label='Primary']", { timeout: 30000 });
  await page.waitForFunction(() => document.body.innerText.includes("Engine ready"), null, { timeout: 480000 });
  check("engine reaches ready with the model under test", true, path.basename(model));

  for (const [W, H] of sizes) {
    const tag = `${W}x${H}`;
    const got = await resize(W, H);
    report.sizes.push({ requested: tag, ...got });
    check(`window resized to ${tag}`, Math.abs(got.outerW - W) <= 40 && Math.abs(got.outerH - H) <= 40, JSON.stringify(got));

    // ---- Analyze empty state: the scorecard
    await nav("Analyze");
    await page.waitForSelector("text=Why GeneLens", { timeout: 20000 });
    await sleep(400);
    const card = page.locator("section[aria-labelledby='why-genelens-title']").first();
    await card.scrollIntoViewIfNeeded();
    const t1 = await card.innerText();
    check(`[${tag}] scorecard has the three stages in order, the baseline and the caveats`,
      t1.indexOf("A general-purpose language model, same prompt") < t1.indexOf("Fine-tuned, raw input (v1)") && t1.indexOf("Fine-tuned, raw input (v1)") < t1.indexOf("Fine-tuned, spaced input (v2)")
      && t1.includes("Best classical baseline") && t1.includes("0.092") && t1.includes("0.675") && t1.includes("0.711") && t1.includes("Frontier chat models were not tested") && t1.includes("Hardware-matched control"), t1.slice(0, 80));
    check(`[${tag}] scorecard shows no NaN/undefined`, !/NaN|undefined|\[object|Infinity/.test(t1));
    await noOverflow(tag, "Analyze");
    await capture(page, path.join(outDir, `scorecard_${tag}.png`));
    // the whole card (it is taller than the window): lift the scroll containers' limits with inline styles only, capture, restore
    await card.evaluate((el) => { for (let n = el; n && n !== document.body; n = n.parentElement) { n.dataset.keep = n.getAttribute("style") ?? ""; n.style.overflow = "visible"; n.style.height = "auto"; n.style.maxHeight = "none"; } });
    await sleep(300);
    await capture(card, path.join(outDir, `scorecard_${tag}_card.png`));
    await card.evaluate((el) => { for (let n = el; n && n !== document.body; n = n.parentElement) { n.setAttribute("style", n.dataset.keep ?? ""); delete n.dataset.keep; } });

    // ---- Models
    await nav("Models");
    await page.waitForSelector("text=Model manager", { timeout: 20000 });
    const wantFormat = spaced ? "Input format: spaced (one token per base)" : "Input format: raw";
    await page.waitForFunction((s) => document.body.innerText.includes(s), wantFormat, { timeout: 20000 }).catch(() => undefined);
    const tm = await mainText();
    check(`[${tag}] Models words the input format of the installed model`, tm.includes(wantFormat) || tm.includes("Input format: unknown: import the manifest"), (tm.match(/Input format:[^\n]*/) ?? [""])[0]);
    await noOverflow(tag, "Models");
    await capture(page, path.join(outDir, `models_${tag}.png`));

    // ---- Scan: the cost panel with a 2,100 bp input (59 windows at stride 35)
    await nav("Scan");
    await sleep(500);
    if (await page.locator('textarea[aria-label="Scan sequence input"]').count()) { // first visit; on later visits the prepared scan is still loaded
      await page.evaluate((value) => {
        const el = document.querySelector('textarea[aria-label="Scan sequence input"]');
        Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set.call(el, value);
        el.dispatchEvent(new Event("input", { bubbles: true }));
      }, seq2100);
      await page.click('button:has-text("Prepare scan")');
    }
    await page.waitForSelector("text=Cost before you run", { timeout: 15000 });
    await page.evaluate(() => { [...document.querySelectorAll("main h2")].find((h) => h.textContent.includes("Cost before you run"))?.scrollIntoView({ block: "start" }); });
    await sleep(400);
    const tc = await mainText();
    check(`[${tag}] Scan cost panel: 59 windows and the prompt-format-aware range`,
      /Windows to consider\s*59/.test(tc) && (spaced ? /3\.0 min to 6\.4 min/.test(tc) && /3\.1 to 6\.5 s per window/.test(tc) && /spaced input/.test(tc) && /1\.21x the time per window/.test(tc) && /1\.11x to 1\.36x/.test(tc) : /2\.8 min to 4\.7 min/.test(tc)),
      (tc.match(/Predicted time[^\n]*\n[^\n]*/) ?? [""])[0]);
    check(`[${tag}] Scan cost panel shows no NaN/undefined`, !/NaN|undefined|\[object|Infinity/.test(tc));
    await noOverflow(tag, "Scan");
    await capture(page, path.join(outDir, `scan_cost_${tag}.png`));
  }
  report.consoleErrors = report.consoleErrors.filter((e) => !/Autofill|DevTools/.test(e));
  check("no renderer console errors", report.consoleErrors.length === 0, report.consoleErrors.slice(0, 2).join(" || "));
} catch (e) {
  report.fatal = String(e);
  console.error("FATAL", e);
} finally {
  try { await app?.close(); } catch { /* closed */ }
  try { app?.process().kill(); } catch { /* already gone */ }
  console.log(JSON.stringify(report, null, 1));
  process.exit(report.fatal || report.checks.some((c) => !c.ok) ? 1 : 0);
}
