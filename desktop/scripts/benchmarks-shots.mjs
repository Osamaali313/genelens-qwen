// Screenshots + interaction checks for the Benchmarks tab of the BUILT app. No model is loaded; the tab does not need one.
//   cd desktop && npm run build && node scripts/benchmarks-shots.mjs [--sizes 1280x820,980x640] [--prefix benchmarks_]
// Drives the REAL window (no viewport emulation): Playwright's Electron launcher resizes the BrowserWindow itself.
// Own debugging port (9366) and a throwaway profile. Only the app this script launched is closed, and it is closed on exit.
// Writes docs/screenshots/<prefix><WxH>_*.png and prints a JSON report; exits 1 on any failed check.
import { createRequire } from "node:module";
import { mkdirSync, rmSync } from "node:fs";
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
const prefix = arg("prefix", "benchmarks_");
const outDir = path.join(kit, "docs", "screenshots");
mkdirSync(outDir, { recursive: true });

const profile = path.join(os.tmpdir(), "genelens_bench_shots_profile");
rmSync(profile, { recursive: true, force: true });
mkdirSync(profile, { recursive: true });
const port = 9366;
const env = { ...process.env, ELECTRON_RENDERER_URL: "" };
delete env.GENELENS_MODEL; // never start an engine for this check
let app;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function capture(target, file) {
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      await app.evaluate(({ BrowserWindow }) => { const win = BrowserWindow.getAllWindows()[0]; if (win.isMinimized()) win.restore(); win.show(); });
      await target.screenshot({ path: file, timeout: 15000 });
      return;
    } catch (e) { if (attempt === 4) throw e; await sleep(1200); }
  }
}

const report = { sizes: [], checks: [], consoleErrors: [], shots: [] };
const check = (name, ok, detail = "") => { report.checks.push({ name, ok: !!ok, detail }); console.log(ok ? "PASS" : "FAIL", name, detail); };
try {
  app = await _electron.launch({ executablePath: electronPath, args: [".", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`], cwd: desktop, env, timeout: 90000 });
  const page = await app.firstWindow();
  page.on("console", (m) => { if (m.type() === "error") report.consoleErrors.push(m.text()); });
  page.on("pageerror", (e) => report.consoleErrors.push(String(e)));
  const resize = async (w, h) => {
    await app.evaluate(({ BrowserWindow }, [ww, hh]) => { const win = BrowserWindow.getAllWindows()[0]; if (win.isMinimized()) win.restore(); win.show(); win.setSize(ww, hh); win.focus(); }, [w, h]);
    await sleep(900);
    return page.evaluate(() => ({ innerW: window.innerWidth, innerH: window.innerHeight, outerW: window.outerWidth, outerH: window.outerHeight }));
  };

  await page.waitForSelector("nav[aria-label='Primary']", { timeout: 30000 });
  await page.click("nav[aria-label='Primary'] >> text=Benchmarks");
  await page.waitForSelector("text=Benchmarks (measured)", { timeout: 20000 });
  await page.waitForSelector("figure", { timeout: 20000 });

  for (const [W, H] of sizes) {
    const tag = `${W}x${H}`;
    const got = await resize(W, H);
    report.sizes.push({ requested: tag, ...got });
    check(`window resized to ${tag}`, Math.abs(got.outerW - W) <= 40 && Math.abs(got.outerH - H) <= 40, JSON.stringify(got));
    await sleep(600);
    const scroller = page.locator("div.overflow-y-auto", { has: page.locator("h1:has-text('Benchmarks (measured)')") }).first();
    await scroller.evaluate((el) => { el.scrollTop = 0; });

    // 1. no clipping: horizontal overflow, charts inside cards, and every SVG text node inside its SVG
    const overflow = await scroller.evaluate((el) => ({ scrollW: el.scrollWidth, clientW: el.clientWidth }));
    check(`[${tag}] no horizontal overflow`, overflow.scrollW <= overflow.clientW + 1, JSON.stringify(overflow));
    const out = await page.evaluate(() => {
      const bad = [];
      for (const svg of document.querySelectorAll("figure svg")) {
        const fb = svg.closest("figure").getBoundingClientRect();
        const sb = svg.getBoundingClientRect();
        if (sb.right > fb.right + 1 || sb.left < fb.left - 1) bad.push("svg outside card");
        for (const t of svg.querySelectorAll("text")) {
          const r = t.getBoundingClientRect();
          if (r.width === 0) continue;
          if (r.left < sb.left - 1 || r.right > sb.right + 1 || r.top < sb.top - 1 || r.bottom > sb.bottom + 1) bad.push(`text clipped: "${t.textContent.slice(0, 40)}"`);
        }
      }
      return bad;
    });
    check(`[${tag}] no chart or label clipped`, out.length === 0, out.slice(0, 4).join(" | "));

    // 2. top-of-page shot of the real window
    await capture(page, path.join(outDir, `${prefix}${tag}_top.png`));
    report.shots.push(`${prefix}${tag}_top.png`);

    // 3. open EVERY data table (exercises the null cells) and make sure nothing says NaN/undefined
    const toggles = page.locator("button:has-text('Show data table')");
    const nt = await toggles.count();
    for (let i = 0; i < nt; i++) await page.locator("button:has-text('Show data table')").first().click();
    const body = (await scroller.innerText()).replace(/MCC is undefined/g, "");
    check(`[${tag}] all ${nt} data tables open and show no NaN/undefined/[object]`, !/NaN|undefined|\[object|Infinity/.test(body) && (await page.locator("table caption").count()) >= nt, `${nt} tables`);
    check(`[${tag}] null AUROC shown as an em dash`, body.includes("—"));
    for (let i = 0; i < nt; i++) await page.locator("button:has-text('Hide data table')").first().click();

    // 4. one screenshot per card. The scroll container is made non-scrolling (inline style only) so tall cards are captured whole.
    await scroller.evaluate((el) => { for (let n = el; n && n !== document.body; n = n.parentElement) { n.dataset.keep = n.getAttribute("style") ?? ""; n.style.overflow = "visible"; n.style.height = "auto"; n.style.maxHeight = "none"; } });
    const figs = page.locator("figure");
    const n = await figs.count();
    check(`[${tag}] all chart cards render`, n >= 9, `figures: ${n}`);
    for (let i = 0; i < n; i++) {
      const h2 = figs.nth(i).locator("h2");
      const title = (await h2.count() ? await h2.first().innerText() : "scorecard bars").trim(); // the scorecard's <figure> has its heading outside it
      const slug = title.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 36);
      const name = `${prefix}${tag}_${String(i + 1).padStart(2, "0")}_${slug}.png`;
      await capture(figs.nth(i), path.join(outDir, name));
      report.shots.push(name);
    }
    await scroller.evaluate((el) => { for (let n = el; n && n !== document.body; n = n.parentElement) { n.setAttribute("style", n.dataset.keep ?? ""); delete n.dataset.keep; } });
    await sleep(300);

    // 5. interactions on the real window
    await scroller.evaluate((el) => { el.scrollTop = 0; });
    const roc = page.locator("[aria-label^='ROC curves']").first();
    await roc.scrollIntoViewIfNeeded();
    await sleep(300);
    const box = await roc.locator("svg").boundingBox();
    await page.mouse.move(box.x + 54 + 0.14 * (box.width - 68), box.y + 10 + (1 - 0.81) * (box.height - 54)); // tuned ROC passes through (0.14, 0.81)
    await sleep(300);
    const tipText = await page.locator("[aria-live='polite']").evaluateAll((els) => els.map((e) => e.textContent).filter(Boolean).join(" | "));
    check(`[${tag}] hover shows a ROC read-out`, /false positive rate/.test(tipText) && /true positive rate/.test(tipText), tipText.slice(0, 140));
    await capture(page, path.join(outDir, `${prefix}${tag}_hover_roc.png`));
    report.shots.push(`${prefix}${tag}_hover_roc.png`);
    await page.mouse.move(2, 2);
    const pr = page.locator("[aria-label^='Precision-recall curves']").first();
    await pr.focus();
    await page.keyboard.press("ArrowRight");
    await page.keyboard.press("ArrowRight");
    await sleep(200);
    const kb = await page.locator("[aria-live='polite']").evaluateAll((els) => els.map((e) => e.textContent).filter(Boolean).join(" | "));
    check(`[${tag}] keyboard reaches PR values`, /recall/.test(kb) && /precision/.test(kb), kb.slice(0, 120));
    await page.locator("[aria-label^='v2 spaced input, seed 3407 (primary): MCC']").first().focus();
    const rowTip = await page.locator("[aria-live='polite']").evaluateAll((els) => els.map((e) => e.textContent).filter(Boolean).join(" | "));
    check(`[${tag}] focusing an MCC bar announces value and 95% CI`, /MCC \(95% CI\)/.test(rowTip), rowTip.slice(0, 120));
    const conf = page.locator("figure", { has: page.locator("h2:has-text('Confusion matrices')") });
    await conf.locator("button[aria-pressed]:has-text('GC-content LR')").click();
    check(`[${tag}] confusion selector switches system`, (await conf.locator("svg [aria-label*='true negative']").first().getAttribute("aria-label")).includes("2135"));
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
