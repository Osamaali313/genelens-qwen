// Real end-to-end UI test: launches the built Electron app with a REAL tuned GGUF (no mocks), drives the actual
// window over the DevTools protocol, and records evidence.
//   npm run build && GENELENS_MODEL=<tuned.gguf> node tests/e2e/ui.e2e.mjs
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

const readCsv = (p) => readFileSync(p, "utf8").trim().split(/\r?\n/).slice(1).map((l) => l.split(","));
const dev = readCsv(path.join(kit, "data", "clean", "dev.csv")).slice(0, 3).map(([sequence, label]) => ({ sequence, label: Number(label) }));
// GENELENS_HF_DEV: reference dev predictions of the model under test (default: the first recipe's run).
const hf = new Map(readCsv(process.env.GENELENS_HF_DEV ?? path.join(kit, "experiments", "finetuning", "run1_seed3407", "dev_predictions_tuned.csv")).map((r) => [r[0], Number(r[2])]));
const sigmoid = (z) => 1 / (1 + Math.exp(-z));

const profile = path.join(os.tmpdir(), "genelens_e2e_profile");
rmSync(profile, { recursive: true, force: true });
mkdirSync(profile, { recursive: true });
const port = 9333;
// GENELENS_EXE: drive an INSTALLED GeneLens.exe (the thing a user runs) instead of the development tree.
const exe = process.env.GENELENS_EXE;
const app = spawn(exe ?? electronPath, [...(exe ? [] : ["."]), `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`], {
  cwd: exe ? path.dirname(exe) : desktop, env: { ...process.env, GENELENS_MODEL: model, ELECTRON_RENDERER_URL: "" }, stdio: "ignore"
});

const results = [];
const check = (name, ok, detail = "") => { results.push({ name, ok: !!ok, detail }); console.log(ok ? "PASS" : "FAIL", name, detail); };
let browser;
try {
  for (let i = 0; i < 600; i++) {
    try { if ((await fetch(`http://127.0.0.1:${port}/json/version`)).ok) break; } catch { /* not up yet */ }
    await new Promise((r) => setTimeout(r, 1000));
  }
  browser = await chromium.connectOverCDP(`http://127.0.0.1:${port}`);
  let page;
  for (let i = 0; i < 120 && !page; i++) {
    page = browser.contexts()[0]?.pages().find((p) => p.url().startsWith("file://"));
    if (!page) await new Promise((r) => setTimeout(r, 1000));
  }
  if (!page) throw new Error("app window not found");

  await page.waitForFunction(() => document.body.innerText.includes("Engine ready"), null, { timeout: 480_000 });
  check("engine reaches ready with the tuned model", true);

  // --- security surface
  const sec = await page.evaluate(() => ({
    node: typeof window.require !== "undefined" || typeof window.process !== "undefined",
    api: Object.keys(window.genelens ?? {}).sort()
  }));
  check("renderer has no Node access", !sec.node);
  check("preload exposes only the typed API", sec.api.length === 31 && sec.api.includes("score") && !sec.api.includes("ipcRenderer"), sec.api.join(","));
  const net = await page.evaluate(async () => {
    try { await fetch("https://example.com/", { mode: "no-cors" }); return "reached"; } catch { return "blocked"; }
  });
  check("renderer cannot reach the internet", net === "blocked", net);

  // --- single analysis with a real dev sequence
  const seq = dev[0].sequence;
  await page.fill('textarea[aria-label="DNA sequence input"]', seq);
  await page.click('button[aria-label="Analyze"]');
  await page.waitForSelector("text=Model score for label 1", { timeout: 180_000 });
  const p1ui = Number((await page.locator(".font-mono.font-semibold").first().innerText()).trim());
  const p1hf = sigmoid(hf.get(seq));
  check("UI returns a model score in [0,1]", p1ui >= 0 && p1ui <= 1, `ui p1=${p1ui}`);
  check("UI score agrees with the HF model (|dp| < 0.2)", Math.abs(p1ui - p1hf) < 0.2, `ui=${p1ui.toFixed(4)} hf=${p1hf.toFixed(4)} label=${dev[0].label}`);
  const gcText = await (async () => { await page.click("text=Composition"); return page.locator("text=GC content").first().innerText(); })();
  check("deterministic GC content is shown", /GC content/i.test(gcText));

  // --- scope warning and validation
  await page.fill('textarea[aria-label="DNA sequence input"]', seq + "A");
  await page.click('button[aria-label="Analyze"]');
  await page.waitForSelector("text=out of training distribution", { timeout: 180_000 });
  check("71 bp input is flagged out of distribution", true);
  await page.fill('textarea[aria-label="DNA sequence input"]', "ACGUACGU");
  await page.click('button[aria-label="Analyze"]');
  await page.waitForSelector('[role="alert"]', { timeout: 10_000 });
  check("invalid characters are rejected with an alert", true, await page.locator('[role="alert"]').first().innerText());

  // --- batch via FASTA
  const fasta = dev.map((d, i) => `>dev${i + 1}\n${d.sequence}`).join("\n");
  await page.fill('textarea[aria-label="DNA sequence input"]', fasta);
  await page.click('button[aria-label="Analyze"]');
  await page.waitForSelector("text=Batch analysis", { timeout: 10_000 });
  await page.click("button:has-text('Run')");
  await page.waitForSelector("text=Finished.", { timeout: 300_000 });
  const rows = await page.locator("tbody tr").count();
  const scored = await page.locator("tbody tr td.font-mono").allInnerTexts();
  check("batch scores every FASTA record", rows === 3 && scored.every((s) => s !== "-"), `rows=${rows} scores=${scored.join(",")}`);
} catch (e) {
  check("test run completed without exception", false, String(e));
} finally {
  try { await browser?.close(); } catch { /* ignore */ }
  try { execFileSync("taskkill", ["/PID", String(app.pid), "/T", "/F"], { stdio: "ignore" }); } catch { app.kill(); }
}
const out = { generatedAt: new Date().toISOString(), model: path.basename(model), electron: "45.5.0", platform: `${process.platform}-${process.arch}`, results, passed: results.every((r) => r.ok) };
const dir = path.join(kit, "releases", "evidence", "windows");
mkdirSync(dir, { recursive: true });
writeFileSync(path.join(dir, `ui_e2e${process.env.GENELENS_EVIDENCE_TAG ? "_" + process.env.GENELENS_EVIDENCE_TAG : ""}.json`), JSON.stringify(out, null, 2));
console.log(out.passed ? "ALL PASSED" : "FAILURES");
process.exit(out.passed ? 0 : 1);
