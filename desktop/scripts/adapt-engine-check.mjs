#!/usr/bin/env node
/**
 * Real-engine check for local adaptation: does the raw logit z recovered from the shipped llama-server's p1 match the
 * logit stored from the Hugging Face scoring run? The adaptation fits on z, so this is the load-bearing assumption.
 *
 * It starts llama-server exactly as desktop/src/main/sidecar.ts does (-c 8192 -np 2 -cram 0, loopback, per-run API key),
 * sends the same /completion request, and runs the labelled rows through the real AdaptService.importLabels (the
 * adaptation orchestration), then compares the z it stored in the local memory with the stored HF z.
 *
 * Usage: node scripts/adapt-engine-check.mjs [--n 60] [--model <gguf>] [--threads 4]
 * Output: benchmarks/reports/adaptation_eval.engine_check.json (hashes and numbers only, no sequences)
 */
import { registerHooks } from "node:module";
import { spawn } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

registerHooks({
  resolve(spec, ctx, next) {
    if ((spec.startsWith("./") || spec.startsWith("../")) && !/\.[a-z]+$/i.test(spec)) {
      try { return next(spec + ".ts", ctx); } catch { /* default resolution */ }
    }
    return next(spec, ctx);
  }
});
process.removeAllListeners("warning");

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DESKTOP = path.resolve(HERE, "..");
const ROOT = path.resolve(DESKTOP, "..");
const args = process.argv.slice(2);
const val = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const N = Number(val("--n", 60));
const MODEL = val("--model", path.join(ROOT, "models/gguf/genelens-qwen3-4b-promoter-Q5_K_M.gguf"));
const threads = Number(val("--threads", Math.max(1, Math.min(8, Math.floor(os.cpus().length / 2)))));
const BIN = path.join(DESKTOP, "resources/llama", `${process.platform}-${process.arch}`, process.platform === "win32" ? "llama-server.exe" : "llama-server");
const LABEL_IDS = { zero: 15, one: 16 }; // same constants as sidecar.ts

const { buildPrompt } = await import(pathToFileURL(path.join(DESKTOP, "src/shared/prompt.ts")).href);
const { AdaptService } = await import(pathToFileURL(path.join(DESKTOP, "src/main/adapt.ts")).href);

function freePort() {
  return new Promise((resolve, reject) => {
    const s = net.createServer();
    s.once("error", reject);
    s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => resolve(p)); });
  });
}

// --- stored dev rows (fixed-seed sample, stratified by label)
const lines = readFileSync(path.join(ROOT, "experiments/finetuning/run1_seed3407/dev_predictions_tuned.csv"), "utf8").split(/\r?\n/).filter(Boolean);
const head = lines[0].split(",");
const col = (n) => head.indexOf(n);
const all = lines.slice(1).map((l) => { const p = l.split(","); return { sequence: p[col("sequence")], label: Number(p[col("label")]), zStored: Number(p[col("z")]) }; });
let seed = 3407;
const rnd = () => { seed = (seed + 0x6d2b79f5) >>> 0; let t = seed; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const byLabel = [0, 1].map((c) => all.filter((r) => r.label === c));
const picked = [];
for (const arr of byLabel) { for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [arr[i], arr[j]] = [arr[j], arr[i]]; } picked.push(...arr.slice(0, Math.ceil(N / 2))); }
const rows = picked.slice(0, N);

if (!existsSync(BIN)) { console.error("llama-server binary missing:", BIN); process.exit(10); }
if (!existsSync(MODEL)) { console.error("model missing:", MODEL); process.exit(11); }

const port = await freePort();
const key = randomBytes(24).toString("hex");
const env = {};
for (const [k, v] of Object.entries(process.env)) if (!(/(^|_)proxy$/i.test(k) || /^(NODE_|ELECTRON_|HF_|LLAMA_|HUGGING)/i.test(k))) env[k] = v;
env.LLAMA_API_KEY = key; env.NO_PROXY = "127.0.0.1,localhost";
const proc = spawn(BIN, ["-m", MODEL, "--host", "127.0.0.1", "--port", String(port), "-c", "8192", "-np", "2", "-cram", "0", "--no-webui", "-t", String(threads), "-ngl", "99"],
  { cwd: path.dirname(BIN), windowsHide: true, stdio: ["ignore", "pipe", "pipe"], env });
proc.stdout.on("data", () => {}); proc.stderr.on("data", () => {});
const stop = () => { try { proc.kill(); } catch { /* already gone */ } };
process.on("exit", stop);

const t0 = Date.now();
for (;;) {
  try { const r = await fetch(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(2000) }); if (r.ok) break; } catch { /* loading */ }
  if (Date.now() - t0 > 240000) { console.error("engine did not become ready"); stop(); process.exit(12); }
  await new Promise((r) => setTimeout(r, 1000));
}
console.log(`engine ready after ${((Date.now() - t0) / 1000).toFixed(0)} s; threads ${threads}`);

// Same request and p1 computation as Sidecar.score (src/main/sidecar.ts).
const scorer = {
  async score(sequence, signal) {
    const t = performance.now();
    const body = { prompt: buildPrompt(sequence), n_predict: 1, cache_prompt: false, temperature: 1.0, samplers: ["temperature"],
      logit_bias: [[LABEL_IDS.zero, 100], [LABEL_IDS.one, 100]], n_probs: 2, post_sampling_probs: true };
    const r = await fetch(`http://127.0.0.1:${port}/completion`, { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` }, body: JSON.stringify(body), signal: signal ?? AbortSignal.timeout(120000) });
    if (!r.ok) throw new Error(`engine HTTP ${r.status}`);
    const j = await r.json();
    const top = j.completion_probabilities?.[0]?.top_probs ?? [];
    const p0 = top.find((x) => x.id === LABEL_IDS.zero)?.prob ?? 0;
    const p1raw = top.find((x) => x.id === LABEL_IDS.one)?.prob ?? 0;
    if (p0 + p1raw <= 0) throw new Error("no label-token probabilities");
    const p1 = p1raw / (p0 + p1raw);
    return { p1, label: p1 > 0.5 ? 1 : 0, ms: Math.round(performance.now() - t) };
  }
};

const dir = mkdtempSync(path.join(os.tmpdir(), "genelens-adapt-check-"));
const MODEL_SHA = createHash("sha256").update(MODEL).digest("hex"); // identity only for the temp memory file; not the file hash
const events = [];
const svc = new AdaptService({ root: path.join(dir, "profiles"), scorer, engineReady: () => true, getModel: () => ({ sha256: MODEL_SHA, promptVersion: "genelens-prompt-v2-raw" }), emit: (c, p) => events.push([c, p]) });
const csv = "sequence,label\n" + rows.map((r) => `${r.sequence},${r.label}`).join("\n");
const ds = svc.loadData(csv, "engine-check");
const t1 = Date.now();
const res = await svc.importLabels("check", ds.datasetId, N);
const secs = (Date.now() - t1) / 1000;
stop();

const mem = svc.exportMemory().text.split("\n").slice(1).filter(Boolean).map((l) => l.split(","));
const zEngine = new Map(mem.map((c) => [c[0], Number(c[2])]));
const pairs = rows.map((r) => ({ h: createHash("sha256").update(r.sequence).digest("hex").slice(0, 16), zStored: r.zStored, zEngine: zEngine.get(r.sequence), label: r.label })).filter((p) => p.zEngine !== undefined);
const dz = pairs.map((p) => p.zEngine - p.zStored);
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const pearson = (a, b) => { const ma = mean(a), mb = mean(b); let n = 0, da = 0, db = 0; for (let i = 0; i < a.length; i++) { n += (a[i] - ma) * (b[i] - mb); da += (a[i] - ma) ** 2; db += (b[i] - mb) ** 2; } return n / Math.sqrt(da * db); };
const rank = (a) => { const o = a.map((v, i) => [v, i]).sort((x, y) => x[0] - y[0]); const r = new Array(a.length); for (let i = 0; i < o.length;) { let j = i; while (j + 1 < o.length && o[j + 1][0] === o[i][0]) j++; for (let k = i; k <= j; k++) r[o[k][1]] = (i + j) / 2; i = j + 1; } return r; };
const zs = pairs.map((p) => p.zStored), ze = pairs.map((p) => p.zEngine);
const abs = dz.map(Math.abs);
const out = {
  generatedBy: "desktop/scripts/adapt-engine-check.mjs", generatedAt: new Date().toISOString(),
  engine: { binary: path.relative(ROOT, BIN), model: path.basename(MODEL), flags: "-c 8192 -np 2 -cram 0 --no-webui -ngl 99", threads },
  note: "z_engine = logit(p1) clamped to +-15, p1 from the same /completion request as the app; z_stored = HF bf16 logit('1') - logit('0') from dev_predictions_tuned.csv. Stored z values are bf16-rounded (steps of 0.125 near 2-4), and the GGUF is Q5_K_M, so small differences are expected.",
  n: pairs.length, scoredByImport: res.scored, failed: res.failed, secondsTotal: secs, secondsPerRow: secs / Math.max(1, res.scored),
  maxAbsDz: Math.max(...abs), meanAbsDz: mean(abs), medianAbsDz: [...abs].sort((a, b) => a - b)[Math.floor(abs.length / 2)], meanDz: mean(dz),
  pearson: pearson(zs, ze), spearman: pearson(rank(zs), rank(ze)),
  signAgreement: pairs.filter((p) => (p.zStored > 0) === (p.zEngine > 0)).length / pairs.length,
  fractionAbsDzUnder0_5: abs.filter((v) => v <= 0.5).length / abs.length,
  rows: pairs.map((p, i) => ({ h: p.h, label: p.label, zStored: p.zStored, zEngine: Number(p.zEngine.toFixed(4)), dz: Number(dz[i].toFixed(4)) }))
};
mkdirSync(path.join(ROOT, "benchmarks/reports"), { recursive: true });
writeFileSync(path.join(ROOT, "benchmarks/reports/adaptation_eval.engine_check.json"), JSON.stringify(out, null, 2));
rmSync(dir, { recursive: true, force: true });
console.log(JSON.stringify({ ...out, rows: undefined }, null, 2));
process.exit(0);
