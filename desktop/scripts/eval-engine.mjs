// Standalone check that the SHIPPED engine + GGUF reproduce the measured quality on this machine.
// Spawns the bundled llama-server with the same flags the app uses, scores real dev sequences through
// the same /completion request as src/main/sidecar.ts, and compares with the HF-side scores.
//   node scripts/eval-engine.mjs --model <file.gguf> [--n 200] [--name q5km] [--prompt raw|spaced]
//        [--sample first|stratified] [--hf <dev predictions csv>] [--concurrency 2]
//   --prompt  prompt format the model was trained with (default raw = the shipped run1 model; spaced = v2-spaced).
//             scripts/lib/prompt.mjs is parity-tested against the Python builder.
//   --sample  first (default): the first N dev rows; stratified: N/2 per class, deterministic seeded shuffle.
//   --hf      HF predictions for the SAME dev rows in dev order (columns sequence,label,z,pred).
//             default: experiments/finetuning/run1_seed3407/dev_predictions_tuned.csv (the run1 model).
//             for v2-spaced: experiments/finetuning/run_v2_spaced/dev_predictions_tuned.csv
// DEV rows only: the frozen test split is never read.
import { spawn } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import { createReadStream, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { buildPrompt, promptVersionFromFlag } from "./lib/prompt.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "..");
const kit = path.resolve(root, "..");
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const modelArg = arg("model");
const model = modelArg ? path.resolve(modelArg) : undefined; // the server runs from its own folder: never pass a relative path
const n = Number(arg("n", "200"));
const name = arg("name", "engine");
const sampleMode = arg("sample", "first");
const concurrency = Number(arg("concurrency", "2"));
if (!model) { console.error("--model required"); process.exit(2); }
if (!["first", "stratified"].includes(sampleMode)) { console.error("--sample must be first or stratified"); process.exit(2); }
if (!(concurrency >= 1)) { console.error("--concurrency must be >= 1"); process.exit(2); }
let promptVersion;
try { promptVersion = promptVersionFromFlag(arg("prompt", "raw")); } catch (e) { console.error(String(e.message ?? e)); process.exit(2); }
const prompt = (s) => buildPrompt(s, promptVersion);

const readCsv = (p) => readFileSync(p, "utf8").trim().split(/\r?\n/).slice(1).map((l) => l.split(","));
const allDev = readCsv(path.join(kit, "data", "clean", "dev.csv")).map(([sequence, label], row) => ({ sequence, label: Number(label), row }));
const hfPath = path.resolve(arg("hf") ?? path.join(kit, "experiments", "finetuning", "run1_seed3407", "dev_predictions_tuned.csv"));
// HF predictions are aligned by ROW POSITION (dev may contain repeated sequences), and the sequences are asserted equal.
const hfRows = readCsv(hfPath).map((r) => ({ sequence: r[0], z: Number(r[2]), pred: Number(r[3]) }));
if (hfRows.length !== allDev.length || hfRows.some((h, i) => h.sequence !== allDev[i].sequence)) { console.error(`HF predictions ${hfPath} are not in dev order`); process.exit(2); }

let seed = 3407; const rnd = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
const shuffleArr = (a) => { const b = [...a]; for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; } return b; };
const dev = sampleMode === "first"
  ? allDev.slice(0, n)
  : [0, 1].flatMap((c) => shuffleArr(allDev.filter((d) => d.label === c)).slice(0, Math.floor(n / 2))).sort((a, b) => a.row - b.row);
const hf = dev.map((d) => hfRows[d.row]);

const exe = process.platform === "win32" ? "llama-server.exe" : "llama-server";
const bin = path.join(root, "resources", "llama", `${process.platform}-${process.arch}`, exe);
const port = await new Promise((res) => { const s = net.createServer(); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => res(p)); }); });
const key = randomBytes(16).toString("hex");
const threads = Math.max(1, Math.min(8, Math.floor(os.cpus().length / 2)));
const proc = spawn(bin, ["-m", model, "--host", "127.0.0.1", "--port", String(port), "--api-key", key, "-c", "8192", "-np", "2", "-cram", "0", "--no-webui", "-t", String(threads), "-ngl", "99"], { cwd: path.dirname(bin), windowsHide: true, stdio: "ignore" });

async function waitReady() {
  const end = Date.now() + 240_000;
  while (Date.now() < end) {
    try { if ((await fetch(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(2000) })).ok) return; } catch { /* loading */ }
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error("engine not ready");
}
async function score(seq) {
  const r = await fetch(`http://127.0.0.1:${port}/completion`, {
    method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` },
    body: JSON.stringify({ prompt: prompt(seq), n_predict: 1, cache_prompt: false, temperature: 1.0, samplers: ["temperature"], logit_bias: [[15, 100], [16, 100]], n_probs: 2, post_sampling_probs: true })
  });
  const j = await r.json();
  const top = j.completion_probabilities[0].top_probs;
  const p0 = top.find((t) => t.id === 15)?.prob ?? 0, p1 = top.find((t) => t.id === 16)?.prob ?? 0;
  return { p1: p1 / (p0 + p1), tokens: j.tokens_evaluated, truncated: j.truncated };
}
const sha256File = (p) => new Promise((res, rej) => { const h = createHash("sha256"); createReadStream(p).on("data", (c) => h.update(c)).on("end", () => res(h.digest("hex"))).on("error", rej); });
const median = (a) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
const logit = (p) => { const q = Math.min(Math.max(p, 1e-6), 1 - 1e-6); return Math.log(q / (1 - q)); }; // same clipping as ml/evaluation/score_gguf.py
const pearson = (x, y) => { const mx = x.reduce((a, b) => a + b, 0) / x.length, my = y.reduce((a, b) => a + b, 0) / y.length; let sxy = 0, sxx = 0, syy = 0; x.forEach((v, i) => { sxy += (v - mx) * (y[i] - my); sxx += (v - mx) ** 2; syy += (y[i] - my) ** 2; }); return sxy / Math.sqrt(sxx * syy); };

try {
  await waitReady();
  // The scoring request biases and reads token ids 15 ("0") and 16 ("1"); ask THIS model's tokenizer to confirm them.
  const tokenIds = async (s) => (await (await fetch(`http://127.0.0.1:${port}/tokenize`, { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` }, body: JSON.stringify({ content: s, add_special: false }) })).json()).tokens;
  const labelTokenIds = { "0": await tokenIds("0"), "1": await tokenIds("1") };
  if (JSON.stringify(labelTokenIds) !== JSON.stringify({ "0": [15], "1": [16] })) throw new Error(`label tokens are not 15/16 in this model: ${JSON.stringify(labelTokenIds)}`);
  const t0 = performance.now();
  const res = new Array(dev.length);
  const lat = new Array(dev.length);
  let next = 0;
  const worker = async () => { for (;;) { const i = next++; if (i >= dev.length) return; const s0 = performance.now(); res[i] = await score(dev[i].sequence); lat[i] = performance.now() - s0; } };
  await Promise.all(Array.from({ length: concurrency }, worker));
  const ms = (performance.now() - t0) / dev.length;
  const p1s = res.map((r) => r.p1);
  const mcc = (pred) => {
    let tp = 0, tn = 0, fp = 0, fn = 0;
    dev.forEach((d, i) => { const p = pred[i]; if (d.label === 1) p === 1 ? tp++ : fn++; else p === 1 ? fp++ : tn++; });
    const den = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
    return { mcc: den ? (tp * tn - fp * fn) / den : 0, accuracy: (tp + tn) / dev.length };
  };
  const pred = p1s.map((p) => (p > 0.5 ? 1 : 0));
  const hfPred = hf.map((h) => h.pred);
  const z = p1s.map(logit);
  const dz = z.map((v, i) => Math.abs(v - hf[i].z));
  const toks = res.map((r) => r.tokens);
  const out = {
    model: path.basename(model), modelSha256: await sha256File(model), promptVersion, labelTokenIds, n: dev.length, sample: sampleMode,
    positives: dev.filter((d) => d.label === 1).length, platform: `${process.platform}-${process.arch}`, threads, concurrency,
    ...mcc(pred), agreementWithHf: pred.filter((p, i) => p === hfPred[i]).length / dev.length,
    hfMccOnSubset: mcc(hfPred).mcc, zPearsonWithHf: pearson(z, hf.map((h) => h.z)), maxAbsDzVsHf: Math.max(...dz), meanAbsDzVsHf: dz.reduce((a, b) => a + b, 0) / dz.length,
    hfPredictions: path.relative(kit, hfPath).replaceAll("\\", "/"),
    promptTokens: { min: Math.min(...toks), median: median(toks), max: Math.max(...toks) }, truncatedRequests: res.filter((r) => r.truncated).length,
    msPerSeq: Math.round(ms), msPerSeqExact: ms,
    latencyMs: { median: Math.round(median(lat)), mean: Math.round(lat.reduce((a, b) => a + b, 0) / lat.length), p95: Math.round([...lat].sort((a, b) => a - b)[Math.floor(lat.length * 0.95)]) },
    note: "dev rows only; CPU inference on a shared machine; msPerSeq = wall time / N at the given concurrency (the app runs 2 slots)",
    generatedAt: new Date().toISOString()
  };
  const dir = path.join(kit, "releases", "evidence", "windows");
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, `engine_eval_${name}.json`), JSON.stringify(out, null, 2));
  console.log(JSON.stringify(out, null, 2));
} finally {
  proc.kill();
}
