// Behavioural controls for the SHIPPED model (tuned Q5_K_M GGUF through the shipped llama-server, CPU).
// Dev rows only (stratified, deterministic sample); the frozen test split is never touched.
//   node scripts/robustness-model.mjs --model <file.gguf> [--per-class 60] [--prompt raw|spaced] [--name v2spaced]
//        [--reported-mcc 0.672]
//   --prompt        prompt format the model was trained with (default raw = run1; spaced = v2-spaced).
//   --name          suffix of the evidence file (model_robustness_<name>.json) so another model never overwrites model_robustness.json.
//   --reported-mcc  the model's reported full-test MCC used by expectation 1 (default 0.672 = run1; v2-spaced: 0.7139,
//                   from benchmarks/reports/model_v2_report.md, declared before the v2 run).
//
// PRE-DECLARED EXPECTATIONS (written before running, not tuned to the result):
//   1. orig:     MCC on the subset within 0.10 of the reported full-test MCC (0.672 for run1): the engine reproduces the model here.
//   2. shuffled: bases randomly permuted within each window (composition kept, order destroyed). If the model learned
//                promoter structure and not just GC content, MCC must collapse: pass if MCC < 0.40. (A GC-content-only
//                logistic regression reaches 0.36 on the test split, so about that level is expected if the model keeps
//                a composition signal.)
//   3. revcomp, n5 (5% of bases -> N), trim60 (5 bases cut from each end): INFORMATIONAL. The model was not trained for
//                these inputs; the numbers are reported as measured, with no pass/fail threshold.
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { buildPrompt, promptVersionFromFlag } from "./lib/prompt.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "..");
const kit = path.resolve(root, "..");
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const model = arg("model") ? path.resolve(arg("model")) : undefined;
const PER_CLASS = Number(arg("per-class", "60"));
const REPORTED_MCC = Number(arg("reported-mcc", "0.672"));
const evidenceName = arg("name") ? `model_robustness_${arg("name")}.json` : "model_robustness.json";
if (!model) { console.error("--model required"); process.exit(2); }
if (!(REPORTED_MCC > 0 && REPORTED_MCC < 1)) { console.error("--reported-mcc must be in (0, 1)"); process.exit(2); }
if (!/^[\w.-]*$/.test(evidenceName)) { console.error("--name may contain letters, digits, _, . and - only"); process.exit(2); }
let promptVersion;
try { promptVersion = promptVersionFromFlag(arg("prompt", "raw")); } catch (e) { console.error(String(e.message ?? e)); process.exit(2); }

const prompt = (s) => buildPrompt(s, promptVersion);
const rows = readFileSync(path.join(kit, "data", "clean", "dev.csv"), "utf8").trim().split(/\r?\n/).slice(1).map((l) => { const [sequence, label] = l.split(","); return { sequence, label: Number(label) }; });

let seed = 20261126; const rnd = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
const shuffleArr = (a) => { const b = [...a]; for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; } return b; };
const pickClass = (c) => shuffleArr(rows.filter((r) => r.label === c)).slice(0, PER_CLASS);
const subset = [...pickClass(0), ...pickClass(1)];

const COMP = { A: "T", C: "G", G: "C", T: "A", N: "N" };
const variants = {
  orig: (s) => s,
  shuffled: (s) => shuffleArr([...s]).join(""),
  revcomp: (s) => [...s].reverse().map((c) => COMP[c] ?? "N").join(""),
  n5: (s) => [...s].map((c) => (rnd() < 0.05 ? "N" : c)).join(""),
  trim60: (s) => s.slice(5, -5)
};

const exe = process.platform === "win32" ? "llama-server.exe" : "llama-server";
const bin = path.join(root, "resources", "llama", `${process.platform}-${process.arch}`, exe);
const port = await new Promise((res) => { const s = net.createServer(); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => res(p)); }); });
const key = randomBytes(16).toString("hex");
const threads = Math.max(1, Math.min(8, Math.floor(os.cpus().length / 2)));
const proc = spawn(bin, ["-m", model, "--host", "127.0.0.1", "--port", String(port), "--api-key", key, "-c", "8192", "-np", "2", "-cram", "0", "--no-webui", "-t", String(threads), "-ngl", "99"], { cwd: path.dirname(bin), windowsHide: true, stdio: "ignore" });
const base = `http://127.0.0.1:${port}`;
async function waitReady() { const end = Date.now() + 240_000; while (Date.now() < end) { try { if ((await fetch(`${base}/health`, { signal: AbortSignal.timeout(2000) })).ok) return; } catch { /* loading */ } await new Promise((r) => setTimeout(r, 500)); } throw new Error("engine not ready"); }
async function score(seq) {
  const r = await fetch(`${base}/completion`, { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` }, body: JSON.stringify({ prompt: prompt(seq), n_predict: 1, cache_prompt: false, temperature: 1.0, samplers: ["temperature"], logit_bias: [[15, 100], [16, 100]], n_probs: 2, post_sampling_probs: true }) });
  const top = (await r.json()).completion_probabilities[0].top_probs;
  const p0 = top.find((t) => t.id === 15)?.prob ?? 0, p1 = top.find((t) => t.id === 16)?.prob ?? 0;
  return p1 / (p0 + p1);
}
const mcc = (y, p) => { let tp = 0, tn = 0, fp = 0, fn = 0; y.forEach((t, i) => { if (t === 1) p[i] === 1 ? tp++ : fn++; else p[i] === 1 ? fp++ : tn++; }); const d = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)); return { mcc: d ? (tp * tn - fp * fn) / d : 0, accuracy: (tp + tn) / y.length, tp, tn, fp, fn }; };
function bootstrapCi(y, p) { const out = []; const idx = [[], []]; y.forEach((t, i) => idx[t].push(i)); for (let b = 0; b < 1000; b++) { const ys = [], ps = []; for (const c of [0, 1]) for (let k = 0; k < idx[c].length; k++) { const i = idx[c][Math.floor(rnd() * idx[c].length)]; ys.push(y[i]); ps.push(p[i]); } out.push(mcc(ys, ps).mcc); } out.sort((a, b) => a - b); return [out[25], out[974]]; }

const results = {}; const preds = {};
try {
  await waitReady();
  const y = subset.map((r) => r.label);
  for (const [name, f] of Object.entries(variants)) {
    const inputs = subset.map((r) => f(r.sequence));
    const p1 = new Array(inputs.length); let n = 0;
    await Promise.all([0, 1].map(async () => { for (;;) { const i = n++; if (i >= inputs.length) return; p1[i] = await score(inputs[i]); } }));
    const pred = p1.map((p) => (p > 0.5 ? 1 : 0)); preds[name] = pred;
    const m = mcc(y, pred);
    const mean = (c) => { const v = p1.filter((_, i) => y[i] === c); return v.reduce((a, b) => a + b, 0) / v.length; };
    results[name] = { n: y.length, ...m, mccCi95: bootstrapCi(y, pred), meanP1ForLabel0: mean(0), meanP1ForLabel1: mean(1), fractionPredictedPositive: pred.filter((x) => x === 1).length / pred.length };
    console.log(name, JSON.stringify({ mcc: +m.mcc.toFixed(3), acc: +m.accuracy.toFixed(3), ci: results[name].mccCi95.map((x) => +x.toFixed(3)), predPos: +results[name].fractionPredictedPositive.toFixed(2) }));
  }
  for (const name of Object.keys(variants)) if (name !== "orig") results[name].agreementWithOrig = preds[name].filter((p, i) => p === preds.orig[i]).length / preds.orig.length;
} finally { try { proc.kill(); } catch { /* done */ } }

const checks = [
  { name: `orig: MCC on this subset is within 0.10 of the reported test MCC (${REPORTED_MCC})`, ok: Math.abs(results.orig.mcc - REPORTED_MCC) <= 0.10, detail: `mcc=${results.orig.mcc.toFixed(3)}` },
  { name: "shuffled: MCC collapses below 0.40 when base order is destroyed", ok: results.shuffled.mcc < 0.40, detail: `mcc=${results.shuffled.mcc.toFixed(3)} (orig ${results.orig.mcc.toFixed(3)})` }
];
for (const c of checks) console.log(c.ok ? "PASS" : "FAIL", c.name, c.detail);
const out = { generatedAt: new Date().toISOString(), model: path.basename(model), promptVersion, reportedTestMcc: REPORTED_MCC, source: "dev split only", perClass: PER_CLASS, preDeclared: "see script header", results, checks, passed: checks.every((c) => c.ok) };
const dir = path.join(kit, "releases", "evidence", "windows"); mkdirSync(dir, { recursive: true });
writeFileSync(path.join(dir, evidenceName), JSON.stringify(out, null, 2));
console.log(out.passed ? "ALL PASSED" : "FAILURES");
process.exit(out.passed ? 0 : 1);
