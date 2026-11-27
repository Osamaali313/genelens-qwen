// Stress / robustness test of the SHIPPED inference engine (llama-server + tuned GGUF) with the same flags the app uses.
// Uses only dev rows (never the frozen test split). Writes releases/evidence/windows/stress_engine[_<name>].json.
//   node scripts/stress-engine.mjs --model <file.gguf> [--sustained 150] [--prompt raw|spaced] [--name v2spaced]
//   --prompt  prompt format the model was trained with (default raw = the shipped run1 model; spaced = v2-spaced).
//   --name    suffix of the evidence file, so a second model never overwrites stress_engine.json.
import { spawn, execFileSync } from "node:child_process";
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
const SUSTAINED = Number(arg("sustained", "150"));
const evidenceName = arg("name") ? `stress_engine_${arg("name")}.json` : "stress_engine.json";
if (!model) { console.error("--model required"); process.exit(2); }
let promptVersion;
try { promptVersion = promptVersionFromFlag(arg("prompt", "raw")); } catch (e) { console.error(String(e.message ?? e)); process.exit(2); }
if (!/^[\w.-]*$/.test(evidenceName)) { console.error("--name may contain letters, digits, _, . and - only"); process.exit(2); }

const prompt = (s) => buildPrompt(s, promptVersion);
const readCsv = (p) => readFileSync(p, "utf8").trim().split(/\r?\n/).slice(1).map((l) => l.split(","));
const dev = readCsv(path.join(kit, "data", "clean", "dev.csv")).map(([sequence, label]) => ({ sequence, label: Number(label) }));

// deterministic pseudo-random sample so a re-run uses the same rows
let seed = 12345; const rnd = () => (seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296;
const sample = (n) => Array.from({ length: n }, () => dev[Math.floor(rnd() * dev.length)].sequence);

const exe = process.platform === "win32" ? "llama-server.exe" : "llama-server";
const bin = path.join(root, "resources", "llama", `${process.platform}-${process.arch}`, exe);
const port = await new Promise((res) => { const s = net.createServer(); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => res(p)); }); });
const key = randomBytes(16).toString("hex");
const threads = Math.max(1, Math.min(8, Math.floor(os.cpus().length / 2)));
const proc = spawn(bin, ["-m", model, "--host", "127.0.0.1", "--port", String(port), "--api-key", key, "-c", "8192", "-np", "2", "-cram", "0", "--no-webui", "-t", String(threads), "-ngl", "99"], { cwd: path.dirname(bin), windowsHide: true, stdio: "ignore" });
let exited = false; proc.on("exit", () => { exited = true; });

const results = []; const metrics = {};
const check = (name, ok, detail = "") => { results.push({ name, ok: !!ok, detail }); console.log(ok ? "PASS" : "FAIL", name, detail); };

const base = `http://127.0.0.1:${port}`;
async function waitReady() {
  const end = Date.now() + 240_000;
  while (Date.now() < end) {
    try { if ((await fetch(`${base}/health`, { signal: AbortSignal.timeout(2000) })).ok) return; } catch { /* loading */ }
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error("engine not ready");
}
const body = (seq) => ({ prompt: prompt(seq), n_predict: 1, cache_prompt: false, temperature: 1.0, samplers: ["temperature"], logit_bias: [[15, 100], [16, 100]], n_probs: 2, post_sampling_probs: true });
async function score(seq, signal) {
  const r = await fetch(`${base}/completion`, { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` }, body: JSON.stringify(body(seq)), signal });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const j = await r.json();
  const top = j.completion_probabilities[0].top_probs;
  const p0 = top.find((t) => t.id === 15)?.prob ?? 0, p1 = top.find((t) => t.id === 16)?.prob ?? 0;
  return p1 / (p0 + p1);
}
const pool = async (items, fn, conc = 2) => { const out = new Array(items.length); let n = 0; await Promise.all(Array.from({ length: conc }, async () => { for (;;) { const i = n++; if (i >= items.length) return; out[i] = await fn(items[i], i); } })); return out; };
const median = (a) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
function rssMb() {
  try {
    const o = execFileSync("tasklist", ["/FI", `PID eq ${proc.pid}`, "/FO", "CSV", "/NH"], { encoding: "utf8" });
    const m = o.match(/"([\d,.\s]+) K"/); return m ? Number(m[1].replace(/[^\d]/g, "")) / 1024 : null;
  } catch { return null; }
}
async function alive() { try { const p = await score(dev[0].sequence, AbortSignal.timeout(60_000)); return p >= 0 && p <= 1; } catch { return false; } }

try {
  await waitReady();
  check("engine starts and becomes healthy", true);

  // 1. authentication
  const noKey = await fetch(`${base}/completion`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body(dev[0].sequence)) });
  const badKey = await fetch(`${base}/completion`, { method: "POST", headers: { "Content-Type": "application/json", Authorization: "Bearer wrong" }, body: JSON.stringify(body(dev[0].sequence)) });
  check("request without API key is rejected", noKey.status === 401, `status=${noKey.status}`);
  check("request with wrong API key is rejected", badKey.status === 401, `status=${badKey.status}`);

  // 2. network exposure: the engine must listen on loopback only
  try {
    const ns = execFileSync("netstat", ["-ano", "-p", "tcp"], { encoding: "utf8" }).split(/\r?\n/).filter((l) => l.includes("LISTENING") && l.trim().endsWith(String(proc.pid)));
    const addrs = ns.map((l) => l.trim().split(/\s+/)[1]);
    check("engine listens on 127.0.0.1 only (no LAN/any-address binding)", addrs.length > 0 && addrs.every((a) => a.startsWith("127.0.0.1:")), addrs.join(","));
  } catch (e) { check("engine listens on 127.0.0.1 only", false, String(e)); }

  // 3. determinism: same input, same score, bit for bit
  const det = sample(10);
  const runs = [];
  for (let k = 0; k < 3; k++) runs.push(await pool(det, (s) => score(s), 1));
  const identical = det.every((_, i) => runs[0][i] === runs[1][i] && runs[1][i] === runs[2][i]);
  check("scoring is deterministic (10 sequences x 3 repeats, identical p1)", identical);

  // 4. concurrency invariance: parallel slots must not change the answer
  const par = await pool(det, (s) => score(s), 2);
  const maxD = Math.max(...det.map((_, i) => Math.abs(par[i] - runs[0][i])));
  const flips = det.filter((_, i) => (par[i] > 0.5) !== (runs[0][i] > 0.5)).length;
  metrics.concurrencyMaxAbsDp = maxD;
  check("2-way concurrency does not flip any label", flips === 0, `max |dp|=${maxD.toExponential(2)} flips=${flips}`);

  // 5. hostile / malformed requests must not crash the engine
  const bad = async (label, init) => {
    let status; try { status = (await fetch(`${base}/completion`, { method: "POST", headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" }, ...init, signal: AbortSignal.timeout(120_000) })).status; } catch (e) { status = `err:${e.name}`; }
    const ok = await alive();
    check(`engine survives: ${label}`, ok && !exited, `status=${status}`);
  };
  await bad("invalid JSON body", { body: "{not json" });
  await bad("empty JSON object", { body: "{}" });
  await bad("prompt of 20,000 characters (exceeds 2048-token context)", { body: JSON.stringify({ ...body("A"), prompt: "ACGT".repeat(5000) }) });
  await bad("prompt of 400,000 characters", { body: JSON.stringify({ ...body("A"), prompt: "ACGT".repeat(100000) }) });
  await bad("unicode / control characters in prompt", { body: JSON.stringify({ ...body("A"), prompt: "\u0000‮🧬 Sequence: ACGT\nLabel:" }) });
  await bad("negative n_predict and huge n_probs", { body: JSON.stringify({ ...body("A"), n_predict: -5, n_probs: 99999 }) });
  // The app accepts up to 2000 bp. Whatever the tokenizer does with such input, the engine must be able to score it.
  const randomDna = (n) => Array.from({ length: n }, () => "ACGT"[Math.floor(rnd() * 4)]).join("");
  const worst = { "ACGT x500": "ACGT".repeat(500), "poly-A 2000": "A".repeat(2000), "N x2000": "N".repeat(2000), "random 2000": randomDna(2000), "GC repeat 2000": "GC".repeat(1000) };
  // Per-slot context = -c / -np = 8192 / 2. The prompt must fit WITHOUT truncation, which would silently cut the "Label:" end.
  const SLOT_CTX = 8192 / 2;
  metrics.promptVersion = promptVersion;
  metrics.perSlotContextTokens = SLOT_CTX;
  metrics.maxLengthPrompts = {};
  try { // the 70 bp training length, for the cost comparison between formats
    const t = await fetch(`${base}/tokenize`, { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` }, body: JSON.stringify({ content: prompt(dev[0].sequence) }) });
    metrics.tokensFor70bpPrompt = (await t.json()).tokens.length;
  } catch { /* informational only */ }
  for (const [label, s] of Object.entries(worst)) {
    let tokens = "?";
    try { const t = await fetch(`${base}/tokenize`, { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` }, body: JSON.stringify({ content: prompt(s) }) }); tokens = (await t.json()).tokens.length; } catch { /* informational only */ }
    try {
      // one real /completion request: record what the server itself counted and whether it truncated the prompt
      const r = await fetch(`${base}/completion`, { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` }, body: JSON.stringify(body(s)), signal: AbortSignal.timeout(300_000) });
      const j = await r.json();
      const top = j.completion_probabilities[0].top_probs;
      const p0 = top.find((t) => t.id === 15)?.prob ?? 0, p1r = top.find((t) => t.id === 16)?.prob ?? 0;
      const p = p1r / (p0 + p1r);
      metrics.maxLengthPrompts[label] = { tokenizerTokens: tokens, tokensEvaluated: j.tokens_evaluated, truncated: j.truncated ?? null };
      check(`2000 bp maximum-length input scores: ${label}`, p >= 0 && p <= 1, `tokens=${tokens} evaluated=${j.tokens_evaluated} p1=${p.toFixed(4)}`);
      check(`2000 bp maximum-length input fits one slot untruncated: ${label}`, j.truncated === false && j.tokens_evaluated <= SLOT_CTX, `tokens_evaluated=${j.tokens_evaluated} of ${SLOT_CTX} truncated=${j.truncated}`);
    } catch (e) { check(`2000 bp maximum-length input scores: ${label}`, false, `tokens=${tokens} ${e}`); }
  }

  // 6. client aborts must not wedge the slots
  let aborted = 0;
  for (let i = 0; i < 20; i++) { const ac = new AbortController(); const pr = score(dev[i].sequence, ac.signal).catch(() => { aborted++; }); setTimeout(() => ac.abort(), 30 + (i % 5) * 20); await pr; }
  check("20 aborted requests leave the engine healthy", (await alive()) && (await alive()) && !exited, `aborted=${aborted}`);

  // 7. sustained load: no errors, bounded memory, no latency collapse
  const seqs = sample(SUSTAINED);
  const lat = []; const rss = [rssMb()]; let errors = 0;
  await pool(seqs, async (s, i) => {
    const t0 = performance.now();
    try { await score(s, AbortSignal.timeout(120_000)); } catch { errors++; }
    lat.push(performance.now() - t0);
    if ((i + 1) % 25 === 0) rss.push(rssMb());
  }, 2);
  const q = Math.floor(lat.length / 4);
  const firstQ = median(lat.slice(0, q)), lastQ = median(lat.slice(-q));
  metrics.sustained = { requests: SUSTAINED, errors, medianMsFirstQuarter: Math.round(firstQ), medianMsLastQuarter: Math.round(lastQ), rssMb: rss.map((x) => x && Math.round(x)) };
  check(`sustained load: ${SUSTAINED} requests, 0 errors`, errors === 0, `errors=${errors}`);
  check("latency does not degrade (last quarter median < 1.5x first quarter)", lastQ < firstQ * 1.5, `${Math.round(firstQ)} ms -> ${Math.round(lastQ)} ms`);
  // A leak shows up as growth that never stops. Judge the second half of the run, after warm-up, not the whole run.
  const rMid = rss[Math.floor(rss.length / 2)], rN = rss[rss.length - 1];
  const perReq = (rN - rMid) / (SUSTAINED / 2);
  metrics.rssGrowthMbPerRequestSecondHalf = perReq;
  check("memory is bounded (second-half growth < 0.3 MB per request, i.e. no leak)", rMid && rN && perReq < 0.3, `${Math.round(rMid)} MB -> ${Math.round(rN)} MB (${perReq.toFixed(2)} MB/request)`);
  check("scoring after the whole run is identical to the start (no state drift)", (await score(det[0])) === runs[0][0]);

  // 8. crash behaviour: killing the engine must fail fast, not hang
  proc.kill();
  await new Promise((r) => setTimeout(r, 1500));
  const t0 = performance.now(); let failed = false;
  try { await score(dev[0].sequence, AbortSignal.timeout(20_000)); } catch { failed = true; }
  check("requests to a killed engine fail fast (< 5 s), they do not hang", failed && performance.now() - t0 < 5000, `${Math.round(performance.now() - t0)} ms`);
} catch (e) {
  check("stress run completed without exception", false, String(e));
} finally {
  try { proc.kill(); } catch { /* already dead */ }
}
const out = { generatedAt: new Date().toISOString(), model: path.basename(model), promptVersion, platform: `${process.platform}-${process.arch}`, threads, note: "dev rows only; CPU inference; other processes may have been running", metrics, results, passed: results.every((r) => r.ok) };
const dir = path.join(kit, "releases", "evidence", "windows");
mkdirSync(dir, { recursive: true });
writeFileSync(path.join(dir, evidenceName), JSON.stringify(out, null, 2));
console.log(out.passed ? "ALL PASSED" : "FAILURES");
process.exit(out.passed ? 0 : 1);
