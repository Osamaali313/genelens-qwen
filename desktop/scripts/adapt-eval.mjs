#!/usr/bin/env node
/**
 * Offline evidence study for the local learning loop. Deterministic, seeded, needs no model: it replays the SHIPPED
 * TypeScript optimizer (src/shared/adapt) on stored scores.
 *
 * Data (all stored, nothing is scored here):
 *   experiments/finetuning/run1_seed3407/dev_predictions_tuned.csv  sequence,label,z,pred   (dev: fitting / selection side)
 *   benchmarks/predictions/hf/tuned_test_predictions.csv            sequence,label,z,p1,pred (frozen test: FINAL held-out only)
 *   data/clean/train.csv                                            sequence,label           (only for exact-overlap checks)
 * Rule: the frozen test rows are never used to fit or to select anything. Every fit and every choice happens on rows
 * drawn from dev; test rows are only scored by already-fitted models.
 *
 * Experiments (each reported as measured, with CIs, including the ones where nothing helps):
 *   full      fit on ALL of dev, evaluate on the whole test split (bootstrap CIs, paired deltas vs the base model)
 *   curve     the learning loop with n = 0,10,25,50,100,250,500,1000 labelled examples, 20 seeded repetitions, vs base
 * Scenarios: the in-distribution case and four SYNTHETIC shifts of the user's labels (labelled as synthetic everywhere):
 *   real           the benchmark labels as they are
 *   label_noise    20% of the user's labels are flipped at random (a noisy labeller)
 *   gc_rule        user's rule differs from the benchmark: label 1 iff (2*benchmark label - 1) + 2*z-scored GC > 0 (about 30% of labels differ)
 *   prior_shift    the user's data has ~10% positives instead of ~50% (class-prior shift)
 *
 * Usage: node scripts/adapt-eval.mjs [--quick] [--reps 20] [--workers 4] [--scenarios real,gc_rule] [--no-full] [--no-curve]
 * Output: benchmarks/reports/adaptation_eval.json and .md
 */
import { registerHooks } from "node:module";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { existsSync, readFileSync, readdirSync, writeFileSync, mkdirSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

// The shared modules are TypeScript with extensionless imports (bundler style); teach Node's loader to find the .ts files.
registerHooks({
  resolve(spec, ctx, next) {
    if ((spec.startsWith("./") || spec.startsWith("../")) && !/\.[a-z]+$/i.test(spec)) {
      try { return next(spec + ".ts", ctx); } catch { /* fall through to the default resolution */ }
    }
    return next(spec, ctx);
  }
});
process.removeAllListeners("warning");

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DESKTOP = path.resolve(HERE, "..");
const ROOT = path.resolve(DESKTOP, "..");
const A = await import(pathToFileURL(path.join(DESKTOP, "src/shared/adapt/index.ts")).href);

const SCENARIOS = ["real", "label_noise", "gc_rule", "prior_shift"];
const NS = [10, 25, 50, 100, 250, 500, 1000];
const METRICS = ["mcc", "accuracy", "auroc", "ece", "brier", "logLoss"];
const FAMILIES = [
  { id: "platt", family: "platt" },
  { id: "isotonic", family: "isotonic" },
  { id: "knn-k15", family: "knn", k: 15 },
  { id: "head-C0.03", family: "head", C: 0.03 },
  { id: "head+knn-C0.03", family: "head+knn", C: 0.03, k: 10 }
];

// ---------------------------------------------------------------- data
function readCsv(file, cols) {
  const lines = readFileSync(file, "utf8").split(/\r?\n/).filter(Boolean);
  const head = lines[0].split(",");
  const idx = Object.fromEntries(cols.map((c) => [c, head.indexOf(c)]));
  for (const c of cols) if (idx[c] < 0) throw new Error(`${file}: missing column ${c} (has ${head.join(",")})`);
  return lines.slice(1).map((l) => { const p = l.split(","); return Object.fromEntries(cols.map((c) => [c, p[idx[c]]])); });
}
const PATHS = {
  dev: path.join(ROOT, "experiments/finetuning/run1_seed3407/dev_predictions_tuned.csv"),
  test: path.join(ROOT, "benchmarks/predictions/hf/tuned_test_predictions.csv"),
  train: path.join(ROOT, "data/clean/train.csv"),
  devClean: path.join(ROOT, "data/clean/dev.csv"),
  testClean: path.join(ROOT, "data/clean/test.csv")
};
function loadScored(file) {
  return readCsv(file, ["sequence", "label", "z"]).map((r) => ({ sequence: r.sequence, y: Number(r.label), z: Math.max(-15, Math.min(15, Number(r.z))) }));
}
function fnv(str) { let h = 2166136261; for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); } return (h >>> 0) / 4294967296; }
function gcOf(s) { let g = 0; for (const c of s) if (c === "G" || c === "C") g++; return g / s.length; }

function applyScenario(name, rows, gcStats) {
  if (name === "real") return rows;
  if (name === "label_noise") return rows.map((r) => (fnv(r.sequence + "|noise") < 0.2 ? { ...r, y: 1 - r.y } : r));
  if (name === "gc_rule") return rows.map((r) => ({ ...r, y: (2 * r.y - 1) + 2 * ((gcOf(r.sequence) - gcStats.mean) / gcStats.sd) > 0 ? 1 : 0 }));
  if (name === "prior_shift") return rows.filter((r) => r.y === 0 || fnv(r.sequence + "|prior") < 1 / 9);
  throw new Error("unknown scenario " + name);
}

// ---------------------------------------------------------------- statistics over repetitions
const TQ = { 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 10: 2.262, 20: 2.093 }; // t(0.975, n-1) for the few sizes used; falls back to 1.96
function tQuant(n) { if (TQ[n]) return TQ[n]; if (n >= 30) return 1.96; const keys = Object.keys(TQ).map(Number).sort((a, b) => a - b); const k = keys.find((x) => x >= n) ?? 20; return TQ[k]; }
function summarize(xs) {
  const v = xs.filter((x) => x !== null && Number.isFinite(x));
  const n = v.length;
  if (!n) return { n: 0, mean: null, sd: null, ci: [null, null] };
  const mean = v.reduce((a, b) => a + b, 0) / n;
  const sd = n > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)) : 0;
  const half = n > 1 ? (tQuant(n) * sd) / Math.sqrt(n) : 0;
  return { n, mean, sd, ci: [mean - half, mean + half] };
}

// ---------------------------------------------------------------- worker: one (scenario, task)
async function workerMain() {
  const dev = loadScored(PATHS.dev);
  const test = loadScored(PATHS.test);
  const gcs = dev.map((r) => gcOf(r.sequence));
  const gcMean = gcs.reduce((a, b) => a + b, 0) / gcs.length;
  const devGcThreshold = { mean: gcMean, sd: Math.sqrt(gcs.reduce((a, b) => a + (b - gcMean) ** 2, 0) / gcs.length) };
  const cache = new Map();
  const prep = (scenario) => {
    if (cache.has(scenario)) return cache.get(scenario);
    const pool = A.withHead(applyScenario(scenario, dev, devGcThreshold), A.DEFAULT_FEATURE_SPEC);
    const testAll = applyScenario(scenario, test, devGcThreshold);
    // Fixed evaluation subset of the frozen test split (seeded) so a learning-curve repetition costs seconds, not minutes.
    const rng = A.makeRng(20261126);
    const order = A.shuffleInPlace(testAll.map((_, i) => i), rng).slice(0, 3000);
    const evalRows = A.withHead(order.map((i) => testAll[i]), A.DEFAULT_FEATURE_SPEC);
    const out = { pool, testAll: A.withHead(testAll, A.DEFAULT_FEATURE_SPEC), evalRows };
    cache.set(scenario, out);
    return out;
  };
  const metricsOf = (rows, p) => A.evaluateBinary(rows.map((r) => r.y), p);
  const baseP = (rows) => Float64Array.from(rows, (r) => 1 / (1 + Math.exp(-r.z)));

  parentPort.on("message", (task) => {
    const t0 = Date.now();
    try {
      const { pool, testAll, evalRows } = prep(task.scenario);
      if (task.kind === "curve") {
        const seed = 1000 + task.rep;
        const order = A.shuffleInPlace(pool.map((_, i) => i), A.makeRng(A.deriveSeed(seed, 11)));
        const yEval = evalRows.map((r) => r.y);
        const base = metricsOf(evalRows, baseP(evalRows));
        const perN = {};
        for (const n of NS) {
          const rows = order.slice(0, n).map((i) => pool[i]);
          const mem = A.buildMemory(rows);
          const entry = { families: {} };
          const nPos = rows.filter((r) => r.y === 1).length;
          // The loop: the optimizer exactly as shipped (candidates, CV selection, held-out guard).
          const res = A.optimize(rows.map((r) => ({ sequence: r.sequence, z: r.z, y: r.y })), { seed });
          entry.optimizer = { status: res.status, adopted: !!res.guard?.adopt, selected: res.selected?.id ?? null, mode: res.guard?.mode ?? "none", holdoutMccDelta: res.guard?.deltas.mcc.delta ?? null };
          if (res.guard?.adopt && res.params) entry.loop = metricsOf(evalRows, A.predictRows(res.params, evalRows, A.buildMemory(rows)));
          else entry.loop = base; // not adopted: the base model is what the user keeps
          // Unguarded reference: each strategy family fitted on all n rows, used no matter what (shows what the guard protects against).
          if (nPos >= 2 && n - nPos >= 2) {
            for (const spec of FAMILIES) {
              const fit = A.fitStrategy(spec, rows, A.DEFAULT_FEATURE_SPEC);
              entry.families[spec.id] = metricsOf(evalRows, A.predictRows(fit.params, evalRows, fit.memory ?? mem));
            }
          }
          perN[n] = entry;
        }
        parentPort.postMessage({ ok: true, task, base, perN, seconds: (Date.now() - t0) / 1000, evalN: yEval.length });
        return;
      }
      // kind === "full": fit on ALL of the scenario's dev pool, evaluate on the WHOLE scenario test split.
      const y = testAll.map((r) => r.y);
      const rowsAll = pool;
      const opt = A.optimize(rowsAll.map((r) => ({ sequence: r.sequence, z: r.z, y: r.y })), { seed: 3407 });
      const baseProb = baseP(testAll);
      const systems = { base: baseProb };
      const fitFamilies = [...FAMILIES];
      if (opt.selected && !fitFamilies.some((f) => f.id === opt.selected.id)) fitFamilies.push(opt.selected);
      const fits = {};
      for (const spec of fitFamilies) {
        const fit = A.fitStrategy(spec, rowsAll, A.DEFAULT_FEATURE_SPEC);
        fits[spec.id] = A.predictRows(fit.params, testAll, fit.memory);
        systems[spec.id] = fits[spec.id];
      }
      // Pure retrieval reference (no model score at all): sign of the similarity-weighted neighbour vote.
      const memAll = A.buildMemory(rowsAll);
      const vote = Float64Array.from(testAll, (r) => (A.knnScore(memAll.index.query(r.sequence, 15), memAll.labels) > 0 ? 0.75 : 0.25));
      systems["knn-vote-only (no model score)"] = vote;
      systems["loop (optimizer + guard)"] = opt.guard?.adopt && opt.selected ? fits[opt.selected.id] : baseProb;
      const out = {};
      for (const [name, p] of Object.entries(systems)) {
        const ci = A.bootstrapCis(y, p, { reps: 1000, seed: 3407 });
        const d = name === "base" ? null : A.pairedDeltas(y, baseProb, p, { reps: 1000, seed: 3407 });
        out[name] = { metrics: Object.fromEntries(METRICS.map((m) => [m, { value: ci[m], ci: [ci.ci[m].lo, ci.ci[m].hi] }])), deltaVsBase: d ? Object.fromEntries(METRICS.map((m) => [m, { delta: d[m].delta, ci: [d[m].lo, d[m].hi] }])) : null };
      }
      parentPort.postMessage({
        ok: true, task, seconds: (Date.now() - t0) / 1000, nFit: rowsAll.length, nEval: y.length, evalPos: y.filter((v) => v === 1).length, systems: out,
        optimizer: { status: opt.status, selected: opt.selected?.id ?? null, adopted: !!opt.guard?.adopt, mode: opt.guard?.mode ?? "none", verdict: opt.guard?.verdict ?? opt.refusal, holdout: opt.guard ? { n: opt.guard.nHoldout, mccDelta: opt.guard.deltas.mcc.delta, mccCi: [opt.guard.deltas.mcc.lo, opt.guard.deltas.mcc.hi], eceBefore: opt.guard.before.ece, eceAfter: opt.guard.after.ece } : null },
        candidates: opt.candidates.map((c) => ({ id: c.spec.id, oofLogLoss: c.oof.logLoss, oofMcc: c.oof.mcc, oofEce: c.oof.ece }))
      });
    } catch (e) {
      parentPort.postMessage({ ok: false, task, error: String(e?.stack ?? e) });
    }
  });
}

// ---------------------------------------------------------------- main
function overlapChecks() {
  const trainSet = new Set(readCsv(PATHS.train, ["sequence"]).map((r) => r.sequence));
  const devSet = new Set(readCsv(PATHS.devClean, ["sequence"]).map((r) => r.sequence));
  const testSeqs = readCsv(PATHS.testClean, ["sequence"]).map((r) => r.sequence);
  const testSet = new Set(testSeqs);
  const devScored = loadScored(PATHS.dev).map((r) => r.sequence);
  const testScored = loadScored(PATHS.test).map((r) => r.sequence);
  const n = (arr, set) => arr.filter((s) => set.has(s)).length;
  const out = {
    exactSequenceOverlap: {
      dev_scored_rows: devScored.length, dev_in_train: n(devScored, trainSet),
      test_scored_rows: testScored.length, test_in_train: n(testScored, trainSet), test_in_dev: n(testScored, devSet),
      note: "Exact-sequence overlaps between the splits used here. 'Unseen' is NOT claimed for any of them."
    },
    adaptEvalFiles: []
  };
  const dir = path.join(ROOT, "benchmarks/adapt_eval");
  if (existsSync(dir)) {
    for (const f of readdirSync(dir).filter((x) => x.endsWith(".csv"))) {
      try {
        const rows = readCsv(path.join(dir, f), ["sequence"]);
        const seqs = rows.map((r) => r.sequence);
        out.adaptEvalFiles.push({ file: `benchmarks/adapt_eval/${f}`, rows: seqs.length, in_train: n(seqs, trainSet), in_dev: n(seqs, devSet), in_test: n(seqs, testSet),
          verdict: n(seqs, testSet) === seqs.length ? "exact rows of the frozen prom_core_all test split: NOT shifted or unseen data; not used for fitting or selection" : n(seqs, trainSet) > 0 ? "shares sequences with prom_core_all train: overlap reported, not called unseen" : "no exact overlap with prom_core_all splits" });
      } catch (e) { out.adaptEvalFiles.push({ file: f, error: String(e.message) }); }
    }
  }
  out.incontextEvalReport = existsSync(path.join(ROOT, "benchmarks/reports/incontext_eval.md")) ? "benchmarks/reports/incontext_eval.md (present; its numbers are workstream D's and are not reproduced here)" : "not present";
  return out;
}

async function main() {
  const args = process.argv.slice(2);
  const flag = (k) => args.includes(k);
  const val = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
  const quick = flag("--quick");
  const reps = Number(val("--reps", quick ? 2 : 20));
  const workers = Number(val("--workers", Math.max(1, Math.min(4, os.cpus().length - 2))));
  const scenarios = val("--scenarios", SCENARIOS.join(",")).split(",");
  const outBase = path.join(ROOT, "benchmarks/reports", quick ? "adaptation_eval_quick" : "adaptation_eval");
  if (quick) NS.splice(0, NS.length, 10, 25, 50, 100);
  const tasks = [];
  if (!flag("--no-full")) for (const s of scenarios) tasks.push({ kind: "full", scenario: s, rep: 0 });
  if (!flag("--no-curve")) for (const s of scenarios) for (let r = 0; r < reps; r++) tasks.push({ kind: "curve", scenario: s, rep: r });
  console.log(`tasks: ${tasks.length}, workers: ${workers}, reps: ${reps}, scenarios: ${scenarios.join(",")}`);

  const results = [];
  let next = 0, done = 0;
  const t0 = Date.now();
  await new Promise((resolve, reject) => {
    const pool = Array.from({ length: Math.min(workers, tasks.length) }, () => new Worker(fileURLToPath(import.meta.url), { workerData: { worker: true } }));
    const feed = (w) => {
      if (next >= tasks.length) { w.terminate(); if (done === tasks.length) resolve(); return; }
      w.postMessage(tasks[next++]);
    };
    for (const w of pool) {
      w.on("message", (m) => {
        if (!m.ok) { console.error("task failed:", m.task, m.error); reject(new Error(m.error)); return; }
        results.push(m); done++;
        console.log(`[${((Date.now() - t0) / 60000).toFixed(1)} min] ${done}/${tasks.length} ${m.task.kind} ${m.task.scenario} rep ${m.task.rep} (${m.seconds.toFixed(0)} s)`);
        if (done === tasks.length) { for (const x of pool) x.terminate(); resolve(); } else feed(w);
      });
      w.on("error", reject);
      feed(w);
    }
  });

  // ---- aggregate
  const report = {
    generatedBy: "desktop/scripts/adapt-eval.mjs",
    generatedAt: new Date().toISOString(),
    command: `node scripts/adapt-eval.mjs ${args.join(" ")}`.trim(),
    protocol: {
      fitSide: "rows drawn from dev (experiments/finetuning/run1_seed3407/dev_predictions_tuned.csv)",
      finalHeldOut: "frozen prom_core_all test split with stored z (benchmarks/predictions/hf/tuned_test_predictions.csv); never used to fit or select",
      curveEvalSet: "fixed seeded subset of 3000 test rows per scenario (all rows for the 'full' experiment)",
      repetitions: reps, seeds: "1000 + repetition index (optimizer seed and stream order)", nGrid: [0, ...NS],
      optimizer: "the shipped optimizer: 10 candidate strategies, 5-fold CV on the fitting rows, selection by CV log-loss, 70/30 group-aware split, held-out guard",
      ci: "curve: mean over repetitions with a t-based 95% CI of the mean; full: stratified bootstrap (1000 reps) and paired bootstrap of deltas vs the base model",
      syntheticScenarios: "label_noise, gc_rule and prior_shift are SYNTHETIC modifications of the user's labels, constructed from existing data; they are not real distribution shifts"
    },
    overlap: overlapChecks(),
    scenarios: {}
  };
  for (const s of scenarios) {
    const sc = { synthetic: s !== "real", description: { real: "benchmark labels unchanged (in-distribution)", label_noise: "SYNTHETIC: 20% of labels flipped at random", gc_rule: "SYNTHETIC: user label = 1 iff (2*benchmark label - 1) + 2*z-scored GC > 0 (GC z-score from dev), about 30% of labels differ from the benchmark", prior_shift: "SYNTHETIC: ~10% positives (all negatives, 1/9 of positives)" }[s] };
    const full = results.find((r) => r.task.kind === "full" && r.task.scenario === s);
    if (full) sc.full = { nFit: full.nFit, nEval: full.nEval, evalPositives: full.evalPos, optimizer: full.optimizer, candidates: full.candidates, systems: full.systems };
    const cs = results.filter((r) => r.task.kind === "curve" && r.task.scenario === s);
    if (cs.length) {
      const curve = [{ n: 0, base: Object.fromEntries(METRICS.map((m) => [m, summarize(cs.map((r) => r.base[m]))])) }];
      for (const n of NS) {
        const row = { n, adoptionRate: cs.filter((r) => r.perN[n].optimizer.adopted).length / cs.length, adoptedModes: {}, selected: {}, base: {}, loop: {}, loopMinusBase: {}, families: {}, familiesMinusBase: {} };
        for (const r of cs) { const o = r.perN[n].optimizer; if (o.adopted) { row.adoptedModes[o.mode] = (row.adoptedModes[o.mode] ?? 0) + 1; row.selected[o.selected] = (row.selected[o.selected] ?? 0) + 1; } }
        for (const m of METRICS) {
          row.base[m] = summarize(cs.map((r) => r.base[m]));
          row.loop[m] = summarize(cs.map((r) => r.perN[n].loop[m]));
          row.loopMinusBase[m] = summarize(cs.map((r) => r.perN[n].loop[m] - r.base[m]));
        }
        for (const f of FAMILIES) {
          row.families[f.id] = {}; row.familiesMinusBase[f.id] = {};
          for (const m of METRICS) {
            const xs = cs.map((r) => r.perN[n].families[f.id]?.[m] ?? null);
            row.families[f.id][m] = summarize(xs);
            row.familiesMinusBase[f.id][m] = summarize(cs.map((r, i) => (xs[i] === null ? null : xs[i] - r.base[m])));
          }
        }
        curve.push(row);
      }
      sc.curve = curve;
      sc.curveEvalRows = cs[0].evalN;
    }
    report.scenarios[s] = sc;
  }
  report.totalMinutes = (Date.now() - t0) / 60000;
  mkdirSync(path.dirname(outBase), { recursive: true });
  writeFileSync(outBase + ".json", JSON.stringify(report, null, 2));
  writeFileSync(outBase + ".md", renderMarkdown(report));
  console.log("wrote", outBase + ".json", "and .md in", report.totalMinutes.toFixed(1), "min");
}

// ---------------------------------------------------------------- markdown (every number below comes from the JSON object)
const f = (x, d = 3) => (x === null || x === undefined || Number.isNaN(x) ? "n/a" : x.toFixed(d));
const sg = (x, d = 3) => (x === null || x === undefined || Number.isNaN(x) ? "n/a" : (x >= 0 ? "+" : "") + x.toFixed(d));
const ci = (a, d = 3, signed = false) => `[${(signed ? sg : f)(a[0], d)}, ${(signed ? sg : f)(a[1], d)}]`;
function renderMarkdown(r) {
  const L = [];
  L.push("# Local adaptation: offline evidence study", "");
  L.push(`Generated by \`${r.generatedBy}\` (\`${r.command}\`) at ${r.generatedAt}. Every number in this file is computed by that script from stored scores; nothing is hand-edited.`, "");
  L.push("**What is evaluated.** The learning loop never changes the LLM's weights. It maps the model's raw score z (plus, optionally, k-mer features and the user's own labelled examples) to an output probability, and adopts the result only if a held-out comparison beats the unadapted model. Here the shipped optimizer is replayed on stored scores of the tuned model.", "");
  L.push("## Protocol", "");
  for (const [k, v] of Object.entries(r.protocol)) L.push(`* **${k}**: ${Array.isArray(v) ? v.join(", ") : v}`);
  L.push("", "## Overlap checks (exact sequences)", "");
  const o = r.overlap.exactSequenceOverlap;
  L.push(`* dev scored rows ${o.dev_scored_rows}: ${o.dev_in_train} also in train. test scored rows ${o.test_scored_rows}: ${o.test_in_train} also in train, ${o.test_in_dev} also in dev.`, `* ${o.note}`);
  for (const e of r.overlap.adaptEvalFiles) L.push(e.error ? `* ${e.file}: ${e.error}` : `* \`${e.file}\`: ${e.rows} rows; exact matches in train ${e.in_train}, dev ${e.in_dev}, test ${e.in_test}. ${e.verdict}.`);
  L.push(`* In-context exemplar study (workstream D): ${r.overlap.incontextEvalReport}.`, "");
  L.push("**Real cross-task shift: not available.** No scored cross-task data (different organism or task) was available when this study ran, so no result below is evidence about a genuinely different task. The shifted scenarios are synthetic modifications of existing labels and are marked as such.", "");

  for (const [name, sc] of Object.entries(r.scenarios)) {
    L.push(`## Scenario \`${name}\`${sc.synthetic ? " (SYNTHETIC shift)" : ""}`, "", sc.description, "");
    if (sc.full) {
      const F = sc.full;
      L.push(`### Fit on all of dev (n = ${F.nFit}), evaluate on the whole test split (n = ${F.nEval}, ${F.evalPositives} positives)`, "");
      L.push(`Optimizer on dev: selected \`${F.optimizer.selected}\`; internal held-out guard: ${F.optimizer.adopted ? "ADOPTED (" + F.optimizer.mode + ")" : "NOT adopted"}. ${F.optimizer.verdict ?? ""}`, "");
      L.push("| System | MCC [95% CI] | dMCC vs base [95% CI] | ECE [95% CI] | dECE vs base | Brier | dBrier | Log-loss | dLog-loss | AUROC |", "|---|---|---|---|---|---|---|---|---|---|");
      for (const [sys, v] of Object.entries(F.systems)) {
        const m = v.metrics, d = v.deltaVsBase;
        L.push(`| ${sys} | ${f(m.mcc.value)} ${ci(m.mcc.ci)} | ${d ? sg(d.mcc.delta) + " " + ci(d.mcc.ci, 3, true) : "-"} | ${f(m.ece.value)} ${ci(m.ece.ci)} | ${d ? sg(d.ece.delta) + " " + ci(d.ece.ci, 3, true) : "-"} | ${f(m.brier.value)} | ${d ? sg(d.brier.delta) : "-"} | ${f(m.logLoss.value)} | ${d ? sg(d.logLoss.delta) : "-"} | ${f(m.auroc.value)} |`);
      }
      L.push("", "Cross-validated candidates (fitting rows only):", "", "| Candidate | CV log-loss | CV MCC | CV ECE |", "|---|---|---|---|");
      for (const c of F.candidates) L.push(`| ${c.id} | ${f(c.oofLogLoss)} | ${f(c.oofMcc)} | ${f(c.oofEce)} |`);
      L.push("");
    }
    if (sc.curve) {
      L.push(`### Learning curve (${r.protocol.repetitions} repetitions per point; evaluated on a fixed ${sc.curveEvalRows}-row subset of the frozen test split)`, "");
      L.push("The **loop** is the shipped optimizer with its guard (the user keeps the base model when nothing is adopted). Cells are mean over repetitions with the 95% CI of the mean. d = loop minus base within each repetition.", "");
      L.push("| n labelled | adopted (of reps) | base MCC | loop MCC | dMCC [95% CI] | base ECE | loop ECE | dECE [95% CI] | dLog-loss [95% CI] | dAccuracy [95% CI] |", "|---|---|---|---|---|---|---|---|---|---|");
      const b0 = sc.curve[0];
      L.push(`| 0 | - | ${f(b0.base.mcc.mean)} | ${f(b0.base.mcc.mean)} | 0 | ${f(b0.base.ece.mean)} | ${f(b0.base.ece.mean)} | 0 | 0 | 0 |`);
      for (const row of sc.curve.slice(1)) {
        L.push(`| ${row.n} | ${(row.adoptionRate * r.protocol.repetitions).toFixed(0)}/${r.protocol.repetitions} | ${f(row.base.mcc.mean)} | ${f(row.loop.mcc.mean)} | ${sg(row.loopMinusBase.mcc.mean)} ${ci(row.loopMinusBase.mcc.ci, 3, true)} | ${f(row.base.ece.mean)} | ${f(row.loop.ece.mean)} | ${sg(row.loopMinusBase.ece.mean)} ${ci(row.loopMinusBase.ece.ci, 3, true)} | ${sg(row.loopMinusBase.logLoss.mean)} ${ci(row.loopMinusBase.logLoss.ci, 3, true)} | ${sg(row.loopMinusBase.accuracy.mean)} ${ci(row.loopMinusBase.accuracy.ci, 3, true)} |`);
      }
      L.push("", "Unguarded reference: each strategy fitted on all n rows and used regardless of any guard (dMCC vs base, mean [95% CI of the mean]). This shows what the guard protects against.", "");
      L.push(`| n | ${FAMILIES.map((x) => x.id).join(" | ")} |`, `|---|${FAMILIES.map(() => "---").join("|")}|`);
      for (const row of sc.curve.slice(1)) L.push(`| ${row.n} | ${FAMILIES.map((x) => `${sg(row.familiesMinusBase[x.id].mcc.mean)} ${ci(row.familiesMinusBase[x.id].mcc.ci, 3, true)}`).join(" | ")} |`);
      L.push("", "Same, dECE vs base (negative = better calibrated):", "", `| n | ${FAMILIES.map((x) => x.id).join(" | ")} |`, `|---|${FAMILIES.map(() => "---").join("|")}|`);
      for (const row of sc.curve.slice(1)) L.push(`| ${row.n} | ${FAMILIES.map((x) => `${sg(row.familiesMinusBase[x.id].ece.mean)} ${ci(row.familiesMinusBase[x.id].ece.ci, 3, true)}`).join(" | ")} |`);
      L.push("", "Which strategy the optimizer adopted (counts over repetitions):", "");
      for (const row of sc.curve.slice(1)) L.push(`* n = ${row.n}: ${Object.keys(row.selected).length ? Object.entries(row.selected).map(([k, v]) => `${k} x${v}`).join(", ") + " (" + Object.entries(row.adoptedModes).map(([k, v]) => `${k} x${v}`).join(", ") + ")" : "nothing adopted"}`);
      L.push("");
    }
  }
  L.push("## How to read this", "", "* A gain is a gain only where the interval excludes 0. Rows where it does not are reported as they are: no claim is made for them.", "* The unguarded columns can be negative; that is the reason the guard exists.", "* The benchmark is in-distribution, so improvements on it are expected to be small; the synthetic shifts show what the loop can fix when the user's labels follow a different rule, not that real shifts behave the same way.", "");
  return L.join("\n");
}

if (isMainThread) await main();
else if (workerData?.worker) await workerMain();
