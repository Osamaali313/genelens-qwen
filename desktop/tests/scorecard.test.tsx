/**
 * "Why GeneLens" scorecard, the numbers it quotes (derived from benchmarks.json, never typed), its placement at the top of the
 * Benchmarks view, and the About view's is / is-not block with the clearly labelled roadmap.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { parseBench, type Bench } from "../src/renderer/components/benchSchema";
import { scorecardFacts, shippedOperatingPoint } from "../src/renderer/components/benchFacts";
import { WhyGeneLens } from "../src/renderer/components/WhyGeneLens";
import { Dashboard } from "../src/renderer/views/Benchmarks";
import { About } from "../src/renderer/views/About";

const raw = JSON.parse(readFileSync(path.resolve(__dirname, "..", "resources", "benchmarks.json"), "utf8"));
const parse = (x: unknown): Bench => { const r = parseBench(x); if (!r.ok) throw new Error(r.error); return r.data; };
const data = parse(raw);
const text = (html: string) => html.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ");

const withPendingControl = (): Bench => {
  const b = JSON.parse(JSON.stringify(raw));
  b.systems = b.systems.filter((s: { id: string }) => s.id !== "tuned_raw_a100");
  b.models.control = { ...b.models.control, status: "pending", result: null, hardwareEffect: null, recipeEffectOnMatchedHardware: null, statement: "pending" };
  return parse(b);
};

describe("scorecard facts come from the bundled measurements", () => {
  it("zero-shot 0.092 -> v1 raw mean 0.675 -> v2 spaced mean 0.711, +0.151 over the 0.560 k-mer baseline, +0.036 spaced over raw, band 0.64 to 0.73", () => {
    const f = scorecardFacts(data)!;
    expect(f.zeroShotMcc.toFixed(3)).toBe("0.092");
    expect(f.v1Mcc.toFixed(3)).toBe("0.675");
    expect(f.v2Mcc!.toFixed(3)).toBe("0.711");
    expect(f.v1Seeds!.map((m) => m.toFixed(3))).toEqual(["0.672", "0.674", "0.678"]);
    expect(f.v2Seeds!.map((m) => m.toFixed(3))).toEqual(["0.714", "0.713", "0.706"]);
    expect(f.kmerMcc.toFixed(3)).toBe("0.560");
    expect(f.deltaVsKmer!.model).toBe("v2");
    expect(f.deltaVsKmer!.value.toFixed(3)).toBe("0.151");
    expect(f.deltaV2V1!.value.toFixed(3)).toBe("0.036");
    expect(f.deltaV2V1!.ci.map((x) => x.toFixed(3))).toEqual(["0.024", "0.048"]);
    expect(f.literature!.low.toFixed(2)).toBe("0.64");
    expect(f.literature!.high.toFixed(2)).toBe("0.73");
    expect(Math.round(f.shareFraction! * 100)).toBe(28);
    expect(f.speed!.ratio.toFixed(2)).toBe("1.21");
    expect([f.speed!.low.toFixed(2), f.speed!.high.toFixed(2)]).toEqual(["1.11", "1.36"]);
    expect([f.trim60!.v2.toFixed(3), f.trim60!.v1.toFixed(3)]).toEqual(["0.455", "0.567"]);
  });
  it("the hardware control is reported from its measured files when present, and as pending (never guessed) when absent", () => {
    const present = scorecardFacts(data)!.control;
    expect(present.status).toBe("present");
    expect(present.line).toContain("0.679");
    expect(present.line).toContain("+0.0345");
    const pending = scorecardFacts(withPendingControl())!.control;
    expect(pending.status).toBe("pending");
    expect(pending.line).toContain("pending");
    expect(pending.line).not.toMatch(/\d\.\d{3}/); // no number is invented while the control is missing
  });
  it("a bundle without the models section falls back to the v1 numbers and says no control is bundled", () => {
    const b = JSON.parse(JSON.stringify(raw));
    delete b.models; delete b.pairedV2;
    const f = scorecardFacts(parse(b))!;
    expect(f.v2Mcc).toBeNull();
    expect(f.v1Mcc.toFixed(3)).toBe("0.675");
    expect(f.deltaVsKmer!.model).toBe("v1");
    expect(f.control.status).toBe("unknown");
    expect(f.speed).toBeNull();
    const t = text(renderToStaticMarkup(<WhyGeneLens data={parse(b)} />));
    expect(t).not.toMatch(/NaN|undefined|\[object|Infinity/);
    expect(t).not.toContain("spaced input (v2)");
  });
  it("operating point at 0.5 of the shipped Q5_K_M model: precision 0.85, recall 0.82, from its confusion matrix", () => {
    const op = shippedOperatingPoint(data)!;
    expect(op.id).toBe("gguf_Q5_K_M");
    expect(op.precision.toFixed(2)).toBe("0.85");
    expect(op.recall.toFixed(2)).toBe("0.82");
    expect(op.falsePositiveRate).toBeCloseTo(op.fp / (op.fp + op.tn), 12);
  });
  it("returns null (and the card renders nothing) when the comparison systems are missing", () => {
    const b = JSON.parse(JSON.stringify(raw));
    b.systems = b.systems.filter((s: { id: string }) => s.id !== "zeroshot");
    expect(scorecardFacts(parse(b))).toBeNull();
    expect(renderToStaticMarkup(<WhyGeneLens data={parse(b)} />)).toBe("");
    expect(shippedOperatingPoint({ measured: true } as Bench)).toBeNull();
  });
});

describe("WhyGeneLens card", () => {
  const html = renderToStaticMarkup(<WhyGeneLens data={data} />);
  const t = text(html);
  it("shows three stages: general-purpose model with the same prompt -> fine-tuned raw input -> fine-tuned spaced input, plus the classical baseline and the band", () => {
    expect(t).toContain("A general-purpose language model, same prompt");
    expect(t).toContain("Qwen3-4B-Base, zero-shot");
    expect(t).toContain("0.092");
    expect(t).toContain("Fine-tuned, raw input (v1)");
    expect(t).toContain("mean of 3 seeds: 0.672 / 0.674 / 0.678");
    expect(t).toContain("0.675");
    expect(t).toContain("Fine-tuned, spaced input (v2)");
    expect(t).toContain("mean of 3 seeds: 0.714 / 0.713 / 0.706");
    expect(t).toContain("0.711");
    expect(t).toContain("Best classical baseline");
    expect(t).toContain("1-6-mer logistic regression");
    expect(t).toContain("0.560");
    expect(t).toContain("+0.151 MCC");
    expect(t).toContain("+0.036 MCC");
    expect(t).toContain("not clearly above it");
    expect(t).toContain("0.64 to 0.73");
    expect(t).toContain("100% on this computer");
    // the stages appear in order
    const at = (s: string) => t.indexOf(s);
    expect(at("A general-purpose language model, same prompt")).toBeLessThan(at("Fine-tuned, raw input (v1)"));
    expect(at("Fine-tuned, raw input (v1)")).toBeLessThan(at("Fine-tuned, spaced input (v2)"));
    expect(at("Fine-tuned, spaced input (v2)")).toBeLessThan(at("Best classical baseline"));
  });
  it("puts the honest one-line caveats under the numbers: control, speed, spaced prompt, off-length, in-distribution", () => {
    expect(t).toContain("Hardware-matched control");
    expect(t).toContain("v2 needs the spaced prompt");
    expect(t).toMatch(/takes about 1\.2x the time per window \(measured 1\.11x to 1\.36x\)/);
    expect(t).toContain("60 bp trimmed: MCC 0.455 vs 0.567 for v1");
    const pendingText = text(renderToStaticMarkup(<WhyGeneLens data={withPendingControl()} />));
    expect(pendingText).toContain("Hardware control pending");
  });
  it("never claims frontier chat models were compared, and carries both honest caveats", () => {
    expect(t).toContain("Frontier chat models were not tested");
    expect(t).not.toMatch(/outperforms (GPT|Claude|ChatGPT|frontier)/i);
    expect(t).toContain("in-distribution benchmark");
    expect(t).toContain("about 28% of test windows share an exact 24-mer");
    expect(t).toContain("uncalibrated model preference, not a probability");
    expect(t).toContain("Research use only");
    expect(t).toContain("not a competitor to general-purpose language models");
  });
  it("is compact and has no NaN/undefined; bars start at zero with a labelled scale", () => {
    expect(t).not.toMatch(/NaN|undefined|\[object|Infinity/);
    expect(html).toContain('aria-label="A general-purpose language model, same prompt: test MCC 0.092"');
    expect(t).toContain("bars start at 0");
    expect(html.length).toBeLessThan(12000);
  });
});

describe("placement", () => {
  it("is at the top of the Benchmarks view, before the headline stats and the charts", () => {
    const html = renderToStaticMarkup(<Dashboard data={data} />);
    const iWhy = html.indexOf("Why GeneLens");
    expect(iWhy).toBeGreaterThan(0);
    expect(iWhy).toBeLessThan(html.indexOf("Headline measured results"));
    expect(iWhy).toBeLessThan(html.indexOf("Test MCC with 95% intervals"));
  });
  it("About carries the is / is-not block and a roadmap labelled planned, not implemented", () => {
    const t = text(renderToStaticMarkup(<About />));
    expect(t).toContain("What GeneLens is / is not");
    expect(t).toContain("specialist research tool for exploring promoter-like sequence");
    expect(t).toContain("A general assistant or chatbot");
    expect(t).toContain("A diagnostic");
    expect(t).toContain("Validated on whole genomes");
    expect(t).toContain("planned, not implemented");
    for (const item of ["genome-scale scanning pipeline", "GPU acceleration", "transcription-factor binding", "splice sites", "epigenetic marks", "multi-task model that is under evaluation", "calibrated long-range model"]) expect(t).toContain(item);
  });
});
