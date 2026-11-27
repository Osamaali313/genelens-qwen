import { readFileSync } from "node:fs";
import path from "node:path";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { parseBench, type Bench } from "../src/renderer/components/benchSchema";
import { fmt, pct } from "../src/renderer/components/chartMath";
import { Dashboard } from "../src/renderer/views/Benchmarks";
import { COLORS, DeltaBars, KeepTradeoff, SeedGroups, TokenHist, TokenStrip, systemColor } from "../src/renderer/components/charts";

const real = JSON.parse(readFileSync(path.resolve(__dirname, "..", "resources", "benchmarks.json"), "utf8"));
const clone = () => JSON.parse(JSON.stringify(real));

function render(raw: unknown): string {
  const r = parseBench(raw);
  expect(r.ok, r.ok ? "" : r.error).toBe(true);
  return renderToStaticMarkup(<Dashboard data={(r as { ok: true; data: Bench }).data} />);
}
const text = (html: string) => html.replace(/<[^>]*>/g, " ");
const noGarbage = (html: string) => {
  // the footnote legitimately says "MCC is undefined" for one-class slices; that phrase is not a rendering bug
  const t = text(html).replace(/MCC is undefined/g, "");
  expect(t).not.toMatch(/NaN|undefined|\[object|Infinity/);
  expect(html).not.toMatch(/="NaN"|="undefined"|="Infinity"/);
};

describe("Benchmarks view renders the real bundled file", () => {
  it("renders every chart card, with no NaN or undefined anywhere", () => {
    const html = render(real);
    expect(text(html)).toContain("Benchmarks (measured)");
    expect((html.match(/<figure/g) ?? []).length).toBeGreaterThanOrEqual(9);
    noGarbage(html);
  });
  it("the majority-class row has a null AUROC in the real data; it renders without error and fmt/pct show an em dash", () => {
    expect(real.systems.find((s: { id: string }) => s.id === "majority").auroc).toBeNull();
    noGarbage(render(real)); // its AUROC only appears inside the (closed) data table and hover read-outs
    expect(fmt(null)).toBe("—");
    expect(fmt(undefined)).toBe("—");
    expect(pct(null)).toBe("—");
  });
});

describe("Benchmarks view: v2 is primary, v1 is the baseline recipe (schema v3)", () => {
  const html = render(real);
  const t = text(html).replace(/\s+/g, " ");
  it("shows the headline tiles, the limits next to them and the new panels", () => {
    expect(real.schemaVersion).toBe(3);
    for (const s of ["v2 spaced input, test MCC", "v1 raw input, test MCC", "v2 minus v1 (paired)", "Hardware control", "Time per window", "Read the numbers with their limits"]) expect(t).toContain(s);
    for (const s of ["Hardware control: is the gain the input format or the GPU?", "What changed between v1 and v2", "Quantization of v2: one file, checked on 300 dev rows",
      "What did not work: examples in the prompt and kNN blends", "Pre-filter trade-off", "Negative controls: v2 next to v1", "Seed-to-seed spread, both recipes"]) expect(t).toContain(s);
    expect((html.match(/<figure/g) ?? []).length).toBeGreaterThanOrEqual(14);
  });
  it("puts the v2 numbers first and the honest caveats in the amber block", () => {
    expect(t).toContain("0.711");
    expect(t).toContain("0.675");
    expect(t).toContain("+0.036 MCC");
    expect(t).toContain("v2 needs the spaced prompt");
    expect(t).toMatch(/with 5 bp trimmed from each end, dev MCC is 0\.455 for v2 vs 0\.567 for v1/);
    expect(t).toMatch(/about 1\.2x slower per window on CPU \(measured 1\.11x to 1\.36x/);
    expect(t).toContain("not clearly above it");
    expect(t).toContain("in-distribution benchmark");
  });
  it("every new chart is keyboard reachable and has a data table behind a toggle", () => {
    expect((html.match(/tabindex="0"/g) ?? []).length).toBeGreaterThan(100);
    expect((html.match(/Show data table/g) ?? []).length).toBeGreaterThanOrEqual(13);
    expect(html).toContain('aria-label="Change in MCC for each in-context and blend arm, all negative"');
    expect(html).toContain('aria-label="Change in MCC against the share of windows passed on to the model, with the pre-registered non-inferiority limit"');
    expect(html).toContain('aria-label="Test MCC of the v1 recipe on an L4, the v1 recipe on an A100 (control, may be pending) and v2 on an A100"');
  });
  it("the real bundle has the hardware control as measured; removing it renders 'control pending' and invents no number", () => {
    expect(real.models.control.status).toBe("present");
    expect(t).toContain("Hardware-matched control");
    const b = clone();
    b.systems = b.systems.filter((s: { id: string }) => s.id !== "tuned_raw_a100");
    b.models.control = { ...b.models.control, status: "pending", result: null, hardwareEffect: null, recipeEffectOnMatchedHardware: null, statement: "pending" };
    b.models.caveats = b.models.caveats.map((c: string) => (c.startsWith("v2 was trained on an A100") ? "v2 was trained on an A100 and v1 on an L4: a hardware-matched control is pending." : c));
    const h = render(b);
    const tt = text(h).replace(/\s+/g, " ");
    expect(tt).toContain("control pending: not scored yet");
    expect(tt).toContain("Control pending. v2 was trained on an A100");
    expect(tt).toContain("pending: not scored yet");
    expect(h).toContain("v1 recipe on an A100 (hardware control): control pending: not scored yet");
    expect(tt).not.toContain("0.6794");
    noGarbage(h);
  });
  it("without the whole v3 section set (a schema-v2 bundle) the view still renders the older charts", () => {
    const b = clone();
    for (const k of ["models", "pairedV2", "calibrationV2", "parityV2", "controlsV2", "didNotWork"]) delete b[k];
    b.systems = b.systems.filter((s: { id: string }) => !s.id.startsWith("tuned_v2") && s.id !== "tuned_raw_a100");
    b.curves.roc = Object.fromEntries(Object.entries(b.curves.roc).filter(([k]) => k !== "tuned_v2"));
    b.curves.pr = Object.fromEntries(Object.entries(b.curves.pr).filter(([k]) => k !== "tuned_v2"));
    b.training.runs = b.training.runs.filter((r: { recipe?: string }) => r.recipe !== "v2");
    for (const g of ["overlap", "neighbour", "gc"]) for (const r of b.failure[g]) delete r.v2;
    delete b.engine.stressV2; delete b.engine.cpuV2;
    const h = render(b);
    const tt = text(h);
    expect(tt).toContain("Test MCC with 95% intervals");
    expect(tt).not.toContain("What changed between v1 and v2");
    expect(tt).not.toContain("Hardware control: is the gain");
    noGarbage(h);
  });
  it("a malformed v3 section is refused by the schema instead of being drawn", () => {
    const b = clone();
    b.models.control.status = "maybe";
    expect(parseBench(b).ok).toBe(false);
    const c = clone();
    c.models.recipes[0].mccMean = "0.7";
    expect(parseBench(c).ok).toBe(false);
  });
});

describe("new chart components survive empty and single-point data", () => {
  it("renders with no rows, no points and no tokens without NaN, undefined or throwing", () => {
    const html = renderToStaticMarkup(
      <div>
        <DeltaBars rows={[]} xLabel="x" ariaLabel="empty deltas" />
        <KeepTradeoff points={[]} margin={-0.02} ariaLabel="empty tradeoff" />
        <KeepTradeoff points={[{ x: 80, y: -0.003, ci: [-0.007, 0.002], op: true, saved: 0.21, detail: [] }]} margin={-0.02} ariaLabel="one point" />
        <SeedGroups groups={[{ id: "a", label: "A", color: "#000", light: "#ccc", mean: 0.7, sd: 0.01, runs: [{ name: "1", mcc: 0.7, ci: [0.68, 0.72] }] }]} zoom={false} />
        <SeedGroups groups={[]} zoom />
        <TokenHist raw={[]} spaced={[]} rawColor="#000" spacedColor="#111" />
        <TokenHist raw={[[70, 10]]} spaced={[[110, 5000]]} rawColor="#000" spacedColor="#111" />
        <TokenStrip pieces={[]} color="#000" pale="#eee" label="none" />
      </div>
    );
    expect(text(html)).not.toMatch(/NaN|undefined|\[object|Infinity/);
    expect(html).not.toMatch(/="NaN"|="undefined"|="Infinity"/);
  });
  it("maps every system id to a stable colour: v2 emerald, v1 ochre, control slate, GGUF pale ochre", () => {
    expect(systemColor("tuned_v2")).toBe(COLORS.tuned);
    expect(systemColor("tuned")).toBe(COLORS.v1);
    expect(systemColor("tuned_raw_a100")).toBe(COLORS.ctrl);
    expect(systemColor("gguf_Q5_K_M")).toBe(COLORS.v1Pale);
    expect(systemColor("kmer")).toBe(COLORS.kmer);
  });
});

describe("Benchmarks view tolerates legitimate nulls and empty data", () => {
  it("nulls in every nullable field", () => {
    const b = clone();
    for (const r of b.rows) r.auroc = null;
    for (const s of b.systems) { s.auroc = null; s.auprc = null; s.aurocCi = null; s.auprcCi = null; }
    for (const q of b.quantization) { q.msPerSeq = null; q.agreementWithHf = null; q.sizeMb = null; }
    for (const g of ["overlap", "neighbour", "gc"]) for (const r of b.failure[g]) { r.positiveRate = null; r.tuned = { mcc: null, ci: null, accuracy: 0.5 }; r.kmer = { mcc: null, ci: null, accuracy: 0.5 }; }
    for (const k of Object.keys(b.curves.roc)) b.curves.roc[k] = b.curves.roc[k].map((p: (number | null)[]) => [p[0], p[1], null]);
    b.calibration.bins = b.calibration.bins.map((x: Record<string, unknown>) => ({ ...x, n: 0, meanP: null, fracPos: null }));
    b.controls = { perClass: null, passed: null, results: [{ key: "orig", label: "Original", n: 120, mcc: 0.5, ci: null, accuracy: 0.8, fractionPredictedPositive: null, agreementWithOrig: null }] };
    b.engine = { cpu: { n: null, threads: null, mcc: null, agreementWithHf: null, hfMccOnSubset: null, msPerSeq: null }, stress: { checks: [{ name: "x", ok: false }], sustained: null } };
    delete b.literature; delete b.paired;
    // schema v3 sections: every nullable member null
    b.models.speed = null; b.models.tokens = null; b.models.quantizationV2 = null; b.models.robustnessTrim60 = null; b.models.devAcceptance = null;
    b.calibrationV2 = null; b.parityV2 = null; b.controlsV2 = null; b.pairedV2 = null; b.didNotWork = {};
    for (const g of ["overlap", "neighbour", "gc"]) for (const r of b.failure[g]) r.v2 = { mcc: null, ci: null, accuracy: 0.5 };
    const html = render(b);
    noGarbage(html);
    expect(text(html)).toContain("not measured"); // the speed tile when models.speed is null
    expect(text(html)).not.toContain("What changed between v1 and v2"); // no tokens -> that panel is simply absent
  });
  it("empty arrays: no training runs, no scatter, no pairwise agreement, no checks", () => {
    const b = clone();
    b.training.runs = [];
    b.parity.rows = []; b.parity.scatter = {};
    b.seeds.pairwise = [];
    b.engine = { stress: { checks: [], sustained: { requests: 0, errors: 0, medianMsFirstQuarter: 0, medianMsLastQuarter: 0, rssMb: [] } } };
    b.controls = { results: [] };
    noGarbage(render(b));
  });
  it("a training run with no evaluation points", () => {
    const b = clone();
    b.training.runs[1].eval = [];
    noGarbage(render(b));
  });
  it("a v1-only bundle (no chart sections, null AUROC) still renders its table", () => {
    const html = render({ measured: true, protocol: "p", source: "s", rows: real.rows, quantization: real.quantization.map((q: { quant: string; sizeMb: number; mcc: number }) => ({ quant: q.quant, sizeMb: q.sizeMb, mcc: q.mcc, msPerSeq: null })) });
    expect(text(html)).toContain("older format");
    noGarbage(html);
  });
  it("optional evidence present: adaptation renders as text, not a chart that can crash", () => {
    const b = clone();
    b.adaptation = { learningCurve: [1, 2, 3], note: "x", n: 3 };
    const html = render(b);
    expect(text(html)).toContain("Local adaptation results");
    noGarbage(html);
  });
});
