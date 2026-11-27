/**
 * Static-render checks of the Learning-loop view and its embeddable components (server-side render: no DOM, no
 * window.genelens, so effects do not run). They assert what the user must see (privacy banner, honest wording,
 * before/after table, neighbours) and what must never be claimed (weight fine-tuning).
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ActiveProfileBadgeView, Adapt, AdaptedScoreNote, FeedbackControls, ResultCard, ReliabilityDiagram } from "../src/renderer/views/Adapt";
import type { AdaptRunResult, AdaptState } from "../src/shared/ipc";
import { optimize, type OptimizeRow } from "../src/shared/adapt/optimizer";
import { makeRng } from "../src/shared/adapt/rng";

const ready = { state: "ready", modelId: "x", detail: "model loaded" } as const;
const state = (over: Partial<AdaptState> = {}): AdaptState => ({
  modelSha16: "0123456789abcdef", profiles: [], activeId: null, active: null,
  memory: { count: 0, pos: 0, neg: 0, sinceLastOptimize: 0, bytes: 0 }, settings: { autoOptimizeEvery: 0 }, busy: null, ...over
});

function realRun(adopt: boolean): AdaptRunResult {
  const rng = makeRng(adopt ? 1 : 2);
  const rows: OptimizeRow[] = [];
  for (let i = 0; i < 200; i++) {
    let s = ""; for (let j = 0; j < 70; j++) s += "ACGT"[Math.floor(rng() * 4)];
    const y = (rng() < 0.5 ? 1 : 0) as 0 | 1;
    rows.push({ sequence: s, y, z: adopt ? 12 * ((y ? 0.8 : -0.8) + (rng() - 0.5) * 2.5) : (rng() - 0.5) * 0.4 });
  }
  const r = optimize(rows, { featureSpec: { kmax: 2, rcPool: false }, guard: { minMccGain: 0.01, minLogLossGain: 0.01, minEceGain: 0.01, mccTolerance: 0.01, bootstrapReps: 200 } });
  const { params: _p, ...report } = r;
  void _p;
  return { jobId: "j", adopted: !!r.guard?.adopt, profile: null, report, message: r.guard?.verdict ?? "" };
}

describe("Learning loop view", () => {
  const html = renderToStaticMarkup(<Adapt status={ready} />);
  it("shows the privacy banner, the honest name for what it does, and the limits", () => {
    expect(html).toContain("Your data never leaves this computer");
    expect(html).toContain("Local adaptation (calibration + learned head on your data)");
    expect(html).toContain("never changed");
    expect(html).toContain("Research use only");
    expect(html).toContain("No improvement found, keeping the base model");
    expect(html).toContain("docs/LOCAL_ADAPTATION.md");
  });
  it("never claims to fine-tune the model weights", () => {
    expect(html.toLowerCase()).not.toMatch(/fine-tun(e|ing) the model/);
    expect(html.toLowerCase()).not.toMatch(/retrain(s|ing)? the model/);
  });
  it("has the data-entry flow (paste, open file) and the memory / profile sections", () => {
    for (const t of ["Paste labelled sequences", "Open file", "Add labelled examples", "Memory and optimizer", "Profiles", "Decision log", "Import profile", "Reset everything", "Wipe memory"]) expect(html).toContain(t);
  });
});

describe("Result card", () => {
  it("adopted: before/after table with CIs for every metric, reliability diagram, verdict", () => {
    const run = realRun(true);
    expect(run.adopted).toBe(true);
    const html = renderToStaticMarkup(<ResultCard run={run} />);
    for (const m of ["MCC", "Accuracy", "AUROC", "Calibration error (ECE)", "Brier score", "Log-loss"]) expect(html).toContain(m);
    expect(html).toContain("[95% CI]");
    expect(html).toContain("Reliability diagram");
    expect(html).toContain("chosen without looking at the held-out rows");
    expect(html).toContain("Adopted");
  });
  it("rejected: says so in plain words and changes nothing", () => {
    const run = realRun(false);
    expect(run.adopted).toBe(false);
    const html = renderToStaticMarkup(<ResultCard run={run} />);
    expect(html).toContain("No improvement found, keeping the base model");
    expect(html).toContain("nothing was changed");
  });
  it("refused (too little data) shows the reason", () => {
    const r = optimize([], {});
    const { params: _p, ...report } = r;
    void _p;
    const html = renderToStaticMarkup(<ResultCard run={{ jobId: "j", adopted: false, profile: null, report, message: "" }} />);
    expect(html).toContain("Need at least 40 labelled examples");
  });
  it("reliability diagram renders only non-empty bins", () => {
    const bins = [{ lo: 0, hi: 0.1, count: 0, meanP: 0, meanY: 0 }, { lo: 0.9, hi: 1, count: 20, meanP: 0.95, meanY: 0.7 }];
    expect(renderToStaticMarkup(<ReliabilityDiagram before={bins} after={bins} />).match(/<circle/g)).toHaveLength(2);
  });
});

describe("embeddable components", () => {
  it("badge: hidden without an active profile; shows strategy and example count when active", () => {
    expect(renderToStaticMarkup(<ActiveProfileBadgeView state={state()} />)).toBe("");
    expect(renderToStaticMarkup(<ActiveProfileBadgeView state={null} />)).toBe("");
    const html = renderToStaticMarkup(<ActiveProfileBadgeView state={state({ active: { id: "p-1", name: "mine", strategy: "head-C0.03", family: "head+knn", learnedFrom: 240 } })} />);
    expect(html).toContain("learned head + retrieval memory");
    expect(html).toContain("240 examples");
  });
  it("AdaptedScoreNote: raw and adapted side by side, plus the closest labelled examples", () => {
    const html = renderToStaticMarkup(<AdaptedScoreNote result={{ p1: 0.83, label: 1, adapted: { p: 0.41, label: 0, profileId: "p", profileName: "mine", strategy: "head+knn-C0.03", neighbours: [{ sequence: "ACGT".repeat(10), label: 0, similarity: 0.62 }] } }} />);
    expect(html).toContain("p1 = 0.830");
    expect(html).toContain("p = 0.410");
    expect(html).toContain("Closest labelled examples you gave me");
    expect(html).toContain("62% similar");
  });
  it("AdaptedScoreNote renders nothing for an unadapted result", () => {
    expect(renderToStaticMarkup(<AdaptedScoreNote result={{ p1: 0.5, label: 0 }} />)).toBe("");
  });
  it("FeedbackControls: correct / wrong / explicit label buttons", () => {
    const html = renderToStaticMarkup(<FeedbackControls sequenceHash={"a".repeat(64)} rawZ={1.2} onSubmit={() => undefined} />);
    for (const t of ["Correct", "Wrong", "true label"]) expect(html).toContain(t);
  });
});

describe("slot contract with App/Analyze", () => {
  it("learningLoopSlots has the three Analyze slots and a header badge, each tolerant of unscored items", async () => {
    const { learningLoopSlots } = await import("../src/renderer/views/Adapt");
    const item = { id: "1", name: "x", sequence: "ACGT", createdAt: 0 };
    expect(learningLoopSlots.analyze.feedbackSlot(item)).toBeNull();
    expect(learningLoopSlots.analyze.examplesSlot(item)).toBeNull();
    expect(learningLoopSlots.analyze.adaptedScoreSlot(item)).toBeNull();
    const scored = { ...item, result: { p1: 0.7, label: 1 as const, ms: 5, sequenceHash: "b".repeat(64), z: 0.85 } };
    expect(renderToStaticMarkup(<>{learningLoopSlots.analyze.feedbackSlot(scored)}</>)).toContain("Was this right?");
    expect(learningLoopSlots.headerBadge).toBeTruthy();
  });
});
