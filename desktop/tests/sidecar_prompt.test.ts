import { EventEmitter } from "node:events";
import { mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import { AdaptService } from "../src/main/adapt";
import { LABEL_IDS, Sidecar } from "../src/main/sidecar";
import { PROMPT_VERSION_RAW, PROMPT_VERSION_SPACED, buildPrompt } from "../src/shared/prompt";

/** A fake llama-server: spawn returns an inert process, fetch answers /health and records every /completion body. */
function harness(opts: { binary?: boolean } = {}) {
  const bodies: Record<string, unknown>[] = [];
  const spawned: string[][] = [];
  class FakeProc extends EventEmitter {
    stdout = new EventEmitter();
    stderr = new EventEmitter();
    exitCode: number | null = null;
    kill() { this.exitCode = 0; return true; }
  }
  const spawnImpl = vi.fn((_bin: string, args: readonly string[]) => { spawned.push([...args]); return new FakeProc(); });
  const fetchImpl = vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
    const u = String(url);
    if (u.endsWith("/health")) return new Response("ok", { status: 200 });
    bodies.push(JSON.parse(String(init?.body)));
    return new Response(JSON.stringify({ completion_probabilities: [{ top_probs: [{ id: LABEL_IDS.zero, prob: 0.3 }, { id: LABEL_IDS.one, prob: 0.7 }] }] }), { status: 200 });
  });
  const sc = new Sidecar("/fake/resources", {
    fetchImpl: fetchImpl as unknown as typeof fetch, spawnImpl: spawnImpl as unknown as typeof import("node:child_process").spawn,
    binaryExists: () => opts.binary ?? true
  });
  return { sc, bodies, spawnImpl, spawned };
}

const WINDOW = "GGCGCGCCCGGCCCGGCGCCCTATAAAAGGCGCGGGCCGGCGCGGGCCCGCGCGGGGCCCGGGCGCGCGC";

describe("Sidecar builds the prompt of the model that is loaded", () => {
  it("raw model: the request carries the raw prompt, with the unchanged scoring parameters", async () => {
    const { sc, bodies } = harness();
    expect((await sc.start("m1.gguf", "m1", PROMPT_VERSION_RAW)).state).toBe("ready");
    expect(sc.getPromptVersion()).toBe(PROMPT_VERSION_RAW);
    const r = await sc.score(WINDOW);
    expect(r.p1).toBeCloseTo(0.7, 12);
    expect(r.label).toBe(1);
    expect(bodies).toHaveLength(1);
    expect(bodies[0]).toEqual({
      prompt: buildPrompt(WINDOW), n_predict: 1, cache_prompt: false, temperature: 1.0, samplers: ["temperature"],
      logit_bias: [[15, 100], [16, 100]], n_probs: 2, post_sampling_probs: true
    });
    expect(bodies[0]!["prompt"]).toContain(`Sequence: ${WINDOW}\nLabel:`);
    await sc.stop();
  });

  it("spaced model: the request carries the spaced prompt (one base per token), everything else identical", async () => {
    const { sc, bodies } = harness();
    expect((await sc.start("m2.gguf", "m2", PROMPT_VERSION_SPACED)).state).toBe("ready");
    expect(sc.getPromptVersion()).toBe(PROMPT_VERSION_SPACED);
    await sc.score(WINDOW);
    expect(bodies[0]!["prompt"]).toBe(buildPrompt(WINDOW, PROMPT_VERSION_SPACED));
    expect(bodies[0]!["prompt"]).toContain(`Sequence: ${[...WINDOW].join(" ")}\nLabel:`);
    expect(bodies[0]!["prompt"]).not.toContain(WINDOW);
    expect({ ...bodies[0], prompt: 0 }).toEqual({ prompt: 0, n_predict: 1, cache_prompt: false, temperature: 1.0, samplers: ["temperature"], logit_bias: [[15, 100], [16, 100]], n_probs: 2, post_sampling_probs: true });
    await sc.stop();
  });

  it("switching models switches the prompt; the 2,000 bp maximum is built per version", async () => {
    const { sc, bodies } = harness();
    await sc.start("a.gguf", "a", PROMPT_VERSION_SPACED);
    await sc.score("ACGT");
    await sc.start("b.gguf", "b", PROMPT_VERSION_RAW);
    await sc.score("ACGT");
    expect(sc.getPromptVersion()).toBe(PROMPT_VERSION_RAW);
    await sc.start("a.gguf", "a", PROMPT_VERSION_SPACED);
    const long = "ACGT".repeat(500);
    await sc.score(long);
    expect(bodies.map((b) => b["prompt"])).toEqual([
      buildPrompt("ACGT", PROMPT_VERSION_SPACED), buildPrompt("ACGT", PROMPT_VERSION_RAW), buildPrompt(long, PROMPT_VERSION_SPACED)
    ]);
    await sc.stop();
  });

  it("no prompt is built while no model is ready, and a stopped engine forgets the version", async () => {
    const { sc, bodies } = harness();
    await expect(sc.score("ACGT")).rejects.toThrow("engine is not ready");
    await sc.start("a.gguf", "a", PROMPT_VERSION_SPACED);
    await sc.stop();
    expect(sc.getPromptVersion()).toBeNull();
    await expect(sc.score("ACGT")).rejects.toThrow("engine is not ready");
    expect(bodies).toHaveLength(0);
  });
});

describe("Sidecar refuses a model whose prompt version is unknown", () => {
  it.each([
    ["unknown", /unknown prompt version: import the manifest next to the file/],
    ["", /unknown prompt version: import the manifest next to the file/],
    ["genelens-prompt-v9-future", /unsupported prompt version "genelens-prompt-v9-future".*genelens-prompt-v2-raw, genelens-prompt-v2-spaced/],
    ["raw", /unsupported prompt version "raw"/],
    [undefined, /unknown prompt version/]
  ])("start(..., %j) -> error status, no process spawned, scoring impossible", async (version, msg) => {
    const { sc, spawnImpl, bodies } = harness();
    const st = await sc.start("x.gguf", "x", version as unknown as string);
    expect(st.state).toBe("error");
    expect(st.modelId).toBe("x");
    expect(st.detail).toMatch(msg);
    expect(spawnImpl).not.toHaveBeenCalled();
    expect(sc.getPromptVersion()).toBeNull();
    await expect(sc.score("ACGT")).rejects.toThrow("engine is not ready");
    expect(bodies).toHaveLength(0);
  });

  it("a failed start after a good one leaves no stale prompt version behind", async () => {
    const { sc } = harness();
    await sc.start("a.gguf", "a", PROMPT_VERSION_SPACED);
    expect((await sc.start("b.gguf", "b", "unknown")).state).toBe("error");
    expect(sc.getPromptVersion()).toBeNull();
    await expect(sc.score("ACGT")).rejects.toThrow("engine is not ready");
  });

  it("a missing inference binary is still reported as such", async () => {
    const { sc } = harness({ binary: false });
    const st = await sc.start("a.gguf", "a", PROMPT_VERSION_RAW);
    expect(st.state).toBe("error");
    expect(st.detail).toMatch(/inference binary missing/);
  });
});

describe("the learning loop uses the engine's score path and never builds a prompt itself", () => {
  const srcMain = path.resolve(__dirname, "..", "src", "main");
  it("static guard: no src/main/adapt*.ts and nothing under src/shared/adapt imports or calls the prompt builder", () => {
    const files = [
      ...readdirSync(srcMain).filter((f) => /^adapt.*\.ts$/.test(f)).map((f) => path.join(srcMain, f)),
      ...readdirSync(path.resolve(__dirname, "..", "src", "shared", "adapt")).map((f) => path.join(srcMain, "..", "shared", "adapt", f))
    ];
    expect(files.length).toBeGreaterThan(3);
    for (const f of files) {
      // comments and the typed, unused PromptStrategy seam (an interface member declaration, not a call) are not code paths
      const text = readFileSync(f, "utf8").replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, "").replace(/^\s*buildPrompt\([^)]*\):\s*string;\s*$/gm, "");
      expect(text, f).not.toMatch(/shared\/prompt|\bbuildPrompt\s*\(|PROMPT_VERSION_SPACED|formatSequence/);
    }
  });

  for (const version of [PROMPT_VERSION_RAW, PROMPT_VERSION_SPACED]) {
    it(`AdaptService.importLabels through the real Sidecar.score sends ${version} prompts`, async () => {
      const { sc, bodies } = harness();
      await sc.start("m.gguf", "m", version);
      const dir = mkdtempSync(path.join(os.tmpdir(), "genelens-adapt-sc-"));
      try {
        const svc = new AdaptService({
          root: path.join(dir, "profiles"), scorer: sc, engineReady: () => sc.getStatus().state === "ready",
          getModel: () => ({ sha256: "e".repeat(64), promptVersion: sc.getPromptVersion() ?? "none" }), emit: () => undefined
        });
        let seed = 5; const rnd = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
        const rows = Array.from({ length: 12 }, (_, i) => ({ sequence: Array.from({ length: 70 }, () => "ACGT"[Math.floor(rnd() * 4)]).join(""), label: i % 2 }));
        const ds = svc.loadData("sequence,label\n" + rows.map((r) => `${r.sequence},${r.label}`).join("\n"), "t");
        const res = await svc.importLabels("job", ds.datasetId, 100);
        expect(res).toMatchObject({ scored: 12, failed: 0 });
        expect(bodies).toHaveLength(12);
        expect(new Set(bodies.map((b) => b["prompt"]))).toEqual(new Set(rows.map((r) => buildPrompt(r.sequence, version))));
      } finally {
        rmSync(dir, { recursive: true, force: true });
        await sc.stop();
      }
    });
  }
});

describe("the engine flags are unchanged (-c 8192 -np 2 -cram 0)", () => {
  it("starts llama-server with the documented context settings for either version", async () => {
    for (const v of [PROMPT_VERSION_RAW, PROMPT_VERSION_SPACED]) {
      const { sc, spawned } = harness();
      await sc.start("m.gguf", "m", v);
      const a = spawned[0]!;
      const at = (k: string) => a[a.indexOf(k) + 1];
      expect([at("-c"), at("-np"), at("-cram"), at("--host")]).toEqual(["8192", "2", "0", "127.0.0.1"]);
      await sc.stop();
    }
  });
});
