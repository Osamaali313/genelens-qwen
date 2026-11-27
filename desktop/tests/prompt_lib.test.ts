import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import * as lib from "../scripts/lib/prompt.mjs";
import { PROMPT_VERSIONS, PROMPT_VERSION_RAW, PROMPT_VERSION_SPACED, buildPrompt } from "../src/shared/prompt";

// scripts/lib/prompt.mjs is what eval-engine, stress-engine and robustness-model send to the engine: it must be
// byte-identical to Python (fixture) and to src/shared/prompt.ts (what the app sends).
interface Case { name: string; sequence: string; prompts: { raw: string; spaced: string } }
const formats = JSON.parse(readFileSync(path.join(__dirname, "fixtures", "prompt_formats_parity.json"), "utf8")) as { cases: Case[] };

describe("scripts/lib/prompt.mjs", () => {
  it("has the same versions as the app registry", () => {
    expect(lib.PROMPT_VERSION_RAW).toBe(PROMPT_VERSION_RAW);
    expect(lib.PROMPT_VERSION_SPACED).toBe(PROMPT_VERSION_SPACED);
    expect([...lib.PROMPT_VERSIONS]).toEqual([...PROMPT_VERSIONS]);
  });
  it.each(formats.cases.map((c) => [c.name, c] as const))("matches Python byte-for-byte for both versions: %s", (_n, c) => {
    expect(lib.buildPrompt(c.sequence)).toBe(c.prompts.raw);
    expect(lib.buildPrompt(c.sequence, lib.PROMPT_VERSION_RAW)).toBe(c.prompts.raw);
    expect(lib.buildPrompt(c.sequence, lib.PROMPT_VERSION_SPACED)).toBe(c.prompts.spaced);
    // and the same string the app sends
    expect(lib.buildPrompt(c.sequence, lib.PROMPT_VERSION_SPACED)).toBe(buildPrompt(c.sequence, PROMPT_VERSION_SPACED));
  });
  it("--prompt flag values map to versions; anything else (or a missing value) is an error", () => {
    expect(lib.promptVersionFromFlag("raw")).toBe(PROMPT_VERSION_RAW);
    expect(lib.promptVersionFromFlag("spaced")).toBe(PROMPT_VERSION_SPACED);
    for (const bad of ["", "Spaced", "kmer", "genelens-prompt-v2-raw", undefined]) expect(() => lib.promptVersionFromFlag(bad as string)).toThrow(/--prompt must be one of/);
  });
  it("rejects unknown versions loudly, including an explicit undefined", () => {
    expect(() => lib.buildPrompt("ACGT", "nope")).toThrow(/unknown prompt version/);
    expect(() => lib.buildPrompt("ACGT", undefined)).toThrow(/unknown prompt version/);
    expect(() => lib.assertKnownPromptVersion("toString")).toThrow(/unknown prompt version/);
  });
});
