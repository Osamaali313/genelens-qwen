import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import fixture from "./fixtures/prompt_parity.json";
import {
  PROMPT_VERSION, PROMPT_VERSIONS, PROMPT_VERSION_RAW, PROMPT_VERSION_SPACED, UnknownPromptVersionError,
  assertKnownPromptVersion, buildPrompt, formatSequence, isKnownPromptVersion
} from "../src/shared/prompt";
import { normalizeSequence } from "../src/shared/sequence";

// Read with fs + JSON.parse (not an import): the fixture contains a lone surrogate, which must reach the test untouched.
interface Case { name: string; note: string; sequence: string; prompts: { raw: string; spaced: string } }
const formats = JSON.parse(readFileSync(path.join(__dirname, "fixtures", "prompt_formats_parity.json"), "utf8")) as {
  versions: { raw: string; spaced: string }; cases: Case[];
};
const byName = (n: string) => formats.cases.find((c) => c.name === n)!;

describe("prompt parity with ml/genelens/prompts.py (original raw fixture)", () => {
  it("uses the same prompt version", () => {
    expect(PROMPT_VERSION).toBe(fixture.promptVersion);
  });
  it.each(fixture.cases)("matches the Python prompt byte-for-byte (%#)", (c) => {
    expect(buildPrompt(c.sequence)).toBe(c.prompt);
  });
  it("ends right before the answer token, with no trailing space", () => {
    expect(buildPrompt("ACGT").endsWith("Label:")).toBe(true);
    expect(buildPrompt("ACGT", PROMPT_VERSION_SPACED).endsWith("Label:")).toBe(true);
  });
});

describe("byte-for-byte parity with Python for BOTH versions (tests/fixtures/prompt_formats_parity.json)", () => {
  it("fixture names the same versions as the TypeScript registry", () => {
    expect(formats.versions.raw).toBe(PROMPT_VERSION_RAW);
    expect(formats.versions.spaced).toBe(PROMPT_VERSION_SPACED);
    expect([...PROMPT_VERSIONS].sort()).toEqual(Object.values(formats.versions).sort());
  });
  it("covers the required cases", () => {
    const names = formats.cases.map((c) => c.name);
    for (const n of ["normal_70", "n_containing_70", "lowercase_70", "one_bp", "random_2000", "template_placeholder"]) expect(names).toContain(n);
    expect(byName("random_2000").sequence).toHaveLength(2000);
    expect(byName("one_bp").sequence).toHaveLength(1);
  });
  it.each(formats.cases.map((c) => [c.name, c] as const))("raw: %s", (_n, c) => {
    expect(buildPrompt(c.sequence, formats.versions.raw)).toBe(c.prompts.raw);
    expect(buildPrompt(c.sequence)).toBe(c.prompts.raw); // the one-argument form is the raw prompt
  });
  it.each(formats.cases.map((c) => [c.name, c] as const))("spaced: %s", (_n, c) => {
    expect(buildPrompt(c.sequence, formats.versions.spaced)).toBe(c.prompts.spaced);
  });
  it("lowercase: builders do not uppercase; the app's normalizeSequence does, and then both versions match Python", () => {
    const lower = byName("lowercase_70");
    const upper = byName("uppercased_lowercase_70");
    expect(buildPrompt(lower.sequence, PROMPT_VERSION_SPACED)).toBe(lower.prompts.spaced);
    expect(lower.prompts.spaced).not.toBe(upper.prompts.spaced);
    const { sequence } = normalizeSequence(lower.sequence);
    expect(sequence).toBe(upper.sequence);
    expect(buildPrompt(sequence, PROMPT_VERSION_RAW)).toBe(upper.prompts.raw);
    expect(buildPrompt(sequence, PROMPT_VERSION_SPACED)).toBe(upper.prompts.spaced);
  });
  it("spaced writes exactly one base per token position: 70 bp -> 70 letters and 69 single spaces", () => {
    const c = byName("normal_70");
    const line = c.prompts.spaced.split("\n")[2]!;
    expect(line).toBe("Sequence: " + [...c.sequence].join(" "));
    expect(line.slice("Sequence: ".length).split(" ")).toEqual([...c.sequence]);
  });
  it("template-looking sequences are inserted verbatim (no placeholder re-expansion, no $ patterns)", () => {
    for (const n of ["template_placeholder", "template_braces", "js_replace_specials", "template_label_line"]) {
      const c = byName(n);
      expect(buildPrompt(c.sequence, PROMPT_VERSION_RAW)).toBe(c.prompts.raw);
      expect(buildPrompt(c.sequence, PROMPT_VERSION_SPACED)).toBe(c.prompts.spaced);
    }
    expect(byName("template_placeholder").prompts.raw).toContain("Sequence: {sequence}\nLabel:");
  });
});

describe("regression: the raw path is byte-identical to the implementation before the second format existed", () => {
  // Frozen copy of the pre-change implementation (git history of src/shared/prompt.ts).
  const LEGACY =
    "Task: classify a 70 bp human DNA sequence. 1 = core promoter, 0 = not a core promoter.\n" +
    "Research use only; not a medical diagnosis.\n" +
    "Sequence: {sequence}\n" +
    "Label:";
  const legacyBuildPrompt = (sequence: string) => LEGACY.replace("{sequence}", () => sequence);

  it("equals the legacy builder on every fixture sequence, for the one-argument and the explicit-raw call", () => {
    for (const c of [...formats.cases, ...fixture.cases]) {
      expect(buildPrompt(c.sequence)).toBe(legacyBuildPrompt(c.sequence));
      expect(buildPrompt(c.sequence, PROMPT_VERSION_RAW)).toBe(legacyBuildPrompt(c.sequence));
    }
  });
  it("equals the legacy builder on 500 random windows", () => {
    let seed = 99;
    const rnd = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
    for (let i = 0; i < 500; i++) {
      const s = Array.from({ length: 1 + Math.floor(rnd() * 100) }, () => "ACGTN"[Math.floor(rnd() * 5)]).join("");
      expect(buildPrompt(s)).toBe(legacyBuildPrompt(s));
    }
  });
  it("keeps the exported constants", () => {
    expect(PROMPT_VERSION).toBe("genelens-prompt-v2-raw");
    expect(PROMPT_VERSION_RAW).toBe(PROMPT_VERSION);
  });
});

describe("prompt version registry", () => {
  it("knows exactly raw and spaced", () => {
    expect([...PROMPT_VERSIONS]).toEqual([PROMPT_VERSION_RAW, PROMPT_VERSION_SPACED]);
    expect(PROMPT_VERSION_SPACED).toBe("genelens-prompt-v2-spaced");
    expect(isKnownPromptVersion(PROMPT_VERSION_RAW) && isKnownPromptVersion(PROMPT_VERSION_SPACED)).toBe(true);
  });
  it.each(["", "raw", "spaced", "genelens-prompt-v2", "genelens-prompt-v3-multitask", "GENELENS-PROMPT-V2-RAW", "toString", "__proto__", "constructor", " genelens-prompt-v2-raw", "unknown"])(
    "rejects %j loudly", (bad) => {
      expect(isKnownPromptVersion(bad)).toBe(false);
      expect(() => assertKnownPromptVersion(bad)).toThrow(UnknownPromptVersionError);
      expect(() => buildPrompt("ACGT", bad)).toThrow(/unknown prompt version/);
      expect(() => formatSequence("ACGT", bad)).toThrow(UnknownPromptVersionError);
    });
  it("an explicit undefined/null/non-string version throws: it never silently becomes raw", () => {
    expect(() => buildPrompt("ACGT", undefined)).toThrow(UnknownPromptVersionError);
    expect(() => buildPrompt("ACGT", null as unknown as string)).toThrow(UnknownPromptVersionError);
    expect(() => buildPrompt("ACGT", 2 as unknown as string)).toThrow(UnknownPromptVersionError);
  });
  it("the error names what is known", () => {
    expect(() => buildPrompt("A", "v9")).toThrow(/genelens-prompt-v2-raw, genelens-prompt-v2-spaced/);
  });
});
