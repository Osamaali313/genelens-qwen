/**
 * MUST stay byte-identical to ml/genelens/prompts.py. A model is only accurate with the prompt format it was
 * trained with; one wrong character does not raise an error, it silently lowers accuracy. Two formats exist:
 *
 *   genelens-prompt-v2-raw     the DNA as one string               (shipped run1 model)
 *   genelens-prompt-v2-spaced  one token per base, "A C G T ..."   (v2-spaced model, ml/training/seqformat.py)
 *
 * Cross-language parity tests (tests/prompt.test.ts + tests/fixtures/prompt_formats_parity.json, generated from the
 * Python module by scripts/gen_prompt_fixture.py) fail if either version drifts. desktop/scripts/lib/prompt.mjs is the
 * same logic for the Node tools and is parity-tested against the same fixture.
 */
export const PROMPT_VERSION_RAW = "genelens-prompt-v2-raw";
export const PROMPT_VERSION_SPACED = "genelens-prompt-v2-spaced";
/** The raw prompt: default of every pre-existing caller. */
export const PROMPT_VERSION = PROMPT_VERSION_RAW;

const TEMPLATE =
  "Task: classify a 70 bp human DNA sequence. 1 = core promoter, 0 = not a core promoter.\n" +
  "Research use only; not a medical diagnosis.\n" +
  "Sequence: {sequence}\n" +
  "Label:";

/** The sequence field exactly as the model of that version was trained and scored with. */
const FORMATTERS = {
  [PROMPT_VERSION_RAW]: (s: string) => s,
  // Python " ".join(seq) iterates code points; Array.from does too (a spread/for-of over a string is by code point).
  [PROMPT_VERSION_SPACED]: (s: string) => Array.from(s).join(" ")
} as const satisfies Record<string, (s: string) => string>;

export type PromptVersion = keyof typeof FORMATTERS;

/** Registry of every prompt version this build knows. Adding a version means: Python builder + fixture + an entry here. */
export const PROMPT_VERSIONS = Object.keys(FORMATTERS) as readonly PromptVersion[];

export class UnknownPromptVersionError extends Error {
  constructor(readonly version: unknown) {
    super(`unknown prompt version ${JSON.stringify(version)}; this build knows: ${PROMPT_VERSIONS.join(", ")}`);
    this.name = "UnknownPromptVersionError";
  }
}

export function isKnownPromptVersion(v: unknown): v is PromptVersion {
  return typeof v === "string" && Object.prototype.hasOwnProperty.call(FORMATTERS, v);
}

/** Returns the version or throws: never guesses, never falls back. */
export function assertKnownPromptVersion(v: unknown): PromptVersion {
  if (!isKnownPromptVersion(v)) throw new UnknownPromptVersionError(v);
  return v;
}

export function formatSequence(sequence: string, version: string): string {
  return FORMATTERS[assertKnownPromptVersion(version)](sequence);
}

/**
 * Full prompt text; the next token is the answer ("0" or "1"), no leading space.
 * `buildPrompt(seq)` (one argument) is the raw prompt, exactly as before. If a version IS passed it must be known:
 * an explicit `undefined`/`null`/unknown value throws instead of silently becoming raw.
 */
export function buildPrompt(sequence: string, ...version: [version?: string]): string {
  const v = version.length === 0 ? PROMPT_VERSION_RAW : assertKnownPromptVersion(version[0]);
  return TEMPLATE.replace("{sequence}", () => FORMATTERS[v](sequence));
}
