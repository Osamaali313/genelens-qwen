export const PROMPT_VERSION_RAW: "genelens-prompt-v2-raw";
export const PROMPT_VERSION_SPACED: "genelens-prompt-v2-spaced";
export const PROMPT_FLAGS: { raw: string; spaced: string };
export const PROMPT_VERSIONS: string[];
export function assertKnownPromptVersion(v: unknown): string;
export function promptVersionFromFlag(flag: string | undefined): string;
export function buildPrompt(sequence: string, ...version: [version?: string]): string;
