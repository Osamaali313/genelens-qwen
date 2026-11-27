import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { z } from "zod";
import { PROMPT_VERSIONS, PROMPT_VERSION_RAW, isKnownPromptVersion, type PromptVersion } from "../shared/prompt";

/**
 * Which prompt format does a GGUF need? A model is only accurate with the format it was trained with, and a wrong
 * format fails silently, so the app never guesses. The answer comes from, in order:
 *
 *   1. `<name>.manifest.json` next to `<name>.gguf`  (SidecarManifest below; written by whoever exported the model)
 *   2. a shared `gguf_manifest.json` in the same folder that lists this file's SHA-256 AND declares `promptVersion`
 *   3. ONLY the GGUFs of the already-shipped run1 model (SHA-256 in RUN1_SHA256): the raw prompt
 *   4. otherwise: refuse (UNKNOWN_PROMPT_MESSAGE)
 */
export const UNKNOWN_PROMPT_MESSAGE = "unknown prompt version: import the manifest next to the file";

/**
 * SHA-256 of every shipped run1 GGUF (raw prompt), copied from models/gguf/gguf_manifest.json (a test pins them to that
 * file). The packaged app cannot read that file, so the table lives here.
 */
export const RUN1_SHA256: Readonly<Record<string, string>> = {
  F16: "c4f7a10227e2fa6dc2bc418fdf88b789b796e45d58fc8c1a27adadf2e9f2e1f1",
  Q8_0: "47c34e904a6cdb299cbef6d6e40669e152af954c0f6e618331b086b40ab75df8",
  Q6_K: "463dd2df2b0ff70a33263d9de7de4158952af6649fc27de1b8cfc3c20805859b",
  Q5_K_M: "f0ce6b8f280f54d4ae459fbafd368db0ebdb8f3a0ddf0584831c001e3dca0f48",
  Q4_K_M: "dc38d88d00639a98d56827bc348d37bccf833b91e24a595b32b7153a4f443b23"
};
const RUN1_LIST: readonly string[] = Object.values(RUN1_SHA256);
export const isKnownRun1Sha = (sha256: string, known: readonly string[] = RUN1_LIST): boolean => known.includes(sha256.toLowerCase());

const hex64 = z.string().regex(/^[0-9a-fA-F]{64}$/, "must be 64 hex characters").transform((s) => s.toLowerCase());

/** `<name>.manifest.json`. Extra fields are ignored; every field below is required. */
export const SidecarManifest = z.object({
  /** One of the registry versions (src/shared/prompt.ts); validated separately so the error can say what is known. */
  promptVersion: z.string().min(1).max(80),
  quant: z.string().min(1).max(32),
  baseModel: z.string().min(1).max(200),
  /** SHA-256 of the .gguf this manifest describes; must equal the hash of the file being imported. */
  sha256: hex64,
  /** ISO-8601, e.g. 2026-11-27T10:15:00Z or 2026-11-27T10:15:00+00:00 (Python datetime.isoformat(); a missing offset is tolerated). */
  createdAt: z.iso.datetime({ offset: true, local: true })
});
export type SidecarManifest = z.infer<typeof SidecarManifest>;

export type PromptResolution =
  | { ok: true; promptVersion: PromptVersion; source: "manifest" | "shared-manifest" | "known-run1-sha"; quant?: string; baseModel?: string }
  | { ok: false; message: string };

export const sidecarManifestPath = (ggufPath: string): string =>
  path.join(path.dirname(ggufPath), `${path.basename(ggufPath).replace(/\.gguf$/i, "")}.manifest.json`);

const fail = (message: string): PromptResolution => ({ ok: false, message });

function readJson(p: string): { ok: true; value: unknown } | { ok: false; error: string } {
  try {
    return { ok: true, value: JSON.parse(readFileSync(p, "utf8")) };
  } catch (e) {
    return { ok: false, error: (e as Error).message };
  }
}

function versionOrRefusal(v: string, from: string): PromptResolution | PromptVersion {
  return isKnownPromptVersion(v)
    ? v
    : fail(`${from} declares prompt version ${JSON.stringify(v)}, which this build does not support (known: ${PROMPT_VERSIONS.join(", ")}). Update GeneLens or use a matching model.`);
}

/**
 * Decide the prompt version for the GGUF at `ggufPath` whose SHA-256 (already computed by the caller) is `sha256`.
 * Reads only small JSON files next to the model; never hashes, never touches the network.
 * `knownRun1` is a test seam (default: the real run1 hashes).
 */
export function resolvePromptVersion(ggufPath: string, sha256: string, knownRun1: readonly string[] = RUN1_LIST): PromptResolution {
  const sha = sha256.toLowerCase();
  const name = path.basename(ggufPath);
  const run1 = isKnownRun1Sha(sha, knownRun1);

  // 1. sidecar manifest. If it exists it must be valid: a broken manifest is never papered over by a guess.
  const side = sidecarManifestPath(ggufPath);
  if (existsSync(side)) {
    const j = readJson(side);
    if (!j.ok) return fail(`${path.basename(side)} is not valid JSON (${j.error})`);
    const m = SidecarManifest.safeParse(j.value);
    if (!m.success) {
      const why = m.error.issues.map((i) => `${i.path.join(".") || "(root)"}: ${i.message}`).join("; ");
      return fail(`${path.basename(side)} is invalid: ${why}`);
    }
    if (m.data.sha256 !== sha) return fail(`${path.basename(side)} describes a different file (its sha256 ${m.data.sha256.slice(0, 12)}... is not ${name}'s ${sha.slice(0, 12)}...)`);
    const v = versionOrRefusal(m.data.promptVersion, path.basename(side));
    if (typeof v !== "string") return v;
    if (run1 && v !== PROMPT_VERSION_RAW) return fail(`${path.basename(side)} says ${v}, but ${name} is the shipped run1 model, which needs ${PROMPT_VERSION_RAW}`);
    return { ok: true, promptVersion: v, source: "manifest", quant: m.data.quant, baseModel: m.data.baseModel };
  }

  // 2. shared export manifest (convert_quantize.py: { files: { <QUANT>: { path, bytes, sha256 } } }) that also names the prompt.
  const shared = path.join(path.dirname(ggufPath), "gguf_manifest.json");
  if (existsSync(shared)) {
    const j = readJson(shared);
    if (j.ok && j.value && typeof j.value === "object") {
      const doc = j.value as { files?: Record<string, { sha256?: unknown; promptVersion?: unknown; prompt_version?: unknown }>; promptVersion?: unknown; prompt_version?: unknown };
      const hit = Object.entries(doc.files ?? {}).find(([, f]) => typeof f?.sha256 === "string" && f.sha256.toLowerCase() === sha);
      if (hit) {
        const [quant, f] = hit;
        const declared = [f.promptVersion, f.prompt_version, doc.promptVersion, doc.prompt_version].find((x) => typeof x === "string") as string | undefined;
        if (declared) {
          const v = versionOrRefusal(declared, "gguf_manifest.json");
          if (typeof v !== "string") return v;
          if (run1 && v !== PROMPT_VERSION_RAW) return fail(`gguf_manifest.json says ${v}, but ${name} is the shipped run1 model, which needs ${PROMPT_VERSION_RAW}`);
          return { ok: true, promptVersion: v, source: "shared-manifest", quant };
        }
        // lists the file but is silent about the prompt (the current export format): not evidence; fall through.
      }
    }
  }

  // 3. the already-shipped run1 model, and only that, is known to need the raw prompt.
  if (run1) return { ok: true, promptVersion: PROMPT_VERSION_RAW, source: "known-run1-sha" };

  // 4. never guess.
  return fail(UNKNOWN_PROMPT_MESSAGE);
}
