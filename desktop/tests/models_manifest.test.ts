import { createHash, randomBytes } from "node:crypto";
import { spawnSync } from "node:child_process";
import { existsSync, linkSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { RUN1_SHA256, SidecarManifest, UNKNOWN_PROMPT_MESSAGE, resolvePromptVersion, sidecarManifestPath } from "../src/main/model-manifest";
import { ModelStore, UNKNOWN_PROMPT_VERSION } from "../src/main/models";
import { PROMPT_VERSION_RAW, PROMPT_VERSION_SPACED } from "../src/shared/prompt";

const dirs: string[] = [];
const tmp = () => { const d = mkdtempSync(path.join(os.tmpdir(), "gl-models-")); dirs.push(d); return d; };
afterEach(() => { for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true }); });

const sha256 = (b: Buffer) => createHash("sha256").update(b).digest("hex");
/** A tiny file that passes the importer's GGUF magic check. */
const fakeGguf = (dir: string, name: string, seed = randomBytes(64)) => {
  const buf = Buffer.concat([Buffer.from("GGUF"), seed]);
  const p = path.join(dir, name);
  writeFileSync(p, buf);
  return { path: p, sha: sha256(buf), buf };
};
const manifestFor = (sha: string, over: Record<string, unknown> = {}) => ({
  promptVersion: PROMPT_VERSION_SPACED, quant: "Q5_K_M", baseModel: "Qwen3-4B-Base (v2-spaced, LoRA merged)", sha256: sha,
  createdAt: "2026-11-27T10:15:00Z", ...over
});
const writeManifest = (gguf: string, doc: unknown) => writeFileSync(sidecarManifestPath(gguf), typeof doc === "string" ? doc : JSON.stringify(doc, null, 2));

describe("SidecarManifest (zod)", () => {
  const ok = manifestFor("a".repeat(64));
  it("accepts the documented shape and ignores extra fields", () => {
    const r = SidecarManifest.safeParse({ ...ok, llamaCppCommit: "abc" });
    expect(r.success).toBe(true);
    if (r.success) expect(Object.keys(r.data).sort()).toEqual(["baseModel", "createdAt", "promptVersion", "quant", "sha256"]);
  });
  it("lower-cases the sha256", () => {
    const r = SidecarManifest.parse({ ...ok, sha256: "AB".repeat(32) });
    expect(r.sha256).toBe("ab".repeat(32));
  });
  it.each(["2026-11-27T10:15:00Z", "2026-11-27T10:15:00+00:00", "2026-11-27T10:15:00.123456+00:00", "2026-11-27T10:15:00"])("accepts createdAt %s", (d) => {
    expect(SidecarManifest.safeParse({ ...ok, createdAt: d }).success).toBe(true);
  });
  it.each([
    ["promptVersion missing", { promptVersion: undefined }],
    ["promptVersion empty", { promptVersion: "" }],
    ["quant missing", { quant: undefined }],
    ["baseModel missing", { baseModel: undefined }],
    ["sha256 too short", { sha256: "abc" }],
    ["sha256 not hex", { sha256: "z".repeat(64) }],
    ["createdAt not a date", { createdAt: "yesterday" }],
    ["createdAt missing", { createdAt: undefined }],
    ["promptVersion not a string", { promptVersion: 2 }]
  ])("rejects: %s", (_n, over) => {
    expect(SidecarManifest.safeParse({ ...ok, ...over }).success).toBe(false);
  });
});

describe("RUN1_SHA256 is the shipped run1 GGUF set", () => {
  const shipped = path.resolve(__dirname, "..", "..", "models", "gguf", "gguf_manifest.json");
  it.skipIf(!existsSync(shipped))("equals models/gguf/gguf_manifest.json", () => {
    const files = JSON.parse(readFileSync(shipped, "utf8")).files as Record<string, { sha256: string }>;
    expect(Object.fromEntries(Object.entries(files).map(([k, v]) => [k, v.sha256]))).toEqual(RUN1_SHA256);
  });
  it("the shipped Q5_K_M is among them", () => {
    expect(RUN1_SHA256["Q5_K_M"]).toBe("f0ce6b8f280f54d4ae459fbafd368db0ebdb8f3a0ddf0584831c001e3dca0f48");
  });
});

describe("resolvePromptVersion", () => {
  it("reads the version from the sidecar manifest next to the file", () => {
    const d = tmp();
    const g = fakeGguf(d, "v2-Q5_K_M.gguf");
    writeManifest(g.path, manifestFor(g.sha));
    expect(resolvePromptVersion(g.path, g.sha)).toMatchObject({ ok: true, promptVersion: PROMPT_VERSION_SPACED, source: "manifest", quant: "Q5_K_M" });
    writeManifest(g.path, manifestFor(g.sha, { promptVersion: PROMPT_VERSION_RAW }));
    expect(resolvePromptVersion(g.path, g.sha)).toMatchObject({ ok: true, promptVersion: PROMPT_VERSION_RAW, source: "manifest" });
  });
  it("accepts the sha256 in upper case", () => {
    const d = tmp();
    const g = fakeGguf(d, "m.gguf");
    writeManifest(g.path, manifestFor(g.sha.toUpperCase()));
    expect(resolvePromptVersion(g.path, g.sha).ok).toBe(true);
  });
  it("refuses a manifest that describes another file", () => {
    const d = tmp();
    const g = fakeGguf(d, "m.gguf");
    writeManifest(g.path, manifestFor("b".repeat(64)));
    const r = resolvePromptVersion(g.path, g.sha);
    expect(r.ok).toBe(false);
    expect(!r.ok && r.message).toMatch(/describes a different file/);
  });
  it("refuses invalid JSON and schema violations, naming the field, and never falls back to a guess", () => {
    const d = tmp();
    const g = fakeGguf(d, "m.gguf");
    writeManifest(g.path, "{not json");
    expect(resolvePromptVersion(g.path, g.sha, [g.sha])).toMatchObject({ ok: false, message: expect.stringMatching(/not valid JSON/) });
    writeManifest(g.path, { ...manifestFor(g.sha), createdAt: "soon", quant: undefined });
    const r = resolvePromptVersion(g.path, g.sha, [g.sha]); // even a "known run1" file is refused when its manifest is broken
    expect(r.ok).toBe(false);
    expect(!r.ok && r.message).toMatch(/createdAt/);
    expect(!r.ok && r.message).toMatch(/quant/);
  });
  it("refuses a prompt version this build does not know, saying which are known", () => {
    const d = tmp();
    const g = fakeGguf(d, "m.gguf");
    writeManifest(g.path, manifestFor(g.sha, { promptVersion: "genelens-prompt-v9-future" }));
    const r = resolvePromptVersion(g.path, g.sha);
    expect(!r.ok && r.message).toMatch(/does not support.*genelens-prompt-v2-raw, genelens-prompt-v2-spaced/);
  });
  it("NO manifest and an unknown hash: refuses to guess", () => {
    const d = tmp();
    const g = fakeGguf(d, "m.gguf");
    expect(resolvePromptVersion(g.path, g.sha)).toEqual({ ok: false, message: UNKNOWN_PROMPT_MESSAGE });
    expect(UNKNOWN_PROMPT_MESSAGE).toBe("unknown prompt version: import the manifest next to the file");
  });
  it("NO manifest but the shipped run1 hash: raw prompt (fallback only for that model)", () => {
    const d = tmp();
    for (const sha of Object.values(RUN1_SHA256)) {
      expect(resolvePromptVersion(path.join(d, "any-name.gguf"), sha)).toEqual({ ok: true, promptVersion: PROMPT_VERSION_RAW, source: "known-run1-sha" });
    }
    expect(resolvePromptVersion(path.join(d, "x.gguf"), "0".repeat(64)).ok).toBe(false);
  });
  it("the shipped run1 gguf_manifest.json shape (no prompt field) is NOT evidence for another file", () => {
    const d = tmp();
    const g = fakeGguf(d, "v2.gguf");
    writeFileSync(path.join(d, "gguf_manifest.json"), JSON.stringify({ llama_cpp_tag: "v1.0.0", files: { Q5_K_M: { path: "/c/v2.gguf", bytes: 1, sha256: g.sha } } }));
    expect(resolvePromptVersion(g.path, g.sha)).toEqual({ ok: false, message: UNKNOWN_PROMPT_MESSAGE });
  });
  it("a shared gguf_manifest.json that lists this file AND declares promptVersion is accepted", () => {
    const d = tmp();
    const g = fakeGguf(d, "v2.gguf");
    writeFileSync(path.join(d, "gguf_manifest.json"), JSON.stringify({ promptVersion: PROMPT_VERSION_SPACED, files: { Q5_K_M: { path: "/c/v2.gguf", bytes: 1, sha256: g.sha } } }));
    expect(resolvePromptVersion(g.path, g.sha)).toMatchObject({ ok: true, promptVersion: PROMPT_VERSION_SPACED, source: "shared-manifest", quant: "Q5_K_M" });
    // a declaration for another file in the list does not apply
    writeFileSync(path.join(d, "gguf_manifest.json"), JSON.stringify({ files: { Q5_K_M: { bytes: 1, sha256: "c".repeat(64), prompt_version: PROMPT_VERSION_SPACED } } }));
    expect(resolvePromptVersion(g.path, g.sha).ok).toBe(false);
  });
  it("a manifest that contradicts the shipped run1 model is refused", () => {
    const d = tmp();
    const g = fakeGguf(d, "m.gguf");
    writeManifest(g.path, manifestFor(g.sha, { promptVersion: PROMPT_VERSION_SPACED }));
    const r = resolvePromptVersion(g.path, g.sha, [g.sha]);
    expect(!r.ok && r.message).toMatch(/shipped run1 model, which needs genelens-prompt-v2-raw/);
  });
});

describe("ModelStore import", () => {
  it("imports a spaced model with its manifest: registry records the version, the manifest is kept with the file", async () => {
    const src = tmp(), store = tmp();
    const g = fakeGguf(src, "genelens-v2-Q5_K_M.gguf");
    writeManifest(g.path, manifestFor(g.sha));
    const s = new ModelStore(store);
    const r = await s.importFile(g.path);
    expect(r.ok).toBe(true);
    expect(r.message).toContain(PROMPT_VERSION_SPACED);
    const [m] = s.list();
    expect(m).toMatchObject({ promptVersion: PROMPT_VERSION_SPACED, quant: "Q5_K_M", baseModel: "Qwen3-4B-Base (v2-spaced, LoRA merged)", sha256: g.sha, verified: true, selected: true });
    expect(Object.keys(m!)).not.toContain("promptVersionSource"); // internal field never leaks into ModelEntry
    expect(s.selectedPath()).toMatchObject({ id: g.sha.slice(0, 16), promptVersion: PROMPT_VERSION_SPACED });
    expect(existsSync(path.join(store, "genelens-v2-Q5_K_M.manifest.json"))).toBe(true);
    const registry = JSON.parse(readFileSync(path.join(store, "manifest.json"), "utf8"));
    expect(registry.models[0]).toMatchObject({ promptVersion: PROMPT_VERSION_SPACED, promptVersionSource: "manifest" });
  });

  it("refuses a file with no manifest and an unknown hash: nothing is registered or left behind", async () => {
    const src = tmp(), store = tmp();
    const g = fakeGguf(src, "mystery-Q5_K_M.gguf");
    const s = new ModelStore(store);
    const r = await s.importFile(g.path);
    expect(r).toEqual({ ok: false, message: "unknown prompt version: import the manifest next to the file" });
    expect(s.list()).toEqual([]);
    expect(s.selectedPath()).toBeNull();
    expect(readdirSync(store).filter((f) => f !== "manifest.json")).toEqual([]); // no copied model, no .part file
  });

  it("a refused re-import never clobbers a model that is already installed under the same name", async () => {
    const src = tmp(), store = tmp();
    const good = fakeGguf(src, "m.gguf");
    writeManifest(good.path, manifestFor(good.sha));
    const s = new ModelStore(store);
    expect((await s.importFile(good.path)).ok).toBe(true);
    const other = tmp();
    const bad = fakeGguf(other, "m.gguf"); // same name, different bytes, no manifest
    expect((await s.importFile(bad.path)).ok).toBe(false);
    expect(sha256(readFileSync(path.join(store, "m.gguf")))).toBe(good.sha);
    expect(s.list()).toHaveLength(1);
  });

  it("the shipped-run1 fallback imports with the raw prompt (hash list injected: the real 2.9 GB file is not copied in a unit test)", async () => {
    const src = tmp(), store = tmp();
    const g = fakeGguf(src, "genelens-qwen3-4b-promoter-Q5_K_M.gguf");
    const s = new ModelStore(store, [g.sha]);
    expect((await s.importFile(g.path)).ok).toBe(true);
    expect(s.list()[0]).toMatchObject({ promptVersion: PROMPT_VERSION_RAW, quant: "Q5_K_M" });
    expect(JSON.parse(readFileSync(path.join(store, "manifest.json"), "utf8")).models[0].promptVersionSource).toBe("known-run1-sha");
  });

  it("a manifest for a different file is refused at import", async () => {
    const src = tmp(), store = tmp();
    const g = fakeGguf(src, "m.gguf");
    writeManifest(g.path, manifestFor("d".repeat(64)));
    const r = await new ModelStore(store).importFile(g.path);
    expect(r.ok).toBe(false);
    expect(r.message).toMatch(/describes a different file/);
  });

  it("importing the stored copy in place (file already in the store) resolves the same way", async () => {
    const store = tmp();
    const g = fakeGguf(store, "m.gguf");
    writeManifest(g.path, manifestFor(g.sha));
    const s = new ModelStore(store);
    expect((await s.importFile(g.path)).ok).toBe(true);
    expect(s.list()[0]!.promptVersion).toBe(PROMPT_VERSION_SPACED);
    const store2 = tmp();
    const h = fakeGguf(store2, "n.gguf"); // in place, no manifest, unknown hash
    expect((await new ModelStore(store2).importFile(h.path)).ok).toBe(false);
    expect(existsSync(h.path)).toBe(true); // refusing never deletes the user's file
  });

  it("an expected-hash mismatch still wins, and a non-gguf is still refused", async () => {
    const src = tmp(), store = tmp();
    const g = fakeGguf(src, "m.gguf");
    writeManifest(g.path, manifestFor(g.sha));
    expect((await new ModelStore(store).importFile(g.path, "0".repeat(64))).message).toMatch(/checksum mismatch/);
    writeFileSync(path.join(src, "x.txt"), "x");
    expect((await new ModelStore(store).importFile(path.join(src, "x.txt"))).message).toBe("not a .gguf file");
  });
});

// Opt-in (2.9 GB): GENELENS_REAL_V2_GGUF=<path to genelens-qwen3-4b-promoter-v2-spaced-Q5_K_M.gguf> npx vitest run tests/models_manifest.test.ts
describe.skipIf(!process.env["GENELENS_REAL_V2_GGUF"])("the real v2-spaced GGUF (opt-in)", () => {
  it("is refused without a manifest, and imports as genelens-prompt-v2-spaced with one made by scripts/make_model_manifest.py", async () => {
    const real = path.resolve(process.env["GENELENS_REAL_V2_GGUF"]!);
    const src = tmp(), store = tmp();
    const linked = path.join(src, path.basename(real));
    linkSync(real, linked); // hard link: no 2.9 GB copy into the temp folder
    const s = new ModelStore(store);
    expect(await s.importFile(linked)).toEqual({ ok: false, message: UNKNOWN_PROMPT_MESSAGE });
    expect(readdirSync(store).filter((f) => f !== "manifest.json")).toEqual([]);
    const sums = path.join(path.dirname(real), "SHA256SUMS.txt");
    const expected = existsSync(sums) ? readFileSync(sums, "utf8").trim().split(/\s+/)[0]! : undefined;
    const py = spawnSync("python", [path.resolve(__dirname, "..", "..", "scripts", "make_model_manifest.py"), linked, "--prompt-version", PROMPT_VERSION_SPACED, ...(expected ? ["--expect-sha256", expected] : [])], { encoding: "utf8" });
    expect(py.status, py.stderr).toBe(0);
    const r = await s.importFile(linked, expected);
    expect(r.ok, r.message).toBe(true);
    const [m] = s.list();
    expect(m).toMatchObject({ promptVersion: PROMPT_VERSION_SPACED, quant: "Q5_K_M", verified: true });
    if (expected) expect(m!.sha256).toBe(expected);
    expect(s.selectedPath()!.promptVersion).toBe(PROMPT_VERSION_SPACED);
  }, 900_000);
});

describe("registry entries written by builds that predate the prompt-version rule", () => {
  const legacy = (store: string, g: { path: string; sha: string; buf: Buffer }, name: string) => {
    mkdirSync(store, { recursive: true });
    writeFileSync(path.join(store, "manifest.json"), JSON.stringify({
      models: [{ id: g.sha.slice(0, 16), file: name, bytes: g.buf.length, sha256: g.sha, quant: "Q5_K_M", baseModel: "x", promptVersion: PROMPT_VERSION_RAW }],
      selected: g.sha.slice(0, 16)
    }));
  };
  it("an old 'raw' entry of an unknown file becomes 'unknown' (it was never evidence)", () => {
    const store = tmp();
    const g = fakeGguf(store, "old.gguf");
    legacy(store, g, "old.gguf");
    const s = new ModelStore(store);
    expect(s.list()[0]!.promptVersion).toBe(UNKNOWN_PROMPT_VERSION);
    expect(s.selectedPath()!.promptVersion).toBe("unknown");
  });
  it("an old entry whose file is the shipped run1 hash keeps 'raw'", () => {
    const store = tmp();
    const g = fakeGguf(store, "old.gguf");
    legacy(store, g, "old.gguf");
    expect(new ModelStore(store, [g.sha]).selectedPath()!.promptVersion).toBe(PROMPT_VERSION_RAW);
  });
  it("an old entry becomes valid as soon as its manifest is placed next to the file in the store", () => {
    const store = tmp();
    const g = fakeGguf(store, "old.gguf");
    legacy(store, g, "old.gguf");
    writeManifest(g.path, manifestFor(g.sha));
    expect(new ModelStore(store).selectedPath()!.promptVersion).toBe(PROMPT_VERSION_SPACED);
  });
});
