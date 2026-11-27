import { createHash } from "node:crypto";
import { copyFileSync, createReadStream, createWriteStream, existsSync, mkdirSync, readFileSync, writeFileSync, statSync, openSync, readSync, closeSync, realpathSync, renameSync, rmSync } from "node:fs";
import path from "node:path";
import { pipeline } from "node:stream/promises";
import { resolvePromptVersion, sidecarManifestPath } from "./model-manifest";
import type { ModelEntry } from "../shared/ipc";

/** Stored when a registry entry has no verifiable prompt version: the engine refuses to start it (never guessed). */
export const UNKNOWN_PROMPT_VERSION = "unknown";

interface StoredModel {
  id: string; file: string; bytes: number; sha256: string; quant: string; baseModel: string; promptVersion: string;
  /** Where promptVersion came from (see model-manifest.ts). Absent on entries written by older builds. */
  promptVersionSource?: string;
}
interface Manifest { models: StoredModel[]; selected: string | null }

export class ModelStore {
  /** `run1Sha256` is a test seam (default: the real shipped run1 hashes, see model-manifest.ts). */
  constructor(private readonly dir: string, private readonly run1Sha256?: readonly string[]) {
    mkdirSync(dir, { recursive: true });
  }
  private manifestPath() {
    return path.join(this.dir, "manifest.json");
  }
  private read(): Manifest {
    try {
      return JSON.parse(readFileSync(this.manifestPath(), "utf8")) as Manifest;
    } catch {
      return { models: [], selected: null };
    }
  }
  private write(m: Manifest) {
    writeFileSync(this.manifestPath(), JSON.stringify(m, null, 2));
  }

  /**
   * Entries written by builds that predate the prompt-version rule recorded the raw prompt for ANY file. Their version
   * is therefore re-derived with the same rules as a fresh import (manifest next to the file, or the known run1 SHA-256);
   * if neither proves it, it becomes "unknown" and the engine will not start that model.
   */
  private effective(x: StoredModel): StoredModel {
    if (x.promptVersionSource) return x;
    const r = resolvePromptVersion(path.join(this.dir, x.file), x.sha256, this.run1Sha256);
    return r.ok
      ? { ...x, promptVersion: r.promptVersion, promptVersionSource: r.source }
      : { ...x, promptVersion: UNKNOWN_PROMPT_VERSION, promptVersionSource: "unresolved" };
  }

  list(): ModelEntry[] {
    const m = this.read();
    return m.models.map((raw) => {
      const x = this.effective(raw);
      return {
        id: x.id, file: x.file, bytes: x.bytes, sha256: x.sha256, quant: x.quant, baseModel: x.baseModel, promptVersion: x.promptVersion,
        verified: existsSync(path.join(this.dir, x.file)) && statSync(path.join(this.dir, x.file)).size === x.bytes,
        selected: m.selected === x.id
      };
    });
  }
  selectedPath(): { id: string; path: string; promptVersion: string } | null {
    const m = this.read();
    const found = m.models.find((x) => x.id === m.selected) ?? m.models[0];
    if (!found) return null;
    const s = this.effective(found);
    return { id: s.id, path: path.join(this.dir, s.file), promptVersion: s.promptVersion };
  }
  select(id: string): boolean {
    const m = this.read();
    if (!m.models.some((x) => x.id === id)) return false;
    m.selected = id;
    this.write(m);
    return true;
  }

  /** Full SHA-256 re-verification (used before loading a model into the engine). */
  async verify(id: string): Promise<{ ok: boolean; detail: string }> {
    const x = this.read().models.find((m) => m.id === id);
    if (!x) return { ok: false, detail: "model not registered" };
    const p = path.join(this.dir, x.file);
    if (!existsSync(p)) return { ok: false, detail: "model file is missing" };
    const h = createHash("sha256");
    await pipeline(createReadStream(p), h);
    return h.digest("hex") === x.sha256
      ? { ok: true, detail: "checksum verified" }
      : { ok: false, detail: "checksum mismatch: file is corrupt or modified" };
  }

  /** Offline import: copy a local .gguf into the store while hashing; optional expected hash. */
  async importFile(src: string, expectedSha256?: string): Promise<{ ok: boolean; message: string; id?: string }> {
    if (!src.toLowerCase().endsWith(".gguf")) return { ok: false, message: "not a .gguf file" };
    const fd = openSync(src, "r");
    const magic = Buffer.alloc(4);
    readSync(fd, magic, 0, 4, 0);
    closeSync(fd);
    if (magic.toString("ascii") !== "GGUF") return { ok: false, message: "file does not look like GGUF (bad magic)" };
    const name = path.basename(src);
    const dst = path.join(this.dir, name);
    const h = createHash("sha256");
    const inStore = existsSync(dst) && realpathSync(dst) === realpathSync(src);
    // The prompt version is decided from the manifest next to `src` (or the run1 SHA-256) BEFORE anything in the store is
    // replaced: a file whose prompt format cannot be established is refused, never registered with a guessed format.
    let pv: ReturnType<typeof resolvePromptVersion> | null = null;
    if (inStore) {
      // The chosen file already is the stored copy: hash it in place. Copying a file onto itself would truncate it.
      await pipeline(createReadStream(src), h);
    } else {
      // Copy to a temporary name and only replace the destination after the hash is accepted, so a failed or
      // mismatching import can never clobber a model that is already installed (or loaded by the engine).
      const tmp = `${dst}.${process.pid}.part`;
      try {
        const rs = createReadStream(src);
        rs.on("data", (c) => h.update(c));
        await pipeline(rs, createWriteStream(tmp));
        const got = h.copy().digest("hex");
        if (expectedSha256 && expectedSha256.toLowerCase() !== got) {
          rmSync(tmp, { force: true });
          return { ok: false, message: `checksum mismatch (expected ${expectedSha256.slice(0, 12)}..., got ${got.slice(0, 12)}...)` };
        }
        pv = resolvePromptVersion(src, got, this.run1Sha256);
        if (!pv.ok) {
          rmSync(tmp, { force: true });
          return { ok: false, message: pv.message };
        }
        try {
          renameSync(tmp, dst);
        } catch (e) {
          rmSync(tmp, { force: true });
          return { ok: false, message: `could not replace ${name} (is it loaded by the engine? stop the engine and retry): ${(e as Error).message}` };
        }
      } catch (e) {
        rmSync(tmp, { force: true });
        return { ok: false, message: `import failed: ${(e as Error).message}` };
      }
    }
    const sha = h.digest("hex");
    if (inStore && expectedSha256 && expectedSha256.toLowerCase() !== sha) {
      return { ok: false, message: `checksum mismatch (expected ${expectedSha256.slice(0, 12)}..., got ${sha.slice(0, 12)}...)` };
    }
    if (inStore) {
      pv = resolvePromptVersion(src, sha, this.run1Sha256);
      if (!pv.ok) return { ok: false, message: pv.message };
    }
    if (!pv || !pv.ok) return { ok: false, message: "unknown prompt version: import the manifest next to the file" }; // unreachable; keeps the type honest
    // Keep the manifest with the model it describes (provenance); drop a stale one left by a previous file of the same name.
    const storedManifest = sidecarManifestPath(dst);
    if (pv.source === "manifest") {
      if (path.resolve(sidecarManifestPath(src)) !== path.resolve(storedManifest)) copyFileSync(sidecarManifestPath(src), storedManifest);
    } else if (!inStore) rmSync(storedManifest, { force: true });
    const quant = pv.quant ?? /(Q\d_[A-Z0-9_]+|F16|BF16)/i.exec(name)?.[1]?.toUpperCase() ?? "unknown";
    const entry: StoredModel = {
      id: sha.slice(0, 16), file: name, bytes: statSync(dst).size, sha256: sha, quant,
      baseModel: pv.baseModel ?? "Qwen3-4B-Base (fine-tuned, LoRA merged)",
      promptVersion: pv.promptVersion, promptVersionSource: pv.source
    };
    const m = this.read();
    m.models = m.models.filter((x) => x.id !== entry.id).concat(entry);
    m.selected = entry.id;
    this.write(m);
    return { ok: true, message: `imported ${name} (${quant}, prompt ${entry.promptVersion}, sha256 ${sha.slice(0, 12)}...)`, id: entry.id };
  }
}
