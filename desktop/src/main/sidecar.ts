import { spawn, ChildProcess } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync } from "node:fs";
import net from "node:net";
import path from "node:path";
import os from "node:os";
import { buildPrompt, isKnownPromptVersion, PROMPT_VERSIONS, type PromptVersion } from "../shared/prompt";
import type { EngineStatus, ScoreResult } from "../shared/ipc";

/** Test seams; production code passes nothing and gets the real implementations. */
export interface SidecarDeps {
  fetchImpl?: typeof fetch;
  spawnImpl?: typeof spawn;
  binaryExists?: (p: string) => boolean;
}

/** Qwen3 tokenizer ids for the label tokens "0" and "1" (asserted at training time). */
export const LABEL_IDS = { zero: 15, one: 16 } as const;

export function sidecarBinary(resourcesRoot: string): string {
  const exe = process.platform === "win32" ? "llama-server.exe" : "llama-server";
  return path.join(resourcesRoot, "llama", `${process.platform}-${process.arch}`, exe);
}

function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.once("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const port = (srv.address() as net.AddressInfo).port;
      srv.close(() => resolve(port));
    });
  });
}

/**
 * Manages a pinned llama.cpp `llama-server` child bound to 127.0.0.1 with a random port and
 * per-run API key. The renderer never talks to it; only the main process does.
 */
export class Sidecar {
  private proc: ChildProcess | null = null;
  private port = 0;
  private key = "";
  private status: EngineStatus = { state: "stopped", modelId: null, detail: "engine stopped" };
  private log: string[] = [];
  /** Prompt format of the model that is loaded and ready; null whenever no model is ready. score() uses ONLY this. */
  private promptVersion: PromptVersion | null = null;
  private readonly fetchFn: typeof fetch;
  private readonly spawnFn: typeof spawn;
  private readonly binaryExists: (p: string) => boolean;

  constructor(private readonly resourcesRoot: string, deps: SidecarDeps = {}) {
    this.fetchFn = deps.fetchImpl ?? fetch;
    this.spawnFn = deps.spawnImpl ?? spawn;
    this.binaryExists = deps.binaryExists ?? existsSync;
  }

  getStatus(): EngineStatus {
    return this.status;
  }
  /** Prompt version of the loaded model (null unless the engine is ready). */
  getPromptVersion(): PromptVersion | null {
    return this.status.state === "ready" ? this.promptVersion : null;
  }
  recentLog(): string {
    return this.log.slice(-40).join("\n");
  }

  /** Starts are serialized: overlapping calls (auto-start + a Models-tab click, StrictMode double mounts) must never
   *  leave an untracked llama-server child behind. Each start first stops whatever the previous one spawned. */
  private chain: Promise<unknown> = Promise.resolve();
  start(modelPath: string, modelId: string, promptVersion: string): Promise<EngineStatus> {
    const run = this.chain.then(() => this.doStart(modelPath, modelId, promptVersion), () => this.doStart(modelPath, modelId, promptVersion));
    this.chain = run.catch(() => undefined);
    return run;
  }

  /** Environment for the child: drop proxy / Node / HF / llama overrides so nothing can reroute or reconfigure it. */
  private childEnv(): NodeJS.ProcessEnv {
    const env: NodeJS.ProcessEnv = {};
    for (const [k, v] of Object.entries(process.env)) {
      if (/(^|_)proxy$/i.test(k) || /^(NODE_|ELECTRON_|HF_|LLAMA_|HUGGING)/i.test(k)) continue;
      env[k] = v;
    }
    env["LLAMA_API_KEY"] = this.key; // key via environment, not argv (argv is readable by other processes of the same user)
    env["NO_PROXY"] = "127.0.0.1,localhost";
    return env;
  }

  private async doStart(modelPath: string, modelId: string, promptVersion: string): Promise<EngineStatus> {
    await this.stop();
    // A model scored with the wrong prompt format is silently inaccurate, so a model whose format is unknown to this
    // build never starts: no process is spawned and the status says why.
    if (!isKnownPromptVersion(promptVersion)) {
      this.status = {
        state: "error", modelId,
        detail: promptVersion === "unknown" || !promptVersion
          ? "unknown prompt version: import the manifest next to the file"
          : `unsupported prompt version ${JSON.stringify(promptVersion)}: this build knows ${PROMPT_VERSIONS.join(", ")}`
      };
      return this.status;
    }
    const bin = sidecarBinary(this.resourcesRoot);
    if (!this.binaryExists(bin)) {
      this.status = { state: "error", modelId, detail: `inference binary missing: ${bin}` };
      return this.status;
    }
    this.port = await freePort();
    this.key = randomBytes(24).toString("hex");
    this.status = { state: "starting", modelId, detail: "loading model" };
    this.log = [];
    const threads = Math.max(1, Math.min(8, Math.floor(os.cpus().length / 2)));
    const args = ["-m", modelPath, "--host", "127.0.0.1", "--port", String(this.port),
      // 8192 tokens shared by 2 slots = 4096 per slot: enough for the 2000 bp maximum even if DNA tokenizes ~1 token/base.
      // -cram 0 disables llama.cpp's host-RAM prompt cache (default 8 GB): every request is independent, and caching
      // them only made memory grow with each scored sequence.
      "-c", "8192", "-np", "2", "-cram", "0", "--no-webui", "-t", String(threads), "-ngl", "99"];
    const proc = this.spawnFn(bin, args, { cwd: path.dirname(bin), windowsHide: true, stdio: ["ignore", "pipe", "pipe"], env: this.childEnv() });
    this.proc = proc;
    const sink = (b: Buffer) => {
      for (const l of b.toString().split(/\r?\n/)) if (l) this.log.push(l);
      if (this.log.length > 400) this.log.splice(0, this.log.length - 400);
    };
    proc.stdout?.on("data", sink);
    proc.stderr?.on("data", sink);
    proc.on("exit", (code, sig) => {
      if (this.proc === proc) {
        this.proc = null;
        if (this.status.state !== "stopped")
          this.status = { state: "error", modelId, detail: `inference engine exited (code ${code}, signal ${sig})` };
      }
    });
    const deadline = Date.now() + 180_000;
    while (Date.now() < deadline) {
      if (this.proc !== proc) return this.status; // exited
      try {
        const r = await this.fetchFn(`http://127.0.0.1:${this.port}/health`, { signal: AbortSignal.timeout(2000) });
        if (r.ok) {
          this.promptVersion = promptVersion;
          this.status = { state: "ready", modelId, detail: "model loaded" };
          return this.status;
        }
      } catch {
        /* still loading */
      }
      await new Promise((r) => setTimeout(r, 500));
    }
    await this.stop();
    this.status = { state: "error", modelId, detail: "engine did not become ready within 180 s" };
    return this.status;
  }

  async stop(): Promise<EngineStatus> {
    const p = this.proc;
    this.proc = null;
    this.promptVersion = null;
    this.status = { state: "stopped", modelId: this.status.modelId, detail: "engine stopped" };
    if (p && p.exitCode === null) {
      p.kill();
      await new Promise((r) => setTimeout(r, 200));
      if (p.exitCode === null) p.kill("SIGKILL");
    }
    return this.status;
  }

  /** p1 = softmax over the two label-token logits (verified API, see research/LOCAL_INFERENCE.md). */
  async score(sequence: string, signal?: AbortSignal): Promise<ScoreResult> {
    if (this.status.state !== "ready" || !this.promptVersion) throw new Error("engine is not ready");
    const t0 = performance.now();
    const body = {
      // The format of the model that is loaded right now, never a global default.
      prompt: buildPrompt(sequence, this.promptVersion), n_predict: 1, cache_prompt: false, temperature: 1.0,
      samplers: ["temperature"], logit_bias: [[LABEL_IDS.zero, 100], [LABEL_IDS.one, 100]],
      n_probs: 2, post_sampling_probs: true
    };
    const r = await this.fetchFn(`http://127.0.0.1:${this.port}/completion`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${this.key}` },
      body: JSON.stringify(body),
      signal: signal ?? AbortSignal.timeout(120_000)
    });
    if (!r.ok) throw new Error(`engine HTTP ${r.status}`);
    const j = (await r.json()) as { completion_probabilities?: { top_probs?: { id: number; prob: number }[] }[] };
    const top = j.completion_probabilities?.[0]?.top_probs ?? [];
    const p0 = top.find((t) => t.id === LABEL_IDS.zero)?.prob ?? 0;
    const p1raw = top.find((t) => t.id === LABEL_IDS.one)?.prob ?? 0;
    if (p0 + p1raw <= 0) throw new Error("engine returned no label-token probabilities");
    const p1 = p1raw / (p0 + p1raw);
    return { p1, label: p1 > 0.5 ? 1 : 0, ms: Math.round(performance.now() - t0) };
  }
}
