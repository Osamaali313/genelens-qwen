import type { EngineStatus } from "../shared/ipc";

/**
 * Keeps the reason an engine start failed ("no model installed: import a GGUF in the Models tab", a checksum mismatch...).
 * Without this, the renderer's periodic engineStatus poll returns the sidecar's own state, which is just "engine stopped"
 * after a failed start, and the user loses the reason within seconds.
 *
 * Rules: a failed start is remembered; while the live engine is merely stopped, the remembered error is what status
 * reports; a successful start (or any live "starting"/"ready"/"error" state) and an explicit stop clear it.
 */
export class LastStartError {
  private last: EngineStatus | null = null;

  /** Call with the result of every start attempt (including ones that fail before the sidecar is spawned). */
  record(result: EngineStatus): EngineStatus {
    this.last = result.state === "error" ? result : null;
    return result;
  }

  clear(): void {
    this.last = null;
  }

  /** What the status endpoint should report given the sidecar's live status. */
  view(live: EngineStatus): EngineStatus {
    if (live.state !== "stopped") {
      if (live.state === "ready" || live.state === "starting") this.last = null;
      return live;
    }
    return this.last ?? live;
  }
}
