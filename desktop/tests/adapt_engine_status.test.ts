import { describe, expect, it } from "vitest";
import { LastStartError } from "../src/main/engine-status";
import type { EngineStatus } from "../src/shared/ipc";

const stopped: EngineStatus = { state: "stopped", modelId: null, detail: "engine stopped" };
const err = (detail: string): EngineStatus => ({ state: "error", modelId: null, detail });

describe("last engine start error survives status polling", () => {
  it("keeps the failure reason while the sidecar only reports 'stopped'", () => {
    const m = new LastStartError();
    m.record(err("no model installed: import a GGUF in the Models tab"));
    for (let i = 0; i < 5; i++) expect(m.view(stopped).detail).toContain("no model installed");
    expect(m.view(stopped).state).toBe("error");
  });
  it("is cleared by a successful start", () => {
    const m = new LastStartError();
    m.record(err("checksum mismatch: file is corrupt or modified"));
    m.record({ state: "ready", modelId: "x", detail: "model loaded" });
    expect(m.view(stopped)).toEqual(stopped);
  });
  it("is cleared when the engine goes live again, and by an explicit stop", () => {
    const m = new LastStartError();
    m.record(err("boom"));
    expect(m.view({ state: "starting", modelId: "x", detail: "loading model" }).state).toBe("starting");
    expect(m.view(stopped)).toEqual(stopped);
    m.record(err("boom2"));
    m.clear();
    expect(m.view(stopped)).toEqual(stopped);
  });
  it("never hides a live engine state", () => {
    const m = new LastStartError();
    m.record(err("old"));
    const ready: EngineStatus = { state: "ready", modelId: "x", detail: "model loaded" };
    expect(m.view(ready)).toBe(ready);
    const dead = err("inference engine exited (code 1, signal null)");
    expect(m.view(dead)).toBe(dead);
  });
});
