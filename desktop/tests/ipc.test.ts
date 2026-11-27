import { describe, expect, it } from "vitest";
import { BatchRequest, ExportRequest, ModelSelectRequest, ScoreRequest } from "../src/shared/ipc";
import { MAX_BATCH, MAX_SEQUENCE_LENGTH } from "../src/shared/sequence";

describe("IPC schemas reject hostile or malformed input", () => {
  it("accepts a valid score request", () => {
    expect(ScoreRequest.parse({ sequence: "ACGTN" }).sequence).toBe("ACGTN");
  });
  it.each([
    [{ sequence: "" }],
    [{ sequence: "ACGU" }],
    [{ sequence: "acgt" }],
    [{ sequence: "A".repeat(MAX_SEQUENCE_LENGTH + 1) }],
    [{ sequence: "ACGT; rm -rf /" }],
    [{}],
    [null]
  ])("rejects invalid score payload %#", (payload) => {
    expect(() => ScoreRequest.parse(payload)).toThrow();
  });

  it("limits batch size and validates every item", () => {
    const ok = { jobId: "j1", items: [{ id: "a", sequence: "ACGT" }] };
    expect(BatchRequest.parse(ok).items).toHaveLength(1);
    expect(() => BatchRequest.parse({ jobId: "j1", items: [] })).toThrow();
    expect(() => BatchRequest.parse({ jobId: "j1", items: Array.from({ length: MAX_BATCH + 1 }, () => ({ id: "x", sequence: "A" })) })).toThrow();
    expect(() => BatchRequest.parse({ jobId: "j1", items: [{ id: "a", sequence: "ACGZ" }] })).toThrow();
  });

  it("validates export rows (probabilities in [0,1])", () => {
    const row = { id: "a", length: 70, gc: 0.5, label: 1, p1: 0.9 };
    expect(ExportRequest.parse({ format: "csv", rows: [row] }).rows).toHaveLength(1);
    expect(() => ExportRequest.parse({ format: "csv", rows: [{ ...row, p1: 1.5 }] })).toThrow();
    expect(() => ExportRequest.parse({ format: "xml", rows: [] })).toThrow();
  });

  it("validates model ids", () => {
    expect(() => ModelSelectRequest.parse({ id: "" })).toThrow();
    expect(ModelSelectRequest.parse({ id: "abc123" }).id).toBe("abc123");
  });
});
