import { describe, expect, it } from "vitest";
import {
  composition, gcContent, normalizeSequence, parseFasta, reverseComplement, scopeWarnings,
  validateSequence, MAX_SEQUENCE_LENGTH
} from "../src/shared/sequence";

describe("sequence utilities", () => {
  it("normalizes case, whitespace and digits and reports invalid characters", () => {
    expect(normalizeSequence("acg t\n12 nA")).toEqual({ sequence: "ACGTNA", invalidChars: [] });
    expect(normalizeSequence("ACGX*").invalidChars.sort()).toEqual(["*", "X"]);
  });

  it("parses multi-record FASTA with wrapped lines, CRLF and comments", () => {
    const fa = ">seq1 desc\r\nACGT\r\nACGT\r\n;comment\r\n>seq2\r\nTTTT\r\n";
    expect(parseFasta(fa)).toEqual([
      { id: "seq1 desc", sequence: "ACGTACGT" },
      { id: "seq2", sequence: "TTTT" }
    ]);
  });

  it("treats header-less text as one anonymous record and drops empty records", () => {
    expect(parseFasta("ACGT\nGG")).toEqual([{ id: "sequence_1", sequence: "ACGTGG" }]);
    expect(parseFasta(">empty\n>full\nAC")).toEqual([{ id: "full", sequence: "AC" }]);
  });

  it("reverse complement is an involution and handles N", () => {
    expect(reverseComplement("AAAC")).toBe("GTTT");
    expect(reverseComplement("ACGTN")).toBe("NACGT");
    const s = "GATTACANNGC";
    expect(reverseComplement(reverseComplement(s))).toBe(s);
  });

  it("computes GC content ignoring N and composition counts", () => {
    expect(gcContent("GGCC")).toBe(1);
    expect(gcContent("ATGC")).toBe(0.5);
    expect(gcContent("GCNN")).toBe(1);
    expect(gcContent("")).toBe(0);
    expect(composition("AACGTN")).toEqual({ A: 2, C: 1, G: 1, T: 1, N: 1 });
  });

  it("validates without silent truncation", () => {
    expect(validateSequence("ACGT")).toEqual({ ok: true });
    expect(validateSequence("").ok).toBe(false);
    expect(validateSequence("ACGU").ok).toBe(false);
    expect(validateSequence("A".repeat(MAX_SEQUENCE_LENGTH + 1)).ok).toBe(false);
  });

  it("warns when the input is outside the 70 bp training distribution", () => {
    expect(scopeWarnings("A".repeat(70))).toEqual([]);
    expect(scopeWarnings("A".repeat(71)).length).toBe(1);
    expect(scopeWarnings("N" + "A".repeat(69)).length).toBe(1);
  });
});
