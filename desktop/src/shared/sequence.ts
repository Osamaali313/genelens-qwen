/** Deterministic sequence utilities (no model involved). Pure functions, unit-tested. */

export const TRAINING_LENGTH = 70; // GUE prom_core_all windows are 70 bp
export const MAX_SEQUENCE_LENGTH = 2000; // hard cap: protects context window and memory
export const MAX_BATCH = 5000;

export interface FastaRecord {
  id: string;
  sequence: string;
}

export interface NormalizeResult {
  sequence: string;
  invalidChars: string[];
}

/** Uppercase, strip whitespace/digits, report characters outside ACGTN. */
export function normalizeSequence(raw: string): NormalizeResult {
  const cleaned = raw.replace(/[\s\d]/g, "").toUpperCase();
  const invalid = new Set<string>();
  for (const c of cleaned) if (!"ACGTN".includes(c)) invalid.add(c);
  return { sequence: cleaned, invalidChars: [...invalid] };
}

/**
 * Parse FASTA; text without a header line is treated as one anonymous record.
 * `maxRecords` bounds the work for hostile or accidental huge files: parsing stops once more than `maxRecords`
 * records were seen (callers pass MAX_BATCH + 1 so they can tell "exactly full" from "truncated" and say so).
 */
export function parseFasta(text: string, maxRecords = Number.POSITIVE_INFINITY): FastaRecord[] {
  const lines = text.split(/\r?\n/);
  const records: FastaRecord[] = [];
  let id: string | null = null;
  let buf: string[] = [];
  const flush = () => {
    if (id !== null || buf.length) {
      records.push({ id: id ?? `sequence_${records.length + 1}`, sequence: buf.join("") });
    }
    buf = [];
  };
  for (const line of lines) {
    if (records.length > maxRecords) break;
    if (line.startsWith(">")) {
      flush();
      id = line.slice(1).trim() || `sequence_${records.length + 1}`;
    } else if (line.trim() && !line.startsWith(";")) {
      buf.push(line.trim());
    }
  }
  flush();
  return records.filter((r) => r.sequence.length > 0);
}

const COMPLEMENT: Record<string, string> = { A: "T", C: "G", G: "C", T: "A", N: "N" };

export function reverseComplement(seq: string): string {
  let out = "";
  for (let i = seq.length - 1; i >= 0; i--) out += COMPLEMENT[seq[i]] ?? "N";
  return out;
}

export function composition(seq: string): Record<"A" | "C" | "G" | "T" | "N", number> {
  const counts = { A: 0, C: 0, G: 0, T: 0, N: 0 };
  for (const c of seq) if (c in counts) counts[c as keyof typeof counts]++;
  return counts;
}

export function gcContent(seq: string): number {
  const acgt = seq.replace(/N/g, "");
  if (!acgt.length) return 0;
  let gc = 0;
  for (const c of acgt) if (c === "G" || c === "C") gc++;
  return gc / acgt.length;
}

export type Validation = { ok: true } | { ok: false; reason: string };

export function validateSequence(seq: string): Validation {
  if (!seq.length) return { ok: false, reason: "empty sequence" };
  if (seq.length > MAX_SEQUENCE_LENGTH)
    return { ok: false, reason: `longer than ${MAX_SEQUENCE_LENGTH} bp (no silent truncation)` };
  if (/[^ACGTN]/.test(seq)) return { ok: false, reason: "contains characters other than A, C, G, T, N" };
  return { ok: true };
}

/** Honest scope note shown next to every prediction. */
export function scopeWarnings(seq: string): string[] {
  const w: string[] = [];
  if (seq.length !== TRAINING_LENGTH)
    w.push(`Model was trained on ${TRAINING_LENGTH} bp windows; this input is ${seq.length} bp (out of training distribution).`);
  if (seq.includes("N")) w.push("Contains ambiguous bases (N); the model never saw these in training.");
  return w;
}
