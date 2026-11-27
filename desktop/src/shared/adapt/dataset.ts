/**
 * Parsing and sanity-checking of a user's labelled data. Pure; the main process calls it on text it read itself.
 *
 * Accepted input (anything else is rejected row by row with a reason, never silently coerced):
 *   - CSV/TSV/semicolon with a header containing a sequence column and a label column (any order, extra columns
 *     such as id are fine), or a headerless two-column "sequence,label" file;
 *   - FASTA whose headers carry the label: ">id|label=1", ">id label=0", ">id|class:1".
 * Labels: 1/0, true/false, yes/no, pos/neg, positive/negative, promoter/non-promoter.
 */
import { MAX_SEQUENCE_LENGTH, TRAINING_LENGTH, normalizeSequence } from "../sequence";
import { overlapGroups } from "./split";

export const MAX_ADAPT_ROWS = 20000;

export interface LabelledRow {
  id: string;
  sequence: string;
  label: 0 | 1;
}

export interface RowIssue {
  line: number;
  reason: string;
}

export interface ParseReport {
  format: "csv" | "fasta" | "unknown";
  recordsSeen: number;
  accepted: number;
  rejected: number;
  rejectedByReason: Record<string, number>;
  /** First few rejected rows, for display. */
  examples: RowIssue[];
  truncated: boolean;
  maxRows: number;
}

const LABEL_MAP: Record<string, 0 | 1> = {
  "1": 1, "0": 0, true: 1, false: 0, yes: 1, no: 0, pos: 1, neg: 0, positive: 1, negative: 0,
  promoter: 1, "non-promoter": 0, nonpromoter: 0, "not promoter": 0
};
export function parseLabel(raw: string): 0 | 1 | null {
  const v = LABEL_MAP[raw.trim().toLowerCase().replace(/^["']|["']$/g, "")];
  return v === undefined ? null : v;
}

function splitCsvLine(line: string, delim: string): string[] {
  const out: string[] = [];
  let cur = "";
  let q = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (q) {
      if (c === '"') { if (line[i + 1] === '"') { cur += '"'; i++; } else q = false; }
      else cur += c;
    } else if (c === '"') q = true;
    else if (c === delim) { out.push(cur); cur = ""; }
    else cur += c;
  }
  out.push(cur);
  return out;
}

function detectDelimiter(line: string): string {
  const counts: [string, number][] = [[",", 0], ["\t", 0], [";", 0]];
  for (const c of line) for (const e of counts) if (c === e[0]) e[1]++;
  counts.sort((a, b) => b[1] - a[1]);
  return counts[0][1] > 0 ? counts[0][0] : ",";
}

class Collector {
  rows: LabelledRow[] = [];
  report: ParseReport;
  constructor(format: ParseReport["format"], maxRows: number) {
    this.report = { format, recordsSeen: 0, accepted: 0, rejected: 0, rejectedByReason: {}, examples: [], truncated: false, maxRows };
  }
  reject(line: number, reason: string) {
    this.report.recordsSeen++;
    this.note(line, reason);
  }
  accept(line: number, id: string, rawSeq: string, label: 0 | 1) {
    this.report.recordsSeen++;
    const { sequence, invalidChars } = normalizeSequence(rawSeq);
    if (!sequence) return this.note(line, "empty sequence");
    if (invalidChars.length) return this.note(line, "characters other than A/C/G/T/N");
    if (sequence.length > MAX_SEQUENCE_LENGTH) return this.note(line, `longer than ${MAX_SEQUENCE_LENGTH} bp`);
    if (this.rows.length >= this.report.maxRows) { this.report.truncated = true; return; }
    this.rows.push({ id, sequence, label });
    this.report.accepted++;
  }
  private note(line: number, reason: string) {
    this.report.rejected++;
    this.report.rejectedByReason[reason] = (this.report.rejectedByReason[reason] ?? 0) + 1;
    if (this.report.examples.length < 8) this.report.examples.push({ line, reason });
  }
}

const HEADER_LABEL = /(?:label|class|y)\s*[=:]\s*([A-Za-z0-9_-]+)/i;

function parseFastaLabelled(lines: string[], c: Collector): void {
  let id: string | null = null;
  let label: 0 | 1 | null = null;
  let headerLine = 0;
  let buf: string[] = [];
  const flush = () => {
    if (id === null) return;
    if (label === null) c.reject(headerLine, "no label in FASTA header (use >id|label=1)");
    else if (!buf.length) c.reject(headerLine, "empty sequence");
    else c.accept(headerLine, id, buf.join(""), label);
    buf = [];
  };
  lines.forEach((raw, i) => {
    const line = raw.trim();
    if (line.startsWith(">")) {
      flush();
      id = line.slice(1).trim() || `record_${i + 1}`;
      headerLine = i + 1;
      const m = HEADER_LABEL.exec(line);
      label = m ? parseLabel(m[1]) : null;
    } else if (line && !line.startsWith(";")) buf.push(line);
  });
  flush();
}

function parseCsvLabelled(lines: string[], c: Collector): void {
  const first = lines.findIndex((l) => l.trim().length > 0);
  if (first < 0) return;
  const delim = detectDelimiter(lines[first]);
  const head = splitCsvLine(lines[first], delim).map((h) => h.trim().toLowerCase());
  let seqCol = head.findIndex((h) => /^(sequence|seq|dna|window)$/.test(h));
  let labCol = head.findIndex((h) => /^(label|y|class|target|is_promoter)$/.test(h));
  const idCol = head.findIndex((h) => /^(id|name|identifier)$/.test(h));
  let start = first + 1;
  if (seqCol < 0 || labCol < 0) {
    // Headerless "sequence,label": the first row must already be data.
    const cells = splitCsvLine(lines[first], delim);
    if (cells.length >= 2 && /^[ACGTNacgtn\s]+$/.test(cells[0]) && parseLabel(cells[1]) !== null) { seqCol = 0; labCol = 1; start = first; }
    else {
      c.report.format = "unknown";
      c.reject(first + 1, "could not find sequence and label columns (expected a header with sequence,label)");
      return;
    }
  }
  for (let i = start; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    const cells = splitCsvLine(lines[i], delim);
    if (cells.length <= Math.max(seqCol, labCol)) { c.reject(i + 1, "too few columns"); continue; }
    const label = parseLabel(cells[labCol]);
    if (label === null) { c.reject(i + 1, "label is not 0/1"); continue; }
    c.accept(i + 1, idCol >= 0 ? cells[idCol].trim() || `row_${i}` : `row_${i}`, cells[seqCol], label);
  }
}

export function parseLabelled(text: string, opts: { maxRows?: number } = {}): { rows: LabelledRow[]; report: ParseReport } {
  const maxRows = Math.min(opts.maxRows ?? MAX_ADAPT_ROWS, MAX_ADAPT_ROWS);
  const lines = text.replace(/^﻿/, "").split(/\r?\n/);
  const isFasta = lines.some((l) => l.startsWith(">"));
  const c = new Collector(isFasta ? "fasta" : "csv", maxRows);
  if (isFasta) parseFastaLabelled(lines, c); else parseCsvLabelled(lines, c);
  return { rows: c.rows, report: c.report };
}

export interface DataSummary {
  n: number;
  nPos: number;
  nNeg: number;
  posFraction: number;
  length: { min: number; median: number; max: number; notTrainingLength: number };
  exactDuplicates: { sameLabel: number; conflicting: number };
  reverseComplementDuplicates: number;
  /** Fraction of rows that share an exact 24-mer (either strand) with at least one other row. */
  overlapFraction: number;
  overlapK: number;
  warnings: string[];
}

/** Drop exact duplicates (keep first) and remove every copy of a sequence whose copies disagree on the label. */
export function dedupe(rows: readonly LabelledRow[]): { rows: LabelledRow[]; removedSame: number; removedConflicting: number } {
  const byseq = new Map<string, { first: LabelledRow; labels: Set<number>; count: number }>();
  for (const r of rows) {
    const e = byseq.get(r.sequence);
    if (e) { e.labels.add(r.label); e.count++; } else byseq.set(r.sequence, { first: r, labels: new Set([r.label]), count: 1 });
  }
  const out: LabelledRow[] = [];
  let removedSame = 0;
  let removedConflicting = 0;
  for (const e of byseq.values()) {
    if (e.labels.size > 1) removedConflicting += e.count;
    else { out.push(e.first); removedSame += e.count - 1; }
  }
  return { rows: out, removedSame, removedConflicting };
}

const COMP: Record<string, string> = { A: "T", C: "G", G: "C", T: "A", N: "N" };
function rc(s: string): string {
  let o = "";
  for (let i = s.length - 1; i >= 0; i--) o += COMP[s[i]] ?? "N";
  return o;
}

export function summarize(rows: readonly LabelledRow[], dedupeInfo?: { removedSame: number; removedConflicting: number }): DataSummary {
  const n = rows.length;
  const nPos = rows.filter((r) => r.label === 1).length;
  const lens = rows.map((r) => r.sequence.length).sort((a, b) => a - b);
  const seen = new Set(rows.map((r) => r.sequence));
  let rcDup = 0;
  for (const r of rows) {
    const q = rc(r.sequence);
    if (q !== r.sequence && seen.has(q)) rcDup++;
  }
  const groups = overlapGroups(rows.map((r) => r.sequence), 24);
  const size = new Map<number, number>();
  for (const g of groups) size.set(g, (size.get(g) ?? 0) + 1);
  let overlapping = 0;
  for (const g of groups) if ((size.get(g) ?? 0) > 1) overlapping++;
  const overlapFraction = n ? overlapping / n : 0;
  const nonTrain = rows.filter((r) => r.sequence.length !== TRAINING_LENGTH).length;
  const dup = dedupeInfo ?? { removedSame: 0, removedConflicting: 0 };

  const warnings: string[] = [];
  if (n < 40) warnings.push("Fewer than 40 usable rows: too few to fit and test an adaptation (the app will refuse to run).");
  if (Math.min(nPos, n - nPos) < 10) warnings.push("Fewer than 10 examples of one class: cannot be split and evaluated reliably.");
  const posFraction = n ? nPos / n : 0;
  if (n >= 40 && (posFraction < 0.1 || posFraction > 0.9)) warnings.push("Very unbalanced classes: accuracy is a weak measure here; MCC and calibration are reported too.");
  if (nonTrain > 0) warnings.push(`${nonTrain} rows are not ${TRAINING_LENGTH} bp (the model was trained on ${TRAINING_LENGTH} bp windows).`);
  if (dup.removedSame || dup.removedConflicting)
    warnings.push(`${dup.removedSame} exact duplicate rows were dropped and ${dup.removedConflicting} rows with conflicting labels for the same sequence were removed.`);
  if (rcDup > 0) warnings.push(`${rcDup} rows are the reverse complement of another row.`);
  if (overlapFraction > 0.1)
    warnings.push(`${(overlapFraction * 100).toFixed(0)}% of rows share an exact 24-mer with another row. Overlapping rows are kept on the same side of the train/test split so the test is not inflated by near-copies.`);
  return {
    n, nPos, nNeg: n - nPos, posFraction,
    length: { min: lens[0] ?? 0, median: lens[Math.floor(lens.length / 2)] ?? 0, max: lens[lens.length - 1] ?? 0, notTrainingLength: nonTrain },
    exactDuplicates: { sameLabel: dup.removedSame, conflicting: dup.removedConflicting },
    reverseComplementDuplicates: rcDup,
    overlapFraction,
    overlapK: 24,
    warnings
  };
}
