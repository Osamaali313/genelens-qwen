/**
 * CSV cell encoding for exported results.
 *
 * FASTA record IDs come from user-supplied files, so a header such as ">=HYPERLINK(...)" would otherwise become a
 * live formula when the CSV is opened in Excel/LibreOffice/Sheets ("CSV injection"). Cells that begin with a
 * formula trigger character are prefixed with a single quote, and RFC 4180 quoting is applied for commas, quotes
 * and line breaks.
 */
const FORMULA_TRIGGER = /^[=+\-@\t\r]/;

export function csvCell(v: unknown): string {
  let s = v === null || v === undefined ? "" : String(v);
  if (typeof v !== "number" && FORMULA_TRIGGER.test(s)) s = `'${s}`;
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}
