/**
 * Export text builders (pure, no I/O). The renderer offers the result as a file download.
 *
 *  - Regions BED: BED6, 0-based half-open (internal == exported). The BED score column must be an integer 0..1000, so it
 *    is the region's max window score x 1000 rounded; full-precision scores are in the regions CSV.
 *  - bedGraph: the per-base aggregated track, run-length encoded so intervals never overlap (overlapping windows would
 *    make an invalid bedGraph that tools such as bedGraphToBigWig reject). Bases without a score are omitted.
 *  - CSV: one row per window with 0-based half-open AND 1-based inclusive coordinates; record names go through csvCell.
 */
import { csvCell } from "../csv";
import type { Region } from "./regions";
import { toDisplayRange } from "./tiling";
import { Status, type Strand } from "./types";

/** First whitespace-delimited token of a FASTA header, tabs/spaces made safe for tab-separated BED. */
export function sanitizeChrom(name: string): string {
  const tok = name.trim().split(/\s+/)[0] ?? "";
  const safe = tok.replace(/[\t\r\n]/g, "_");
  return safe.length ? safe : "sequence";
}

export function regionsToBed(chrom: string, regions: Region[], strand: Strand): string {
  const c = sanitizeChrom(chrom);
  return regions
    .map((r, i) => [c, r.start, r.end, `GeneLens_region_${i + 1}`, Math.min(1000, Math.max(0, Math.round(r.maxScore * 1000))), strand].join("\t"))
    .join("\n") + (regions.length ? "\n" : "");
}

export interface RegionRow { record: string; strand: Strand; region: Region }

export function regionsToCsv(rows: RegionRow[]): string {
  const head = "record,strand,start_0based,end_0based_exclusive,start_1based,end_1based_inclusive,width_bp,max_score,mean_score,n_windows";
  const body = rows.map(({ record, strand, region: r }) => {
    const d = toDisplayRange(r.start, r.end);
    // Only the user-supplied record name needs CSV-injection protection; csvCell would turn the "-" strand into "'-".
    return [csvCell(record), strand, r.start, r.end, d.first, d.last, r.end - r.start, r.maxScore.toFixed(6), r.meanScore.toFixed(6), r.nWindows].join(",");
  });
  return [head, ...body].join("\n") + "\n";
}

/** bedGraph of a per-base track: consecutive bases with an identical value (to 6 decimals) become one interval. */
export function trackToBedGraph(chrom: string, track: Float32Array): string {
  const c = sanitizeChrom(chrom);
  const lines: string[] = [];
  let runStart = -1;
  let runVal = "";
  const close = (end: number) => {
    if (runStart >= 0) lines.push(`${c}\t${runStart}\t${end}\t${runVal}`);
    runStart = -1;
  };
  for (let p = 0; p < track.length; p++) {
    const v = track[p]!;
    if (Number.isNaN(v)) { close(p); continue; }
    const s = v.toFixed(6);
    if (runStart >= 0 && s === runVal) continue;
    close(p);
    runStart = p;
    runVal = s;
  }
  close(track.length);
  return lines.length ? lines.join("\n") + "\n" : "";
}

const STATUS_NAME: Record<number, string> = {
  [Status.Pending]: "not_scored",
  [Status.Scored]: "scored",
  [Status.SkippedN]: "skipped_n",
  [Status.SkippedPrefilter]: "skipped_prefilter",
  [Status.Error]: "error"
};

export interface WindowRows {
  record: string;
  strand: Strand;
  window: number;
  starts: ArrayLike<number>;
  scores: ArrayLike<number>;
  status: ArrayLike<number>;
  gc: ArrayLike<number>;
  nFraction: ArrayLike<number>;
  prefilterScore?: ArrayLike<number> | null;
}

export const WINDOW_CSV_HEADER =
  "record,strand,window_index,start_0based,end_0based_exclusive,start_1based,end_1based_inclusive,gc_fraction,n_fraction,status,model_score,prefilter_score";

/** One CSV line per window. Header only once per file: pass the lines of several blocks to `windowsToCsv`. */
export function windowRowsToLines(w: WindowRows): string[] {
  const out: string[] = new Array(w.starts.length);
  const rec = csvCell(w.record);
  for (let i = 0; i < w.starts.length; i++) {
    const s = w.starts[i]!;
    const sc = w.scores[i]!;
    const g = w.gc[i]!;
    const pf = w.prefilterScore ? w.prefilterScore[i]! : Number.NaN;
    out[i] = [
      rec, w.strand, i, s, s + w.window, s + 1, s + w.window,
      Number.isNaN(g) ? "" : g.toFixed(4), w.nFraction[i]!.toFixed(4), STATUS_NAME[w.status[i]!] ?? "unknown",
      Number.isNaN(sc) ? "" : sc.toFixed(6), Number.isNaN(pf) ? "" : pf.toFixed(6)
    ].join(",");
  }
  return out;
}

export function windowsToCsv(blocks: WindowRows[]): string {
  const lines: string[] = [WINDOW_CSV_HEADER];
  for (const b of blocks) for (const l of windowRowsToLines(b)) lines.push(l);
  return lines.join("\n") + "\n";
}
