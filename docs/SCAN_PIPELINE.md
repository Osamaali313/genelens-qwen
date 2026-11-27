# Long-sequence scan pipeline (prototype)

Workstream F. Research use only. Every number is either measured and cited, or labelled as an estimate.

GeneLens is a specialist: one fine-tuned model that does one job (70 bp human core-promoter windows, promoter-like or not), not a
general chatbot. The mission this prototype serves is a pipeline that accepts sequences **longer than 2,000 bp** (genes, loci,
contigs) for genetic encoding and decoding at scale. The model only ever saw 70 bp windows, so the prototype does the honest
thing: it cuts any sequence into 70 bp windows, scores each through the existing engine, and shows the result along the sequence.
It is a prototype of that pipeline, **not** a validated genome-scale annotator.

## Architecture

```
paste / FASTA (16 MB cap in main) --> parse records --> cleanSequence (upper-case, strip digits and whitespace, non-ACGTN -> N, counted)
   --> tileWindows (70 bp, stride 70/35/17/10, last window right-aligned) --> windowStats (GC, N fraction) --> initialStatus (N skip)
   --> optional Fast screen prefilter (skip, counted) --> ScanRunner: chunks of 1,000 windows through the EXISTING batch IPC
   --> per-window typed arrays --> aggregateTrack (mean / max per base) + callRegions --> track, regions table, exports
```

| Piece | File | Notes |
|---|---|---|
| Tiling, coordinates | `desktop/src/shared/scan/tiling.ts` | pure; property-tested against a naive reference |
| N handling, GC, cleaning | `shared/scan/windows.ts` | typed arrays, no per-window objects |
| Smoothing | `shared/scan/track.ts` | O(L + n) sliding mean / monotonic-deque max |
| Region calling | `shared/scan/regions.ts` | merge windows >= threshold; start/end/max/mean/nWindows |
| Cost, caps | `shared/scan/plan.ts` | window counts, time range, 20,000 / 100,000 caps |
| Exports | `shared/scan/export.ts` | BED6, regions CSV, bedGraph, per-window CSV |
| Runner | `shared/scan/runner.ts` | chunking, progress, ETA, cancel, resume; backend injected, no Electron import |
| Viewport maths | `shared/scan/view.ts` | zoom, pan |
| Session store | `renderer/components/scanStore.ts` | survives leaving the view; a scan keeps running on another tab |
| UI | `renderer/views/Scan.tsx`, `components/ScanTrack.tsx` | genome-browser style SVG track |
| Prefilter hook | `ScanOptions.prefilter`, `components/prefilterLoader.ts` | workstream H's `shared/scan/prefilter.ts` |

No IPC, preload, `ipc.ts` or main-process file was changed. The scan uses `runBatch`, `cancelBatch` and `onBatchProgress` as they
are. The IPC schema caps one batch call at 5,000 items; the runner sends 1,000 per call and never more.

## Coordinate conventions

* Internal, tests, BED and bedGraph exports: **0-based, half-open** `[start, end)`. A 70 bp window at start `s` covers bases
  `s .. s+69`, `end = s+70`.
* Displayed to the user (regions table, track axis, "Viewing a to b"): **1-based, inclusive** `[start+1, end]`.
* CSV exports carry both (`start_0based, end_0based_exclusive, start_1based, end_1based_inclusive`).
* The `-` strand means the reverse complement of the same forward interval was scored; its coordinates are the forward interval.

## Windows

`windows per record = ceil((length - 70) / stride) + 1` (0 when the record is shorter than 70 bp: refused with a message, never
padded). The final window is right-aligned (`start = length - 70`), so no base is dropped when `(length - 70)` is not a multiple of
the stride. With stride 70 and a length that is not a multiple of 70 the last two windows overlap. A 2,100 bp sequence has 59
windows at stride 35 and 30 at stride 70. At most one extra window versus a floor-based tiling.

## Cost and caps

* Before running, the Scan view shows windows (per strand and total), windows skipped for N or by the prefilter, windows the model
  will score, and a **time range**. The documented per-window time is 2.8 s (`releases/evidence/windows/engine_eval_q5km_tuned.json`,
  `msPerSeq` 2810, 200 dev sequences, 4 CPU threads) to 4.8 s (a later run on a loaded machine, reported by the project lead; no
  evidence file is bundled for the 4.8 s figure). Once a scan has run in the session, the measured s per window replaces the
  guess for the next prediction and is shown next to the range.
* **Default cap 20,000 windows per scan** (all records and strands together). Above it the scan does not start; the message says
  nothing is truncated and offers "Raise the cap...", which needs a second, explicit confirmation showing the predicted time.
  **Hard maximum 100,000 windows.** Above that the input is refused with the same kind of message (larger stride, no
  reverse-complement pass, or split the input). Nothing is ever silently truncated.
* The reverse-complement pass is a separate, explicit option and doubles the window count and the time.

## N handling and non-ACGT characters

Windows with more than a set fraction of N (default 5%, the level of the measured 5%-N control; options 0% and 10%) are skipped,
counted, shown in the cost card, the progress card and the per-window CSV (`skipped_n`). Characters outside A/C/G/T/N (IUPAC codes
such as R or Y, U, gaps) are turned into N and counted in a notice. Lower-case (soft-masked) input is upper-cased.

## Regions and the threshold

A window is "above" when its score is `>= threshold`. Neighbouring above-windows merge into a region when `start <= region end +
mergeGap` (default 0: overlapping or touching windows form one contiguous run of bases). A region's span is the union of its
windows; `maxScore`, `meanScore` and `nWindows` are over its above-threshold windows. Regions narrower than `minWidth` (default 70)
are dropped. With `max` aggregation and `mergeGap = 0` the called regions are exactly the runs of bases whose track value is at or
above the threshold (tested). **The score is an uncalibrated model preference; the default 0.5 is a starting point, not a
calibrated cut-off.** On the balanced benchmark the shipped model at 0.5 had precision 0.85 and recall 0.82 (Q5_K_M confusion
matrix in `benchmarks.json`), and 14.3% of non-promoter windows scored 0.5 or higher. A genome scan has far fewer promoters, so
precision will be much lower there (H's analytic re-weighting: precision at 80% recall is 0.862 / 0.410 / 0.113 / 0.030 at 50% /
10% / 2% / 0.5% promoter prevalence, `benchmarks/reports/prefilter_eval.md`, valid only if genomic background behaves like the
GUE negatives, which is unmeasured). Treat calls as candidates for follow-up, never as annotations.

## Exports (renderer-built, no IPC)

The existing `exportResults` IPC accepts only rows of `{id, length, gc, label, p1, note}` (csv/json, at most 5,000 rows), which
cannot carry BED or 100,000 per-window rows, and this workstream may not add IPC. Exports are therefore built in the renderer and
offered as a download (`Blob` + anchor; in Electron this opens the native save dialog; `blob:` URLs are allowed by the offline
guard and never leave the process).

* **Regions BED**: BED6, 0-based half-open; the score column is `round(1000 x maxScore)` because BED needs an integer 0..1000.
* **Regions CSV**: full-precision scores, both coordinate systems.
* **bedGraph**: the per-base aggregated track, run-length encoded. This is a deliberate deviation from "per-window scores as
  bedGraph": overlapping windows (any stride below 70) would produce overlapping intervals, which is not a valid bedGraph and is
  rejected by tools such as bedGraphToBigWig. The per-window scores are in the CSV.
* **Per-window CSV**: one row per window and strand with status (`scored`, `skipped_n`, `skipped_prefilter`, `error`, `not_scored`),
  model score (empty when not scored), prefilter score (when the Fast screen is on). Record names pass through the existing
  CSV-injection guard (`shared/csv.ts`).

## Fast screen (workstream H prefilter), opt-in, default off

Interface: `ScanOptions.prefilter?: { id, scoreWindow(seq), threshold }`; windows below the threshold are not sent to the model
and are reported as skipped by prefilter. The Scan view loads H's `prefilter.json` through Vite (bundled into the renderer, no
IPC, offline), validates it with H's schema and integrity checksum, and hides the toggle if validation fails. Only the
pre-registered preset (keep 80%, threshold 0.10323) is offered. Measured (test split, one final evaluation, from the file and
`docs/PREFILTER_CASCADE.md`): 21.0% of model work skipped, 95.7% of true promoters kept, end-to-end MCC -0.003 [-0.007, +0.002].
More aggressive presets are not offered (keep 60%: -0.0155 MCC, a clear loss; keep 20%: 36.9% of true promoters kept). It does
not improve precision at low prevalence, and the larger low-prevalence saving (about 38% at 0.5%) assumes an unmeasured genomic
background. Skipped windows are counted separately, hatched in the track, named in the track read-out and marked
`skipped_prefilter` in the CSV; they are never shown as a score of zero. The k-mer model was not measured on reverse-complement
windows. Not done: "re-score skipped windows with the full model" for a chosen region (a resume with the prefilter off).

## Throughput

All timings are wall clock on the development machine (Windows 11, i5-10400H, 4 engine threads, Q5_K_M tuned model). **Other processes
(editors, browsers) were using the CPU during the real-engine runs; one load reading taken during run 1 showed 90%, which includes
the scan itself, so these numbers are likely on the slow side of what the hardware can do. The load was not controlled.**

| What | Result | Source |
|---|---|---|
| Documented single-sequence speed | 2.8 s per window (4 threads, idle machine) | `releases/evidence/windows/engine_eval_q5km_tuned.json` |
| Real scan, 2,100 bp = 59 windows at stride 35, Resume leg (49 windows) | **5.4 s, 4.2 s and 5.0 s per window** in three separate e2e runs (wall clock) | `tests/e2e/scan.e2e.mjs`, `releases/evidence/windows/scan_e2e.json` (last run), the earlier runs in this report |
| Live speed readout in the same runs | 3.5 s to 10.1 s per window over the last ~20 results (it moved with machine load) | the Speed field of the progress card |
| Whole 59-window scan including a cancel, a 3 s pause and a resume | 252 s to 344 s (4.2 to 5.7 min) in the three runs | same |
| Predicted before running | 2.8 to 4.7 min (range 2.8 to 4.8 s per window) | cost card; the measured runs were at or above the top of this range |
| Real window, 3.5 Mbp = 100,000 windows, **planning only (no scoring)** | prepared in 1.2 to 1.4 s; the renderer answered a round trip in 2 ms; the cap message and the two-step raise appeared | e2e |
| Pure logic with an instant fake engine, 100,000 windows (3,500,035 bp) | load 55 ms, 100 chunked batch calls 180 ms, per-base track 42 ms, regions 4 ms (12,480 regions on random scores), all four exports 690 ms; longest event-loop gap while results streamed in: 13 ms; typed per-window arrays 1.7 MB | `tests/scan_runner.test.ts` (printed line `[scan-100k]`) |

Largest scan actually run through the real engine: **59 windows** (the 2,100 bp scan), plus three smaller ones (19, 4 and 19
windows). Scoring 100,000 windows through the real engine was **not** run: at the measured 4.2 to 5.4 s per window it would take
about 117 to 150 hours. So "the renderer stays responsive with 100,000 windows" is measured for planning and for the pure
pipeline with a simulated engine, not for a 100,000-window live scan; the live path is the same chunked batch call with 2 results
per few seconds, which the 59-window run exercised.

Projection, labelled as arithmetic and not as measurements (windows x per-window time):

| Windows | at 2.8 s | at 4.8 s | at 5.4 s (slowest measured resume leg) |
|---|---|---|---|
| 59 (2,100 bp, stride 35) | 2.8 min | 4.7 min | 5.3 min |
| 1,000 | 47 min | 80 min | 90 min |
| 20,000 (default cap) | 15.6 h | 26.7 h | 30 h |
| 100,000 (hard maximum) | 77.8 h | 133 h | 150 h |

With the optional Fast screen (21.0% of windows skipped on the balanced benchmark), subtract that share from the model time; the
saving on real genomic background is unmeasured.

## Honest limits

* **Not validated at genome scale.** The model was trained and tested on balanced 70 bp windows (50% promoters). Scan scores on
  real sequence are untested; expect many false positives. Scores are uncalibrated model preferences.
* The engine is CPU-only. At 2.8 to 4.8 s per window, 1,000 windows take about 47 to 80 minutes and the largest allowed scan
  (100,000 windows) about 78 to 133 hours. It is a prototype, not a throughput claim.
* Windows are scored independently; no long-range context, no gene model, no strand logic beyond the explicit reverse-complement
  pass (the model is not strand-invariant: reverse-complement MCC 0.519 vs 0.651 on a 120-window control).
* Calls near sequence ends use right-aligned windows, so the last window overlaps its neighbour more than the stride implies.
* Identical windows (repeats, low-complexity DNA) are scored again each time; there is no de-duplication or caching yet.
* The track recomputes at most once per second while a scan runs; the renderer holds typed arrays, not per-window objects (about
  17 bytes per window plus 4 bytes per base per displayed track).

## Scale roadmap (planned, not implemented)

1. **Throughput**: GPU offload and a larger, batched engine (the shipped engine is CPU-only, two parallel slots); window
   de-duplication; a result cache keyed by window hash.
2. **Better triage**: a prefilter validated on real genomic background (the open question above), strand-aware, replacing the
   k-mer screen; the model's own cheaper first-pass layer.
3. **Streaming ingestion**: scan from a file on disk in a worker (no 16 MB paste/read limit, no 100,000-window cap), resumable across
   app restarts, with results written incrementally.
4. **A calibrated long-range model**: scores that mean something at low prevalence, a context longer than 70 bp, and more tasks
   (transcription-factor binding, splice sites, epigenetic marks) in a multi-task research model (dev-evaluated only, not in the app; see benchmarks/reports/multi_STATUS.md).
5. **Validation**: a genomic negative set and an independent locus set, so precision and recall at realistic prevalence are measured
   rather than re-weighted.
