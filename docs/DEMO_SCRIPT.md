# Demo script (2 to 3 minutes)

Record on the machine that will run the app, with Wi-Fi OFF (airplane mode) so "runs locally" is visible. Use the installed
app and the recommended (spaced-input) model. Read numbers from the on-screen Benchmarks tab and the README; do not improvise
figures. Pace: this is about 400 words; the Scan step is pre-computed to avoid dead air (see the checklist).

**One-sentence story:** a specialist for exploring genomic sequence, fine-tuned and measured honestly, running entirely on your
computer, and a prototype of a long-sequence pipeline.

| Time | Screen | Say |
|---|---|---|
| 0:00-0:15 | The app's empty Analyze view with the "Why GeneLens" card; the Offline pill visible | "GeneLens is a specialist for exploring DNA, not a chatbot. A general language model, given this task, scores 0.09 on our metric, near chance. After fine-tuning it scores 0.71. It runs entirely on this laptop, and I'm offline right now." |
| 0:15-0:35 | Models tab | "It's a LoRA fine-tune of Qwen3-4B-Base exported to GGUF. The app verifies its SHA-256 on every load and reads a small manifest so it always uses the right input format." Point at "Input format: spaced". |
| 0:35-1:00 | Analyze: paste a 70 bp sequence, send | Result card: label, score, latency. "The score is a model preference, not a calibrated probability." Open the Composition tab (GC content, deterministic). Press "Score the reverse complement": "strand invariance isn't assumed, so it's an explicit second step." |
| 1:00-1:30 | Scan tab: paste a 2,100 bp sequence, show the cost panel, then the finished result | "Beyond 70 bp, the Scan view tiles any length into windows. It tells you the cost before it runs: 59 windows, a few minutes on a CPU." Show the track, called regions, export a BED file. Say plainly: "In a real genome scan most of these calls would be false positives, and on a CPU this is minutes, not genome scale: that is the roadmap." |
| 1:30-1:55 | Learn tab (or the Analyze feedback row) | "The model never changes its weights, but it can learn from your corrections: calibration, a learned head, nearest labelled examples. It adopts a change only if it beats the original on held-out data, otherwise it says so. On the benchmark's own data it correctly adopts nothing." |
| 1:55-2:35 | Benchmarks tab: MCC bars, the hardware-control chart, the "where it fails" chart | "Three seeds each: 0.675 with the original input format, 0.711 with one token per base. We pre-registered that change, and a control on the same GPU shows the gain is the input format. It sits at the upper end of published specialists, not above. Here is where it is weak." |
| 2:35-2:50 | Privacy and scope tab, then the repo page | "Research use only. The app blocks all non-local network traffic; the engine listens only on localhost." Show the adapter, GGUF, README and tests links. |

## Checklist before recording

* Installed build (not the dev tree), model imported, status "Engine ready", Wi-Fi off.
* Record at 1280x820 or larger; hide notifications.
* Pre-run the 2,100 bp scan once so the result is ready; record the cost panel, press Start, then cut to the finished track
  (a live scan takes about 3 to 6 minutes on a 4-thread CPU). Do not edit the numbers on screen.
* Use your own or synthetic sequences for the demo (do not display or redistribute GUE rows).
* Have `desktop/resources/benchmarks.json` bundled (the Benchmarks tab shows "measured").
* Say the caveats out loud once: in-distribution benchmark, upper end of the published band (not above), scores uncalibrated,
  frontier chat models were not tested.
