# Evidence figures

Every figure is computed from files already in the repository (prediction CSVs, audited reports, training logs, evidence
JSON). `scripts/figdata.py` recomputes each metric independently with scikit-learn / numpy and **asserts it equals the stored
report** before anything is drawn (MCC, confusion counts, AUROC, AUPRC, the paired v2-vs-v1 deltas and their intervals in
`benchmarks/reports/seed_summary_v2.json`, the dev acceptance delta, quantization Pearson r and agreement, the speed ratios, the engine-versus-tokenizer
token counts, and the 24-mer overlap count 1,649 from `data/DATASET_AUDIT.md`). The frozen test split is never scored again: only existing
prediction files are read. Research use only; this is not a medical device.

Two fine-tuning recipes are compared, identical except for the input format (Unsloth bf16 LoRA r = 32, 2 epochs, lr 2e-4, same prompt template):

* **v2, spaced input** (one token per base, `A C G T ...`): the headline. Test MCC 0.7139 / 0.7127 / 0.7055 over seeds 3407 / 1 / 2, mean 0.711, SD 0.0045. Trained on an A100.
* **v1, raw input** (the DNA as one string): the baseline recipe. 0.6721 / 0.6742 / 0.6783, mean 0.675, SD 0.0031. Trained on an L4.

The same data feeds the interactive charts in the desktop app (Benchmarks tab) through `desktop/resources/benchmarks.json` (schema v3).

## Regenerate

```bash
# from the repository root, inside WSL (numpy, pandas, scikit-learn, scipy, matplotlib; `uv pip install tokenizers` for step 1)
source ~/genelens-venv/bin/activate
python scripts/token_counts.py          # real token counts -> benchmarks/reports/token_counts_v2.json (needs the `tokenizers` package)
python scripts/make_figures.py          # PNG (200 dpi) + SVG into docs/figures/ and benchmarks/figures/ (identical bytes)
python scripts/make_benchmarks_json.py  # in-app chart data -> desktop/resources/benchmarks.json
```

From Windows Bash:

```bash
MSYS_NO_PATHCONV=1 wsl -d Ubuntu-24.04 -- bash -c "source ~/genelens-venv/bin/activate && cd <repo> && python scripts/make_figures.py && python scripts/make_benchmarks_json.py"
```

The scripts are deterministic (fixed bootstrap seed 3407, no timestamps in the outputs; two runs give byte-identical files). A missing optional file is skipped with a
message and drawn on the next run once it appears. `desktop/tests/bench_measured.test.ts` fails if `benchmarks.json` no longer equals the report files.

### The hardware-matched control (picked up automatically)

v2 was trained on an A100 and v1 on an L4. The control, the v1 recipe retrained on an A100 and scored once as `tuned_raw_a100_test`, is read from
`benchmarks/predictions/hf/tuned_raw_a100_test_predictions.csv` **and** `benchmarks/reports/hf/tuned_raw_a100_test_metrics.json`. When both exist every script and the app show its
result with paired bootstrap intervals computed from the prediction files (2,000 stratified resamples, seed 3407, the same function as `ml/evaluation/seed_summary_v2.py`); when either is
missing they say "control pending" and no number is shown or guessed. In the files bundled now the control is **present**: MCC 0.6794 [0.659, 0.697]; v2 minus control on the same A100
+0.0345 [+0.0207, +0.0488]; control minus the L4 run +0.0073 [-0.0032, +0.0178] (no detectable hardware effect; one control seed).

## 1. Test MCC with 95% intervals, every system

![Test MCC for every system](figures/fig01_test_mcc.png)

Zero-shot Qwen3-4B 0.092; fine-tuned on raw input 0.675 (mean of three seeds); on spaced input 0.711. Paired, pooled over seeds, v2 minus v1 is +0.036 [+0.024, +0.048]; the weakest v2 seed minus the strongest v1 seed is +0.027 [+0.013, +0.043]. v2 sits at the upper end of the published 0.64-0.73 band (about 81% of the way up it), not clearly above it. The dashed line marks each recipe's mean; the hardware-control row is drawn from the control files (or as "control pending").

## 2. ROC and precision-recall curves

![ROC and precision-recall](figures/fig02_roc_pr.png)

v2 AUROC 0.934 / AUPRC 0.930, v1 0.916 / 0.916, 1-6-mer baseline 0.860 / 0.863, GC baseline 0.725 / 0.765, zero-shot 0.609 / 0.584. v1 and v2 curves are close; MCC (figure 1) carries the size of the gain.

## 3. Calibration and score distribution

![Reliability diagram and score histogram](figures/fig03_calibration.png)

v2 is **better calibrated than v1** on this in-distribution split: ECE 0.015 vs 0.025 and Brier 0.103 vs 0.117 (constant 0.5 gives 0.250). Both scores are softmaxes over two tokens, not probabilities, and nothing here shows the calibration holds off-distribution.

## 4. Confusion matrices

![Confusion matrices](figures/fig04_confusion.png)

v2: 416 false positives and 431 false negatives on 5,920 windows (recall 85.5%, specificity 85.9%); v1: 416 and 557 (recall 81.2%). The gain is mostly fewer missed promoters. The shipped GGUF Q5_K_M is the v1 model.

## 5. Seed-to-seed spread

![Seed spread](figures/fig05_seed_spread.png)

v1 0.675 ± 0.003, v2 0.711 ± 0.0045 (sample SD of three seeds each; rough). The lowest v2 seed is above the highest v1 seed. The zoomed panel is labelled as not starting at zero. Runs of one recipe agree on 94.4-95.8% of windows; v2 and v1 with the same seed agree on 91.1-91.5%.

## 6. Quantization parity

![Quantization parity](figures/fig06_quant_parity.png)

v1 only: HF and GGUF logits correlate at r >= 0.9990 for all five files on all 5,920 test windows (agreement 98.4-99.5%); Q4_K_M is the least faithful.

![v2 quantization](figures/fig06b_quant_parity_v2.png)

v2 exists as **Q5_K_M only**, so no five-file panel is drawn. Its parity was checked on **300 dev rows** (not the test split): agreement 98.67% (296/300), logit r 0.9994 on the training-VM CPU check (recomputed here from the two CSVs) and 0.9995 in the app's Windows engine on 300 stratified rows. With n = 300 the agreement interval is roughly +-1.3 points, so only "clears the 98% bar" is supported.

## 7. Training and evaluation loss

![Training curves](figures/fig07_training_curves.png)

Both recipes train smoothly; final dev loss is 0.376-0.379 for v1 and 0.328-0.329 for v2. v1's dev loss is still edging down at epoch 2, v2's has flattened. Longer training was not tried. The loss is cross-entropy on the same label token but the inputs differ, so the MCC comparison, not the loss, is the evidence for the gain.

## 8. Negative controls (shuffled / reverse-complement / N-substituted / trimmed)

![Negative controls](figures/fig08_controls.png)

120 dev rows (shipped-format Q5_K_M GGUF of each recipe). Shuffling bases drops v2 to 0.250 and v1 to 0.349, near what composition alone gives (GC baseline 0.36). **v2 degrades more on off-length input**: trimmed to 60 bp MCC 0.455 vs 0.567 for v1, and v2 keeps its own call on only 74% of rows vs 88%. Reverse complement (0.430 vs 0.519) and 5% N (0.691 vs 0.624) are informational; the subset is small and the intervals wide.

## 9. Where it fails: the in-distribution caveat

![Where it fails](figures/fig09_where_it_fails.png)

1,649 of 5,920 test windows (27.9%) share an exact 24-mer with training. v2's edge over v1 is on windows unlike the training set (MCC 0.76 vs 0.71 with no shared 24-mer); with 16 or more shared 24-mers it is not better (0.48 vs 0.52, intervals overlap). Overlap does not inflate the score, but "no shared 24-mer" is not proof of generalisation to new loci or species. MCC is undefined above 80% GC, where 98% of windows are promoters.

## 10. Engine stability under load

![Engine stress](figures/fig10_engine_stress.png)

The v2 Q5_K_M engine passed all 28 stress checks, served 150 sustained requests with no errors and flat memory (4,059 MB), fits a 2,000 bp input in 2,040 tokens inside the 4,096-token slot, and scored 3.8 s per window in its single run (shared machine). v1 passed 23 of 23 with 300 requests. Absolute latencies of the two runs are not comparable; use the dedicated speed ratio (figure 12).

## 11. Local adaptation (workstream C)

`benchmarks/reports/adaptation_eval.json` now exists and its schema is owned by workstream C; no static figure is drawn from it here. The app bundles its summary (curves omitted) and lists its top-level values.

## 12. What changed: the same window as raw vs spaced input

![What changed](figures/fig12_what_changed.png)

Real token counts from `scripts/token_counts.py` (the `tokenizers` library on the tokenizer saved with the v2 adapter): the example window is 75 prompt tokens raw (35 irregular DNA pieces of 1-3 bases) and 110 spaced (70, one per base). Over all 5,903 dev windows the raw prompt is 76.7 tokens on average (range 67-84, 1.91 bases per DNA token), the spaced prompt always 110 (1.43x). These agree with the engine-reported medians (77 and 110). Measured CPU time per window is 1.21x (range 1.11x-1.36x over two back-to-back pairs on a shared machine). **Hypothesis, not tested:** byte-pair merging cuts a motif into different pieces at different offsets, one token per base gives a stable alphabet; no ablation separates this from other effects of the longer prompt.

## 13. What did not work

![What did not work](figures/fig13_what_did_not_work.png)

Both studies were run on the **v1** model and not repeated for v2. (A) 1,000 dev rows: putting exemplars in the prompt or blending in a kNN vote lost MCC in every arm that was run, all intervals excluding 0 (random k = 4: -0.299 to -0.260; nearest-neighbour k = 2: -0.109 [-0.148, -0.067]; blends -0.267 to -0.190; model alone 0.658). The k = 4 prompts also exceed the training length. Not run: the base-model arm, random k = 2/8/16, nearest-neighbour k = 8/16. (B) The k-mer pre-filter at its pre-registered operating point (80% of windows kept) saves 21.0% of the model's work for -0.0028 MCC [-0.0072, +0.0017]; keeping fewer windows loses accuracy fast (50% kept: -0.043). A trade-off, not a free gain.

## 14. Hardware control

![Hardware control](figures/fig14_hardware_control.png)

Pending-aware: shows "pending" until the control files exist, then the paired result (see above).

## Notes on honesty

* Intervals are stratified bootstrap 95% CIs from the audited reports; the v1 primary run's interval is the one in `final_comparison.json` ([0.653, 0.691]), its per-run report holds a second bootstrap of the same rows ([0.652, 0.690]). Per-slice intervals in figure 9 use a 1,000-resample percentile bootstrap; paired deltas use 2,000 stratified resamples.
* The literature band in figure 1 is copied from `research/GENOMICS_RESEARCH.md` (third-party results, protocols differ); it is context, not a measurement of this project.
* Every benchmark here is in-distribution (27.9% of test windows share a 24-mer with training). Three seeds per recipe: the SDs are rough, and the paired intervals resample test rows only, not training runs.
* Figure 5's zoomed panel and figure 7's dev-loss panel are explicitly labelled as not starting at zero; every MCC bar axis starts at zero.
* The 300-point curves in the app are down-sampled by arc length; areas quoted come from the full curves.
* `desktop/resources/benchmarks.json` keeps every field older readers use (`tuned*` ids are the v1 recipe) and adds `models`, `pairedV2`, `calibrationV2`, `parityV2`, `controlsV2`, `didNotWork` and the `tuned_v2*` systems; `measured: true` has its old meaning.
