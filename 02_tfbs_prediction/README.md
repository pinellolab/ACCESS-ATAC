# 02_tfbs_prediction

This directory contains two analyses that use the same ENCODE peak panel.

- **Steps 01–06** train and evaluate sequence and accessibility classifiers.
- **[Steps 07–12](#footprints)** implement the workflow in Figure 2i and reproduce panels j–l using matched ATAC and ACCESS footprint scores. They share the download step with the classifier and do not require model training.

## CNN classification

For each (cell type, TF) pair, a classifier separates ChIP-seq peaks from matched
background. The same model is then retrained with different inputs, set by `--assay`:

- `seq` — one-hot sequence only
- `accessatac_tn5` — sequence + Tn5 insertions
- `accessatac_dddss` — sequence + deaminase edits
- `accessatac_both` — sequence + both tracks

Everything else stays fixed, so any difference comes from the signal.

The classifier is bundled in [`model/`](model/).

### Running the classifier

Follow [INSTALLATION.md](../INSTALLATION.md) for the `access` environment and PyTorch. Start from the root after completing 01 through step 06. The ENCODE panel is self-contained. The optional `ACCESS_ATAC_CHIP_DIR` setting reuses an existing peak directory.

```bash
conda activate access
# Alternatively run 01_download_peaks.ipynb once.
python 02_tfbs_prediction/download_peaks.py
python check_inputs.py --inputs tfbs --tools tfbs
for step in 02_submit 03_submit; do
  for i in {0..773}; do
    bash "02_tfbs_prediction/$step.sh" "$i" || break 2
  done
done
# Stop on any failed task. Check both cell lines before starting training.
bash 02_tfbs_prediction/04_train.sh
# Run 05_eval.ipynb and 06_plot_curve.ipynb in order with the access kernel.
```

Both array wrappers index the same metadata CSV. Index 0 refers to its first data row. The standard range covers 774 ENCODE files. Each array must finish before starting the next. A custom panel uses the same TSV fields and its own output directory. The default classifier runs on CUDA device 0. Set `ACCESS_ATAC_CUDA=-1` for CPU. The split is [fold_0.json](../03_accessbpnet/fold_0.json).

Outputs are under `RESULTS/02_tfbs_prediction`. The key evaluation file is `05_eval/<cell>/precision_at_recall.csv`.

### Classifier scripts

**`01_download_peaks.ipynb`** — calls the same downloader as the CLI. It validates cached files, restores sorted BED records using the archived tie order, and publishes the metadata file after all checksums match.

**`02_create_labels.py`** — builds labels for one TF. Positives are 256 bp windows on
narrowPeak summits. Negatives are random regions matched to the positives on count,
chromosome, width and GC content. GC matching matters: without it a model can score well
on base composition alone. Output is a TSV of `chrom start end label`. Seed 42.

**`02_submit.sh`** — SLURM array wrapper for step 02. Builds its task list by reading the metadata CSV. Exits quietly if the array index is past the end, so
`--array=0-773%50` just needs to be large enough.

**`03_prepare_data.py`** — turns labels into model input. One-hot encodes the 256 bp
sequence and extracts the two ACCESS-ATAC tracks, each `log1p`-transformed. Splits into
train/valid/test **by chromosome** using `fold_0.json`, so no test region shares a
chromosome with training data. Writes one npz per split.

**`03_submit.sh`** — array wrapper for step 03. Uses the same task list as `02_submit.sh`.

Both steps reuse existing output. Check for partial files after an interrupted job before resubmitting.

**`04_train.sh`** — trains every TF × assay combination by calling `model/train.py`. Skips
combinations that already have a prediction CSV. Four models per TF run sequentially in
one job, so this is slow; the script asks for 120 hours. The default Slurm job requests a GPU.

**`05_eval.ipynb`** — reads the test predictions. Computes precision–recall curves, AUPR,
and **precision at fixed recall** (0.01–0.4). Precision at low recall is the metric that
matters here, because binding sites are rare. Writes per-TF CSVs and plots.

**`06_plot_curve.ipynb`** — redraws the curves for `recall ≤ 0.2`, one figure per TF, with
a fixed colour per assay.

### The model

`model/` holds the classifier.

**`model/seq_encoder.py`** — `SeqEncoder`, the sequence branch. A stem convolution, then
four conv/BatchNorm/ELU/MaxPool blocks. Each block halves the sequence length and has a
residual 1×1 convolution. A 256 bp input becomes a `(B, 16, 1, 16)` embedding.

**`model/model.py`** — `ACCESSNet`. Each signal track is projected by a small MLP and
**added** to the sequence embedding. An MLP head then emits one logit. Addition keeps the
head's input size fixed no matter how many tracks are given, which is why all four assays
share one architecture. `forward()` takes at most two tracks. Also defines an unused
`AttentionBlock`.

**`model/train.py`** — the entry point. `BCEWithLogitsLoss`, Adam (lr 3e-4, weight decay
1e-4), `ReduceLROnPlateau`, early stopping after 10 epochs without improvement. Writes the
best checkpoint, a loss curve, test predictions and a PR curve. `peak_len` is hard-coded
to 256.

**`model/dataset.py`** — `ChromatinAccessibilityDataSet` and `get_dataloader()`.

**`model/utils.py`** — `set_seed()`, `one_hot_encode()`, `pad_and_split()`, `random_seq()`.

`train.py` imports its siblings by bare module name, which resolves inside `model/`.
`04_train.sh` runs it as `python model/train.py`, so keep the five files together.

### Architecture diagram

`network/accessnet.pdf` draws the network. `network/accessnet.tex` is the TikZ source;
rebuild with `pdflatex accessnet.tex`. The diagram was checked against the model and
matches.

It labels the two inputs "ATAC signal" and "ACCESS signal". Here *ATAC* means the Tn5
readout and *ACCESS* the deaminase readout of the same library. Both are ACCESS-ATAC
tracks. Neither is conventional ATAC-seq.

<a id="footprints"></a>

## Figure 2i–l · Motif-independent footprinting

This branch uses the ATAC (Tn5 insertion) and ACCESS (DddSs editing) readouts of the **same ACCESS-ATAC libraries**. It shares the ENCODE manifest with the classifier. It runs independently of steps 02–06, the CNN training split and motif matching.

### Inputs and run order

Follow the [TOBIAS installation instructions](../INSTALLATION.md#tobias-footprinting). Run the following from the checkout root, with the same environment overrides for every step. Prepare the [bulk inputs](../01_process_access/README.md) through filtering (02), subsampling (05), unextended ACCESS counts (06 tasks 6 and 7) and filtered peak calling (10). The ENCODE ATAC control BAMs required by the bulk preparation scripts are not used in the footprint comparison.

| Required input | Location |
|---|---|
| Indexed BAM, no additional Tn5 shift | `RESULTS/01_process_access/05_subsample/<cell>.accessatac.bam` and `.bam.bai` |
| Unshifted, unextended per-nucleotide edit counts | `RESULTS/01_process_access/06_bam2bw_access_atac/<cell>_access_noext.bw` |
| Common peak regions | `RESULTS/01_process_access/10_call_peaks/<cell>_accessatac_peaks.filtered.narrowPeak` |
| Genome and blacklist | `DATA/GRCh38/GRCh38.primary_assembly.genome.fa`, adjacent `.fai` and `DATA/Blacklist/hg38-blacklist.v2.bed` |
| ENCODE TF ChIP-seq peaks | [774-file manifest](encode_peaks.tsv), restored by step 01 or `download_peaks.py` |
| Two ChIP-seq signal p-value bigWigs for panel l only | [Example manifest](footprint_examples.tsv), fetched by step 12 with `--download` |

```bash
conda activate access
python 02_tfbs_prediction/download_peaks.py
python check_inputs.py --tools footprints --inputs footprints
python tests/test_footprints.py -v

conda activate access-tobias
python check_inputs.py --tools tobias
bash 02_tfbs_prediction/07_tobias_correct.sh 0  # K562
bash 02_tfbs_prediction/07_tobias_correct.sh 1  # HepG2

conda activate access
python 02_tfbs_prediction/08_score_center_only.py
python 02_tfbs_prediction/09_evaluate_footprint_auroc.py

conda activate access-r
Rscript 02_tfbs_prediction/10_plot_footprint_summary.R

conda activate access
python 02_tfbs_prediction/11_plot_footprint_roc.py
python 02_tfbs_prediction/12_plot_footprint_loci.py --download
```

Stop on error. For Slurm, submit `07_tobias_correct.sh` from this directory with the `access-tobias` environment active and `logs/` present. Step 08 also accepts `--cell K562` or `--cell HepG2` and `--threads N`. Complete both cells before step 09. Steps 10 and 11 use only the tables from 09. Step 12 uses the corrected tracks, the center-only bigWigs, the two corresponding peak files and the two signal tracks.

### Scoring and ChIP-seq labels

**07 · Correct the assay-specific biases.** [ATACorrect and ACCESSCorrect](07_tobias_correct.sh) correct the two readouts separately. ATACorrect shifts Tn5 cuts internally and uses the blacklist. ACCESSCorrect treats omitted event positions as zero counts. It models the sequence preference of edits at cytosines and reverse-complemented guanines with the fork's seven-base dinucleotide model and 100 bp local background.

**08 · Score candidate centers.** [The center-only implementation](08_score_center_only.py) applies the same TOBIAS scoring formula to both corrected signals. For each nucleotide, consider all 651 combinations of core width `w = 20…50` bp and symmetric flank width `f = 10…30` bp on **each** side. Sum the positive part of the signed signal across both flanks and divide by `2f`. Add the absolute sum of the negative part inside the core divided by `w`. Retain the maximum over windows centered at that nucleotide. For a core starting at `s`, the assigned position is `s + floor(w/2)`. This is the right middle base for an even width. Standard `ScoreBigwig` assigns the maximum over *covering* windows, so it cannot substitute for this step.

Merge overlapping or touching peaks for each cell line. Use 100 bp of context on either side for scoring and report only the merged peak bases. Each region receives the linearly interpolated 95th percentile of each score track. No ChIP information or motif sequence is used in either scoring step.

**09 · Evaluate accessible regions.** [The benchmark](09_evaluate_footprint_auroc.py) runs separately for each ENCODE file on all available chromosomes. A region is positive if it contains a valid narrowPeak summit (column 2 plus column 10) and negative if it overlaps no ChIP peak. Regions overlapping a peak without containing a summit are excluded. An invalid summit offset still leaves the peak interval in the overlap mask. Both assays use the same regions and labels. Each AUROC measures regional discrimination for one ChIP-seq dataset. The 774 files need not represent distinct TFs.

**10–12 · Reproduce the manuscript panels.** The two TFs and loci were chosen after inspecting the original results to illustrate favorable examples. They are fixed in [footprint_examples.tsv](footprint_examples.tsv) and do not determine the AUROC comparison in panel j. The selected datasets showed large AUROC and low-FPR gains. At the selected loci, the local ACCESS maximum was close to the annotated summit and the ATAC maximum was farther away. These examples do not establish genome-wide single-base localization accuracy.

| Cell / TF | ENCODE peak file | Pooled ChIP signal | GRCh38 window (1-based, inclusive) |
|---|---|---|---|
| K562 / CXXC5 | [ENCFF798LLI](https://www.encodeproject.org/files/ENCFF798LLI/) | [ENCFF118RGH](https://www.encodeproject.org/files/ENCFF118RGH/) | chr16:31,253,667–31,253,967 |
| HepG2 / MAX | [ENCFF254ZDA](https://www.encodeproject.org/files/ENCFF254ZDA/) | [ENCFF040STV](https://www.encodeproject.org/files/ENCFF040STV/) | chr10:132,223,135–132,223,435 |

For panel l, the 301 bp window is centered on the **IDR summit**. The ChIP track shows the stored −log10(P) values without a second transformation. Yellow shading marks ±5 bp. Within each locus the two assays share corrected-signal limits and footprint-score limits. The exported BEDs use zero-based, half-open coordinates. The example manifest stores `summit0` in zero-based coordinates.

### Outputs and reference checks

Each output directory is relative to `RESULTS/02_tfbs_prediction/`.

| Step | Output directory | Main products |
|---|---|---|
| [07](07_tobias_correct.sh) | `07_tobias_correct/<cell>/` | `<cell>_{ATAC,ACCESS}_corrected.bw` and TOBIAS diagnostics |
| [08](08_score_center_only.py) | `08_score_center_only/<cell>/` | Two center-only bigWigs and `region_scores.tsv.gz` |
| [09](09_evaluate_footprint_auroc.py) | `09_evaluate_footprint_auroc/` | `paired_auroc.csv`, `auroc_summary.csv` and two example ROC tables |
| [10](10_plot_footprint_summary.R) | `10_plot_footprint_summary/` | Panel j AUROC scatter plot, `tobias_auroc_plot.pdf`. Panel i is a separate manuscript schematic. |
| [11](11_plot_footprint_roc.py) | `11_plot_footprint_roc/` | Panel k, one ROC PDF per cell line |
| [12](12_plot_footprint_loci.py) | `12_plot_footprint_loci/` | Panel l, one locus PDF per cell line, `selected_loci.csv` and per-base CSV and BED files under `data/` |

With the archived corrected signals and peak sets, the study results are:

| Cell | Merged regions | ChIP files with higher ACCESS AUROC | Median ATAC AUROC | Median ACCESS AUROC |
|---|---:|---:|---:|---:|
| K562 | 65,247 | 232 / 237 | 0.734 | 0.792 |
| HepG2 | 62,594 | 537 / 537 | 0.781 | 0.837 |

The reference counts describe the study inputs. The workflow computes all statistics from the supplied tracks and labels. Other libraries, peak definitions or software versions may give different values.
