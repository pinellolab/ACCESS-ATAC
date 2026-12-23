# 02_tfbs_prediction

This directory contains two complementary analyses of TF binding in accessible chromatin.

- **Steps 01–06** train and evaluate sequence and accessibility classifiers.
- **[Steps 07–12](#footprints)** perform de novo footprinting with TOBIAS. Steps 07–08 compute footprint scores. Steps 09–12 evaluate the scores against ChIP-seq data and visualize the results.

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

## De novo footprinting with TOBIAS

Use the Tn5 insertion (ATAC) and DddSs editing (ACCESS) signals from the **same ACCESS-ATAC libraries** to calculate a footprint score at each nucleotide. Both signals use the same scoring algorithm after assay-specific bias correction. Scoring is independent of sequence motifs, ChIP-seq labels and the CNN classifier.

### Calculate footprint scores

Follow the [TOBIAS installation instructions](../INSTALLATION.md#de-novo-footprinting-with-tobias). Run the following from the checkout root, with the same environment overrides for every step. Prepare the [bulk inputs](../01_process_access/README.md) through filtering (02), subsampling (05), unextended ACCESS counts (06 tasks 6 and 7) and filtered peak calling (10). The ENCODE ATAC control BAMs required by the bulk preparation scripts are not used in the footprint comparison.

| Required input | Location |
|---|---|
| Indexed BAM, no additional Tn5 shift | `RESULTS/01_process_access/05_subsample/<cell>.accessatac.bam` and `.bam.bai` |
| Unshifted, unextended per-nucleotide edit counts | `RESULTS/01_process_access/06_bam2bw_access_atac/<cell>_access_noext.bw` |
| Common peak regions | `RESULTS/01_process_access/10_call_peaks/<cell>_accessatac_peaks.filtered.narrowPeak` |
| Genome and blacklist | `DATA/GRCh38/GRCh38.primary_assembly.genome.fa`, adjacent `.fai` and `DATA/Blacklist/hg38-blacklist.v2.bed` |

```bash
conda activate access-tobias
python check_inputs.py --tools tobias
bash 02_tfbs_prediction/07_tobias_correct.sh 0  # K562
bash 02_tfbs_prediction/07_tobias_correct.sh 1  # HepG2

conda activate access
python 02_tfbs_prediction/08_score_center_only.py
```

For Slurm, submit `07_tobias_correct.sh` from this directory with the `access-tobias` environment active and `logs/` present. Step 08 also accepts `--cell K562` or `--cell HepG2` and `--threads N`. The resulting bigWigs and regional scores can be used directly.

### Evaluate and visualize footprints (optional)

The supplied benchmark uses both cell lines and the [774 ENCODE peak files](encode_peaks.tsv). Run the downloader once, or reuse the files from step 01. Step 12 additionally uses two pooled ChIP-seq signal p-value bigWigs listed in [footprint_examples.tsv](footprint_examples.tsv). Omit `--download` if both tracks are cached.

```bash
conda activate access
python 02_tfbs_prediction/download_peaks.py
python check_inputs.py --tools footprints --inputs footprints
python tests/test_footprints.py -v
python 02_tfbs_prediction/09_evaluate_footprint_auroc.py

conda activate access-r
Rscript 02_tfbs_prediction/10_plot_footprint_summary.R

conda activate access
python 02_tfbs_prediction/11_plot_footprint_roc.py
python 02_tfbs_prediction/12_plot_footprint_loci.py --download
```

Steps 10 and 11 use the tables from step 09. Step 12 reads the corrected signals and footprint scores from steps 07 and 08, the corresponding peak files and the two ChIP-seq signal tracks.

### Scoring and ChIP-seq labels

**07 · Correct the assay-specific biases.** [ATACorrect and ACCESSCorrect](07_tobias_correct.sh) correct the two readouts separately. ATACorrect shifts Tn5 cuts internally and uses the blacklist. ACCESSCorrect treats omitted event positions as zero counts. It models the sequence preference of edits at cytosines and reverse-complemented guanines with the fork's seven-base dinucleotide model and 100 bp local background.

**08 · Score candidate centers.** [The center-only implementation](08_score_center_only.py) applies the same TOBIAS scoring formula to both corrected signals. For each nucleotide, consider all 651 combinations of core width `w = 20…50` bp and symmetric flank width `f = 10…30` bp on **each** side. Sum the positive part of the signed signal across both flanks and divide by `2f`. Add the absolute sum of the negative part inside the core divided by `w`. Retain the maximum over windows centered at that nucleotide. For a core starting at `s`, the assigned position is `s + floor(w/2)`. This is the right middle base for an even width. Standard `ScoreBigwig` assigns the maximum over *covering* windows, so it cannot substitute for this step.

Merge overlapping or touching peaks for each cell line. Use 100 bp of context on either side for scoring and report only the merged peak bases. Each region receives the linearly interpolated 95th percentile of each score track. No ChIP information or motif sequence is used in either scoring step.

**09 · Evaluate accessible regions.** [The benchmark](09_evaluate_footprint_auroc.py) runs separately for each ENCODE file on all available chromosomes. A region is positive if it contains a valid narrowPeak summit (column 2 plus column 10) and negative if it overlaps no ChIP peak. Regions overlapping a peak without containing a summit are excluded. An invalid summit offset still leaves the peak interval in the overlap mask. Both assays use the same regions and labels. Each AUROC measures regional discrimination for one ChIP-seq dataset. The 774 files need not represent distinct TFs.

**10–12 · Compare AUROCs and inspect individual loci.** Step 10 plots one paired AUROC per dataset. Step 11 plots ROC curves for two example TFs, and step 12 displays the corresponding signal tracks. The examples were selected after evaluation to illustrate cases where ACCESS scored higher and its local maximum was closer to the ChIP-seq summit. The AUROC comparison includes all datasets.

| Cell / TF | ENCODE peak file | Pooled ChIP signal | GRCh38 window (1-based, inclusive) |
|---|---|---|---|
| K562 / CXXC5 | [ENCFF798LLI](https://www.encodeproject.org/files/ENCFF798LLI/) | [ENCFF118RGH](https://www.encodeproject.org/files/ENCFF118RGH/) | chr16:31,253,667–31,253,967 |
| HepG2 / MAX | [ENCFF254ZDA](https://www.encodeproject.org/files/ENCFF254ZDA/) | [ENCFF040STV](https://www.encodeproject.org/files/ENCFF040STV/) | chr10:132,223,135–132,223,435 |

Each locus plot spans 301 bp centered on the **IDR summit**. The ChIP track shows the stored −log10(P) values without a second transformation. Yellow shading marks ±5 bp. Within each locus the two assays share corrected-signal limits and footprint-score limits. The exported BEDs use zero-based, half-open coordinates. The example manifest stores `summit0` in zero-based coordinates.

### Outputs and reference checks

Each output directory is relative to `RESULTS/02_tfbs_prediction/`.

| Step | Output directory | Main products |
|---|---|---|
| [07](07_tobias_correct.sh) | `07_tobias_correct/<cell>/` | `<cell>_{ATAC,ACCESS}_corrected.bw` and TOBIAS diagnostics |
| [08](08_score_center_only.py) | `08_score_center_only/<cell>/` | Two center-only bigWigs and `region_scores.tsv.gz` |
| [09](09_evaluate_footprint_auroc.py) | `09_evaluate_footprint_auroc/` | `paired_auroc.csv`, `auroc_summary.csv` and two example ROC tables |
| [10](10_plot_footprint_summary.R) | `10_plot_footprint_summary/` | Paired AUROC scatter plot (`tobias_auroc_plot.pdf`) |
| [11](11_plot_footprint_roc.py) | `11_plot_footprint_roc/` | One ROC PDF per cell line |
| [12](12_plot_footprint_loci.py) | `12_plot_footprint_loci/` | One `tobias_footprint_<cell>_<TF>_<signal_id>.pdf` per locus, `selected_loci.csv` and per-base CSV and BED files under `data/` |

Reference values for the bundled ENCODE benchmark and the original corrected signals and peak sets follow.

| Cell | Merged regions | ChIP files with higher ACCESS AUROC | Median ATAC AUROC | Median ACCESS AUROC |
|---|---:|---:|---:|---:|
| K562 | 65,247 | 232 / 237 | 0.734 | 0.792 |
| HepG2 | 62,594 | 537 / 537 | 0.781 | 0.837 |

The reference counts describe the study inputs. The workflow computes all statistics from the supplied tracks and labels. Other libraries, peak definitions or software versions may give different values.
