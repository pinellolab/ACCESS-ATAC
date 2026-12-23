# 01_process_access

Compares **ACCESS-ATAC** against conventional ATAC-seq in HepG2 and K562.

ACCESS-ATAC gives two readouts from one library:

- **ATAC** — Tn5 cut sites. Extracted with [`deamtools`](https://github.com/lzj1769/deamTools) `bam2bw --event tn5`. Files tagged `*_atac_*`.
- **ACCESS** — DddSs deaminase edits (`C→T`, `G→A`). Extracted with `--event edit`. Files tagged `*_access_*`.

The comparison data is ENCODE ATAC-seq. Both assays go through the same filtering and
depth matching, so differences come from the signal, not the processing.

## Running

See [installation and inputs](../INSTALLATION.md). Execute these commands from the repository root. The two optional `00` scripts prepare missing inputs. The original analysis starts from aligned BAMs. Step 01 is an optional duplicate diagnostic. The Tn5 control and ACCESS data use the same reference coordinates. Steps 03 and 04 are parallel QC branches. Step 08 needs the separate TSS annotation.

```bash
conda activate access
python check_inputs.py --inputs bulk
bash 01_process_access/02_filter_bam.sh
bash 01_process_access/03_bam2insertion.sh
bash 01_process_access/04_bam_summary.sh
bash 01_process_access/05_subsample.sh
for i in {0..9}; do bash 01_process_access/06_bam2bw_access_atac.sh "$i" || break; done
for i in {0..5}; do bash 01_process_access/07_bam2bw_atac.sh "$i" || break; done
python check_inputs.py --inputs tss && bash 01_process_access/08_plot_heatmap_vs_atac.sh
bash 01_process_access/09_bigiwg_summary.sh
conda activate macs2
bash 01_process_access/10_call_peaks.sh
conda activate access
bash 01_process_access/11_bed2bw.sh
bash 01_process_access/12_bigiwg_summary.sh
conda activate access-rgt
python check_inputs.py --inputs rgt-human
bash 01_process_access/13_motif_matching.sh
# Run 14_get_mpbs.ipynb with the access Python kernel.
conda activate access
for i in {0..3}; do bash 01_process_access/15_plot_footprint.sh "$i" || break; done
# Run 16_estimate_footprint.ipynb with the access Python kernel.
for i in {0..1}; do bash 01_process_access/17_plot_footprint_heatmap.sh "$i" || break; done
```

Stop if a task fails. The top-level output directory is `RESULTS/01_process_access`. The primary outputs are the matched signal tracks, the two peak sets and the footprint tables. Default subsampling targets 200 million primary reads. A sample below target retains all eligible reads. Set `ACCESS_ATAC_TARGET_READS` for pilot data. Use a fresh results directory if changing depth. The historical samtools seed concatenation is retained to reproduce the study BAMs.

## Scripts

### QC

**`01_check_duplicate.sh`** — `samtools markdup` on the HepG2 BAM. Checks how many
duplicates remain after upstream deduplication. A diagnostic only; nothing reads its
output. The step is optional.

### Filtering and depth matching

**`02_filter_bam.sh`** — filters both assays to chr1–22 and chrX. chrY is dropped (both
lines are female-derived) and chrM too (its signal is very high). ACCESS-ATAC is
single-end and already deduplicated, so it gets `-F 0xB04 -q 30`. ENCODE ATAC is
paired-end with duplicates marked, so it gets `-f 0x2 -F 0xF04 -q 30`. Everything
downstream starts here.

**`03_bam2insertion.sh`** — matches depth by insertion count. Converts each BAM to a
single-base Tn5 insertion BED (+4 / −5 shift), downsamples both assays to the same
insertion count with a fixed seed, then writes CPM bigWigs. Note single-end ACCESS gives
one insertion per read, paired-end ATAC gives two per fragment.

**`04_bam_summary.sh`** — `multiBamSummary` at 10 kb, then a Spearman scatterplot. A quick
check on the filtered BAMs.

**`05_subsample.sh`** — matches depth by read count instead. Subsamples both assays to
2×10⁸ reads, historical sampling string prefixed with 42. This runs in parallel with step 03, not after it. Steps 06 onwards
use this one.

### Signal tracks

**`06_bam2bw_access_atac.sh`** and **`07_bam2bw_atac.sh`** — the same script on different
inputs. `06` takes the ACCESS-ATAC BAMs, `07` the ENCODE ATAC BAMs. Both call
`deamtools bam2bw --mode count`. Step 06 has ten tasks, generating three Tn5 tracks (100 bp, unextended, 50 bp) and two edit tracks (unextended, 50 bp) per cell line. Step 07 has six tasks for the three Tn5 tracks in the conventional controls. Both scripts preserve the original first two task indices.

**`08_plot_heatmap_vs_atac.sh`** — TSS heatmap. `computeMatrix reference-point` over
±2 kb at bin size 1, then `plotHeatmap` comparing the two Tn5 tracks side by side.

**`09_bigiwg_summary.sh`** — genome-wide correlation. `multiBigwigSummary` at 1 kb for
each of `noext`, `ext50` and `ext100`, then Spearman and Pearson scatterplots. Writes to
`09_bigwig_summary/`.

### Peaks

**`10_call_peaks.sh`** — MACS2 in BED mode (`--nomodel --shift -100 --extsize 200
-q 0.0001`), then removes blacklist regions. BED input treats single-end and paired-end
the same way. The script generates insertion BEDs from the step 05 BAMs, then calls and filters peaks for both assays.

**`11_bed2bw.sh`** — insertion BEDs → CPM bigWigs.

**`12_bigiwg_summary.sh`** — correlation inside peaks rather than genome-wide. Merges the
two peak sets, quantifies both bigWigs over them, writes Spearman and Pearson
scatterplots. Writes to `12_peak_correlation/`.

### TF footprints

**`13_motif_matching.sh`** — `rgt-motifanalysis matching` on the ACCESS-ATAC peaks. No
SLURM header; run it directly.

**`14_get_mpbs.ipynb`** — splits the motif hits into one BED per TF. TF names are
sanitised for use as filenames. Step 16 repeats the same sanitisation.

**`15_plot_footprint.sh`** — array job over 2 samples × {ACCESS, ATAC}. Runs
`plotting/plot_all_footprint.py` with `--extend 500` for each TF. Skips TFs already done.

**`16_estimate_footprint.ipynb`** — turns each profile into two numbers. For every
candidate width it computes `mean(flanks) − mean(centre)`. The maximum is the footprint
**height**; the width at that maximum is the footprint **width**. Motif widths come from
the JASPAR PWMs. Writes `footprint.csv`, `fp_height.csv`, `fp_width.csv` and plots.

**`17_plot_footprint_heatmap.sh`** — per TF, `computeMatrix` over ±50 bp for both bigWigs,
then `plotHeatmap`. Rows are sorted by ACCESS signal so both panels share a row order.

### Bundled script

**`plotting/plot_all_footprint.py`** — averages bigWig signal over a BED region set,
recentred on region midpoints ± `--extend`. Writes a CSV with `position`, `signal` and
`data`. Its plotting block is commented out.
