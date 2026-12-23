# 04_single_cell_access_atac

Single-cell ACCESS-ATAC in mouse airway cells: read alignment, cell-barcode correction,
fragment generation, clustering and cell-type annotation (ArchR and Seurat), marker
identification, trajectory analysis, and TF footprinting on the annotated populations.

## Running

See [INSTALLATION.md](../INSTALLATION.md) for the mouse reference, external workflow, RNA reference, environment selection and required inputs. Run the commands below from the checkout root.

[The sample sheet](samples.csv) specifies one sample per row. Provide filenames relative to DATA or absolute names. Set `ACCESS_ATAC_SAMPLES` to use a different file. IDs must be unique. Only the first three columns go to Nextflow. The same sample IDs and barcode FASTQs drive barcode correction and BAM tagging. Matching read names are essential.

```bash
# FASTQ route only. Skip this block if you have sorted BAMs.
conda activate access-nf
python check_inputs.py --tools nextflow --inputs mouse
bash 04_single_cell_access_atac/01_run_nf.sh
```

With prealigned data, set `ACCESS_ATAC_ALIGNMENTS` to a directory of `<sample>.sorted.bam` files. The FASTQ route defaults to `RESULTS/04_single_cell_access_atac/01_run_nf/alignments`. Both routes continue here.

```bash
conda activate access
python check_inputs.py --inputs aligned
bash 04_single_cell_access_atac/03_correct_barcode.sh
# Steps 02, 04 and 05 are optional exploration and QC.
bash 04_single_cell_access_atac/06_add_barcodes.sh
# Step 07 is an optional single-barcode diagnostic.
bash 04_single_cell_access_atac/08_bam_to_fragment.sh
bash 04_single_cell_access_atac/09_merge_fragment.sh
# Prepare the RNA object as in INSTALLATION.md, and export ACCESS_ATAC_MACS2.
python check_inputs.py --inputs archr
```

Run 10–15 in the R kernel. The initial project (10–12) and the second project (13–15) have separate Arrow inputs. Step 14 uses the RNA reference and saves the clustered ATAC object. The marker analysis reads this object before the label-transfer filter. Archived cell-type label maps are specific to the study clusters. Check cluster identities before applying them to new data.

| Steps | Environment | Purpose |
|---|---|---|
| 16 → 17 | access | Python split and shell bigWig generation by transferred label |
| 18–19 | access-r | Marker and module-score annotation |
| 20 → 21 | access | Python split and shell tracks at two score thresholds |
| 22–25 | access-r | Marker review, final labels and trajectory |
| 26 → 27 | access | Python split and shell tracks by final label |
| 28 → 29 | access-r then access-rgt | Export peaks, then run mm39 motif matching |
| 30–34 | access | Shell tracks, Python motif splitting, shell profile extraction and Python summaries |
| 35 | access-r | Independent project creation using merged fragments |

For each shell step run `bash 04_single_cell_access_atac/<filename>.sh`. The barcode QC notebooks (04 and 05) now count every library in the sheet together. The historical loop retained only the final batch. This affects the QC summaries only. The original fragment aggregation in 07 and 09 projects the first nonempty edit field into the six-column table. When both edit fields are nonempty, only the first is carried forward. This behavior is retained for consistency with the archived analysis. The downstream readers accept a trailing empty column in older tables.

### Bundled processing scripts

`scripts/` holds the Python this pipeline calls, copied here so the directory is
self-contained:

| Script | Used by |
|---|---|
| `barcode_correction.py` | `03_correct_barcode.sh` |
| `add_barcode_to_bam_v2.py` | `06_add_barcodes.sh` |
| `bam_to_fragments.py` | `07`, `08_bam_to_fragment.sh` |
| `aggregate_replicates.py` | `07_bam_to_fragment.sh`, `09_merge_fragment.sh` |
| `fragment_to_bw_atac.py`, `fragment_to_bw_access.py` | `17`, `21`, `27`, `30_fragment_to_bw.sh` |
| `utils.py` | imported by the two `fragment_to_bw_*` scripts |
| `plot_all_footprint.py` | `32_plot_footprint.sh` |

The two `fragment_to_bw_*` scripts import `utils` by bare module name, which resolves
inside `scripts/` because Python puts the script's own directory first on the import path.
Keep `utils.py` alongside them.
