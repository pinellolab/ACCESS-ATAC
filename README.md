# ACCESS-ATAC

Analysis code for **ACCESS-ATAC**, an assay that measures chromatin accessibility two ways
from a single library:

- **ATAC signal** — Tn5 insertion (cut) sites, derived from fragment ends with a +4 / −5
  offset.
- **ACCESS signal** — per-base **DddSs cytosine deaminase edits**, read off alignments
  as `C→T` (forward strand) and `G→A` (reverse strand) mismatches against the reference.

Because both signals come from the same molecules they can be compared directly, and that
comparison is what most of this repository does.

<p align="center">
  <img src="schematic/access-atac.png"
       alt="ACCESS-ATAC: Tn5 tagmentation and DddSs deamination of open chromatin, followed by genome-wide accessibility, TF footprinting, sequence-to-function modelling and single-cell analysis"
       width="100%">
</p>

The top panel is the assay: Tn5 and the DddSs deaminase act on open chromatin in the same
reaction, Tn5 fragmenting the DNA and the deaminase converting exposed cytosines, so one
library carries both readouts. The bottom panel is the downstream analysis, covered here by
`01_process_access/` (genome-wide accessibility and TF footprinting),
`03_accessbpnet/` (sequence-to-function modelling, the ACCESSBPNet panel) and
`04_single_cell_access_atac/` (the single-cell panel). `02_tfbs_prediction/` is not
depicted.

## Contents

The four analysis directories share path configuration and use the inputs described below. Each directory includes its own run order.

| Pipeline | What it does |
|---|---|
| [`01_process_access/`](01_process_access/README.md) | Concurrent ACCESS-ATAC in HepG2 and K562: QC, filtering, depth matching, signal tracks, peak calling and TF footprint quantification, compared against ENCODE ATAC-seq. **Start here.** |
| [`02_tfbs_prediction/`](02_tfbs_prediction/README.md) | CNN prediction of TF binding (01–06) and [motif-independent TOBIAS footprinting for Figure 2i–l](02_tfbs_prediction/README.md#footprints) (07–12). |
| [`03_accessbpnet/`](03_accessbpnet/README.md) | ChromBPNet applied to ACCESS-ATAC: bias model, ChromBPNet model, contribution scores, TF-MoDISco, marginal footprints and variant effect prediction. |
| [`04_single_cell_access_atac/`](04_single_cell_access_atac/README.md) | Single-cell ACCESS-ATAC in mouse airway cells: barcode correction, fragment generation, clustering and annotation (ArchR / Seurat), and TF footprinting. |

## Installation and reproducibility

Start with **[INSTALLATION.md](INSTALLATION.md)** for Linux software versions, separate environments, public input accessions and checksums, the mouse sample sheet, an offline smoke test and environment overrides. Store data in `data/`, results in `results/` and external repositories in `external/` or set `ACCESS_ATAC_ROOT`. Each pipeline README describes its dependencies and execution order.

```bash
# From the checkout root, in the access environment
python access_paths.py
python check_inputs.py --tools access --inputs chip
python tests/test_portability.py -v
python tests/smoke.py
```

Activate the appropriate environment before running a script. For Slurm jobs submit from the pipeline directory after creating `logs/`. On a workstation, pass each task index as the first positional argument. Wait for the preceding step to finish before starting dependent steps. The smoke test uses generated data. Reproducing the study also requires the matching ACCESS-ATAC sequencing files and, for the variant analysis, liver caQTL tables.

The four pipelines share path settings. Pipeline 02 uses the unextended tracks from 01. Its CNN branch uses the chromosome split in 03. Its independent footprinting branch uses the matched BAM, editing and peak files from 01 plus the 774 ENCODE TF ChIP-seq peak files. Pipeline 03 consumes the filtered BAMs from 01. Pipeline 04 can start from paired FASTQs or aligned BAMs. No external Nextflow workflow is needed for the prealigned route.

### Figure 2i–l

Follow the [TOBIAS installation](INSTALLATION.md#tobias-footprinting) and [run steps 07–12](02_tfbs_prediction/README.md#footprints) to reproduce the matched center-only scores, region-level AUROC comparison, example ROC curves and the two ChIP-seq locus plots. This analysis uses the [ACCESS-ATAC fork of TOBIAS](https://github.com/colabomics/TOBIAS/tree/5ae57dfdf4a168ff54a8876d4a53938c52cd5140) for bias correction. It runs without motif calls, TF-specific training or a GPU.

### Third-party code

`03_accessbpnet/chrombpnet/` is a copy of
[ChromBPNet](https://github.com/kundajelab/chrombpnet) (MIT, Copyright 2019 Kundaje Lab)
with local modifications, taken from the `access` branch of
[lzj1769/chrombpnet](https://github.com/lzj1769/chrombpnet). Its `LICENSE` is included
unchanged, and the modifications are described in
[`03_accessbpnet/chrombpnet/README.md`](03_accessbpnet/chrombpnet/README.md).
