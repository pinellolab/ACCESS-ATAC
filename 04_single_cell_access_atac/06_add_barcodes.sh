#!/usr/bin/env bash

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh

out_dir="$RESULTS/04_single_cell_access_atac/06_add_barcodes"
mkdir -p "$out_dir"
rows=$(python3 samples.py barcodes)
while IFS=$'\t' read -r sample barcode; do
    python3 scripts/add_barcode_to_bam_v2.py \
        --bam_file "$ALIGNMENTS/$sample.sorted.bam" \
        --barcode_file "$barcode" \
        --corrected_barcode "$RESULTS/04_single_cell_access_atac/03_correct_barcode/barcode.tsv" \
        --bc_tag CB --out_dir "$out_dir" --out_name "$sample"
    samtools index "$out_dir/$sample.bam"
done <<< "$rows"
