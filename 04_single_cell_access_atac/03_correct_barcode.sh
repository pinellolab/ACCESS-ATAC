#!/usr/bin/env bash

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh

out_dir="$RESULTS/04_single_cell_access_atac/03_correct_barcode"
mkdir -p "$out_dir"
rows=$(python3 samples.py barcodes)
barcodes=()
while IFS=$'\t' read -r sample barcode; do
    barcodes+=("$barcode")
done <<< "$rows"
python3 scripts/barcode_correction.py "${barcodes[@]}" \
    "$DATA/10xGenomics/737K-cratac-v1.txt" --output "$out_dir/barcode.tsv"
