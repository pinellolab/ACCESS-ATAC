#!/usr/bin/env bash

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh

in_dir=${RESULTS}/04_single_cell_access_atac/26_split_fragment
out_dir=${RESULTS}/04_single_cell_access_atac/27_fragment_to_bw

# Create output directory if it does not exist
if [ ! -d "${out_dir}" ]; then
  mkdir -p "${out_dir}"
fi

for cell_type in Basal Ciliated Club Tuft Hillock;
do

python3 scripts/fragment_to_bw_atac.py \
  --input_fragments "${in_dir}/${cell_type}.fragments.tsv.gz" \
  --out_dir "${out_dir}" \
  --out_name "${cell_type}_ATAC" \
  --extend_size 50 \
  --normalize \
  --chrom_size_file "${MOUSE_REF}/fasta/genome.chrom.sizes"

python3 scripts/fragment_to_bw_access.py \
  --input_fragments "${in_dir}/${cell_type}.fragments.tsv.gz" \
  --out_dir "${out_dir}" \
  --out_name "${cell_type}_ACCESS" \
  --extend_size 50 \
  --normalize \
  --chrom_size_file "${MOUSE_REF}/fasta/genome.chrom.sizes"

done
