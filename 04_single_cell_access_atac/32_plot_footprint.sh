#!/usr/bin/env bash

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh

in_dir=${RESULTS}/04_single_cell_access_atac/31_get_mpbs
out_dir=${RESULTS}/04_single_cell_access_atac/32_plot_footprint
bw_dir=${RESULTS}/04_single_cell_access_atac/30_fragment_to_bw

# Create output directory if it does not exist
if [ ! -d "${out_dir}" ]; then
  mkdir -p "${out_dir}"
fi

for sample in Basal Ciliated Club Tuft Hillock;
do

mkdir -p "${out_dir}/${sample}/ATAC"
mkdir -p "${out_dir}/${sample}/ACCESS"

for tf_mpbs in "${in_dir}"/*.bed; do
  python3 scripts/plot_all_footprint.py \
  --bw_files "${bw_dir}/${sample}_ACCESS.bw" \
  --labels "${sample}" \
  --bed_file "${tf_mpbs}" \
  --extend 250 \
  --out_dir "${out_dir}/${sample}/ACCESS" \
  --out_name "$(basename "${tf_mpbs}" .bed)"

  python3 scripts/plot_all_footprint.py \
  --bw_files "${bw_dir}/${sample}_ATAC.bw" \
  --labels "${sample}" \
  --bed_file "${tf_mpbs}" \
  --extend 250 \
  --out_dir "${out_dir}/${sample}/ATAC" \
  --out_name "$(basename "${tf_mpbs}" .bed)"

done
done
