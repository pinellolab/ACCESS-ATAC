#!/usr/bin/env bash

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh

in_dir=${RESULTS}/04_single_cell_access_atac/06_add_barcodes
out_dir=${RESULTS}/04_single_cell_access_atac/07_bam_to_fragment

# Create output directory if it does not exist
if [ ! -d "${out_dir}" ]; then
  mkdir -p "${out_dir}"
fi

sample=${ACCESS_ATAC_DIAGNOSTIC_SAMPLE:-batch1_in1}
BC="${ACCESS_ATAC_BARCODE:-CATTCCGTCGACTATG}"

samtools view -@ "$threads" -b -d CB:"${BC}" "${in_dir}/$sample.bam" > "${out_dir}/${BC}.bam"
samtools index "${out_dir}/${BC}.bam"

# Sort by read name in preparation for fragment file generation
samtools sort -@ "$threads" -n -o "${out_dir}/${BC}.sorted.bam" "${out_dir}/${BC}.bam"

python3 scripts/bam_to_fragments.py \
--bam "${out_dir}/${BC}.sorted.bam" \
--out "${out_dir}/${BC}.fragments.tsv" \
--cell-tag CB \
--min-mapq 30 \
--add-access \
--ref-fasta "${MOUSE_REF}/fasta/genome.fa"

# sort and unique the fragment file
cat "${out_dir}/${BC}.fragments.tsv" | \
sort -k1,1 -k2,2n -k3,3n -k4,4 -k5,5 | \
uniq -c | \
awk 'BEGIN{OFS="\t"}{print $2,$3,$4,$5,$1,$6}' > "${out_dir}/${BC}.fragments.sorted.tsv"

mv "${out_dir}/${BC}.fragments.sorted.tsv" "${out_dir}/${BC}.fragments.tsv"

python3 scripts/aggregate_replicates.py \
--input "${out_dir}/${BC}.fragments.tsv" \
--output "${out_dir}/${BC}.fragments.aggregated.tsv"
