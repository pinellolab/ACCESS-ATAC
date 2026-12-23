#!/usr/bin/env bash
#SBATCH --job-name=01_call_peaks
#SBATCH --output=logs/01_call_peaks.out
#SBATCH --error=logs/01_call_peaks.err
#SBATCH --mem=64G
#SBATCH --time=3:00:00

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh

in_dir=${RESULTS}/01_process_access/02_filter
out_dir=${RESULTS}/03_accessbpnet/01_call_peaks

mkdir -p "${out_dir}"

for cell_type in HepG2 K562;
do

BAM=${in_dir}/${cell_type}.concurrent.accessatac.bam

# call peaks with MACS2
"${ACCESS_ATAC_MACS2:-macs2}" callpeak \
    -t "${BAM}" \
    -f BAM -n "${cell_type}" --outdir "${out_dir}" \
    -g hs \
    --nomodel --nolambda --shift -100 --extsize 200 \
    --keep-dup all \
    -q 0.01 --bdg

# # only keep peaks from chromosomes 1-22, X, and Y
awk '$1 ~ /^chr[0-9XY]+$/' "${out_dir}/${cell_type}_peaks.narrowPeak" > "${out_dir}/${cell_type}_peaks_filtered.narrowPeak"

# remove blacklist

bedtools intersect -v \
-a "${out_dir}/${cell_type}_peaks_filtered.narrowPeak" \
-b "${DATA}/Blacklist/hg38-blacklist.v2.bed" | \
sort -k1,1 -k2,2n > "${out_dir}/${cell_type}_peaks_filtered_rm_blacklist.narrowPeak"

# select top 100000 peaks
sort -k 8gr,8gr "${out_dir}/${cell_type}_peaks_filtered_rm_blacklist.narrowPeak" | \
sed -n '1,100000p' | sort -k1,1 -k2,2n > "${out_dir}/${cell_type}_peaks_filtered_rm_blacklist_top100k.narrowPeak"

done
