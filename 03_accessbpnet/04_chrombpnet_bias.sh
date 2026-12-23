#!/usr/bin/env bash
#SBATCH --job-name=04_chrombpnet_bias
#SBATCH --output=logs/04_chrombpnet_bias_%a.out
#SBATCH --error=logs/04_chrombpnet_bias_%a.err
#SBATCH --array=0-3
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=120:00:00
#SBATCH --gres=gpu:1

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh
array_task 3 "${1:-}"

if [[ -n ${CONDA_PREFIX:-} ]]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

peak_dir=${RESULTS}/03_accessbpnet/01_call_peaks
in_dir=${RESULTS}/03_accessbpnet/02_bam2bw
out_dir=${RESULTS}/03_accessbpnet/03_chrombpnet_bias
GENOME=${DATA}/GRCh38/GRCh38.primary_assembly.genome.fa
CHROM_SIZES=${DATA}/GRCh38/GRCh38.primary_assembly.chrom.sizes

# --- task table: 4 = 2 samples x 2 assays ---
# index:   0      1       2       3
samples=( K562   K562   HepG2   HepG2 )
assays=(  ATAC   ACCESS ATAC    ACCESS )

i=${TASK_ID}
sample=${samples[$i]}
assay=${assays[$i]}

PEAK_FILE=${peak_dir}/${sample}_peaks_filtered_rm_blacklist_top100k.narrowPeak

if [ "${assay}" = "ATAC" ]; then
    BW_FILE=${in_dir}/${sample}_atac.bw
else
    BW_FILE=${in_dir}/${sample}_access.bw
fi

echo "[$(date)] bias: sample=${sample} assay=${assay}"

chrombpnet bias pipeline \
    -ibw "${BW_FILE}" \
    -d "${assay}" \
    -g "${GENOME}" \
    -c "${CHROM_SIZES}" \
    -p "${PEAK_FILE}" \
    -n "${out_dir}/${sample}/nonpeaks_negatives.bed" \
    -fl ./fold_0.json \
    -b 0.5 \
    -o "${out_dir}/${sample}/${assay}" \
    -fp "${sample}"

echo "[$(date)] done: ${sample} ${assay}"
