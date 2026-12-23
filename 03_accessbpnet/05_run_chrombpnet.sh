#!/usr/bin/env bash
#SBATCH --job-name=05_run_chrombpnet
#SBATCH --output=logs/05_run_chrombpnet_%a.out
#SBATCH --error=logs/05_run_chrombpnet_%a.err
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
bias_dir=${RESULTS}/03_accessbpnet/03_chrombpnet_bias
out_dir=${RESULTS}/03_accessbpnet/05_run_chrombpnet
GENOME=${DATA}/GRCh38/GRCh38.primary_assembly.genome.fa
CHROM_SIZES=${DATA}/GRCh38/GRCh38.primary_assembly.chrom.sizes

mkdir -p "${out_dir}"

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

# Never delete an existing model or run directory.
if [[ -e "${out_dir}/${sample}/${assay}" ]]; then
    echo "Output exists: ${out_dir}/${sample}/${assay}. Choose a fresh ACCESS_ATAC_RESULTS or move the old run." >&2
    exit 1
fi
mkdir -p "${out_dir}/${sample}"

echo "[$(date)] chrombpnet: sample=${sample} assay=${assay}"

chrombpnet pipeline \
    -ibw "${BW_FILE}" \
    -d "${assay}" \
    -g "${GENOME}" \
    -c "${CHROM_SIZES}" \
    -p "${PEAK_FILE}" \
    -n "${bias_dir}/${sample}/nonpeaks_negatives.bed" \
    -fl ./fold_0.json \
    -b "${bias_dir}/${sample}/${assay}/models/${sample}_bias.h5" \
    -o "${out_dir}/${sample}/${assay}"

echo "[$(date)] done: ${sample} ${assay}"
