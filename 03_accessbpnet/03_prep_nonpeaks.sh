#!/usr/bin/env bash
#SBATCH --job-name=03_prep_nonpeaks
#SBATCH --output=logs/03_prep_nonpeaks_%a.out
#SBATCH --error=logs/03_prep_nonpeaks_%a.err
#SBATCH --array=0-1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=8:00:00

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh
array_task 1 "${1:-}"

peak_dir=${RESULTS}/03_accessbpnet/01_call_peaks
out_dir=${RESULTS}/03_accessbpnet/03_chrombpnet_bias
GENOME=${DATA}/GRCh38/GRCh38.primary_assembly.genome.fa
GENOME_SIZE=${DATA}/GRCh38/core.chrom.sizes
BLACKLIST=${DATA}/Blacklist/hg38-blacklist.v2.bed

samples=(K562 HepG2)
sample=${samples[$TASK_ID]}

mkdir -p "${out_dir}/${sample}"
PEAK_FILE=${peak_dir}/${sample}_peaks_filtered_rm_blacklist_top100k.narrowPeak

# Never delete an existing model or run directory.
if [[ -e "${out_dir}/${sample}/nonpeaks_auxiliary" ]]; then
    echo "Output exists: ${out_dir}/${sample}/nonpeaks_auxiliary. Choose a fresh ACCESS_ATAC_RESULTS or move the old run." >&2
    exit 1
fi

# Prepare non-peaks (shared by both assays of this sample)
chrombpnet prep nonpeaks \
    -g "${GENOME}" \
    -p "${PEAK_FILE}" \
    -c "${GENOME_SIZE}" \
    -fl ./fold_0.json \
    -br "${BLACKLIST}" \
    -o "${out_dir}/${sample}/nonpeaks"

echo "[$(date)] nonpeaks done for ${sample}"
