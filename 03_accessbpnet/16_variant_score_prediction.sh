#!/usr/bin/env bash
#SBATCH --job-name=16_variant_score_prediction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/16_variant_score_prediction_%A_%a.out
#SBATCH --error=logs/16_variant_score_prediction_%A_%a.err

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh
array_task 1 "${1:-}"

if [[ -n ${CONDA_PREFIX:-} ]]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

in_dir=${RESULTS}/03_accessbpnet/15_prepare_snp
out_dir=${RESULTS}/03_accessbpnet/16_variant_score_prediction
model_dir=${RESULTS}/03_accessbpnet/05_run_chrombpnet/HepG2
GENOME=${DATA}/GRCh38/GRCh38.primary_assembly.genome.fa
CHROM_SIZES=${DATA}/GRCh38/GRCh38.primary_assembly.chrom.sizes

mkdir -p "${out_dir}"

# Map array task ID to assay
assays=(ATAC ACCESS)
assay=${assays[$TASK_ID]}

echo "Task ${TASK_ID}: scoring variants for ${assay}"

python3 "${VARIANT_SCORER}/src/variant_scoring.py" \
    -l "${in_dir}/snp_variants.tsv" \
    -g "${GENOME}" \
    -m "${model_dir}/${assay}/models/chrombpnet_nobias.h5" \
    -o "${out_dir}/${assay}" \
    -s "${CHROM_SIZES}" \
    -sc chrombpnet \
    --forward_only
