#!/usr/bin/env bash
#SBATCH --job-name=01_check_duplicate
#SBATCH --output=logs/01_check_duplicate.out
#SBATCH --error=logs/01_check_duplicate.err
#SBATCH --cpus-per-task=64
#SBATCH --mem=32G
#SBATCH --time=8:00:00

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh

THREADS=$threads
IN_BAM=${DATA}/Concurrent_ACCESS_ATAC/062424_HepG2_concurrent_ACCESS-ATAC.dedup.hg38_core.bam
OUT_DIR=${RESULTS}/01_process_access/01_check_duplicate

mkdir -p "${OUT_DIR}"

echo "[$(date)] input: ${IN_BAM}"
echo "[$(date)] output dir: ${OUT_DIR}"

# --- 1. mark duplicates by coordinate (single-end: 5' start + strand) ---
echo "[$(date)] --- samtools markdup (coordinate-level) ---"
samtools markdup -@ "${THREADS}" -s \
  "${IN_BAM}" "${OUT_DIR}/marked.bam" \
  2> "${OUT_DIR}/01_markdup_stats.txt"
samtools index -@ "${THREADS}" "${OUT_DIR}/marked.bam"
cat "${OUT_DIR}/01_markdup_stats.txt"
