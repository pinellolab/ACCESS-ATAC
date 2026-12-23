#!/usr/bin/env bash
#SBATCH --job-name=02_bam2bw
#SBATCH --output=logs/02_bam2bw_%A_%a.out
#SBATCH --error=logs/02_bam2bw_%A_%a.err
#SBATCH --array=0-3
#SBATCH --cpus-per-task=18
#SBATCH --mem=48G
#SBATCH --time=12:00:00

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh
array_task 3 "${1:-}"

IN_DIR=${RESULTS}/01_process_access/02_filter
OUT_DIR=${RESULTS}/03_accessbpnet/02_bam2bw
FASTA=${DATA}/GRCh38/GRCh38.primary_assembly.genome.fa
mkdir -p "${OUT_DIR}"

# --- task table: 4 combinations = 2 samples x 2 events ---
# index:    0      1      2      3
samples=( HepG2  HepG2  K562   K562 )
events=(  edit   tn5    edit   tn5  )

i=${TASK_ID}
sample=${samples[$i]}
event=${events[$i]}

bam=${IN_DIR}/${sample}.concurrent.accessatac.bam

# event flag: edit (ACCESS) is the default (no --event); tn5 needs --event tn5
if [ "${event}" = "tn5" ]; then
    out_tag="atac"
else
    out_tag="access"
fi

out_name="${sample}_${out_tag}"

echo "[$(date)] task ${i}: sample=${sample} event=${event} -> ${out_name}"

deamtools bam2bw \
    --bam "${bam}" \
    --fasta "${FASTA}" \
    --out_dir "${OUT_DIR}" \
    --out_name "${out_name}" \
    --event "$event" \
    --mode count \
    --min_coverage 1 \
    --min_mapq 0 \
    --min_baseq 0 \
    --threads "$threads"

echo "[$(date)] done task ${i}"
