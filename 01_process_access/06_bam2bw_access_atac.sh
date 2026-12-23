#!/usr/bin/env bash
#SBATCH --job-name=06_bam2bw_access_atac
#SBATCH --output=logs/06_bam2bw_access_atac_%A_%a.out
#SBATCH --error=logs/06_bam2bw_access_atac_%A_%a.err
#SBATCH --array=0-9
#SBATCH --cpus-per-task=18
#SBATCH --mem=48G
#SBATCH --time=12:00:00

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh
array_task 9 "${1:-}"

IN_DIR=${RESULTS}/01_process_access/05_subsample
OUT_DIR=${RESULTS}/01_process_access/06_bam2bw_access_atac

FASTA=${DATA}/GRCh38/GRCh38.primary_assembly.genome.fa

mkdir -p "$OUT_DIR"
# Preserve the two original Tn5/ext100 tasks, then generate all downstream inputs.
samples=(HepG2 K562)
events=(tn5 tn5 tn5 edit edit)
extends=(100 0 50 0 50)
sample=${samples[TASK_ID % 2]}
event=${events[TASK_ID / 2]}
extend=${extends[TASK_ID / 2]}
tag=atac
if [[ $event == edit ]]; then tag=access; fi
suffix="ext$extend"
if [[ $extend == 0 ]]; then suffix=noext; fi
out_name="${sample}_${tag}_${suffix}"
bam="${IN_DIR}/${sample}.accessatac.bam"
echo "Writing $out_name"
deamtools bam2bw \
    --bam "$bam" --fasta "$FASTA" --out_dir "$OUT_DIR" --out_name "$out_name" \
    --event "$event" --extend_size "$extend" --mode count \
    --min_coverage 1 --min_mapq 0 --min_baseq 0 --threads "$threads"
