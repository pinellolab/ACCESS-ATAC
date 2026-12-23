#!/usr/bin/env bash
#SBATCH --job-name=07_tobias_correct
#SBATCH --output=logs/07_tobias_correct_%A_%a.out
#SBATCH --error=logs/07_tobias_correct_%A_%a.err
#SBATCH --array=0-1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00

# One task per cell line. Both signals come from the same depth-matched library.
set -euo pipefail
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here"
source ../config/runtime.sh
array_task 1 "${1:-}"
cells=(K562 HepG2)
cell=${cells[$TASK_ID]}
bulk="$RESULTS/01_process_access"
bam="$bulk/05_subsample/$cell.accessatac.bam"
edits="$bulk/06_bam2bw_access_atac/${cell}_access_noext.bw"
peaks="$bulk/10_call_peaks/${cell}_accessatac_peaks.filtered.narrowPeak"
genome="$DATA/GRCh38/GRCh38.primary_assembly.genome.fa"
blacklist="$DATA/Blacklist/hg38-blacklist.v2.bed"
out="$RESULTS/02_tfbs_prediction/07_tobias_correct/$cell"

if ! command -v TOBIAS >/dev/null || ! TOBIAS ACCESSCorrect --help >/dev/null; then
    echo "Activate access-tobias with the ACCESSCorrect fork. See INSTALLATION.md." >&2
    exit 1
fi
for file in "$bam" "$bam.bai" "$edits" "$peaks" "$genome" "$genome.fai" "$blacklist"; do
    [[ -s "$file" ]] || { echo "Missing or empty input: $file" >&2; exit 1; }
done

mkdir -p "$out"
# ATACorrect applies the Tn5 shift. The editing track must be unshifted.
TOBIAS ATACorrect --bam "$bam" --genome "$genome" --peaks "$peaks" \
    --blacklist "$blacklist" --outdir "$out" --prefix "${cell}_ATAC" --cores "$threads"
TOBIAS ACCESSCorrect --signal "$edits" --genome "$genome" --peaks "$peaks" \
    --missing zero --outdir "$out" --prefix "${cell}_ACCESS" --cores "$threads"
for assay in ATAC ACCESS; do
    file="$out/${cell}_${assay}_corrected.bw"
    [[ -s "$file" ]] || { echo "Missing corrected signal: $file" >&2; exit 1; }
    printf '%s\n' "$file"
done
