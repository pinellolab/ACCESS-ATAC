#!/usr/bin/env bash
#SBATCH --job-name=05_subsample
#SBATCH --output=logs/05_subsample.out
#SBATCH --error=logs/05_subsample.err
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=8:00:00

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh

THREADS=$threads
IN_DIR=${RESULTS}/01_process_access/02_filter
OUT_DIR=${RESULTS}/01_process_access/05_subsample
mkdir -p "${OUT_DIR}"

SEED=42
TARGET=${ACCESS_ATAC_TARGET_READS:-200000000}
[[ "$TARGET" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid target read depth" >&2; exit 2; }

# Keep the SAMtools seed fixed. The historical command concatenated "42" and
# "0.xxx" (effective seed 420). A fraction of 1 would incorrectly select zero.
subsample() {
    local input=$1 output=$2 count=$3
    shift 3
    (( count > 0 )) || { echo "No eligible reads in $input" >&2; return 1; }
    local -a options=()
    if (( TARGET < count )); then
        options=(-s "$(awk -v t="$TARGET" -v n="$count" -v seed="$SEED" 'BEGIN {printf "%d%.8f", seed, t/n}')")
        samtools view -@ "$THREADS" -b "$@" "${options[@]}" "$input" > "$output"
    else
        samtools view -@ "$THREADS" -b "$@" "$input" > "$output"
    fi
    samtools index -@ "$THREADS" "$output"
}

for sample in HepG2 K562; do
    echo "[$(date)] ${sample}"

    access_bam=${IN_DIR}/${sample}.concurrent.accessatac.bam
    atac_bam=${IN_DIR}/${sample}.encode.atacseq.bam

    # --- ACCESS (single-end): count all primary reads ---
    n_access=$(samtools view -c -F 0x900 "${access_bam}")
    subsample "$access_bam" "$OUT_DIR/${sample}.accessatac.bam" "$n_access"

    # --- ATAC (paired-end): only properly paired reads (-f 0x2) ---
    n_atac=$(samtools view -c -f 0x2 -F 0x900 "${atac_bam}")
    subsample "$atac_bam" "$OUT_DIR/${sample}.atacseq.bam" "$n_atac" -f 0x2

    echo "  ACCESS: ${n_access} -> $(samtools view -c -F 0x900 "${OUT_DIR}/${sample}.accessatac.bam")"
    echo "  ATAC:   ${n_atac} -> $(samtools view -c -F 0x900 "${OUT_DIR}/${sample}.atacseq.bam")"
done

echo "[$(date)] done"
