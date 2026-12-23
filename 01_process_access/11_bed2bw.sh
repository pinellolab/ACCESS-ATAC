#!/usr/bin/env bash
#SBATCH --job-name=11_bed2bw
#SBATCH --output=logs/11_bed2bw.out
#SBATCH --error=logs/11_bed2bw.err
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=6:00:00

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh

THREADS=$threads
SORT_MEM=32G
IN_DIR=${RESULTS}/01_process_access/10_call_peaks   # sorted insertion BEDs
OUT_DIR=${RESULTS}/01_process_access/11_bed2bw
CHROM_SIZES=${DATA}/GRCh38/core.chrom.sizes
mkdir -p "${OUT_DIR}"

for sample in HepG2 K562; do
    for assay in accessatac atacseq; do
        bed=${IN_DIR}/${sample}.${assay}.insertions.bed
        bg=${OUT_DIR}/${sample}.${assay}.bedgraph
        bw=${OUT_DIR}/${sample}.${assay}.bw

        # CPM scale factor (1e6 / total insertions) so tracks are comparable
        n=$(wc -l < "${bed}")
        scale=$(awk -v n=${n} 'BEGIN{printf "%.8f", 1000000/n}')
        echo "[$(date)] ${sample} ${assay}: ${n} insertions, scale=${scale}"

        # BED already coordinate-sorted; genomecov -> re-sort bedGraph for bigWig
        bedtools genomecov -i "${bed}" -g "${CHROM_SIZES}" -bg -scale "${scale}" \
          | LC_ALL=C sort -k1,1 -k2,2n --parallel="${THREADS}" -S "${SORT_MEM}" \
          > "${bg}"

        bedGraphToBigWig "${bg}" "${CHROM_SIZES}" "${bw}"
        rm "${bg}"
        echo "[$(date)] wrote ${bw}"
    done
done

echo "[$(date)] done"
