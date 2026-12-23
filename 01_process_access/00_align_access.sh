#!/usr/bin/env bash
# Optional entry point for the study's already deduplicated, single-end FASTQs.
set -euo pipefail
cd "$(dirname "$0")"
source ../config/runtime.sh
fastq="$FASTQ"
dest="$DATA/Concurrent_ACCESS_ATAC"
ref="$DATA/GRCh38/hg38_core.fa"
mkdir -p "$dest"
[[ -s "$ref" ]] || { echo "Missing $ref. See INSTALLATION.md." >&2; exit 1; }
if [[ ! -s "$ref.bwameth.c2t.bwt" ]]; then bwameth.py index "$ref"; fi
for cell in K562 HepG2; do
    bam="$dest/062424_${cell}_concurrent_ACCESS-ATAC.dedup.hg38_core.bam"
    if [[ -s "$bam" ]]; then
        samtools quickcheck "$bam"
        if [[ ! -f "$bam.bai" ]]; then samtools index "$bam"; fi
        continue
    fi
    reps=(1 2)
    if [[ $cell == HepG2 ]]; then reps=(3); fi
    pieces=()
    for rep in "${reps[@]}"; do
        fq="$fastq/062424_${cell}_concurrent_ACCESS-ATAC_rep$rep.dedup.fastq.gz"
        [[ -s "$fq" ]] || { echo "Missing $fq" >&2; exit 1; }
        part="$dest/$cell.rep$rep.bam"
        if [[ ! -f "$part" ]]; then
            bwameth.py --threads "$threads" --reference "$ref" "$fq" |
                samtools view -b -F 4 - |
                samtools sort -@ 3 -m 4G -o "$part.tmp.bam" -
            samtools quickcheck "$part.tmp.bam"
            mv "$part.tmp.bam" "$part"
        fi
        samtools quickcheck "$part"
        pieces+=("$part")
    done
    if (( ${#pieces[@]} == 1 )); then
        mv "${pieces[0]}" "$bam"
    else
        samtools merge -@ "$threads" -o "$bam" "${pieces[@]}"
    fi
    samtools index "$bam"
done
