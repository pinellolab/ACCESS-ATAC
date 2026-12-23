#!/usr/bin/env bash
# Optional public controls. Merge order comes from @PG records in the study BAMs.
set -euo pipefail
cd "$(dirname "$0")"
source ../config/runtime.sh
dest="$DATA/encode_atac"
mkdir -p "$dest"
for cell in K562 HepG2; do
    inputs=()
    while read -r tissue id md5; do
        [[ "$cell" == "$tissue" ]] || continue
        bam="$dest/$id.bam"
        if [[ ! -f "$bam" ]]; then
            wget -c -O "$bam.part" "https://www.encodeproject.org/files/$id/@@download/$id.bam"
            printf '%s  %s\n' "$md5" "$bam.part" | md5sum -c -
            mv "$bam.part" "$bam"
        else
            printf '%s  %s\n' "$md5" "$bam" | md5sum -c -
        fi
        inputs+=("$bam")
    done < encode_atac.tsv
    (( ${#inputs[@]} == 3 )) || exit 1
    if [[ ! -f "$dest/$cell.bam" ]]; then
        samtools merge -@ "$threads" -o "$dest/$cell.bam.tmp.bam" "${inputs[@]}"
        samtools quickcheck "$dest/$cell.bam.tmp.bam"
        mv "$dest/$cell.bam.tmp.bam" "$dest/$cell.bam"
    fi
    samtools quickcheck "$dest/$cell.bam"
    samtools index "$dest/$cell.bam"
done
