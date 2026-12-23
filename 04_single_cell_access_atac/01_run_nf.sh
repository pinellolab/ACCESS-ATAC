#!/usr/bin/env bash

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh

outdir="$RESULTS/04_single_cell_access_atac/01_run_nf"
[[ -f "$NF_PIPELINE/main.nf" ]] || { echo "Missing $NF_PIPELINE/main.nf. See INSTALLATION.md." >&2; exit 1; }
[[ -s "$MOUSE_REF/fasta/genome.fa" ]] || { echo "Missing mouse FASTA in $MOUSE_REF" >&2; exit 1; }
mkdir -p "$outdir"
python3 samples.py nextflow > "$outdir/samples.csv.tmp"
mv "$outdir/samples.csv.tmp" "$outdir/samples.csv"
# The pinned pipeline builds either index if it is absent.
indexes=()
if [[ -s "$MOUSE_REF/fasta/genome.fa.fai" ]]; then
    indexes+=(--fasta_index "$MOUSE_REF/fasta/genome.fa.fai")
fi
if compgen -G "$MOUSE_REF/bwa_meth_index/*.bwameth.c2t.bwt" > /dev/null; then
    indexes+=(--bwameth_index "$MOUSE_REF/bwa_meth_index")
fi
cd "$outdir"
nextflow run "$NF_PIPELINE" -profile "${ACCESS_ATAC_PROFILE:-docker}" -resume \
    --input "$outdir/samples.csv" --outdir "$outdir" \
    --fasta "$MOUSE_REF/fasta/genome.fa" "${indexes[@]}" --run_qualimap "$@"
