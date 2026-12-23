#!/usr/bin/env bash

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh

in_dir=${RESULTS}/04_single_cell_access_atac/06_add_barcodes
out_dir=${RESULTS}/04_single_cell_access_atac/08_bam_to_fragment

# Create output directory if it does not exist
if [ ! -d "${out_dir}" ]; then
  mkdir -p "${out_dir}"
fi

# Tune these so you don't oversubscribe CPU/IO:
JOBS=${ACCESS_ATAC_JOBS:-1}
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid ACCESS_ATAC_JOBS" >&2; exit 2; }
SORT_THREADS=$((threads / JOBS))
if (( SORT_THREADS == 0 )); then SORT_THREADS=1; fi

pids=()

process_sample () {
  local sample="$1"

  in_bam="${in_dir}/${sample}.bam"
  ns_bam="${out_dir}/${sample}.namesort.bam"
  frag="${out_dir}/${sample}.fragments.tsv"

  samtools sort -@ "${SORT_THREADS}" -n -o "${ns_bam}" "${in_bam}"

  python3 scripts/bam_to_fragments.py \
      --bam "${ns_bam}" \
      --out "${frag}" \
      --cell-tag CB \
      --min-mapq 30 \
      --add-access \
      --ref-fasta "${MOUSE_REF}/fasta/genome.fa"

  rm "${ns_bam}"
}

# Launch one subshell per sample (parallel)
sample_ids=$(python3 samples.py ids)
while IFS= read -r sample; do
  (
    process_sample "${sample}"
  ) &
  pids+=("$!")
  # optional: throttle to at most $JOBS concurrent samples
  if (( ${#pids[@]} >= JOBS )); then
    wait "${pids[0]}"
    pids=("${pids[@]:1}")
  fi
done <<< "$sample_ids"
for pid in "${pids[@]}"; do wait "$pid"; done
