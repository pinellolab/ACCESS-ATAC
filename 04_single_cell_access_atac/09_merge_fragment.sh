#!/usr/bin/env bash

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh

in_dir=${RESULTS}/04_single_cell_access_atac/08_bam_to_fragment
out_dir=${RESULTS}/04_single_cell_access_atac/09_merge_fragment

# Create output directory if it does not exist
if [ ! -d "${out_dir}" ];  then
  mkdir -p "${out_dir}"
fi

# combine all samples
sample_ids=$(python3 samples.py ids)
fragments=()
while IFS= read -r sample; do
    fragments+=("$in_dir/$sample.fragments.tsv")
done <<< "$sample_ids"
cat "${fragments[@]}" \
| LC_ALL=C sort --parallel "$threads" -k1,1 -k2,2n -k3,3n -k4,4 \
| uniq -c \
| awk 'BEGIN{OFS="\t"}{print $2,$3,$4,$5,$1,$6}' | bgzip -c > "${out_dir}/merged.fragments.tsv.gz"

# aggregate fragments across replicates
python3 scripts/aggregate_replicates.py \
--input "${out_dir}/merged.fragments.tsv.gz" \
--output "${out_dir}/merged.fragments.aggregated.tsv"

bgzip -c "${out_dir}/merged.fragments.aggregated.tsv" > "${out_dir}/merged.fragments.aggregated.tsv.gz"
tabix -f -p bed "${out_dir}/merged.fragments.aggregated.tsv.gz"

rm "${out_dir}/merged.fragments.aggregated.tsv"

# generate ATAC fragments file
gzip -dc "${out_dir}/merged.fragments.aggregated.tsv.gz" | cut -f1-5 | bgzip -c > "${out_dir}/merged.atac.tsv.gz"
tabix -f -p bed "${out_dir}/merged.atac.tsv.gz"
