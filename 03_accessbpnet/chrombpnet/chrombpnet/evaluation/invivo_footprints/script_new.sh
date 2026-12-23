#!/usr/bin/env bash
set -euo pipefail
# Batch input is a headerless TSV of SHAP prefix, MoDISco HDF5, peaks BED and output directory.
sheet=${1:?Supply a four-column TSV. See script.sh}
while IFS=$'\t' read -r prefix modisco peaks output; do
    [[ -n "$prefix" ]] || continue
    [[ -n "$modisco" && -n "$peaks" && -n "$output" ]] || exit 2
    bash "$(dirname "$0")/script.sh" "$prefix" "$modisco" "$peaks" "$output"
done < "$sheet"
