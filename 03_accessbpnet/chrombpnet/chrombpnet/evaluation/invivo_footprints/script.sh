#!/usr/bin/env bash
set -euo pipefail
# Usage: bash script.sh SHAP_PREFIX MODISCO_H5 PEAKS_BED OUTDIR
[[ $# == 4 ]] || { echo "Expected SHAP_PREFIX MODISCO_H5 PEAKS_BED OUTDIR" >&2; exit 2; }
mkdir -p "$4"
python3 "$(dirname "$0")/tf_modiscohits.py" --outdir="$4/" "$1" "$2" "$3"
