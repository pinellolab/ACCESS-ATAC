#!/usr/bin/env bash
set -euo pipefail
[[ $# == 4 ]] || { echo "Expected SNPS_TSV GENOME_FASTA MODEL_H5 OUTPUT_PREFIX" >&2; exit 2; }
mkdir -p "$(dirname "$4")"
python3 "$(dirname "$0")/snp_scoring.py" -snps "$1" -g "$2" -m "$3" -op "$4" -bs 64 -dm 0
