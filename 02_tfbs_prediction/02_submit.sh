#!/usr/bin/env bash
#SBATCH --job-name=02_create_labels
#SBATCH --output=logs/02_create_labels_%A_%a.out
#SBATCH --error=logs/02_create_labels_%A_%a.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --array=0-773%50          # 774 tasks, 50 concurrent

# Slurm copies the script to its spool. Submit from the pipeline directory.
here=$(dirname -- "${BASH_SOURCE[0]}")
[[ -f "$here/../config/runtime.sh" ]] || here="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$here" || exit 1
set -euo pipefail
source ../config/runtime.sh
array_task 773 "${1:-}"

# Use the same manifest and ordering for both arrays.
META="${CHIP_DIR}/tfbs_peaks_metadata.csv"
[[ -s "$META" ]] || { echo "Missing $META. Run step 01." >&2; exit 1; }
line=$(sed -n "$((TASK_ID + 2))p" "$META")
if [[ -z "$line" ]]; then echo "No row for index $TASK_ID"; exit 0; fi
IFS=, read -r cell_type tf <<< "$line"
tf=${tf%$'\r'}
python3 02_create_labels.py --cell_type "$cell_type" --tf "$tf"
