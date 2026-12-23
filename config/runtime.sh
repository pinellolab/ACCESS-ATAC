# Sourced from a pipeline directory. Use the active environment, including under Slurm.
settings=$(python3 "$(dirname -- "${BASH_SOURCE[0]}")/../access_paths.py") || return 1
while IFS=$'\t' read -r key value; do
    printf -v "$key" '%s' "$value"
done <<< "$settings"
unset key value settings
export RGTDATA="$RGT_DIR"
threads=${SLURM_CPUS_PER_TASK:-${ACCESS_ATAC_THREADS:-4}}
[[ $threads =~ ^[1-9][0-9]*$ ]] || { echo "Invalid CPU count: $threads" >&2; return 2; }

# Use a positional index on a workstation, or let Slurm provide it.
array_task() {
    local maximum=$1 index=${2:-${SLURM_ARRAY_TASK_ID:-}}
    if ! [[ $index =~ ^(0|[1-9][0-9]*)$ ]] || (( index > maximum )); then
        echo "Supply one task number from 0 to $maximum as the first argument or use a Slurm array." >&2
        exit 2
    fi
    TASK_ID=$index
}
