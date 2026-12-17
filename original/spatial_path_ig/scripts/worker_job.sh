#!/bin/bash -l
set -euo pipefail
run_dir="${1:?Run directory required}"
source "$run_dir/source/scripts/common.sh"
spatial_settings "$run_dir/cluster.env"
spatial_activate
cd "$PACKAGE_ROOT"
# Cached weights are mandatory here. Network downloads belong to preparation.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m pip freeze > "$run_dir/logs/environment-${SLURM_JOB_ID:-local}-${SLURM_ARRAY_TASK_ID:-0}.txt"
if [[ "${2:-}" == all ]]; then
    task_count="$(awk 'NF { n++ } END { print n+0 }' "$run_dir/tasks.jsonl")"
    for ((task_index=0; task_index<task_count; task_index++)); do
        python -m spatial_ig.cli worker --run-dir "$run_dir" --task-index "$task_index"
    done
else
    python -m spatial_ig.cli worker --run-dir "$run_dir" --task-index "${SLURM_ARRAY_TASK_ID:?Missing array task index}"
fi
