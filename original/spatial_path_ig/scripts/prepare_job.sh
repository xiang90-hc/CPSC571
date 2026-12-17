#!/bin/bash -l
set -euo pipefail
run_dir="${1:?Run directory required}"
split="${2:?Split required}"
source "$run_dir/source/scripts/common.sh"
spatial_settings "$run_dir/cluster.env"
spatial_activate
cd "$PACKAGE_ROOT"
if [[ "$split" == resume ]]; then
    split="$(cat "$run_dir/split.txt")"
else
    # prepare downloads only the datasets used by this split and pins the model.
    python -m spatial_ig.cli prepare --config "$run_dir/config.yaml" --output "$run_dir" --split "$split"
fi
[[ -s "$run_dir/tasks.jsonl" ]] || spatial_die 'No tasks generated; refusing to submit an empty array.'
task_count="$(awk 'NF { n++ } END { print n+0 }' "$run_dir/tasks.jsonl")"
[[ "$task_count" =~ ^[1-9][0-9]*$ ]] || spatial_die 'Invalid task count.'
spatial_account_args
partition="$FULL_PARTITION"; gpus="$FULL_GPUS"; cpus="$FULL_CPUS"; mem="$FULL_MEM"; walltime="$FULL_TIME"; concurrency="$ARRAY_CONCURRENCY"
if [[ "$split" == smoke ]]; then
    partition="$SMOKE_PARTITION"; gpus="$SMOKE_GPUS"; cpus="$SMOKE_CPUS"; mem="$SMOKE_MEM"; walltime="$SMOKE_TIME"; concurrency=1
fi
[[ "$concurrency" =~ ^[1-9][0-9]*$ ]] || spatial_die 'ARRAY_CONCURRENCY must be a positive integer.'
# gpu_devel permits only one submitted/running job per user. Use a single job
# that loops over smoke tasks instead of an array with multiple pending tasks.
if [[ "$split" == smoke ]]; then
    worker_id="$(spatial_submit "${ACCOUNT_ARGS[@]}" --partition="$partition" --gpus="$gpus" --cpus-per-task="$cpus" --mem="$mem" --time="$walltime" --job-name=spatial-smoke --output="$run_dir/logs/worker-%j.out" --error="$run_dir/logs/worker-%j.err" "$PACKAGE_ROOT/scripts/worker_job.sh" "$run_dir" all)"
else
    worker_id="$(spatial_submit "${ACCOUNT_ARGS[@]}" --partition="$partition" --gpus="$gpus" --cpus-per-task="$cpus" --mem="$mem" --time="$walltime" --array="0-$((task_count-1))%$concurrency" --job-name=spatial-ig --output="$run_dir/logs/worker-%A_%a.out" --error="$run_dir/logs/worker-%A_%a.err" "$PACKAGE_ROOT/scripts/worker_job.sh" "$run_dir")"
fi
spatial_record_job "$run_dir" workers "$worker_id"
report_id="$(spatial_submit "${ACCOUNT_ARGS[@]}" --partition="$REPORT_PARTITION" --cpus-per-task="$REPORT_CPUS" --mem="$REPORT_MEM" --time="$REPORT_TIME" --dependency="afterany:$worker_id" --job-name=spatial-report --output="$run_dir/logs/report-%j.out" --error="$run_dir/logs/report-%j.err" "$PACKAGE_ROOT/scripts/report_job.sh" "$run_dir")"
spatial_record_job "$run_dir" report "$report_id"
printf 'Prepared %s tasks. Workers: %s; report: %s\n' "$task_count" "$worker_id" "$report_id"
