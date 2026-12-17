#!/usr/bin/env bash
# CPU-only functional check. Uses a toy scorer, not Qwen or research evidence.
set -euo pipefail
package_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$package_root"
export PYTHONPATH="$package_root${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export SPATIAL_DATA_ROOT="${SPATIAL_DATA_ROOT:-$package_root/work/mock-data}"
run_dir="${1:-$package_root/work/mock-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
python -m spatial_ig.cli prepare --config configs/mock.yaml --output "$run_dir" --split smoke
task_count="$(awk 'NF { n++ } END { print n+0 }' "$run_dir/tasks.jsonl")"
for ((task_index=0; task_index<task_count; task_index++)); do
    python -m spatial_ig.cli worker --run-dir "$run_dir" --task-index "$task_index"
done
python -m spatial_ig.cli report --run-dir "$run_dir"
printf 'CPU mock pipeline completed: %s\n' "$run_dir"
