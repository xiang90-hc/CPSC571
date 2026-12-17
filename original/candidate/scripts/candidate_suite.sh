#!/bin/bash -l
set -euo pipefail
action="${1:-}"
case "$action" in
  submit|status|resume|plan)
    repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    original="$(realpath -m "${2:-$repo/work/runs/final-suite-20261103T202613Z-dev-3506435}")"
    output="$(realpath -m "${3:-$(dirname "$original")/candidate-search-$(basename "$original")}")"
    ;;
  worker|report)
    # Slurm executes a spool copy of this script; use the recorded absolute paths.
    original="${2:?Missing source suite}"
    output="${3:?Missing candidate output}"
    repo="$output/source"
    ;;
  *) echo "Usage: bash scripts/candidate_suite.sh {submit|status|resume|plan} [SOURCE_SUITE [OUTPUT]]" >&2; exit 2 ;;
esac
if [[ -f "$output/source/scripts/common.sh" ]]; then repo="$output/source"; fi
source "$repo/scripts/common.sh"
settings="$output/cluster.env"
if [[ ! -f "$settings" ]]; then settings="$original/cluster.env"; fi
if [[ ! -f "$settings" ]]; then settings="$repo/configs/cluster.env"; fi
spatial_settings "$settings"
export ENV_PREFIX ENV_NAME HF_HOME ACCOUNT CONDA_MODULE FULL_PARTITION FULL_CPUS FULL_MEM FULL_TIME FULL_GPUS
export REPORT_PARTITION REPORT_CPUS REPORT_MEM REPORT_TIME ARRAY_CONCURRENCY
cd "$repo"
case "$action" in
  worker|report) spatial_activate; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ;;
esac
exec "$ENV_PREFIX/bin/python" -m spatial_ig.candidate_suite "$action" "$original" "$output"
