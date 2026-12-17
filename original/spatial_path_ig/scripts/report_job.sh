#!/bin/bash -l
set -euo pipefail
run_dir="${1:?Run directory required}"
source "$run_dir/source/scripts/common.sh"
spatial_settings "$run_dir/cluster.env"
spatial_activate
cd "$PACKAGE_ROOT"
python -m spatial_ig.cli report --run-dir "$run_dir"
printf 'Results: %s\n' "$run_dir"
