#!/bin/bash -l
set -euo pipefail
action="${1:?Suite action required}"
suite_dir="${2:?Suite directory required}"
source "$suite_dir/source/scripts/common.sh"
spatial_settings "$suite_dir/cluster.env"
spatial_activate
export ACCOUNT PREP_PARTITION PREP_CPUS PREP_MEM PREP_TIME
export FULL_PARTITION FULL_GPUS FULL_CPUS FULL_MEM FULL_TIME
export REPORT_PARTITION REPORT_CPUS REPORT_MEM REPORT_TIME
cd "$PACKAGE_ROOT"
if [[ "$action" == worker ]]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
python -m spatial_ig.suite "$action" "$suite_dir" "${@:3}"
