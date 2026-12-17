#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
action="${1:?Usage: bash scripts/final_suite.sh submit DEV_RUN | status|resume|report SUITE_DIR}"
target="$(realpath "${2:?Run or suite directory required}")"
if [[ "$action" == submit ]]; then
    spatial_settings "$target/cluster.env"
else
    source "$target/source/scripts/common.sh"
    spatial_settings "$target/cluster.env"
fi
export ACCOUNT PREP_PARTITION PREP_CPUS PREP_MEM PREP_TIME
export FULL_PARTITION FULL_GPUS FULL_CPUS FULL_MEM FULL_TIME
export REPORT_PARTITION REPORT_CPUS REPORT_MEM REPORT_TIME
python_bin="$ENV_PREFIX/bin/python"
[[ -x "$python_bin" ]] || spatial_die "Python environment missing: $python_bin"
cd "$PACKAGE_ROOT"
if [[ "$action" == report ]]; then action=queue-report; fi
"$python_bin" -m spatial_ig.suite "$action" "$target"
