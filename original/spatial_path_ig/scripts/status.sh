#!/usr/bin/env bash
set -euo pipefail
run_dir="${1:?Usage: bash scripts/status.sh RUN_DIR}"
[[ -f "$run_dir/jobs.tsv" ]] || { printf 'Missing %s/jobs.tsv\n' "$run_dir" >&2; exit 1; }
cat "$run_dir/jobs.tsv"
ids="$(awk 'NR>1 && $2 ~ /^[0-9]+$/ { if (n++) printf ","; printf "%s",$2 }' "$run_dir/jobs.tsv")"
if [[ -n "$ids" ]]; then
    squeue --jobs="$ids" --format='%.18i %.12P %.24j %.8T %.12M %.6D %R' || true
    sacct --jobs="$ids" --format=JobID,State,Elapsed,MaxRSS,ExitCode || true
fi
printf '\nLogs: %s/logs\n' "$run_dir"
printf 'Last preparation log:\n'
latest="$(find "$run_dir/logs" -maxdepth 1 -type f -name 'prepare-*.out' -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)"
[[ -z "$latest" ]] || tail -12 "$latest"
printf '\nTo refresh the report: bash scripts/submit.sh report %q\n' "$run_dir"
printf 'To resume incomplete tasks: bash scripts/submit.sh resume %q\n' "$run_dir"
