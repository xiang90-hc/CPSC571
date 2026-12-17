#!/usr/bin/env bash
# Submit on a Bouchet login node. Only the compute job runs Python.
set -euo pipefail

usage() {
    cat <<'HELP'
bash run.sh all                         # full run with the two-trajectory gate
bash run.sh submit [pilot|full]         # same as all if mode omitted
bash run.sh status [pilot|full]         # default full
bash run.sh resume [pilot|full]         # same worker, reuses verified output
bash run.sh report [pilot|full]         # rebuild report only on a CPU node
bash run.sh dry-run [pilot|full]        # print sbatch command without submission
Absolute paths: ORDER_ORIGINAL, ORDER_EXPERIMENTS, ORDER_PYTHON, ORDER_SNAPSHOT
Slurm: ORDER_ACCOUNT, ORDER_GPUS, ORDER_CPUS, ORDER_MEM,
       ORDER_TIME, ORDER_CPU_PARTITION, ORDER_REPORT_CPUS, ORDER_REPORT_MEM,
       ORDER_REPORT_TIME. Set ORDER_ACCOUNT='' to use the Slurm default.
HELP
}
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

cmd=${1:-help}
mode=${2:-full}
[[ $# -le 2 ]] || die 'Too many arguments. See bash run.sh help.'
case "$cmd" in
    help|-h|--help) usage; exit 0 ;;
    all) [[ "$mode" == full ]] || die 'Use bash run.sh submit pilot for a pilot.' ;;
    submit|resume|dry-run|status|report) ;;
    *) usage >&2; exit 2 ;;
esac
case "$mode" in
    pilot) expected=2 ;;
    full) expected=40 ;;
    *) die 'Choose pilot or full.' ;;
esac

pkg="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
work="$pkg/work/$mode"
original="${ORDER_ORIGINAL:-${pkg%/*}/spatial_path_ig}"
# Use packaged inputs when the archived project tree is unavailable.
default_experiments="$original/work/runs/final-suite-20261103T202613Z-dev-3506435/experiments"
if [[ ! -d "$default_experiments" && -d "$pkg/../../reference/suite/experiments" ]]; then
    default_experiments="$(cd "$pkg/../../reference/suite/experiments" && pwd -P)"
fi
experiments="${ORDER_EXPERIMENTS:-$default_experiments}"
python_bin="${ORDER_PYTHON:-$original/work/data/envs/spatial-ig/bin/python}"
if [[ -z "${ORDER_PYTHON:-}" && ! -x "$python_bin" ]]; then
    python_bin="$(command -v python3 || command -v python)"
fi
snapshot="${ORDER_SNAPSHOT:-}"
account="${ORDER_ACCOUNT:-}"
printf 'Read-only experiments: %s\nOutput: %s\n' "$experiments" "$work"

if [[ "$cmd" == status ]]; then
    if [[ -s "$work/jobs.tsv" ]]; then
        printf 'Recent submissions (stage, job ID, UTC)\n'
        tail -n 10 "$work/jobs.tsv"
        ids=$(tail -n 10 "$work/jobs.tsv" | awk -F '\t' '$2 ~ /^[0-9]+$/ {print $2}' | paste -sd, -)
        if [[ -n "$ids" ]]; then
            if command -v sacct >/dev/null; then
                sacct -X -j "$ids" --format=JobID,Partition%20,State,Elapsed,Timelimit,ExitCode ||
                    printf 'sacct temporarily unavailable.\n' >&2
            fi
            if command -v squeue >/dev/null; then
                # Filtering the user queue avoids Slurm's invalid-ID error for finished jobs.
                squeue -h -u "$(id -un)" -o '%i|%P|%T|%M|%R' |
                    awk -F'|' -v ids=",$ids," 'index(ids, "," $1 ",")' ||
                    printf 'squeue temporarily unavailable.\n' >&2
            fi
        fi
    else
        printf 'No submissions recorded for %s.\n' "$mode"
    fi
    shopt -s nullglob
    tasks=("$work"/tasks/*.json)
    printf '%s %d/%d task files written\n' "$mode" "${#tasks[@]}" "$expected"
    if [[ -s "$work/results.zip" && ${#tasks[@]} -eq "$expected" ]]; then
        printf 'Download: %s/results.zip\n' "$work"
    else
        printf 'No results archive yet.\n'
    fi
    printf 'Logs: %s/logs/\n' "$work"
    exit 0
fi

for path in "$original" "$experiments" "$python_bin" "${snapshot:-/}"; do
    [[ "$path" == /* ]] || die "Use an absolute path: $path"
done
stage=run
if [[ "$cmd" == report ]]; then
    stage=report
    resources=("--partition=${ORDER_CPU_PARTITION:-education}" "--cpus-per-task=${ORDER_REPORT_CPUS:-2}"
               "--mem=${ORDER_REPORT_MEM:-8G}" "--time=${ORDER_REPORT_TIME:-01:00:00}")
else
    resources=("--partition=education_gpu" "--gpus=${ORDER_GPUS:-a40:1}"
               "--cpus-per-task=${ORDER_CPUS:-4}" "--mem=${ORDER_MEM:-48G}" "--time=${ORDER_TIME:-04:00:00}")
fi
[[ -z "$account" ]] || resources+=("--account=$account")
sbatch_args=(--parsable --nodes=1 --ntasks=1 "--chdir=$pkg" "--job-name=frozen-$mode-$stage"
             "--output=$work/logs/$stage-%j.log" "--error=$work/logs/$stage-%j.err"
             "${resources[@]}" "$pkg/job.sh" "$pkg" "$stage" "$mode" "$original" "$experiments" "$python_bin")
[[ -z "$snapshot" ]] || sbatch_args+=("$snapshot")
if [[ "$cmd" == dry-run ]]; then
    printf '%q ' sbatch "${sbatch_args[@]}"
    printf '\n'
    exit 0
fi

for tool in sbatch squeue flock; do
    command -v "$tool" >/dev/null || die "$tool unavailable. Use a Bouchet login node."
done
[[ -f "$pkg/experiment.py" && -f "$pkg/job.sh" ]] || die "Incomplete package at $pkg"
[[ -x "$python_bin" ]] || die "Missing Python executable $python_bin. Set ORDER_PYTHON."
[[ -s "$pkg/reference.zip" ]] || die "Missing bundled reference.zip. Extract the complete package."
[[ -s "$pkg/role_swap_37104590.csv.gz" ]] || die "Missing original Role Swap reference. Extract the complete package."
if [[ "$stage" == run && -n "$snapshot" ]]; then
    [[ -d "$snapshot" ]] || die "Missing ORDER_SNAPSHOT directory $snapshot"
fi
for input in "$original" "$experiments" "$snapshot"; do
    [[ -n "$input" ]] || continue
    [[ "$(realpath -m -- "$work")/" != "$(realpath -m -- "$input")/"* ]] ||
        die 'Unpack frozen_order beside the original project, outside read-only input directories.'
done

mkdir -p "$work/logs"
# Serialize submission on shared storage, then check the live queue for this mode.
exec 8>>"$work/submit.lock"
flock -n 8 || die 'Another submission is in progress.'
if [[ -s "$work/jobs.tsv" ]]; then
    active=$(squeue -h -u "$(id -un)" -o '%i') || die 'Cannot verify prior job status with squeue.'
    if [[ -n "$active" ]]; then
        existing=$(awk -F '\t' 'NR==FNR {queued[$1]=1;next} ($2 in queued) {print $2}' \
                   <(printf '%s\n' "$active" | awk 'NF {print $1}') "$work/jobs.tsv")
        [[ -z "$existing" ]] || die "Already queued or running for $mode: $existing"
    fi
fi

reply=$(sbatch "${sbatch_args[@]}")
job=${reply%%;*}
[[ "$job" =~ ^[0-9]+$ ]] || die "Check squeue before retrying. Unexpected sbatch response: $reply"
printf '%s\t%s\t%s\n' "$stage" "$job" "$(date -u +%FT%TZ)" >> "$work/jobs.tsv"
printf 'Submitted %s (%s), JobID %s\nMonitor: bash run.sh status %s\nLogs: %s/logs/%s-%s.{log,err}\n' \
    "$stage" "$mode" "$job" "$mode" "$work" "$stage" "$job"
