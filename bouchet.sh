#!/usr/bin/env bash
# A plan prints the commands without submitting. The only submitting action is "submit".
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
root="$PWD"
mode="${1:-plan}"
case "$mode" in
  plan|submit) ;;
  *) echo 'Usage: bash bouchet.sh [plan|submit]' >&2; exit 2 ;;
esac
# An external project is optional. The package already contains the input frames.
project="${PROJECT:-}"
python_bin="${PYTHON_BIN:-}"
if [[ -z "$python_bin" ]]; then
    python_bin="$(command -v python3 || command -v python || true)"
fi
if [[ -z "$python_bin" || "$python_bin" != /* || ! -x "$python_bin" ]]; then
    echo 'Activate your Python environment or set PYTHON_BIN to an absolute executable path.' >&2
    exit 1
fi
out="${OUT:-$root/runs/bouchet}"
if [[ "$out" != /* ]]; then out="$root/$out"; fi
account="${ACCOUNT:-}"
cpu="${CPU_PARTITION:-education}"
gpu="${GPU_PARTITION:-education_gpu}"
common=(--parsable "--chdir=$root" --nodes=1 --ntasks=1 --cpus-per-task=4 "--output=$out/logs/%x-%j.out" "--error=$out/logs/%x-%j.err" --kill-on-invalid-dep=yes)
if [[ -n "$account" ]]; then common+=("--account=$account"); fi
if [[ "$mode" == submit ]]; then
    command -v sbatch >/dev/null
    mkdir -p "$out/logs"
    "$python_bin" -B rerun.py verify
fi
export PROJECT="$project"
schedule_stage() {
    local stage="$1" dep="$2" wall="$3" reply
    local -a options=("${common[@]}" "--job-name=sp-$stage" "--time=$wall")
    if [[ "$stage" == prepare || "$stage" == summarize ]]; then
        options+=("--partition=$cpu" --mem=24G)
    else
        options+=("--partition=$gpu" "--gpus=${GPUS:-a40:1}" --mem=48G)
    fi
    if [[ -n "$dep" ]]; then options+=("--dependency=afterok:$dep"); fi
    options+=("$root/tools/slurm_worker.sh" "$stage" "$python_bin" "$out")
    if [[ "$mode" == plan ]]; then
        printf '%q ' sbatch "${options[@]}" >&2
        printf '\n' >&2
        printf '%s' "$stage"
    else
        reply="$(sbatch "${options[@]}")"
        reply="${reply%%;*}"
        [[ "$reply" =~ ^[0-9]+$ ]] || { echo "Unexpected job ID $reply. Check squeue." >&2; exit 1; }
        printf '%s\t%s\t%s\n' "$stage" "$reply" "$dep" | tee -a "$out/jobs.tsv" >&2
        printf '%s' "$reply"
    fi
}
prep="$(schedule_stage prepare "" 04:00:00)"
lr="$(schedule_stage horizontal "$prep" 12:00:00)"
ab="$(schedule_stage vertical "$prep" 12:00:00)"
photo="$(schedule_stage photos "$prep" 06:00:00)"
role="$(schedule_stage role "$lr:$ab" 04:00:00)"
joint="$(schedule_stage joint "$lr:$ab" 12:00:00)"
greedy="$(schedule_stage greedy "$photo" 04:00:00)"
last="$(schedule_stage summarize "$role:$joint:$greedy" 01:00:00)"
if [[ "$mode" == plan ]]; then
    echo "Plan only. No jobs submitted."
else
    echo "Summary job $last. See $out/jobs.tsv and $out/logs."
fi
