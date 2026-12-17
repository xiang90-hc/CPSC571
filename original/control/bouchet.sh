#!/usr/bin/env bash
# Submit from the Bouchet login shell. GPU forwards only run via slurm/worker.sh.
set -euo pipefail
EP_PACKAGE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$EP_PACKAGE/scripts/env.sh"
endpoint_configure
action="${1:-help}"
default_run="$EP_PACKAGE/work/runs/dev"
case "$action" in submit-confirm|submit-confirm-full) default_run="$EP_PACKAGE/work/runs/confirm";; replay) default_run="$EP_PACKAGE/work/runs/replay";; esac
run="$(realpath -m -- "${2:-$default_run}")"
if (( $# > 2 )); then echo 'Usage: bash bouchet.sh ACTION [RUN_DIR]' >&2; exit 2; fi
usage() {
    cat <<'HELP'
bash bouchet.sh doctor                        # show discovered environment, model and partitions
bash bouchet.sh submit-dev [RUN_DIR]          # full development: 40, then 184, then four IG trajectories
bash bouchet.sh submit-confirm-full [RUN_DIR] # download/cache the full public COCO val set, then run confirmation
bash bouchet.sh submit-confirm [RUN_DIR]      # confirm independently on local COCO; defaults to work/runs/confirm
bash bouchet.sh status [RUN_DIR]              # saved job IDs, Slurm state, completion markers
bash bouchet.sh export [RUN_DIR]              # write a portable RUN_DIR/results.zip with offline viewer
bash bouchet.sh report [RUN_DIR]              # partial CPU report from already written scores
bash bouchet.sh replay [RUN_DIR]              # CPU regeneration from bundled historical development records
bash bouchet.sh bootstrap [RUN_DIR]           # submit optional CPU setup separately
bash bouchet.sh bootstrap-local               # install/download on an internet-enabled shell; no inference
All relative paths are resolved from the current directory. status/report default to work/runs/dev.
Re-run the same submit command after a recoverable failure; use the same RUN_DIR.
Overrides: ENDPOINT_PROJECT, ENDPOINT_ASSETS (COCO root), ENDPOINT_TRIPLETS (frozen JSON),
ENDPOINT_PYTHON, ENDPOINT_MODEL, ENDPOINT_RUNTIME, ENDPOINT_ACCOUNT, ENDPOINT_CLUSTER_ENV,
ENDPOINT_GPU_PARTITION, ENDPOINT_GPUS, ENDPOINT_CPU_PARTITION, ENDPOINT_ARRAY_CONCURRENCY.
HELP
}
case "$action" in
    -h|--help|help) usage; exit 0;;
    doctor)
        printf 'Package: %s\nPrevious project: %s\nSettings: %s\nRuntime: %s\n' "$EP_PACKAGE" "$EP_PROJECT" "${EP_SETTINGS:-defaults}" "$EP_RUNTIME"
        printf 'CPU: %s  GPU: %s (%s)  Account: %s\n' "$EP_CPU_PART" "$EP_GPU_PART" "$EP_GPU_SPEC" "${EP_ACCOUNT:-default}"
        printf 'Python: %s\n' "$(endpoint_python || echo 'will install pinned environment')"
        printf 'Qwen pin: %s\nModel: %s\n' "$EP_HF_REV" "$(endpoint_model || echo 'will download pinned snapshot')"
        printf 'COCO: %s (confirmation only)\n' "${ENDPOINT_ASSETS:-$EP_PROJECT/work/data/coco}"
        command -v sbatch || echo 'sbatch unavailable here'
        exit 0;;
    bootstrap-local) endpoint_bootstrap; exit;;
    status)
        if [[ ! -d "$run/slurm" ]]; then echo "No submission record: $run"; exit 0; fi
        echo "Run: $run"
        if [[ -s "$run/slurm/jobs.tsv" ]]; then
            cat "$run/slurm/jobs.tsv"
            ids="$(awk -F '\t' '{print $2}' "$run/slurm/jobs.tsv" | paste -sd, -)"
            if command -v sacct >/dev/null; then sacct -X -j "$ids" --format=JobID,State,ExitCode,Elapsed || true; fi
            if command -v squeue >/dev/null; then squeue -u "${USER:-$(id -un)}" || true; fi
        fi
        if [[ -f "$run/manifest.json" ]]; then
            (cd "$EP_PACKAGE" && python3 -m endpoint.cli status --run "$run") || :
        fi
        echo "Logs: $run/logs"
        if [[ -d "$run/slurm/done" ]]; then
            printf 'Finished stages/tasks: '; find "$run/slurm/done" -type f | wc -l
        fi
        exit 0;;
    report|replay|export)
        py="$(endpoint_python || command -v python3)"
        [[ "$action" == replay || -d "$run" ]] || { echo "Run directory missing: $run" >&2; exit 2; }
        cd "$EP_PACKAGE"; exec "$py" -m endpoint.cli "$action" --run "$run";;
    submit-dev|submit-confirm|submit-confirm-full|bootstrap) ;;
    *) usage >&2; exit 2;;
esac

for cmd in sbatch squeue flock; do command -v "$cmd" >/dev/null || { echo "Missing $cmd. Run this command on Bouchet." >&2; exit 2; }; done
[[ "$EP_FANOUT" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid array concurrency: $EP_FANOUT" >&2; exit 2; }
mkdir -p -- "$run/logs" "$run/slurm/done"
exec 9>"$run/slurm/submit.lock"
flock 9
split=dev
[[ "$action" != submit-confirm && "$action" != submit-confirm-full ]] || split=confirm
absolute_optional() { if [[ -n "$1" ]]; then realpath -m -- "$1"; fi; }
assets="$(absolute_optional "${ENDPOINT_ASSETS:-}")"
triplets="$(absolute_optional "${ENDPOINT_TRIPLETS:-}")"
exclusions="$(absolute_optional "${ENDPOINT_EXTRA_EXCLUSIONS:-}")"
if [[ "$action" == submit-confirm-full && -z "$assets" ]]; then assets="$(realpath -m -- "$EP_RUNTIME/coco")"; fi
if [[ "$action" != bootstrap ]]; then
    target="$run/slurm/input.env"
    tmp="$(mktemp "$run/slurm/input.XXXXXX")"
    printf 'EP_SPLIT=%q\nEP_ASSETS=%q\nEP_TRIPLETS=%q\nEP_EXCLUSIONS=%q\n' "$split" "$assets" "$triplets" "$exclusions" > "$tmp"
    if [[ -f "$target" ]]; then
        if ! cmp -s "$target" "$tmp"; then rm -f -- "$tmp"; echo "Input configuration changed at $run; use the original inputs to resume, or a fresh RUN_DIR." >&2; exit 2; fi
        rm -f -- "$tmp"
    else
        mv -- "$tmp" "$target"
    fi
fi

# A file written atomically before sbatch keeps effective settings independent of the
# login shell from which a later job or status check happens to be run.
envfile="$(mktemp "$run/slurm/environment.XXXXXX")"
for key in ENDPOINT_PYTHON ENDPOINT_MODEL ENDPOINT_BASE_PYTHON CONDA_MODULE ENV_PREFIX ENV_NAME HF_HOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE DATA_ROOT; do
    printf '%s=%q\n' "$key" "${!key:-}" >> "$envfile"
done
printf 'ENDPOINT_PROJECT=%q\nENDPOINT_RUNTIME=%q\nENDPOINT_CLUSTER_ENV=%q\n' "$EP_PROJECT" "$EP_RUNTIME" "$EP_SETTINGS" >> "$envfile"
mv -- "$envfile" "$run/slurm/environment.env"

# Distinguish a controller outage from "no active jobs": never silently duplicate an
# entire submission when squeue itself is unavailable.
queue="$(squeue -h -u "${USER:-$(id -un)}" -o '%i|%T|%r')"
ledger="$run/slurm/jobs.tsv"
touch "$ledger"
parent=""
submit_stage() {
    local stage="$1" class="$2" dep="${3:-}" count="${4:-0}" old_id old_dep row token have_all i reply
    local -a args
    if [[ "$class" == array ]]; then
        have_all=true
        for ((i=0;i<count;i++)); do [[ -e "$run/slurm/done/${stage}.$i" ]] || { have_all=false; break; }; done
        if "$have_all"; then parent=""; return; fi
    elif [[ -e "$run/slurm/done/$stage" ]]; then parent=""; return; fi
    row="$(awk -F '\t' -v tag="$stage" '$1==tag {v=$2 "|" $3} END{print v}' "$ledger")"
    old_id="${row%%|*}"; old_dep="${row#*|}"
    if [[ -n "$old_id" && ( -z "$dep" || "$old_dep" == "$dep" ) ]] && \
       awk -F'|' -v job="$old_id" '$1==job || index($1,job "_")==1 {if ($3!="DependencyNeverSatisfied") ok=1} END{exit !ok}' <<<"$queue"; then
        parent="$old_id"; printf 'Using active %-16s %s\n' "$stage" "$parent"; return
    fi
    args=(--parsable "--job-name=ep-$stage" "--chdir=$EP_PACKAGE" --export=ALL)
    if [[ "$class" == array ]]; then args+=("--output=$run/logs/$stage-%A_%a.log")
    else args+=("--output=$run/logs/$stage-%j.log"); fi
    [[ -z "$EP_ACCOUNT" ]] || args+=("--account=$EP_ACCOUNT")
    [[ -z "$dep" ]] || args+=("--dependency=afterok:$dep" --kill-on-invalid-dep=yes)
    case "$class" in
        cpu)
            args+=("--partition=$EP_CPU_PART" "--cpus-per-task=${ENDPOINT_CPU_CPUS:-${PREP_CPUS:-4}}" "--mem=${ENDPOINT_CPU_MEM:-${PREP_MEM:-24G}}" "--time=${ENDPOINT_CPU_TIME:-${PREP_TIME:-06:00:00}}");;
        gpu|array)
            args+=("--partition=$EP_GPU_PART" "--gpus=$EP_GPU_SPEC" "--cpus-per-task=${ENDPOINT_GPU_CPUS:-${FULL_CPUS:-4}}" "--mem=${ENDPOINT_GPU_MEM:-${FULL_MEM:-48G}}" "--time=${ENDPOINT_GPU_TIME:-${FULL_TIME:-12:00:00}}")
            [[ "$class" != array ]] || args+=("--array=0-$((count-1))%$EP_FANOUT");;
    esac
    reply="$(sbatch "${args[@]}" "$EP_PACKAGE/slurm/worker.sh" "$EP_PACKAGE" "$run" "$stage")"
    token="${reply%%;*}"
    if [[ ! "$token" =~ ^[0-9]+$ ]]; then echo "Unexpected sbatch reply: $reply" >&2; exit 1; fi
    printf '%s\t%s\t%s\n' "$stage" "$token" "$dep" >> "$ledger"
    parent="$token"; printf 'Submitted    %-16s %s\n' "$stage" "$token"
}
# Avoid an unnecessary queued install on a configured first run. Workers recheck
# exact versions and the pinned snapshot before running any model inference.
if [[ "$action" == bootstrap ]] || ! endpoint_python >/dev/null || ! endpoint_model >/dev/null; then
    [[ -z "${ENDPOINT_PYTHON:-}" ]] || endpoint_python >/dev/null
    [[ -z "${ENDPOINT_MODEL:-}" ]] || endpoint_model >/dev/null
    if [[ -e "$run/slurm/done/setup" ]] && { ! endpoint_python >/dev/null || ! endpoint_model >/dev/null; }; then
        # An environment or cache disappeared after the original successful setup.
        rm -- "$run/slurm/done/setup"
    fi
    submit_stage setup cpu
fi
if [[ "$action" != bootstrap ]]; then
    if [[ "$action" == submit-confirm-full ]]; then submit_stage fetch-coco cpu "$parent"; fi
    submit_stage prepare cpu "$parent"
    submit_stage endpoint gpu "$parent"
    submit_stage endpoint-report cpu "$parent"
    submit_stage rest gpu "$parent"
    submit_stage behavior-report cpu "$parent"
    submit_stage attribution array "$parent" 4
    submit_stage final-report cpu "$parent"
fi
printf 'Run: %s\nProgress: bash %q status %q\nLogs: %s/logs\n' "$run" "$EP_PACKAGE/bouchet.sh" "$run" "$run"
