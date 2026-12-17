#!/usr/bin/env bash
set -euo pipefail
EP_PACKAGE="$1"; run="$2"; stage="$3"
source "$run/slurm/environment.env"
source "$EP_PACKAGE/scripts/env.sh"
endpoint_configure
cd "$EP_PACKAGE"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MPLBACKEND=Agg
mark="$run/slurm/done/$stage"
if [[ "$stage" == attribution ]]; then mark="$mark.${SLURM_ARRAY_TASK_ID:?Slurm array index missing}"; fi
if [[ -f "$mark" ]]; then echo "Completed: $mark"; exit 0; fi
echo "$(date -Is) $stage job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-single} host=$(hostname)"
if [[ "$stage" == setup ]]; then
    endpoint_bootstrap
else
    source "$run/slurm/input.env"
    endpoint_load_module || :
    py="$(endpoint_python)" || { echo "Pinned Python missing. Run bash bouchet.sh bootstrap-local or select ENDPOINT_PYTHON." >&2; exit 2; }
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    app=("$py" -m endpoint.cli)
    case "$stage" in
        fetch-coco) "$py" -m endpoint.coco_data --root "${EP_ASSETS:?missing COCO cache path}";;
        prepare)
            args=(prepare --run "$run" --split "$EP_SPLIT" --project "$EP_PROJECT")
            [[ -z "$EP_ASSETS" ]] || args+=(--assets "$EP_ASSETS")
            [[ -z "$EP_TRIPLETS" ]] || args+=(--triplets "$EP_TRIPLETS")
            [[ -z "${EP_EXCLUSIONS:-}" ]] || args+=(--extra-exclusions "$EP_EXCLUSIONS")
            "${app[@]}" "${args[@]}";;
        endpoint|rest|attribution)
            model="$(endpoint_model)" || { echo "Pinned Qwen snapshot missing. Run bash bouchet.sh bootstrap-local." >&2; exit 2; }
            if [[ "$stage" == attribution ]]; then
                "${app[@]}" attribute --run "$run" --model "$model" --lane "$SLURM_ARRAY_TASK_ID"
            else
                "${app[@]}" score --run "$run" --phase "$stage" --model "$model"
            fi;;
        endpoint-report) "${app[@]}" report --run "$run" --strict endpoint;;
        behavior-report) "${app[@]}" report --run "$run" --strict behavior;;
        final-report)
            "${app[@]}" report --run "$run" --strict full
            "${app[@]}" export --run "$run";;
        *) echo "Unknown stage: $stage" >&2; exit 2;;
    esac
fi
printf '%s %s\n' "${SLURM_JOB_ID:-local}" "$(date -Is)" > "$mark.tmp.${BASHPID}"
mv -- "$mark.tmp.${BASHPID}" "$mark"
