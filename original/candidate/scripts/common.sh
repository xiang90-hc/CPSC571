#!/usr/bin/env bash
# Shared functions; source this file, do not execute it directly.
set -euo pipefail

spatial_die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
spatial_settings() {
    PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    local settings_file="${1:-${SPATIAL_CLUSTER_CONFIG:-$PACKAGE_ROOT/configs/cluster.env}}"
    if [[ ! -f "$settings_file" ]]; then settings_file="$PACKAGE_ROOT/configs/cluster.env.example"; fi
    [[ -f "$settings_file" ]] || spatial_die "Missing cluster settings: $settings_file"
    # The settings file is trusted shell configuration supplied by the user.
    source "$settings_file"
    DATA_ROOT="${DATA_ROOT:-$PACKAGE_ROOT/work/data}"
    RUN_ROOT="${RUN_ROOT:-$PACKAGE_ROOT/work/runs}"
    ENV_NAME="${ENV_NAME:-spatial-ig}"
    ENV_PREFIX="${ENV_PREFIX:-$DATA_ROOT/envs/$ENV_NAME}"
    HF_HOME="${HF_HOME:-$DATA_ROOT/huggingface}"
    DATA_ROOT="$(realpath -m -- "$DATA_ROOT")"
    RUN_ROOT="$(realpath -m -- "$RUN_ROOT")"
    ENV_PREFIX="$(realpath -m -- "$ENV_PREFIX")"
    HF_HOME="$(realpath -m -- "$HF_HOME")"
    export DATA_ROOT RUN_ROOT ENV_PREFIX HF_HOME
    export SPATIAL_DATA_ROOT="$DATA_ROOT" SPATIAL_RUN_ROOT="$RUN_ROOT"
    export PYTHONUNBUFFERED=1 MPLBACKEND=Agg TOKENIZERS_PARALLELISM=false
    export PYTHONPATH="$PACKAGE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
}

spatial_activate() {
    if ! type module >/dev/null 2>&1; then
        [[ -r /etc/profile ]] && source /etc/profile
    fi
    type module >/dev/null 2>&1 || spatial_die 'Environment modules unavailable. Run these job scripts through sbatch on Bouchet.'
    module reset
    module load "${CONDA_MODULE:-miniconda}"
    local conda_base
    conda_base="$(conda info --base)"
    # conda shell initialization can access variables unset under Bash nounset.
    set +u
    source "$conda_base/etc/profile.d/conda.sh"
    set -u
    [[ -d "$ENV_PREFIX/conda-meta" ]] || spatial_die "Conda environment is missing: $ENV_PREFIX. Run bash scripts/submit.sh setup first."
    conda activate "$ENV_PREFIX"
    export PYTHONPATH="$PACKAGE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
}

spatial_snapshot_settings() {
    local destination="$1" key
    : > "$destination"
    for key in DATA_ROOT RUN_ROOT ENV_NAME ENV_PREFIX HF_HOME ACCOUNT CONDA_MODULE \
        PREP_PARTITION PREP_CPUS PREP_MEM PREP_TIME SETUP_TIME \
        SMOKE_PARTITION SMOKE_GPUS SMOKE_CPUS SMOKE_MEM SMOKE_TIME \
        FULL_PARTITION FULL_GPUS FULL_CPUS FULL_MEM FULL_TIME ARRAY_CONCURRENCY \
        REPORT_PARTITION REPORT_CPUS REPORT_MEM REPORT_TIME; do
        printf '%s=%q\n' "$key" "${!key:-}" >> "$destination"
    done
}

spatial_account_args() {
    ACCOUNT_ARGS=()
    [[ -z "${ACCOUNT:-}" ]] || ACCOUNT_ARGS+=("--account=$ACCOUNT")
}

spatial_submit() {
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        printf 'DRY RUN: ' >&2
        printf '%q ' sbatch "$@" >&2
        printf '\n' >&2
        printf 'DRYRUN\n'
        return
    fi
    local result job_id
    result="$(sbatch --parsable "$@")"
    job_id="${result%%;*}"
    [[ "$job_id" =~ ^[0-9]+$ ]] || spatial_die "Unexpected sbatch response: $result"
    printf '%s\n' "$job_id"
}

spatial_record_job() {
    local directory="$1" stage="$2" job_id="$3"
    [[ "${DRY_RUN:-0}" == 1 ]] || printf '%s\t%s\n' "$stage" "$job_id" >> "$directory/jobs.tsv"
}
