#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
spatial_settings
DRY_RUN=0
if [[ "${1:-}" == --dry-run ]]; then DRY_RUN=1; shift; fi
mode="${1:-}"
[[ -n "$mode" ]] || spatial_die 'Usage: bash scripts/submit.sh [--dry-run] setup|smoke|dev|full|whatsup|all [CONFIG] | report|resume RUN_DIR'
shift
spatial_account_args

if [[ "$mode" == report || "$mode" == resume ]]; then
    [[ $# == 1 ]] || spatial_die "$mode requires RUN_DIR"
    run_dir="$(cd "$1" && pwd)"
    [[ -f "$run_dir/config.yaml" && -f "$run_dir/cluster.env" && -f "$run_dir/tasks.jsonl" ]] || spatial_die 'Run directory lacks config.yaml, cluster.env or tasks.jsonl.'
    source "$run_dir/source/scripts/common.sh"
    spatial_settings "$run_dir/cluster.env"
    spatial_account_args
    if [[ "$mode" == report ]]; then
        job_id="$(spatial_submit "${ACCOUNT_ARGS[@]}" --partition="$REPORT_PARTITION" --cpus-per-task="$REPORT_CPUS" --mem="$REPORT_MEM" --time="$REPORT_TIME" --job-name=spatial-report --output="$run_dir/logs/report-%j.out" --error="$run_dir/logs/report-%j.err" "$run_dir/source/scripts/report_job.sh" "$run_dir")"
    else
        # Resume uses the original immutable configuration/source and completed-sample checks.
        job_id="$(spatial_submit "${ACCOUNT_ARGS[@]}" --partition="$PREP_PARTITION" --cpus-per-task="$PREP_CPUS" --mem="$PREP_MEM" --time="$PREP_TIME" --job-name=spatial-resume --output="$run_dir/logs/resume-%j.out" --error="$run_dir/logs/resume-%j.err" "$run_dir/source/scripts/prepare_job.sh" "$run_dir" resume)"
    fi
    spatial_record_job "$run_dir" "$mode" "$job_id"
    printf 'Submitted %s job: %s\nRun directory: %s\n' "$mode" "$job_id" "$run_dir"
    exit 0
fi

case "$mode" in
    setup|all|full) split=test; default_config="$PACKAGE_ROOT/configs/full.yaml" ;;
    smoke) split=smoke; default_config="$PACKAGE_ROOT/configs/smoke.yaml" ;;
    dev) split=dev; default_config="$PACKAGE_ROOT/configs/full.yaml" ;;
    whatsup) split=whatsup; default_config="$PACKAGE_ROOT/configs/full.yaml" ;;
    *) spatial_die "Unknown command: $mode" ;;
esac
config="${1:-$default_config}"
[[ $# -le 1 ]] || spatial_die 'Only one configuration path is accepted.'
[[ -f "$config" ]] || spatial_die "Configuration file not found: $config"
config="$(cd "$(dirname "$config")" && pwd)/$(basename "$config")"
run_dir="$RUN_ROOT/$(date -u +%Y%m%dT%H%M%SZ)-$mode-$$"
source_root="$run_dir/source"
if [[ "$DRY_RUN" == 0 ]]; then
    mkdir -p "$run_dir/logs" "$source_root"
    # Only source/configuration, never cached models, input images or previous runs.
    for entry in spatial_ig scripts configs docs tests pyproject.toml requirements.txt requirements-dev.txt README.md LICENSE; do
        [[ ! -e "$PACKAGE_ROOT/$entry" ]] || cp -a "$PACKAGE_ROOT/$entry" "$source_root/"
    done
    # Preserve adjacent YAML files for local include/extends references.
    mkdir -p "$run_dir/config_source"
    find "$(dirname "$config")" -maxdepth 1 -type f \( -name '*.yaml' -o -name '*.yml' \) -exec cp -- {} "$run_dir/config_source/" \;
    cp "$config" "$run_dir/config.yaml"
    spatial_snapshot_settings "$run_dir/cluster.env"
    printf '%s\n' "$split" > "$run_dir/split.txt"
    printf 'stage\tjob_id\n' > "$run_dir/jobs.tsv"
    printf '%s\n' "$config" > "$run_dir/original_config_path.txt"
fi
setup_id=''
if [[ "$mode" == setup || "$mode" == all ]]; then
    setup_id="$(spatial_submit "${ACCOUNT_ARGS[@]}" --partition="$PREP_PARTITION" --cpus-per-task="$PREP_CPUS" --mem="$PREP_MEM" --time="$SETUP_TIME" --job-name=spatial-setup --output="$run_dir/logs/setup-%j.out" --error="$run_dir/logs/setup-%j.err" "$source_root/scripts/setup_job.sh" "$run_dir")"
    spatial_record_job "$run_dir" setup "$setup_id"
    printf 'Submitted setup job: %s\n' "$setup_id"
fi
if [[ "$mode" != setup ]]; then
    deps=()
    [[ -z "$setup_id" ]] || deps+=("--dependency=afterok:$setup_id")
    job_id="$(spatial_submit "${ACCOUNT_ARGS[@]}" "${deps[@]}" --partition="$PREP_PARTITION" --cpus-per-task="$PREP_CPUS" --mem="$PREP_MEM" --time="$PREP_TIME" --job-name="spatial-$mode-prep" --output="$run_dir/logs/prepare-%j.out" --error="$run_dir/logs/prepare-%j.err" "$source_root/scripts/prepare_job.sh" "$run_dir" "$split")"
    spatial_record_job "$run_dir" prepare "$job_id"
    printf 'Submitted preparation job: %s\n' "$job_id"
fi
printf 'Run directory: %s\n' "$run_dir"
printf 'Monitor: bash scripts/status.sh %q\n' "$run_dir"
printf 'GPU and report job IDs will appear in jobs.tsv after data preparation succeeds.\n'
