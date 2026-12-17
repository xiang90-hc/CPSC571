#!/bin/bash
set -euo pipefail
stage="${1:?stage}"
py="${2:?Python executable}"
run="${3:?output}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
common=(--output "$run")
if [[ -n "${PROJECT:-}" && -d "$PROJECT" ]]; then common+=(--project "$PROJECT"); fi
if [[ -n "${MODEL:-}" ]]; then common+=(--model "$MODEL"); fi
if [[ -n "${DATA:-}" ]]; then common+=(--data "$DATA"); fi
if [[ -n "${FRAMES:-}" ]]; then common+=(--frames "$FRAMES"); fi
if [[ "$stage" != prepare || "${DOWNLOAD:-0}" != 1 ]]; then common+=(--offline); fi
case "$stage" in
    prepare) "$py" -B rerun.py prepare "${common[@]}" ;;
    horizontal|vertical)
        # Preparation wrote and verified each group's manifest and the pinned model.
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
        group=coco_left_right
        if [[ "$stage" == vertical ]]; then group=coco_above_below; fi
        "$py" -B tools/suite_driver.py run --group "$group" --output "$run"
        ;;
    photos|role|joint|greedy|control) "$py" -B rerun.py gpu --stage "$stage" "${common[@]}" ;;
    summarize) "$py" -B rerun.py summarize --output "$run" ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
