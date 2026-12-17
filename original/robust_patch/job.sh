#!/bin/bash
# Called by Slurm. Package path is passed explicitly because Slurm copies this script.
set -euo pipefail
pkg=${1:?package directory}
stage=${2:?run or report}
mode=${3:?pilot or full}
original=${4:?original project}
experiments=${5:?experiment directory}
python_bin=${6:?Python executable}
snapshot=${7:-}
[[ "$stage" == run || "$stage" == report ]] || exit 2
[[ "$mode" == full || "$mode" == pilot ]] || exit 2
cd "$pkg"
work="$pkg/work/$mode"
exec 9>>"$work/worker.lock"
flock -n 9 || { echo "Another $mode process holds the output lock." >&2; exit 1; }

# Reuse the installed environment without running pip, downloading, or writing
# cache files under the previous experiment or model snapshot.
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$work/cache/hf" MPLCONFIGDIR="$work/cache/matplotlib" MPLBACKEND=Agg
export XDG_CACHE_HOME="$work/cache" TORCH_HOME="$work/cache/torch"
export PATH="$(dirname -- "$python_bin"):$PATH"
unset PYTHONPATH PYTHONHOME
mkdir -p "$HF_HOME" "$MPLCONFIGDIR" "$TORCH_HOME"
args=("$pkg/experiment.py" "$stage" --mode "$mode" --output "$work"
      --original "$original" --experiments "$experiments")
[[ -z "$snapshot" ]] || args+=(--snapshot "$snapshot")
printf 'UTC %s | JobID %s | %s %s | Python %s\n' "$(date -u +%FT%TZ)" "${SLURM_JOB_ID:-local}" "$stage" "$mode" "$python_bin"
if [[ "$stage" == run ]]; then
    printf 'Resume verified checkpoints. Stage 1/2 selects on source questions. Stage 2/2 scores the frozen choices on held-out questions.\n'
else
    printf 'Rebuild report from completed source and held-out checkpoints on CPU.\n'
fi
printf '%q ' "$python_bin" "${args[@]}"
printf '\n'
exec "$python_bin" "${args[@]}"
