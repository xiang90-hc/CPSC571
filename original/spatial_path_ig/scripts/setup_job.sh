#!/bin/bash -l
set -euo pipefail
run_dir="${1:?Run directory required}"
source "$run_dir/source/scripts/common.sh"
spatial_settings "$run_dir/cluster.env"
[[ -n "${SLURM_JOB_ID:-}" ]] || spatial_die 'Submit environment setup through scripts/submit.sh setup; do not install on a login node.'
module reset
module load "$CONDA_MODULE"
conda_base="$(conda info --base)"
set +u
source "$conda_base/etc/profile.d/conda.sh"
set -u
mkdir -p "$DATA_ROOT" "$HF_HOME" "$(dirname "$ENV_PREFIX")"
# Serialize environment mutation if setup was accidentally submitted twice.
exec 9>"$DATA_ROOT/.spatial-ig-setup.lock"
flock 9
if [[ ! -d "$ENV_PREFIX/conda-meta" ]]; then
    conda create --yes --override-channels --channel conda-forge --prefix "$ENV_PREFIX" python=3.11 pip
fi
conda activate "$ENV_PREFIX"
cd "$PACKAGE_ROOT"
python -m pip install --upgrade 'pip<26'
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pip check
python -m pip freeze > "$run_dir/environment.freeze.txt"
printf 'Environment ready: %s\n' "$ENV_PREFIX"
printf 'For a GPU smoke test: bash scripts/submit.sh smoke\n'
