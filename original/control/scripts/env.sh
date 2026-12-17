#!/usr/bin/env bash
# Sourced by the submission and job entrypoints. All paths are shared filesystem paths.

endpoint_configure() {
    # ENDPOINT_PROJECT can point to an old spatial_path_ig checkout holding COCO/HF data.
    local package_parent settings name
    package_parent="$(dirname -- "$EP_PACKAGE")"
    EP_PROJECT="${ENDPOINT_PROJECT:-$package_parent/spatial_path_ig}"
    [[ -n "${ENDPOINT_PROJECT:-}" || ! -d "$package_parent/work" ]] || EP_PROJECT="$package_parent"
    settings="${ENDPOINT_CLUSTER_ENV:-}"
    if [[ -n "$settings" && ! -r "$settings" ]]; then
        echo "Unreadable ENDPOINT_CLUSTER_ENV: $settings" >&2
        return 1
    fi
    if [[ -z "$settings" ]]; then
        for name in "$EP_PROJECT/work/runs/final-suite-20261103T202613Z-dev-3506435/cluster.env" "$EP_PROJECT/configs/cluster.env"; do
            if [[ -r "$name" ]]; then settings="$name"; break; fi
        done
    fi
    if [[ -n "$settings" ]]; then
        # Existing suite snapshots contain Bash-quoted assignments. The project checkout's
        # config may use PACKAGE_ROOT to expand relative defaults.
        local PACKAGE_ROOT="$EP_PROJECT"
        source "$settings"
    fi
    EP_PROJECT="$(realpath -m -- "$EP_PROJECT")"
    EP_SETTINGS="$(if [[ -n "$settings" ]]; then realpath -m -- "$settings"; fi)"
    EP_RUNTIME="$(realpath -m -- "${ENDPOINT_RUNTIME:-$EP_PACKAGE/work/runtime}")"
    # Preserve a venv interpreter's path rather than resolving its executable symlink.
    if [[ -n "${ENDPOINT_PYTHON:-}" && "$ENDPOINT_PYTHON" != /* ]]; then ENDPOINT_PYTHON="$PWD/$ENDPOINT_PYTHON"; fi
    if [[ -n "${ENDPOINT_MODEL:-}" ]]; then ENDPOINT_MODEL="$(realpath -m -- "$ENDPOINT_MODEL")"; fi
    EP_GPU_PART="${ENDPOINT_GPU_PARTITION:-${FULL_PARTITION:-gpu}}"
    EP_GPU_SPEC="${ENDPOINT_GPUS:-${FULL_GPUS:-a40:1}}"
    EP_CPU_PART="${ENDPOINT_CPU_PARTITION:-${REPORT_PARTITION:-day}}"
    EP_ACCOUNT="${ENDPOINT_ACCOUNT:-${ACCOUNT:-}}"
    EP_FANOUT="${ENDPOINT_ARRAY_CONCURRENCY:-${ARRAY_CONCURRENCY:-4}}"
    EP_HF_ID="Qwen/Qwen2.5-VL-3B-Instruct"
    EP_HF_REV="66285546d2b821cf421d4f5eb2576359d3770cd3"
    export EP_PACKAGE EP_PROJECT EP_RUNTIME EP_HF_ID EP_HF_REV
    export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
}

endpoint_load_module() {
    local name="${CONDA_MODULE:-miniconda}"
    if ! type module >/dev/null 2>&1; then
        # Most Slurm batch environments already define 'module'.
        if [[ -r /etc/profile.d/modules.sh ]]; then
            set +u
            source /etc/profile.d/modules.sh
            set -u
        fi
    fi
    if type module >/dev/null 2>&1; then
        module load "$name" >&2 || return 1
    fi
}

endpoint_python_ok() {
    [[ -x "$1" ]] && "$1" - "$EP_PACKAGE/requirements-bouchet.txt" <<'PY'
import importlib.metadata as m
import sys
from pathlib import Path

if sys.version_info < (3, 10):
    sys.exit(1)
requirements = dict(line.split("==") for l in Path(sys.argv[1]).read_text().splitlines()
                    if (line := l.strip()) and not line.startswith("#"))
requirements.update({"torch": "2.8.0", "torchvision": "0.23.0"})
try:
    for name, required in requirements.items():
        installed = m.version(name)
        if installed.split("+")[0] != required:
            sys.exit(1)
        if name in {"torch", "torchvision"} and "+" in installed and installed.split("+", 1)[1] != "cu128":
            sys.exit(1)
    if "+" not in m.version("torch"):
        # Some distribution channels omit the CUDA build from wheel metadata.
        import torch
        if torch.version.cuda != "12.8":
            sys.exit(1)
except (m.PackageNotFoundError, ValueError, ImportError, OSError):
    sys.exit(1)
PY
}

endpoint_python() {
    local suffix p runtime_name
    runtime_name="${ENV_NAME:-spatial-ig}"
    if [[ -n "${ENDPOINT_PYTHON:-}" ]]; then
        if endpoint_python_ok "$ENDPOINT_PYTHON"; then printf '%s\n' "$ENDPOINT_PYTHON"; return; fi
        echo "ENDPOINT_PYTHON is missing or incompatible with the pinned requirements: $ENDPOINT_PYTHON" >&2
        return 1
    fi
    for p in "$EP_RUNTIME/venv/bin/python" "${ENV_PREFIX:-/nonexistent}/bin/python" \
            "$EP_PROJECT/work/data/envs/$runtime_name/bin/python" "${DATA_ROOT:-/nonexistent}/envs/$runtime_name/bin/python" \
            "$EP_PROJECT/.venv/bin/python" "${CONDA_PREFIX:-/nonexistent}/bin/python" "$(command -v python3 || true)"; do
        if endpoint_python_ok "$p"; then printf '%s\n' "$p"; return; fi
    done
    if command -v conda >/dev/null 2>&1; then
        while IFS= read -r p; do
            if [[ "${p##*/}" == "$runtime_name" ]] && endpoint_python_ok "$p/bin/python"; then
                printf '%s\n' "$p/bin/python"; return
            fi
        done < <(conda env list --json 2>/dev/null | python3 -c 'import json,sys; print(*json.load(sys.stdin).get("envs", []),sep="\n")' 2>/dev/null || :)
    fi
    return 1
}

endpoint_snapshot_complete() {
    local dir="$1"
    [[ -d "$dir" && -s "$dir/config.json" ]] || return 1
    python3 - "$dir" "$EP_PACKAGE/endpoint/qwen_snapshot.json" <<'PYMODEL'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
try:
    spec = json.loads(Path(sys.argv[2]).read_text())["files"]
    # Cheap discovery only. The actual scorer SHA-verifies every shard before inference.
    sys.exit(0 if all((p / n).is_file() and (p / n).stat().st_size == e["bytes"]
                      for n, e in spec.items()) else 1)
except (OSError, ValueError, KeyError):
    sys.exit(1)
PYMODEL
}

endpoint_model() {
    local dir root
    if [[ -n "${ENDPOINT_MODEL:-}" ]]; then
        if endpoint_snapshot_complete "$ENDPOINT_MODEL"; then
            realpath -- "$ENDPOINT_MODEL"; return
        fi
        echo "ENDPOINT_MODEL must contain the complete pinned snapshot ($EP_HF_REV): $ENDPOINT_MODEL" >&2
        return 1
    fi
    for root in "${HF_HUB_CACHE:-}" "${HUGGINGFACE_HUB_CACHE:-}" "${HF_HOME:-}/hub" \
            "$EP_PROJECT/work/data/huggingface/hub" "${DATA_ROOT:-}/huggingface/hub" \
            "$EP_RUNTIME/hf/hub" "${XDG_CACHE_HOME:-$HOME/.cache}/huggingface/hub" "$HOME/.cache/huggingface/hub"; do
        [[ -n "$root" && "$root" != /hub ]] || continue
        dir="$root/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/$EP_HF_REV"
        if endpoint_snapshot_complete "$dir"; then realpath -- "$dir"; return; fi
    done
    return 1
}

endpoint_bootstrap() {
    mkdir -p -- "$EP_RUNTIME"
    (
        flock 9
        endpoint_load_module || :
        local py base model
        if ! py="$(endpoint_python)"; then
            if [[ -n "${ENDPOINT_PYTHON:-}" ]]; then
                echo "Unset ENDPOINT_PYTHON for installation in $EP_RUNTIME/venv; the supplied interpreter is incompatible." >&2
                return 1
            fi
            base="${ENDPOINT_BASE_PYTHON:-$(command -v python3 || :)}"
            if [[ -z "$base" ]] || ! "$base" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,13)' 2>/dev/null; then
                echo "Set ENDPOINT_BASE_PYTHON to Python 3.10–3.13 (3.11 recommended)." >&2; return 1
            fi
            "$base" -m venv "$EP_RUNTIME/venv"
            py="$EP_RUNTIME/venv/bin/python"
            "$py" -m pip install --disable-pip-version-check --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
            "$py" -m pip install --disable-pip-version-check -r "$EP_PACKAGE/requirements-bouchet.txt"
            endpoint_python_ok "$py"
        fi
        if ! endpoint_model >/dev/null; then
            if [[ -n "${ENDPOINT_MODEL:-}" ]]; then return 1; fi
            mkdir -p -- "$EP_RUNTIME/hf/hub"
            env HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_DISABLE_XET=1 "$py" - "$EP_RUNTIME/hf/hub" "$EP_HF_ID" "$EP_HF_REV" "$EP_PACKAGE/endpoint/qwen_snapshot.json" <<'PY'
import json, sys
from pathlib import Path
from huggingface_hub import snapshot_download
print(snapshot_download(repo_id=sys.argv[2], revision=sys.argv[3], cache_dir=sys.argv[1],
      allow_patterns=list(json.loads(Path(sys.argv[4]).read_text())["files"])))
PY
        fi
        printf 'Python: %s\n' "$py"
        model="$(endpoint_model)" || { echo "The pinned model download is incomplete" >&2; return 1; }
        printf 'Model: %s\n' "$model"
    ) 9>"$EP_RUNTIME/.bootstrap.lock"
}
