#!/usr/bin/env bash
# Offline test. All Slurm commands and the Python entrypoint are stand-ins.
set -euo pipefail
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
temp="$(mktemp -d)"
trap 'rm -rf -- "$temp"' EXIT
export ROLE_ORIGINAL="$temp/previous project"
export ROLE_EXPERIMENTS="$ROLE_ORIGINAL/experiments"
export ROLE_SNAPSHOT="$ROLE_ORIGINAL/local snapshot"
export ROLE_PYTHON="$temp/bin/python"
export SIMROOT="$temp"
pkg="$temp/new role"
mkdir -p "$temp/bin" "$pkg" "$ROLE_SNAPSHOT"
for axis in left_right above_below; do
    mkdir -p "$ROLE_EXPERIMENTS/coco_$axis"
    touch "$ROLE_EXPERIMENTS/coco_$axis/tasks.jsonl"
done
cp "$src/run.sh" "$src/job.sh" "$pkg/"
touch "$pkg/experiment.py"
echo 'reference fixture' > "$pkg/reference.zip"
cat > "$temp/bin/sbatch" <<'SIM'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$@" > "$SIMROOT/args"
while [[ "$1" == --* ]]; do shift; done
cp "$1" "$SIMROOT/spool"
shift
bash "$SIMROOT/spool" "$@" > "$SIMROOT/worker"
echo '1234;cluster'
SIM
cat > "$temp/bin/squeue" <<'SIM'
#!/usr/bin/env bash
if [[ -f "$SIMROOT/queued" ]]; then echo '  1234'; fi
SIM
cat > "$temp/bin/sacct" <<'SIM'
#!/usr/bin/env bash
echo '1234 mock'
SIM
cat > "$temp/bin/python" <<'SIM'
#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == "$PWD/experiment.py" && "$3" == --mode && "$5" == --output ]]
[[ "$6" == "$PWD/work/$4" && "$8" == "$ROLE_ORIGINAL" && "${10}" == "$ROLE_EXPERIMENTS" ]]
[[ "${11}" == --snapshot && "${12}" == "$ROLE_SNAPSHOT" ]]
[[ "$HF_HUB_OFFLINE" == 1 && "$TRANSFORMERS_OFFLINE" == 1 && "$PYTHONDONTWRITEBYTECODE" == 1 ]]
[[ "$HF_HOME" == "$6/"* && "$MPLCONFIGDIR" == "$6/"* ]]
mkdir -p "$6/tasks"
echo '{}' > "$6/tasks/one.json"
echo 'fake' > "$6/results.zip"
SIM
chmod +x "$temp"/bin/*
export PATH="$temp/bin:$PATH"
export ROLE_ACCOUNT=cpsc4710 ROLE_GPU_PARTITION=education_gpu ROLE_GPUS=a40:1 ROLE_CPU_PARTITION=education
cd "$pkg"
bash run.sh dry-run > "$temp/output"
[[ ! -e work && ! -e "$temp/args" ]]
grep -Fq -- '--account=cpsc4710' "$temp/output"
bash run.sh all > "$temp/output"
grep -Fxq -- '--gpus=a40:1' "$temp/args"
grep -Fxq -- '--partition=education_gpu' "$temp/args"
grep -Fq -- 'JobID 1234' "$temp/output"
touch "$temp/queued"
if bash run.sh submit full > "$temp/output" 2>&1; then exit 1; fi
grep -Fq 'Already queued' "$temp/output"
bash run.sh status > "$temp/output"
grep -Fq '1/40 task files' "$temp/output"
grep -Fq 'results.zip' "$temp/output"
rm "$temp/queued"
ROLE_ACCOUNT='' bash run.sh report > "$temp/output"
grep -Fxq -- '--partition=education' "$temp/args"
if grep -Eq -- '--gpus|--account=' "$temp/args"; then exit 1; fi
bash run.sh resume full > "$temp/output"
bash run.sh submit pilot > "$temp/output"
bash run.sh status pilot > "$temp/output"
grep -Fq '1/2 task files' "$temp/output"
[[ $(wc -l < work/full/jobs.tsv) == 3 && $(wc -l < work/pilot/jobs.tsv) == 1 ]]
[[ $(find "$ROLE_ORIGINAL" -type f | wc -l) == 2 ]]
echo 'PASS: dry-run, submission, copied job, queue guard, status, CPU report, resume, pilot, path handling'
