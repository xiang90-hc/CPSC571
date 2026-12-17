#!/usr/bin/env bash
# Offline test. All Slurm commands and the Python entrypoint are stand-ins.
set -euo pipefail
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
temp="$(mktemp -d)"
trap 'rm -rf -- "$temp"' EXIT
export ORDER_ORIGINAL="$temp/previous project"
export ORDER_EXPERIMENTS="$ORDER_ORIGINAL/experiments"
export ORDER_SNAPSHOT="$ORDER_ORIGINAL/local snapshot"
export ORDER_PYTHON="$temp/bin/python"
export SIMROOT="$temp"
pkg="$temp/new order"
mkdir -p "$temp/bin" "$pkg" "$ORDER_SNAPSHOT"
for axis in left_right above_below; do
    mkdir -p "$ORDER_EXPERIMENTS/coco_$axis"
    touch "$ORDER_EXPERIMENTS/coco_$axis/tasks.jsonl"
done
cp "$src/run.sh" "$src/job.sh" "$pkg/"
touch "$pkg/experiment.py"
echo 'reference fixture' > "$pkg/reference.zip"
echo 'control' > "$pkg/role_swap_37104590.csv.gz"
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
[[ "$6" == "$PWD/work/$4" && "$8" == "$ORDER_ORIGINAL" && "${10}" == "$ORDER_EXPERIMENTS" ]]
[[ "${11}" == --snapshot && "${12}" == "$ORDER_SNAPSHOT" ]]
[[ "$HF_HUB_OFFLINE" == 1 && "$TRANSFORMERS_OFFLINE" == 1 && "$PYTHONDONTWRITEBYTECODE" == 1 ]]
[[ "$HF_HOME" == "$6/"* && "$MPLCONFIGDIR" == "$6/"* ]]
mkdir -p "$6/tasks"
echo '{}' > "$6/tasks/one.json"
echo 'fake' > "$6/results.zip"
SIM
chmod +x "$temp"/bin/*
export PATH="$temp/bin:$PATH"
export ORDER_ACCOUNT=cpsc4710 ORDER_GPU_PARTITION=ignored ORDER_GPUS=a40:1 ORDER_CPU_PARTITION=education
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
grep -Fq 'No results archive yet.' "$temp/output"
rm "$temp/queued"
ORDER_ACCOUNT='' bash run.sh report > "$temp/output"
grep -Fxq -- '--partition=education' "$temp/args"
if grep -Eq -- '--gpus|--account=' "$temp/args"; then exit 1; fi
bash run.sh resume full > "$temp/output"
bash run.sh submit pilot > "$temp/output"
bash run.sh status pilot > "$temp/output"
grep -Fq '1/2 task files' "$temp/output"
[[ $(wc -l < work/full/jobs.tsv) == 3 && $(wc -l < work/pilot/jobs.tsv) == 1 ]]
[[ $(find "$ORDER_ORIGINAL" -type f | wc -l) == 2 ]]
echo 'PASS: dry-run, submission, copied job, queue guard, status, CPU report, resume, pilot, path handling'
