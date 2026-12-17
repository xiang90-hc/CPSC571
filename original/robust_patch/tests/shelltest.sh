#!/usr/bin/env bash
# Offline test. All Slurm commands and the Python entrypoint are stand-ins.
set -euo pipefail
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
temp="$(mktemp -d)"
trap 'rm -rf -- "$temp"' EXIT
export RP_ORIGINAL="$temp/previous project"
export RP_EXPERIMENTS="$RP_ORIGINAL/experiments"
export RP_SNAPSHOT="$RP_ORIGINAL/local snapshot"
export RP_PYTHON="$temp/bin/python"
export SIMROOT="$temp"
pkg="$temp/new robust"
mkdir -p "$temp/bin" "$pkg" "$RP_SNAPSHOT"
for axis in left_right above_below; do
    mkdir -p "$RP_EXPERIMENTS/coco_$axis"
    touch "$RP_EXPERIMENTS/coco_$axis/tasks.jsonl"
done
cp "$src/run.sh" "$src/job.sh" "$pkg/"
touch "$pkg/experiment.py"
echo 'reference fixture' > "$pkg/reference.zip"
echo 'control' > "$pkg/role_swap_37104590.csv.gz"
echo 'control' > "$pkg/frozen_37106022.zip"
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
if [[ -f "$SIMROOT/queue_fail" ]]; then exit 3; fi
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
[[ "$6" == "$PWD/work/$4" && "$7" == --original && "$8" == "$RP_ORIGINAL" ]]
[[ "$9" == --experiments && "${10}" == "$RP_EXPERIMENTS" ]]
if [[ "$2" == run ]]; then
    if [[ -n "${RP_SNAPSHOT:-}" ]]; then
        [[ $# -eq 12 && "${11}" == --snapshot && "${12}" == "$RP_SNAPSHOT" ]]
    else
        [[ $# -eq 10 ]]
    fi
else
    [[ "$2" == report && $# -eq 10 ]]
fi
[[ "$HF_HUB_OFFLINE" == 1 && "$TRANSFORMERS_OFFLINE" == 1 && "$PYTHONDONTWRITEBYTECODE" == 1 ]]
[[ "$HF_HOME" == "$6/"* && "$MPLCONFIGDIR" == "$6/"* ]]
mkdir -p "$6/source" "$6/tasks"
if [[ "$2" == run ]]; then
    for i in {1..2}; do echo '{}' > "$6/source/$i.json"; done
    if [[ "$4" == pilot ]]; then echo '{}' > "$6/tasks/1.json"; fi
else
    echo 'fake' > "$6/results.zip"
fi
SIM
chmod +x "$temp"/bin/*
export PATH="$temp/bin:$PATH"
export RP_ACCOUNT=cpsc4710 RP_GPU_PARTITION=ignored RP_GPUS=ignored RP_CPU_PARTITION=ignored
unset RP_TIME
cd "$pkg"
bash run.sh dry-run > "$temp/output"
[[ ! -e work && ! -e "$temp/args" ]]
grep -Fq -- '--account=cpsc4710' "$temp/output"
mv frozen_37106022.zip "$temp/frozen"
if bash run.sh all > "$temp/output" 2>&1; then exit 1; fi
grep -Fq 'Frozen Order reference' "$temp/output"
mv "$temp/frozen" frozen_37106022.zip
bash run.sh all > "$temp/output"
grep -Fxq -- '--gpus=a40:1' "$temp/args"
grep -Fxq -- '--partition=education_gpu' "$temp/args"
grep -Fxq -- '--time=12:00:00' "$temp/args"
grep -Fq 'Stage 1/2' "$temp/worker"
grep -Fq 'Stage 2/2' "$temp/worker"
grep -Fq -- 'JobID 1234' "$temp/output"
touch "$temp/queued"
for command in submit resume report; do
    if bash run.sh "$command" full > "$temp/output" 2>&1; then exit 1; fi
    grep -Fq 'Already queued' "$temp/output"
done
bash run.sh status > "$temp/output"
grep -Eq '1/2 source selection +2/40' "$temp/output"
grep -Eq '2/2 held-out evaluation +0/40' "$temp/output"
grep -Fq 'No results archive yet.' "$temp/output"
rm "$temp/queued"
touch "$temp/queue_fail"
if bash run.sh resume > "$temp/output" 2>&1; then exit 1; fi
grep -Fq 'Cannot verify prior job status' "$temp/output"
rm "$temp/queue_fail"
if bash run.sh report > "$temp/output" 2>&1; then exit 1; fi
grep -Fq 'checkpoints are incomplete' "$temp/output"
RP_TIME=08:00:00 bash run.sh resume full > "$temp/output"
grep -Fxq -- '--time=08:00:00' "$temp/args"
for i in {1..40}; do
    echo '{}' > "work/full/source/$i.json"
    echo '{}' > "work/full/tasks/$i.json"
done
RP_ACCOUNT='' bash run.sh report > "$temp/output"
grep -Fxq -- '--partition=education' "$temp/args"
if grep -Eq -- '--gpus|--account=' "$temp/args"; then exit 1; fi
grep -Fq 'on CPU' "$temp/worker"
bash run.sh status full > "$temp/output"
grep -Fq 'Download: ' "$temp/output"
RP_SNAPSHOT='' bash run.sh submit pilot > "$temp/output"
bash run.sh status pilot > "$temp/output"
grep -Eq '1/2 source selection +2/2' "$temp/output"
grep -Eq '2/2 held-out evaluation +1/2' "$temp/output"
grep -Fq 'No results archive yet.' "$temp/output"
[[ $(wc -l < work/full/jobs.tsv) == 3 && $(wc -l < work/pilot/jobs.tsv) == 1 ]]
[[ $(find "$RP_ORIGINAL" -type f | wc -l) == 2 ]]
echo 'PASS: dry-run, submission, copied job, queue guard, status, CPU report, resume, pilot, path handling'
