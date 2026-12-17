#!/usr/bin/env bash
set -euo pipefail
run_dir="${1:?Usage: bash scripts/export_results.sh RUN_DIR}"
python - "$run_dir" <<'PY'
from pathlib import Path
import sys, zipfile, os
root=Path(sys.argv[1]).resolve()
if not (root/'report/report.html').is_file():
    raise SystemExit('No report/report.html yet. Wait for report job or submit report RUN_DIR.')
paths=[]
for name in ['config.json','config.yaml','ready.json','tasks.jsonl','jobs.tsv','environment.freeze.txt']:
    p=root/name
    if p.is_file(): paths.append(p)
for folder in ['report','logs']:
    paths.extend(p for p in (root/folder).rglob('*') if p.is_file())
for p in (root/'tasks').glob('*/*'):
    if p.is_file() and p.name in ['patches.csv','curves.csv','attributions.npz','diagnostics.json','.done.json','.failed.json']:
        paths.append(p)
for name in ['selection.json','source_provenance.json','candidate_contact_sheet.jpg','candidates.json']:
    paths.extend((root/'data').glob('*/'+name))
out=root/'results_bundle.zip'; temp=root/'results_bundle.zip.tmp'
with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(set(paths)): z.write(p, p.relative_to(root))
os.replace(temp,out)
print(out)
print(f'{out.stat().st_size/1024/1024:.2f} MiB; excludes model weights and feature checkpoints')
PY
