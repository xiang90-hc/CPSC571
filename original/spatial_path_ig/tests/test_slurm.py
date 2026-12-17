from pathlib import Path
import os
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]

def setup(tmp_path):
    settings=tmp_path/'cluster.env'
    settings.write_text((ROOT/'configs/cluster.env.example').read_text()+f'\nDATA_ROOT="{tmp_path}/data folder"\nRUN_ROOT="{tmp_path}/runs folder"\nACCOUNT="test-allocation"\n')
    bindir=tmp_path/'bin'; bindir.mkdir()
    log=tmp_path/'calls.log'
    sbatch=bindir/'sbatch'
    sbatch.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$TEST_SBATCH_LOG"\nprintf "12345\\n"\n')
    sbatch.chmod(0o755)
    env={**os.environ,'SPATIAL_CLUSTER_CONFIG':str(settings),'PATH':str(bindir)+os.pathsep+os.environ['PATH'],'TEST_SBATCH_LOG':str(log)}
    for key in ['DATA_ROOT','RUN_ROOT','ENV_PREFIX','HF_HOME']: env.pop(key,None)
    return env,log


def test_dry_run_does_not_create_or_submit(tmp_path):
    env,log=setup(tmp_path)
    result=subprocess.run(['bash','scripts/submit.sh','--dry-run','full'],cwd=ROOT,env=env,capture_output=True,text=True,check=True)
    assert 'DRY RUN' in result.stderr
    assert '--account=test-allocation' in result.stderr
    assert not log.exists()
    assert not (tmp_path/'runs folder').exists()


def test_submit_snapshot_and_dependency_with_spaces(tmp_path):
    env,log=setup(tmp_path)
    result=subprocess.run(['bash','scripts/submit.sh','all'],cwd=ROOT,env=env,capture_output=True,text=True,check=True)
    run=Path(re.search(r'Run directory: (.+)',result.stdout).group(1))
    assert (run/'source/spatial_ig/model.py').exists()
    assert (run/'config.yaml').exists()
    assert '--dependency=afterok:12345' in log.read_text()
    assert '--account=test-allocation' in log.read_text()
    assert (run/'jobs.tsv').read_text().count('12345')==2


def test_all_shell_files_parse():
    for f in (ROOT/'scripts').glob('*.sh'):
        subprocess.run(['bash','-n',str(f)],check=True)
