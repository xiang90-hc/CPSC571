"""Full offline plumbing test. No model inference. Temporary output is always discarded."""
import csv
import io
import tempfile
from pathlib import Path
import zipfile

from test_pipeline import ex, study, standin
from protocol import METHODS

def main():
    tasks=study.load('full')
    with tempfile.TemporaryDirectory() as scratch:
        root=Path(scratch)
        out=root/'work'
        assets=ex.Assets(root/'original',root/'archive',out)
        stage_order=[]
        def run(t,stage,source):
            stage_order.append(stage)
            return standin(t,stage,source)
        data=ex.passes(tasks,out,'full',run)
        assert stage_order==['source']*40+['test']*40
        assert data==ex.passes(tasks,out,'full',None)
        ex.publish(out,'full',tasks,assets,*data)
        with zipfile.ZipFile(out/'results.zip') as z:
            def rows(name):
                return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))
            assert len(rows('selections.csv'))==17920
            assert len(rows('curves.csv'))==2880
            assert len(rows('leave_asset_out.csv'))==8
            assert len(rows('main.csv'))==len(METHODS)==18
            counts=[int(v['correct']) for v in rows('natural.csv') if v['role']=='both' and v['prompt'] in study.SOURCE]
            assert counts==[311,318,209,286]
            assert len([r for r in rows('candidates.csv') if r['pool']=='matched'])==4056
            assert len([r for r in rows('candidates.csv') if r['in_random_search']=='True'])==4056
            assert len([r for r in rows('contrasts.csv') if r['primary']=='True'])==1
            for f in ('report.html','diagnostics.html','cases.html'):
                assert z.getinfo(f).file_size>3000
    print('PASS: synthetic full smoke, 40 + 40 checkpoints, 17,920 selections, '
          '18 summary rows including oracle, 2,880 baselines, 3 HTML views. Outputs discarded.')

if __name__=='__main__':
    main()
