import copy
import csv
import json
from pathlib import Path
import pytest
from spatial_ig.config import load_config, validate, source_hash, file_hash
from spatial_ig.cli import prepare
from spatial_ig.runner import read_jsonl, run_task

ROOT=Path(__file__).resolve().parents[1]

def config():
    c=load_config(ROOT/'configs/mock.yaml')
    c['data']['smoke_sequences']=1
    return c


def test_config_rejects_wrong_answer_semantics():
    c=config(); c['model']['answer_positive']='right'
    with pytest.raises(ValueError,match='positive F'): validate(c)


def test_config_rejects_mock_on_real_data():
    c=config(); c['data']['kind']='real'
    with pytest.raises(ValueError,match='restricted'): validate(c)


def test_override_and_unknown_key():
    c=load_config(ROOT/'configs/mock.yaml',['ig.steps=6','ig.max_steps=12'])
    assert c['ig']['steps']==6
    with pytest.raises(ValueError,match='Unknown configuration key'):
        load_config(ROOT/'configs/mock.yaml',['ig.stpes=6'])


def test_full_configs_valid():
    for name in ['full','smoke','mock']:
        validate(load_config(ROOT/f'configs/{name}.yaml'))


def test_vertical_config_requires_matching_answers_and_photo_scope():
    c = config()
    c['data']['relation'] = 'above_below'
    with pytest.raises(ValueError, match='answer_positive=above'):
        validate(c)
    c['model'].update(answer_positive='above', answer_negative='below')
    validate(c)
    c['model']['backend'] = 'qwen'
    c['data']['kind'] = 'real'
    c['data']['whatsup']['enabled'] = True
    with pytest.raises(ValueError, match='photo pairs'):
        validate(c)
    c['data']['whatsup']['enabled'] = False
    validate(c)


def test_mock_vertical_axis_matches_transposed_horizontal_features():
    import torch
    from spatial_ig.model import MockScorer
    horizontal = MockScorer({'image_size': 112})
    vertical = MockScorer({'image_size': 112, 'answer_positive': 'above', 'answer_negative': 'below'})
    features = torch.arange(48, dtype=torch.float32).reshape(16, 3) / 48
    transposed = features.reshape(4, 4, 3).transpose(0, 1).reshape(16, 3)
    context = {'sign': 1.0}
    assert torch.allclose(horizontal.score(features, context), vertical.score(transposed, context))


def test_vertical_task_labels_and_predictions_follow_relation(tmp_path):
    cfg = config()
    cfg['data']['relation'] = 'above_below'
    cfg['model'].update(answer_positive='above', answer_negative='below')
    cfg['experiment']['prompts'] = ['Where is the {A} relative to the {B}? Answer above or below.']
    root = prepare(cfg, tmp_path / 'vertical', 'smoke')
    task = read_jsonl(root / 'tasks.jsonl')[0]
    out = run_task(root, 0)
    with (out / 'curves.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert set(row['prediction'] for row in rows) <= {'above', 'below', 'tie'}
    ab_labels = [row['label'] for row in rows if row['role'] == 'ab']
    ba_labels = [row['label'] for row in rows if row['role'] == 'ba']
    assert ab_labels == [label or '' for label in task['labels_ab']]
    assert set(ab_labels) == {'above', 'below', ''}
    assert ba_labels == [{'above': 'below', 'below': 'above', '': ''}[label] for label in ab_labels]


def test_smoke_task_resume_and_integrity(tmp_path):
    cfg=config(); root=prepare(cfg,tmp_path/'run','smoke')
    task=read_jsonl(root/'tasks.jsonl')[0]
    out=run_task(root,0)
    before=(out/'patches.csv').read_bytes()
    mark=json.loads((out/'.done.json').read_text())
    assert mark['outputs'] and not (out/'.failed.json').exists()
    assert run_task(root,0)==out
    assert (out/'patches.csv').read_bytes()==before
    assert (out/'attributions.npz').exists()


@pytest.mark.parametrize('damage', ['missing', 'corrupt', 'partial_marker', 'empty_marker'])
def test_completed_task_rebuilds_invalid_outputs_from_checkpoints(tmp_path, monkeypatch, damage):
    import spatial_ig.runner as runner
    root = prepare(config(), tmp_path / damage, 'smoke')
    out = run_task(root, 0)
    original_patches = (out / 'patches.csv').read_bytes()
    marker_path = out / '.done.json'
    marker = json.loads(marker_path.read_text())
    if damage == 'missing':
        (out / 'curves.csv').unlink()
    elif damage == 'corrupt':
        (out / 'patches.csv').write_text('corrupted result')
    elif damage == 'partial_marker':
        del marker['outputs']['diagnostics.json']
        marker_path.write_text(json.dumps(marker))
    else:
        marker['outputs'] = {}
        marker_path.write_text(json.dumps(marker))
    damaged_marker = marker_path.read_bytes()

    def unexpected_recomputation(*args, **kwargs):
        raise AssertionError('Validated segment checkpoints should be reused')

    monkeypatch.setattr(runner, 'patch_rows', unexpected_recomputation)
    assert run_task(root, 0) == out
    assert (out / 'patches.csv').read_bytes() == original_patches
    preserved = list(out.glob('.done.invalid-*.json'))
    assert len(preserved) == 1
    assert preserved[0].read_bytes() == damaged_marker
    repaired = json.loads(marker_path.read_text())
    assert set(repaired['outputs']) == {'patches.csv', 'curves.csv', 'attributions.npz', 'diagnostics.json'}
    for filename, digest in repaired['outputs'].items():
        assert file_hash(out / filename) == digest
    assert run_task(root, 0) == out
    assert len(list(out.glob('.done.invalid-*.json'))) == 1


@pytest.mark.parametrize('fingerprint', ['wrong', None])
def test_completed_task_rejects_invalid_fingerprint(tmp_path, fingerprint):
    root = prepare(config(), tmp_path / 'fingerprint', 'smoke')
    out = run_task(root, 0)
    marker_path = out / '.done.json'
    marker = json.loads(marker_path.read_text())
    marker['fingerprint'] = fingerprint
    marker_path.write_text(json.dumps(marker))
    with pytest.raises(RuntimeError, match='fingerprint mismatch'):
        run_task(root, 0)
    assert marker_path.exists()
    assert not list(out.glob('.done.invalid-*.json'))


def test_resume_reuses_completed_segment_after_failure(tmp_path,monkeypatch):
    import spatial_ig.runner as runner
    root=prepare(config(),tmp_path/'interrupted','smoke')
    original=runner.patch_rows
    calls=[]
    def interrupted(*args,**kwargs):
        calls.append(1)
        if len(calls)==2: raise RuntimeError('simulated interruption')
        return original(*args,**kwargs)
    monkeypatch.setattr(runner,'patch_rows',interrupted)
    with pytest.raises(RuntimeError,match='simulated interruption'): run_task(root,0)
    out=next((root/'tasks').iterdir())
    assert (out/'checkpoints/p0_ab_segment_0.pt').exists()
    assert not (out/'.done.json').exists()
    calls.clear()
    def counting(*args,**kwargs):
        calls.append(1); return original(*args,**kwargs)
    monkeypatch.setattr(runner,'patch_rows',counting)
    run_task(root,0)
    assert len(calls)==5  # six pieces total; completed first piece reused
    assert (out/'.done.json').exists()
    assert not (out/'.failed.json').exists()


def test_prepare_and_worker_reject_changed_configuration(tmp_path):
    c=config(); root=prepare(c,tmp_path/'run','smoke')
    altered=copy.deepcopy(c); altered['ig']['steps']=3
    with pytest.raises(RuntimeError,match='different settings'): prepare(altered,root,'smoke')
    saved=json.loads((root/'config.json').read_text()); saved['ig']['steps']=3
    (root/'config.json').write_text(json.dumps(saved))
    with pytest.raises(RuntimeError,match='Resolved config changed'): run_task(root,0)


def test_worker_rejects_changed_input(tmp_path):
    root=prepare(config(),tmp_path/'run','smoke')
    task=read_jsonl(root/'tasks.jsonl')[0]
    p=Path(task['frames'][0]); p.write_bytes(p.read_bytes()+b'changed')
    with pytest.raises(RuntimeError,match='Input image changed'): run_task(root,0)
