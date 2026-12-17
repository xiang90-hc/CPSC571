from __future__ import annotations
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import yaml


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def source_hash():
    root = Path(__file__).resolve().parent
    return canonical_hash({p.name: file_hash(p) for p in sorted(root.glob('*.py'))})


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
        temp = f.name
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    os.replace(temp, path)


def load_config(path, overrides=()):
    with open(path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError('Configuration must be a YAML mapping')
    for item in overrides:
        key, sep, value = item.partition('=')
        if not sep:
            raise ValueError('--set requires dotted.key=value')
        d = cfg
        parts = key.split('.')
        for p in parts[:-1]:
            if p not in d or not isinstance(d[p], dict):
                raise ValueError(f'Unknown configuration key: {key}')
            d = d[p]
        if parts[-1] not in d:
            raise ValueError(f'Unknown configuration key: {key}')
        d[parts[-1]] = yaml.safe_load(value)
    def expand(x):
        if isinstance(x, dict): return {k: expand(v) for k, v in x.items()}
        if isinstance(x, list): return [expand(v) for v in x]
        if isinstance(x, str):
            env = {'SPATIAL_DATA_ROOT': str(Path.cwd() / 'work/data'), **os.environ}
            def replace(m):
                key = m.group(1)
                if key not in env: raise ValueError(f'Environment variable {key} is unset')
                return env[key]
            return os.path.expanduser(re.sub(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}', replace, x))
        return x
    cfg = expand(cfg)
    validate(cfg)
    return cfg


def validate(c):
    required = {'model','data','experiment','ig','statistics','runtime'}
    missing = required - c.keys()
    if missing: raise ValueError(f'Missing config sections: {sorted(missing)}')
    unknown = c.keys() - (required | {'name','description'})
    if unknown: raise ValueError(f'Unknown config sections: {sorted(unknown)}')
    size = int(c['data']['size'])
    if size <= 0 or size % 28: raise ValueError('data.size must be positive and divisible by 28')
    if c['model']['image_size'] != size: raise ValueError('model.image_size must match data.size')
    if c['model']['backend'] not in ['qwen','mock']: raise ValueError('backend must be qwen or mock')
    relation = c['data'].get('relation', 'left_right')
    relation_answers = {'left_right': ('left', 'right'), 'above_below': ('above', 'below')}
    if relation not in relation_answers:
        raise ValueError('data.relation must be left_right or above_below')
    answers = (c['model']['answer_positive'].lower(), c['model']['answer_negative'].lower())
    expected_answers = relation_answers[relation]
    if answers != expected_answers:
        raise ValueError(f'For {relation}, positive F requires answer_positive={expected_answers[0]} and answer_negative={expected_answers[1]}')
    if relation == 'above_below' and c['data']['kind'] == 'real' and c['data'].get('whatsup', {}).get('enabled', True):
        raise ValueError('What\'sUp preparation supports left/right photo pairs; disable data.whatsup.enabled for above_below runs')
    if c['model']['backend'] == 'mock' and c['data']['kind'] != 'shapes':
        raise ValueError('mock backend is restricted to shapes, never real experimental data')
    if c['data']['kind'] not in ['shapes','real']: raise ValueError('data.kind must be shapes or real')
    if int(c['data']['frames']) < 2: raise ValueError('At least two frames required')
    e = c['experiment']
    ks = e['k_values']
    if not ks or any(not isinstance(k,int) or k < 1 or k > (size//28)**2 for k in ks):
        raise ValueError('k_values must be positive token counts within the image grid')
    if len(set(ks)) != len(ks): raise ValueError('k_values must be unique')
    if e['main_k'] not in ks: raise ValueError('main_k must occur in k_values')
    if e['random_repeats'] < 1: raise ValueError('random_repeats must be positive')
    if not e['roles'] or set(e['roles']) - {'ab','ba'}: raise ValueError('roles must contain ab and/or ba')
    if not e['prompts']: raise ValueError('At least one prompt required')
    for p in e['prompts']:
        if '{A}' not in p or '{B}' not in p: raise ValueError('Each prompt must contain {A} and {B}')
    for key in ['steps','max_steps','photo_steps','photo_max_steps']:
        if int(c['ig'][key]) < 1: raise ValueError(f'ig.{key} must be positive')
    if c['ig']['max_steps'] < c['ig']['steps']: raise ValueError('max_steps must be >= steps')
    if c['ig']['photo_max_steps'] < c['ig']['photo_steps']: raise ValueError('photo_max_steps < photo_steps')
    for key in ['rtol','atol']:
        if c['ig'][key] < 0: raise ValueError(f'ig.{key} must be nonnegative')
    if c['statistics']['bootstrap_samples'] < 1: raise ValueError('bootstrap_samples must be positive')
    return c
