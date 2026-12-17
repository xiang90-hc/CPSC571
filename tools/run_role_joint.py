#!/usr/bin/env python3
"""Experiments 4 and 5. Run one per process, since both historical modules use the same names.

Default: consume new Exp 1/2 outputs (including IG values, random controls and task IDs).
--reference frozen: use the original experiment's signed reference archives instead.
--action audit: verify plans/inputs on CPU. No inference or output files.
--action report: validate and publish existing checkpoints in --output on CPU.
--action replay: copy archived checkpoints into an empty output and rebuild both CSV
and HTML reports using the original frozen references. No model or images required.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = {'4': 'role_swap', '5': 'robust_patch'}
ROLES = ('ab', 'ba')


def left_sum(values, start=0):
    """Original Python 3.11 float accumulation, needed for byte-sensitive trial hashes."""
    for x in values:
        start += x
    return start


def rows(blob):
    return csv.DictReader(io.StringIO(blob.decode('utf-8-sig')))


def suite_records(directory, refs):
    """Match the original tasks, keeping the new file paths, hashes, scores and attribution arrays."""
    import design as d
    index = {}
    for axis in d.ANSWERS:
        run = directory / ('coco_' + axis)
        cfg = json.loads((run / 'config.json').read_bytes())
        ready = json.loads((run / 'ready.json').read_bytes())
        tasks = (run / 'tasks.jsonl').read_bytes()
        d.require(d.canonical(cfg) == ready['config_hash'] and d.digest(tasks) == ready['tasks_hash'],
                  f'Modified config or tasks in {run}')
        for line in tasks.splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            if t['movement'] in ('a_move', 'b_move'):
                key = axis, t['task_id']
                d.require(key not in index, f'Duplicate task {key}')
                index[key] = run, cfg, ready, t
    output, checks = [], {}
    for ref in refs:
        axis, tid = ref.axis, ref.task['task_id']
        if (axis, tid) not in index:
            raise ValueError(f'Missing {axis}/{tid}. Keep original task IDs for deterministic random draws.')
        run, cfg, ready, t = index[axis, tid]
        fields = ('id', 'dataset', 'split', 'pair_id', 'movement', 'object_a', 'object_b', 'size', 'labels_ab')
        d.require(all(t[k] == ref.task[k] for k in fields) and
                  [t['frame_hashes'][f] for f in t['frames']] ==
                  [ref.task['frame_hashes'][f] for f in ref.task['frames']], f'Unexpected images in {tid}')
        d.require(cfg['experiment'] == ref.cfg['experiment'] and cfg['ig'] == ref.cfg['ig']
                  and cfg['statistics']['seed'] == 42 and cfg['model']['revision'] == d.REVISION
                  and cfg['data']['relation'] == axis, f'Protocol mismatch in {run}')
        fp = d.canonical(dict(config=ready['config_hash'], source=ready['source_hash'], task=t))
        root = run / 'tasks' / tid
        mark = json.loads((root / '.done.json').read_bytes())
        d.require(fp == mark['fingerprint'], f'Fingerprint mismatch in {root}')
        checks[ref.key] = [fp, mark['outputs']]

        def read(name):
            blob = (root / name).read_bytes()
            d.require(d.digest(blob) == mark['outputs'][name], f'Damaged {root/name}')
            return blob

        diag = json.loads(read('diagnostics.json'))
        meta = diag['metadata']
        # A local snapshot may omit _commit_hash. Flag this explicitly on stderr.
        d.require(diag['task_id'] == tid and diag['status'] == 'complete' and meta['backend'] == 'qwen'
                  and meta['requested_revision'] == d.REVISION and meta['resolved_revision'] in (None, d.REVISION)
                  and meta['answer_token_ids'] == d.ANSWERS[axis][2] and meta['dtype'] == 'torch.float32'
                  and meta['math_sdpa'] and meta['n_visual_tokens'] == 256 and meta['hidden_size'] == 2048,
                  f'Unexpected model in {tid}')
        curves = {r: [None] * 9 for r in ROLES}
        for row in rows(read('curves.csv')):
            r, i, f = row['role'], int(row['frame_index']), float(row['score'])
            d.require(row['task_id'] == tid and row['prompt_id'] == '0' and 0 <= i < 9
                      and curves[r][i] is None and math.isfinite(f), f'Invalid curve in {tid}')
            curves[r][i] = f
        d.require(all(None not in v for v in curves.values()), f'Incomplete curves in {tid}')
        with np.load(io.BytesIO(read('attributions.npz')), allow_pickle=False) as archive:
            scores = dict(archive)
        for r in ROLES:
            seg = scores[f'p0_{r}_segments']
            d.require(seg.shape == (8, 256) and np.isfinite(seg).all() and
                      np.allclose(seg.sum(0), scores[f'p0_{r}_path'], atol=5e-6, rtol=1e-5),
                      f'Invalid IG grid in {tid}')
        patches = {}
        for row in rows(read('patches.csv')):
            if int(row['k']) != 8:
                continue
            role, step, goal = row['role'], int(row['segment_index']), row['direction']
            key = role, step, row['method'], goal, int(row['repeat'])
            raw = float(row['raw_delta'])
            i, j = (0, 8) if step == -1 else (step, step + 1)
            delta = curves[role][j] - curves[role][i]
            effect = d.DIRECTION[goal] * raw
            d.require(row['task_id'] == tid and row['prompt_id'] == '0' and key not in patches
                      and row['scope'] == ('endpoint' if step == -1 else 'segment')
                      and math.isfinite(raw) and abs(float(row['baseline_delta']) - delta) < 1e-6
                      and abs(float(row['signed_delta']) - effect) < 1e-8
                      and int(row['success']) == int(effect > d.TOL), f'Invalid patch {tid}/{key}')
            patches[key] = raw, row['ig_passed'] == 'True'
        if meta['resolved_revision'] is None:
            print(f'Note: local snapshot for {tid} reports requested_revision only.', file=sys.stderr)
        rec = replace(ref, task=t, cfg=cfg, fingerprint=fp, curves=curves)
        output.append((rec, scores, patches))
    return output, d.canonical(dict(inputs=checks, driver=d.digest(Path(__file__).read_bytes())))


def role_record(rec, scores, patches):
    """Use the frozen trial design, replacing all reference-dependent quantities."""
    import design as d
    new = []
    for p in rec.plan:
        i, j = p['start'], p['end']
        a, b = p['source_role'], p['target_role']
        sa, sb = p['source_direction'], p['target_direction']
        sign = d.DIRECTION[sb]
        segment = p['method'] == 'segment_ig'
        step = i if segment else -1
        method = 'path_ig' if segment else p['method']
        suffix = 'segments' if segment else method.removesuffix('_ig')

        def select(r, goal):
            v = scores[f'p0_{r}_{suffix}']
            return d.top8(v[i] if segment else v, goal)

        ids, own = select(a, sa), select(b, sb)
        source, va = patches[a, step, method, sa, 0]
        same, vb = patches[b, step, method, sb, 0]
        rand = [sign * patches[b, step, 'random', sb, n][0] for n in range(10)]
        f, g = rec.curves[a], rec.curves[b]
        new.append(dict(p, indices=ids, target_indices=own, overlap=len(set(ids) & set(own)),
                        source_valid=va, target_valid=vb, both_valid=va and vb,
                        source_ref_f0=f[i], source_ref_f1=f[j], target_ref_f0=g[i], target_ref_f1=g[j],
                        source_ref_raw=source, same_ref_raw=same, alignment=d.alignment(g[j]-g[i], sign),
                        random_signed=left_sum(rand)/10, random_success=sum(v > d.TOL for v in rand)/10))
    return replace(rec, plan=new)


def joint_task(old, rec, scores, patches):
    """Fresh IG and controls. Old cross-role/order effects are validation data only."""
    import design as d
    ig = {r: scores[f'p0_{r}_segments'].astype(np.float64) for r in ROLES}
    plan, anchors, ctrl = [], [], {}
    for p, prev in zip(rec.plan, rec.original, strict=True):
        i = p['start']
        selected = d.choose(ig['ab'][i], ig['ba'][i], p['ABgoal'])
        plan.append(dict(p, **selected))
        anchor = dict(prev)
        valid = []
        for r in ROLES:
            goal = p[r.upper()+'goal']
            raw, passed = patches[r, i, 'path_ig', goal, 0]
            anchor['orig_' + r[0]*2] = d.DIRECTION[goal] * raw
            valid.append(passed)
            ctrl['grad', i, r, goal] = patches[r, i, 'grad_x_delta', goal, 0][0]
        for n in range(10):
            ctrl['random', i, n] = patches['ab', i, 'random', 'raise', n][0]
        anchor['both_valid'] = all(valid)
        anchors.append(anchor)
    return replace(old, rec=replace(rec, plan=plan, original=anchors), ig=ig, controls=ctrl)


def joint_replay(task, data, old):
    """Check each new native control and every archival control with identical token positions."""
    import scoring
    import study
    compare = scoring.compare
    cur = data['curves']
    base = max(compare(cur[o][r][j], ref[r][j], f'{task.key}/{o}/{r}/frame{j}')
               for o, ref in [('source', task.rec.curves), ('source_rev', task.reversed_curves)]
               for r in ROLES for j in range(9))
    ig, grad, rand = [], [], []
    for p, c, anchor, rev, prev in zip(task.rec.plan, data['pools'], task.rec.original,
                                       task.reversed_rows, old.rec.plan, strict=True):
        i = p['start']
        for k, role, fields in [(0, 'ab', ('aa', 'ab')), (8, 'ba', ('ba', 'bb'))]:
            ids = 'K_' + role.upper()
            matched = set(p[ids]) == set(prev[ids])
            effects = study.effects(data, p, study.at(c['ig'], k))
            for j, field in enumerate(fields):
                if ROLES[j] == role or matched:
                    ig.append(compare(effects[j], anchor['orig_'+field], f'{task.key}/{i}/{field}/orig'))
                if matched:
                    ig.append(compare(effects[j+2], rev[field], f'{task.key}/{i}/{field}/rev'))
            goal = p[role.upper()+'goal']
            observed = data['scores'][study.at(c['grad'], k)][ROLES.index(role)] - cur['source'][role][i]
            grad.append(compare(observed, task.controls['grad', i, role, goal], f'{task.key}/{i}/{role}/grad'))
        if p['ABgoal'] == 'raise':
            for n, key in enumerate(c['random']):
                observed = data['scores'][key][0] - cur['source']['ab'][i]
                rand.append(compare(observed, task.controls['random', i, n], f'{task.key}/{i}/random{n}'))
    return dict(max_baseline_error=base, max_ig_error=max(ig), max_grad_error=max(grad),
                max_random_error=max(rand), n_ig_replayed=len(ig), n_grad_replayed=len(grad),
                n_random_replayed=len(rand), n_unmatched_archival_ig_controls=128-len(ig))


def adapt(exp, mode, directory):
    """Supply a new data source to the historical CLI without editing the original files."""
    import design as d
    if exp == '4':
        refs = d.records(mode)
        data, stamp = suite_records(directory, refs)
        records = [role_record(*item) for item in data]
        d.REFERENCE_HASH = stamp
        return records, d.audit(records), stamp
    import study
    import scoring
    frozen = study.load(mode)
    data, stamp = suite_records(directory, [t.rec for t in frozen])
    tasks = [joint_task(t, *item) for t, item in zip(frozen, data, strict=True)]
    lookup = {t.key: t for t in frozen}
    counts = Counter(len(study.ig_candidates(t, p)) for t in tasks for p in t.rec.plan)
    audit = dict(trajectories=len(tasks), conditions=sum(counts.values()),
                 distinct_pairs=len({t.rec.task['pair_id'] for t in tasks}),
                 ig_pool_sizes={str(k): counts[k] for k in sorted(counts)},
                 ig_sets_including_across_goals=sum(k * n for k, n in counts.items()),
                 suite_inputs_sha256=stamp, original_reference_sha256=d.REFERENCE_HASH,
                 archived_order_sha256=study.ARCHIVE_HASH, archived_roles_sha256=d.ROLE_HASH,
                 prompts_sha256=d.canonical([t.prompts for t in tasks]))
    # The original audit hard-codes old IG hashes/counts. Recompute them for the new run.
    study.audit = lambda _: audit
    scoring.replay = lambda t, s: joint_replay(t, s, lookup[t.key])
    return tasks, audit, stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--experiment', required=True, choices=PROJECTS)
    parser.add_argument('--suite', type=Path, default=ROOT/'reference'/'suite')
    parser.add_argument('--model', type=Path, help='Local Qwen snapshot directory with weights.')
    parser.add_argument('--output', type=Path, help='Top-level output folder containing suite, role_swap, etc.')
    parser.add_argument('--action', choices=['run', 'audit', 'report', 'replay'], default='run')
    parser.add_argument('--reference', choices=['suite', 'frozen'], default='suite')
    parser.add_argument('--mode', choices=['full', 'pilot'], default='full')
    args = parser.parse_args()
    project = PROJECTS[args.experiment]
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT/'original'/project))
    if args.experiment == '4':
        import design
        # Python 3.12 switched to compensated float sums. Historical plan hashes
        # include each Random mean to full precision, so keep the original order.
        design.sum = left_sum
    exps = args.suite.resolve()/'experiments'
    if args.action == 'replay':
        args.reference = 'frozen'
        if args.mode != 'full':
            parser.error('Archived checkpoints are full mode only.')
    if args.action == 'run' and not args.model:
        parser.error('GPU run requires --model /path/to/local/snapshot')
    if args.action != 'audit' and not args.output:
        parser.error('Choose --output outside original and reference.')
    if args.reference == 'suite':
        entries, audit, stamp = adapt(args.experiment, args.mode, exps)
    elif args.action == 'audit':
        if args.experiment == '4':
            import design
            audit = design.audit(design.records(args.mode))
        else:
            import study
            audit = study.audit(study.load(args.mode))
    if args.action == 'audit':
        print(json.dumps(audit, indent=2))
        return
    if sys.platform == 'win32':
        parser.error('The archived run/report workers use fcntl. Use a Linux compute node or --action audit.')
    import experiment
    if args.reference == 'suite':
        if args.experiment == '4':
            experiment.REFERENCE_HASH = stamp
            experiment.records = lambda _: entries
        else:
            import study
            study.load = lambda _: entries
    out = (args.output/project/'work'/args.mode).resolve()
    protected = [ROOT/'original', ROOT/'reference', exps.parent]
    if args.model:
        protected.append(args.model.resolve())
    if any(out.is_relative_to(p) for p in protected):
        parser.error('Use a separate output directory outside the suite, snapshot and package inputs.')
    if args.action == 'replay':
        archive = ROOT/'reference'/project/'work'/'full'
        out.mkdir(parents=True, exist_ok=False)
        for name in ('plan.json', 'frozen.json', 'jobs.tsv', 'source', 'tasks'):
            src = archive/name
            if src.is_dir():
                shutil.copytree(src, out/name)
            elif src.is_file():
                shutil.copy2(src, out/name)
    # Single-process handoff preserves the original checkpoint locks and two-stage freeze.
    command = 'report' if args.action == 'replay' else args.action
    sys.argv = ['experiment.py', command, '--mode', args.mode, '--original', str(ROOT/'original'/'spatial_path_ig'),
                '--experiments', str(exps), '--output', str(out)]
    if args.model:
        sys.argv += ['--snapshot', str(args.model.resolve())]
    experiment.main()


if __name__ == '__main__':
    main()
