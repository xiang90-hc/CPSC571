"""Independently audit summary statistics in the five-experiment report.

Run with Python 3.11+ and NumPy from the package root. Pass --input reference
or --input runs/gpu and optionally --out DIR. This is an offline analysis, not a new model run.
This script recomputes the statistics from recorded outputs. It ignores
historical success flags and precomputed tables.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import fmean, median

import numpy as np

base = Path('reference')
exports = defaultdict(list)
display = {'Small': 'Small', 'Large': 'Large', 'Photo': "What'sUp"}
order = {'Small': 0, 'Large': 1, 'Photo': 2}
axis = {'coco_left_right': 'Horizontal', 'coco_above_below': 'Vertical', 'whatsup_left_right': 'Horizontal'}


def record(name, **data):
    exports[name].append(data)


def export(out):
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in exports.items():
        with (out / (name+'.csv')).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    with (out/'main_validation.json').open('w', encoding='utf-8') as f:
        json.dump(dict(check_groups=len(checks), passed=sum(checks), failed=len(checks)-sum(checks),
                       success_threshold=0.1, bootstrap_seed=42, bootstrap_draws=50000,
                       failures=[r['check'] for r in exports['main_checks'] if not r['passed']]),
                  f, indent=2)
        f.write('\n')

budgets = (1, 2, 4, 8, 16, 32)
checks = []


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as fp:
        yield from csv.DictReader(fp)


def verify(label, observed, expected):
    def rounded(actual, target):
        if isinstance(target, (list, tuple)):
            return [rounded(a, t) for a, t in zip(actual, target, strict=True)]
        if isinstance(target, int):
            return actual
        return str(Decimal(str(round(float(actual), 10))).quantize(Decimal(target), rounding=ROUND_HALF_UP))
    values = rounded(observed, expected)
    checks.append(bool(values == expected))
    record('main_checks', check=label, calculated=observed, rounded=values, expected=expected, passed=checks[-1])
    print('PASS' if checks[-1] else 'FAIL', label, values)
    if not checks[-1]:
        print(' Expected:', expected)


def sign(goal):
    return {'raise': 1, 'lower': -1}[goal]


def group(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys.split())].append(row)
    return result


def trials():
    accuracy = Counter()
    images = Counter()
    for dataset in ['coco_left_right', 'coco_above_below', 'whatsup_left_right']:
        photo = dataset.startswith('whatsup')
        positive, negative = ('above', 'below') if dataset.endswith('below') else ('left', 'right')
        manifests = [json.loads(line) for line in (base/'suite'/'experiments'/dataset/'tasks.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        if photo:
            verify("Section 4.1 What'sUp A, B, object names",
                   [sum(r['subset']==t for r in manifests) for t in ('A','B')]+
                   [len({r[role] for r in manifests for role in ('object_a','object_b')})], [30,20,35])
        for csvpath in sorted((base/'suite'/'experiments'/dataset/'tasks').glob('*/curves.csv')):
            folder = csvpath.parent
            if '-both_move' in folder.name:
                continue
            scores, labels = {}, {}
            for row in read(csvpath):
                if row['prompt_id'] != '0':
                    continue
                i = int(row['frame_index'])
                f = float(row['score'])
                assert f != 0 and math.isfinite(f)
                scores[row['role'], i] = f
                labels[row['role'], i] = row['label']
                prediction = positive if f > 0 else negative
                assert prediction == row['prediction']
                if row['label']:
                    accuracy[dataset, row['label'], prediction == row['label']] += 1
            assert len(scores) == (4 if photo else 18)
            images[dataset] += len(scores)//2
            diag = json.loads((folder/'diagnostics.json').read_text(encoding='utf-8-sig'))
            # Endpoint entries in patches.csv can also reflect earlier segment
            # failures. Evaluate each individual integral against its own tolerance.
            valid = {}
            with np.load(folder/'attributions.npz', allow_pickle=False) as arrays:
                for event in diag['segments']+diag['endpoint']:
                    if event['prompt_id'] != 0:
                        continue
                    role, segment = event['role'], event['segment_index']
                    key = 'p0_'+role
                    vec = arrays[key+'_segments'][segment] if segment >= 0 else arrays[key+'_endpoint']
                    assert vec.shape == (256,) and np.isfinite(vec).all()
                    delta = event['f1'] - event['f0']
                    err = abs(float(vec.sum(dtype=np.float64)) - delta)
                    ok = err <= 0.05+0.1*abs(delta)
                    assert ok == event['passed'] and abs(err-event['abs_error']) < 1e-7
                    valid[role, segment] = ok
                    if segment == -1 and not photo:
                        assert event['steps'] == sum(z['gradient_evaluations'] for z in diag['segments']
                                                     if z['role']==role and z['prompt_id']==0)
            patches = defaultdict(dict)
            for row in read(folder/'patches.csv'):
                if row['prompt_id'] != '0':
                    continue
                segment = row['scope'] == 'segment'
                if segment and photo:
                    continue
                label = {'path_ig' if segment else 'endpoint_ig': 'ig', 'grad_x_delta': 'grad', 'random': 'random'}.get(row['method'])
                if not label:
                    continue
                k, seg = int(row['k']), int(row['segment_index'])
                assert k in budgets and (0 <= seg < 8 if segment else seg == -1)
                role, goal = row['role'], row['direction']
                d = sign(goal)*float(row['raw_delta'])
                assert math.isfinite(d) and abs(d-float(row['signed_delta'])) < 1e-7
                data = patches[role, goal, k, seg]
                key = label, int(row['repeat'])
                assert key not in data
                data[key] = d
                if label == 'ig':
                    data['pair'] = row['pair_id']
                    data['valid'] = valid[role, seg]
            assert len(patches) == (1 if photo else 9)*4*len(budgets)
            for (role, goal, k, seg), data in patches.items():
                start = max(0, seg)
                end = 1 if photo else 8 if seg == -1 else seg+1
                condition = 'Photo' if photo else 'Large' if seg == -1 else 'Small'
                f0, f1 = scores[role, start], scores[role, end]
                assert f0 != f1
                y0, y1 = labels[role, start], labels[role, end]
                assert len(data) == 14
                yield dict(dataset=dataset, task=folder.name, pair=data['pair'], condition=condition,
                           role=role, goal=goal, k=k, start=start, end=end, valid=data['valid'],
                           f0=f0, f1=f1, y0=y0, y1=y1, delta=f1-f0, gap=abs(f0),
                           correct0=y0 == (positive if f0 > 0 else negative),
                           correct1=y1 == (positive if f1 > 0 else negative),
                           toward=sign(goal)*f0 < 0, same=sign(goal)*(f1-f0) > 0, disagree=f0*f1 < 0,
                           ig=data['ig', 0], grad=data['grad', 0], random=[data['random', i] for i in range(10)])
        print(dataset, images[dataset], 'frame paths')
        correct, totals = [], []
        for y in (positive, negative):
            hit, miss = accuracy[dataset, y, True], accuracy[dataset, y, False]
            target = {'coco_left_right':{'left':[160,160], 'right':[151,160]},
                      'coco_above_below':{'above':[160,160], 'below':[49,160]},
                      'whatsup_left_right':{'left':[100,100], 'right':[75,100]}}
            verify('Table 1 '+dataset+' '+y, [hit, hit+miss], target[dataset][y])
            correct.append(hit)
            totals.append(hit+miss)
        acc = 100*sum(correct)/sum(totals)
        gap = 100*abs(correct[0]*totals[1]-correct[1]*totals[0])/(totals[0]*totals[1])
        target_stats = {'coco_left_right':[180,'97.19','5.63'], 'coco_above_below':[180,'65.31','69.38'],
                        'whatsup_left_right':[100,'87.50','25.00']}
        verify('Table 1 accuracy and gap '+dataset, [images[dataset],acc,gap],target_stats[dataset])
        record('table1', dataset=dataset, images=images[dataset], positive_label=positive, positive_correct=correct[0],
               positive_total=totals[0], negative_label=negative, negative_correct=correct[1], negative_total=totals[1],
               accuracy_pct=acc, label_gap_pp=gap)


def successes(rows, threshold=.1):
    return sum(row['ig'] > threshold for row in rows)


def hits(row, method, criterion):
    return sum(v > criterion for v in row[method]) if method == 'random' else 10*int(row[method] > criterion)


def rates(rows, flip=False):
    return [10*sum(hits(row, method, row['gap'] if flip else .1) for row in rows)/len(rows)
            for method in ('random', 'grad', 'ig')]


def ci(numerators, sizes):
    names = sorted(sizes)
    assert len(names) == 10
    ix = np.random.default_rng(42).integers(10, size=(50000, 10))
    num = np.array([numerators[name] for name in names])[ix].sum(axis=1)
    den = np.array([sizes[name] for name in names])[ix].sum(axis=1)
    return [float(x) for x in np.percentile(100*num/den, [2.5, 97.5])]


def table4(rows):
    cross = {}
    for r in read(base/'role_swap/work/full/report/interventions.csv'):
        condition = {'segment_ig':'Small', 'endpoint_ig':'Large'}.get(r['method'])
        if not condition:
            continue
        key = condition, 'coco_'+r['axis'], r['task_id'], int(r['start']), r['target_role'], r['target_direction']
        assert key not in cross and r['source_role'] != r['target_role'] and sign(r['source_direction']) == -sign(r['target_direction'])
        cross[key] = sign(r['target_direction'])*float(r['cross_raw'])
    for r in rows:
        r['reuse'] = cross.pop((r['condition'], r['dataset'], r['task'], r['start'], r['role'], r['goal']))
    assert not cross
    expected = {('Small', True): ['12.55','82.81','99.22','70.27','67.09','73.67'],
                ('Small', False):['3.47','27.34','82.03','23.88','18.48','29.64'],
                ('Large', True): ['43.00','100.00','98.75','57.00','52.38','61.50'],
                ('Large', False):['2.88','1.25','23.75','-1.63','-4.00','1.63']}
    grouped = group(rows, 'condition same')
    for name, same in expected:
        block = grouped[name, same]
        num, size = Counter(), Counter()
        for r in block:
            num[r['pair']] += 10*int(r['reuse'] > .1) - hits(r, 'random', .1)
            size[r['pair']] += 10
        random, _, ig = rates(block)
        reuse = 100*sum(r['reuse'] > .1 for r in block)/len(block)
        lo, hi = ci(num, size)
        record('table4', condition=name, direction='Same' if same else 'Opposite', n=len(block),
               random_pct=random, reuse_pct=reuse, reselect_pct=ig, reuse_minus_random_pp=reuse-random,
               ci95_low=lo, ci95_high=hi)
        verify('Table 4 '+name+(' same' if same else ' opposite'),
               [random, reuse, ig, reuse-random, lo, hi], expected[name, same])
    small = [r for r in rows if r['condition']=='Small']
    verify('Section 5.4 Reuse', 100*sum(r['reuse'] > .1 for r in small)/len(small), '55.08')


def table5():
    folder = base/'robust_patch/work/full/report'
    curves = {(r['key'], int(r['frame']), r['order']+'_'+r['role']):float(r['score']) for r in read(folder/'curves.csv')}
    cols = ['source_ab','source_ba','source_rev_ab','source_rev_ba','test_ab','test_ba','test_rev_ab','test_rev_ba']
    patches = {(r['key'], r['mask']): [float(r[c])-curves[r['key'], int(r['start']), c] for c in cols]
               for r in read(folder/'patch_scores.csv')}
    expected = {'random_search':['0.020','0.062','7.50','1.72'], 'grad_robust':['0.042','0.168','34.53','19.38'],
                'measured_two':['0.161','0.325','51.72','35.78'], 'mean':['0.203','0.402','60.47','42.50'],
                'robust':['0.210','0.372','62.66','44.53']}
    selected = {(r['axis']+'_'+r['task_id'],r['start'],r['ABgoal'],r['method']):r['mask']
                for r in read(folder/'selections.csv') if r['method'] in expected}
    outcomes = defaultdict(list)
    poolcount = 0
    for (key,i,goal), block in group(read(folder/'candidates.csv'), 'key start ABgoal').items():
        pools = defaultdict(list)
        for r in block:
            if r['pool'] in ('ig','grad') or r['in_random_search']=='True':
                pools[r['pool']].append(r['mask'])
            if r['pool']=='ig' and set(json.loads(r['grid'])) & {0,8}:
                pools['pair'].append(r['mask'])
        assert len(pools['ig']) == len(pools['random'])
        poolcount += len(pools['ig'])
        def signed(mask):
            return [v*sign(goal)*(-1 if j%2 else 1) for j,v in enumerate(patches[key,mask])]
        for method, pool in zip(expected, ['random','grad','pair','ig','ig'],strict=True):
            objective = math.fsum if method == 'mean' else min
            pick = max(pools[pool], key=lambda p: objective(signed(p)[:4]))
            assert pick == selected.pop((key,i,goal,method))
            outcomes[method].append(signed(pick)[4:])
    assert not selected
    verify('Section 5.5 IG pool', [poolcount, poolcount/640], [4056,'6.34'])
    for method, values in outcomes.items():
        assert len(values) == 640
        w = [min(v) for v in values]
        record('table5', method=method, tasks=len(w), mean_W=fmean(w), mean_d=fmean(map(fmean,values)),
               n_W_gt_01=sum(v>.1 for v in w), pct_W_gt_01=100*sum(v>.1 for v in w)/len(w),
               n_W_gt_020=sum(v>.20 for v in w), pct_W_gt_020=100*sum(v>.20 for v in w)/len(w))
        verify('Table 5 '+method, [fmean(w), fmean(map(fmean,values)), 100*sum(v>.1 for v in w)/640,
                                   100*sum(v>.20 for v in w)/640], expected[method])
        if method == 'robust':
            verify('Section 5.5 Robust sensitivity', [sum(v>t for v in w) for t in (.001,.1,.2,1)], [547,401,285,3])


def appendix_a(rows):
    pairs = group(rows, 'pair condition')
    clusters = sorted(set(r['pair'] for r in rows))
    drops = {p:successes(pairs[p,'Small'])/64-successes(pairs[p,'Large'])/8 for p in clusters}
    for p in sorted(clusters, key=lambda p: -drops[p]):
        record('figure4a', pair=p, small_n=len(pairs[p,'Small']), small_pct=100*successes(pairs[p,'Small'])/len(pairs[p,'Small']),
               large_n=len(pairs[p,'Large']), large_pct=100*successes(pairs[p,'Large'])/len(pairs[p,'Large']), drop_pp=100*drops[p])
    verify('Appendix A all starts', [sum(v>0 for v in drops.values()),100*fmean(drops.values()), *ci(drops,dict.fromkeys(clusters,1))],
           [10,'58.28','48.91','67.97'])
    counts, num, size = Counter(), Counter(), Counter()
    start0 = [r for r in rows if r['start']==0]
    for _, case in group(start0,'dataset task role goal').items():
        if len(case)!=2:
            continue
        a = {r['condition']:int(r['ig']>.1) for r in case}
        p = case[0]['pair']
        counts[a['Small'], a['Large']] += 1
        num[p] += a['Small'] - a['Large']
        size[p] += 1
    for x in (1,0):
        for y in (1,0):
            record('figure4b', small_success=x, large_success=y, n=counts[x,y])
    verify('Appendix A matched cells', [counts[x,y] for x in (1,0) for y in (1,0)], [11,43,2,5])
    verify('Appendix A matched drop', [100*sum(num.values())/sum(size.values()), *ci(num,size)], ['67.21','56.14','78.33'])
    n = counts[1,0]+counts[0,1]
    p = 2*sum(math.comb(n, i) for i in range(min(counts[1,0], counts[0,1])+1))/2**n
    verify('Appendix A nominal McNemar p times 10^11',p*1e11,'5.89')


def comparison(panel, condition, goal, sample, expected_gain, flip=False):
    random, grad, ig = rates(sample, flip)
    n_ig = sum(r['ig'] > (r['gap'] if flip else .1) for r in sample)
    record('table3', panel=panel, condition=display[condition], goal=goal, n=len(sample), random_pct=random,
           grad_pct=grad, ig_successes=n_ig, ig_pct=ig, ig_minus_grad_pp=ig-grad)
    verify('Table 3 difference '+condition+' '+goal, ig-grad, expected_gain)


def main():
    global base
    if not __debug__:
        raise RuntimeError('Please run without the -O option so structural checks remain active.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('reference'),help='Folder containing suite, role_swap and robust_patch.')
    parser.add_argument('--out',type=Path,help='Destination for unrounded tables, figure data, and checks.')
    parser.add_argument('--allow-differences', action='store_true', help='Report value differences without returning a failure status.')
    args = parser.parse_args()
    base = args.input
    if not (base/'suite').is_dir() and (base/'reference').is_dir():
        base = base/'reference'
    checks.clear()
    exports.clear()
    all_rows = list(trials())
    mainrows = [r for r in all_rows if r['k']==8]
    print('Table 2 by axis:',Counter((r['condition'],r['dataset']) for r in mainrows))
    verify('Table 2', sorted(Counter((r['condition'],r['dataset']) for r in mainrows).values()),[80,80,200,640,640])
    grouped = group(mainrows, 'condition dataset')
    for (cond,dataset),items in sorted(grouped.items(), key=lambda x:(order[x[0][0]],axis[x[0][1]])):
        npairs = len(group(items,'task start end'))
        ncomp = len(group(items,'task start end role'))
        assert len(items)==2*ncomp==4*npairs
        record('table2', condition=display[cond], axis=axis[dataset], image_pairs=npairs, comparisons=ncomp, trials=len(items))
    targets = {('Small',True): ['12.55','74.84','99.22','0.692','100.00','18.59'],
               ('Small',False): ['3.47','30.16','82.03','0.259','95.31','0.47'],
               ('Large',True): ['43.00','86.25','98.75','1.899','100.00','75.00'],
               ('Large',False): ['2.88','15.00','23.75','-0.080','52.50','0.00'],
               ('Photo',True): ['31.50','84.00','98.00','2.559','100.00','76.00'],
               ('Photo',False): ['3.70','22.00','52.00','0.041','67.00','0.00']}
    blocks = group(mainrows, 'condition same')
    for cond, same in targets:
        block = blocks[cond,same]
        rand, grad, ig = rates(block)
        record('table8', condition=display[cond], direction='Same' if same else 'Opposite', n=len(block),
               random_pct=rand, grad_pct=grad, ig_pct=ig, ig_mean_d=fmean(r['ig'] for r in block),
               ig_d_gt_0001_pct=100*successes(block,.001)/len(block), ig_d_gt_1_pct=100*successes(block,1)/len(block))
        verify('Table 8 '+cond+(' same' if same else ' opposite'),
               [*rates(block),fmean(r['ig'] for r in block),100*successes(block,.001)/len(block),
                100*successes(block,1)/len(block)], targets[cond,same])
        if same:
            verify(cond+' pooled recovery', 100*sum(r['ig'] for r in block)/sum(abs(r['delta']) for r in block),
                   {'Small':'84','Large':'32','Photo':'50'}[cond])
        if cond=='Large' and not same:
            verify('Appendix D opposite mean d by success',
                   [fmean(r['ig'] for r in block if (r['ig']>.1)==ok) for ok in (True,False)],['0.228','-0.176'])
    changes = []
    by_condition = group(all_rows,'condition')
    for c in order:
        rows = by_condition[c,]
        main = [r for r in rows if r['k']==8]
        print(c,'failed IG checks',sum(not r['valid'] for r in main)//2, 'out of',len(main)//2)
        verify(c+' integration flags',sum(not r['valid'] for r in main)//2,{'Small':15,'Large':0,'Photo':1}[c])
        print(c,'mean absolute score change',fmean(abs(r['delta']) for r in main))
        if c=='Small':
            comparison('A',c,'Same',blocks[c,True],'24.38')
            comparison('A',c,'Opposite',blocks[c,False],'51.88')
            comparison('A',c,'Combined',main,'38.13')
            valid_main = [r for r in main if r['valid']]
            print('Small unflagged', successes(valid_main), 'of', len(valid_main))
            record('numerical_sensitivity', condition=display[c], metric='directional_success',
                   full_n=len(main), full_success=successes(main), unflagged_n=len(valid_main),
                   unflagged_success=successes(valid_main))
            both = sum(successes(v)==2 for v in group(main,'dataset task role start').values())
            verify('Table 3 Small',[successes(main), *rates(main),both],[1160,'8.01','52.50','90.63',521])
            labeled = [r for r in main if r['y0'] and r['y1']]
            verify('Section 6 and Appendix A', [len(labeled),sum(r['y0']==r['y1'] for r in labeled),
                   successes(labeled),successes([r for r in labeled if not r['same']])], [960,960,895,420])
            verify('Small sensitivity', [100*successes(main,t)/len(main) for t in (.001,1)],['97.66','9.53'])
        else:
            toward = [r for r in main if r['toward']]
            changed = [r for r in toward if r['disagree']]
            changes += changed
            comparison('B',c,'Reproduce',changed,'15.87' if c=='Large' else '30.67',True)
            for r in changed:
                record('figure9b', condition=display[c], task=r['task'], role=r['role'], goal=r['goal'], initial_gap=r['gap'],
                       effect_d=r['ig'], flip=int(r['ig']>r['gap']))
            if c=='Large':
                verify('Section 5.2 horizontal and vertical changes',
                       [sum(r['ig']>r['gap'] for r in changed if axis[r['dataset']]==a) for a in ('Horizontal','Vertical')]+
                       [sum(axis[r['dataset']]==a for r in changed) for a in ('Horizontal','Vertical')]+[rates(toward)[2]],
                       [4,8,40,23,'86.25'])
            verify('Table 3 '+c,[len(changed), *rates(changed,True), median(r['gap'] for r in changed),
                   sum(r['ig']>r['gap'] for r in toward),sum(r['correct0'] and r['correct1'] for r in changed)],
                   [63,'0.63','3.17','19.05','3.90',12,63] if c=='Large' else [75,'1.47','6.67','37.33','4.04',29,75])
            clean = [r for r in changed if r['valid']]
            record('numerical_sensitivity', condition=display[c], metric='reproduction',
                   full_n=len(changed), full_success=sum(r['ig']>r['gap'] for r in changed),
                   unflagged_n=len(clean), unflagged_success=sum(r['ig']>r['gap'] for r in clean))
            print('Changes by axis',Counter((r['dataset'],r['ig']>r['gap']) for r in changed))
            print(c,'directional success toward weaker answer',rates(toward))
            print(c,'reproduction excluding flagged comparisons',rates([r for r in changed if r['valid']],True))
        print('Figure 3 Random, Grad, IG followed by Figure 9A opposite-direction IG')
        for k in budgets:
            sample = [r for r in rows if r['k']==k]
            panel = sample if c=='Small' else [r for r in sample if r['toward'] and r['disagree']]
            rand, grad, ig = rates(panel,c!='Small')
            opposite = [r for r in sample if not r['same']]
            opp_rate = rates(opposite)[2]
            record('figure3', condition=display[c], k=k, metric='directional_success' if c=='Small' else 'reproduction',
                   n=len(panel), random_pct=rand, grad_pct=grad, ig_pct=ig)
            record('figure9a', condition=display[c], k=k, n=len(opposite), ig_opposite_pct=opp_rate)
            if k in (1,32):
                verify('Figure 9a '+c+' k='+str(k), opp_rate, {'Small':['29.84','94.53'],'Large':['7.50','36.25'],'Photo':['28.00','59.00']}[c][int(k==32)])
                if c=='Small':
                    verify('Figure 3 Small k='+str(k),ig,'47.11' if k==1 else '97.27')
                if k==32 and c!='Small':
                    verify('Figure 3 '+c+' k=32', [sum(r['ig']>r['gap'] for r in panel),ig],
                           [39,'61.90'] if c=='Large' else [64,'85.33'])
            print(c,k, [round(x,6) for x in rates(panel,c!='Small')], rates([r for r in sample if not r['same']])[2])
    for c in ('Large','Photo'):
        first = min((r['k'] for r in exports['figure3'] if r['condition']==display[c] and r['ig_pct']>50),default=-1)
        verify('Section 6 first k above half '+c,first,32 if c=='Large' else 16)
    verify('Appendix D Figure 9B', [len(changes),successes(changes,0),successes(changes),
           sum(r['gap']<r['ig']<=1 for r in changes),sum(1<r['ig']<=r['gap'] for r in changes)], [138,138,137,6,91])
    coco = [r for r in mainrows if r['condition']!='Photo']
    appendix_a([r for r in coco if not r['same']])
    table4(coco)
    table5()
    print(sum(checks), 'of', len(checks), 'check groups passed.')
    if args.out:
        export(args.out)
    if not all(checks) and not args.allow_differences:
        raise SystemExit('At least one numerical check failed. See FAIL in the output.')


if __name__ == '__main__':
    main()
