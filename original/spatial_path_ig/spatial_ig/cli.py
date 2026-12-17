from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import re
import sys
import time
from .config import atomic_json, canonical_hash, file_hash, load_config, source_hash


def resolve_model(cfg):
    c=copy.deepcopy(cfg)
    if c['model']['backend']=='mock': return c
    from huggingface_hub import snapshot_download
    m=c['model']; model_id=m['model_id']
    if Path(model_id).is_dir():
        folder=Path(model_id).resolve()
        # The actual loaded local checkpoint is identified, not just its path.
        digest={str(p.relative_to(folder)):file_hash(p) for p in sorted(folder.rglob('*')) if p.is_file()}
        m['local_checkpoint_hash']=canonical_hash(digest)
    else:
        folder=Path(snapshot_download(repo_id=model_id,revision=m.get('revision','main'),
            local_files_only=m.get('local_files_only',False),
            allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken','*.jinja']))
        m['revision']=folder.name
    m['local_files_only']=True
    # Keep hub repo id + exact revision for metadata and adapter's cached loading.
    m['snapshot_path']=str(folder)
    return c


def download(cfg):
    c=resolve_model(cfg)
    if c['data']['kind']=='real':
        from .download import download_assets
        print(download_assets(c['data']),flush=True)
    print(json.dumps({'model':c['model']['model_id'],'revision':c['model'].get('revision'),'ready':True}),flush=True)


def prepare(cfg, output, split):
    from .data import generate_coco, generate_shapes, prepare_whatsup
    from .runner import read_jsonl
    root=Path(output).resolve(); root.mkdir(parents=True,exist_ok=True)
    request_hash=canonical_hash({'config':cfg,'split':split})
    if (root/'ready.json').exists():
        ready=json.loads((root/'ready.json').read_text())
        if ready['request_hash']!=request_hash or ready['source_hash']!=source_hash():
            raise RuntimeError('Run already prepared with different settings/code. Use a new output directory.')
        if ready['tasks_hash']!=file_hash(root/'tasks.jsonl'):
            raise RuntimeError('Prepared tasks manifest modified')
        print(f'READY {root} ({ready["task_count"]} tasks)',flush=True)
        return root
    c=resolve_model(cfg)
    manifests=[]; d=c['data']
    if d['kind']=='shapes':
        if split!='smoke': raise ValueError('Shapes are only permitted for --split smoke')
        manifests.append(generate_shapes(d,root/'data'/'shapes'))
    else:
        if split=='smoke': raise ValueError('Use configs/smoke.yaml for smoke')
        if split in ['dev','test'] and d['coco'].get('enabled',True):
            manifests.append(generate_coco(d,root/'data'/'coco'))
        if split in ['test','whatsup'] and d['whatsup'].get('enabled',True):
            manifests.append(prepare_whatsup(d,root/'data'/'whatsup'))
    tasks=[]
    for manifest in manifests:
        manifest=Path(manifest).resolve()
        for item in read_jsonl(manifest):
            if split=='whatsup':
                if item['dataset']!='whatsup': continue
            elif item['split']!=split: continue
            item=copy.deepcopy(item)
            for key in ['frames','masks_a','masks_b']:
                if key in item:
                    item[key]=[str((manifest.parent/p).resolve()) for p in item[key]]
            if len(item['frames'])<2 or len(item['labels_ab'])!=len(item['frames']):
                raise ValueError(f'Invalid frame/label manifest: {item["id"]}')
            safe=re.sub('[^A-Za-z0-9_.-]','_',item['id'])
            item['task_id']=f'{len(tasks):04d}_{safe}'
            item['frame_hashes']={p:file_hash(p) for p in item['frames']}
            tasks.append(item)
    if not tasks: raise ValueError(f'No tasks generated for split={split}; check dataset enabled flags')
    atomic_json(root/'config.json',c)
    temp=root/'tasks.jsonl.tmp'
    with temp.open('w',encoding='utf-8') as f:
        for item in tasks: f.write(json.dumps(item,ensure_ascii=False)+'\n')
    os.replace(temp,root/'tasks.jsonl')
    atomic_json(root/'ready.json',{'request_hash':request_hash,'config_hash':canonical_hash(c),'source_hash':source_hash(),
        'tasks_hash':file_hash(root/'tasks.jsonl'),'task_count':len(tasks),'split':split,
        'counts':{name:sum(x['dataset']==name for x in tasks) for name in sorted(set(x['dataset'] for x in tasks))}})
    print(f'READY {root} ({len(tasks)} sequence tasks; each contains {len(c["experiment"]["roles"])} roles)',flush=True)
    return root


def check(cfg):
    import importlib.metadata as im
    result={'config_valid':True,'backend':cfg['model']['backend'],'versions':{},'cuda_available':False}
    for name in ['torch','torchvision','transformers','numpy','pycocotools']:
        try: result['versions'][name]=im.version(name)
        except im.PackageNotFoundError: result['versions'][name]='MISSING'
    try:
        import torch
        result['cuda_available']=torch.cuda.is_available()
        if torch.cuda.is_available(): result['gpu']=torch.cuda.get_device_name(0)
    except ImportError: pass
    print(json.dumps(result,indent=2))
    if cfg['model']['backend']=='qwen' and result['versions']['transformers']!='4.57.1':
        raise RuntimeError('This adapter is validated against transformers==4.57.1 only')
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description='Spatial path IG. Run on compute nodes for model/data tasks.')
    sub=p.add_subparsers(dest='command',required=True)
    for cmd in ['prepare','download','check']:
        q=sub.add_parser(cmd); q.add_argument('--config',required=True); q.add_argument('--set',action='append',default=[])
        if cmd=='prepare':
            q.add_argument('--output',required=True)
            q.add_argument('--split',choices=['smoke','dev','test','whatsup'],default='test')
    q=sub.add_parser('worker'); q.add_argument('--run-dir',required=True); q.add_argument('--task-index',required=True,type=int)
    q=sub.add_parser('report'); q.add_argument('--run-dir',required=True)
    args=p.parse_args(argv)
    if args.command in ['prepare','download','check']:
        cfg=load_config(args.config,args.set)
        if args.command=='prepare': prepare(cfg,args.output,args.split)
        elif args.command=='download': download(cfg)
        else: check(cfg)
    elif args.command=='worker':
        from .runner import run_task
        run_task(args.run_dir,args.task_index)
    else:
        from .report import build_report
        print(build_report(Path(args.run_dir)))


if __name__=='__main__': main()
