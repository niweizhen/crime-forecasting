"""Offline stage-2 plan. No training or project imports. Python 3.10+."""
import csv
import json
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
BRANCH = ('fast','temporal','socioeconomic','static')
FIRST = ('CTRL','CORE','CORE_TS')
SOURCES = 'cpar'

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def load(name):
    with (HERE/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def make():
    rows = load('channels.csv')
    require(len({r['channel'] for r in rows})==len(rows)==176, 'registry')
    require([int(r['order']) for r in rows]==list(range(1,177)), 'order')
    registry = {r['experiment']:r for r in load('experiments.csv')}
    groups = {}
    for r in rows:
        groups.setdefault(r['block'],set()).add(r['channel'])
    plans = {}
    def add(name, mask=(), count=0, allocation=None, base='CORE', phase='B'):
        spec=registry[base]
        selected=[r for r in rows if r['block'] in spec['blocks'].split('+')]
        channels={b:[r['channel'] for r in selected if r['branch']==b] for b in BRANCH}
        require(all(len(channels[b])==int(spec[b]) for b in BRANCH),name)
        mask=set(mask)
        require(len(mask)==count and mask<=set(channels['fast']) and not mask & (groups['X']|groups['Q']),name)
        require(name not in plans and not any(r['block'].startswith('M_') for r in selected),name)
        idx=[i for i,c in enumerate(channels['fast']) if c in mask]
        plans[name]=dict(phase=phase,base=base,allocation=allocation or spec['allocation'],
                         channels=channels,zero_fast_indices=idx,
                         zero_fast=[channels['fast'][i] for i in idx],
                         total=int(spec['total']),active=int(spec['total'])-len(idx))
    for n in FIRST:
        add(n,base=n,phase='reuse')
    for n in ('TPLUS','SPLUS'):
        add(n,base=n,phase='A')
    u=groups['U']
    require(u=={'p_sd_d7','p_sd_err','r_sd_d7','r_sd_err'},'U')
    add('DROP_U',u,4,phase='A')
    add('AREA_NO_U',u,4,'area',phase='A')
    add('DROP_J',groups['J'],16,phase='A')
    rings=groups['J']|groups['RING_RAW']
    add('DROP_RING',rings,24,phase='A')
    for i,k in enumerate(('NEAR','FAR'),1):
        add('DROP_'+k,{c for c in rings if '_n%d_'%i in c},12)
    for term in ('d7','half','week','err'):
        add('DROP_'+term.upper(),{src+'_'+term for src in SOURCES},4)
    add('LOCAL_D',rings|u,28)
    add('LOCAL_X',rings|u|groups['D'],56)
    require(len(plans)==17,'plan size')
    return plans

def pairs():
    return [
    ('CORE','TPLUS','增加时间背景扩展 TX10'),
    ('CORE','SPLUS','增加社会经济质量 SX4'),
    ('SPLUS','CORE_TS','已有 SX 时增加 TX'),
    ('TPLUS','CORE_TS','已有 TX 时增加 SX'),
    ('DROP_U','CORE','加入四项空间分配差异 U'),
    ('AREA_NO_U','DROP_U','无 U 时将面积分配切换为三情景均值'),
    ('DROP_J','CORE','加入邻环趋势与异常'),
    ('DROP_RING','DROP_J','只增加两环当期值'),
    ('DROP_RING','CORE','加入全部邻环数值'),
    ('DROP_NEAR','CORE','加入近环数值'),
    ('DROP_FAR','CORE','加入远环数值'),
    ('DROP_D7','CORE','直接输入本格 7 日趋势'),
    ('DROP_HALF','CORE','直接输入本格半日周期项'),
    ('DROP_WEEK','CORE','直接输入本格周周期项'),
    ('DROP_ERR','CORE','直接输入本格异常残差'),
    ('LOCAL_X','LOCAL_D','不含邻环数值和 U 时加入全部本格时间派生量')]

def check(plans):
    for a,b,q in pairs():
        left,right=plans[a],plans[b]
        def active(plan):
            return {x for cols in plan['channels'].values() for x in cols}-set(plan['zero_fast'])
        x,y=active(left),active(right)
        if left['allocation']!=right['allocation']:
            require(x==y and a=='AREA_NO_U' and b=='DROP_U',q)
        else:
            require(x<y,q)
    return plans

def mask_batch(x,axis,spec):
    """Use once on a Torch batch after scaling, before all learned layers."""
    import torch
    if not -x.ndim<=axis<x.ndim or x.shape[axis]!=len(spec['channels']['fast']):
        raise ValueError('fast channel axis or width')
    ids=spec['zero_fast_indices']
    if not ids:
        return x
    return x.index_fill(axis,torch.tensor(ids,device=x.device,dtype=torch.long),0.)

def audit(root,plans):
    root=Path(root).resolve()
    out=root/'outputs'/'study_v1'
    lock=json.loads((out/'first_batch.json').read_text(encoding='utf-8-sig'))
    ref=json.loads((HERE/'reference.json').read_text(encoding='utf-8-sig'))
    for k,v in ref.items():
        require(lock[k]==v,'first_batch mismatch '+k)
    with (root/'TRAE_HANDOFF'/'channels.csv').open(encoding='utf-8-sig',newline='') as f:
        require(list(csv.DictReader(f))==load('channels.csv'),'channels.csv differs')
    for name in FIRST:
        p=(out/lock['runs'][name]).resolve()
        require(p.is_relative_to(out), 'outside output root')
        cfg=json.loads((p/'config.json').read_text(encoding='utf-8-sig'))
        require(cfg['seed']==2025 and cfg['experiment']==name,name)
        for k in ['channels','allocation']:
            require(cfg[k]==plans[name][k],name+' '+k)
        for k in ('data_signature','target_signature','split_signature'):
            require(cfg[k]==ref[k],name+' '+k)
    print('Matched original data, split, targets, seed, allocation and channel order.')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path)
    ap.add_argument('--export',type=Path)
    args=ap.parse_args()
    plans=check(make())
    if args.root:
        audit(args.root,plans)
    if args.export:
        args.export.parent.mkdir(parents=True,exist_ok=True)
        with args.export.open('x',encoding='utf-8') as f:
            json.dump(dict(models=plans,pairs=pairs()),f,indent=2,ensure_ascii=False)
    for k,p in plans.items():
        print(p['phase'],k,p['allocation'],p['active'],'/',p['total'])
    print(len(pairs()),'paired contrasts')
