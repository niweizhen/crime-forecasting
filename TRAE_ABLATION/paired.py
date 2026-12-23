"""Paired circular moving-block bootstrap on 544 common test origins."""
import argparse
import csv
import json
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
try:
    from .plan import require, make, check, pairs
except ImportError:
    from plan import require, make, check, pairs

def read(file):
    with Path(file).open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    dates=[datetime.fromisoformat(r['target_interval_start']) for r in rows]
    require(len(rows)==544,'expected 544 origins')
    for i,d in enumerate(dates):
        require(d.replace(tzinfo=None)==datetime(2023,4,3,12)+timedelta(hours=12*i),'dates or sorting')
    data=np.array([[float(r[c]) for c in ('nll_sum','weight_sum')] for r in rows])
    require(np.isfinite(data).all() and (data[:,1]>0).all(),'invalid sums')
    return [r['target_interval_start'] for r in rows],data

def evaluate(files,phase='all',block=28):
    specs=check(make())
    needed={k for k,p in specs.items() if p['phase']!='B' or phase=='all'}
    require(needed<=set(files),'missing '+str(needed-set(files)))
    require(len({Path(files[k]).resolve() for k in needed})==len(needed),'reused file path')
    ref,w=read(files['CORE'])
    require(1<=block<=len(w),'block size')
    starts=np.random.default_rng(20251222).integers(0,len(w),size=(2000,(len(w)+block-1)//block))
    indices=((starts[:,:,None]+np.arange(block))%len(w)).reshape(2000,-1)[:,:len(w)]
    losses={}
    for k in sorted(needed):
        dates,z=read(files[k])
        require(ref==dates and np.allclose(w[:,1],z[:,1],atol=1e-8,rtol=1e-9),k+' mismatched dates or weights')
        totals=z.sum(axis=0)
        boot=z[indices].sum(axis=1)
        losses[k]=np.r_[totals[0]/totals[1],boot[:,0]/boot[:,1]]
    result=[]
    def item(label,a,b,g):
        lo,hi=np.quantile(g[1:],[.025,.975])
        result.append(dict(factor=label,without=a,with_factor=b,block_origins=block,
                           gain=float(g[0]),low95=float(lo),high95=float(hi)))
    for a,b,label in pairs():
        if {a,b}<=needed:
            item(label,a,b,losses[a]-losses[b])
    item('T 与 S 的联合增益超出单项之和','interaction','interaction',
         losses['TPLUS']+losses['SPLUS']-losses['CORE']-losses['CORE_TS'])
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mapping',type=Path,help='JSON mapping experiment ID to loss_by_origin.csv relative to this JSON')
    ap.add_argument('output',type=Path)
    ap.add_argument('--phase',choices=['A','all'],default='all')
    ap.add_argument('--block',type=int,choices=[14,28,56],default=28)
    args=ap.parse_args()
    files=json.loads(args.mapping.read_text(encoding='utf-8-sig'))
    results=evaluate({k:args.mapping.parent/v for k,v in files.items()},args.phase,args.block)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print('Wrote',len(results),'rows:',args.output)
