#!/usr/bin/env python3
"""EXP-23 - development variants of the per-atom network, scored on VALIDATION signals only.

The per-atom network was developed on the validation split of the benchmark namespace
(9780000000); the test split is never read here. Three networks trained on the extreme mixture
differ only in the deconvolution operator and the occurrence initialization:
  plain     W_eps = conj(H)/(|H|^2 + eps)                      (retained)
  unitgain  W_eps rescaled to unit gain at the pulse onset
  snr       unit gain plus a signal-to-noise-scaled occurrence initialization
Each is scored on the exported network parameters (no refit): threshold-free detection AP per
regime (greedy matching within +/-5 samples, minimum peak distance 1) and F1 at the threshold that
maximizes nominal-validation F1.

usage: exp23_development_variants.py --output metrics.json LABEL=PARAMS.json [LABEL=PARAMS.json ...]
"""
import json, sys, numpy as np, multiprocessing as mp
from pathlib import Path
def _find_repo_root():
    """The nearest ancestor holding code/sdo_unroll: the paper folder or the repository root."""
    p = Path(__file__).resolve()
    while p != p.parent:
        if (p / "code" / "sdo_unroll").is_dir():
            return p
        p = p.parent
    raise RuntimeError("could not locate the root containing code/sdo_unroll")


ROOT=str(_find_repo_root() / 'code')
sys.path.insert(0, ROOT)
from sdo_unroll.inference import infer_numpy, find_events
from sdo_unroll.metrics import match_events
V4=ROOT+'/results/controlled_benchmark_v4/confirmation_seed_9780000000/inputs/'
REG=['nominal','noise','shape_mismatch','pile_up']
def load(reg, split='validation'):
    d=np.load(V4+f'synthetic_{split}_{reg}.npz')
    return [(d['signal'][i].astype(np.float64), d['truth_positions'][i][:d['truth_count'][i]]) for i in range(len(d['signal']))]
def _infer(a):
    P,y=a; return infer_numpy(y,P)['code']
def ap_and_curve(truths, codes, tol=5, md=1):
    dets=[]; ntrue=sum(len(t) for t in truths)
    for i,(t,c) in enumerate(zip(truths,codes)):
        p,h=find_events(c,np.nextafter(0,-1),minimum_distance=md)
        dets += [(hh,i,pp) for pp,hh in zip(p,h)]
    dets.sort(key=lambda z:-z[0]); used=[set() for _ in truths]; tps=[]
    for h,i,p in dets:
        d=np.abs(truths[i]-p); cand=[j for j in np.argsort(d) if d[j]<=tol and j not in used[i]]
        if cand: used[i].add(cand[0]); tps.append(1)
        else: tps.append(0)
    tps=np.array(tps); 
    if not len(tps): return 0.0
    ctp=np.cumsum(tps); prec=ctp/np.arange(1,len(tps)+1); mprec=np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(mprec[tps==1])/max(ntrue,1))
def f1_at(truths,codes,thr,tol=5,md=1):
    tp=fp=fn=0
    for t,c in zip(truths,codes):
        p,_=find_events(c,thr,minimum_distance=md); pairs,mi,fa=match_events(t,p,tol); tp+=len(pairs); fn+=mi.size; fp+=fa.size
    P=tp/max(tp+fp,1); R=tp/max(tp+fn,1); return 2*P*R/max(P+R,1e-12),P,R
def evaluate(P, pool, label=''):
    out={}
    codes={}
    for reg in REG:
        data=load(reg); codes[reg]=pool.map(_infer,[(P,y) for y,_ in data]); out[reg]={'AP':ap_and_curve([t for _,t in data],codes[reg])}
    # threshold: max F1 on nominal validation over peak-height quantiles
    data=load('nominal'); tr=[t for _,t in data]
    hs=np.concatenate([find_events(c,np.nextafter(0,-1),minimum_distance=1)[1] for c in codes['nominal']]+[np.array([0.0])])
    cands=np.unique(np.quantile(hs[hs>0],np.linspace(0,1,97)))
    best=max(cands,key=lambda th:(round(f1_at(tr,codes['nominal'],th)[0],12),-th))
    for reg in REG:
        f,p,r=f1_at([t for _,t in load(reg)],codes[reg],best); out[reg].update(F1=f,P=p,R=r)
    line=' | '.join(f"{reg[:5]} AP {out[reg]['AP']:.3f} F1 {out[reg]['F1']:.3f}" for reg in REG)
    print(f'{label:34s} {line}',flush=True)
    return out
if __name__=='__main__':
    import argparse, time
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    ap.add_argument('models', nargs='+', help='LABEL=PARAMS.json')
    a=ap.parse_args(); t0=time.time()
    out={'experiment':'EXP-23','split':'validation (benchmark namespace 9780000000); test never read',
         'ap_definition':'greedy descending-score matching within +/-5 samples; minimum peak distance 1',
         'threshold':'maximum nominal-validation F1 over 97 peak-height quantiles','models':{}}
    with mp.Pool(8) as pool:
        for item in a.models:
            label, path = item.split('=', 1)
            P=json.load(open(path)); r=evaluate(P,pool,label=label)
            out['models'][label]={'parameters':path,'options':{k:P.get(k) for k in ('preconditioner','wiener_gain','occurrence_score','shape_mode')},'validation':r}
    out['wallclock_seconds']=time.time()-t0
    open(a.output,'w').write(json.dumps(out,indent=2)); print('WROTE',a.output)
