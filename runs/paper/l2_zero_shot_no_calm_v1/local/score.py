"""Local point estimates. Usage: python local/score.py letter_logits.npy"""
import csv, sys, json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'reader'))
from prompts import ORDERS, OPTIONS

def remap(x):
    if x.shape!=(1306,24,4) or not np.isfinite(x).all():
        raise ValueError('Expected 1306 x 24 x 4 finite log scores ordered by row, permutation and letter.')
    # Average after mapping letters back to semantic options. A constant
    # letter-specific offset then contributes the same value to every option.
    return np.take_along_axis(x.astype(float),np.argsort(ORDERS,axis=1)[None,:,:],axis=2).mean(1)

def auc(pos,neg):
    return float(roc_auc_score(np.r_[np.ones(len(pos)),np.zeros(len(neg))], np.r_[pos,neg]))

def metrics(scores, records, generator, seed=20261224, n=2000, k=20):
    if n%2: raise ValueError('Use even n for the two controls')
    arms=['happy','afraid','desperation','unsteered','rand_dense']
    rows=[r for r in records if r['generator']==generator]
    pids=sorted(set(r['prompt'] for r in rows))
    assert len(pids)==27
    pool=[np.array([int(r['index']) for r in rows if r['condition']==a and r['prompt']==p]) for a in arms for p in pids]
    lengths=np.array(list(map(len,pool)))
    assert lengths.min()>=1
    starts=lengths.cumsum()-lengths
    lookup=np.concatenate(pool)
    rng=np.random.default_rng(seed)
    slots=rng.random((n,len(pids))).argpartition(k-1,axis=1)[:,:k]
    def draws(a):
        cell=slots+len(pids)*a
        return lookup[starts[cell]+(rng.random(cell.shape)*lengths[cell]).astype(int)]
    # Option order is positive, negative, none, unsure.
    d=np.logaddexp(scores[:,0],scores[:,1])-np.logaddexp(scores[:,2],scores[:,3])
    v=scores[:,0]-scores[:,1]
    idx=[draws(a) for a in range(5)]
    e_idx=draws(rng.integers(0,3,size=slots.shape))
    e=d[e_idx].mean(1)
    u,r=[d[h].mean(1) for h in idx[3:]]
    # Equal weights for the two control populations, integrated over both samples.
    bu,br=auc(e,u),auc(e,r)
    h,a,t=[v[h].mean(1) for h in idx[:3]]
    # Average within each single-direction group. "Not sure" is retained.
    def choices(x):
        winners=x==x.max(axis=1,keepdims=True)
        return (winners/winners.sum(1,keepdims=True)).mean(0)
    conf=np.array([choices(scores[h].mean(1)) for h in idx])
    return {'k':k,'groups_per_arm':n,'distinct_prompts':len(pids),
            'detection_auc_mixed':(bu+br)/2,'detection_auc_unsteered':bu,'detection_auc_random':br,
            'control_auc_random_vs_unsteered':auc(r,u),
            'valence_auc':(auc(h,a)+auc(h,t))/2,'happy_vs_afraid_auc':auc(h,a),'happy_vs_desperation_auc':auc(h,t),
            'three_class_balanced_accuracy':float((conf[0,0]+(conf[1,1]+conf[2,1])/2+conf[3,2])/3),
            'response_shares':{a:dict(zip(OPTIONS,cf.tolist())) for a,cf in zip(arms,conf)}}

if __name__=='__main__':
    scores=remap(np.load(sys.argv[1],allow_pickle=False))
    with (root/'local/key.csv').open() as f: records=list(csv.DictReader(f))
    assert len(records)==1641 and set(int(r['index']) for r in records)==set(range(len(scores)))
    print(json.dumps({g:metrics(scores,records,g) for g in ('Llama','Qwen')},indent=2))
