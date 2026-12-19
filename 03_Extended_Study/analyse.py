"""Paired five-seed summaries and batch-level fidelity analysis."""
from pathlib import Path
import itertools, json
import numpy as np
import pandas as pd
from scipy.stats import t, spearmanr
from prepare import DATASETS, SEEDS, BUDGETS, GENERATORS, OUT
MODELS=('LR','RF','XGB')
METRICS=('roc_auc','pr_auc','f1','balanced_accuracy','ap','roc_unseen')
MATCH=['dataset','budget','model','seed']
PAIR=['dataset','budget','model','method']
BATCH=['dataset','budget','seed','method']
QUALITY=['ks','tv','corr_gap','rate_gap']

def holm(p):
    p=np.asarray(p,dtype=float)
    order=np.argsort(p)
    out=np.ones(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return out

def stats(frame,keys,metrics):
    grouped=frame.groupby(keys)
    summaries=[]
    for metric in metrics:
        r=grouped[metric].agg(['count','mean','std']).reset_index()
        assert (r['count']==5).all(),metric
        r['metric']=metric
        se=r['std']/np.sqrt(5)
        half=t.ppf(.975,4)*se
        r['lo']=r['mean']-half
        r['hi']=r['mean']+half
        summaries.append(r)
    return pd.concat(summaries,ignore_index=True)

def validate(r,q):
    exp=set(itertools.product(DATASETS,BUDGETS,MODELS,('real',)+GENERATORS,SEEDS))
    assert len(r)==540 and set(map(tuple,r[PAIR+['seed']].values))==exp
    assert len(q)==135 and set(map(tuple,q[BATCH].values))==set(itertools.product(DATASETS,BUDGETS,SEEDS,GENERATORS))
    assert r[list(METRICS)].map(lambda z:0<=z<=1).all().all()
    assert r.groupby(MATCH)['n_real'].nunique().eq(1).all()
    assert (r.n_syn==np.where(r.method=='real',0,(r.n_real/9).round())).all()
    if 'real_ids' in r:
        assert r.groupby(['dataset','budget','seed']).real_ids.nunique().eq(1).all()
        assert r.groupby('dataset').test_ids.nunique().eq(1).all()
    if 'tp' in r:
        assert (r.tp+r.tn+r.fp+r.fn==r.n_test).all()
        assert np.allclose(r.f1,2*r.tp/(2*r.tp+r.fp+r.fn))
        assert np.allclose(r.balanced_accuracy,.5*(r.tp/(r.tp+r.fn)+r.tn/(r.tn+r.fp)))
    assert np.isfinite(q[QUALITY].values).all()

def paired(r):
    real=r[r.method=='real'][MATCH+list(METRICS)]
    other=r[r.method!='real'][PAIR+['seed']+list(METRICS)]
    joined=other.merge(real,on=MATCH,how='left',suffixes=('','_real'),validate='many_to_one')
    assert len(joined)==405 and not joined.isna().any().any()
    d=joined[PAIR+['seed']].copy()
    for m in METRICS:
        d[m]=joined[m]-joined[m+'_real']
    ci=stats(d,PAIR,METRICS)
    ci['direction']=np.select([ci.lo>0,ci.hi<0],['higher','lower'],default='uncertain')
    se=ci['std']/np.sqrt(5)
    ci['p']=2*t.sf((ci['mean']/se.replace(0,np.nan)).abs(),4)
    ci['p_holm']=ci.groupby('metric').p.transform(lambda v:holm(v.fillna(1)))
    ci.loc[ci.p.isna(),'p_holm']=np.nan
    return d,ci

def relations(q,d):
    point=d.groupby(BATCH,as_index=False)[list(METRICS)].mean().merge(q,on=BATCH,validate='one_to_one')
    assert len(point)==135
    rel=[]
    for ds,h in point.groupby('dataset'):
        for m in QUALITY:
            a=h[m]
            b=h.roc_auc
            sub=h.groupby(['method','budget'])
            x=a-sub[m].transform('mean')
            y=b-sub.roc_auc.transform('mean')
            rel.append(dict(dataset=ds,error=m,n=len(h),spearman=spearmanr(a,b).statistic,
                            centered_spearman=spearmanr(x,y).statistic))
    return point,pd.DataFrame(rel)

def main(folder=OUT):
    r=pd.read_csv(folder/'runs.csv')
    q=pd.read_csv(folder/'quality.csv')
    validate(r,q)
    d,ci=paired(r)
    point,rel=relations(q,d)
    tables={'summary':stats(r,PAIR,METRICS),'changes':d,'paired':ci,
            'quality_summary':stats(q,['dataset','budget','method'],QUALITY),
            'quality_vs_gain':point,'associations':rel}
    for name,frame in tables.items():
        frame.to_csv(folder/(name+'.csv'),index=False)
    print(ci.groupby(['metric','direction']).size().unstack(fill_value=0).to_string())
    print('Holm below .05 by endpoint')
    print(ci.loc[ci.p_holm<.05].groupby(['metric','direction']).size().to_string())
    print('Max unseen sensitivity',float((d.roc_unseen-d.roc_auc).abs().max()))
    print('Mean paired changes, equal weight to all matched conditions')
    print(d.groupby(['dataset','method'])[list(METRICS[:4])].mean().round(6).to_string())
    print('Warnings:',r.warnings.dropna().value_counts().to_dict() if 'warnings' in r else 'see full audit')
    print('Undefined correlation pairs:',int(q.undefined_pairs.sum()))
if __name__=='__main__':
    main()
