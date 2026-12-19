"""Fidelity checks use only the generated batch and the rows it learned from."""
from generate import CACHE, stem, EPOCHS
from prepare import DATA, ROOT, NUM, sha, row_hash
import numpy as np
import pandas as pd
import json
from scipy.stats import ks_2samp, wasserstein_distance

def batch(ds,b,s,g,real):
    name=stem(ds,b,s,g)
    path=CACHE/f'{name}.csv'
    info=json.loads((CACHE/f'{name}.json').read_text())
    expected=dict(dataset=ds,budget=b,seed=s,method=g,n_real=len(real),n_syn=round(len(real)/9),
                  real_ids=row_hash(real),train_sha=sha(DATA/f'{ds}_train.csv'),sample_sha=sha(path),
                  code=sha(ROOT/'generate.py'),prep=sha(ROOT/'prepare.py'),
                  epochs=0 if g=='copula' else EPOCHS)
    if not all(info.get(k)==v for k,v in expected.items()):
        raise ValueError(f'Provenance mismatch: {name}')
    fake=pd.read_csv(path,dtype={c:str for c in real if c not in NUM[ds]},keep_default_na=False)
    assert list(fake)==list(real) and len(fake)==expected['n_syn']
    assert set(fake.target)<=set(real.target)
    return fake,info

def tv(a,b):
    return float(a.value_counts(normalize=True).sub(b.value_counts(normalize=True),fill_value=0).abs().sum()/2)

def assess(ds,real,fake):
    num=NUM[ds]
    cat=[c for c in real if c not in num and c!='target']
    rows=[]
    for c in num:
        a,b=real[c],fake[c]
        rows.append(dict(feature=c,measure='ks',error=float(ks_2samp(a,b,method='asymp').statistic),
                         wasserstein_raw=float(wasserstein_distance(a,b))))
    for c in cat:
        rows.append(dict(feature=c,measure='tv',error=tv(real[c],fake[c])))
    pairs=[]
    corrs=[df[num].corr(method='spearman') for df in (real,fake)]
    for i,c in enumerate(num):
        for d in num[:i]:
            a,b=[float(matrix.loc[c,d]) for matrix in corrs]
            pairs.append(dict(left=c,right=d,real_rho=a,synthetic_rho=b,gap=abs(a-b)))
    k=float(np.mean([r['error'] for r in rows if r['measure']=='ks']))
    v=float(np.mean([r['error'] for r in rows if r['measure']=='tv']))
    gaps=np.array([p['gap'] for p in pairs])
    rate=lambda x:float(x.target.astype(int).mean())
    stats=dict(ks=k,tv=v,corr_gap=float(np.nanmean(gaps)),undefined_pairs=int(np.isnan(gaps).sum()),
               real_rate=rate(real),syn_rate=rate(fake),rate_gap=abs(rate(real)-rate(fake)),
               constant_features=int((fake.drop(columns='target').nunique()==1).sum()))
    return stats,rows,pairs
