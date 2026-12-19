"""Independent score checks and paired test-case ROC sensitivity on fixed fits."""
import itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from prepare import DATASETS, SEEDS, BUDGETS, GENERATORS, ROOT, OUT, read_split, subset, sha
from generate import stem
from evaluate import MODELS, METHODS, WORK, metrics, unseen
from analyse import METRICS, validate, paired, PAIR
from quality import batch

def structural(y,p):
    """DeLong positive and negative placements. Count tied ranks as 1/2."""
    pos,neg=p[y==1],p[y==0]
    def mid(x,ref):
        a=np.sort(ref)
        return (np.searchsorted(a,x,'left')+np.searchsorted(a,x,'right'))/(2*len(a))
    return mid(pos,neg),1-mid(neg,pos)

def contrast(pairs):
    a,b=(np.mean(v,axis=0) for v in zip(*pairs))
    assert np.isclose(a.mean(),b.mean())
    se=np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b))
    m=a.mean()
    half=norm.ppf(.975)*se
    return dict(mean=m,se=se,lo=m-half,hi=m+half)

def main():
    runs=pd.read_csv(OUT/'runs.csv')
    q=pd.read_csv(OUT/'quality.csv')
    validate(runs,q)
    d,ci=paired(runs)
    assert len(ci)==486
    ref=runs.set_index(PAIR+['seed'])
    saved=pd.read_csv(OUT/'paired.csv')
    pd.testing.assert_frame_equal(ci,saved,check_exact=False,atol=1e-10)
    env=json.loads((OUT/'environment.json').read_text())
    for name,value in env['hashes'].items():
        assert value==sha(ROOT/name),name
    results=[]
    nchecked=0
    for ds in DATASETS:
        tr,te=read_split(ds,'train'),read_split(ds,'test')
        mask=unseen(tr,te)
        y=te.target.to_numpy(dtype=int)
        for b in BUDGETS:
            differences={(g,m):[] for g in GENERATORS for m in MODELS}
            for s in SEEDS:
                real=subset(ds,b,s)
                for g in METHODS:
                    if g!='real':
                        batch(ds,b,s,g,real)
                    with np.load(WORK/(stem(ds,b,s,g)+'.npz'),allow_pickle=False) as data:
                        assert np.array_equal(data['truth'],y)
                        assert np.array_equal(data['row_id'],te.index)
                        if g=='real':
                            base={}
                        for m in MODELS:
                            p=data[m]
                            r=ref.loc[(ds,b,m,g,s)]
                            for k,v in metrics(y,p).items():
                                assert np.isclose(r[k],v,atol=1e-12,rtol=0)
                            a,c=structural(y,p)
                            assert np.isclose(np.mean(a),r.roc_auc)
                            assert np.isclose(np.mean(structural(y[mask],p[mask])[0]),r.roc_unseen)
                            if g=='real':
                                base[m]=(a,c)
                            else:
                                differences[g,m].append((a-base[m][0],c-base[m][1]))
                            nchecked+=1
            for (g,m),v in differences.items():
                results.append(dict(dataset=ds,budget=b,model=m,method=g,**contrast(v)))
    cases=pd.DataFrame(results)
    check=cases.merge(ci[ci.metric=='roc_auc'],on=PAIR,validate='one_to_one')
    assert len(check)==81 and np.allclose(check.mean_x,check.mean_y,atol=1e-12)
    cases.to_csv(OUT/'test_case_intervals.csv',index=False)
    report={'scores_checked':nchecked,'batches_checked':len(q),'case_intervals':len(cases),
            'case_higher':int((cases.lo>0).sum()),'case_lower':int((cases.hi<0).sum()),
            'case_uncertain':int(((cases.lo<=0)&(cases.hi>=0)).sum()),
            'warnings':int(runs.warnings.notna().sum()),'status':'passed'}
    assert nchecked==540
    (OUT/'verification.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':
    main()
