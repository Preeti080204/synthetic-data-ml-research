"""Fast checks with small constructed fixtures. No generation or holdout scoring."""
import itertools
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from analyse import stats, holm, paired, METRICS
from quality import tv, assess
from verify import structural, contrast
from evaluate import metrics, unseen, pipeline
from prepare import DATASETS, SEEDS, BUDGETS, NUM, partitions, read_split, subset, DATA

def test_perfect():
    r=metrics([0,1,1,0],np.array([.1,.9,.8,.2]))
    assert all(r[k]==1 for k in METRICS[:5])

def test_pr_area():
    r=metrics([1,0,1],np.array([.9,.8,.7]))
    assert r['pr_auc']==pytest.approx(19/24)
    assert r['ap']==pytest.approx(5/6)

def test_threshold():
    assert metrics([0,1],np.array([.4,.5]))['tp']==1

def test_placements_ties():
    y=np.array([0,1,0,1,0,1])
    p=np.array([.2,.2,.4,.5,.5,.9])
    a,b=structural(y,p)
    assert a.mean()==pytest.approx(roc_auc_score(y,p))
    assert b.mean()==pytest.approx(a.mean())
    assert contrast([(a-a,b-b)]*5)['hi']==0

def test_holm():
    assert np.allclose(holm([.03,.01,.25,.04]),[.09,.04,.25,.09])

def test_label_does_not_affect_overlap():
    x=pd.DataFrame({'a':[1,1,2],'target':['0','1','1']})
    assert list(unseen(x.iloc[:1],x.iloc[1:]))==[False,True]

def test_absolute_tv():
    assert tv(pd.Series(['a','a','b','b']),pd.Series(['a','c']))==.5

def test_fidelity_identity():
    x=pd.DataFrame({c:[1,3,7,9] for c in NUM['bank']})
    x['job']=['a','a','b','c']
    x['target']=['0','1','1','0']
    q,_,pairs=assess('bank',x,x.copy())
    assert len(pairs)==15 and all(q[k]==0 for k in ['ks','tv','corr_gap','rate_gap'])

def test_matching():
    rows=[]
    for s in SEEDS:
        for ds,b,g,m in itertools.product(DATASETS,BUDGETS,['real','ctgan','copula','tvae'],['LR','RF','XGB']):
            v=(.2 if ds=='bank' else .5)+b/1000+s/50000+(.025 if g!='real' else 0)
            rows.append(dict(dataset=ds,budget=b,method=g,seed=s,model=m,**{m:v for m in METRICS}))
    r=pd.DataFrame(rows).sample(frac=1,random_state=1)
    d,ci=paired(r)
    assert len(d)==405 and np.allclose(d.roc_auc,.025) and ci.direction.eq('higher').all()

def test_missing_seed_fails():
    with pytest.raises(AssertionError):
        stats(pd.DataFrame({'a':[1]*4,'x':[1]*4}),['a'],['x'])

def test_zero_variance():
    r=stats(pd.DataFrame({'a':[1]*5,'x':[.5]*5}),['a'],['x'])
    assert r.lo.iloc[0]==r.hi.iloc[0]==.5

@pytest.mark.parametrize('ds',DATASETS)
def test_partitions(ds):
    if not (DATA/f'{ds}_train.csv').exists():
        pytest.skip('prepare.py must be run first')
    tr,va,te=[read_split(ds,k) for k in ('train','validation','test')]
    assert not set(tr.index)&set(te.index) and not set(tr.index)&set(va.index)
    assert not set(te.index)&set(va.index)
    assert not {'row_id','duration','ID','source_file','source_line','source_row_id'}&set(tr)
    for b in BUDGETS:
        r=subset(ds,b,42)
        assert r.equals(tr.loc[r.index]) and r.equals(subset(ds,b,42))
        assert len(r)==round(len(tr)*b/100)
        assert abs(r.target.astype(int).mean()-tr.target.astype(int).mean())<=1/len(r)
        assert abs(round(len(r)/9)/(len(r)+round(len(r)/9))-.1)<.0001

@pytest.mark.parametrize('model',['LR','RF','XGB'])
def test_classifier(model):
    if model=='XGB':
        pytest.importorskip('xgboost')
    rng=np.random.default_rng(42)
    x=pd.DataFrame({c:rng.normal(size=100) for c in NUM['bank']})
    x['job']=['a','b']*50
    clf=pipeline('bank',x.columns,model,42)
    clf.fit(x,np.array([0,1]*50))
    assert clf.predict_proba(x.iloc[:3].assign(job='absent')).shape==(3,2)
