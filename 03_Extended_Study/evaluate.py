"""Paired classifier fits on real or augmented data. No model selection."""
from generate import CACHE, stem
from prepare import DATA, DATASETS, SEEDS, BUDGETS, GENERATORS, ROOT, NUM, OUT, row_hash, sha, read_split, subset
from quality import batch, assess
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, precision_recall_curve, auc, average_precision_score,
                             f1_score, balanced_accuracy_score, confusion_matrix)
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import argparse, itertools, json, time, warnings, platform
from importlib.metadata import version

MODELS=('LR','RF','XGB')
METHODS=('real',)+GENERATORS
KEY=['dataset','budget','seed','method']
WORK=ROOT/'scored'

def pipeline(ds,cols,model,s):
    num=NUM[ds]
    cat=[c for c in cols if c not in num and c!='target']
    pre=ColumnTransformer([('n',StandardScaler() if model=='LR' else 'passthrough',num),
                           ('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)])
    if model=='LR':
        clf=LogisticRegression(solver='lbfgs',max_iter=2000,C=.1,random_state=s)
    elif model=='RF':
        clf=RandomForestClassifier(n_estimators=200,max_features='sqrt',bootstrap=True,
                                  max_depth=24,min_samples_leaf=5,n_jobs=1,random_state=s)
    elif model=='XGB':
        from xgboost import XGBClassifier
        clf=XGBClassifier(n_estimators=200,subsample=.8,colsample_bytree=.8,min_child_weight=1,
            reg_lambda=1.,objective='binary:logistic',eval_metric='logloss',tree_method='hist',
            n_jobs=1,random_state=s,verbosity=0,max_depth=6,learning_rate=.05)
    else:
        raise ValueError(model)
    return make_pipeline(pre,clf)

def metrics(y,p):
    y=np.asarray(y,dtype=int)
    assert np.isfinite(p).all() and np.min(p)>=0 and np.max(p)<=1
    pred=p>=.5
    prec,rec,_=precision_recall_curve(y,p)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(roc_auc=float(roc_auc_score(y,p)),pr_auc=float(auc(rec,prec)),
                ap=float(average_precision_score(y,p)),f1=float(f1_score(y,pred,zero_division=0)),
                balanced_accuracy=float(balanced_accuracy_score(y,pred)),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def unseen(tr,te):
    idx=lambda df:pd.MultiIndex.from_frame(df.drop(columns='target'))
    return ~idx(te).isin(idx(tr))

def score(job):
    ds,b,s,g=job
    ident=stem(*job)
    real=subset(ds,b,s)
    tr=read_split(ds,'train')
    test=read_split(ds,'test')
    assert real.index.is_unique and real.index.isin(tr.index).all()
    assert not test.index.isin(tr.index).any()
    assert 'row_id' not in real
    mask=unseen(tr,test)
    base=dict(dataset=ds,budget=b,seed=s,method=g)
    records=dict(runs=[],quality=[],feature_quality=[],pair_quality=[],generation=[])
    if g=='real':
        frame=real
    else:
        fake,provenance=batch(ds,b,s,g,real)
        summary,features,pairs=assess(ds,real,fake)
        records['quality'].append({**base,**summary})
        records['feature_quality']=[{**base,**f} for f in features]
        records['pair_quality']=[{**base,**f} for f in pairs]
        records['generation'].append(provenance)
        frame=pd.concat([real,fake],ignore_index=True).sample(frac=1,random_state=s)
    X=frame.drop(columns='target')
    y=frame.target.to_numpy(dtype=int)
    xt=test.drop(columns='target')
    yt=test.target.to_numpy(dtype=int)
    predictions={}
    for model in MODELS:
        estimator=pipeline(ds,X.columns,model,s)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            estimator.fit(X,y)
        assert list(estimator.classes_)==[0,1]
        p=estimator.predict_proba(xt)[:,1]
        predictions[model]=p
        records['runs'].append(dict(**base,model=model,n_real=len(real),n_syn=len(frame)-len(real),
            n_test=len(yt),repeat_features=int((~mask).sum()),real_ids=row_hash(real),
            test_ids=row_hash(test),warnings='|'.join(sorted({w.category.__name__ for w in caught})),
            roc_unseen=float(roc_auc_score(yt[mask],p[mask])),**metrics(yt,p)))
    np.savez_compressed(WORK/(ident+'.npz'),row_id=test.index.to_numpy(),truth=yt,**predictions)
    (WORK/(ident+'.json')).write_text(json.dumps(records))
    return ident

def audit():
    part=pd.read_csv(OUT/'partitions.csv')
    rows=[]
    for ds in DATASETS:
        for record in part[part.dataset==ds].itertuples():
            assert sha(DATA/f'{ds}_{record.partition}.csv')==record.sha256
        tr,va,te=[read_split(ds,p) for p in ('train','validation','test')]
        ids=np.concatenate([f.index.to_numpy() for f in (tr,va,te)])
        assert np.array_equal(np.sort(ids),np.arange(len(ids)))
        for b,s in itertools.product(BUDGETS,SEEDS):
            r=subset(ds,b,s)
            assert len(r)==round(len(tr)*b/100)
            assert r.index.is_unique and r.index.isin(tr.index).all()
            assert r.equals(tr.loc[r.index])
            rows.append(dict(dataset=ds,budget=b,seed=s,n_real=len(r),real_ids=row_hash(r),
                             n_test=len(te),test_ids=row_hash(te),test_overlap=len(r.index.intersection(te.index)),
                             val_overlap=len(r.index.intersection(va.index)),positive_rate=r.target.astype(int).mean()))
        print('AUDIT',ds,'source overlap 0, matching test features',int((~unseen(tr,te)).sum()),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'audit.csv',index=False)

def merge(jobs):
    bundle={}
    for job in jobs:
        r=json.loads((WORK/(stem(*job)+'.json')).read_text())
        for name,rows in r.items():
            bundle.setdefault(name,[]).extend(rows)
    for name,rows in bundle.items():
        df=pd.DataFrame(rows)
        if name in ('runs','quality','generation'):
            assert len(df)==(540 if name=='runs' else 135)
        df.to_csv(OUT/(name+'.csv'),index=False)
    print('SCORES COMPLETE',flush=True)

def main(workers,check,follow=False):
    audit()
    if check:
        return
    jobs=list(itertools.product(DATASETS,BUDGETS,SEEDS,METHODS))
    if not follow and not all((CACHE/(stem(*j)+'.json')).exists() for j in jobs if j[3]!='real'):
        raise RuntimeError('Complete the 135 generation jobs first.')
    WORK.mkdir(exist_ok=True)
    manifest={'python':platform.python_version(),'platform':platform.system()+' '+platform.machine(),
              'versions':{p:version(p) for p in ('pandas','numpy','scipy','scikit-learn','sdv','ctgan','torch','xgboost','xlrd')},
              'hashes':{f:sha(ROOT/f) for f in ('prepare.py','generate.py','quality.py','evaluate.py','protocol.md')}}
    (OUT/'environment.json').write_text(json.dumps(manifest,indent=2))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending=list(jobs)
        active={}
        done=0
        last=time.monotonic()
        while pending or active:
            for j in pending.copy():
                if len(active)>=2*workers:
                    break
                meta=CACHE/(stem(*j)+'.json')
                if j[3]=='real' or (meta.exists() and time.time()-meta.stat().st_mtime>1):
                    pending.remove(j)
                    active[pool.submit(score,j)]=j
            for f in list(active):
                if f.done():
                    active.pop(f)
                    done+=1
                    print('Scored',3*done,'of 540',f.result(),flush=True)
                    last=time.monotonic()
            if time.monotonic()-last>7200:
                raise TimeoutError('No new results for two hours. Check the generation log.')
            if pending or active:
                time.sleep(.25 if active else 3)
    merge(jobs)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--audit-only',action='store_true')
    p.add_argument('--follow',action='store_true',help='Score batches as generation finishes')
    a=p.parse_args()
    main(a.workers,a.audit_only,a.follow)
