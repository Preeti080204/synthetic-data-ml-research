"""Fit only on real budget rows. This step never opens validation or test files."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse, itertools, json, random, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from prepare import DATASETS, SEEDS, BUDGETS, GENERATORS, ROOT, DATA, NUM, sha, row_hash, subset
import numpy as np
import pandas as pd

CACHE=ROOT/'generated'
EPOCHS=80

def stem(ds,b,s,g):
    return f'{ds}_{b}_{s}_{g}'

def synthesize(real,ds,g,s,n,epochs):
    from sdv.metadata import Metadata
    from sdv.single_table import GaussianCopulaSynthesizer,CTGANSynthesizer,TVAESynthesizer
    import torch
    torch.set_num_threads(1)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    table=real.reset_index(drop=True).copy()
    assert 'row_id' not in table and len(table)>0
    md=Metadata.detect_from_dataframes({ds:table},infer_keys=None)
    for col in table.columns:
        md.update_column(column_name=col,sdtype='numerical' if col in NUM[ds] else 'categorical')
    md.validate()
    common=dict(enforce_min_max_values=True,enforce_rounding=True)
    if g=='copula':
        model=GaussianCopulaSynthesizer(md,default_distribution='beta',**common)
    else:
        constructor={'ctgan':CTGANSynthesizer,'tvae':TVAESynthesizer}[g]
        model=constructor(md,epochs=epochs,batch_size=500,enable_gpu=False,verbose=False,**common)
    model.fit({ds:table})
    model._set_random_state(s)
    fake=model.sample(num_rows=n)
    if isinstance(fake,dict):
        fake=fake[ds]
    fake=fake.loc[:,table.columns].copy()
    for col in table.columns:
        if col not in NUM[ds]:
            fake[col]=fake[col].astype(str)
            if not set(fake[col]).issubset(set(table[col])):
                raise ValueError(f'Unexpected category in {col}')
    assert len(fake)==n and not fake.isna().any().any()
    return fake

def fit(job):
    ds,b,s,g=job
    ident=stem(*job)
    path=CACHE/(ident+'.csv')
    log=CACHE/(ident+'.json')
    start=time.monotonic()
    real=subset(ds,b,s)
    n=round(len(real)/9)
    contract=dict(dataset=ds,budget=b,seed=s,method=g,n_real=len(real),n_syn=n,
                  real_ids=row_hash(real),train_sha=sha(DATA/f'{ds}_train.csv'),
                  code=sha(ROOT/'generate.py'),prep=sha(ROOT/'prepare.py'),
                  epochs=0 if g=='copula' else EPOCHS)
    if log.exists() and path.exists():
        r=json.loads(log.read_text())
        if all(r.get(k)==v for k,v in contract.items()) and r['sample_sha']==sha(path):
            return ident+' reused'
    print('START',ident,flush=True)
    fake=synthesize(real,ds,g,s,n,EPOCHS)
    fake.to_csv(path,index=False)
    contract.update(sample_sha=sha(path),seconds=round(time.monotonic()-start,2))
    log.write_text(json.dumps(contract,indent=2))
    return f"{ident} {len(fake)} rows {contract['seconds']} s"

def run(workers):
    CACHE.mkdir(exist_ok=True)
    jobs=list(itertools.product(DATASETS,BUDGETS,SEEDS,GENERATORS))
    jobs.sort(key=lambda t: -({'ctgan':3,'tvae':1,'copula':.1}[t[3]]*t[1]*{'credit':1.1,'bank':1,'adult':1.05}[t[0]]))
    errors=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(fit,j):j for j in jobs}
        for i,future in enumerate(as_completed(futures),1):
            try:
                print('DONE',i,'/',len(jobs),future.result(),flush=True)
            except Exception:
                errors.append(futures[future])
                traceback.print_exc()
    if errors:
        raise RuntimeError(errors)
    print('GENERATION COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.smoke:
        for ds,g in zip(DATASETS,GENERATORS):
            trial=synthesize(subset(ds,25,42).iloc[:1500],ds,g,42,150,1)
            print('SMOKE',ds,g,trial.shape,flush=True)
    else:
        run(a.workers)
