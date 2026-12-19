"""Input preparation for the three-dataset extension. Run from this directory."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from urllib.request import urlopen
import hashlib, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'results'
SEEDS = (42,123,2024,3407,777)
BUDGETS = (25,50,100)
DATASETS = ('adult','bank','credit')
GENERATORS = ('ctgan','tvae','copula')
NUM = {
 'adult':'age fnlwgt education-num capital-gain capital-loss hours-per-week'.split(),
 'bank':'age balance day campaign pdays previous'.split(),
 'credit':['LIMIT_BAL','AGE']+[f'{p}{i}' for p in ('BILL_AMT','PAY_AMT') for i in range(1,7)]
}
RAW = 'https://raw.githubusercontent.com/Preeti080204/synthetic-data-ml-research/e10e9754b4f56fe3dc90df0d29af121ae724b9b1/data/processed/'
UCI = 'https://archive.ics.uci.edu/static/public/'
URL = {'bank.zip':UCI+'222/bank+marketing.zip','credit.zip':UCI+'350/default+of+credit+card+clients.zip',
       'adult_combined.csv':RAW+'adult_combined.csv','split_indices.csv':RAW+'split_indices.csv'}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def acquire():
    DATA.mkdir(exist_ok=True)
    for file,url in URL.items():
        dest=DATA/file
        if not dest.exists():
            with urlopen(url, timeout=120) as response:
                downloaded=response.read()
            dest.write_bytes(downloaded)
    return {f:sha(DATA/f) for f in URL}

def load(ds):
    if ds=='adult':
        x=pd.read_csv(DATA/'adult_combined.csv').drop(columns=['source_file','source_line','source_row_id'])
        y=x.pop('income').map({'<=50K':0,'>50K':1})
    elif ds=='bank':
        with ZipFile(DATA/'bank.zip') as outer, ZipFile(BytesIO(outer.read('bank.zip'))) as inner:
            x=pd.read_csv(inner.open('bank-full.csv'),sep=';').drop(columns='duration')
        y=x.pop('y').map({'no':0,'yes':1})
    elif ds=='credit':
        with ZipFile(DATA/'credit.zip') as z:
            x=pd.read_excel(z.open('default of credit card clients.xls'),header=1,engine='xlrd').drop(columns='ID')
        y=x.pop('default payment next month')
    else:
        raise ValueError(ds)
    assert not y.isna().any() and set(y)=={0,1}
    for c in x.columns:
        if c not in NUM[ds]:
            x[c]=x[c].fillna('Missing').astype(str)
    x['target']=y.astype(int).astype(str)
    assert not x.isna().any().any()
    return x

def partitions(ds,x):
    if ds=='adult':
        s=pd.read_csv(DATA/'split_indices.csv')
        parts={p:g.sort_values('order_in_partition').row_index.to_numpy() for p,g in s.groupby('partition')}
    else:
        tr,other=train_test_split(x.index.to_numpy(),test_size=.30,random_state=42,stratify=x.target)
        va,te=train_test_split(other,test_size=.50,random_state=42,stratify=x.loc[other,'target'])
        parts=dict(train=tr,validation=va,test=te)
    assert set(parts)=={'train','validation','test'}
    assert np.array_equal(np.sort(np.concatenate(list(parts.values()))),np.arange(len(x)))
    return parts

def read_split(ds,part):
    path=DATA/f'{ds}_{part}.csv'
    types={c:str for c in pd.read_csv(path,nrows=0).columns if c not in NUM[ds] and c!='row_id'}
    return pd.read_csv(path,index_col='row_id',dtype=types,keep_default_na=False)

def subset(ds,budget,seed):
    tr=read_split(ds,'train')
    n=round(len(tr)*budget/100)
    if n==len(tr):
        return tr.sample(frac=1,random_state=seed)
    return train_test_split(tr,train_size=n,stratify=tr.target,random_state=seed)[0]

def row_hash(df):
    return hashlib.sha256(np.asarray(sorted(df.index),dtype='<i8').tobytes()).hexdigest()

def main():
    OUT.mkdir(exist_ok=True)
    hashes=acquire()
    audit=[]
    for ds in DATASETS:
        x=load(ds)
        assert len(x)==dict(adult=48842,bank=45211,credit=30000)[ds]
        parts=partitions(ds,x)
        for part,ids in parts.items():
            df=x.loc[ids]
            path=DATA/f'{ds}_{part}.csv'
            df.to_csv(path,index_label='row_id')
            audit.append(dict(dataset=ds,partition=part,rows=len(df),positive=int(df.target.astype(int).sum()),
                              features=df.shape[1]-1,numeric=len(NUM[ds]),sha256=sha(path)))
        print(ds,{k:len(v) for k,v in parts.items()},flush=True)
    pd.DataFrame(audit).to_csv(OUT/'partitions.csv',index=False)
    (OUT/'sources.json').write_text(json.dumps(hashes,indent=2))
if __name__=='__main__':
    main()
