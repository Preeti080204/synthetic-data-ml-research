"""Exploratory outcome-association diagnostics, independent of the test set."""
import itertools
from scipy.stats import spearmanr, chi2_contingency
import pandas as pd
import numpy as np
from prepare import DATASETS, SEEDS, BUDGETS, GENERATORS, NUM, OUT, subset
from quality import batch
from analyse import BATCH

def association(x,ds,c):
    if x.target.nunique()<2 or x[c].nunique()<2:
        return np.nan
    if c in NUM[ds]:
        return float(spearmanr(x[c],x.target.astype(int)).statistic)
    counts=pd.crosstab(x[c],x.target)
    return float(np.sqrt(chi2_contingency(counts,correction=False)[0]/len(x)))

def main():
    rows=[]
    for ds,b,s in itertools.product(DATASETS,BUDGETS,SEEDS):
        real=subset(ds,b,s)
        a={c:association(real,ds,c) for c in real if c!='target'}
        for g in GENERATORS:
            fake,_=batch(ds,b,s,g,real)
            for c,rv in a.items():
                sv=association(fake,ds,c)
                rows.append(dict(dataset=ds,budget=b,seed=s,method=g,feature=c,
                                 statistic='Spearman' if c in NUM[ds] else 'Cramer_V',
                                 real=rv,synthetic=sv,gap=abs(rv-sv)))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'target_associations.csv',index=False)
    mean=table.groupby(BATCH).gap.agg(['mean','count','size']).reset_index()
    mean['undefined']=mean['size']-mean['count']
    joined=mean.merge(pd.read_csv(OUT/'quality_vs_gain.csv'),on=BATCH,validate='one_to_one')
    assert len(joined)==135
    joined.to_csv(OUT/'target_vs_gain.csv',index=False)
    print('Undefined feature-target associations:',int(joined.undefined.sum()))
    print(joined.groupby(['dataset','method'])[['mean','roc_auc']].mean().round(5).to_string())
    for ds,h in joined.groupby('dataset'):
        print(ds,'gap vs ROC change',round(spearmanr(h['mean'],h.roc_auc,nan_policy='omit').statistic,4))
if __name__=='__main__':
    main()
