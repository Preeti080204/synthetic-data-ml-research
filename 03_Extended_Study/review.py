"""Audit an exported result set without training models or accessing raw data."""
from prepare import DATASETS, SEEDS, BUDGETS, GENERATORS, ROOT, OUT, sha
from analyse import BATCH, MATCH, METRICS, PAIR, QUALITY, paired, relations, stats, validate
from pathlib import Path
import pandas as pd
import numpy as np
import json

def compare(saved,expected):
    a=pd.read_csv(OUT/(saved+'.csv'))
    pd.testing.assert_frame_equal(a,expected,check_exact=False,check_dtype=False,atol=1e-10,rtol=1e-7)

def check():
    runs=pd.read_csv(OUT/'runs.csv')
    quality=pd.read_csv(OUT/'quality.csv')
    meta=pd.read_csv(OUT/'generation.csv')
    audit=pd.read_csv(OUT/'audit.csv')
    parts=pd.read_csv(OUT/'partitions.csv')
    assert len(parts)==9 and not parts.duplicated(['dataset','partition']).any()
    assert len(audit)==45 and audit[['test_overlap','val_overlap']].eq(0).all().all()
    assert not audit.duplicated(['dataset','budget','seed']).any()
    validate(runs,quality)
    assert len(meta)==135 and not meta.duplicated(BATCH).any()
    for name,value in json.loads((OUT/'environment.json').read_text())['hashes'].items():
        assert value==sha(ROOT/name),name
    assert (meta.code==sha(ROOT/'generate.py')).all()
    assert (meta.prep==sha(ROOT/'prepare.py')).all()
    assert (meta.epochs==np.where(meta.method=='copula',0,80)).all()
    for ds in DATASETS:
        p=parts[parts.dataset==ds].set_index('partition')
        r=runs[runs.dataset==ds]
        assert (r.n_test==p.loc['test','rows']).all()
        assert (r.tp+r.fn==p.loc['test','positive']).all()
        assert (meta[meta.dataset==ds].train_sha==p.loc['train','sha256']).all()
        assert (r.n_real==(p.loc['train','rows']*r.budget/100).round()).all()
        assert meta[meta.dataset==ds].sample_sha.nunique()==45
    gen=meta.merge(quality,on=BATCH,validate='one_to_one')
    assert len(gen)==135
    assert len(runs.merge(audit,on=['dataset','budget','seed','n_real','real_ids','test_ids','n_test'],
                          validate='many_to_one'))==540
    assert len(runs.merge(meta,on=BATCH+['real_ids','n_real','n_syn'],validate='many_to_one'))==405
    fs=pd.read_csv(OUT/'feature_quality.csv')
    ps=pd.read_csv(OUT/'pair_quality.csv')
    for m in ['ks','tv']:
        err=fs[fs.measure==m].groupby(BATCH).error.mean()
        assert np.allclose(err,quality.set_index(BATCH)[m].sort_index())
    assert np.allclose(ps.groupby(BATCH).gap.mean(),quality.set_index(BATCH).corr_gap.sort_index())
    assert np.allclose(quality.rate_gap,abs(quality.real_rate-quality.syn_rate))
    d,ci=paired(runs)
    assert len(ci)==486
    pts,rel=relations(quality,d)
    compare('summary',stats(runs,PAIR,METRICS))
    compare('paired',ci)
    compare('changes',d)
    compare('quality_summary',stats(quality,['dataset','budget','method'],QUALITY))
    compare('quality_vs_gain',pts)
    compare('associations',rel)
    cases=pd.read_csv(OUT/'test_case_intervals.csv')
    joined=cases.merge(ci.query("metric=='roc_auc'"),on=PAIR,validate='one_to_one')
    assert len(joined)==81 and np.allclose(joined.mean_x,joined.mean_y,atol=1e-10)
    archived=json.loads((OUT/'verification.json').read_text())
    assert archived['scores_checked']==len(runs) and archived['status']=='passed'
    old=OUT/'original_adult_baselines.csv'
    if old.exists():
        prev=pd.read_csv(old)
        prev['model']=prev.classifier.map({'logistic_regression':'LR','random_forest':'RF','xgboost':'XGB'})
        t=runs.query("dataset=='adult' and method=='real' and budget==100").merge(prev,on=['model','seed'],validate='one_to_one')
        assert len(t)==15
        for metric in ('roc_auc','f1','balanced_accuracy'):
            print('Largest Adult baseline difference',metric,(t[metric+'_x']-t[metric+'_y']).abs().max())
    print('Verified 540 runs, 135 generated batches and 405 paired seed differences.')
    print('Reported directions from unadjusted seed intervals:')
    print(ci.groupby(['metric','direction']).size().unstack(fill_value=0).to_string())
    print('Means and sample SD are in results/summary.csv.')
if __name__=='__main__':
    check()
