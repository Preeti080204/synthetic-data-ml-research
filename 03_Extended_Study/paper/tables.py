"""Build the two compact paper tables from the report's archived run-level CSVs."""
from pathlib import Path
import pandas as pd
folder=Path(__file__).resolve().parent
r=folder.parent/'results'
labels={'adult':'Adult','bank':'Bank','credit':'Credit','copula':'Copula','ctgan':'CTGAN','tvae':'TVAE'}
genes=['copula','ctgan','tvae']
ds=['adult','bank','credit']
c=pd.read_csv(r/'changes.csv')
q=pd.read_csv(r/'quality.csv')
p=pd.read_csv(r/'paired.csv')
out=[]
for d in ds:
    for j,g in enumerate(genes):
        sub=c[(c.dataset==d)&(c.method==g)]
        assert len(sub)==45
        means=[sub[k].mean()*100 for k in ['roc_auc','pr_auc','f1','balanced_accuracy']]
        out.append(' & '.join([labels[d] if not j else '',labels[g]]+['$%+.3f$'%v for v in means])+r'\\')
    if d!='credit':out.append(r'\midrule')
(folder/'effects.tex').write_text('\n'.join(out)+'\n')
out=[]
for d in ds:
    for j,g in enumerate(genes):
        sub=q[(q.dataset==d)&(q.method==g)]
        assert len(sub)==15
        means=[sub[k].mean() for k in ['ks','tv','corr_gap','rate_gap']]
        out.append(' & '.join([labels[d] if not j else '',labels[g]]+['%.3f'%v for v in means])+r'\\')
    if d!='credit':out.append(r'\midrule')
(folder/'errors.tex').write_text('\n'.join(out)+'\n')
out=[]
for m,l in zip(['roc_auc','pr_auc','f1','balanced_accuracy'],['ROC-AUC','PR-AUC','F1','Balanced accuracy']):
    vals=p[p.metric==m]
    assert len(vals)==81
    counts=[sum(vals.direction==k) for k in ['higher','uncertain','lower']]
    counts.extend([sum((vals.direction==k)&(vals.p_holm<.05)) for k in ['higher','lower']])
    out.append(' & '.join([l]+[str(v) for v in counts])+r'\\')
(folder/'counts.tex').write_text('\n'.join(out)+'\n')
