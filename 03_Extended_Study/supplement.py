"""Print-ready tables for all conditions, without ranking across different tasks."""
from figures import D,G,M,B,OUT,ROOT,LABEL,INK,COLORS
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import sys
METRICS=['roc_auc','pr_auc','f1','balanced_accuracy']
NAMES=['ROC-AUC','PR-AUC','F1','Balanced accuracy']
LABEL['real']='Real only'
W,H=595,842
MUTE='#4C6978'
TINT='#EFF5F7'
ACCENT='#007372'

def page(title,subtitle,number,category):
    fig=plt.figure(figsize=(W/72,H/72),facecolor='white')
    def txt(x,y,string,sz=8.5,col=INK,bold=False,align='left',font='DejaVu Sans'):
        fig.text(x/W,1-y/H,string,fontsize=sz,color=col,ha=align,va='center',
                 fontweight='bold' if bold else 'normal',fontfamily=font)
    def rect(x,y,w,h,col):
        fig.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,transform=fig.transFigure,
                              edgecolor='none',facecolor=col,zorder=-1))
    rect(31,30,533,1.8,ACCENT)
    txt(31,48,'SYNTHETIC DATA AUGMENTATION     /     SUPPLEMENTARY RESULTS',8,ACCENT,True)
    txt(564,48,category,8,MUTE,True,'right')
    txt(31,80,title,18.3,INK,True)
    txt(31,103,subtitle,9.1,MUTE)
    rect(31,790,533,.7,'#B6C7CD')
    txt(31,806,'Preeti Gorial    /    Université de Technologie de Troyes',8.4,MUTE)
    txt(564,806,str(number)+'   /   9',8.4,INK,True,'right')
    return fig,txt,rect

def scores(pdf,ds,n,summary,runs):
    fig,txt,rect=page(LABEL[ds]+'  /  Test performance','Mean ± sample SD across five seeds. Higher is better for all four metrics.',n,'SCORES')
    y=130
    xs=[230,333,435,556]
    for b in B:
        ex=runs.query("dataset==@ds and budget==@b")
        rect(31,y-10,533,20,INK)
        txt(37,y,f'{b}% training budget',9,'white',True)
        txt(557,y,f'{ex.n_real.iloc[0]:,} real rows   +   {ex.n_syn.max():,} rows in each augmented arm',8.3,'white',False,'right')
        y+=20
        for x,t in zip([37,76]+xs,['Model','Training']+NAMES):
            txt(x,y,t,8.2,ACCENT,True,'left' if x<100 else 'right')
        y+=15
        for m in M:
            for g in ['real']+G:
                if g=='real':
                    rect(31,y-6.7,533,13.4,TINT)
                    txt(37,y,m,8.4,INK,True)
                txt(76,y,LABEL[g],8.1,INK,g=='real')
                for x,k in zip(xs,METRICS):
                    v=summary.loc[ds,b,m,g,k]
                    txt(x,y,f"{v['mean']:.4f} ± {v['std']:.4f}",8.2,INK,False,'right')
                y+=13.7
            y+=2.5
        y+=8
    txt(31,770,'LR = logistic regression. RF = random forest. XGB = XGBoost. F1 uses the positive class.',8.1,MUTE)
    pdf.savefig(fig)
    plt.close(fig)

def delta(v):
    return f"{v['mean']*100:+.2f}  [{v.lo*100:+.2f}, {v.hi*100:+.2f}]".replace('-','−')

def changes(pdf,ds,n,paired):
    fig,txt,rect=page(LABEL[ds]+'  /  Paired changes','Mean change from the matched real-only run in percentage points, with 95% seed intervals.',n,'CONTRASTS')
    y=133
    xs=[236,342,448,556]
    for b in B:
        rect(31,y-10,533,20,INK)
        txt(37,y,f'{b}% training budget',9,'white',True)
        y+=22
        for x,t in zip([37,76]+xs,['Model','Method']+NAMES):
            txt(x,y,t,8.1,ACCENT,True,'left' if x<100 else 'right')
        y+=17
        for m in M:
            for g in G:
                if g==G[0]:
                    rect(31,y-8,533,16,TINT)
                    txt(37,y,m,8.2,INK,True)
                txt(76,y,LABEL[g],7.6)
                for x,k in zip(xs,METRICS):
                    v=paired.loc[ds,b,m,g,k]
                    col=ACCENT if v.lo>0 else '#974114' if v.hi<0 else INK
                    txt(x,y,delta(v),7.25,col,False,'right')
                y+=16.3
            y+=3
        y+=11
    txt(31,766,'Teal = above zero. Brown = below zero. Navy = includes zero. Colors use unrounded intervals.',8.1,MUTE)
    txt(31,780,'Intervals are descriptive and unadjusted. Holm-adjusted p-values are supplied in paired.csv.',8.1,MUTE)
    pdf.savefig(fig)
    plt.close(fig)

def cases(pdf,ds,n,paired,case,quality):
    fig,txt,rect=page(LABEL[ds]+'  /  Robustness and quality','Test-case uncertainty holds the five trained model pairs fixed. All ROC-AUC changes are in points.',n,'DIAGNOSTICS')
    y=134
    rect(31,y-10,533,20,INK)
    txt(37,y,'How sensitive are the ROC-AUC changes to the test sample?',9,'white',True)
    y+=22
    for x,t in zip([37,83,133,343,456,557],['Budget','Model','Generator','Mean [95% case interval]','Unmatched rows¹','Holm p²']):
        txt(x,y,t,8,ACCENT,True,'left' if x<150 else 'right')
    y+=17
    for b in B:
        for m in M:
            for g in G:
                if g==G[0]:
                    rect(31,y-6.2,533,12.4,TINT)
                    txt(37,y,f'{b}%',8,INK,True)
                    txt(83,y,m,8,INK,True)
                txt(133,y,LABEL[g],8)
                txt(343,y,delta(case.loc[ds,b,m,g]),8,INK,False,'right')
                u=paired.loc[ds,b,m,g,'roc_unseen']
                txt(456,y,f"{u['mean']*100:+.3f}",8,INK,False,'right')
                p=paired.loc[ds,b,m,g,'roc_auc'].p_holm
                txt(557,y,('—' if pd.isna(p) else '<0.001' if p<.001 else f'{p:.3f}'),8,INK,False,'right')
                y+=12.6
            y+=2
    txt(31,544,'¹ Mean change after excluding exact training-feature matches from the test set.',8,MUTE)
    txt(31,557,'² Holm adjustment on paired seed tests across 81 ROC-AUC comparisons, separate from the case intervals.',8,MUTE)
    y=584
    rect(31,y-10,533,20,INK)
    txt(37,y,'Synthetic batch errors   /   lower values indicate closer agreement',9,'white',True)
    y+=20
    xs=[37,90,246,350,448,556]
    for x,t in zip(xs,['Budget','Method','Numeric KS','Category TV','Correlation gap','Positive-rate gap']):
        txt(x,y,t,8,ACCENT,True,'left' if x<150 else 'right')
    y+=16
    for b in B:
        for g in G:
            if g==G[0]:
                rect(31,y-7,533,14,TINT)
                txt(37,y,f'{b}%',8.1,INK,True)
            txt(90,y,LABEL[g],8)
            for x,k in zip(xs[2:],['ks','tv','corr_gap','rate_gap']):
                v=quality.loc[ds,b,g,k]
                txt(x,y,f"{v['mean']:.4f} ± {v['std']:.4f}",8,INK,False,'right')
            y+=14.1
        y+=3
    txt(31,774,'Errors are in raw units. Entries show mean ± SD across five synthetic batches per budget and method.',8,MUTE)
    pdf.savefig(fig)
    plt.close(fig)

def main():
    key=['dataset','budget','model','method']
    def fetch(name,index):
        return pd.read_csv(OUT/(name+'.csv')).set_index(index).sort_index()
    s=fetch('summary',key+['metric'])
    p=fetch('paired',key+['metric'])
    c=fetch('test_case_intervals',key)
    q=fetch('quality_summary',['dataset','budget','method','metric'])
    r=pd.read_csv(OUT/'runs.csv')
    meta={'Title':'Synthetic Data Augmentation | Supplementary Results','Author':'Preeti Gorial',
          'Creator':'Research tables','CreationDate':None}
    with PdfPages(ROOT/'Preeti_Gorial_Supplement.pdf',metadata=meta) as pdf:
        for i,ds in enumerate(D):
            scores(pdf,ds,1+i*3,s,r)
            changes(pdf,ds,2+i*3,p)
            cases(pdf,ds,3+i*3,p,c,q)
if __name__=='__main__':
    main()
