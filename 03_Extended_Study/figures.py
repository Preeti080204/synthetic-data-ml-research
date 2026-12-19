"""Rebuild the conference figures from CSVs. No model is fitted here."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
PAPER=ROOT/'paper'
OUT=ROOT/'results'
D=['adult','bank','credit']
G=['copula','ctgan','tvae']
M=['LR','RF','XGB']
B=[25,50,100]
LABEL=dict(adult='Adult',bank='Bank Marketing',credit='Credit Default',copula='Gaussian copula',ctgan='CTGAN',tvae='TVAE')
INK='#16364c'
COLORS=['#16618A','#BD5427','#007A6F']
MARKERS=['o','s','^']
plt.rcParams.update({'font.size':8.3,'font.family':'DejaVu Sans','axes.labelcolor':INK,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'text.color':INK,'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,
                     'axes.edgecolor':'#A8B9C1','axes.linewidth':.6})
def legend(fig):
    fig.legend([Line2D([],[],marker=m,markersize=4,lw=1,color=c) for c,m in zip(COLORS,MARKERS)],
               [LABEL[g] for g in G],loc='upper center',frameon=False,ncol=3,handlelength=1.6,
               borderaxespad=.15,columnspacing=2.2)

def finish(fig,name):
    fig.savefig(PAPER/(name+'.pdf'),metadata={'Author':'Preeti Gorial','Creator':'Research figures','CreationDate':None})
    plt.close(fig)

def forest(p):
    fig,axes=plt.subplots(1,3,figsize=(7.1,3.98),sharey=True)
    fig.subplots_adjust(left=.133,right=.985,top=.847,bottom=.139,wspace=.16)
    positions=[i*3+j for i in range(3) for j in range(3)]
    for ax,ds in zip(axes,D):
        h=p[(p.dataset==ds)&(p.metric=='roc_auc')].set_index(['budget','model','method'])
        ax.axvspan(0,0,alpha=0)
        ax.axhspan(2.5,5.5,color='#eff5f7',zorder=-2)
        ax.axvline(0,color=INK,lw=.8,ls='--',zorder=0)
        for i,b in enumerate(B):
            for j,m in enumerate(M):
                for k,g in enumerate(G):
                    row=h.loc[b,m,g]
                    y=3*i+j+(k-1)*.243
                    ax.plot([row.lo*100,row.hi*100],[y,y],color=COLORS[k],lw=.95,zorder=2)
                    ax.plot(row['mean']*100,y,marker=MARKERS[k],ms=3.25,mew=.7,mec=COLORS[k],
                            mfc='white' if row.direction=='uncertain' else COLORS[k],zorder=3)
        ax.set_ylim(8.55,-.56)
        ax.set_yticks(positions,[f'{b}%   {m:>3}' for b in B for m in M])
        ax.tick_params(axis='y',length=0,labelsize=7.6)
        ax.tick_params(axis='x',length=2,labelsize=7.3)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,2,2.5,5,10]))
        ax.grid(axis='x',color='#d3e0e5',lw=.45,zorder=-1)
        ax.set_title(LABEL[ds],fontsize=9.4,weight='bold',pad=6)
        ax.margins(x=.12)
    legend(fig)
    fig.text(.56,.013,'ROC-AUC change from real-only training (percentage points)',ha='center',fontsize=8)
    finish(fig,'matched_roc')

def quality_plot(q):
    fig,axes=plt.subplots(1,3,figsize=(7.1,2.36),sharey=True)
    fig.subplots_adjust(left=.10,right=.984,top=.747,bottom=.231,wspace=.13)
    for ax,ds in zip(axes,D):
        t=q[q.dataset==ds]
        ax.axhline(0,color=INK,lw=.78,ls='--',zorder=0)
        for k,g in enumerate(G):
            h=t[t.method==g]
            ax.scatter(h.corr_gap,h.roc_auc*100,s=16,marker=MARKERS[k],color=COLORS[k],
                       edgecolor='white',linewidth=.3,alpha=.84,zorder=3)
        ax.set_title(LABEL[ds],fontsize=9.3,weight='bold',pad=5)
        ax.spines['left'].set_visible(True)
        ax.tick_params(length=2,labelsize=7.1)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis='y',lw=.45,color='#dde5eb')
        ax.margins(x=.13,y=.14)
    axes[0].set_ylabel('ROC-AUC change (pp)',fontsize=8)
    fig.text(.54,.034,'Mean absolute gap in numeric feature correlations',ha='center',fontsize=8)
    legend(fig)
    finish(fig,'quality_gain')

def main():
    PAPER.mkdir(exist_ok=True)
    forest(pd.read_csv(OUT/'paired.csv'))
    quality_plot(pd.read_csv(OUT/'quality_vs_gain.csv'))
if __name__=='__main__':
    main()
