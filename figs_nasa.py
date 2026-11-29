"""Figure 6: NASA replication. Run: python3 -I figs_nasa.py"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#52514e','axes.labelcolor':'#0b0b0b','xtick.color':'#52514e','ytick.color':'#52514e',
    'axes.grid':True,'grid.color':'#e4e3df','grid.linewidth':.6,'axes.axisbelow':True,'figure.dpi':200,'legend.frameon':False})
C4={'B0005':'#2a78d6','B0006':'#eb6834','B0007':'#1baf7a','B0018':'#eda100'}; MK={'B0005':'-','B0006':'--','B0007':'-.','B0018':':'}
RC=json.load(open('res/summary.json')); RN=json.load(open('res_nasa/summary.json'))
cl=pd.read_csv('nasa_clean.csv')
fig,ax=plt.subplots(1,3,figsize=(7.2,3.1))
for c,g in cl.groupby('cell'):
    ax[0].plot(g.k,g.SOH*100,MK[c],color=C4[c],lw=1.2,label=c.replace('B00','B00'))
    ax[0].plot([RN['cells'][c]['eol']],[80],'o',color=C4[c],ms=5,mec='white',mew=1)
ax[0].axhline(80,color='#52514e',lw=.8,ls=(0,(1,2)));ax[0].set_xlabel('Discharge cycle');ax[0].set_ylabel('Normalised capacity (% of initial)');ax[0].legend(fontsize=7,loc='lower left')
# (b) optimism vs relative horizon
def opt(R,m,h): a=R['acc']; return 100*(a[f'loco|{m}|{h}']['rmse']-a[f'rand|{m}|{h}']['rmse'])/a[f'loco|{m}|{h}']['rmse']
eC=np.mean([RC['cells'][c]['eol'] for c in RC['cells']]); eN=np.mean([RN['cells'][c]['eol'] for c in RN['cells']])
for R,e,col,mk,nm in [(RC,eC,'#2a78d6','o','CALCE CS2'),(RN,eN,'#6250d6','s','NASA')]:
    hs=R['cfg']['HS']
    for m,ls in [('gbm','-'),('ridge','--')]:
        ax[1].plot([100*h/e for h in hs],[opt(R,m,h) for h in hs],mk+ls,color=col,ms=5.5,mec='white',mew=.6,lw=1.1,label=f"{nm.split()[0]} {'GBM' if m=='gbm' else 'ridge'}")
ax[1].set_xlabel('Horizon (% of mean life)');ax[1].set_ylabel('Random split understates RMSE (%)');ax[1].set_ylim(0,92);ax[1].legend(fontsize=6.5,loc='upper left',ncol=2,columnspacing=.6,handlelength=1.4)
# (c) coverage of GBM intervals
sch=[('random-split','Random split','#d95926','s'),('cell-aware','Cell-aware','#2a78d6','o'),('cell-aware+regime','Cell-aware, regime','#008300','^')]
for j,(R,nm,off) in enumerate([(RC,'CALCE',0),(RN,'NASA',4)]):
    hs=R['cfg']['HS']
    for i,(s,l,col,mk) in enumerate(sch):
        v=[100*R['conformal'][f'gbm|{h}|{s}']['coverage'] for h in hs]
        ax[2].plot(np.arange(3)+off+(i-1)*.12,v,mk,color=col,ms=6,mec='white',mew=.6,label=l if j==0 else None)
ax[2].axhline(90,color='#0b0b0b',lw=.8,ls='--');ax[2].set_xticks([0,1,2,4,5,6]);ax[2].set_xticklabels(['S','M','L']*2)
ax[2].text(1,97,'CALCE',ha='center',fontsize=8);ax[2].text(5,97,'NASA',ha='center',fontsize=8);ax[2].set_ylim(45,101)
ax[2].set_ylabel('Coverage of nominal 90 % (%)');ax[2].set_xlabel('Horizon: short, medium, long');ax[2].legend(fontsize=6.5,loc='lower left',bbox_to_anchor=(0.0,0.0))
for a,t in zip(ax,'abc'): a.text(-0.02,1.06,f'({t})',transform=a.transAxes,fontweight='bold',fontsize=10)
plt.tight_layout(); plt.savefig('fig/fig6.png'); print('ok')
