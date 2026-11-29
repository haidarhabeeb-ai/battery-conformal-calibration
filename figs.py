"""Figures for the CALCE cross-cell study. Run: python3 -I figs.py"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#52514e','axes.labelcolor':'#0b0b0b','xtick.color':'#52514e','ytick.color':'#52514e',
    'axes.grid':True,'grid.color':'#e4e3df','grid.linewidth':.6,'axes.axisbelow':True,'figure.dpi':200,'legend.frameon':False})
C4={'CS2_35':'#2a78d6','CS2_36':'#eb6834','CS2_37':'#1baf7a','CS2_38':'#eda100'}
MK={'CS2_35':'-','CS2_36':'--','CS2_37':'-.','CS2_38':':'}
MC={'persist':'#8a8985','linear':'#2a78d6','dexp':'#eda100','ridge':'#1baf7a','gbm':'#eb6834','mlp':'#6250d6'}
ML={'persist':'Persistence','linear':'Linear extrap.','dexp':'Double-exp.','ridge':'Ridge','gbm':'Gradient boosting','mlp':'MLP'}
R=json.load(open('res/summary.json')); A=R['acc']
cyc=pd.read_csv('cycles_clean.csv'); raw=pd.read_csv('cycles_raw.csv')
HS=[25,50,100]
def lab(ax,t): ax.text(-0.02,1.06,t,transform=ax.transAxes,fontweight='bold',fontsize=10)

# Fig 1: data
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9))
for c,g in cyc.groupby('cell'):
    ax[0].plot(g.k,g.SOH*100,MK[c],color=C4[c],lw=1.2,label=c.replace('_','-'))
    e=R['cells'][c]['eol']; ax[0].plot([e],[80],'o',color=C4[c],ms=5,mec='white',mew=1)
    ax[1].plot(g.k,g.Vmean,MK[c],color=C4[c],lw=.9)
ax[0].axhline(80,color='#52514e',lw=.8,ls=(0,(1,2)));ax[0].text(985,82,'80 % EOL',ha='right',fontsize=8,color='#52514e')
ax[0].set_xlabel('Discharge cycle');ax[0].set_ylabel('Normalised capacity (% of initial)');ax[0].legend(fontsize=8,loc='lower left')
ax[1].set_xlabel('Discharge cycle');ax[1].set_ylabel('Mean discharge voltage (V)')
lab(ax[0],'(a)');lab(ax[1],'(b)'); plt.tight_layout(); plt.savefig('fig/fig1.png'); plt.close()

# Fig 2: optimism random vs LOCO
fig,ax=plt.subplots(1,3,figsize=(7.2,3.0),sharey=False)
for a,h in zip(ax,HS):
    ms=['ridge','gbm','mlp']; x=np.arange(3); w=.36
    lo=[A[f'loco|{m}|{h}']['rmse'] for m in ms]; ra=[A[f'rand|{m}|{h}']['rmse'] for m in ms]
    a.bar(x-w/2,ra,w-.04,color='#b9d3f2',label='Random 5-fold (pooled windows)',edgecolor='#2a78d6',lw=.8)
    a.bar(x+w/2,lo,w-.04,color='#2a78d6',label='Leave-one-cell-out')
    for xi,(r,l) in enumerate(zip(ra,lo)): a.text(xi+w/2,l+.05*max(lo),f'{100*(l-r)/l:+.0f}%'.replace('+','−') if False else f'{100*(l-r)/l:.0f}%',ha='center',fontsize=7.5)
    a.set_xticks(x);a.set_xticklabels(['Ridge','GBM','MLP']);a.set_title(f'h = {h} cycles',fontsize=9)
    a.set_ylim(0,max(lo)*1.2)
ax[0].set_ylabel('RMSE (SOH percentage points)')
h_,l_=ax[0].get_legend_handles_labels(); fig.legend(h_,l_,loc='lower center',ncol=2,fontsize=7.5)
lab(ax[0],'(a)');lab(ax[1],'(b)');lab(ax[2],'(c)'); plt.tight_layout(rect=(0,.08,1,1)); plt.savefig('fig/fig2.png'); plt.close()

# Fig 3: model comparison LOCO and chronological
fig,ax=plt.subplots(1,2,figsize=(7.2,3.3))
ms=['persist','linear','dexp','ridge','gbm','mlp']
for a,sch,ttl in [(ax[0],'loco','Leave-one-cell-out'),(ax[1],'chron','Chronological split (train ≤ cycle 350)')]:
    w=.13
    for i,m in enumerate(ms):
        v=[min(A[f'{sch}|{m}|{h}']['rmse'],30) for h in HS]
        xs=np.arange(3)+(i-2.5)*w
        a.bar(xs,v,w-.015,color=MC[m],label=ML[m])
        if sch=='loco':
            e=[[A[f'loco|{m}|{h}']['rmse']-A[f'loco|{m}|{h}']['ci'][0] for h in HS],[A[f'loco|{m}|{h}']['ci'][1]-A[f'loco|{m}|{h}']['rmse'] for h in HS]]
            a.errorbar(xs,v,yerr=e,fmt='none',ecolor='#0b0b0b',lw=.6,capsize=1.2)
        for xx,vv,h in zip(xs,v,HS):
            if A[f'{sch}|{m}|{h}']['rmse']>30: a.text(xx,30.3,f"{A[f'{sch}|{m}|{h}']['rmse']:.0f}",ha='center',fontsize=6.5)
    a.set_xticks(range(3));a.set_xticklabels([f'h = {h}' for h in HS]);a.set_title(ttl,fontsize=9);a.set_ylim(0,33)
ax[0].set_ylabel('RMSE (SOH percentage points)')
h_,l_=ax[1].get_legend_handles_labels(); fig.legend(h_,l_,loc='lower center',ncol=6,fontsize=7.5)
lab(ax[0],'(a)');lab(ax[1],'(b)'); plt.tight_layout(rect=(0,.07,1,1)); plt.savefig('fig/fig3.png'); plt.close()

# Fig 4: conformal (dot plot, truncated axis)
CP=pd.read_csv('res/conformal_rows.csv')
fig,ax=plt.subplots(1,2,figsize=(7.2,3.2))
sch=['random-split','cell-aware','cell-aware+regime']; col={'random-split':'#d95926','cell-aware':'#2a78d6','cell-aware+regime':'#008300'}
mk={'random-split':'s','cell-aware':'o','cell-aware+regime':'^'}
nm={'random-split':'Random-split calibration','cell-aware':'Cell-aware calibration','cell-aware+regime':'Cell-aware, per SOH regime'}
for i,s_ in enumerate(sch):
    v=[CP[(CP.model=='gbm')&(CP.h==h)&(CP.scheme==s_)].covered.mean()*100 for h in HS]
    ax[0].plot(range(3),v,mk[s_]+'-',color=col[s_],ms=6,lw=1,label=nm[s_],mec='white',mew=.8)
    for x,vv in enumerate(v): ax[0].text(x+.06,vv+(1.3 if s_!='cell-aware+regime' else -3.2),f'{vv:.0f}',fontsize=7,color='#0b0b0b')
ax[0].axhline(90,color='#0b0b0b',lw=.8,ls='--'); ax[0].text(1.5,88.2,'nominal 90 %',fontsize=7,ha='center')
ax[0].set_ylim(65,100);ax[0].set_xlim(-.25,2.4);ax[0].set_xticks(range(3));ax[0].set_xticklabels([f'h = {h}' for h in HS]);ax[0].set_ylabel('Empirical coverage (%)');ax[0].set_title('GBM, marginal coverage',fontsize=9)
regs=['>0.90','0.80-0.90','<0.80']
for s_,off in [('cell-aware',-.07),('cell-aware+regime',.07)]:
    d=CP[(CP.model=='gbm')&(CP.scheme==s_)]
    v=[d[d.regime==r].covered.mean()*100 for r in regs]
    ax[1].plot(np.arange(3)+off,v,mk[s_],color=col[s_],ms=7,mec='white',mew=.8,label=nm[s_])
    for x,vv in zip(np.arange(3)+off,v): ax[1].text(x+.1,vv-.4,f'{vv:.0f}',fontsize=7)
ax[1].axhline(90,color='#0b0b0b',lw=.8,ls='--');ax[1].set_ylim(70,103);ax[1].set_xlim(-.4,2.5)
ax[1].set_xticks(range(3));ax[1].set_xticklabels(['SOH > 0.90','0.80–0.90','< 0.80']);ax[1].set_title('GBM, coverage by SOH regime (all h)',fontsize=9)
h_,l_=ax[0].get_legend_handles_labels(); fig.legend(h_,l_,loc='lower center',ncol=3,fontsize=7.5)
lab(ax[0],'(a)');lab(ax[1],'(b)'); plt.tight_layout(rect=(0,.07,1,1)); plt.savefig('fig/fig4.png'); plt.close()

# Fig 5: RUL
RU=pd.read_csv('res/preds_rul.csv')
fig,ax=plt.subplots(1,2,figsize=(7.2,3.3))
bins=['0-25%','25-50%','50-75%','75-100%']; mm=['p_mean_eol','p_dexp','p_ridge','p_gbm']
nmr={'p_mean_eol':'Mean-EOL baseline','p_dexp':'Double-exp.','p_ridge':'Ridge','p_gbm':'Gradient boosting'}
cr={'p_mean_eol':'#8a8985','p_dexp':'#eda100','p_ridge':'#1baf7a','p_gbm':'#eb6834'}
mkr={'p_mean_eol':'s','p_dexp':'D','p_ridge':'^','p_gbm':'o'}
for m in mm:
    v=[R['rul'][m]['per_bin'][b_] for b_ in bins]
    ax[0].plot(range(4),v,mkr[m]+'-',color=cr[m],lw=1.1,ms=5.5,mec='white',mew=.6,label=nmr[m])
ax[0].set_yscale('log');ax[0].set_ylim(10,1500)
ax[0].set_xticks(range(4));ax[0].set_xticklabels(['0–25','25–50','50–75','75–100']);ax[0].set_xlabel('Origin as % of true life');ax[0].set_ylabel('MAE (cycles, log scale)')
for c,g in RU.groupby('cell'):
    ax[1].plot(g.rul,g.p_gbm,'o',color=C4[c],ms=3,alpha=.8,label=c.replace('_','-'),mec='white',mew=.3)
mx=RU.rul.max(); ax[1].plot([0,mx],[0,mx],color='#0b0b0b',lw=.8); ax[1].set_xlabel('True RUL (cycles)');ax[1].set_ylabel('Predicted RUL, GBM (cycles)');ax[1].legend(fontsize=7,loc='upper left')
h_,l_=ax[0].get_legend_handles_labels(); fig.legend(h_,l_,loc='lower center',ncol=4,fontsize=7.5)
lab(ax[0],'(a)');lab(ax[1],'(b)'); plt.tight_layout(rect=(0,.07,1,1)); plt.savefig('fig/fig5.png'); plt.close()
print('ok')
