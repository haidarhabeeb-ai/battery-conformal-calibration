import json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#52514e',
  'axes.grid':True,'grid.color':'#e4e3df','grid.linewidth':.6,'axes.axisbelow':True,'figure.dpi':200,'legend.frameon':False})
SC=[('cell-split','Pooled split (cell-aware)','#8a8985'),('grouped CV+','Cell-grouped CV+','#2a78d6'),('ACI(CV+) g=0.01','Grouped CV+ + delayed ACI','#eb6834')]
fig,ax=plt.subplots(2,3,figsize=(10.5,6),sharey=False)
for r,(model,ttl) in enumerate([('gbm','GBM'),('ridge','Ridge')]):
  for c,(ds,res,hm) in enumerate([('CALCE','res',50),('NASA','res_nasa',10)]):
    J=json.load(open(res+'/conformal_new.json')); cells=sorted(J[f'{model}|{hm}|cell-split']['per_cell'])
    a=ax[r,c]; x=np.arange(len(cells)); w=.26
    for i,(k,l,col) in enumerate(SC):
        v=[J[f'{model}|{hm}|{k}']['per_cell'][q]*100 for q in cells]
        a.bar(x+(i-1)*w,v,w-.03,color=col,label=l)
    a.axhline(90,color='#0b0b0b',lw=.8,ls=(0,(3,2)))
    a.set_xticks(x); a.set_xticklabels([q.replace('_','-') for q in cells],fontsize=8); a.set_ylim(0,105)
    a.set_title(f'{ttl}, {ds}, h={hm}',fontsize=9,loc='left')
    if c==0: a.set_ylabel('Coverage on held-out cell (%)')
  # third panel: pooled coverage vs width over horizons both datasets
  a=ax[r,2]
  for ds,res,mk in [('CALCE','res','o'),('NASA','res_nasa','s')]:
    J=json.load(open(res+'/conformal_new.json')); hs=sorted({int(k.split('|')[1]) for k in J})
    for k,l,col in SC:
      a.scatter([np.mean([J[f'{model}|{h}|{k}']['width'] for h in hs])/np.mean([J[f'{model}|{h}|cell-split']['width'] for h in hs])],
                [np.mean([J[f'{model}|{h}|{k}']['coverage'] for h in hs])*100],marker=mk,s=46,color=col,edgecolor='white',linewidth=.8,zorder=3)
  a.axhline(90,color='#0b0b0b',lw=.8,ls=(0,(3,2))); a.set_xlabel('Mean interval width / pooled-split width'); a.set_title(f'{ttl}: pooled (o CALCE, sq NASA)',fontsize=9,loc='left')
  a.set_ylim(70,100); a.set_ylabel('Pooled coverage (%)')
h,l=ax[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,fontsize=8.5)
fig.tight_layout(rect=(0,.05,1,1)); fig.savefig('fig/fig7_conformal_fix.png'); print('ok')
