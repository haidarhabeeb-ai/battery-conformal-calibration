"""Clean per-discharge capacities -> cycles_clean.csv (cell, k, Q, SOH, features)."""
import pandas as pd, numpy as np, sys
THR=float(sys.argv[1]) if len(sys.argv)>1 else 0.95
OUTF=sys.argv[2] if len(sys.argv)>2 else 'cycles_clean.csv'
from scipy.signal import medfilt
RATED=1.1
d=pd.read_csv('cycles_raw.csv',parse_dates=['date'])
d=d[(d.Vend<=2.75)].sort_values(['cell','t_start']).reset_index(drop=True)
out=[];log=[]
for c,g in d.groupby('cell'):
    g=g.copy().reset_index(drop=True)
    n0=len(g)
    # drop duplicates (same discharge captured twice): start times closer than 600 s
    g=g[np.r_[True,np.diff(g.t_start)>600]].reset_index(drop=True)
    nd=n0-len(g)
    # drop interrupted discharges: capacity far below local median
    q=g.Qd.to_numpy(); bad=np.zeros(len(q),bool)
    for _ in range(3):
        med=medfilt(np.where(bad,np.nan,q) if False else q,kernel_size=15)
        bad|=(q<THR*med) if THR>0 else False
        q=np.where(bad,med,q)
    q=g.Qd.to_numpy()
    nb=int(bad.sum())
    g=g[~bad].reset_index(drop=True)
    g['k']=np.arange(1,len(g)+1)
    g['Q0']=g.Qd.iloc[:5].mean()
    g['SOH']=g.Qd/g.Q0
    out.append(g)
    log.append((c,n0,nd,nb,len(g)))
cl=pd.concat(out)
cl.to_csv(OUTF,index=False)
print(pd.DataFrame(log,columns=['cell','raw','duplicates','interrupted','kept']))
# EOL (first cycle where 5-pt median SOH < 0.8)
for c,g in cl.groupby('cell'):
    s=pd.Series(g.SOH.values).rolling(5,center=True,min_periods=1).median()
    e=np.argmax(s.values<0.8)+1
    print(c,'EOL cycle',e,'of',len(g),'Q0',g.Qd.iloc[:5].mean().round(3),'Qend',g.Qd.iloc[-5:].mean().round(3))
