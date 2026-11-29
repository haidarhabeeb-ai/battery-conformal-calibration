"""Extract one row per complete discharge from the raw CALCE series.
A discharge = contiguous run of samples with I < -0.05 A (gaps > 120 s split runs).
Capacity by trapezoidal integration of |I| dt. Complete = last voltage <= 2.75 V."""
import pandas as pd, numpy as np, sys
rows=[]
for cell in ['CS2_35','CS2_36','CS2_37','CS2_38']:
    d=pd.read_parquet(f'raw/{cell}.parquet').sort_values('Date_Time').reset_index(drop=True)
    t=(d['Date_Time']-d['Date_Time'].iloc[0]).dt.total_seconds().to_numpy()
    I=d['Current(A)'].to_numpy(); V=d['Voltage(V)'].to_numpy()
    dis=I<-0.05
    gap=np.r_[True,np.diff(t)>120]
    seg=np.cumsum((dis&~np.r_[False,dis[:-1]])|(dis&gap))   # new id at start of each run
    seg=np.where(dis,seg,0)
    k=0
    for s in np.unique(seg[seg>0]):
        idx=np.where(seg==s)[0]
        if len(idx)<20: continue
        ts,Is,Vs=t[idx],I[idx],V[idx]
        q=np.trapezoid(-Is,ts)/3600
        e=np.trapezoid(-Is*Vs,ts)/3600
        # preceding charge: samples before in same stretch with I>0.05
        j0=idx[0]; j=j0-1
        while j>0 and t[j0]-t[j]<9000 and I[j]>-0.05: j-=1
        pre=slice(max(j,0),j0)
        qc=np.trapezoid(np.clip(I[pre],0,None),t[pre])/3600 if j0-max(j,0)>2 else np.nan
        rows.append(dict(cell=cell,t_start=ts[0],date=d['Date_Time'].iloc[idx[0]],n=len(idx),
            Qd=q,Ed=e,Vend=Vs[-1],Vmean=e/q if q>0 else np.nan,dur=ts[-1]-ts[0],Iavg=-Is.mean(),
            V_at_10pct=np.interp(0.1*q,np.cumsum(np.r_[0,np.diff(ts)*(-Is[1:])])/3600,Vs) if q>0 else np.nan,
            Qc=qc))
df=pd.DataFrame(rows)
df.to_csv('cycles_raw.csv',index=False)
print(df.groupby('cell').size())
print(df.describe().T[['count','min','50%','max']])
