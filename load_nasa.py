"""Read NASA PCoE battery files B0005/6/7/18 -> nasa_cycles_raw.csv (one row per discharge).
Usage: python3 -I load_nasa.py <dir with B00xx.mat>"""
import sys, numpy as np, pandas as pd, scipy.io as sio
root = sys.argv[1]
rows = []
for cell in ['B0005', 'B0006', 'B0007', 'B0018']:
    m = sio.loadmat(f'{root}/{cell}.mat', struct_as_record=False, squeeze_me=True)[cell]
    k = 0
    for c in m.cycle:
        if c.type != 'discharge': continue
        d = c.data
        t = np.atleast_1d(d.Time).astype(float); I = np.atleast_1d(d.Current_measured).astype(float); V = np.atleast_1d(d.Voltage_measured).astype(float)
        T = np.atleast_1d(d.Temperature_measured).astype(float)
        k += 1
        qint = np.trapezoid(-I, t) / 3600 if len(t) > 2 else np.nan
        rows.append(dict(cell=cell, idx=k, Qd=float(np.atleast_1d(d.Capacity)[0]), Qint=qint, Vend=V[-1], Vmean=V.mean(),
                         dur=t[-1] - t[0], Iavg=-I.mean(), Tmean=T.mean(), Tamb=float(c.ambient_temperature)))
df = pd.DataFrame(rows); df.to_csv('nasa_cycles_raw.csv', index=False)
print(df.groupby('cell').agg(n=('Qd', 'size'), q0=('Qd', lambda x: x.iloc[:5].mean()), qend=('Qd', lambda x: x.iloc[-5:].mean()),
      vend=('Vend', 'median'), iavg=('Iavg', 'median'), tamb=('Tamb', 'median'), dur=('dur', 'median')).round(3))
print((df.Qd - df.Qint).abs().groupby(df.cell).median().round(4))
