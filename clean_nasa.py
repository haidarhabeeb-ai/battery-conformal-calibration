"""NASA cells: normalise capacity (SOH = capacity / mean of first five discharges); no spike removal.
Usage: python3 -I clean_nasa.py nasa_cycles_raw.csv nasa_clean.csv"""
import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1]); out = []
for c, g in d.groupby('cell'):
    g = g.sort_values('idx').reset_index(drop=True).copy()
    g['k'] = np.arange(1, len(g) + 1); g['Q0'] = g.Qd.iloc[:5].mean(); g['SOH'] = g.Qd / g.Q0
    out.append(g[['cell', 'k', 'Qd', 'Q0', 'SOH', 'Vmean']])
pd.concat(out).to_csv(sys.argv[2], index=False)
