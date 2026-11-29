"""Read CALCE CS2_35-38 xlsx files -> one parquet per cell (raw time series)."""
import glob, os, sys, re
import pandas as pd
ROOT = sys.argv[1]; OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
COLS = ['Test_Time(s)','Date_Time','Step_Time(s)','Step_Index','Cycle_Index','Current(A)','Voltage(V)',
        'Charge_Capacity(Ah)','Discharge_Capacity(Ah)','Charge_Energy(Wh)','Discharge_Energy(Wh)','Internal_Resistance(Ohm)']
for cell in ['CS2_35','CS2_36','CS2_37','CS2_38']:
    parts = []
    for f in sorted(glob.glob(f'{ROOT}/{cell}/{cell}/*.xlsx')):
        xl = pd.ExcelFile(f, engine='calamine') if 'calamine' in sys.modules or True else None
        for sh in xl.sheet_names:
            if not sh.startswith('Channel'): continue
            d = xl.parse(sh)
            if 'Date_Time' not in d.columns: continue
            d = d[COLS].copy()
            d['file'] = os.path.basename(f); d['sheet'] = sh
            parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df['Date_Time'] = pd.to_datetime(df['Date_Time'])
    df = df.sort_values(['Date_Time']).reset_index(drop=True)
    df.to_parquet(f'{OUT}/{cell}.parquet')
    print(cell, df.shape, df['Date_Time'].min(), df['Date_Time'].max(), df['file'].nunique(), flush=True)
