"""Cross-cell evaluation of capacity-fade forecasting and RUL on CALCE CS2_35-38.
Outputs: res/preds_fc.csv, res/preds_rul.csv, res/summary.json
All randomness seeded.  Run:  python3 -I analysis.py
"""
import json, os, sys, warnings
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
warnings.filterwarnings('ignore')
IN = sys.argv[1] if len(sys.argv) > 1 else 'cycles_clean.csv'
RES = sys.argv[2] if len(sys.argv) > 2 else 'res'
os.makedirs(RES, exist_ok=True)
SEED = 20261123
DS = os.environ.get('DS', 'calce')
CFG = {'calce': dict(W=30, STEP=5, HS=[25, 50, 100], CUT=350, BLOCK=10),
       'nasa': dict(W=15, STEP=1, HS=[5, 10, 20], CUT=None, BLOCK=10)}[DS]
W, STEP, HS, BLOCK = CFG['W'], CFG['STEP'], CFG['HS'], CFG['BLOCK']      # look-back window, origin spacing, horizons, bootstrap block
ALPHA = 0.10
EOLTH = 0.80
cyc = pd.read_csv(IN)
CELLS = sorted(cyc.cell.unique())

# ---------- series ----------
S, VM, EOL = {}, {}, {}
for c in CELLS:
    g = cyc[cyc.cell == c].sort_values('k')
    S[c] = g.SOH.to_numpy(); VM[c] = g.Vmean.to_numpy()
    sm = pd.Series(S[c]).rolling(5, center=True, min_periods=1).median().to_numpy()
    EOL[c] = int(np.argmax(sm < EOLTH)) + 1      # 1-based cycle of first crossing
CUT = CFG['CUT'] if CFG['CUT'] else int(round(0.65 * np.mean(list(EOL.values()))))
def tgt(s, i):     # smoothed target at 0-based index i (5-point mean)
    return s[max(i - 2, 0):i + 3].mean()

T3 = W // 3
OFFS = [round(W / 3), round(W / 2), W - 5]          # for W = 30: 10, 15, 25 (as in the CALCE run)
def feats(s, vm, i):
    """features from window ending at 0-based index i (inclusive)"""
    w = s[i - W + 1:i + 1]; v = vm[i - W + 1:i + 1]; x = np.arange(W)
    s5 = w[-5:].mean()
    p1 = np.polyfit(x, w, 1); p2 = np.polyfit(x, w, 2)
    res = w - np.polyval(p1, x)
    blk = [w[W - o - 5:W - o].mean() for o in OFFS]
    return [s5, *blk, p1[0], np.polyfit(x[-T3:], w[-T3:], 1)[0], p2[0],
            res.std(), v[-T3:].mean(), v[-T3:].mean() - v[:T3].mean(), i + 1]
FN = ['s5', 's_m10', 's_m15', 's_m30', 'slope30', 'slope10', 'curv30', 'resid_sd', 'vmean10', 'dvmean', 'k']

def dexp(k, a, b, c, d): return a * np.exp(b * k) + c * np.exp(d * k)
def dexp_fit(s, i):
    k = np.arange(1, i + 2, dtype=float); y = s[:i + 1]
    try:
        p, _ = curve_fit(dexp, k, y, p0=[0.2, -0.0005, 0.8, -0.0001],
                         bounds=([-3, -0.05, -3, -0.05], [3, 0.0, 3, 0.02]), maxfev=4000)
        return p
    except Exception:
        return None

# ---------- forecasting table ----------
rows = []
for c in CELLS:
    s, vm = S[c], VM[c]; K = len(s)
    for i in range(W - 1, K - 1 - 2, STEP):       # i = 0-based origin
        f = feats(s, vm, i)
        p = dexp_fit(s, i)
        for h in HS:
            j = i + h
            if j + 2 >= K: continue
            r = dict(cell=c, k=i + 1, h=h, y=tgt(s, j), s5=f[0], persist=f[0])
            r['linear'] = f[0] + f[4] * (h + 2)                      # slope from window; origin mean sits ~2 cycles back
            r['dexp'] = dexp(j + 1, *p) if p is not None else r['linear']
            for n, v in zip(FN, f): r['f_' + n] = v
            rows.append(r)
D = pd.DataFrame(rows)
D['regime'] = pd.cut(D.s5, [-9, 0.8, 0.9, 9], labels=['<0.80', '0.80-0.90', '>0.90']).astype(str)
print('forecast table', D.shape, D.groupby('cell').size().to_dict())

XC = ['f_' + n for n in FN]
def make(name):
    if name == 'ridge': return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == 'gbm': return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=250, min_samples_leaf=15, random_state=SEED)
    if name == 'mlp': return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=800, early_stopping=True,
                                                                      n_iter_no_change=30, random_state=SEED))
ML = ['ridge', 'gbm', 'mlp']
def fitpred(name, tr, te, h):
    """train on rows tr (DataFrame) at horizon h, predict SOH for rows te. Targets are deltas vs s5."""
    tr = tr[tr.h == h]; te = te[te.h == h]
    m = make(name).fit(tr[XC].to_numpy(), (tr.y - tr.s5).to_numpy())
    return te.index.to_numpy(), te.s5.to_numpy() + m.predict(te[XC].to_numpy())

BASE = ['persist', 'linear', 'dexp']
MODELS = BASE + ML
for m in ML: D['p_' + m] = np.nan
for m in BASE: D['p_' + m] = D[m]

# ---------- validation schemes ----------
# (A) LOCO: leave one cell out
for c in CELLS:
    tr = D[D.cell != c]; te = D[D.cell == c]
    for m in ML:
        for h in HS:
            idx, p = fitpred(m, tr, te, h); D.loc[idx, 'p_' + m] = p
# (B) random 5-fold on pooled windows (leaky: neighbouring windows of one cell fall in train and test)
for m in ML: D['r_' + m] = np.nan
kf = KFold(5, shuffle=True, random_state=SEED)
for trn, ten in kf.split(D):
    tr = D.iloc[trn]; te = D.iloc[ten]
    for m in ML:
        for h in HS:
            idx, p = fitpred(m, tr, te, h); D.loc[idx, 'r_' + m] = p
# (C) chronological: train on windows whose target lies in cycles <=350, test on origins >=350 (all cells)
for m in ML: D['t_' + m] = np.nan
trC = D[D.k + D.h <= CUT]; teC = D[D.k >= CUT]
for m in ML:
    for h in HS:
        idx, p = fitpred(m, trC, teC, h); D.loc[idx, 't_' + m] = p
D.to_csv(RES + '/preds_fc.csv', index=False)

def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
def mae(a, b): return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))
rng = np.random.default_rng(SEED)
def block_boot(df, col, B=2000, block=BLOCK):
    """block bootstrap (blocks of 10 consecutive origins within a cell) of RMSE; returns 95% CI"""
    blocks = []
    for c, g in df.groupby('cell'):
        g = g.sort_values('k'); e = (g[col] - g.y).to_numpy() ** 2
        for a in range(0, len(e), block): blocks.append(e[a:a + block])
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(blocks), len(blocks))
        out.append(np.sqrt(np.concatenate([blocks[q] for q in pick]).mean()))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

R = {'cfg': dict(DS=DS, W=W, STEP=STEP, HS=HS, CUT=CUT, BLOCK=BLOCK), 'cells': {c: dict(K=len(S[c]), eol=EOL[c], q0=float(cyc[cyc.cell == c].Q0.iloc[0])) for c in CELLS},
     'n_windows': {int(h): int((D.h == h).sum()) for h in HS}}
acc = {}
for h in HS:
    d = D[D.h == h]
    for m in MODELS:
        e = d['p_' + m] - d.y
        acc[f'loco|{m}|{h}'] = dict(rmse=rmse(d['p_' + m], d.y) * 100, mae=mae(d['p_' + m], d.y) * 100,
                                    ci=[x * 100 for x in block_boot(d, 'p_' + m)],
                                    per_cell={c: rmse(g['p_' + m], g.y) * 100 for c, g in d.groupby('cell')})
    for m in ML:
        acc[f'rand|{m}|{h}'] = dict(rmse=rmse(d['r_' + m], d.y) * 100, mae=mae(d['r_' + m], d.y) * 100)
    dc = d[d.k >= CUT]
    for m in BASE: acc[f'chron|{m}|{h}'] = dict(rmse=rmse(dc['p_' + m], dc.y) * 100, mae=mae(dc['p_' + m], dc.y) * 100)
    for m in ML: acc[f'chron|{m}|{h}'] = dict(rmse=rmse(dc['t_' + m], dc.y) * 100, mae=mae(dc['t_' + m], dc.y) * 100)
    # paired bootstrap of RMSE difference (gbm minus linear) over blocks
    for a, b in [('gbm', 'linear'), ('gbm', 'persist'), ('linear', 'persist')]:
        blocks = []
        for c, g in d.groupby('cell'):
            g = g.sort_values('k'); ea = ((g['p_' + a] - g.y) ** 2).to_numpy(); eb = ((g['p_' + b] - g.y) ** 2).to_numpy()
            for q in range(0, len(g), BLOCK): blocks.append((ea[q:q + BLOCK], eb[q:q + BLOCK]))
        dd = []
        for _ in range(2000):
            pk = rng.integers(0, len(blocks), len(blocks))
            ea = np.concatenate([blocks[q][0] for q in pk]); eb = np.concatenate([blocks[q][1] for q in pk])
            dd.append(100 * (np.sqrt(ea.mean()) - np.sqrt(eb.mean())))
        acc[f'diff|{a}-{b}|{h}'] = dict(mean=100 * (rmse(d['p_' + a], d.y) - rmse(d['p_' + b], d.y)),
                                       ci=[float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))])
R['acc'] = acc

# ---------- regime-wise LOCO error ----------
reg = {}
for h in HS:
    d = D[D.h == h]
    for rg, g in d.groupby('regime'):
        for m in MODELS: reg[f'{h}|{rg}|{m}'] = dict(rmse=rmse(g['p_' + m], g.y) * 100, n=len(g))
R['regime'] = reg

# ---------- conformal intervals ----------
def qhat(res, alpha):
    n = len(res); lev = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(res, lev, method='higher'))
CP = {}
CPROWS = []
for m in ['gbm', 'linear']:
    for h in HS:
        d = D[D.h == h]
        for c in CELLS:
            tr = d[d.cell != c]; te = d[d.cell == c]
            # (i) cell-aware calibration: inner leave-one-cell-out among the 3 training cells
            inner = []
            for c2 in [x for x in CELLS if x != c]:
                tr2 = tr[tr.cell != c2]; ca = tr[tr.cell == c2]
                if m == 'linear': p = ca.linear.to_numpy()
                else: _, p = fitpred(m, tr2, ca, h)
                inner.append(pd.DataFrame(dict(res=np.abs(ca.y.to_numpy() - p), regime=ca.regime.to_numpy())))
            cal = pd.concat(inner)
            pte = te['p_' + m].to_numpy()
            q_g = qhat(cal.res.to_numpy(), ALPHA)
            q_r = {rg: qhat(cal.res[cal.regime == rg].to_numpy(), ALPHA) if (cal.regime == rg).sum() > 20 else q_g
                   for rg in ['<0.80', '0.80-0.90', '>0.90']}
            # (ii) random-split calibration on pooled training windows (ignores cell structure)
            idx = rng.permutation(len(tr)); ntr = int(0.6 * len(tr))
            trn, cal2 = tr.iloc[idx[:ntr]], tr.iloc[idx[ntr:]]
            if m == 'linear': p2 = cal2.linear.to_numpy()
            else: _, p2 = fitpred(m, trn, cal2, h)
            q_naive = qhat(np.abs(cal2.y.to_numpy() - p2), ALPHA)
            for scheme, qv in [('cell-aware', np.full(len(te), q_g)), ('cell-aware+regime', te.regime.map(q_r).to_numpy()),
                               ('random-split', np.full(len(te), q_naive))]:
                cov = np.abs(te.y.to_numpy() - pte) <= qv
                for rg, cv, wv in zip(te.regime, cov, qv):
                    CPROWS.append(dict(model=m, h=h, cell=c, scheme=scheme, regime=rg, covered=bool(cv), width=2 * wv * 100))
CPD = pd.DataFrame(CPROWS)
CPD.to_csv(RES + '/conformal_rows.csv', index=False)
R['conformal'] = {}
for (m, h, sc), g in CPD.groupby(['model', 'h', 'scheme']):
    R['conformal'][f'{m}|{h}|{sc}'] = dict(coverage=float(g.covered.mean()), width=float(g.width.mean()),
                                           per_cell={c: float(x.covered.mean()) for c, x in g.groupby('cell')},
                                           per_regime={r: float(x.covered.mean()) for r, x in g.groupby('regime')})

# ---------- RUL ----------
rr = []
for c in CELLS:
    s, vm = S[c], VM[c]; e = EOL[c]
    for i in range(W - 1, e - 2, STEP):
        f = feats(s, vm, i); p = dexp_fit(s, i)
        rul = e - (i + 1)
        sl = f[4]
        lin = np.clip((f[0] - EOLTH) / (-sl), 0, 1500) if sl < -1e-6 else 1500.0
        de = 1500.0
        if p is not None:
            kk = np.arange(i + 2, i + 1502); vals = dexp(kk, *p); hit = np.where(vals < EOLTH)[0]
            de = float(hit[0] + 1) if len(hit) else 1500.0
        r = dict(cell=c, k=i + 1, eol=e, rul=rul, life_frac=(i + 1) / e, linear=lin, dexp=de)
        for n, v in zip(FN, f): r['f_' + n] = v
        rr.append(r)
RU = pd.DataFrame(rr)
for m in ['ridge', 'gbm']: RU['p_' + m] = np.nan
for c in CELLS:
    tr = RU[RU.cell != c]; te = RU[RU.cell == c]
    for m in ['ridge', 'gbm']:
        mod = make(m).fit(tr[XC].to_numpy(), np.log1p(tr.rul.to_numpy()))
        RU.loc[te.index, 'p_' + m] = np.expm1(mod.predict(te[XC].to_numpy()))
RU['p_linear'] = RU.linear; RU['p_dexp'] = RU.dexp
RU['p_mean_eol'] = np.nan   # naive: average EOL of the other cells minus current cycle
for c in CELLS:
    me = np.mean([EOL[x] for x in CELLS if x != c]); m_ = RU.cell == c
    RU.loc[m_, 'p_mean_eol'] = np.clip(me - RU.loc[m_, 'k'], 0, None)
RU.to_csv(RES + '/preds_rul.csv', index=False)
RU['bin'] = pd.cut(RU.life_frac, [0, .25, .5, .75, 1.0], labels=['0-25%', '25-50%', '50-75%', '75-100%']).astype(str)
rul = {}
for m in ['p_mean_eol', 'p_linear', 'p_dexp', 'p_ridge', 'p_gbm']:
    rul[m] = dict(mae=mae(RU[m], RU.rul), rmse=rmse(RU[m], RU.rul), n=len(RU),
                  per_cell={c: mae(g[m], g.rul) for c, g in RU.groupby('cell')},
                  per_bin={b: mae(g[m], g.rul) for b, g in RU.groupby('bin')},
                  within25=float((np.abs(RU[m] - RU.rul) <= 0.25 * RU.rul.clip(lower=1)).mean()))
R['rul'] = rul
R['rul_bins_n'] = RU.groupby('bin').size().to_dict()
json.dump(R, open(RES + '/summary.json', 'w'), indent=1, default=float)
print('done')
