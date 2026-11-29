"""Cell-grouped conformal variants.  usage: DS=calce|nasa python3 -I conformal_new.py <in.csv> <resdir>
Reads <resdir>/preds_fc.csv (written by analysis.py).  Writes <resdir>/conformal_new.json"""
import json, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings('ignore')
RES = sys.argv[2]; DS = os.environ.get('DS', 'calce')
HS = {'calce': [25, 50, 100], 'nasa': [5, 10, 20]}[DS]
ALPHA = 0.10; SEED = 20261123
D = pd.read_csv(RES + '/preds_fc.csv'); CELLS = sorted(D.cell.unique())
XC = [c for c in D.columns if c.startswith('f_')]
def mk(name):
    if name == 'gbm': return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=250, min_samples_leaf=15, random_state=SEED)
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
def qh(res, a=ALPHA):
    res = np.asarray(res); n = len(res); lev = min(np.ceil((n + 1) * (1 - a)) / n, 1.0)
    return float(np.quantile(res, lev, method='higher'))
def fp(name, tr, te):
    m = mk(name).fit(tr[XC].to_numpy(), (tr.y - tr.s5).to_numpy()); return te.s5.to_numpy() + m.predict(te[XC].to_numpy())
def scale_rate(d, h):   # expected fade over the horizon from the window slope (degradation-rate normaliser)
    return np.abs(d.f_slope30.to_numpy()) * h + 0.002

def aci(ks, y, h, interval_at, gamma, delay=3):
    """Adaptive conformal inference (Gibbs & Candes 2021) with delayed feedback: the realised capacity for the window
    that starts at cycle k becomes known at cycle k+h+delay.  interval_at(i, alpha_t) -> (lo, hi)."""
    n = len(ks); a = ALPHA; lo = np.empty(n); hi = np.empty(n); alphas = np.empty(n); ptr = 0; errs = []
    for i in range(n):
        while ptr < i and ks[ptr] + h + delay <= ks[i]:
            a += gamma * (ALPHA - errs[ptr]); ptr += 1
        a = float(np.clip(a, 1e-3, 0.999)); alphas[i] = a
        lo[i], hi[i] = interval_at(i, a)
        errs.append(float(not (lo[i] <= y[i] <= hi[i])))
    return lo, hi
rows = []
for name in ['gbm', 'ridge']:
  for h in HS:
    d = D[D.h == h].reset_index(drop=True)
    for c in CELLS:
        tr = d[d.cell != c].reset_index(drop=True); te = d[d.cell == c].reset_index(drop=True)
        if name == 'ridge': p_te = te['p_ridge'].to_numpy()
        else: p_te = te['p_gbm'].to_numpy()
        inner = []   # per inner cell: residual vector, test predictions from the model without that cell
        for c2 in [x for x in CELLS if x != c]:
            t2 = tr[tr.cell != c2]; ca = tr[tr.cell == c2]
            pc = fp(name, t2, ca); pt = fp(name, t2, te)
            inner.append(dict(c2=c2, res=ca.y.to_numpy() - pc, ca=ca, pt=pt))
        R = np.concatenate([i['res'] for i in inner]); A = np.abs(R)
        regs = np.concatenate([i['ca'].regime.to_numpy() for i in inner])
        ca_all = pd.concat([i['ca'] for i in inner])
        y = te.y.to_numpy(); out = {}
        # M0 pooled split (cell-aware calibration)
        q = qh(A); out['cell-split'] = (p_te - q, p_te + q)
        # M0r Mondrian by regime
        qr = {r: (qh(A[regs == r]) if (regs == r).sum() > 20 else q) for r in ['<0.80', '0.80-0.90', '>0.90']}
        qv = te.regime.map(qr).to_numpy(); out['cell-split+regime'] = (p_te - qv, p_te + qv)
        # M1 grouped CV+ (jackknife+ with cells as folds)
        lo = np.empty(len(te)); hi = np.empty(len(te))
        PT = np.concatenate([np.tile(i['pt'], (len(i['res']), 1)) for i in inner])   # n x m
        low = PT - np.abs(R)[:, None]; up = PT + np.abs(R)[:, None]; n = len(R)
        k = int(np.ceil((n + 1) * (1 - ALPHA))); k = min(k, n)
        lo = np.sort(low, axis=0)[n - k]; hi = np.sort(up, axis=0)[k - 1]
        out['grouped CV+'] = (lo, hi)
        # M2 worst-group quantile (max over inner cells of the per-cell 90% quantile)
        qg = max(qh(np.abs(i['res'])) for i in inner); out['worst-group'] = (p_te - qg, p_te + qg)
        # M3 rate-normalised split
        sc_cal = scale_rate(ca_all, h); sc_te = scale_rate(te, h); qn = qh(A / sc_cal)
        out['rate-normalised'] = (p_te - qn * sc_te, p_te + qn * sc_te)
        # M3b rate-normalised + worst-group
        qng = max(qh(np.abs(i['res']) / scale_rate(i['ca'], h)) for i in inner)
        out['rate-norm+worst-group'] = (p_te - qng * sc_te, p_te + qng * sc_te)
        # M4 learned scale (ridge on log|res|), calibrated on the same residuals
        sm = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(ca_all[XC].to_numpy(), np.log(A + 1e-3))
        s_cal = np.exp(sm.predict(ca_all[XC].to_numpy())); s_te = np.exp(sm.predict(te[XC].to_numpy()))
        ql = qh(A / s_cal); out['learned-scale'] = (p_te - ql * s_te, p_te + ql * s_te)
        # ---- online variants: own-cell feedback arrives h+3 cycles after each forecast
        ks = te.k.to_numpy(); As = np.sort(A); nA = len(As)
        def qa(a):   # split quantile at miscoverage a
            lev = min(np.ceil((nA + 1) * (1 - a)) / nA, 1.0); return float(np.quantile(As, lev, method='higher'))
        lowS = np.sort(low, axis=0); upS = np.sort(up, axis=0)
        def cvp(i, a):
            kk = int(min(np.ceil((n + 1) * (1 - a)), n)); return lowS[n - kk, i], upS[kk - 1, i]
        for g in (0.005, 0.01, 0.02, 0.05):
            out[f'ACI(split) g={g}'] = aci(ks, y, h, lambda i, a: (p_te[i] - qa(a), p_te[i] + qa(a)), g)
            out[f'ACI(CV+) g={g}'] = aci(ks, y, h, cvp, g)
        for sc, (l, u) in out.items():
            cov = (y >= l) & (y <= u)
            for rg, cv, w in zip(te.regime, cov, (u - l) * 100):
                rows.append(dict(model=name, h=h, cell=c, scheme=sc, regime=rg, covered=bool(cv), width=float(w)))
CP = pd.DataFrame(rows); CP.to_csv(RES + '/conformal_new_rows.csv', index=False)
summ = {}
for (m, h, sc), g in CP.groupby(['model', 'h', 'scheme']):
    pc = g.groupby('cell').covered.mean()
    summ[f'{m}|{h}|{sc}'] = dict(coverage=float(g.covered.mean()), width=float(g.width.mean()), per_cell=pc.to_dict(),
                                 min_cell=float(pc.min()), mad_cell=float((pc - 0.9).abs().mean()),
                                 per_regime=g.groupby('regime').covered.mean().to_dict())
json.dump(summ, open(RES + '/conformal_new.json', 'w'), indent=1)
t = CP.groupby(['model', 'h', 'scheme']).agg(cov=('covered', 'mean'), w=('width', 'mean')).reset_index()
pm = CP.groupby(['model', 'h', 'scheme', 'cell']).covered.mean().groupby(['model', 'h', 'scheme']).agg(mincell='min', mad=lambda x: (x - .9).abs().mean())
t = t.merge(pm.reset_index(), on=['model', 'h', 'scheme'])
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
print(t[(t.model == 'gbm') & t.scheme.isin(['cell-split','grouped CV+','worst-group','ACI(CV+) g=0.005','ACI(CV+) g=0.01','ACI(CV+) g=0.02','ACI(CV+) g=0.05'])].round(3).to_string(index=False))
