"""V2 (delta-from-yesterday). Primary DENS=0.5*(snaive+HGB(delta))+0.5*Ridge, declared before test. Carbon-aware scheduling on EIA-930 hourly CO2 intensity (consumed electricity), one region per process.
PROTOCOL FIXED BEFORE SEEING RESULTS:
  train origins 2018-07-08..2022-12-31 (every 6 h), validation/conformal calibration 2023 (every 3 h),
  test 2024-01-01..2026-10-31 (every 3 h), horizon 1..48 h, origin lags only, day-ahead demand forecast known.
  Primary method: ENS = 0.5*HGB + 0.5*Ridge (specified before running). Conformal-UB = HGB + per-horizon 90% abs-residual quantile.
"""
import sys, json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

reg, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
H = 48; LAGS = [0, 1, 2, 3, 6, 12, 24, 48, 168]
d = pd.read_pickle(src).drop_duplicates('t').set_index('t').sort_index()
d.index = pd.to_datetime(d.index)
d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq='h'))
for c in d.columns: d[c] = pd.to_numeric(d[c], errors='coerce')
d = d.loc['2018-07-02':]
ci = d['ci'].where(d['ci'].between(0.01, 2.5))
ci = ci.interpolate(limit=3)           # fill only short gaps in inputs
ciN = ci.values; n = len(d); idx = d.index
ng = d['ng'].where(d['ng'] > 100)
shares = np.column_stack([(d[c].clip(lower=0) / ng).values for c in ('coal', 'gas', 'nuc', 'hydro', 'sun', 'wind') if c in d.columns])
dem = d['dem'].values; dfc = d['dfc'].where(d['dfc'] > 100).values
dfc24 = pd.Series(dfc).rolling(24, min_periods=12).mean().values
hr = idx.hour.values; dow = idx.dayofweek.values; mon = idx.month.values
s24 = pd.Series(ciN).rolling(24, min_periods=12)
m24, sd24 = s24.mean().values, s24.std().values

def build(a, b, step):
    sel = np.where((idx >= pd.Timestamp(a)) & (idx < pd.Timestamp(b)) & (hr % step == 0))[0]
    sel = sel[(sel >= 168) & (sel + H < n)]
    h = np.arange(1, H + 1)
    T = sel[:, None] + h[None, :]
    O = np.repeat(sel[:, None], H, 1)
    F = [np.repeat(h[None, :], len(sel), 0)]
    for l in LAGS: F.append(ciN[O - l])
    F += [m24[O], sd24[O], dem[O]]
    for k in range(shares.shape[1]): F.append(shares[O, k])
    k24 = np.ceil(h / 24).astype(int)[None, :]
    F += [ciN[T - 24 * k24], ciN[T - 168], dfc[T], dfc[T] - dfc24[O], hr[T], dow[T], mon[T], dfc[T - 24 * k24], dfc[T] - dfc[T - 24 * k24], dem[T - 24 * k24]]
    X = np.stack(F, -1).reshape(-1, len(F))
    Y = ciN[T]  # NOTE: targets use interpolated series only for short gaps
    Yraw = ci.values[T]
    SN = ciN[T - 24 * k24]
    return X, Y, sel, Yraw, SN

Xf, Yf, Of, _, SNf = build('2018-07-08', '2023-01-01', 6)
Xc, Yc, Oc, _, SNc = build('2023-01-01', '2024-01-01', 3)
Xt, Yt, Ot, _, SNt = build('2024-01-01', '2026-11-01', 3)
mf = np.isfinite(Yf.reshape(-1))
pt = HGB(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, random_state=0).fit(Xf[mf], Yf.reshape(-1)[mf])
dm = np.isfinite(Yf.reshape(-1)) & np.isfinite(SNf.reshape(-1))
dhgb = HGB(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, random_state=0).fit(Xf[dm], (Yf - SNf).reshape(-1)[dm])
rdg = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10)).fit(Xf[mf], Yf.reshape(-1)[mf])
def preds(X, n_o, SN):
    ph = pt.predict(X); pr = rdg.predict(X); sn = SN.reshape(-1)
    pd_ = sn + dhgb.predict(X)
    persist = X[:, 1]
    sh = lambda a: a.reshape(n_o, H)
    return {'persist': sh(persist), 'snaive': sh(sn), 'ridge': sh(pr), 'hgb': sh(ph), 'ens': sh(0.5 * ph + 0.5 * pr), 'dhgb': sh(pd_), 'dens': sh(0.5 * pd_ + 0.5 * pr)}
Pc = preds(Xc, len(Oc), SNc); Pt = preds(Xt, len(Ot), SNt)
# conformal quantile per horizon on 2023 (hgb)
q = np.zeros(H)
for j in range(H):
    r = np.abs(Yc[:, j] - Pc['hgb'][:, j]); r = r[np.isfinite(r)]
    k = int(np.ceil((len(r) + 1) * 0.9)); q[j] = np.sort(r)[min(k, len(r)) - 1]
Pt['hgb_conf_ub'] = Pt['hgb'] + q[None, :]
# valid test origins: all 48 targets observed (no interpolated target gaps)
Ytraw = ci.values[Ot[:, None] + np.arange(1, H + 1)[None, :]]
ok = np.isfinite(Ytraw).all(1)
for _k, _v in Pt.items(): ok &= np.isfinite(_v).all(1)
Yt_ = Ytraw[ok]; P_ = {k: v[ok] for k, v in Pt.items()}; O_ = Ot[ok]
cov = float(np.mean(np.abs(Yt_ - P_['hgb']) <= q[None, :]))
mean_ci = float(np.nanmean(Yt_))
mae = {k: float(np.mean(np.abs(Yt_ - v))) for k, v in P_.items() if k != 'hgb_conf_ub'}
days = np.array([int(pd.Timestamp(idx[o]).strftime('%Y%m%d')) for o in O_])
ud, inv = np.unique(days, return_inverse=True)
rng = np.random.default_rng(0)
def run(L, W, kind, P):
    P = P[:, :W]
    if kind == 'contig':
        cs = np.cumsum(np.pad(P, ((0, 0), (1, 0))), 1); sc = cs[:, L:] - cs[:, :-L]; st = sc.argmin(1)
        ch = st[:, None] + np.arange(L)[None, :]
    else:
        ch = np.argsort(P, 1)[:, :L]
    return np.take_along_axis(Yt_[:, :W], ch, 1).sum(1)
res = {}
for L in (2, 6):
    for W in (24, 48):
        for kind in ('contig', 'susp'):
            now = Yt_[:, :L].sum(1)
            orc = np.sort(Yt_[:, :W], 1)[:, :L].sum(1) if kind == 'susp' else run(L, W, 'contig', Yt_)
            em = {'now': now, 'oracle': orc}
            for k, v in P_.items(): em[k] = run(L, W, kind, v)
            dsum = {k: np.bincount(inv, weights=v, minlength=len(ud)) for k, v in em.items()}
            def boot(a, b, reps=1000):
                idxs = rng.integers(0, len(ud), (reps, len(ud)))
                A = dsum[a][idxs].sum(1); B = dsum[b][idxs].sum(1); N = dsum['now'][idxs].sum(1)
                dd = (A - B) / N   # positive = b better (less emissions)
                return [float(dd.mean()), float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
            tot = {k: float(v.sum()) for k, v in em.items()}
            res[f'L{L}_W{W}_{kind}'] = {
                'savings_vs_now': {k: 1 - tot[k] / tot['now'] for k in tot},
                'regret_vs_oracle': {k: tot[k] / tot['oracle'] - 1 for k in tot},
                'paired': {'ens_vs_hgb': boot('hgb', 'ens'), 'ens_vs_ridge': boot('ridge', 'ens'), 'dens_vs_ens': boot('ens', 'dens'), 'dens_vs_snaive': boot('snaive', 'dens'), 'dens_vs_hgb': boot('hgb', 'dens'), 'dens_vs_ridge': boot('ridge', 'dens'), 'dhgb_vs_snaive': boot('snaive', 'dhgb'),
                           'confub_vs_hgb': boot('hgb', 'hgb_conf_ub'), 'hgb_vs_ridge': boot('ridge', 'hgb')}}
json.dump({'region': reg, 'n_train_rows': int(mf.sum()), 'n_test_origins': int(ok.sum()), 'mean_ci_test': mean_ci,
           'coverage90_test': cov, 'mae': mae, 'nmae_pct': {k: 100 * v / mean_ci for k, v in mae.items()}, 'results': res},
          open(out, 'w'), indent=1)
print(reg, 'v2 done', int(ok.sum()), 'test origins; MAE%', {k: round(100 * v / mean_ci, 1) for k, v in mae.items()}, 'cov', round(cov, 3), flush=True)
