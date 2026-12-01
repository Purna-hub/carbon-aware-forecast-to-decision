"""Annual-refit sensitivity: for each test year Y in 2024, 2025, 2026 the models are refit on origins whose targets end before 1 January of Y
(the information a deployed system refitted each January would have), and the year's origins are predicted. Same features, same models, same availability rules
as the main analysis; only the training cut-off moves. Usage: python run_annual.py REGION data.pkl out.json [--primary lgbm] [--bat]"""
import sys, json, time, argparse, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
import lightgbm as lgb
from cac import *
ap = argparse.ArgumentParser(); ap.add_argument('region'); ap.add_argument('src'); ap.add_argument('out'); ap.add_argument('--primary', default='lgbm'); ap.add_argument('--bat', action='store_true'); A = ap.parse_args()
t0 = time.time(); S = Series(load_region(A.src), 'eia', 'eia', A.bat)
CLS = {'etl': (1, 12, 'contig'), 'batch': (4, 24, 'contig'), 'train': (8, 48, 'susp')}; ALPHA = 0.25
Ps, Ys, Os = [], [], []
for Y in (2024, 2025, 2026):
    sel_tr = S.origins('2018-07-08', f'{Y}-01-01', 6, end_strict=f'{Y}-01-01', labels_released_by=FIT_TIMES[f'annual{Y}'])
    Xtr, Ytr, SNtr = S.build(sel_tr)
    KEEP = np.array([len(np.unique(Xtr[:, j][np.isfinite(Xtr[:, j])])) >= 2 for j in range(Xtr.shape[1])]); Xtr = Xtr[:, KEEP]
    yt = Ytr.reshape(-1); sn_t = SNtr.reshape(-1); m_all = np.isfinite(yt); m_res = m_all & np.isfinite(sn_t)
    mdl = {'hgb': HGB(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, random_state=0).fit(Xtr[m_all], yt[m_all]),
           'dhgb': HGB(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, random_state=0).fit(Xtr[m_res], (yt - sn_t)[m_res]),
           'ridge': make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10)).fit(Xtr[m_all], yt[m_all]),
           'lgbm': lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=50, n_jobs=2, random_state=0, verbose=-1).fit(Xtr[m_all], yt[m_all])}
    sel = S.origins(FIT_TIMES[f'annual{Y}'], f'{Y + 1}-01-01' if Y < 2026 else '2026-11-01', 3)
    X, Yv, SN = S.build(sel); n = len(sel); X1 = X[:, 1].copy(); X = X[:, KEEP]; sh = lambda a: np.asarray(a).reshape(n, H)
    p = {k: sh(mdl[k].predict(X)) for k in ('hgb', 'ridge', 'lgbm')}; sn = SN.reshape(n, H); dh = sn + sh(mdl['dhgb'].predict(X))
    Ps.append({'persist': sh(X1), 'snaive': sn, 'ridge': p['ridge'], 'hgb': p['hgb'], 'lgbm': p['lgbm'], 'ens': 0.5 * p['hgb'] + 0.5 * p['ridge'], 'dhgb': dh, 'dens': 0.5 * dh + 0.5 * p['ridge']})
    Ys.append(Yv.reshape(n, H)); Os.append(sel)
P = {k: np.vstack([p[k] for p in Ps]) for k in Ps[0]}; Y = np.vstack(Ys); O = np.concatenate(Os)
ok = np.isfinite(Y).all(1)
for v in P.values(): ok &= np.isfinite(v).all(1)
P = {k: v[ok] for k, v in P.items()}; Y = Y[ok]; O = O[ok]; METH = list(P)
res = {'now': np.zeros(len(Y)), 'oracle': np.zeros(len(Y))}
for m in METH: res[m] = np.zeros(len(Y))
for name, (L, W, kind) in CLS.items():
    e, _, _ = evaluate(pick_now(len(Y), L, W), Y, L, ALPHA); res['now'] += e
    e, _, _ = evaluate(schedule(Y, L, W, kind, ALPHA), Y, L, ALPHA); res['oracle'] += e
    for m in METH:
        e, _, _ = evaluate(schedule(P[m], L, W, kind, ALPHA), Y, L, ALPHA); res[m] += e
tot = {k: float(v.sum()) for k, v in res.items()}; mci = float(np.nanmean(Y))
ud, inv = np.unique(S.dayord[O], return_inverse=True); ds = {k: np.bincount(inv, weights=v, minlength=len(ud)) for k, v in res.items()}
out = {'region': A.region, 'protocol': 'annual refit', 'n_eval_origins': int(ok.sum()), 'mean_ci': mci,
       'mix': {'sav': {k: 1 - tot[k] / tot['now'] for k in tot}, 'paired_B7': {f'{b}_vs_snaive': block_boot(ds, 'snaive', b, 7) for b in ('ridge', 'hgb', 'lgbm', 'ens', 'dhgb', 'dens')}},
       'nmae_pct': {k: 100 * float(np.mean(np.abs(Y - v))) / mci for k, v in P.items()}, 'ranking': {k: {'W24': rank_metrics(v, Y, 24), 'W48': rank_metrics(v, Y, 48)} for k, v in P.items() if k != 'persist'}}
json.dump(out, open(A.out, 'w'), indent=1); print(A.region, 'annual done', {k: round(100 * v, 2) for k, v in out['mix']['sav'].items()}, round(time.time() - t0), 's', flush=True)
