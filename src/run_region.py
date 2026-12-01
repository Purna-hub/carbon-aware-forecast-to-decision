"""Carbon-aware scheduling experiment, release-time protocol.
Usage: python run_region.py REGION data.pkl out.json {val2020|val2021|val2022|test} [--primary M] [--ci eia|lag1|legacy] [--df eia|dayahead|relaxed] [--light] [--bat]
 valY : train on targets < Y-01-01, evaluate on year-Y origins (target-level split); expanding-window folds used ONLY to select the primary method.
 test : train on targets < 2023-01-01, calibrate on 2023, evaluate on 2024-01-01..2026-10-31 origins; plus a forward check on 2026-11-03.. (never used before).
"""
import sys, json, time, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB, ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
import lightgbm as lgb
from cac import *

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('region'); ap.add_argument('src'); ap.add_argument('out')
ap.add_argument('stage', help='val2020 | val2021 | val2022 | test')
ap.add_argument('--primary', default='lgbm'); ap.add_argument('--ci', default='eia', choices=['eia', 'lag1', 'legacy'])
ap.add_argument('--df', default='eia', choices=['eia', 'dayahead', 'relaxed']); ap.add_argument('--light', action='store_true'); ap.add_argument('--bat', action='store_true')
A = ap.parse_args()
reg, src, out, stage, primary = A.region, A.src, A.out, A.stage, A.primary
t0 = time.time()
S = Series(load_region(src), A.ci, A.df, A.bat)
if stage.startswith('val'):
    Yv = int(stage[3:])
    FIT_T = FIT_TIMES[f'val{Yv}']
    sel_tr = S.origins('2018-07-08', f'{Yv}-01-01', 6, end_strict=f'{Yv}-01-01', labels_released_by=FIT_T)
    sets = {'eval': S.origins(FIT_T, f'{Yv + 1}-01-01', 3, end_strict=f'{Yv + 1}-01-01')}
else:
    FIT_T = FIT_TIMES['test']
    sel_tr = S.origins('2018-07-08', '2023-01-01', 6, end_strict='2023-01-01', labels_released_by=FIT_T)
    sets = {'cal': S.origins(FIT_T, '2024-01-01', 3, end_strict='2024-01-01', labels_released_by='2024-01-01'),
            'eval': S.origins('2024-01-01', '2026-11-01', 3),
            'fwd': S.origins('2026-11-03', '2027-01-01', 3)}
Xtr, Ytr, SNtr = S.build(sel_tr)
KEEP = np.array([len(np.unique(Xtr[:, j][np.isfinite(Xtr[:, j])])) >= 2 for j in range(Xtr.shape[1])])   # drop constant / all-missing columns (e.g. a fuel a region does not report)
Xtr = Xtr[:, KEEP]
yt = Ytr.reshape(-1); sn_t = SNtr.reshape(-1)
m_all = np.isfinite(yt); m_res = m_all & np.isfinite(sn_t)
rng = np.random.default_rng(0)
sub = np.where(m_all)[0]; sub = rng.choice(sub, min(150000, len(sub)), replace=False)
imp = lambda est: make_pipeline(SimpleImputer(strategy='median'), est)
models = {}
models['hgb'] = HGB(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, random_state=0).fit(Xtr[m_all], yt[m_all])
models['dhgb'] = HGB(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, random_state=0).fit(Xtr[m_res], (yt - sn_t)[m_res])
models['ridge'] = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10)).fit(Xtr[m_all], yt[m_all])
models['lgbm'] = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                   min_child_samples=50, n_jobs=2, random_state=0, verbose=-1).fit(Xtr[m_all], yt[m_all])
models['et'] = imp(ExtraTreesRegressor(n_estimators=60, min_samples_leaf=20, max_features=0.5, n_jobs=2, random_state=0)).fit(Xtr[sub], yt[sub])
models['rf'] = imp(RandomForestRegressor(n_estimators=60, min_samples_leaf=20, max_features=0.33, n_jobs=2, random_state=0)).fit(Xtr[sub], yt[sub])
models['q90'] = HGB(loss='quantile', quantile=0.9, max_iter=250, learning_rate=0.06, max_leaf_nodes=31, random_state=0).fit(Xtr[m_all], yt[m_all])
t_fit = time.time() - t0


def predict(sel):
    X, Y, SN = S.build(sel); n = len(sel)
    X1 = X[:, 1].copy(); X = X[:, KEEP]
    sh = lambda a: np.asarray(a).reshape(n, H)
    p = {k: sh(models[k].predict(X)) for k in ('hgb', 'ridge', 'lgbm', 'et', 'rf')}
    sn = SN.reshape(n, H)
    p['dhgb'] = sn + sh(models['dhgb'].predict(X))
    P = {'persist': sh(X1), 'snaive': sn, 'ridge': p['ridge'], 'hgb': p['hgb'], 'lgbm': p['lgbm'],
         'et': p['et'], 'rf': p['rf'], 'ens': 0.5 * p['hgb'] + 0.5 * p['ridge'], 'dhgb': p['dhgb'], 'dens': 0.5 * p['dhgb'] + 0.5 * p['ridge'],
         'q90': sh(models['q90'].predict(X))}
    return P, Y.reshape(n, H)


METH = ['persist', 'snaive', 'ridge', 'hgb', 'lgbm', 'et', 'rf', 'ens', 'dhgb', 'dens']
CLS = {'etl': (1, 12, 'contig'), 'batch': (4, 24, 'contig'), 'train': (8, 48, 'susp')}
ALPHA = 0.25


def valid(P, Y):
    ok = np.isfinite(Y).all(1)
    for v in P.values(): ok &= np.isfinite(v).all(1)
    return ok


def mix(P, Y, methods, alpha=ALPHA, classes=CLS, with_oracle=True):
    """Per-class and combined emissions for each method. Returns (em dict per class per method (n,), details)."""
    res = {'now': np.zeros(len(Y)), 'oracle': np.zeros(len(Y))}
    for m in methods: res[m] = np.zeros(len(Y))
    det = {}
    for name, (L, W, kind) in classes.items():
        e_now, _, _ = evaluate(pick_now(len(Y), L, W), Y, L, alpha)
        res['now'] += e_now
        det[name] = {'now_em': float(e_now.sum()), 'L': L}
        e_or, i_or, w_or = evaluate(schedule(Y, L, W, kind, alpha), Y, L, alpha)
        res['oracle'] += e_or
        det[name]['oracle'] = {'sav': 1 - float(e_or.sum() / e_now.sum()), 'intr': float(i_or.mean()), 'wait': float(w_or.mean())}
        for m in methods:
            e, i, w = evaluate(schedule(P[m], L, W, kind, alpha), Y, L, alpha)
            res[m] += e
            det[name][m] = {'sav': 1 - float(e.sum() / e_now.sum()), 'intr': float(i.mean()), 'wait': float(w.mean())}
    return res, det


result = {'region': reg, 'stage': stage, 'ci_mode': A.ci, 'df_mode': A.df, 'battery': S.use_bat, 'features': [n for n, k in zip(S.feature_names(), KEEP) if k], 'n_train_rows': int(m_all.sum()), 'fit_seconds': t_fit}
P, Y = predict(sets['eval']); ok = valid(P, Y)
P = {k: v[ok] for k, v in P.items()}; Y = Y[ok]; O = sets['eval'][ok]
mean_ci = float(np.nanmean(Y))
result.update({'n_eval_origins': int(ok.sum()), 'mean_ci': mean_ci,
               'mae': {k: float(np.mean(np.abs(Y - v))) for k, v in P.items() if k != 'q90'},
               'rmse': {k: float(np.sqrt(np.mean((Y - v) ** 2))) for k, v in P.items() if k != 'q90'}})
result['nmae_pct'] = {k: 100 * v / mean_ci for k, v in result['mae'].items()}
res, det = mix(P, Y, METH)
tot = {k: float(v.sum()) for k, v in res.items()}
result['mix'] = {'sav': {k: 1 - tot[k] / tot['now'] for k in tot}, 'classes': det}

if stage.startswith('val'):
    json.dump(result, open(out, 'w'), indent=1); print(reg, 'val done', int(ok.sum()), {k: round(100 * v, 2) for k, v in result['mix']['sav'].items()}, round(time.time() - t0), 's', flush=True); sys.exit()

# ------------------------------- test stage -------------------------------
dayidx = S.dayord[O]; ud, inv = np.unique(dayidx, return_inverse=True)
dsum = lambda e: np.bincount(inv, weights=e, minlength=len(ud))
result['ranking'] = {k: {'W24': rank_metrics(v, Y, 24), 'W48': rank_metrics(v, Y, 48)} for k, v in P.items() if k not in ('q90',)}
# per-day aggregates for block-bootstrap association analysis (ranking agreement / error versus saving)
daily = {'dayord': ud, 'cnt': np.bincount(inv, minlength=len(ud)).astype(float)}
for k, v in P.items():
    if k == 'q90': continue
    sp24, kt24 = rank_per_origin(v, Y, 24); sp48, kt48 = rank_per_origin(v, Y, 48)
    daily[f'rho24_{k}'] = np.bincount(inv, weights=sp24, minlength=len(ud)); daily[f'rho48_{k}'] = np.bincount(inv, weights=sp48, minlength=len(ud))
    daily[f'ae_{k}'] = np.bincount(inv, weights=np.abs(Y - v).mean(1), minlength=len(ud))
jobhours = sum(c[0] for c in CLS.values()) * len(Y)
result['mix'].update({'em_total': tot, 'job_hours': jobhours})
ds = {k: dsum(v) for k, v in res.items()}
others = [m for m in METH if m not in ('persist', 'snaive')]
comp = {}
for a in ['snaive'] + others:
    for b in others + ['oracle']:
        if a != b and b != 'oracle': comp[f'{b}_vs_{a}'] = block_boot(ds, a, b, 7)
result['mix']['paired_B7'] = comp
result['mix']['block_sensitivity'] = {f'B{B}': block_boot(ds, 'snaive', primary, B) for B in (1, 2, 7, 14, 28)}
for k, v in ds.items(): daily[f'em_{k}'] = v
np.savez_compressed(out.replace('.json', '_daily.npz'), **daily)
if A.light:
    json.dump(result, open(out, 'w'), indent=1); print(reg, 'test(light) done', int(ok.sum()), {k: round(100 * v, 2) for k, v in result['mix']['sav'].items()}, round(time.time() - t0), 's', flush=True); sys.exit()
result['mix']['primary'] = primary

# ---- conformal: static vs rolling vs adaptive, applied to the primary forecaster ----
Pc, Yc = predict(sets['cal']); okc = valid(Pc, Yc)
base = primary
Rc = np.where(okc[:, None], np.abs(Yc - Pc[base]), np.nan)
Rt_full, Yt_full = None, None
Pt_all, Yt_all = predict(sets['eval'])
okt = valid(Pt_all, Yt_all)
Rt = np.where(okt[:, None], np.abs(Yt_all - Pt_all[base]), np.nan)
Tc = S.idx[sets['cal']].values.astype('datetime64[h]').astype(np.int64); Tt = S.idx[sets['eval']].values.astype('datetime64[h]').astype(np.int64)
alpha_c = 0.1; nT = len(Rt)
q_static, q_roll, q_aci = conformal_quantiles(S, sets['cal'], sets['eval'], Rc, Rt, alpha_c)
UB = {'static': Pt_all[base] + q_static[None, :], 'rolling': Pt_all[base] + q_roll, 'adaptive': Pt_all[base] + q_aci}
conf = {}
for nm, q in (('static', np.repeat(q_static[None, :], nT, 0)), ('rolling', q_roll), ('adaptive', q_aci)):
    cov = (Rt <= q)[okt]
    conf[nm] = {'coverage_marginal': float(cov.mean()), 'coverage_by_h': cov.mean(0).tolist(), 'coverage_trajectory': float(cov.all(1).mean()),
                'mean_halfwidth': float(np.nanmean(q[okt]))}
# yearly drift of static coverage
yr = S.idx[sets['eval']].year.values[okt]
conf['static']['coverage_by_year'] = {int(y): float((Rt <= q_static[None, :])[okt][yr == y].mean()) for y in np.unique(yr)}
qrs = (Pt_all['q90'] >= Yt_all)[okt]
conf['quantile_gb90'] = {'coverage_marginal': float(qrs.mean()), 'coverage_trajectory': float(qrs.all(1).mean())}
result['conformal'] = {'base': base, **conf}
ubm = {k: v[okt] for k, v in UB.items()}
PP = {**{k: v[okt] for k, v in Pt_all.items()}, **{'ub_' + k: v for k, v in ubm.items()}}
resu, detu = mix(PP, Y if len(Y) == okt.sum() else Yt_all[okt], [base, 'q90', 'ub_static', 'ub_rolling', 'ub_adaptive'])
totu = {k: float(v.sum()) for k, v in resu.items()}
result['conformal']['mix_sav'] = {k: 1 - totu[k] / totu['now'] for k in totu}

# ---- sensitivity ----
sens = {}
SM = ['snaive', 'ridge', 'hgb', 'lgbm', 'et', 'rf', 'ens', 'dhgb', 'dens']
for a in (0.0, 0.1, 0.25, 0.5, 1.0):
    r_, d_ = mix(P, Y, SM, alpha=a, classes={'train': CLS['train']})
    t_ = {k: float(v.sum()) for k, v in r_.items()}
    sens.setdefault('alpha', {})[str(a)] = {k: 1 - t_[k] / t_['now'] for k in t_}
for K in (0, 1, 2, 4):
    r_, d_ = mix(P, Y, ['snaive', primary, 'dens'], classes={'train': (8, 48, 'susp')}) if False else (None, None)
    L, W = 8, 48; e_now, _, _ = evaluate(pick_now(len(Y), L, W), Y, L, ALPHA); row = {}
    kk = K
    for m in ['oracle', 'snaive', primary]:
        Fm = Y if m == 'oracle' else P[m]
        e, i, w = evaluate(pick_susp(Fm, L, W, ALPHA, kk) if kk > 0 else pick_contig(Fm, L, W), Y, L, ALPHA)
        row[m] = {'sav': 1 - float(e.sum() / e_now.sum()), 'intr': float(i.mean()), 'wait': float(w.mean())}
    sens.setdefault('max_interruptions', {})[str(K)] = row
grid = {}
for W in (6, 12, 24, 48):
    for L in (1, 2, 4, 8, 12):
        if L >= W: continue
        for kind in ('contig', 'susp'):
            if kind == 'susp' and L < 2: continue
            e_now, _, _ = evaluate(pick_now(len(Y), L, W), Y, L, ALPHA); row = {}
            e, _, _ = evaluate(schedule(Y, L, W, kind, ALPHA), Y, L, ALPHA); row['oracle'] = 1 - float(e.sum() / e_now.sum())
            for m in SM:
                e, _, _ = evaluate(schedule(P[m], L, W, kind, ALPHA), Y, L, ALPHA); row[m] = 1 - float(e.sum() / e_now.sum())
            grid[f'L{L}_W{W}_{kind}'] = row
sens['grid'] = grid
result['sensitivity'] = sens

# ---- forward check on previously unused origins ----
Pf, Yf = predict(sets['fwd']); okf = valid(Pf, Yf)
if okf.sum() > 20:
    Pf = {k: v[okf] for k, v in Pf.items()}; Yf = Yf[okf]
    rf_, _ = mix(Pf, Yf, METH); tf = {k: float(v.sum()) for k, v in rf_.items()}
    result['forward'] = {'n_origins': int(okf.sum()), 'sav': {k: 1 - tf[k] / tf['now'] for k in tf}}
json.dump(result, open(out, 'w'), indent=1)
print(reg, 'test done', int(ok.sum()), {k: round(100 * v, 2) for k, v in result['mix']['sav'].items()}, round(time.time() - t0), 's', flush=True)
