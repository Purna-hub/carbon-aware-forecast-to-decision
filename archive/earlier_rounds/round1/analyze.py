import json, glob, numpy as np
R = {json.load(open(f))['region']: json.load(open(f)) for f in sorted(glob.glob('res2_*.json'))}
sc = list(next(iter(R.values()))['results'].keys())
print('region  testN  meanCI  nMAE%% persist/snaive/ridge/hgb/ens   cov90')
for r, v in R.items():
    print(r, v['n_test_origins'], round(v['mean_ci_test'], 3), {k: round(x, 1) for k, x in v['nmae_pct'].items()}, round(v['coverage90_test'], 3))
print('\nMean savings vs run-now (%), averaged over 8 scenarios')
M = ['oracle', 'snaive', 'ridge', 'hgb', 'ens', 'hgb_conf_ub']
print('region', M)
tab = {}
for r, v in R.items():
    tab[r] = {m: 100 * np.mean([v['results'][s]['savings_vs_now'][m] for s in sc]) for m in M}
    print(r, [round(tab[r][m], 2) for m in M])
print('ALL', [round(np.mean([tab[r][m] for r in R]), 2) for m in M])
def cells(key):
    pos = neg = nul = 0; diffs = []
    for r, v in R.items():
        for s in sc:
            m, lo, hi = v['results'][s]['paired'][key]; diffs.append(m * 100)
            if lo > 0: pos += 1
            elif hi < 0: neg += 1
            else: nul += 1
    return pos, neg, nul, round(float(np.mean(diffs)), 3)
print('\n(region x scenario) cells = %d ; [better CI>0, worse CI<0, inconclusive, mean diff in pp of baseline emissions]' % (len(R) * len(sc)))
for k in ('ens_vs_hgb', 'ens_vs_ridge', 'hgb_vs_ridge', 'confub_vs_hgb'): print(k, cells(k))
# ens vs best of (ridge,hgb,snaive) by realised savings in cell
w = l = 0
for r, v in R.items():
    for s in sc:
        S = v['results'][s]['savings_vs_now']; best = max(S['ridge'], S['hgb'], S['snaive'])
        if S['ens'] > best: w += 1
        else: l += 1
print('ens beats the best single baseline in', w, 'of', w + l, 'cells (point estimates)')
print('\nper-region ens-hgb and ens-ridge mean pp:')
for r, v in R.items():
    print(r, round(100 * np.mean([v['results'][s]['paired']['ens_vs_hgb'][0] for s in sc]), 2), round(100 * np.mean([v['results'][s]['paired']['ens_vs_ridge'][0] for s in sc]), 2),
          'regret hgb/ens/oracle-gap (L6_W48_susp)', round(100 * v['results']['L6_W48_susp']['regret_vs_oracle']['hgb'], 1), round(100 * v['results']['L6_W48_susp']['regret_vs_oracle']['ens'], 1))
