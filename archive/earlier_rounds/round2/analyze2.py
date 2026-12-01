import json, glob, numpy as np
R = {}
for f in sorted(glob.glob('res2_*.json')):
    j = json.load(open(f)); R[j['region']] = j
sc = list(next(iter(R.values()))['results'])
M = ['oracle', 'snaive', 'ridge', 'hgb', 'ens', 'dhgb', 'dens']
print('Mean savings vs run-now (%), avg over 8 scenarios'); print('region', M)
for r, v in R.items(): print(r, [round(100*np.mean([v['results'][s]['savings_vs_now'][m] for s in sc]), 2) for m in M])
print('ALL', [round(100*np.mean([np.mean([v['results'][s]['savings_vs_now'][m] for s in sc]) for v in R.values()]), 2) for m in M])
def cells(k):
    p = n = u = 0; d = []
    for v in R.values():
        for s in sc:
            m, lo, hi = v['results'][s]['paired'][k]; d.append(100*m)
            p += lo > 0; n += hi < 0; u += (lo <= 0 <= hi)
    return dict(better=int(p), worse=int(n), inconclusive=int(u), mean_pp=round(float(np.mean(d)), 3))
print('\n64 cells: DENS vs ...')
for k in ('dens_vs_ens', 'dens_vs_snaive', 'dens_vs_hgb', 'dens_vs_ridge', 'dhgb_vs_snaive'): print(k, cells(k))
w = 0
for v in R.values():
    for s in sc:
        S = v['results'][s]['savings_vs_now']; w += S['dens'] > max(S['snaive'], S['ridge'], S['hgb'], S['ens'])
print('dens beats best of snaive/ridge/hgb/ens (point est.) in', int(w), 'of 64')
print('per-region dens vs ens / vs snaive mean pp:')
for r, v in R.items(): print(r, round(100*np.mean([v['results'][s]['paired']['dens_vs_ens'][0] for s in sc]), 2), round(100*np.mean([v['results'][s]['paired']['dens_vs_snaive'][0] for s in sc]), 2))
