import json, glob, sys, os, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/final'
R = {}
for f in sorted(glob.glob(os.path.join(D, 'res3_*.json'))):
    j = json.load(open(f)); R[j['region']] = j
M = ['oracle','snaive','ridge','hgb','ens','dhgb','dens']
print('MIX savings % (jobs: etl 1h/W12, batch 4h/W24, train 8h/W48 suspend-resume, 0.25h restart overhead)')
print('region', M)
for r, v in R.items(): print(r, [round(100*v['workload']['mix']['sav'][m],2) for m in M])
print('ALL', [round(100*np.mean([v['workload']['mix']['sav'][m] for v in R.values()]),2) for m in M])
for c in ('etl','batch','train'):
    print(c, 'ALL', [round(100*np.mean([v['workload'][c][m]['sav'] for v in R.values()]),2) for m in M],
          'wait h dens/snaive/oracle', round(np.mean([v['workload'][c]['dens']['wait'] for v in R.values()]),2), round(np.mean([v['workload'][c]['snaive']['wait'] for v in R.values()]),2), round(np.mean([v['workload'][c]['oracle']['wait'] for v in R.values()]),2),
          'interrupts dens/oracle', round(np.mean([v['workload'][c]['dens']['intr'] for v in R.values()]),2), round(np.mean([v['workload'][c]['oracle']['intr'] for v in R.values()]),2))
for k in ('dens_vs_snaive','dens_vs_ens','dens_vs_hgb','dens_vs_ridge'):
    pos = sum(v['workload']['mix']['paired'][k][1] > 0 for v in R.values()); neg = sum(v['workload']['mix']['paired'][k][2] < 0 for v in R.values())
    print(k, 'regions better', pos, 'worse', neg, 'mean pp', round(100*np.mean([v['workload']['mix']['paired'][k][0] for v in R.values()]),2))
print('per-region dens-snaive pp [CI]:')
for r, v in R.items():
    m,lo,hi = v['workload']['mix']['paired']['dens_vs_snaive']; print(r, round(100*m,2), round(100*lo,2), round(100*hi,2))
