"""Select the primary method from expanding-window VALIDATION folds only (targets before each fold year; folds 2020, 2021, 2022).
Criterion: highest mean (over folds) of the region-mean workload-mix saving among non-baseline methods; per-fold ranks are reported so that
consistency across folds is visible. Usage: python select_primary.py DIR  (reads DIR/val_<REGION>_<YEAR>.json, writes DIR/primary.json)"""
import json, glob, numpy as np, sys, collections
D = sys.argv[1] if len(sys.argv) > 1 else 'res_val'
cands = ['snaive', 'ridge', 'hgb', 'lgbm', 'et', 'rf', 'ens', 'dhgb', 'dens']
F = collections.defaultdict(dict)
for f in sorted(glob.glob(f'{D}/val_*_*.json')):
    j = json.load(open(f)); F[j['stage']][j['region']] = j
folds = sorted(F)
sav = {y: {m: float(np.mean([100 * r['mix']['sav'][m] for r in F[y].values()])) for m in cands + ['oracle']} for y in folds}
nm = {y: {m: float(np.mean([r['nmae_pct'][m] for r in F[y].values()])) for m in cands} for y in folds}
non_naive = [m for m in cands if m != 'snaive']
mean_sav = {m: float(np.mean([sav[y][m] for y in folds])) for m in cands + ['oracle']}
mean_nm = {m: float(np.mean([nm[y][m] for y in folds])) for m in cands}
ranks = {y: {m: 1 + sum(sav[y][o] > sav[y][m] for o in non_naive) for m in non_naive} for y in folds}
primary = max(non_naive, key=lambda m: mean_sav[m])
print('folds', folds, {y: sorted(F[y]) for y in folds}); [print(y, {k: round(v, 2) for k, v in sav[y].items()}) for y in folds]
print('mean over folds', {k: round(v, 2) for k, v in mean_sav.items()}); print('ranks', ranks); print('PRIMARY =', primary)
json.dump({'primary': primary, 'folds': folds, 'val_saving_by_fold': sav, 'val_nmae_by_fold': nm, 'val_saving': mean_sav, 'val_nmae': mean_nm, 'rank_by_fold': ranks,
           'regions': {y: sorted(F[y]) for y in folds}}, open(f'{D}/primary.json', 'w'), indent=1)
