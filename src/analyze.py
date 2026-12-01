"""Aggregate regional results (release-time protocol) into tables (markdown), figures and a JSON of headline numbers.
Usage: python analyze.py res_test res_val out_dir [res_sens_dir] [previous_rules_dir] [origin_hour_dir]"""
import json, glob, sys, os, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
RT, RV, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
RS = sys.argv[4] if len(sys.argv) > 4 else None; RP = sys.argv[5] if len(sys.argv) > 5 else None; RO = sys.argv[6] if len(sys.argv) > 6 else None
R = {}
for f in sorted(glob.glob(f'{RT}/test_*.json')):
    j = json.load(open(f)); R[j['region']] = j
REG = ['CAL', 'MIDA', 'MIDW', 'NE', 'NW', 'NY', 'SE', 'TEX']; REG = [r for r in REG if r in R]
prim = R[REG[0]]['mix']['primary']
M = ['persist', 'snaive', 'ridge', 'hgb', 'lgbm', 'et', 'rf', 'ens', 'dhgb', 'dens']
NAMES = {'persist': 'Persistence', 'snaive': 'SN', 'ridge': 'Ridge', 'hgb': 'HGB', 'lgbm': 'LightGBM', 'et': 'ExtraTrees', 'rf': 'RF', 'ens': 'ENS', 'dhgb': 'DHGB', 'dens': 'DENS', 'oracle': 'Oracle'}
P = lambda x, d=2: f'{100 * x:.{d}f}'
out = {}; T = []
def table(title, head, rows):
    s = f'**{title}**\n\n| ' + ' | '.join(head) + ' |\n| ' + ' | '.join(['---'] * len(head)) + ' |\n' + '\n'.join('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows) + '\n'
    T.append(s); return s
mean = lambda f: float(np.mean([f(R[r]) for r in REG]))
# T1 nMAE
rows = [[r] + [f"{R[r]['nmae_pct'][m]:.1f}" for m in M] for r in REG] + [['**Mean**'] + [f"**{mean(lambda x: x['nmae_pct'][m]):.1f}**" for m in M]]
table('Table 1. Normalised MAE (%) on the 2024-2026 test period (lower is better)', ['Region'] + [NAMES[m] for m in M], rows)
# T2 rank + rmse
rows = [[NAMES[m], f"{mean(lambda x: x['rmse'][m] / x['mean_ci'] * 100):.1f}", f"{mean(lambda x: x['ranking'][m]['W24'][0]):.3f}", f"{mean(lambda x: x['ranking'][m]['W24'][1]):.3f}", f"{mean(lambda x: x['ranking'][m]['W48'][0]):.3f}", f"{mean(lambda x: x['ranking'][m]['W48'][1]):.3f}", P(mean(lambda x: x['mix']['sav'][m]))] for m in M]
table('Table 2. Mean over regions: normalised RMSE (%), within-window rank agreement (Spearman rho, Kendall tau for 24 h and 48 h windows) and mix saving (%)', ['Method', 'nRMSE', 'rho24', 'tau24', 'rho48', 'tau48', 'Mix saving'], rows)
# T3 mix savings
cols = ['oracle'] + M[1:]
rows = [[r] + [P(R[r]['mix']['sav'][m]) for m in cols] for r in REG] + [['**Mean**'] + [f"**{P(mean(lambda x: x['mix']['sav'][m]))}**" for m in cols]]
table('Table 3. Emissions saved (%) against running immediately; workload mix, 0.25 h restart overhead, overhead-aware scheduler and oracle', ['Region'] + [NAMES[m] for m in cols], rows)
# T4 paired (global Holm across the whole family of reported paired tests)
from_b = lambda r, k: R[r]['mix']['paired_B7'][k]
def holm(ps):
    o = np.argsort(ps); adj = np.zeros(len(ps)); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (len(ps) - i) * ps[j])); adj[j] = run
    return adj
comparators = [a for a in ['snaive', 'ridge', 'hgb', 'et', 'rf', 'ens', 'dhgb', 'dens', 'lgbm'] if a != prim]
fam = [f'{prim}_vs_{a}' for a in comparators] + [f'{b}_vs_snaive' for b in ('dhgb', 'dens') if b != prim]
fam = list(dict.fromkeys(fam))
pairs = [(k, r) for k in fam for r in REG]
pv_ = np.array([from_b(r, k)[3] for k, r in pairs]); padj = dict(zip(pairs, holm(pv_)))
out['holm_family_size'] = len(pairs)
rows = []; pair_out = {}
for a in comparators:
    k = f'{prim}_vs_{a}'
    better = sum(from_b(r, k)[0] > 0 and padj[(k, r)] < 0.05 for r in REG); worse = sum(from_b(r, k)[0] < 0 and padj[(k, r)] < 0.05 for r in REG)
    bu = sum(from_b(r, k)[1] > 0 for r in REG); wu = sum(from_b(r, k)[2] < 0 for r in REG)
    mp = mean(lambda x: x['mix']['paired_B7'][k][0])
    rows.append([NAMES[a], f'{100 * mp:+.2f}', f'{bu} / {wu}', f'{better} / {worse}']); pair_out[a] = {'mean_pp': 100 * mp, 'better': bu, 'worse': wu, 'better_holm': int(better), 'worse_holm': int(worse)}
table(f'Table 4. {NAMES[prim]} (validation-selected primary) against each other method on the workload mix: mean paired gain (percentage points), regions better / worse by the 95% block-bootstrap interval, and by null-centred bootstrap p-value after Holm correction across all {len(pairs)} paired tests reported in the three paired-comparison tables', ['Comparator', 'Mean gain (pp)', 'Better / worse (95% interval)', 'Better / worse (Holm)'], rows)
out['paired'] = pair_out
k = f'{prim}_vs_snaive'
rows = [[r, f'{100 * from_b(r, k)[0]:+.2f}', f'[{100 * from_b(r, k)[1]:+.2f}, {100 * from_b(r, k)[2]:+.2f}]', f'{padj[(k, r)]:.3f}'] for r in REG]
table(f'Table 5. {NAMES[prim]} minus SN, workload mix (pp, 95% moving-block bootstrap interval, 7-day blocks, global-Holm p-value)', ['Region', 'Gain', '95% interval', 'Holm p'], rows)
out['primary_vs_sn_holm'] = {'better': int(sum(from_b(r, k)[0] > 0 and padj[(k, r)] < 0.05 for r in REG)), 'worse': int(sum(from_b(r, k)[0] < 0 and padj[(k, r)] < 0.05 for r in REG))}
rows = []; sec = {}
for b in [x for x in ('dhgb', 'dens') if x != prim]:
    k2 = f'{b}_vs_snaive'
    for r in REG:
        rows.append([NAMES[b], r, f'{100 * from_b(r, k2)[0]:+.2f}', f'[{100 * from_b(r, k2)[1]:+.2f}, {100 * from_b(r, k2)[2]:+.2f}]', f'{padj[(k2, r)]:.3f}'])
    sec[b] = {'better_unadj': int(sum(from_b(r, k2)[1] > 0 for r in REG)), 'better_holm': int(sum(padj[(k2, r)] < 0.05 and from_b(r, k2)[0] > 0 for r in REG)), 'positive_point': int(sum(from_b(r, k2)[0] > 0 for r in REG)), 'mean_pp': 100 * mean(lambda x: x['mix']['paired_B7'][k2][0])}
table('Table 5b. Seasonal-residual forecasters minus SN, workload mix: per-region gain (pp), 95% interval and global-Holm p-value', ['Method', 'Region', 'Gain', '95% interval', 'Holm p'], rows)
out['secondary'] = sec
bs = {B: [R[r]['mix']['block_sensitivity'][B] for r in REG] for B in R[REG[0]]['mix']['block_sensitivity']}
out['block_sens_regions_significant'] = {B: int(sum(v[1] > 0 for v in vs)) for B, vs in bs.items()}
# T6 classes
rows = []
for c, lab in (('etl', 'ETL (1 h, 12 h window)'), ('batch', 'Batch (4 h, 24 h)'), ('train', 'Training (8 h, 48 h, resumable)')):
    rows.append([lab] + [P(mean(lambda x: x['mix']['classes'][c][m]['sav'])) for m in ['oracle', 'snaive', prim]] + [f"{mean(lambda x: x['mix']['classes'][c][m]['wait']):.1f}" for m in ['snaive', prim, 'oracle']] + [f"{mean(lambda x: x['mix']['classes'][c][m]['intr']):.2f}" for m in ['snaive', prim, 'oracle']])
table(f'Table 6. By job class, mean over regions: saving (%), mean wait (h) and interruptions per job', ['Class', 'Oracle', 'SN', NAMES[prim], 'Wait SN', f'Wait {NAMES[prim]}', 'Wait oracle', 'Intr SN', f'Intr {NAMES[prim]}', 'Intr oracle'], rows)
# T7 conformal
rows = []
for nm in ('static', 'rolling', 'adaptive'):
    rows.append([nm.capitalize(), f"{100 * mean(lambda x: x['conformal'][nm]['coverage_marginal']):.1f}", f"{100 * min(R[r]['conformal'][nm]['coverage_marginal'] for r in REG):.1f} to {100 * max(R[r]['conformal'][nm]['coverage_marginal'] for r in REG):.1f}", f"{100 * mean(lambda x: x['conformal'][nm]['coverage_trajectory']):.1f}", f"{mean(lambda x: x['conformal'][nm]['mean_halfwidth']):.3f}", P(mean(lambda x: x['conformal']['mix_sav']['ub_' + nm]))])
rows.append(['Quantile GB (q=0.9)', f"{100 * mean(lambda x: x['conformal']['quantile_gb90']['coverage_marginal']):.1f}", f"{100 * min(R[r]['conformal']['quantile_gb90']['coverage_marginal'] for r in REG):.1f} to {100 * max(R[r]['conformal']['quantile_gb90']['coverage_marginal'] for r in REG):.1f}", f"{100 * mean(lambda x: x['conformal']['quantile_gb90']['coverage_trajectory']):.1f}", '', P(mean(lambda x: x['conformal']['mix_sav']['q90']))])
table(f'Table 7. 90% upper bounds around the {NAMES[prim]} forecast, test period: marginal coverage (mean, range over regions), coverage of the whole 48 h trajectory, mean half-width (lbs/kWh) and mix saving when scheduling on the upper bound (point forecast: {P(mean(lambda x: x["mix"]["sav"][prim]))}%)', ['Calibration', 'Coverage % (mean)', 'Range over regions', 'Trajectory coverage %', 'Half-width', 'Saving when scheduling on bound (%)'], rows)
out['static_cov_by_year'] = {y: float(np.mean([R[r]['conformal']['static']['coverage_by_year'][y] for r in REG])) for y in R[REG[0]]['conformal']['static']['coverage_by_year']}
# T8 sensitivity: alpha
rows = []
for a in ('0.0', '0.1', '0.25', '0.5', '1.0'):
    rows.append([a] + [P(mean(lambda x: x['sensitivity']['alpha'][a][m])) for m in ['snaive', 'ridge', 'hgb', 'lgbm', 'et', 'rf', 'ens', 'dhgb', 'dens']])
table('Table 8. Training job (8 h, 48 h window, resumable), saving (%) vs restart overhead (h-equivalent), mean over regions', ['Overhead'] + [NAMES[m] for m in ['snaive', 'ridge', 'hgb', 'lgbm', 'et', 'rf', 'ens', 'dhgb', 'dens']], rows)
# grid summary
keys = list(R[REG[0]]['sensitivity']['grid'])
gm = {k: {m: mean(lambda x: x['sensitivity']['grid'][k][m]) for m in ['oracle', 'snaive', prim, 'dens']} for k in keys}
rows = [[k.replace('_', ' ')] + [P(gm[k][m]) for m in ['oracle', 'snaive', prim, 'dens']] for k in keys]
table(f'Table 9. Duration-by-window grid (L hours, window W hours, contiguous or resumable), saving (%), mean over regions', ['Setting', 'Oracle', 'SN', NAMES[prim], 'DENS'], rows)
out['grid_better_than_sn'] = int(sum(1 for r in REG for k in keys if R[r]['sensitivity']['grid'][k][prim] > R[r]['sensitivity']['grid'][k]['snaive'])); out['grid_cells'] = len(REG) * len(keys)
out['grid_worse_than_sn'] = int(sum(1 for r in REG for k in keys if R[r]['sensitivity']['grid'][k][prim] < R[r]['sensitivity']['grid'][k]['snaive']))
out['grid_mean'] = {m: mean(lambda x: np.mean([x['sensitivity']['grid'][k][m] for k in keys])) for m in ['oracle', 'snaive', prim, 'dens']}
# interruptions
rows = []
for K in ('0', '1', '2', '4'):
    rows.append([K] + [P(mean(lambda x: x['sensitivity']['max_interruptions'][K][m]['sav'])) for m in ['oracle', 'snaive', prim]] + [f"{mean(lambda x: x['sensitivity']['max_interruptions'][K][m]['intr']):.2f}" for m in ['oracle', 'snaive', prim]])
table('Table 10. Training job with a cap on interruptions: saving (%) and interruptions per job, mean over regions', ['Max interruptions', 'Oracle', 'SN', NAMES[prim], 'Intr oracle', 'Intr SN', f'Intr {NAMES[prim]}'], rows)
# validation (expanding-window folds) + forward + absolute
pv = json.load(open(f'{RV}/primary.json'))
VM = ['snaive', 'ridge', 'hgb', 'lgbm', 'et', 'rf', 'ens', 'dhgb', 'dens']
rows = [[NAMES[m]] + [f"{pv['val_saving_by_fold'][y][m]:.2f}" for y in pv['folds']] + [f"{pv['val_saving'][m]:.2f}", f"{pv['val_nmae'][m]:.2f}"] for m in VM] + [['Oracle'] + [f"{pv['val_saving_by_fold'][y]['oracle']:.2f}" for y in pv['folds']] + [f"{pv['val_saving']['oracle']:.2f}", '']]
table('Table 11. Expanding-window validation (models trained on targets before each fold year): mean mix saving (%) per fold, mean over folds, and mean nMAE (%); the primary method is the best non-baseline method on the mean saving', ['Method'] + [f'Saving {y[3:]}' for y in pv['folds']] + ['Mean saving', 'Mean nMAE'], rows)
out['val_ranks'] = pv['rank_by_fold']
fw = [R[r]['forward'] for r in REG if 'forward' in R[r]]
out['forward_n'] = [f['n_origins'] for f in fw]
out['forward_mean'] = {m: float(np.mean([f['sav'][m] for f in fw])) for m in ['oracle', 'snaive', prim, 'dens', 'ens']}
out['kg_per_MWh_workload_energy'] = {m: mean(lambda x: (x['mix']['em_total']['now'] - x['mix']['em_total'][m]) / x['mix']['job_hours'] * 0.45359237 * 1000) for m in ['oracle', 'snaive', prim, 'dhgb', 'dens']}
out['mean_ci_lbs'] = {r: R[r]['mean_ci'] for r in REG}
out['mix_mean'] = {m: 100 * mean(lambda x: x['mix']['sav'][m]) for m in ['oracle'] + M}
out['primary'] = prim; out['regions'] = REG
out['n_eval'] = {r: R[r]['n_eval_origins'] for r in REG}
# ---------------- association: ranking agreement / error versus saving, with block-bootstrap intervals ----------------
from scipy.stats import rankdata
AM = ['snaive', 'ridge', 'hgb', 'lgbm', 'et', 'rf', 'ens', 'dhgb', 'dens']
DZ = {r: np.load(f'{RT}/test_{r}_daily.npz') for r in REG}
days = np.unique(np.concatenate([DZ[r]['dayord'] for r in REG])); nd = len(days)
def gridv(r, key):
    a = np.zeros(nd); a[np.searchsorted(days, DZ[r]['dayord'])] = DZ[r][key]; return a
EM = np.array([[gridv(r, f'em_{m}') for m in AM] for r in REG]); NOW = np.array([gridv(r, 'em_now') for r in REG]); CNT = np.array([gridv(r, 'cnt') for r in REG])
RHO = {w: np.array([[gridv(r, f'rho{w}_{m}') for m in AM] for r in REG]) for w in (24, 48)}; AE = np.array([[gridv(r, f'ae_{m}') for m in AM] for r in REG])
MCI = np.array([R[r]['mean_ci'] for r in REG])
def wcorr(x, y):
    xc = x - x.mean(1, keepdims=True); yc = y - y.mean(1, keepdims=True); return (xc * yc).sum(1) / np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1))
def assoc(idx):
    em = EM[:, :, idx].sum(-1); now = NOW[:, idx].sum(-1)[:, None]; c = CNT[:, idx].sum(-1)[:, None]
    sav = 1 - em / now; x = {'rho24': RHO[24][:, :, idx].sum(-1) / c, 'rho48': RHO[48][:, :, idx].sum(-1) / c, 'nmae': AE[:, :, idx].sum(-1) / c / MCI[:, None] * 100}
    o = {}
    for k, v in x.items():
        o[f'pearson_{k}'] = float(wcorr(v, sav).mean()); o[f'spearman_{k}'] = float(wcorr(rankdata(v, axis=1), rankdata(sav, axis=1)).mean())
        o[f'delta_{k}'] = float(np.corrcoef((v[:, 1:] - v[:, [0]]).ravel(), (sav[:, 1:] - sav[:, [0]]).ravel())[0, 1])
    o['gap_rho48_minus_nmae'] = o['pearson_rho48'] + o['pearson_nmae']; o['gap_rho24_minus_nmae'] = o['pearson_rho24'] + o['pearson_nmae']
    return o
pt = assoc(np.arange(nd)); rng = np.random.default_rng(11); Bk = 7; reps = 1000; nb = int(np.ceil(nd / Bk)); bs_ = []
for _ in range(reps):
    st = rng.integers(0, nd, nb); idx = ((st[:, None] + np.arange(Bk)[None, :]) % nd).ravel()[:nd]; bs_.append(assoc(idx))
ci = {k: [float(np.percentile([b[k] for b in bs_], 2.5)), float(np.percentile([b[k] for b in bs_], 97.5))] for k in pt}
out['association'] = {k: {'est': pt[k], 'ci': ci[k]} for k in pt}
lab = {'rho24': 'Spearman rho, 24 h window', 'rho48': 'Spearman rho, 48 h window', 'nmae': 'nMAE'}
rows = [[lab[k], f"{pt['pearson_' + k]:+.2f} [{ci['pearson_' + k][0]:+.2f}, {ci['pearson_' + k][1]:+.2f}]", f"{pt['spearman_' + k]:+.2f} [{ci['spearman_' + k][0]:+.2f}, {ci['spearman_' + k][1]:+.2f}]", f"{pt['delta_' + k]:+.2f} [{ci['delta_' + k][0]:+.2f}, {ci['delta_' + k][1]:+.2f}]"] for k in ('rho24', 'rho48', 'nmae')]
table('Table 12. Association with workload-mix saving across the nine methods, computed within each region and averaged over regions (Pearson, Spearman), and for differences from SN pooled over regions; 95% intervals from a 7-day moving-block bootstrap over days (1,000 resamples). Methods are closely related and regions are correlated, so these are descriptive', ['Predictor of saving', 'Within-region Pearson', 'Within-region Spearman', 'Difference from SN, pooled'], rows)
# ---------------- saving by test year (drift) ----------------
import pandas as pd
yrs_ = (pd.Timestamp('2000-01-01') + pd.to_timedelta(days, 'D')).year.values
EMO = np.array([gridv(r, 'em_oracle') for r in REG]); YM = ['oracle', 'snaive', 'ridge', 'lgbm', 'dhgb', 'dens']
rows = []; byyear = {}
for y in (2024, 2025, 2026):
    m_ = yrs_ == y; v = {}
    for k in YM:
        e_ = EMO if k == 'oracle' else EM[:, AM.index(k), :]
        v[k] = float(np.mean(1 - e_[:, m_].sum(-1) / NOW[:, m_].sum(-1)))
    byyear[y] = v; rows.append([str(y)] + [P(v[k]) for k in YM] + [f"{100 * (v['lgbm'] - v['snaive']):+.2f}"])
table('Table 17. Workload-mix saving (%) by test year, mean over regions (models frozen at the end of 2022); the last column is LightGBM minus SN in percentage points', ['Year'] + [NAMES[k] for k in YM] + ['LightGBM minus SN'], rows)
out['by_year'] = byyear
# ---------------- information-availability sensitivity and comparison with earlier rules ----------------
def load_dir(d, pat='test_*.json'):
    o = {}
    for f in sorted(glob.glob(f'{d}/{pat}')):
        j = json.load(open(f)); o[j['region']] = j
    return o
SC = {'Main: EIA release times (point in time)': R}
if RS:
    for nm_, sub in (('EIA CI/generation release; day-ahead forecast supplied the day before', 'eia_dayahead'), ('CI/generation through previous hour; day-ahead forecast supplied the day before', 'lag1_dayahead')):
        if os.path.isdir(f'{RS}/{sub}'):
            dd_ = load_dir(f'{RS}/{sub}')
            if len(dd_) == len(REG): SC[nm_] = dd_
if RP: SC['Previous label and residual rules (reference)'] = load_dir(RP)
if RO: SC['Earlier rule (information at the origin hour; day-ahead forecast supplied the day before)'] = load_dir(RO)
AMETH = ['oracle', 'snaive', 'ridge', 'hgb', 'lgbm', 'et', 'rf', 'ens', 'dhgb', 'dens']
rows = []
for nm_, RR in SC.items():
    rg = [r for r in REG if r in RR]
    rows.append([nm_] + [P(np.mean([RR[r]['mix']['sav'][m] for r in rg])) for m in AMETH] + [f"{np.mean([RR[r]['nmae_pct'][prim] for r in rg]):.1f}"])
table('Table 13. Sensitivity to the information-availability rule: mean workload-mix saving (%) over regions and primary-method nMAE (%). Oracle uses realised intensities and is unaffected', ['Information rule'] + [NAMES[m] for m in AMETH] + [f'nMAE {NAMES[prim]}'], rows)
rows = []
for nm_, RR in SC.items():
    rg = [r for r in REG if r in RR]; k = f'{prim}_vs_snaive'
    if all(k in RR[r]['mix'].get('paired_B7', {}) for r in rg):
        v = [RR[r]['mix']['paired_B7'][k] for r in rg]
        rows.append([nm_, f"{100 * np.mean([x[0] for x in v]):+.2f}", f"{sum(x[1] > 0 for x in v)} / {sum(x[2] < 0 for x in v)}"])
table(f'Table 14. {NAMES[prim]} minus SN under each information rule: mean gain (pp) and regions better / worse by the 95% block-bootstrap interval', ['Information rule', 'Mean gain (pp)', 'Better / worse'], rows)
out['availability'] = {nm_: {m: 100 * float(np.mean([RR[r]['mix']['sav'][m] for r in REG if r in RR])) for m in AMETH} for nm_, RR in SC.items()}
if RS and os.path.isdir(f'{RS}/annual'):
    RA = load_dir(f'{RS}/annual', '*.json')
    if len(RA) == len(REG):
        mm_ = ['snaive', 'ridge', 'hgb', 'lgbm', 'ens', 'dhgb', 'dens']
        rows = [[r] + [f"{P(R[r]['mix']['sav'][m])} / {P(RA[r]['mix']['sav'][m])}" for m in mm_] for r in REG]
        rows.append(['**Mean**'] + [f"**{P(mean(lambda x: x['mix']['sav'][m]))} / {P(np.mean([RA[r]['mix']['sav'][m] for r in REG]))}**" for m in mm_])
        table('Table 16. Annual-refit sensitivity: workload-mix saving (%) with models frozen at the end of 2022 / refit each January on all earlier targets (same features, models and availability rules)', ['Region'] + [NAMES[m] for m in mm_], rows)
        out['annual'] = {m: [100 * mean(lambda x: x['mix']['sav'][m]), 100 * float(np.mean([RA[r]['mix']['sav'][m] for r in REG]))] for m in mm_}
        out['annual_paired'] = {k: [100 * float(np.mean([RA[r]['mix']['paired_B7'][k][0] for r in REG])), int(sum(RA[r]['mix']['paired_B7'][k][1] > 0 for r in REG)), int(sum(RA[r]['mix']['paired_B7'][k][2] < 0 for r in REG))] for k in RA[REG[0]]['mix']['paired_B7']}
        out['annual_nmae'] = {m: float(np.mean([RA[r]['nmae_pct'][m] for r in REG])) for m in mm_}
        out['annual_rank'] = {m: float(np.mean([RA[r]['ranking'][m]['W48'][0] for r in REG])) for m in mm_}
if RS and os.path.isdir(f'{RS}/battery'):
    RB = load_dir(f'{RS}/battery')
    out['battery_frozen_max_abs_diff_pp'] = float(max(abs(100 * (RB[r]['mix']['sav'][m] - R[r]['mix']['sav'][m])) for r in RB for m in ('snaive', 'ridge', 'lgbm', 'dhgb', 'dens')))
if RS and os.path.isdir(f'{RS}/annual_battery') and os.path.isdir(f'{RS}/annual'):
    RA2 = load_dir(f'{RS}/annual', '*.json'); RAB = load_dir(f'{RS}/annual_battery', '*.json'); rows = []
    for r in REG:
        if r in RAB: rows.append([r] + [f"{P(RA2[r]['mix']['sav'][m])} / {P(RAB[r]['mix']['sav'][m])}" for m in ('snaive', 'ridge', 'lgbm', 'dhgb', 'dens')])
    if rows:
        table('Table 15. Battery-storage sensitivity under annual refit: saving (%) without / with the battery generation share as an additional predictor (regions that report battery storage). Battery data exist only from 2025, so the predictor can act only in the 2026 refit', ['Region'] + [NAMES[m] for m in ('snaive', 'ridge', 'lgbm', 'dhgb', 'dens')], rows)
        out['battery'] = {m: [100 * float(np.mean([RA2[r]['mix']['sav'][m] for r in RAB])), 100 * float(np.mean([RAB[r]['mix']['sav'][m] for r in RAB]))] for m in ('snaive', 'ridge', 'lgbm', 'dhgb', 'dens')}
if RP:
    RPV = load_dir(RP); RProot = os.path.dirname(RP.rstrip('/'))
    rg = [r for r in REG if r in RPV]
    rows = [[NAMES[m], P(np.mean([RPV[r]['mix']['sav'][m] for r in rg])), P(np.mean([R[r]['mix']['sav'][m] for r in rg])), f"{100 * np.mean([R[r]['mix']['sav'][m] - RPV[r]['mix']['sav'][m] for r in rg]):+.2f}"] for m in AMETH]
    table('Table 18. Previous versus final label and residual rules (same models, same data; only training-label release cut-offs and conformal residual availability changed): mean workload-mix saving (%) over regions', ['Method', 'Previous', 'Final', 'Change (pp)'], rows)
    rows = []
    for nm_ in ('static', 'rolling', 'adaptive'):
        c5 = lambda f: np.mean([f(RPV[r]['conformal']) for r in rg]); c51 = lambda f: np.mean([f(R[r]['conformal']) for r in rg])
        rows.append([nm_.capitalize(), f"{100 * c5(lambda c: c[nm_]['coverage_marginal']):.1f}", f"{100 * c51(lambda c: c[nm_]['coverage_marginal']):.1f}", f"{100 * c5(lambda c: c[nm_]['coverage_trajectory']):.1f}", f"{100 * c51(lambda c: c[nm_]['coverage_trajectory']):.1f}", P(c5(lambda c: c['mix_sav']['ub_' + nm_])), P(c51(lambda c: c['mix_sav']['ub_' + nm_]))])
    table('Table 19. Conformal upper bounds, previous versus final label and residual rules: marginal coverage (%), whole-trajectory coverage (%) and workload-mix saving (%) when scheduling on the upper bound', ['Method', 'Marginal previous', 'Marginal final', 'Trajectory previous', 'Trajectory final', 'Saving previous', 'Saving final'], rows)
    out['previous_vs_final'] = {'mix': {m: [100 * float(np.mean([RPV[r]['mix']['sav'][m] for r in rg])), 100 * float(np.mean([R[r]['mix']['sav'][m] for r in rg]))] for m in AMETH},
                        'conformal': {nm_: {k: [float(np.mean([RPV[r]['conformal'][nm_][k] for r in rg])), float(np.mean([R[r]['conformal'][nm_][k] for r in rg]))] for k in ('coverage_marginal', 'coverage_trajectory', 'mean_halfwidth')} for nm_ in ('static', 'rolling', 'adaptive')},
                        'conformal_saving': {nm_: [100 * float(np.mean([RPV[r]['conformal']['mix_sav']['ub_' + nm_] for r in rg])), 100 * float(np.mean([R[r]['conformal']['mix_sav']['ub_' + nm_] for r in rg]))] for nm_ in ('static', 'rolling', 'adaptive')}}
    A5 = os.path.join(RP, 'annual') if os.path.isdir(os.path.join(RP, 'annual')) else os.path.join(RProot, 'res_sens', 'annual')
    if RS and os.path.isdir(A5) and os.path.isdir(f'{RS}/annual'):
        RA5 = load_dir(A5, '*.json'); RA51 = load_dir(f'{RS}/annual', '*.json')
        if len(RA5) == len(REG) and len(RA51) == len(REG):
            mm_ = ['snaive', 'ridge', 'lgbm', 'dhgb', 'dens']
            rows = [[NAMES[m], P(np.mean([RA5[r]['mix']['sav'][m] for r in REG])), P(np.mean([RA51[r]['mix']['sav'][m] for r in REG]))] for m in mm_]
            table('Table 20. Annual-refit sensitivity, previous versus final label and residual rules: mean workload-mix saving (%)', ['Method', 'Previous', 'Final'], rows)
            out['previous_vs_final_annual'] = {m: [100 * float(np.mean([RA5[r]['mix']['sav'][m] for r in REG])), 100 * float(np.mean([RA51[r]['mix']['sav'][m] for r in REG]))] for m in mm_}
open(f'{OUT}/tables.md', 'w').write('\n'.join(T)); json.dump(out, open(f'{OUT}/headline.json', 'w'), indent=1)
# ---------------- figures ----------------
C = {'blue': '#257de0', 'orange': '#f47230', 'aqua': '#00b894', 'gray': '#8a8a8a'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666', 'axes.labelcolor': '#333', 'xtick.color': '#333', 'ytick.color': '#333'})
# Fig 1: accuracy vs decision
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.9))
ms = [m for m in M if m not in ('persist',)]
x = [mean(lambda r: r['nmae_pct'][m]) for m in ms]; y = [mean(lambda r: r['mix']['sav'][m]) * 100 for m in ms]
ax[0].scatter(x, y, s=34, color=C['blue'], zorder=3)
OFF = [(5, 5), (5, -11), (-4, 8), (-6, -13), (6, 1)]
for i, (m, a, b) in enumerate(sorted(zip(ms, x, y), key=lambda t: t[1])): ax[0].annotate(NAMES[m], (a, b), xytext=OFF[i % 5], textcoords='offset points', fontsize=8, color='#333')
ax[0].set_xlabel('Mean nMAE (%)'); ax[0].set_ylabel('Mean mix saving (%)'); ax[0].set_title('Forecast error vs emissions saved', fontsize=9, loc='left'); ax[0].grid(color='#e6e6e6', lw=0.6, zorder=0)
x2 = [mean(lambda r: r['ranking'][m]['W24'][0]) for m in ms]
ax[1].scatter(x2, y, s=34, color=C['orange'], zorder=3)
for i, (m, a, b) in enumerate(sorted(zip(ms, x2, y), key=lambda t: t[1])): ax[1].annotate(NAMES[m], (a, b), xytext=OFF[i % 5], textcoords='offset points', fontsize=8, color='#333')
ax[1].set_xlabel('Mean Spearman rho within 24 h window'); ax[1].set_title('Hour-ranking agreement vs emissions saved', fontsize=9, loc='left'); ax[1].grid(color='#e6e6e6', lw=0.6, zorder=0)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_accuracy_vs_decision.png', dpi=200); plt.close()
# Fig 2: savings by method, mean + oracle, with region spread
fig, ax = plt.subplots(figsize=(7.2, 3.2))
order = ['snaive', 'ridge', 'hgb', 'lgbm', 'et', 'rf', 'ens', 'dhgb', 'dens', 'oracle']
vals = [100 * mean(lambda r: r['mix']['sav'][m]) for m in order]
bars = ax.bar(range(len(order)), vals, color=[C['gray'] if m in ('snaive',) else (C['orange'] if m == 'oracle' else C['blue']) for m in order], width=0.62)
for i, m in enumerate(order):
    pts = [100 * R[r]['mix']['sav'][m] for r in REG]; ax.scatter([i] * len(pts), pts, s=9, color='#222', alpha=0.55, zorder=3)
    ax.text(i, vals[i] + 0.4, f'{vals[i]:.1f}', ha='center', fontsize=7.5)
ax.set_xticks(range(len(order))); ax.set_xticklabels([NAMES[m] for m in order], rotation=0, fontsize=8); ax.set_ylabel('Emissions saved (%)')
ax.set_title('Workload-mix saving by method (bars: mean of 8 regions, dots: regions)', fontsize=9, loc='left'); ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_savings_by_method.png', dpi=200); plt.close()
# Fig 3: conformal
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
w = 0.26; xs = np.arange(len(REG))
for i, (nm, col, h) in enumerate((('static', C['blue'], ''), ('rolling', C['orange'], '//'), ('adaptive', C['aqua'], '..'))):
    ax[0].bar(xs + (i - 1) * w, [100 * R[r]['conformal'][nm]['coverage_marginal'] for r in REG], w, color=col, hatch=h, edgecolor='white', lw=0.5, label=nm.capitalize())
    ax[1].bar(xs + (i - 1) * w, [100 * R[r]['conformal'][nm]['coverage_trajectory'] for r in REG], w, color=col, hatch=h, edgecolor='white', lw=0.5)
ax[0].axhline(90, color='#333', lw=0.8, ls='--'); ax[0].set_ylim(60, 100); ax[0].set_title('Marginal coverage (target 90%)', fontsize=9, loc='left')
ax[1].set_title('Whole 48 h trajectory covered', fontsize=9, loc='left')
for a in ax: a.set_xticks(xs); a.set_xticklabels(REG, fontsize=7.5); a.set_ylabel('%'); a.grid(axis='y', color='#e6e6e6', lw=0.6); a.set_axisbelow(True)
ax[0].legend(frameon=False, fontsize=7.5, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.14))
plt.tight_layout(); plt.savefig(f'{OUT}/fig_conformal.png', dpi=200); plt.close()
# Fig 4: sensitivity (overhead, window)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
al = ['0.0', '0.1', '0.25', '0.5', '1.0']
for m, col, ls in (('snaive', C['gray'], '-'), (prim, C['blue'], '-'), ('dens', C['aqua'], '--')):
    ax[0].plot([float(a) for a in al], [100 * mean(lambda r: r['sensitivity']['alpha'][a][m]) for a in al], marker='o', ms=4, color=col, ls=ls, lw=1.6, label=NAMES[m])
ax[0].set_xlabel('Restart overhead (h-equivalent)'); ax[0].set_ylabel('Training-job saving (%)'); ax[0].legend(frameon=False, fontsize=7.5); ax[0].grid(color='#e6e6e6', lw=0.6)
Ws = [6, 12, 24, 48]
for m, col, ls in (('oracle', C['orange'], '-'), ('snaive', C['gray'], '-'), (prim, C['blue'], '-')):
    v = [100 * np.mean([gm[k][m] for k in keys if k.endswith('contig') and k.split('_')[1] == f'W{W}']) for W in Ws]
    ax[1].plot(Ws, v, marker='o', ms=4, color=col, ls=ls, lw=1.6, label=NAMES[m])
ax[1].set_xlabel('Scheduling window (h), contiguous jobs'); ax[1].set_ylabel('Saving (%)'); ax[1].set_xscale('log', base=2); ax[1].set_xticks(Ws); ax[1].set_xticklabels(Ws); ax[1].grid(color='#e6e6e6', lw=0.6)
ax[1].legend(frameon=False, fontsize=7.5)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_sensitivity.png', dpi=200); plt.close()
print(open(f'{OUT}/tables.md').read()); print(json.dumps(out, indent=1))
