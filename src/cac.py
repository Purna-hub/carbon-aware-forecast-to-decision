"""Shared library: carbon-aware scheduling experiment. Causal features, overhead-aware scheduler/oracle."""
import numpy as np, pandas as pd

H = 48
LAGS = [0, 1, 2, 3, 6, 12, 24, 48, 168]
FUELS = ('coal', 'gas', 'nuc', 'oil', 'hydro', 'sun', 'wind')


def load_region(src):
    d = pd.read_pickle(src).drop_duplicates('t').set_index('t').sort_index()
    d.index = pd.to_datetime(d.index)
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq='h'))
    for c in d.columns:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    return d.loc['2018-07-02':]


class Series:
    """Release-time series construction.

    Timestamps are EIA-930 'UTC time at end of hour': the value stored at t covers (t-1h, t].
    Information-availability rules (see docs/AVAILABILITY.md):
      ci_mode  'eia'   : generation, interchange-derived CI and generation shares for an ET calendar day d are available at 11:00 ET on d+1
                         (EIA: 'net generation and generation by source for yesterday are typically available by 11:00 a.m. ET today').
               'lag1'  : optimistic upper bound, everything through the previous hour (an operator with its own metering).
               'legacy': origin-hour rule of earlier analysis rounds, everything through the origin hour (NOT an operationally valid rule; kept for the comparison in the paper).
      demand   : actual demand through the previous hour (EIA publishes with about one hour delay); 'legacy' uses the origin hour.
      df_mode  'eia'      : day-ahead demand forecast for ET day d is available at 11:00 ET on d (EIA: 'typically available by 11:00 a.m. ET today').
               'dayahead' : forecast for UTC day D available from 16:00 UTC on D-1 ('strict' rule; assumes balancing authorities share it the day before).
               'relaxed'  : always available (earlier analysis rounds).
    ET dates and the 11:00 ET release use real America/New_York time, so EST/EDT transitions are handled.
    ci_raw is the measured target; ci_c is forward-filled (limit 3 h) for predictors only."""
    def __init__(self, d, ci_mode='eia', df_mode='eia', bat=False):
        self.d = d; self.idx = d.index; self.n = len(d); self.ci_mode = ci_mode; self.df_mode = df_mode
        self.use_bat = bool(bat) and ('bat' in d.columns)
        raw = d['ci'].where(d['ci'].between(0.01, 2.5))
        self.ci_raw = raw.values
        self.ci_c = raw.ffill(limit=3).values
        ng = d['ng'].where(d['ng'] > 100)
        self.shares = np.column_stack([(d[c].clip(lower=0) / ng).values if c in d.columns else np.full(self.n, np.nan) for c in FUELS])
        self.bat_share = (d['bat'] / ng).values if self.use_bat else None
        self.dem = d['dem'].values
        self.dfc = d['dfc'].where(d['dfc'] > 100).values
        self.dfc24 = pd.Series(self.dfc).rolling(24, min_periods=12).mean().values
        s24 = pd.Series(self.ci_c).rolling(24, min_periods=12)
        self.m24, self.sd24 = s24.mean().values, s24.std().values
        self.hr = self.idx.hour.values; self.dow = self.idx.dayofweek.values; self.mon = self.idx.month.values
        self.day = (self.idx.year.values * 10000 + self.idx.month.values * 100 + self.idx.day.values)
        self.dayord = np.floor((self.idx - pd.Timestamp('2000-01-01')).total_seconds().values / 86400).astype(int)
        self._availability()

    # ---- release-time machinery ----
    @staticmethod
    def et_release(idx, day_offset):
        """UTC time at which the data for the hour ending at idx is released: 11:00 ET on (ET date of the hour's start) + day_offset."""
        start_et = (idx - pd.Timedelta(hours=1)).tz_localize('UTC').tz_convert('America/New_York')
        date = start_et.tz_localize(None).normalize() + pd.Timedelta(days=day_offset, hours=11)
        rel = date.tz_localize('America/New_York').tz_convert('UTC').tz_localize(None)
        return rel.values

    def _availability(self):
        n = self.n; t = self.idx.values; ar = np.arange(n)
        rel_ci = np.maximum.accumulate(self.et_release(self.idx, 1))
        rel_df = np.maximum.accumulate(self.et_release(self.idx, 0))
        L_eia = np.searchsorted(rel_ci, t, side='right') - 1
        self.Lci = {'eia': L_eia, 'lag1': ar - 1, 'legacy': ar}[self.ci_mode]
        self.Ldem = ar if self.ci_mode == 'legacy' else ar - 1
        if self.df_mode == 'eia':
            self.Ldf = np.searchsorted(rel_df, t, side='right') - 1
        elif self.df_mode == 'dayahead':
            self.Ldf = np.searchsorted(self.dayord, self.dayord + (self.hr >= 16).astype(int), side='right') - 1
        else:
            self.Ldf = np.full(n, n - 1)
        self.rel_ci, self.rel_df = rel_ci, rel_df

    def origins(self, a, b, step, end_strict=None, labels_released_by=None):
        """Origins in [a, b) on the hourly grid with hr % step == 0.
        end_strict: require the whole horizon to end before this date (target-level split of evaluation sets).
        labels_released_by: require every label of the origin (all H target hours) to have been RELEASED by this timestamp under the EIA rule,
        i.e. release(target) <= timestamp. Used for every set a model is fitted or calibrated on."""
        idx = self.idx
        m = (idx >= pd.Timestamp(a)) & (idx < pd.Timestamp(b)) & (self.hr % step == 0)
        sel = np.where(m)[0]
        sel = sel[(sel >= 400) & (sel + H < self.n)]
        if end_strict is not None:
            sel = sel[idx[sel + H] < pd.Timestamp(end_strict)]
        if labels_released_by is not None:
            sel = sel[self.rel_ci[sel + H] <= np.datetime64(pd.Timestamp(labels_released_by))]
        return sel

    def residual_origin_index(self, pool, test_origins, j):
        """For each test origin and horizon index j (target = origin + j + 1): position in `pool` (sorted array of origin indices) of the last origin
        whose horizon-(j+1) outcome had been RELEASED (EIA rule) by the test origin; -1 if none. Used for rolling and adaptive conformal calibration."""
        rel = self.rel_ci[np.asarray(pool) + j + 1]
        return np.searchsorted(rel, self.idx.values[np.asarray(test_origins)], side='right') - 1

    def feature_names(self):
        nm = ['horizon'] + [f'ci_lag{l}' for l in LAGS] + ['ci_mean24', 'ci_sd24', 'dem_now'] + [f'share_{c}' for c in FUELS]
        nm += ['ci_prev_same_hour', 'ci_t_minus_168', 'dfc_target', 'dfc_target_minus_mean24', 'hour_T', 'dow_T', 'month_T',
               'dfc_prev_same_hour', 'dfc_target_minus_prev', 'dem_prev_same_hour', 'ci_age_h']
        if self.use_bat: nm.append('share_battery')
        return nm

    def build(self, sel):
        h = np.arange(1, H + 1)
        T = sel[:, None] + h[None, :]
        O = sel
        Lc = self.Lci[sel]; Ld = self.Ldem[sel]; Lf = np.minimum(self.Ldf[sel], sel)
        cdiv = lambda a, b: -(-a // b)
        kc = np.maximum(1, cdiv(T - Lc[:, None], 24)); kd = np.maximum(1, cdiv(T - Ld[:, None], 24)); kf = np.maximum(1, cdiv(T - Lf[:, None], 24))
        dfcT = np.where(T <= self.Ldf[sel][:, None], self.dfc[T], np.nan)
        rep = lambda v: np.repeat(v[:, None], H, 1)
        F = [np.repeat(h[None, :], len(sel), 0)]
        for l in LAGS: F.append(rep(self.ci_c[Lc - l]))
        F += [rep(self.m24[Lc]), rep(self.sd24[Lc]), rep(self.dem[Ld])]
        for k in range(self.shares.shape[1]): F.append(rep(self.shares[Lc, k]))
        dprev = self.dfc[T - 24 * kf]
        F += [self.ci_c[T - 24 * kc], self.ci_c[T - 168], dfcT, dfcT - rep(self.dfc24[Lf]), self.hr[T], self.dow[T], self.mon[T],
              dprev, dfcT - dprev, self.dem[T - 24 * kd], rep(O - Lc)]
        if self.use_bat: F.append(rep(self.bat_share[Lc]))
        X = np.stack(F, -1).reshape(-1, len(F)).astype(np.float32)
        Y = self.ci_raw[T]                       # evaluation / training target = measured intensity only
        SN = self.ci_c[T - 24 * kc]              # last-known same-hour value: most recent same-hour observation that was available at the origin
        return X, Y, SN


# ---------------- scheduling ----------------
def pick_contig(P, L, W):
    P = P[:, :W]
    cs = np.cumsum(np.pad(P, ((0, 0), (1, 0))), 1); sc = cs[:, L:] - cs[:, :-L]; st = sc.argmin(1)
    m = np.zeros(P.shape, bool); idx = st[:, None] + np.arange(L)[None, :]
    np.put_along_axis(m, idx, True, 1)
    return m


def pick_susp(P, L, W, alpha, K=None):
    """Exact DP: choose L hours out of W minimising sum(P over chosen) + alpha * sum(P at resume hours)
    (resume = chosen hour that follows an unchosen hour after the job has started). K = max number of resumes (None = unlimited)."""
    P = P[:, :W]; n = P.shape[0]
    if K is None: K = L - 1
    K = min(K, L - 1)
    INF = np.float64(1e18)
    f0 = np.full((n, K + 1, L + 1), INF); f1 = np.full((n, K + 1, L + 1), INF)
    f0[:, 0, 0] = 0.0
    bp0 = np.zeros((W, n, K + 1, L + 1), bool); bp1 = np.zeros((W, n, K + 1, L + 1), bool)
    for h in range(W):
        p = P[:, h].astype(np.float64)[:, None, None]
        n1 = np.full_like(f1, INF)
        # from f1 (continue block): j-1 -> j, same k
        a = f1[:, :, :-1] + p
        # from f0 (start / resume): j-1 -> j ; j-1 == 0: first start, no overhead, same k ; j-1>=1: resume, k-1 -> k, cost alpha*p
        b_first = f0[:, :, 0:1] + p
        b_res = np.full((n, K + 1, L - 1), INF)
        if K >= 1 and L >= 2:
            b_res[:, 1:, :] = f0[:, :-1, 1:L] + p * (1.0 + alpha)
        b = np.concatenate([b_first, b_res], 2)
        better_a = a <= b
        n1[:, :, 1:] = np.where(better_a, a, b)
        bp1[h, :, :, 1:] = better_a                      # True: predecessor in f1 (same k); False: from f0 (k-1 if resume)
        n0 = np.minimum(f0, f1); bp0[h] = f1 < f0
        f0, f1 = n0, n1
    fin0 = f0[:, :, L]; fin1 = f1[:, :, L]
    allv = np.concatenate([fin0, fin1], 1)               # (n, 2(K+1))
    best = allv.argmin(1)
    s = (best >= (K + 1)).astype(int); k = best % (K + 1); j = np.full(n, L)
    chosen = np.zeros((n, W), bool); ar = np.arange(n)
    for h in range(W - 1, -1, -1):
        is1 = s == 1
        chosen[:, h] = is1
        # predecessor
        from1 = bp1[h, ar, k, j]; from0 = bp0[h, ar, k, j]
        # state 1: j -> j-1 ; if predecessor from f0 and j-1>=1 then k -> k-1
        nk = np.where(is1 & (~from1) & (j - 1 >= 1), k - 1, k)
        nj = np.where(is1, j - 1, j)
        ns = np.where(is1, np.where(from1, 1, 0), np.where(from0, 1, 0))
        k, j, s = nk, nj, ns
    return chosen


def pick_now(n, L, W):
    m = np.zeros((n, W), bool); m[:, :L] = True; return m


def evaluate(mask, Y, L, alpha):
    """Realised emissions (lbs CO2 per kWh-hour of job power), interruptions, waiting hours."""
    Y = Y[:, :mask.shape[1]]
    em = (mask * Y).sum(1)
    prev = np.pad(mask, ((0, 0), (1, 0)))[:, :-1]
    started = (np.cumsum(mask, 1) - mask) > 0
    resume = mask & ~prev & started
    em = em + alpha * (resume * Y).sum(1)
    intr = resume.sum(1)
    last = mask.shape[1] - 1 - np.argmax(mask[:, ::-1], 1)
    wait = last + 1 - L
    return em, intr, wait


def schedule(P, L, W, kind, alpha, K=None):
    if kind == 'contig': return pick_contig(P, L, W)
    return pick_susp(P, L, W, alpha, K)


# ---------------- statistics ----------------
def block_boot(dsum, a, b, B=7, reps=4000, seed=0):
    """Paired circular moving-block bootstrap over days of (emissions_a - emissions_b) / emissions_now (gain of b over a, as a fraction).
    Returns [estimate, lo, hi, p]; the interval is the percentile interval of the resampled statistic and the two-sided p-value is
    null-centred: share of resampled statistics, re-centred on zero, at least as extreme as the observed one (with +1 correction)."""
    rng = np.random.default_rng(seed)
    nd = len(dsum['now']); nb = int(np.ceil(nd / B))
    st = rng.integers(0, nd, (reps, nb))
    idx = ((st[:, :, None] + np.arange(B)[None, None, :]) % nd).reshape(reps, -1)[:, :nd]
    A = dsum[a][idx].sum(1); Bm = dsum[b][idx].sum(1); N = dsum['now'][idx].sum(1)
    dd = (A - Bm) / N
    obs = float((dsum[a].sum() - dsum[b].sum()) / dsum['now'].sum())
    p = (1 + np.sum(np.abs(dd - dd.mean()) >= abs(obs))) / (reps + 1)
    return [obs, float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5)), float(min(1.0, p))]


def rank_per_origin(F, Y, W):
    """Per-origin rank agreement within the first W hours: Spearman rho on average ranks (ties share the mean rank) and Kendall tau-b
    (tie-corrected). Undefined cases (a constant forecast or a constant outcome) score 0."""
    from scipy.stats import rankdata
    F = F[:, :W]; Y = Y[:, :W]
    rf = rankdata(F, axis=1, method='average'); ry = rankdata(Y, axis=1, method='average')
    rf = rf - rf.mean(1, keepdims=True); ry = ry - ry.mean(1, keepdims=True)
    den = np.sqrt((rf ** 2).sum(1) * (ry ** 2).sum(1))
    sp = np.where(den > 0, (rf * ry).sum(1) / np.where(den > 0, den, 1), 0.0)
    sf = np.sign(F[:, :, None] - F[:, None, :]); sy = np.sign(Y[:, :, None] - Y[:, None, :])
    num = (sf * sy).sum((1, 2)); nf = np.abs(sf).sum((1, 2)); ny = np.abs(sy).sum((1, 2))
    d2 = np.sqrt(nf * ny)
    kt = np.where(d2 > 0, num / np.where(d2 > 0, d2, 1), 0.0)
    return sp, kt


def rank_metrics(F, Y, W):
    sp, kt = rank_per_origin(F, Y, W)
    return float(sp.mean()), float(kt.mean())


# ---------------- protocol constants ----------------
FIT_TIMES = {'val2020': '2020-01-01', 'val2021': '2021-01-01', 'val2022': '2022-01-01', 'test': '2023-01-01',
             'annual2024': '2024-01-01', 'annual2025': '2025-01-01', 'annual2026': '2026-01-01'}
PROTOCOL = {
    'protocol_version': '1.0',
    'timestamp_convention': 'EIA-930 UTC time at end of hour; the value at t covers (t-1h, t]; a forecast origin is the end of an hour',
    'data_vintage': 'EIA-930 regional full-history files, revised vintage downloaded November 2026 (data to 24 Nov 2026); first-release values are not archived',
    'carbon_intensity_and_generation_release': '11:00 America/New_York on the day after the Eastern calendar day containing the hour',
    'demand_release': 'one hour after the end of the hour (usable through the hour before the origin)',
    'day_ahead_forecast_release': '11:00 America/New_York on the Eastern day covered by the forecast hour',
    'model_fit_timestamps_utc': FIT_TIMES,
    'training_label_rule': 'every label of a training or calibration origin must be released by the fit (or calibration-use) timestamp: release(target hour) <= timestamp, for all 48 horizons',
    'first_evaluation_origin_rule': 'evaluation origins start at or after the fit timestamp (validation: 1 January of the fold year; test: 2024-01-01 with the model fitted at 2023-01-01; forward check: 2026-11-03)',
    'static_conformal_calibration': 'origins in 2023; the residual at horizon h is used only if the label of origin+h was released by 2024-01-01 00:00 UTC',
    'rolling_and_adaptive_conformal_residuals': 'a residual enters the window at a test origin only if the release time of its target hour is no later than that origin',
    'conformal_quantile': 'finite-sample order statistic: the ceil((n+1)(1-alpha))-th smallest of n residuals, capped at the largest; no interpolation; no formal guarantee is claimed under temporal dependence and drift',
    'test_origins': 'every 3 hours from 2024-01-01 to 2026-10-31 inclusive; forward check from 2026-11-03',
}


def order_stat(w, level):
    """Finite-sample conformal quantile: the ceil((n+1)*level)-th smallest finite value (capped at the largest); NaN if there are none."""
    w = np.sort(np.asarray(w, float)[np.isfinite(w)]); n = len(w)
    if n == 0: return np.nan
    return float(w[min(max(int(np.ceil((n + 1) * level)), 1), n) - 1])


def order_stat_rows(W, level):
    """Row-wise order_stat for a matrix whose NaNs are ignored; level may be a scalar or one value per row."""
    Ws = np.sort(W, axis=1); n = np.isfinite(W).sum(1); lev = np.broadcast_to(np.asarray(level, float), n.shape)
    k = np.clip(np.ceil((n + 1) * lev).astype(int), 1, np.maximum(n, 1))
    out = Ws[np.arange(len(W)), k - 1]
    return np.where(n > 0, out, np.nan)


def conformal_quantiles(S, cal, ev, Rc, Rt, alpha_c=0.1, NW=480, gamma=0.02):
    """Static, rolling and adaptive (ACI) conformal half-widths per test origin and horizon.
    cal, ev: origin indices of the calibration and evaluation sets; Rc, Rt: absolute residuals (n x H, NaN where invalid).
    A residual (origin p, horizon j) is usable at test origin i only if the EIA release of its target hour (p + j + 1) is <= origin i."""
    Rall = np.vstack([Rc, Rt]); ncal = len(Rc); nT = len(Rt)
    pool = np.concatenate([cal, ev])
    q_static = np.array([order_stat(Rc[:, j], 1 - alpha_c) for j in range(H)])
    q_roll = np.zeros((nT, H)); q_aci = np.zeros((nT, H)); alpha_t = np.full(H, alpha_c)
    qh = np.zeros((nT, H), np.int64)
    for j in range(H): qh[:, j] = S.residual_origin_index(pool, ev, j)
    for j in range(H):
        pad = np.concatenate([np.full(NW, np.nan), Rall[:, j]])
        wins = np.lib.stride_tricks.sliding_window_view(pad, NW)
        q_roll[:, j] = np.where(qh[:, j] >= 0, order_stat_rows(wins[qh[:, j] + 1], 1 - alpha_c), q_static[j])
    ptr = np.full(H, -1, np.int64)
    for i in range(nT):
        for j in range(H):
            for p in range(ptr[j] + 1, qh[i, j] + 1):      # every residual released since the previous test origin updates alpha, in order
                r = Rall[p, j]; used = q_aci[p - ncal, j] if p >= ncal else q_static[j]
                if np.isfinite(r): alpha_t[j] += gamma * (alpha_c - float(r > used))
            ptr[j] = max(ptr[j], qh[i, j])
        lev = np.clip(1 - alpha_t, 0.5, 0.995)
        for j in range(H):
            q = qh[i, j]; w = Rall[max(0, q - NW + 1):q + 1, j] if q >= 0 else np.array([])
            q_aci[i, j] = order_stat(w, lev[j]) if np.isfinite(w).any() else q_static[j]
    return q_static, q_roll, q_aci
