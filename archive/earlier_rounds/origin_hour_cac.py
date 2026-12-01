"""Reference implementation of the origin-hour feature rule used in earlier analysis rounds (kept only for the equivalence test in tests/test_scheduler.py)."""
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
    """Causal series construction. ci_raw is the measured target; ci_c is forward-filled (past-only, limit 3 h) for predictors."""
    def __init__(self, d, dfc_mode='strict'):
        self.d = d; self.idx = d.index; self.n = len(d); self.dfc_mode = dfc_mode
        raw = d['ci'].where(d['ci'].between(0.01, 2.5))
        self.ci_raw = raw.values
        self.ci_c = raw.ffill(limit=3).values            # causal: never uses later observations
        ng = d['ng'].where(d['ng'] > 100)
        self.shares = np.column_stack([(d[c].clip(lower=0) / ng).values if c in d.columns else np.full(self.n, np.nan) for c in FUELS])
        self.dem = d['dem'].values
        self.dfc = d['dfc'].where(d['dfc'] > 100).values
        self.dfc24 = pd.Series(self.dfc).rolling(24, min_periods=12).mean().values
        s24 = pd.Series(self.ci_c).rolling(24, min_periods=12)
        self.m24, self.sd24 = s24.mean().values, s24.std().values
        self.hr = self.idx.hour.values; self.dow = self.idx.dayofweek.values; self.mon = self.idx.month.values
        self.day = (self.idx.year.values * 10000 + self.idx.month.values * 100 + self.idx.day.values)
        self.dayord = np.floor((self.idx - pd.Timestamp('2000-01-01')).total_seconds().values / 86400).astype(int)

    def origins(self, a, b, step, end_strict=None):
        """Origins in [a, b) on the hourly grid with hr % step == 0. If end_strict is given, require origin+H hours < end_strict (target-level split)."""
        idx = self.idx
        m = (idx >= pd.Timestamp(a)) & (idx < pd.Timestamp(b)) & (self.hr % step == 0)
        sel = np.where(m)[0]
        sel = sel[(sel >= 168) & (sel + H < self.n)]
        if end_strict is not None:
            sel = sel[idx[sel + H] < pd.Timestamp(end_strict)]
        return sel

    def dfc_avail(self, O, T):
        """Availability of the day-ahead demand forecast for target hour T at origin O.
        strict: forecast for UTC day D is available from 16:00 UTC on day D-1. relaxed: always available (earlier rounds)."""
        if self.dfc_mode == 'relaxed':
            return np.ones(T.shape, bool)
        dO = self.dayord[O]; dT = self.dayord[T]; hO = self.hr[O]
        return (dT <= dO) | ((dT == dO + 1) & (hO >= 16))

    def build(self, sel):
        h = np.arange(1, H + 1)
        T = sel[:, None] + h[None, :]
        O = np.repeat(sel[:, None], H, 1)
        k24 = np.ceil(h / 24).astype(int)[None, :]
        av = self.dfc_avail(O, T)
        dfcT = np.where(av, self.dfc[T], np.nan)
        F = [np.repeat(h[None, :], len(sel), 0)]
        for l in LAGS: F.append(self.ci_c[O - l])
        F += [self.m24[O], self.sd24[O], self.dem[O]]
        for k in range(self.shares.shape[1]): F.append(self.shares[O, k])
        F += [self.ci_c[T - 24 * k24], self.ci_c[T - 168], dfcT, dfcT - self.dfc24[O], self.hr[T], self.dow[T], self.mon[T],
              self.dfc[T - 24 * k24], dfcT - self.dfc[T - 24 * k24], self.dem[T - 24 * k24]]
        X = np.stack(F, -1).reshape(-1, len(F)).astype(np.float32)
        Y = self.ci_raw[T]                       # evaluation / training target = measured intensity only
        SN = self.ci_c[T - 24 * k24]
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
def block_boot(dsum, a, b, B=7, reps=1000, seed=0):
    """Paired circular moving-block bootstrap over days. Returns [mean, lo, hi, p_two_sided] of (emissions_a - emissions_b)/emissions_now (percentage-point gain of b over a)."""
    rng = np.random.default_rng(seed)
    nd = len(dsum['now']); nb = int(np.ceil(nd / B))
    st = rng.integers(0, nd, (reps, nb))
    idx = ((st[:, :, None] + np.arange(B)[None, None, :]) % nd).reshape(reps, -1)[:, :nd]
    A = dsum[a][idx].sum(1); Bm = dsum[b][idx].sum(1); N = dsum['now'][idx].sum(1)
    dd = (A - Bm) / N
    p = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
    return [float(dd.mean()), float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5)), float(min(1.0, p))]


def rank_metrics(F, Y, W):
    F = F[:, :W]; Y = Y[:, :W]
    rf = F.argsort(1).argsort(1).astype(float); ry = Y.argsort(1).argsort(1).astype(float)
    rf -= rf.mean(1, keepdims=True); ry -= ry.mean(1, keepdims=True)
    den = np.sqrt((rf ** 2).sum(1) * (ry ** 2).sum(1))
    sp = np.where(den > 0, (rf * ry).sum(1) / np.where(den > 0, den, 1), 0.0)
    sf = np.sign(F[:, :, None] - F[:, None, :]); sy = np.sign(Y[:, :, None] - Y[:, None, :])
    kt = (sf * sy).sum((1, 2)) / (W * (W - 1))
    return float(sp.mean()), float(kt.mean())
