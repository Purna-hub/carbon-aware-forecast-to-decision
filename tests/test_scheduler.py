"""Unit tests: exact scheduler; DST-correct release rules; point-in-time feature availability for EVERY feature column
under every availability mode; target-level separation; label-release cut-offs and conformal residual release; tie-corrected rank metrics; equivalence with the earlier origin-hour feature builder in legacy mode."""
import itertools, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from cac import pick_susp, pick_contig, evaluate, Series, rank_per_origin, H, FUELS


def brute(P, L, W, alpha, K):
    best = None
    for comb in itertools.combinations(range(W), L):
        m = np.zeros(W, bool); m[list(comb)] = True
        em, intr, _ = evaluate(m[None], P[None], L, alpha)
        if intr[0] > K: continue
        if best is None or em[0] < best - 1e-12: best = em[0]
    return best


def test_dp_matches_bruteforce():
    rng = np.random.default_rng(1)
    for _ in range(120):
        W = int(rng.integers(5, 10)); L = int(rng.integers(2, min(W, 6))); K = int(rng.integers(0, L))
        P = rng.random((1, W)) + 0.1; a = float(rng.choice([0, 0.25, 1.0]))
        ch = pick_susp(P, L, W, a, K); em, intr, _ = evaluate(ch, P, L, a)
        assert ch.sum() == L and intr[0] <= K and abs(em[0] - brute(P[0], L, W, a, K)) < 1e-9


def synth(start='2019-02-20', days=140, seed=0):
    idx = pd.date_range(start, periods=24 * days, freq='h'); rng = np.random.default_rng(seed); n = len(idx)
    d = pd.DataFrame({'ci': rng.random(n) + 0.2, 'dem': rng.random(n) + 1, 'dfc': rng.random(n) * 100 + 200, 'ng': np.full(n, 500.0), 'bat': rng.random(n) - 0.5,
                      **{c: rng.random(n) for c in FUELS}}, index=idx)
    d.iloc[500:503, 0] = np.nan
    return d


def test_release_times_dst():
    # hour ending 2026-03-08 12:00 UTC is 07:00-08:00 EDT on 8 March (DST began 02:00 that morning): CI/generation released 11:00 EDT on 9 March = 15:00 UTC
    idx = pd.DatetimeIndex(['2026-03-07 12:00', '2026-03-08 12:00', '2026-11-01 12:00', '2026-11-02 12:00'])
    r = pd.DatetimeIndex(Series.et_release(idx, 1))
    assert list(r.strftime('%Y-%m-%d %H:%M')) == ['2026-03-08 15:00', '2026-03-09 15:00', '2026-11-02 16:00', '2026-11-03 16:00']   # EDT: 15:00 UTC, EST: 16:00 UTC
    # day-ahead forecast for the ET day is released at 11:00 ET of that same day
    rd = pd.DatetimeIndex(Series.et_release(pd.DatetimeIndex(['2026-03-08 12:00', '2026-01-15 12:00']), 0))
    assert list(rd.strftime('%Y-%m-%d %H:%M')) == ['2026-03-08 15:00', '2026-01-15 16:00']
    # hour ending 00:00 ET belongs to the previous ET day
    r0 = pd.DatetimeIndex(Series.et_release(pd.DatetimeIndex(['2026-01-16 05:00']), 1))   # 05:00 UTC = 00:00 EST on 16 Jan -> hour of 15 Jan
    assert r0[0] == pd.Timestamp('2026-01-16 16:00')
    d = synth(); S = Series(d, 'eia', 'eia')
    assert (np.diff(S.rel_ci.astype('int64')) >= 0).all() and (np.diff(S.rel_df.astype('int64')) >= 0).all()
    # across the whole synthetic span (includes the March DST change) the newest available CI hour is released at or before the origin and the next hour is not
    O = np.arange(400, len(d) - H); L = S.Lci[O]
    assert (S.rel_ci[L] <= d.index.values[O]).all() and (S.rel_ci[L + 1] > d.index.values[O]).all()
    age = O - L
    assert age.min() >= 10 and age.max() <= 35, (age.min(), age.max())


def test_features_use_only_available_information():
    d = synth(); n = len(d); rng = np.random.default_rng(5)
    origins = np.array([420, 437, 455, 470, 1000, 1500, 1900, 2300])               # varied hours of day, spans the 10 March 2019 DST change
    for ci_mode, df_mode in itertools.product(('eia', 'lag1', 'legacy'), ('eia', 'dayahead')):
        S = Series(d, ci_mode, df_mode, bat=True)
        X1, _, _ = S.build(origins)
        cols_ci = ['ci', 'ng', 'bat'] + list(FUELS)
        for k, o in enumerate(origins):
            d2 = d.copy()
            for c in cols_ci: d2.iloc[S.Lci[o] + 1:, d2.columns.get_loc(c)] = rng.random(n - S.Lci[o] - 1) * 7 + 3          # garbage after the CI cutoff
            d2.iloc[S.Ldem[o] + 1:, d2.columns.get_loc('dem')] = rng.random(n - S.Ldem[o] - 1) * 7 + 3
            d2.iloc[S.Ldf[o] + 1:, d2.columns.get_loc('dfc')] = rng.random(n - S.Ldf[o] - 1) * 700 + 300
            X2, _, SN2 = Series(d2, ci_mode, df_mode, bat=True).build(np.array([o]))
            _, _, SN1 = S.build(np.array([o]))
            rows = slice(k * H, (k + 1) * H)
            assert np.allclose(X1[rows], X2, equal_nan=True), (ci_mode, df_mode, o, np.where(~np.isclose(X1[rows], X2, equal_nan=True).all(0))[0])
            assert np.allclose(SN1, SN2, equal_nan=True)                               # the seasonal-naive baseline obeys the same rule
        # sensitivity: changing the last AVAILABLE observation must change the features (the test is not vacuous)
        o = origins[2]; d3 = d.copy(); d3.iloc[S.Lci[o], d3.columns.get_loc('ci')] = 99.0
        X3, _, _ = Series(d3, ci_mode, df_mode, bat=True).build(np.array([o]))
        assert not np.allclose(X1[2 * H:3 * H], X3, equal_nan=True)


def test_dayahead_forecast_masks_unavailable_targets():
    d = synth(); S = Series(d, 'eia', 'eia'); o = np.array([420, 425, 437])
    X, _, _ = S.build(o); names = S.feature_names(); j = names.index('dfc_target')
    T = o[:, None] + np.arange(1, H + 1)[None, :]; Xj = X[:, j].reshape(len(o), H)
    assert (np.isnan(Xj) == (T > S.Ldf[o][:, None])).all()


def test_target_level_split():
    d = synth(days=700); S = Series(d)
    tr = S.origins('2019-02-25', '2020-06-01', 6, end_strict='2020-01-01')
    ev = S.origins('2020-01-01', '2020-06-01', 3, end_strict='2020-06-01')
    assert (d.index[tr + H] < pd.Timestamp('2020-01-01')).all()
    assert (d.index[ev] >= pd.Timestamp('2020-01-01')).all() and (d.index[ev + H] < pd.Timestamp('2020-06-01')).all()


def test_rank_metrics_ties():
    from scipy.stats import kendalltau, spearmanr
    rng = np.random.default_rng(3)
    F = rng.integers(0, 4, (6, 24)).astype(float); Y = rng.random((6, 24)); Y[:, ::3] = 1.0
    sp, kt = rank_per_origin(F, Y, 24)
    for i in range(6):
        assert abs(sp[i] - spearmanr(F[i], Y[i])[0]) < 1e-9 and abs(kt[i] - kendalltau(F[i], Y[i], variant='b')[0]) < 1e-9
    sp0, kt0 = rank_per_origin(np.ones((2, 24)), Y[:2], 24)
    assert (sp0 == 0).all() and (kt0 == 0).all()


def test_legacy_mode_reproduces_origin_hour_features():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'archive', 'earlier_rounds', 'origin_hour_cac.py')
    if not os.path.exists(p): return
    import importlib.util
    sp = importlib.util.spec_from_file_location('cac4', p); c4 = importlib.util.module_from_spec(sp); sp.loader.exec_module(c4)
    d = synth(days=140); o = np.arange(500, 2800, 7)
    for mode4, df5 in (('strict', 'dayahead'), ('relaxed', 'relaxed')):
        X4, Y4, SN4 = c4.Series(d, mode4).build(o); X5, Y5, SN5 = Series(d, 'legacy', df5).build(o)
        assert np.allclose(X4, X5[:, :X4.shape[1]], equal_nan=True) and np.allclose(SN4, SN5, equal_nan=True)


def test_label_release_cutoff_for_training_sets():
    d = synth(days=700); S = Series(d)
    for fit in ('2020-12-01', '2021-01-01'):
        sel = S.origins('2019-03-01', fit, 6, labels_released_by=fit)
        assert len(sel) > 0
        assert (S.rel_ci[sel + H] <= np.datetime64(pd.Timestamp(fit))).all()          # every label of every training origin released by the fit time
        assert (S.rel_ci[sel[-1] + np.arange(1, H + 1)] <= np.datetime64(pd.Timestamp(fit))).all()
        late = S.origins('2019-03-01', fit, 6)                                           # without the rule, origins with unreleased labels exist
        assert len(late) > len(sel)
    ev = S.origins('2021-01-01', '2021-02-01', 3)
    assert S.idx[ev[0]] >= pd.Timestamp('2021-01-01')                                     # first evaluation origin is not before the fit time


def test_conformal_ignores_unreleased_residuals():
    from cac import conformal_quantiles
    d = synth(days=700); S = Series(d)
    cal = S.origins('2020-09-01', '2020-12-01', 3, end_strict='2020-12-01', labels_released_by='2020-12-01')
    ev = S.origins('2020-12-01', '2021-02-01', 3)
    rng = np.random.default_rng(0)
    Rc = np.abs(rng.normal(size=(len(cal), H))) * 10; Rt = np.abs(rng.normal(size=(len(ev), H))) * 10
    base = conformal_quantiles(S, cal, ev, Rc, Rt, NW=60)
    pool = np.concatenate([cal, ev]); Rall = np.vstack([Rc, Rt])
    for i in (5, 30, 80):                                                                 # test origin i: perturb residuals whose targets occurred but are unreleased
        t_o = S.idx.values[ev[i]]
        R2t = Rt.copy(); changed = 0
        for k in range(len(ev)):
            for j in range(H):
                tgt = ev[k] + j + 1
                if S.idx.values[tgt] <= t_o and S.rel_ci[tgt] > t_o and k > i - 1 - 10**9:
                    R2t[k, j] += 1000.0; changed += 1
        assert changed > 0
        out = conformal_quantiles(S, cal, ev, Rc, R2t, NW=60)
        # quantiles at origin i must be identical for static, rolling and adaptive (only residuals released before i enter)
        # (perturbed residuals are released later, so they may legitimately change quantiles at LATER origins only)
        assert np.allclose(out[0], base[0]) and np.allclose(out[1][i], base[1][i]) and np.allclose(out[2][i], base[2][i])
    # a residual released before the origin DOES change the rolling quantile
    j = 0; i = 80; t_o = S.idx.values[ev[i]]
    rel = [k for k in range(len(ev)) if S.rel_ci[ev[k] + j + 1] <= t_o]
    R3 = Rt.copy(); R3[rel[-1], j] += 1000.0
    assert not np.allclose(conformal_quantiles(S, cal, ev, Rc, R3, NW=60)[1][i, j], base[1][i, j])


def test_order_statistic_quantile():
    from cac import order_stat
    w = np.arange(1, 10.)
    assert order_stat(w, 0.9) == 9.0 and order_stat(np.arange(1, 20.), 0.9) == 18.0     # ceil(20*0.9)=18th smallest
    assert order_stat(np.arange(1, 6.), 0.9) == 5.0                                      # ceil(6*0.9)=6 > n: capped at the maximum
    assert np.isnan(order_stat([np.nan], 0.9))


def test_protocol_config_matches_code():
    import json
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'protocol.json')
    if not os.path.exists(p): return
    import cac
    assert json.load(open(p)) == json.loads(json.dumps(cac.PROTOCOL))
    for k, v in cac.FIT_TIMES.items(): assert json.load(open(p))['model_fit_timestamps_utc'][k] == v


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'): f(); print('ok', name)
    print('all tests passed')
