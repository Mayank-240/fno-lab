"""Upgraded volatility forecasts (fnolab.ml.volfc): timing, the rolling engine, SHAR, the DM test and the MCS."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fnolab import config, ml
from fnolab.ml import models, registry, volfc

ML_DATA = Path(config.DATA_DIR) / "ml"
needs_data = pytest.mark.skipif(not (ML_DATA / "features_NIFTY.parquet").exists(), reason="data/ml not built")


# ---------------------------------------------------------------- synthetic 1-minute bars


def _bars(n=330, seed=0):
    """n sessions x 375 one-minute bars, daily vol from a log-HAR-like process, overnight gaps, plus a VIX series."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=n)
    lv = np.empty(n)
    lv[:22] = np.log(15)
    for t in range(22, n):
        lv[t] = 0.3 + 0.35 * lv[t - 1] + 0.3 * lv[t - 5:t].mean() + 0.24 * lv[t - 22:t].mean() + rng.normal(0, 0.25)
    sig = np.exp(lv) / 100 / np.sqrt(375 * 252)
    mins = pd.to_timedelta(np.arange(375) + 9 * 60 + 15, unit="min")
    ts, c, o = [], [], []
    price = 10000.0
    for k, d in enumerate(days):
        price *= np.exp(rng.normal(0, 0.004))                         # overnight gap: the 09:15 open
        path = price * np.exp(np.cumsum(rng.normal(0, sig[k], 375)))
        ts.append(d + mins)
        c.append(path)
        o.append(np.r_[price, path[:-1]])
        price = path[-1]
    c, o = np.concatenate(c), np.concatenate(o)
    bars = pd.DataFrame({"ts": np.concatenate([t.values for t in ts]), "o": o, "h": np.maximum(o, c) * 1.0001,
                         "l": np.minimum(o, c) * 0.9999, "c": c})
    vix = pd.Series(np.exp(lv) * 1.1 * np.exp(rng.normal(0, 0.1, n)), index=days).shift(1)   # previous close
    return bars, vix


SMALL = dict(window=150, min_rows=100, h0_min_train=100, h0_refit=22)


def _run(bars, vix, actual_scale=None):
    meas = volfc.session_measures(bars)
    actual = (np.sqrt(meas["var"]) * 100).dropna()
    if actual_scale is not None:
        actual = actual * actual_scale.reindex(actual.index).fillna(1.0)
    return volfc.candidate_forecasts(volfc.make_panel(meas, actual, vix), **SMALL)


def test_no_lookahead_any_candidate():
    bars, vix = _bars()
    base = _run(bars, vix)
    assert set(volfc.NAMES) <= set(base.columns)
    rng = np.random.default_rng(1)
    for d in (base.index[180], base.index[260], base.index[-1]):
        b = bars.copy()
        later = b["ts"] >= d                                           # every bar of session d and after
        b.loc[later, ["o", "h", "l", "c"]] *= np.exp(np.cumsum(rng.normal(0, 0.002, later.sum())))[:, None]
        v = vix.copy()
        v[v.index > d] *= 3.0                                          # VIX closes dated d and later (rows > d)
        scale = pd.Series(np.where(base.index >= d, 1.7, 1.0), index=base.index)   # the target itself
        pert = _run(b, v, scale)
        assert (pert["actual"].loc[d:] != base["actual"].loc[d:]).all()
        got, want = pert.loc[d, volfc.NAMES].to_numpy(float), base.loc[d, volfc.NAMES].to_numpy(float)
        assert np.isfinite(want).all(), base.loc[d]
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)


def test_measures_are_consistent():
    bars, _ = _bars(60)
    m = volfc.session_measures(bars)
    from fnolab.ml import features
    np.testing.assert_allclose(m["var"], features.daily_rv(features.clip_regular(bars))["var"])
    np.testing.assert_allclose(m["rs_pos"] + m["rs_neg"], m["var"], rtol=1e-12)
    assert m["q"].between(0.7, 1.5).all()                              # Gaussian minute returns: q ~ 1
    assert (np.abs(np.log(m["var5"] / m["var"])) < 0.6).all()
    assert np.isnan(m["on"].iloc[0]) and m["on"].iloc[1:].notna().all()
    gap = volfc.session_measures(bars[bars["ts"].dt.normalize() != m.index[10]], m.index)   # day 10: no bars
    assert np.isnan(gap.loc[m.index[11], "on"])                       # overnight across a session with no bars


# ---------------------------------------------------------------- engine


def test_h0_reproduces_walk_forward_forecast():
    rng = np.random.default_rng(4)
    n = 760
    rv = pd.Series(np.exp(2.7 + 0.3 * np.cumsum(rng.normal(0, 0.1, n)) * 0.2 + rng.normal(0, 0.3, n)),
                   index=pd.bdate_range("2018-01-01", periods=n))
    rv.iloc[[40, 300, 301, 650]] = np.nan
    X, y = volfc.design(pd.DataFrame({"rv": rv}), "H0")
    pos, lo, hi = volfc.fit_windows(n, volfc.CANDIDATES["H0"])
    got = np.full(n, np.nan)
    got[pos] = volfc.ols_forecasts(X.to_numpy(float), y.to_numpy(float), pos, lo, hi, 0)
    want = models.walk_forward_forecast(rv).to_numpy()
    assert np.isnan(got[:500]).all() and np.isnan(want[:500]).all()
    np.testing.assert_allclose(got[500:], want[500:], rtol=1e-10)


def test_rolling_refit_uses_exactly_the_last_750_sessions():
    rng = np.random.default_rng(5)
    n, i = 1000, 900
    X = rng.normal(0, 1, (n, 3))
    y = 2 + X @ [0.4, 0.3, 0.2] + rng.normal(0, 0.3, n)
    X[[100, 400], 1] = np.nan
    pos, lo, hi = volfc.fit_windows(n, volfc.CANDIDATES["H1"])
    k = int(np.where(pos == i)[0][0])
    assert lo[k] == i - 750 and hi[k] == i and volfc.ROLL_WINDOW == 750

    def f(yy):
        return volfc.ols_forecasts(X, yy, [i], [i - 750], [i], volfc.ROLL_MIN_ROWS)[0]

    base = f(y)
    y1 = y.copy(); y1[i - 751] += 5
    y2 = y.copy(); y2[i - 750] += 5
    y3 = y.copy(); y3[i:] += 5
    assert f(y3) == base                                               # later targets: not even read
    assert abs(f(y1) / base - 1) < 1e-12                               # outside the window (cumsum rounding only)
    assert abs(f(y2) / base - 1) > 1e-4                                # the oldest row inside the window counts
    Z = np.column_stack([np.ones(750), X[i - 750:i]])
    ok = np.isfinite(Z).all(axis=1)
    beta, *_ = np.linalg.lstsq(Z[ok], y[i - 750:i][ok], rcond=None)
    r = y[i - 750:i][ok] - Z[ok] @ beta
    s2 = r @ r / (ok.sum() - 4)
    np.testing.assert_allclose(base, np.exp(np.r_[1, X[i]] @ beta + s2 / 2), rtol=1e-10)


def test_harq_clip_keeps_forecasts_in_window_range():
    rng = np.random.default_rng(6)
    n = 400
    X = rng.normal(0, 1, (n, 2))
    y = X @ [3.0, 0.0] + rng.normal(0, 0.1, n)
    Xp = X.copy(); Xp[-1] = [50.0, 0.0]                              # an absurd regressor value
    out = volfc.ols_forecasts(X, y, [n - 1], [n - 301], [n - 1], 100, clip=True, Xpred=Xp[[-1]])
    assert np.isclose(out[0], np.exp(y[n - 301:n - 1].max()))


# ---------------------------------------------------------------- SHAR recovers a leverage asymmetry


def test_shar_recovers_semivariance_asymmetry():
    rng = np.random.default_rng(8)
    n = 4000
    truth = dict(c=0.3, p=0.05, m=0.40, w=0.30, mo=0.15)
    rv = np.full(n, 15.0)
    u = rng.beta(4, 4, n)
    for t in range(22, n):
        lp, ln = np.log(rv[t - 1] * np.sqrt(u[t - 1])), np.log(rv[t - 1] * np.sqrt(1 - u[t - 1]))
        mu = truth["c"] + truth["p"] * lp + truth["m"] * ln + truth["w"] * np.log(rv[t - 5:t].mean()) \
            + truth["mo"] * np.log(rv[t - 22:t].mean())
        rv[t] = np.exp(mu + rng.normal(0, 0.25))
    idx = pd.bdate_range("2000-01-03", periods=n)
    panel = pd.DataFrame({"rv": rv, "rs_pos_vol": rv * np.sqrt(u), "rs_neg_vol": rv * np.sqrt(1 - u)}, index=idx)
    X, y = volfc.design(panel, "H4")
    ok = X.notna().all(axis=1) & y.notna()
    Z = np.column_stack([np.ones(ok.sum()), X[ok].to_numpy(float)])
    b, *_ = np.linalg.lstsq(Z, y[ok].to_numpy(float), rcond=None)
    assert list(X.columns) == ["log_rs_pos", "log_rs_neg", "log_rv_w", "log_rv_m"]
    assert abs(b[1] - truth["p"]) < 0.06 and abs(b[2] - truth["m"]) < 0.06 and b[2] - b[1] > 0.2
    # and out of sample the SHAR beats the symmetric HAR on this process
    pos, lo, hi = volfc.fit_windows(n, volfc.CANDIDATES["H1"])
    f4 = volfc.ols_forecasts(X.to_numpy(float), y.to_numpy(float), pos, lo, hi, 500)
    X1, _ = volfc.design(panel, "H1")
    f1 = volfc.ols_forecasts(X1.to_numpy(float), y.to_numpy(float), pos, lo, hi, 500)
    a = rv[pos]
    assert volfc.losses(a, f4)["qlike"].mean() < volfc.losses(a, f1)["qlike"].mean()


# ---------------------------------------------------------------- DM and MCS


def _noise_losses(rng, T, sds):
    a = np.exp(rng.normal(2.7, 0.3, T))
    return np.column_stack([volfc.losses(a, a * np.exp(rng.normal(0, s, T)))["qlike"] for s in sds])


def test_dm_size_and_power():
    rej = 0
    seeds = 400
    for s in range(seeds):
        L = _noise_losses(np.random.default_rng(1000 + s), 500, [0.2, 0.2])
        rej += volfc.dm_test(L[:, 0], L[:, 1])["p"] < 0.05
    assert 0.02 <= rej / seeds <= 0.09, rej / seeds
    L = _noise_losses(np.random.default_rng(3), 500, [0.15, 0.4])
    r = volfc.dm_test(L[:, 0], L[:, 1])
    assert r["p"] < 0.001 and r["stat"] < 0 and r["lag"] == volfc.nw_lag(500) == 5


def test_mcs_keeps_equals_and_drops_a_worse_model():
    keep_all = 0
    runs = 40
    for s in range(runs):
        L = _noise_losses(np.random.default_rng(2000 + s), 500, [0.2] * 4)
        keep_all += len(volfc.mcs(L, B=300, seed=s)["included"]) == 4
    assert keep_all / runs >= 0.75, keep_all / runs
    L = _noise_losses(np.random.default_rng(9), 500, [0.2, 0.2, 0.2, 0.6])
    m = volfc.mcs(L, ["a", "b", "c", "bad"], B=500)
    assert "bad" not in m["included"] and m["elimination_order"][0] == "bad" and m["pvalues"]["bad"] < 0.10


def test_best_rule():
    def sc(q, p, inc):
        return {"mcs": {"included": inc}, "candidates": {n: {"qlike": q[n], "dm_qlike": {"p": p[n]}} for n in q}}
    q = {n: 1.0 for n in volfc.NAMES}
    p = {n: 0.5 for n in volfc.NAMES}
    assert volfc.choose_best(sc(q, p, list(volfc.NAMES)))["name"] == "H0"
    assert volfc.choose_best(sc(q, p, ["H2", "H5"]))["name"] == "H2"
    q2, p2 = dict(q, H3=0.9, H4=0.8), dict(p, H3=0.01, H4=0.2)
    r = volfc.choose_best(sc(q2, p2, list(volfc.NAMES)))
    assert r["name"] == "H3" and r["upgrade_established"]


def test_forecast_log_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(ml, "ML_DIR", tmp_path)
    c = {"qlike": 0.1, "qlike_vol": 0.05, "mse_log": 0.06, "pct_vs_H0_qlike": 0.0, "dm_qlike": {"p": 1.0},
         "dm_mse_log": {"p": 1.0}, "mcs_p": 1.0, "in_mcs": True}
    s = {"window": {"start": "2021-01-01", "end": "2025-12-31", "days": 1000}, "candidates": {n: c for n in volfc.NAMES}}
    assert volfc._append_log(s) == len(volfc.NAMES)
    assert volfc._append_log(s) == 0
    s2 = dict(s, window={**s["window"], "days": 999})
    assert volfc._append_log(s2) == len(volfc.NAMES)
    lines = [json.loads(x) for x in (tmp_path / "forecast_log.jsonl").read_text().splitlines()]
    assert len(lines) == 2 * len(volfc.NAMES) and {"name", "spec", "window", "scores", "timestamp"} <= set(lines[0])


def test_holdout_is_refused():
    with pytest.raises(registry.HoldoutLocked):
        volfc.forecasts(end="2026-03-31")


# ---------------------------------------------------------------- real data


@pytest.fixture(scope="module")
def real():
    panel = volfc.load_panel(ml.DEV_END)
    return panel, volfc.candidate_forecasts(panel)


@needs_data
def test_real_target_and_h0(real):
    from fnolab.ml import pipeline
    panel, fc = real
    rv = pipeline.realised_series()
    dev = rv[rv.index <= pd.Timestamp(ml.DEV_END)]
    assert panel.index.equals(dev.index) and panel.index.max() <= pd.Timestamp(ml.DEV_END)
    np.testing.assert_allclose(panel["rv_check"], dev, rtol=1e-12)
    want = models.walk_forward_forecast(dev)
    np.testing.assert_allclose(fc["H0"].to_numpy(), want.to_numpy(), rtol=1e-9, equal_nan=True)
    s = models.forecast_scores(dev, fc["H0"])
    assert s["days"] == 1473 and abs(s["r2_log_vs_random_walk"] - 0.1847) < 5e-4
    m = volfc.session_measures(volfc._bars(ml.DEV_END))
    ok = m["var"].notna()
    np.testing.assert_allclose((m["rs_pos"] + m["rs_neg"])[ok], m["var"][ok], rtol=1e-10)


@needs_data
def test_real_no_lookahead(real):
    panel, fc = real
    d = panel.index[1500]
    p = panel.copy()
    later = p.index >= d
    cols = [c for c in p.columns if c != "vix"]
    p.loc[later, cols] = p.loc[later, cols] * 1.9
    p.loc[p.index > d, "vix"] *= 1.9                                  # f_vix row d is the previous close: kept
    got = volfc.candidate_forecasts(p)
    np.testing.assert_allclose(got.loc[d, volfc.NAMES].to_numpy(float), fc.loc[d, volfc.NAMES].to_numpy(float),
                               rtol=1e-12)
