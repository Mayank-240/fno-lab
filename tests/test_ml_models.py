"""fnolab.ml.models against synthetic data with known answers. The noise test (false-positive rate of "supported")
is the one that checks the framework does not fool itself: if it fails, fix the framework, not the test."""
import json

import numpy as np
import pandas as pd
import pytest

from fnolab.backtest import robust
from fnolab.ml import models as M


def _idx(n):
    return pd.bdate_range("2018-01-01", periods=n)


# ---------------------------------------------------------------- RidgeLogistic / RidgeLinear


def test_logistic_recovers_planted_coefficients():
    r = np.random.default_rng(1)
    n = 6000
    X = pd.DataFrame(r.normal(size=(n, 3)), columns=["a", "b", "c"])
    z = 0.3 + 1.0 * X["a"] - 0.5 * X["b"]
    y = pd.Series((r.random(n) < 1 / (1 + np.exp(-z))).astype(float))
    d = M.RidgeLogistic().fit(X, y).describe()
    c = d["coef_per_sd"]
    assert c["a"] == pytest.approx(1.0, abs=0.12) and c["b"] == pytest.approx(-0.5, abs=0.1) and abs(c["c"]) < 0.08
    assert d["intercept"] == pytest.approx(0.3, abs=0.1) and d["converged"]


def _newton_reference(Z, y, C):
    """Independent IRLS/Newton solution of C*sum(logloss) + 0.5*||b||^2 (intercept unpenalised)."""
    A = np.column_stack([np.ones(len(y)), Z])
    P = np.eye(A.shape[1])
    P[0, 0] = 0
    th = np.zeros(A.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-A @ th))
        g = C * A.T @ (p - y) + P @ th
        H = C * (A.T * (p * (1 - p))) @ A + P
        th -= np.linalg.solve(H, g)
    return th


def test_logistic_matches_independent_newton_on_tiny_problem():
    r = np.random.default_rng(2)
    X = pd.DataFrame({"u": r.normal(5, 3, 40), "v": r.normal(-1, 0.2, 40)})
    y = pd.Series((r.random(40) < 0.5 + 0.3 * np.sign(X["u"] - 5)).astype(float))
    Z = ((X - X.mean()) / X.std(ddof=0)).to_numpy()
    for C in (0.1, 10.0):
        m = M.RidgeLogistic(C=C).fit(X, y)
        ref = _newton_reference(Z, y.to_numpy(), C)
        assert m.intercept_ == pytest.approx(ref[0], abs=1e-5)
        assert np.allclose(m.coef_, ref[1:], atol=1e-5)
        # raw-scale coefficients are the per-sd ones divided by the training std
        assert m.describe()["coef_raw"]["u"] == pytest.approx(ref[1] / X["u"].std(ddof=0), rel=1e-4)


def test_models_handle_nan_constant_and_inf_columns():
    r = np.random.default_rng(3)
    n = 300
    X = pd.DataFrame({"a": r.normal(size=n), "const": 4.0, "allnan": np.nan, "b": r.normal(size=n)})
    X.loc[::7, "a"] = np.nan
    X.loc[5, "b"] = np.inf
    y = pd.Series((X["b"].fillna(0).clip(-3, 3) + r.normal(size=n) > 0).astype(float))
    for m in (M.RidgeLogistic().fit(X, y), M.RidgeLinear().fit(X, y)):
        p = m.predict(X)
        assert np.isfinite(p).all() and len(p) == n
        d = m.describe()
        assert set(d["dropped_columns"]) == {"const", "allnan"} and set(d["coef_per_sd"]) == {"a", "b"}
        json.dumps(d, allow_nan=False)
    # one-class training data falls back to a constant
    assert np.ptp(M.RidgeLogistic().fit(X, pd.Series(np.ones(n))).predict(X)) == 0


def test_standardizer_uses_training_rows_only():
    r = np.random.default_rng(4)
    X = pd.DataFrame(r.normal(size=(200, 2)), columns=["a", "b"])
    X.iloc[150:, 0] = np.nan
    s = M.Standardizer().fit(X.iloc[:100])
    Z = s.transform(X.iloc[100:])
    assert np.allclose(Z[50:, 0], (X["a"].iloc[:100].median() - X["a"].iloc[:100].mean()) / X["a"].iloc[:100].std(ddof=0))
    X2 = X.copy()
    X2.iloc[100:] = 1e6
    s2 = M.Standardizer().fit(X2.iloc[:100])
    assert s.mean.equals(s2.mean) and s.std.equals(s2.std) and s.median.equals(s2.median)


def test_ridge_linear_closed_form():
    r = np.random.default_rng(5)
    X = pd.DataFrame(r.normal(2, 3, size=(500, 3)), columns=list("abc"))
    y = 1.0 + 0.8 * X["a"] - 0.3 * X["c"] + r.normal(0, 1, 500)
    m = M.RidgeLinear(alpha=1e-10).fit(X, y)
    ols, *_ = np.linalg.lstsq(np.column_stack([np.ones(500), X.to_numpy()]), y.to_numpy(), rcond=None)
    assert np.allclose(m.predict(X), np.column_stack([np.ones(500), X.to_numpy()]) @ ols, atol=1e-6)
    # with alpha the slope of a lone unit-variance feature shrinks by 1/(1 + alpha)
    x = pd.DataFrame({"a": r.normal(size=1000)})
    x["a"] = (x["a"] - x["a"].mean()) / x["a"].std(ddof=0)
    m = M.RidgeLinear(alpha=0.1).fit(x, 2 * x["a"])
    assert m.coef_[0] == pytest.approx(2 / 1.1)


# ---------------------------------------------------------------- LogHAR


def _sim_har(n, seed, c=-0.9, bd=0.4, bw=0.3, bm=0.2, sd=0.35):
    r = np.random.default_rng(seed)
    rv = np.full(n + 200, np.exp(-9.0))
    for t in range(22, n + 200):
        mu = c + bd * np.log(rv[t - 1]) + bw * np.log(rv[t - 5:t].mean()) + bm * np.log(rv[t - 22:t].mean())
        rv[t] = np.exp(mu + r.normal(0, sd))
    return pd.Series(rv[200:], index=_idx(n))


def test_loghar_recovers_coefficients_and_bias_correction():
    rv = _sim_har(8000, 6)
    m = M.LogHAR().fit(rv)
    c = m.describe()["coef"]
    assert c["log_rv_d"] == pytest.approx(0.4, abs=0.05) and c["log_rv_w"] == pytest.approx(0.3, abs=0.1)
    assert c["log_rv_m"] == pytest.approx(0.2, abs=0.12) and m.sigma2_ == pytest.approx(0.35 ** 2, rel=0.05)
    med = M.LogHAR(bias_correct=False).fit(rv)
    assert np.allclose(m.predict(rv).dropna(), med.predict(rv).dropna() * np.exp(m.sigma2_ / 2))
    # predict_next on data up to t-1 equals the forecast predict() gives for t
    assert m.predict_next(rv.iloc[:3000]) == pytest.approx(m.predict(rv).iloc[3000])


def test_loghar_extra_regressor_is_lagged_and_used():
    r = np.random.default_rng(7)
    n = 3000
    vix = pd.Series(r.normal(0, 1, n), index=_idx(n))
    rv = pd.Series(np.exp(-9 + 0.5 * vix.shift(1).fillna(0) + r.normal(0, 0.2, n)), index=_idx(n))
    m = M.LogHAR().fit(rv, pd.DataFrame({"log_vix": vix}))
    assert m.describe()["coef"]["log_vix"] == pytest.approx(0.5, abs=0.05)
    ex = pd.DataFrame({"log_vix": vix})
    assert m.predict_next(rv.iloc[:2000], ex.iloc[:2000]) == pytest.approx(m.predict(rv, ex).iloc[2000])


def test_walk_forward_har_never_uses_the_future_and_beats_random_walk():
    rv = _sim_har(1500, 8)
    f = M.walk_forward_forecast(rv, min_train=500, refit_every=22)
    assert f.iloc[:500].isna().all() and f.iloc[500:].notna().all()
    for t in (500, 517, 522, 900, 1499):
        rv2 = rv.copy()
        rv2.iloc[t:] = rv2.iloc[t:] * 50          # change day t itself and everything after
        f2 = M.walk_forward_forecast(rv2, min_train=500, refit_every=22)
        assert np.allclose(f.iloc[:t + 1], f2.iloc[:t + 1], equal_nan=True)
    s = M.forecast_scores(rv, f)
    assert s["days"] == 1000 and s["r2_log_vs_random_walk"] > 0.15 and s["r2_log_vs_mean_22d"] > 0
    assert s["qlike"] < s["baselines"]["random_walk"]["qlike"]
    json.dumps(s, allow_nan=False)


# ---------------------------------------------------------------- folds


def test_purged_folds():
    d = _idx(1000)
    folds = M.purged_folds(d, n_folds=6, embargo=1)
    tested = np.concatenate([te for _, te in folds])
    assert sorted(tested) == list(range(1000))           # every row tested exactly once
    for tr, te in folds:
        assert np.all(np.diff(te) == 1)                  # contiguous
        assert not set(tr) & set(te)
        lo, hi = te[0], te[-1]
        assert not set(tr) & {lo - 1, hi + 1}           # embargo
        assert len(tr) == 1000 - len(te) - (lo > 0) - (hi < 999)
    with pytest.raises(ValueError):
        M.purged_folds(d[::-1])


def test_walk_forward_folds():
    d = _idx(1000)
    folds = M.walk_forward_folds(d, min_train=500, test_size=125, embargo=1)
    tested = np.concatenate([te for _, te in folds])
    assert len(tested) == len(set(tested)) and tested.min() == 501 and tested.max() == 999
    for tr, te in folds:
        assert tr.max() < te.min() - 1                   # strictly earlier, with the embargo gap
        assert tr.min() == 0 and len(tr) >= 500
    assert len(folds[0][0]) == 500
    # a short remainder is merged rather than left as a tiny fold
    assert all(len(te) >= 62 for _, te in M.walk_forward_folds(_idx(1010), 500, 125))


# ---------------------------------------------------------------- evaluate_filter


def _edge(seed, n=1200, strength=0.5):
    r = np.random.default_rng(seed)
    X = pd.DataFrame(r.normal(size=(n, 4)), index=_idx(n), columns=["signal", "n1", "n2", "n3"])
    pnl = pd.Series(strength * X["signal"] + r.normal(0, 1, n), index=_idx(n))
    return X, pnl


@pytest.mark.parametrize("seed", [10, 11, 12])
def test_planted_edge_is_found(seed):
    X, pnl = _edge(seed)
    pnl.iloc[::13] = np.nan                               # untraded days are dropped
    o = M.evaluate_filter(X, pnl, M.RidgeLogistic, min_train=400, test_size=100)
    assert o["verdict"] == "supported", o["verdict_reasons"]
    assert o["uplift"] > 0 and o["uplift_ci90"][0] > 0 and o["permutation"]["p"] < 0.01
    assert o["auc"] > 0.6 and o["brier_skill"] > 0
    assert o["model"]["coef_per_sd"]["signal"] > 0.3
    assert o["days"] == len(o["predictions"]) == sum(f["days"] for f in o["folds"])
    assert set(o["predictions"][0]) == {"date", "prob", "taken", "pnl"}
    assert {"days", "taken", "take_all_mean", "take_all_sharpe_daily", "take_all_total", "filtered_mean_taken",
            "filtered_sharpe_daily", "filtered_total", "uplift", "auc", "brier", "brier_base"} <= set(o["folds"][0])
    json.dumps(o, allow_nan=False)


def test_planted_edge_linear_target_and_purged_folds():
    X, pnl = _edge(13)
    o = M.evaluate_filter(X, pnl, M.RidgeLinear, target="pnl", folds="purged")
    assert o["verdict"] == "supported" and o["days"] == 1200 and "pred_pnl" in o["predictions"][0]
    json.dumps(o, allow_nan=False)


def test_fold_fits_never_see_their_test_rows():
    X, pnl = _edge(14, n=900)
    base = M.evaluate_filter(X, pnl, folds="purged", n_folds=6)
    k = 2
    te = M.purged_folds(X.index, 6)[k][1]
    X2, pnl2 = X.copy(), pnl.copy()
    X2.iloc[te] = 99.0
    pnl2.iloc[te] = -pnl2.iloc[te] * 7
    o = M.evaluate_filter(X2, pnl2, folds="purged", n_folds=6)
    assert o["folds"][k]["coef_per_sd"] == base["folds"][k]["coef_per_sd"]
    assert o["folds"][k]["threshold"] == base["folds"][k]["threshold"]
    # changing only the outcomes of block k leaves block k's decisions untouched
    o = M.evaluate_filter(X, pnl2, folds="purged", n_folds=6)
    p0 = [x["prob"] for x in base["predictions"][te[0]:te[-1] + 1]]
    p1 = [x["prob"] for x in o["predictions"][te[0]:te[-1] + 1]]
    assert p0 == p1


def _null(seed, n=1000):
    """Three adversarial null cases, cycling with the seed: iid; persistent AR(1) features with volatility
    clustering and mean regimes in P&L; persistent features with a losing (negative-drift) template."""
    r = np.random.default_rng(seed)
    kind = ("iid", "persist", "drift")[seed % 3]
    idx = _idx(n)
    if kind == "iid":
        return kind, pd.DataFrame(r.normal(size=(n, 5)), index=idx, columns=list("abcde")), pd.Series(r.normal(0, 1, n), index=idx)
    e = r.normal(size=(n, 5))
    X = np.zeros((n, 5))
    for t in range(1, n):
        X[t] = 0.97 * X[t - 1] + e[t]
    vol = np.exp(np.convolve(r.normal(0, 0.3, n), np.ones(20) / np.sqrt(20), "same"))
    if kind == "persist":
        mean = np.repeat(r.normal(0, 0.3, n // 100 + 1), 100)[:n]
        mean -= mean.mean()                               # zero-mean P&L, so the expected uplift is 0
    else:
        mean = -0.15
    return kind, pd.DataFrame(X, index=idx, columns=list("abcde")), pd.Series(mean + vol * r.normal(0, 1, n), index=idx)


def test_noise_false_positive_rate():
    res = []
    for seed in range(200):
        kind, X, pnl = _null(seed)
        o = M.evaluate_filter(X, pnl, min_train=400, test_size=100, include_predictions=False, n_boot=1000)
        res.append((kind, o["verdict"], o["uplift"], o["uplift_vs_null"], o["permutation"]["p"]))
    df = pd.DataFrame(res, columns=["kind", "verdict", "uplift", "vs_null", "p"])
    rates = df.assign(sup=df["verdict"] == "supported").groupby("kind")["sup"].mean()
    print("\nfalse 'supported' rate by case:", rates.round(3).to_dict(), "overall", round((df["verdict"] == "supported").mean(), 3),
          "| p<0.05:", round((df["p"] < 0.05).mean(), 3))
    assert (df["verdict"] == "supported").mean() <= 0.06
    assert (df["p"] < 0.05).mean() <= 0.08                 # the permutation p-value itself is calibrated
    zero = df[df["kind"] != "drift"]["uplift"]               # zero-mean templates: mean uplift ~ 0
    assert abs(zero.mean()) < 3 * zero.std() / np.sqrt(len(zero))
    assert abs(df["vs_null"].mean()) < 3 * df["vs_null"].std() / np.sqrt(len(df))
    # on the losing template random skipping "helps": raw uplift is positive, the permutation test must absorb it
    assert df[df["kind"] == "drift"]["uplift"].mean() > 0


def test_degenerate_filters_are_no_evidence():
    X, pnl = _edge(15, n=800)
    always = M.evaluate_filter(X, pnl.abs() + 1, min_train=300, test_size=100)  # every day profitable -> constant model
    assert always["days_taken"] in (0, always["days"]) and always["verdict"] == "no evidence"
    assert M.permutation_p(np.ones(10), np.zeros(10, bool))["p"] == 1.0
    few = M.evaluate_filter(X.iloc[:450], pnl.iloc[:450], min_train=300, test_size=100)
    assert few["verdict"] == "no evidence" and any("too little" in s for s in few["verdict_reasons"])


def test_permutation_shift_null_matches_bruteforce():
    r = np.random.default_rng(16)
    p, t = r.normal(size=97), r.random(97) < 0.4
    brute = np.array([p[np.roll(t, k)].sum() for k in range(97)])
    assert np.allclose(M.shift_null(p, t), brute)


def test_leak_check_flags_contaminated_feature():
    r = np.random.default_rng(17)
    n = 900
    pnl = pd.Series(r.normal(0, 1, n), index=_idx(n))
    X = pd.DataFrame(r.normal(size=(n, 4)), index=_idx(n), columns=["n1", "n2", "n3", "n4"])
    X["same_day_close"] = pnl + r.normal(0, 0.5, n)
    lc = M.leak_check(X, pnl)
    assert lc["flagged"] == ["same_day_close"] and not lc["ok"]
    assert all(abs(lc["auc"][c] - 0.5) < 0.1 for c in ["n1", "n2", "n3", "n4"])
    X2, pnl2 = _edge(18)                                  # a genuine but modest edge is not flagged
    assert M.leak_check(X2, pnl2)["ok"]


def test_deflated_wrapper():
    r = np.random.default_rng(19)
    x = r.normal(150, 2000, 500)
    x[::50] = np.nan
    trials = r.normal(0, 0.05, 40)
    d = M.deflated(x, np.r_[trials, np.nan])
    assert d == robust.deflated_sharpe(x[np.isfinite(x)], trials)
    assert M.deflated(x, [0.1]) is None


def test_model_protocol():
    assert isinstance(M.RidgeLogistic(), M.Model) and isinstance(M.RidgeLinear(), M.Model)
