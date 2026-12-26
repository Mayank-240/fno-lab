"""Synthetic-data tests for fnolab.ml.evalx.

Size tolerance declared before running: over 200 seeds the rejection rate's standard error at a true 5% is about
1.5 points, so a test whose rate lies in [0.01, 0.10] is accepted as holding its size."""
import math

import numpy as np
import pytest
from scipy.stats import norm

from fnolab.ml import evalx

SEEDS = 200
SIZE_LO, SIZE_HI = 0.01, 0.10


def _noise(seed, n=300, k=5):
    return np.random.default_rng(seed).normal(0, 1, (n, k))


def test_spa_and_stepm_hold_size_on_noise():
    spa_rej = stepm_rej = 0
    for s in range(SEEDS):
        d = _noise(1000 + s)
        spa_rej += evalx.spa(d, reps=199, seed=s)["p_consistent"] < 0.05
        stepm_rej += any(evalx.stepm(d, alpha=0.05, reps=199, seed=s)["rejected"])
    assert SIZE_LO <= spa_rej / SEEDS <= SIZE_HI, spa_rej / SEEDS
    assert SIZE_LO <= stepm_rej / SEEDS <= SIZE_HI, stepm_rej / SEEDS


def test_spa_and_stepm_detect_planted_series():
    rng = np.random.default_rng(3)
    d = rng.normal(0, 1, (600, 5))
    d -= d.mean(axis=0)          # noise columns exactly mean zero: size is tested separately over 200 seeds
    d[:, 2] += 0.3
    s = evalx.spa(d, reps=999, seed=1)
    assert s["p_consistent"] < 0.01
    assert s["p_lower"] <= s["p_consistent"] <= s["p_upper"]
    r = evalx.stepm(d, alpha=0.05, reps=999, seed=1)
    assert r["rejected"] == [False, False, True, False, False]


def test_psr_matches_closed_form_for_normal_data():
    x = np.random.default_rng(5).normal(0.05, 1, 3000)
    sr, n = evalx.sharpe(x), len(x)
    g3, g4 = evalx.moments(x)
    exact = norm.cdf(sr * math.sqrt(n - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
    assert evalx.psr(x) == pytest.approx(exact, abs=1e-12)
    normal_form = norm.cdf(sr * math.sqrt(n - 1) / math.sqrt(1 + sr ** 2 / 2))   # skew 0, kurtosis 3
    assert evalx.psr(x) == pytest.approx(normal_form, abs=0.02)
    assert evalx.nw_ratio(x) == pytest.approx(1.0, abs=0.15)


def test_min_trl_is_where_psr_reaches_confidence():
    sr, g3, g4 = 0.08, 0.0, 3.0
    v = 1 + (g4 - 1) / 4 * sr ** 2
    n = 1 + v * (norm.ppf(0.95) / sr) ** 2
    assert evalx.psr_from_moments(sr, n, g3, g4) == pytest.approx(0.95, abs=1e-9)
    assert evalx.min_trl(-np.abs(np.random.default_rng(1).normal(size=100))) == float("inf")


def test_newey_west_inflates_with_positive_autocorrelation():
    rng = np.random.default_rng(2)
    e = rng.normal(size=5000)
    x = np.empty_like(e)
    x[0] = e[0]
    for t in range(1, len(e)):
        x[t] = 0.5 * x[t - 1] + e[t]
    assert evalx.nw_ratio(x) > 1.8


def test_shrinkage_limits():
    tight_data = evalx.shrink_sharpe(1.5, 1e-6, 0.68, 0.5)
    assert tight_data["posterior_mean"] == pytest.approx(1.5, abs=1e-6)
    tight_prior = evalx.shrink_sharpe(1.5, 0.5, 0.68, 1e-6)
    assert tight_prior["posterior_mean"] == pytest.approx(0.68, abs=1e-6)
    eq = evalx.shrink_sharpe(1.0, 0.5, 0.0, 0.5)
    assert eq["posterior_mean"] == pytest.approx(0.5) and eq["data_weight"] == pytest.approx(0.5)


def test_effective_n_limits():
    assert evalx.effective_n(0.0, 14) == 14
    assert evalx.effective_n(1.0, 14) == 1
    assert evalx.effective_n(-0.2, 14) == 14          # clipped
    assert evalx.expected_max_sharpe(1.0, 0.01) == 0.0
    assert evalx.expected_max_sharpe(100, 0.01) > evalx.expected_max_sharpe(10, 0.01) > 0
    m = np.random.default_rng(0).normal(size=(2000, 1)) @ np.ones((1, 4))
    assert evalx.avg_corr(m) == pytest.approx(1.0)


def test_stationary_bootstrap_preserves_mean():
    x = np.random.default_rng(9).exponential(size=400)
    idx = evalx.stationary_indices(len(x), 4000, evalx.default_block(len(x)), np.random.default_rng(1))
    means = x[idx].mean(axis=1)
    se = x.std() / math.sqrt(len(x)) / math.sqrt(4000) * 3   # generous: blocks add a little variance
    assert abs(means.mean() - x.mean()) < 4 * se
    counts = np.bincount(idx.ravel(), minlength=len(x))
    assert counts.min() > 0.8 * counts.mean()


def test_tail_and_path_stats():
    x = np.array([1.0, -2.0, 3.0, -4.0, 1.0, 1.0, 1.0, 1.0])
    dd = evalx.drawdown(x)
    assert dd["max_drawdown"] == -4.0 and dd["max_duration"] == 4
    y = np.arange(1, 101, dtype=float) - 50
    assert evalx.cvar(y, 0.95) == pytest.approx(np.mean(y[:5]), abs=1.0)
    assert evalx.sortino(np.array([1.0, 1.0])) != evalx.sortino(np.array([1.0, -1.0]))
