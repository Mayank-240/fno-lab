"""Pure statistics for re-scoring stored results. No file access, no registry, no dates: arrays in, numbers out.

Every function states its formula and where it comes from. "Daily" Sharpe = mean / std (ddof=1) of the per-session
series, not annualised; annualised = daily x sqrt(252).

    sharpe, moments            sample Sharpe, skewness, (non-excess) kurtosis
    newey_west_var             Bartlett-kernel long-run variance (Newey & West 1987), lag rule of Newey & West 1994
    psr, min_trl               probabilistic Sharpe ratio and minimum track record length (Bailey & Lopez de Prado 2012)
    expected_max_sharpe, dsr   deflated Sharpe ratio (Bailey & Lopez de Prado 2014)
    effective_n, avg_corr      effective number of trials from the average pairwise correlation
    cvar, drawdown, sortino    tail and path statistics
    shrink_sharpe              normal-normal Bayesian shrinkage of a Sharpe estimate
    stationary_indices         stationary bootstrap (Politis & Romano 1994)
    spa                        Hansen (2005) test for superior predictive ability, benchmark zero
    stepm                      Romano & Wolf (2005) stepwise multiple testing, studentised, one-sided
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER = 0.5772156649015329
ANN = 252


# ---------------------------------------------------------------- moments


def sharpe(x) -> float:
    """mean / std (ddof=1); NaN when undefined."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else float("nan")


def moments(x) -> tuple[float, float]:
    """(skewness, kurtosis) with kurtosis NOT in excess (normal = 3), biased sample estimators as in Bailey & LdP."""
    x = np.asarray(x, float)
    if len(x) < 3 or x.std() == 0:
        return float("nan"), float("nan")
    return float(skew(x)), float(kurtosis(x, fisher=False))


def nw_lags(n: int) -> int:
    """Newey & West (1994) automatic rule: floor(4 (n/100)^(2/9))."""
    return int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0)))


def newey_west_var(x, lags: int | None = None) -> float:
    """Long-run variance of x with Bartlett weights (Newey & West 1987):
        S = g0 + 2 sum_{l=1..L} (1 - l/(L+1)) g_l,   g_l = (1/n) sum_t (x_t - m)(x_{t-l} - m).
    Always >= 0 for the Bartlett kernel."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float("nan")
    L = nw_lags(n) if lags is None else int(lags)
    e = x - x.mean()
    s = float(e @ e) / n
    for l in range(1, min(L, n - 1) + 1):
        s += 2.0 * (1 - l / (L + 1)) * float(e[l:] @ e[:-l]) / n
    return max(s, 0.0)


def nw_ratio(x, lags: int | None = None) -> float:
    """Long-run variance / plain variance (both 1/n). 1 for serially uncorrelated data, >1 with positive
    autocorrelation. Used to scale the variance of the Sharpe estimate (an approximation in the spirit of Lo 2002:
    the iid formula's variance is multiplied by the autocorrelation inflation of the mean)."""
    x = np.asarray(x, float)
    v = x.var()
    return float(newey_west_var(x, lags) / v) if v > 0 else float("nan")


# ---------------------------------------------------------------- PSR / MinTRL / DSR


def sr_variance_term(sr: float, g3: float, g4: float) -> float:
    """1 - g3 SR + (g4 - 1)/4 SR^2: n-1 times the asymptotic variance of the Sharpe estimate under non-normal iid
    returns (Mertens 2002, as used by Bailey & Lopez de Prado 2012). Floored at a tiny positive number."""
    return max(1 - g3 * sr + (g4 - 1) / 4 * sr * sr, 1e-12)


def psr_from_moments(sr: float, n: int, g3: float, g4: float, sr_star: float = 0.0, nw: float = 1.0) -> float:
    """PSR = Phi( (SR - SR*) sqrt(n-1) / sqrt(nw * (1 - g3 SR + (g4-1)/4 SR^2)) )   (Bailey & Lopez de Prado 2012,
    eq. for the probabilistic Sharpe ratio; nw = Newey-West variance ratio, 1 = their iid version)."""
    return float(norm.cdf((sr - sr_star) * math.sqrt(n - 1) / math.sqrt(nw * sr_variance_term(sr, g3, g4))))


def psr(x, sr_star: float = 0.0, newey_west: bool = False) -> float | None:
    """Probabilistic Sharpe ratio of the daily series x against a daily benchmark Sharpe sr_star.
    With newey_west=True the variance term is multiplied by nw_ratio(x). None if n < 30 or no variance."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 30 or x.std(ddof=1) == 0:
        return None
    sr = sharpe(x)
    g3, g4 = moments(x)
    q = nw_ratio(x) if newey_west else 1.0
    return psr_from_moments(sr, n, g3, g4, sr_star, q)


def min_trl(x, sr_star: float = 0.0, alpha: float = 0.05, newey_west: bool = False) -> float | None:
    """Minimum track record length (Bailey & Lopez de Prado 2012):
        MinTRL = 1 + (1 - g3 SR + (g4-1)/4 SR^2) (z_{1-alpha} / (SR - SR*))^2       [in observations]
    Infinite when SR <= SR*. Optional Newey-West scaling of the variance term as in psr."""
    x = np.asarray(x, float)
    if len(x) < 30 or x.std(ddof=1) == 0:
        return None
    sr = sharpe(x)
    if sr <= sr_star:
        return float("inf")
    g3, g4 = moments(x)
    q = nw_ratio(x) if newey_west else 1.0
    return float(1 + q * sr_variance_term(sr, g3, g4) * (norm.ppf(1 - alpha) / (sr - sr_star)) ** 2)


def expected_max_sharpe(n_trials: float, var_trials: float) -> float:
    """Expected maximum of n_trials unskilled Sharpe estimates with cross-trial variance var_trials
    (Bailey & Lopez de Prado 2014, False Strategy Theorem approximation):
        SR0 = sqrt(V) [ (1 - gamma) Phi^-1(1 - 1/N) + gamma Phi^-1(1 - 1/(N e)) ],  gamma = Euler-Mascheroni.
    The approximation is for N >= 2; for N <= 1 the expected best of one unskilled trial is 0 and that is returned.
    Non-integer N (an effective count) is plugged in as is; the result is floored at 0."""
    if not np.isfinite(n_trials) or n_trials <= 1 or not np.isfinite(var_trials) or var_trials <= 0:
        return 0.0
    v = math.sqrt(var_trials) * ((1 - EULER) * norm.ppf(1 - 1 / n_trials) + EULER * norm.ppf(1 - 1 / (n_trials * math.e)))
    return float(max(v, 0.0))


def dsr(x, n_trials: float, var_trials: float, newey_west: bool = False) -> dict | None:
    """Deflated Sharpe ratio = PSR(x) against SR0 = expected_max_sharpe(n_trials, var_trials)."""
    sr0 = expected_max_sharpe(n_trials, var_trials)
    p = psr(x, sr0, newey_west)
    return None if p is None else {"dsr": p, "sr0_daily": sr0, "n_trials": float(n_trials), "var_trials": float(var_trials)}


def avg_corr(m: np.ndarray) -> float:
    """Average off-diagonal Pearson correlation of the columns of m (columns with no variance are dropped)."""
    m = np.asarray(m, float)
    keep = m.std(axis=0) > 0
    m = m[:, keep]
    k = m.shape[1]
    if k < 2:
        return float("nan")
    c = np.corrcoef(m, rowvar=False)
    return float((c.sum() - k) / (k * (k - 1)))


def effective_n(rho_bar: float, m: int) -> float:
    """N_eff = rho + (1 - rho) M. Gives M independent trials at rho = 0 and 1 at rho = 1. Attributed in practitioner
    write-ups to Lopez de Prado's work on effective trial counts; the source is UNVERIFIED here. A simple reading:
    it interpolates linearly between 'all trials identical' and 'all independent'. rho is clipped to [0, 1]."""
    r = min(max(float(rho_bar), 0.0), 1.0)
    return r + (1 - r) * m


# ---------------------------------------------------------------- tails and paths


def cvar(x, level: float = 0.95) -> float:
    """Expected shortfall: the mean of the days at or below the (1 - level) empirical quantile (a P&L, so negative
    numbers are losses)."""
    x = np.asarray(x, float)
    if not len(x):
        return float("nan")
    q = np.quantile(x, 1 - level)
    return float(x[x <= q].mean())


def drawdown(x) -> dict:
    """Max drawdown of the cumulative P&L starting from 0 (peak floored at 0, as in robust.py) and the longest spell
    under a previous peak, in observations (still open at the end counts to the end)."""
    x = np.asarray(x, float)
    if not len(x):
        return {"max_drawdown": 0.0, "max_duration": 0, "trough_index": None}
    eq = np.cumsum(x)
    peak = np.maximum(np.maximum.accumulate(eq), 0.0)
    dd = eq - peak
    under = dd < 0
    longest = cur = 0
    for u in under:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    return {"max_drawdown": float(dd.min()), "max_duration": int(longest), "trough_index": int(dd.argmin())}


def sortino(x, ann: int = ANN) -> float:
    """mean / sqrt(mean(min(x, 0)^2)) x sqrt(ann) (target 0, downside deviation over all observations)."""
    x = np.asarray(x, float)
    dd = math.sqrt(float(np.mean(np.minimum(x, 0.0) ** 2))) if len(x) else 0.0
    return float(x.mean() / dd * math.sqrt(ann)) if dd > 0 else float("nan")


def shrink_sharpe(sr_hat: float, se: float, prior_mean: float, prior_sd: float) -> dict:
    """Normal-normal posterior for a Sharpe ratio: estimate ~ N(true, se^2), true ~ N(prior_mean, prior_sd^2):
        post_mean = (prior_mean/prior_sd^2 + sr_hat/se^2) / (1/prior_sd^2 + 1/se^2),  post_var = 1/(1/prior_sd^2 + 1/se^2)
    (standard conjugate result). Weight on the data w = prior_sd^2 / (prior_sd^2 + se^2)."""
    w = prior_sd ** 2 / (prior_sd ** 2 + se ** 2) if (prior_sd > 0 or se > 0) else 0.0
    mean = w * sr_hat + (1 - w) * prior_mean
    sd = math.sqrt(1.0 / (1.0 / prior_sd ** 2 + 1.0 / se ** 2)) if prior_sd > 0 and se > 0 else 0.0
    return {"posterior_mean": float(mean), "posterior_sd": float(sd), "data_weight": float(w),
            "prob_positive": float(norm.cdf(mean / sd)) if sd > 0 else float(mean > 0)}


def sharpe_se_annual(x, newey_west: bool = True, ann: int = ANN) -> float:
    """Standard error of the annualised Sharpe: sqrt(ann * nw * (1 - g3 SR + (g4-1)/4 SR^2) / (n - 1))."""
    x = np.asarray(x, float)
    sr = sharpe(x)
    g3, g4 = moments(x)
    q = nw_ratio(x) if newey_west else 1.0
    return float(math.sqrt(ann * q * sr_variance_term(sr, g3, g4) / (len(x) - 1)))


# ---------------------------------------------------------------- bootstrap


def stationary_indices(n: int, reps: int, mean_block: float, rng: np.random.Generator, length: int | None = None) -> np.ndarray:
    """reps x length index matrix (length defaults to n) for the stationary bootstrap (Politis & Romano 1994): start
    at a uniform index, continue the block (wrapping circularly) with prob 1 - 1/mean_block, else jump to a new
    uniform index. Wrapping keeps every index equally likely, so the bootstrap mean is unbiased for the sample mean."""
    length = n if length is None else length
    jump = rng.random((reps, length)) < 1.0 / mean_block
    jump[:, 0] = True
    starts = rng.integers(0, n, size=(reps, length))
    idx = np.empty((reps, length), dtype=np.int64)
    cur = starts[:, 0]
    for t in range(length):
        cur = np.where(jump[:, t], starts[:, t], (cur + 1) % n)
        idx[:, t] = cur
    return idx


def default_block(n: int) -> float:
    """Mean block length n^(1/3), the rule of thumb already used in backtest/robust.py."""
    return max(2.0, n ** (1 / 3))


def _boot_means(d: np.ndarray, reps: int, block: float, seed: int) -> np.ndarray:
    """reps x K matrix of bootstrap column means, computed in chunks to bound memory."""
    n = d.shape[0]
    rng = np.random.default_rng(seed)
    out = np.empty((reps, d.shape[1]))
    step = max(1, 4_000_000 // max(n * d.shape[1], 1))
    for a in range(0, reps, step):
        b = min(reps, a + step)
        idx = stationary_indices(n, b - a, block, rng)
        out[a:b] = d[idx].mean(axis=1)
    return out


def spa(d, reps: int = 2000, block: float | None = None, seed: int = 11) -> dict:
    """Hansen (2005) SPA test of H0: max_k E[d_k] <= 0 (benchmark zero), d = T x K matrix of daily P&L.

    t_k = sqrt(n) dbar_k / w_k with w_k the bootstrap std of sqrt(n) dbar*_k; T = max(0, max_k t_k).
    Bootstrap: Z*_k = dbar*_k - g(dbar_k), T* = max(0, max_k sqrt(n) Z*_k / w_k), p = share of T* >= T, with
        lower       g(x) = max(x, 0)                                   (liberal)
        consistent  g(x) = x 1{ sqrt(n) x / w >= -sqrt(2 ln ln n) }    (Hansen's recommended p-value)
        upper       g(x) = x                                           (White's reality check, conservative)
    Columns with zero variance get t = 0 and never drive the maximum. p = 1 when T = 0."""
    d = np.asarray(d, float)
    n, k = d.shape
    block = default_block(n) if block is None else block
    dbar = d.mean(axis=0)
    bm = _boot_means(d, reps, block, seed)
    w = np.sqrt(n) * bm.std(axis=0)
    w = np.where(w > 0, w, np.inf)
    t = np.sqrt(n) * dbar / w
    T = max(0.0, float(t.max()))
    thr = -math.sqrt(2 * math.log(math.log(n)))
    out = {}
    for name, g in (("lower", np.maximum(dbar, 0.0)),
                    ("consistent", np.where(t >= thr, dbar, 0.0)),
                    ("upper", dbar)):
        Z = np.sqrt(n) * (bm - g) / w
        Tb = np.maximum(Z.max(axis=1), 0.0)
        out[name] = float(np.mean(Tb >= T)) if T > 0 else 1.0
    return {"stat": T, "p_lower": out["lower"], "p_consistent": out["consistent"], "p_upper": out["upper"],
            "t": [float(v) for v in t], "reps": reps, "block": float(block), "n": int(n), "k": int(k)}


def stepm(d, alpha: float = 0.05, reps: int = 2000, block: float | None = None, seed: int = 13) -> dict:
    """Romano & Wolf (2005) StepM, studentised, one-sided (H0_k: E[d_k] <= 0), stationary bootstrap.

    t_k = sqrt(n) dbar_k / w_k (w_k = bootstrap std of sqrt(n) dbar*_k). Step j: among the not-yet-rejected set A,
    c_j = (1 - alpha) quantile of max_{k in A} sqrt(n) (dbar*_k - dbar_k) / w_k; reject every k in A with t_k > c_j;
    repeat until a step rejects nothing. Controls the family-wise error rate asymptotically."""
    d = np.asarray(d, float)
    n, k = d.shape
    block = default_block(n) if block is None else block
    dbar = d.mean(axis=0)
    bm = _boot_means(d, reps, block, seed)
    w = np.sqrt(n) * bm.std(axis=0)
    w = np.where(w > 0, w, np.inf)
    t = np.sqrt(n) * dbar / w
    Z = np.sqrt(n) * (bm - dbar) / w
    active = np.ones(k, dtype=bool)
    rejected = np.zeros(k, dtype=bool)
    crit = []
    while active.any():
        c = float(np.quantile(Z[:, active].max(axis=1), 1 - alpha))
        crit.append(c)
        new = active & (t > c)
        if not new.any():
            break
        rejected |= new
        active &= ~new
    return {"rejected": [bool(v) for v in rejected], "t": [float(v) for v in t], "critical": crit, "alpha": alpha,
            "reps": reps, "block": float(block)}
