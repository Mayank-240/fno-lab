"""How much of a result could be luck. Implemented from the published methods, no outside code:

* stationary block bootstrap (Politis & Romano 1994) for confidence intervals and a
  Monte Carlo drawdown distribution: resampling in blocks keeps the clustering of
  good and bad days that plain shuffling destroys;
* probabilistic and deflated Sharpe ratio (Bailey & Lopez de Prado 2012, 2014): the
  chance the true Sharpe is above zero, after allowing for skew, fat tails and the
  number of settings tried;
* probability of backtest overfitting by combinatorially symmetric cross-validation
  (Bailey, Borwein, Lopez de Prado & Zhu 2015): how often the in-sample winner ends
  up in the bottom half out of sample.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from fnolab.fmt import inr

EULER = 0.5772156649015329


def _stationary_indices(n: int, reps: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """reps x n index matrix: each step continues the block with prob 1 - 1/mean_block, else jumps."""
    jump = rng.random((reps, n)) < 1.0 / mean_block
    jump[:, 0] = True
    starts = rng.integers(0, n, size=(reps, n))
    idx = np.empty((reps, n), dtype=np.int64)
    cur = starts[:, 0]
    for t in range(n):
        cur = np.where(jump[:, t], starts[:, t], (cur + 1) % n)
        idx[:, t] = cur
    return idx


def _max_dd(paths: np.ndarray) -> np.ndarray:
    eq = np.cumsum(paths, axis=1)
    peak = np.maximum(np.maximum.accumulate(eq, axis=1), 0.0)
    return (eq - peak).min(axis=1)


def bootstrap(pnl: np.ndarray, capital: float = 0.0, reps: int = 2000, seed: int = 7) -> dict:
    """90% intervals for daily mean, Sharpe and max drawdown, plus a drawdown distribution."""
    pnl = np.asarray(pnl, float)
    n = len(pnl)
    if n < 60 or pnl.std() == 0:
        return {}
    block = max(2.0, n ** (1 / 3))  # standard rule-of-thumb block length
    paths = pnl[_stationary_indices(n, reps, block, np.random.default_rng(seed))]
    means = paths.mean(axis=1)
    sharpes = means / paths.std(axis=1) * np.sqrt(252)
    dds = _max_dd(paths)
    q = lambda x: [float(v) for v in np.percentile(x, [5, 50, 95])]
    out = {
        "sessions": n, "block_days": round(block, 1), "reps": reps,
        "net_pnl": [float(v * n) for v in np.percentile(means, [5, 50, 95])],
        "sharpe": q(sharpes), "max_drawdown": q(dds)[::-1],  # worst case last -> report as [mild, median, severe]
        "prob_loss": float((means <= 0).mean()),
        "drawdown_95": float(np.percentile(dds, 5)),
    }
    if capital:
        out["prob_drawdown_over_half_capital"] = float((dds <= -0.5 * capital).mean())
    return out


def probabilistic_sharpe(pnl: np.ndarray, benchmark_per_period: float = 0.0) -> float | None:
    """P(true Sharpe > benchmark), per-period units, corrected for skew and kurtosis."""
    x = np.asarray(pnl, float)
    n = len(x)
    if n < 30 or x.std(ddof=1) == 0:
        return None
    sr = x.mean() / x.std(ddof=1)
    g3, g4 = float(skew(x)), float(kurtosis(x, fisher=False))
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr * sr, 1e-12))
    return float(norm.cdf((sr - benchmark_per_period) * np.sqrt(n - 1) / denom))


def deflated_sharpe(pnl: np.ndarray, trial_sharpes: np.ndarray) -> dict | None:
    """PSR against the Sharpe you would expect from the best of N unskilled trials."""
    trial_sharpes = np.asarray(trial_sharpes, float)
    n_trials = len(trial_sharpes)
    if n_trials < 2:
        return None
    v = float(np.var(trial_sharpes, ddof=1))
    expected_max = np.sqrt(v) * ((1 - EULER) * norm.ppf(1 - 1 / n_trials) + EULER * norm.ppf(1 - 1 / (n_trials * np.e)))
    p = probabilistic_sharpe(pnl, float(expected_max))
    return None if p is None else {"dsr": p, "expected_max_sharpe_per_day": float(expected_max), "trials": n_trials}


def pbo(daily: pd.DataFrame, blocks: int = 8) -> dict | None:
    """daily: rows = sessions, one column of P&L per setting. Returns the probability of overfitting."""
    m = daily.to_numpy(float)
    t, n = m.shape
    if n < 4 or t < blocks * 15:
        return None
    parts = np.array_split(np.arange(t), blocks)
    sums = np.stack([m[p].sum(axis=0) for p in parts])       # blocks x settings
    sq = np.stack([(m[p] ** 2).sum(axis=0) for p in parts])
    cnt = np.array([len(p) for p in parts], float)[:, None]

    def sharpe(sel):
        k = cnt[sel].sum()
        mean = sums[sel].sum(axis=0) / k
        var = sq[sel].sum(axis=0) / k - mean ** 2
        return np.where(var > 0, mean / np.sqrt(np.maximum(var, 1e-18)), 0.0)

    logits, degrade = [], []
    all_blocks = set(range(blocks))
    for ins in combinations(range(blocks), blocks // 2):
        oos = sorted(all_blocks - set(ins))
        s_in, s_out = sharpe(list(ins)), sharpe(oos)
        best = int(np.argmax(s_in))
        rank = (s_out < s_out[best]).sum() + 0.5 * (s_out == s_out[best]).sum()  # mid-rank, 0.5..n-0.5
        w = rank / n
        w = min(max(w, 0.5 / n), 1 - 0.5 / n)
        logits.append(np.log(w / (1 - w)))
        degrade.append((s_in[best], s_out[best]))
    logits = np.array(logits)
    d = np.array(degrade)
    return {"pbo": float((logits <= 0).mean()), "splits": int(len(logits)), "settings": int(n),
            "oos_loss_share": float((d[:, 1] <= 0).mean())}


# ---------------------------------------------------------------- findings


def result_findings(daily: pd.DataFrame, capital: float) -> tuple[dict, list[dict]]:
    if daily.empty:
        return {}, []
    pnl = daily["pnl"].to_numpy(float)
    b = bootstrap(pnl, capital)
    f = []
    if not b:
        return {}, [{"level": "info", "headline": "Too few sessions for confidence intervals", "rule": "needs 60 or more"}]
    lo, mid, hi = b["net_pnl"]
    lvl = "good" if lo > 0 else "risk" if hi < 0 or b["prob_loss"] > 0.4 else "watch"
    f.append({"level": lvl, "headline": f"Resampling the days gives a 90% range for net P&L of {inr(lo)} to {inr(hi)}; {b['prob_loss'] * 100:.0f}% of resamples lose money",
              "rule": "good if the whole range is above zero; risk if over 40% of resamples lose. Block bootstrap, so streaks are kept"})
    f.append({"level": "info", "headline": f"A drawdown of {inr(b['drawdown_95'])} or worse appears in 1 resample in 20 (the backtest's own was {inr(float((np.cumsum(pnl) - np.maximum(np.maximum.accumulate(np.cumsum(pnl)), 0)).min()))})",
              "rule": "size for the resampled drawdown, not the single one the backtest happened to show"})
    if capital and b.get("prob_drawdown_over_half_capital", 0) > 0.05:
        p = b["prob_drawdown_over_half_capital"]
        f.append({"level": "risk" if p > 0.2 else "watch", "headline": f"{p * 100:.0f}% of resamples lose more than half the capital at some point",
                  "rule": "watch above 5%, risk above 20%"})
    psr = probabilistic_sharpe(pnl)
    if psr is not None:
        b["psr"] = psr
        f.append({"level": "good" if psr > 0.95 else "watch" if psr > 0.8 else "risk",
                  "headline": f"{psr * 100:.0f}% probability the true Sharpe ratio is above zero, allowing for skew and fat tails",
                  "rule": "good above 95%, risk at 80% or less. This ignores any tuning you did; a sweep's deflated figure is stricter"})
    return b, f


def sweep_robustness(daily: pd.DataFrame, best_col: str) -> list[dict]:
    """Deflated Sharpe of the best setting and PBO across all settings."""
    f = []
    if daily.shape[1] < 2 or len(daily) < 60:
        return f
    sd = daily.std(ddof=1).replace(0, np.nan)
    trial = (daily.mean() / sd).fillna(0.0).to_numpy()
    d = deflated_sharpe(daily[best_col].to_numpy(float), trial)
    if d:
        f.append({"level": "good" if d["dsr"] > 0.95 else "watch" if d["dsr"] > 0.8 else "risk",
                  "headline": f"Deflated Sharpe: {d['dsr'] * 100:.0f}% probability the best setting has real skill after allowing for {d['trials']} settings tried",
                  "rule": "good above 95%, risk at 80% or less. The more settings tried, the higher the bar"})
    p = pbo(daily)
    if p:
        f.append({"level": "risk" if p["pbo"] > 0.5 else "watch" if p["pbo"] > 0.05 else "good",
                  "headline": f"Probability of overfitting {p['pbo'] * 100:.0f}%: in that share of {p['splits']} half-and-half splits the in-sample winner landed in the bottom half out of sample",
                  "rule": "good at 5% or less, risk above 50%; in between is inconclusive. On pure noise this figure averages about 45% but swings from 10% to 90% between samples, so only the extremes mean much"})
    elif daily.shape[1] < 4:
        f.append({"level": "info", "headline": "Too few settings to estimate the probability of overfitting", "rule": "needs 4 or more settings and about 120 sessions"})
    return f
