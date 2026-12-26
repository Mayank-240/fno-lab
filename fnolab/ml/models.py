"""Models and honest validation for "when has this fixed option template paid?".

Pure: every function takes arrays / DataFrames and returns numbers or JSON-friendly dicts. Nothing here reads the
project's data files, the trial registry or the holdout lock; the caller wires those up (and must keep holdout dates
out of everything passed in).

    Standardizer      train-only preprocessing: inf -> NaN, median imputation, drop constant / all-NaN columns, z-score
    RidgeLogistic     L2 logistic regression (scipy L-BFGS, analytic gradient); predict() = P(day is profitable)
    RidgeLinear       closed-form ridge; predict() = expected P&L of the day
    LogHAR            log-HAR realised-volatility forecast, walk_forward_forecast, forecast_scores
    purged_folds      contiguous k-fold blocks with an embargo on both sides of each test block
    walk_forward_folds expanding window, train strictly before test with an embargo gap
    evaluate_filter   the take/skip experiment for ONE template, all out of sample, with a verdict
    leak_check        flags single features whose univariate out-of-sample AUC is implausibly high
    deflated          thin wrapper over robust.deflated_sharpe for the registry's true trial count

Model protocol (so a tree model can be dropped in later): any object with
    fit(X: DataFrame, y: Series, sample_weight=None) -> self
    predict(X: DataFrame) -> np.ndarray      the SCORE the filter thresholds (a probability for target="positive",
                                              an expected P&L for target="pnl")
    describe() -> dict                        JSON-friendly summary for display
A model must do its own preprocessing inside fit/predict using training rows only (see Standardizer).

PRE-DECLARED CONSTANTS AND RULES (fixed before any result was seen; changing them spends trial budget)
---------------------------------------------------------------------------------------------------------
* No hyperparameter search anywhere in this module. Each tuned variant would be another trial.
* RidgeLogistic: C = 0.1 on standardised features, sklearn convention: minimise
      C * sum_i w_i * logloss_i + 0.5 * ||beta||^2      (intercept unpenalised, weights rescaled to mean 1).
  The penalty per row is 1 / (2 C n), so it is light with ~1,500 rows: it mainly prevents separation blow-ups.
* RidgeLinear: alpha = 0.1: minimise (1/n) sum_i w_i (y_i - b0 - z_i.beta)^2 + alpha * ||beta||^2 on standardised
  features (an orthogonal unit-variance feature's slope is shrunk by 1/(1+alpha), about 9%).
* Take/skip rule, no tuning: target="positive" -> take the day when the predicted probability is above the TRAINING
  fold's base rate (share of profitable training days), i.e. the model thinks today is better than a typical day.
  target="pnl" -> take when predicted P&L is above the TRAINING fold's mean P&L (the analogous rule; a threshold of 0
  would let the intercept alone decide, and in k-fold the train/test means are anticorrelated).
* Folds: default walk-forward (min_train=500 rows, test blocks of 125 rows, embargo 1): every decision uses only
  the past, as it would live. purged k-fold (6 blocks, embargo 1) is available.
* Embargo = 1 session. Labels are same-day intraday outcomes (09:20 -> 15:15), so labels never overlap. But the
  features of day t+1 (yesterday's return, range, realised vol, ...) are built from day t's prices, i.e. they
  contain day t's outcome; a training row right after a test day would leak that test label. Dropping one row on
  each side removes that. The embargo is counted in rows of the template's own day series; where untraded days were
  dropped, one row spans at least one session, so it is never less conservative.
* Significance of the uplift (= filtered total - take-all total = minus the P&L of the skipped days):
    - permutation test: the out-of-sample take/skip vector is circularly shifted against the P&L by EVERY possible
      non-zero offset (n-1 of them, computed at once by FFT). That keeps the number of taken days and the run
      structure of the decisions fixed, and asks "does this model beat skipping the same number of days chosen in
      the same pattern but at random times?". It is the exhaustive version of drawing random offsets, so it is exact
      rather than Monte Carlo; p = (1 + #{shifts with filtered total >= actual}) / n.
      This is the only guard that matters when the template loses on average: then skipping ANY days raises the
      total, so the bootstrap interval and the fold count would pass on luck alone.
    - block bootstrap 90% interval of the uplift: robust.bootstrap (stationary blocks, mean block n^(1/3)) on the
      daily uplift series d_t = -pnl_t * (1 - taken_t).
    - verdict:
        "supported"   permutation p < 0.05 AND bootstrap 90% interval entirely above 0 AND uplift > 0 in at least
                      two-thirds of folds AND at least 250 out-of-sample days in at least 3 folds;
        "weak"        not supported, but uplift > 0 and permutation p < 0.10 (with the same minimum data);
        "no evidence" everything else, including taking every day or no day.
  KNOWN LIMITATION: the circular-shift null assumes the features (hence the take vector) or the P&L are roughly
  stationary. Measured on 1,000 null samples each: with stationary or mean-reverting features (AR(1) 0.97) the
  "supported" rate is 0-4.5% and p < 0.05 occurs ~5%; with RANDOM-WALK (level) features plus a single break in
  the P&L mean it rises to ~9% "supported" (p < 0.05 in ~14%), and ~4% (p < 0.05 in ~10%) with a slow trend in
  the P&L mean. So feed features as changes, ratios or trailing-window z-scores / percentiles, not raw levels
  (index level, raw VIX, calendar trend counters); levels inflate false positives.
  A "supported" verdict is still a backtest result on ONE history of NIFTY. It says the filter beat random skipping
  out of sample in this sample; it does not account for the other templates and models tried (use `deflated` with
  the registry's trial Sharpes for that), and it is not a forecast that the edge will persist.
* leak_check: flag any single feature whose univariate out-of-sample AUC exceeds 0.75. Real pre-09:20 information
  about a same-day option P&L sign is not expected to come anywhere near that.
"""
from __future__ import annotations

import math
from typing import Callable, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

from fnolab.backtest import robust

# ---------------------------------------------------------------- pre-declared constants

DEFAULT_C = 0.1
DEFAULT_ALPHA = 0.1
EMBARGO = 1
WF_MIN_TRAIN = 500
WF_TEST_SIZE = 125
PURGED_FOLDS = 6
PERM_P_SUPPORTED = 0.05
PERM_P_WEAK = 0.10
FOLD_SHARE_SUPPORTED = 2 / 3
MIN_OOS_DAYS = 250
MIN_FOLDS = 3
LEAK_AUC = 0.75
BOOT_REPS = 2000
VERDICT_RULES = {
    "supported": f"permutation p < {PERM_P_SUPPORTED} AND bootstrap 90% interval of the uplift above 0 AND uplift > 0 "
                 f"in at least two-thirds of folds AND >= {MIN_OOS_DAYS} out-of-sample days in >= {MIN_FOLDS} folds",
    "weak": f"not supported, uplift > 0 and permutation p < {PERM_P_WEAK}, same minimum data",
    "no evidence": "everything else",
    "caveat": "a supported verdict is a backtest result on one history; it ignores other trials (see deflated Sharpe)",
}


@runtime_checkable
class Model(Protocol):
    def fit(self, X: pd.DataFrame, y: pd.Series, sample_weight=None) -> "Model": ...
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...
    def describe(self) -> dict: ...


def _f(x) -> float | None:
    """JSON-friendly float: NaN/inf -> None."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


# ---------------------------------------------------------------- preprocessing


class Standardizer:
    """Fitted on training rows only. inf -> NaN; NaN -> training median; columns that are all-NaN or constant in the
    training rows are dropped; the rest are z-scored with the training mean and population std (ddof=0).
    transform() selects the training column names, so extra or reordered test columns are harmless."""

    def fit(self, X: pd.DataFrame) -> "Standardizer":
        X = _clean(X)
        med = X.median()
        filled = X.fillna(med)
        std = filled.std(ddof=0)
        keep = [c for c in X.columns if np.isfinite(med[c]) and std[c] > 1e-12 * max(1.0, abs(filled[c].mean()))]
        self.columns_in = list(X.columns)
        self.columns = keep
        self.dropped = [c for c in X.columns if c not in keep]
        self.median = med[keep]
        self.mean = filled[keep].mean()
        self.std = std[keep]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise KeyError(f"columns missing at predict time: {missing}")
        Z = _clean(X[self.columns]).fillna(self.median)
        return ((Z - self.mean) / self.std).to_numpy(float)


def _clean(X: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(np.asarray(X, float))
    return X.astype(float).replace([np.inf, -np.inf], np.nan)


def _weights(sample_weight, n: int) -> np.ndarray:
    if sample_weight is None:
        return np.ones(n)
    w = np.asarray(sample_weight, float)
    if w.shape != (n,) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("sample_weight must be n non-negative numbers with a positive sum")
    return w * (n / w.sum())


# ---------------------------------------------------------------- linear models


class RidgeLogistic:
    """L2 logistic regression; see the module header for the exact objective. predict() returns P(y = 1)."""

    def __init__(self, C: float = DEFAULT_C):
        self.C = float(C)

    def fit(self, X: pd.DataFrame, y, sample_weight=None) -> "RidgeLogistic":
        self.std_ = Standardizer().fit(X)
        Z = self.std_.transform(X)
        y = np.asarray(y, float)
        if not np.isin(y, (0.0, 1.0)).all():
            raise ValueError("y must be 0/1")
        n, k = Z.shape
        w = _weights(sample_weight, n)
        self.n_ = n
        rate = float(np.average(y, weights=w))
        self.base_rate_ = rate
        if rate in (0.0, 1.0):        # one class only: no slope is identifiable, predict the (clipped) rate
            self.intercept_, self.coef_ = float(np.log((rate + 1e-3) / (1 - rate + 1e-3))), np.zeros(k)
            self.converged_ = True
            return self
        C = self.C

        def obj(theta):
            b0, b = theta[0], theta[1:]
            z = b0 + Z @ b
            loss = np.logaddexp(0.0, z) - y * z
            p = np.exp(z - np.logaddexp(0.0, z))
            r = C * w * (p - y)
            return C * float(w @ loss) + 0.5 * float(b @ b), np.concatenate([[r.sum()], Z.T @ r + b])

        theta0 = np.zeros(k + 1)
        theta0[0] = np.log(rate / (1 - rate))
        res = minimize(obj, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 500, "gtol": 1e-8})
        self.intercept_, self.coef_ = float(res.x[0]), res.x[1:].copy()
        self.converged_ = bool(res.success)
        return self

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        return self.intercept_ + self.std_.transform(X) @ self.coef_

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        z = self.decision_function(X)
        return np.exp(z - np.logaddexp(0.0, z))

    predict = predict_proba

    def describe(self) -> dict:
        s = self.std_
        raw = self.coef_ / s.std.to_numpy(float) if len(s.columns) else np.zeros(0)
        return {"model": "ridge_logistic", "C": self.C, "n": int(self.n_), "base_rate": _f(self.base_rate_),
                "intercept": _f(self.intercept_), "converged": self.converged_,
                "coef_per_sd": {c: _f(v) for c, v in zip(s.columns, self.coef_)},
                "coef_raw": {c: _f(v) for c, v in zip(s.columns, raw)},
                "dropped_columns": list(map(str, s.dropped))}


class RidgeLinear:
    """Closed-form ridge on standardised features (objective in the module header). predict() = expected y."""

    def __init__(self, alpha: float = DEFAULT_ALPHA):
        self.alpha = float(alpha)

    def fit(self, X: pd.DataFrame, y, sample_weight=None) -> "RidgeLinear":
        self.std_ = Standardizer().fit(X)
        Z = self.std_.transform(X)
        y = np.asarray(y, float)
        n, k = Z.shape
        w = _weights(sample_weight, n)
        self.n_ = n
        zbar = (w @ Z) / n if k else np.zeros(0)
        ybar = float(w @ y) / n
        Zc, yc = Z - zbar, y - ybar
        if k:
            A = (Zc.T * w) @ Zc / n + self.alpha * np.eye(k)
            self.coef_ = np.linalg.solve(A, (Zc.T * w) @ yc / n)
        else:
            self.coef_ = np.zeros(0)
        self.intercept_ = ybar - float(zbar @ self.coef_)
        self.mean_y_ = ybar
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.intercept_ + self.std_.transform(X) @ self.coef_

    def describe(self) -> dict:
        s = self.std_
        raw = self.coef_ / s.std.to_numpy(float) if len(s.columns) else np.zeros(0)
        return {"model": "ridge_linear", "alpha": self.alpha, "n": int(self.n_), "mean_y": _f(self.mean_y_),
                "intercept": _f(self.intercept_),
                "coef_per_sd": {c: _f(v) for c, v in zip(s.columns, self.coef_)},
                "coef_raw": {c: _f(v) for c, v in zip(s.columns, raw)},
                "dropped_columns": list(map(str, s.dropped))}


# ---------------------------------------------------------------- log-HAR volatility


def _har_lags(rv: pd.Series, extra: pd.DataFrame | None) -> pd.DataFrame:
    """Regressors KNOWN AT THE END of each day t: log RV_t, log of the 5-day mean of RV ending t, log of the 22-day
    mean ending t (log of the mean, Corsi's convention, not the mean of logs), plus `extra` row t as given."""
    rv = pd.Series(rv, dtype=float)
    rv = rv.where(rv > 0)
    lags = pd.DataFrame({"log_rv_d": np.log(rv), "log_rv_w": np.log(rv.rolling(5).mean()),
                         "log_rv_m": np.log(rv.rolling(22).mean())}, index=rv.index)
    if extra is not None:
        extra = pd.DataFrame(extra).reindex(rv.index).astype(float)
        lags = pd.concat([lags, extra], axis=1)
    return lags


class LogHAR:
    """log RV_t = b0 + bd log RV_{t-1} + bw log mean(RV_{t-5..t-1}) + bm log mean(RV_{t-22..t-1}) [+ g' extra_{t-1}] + e

    OLS with an intercept. `extra` is aligned like `rv`: extra.loc[t] is a value observed by the END of day t (e.g.
    the log India VIX close of day t); it is lagged by one day internally, exactly like RV, so the forecast for day t
    only ever uses information available at the end of day t-1. Pass any transform you want (log VIX) yourself.

    Forecasts are returned in RV units with the log-normal bias correction applied by default:
    exp(mu + s^2 / 2), where s^2 is the in-sample residual variance (ddof = number of parameters). Without it,
    exp(mu) is the conditional MEDIAN, which is biased low for the mean. Set bias_correct=False for the median.
    Non-positive RV values are treated as missing.
    """

    def __init__(self, bias_correct: bool = True):
        self.bias_correct = bias_correct

    @staticmethod
    def design(rv: pd.Series, extra: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.Series]:
        """(X, y) for target day t: X = regressors known at the end of t-1, y = log RV_t."""
        lags = _har_lags(rv, extra)
        rvp = pd.Series(rv, dtype=float)
        return lags.shift(1), np.log(rvp.where(rvp > 0))

    def _fit_xy(self, X: pd.DataFrame, y: pd.Series) -> "LogHAR":
        ok = X.notna().all(axis=1) & y.notna()
        Xa = np.column_stack([np.ones(int(ok.sum())), X[ok].to_numpy(float)])
        ya = y[ok].to_numpy(float)
        if len(ya) <= Xa.shape[1] + 1:
            raise ValueError("too few complete rows to fit the HAR model")
        beta, *_ = np.linalg.lstsq(Xa, ya, rcond=None)
        resid = ya - Xa @ beta
        self.columns_ = list(X.columns)
        self.coef_ = beta
        self.sigma2_ = float(resid @ resid / (len(ya) - Xa.shape[1]))
        self.n_ = int(len(ya))
        self.r2_log_ = float(1 - resid.var() / ya.var()) if ya.var() > 0 else float("nan")
        return self

    def fit(self, rv: pd.Series, extra: pd.DataFrame | None = None) -> "LogHAR":
        X, y = self.design(rv, extra)
        return self._fit_xy(X, y)

    def _to_rv(self, mu: np.ndarray) -> np.ndarray:
        return np.exp(mu + (0.5 * self.sigma2_ if self.bias_correct else 0.0))

    def predict(self, rv: pd.Series, extra: pd.DataFrame | None = None) -> pd.Series:
        """One-step forecasts for every day of `rv` (NaN where the 22-day history is incomplete), using the FITTED
        coefficients. Out of sample only for days after the fit window; use walk_forward_forecast for honest scores."""
        X, _ = self.design(rv, extra)
        mu = self.coef_[0] + X[self.columns_].to_numpy(float) @ self.coef_[1:]
        return pd.Series(self._to_rv(mu), index=X.index, name="rv_forecast")

    def predict_next(self, rv: pd.Series, extra: pd.DataFrame | None = None) -> float:
        """Forecast for the session after the last one in `rv`."""
        last = _har_lags(rv, extra)[self.columns_].iloc[-1].to_numpy(float)
        return float(self._to_rv(self.coef_[0] + last @ self.coef_[1:]))

    def describe(self) -> dict:
        names = ["const"] + self.columns_
        return {"model": "log_har", "n": self.n_, "coef": {k: _f(v) for k, v in zip(names, self.coef_)},
                "resid_var_log": _f(self.sigma2_), "r2_log_in_sample": _f(self.r2_log_),
                "bias_correction": "exp(mu + s^2/2)" if self.bias_correct else "none (exp(mu) = median)"}


def walk_forward_forecast(rv: pd.Series, extra: pd.DataFrame | None = None, min_train: int = 500,
                          refit_every: int = 22, bias_correct: bool = True) -> pd.Series:
    """Strictly out-of-sample one-step forecasts, expanding window. The forecast for position i comes from a model
    fitted on target days at positions < i (refitted every `refit_every` positions, starting at `min_train`) and
    regressors known at the end of day i-1. Positions before min_train are NaN."""
    rv = pd.Series(rv, dtype=float)
    X, y = LogHAR.design(rv, extra)
    out = np.full(len(rv), np.nan)
    Xn = X.to_numpy(float)
    for start in range(min_train, len(rv), refit_every):
        m = LogHAR(bias_correct)._fit_xy(X.iloc[:start], y.iloc[:start])
        stop = min(start + refit_every, len(rv))
        out[start:stop] = m._to_rv(m.coef_[0] + Xn[start:stop] @ m.coef_[1:])
    return pd.Series(out, index=rv.index, name="rv_forecast")


def forecast_scores(actual: pd.Series, forecast: pd.Series) -> dict:
    """Score forecasts against the realised series, on exactly the days where the forecast and both baselines exist.

    Baselines, both from `actual` itself and both known the evening before: random walk (yesterday's RV) and the
    trailing 22-day mean ending yesterday. QLIKE = mean(a/f - log(a/f) - 1) (Patton 2011; robust to noise in the RV
    proxy, meant for a variance-type measure). MSE on log scale = mean((log a - log f)^2). R^2 vs a baseline is
    1 - MSE_log(model) / MSE_log(baseline): positive means the model beats it."""
    a = pd.Series(actual, dtype=float)
    f = pd.Series(forecast, dtype=float).reindex(a.index)
    rw = a.shift(1)
    m22 = a.rolling(22).mean().shift(1)
    ok = (a > 0) & (f > 0) & (rw > 0) & (m22 > 0)
    if not ok.any():
        return {"days": 0}
    a, f, rw, m22 = a[ok], f[ok], rw[ok], m22[ok]

    def scores(g):
        r = a / g
        return float((r - np.log(r) - 1).mean()), float(((np.log(a) - np.log(g)) ** 2).mean())

    q, mse = scores(f)
    q_rw, mse_rw = scores(rw)
    q_m, mse_m = scores(m22)
    return {"days": int(ok.sum()), "qlike": q, "mse_log": mse,
            "baselines": {"random_walk": {"qlike": q_rw, "mse_log": mse_rw},
                          "mean_22d": {"qlike": q_m, "mse_log": mse_m}},
            "r2_log_vs_random_walk": 1 - mse / mse_rw, "r2_log_vs_mean_22d": 1 - mse / mse_m}


# ---------------------------------------------------------------- folds


def _check_dates(dates) -> int:
    d = pd.to_datetime(pd.Index(dates))
    if len(d) and not d.is_monotonic_increasing:
        raise ValueError("dates must be sorted ascending")
    return len(d)


def purged_folds(dates, n_folds: int = PURGED_FOLDS, embargo: int = EMBARGO) -> list[tuple[np.ndarray, np.ndarray]]:
    """Contiguous test blocks in time order (every row tested exactly once). Training rows within `embargo` rows on
    either side of the test block are removed (see the module header for why 1 is the conservative default for
    same-day labels). Note later blocks train on the future: fine for "does this information matter", but
    walk_forward_folds is the honest replay of live use."""
    n = _check_dates(dates)
    if n_folds < 2 or n < n_folds:
        raise ValueError("need n_folds >= 2 and at least one row per fold")
    out = []
    for block in np.array_split(np.arange(n), n_folds):
        lo, hi = block[0], block[-1]
        train = np.r_[np.arange(0, max(lo - embargo, 0)), np.arange(min(hi + embargo + 1, n), n)]
        out.append((train.astype(np.int64), block.astype(np.int64)))
    return out


def walk_forward_folds(dates, min_train: int = WF_MIN_TRAIN, test_size: int = WF_TEST_SIZE,
                       embargo: int = EMBARGO) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding window: test blocks of `test_size` rows; training = every row before the block except the last
    `embargo` rows (the gap). The first block starts at min_train + embargo, so it has min_train training rows. A
    final remainder shorter than test_size / 2 is merged into the previous block. Rows before the first block are
    never tested."""
    n = _check_dates(dates)
    first = min_train + embargo
    if n - first < 1:
        return []
    starts = list(range(first, n, test_size))
    if len(starts) > 1 and n - starts[-1] < test_size / 2:
        starts.pop()
    out = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else n
        out.append((np.arange(0, s - embargo, dtype=np.int64), np.arange(s, e, dtype=np.int64)))
    return out


# ---------------------------------------------------------------- metrics


def auc(score, label) -> float | None:
    """Rank (Mann-Whitney) AUC with ties at half; None if one class is absent."""
    s, y = np.asarray(score, float), np.asarray(label, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _sharpe(x: np.ndarray) -> float | None:
    x = np.asarray(x, float)
    if len(x) < 2:
        return None
    sd = x.std(ddof=1)
    return _f(x.mean() / sd) if sd > 0 else None


def _calibration(score: np.ndarray, pnl: np.ndarray, bins: int = 10) -> list[dict]:
    if len(score) < bins:
        return []
    cut = pd.qcut(pd.Series(score), bins, duplicates="drop")
    df = pd.DataFrame({"bin": cut, "score": score, "hit": pnl > 0, "pnl": pnl})
    out = []
    for b, g in df.groupby("bin", observed=True):
        out.append({"lo": _f(b.left), "hi": _f(b.right), "days": int(len(g)), "mean_score": _f(g["score"].mean()),
                    "hit_rate": _f(g["hit"].mean()), "mean_pnl": _f(g["pnl"].mean())})
    return out


def shift_null(pnl: np.ndarray, taken: np.ndarray) -> np.ndarray:
    """Filtered total for every circular shift k = 0..n-1 of the take vector against the P&L (k = 0 is actual)."""
    p = np.asarray(pnl, float)
    t = np.asarray(taken, float)
    return np.fft.irfft(np.conj(np.fft.rfft(t)) * np.fft.rfft(p), n=len(p))


def permutation_p(pnl: np.ndarray, taken: np.ndarray) -> dict:
    """Exact circular-shift test of "filtered total >= what the same take pattern earns at a random offset"."""
    p = np.asarray(pnl, float)
    t = np.asarray(taken, bool)
    n = len(p)
    if n < 3 or t.all() or not t.any():
        return {"p": 1.0, "shifts": max(n - 1, 0), "null_mean_uplift": 0.0 if t.all() or n == 0 else _f(-p.sum())}
    tot = shift_null(p, t)
    actual = float(p[t].sum())
    tol = 1e-9 * max(1.0, float(np.abs(p).sum()))
    null = tot[1:]
    return {"p": float((1 + np.sum(null >= actual - tol)) / n), "shifts": int(n - 1),
            "null_mean_uplift": float(null.mean() - p.sum())}


# ---------------------------------------------------------------- the experiment


def _make_folds(dates, folds, min_train, test_size, n_folds, embargo):
    if callable(folds):
        return folds(dates)
    if folds == "walk_forward":
        return walk_forward_folds(dates, min_train=min_train, test_size=test_size, embargo=embargo)
    if folds == "purged":
        return purged_folds(dates, n_folds=n_folds, embargo=embargo)
    raise ValueError("folds must be 'walk_forward', 'purged' or a callable(dates) -> [(train_idx, test_idx)]")


def _align(X: pd.DataFrame, pnl: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    pnl = pd.Series(pnl, dtype=float)
    idx = X.index.intersection(pnl.index)
    pnl = pnl.reindex(idx)
    pnl = pnl[np.isfinite(pnl.to_numpy())]
    pnl = pnl.sort_index()
    return X.loc[pnl.index], pnl


def evaluate_filter(X: pd.DataFrame, pnl: pd.Series, model_factory: Callable[[], Model] = RidgeLogistic,
                    target: str = "positive", folds="walk_forward", min_train: int = WF_MIN_TRAIN,
                    test_size: int = WF_TEST_SIZE, n_folds: int = PURGED_FOLDS, embargo: int = EMBARGO,
                    n_boot: int = BOOT_REPS, seed: int = 7, include_predictions: bool = True) -> dict:
    """Out-of-sample take/skip experiment for ONE template.

    X: one row per session (index = date), features known before entry. pnl: the template's net P&L per session
    (NaN where it did not trade or the day is masked; those rows are dropped). For each fold the model is fitted on
    the training rows only (target="positive": y = pnl > 0, score = probability; target="pnl": y = pnl, score =
    predicted P&L) and the pre-declared rule decides each test day (module header). All figures are out of sample;
    `model` is a final fit on all rows, for display only. See the module header for the verdict rules; a
    "supported" verdict is still a backtest result on one history."""
    if target not in ("positive", "pnl"):
        raise ValueError("target must be 'positive' or 'pnl'")
    X, pnl = _align(X, pnl)
    dates = pd.to_datetime(pnl.index)
    y_all = (pnl > 0).astype(float) if target == "positive" else pnl
    fold_list = _make_folds(dates, folds, min_train, test_size, n_folds, embargo)

    rows, fold_out = [], []
    for k, (tr, te) in enumerate(fold_list):
        tr, te = np.asarray(tr), np.asarray(te)
        if len(te) == 0 or len(tr) < 10:
            continue
        m = model_factory().fit(X.iloc[tr], y_all.iloc[tr])
        score = np.asarray(m.predict(X.iloc[te]), float)
        thr = float(y_all.iloc[tr].mean())       # training base rate (or training mean P&L)
        taken = score > thr
        p = pnl.iloc[te].to_numpy(float)
        hit = p > 0
        fo = {"fold": k, "start": str(dates[te[0]].date()), "end": str(dates[te[-1]].date()),
              "train_days": int(len(tr)), "days": int(len(te)), "taken": int(taken.sum()), "threshold": _f(thr),
              "take_all_total": _f(p.sum()), "take_all_mean": _f(p.mean()), "take_all_sharpe_daily": _sharpe(p),
              "filtered_total": _f(p[taken].sum()), "filtered_mean_taken": _f(p[taken].mean()) if taken.any() else None,
              "filtered_sharpe_daily": _sharpe(np.where(taken, p, 0.0)),
              "uplift": _f(p[taken].sum() - p.sum()), "auc": auc(score, hit)}
        if target == "positive":
            fo["brier"] = _f(np.mean((score - hit) ** 2))
            fo["brier_base"] = _f(np.mean((thr - hit) ** 2))
        d = m.describe()
        fo["coef_per_sd"] = d.get("coef_per_sd")
        fold_out.append(fo)
        rows.append(pd.DataFrame({"pos": te, "score": score, "thr": thr, "taken": taken, "pnl": p, "fold": k}))

    base = {"target": target, "folds_scheme": folds if isinstance(folds, str) else "custom", "embargo": embargo,
            "rows": int(len(pnl)), "rules": VERDICT_RULES}
    if not rows:
        return {**base, "days": 0, "folds": [], "verdict": "no evidence", "verdict_reasons": ["no out-of-sample fold"]}
    oos = pd.concat(rows).sort_values("pos")
    if oos["pos"].duplicated().any():
        raise ValueError("folds test some rows more than once")
    p = oos["pnl"].to_numpy(float)
    taken = oos["taken"].to_numpy(bool)
    score = oos["score"].to_numpy(float)
    hit = p > 0
    filt = np.where(taken, p, 0.0)
    uplift = float(filt.sum() - p.sum())

    perm = permutation_p(p, taken)
    d = -p * (~taken)
    with np.errstate(invalid="ignore", divide="ignore"):   # its annualised Sharpe of all-zero paths; unused here
        b = robust.bootstrap(d, reps=n_boot, seed=seed) if d.std() > 0 else {}
    ci = [_f(b["net_pnl"][0]), _f(b["net_pnl"][2])] if b else None

    pos_folds = sum(1 for f in fold_out if (f["uplift"] or 0) > 0)
    share = pos_folds / len(fold_out)
    reasons, enough = [], len(p) >= MIN_OOS_DAYS and len(fold_out) >= MIN_FOLDS
    if not enough:
        reasons.append(f"too little out-of-sample data ({len(p)} days, {len(fold_out)} folds)")
    if taken.all() or not taken.any():
        reasons.append("the filter took every day or no day")
    if perm["p"] >= PERM_P_SUPPORTED:
        reasons.append(f"permutation p = {perm['p']:.3f} is not below {PERM_P_SUPPORTED}")
    if not ci or ci[0] is None or ci[0] <= 0:
        reasons.append("bootstrap 90% interval of the uplift reaches zero or below")
    if share < FOLD_SHARE_SUPPORTED:
        reasons.append(f"uplift positive in {pos_folds} of {len(fold_out)} folds, under two-thirds")
    if enough and not reasons:
        verdict = "supported"
    elif enough and uplift > 0 and perm["p"] < PERM_P_WEAK and taken.any() and not taken.all():
        verdict = "weak"
    else:
        verdict = "no evidence"

    out = {**base, "days": int(len(p)), "days_taken": int(taken.sum()),
           "take_all": {"mean": _f(p.mean()), "sharpe_daily": _sharpe(p), "total": _f(p.sum())},
           "filtered": {"mean_taken": _f(p[taken].mean()) if taken.any() else None, "sharpe_daily": _sharpe(filt),
                        "total": _f(filt.sum())},
           "uplift": _f(uplift), "uplift_ci90": ci,
           "permutation": {"p": perm["p"], "shifts": perm["shifts"], "method": "all circular shifts of the take vector",
                           "null_mean_uplift": _f(perm["null_mean_uplift"])},
           "uplift_vs_null": _f(uplift - (perm["null_mean_uplift"] or 0.0)),
           "folds_positive_uplift": pos_folds, "auc": auc(score, hit), "calibration": _calibration(score, p)}
    if target == "positive":
        thr = oos["thr"].to_numpy(float)
        bm, bb = float(np.mean((score - hit) ** 2)), float(np.mean((thr - hit) ** 2))
        out.update(brier=_f(bm), brier_base=_f(bb), brier_skill=_f(1 - bm / bb) if bb > 0 else None)
    out["folds"] = fold_out
    if include_predictions:
        key = "prob" if target == "positive" else "pred_pnl"
        out["predictions"] = [{"date": str(dates[i].date()), key: _f(s), "taken": bool(t), "pnl": _f(v)}
                              for i, s, t, v in zip(oos["pos"], score, taken, p)]
    out["model"] = model_factory().fit(X, y_all).describe()
    out["verdict"] = verdict
    out["verdict_reasons"] = reasons
    return out


def leak_check(X: pd.DataFrame, pnl: pd.Series, threshold: float = LEAK_AUC, folds="purged",
               n_folds: int = PURGED_FOLDS, embargo: int = EMBARGO) -> dict:
    """Univariate out-of-sample AUC of every feature for "is the day profitable". For each fold a one-feature
    RidgeLogistic is fitted on the training rows; the pooled out-of-sample probabilities are scored. A feature above
    `threshold` (default 0.75) almost certainly contains the outcome (e.g. same-day close data) and is flagged."""
    X, pnl = _align(X, pnl)
    y = (pnl > 0).astype(float)
    dates = pd.to_datetime(pnl.index)
    fl = _make_folds(dates, folds, WF_MIN_TRAIN, WF_TEST_SIZE, n_folds, embargo)
    aucs = {}
    for c in X.columns:
        Xc = X[[c]]
        pos, sc = [], []
        for tr, te in fl:
            m = RidgeLogistic().fit(Xc.iloc[tr], y.iloc[tr])
            pos.append(te)
            sc.append(m.predict(Xc.iloc[te]))
        pos = np.concatenate(pos)
        aucs[str(c)] = auc(np.concatenate(sc), y.to_numpy()[pos] > 0)
    flagged = [c for c, a in aucs.items() if a is not None and a > threshold]
    return {"threshold": threshold, "auc": aucs, "flagged": flagged, "ok": not flagged}


def deflated(pnl_daily, trial_sharpes) -> dict | None:
    """robust.deflated_sharpe with NaNs dropped. Pass the registry's per-day Sharpe of EVERY trial logged
    (registry.trial_sharpes()), so the bar reflects the true number of things tried."""
    x = np.asarray(pnl_daily, float)
    t = np.asarray(trial_sharpes, float)
    return robust.deflated_sharpe(x[np.isfinite(x)], t[np.isfinite(t)])
