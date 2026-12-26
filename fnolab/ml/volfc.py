"""Upgraded next-session realised-volatility forecasts, scored honestly against the current Log-HAR.

Forecast-accuracy research only: no P&L, no labels, nothing written to the trial registry (trials.sqlite). Scores are
kept in their own append-only log, data/ml/forecast_log.jsonl.

TARGET. The same series as pipeline.realised_series(): annualised intraday realised volatility in % of session d
(1-minute log returns of the 09:15-15:29 bars, overnight gap excluded), indexed by the session it was measured on.
All candidates work on the positions of that series (gaps stay gaps, as in the current model), so they are comparable.

TIMING. The forecast for the session at position i uses regressors known at the close of position i-1 (lagged
positionally, exactly as models.LogHAR does) plus f_vix row i, which the feature table defines as the India VIX close
of the PREVIOUS exchange session. Fits use target rows strictly before i.

CANDIDATES (pre-declared by the task; no variants, no tuning)
    H0  Log-HAR as it is now: models.walk_forward_forecast (expanding window, first fit at position 500, refit every
        22 positions), reproduced through this module's engine.
    H1  same regressors, re-estimated DAILY on the last ROLL_WINDOW = 750 sessions.
    H2  H1 + log India VIX at the previous close (f_vix row i).
    H3  H1 + log overnight vol at i-1: 100 * sqrt(252 * mean of the squared close-to-open log returns into the last
        ON_WINDOW sessions up to i-1), floored at ON_FLOOR_VOL. The gap INTO session i is not used (opens at 09:15 on i).
        An overnight return that spans a missing session (no minute data that day) is NaN, not a two-day gap.
    H4  SHAR: H1 with log RV_d replaced by log 100*sqrt(RS+) and log 100*sqrt(RS-) at i-1 (realised semivariances of
        the 1-minute returns, scaled like features.daily_rv so RS+ + RS- = var), floored at SEMI_FLOOR_VOL.
    H5  HAR-Q in logs: H1 + q_{i-1} * log RV_{i-1}, where q = sqrt(RQ) / RV = sqrt(mean r^4 / 3) / mean r^2 (1-minute
        returns; ~1 for constant-vol Gaussian returns, larger when the day's RV is noisier). The daily-lag slope is then
        b_d + b_q * q, the log analogue of Bollerslev, Patton & Quaedvlieg (2016). No demeaning (with an intercept it
        changes nothing). Insanity filter: the forecast is clipped to [min, max] of realised vol over the target rows
        of its own estimation window.
    H6  H1 with all three HAR regressors built from 5-minute RV (last 1-minute close in each 5-minute clock block from
        09:15, returns within the session, mean r^2 * 75 * 252); target unchanged.
    C1  equal-weight combination of H1..H5 in log space: exp(mean log forecast); NaN if any member is missing.
    Every regression is OLS with an intercept and the same log-normal correction as H0, exp(mu + s^2 / 2), s^2 the
    window's residual variance with ddof = number of parameters.

SCORING (fixed before any score was seen)
    Evaluation window: development sessions (<= ml.DEV_END) where every candidate has a forecast and actual > 0.
    QLIKE on the VARIANCE scale, L = a^2/f^2 - log(a^2/f^2) - 1 (Patton 2011: robust ranking needs a conditionally
        unbiased VARIANCE proxy). models.forecast_scores applies it to vol; that version is also reported ("qlike_vol")
        and is used for the reproduction of the existing H0 numbers. log-MSE = mean (log a - log f)^2.
    Diebold-Mariano vs H0 on each loss: d_t = L_cand - L_H0, Newey-West (Bartlett) long-run variance with
        lag = floor(4 * (T / 100) ** (2 / 9)), statistic ~ N(0, 1), two-sided p.
    Model Confidence Set (Hansen, Lunde & Nason 2011), T_max statistic (each model's mean loss vs the set average,
        studentised; eliminate the arg-max), alpha = 10%, stationary bootstrap (Politis & Romano) with mean block
        length T ** (1/3), MCS_BOOT draws, fixed seed. Loss = variance QLIKE, over H0..H6 and C1.
    BEST_RULE (below) chooses the model.
"""
from __future__ import annotations

import json
import math
import time
from datetime import date, datetime

import numpy as np
import pandas as pd

from fnolab import ml
from fnolab.ml import features, models, registry

# ---------------------------------------------------------------- pre-declared constants

ROLL_WINDOW = 750        # ~3 years of sessions, fixed by the task
ROLL_MIN_ROWS = 500      # complete rows a rolling window must hold; equals H0's first-fit size so neither starts thinner
H0_MIN_TRAIN = 500       # models.walk_forward_forecast default (the current model)
H0_REFIT = 22            # models.walk_forward_forecast default (the current model)
BIAS_CORRECT = True      # same exp(mu + s^2/2) as the current model, for every candidate
MIN_RET_1 = 30           # features.daily_rv default: fewer 1-minute returns -> no measure that day
FIVE = 5                 # H6 sampling interval, minutes, fixed by the task
MIN_RET_5 = 6            # 30 minutes of 5-minute returns, the same half-hour minimum as MIN_RET_1
ON_WINDOW, ON_MIN = 5, 4  # trailing overnight window fixed by the task; 4 of 5 present, as features.har's 5-day window
ON_FLOOR_VOL = 1.0       # annualised %: below ~0.06% a night the 09:15 open cannot resolve it; only stops log(0)
SEMI_FLOOR_VOL = 1.0     # annualised %: only stops log(0) on a one-sided session
QLIKE_SCALE = "variance"  # Patton (2011) robustness needs a variance proxy
DM_ALPHA = 0.05
MCS_ALPHA = 0.10
MCS_BOOT = 2000
MCS_SEED = 7
COMBO = ("H1", "H2", "H3", "H4", "H5")
SIMPLICITY = ("H0", "H1", "H6", "H2", "H3", "H4", "H5", "C1")   # fewest parameters / inputs first
BEST_RULE = ("S = the 10% Model Confidence Set on variance QLIKE. W = members of S other than H0 whose mean QLIKE is "
             "below H0's AND whose Diebold-Mariano p vs H0 (QLIKE, two-sided) is below 0.05. If W is non-empty the "
             "upgrade is established: return the lowest-QLIKE member of W. Otherwise the upgrade is NOT established: "
             "return the simplest member of S in the order " + " < ".join(SIMPLICITY) + ".")

_BASE = ["log_rv_d", "log_rv_w", "log_rv_m"]
CANDIDATES: dict[str, dict] = {
    "H0": {"label": "Log-HAR as now", "scheme": "expanding", "min_train": H0_MIN_TRAIN, "refit": H0_REFIT,
           "regressors": _BASE},
    "H1": {"label": "Log-HAR, daily rolling 750", "scheme": "rolling", "window": ROLL_WINDOW, "regressors": _BASE},
    "H2": {"label": "HAR-IV (+ log India VIX)", "scheme": "rolling", "window": ROLL_WINDOW,
           "regressors": _BASE + ["log_vix"]},
    "H3": {"label": "HAR + overnight vol", "scheme": "rolling", "window": ROLL_WINDOW,
           "regressors": _BASE + ["log_on_vol"], "on_window": ON_WINDOW, "on_floor": ON_FLOOR_VOL},
    "H4": {"label": "SHAR (semivariances)", "scheme": "rolling", "window": ROLL_WINDOW,
           "regressors": ["log_rs_pos", "log_rs_neg", "log_rv_w", "log_rv_m"], "semi_floor": SEMI_FLOOR_VOL},
    "H5": {"label": "HAR-Q (quarticity) + clip", "scheme": "rolling", "window": ROLL_WINDOW,
           "regressors": _BASE + ["q_x_log_rv_d"], "clip": "window range of realised vol"},
    "H6": {"label": "Log-HAR on 5-minute RV regressors", "scheme": "rolling", "window": ROLL_WINDOW,
           "regressors": ["log_rv5_d", "log_rv5_w", "log_rv5_m"], "sampling_min": FIVE},
    "C1": {"label": "Equal-weight log combination H1-H5", "scheme": "combination", "members": list(COMBO)},
}
for _v in CANDIDATES.values():
    _v.update(bias_correct=BIAS_CORRECT, target="intraday RV, annualised %, pipeline.realised_series()")
NAMES = list(CANDIDATES)


def spec_hash() -> str:
    """Fingerprint of every candidate spec and scoring constant (registry.spec_hash is pure: no database access)."""
    return registry.spec_hash({"candidates": CANDIDATES, "roll_min_rows": ROLL_MIN_ROWS, "min_ret_1": MIN_RET_1,
                               "min_ret_5": MIN_RET_5, "on_min": ON_MIN, "qlike": QLIKE_SCALE, "mcs_boot": MCS_BOOT,
                               "mcs_seed": MCS_SEED, "best_rule": BEST_RULE})


def forecasts_path():
    return ml.ML_DIR / "volfc_forecasts.parquet"


def scores_path():
    return ml.ML_DIR / "volfc_scores.json"


def log_path():
    return ml.ML_DIR / "forecast_log.jsonl"


def _f(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


# ---------------------------------------------------------------- per-session measures (pure)


def session_measures(bars: pd.DataFrame, calendar=None) -> pd.DataFrame:
    """Per regular session (index d) from raw 1-minute spot bars [ts, o, h, l, c]:
        var     annualised realised variance, identical to features.daily_rv
        rs_pos  / rs_neg  semivariances (squared returns > 0 / < 0), same scaling: rs_pos + rs_neg = var
        q       sqrt(mean r^4 / 3) / mean r^2 (relative quarticity, scale free)
        var5    5-minute clock-grid realised variance, mean r5^2 * 75 * 252
        on      log(09:15 open / previous regular session's last close); NaN if a calendar session lies between them
    `calendar`: exchange session dates (any extra dates are fine); None = the minute sessions are the calendar."""
    bars = bars[["ts", "o", "h", "l", "c"]]
    raw_days = pd.DatetimeIndex(bars["ts"].dt.normalize().unique())
    sp = features.clip_regular(bars)
    dl = features.daily_rv(sp, MIN_RET_1)
    d = sp["d"].to_numpy()
    lc = np.log(sp["c"].to_numpy(float))
    r = np.diff(lc, prepend=np.nan)
    r[np.r_[True, d[1:] != d[:-1]]] = np.nan
    r2 = r * r
    g = pd.DataFrame({"d": d, "r2": r2, "p": np.where(r > 0, r2, np.where(np.isnan(r), np.nan, 0.0)),
                      "n": np.where(r < 0, r2, np.where(np.isnan(r), np.nan, 0.0)), "r4": r2 * r2}).groupby("d")
    cnt, ms = g["r2"].count(), g["r2"].mean()
    scale = features.SESSION_BARS * 252
    ok = cnt >= MIN_RET_1
    out = pd.DataFrame({"var": dl["var"], "o": dl["o"], "c": dl["c"]})
    out["rs_pos"] = (g["p"].mean() * scale).where(ok)
    out["rs_neg"] = (g["n"].mean() * scale).where(ok)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["q"] = (np.sqrt(g["r4"].mean() / 3) / ms).where(ok & (ms > 0))
    # 5-minute clock grid
    m = sp["ts"].dt.hour * 60 + sp["ts"].dt.minute
    blk = (m - features.OPEN_MIN) // FIVE
    c5 = sp.assign(b=blk.to_numpy()).groupby(["d", "b"], sort=True)["c"].last().reset_index()
    l5 = np.log(c5["c"].to_numpy(float))
    r5 = np.diff(l5, prepend=np.nan)
    d5 = c5["d"].to_numpy()
    r5[np.r_[True, d5[1:] != d5[:-1]]] = np.nan
    g5 = pd.DataFrame({"d": d5, "r2": r5 * r5}).groupby("d")["r2"]
    out["var5"] = (g5.mean() * (features.SESSION_BARS // FIVE) * 252).where(g5.count() >= MIN_RET_5)
    # overnight return into each session
    days = pd.DatetimeIndex(out.index)
    special = raw_days.difference(days)                              # sessions that did not open at 09:15
    cal = days if calendar is None else pd.DatetimeIndex(pd.to_datetime(calendar)).normalize().union(days)
    reg = cal.difference(special)
    prev_cal = features.prev_session(days, reg)
    prev_min = pd.DatetimeIndex(np.r_[np.datetime64("NaT", "ns"), days.values[:-1].astype("datetime64[ns]")])
    valid = np.asarray(prev_cal == prev_min)
    on = np.log(out["o"].to_numpy(float) / out["c"].shift(1).to_numpy(float))
    out["on"] = np.where(valid, on, np.nan)
    return out


def make_panel(meas: pd.DataFrame, actual: pd.Series, vix: pd.Series | None = None) -> pd.DataFrame:
    """Everything the candidates need, on the positions of `actual` (the target series, session-indexed).
    Columns are values MEASURED on that row's session, except `vix` = f_vix row (previous-close India VIX)."""
    a = pd.Series(actual, dtype=float)
    m = meas.reindex(a.index)
    p = pd.DataFrame({"rv": a}, index=a.index)
    p["rv_check"] = np.sqrt(m["var"]) * 100
    p["rs_pos_vol"] = np.maximum(np.sqrt(m["rs_pos"]) * 100, SEMI_FLOOR_VOL)
    p["rs_neg_vol"] = np.maximum(np.sqrt(m["rs_neg"]) * 100, SEMI_FLOOR_VOL)
    p["q"] = m["q"]
    p["rv5"] = np.sqrt(m["var5"]) * 100
    on2 = (m["on"] ** 2).rolling(ON_WINDOW, min_periods=ON_MIN).mean()
    p["on_vol_raw"] = np.sqrt(252 * on2) * 100
    p["on_vol"] = np.maximum(p["on_vol_raw"], ON_FLOOR_VOL)
    p["vix"] = np.nan if vix is None else pd.Series(vix, dtype=float).reindex(a.index)
    return p


# ---------------------------------------------------------------- designs (pure)


def design(panel: pd.DataFrame, name: str) -> tuple[pd.DataFrame, pd.Series]:
    """(X, y) for every position i: X row i = regressors known at the close of i-1 (f_vix: row i, previous close)."""
    rv = panel["rv"]
    base, y = models.LogHAR.design(rv)                   # log_rv_d/w/m shifted one position; y = log rv
    if name in ("H0", "H1"):
        X = base
    elif name == "H2":
        X = base.assign(log_vix=np.log(panel["vix"].where(panel["vix"] > 0)))
    elif name == "H3":
        X = base.assign(log_on_vol=np.log(panel["on_vol"]).shift(1))
    elif name == "H4":
        X = pd.DataFrame({"log_rs_pos": np.log(panel["rs_pos_vol"]).shift(1),
                          "log_rs_neg": np.log(panel["rs_neg_vol"]).shift(1),
                          "log_rv_w": base["log_rv_w"], "log_rv_m": base["log_rv_m"]}, index=rv.index)
    elif name == "H5":
        X = base.assign(q_x_log_rv_d=(panel["q"] * np.log(rv.where(rv > 0))).shift(1))
    elif name == "H6":
        X = models._har_lags(panel["rv5"], None).shift(1)
        X.columns = ["log_rv5_d", "log_rv5_w", "log_rv5_m"]
    else:
        raise KeyError(name)
    return X[CANDIDATES[name]["regressors"]], y


# ---------------------------------------------------------------- vectorised OLS engine (pure)


def fit_windows(n: int, spec: dict, window: int | None = None, min_train: int | None = None,
                refit: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(positions, lo, hi): the forecast for position i uses target rows lo <= j < hi (hi <= i)."""
    if spec["scheme"] == "expanding":
        mt, rf = min_train or spec["min_train"], refit or spec["refit"]
        pos = np.arange(mt, n)
        hi = mt + rf * ((pos - mt) // rf)
        return pos, np.zeros_like(pos), hi
    w = window or spec["window"]
    pos = np.arange(w, n)
    return pos, pos - w, pos.copy()


def ols_forecasts(X: np.ndarray, y: np.ndarray, pos, lo, hi, min_rows: int, clip: bool = False,
                  bias_correct: bool = BIAS_CORRECT, Xpred: np.ndarray | None = None) -> np.ndarray:
    """OLS with intercept fitted on the complete rows lo..hi-1 for every forecast position, all windows at once from
    cumulative cross-products (centred on the first complete row, which is in the past of every window). Returns
    exp(mu + s^2/2) (or exp(mu)), NaN where a window holds fewer than max(min_rows, p + 2) complete rows.
    Xpred: regressor rows to predict from (default X[pos])."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    pos, lo, hi = (np.asarray(a, np.int64) for a in (pos, lo, hi))
    n = len(y)
    Z = np.column_stack([np.ones(n), X])
    p = Z.shape[1]
    ok = np.isfinite(Z).all(axis=1) & np.isfinite(y)
    out = np.full(len(pos), np.nan)
    if not ok.any() or len(pos) == 0:
        return out
    k0 = int(np.argmax(ok))
    cz, cy = Z[k0].copy(), y[k0]
    cz[0] = 0.0
    Zc = np.where(ok[:, None], Z - cz, 0.0)
    yc = np.where(ok, y - cy, 0.0)
    zero = lambda a: np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)])
    Sxx = zero(Zc[:, :, None] * Zc[:, None, :])
    Sxy = zero(Zc * yc[:, None])
    Syy = zero(yc * yc)
    N = zero(ok.astype(float))
    keys = np.unique(np.stack([lo, hi], axis=1), axis=0)
    A = Sxx[keys[:, 1]] - Sxx[keys[:, 0]]
    b = Sxy[keys[:, 1]] - Sxy[keys[:, 0]]
    yy = Syy[keys[:, 1]] - Syy[keys[:, 0]]
    cnt = N[keys[:, 1]] - N[keys[:, 0]]
    good = cnt >= max(min_rows, p + 2)
    beta = np.full((len(keys), p), np.nan)
    s2 = np.full(len(keys), np.nan)
    if good.any():
        try:
            beta[good] = np.linalg.solve(A[good], b[good][:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:                      # a degenerate window: minimum-norm solution, one by one
            for j in np.where(good)[0]:
                beta[j] = np.linalg.lstsq(A[j], b[j], rcond=None)[0]
        ssr = yy[good] - np.einsum("kp,kp->k", beta[good], b[good])
        s2[good] = np.maximum(ssr, 0.0) / (cnt[good] - p)
    which = {(int(a), int(c)): j for j, (a, c) in enumerate(keys)}
    idx = np.array([which[(int(a), int(c))] for a, c in zip(lo, hi)], dtype=np.int64)
    Zp = (Z[pos] if Xpred is None else np.column_stack([np.ones(len(pos)), np.asarray(Xpred, float)])) - cz
    mu = np.einsum("kp,kp->k", Zp, beta[idx]) + cy
    out = np.exp(mu + (0.5 * s2[idx] if bias_correct else 0.0))
    if clip:
        yo = np.where(ok, y, np.nan)
        lims = np.full((len(keys), 2), np.nan)
        for j, (a, c) in enumerate(keys):
            if good[j]:
                seg = yo[a:c]
                lims[j] = np.nanmin(seg), np.nanmax(seg)
        out = np.clip(out, np.exp(lims[idx, 0]), np.exp(lims[idx, 1]))
    return out


def candidate_forecasts(panel: pd.DataFrame, window: int = ROLL_WINDOW, min_rows: int = ROLL_MIN_ROWS,
                        h0_min_train: int = H0_MIN_TRAIN, h0_refit: int = H0_REFIT) -> pd.DataFrame:
    """Out-of-sample one-step forecasts for every candidate on every position of the panel, plus `actual`."""
    n = len(panel)
    out = pd.DataFrame(index=panel.index)
    for name, spec in CANDIDATES.items():
        if spec["scheme"] == "combination":
            continue
        X, y = design(panel, name)
        if spec["scheme"] == "expanding":
            pos, lo, hi = fit_windows(n, spec, min_train=h0_min_train, refit=h0_refit)
            mr = 0                                                # LogHAR's own rule: more than p + 1 rows
        else:
            pos, lo, hi = fit_windows(n, spec, window=window)
            mr = min_rows
        col = np.full(n, np.nan)
        col[pos] = ols_forecasts(X.to_numpy(float), y.to_numpy(float), pos, lo, hi, mr, clip=name == "H5")
        out[name] = col
    out["C1"] = np.exp(np.log(out[list(COMBO)]).mean(axis=1, skipna=False))
    out["actual"] = panel["rv"].to_numpy(float)
    return out[NAMES + ["actual"]]


# ---------------------------------------------------------------- tests of forecast accuracy (pure)


def losses(actual, fc) -> dict[str, np.ndarray]:
    a, f = np.asarray(actual, float), np.asarray(fc, float)
    r = a / f
    r2 = r * r
    return {"qlike": r2 - np.log(r2) - 1, "qlike_vol": r - np.log(r) - 1, "mse_log": np.log(r) ** 2}


def nw_lag(T: int) -> int:
    """Newey-West (1994) rule of thumb: floor(4 * (T / 100) ** (2 / 9))."""
    return int(math.floor(4 * (T / 100) ** (2 / 9)))


def dm_test(loss_a, loss_b, lag: int | None = None) -> dict:
    """Diebold-Mariano on d = loss_a - loss_b with a Bartlett-kernel Newey-West variance; stat < 0 means a is better.
    Two-sided normal p."""
    from scipy.stats import norm
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    T = len(d)
    L = nw_lag(T) if lag is None else int(lag)
    dc = d - d.mean()
    v = dc @ dc / T
    for j in range(1, L + 1):
        v += 2 * (1 - j / (L + 1)) * (dc[j:] @ dc[:-j]) / T
    if v <= 0:
        v = dc @ dc / T
    stat = d.mean() / math.sqrt(v / T) if v > 0 else 0.0
    return {"stat": float(stat), "p": float(2 * norm.sf(abs(stat))), "lag": L, "days": T, "mean_diff": float(d.mean())}


def stationary_bootstrap_counts(T: int, B: int, block: float, seed: int) -> np.ndarray:
    """B x T matrix: how often each time index appears in each stationary-bootstrap resample (mean block `block`)."""
    rng = np.random.default_rng(seed)
    idx = np.empty((B, T), dtype=np.int64)
    idx[:, 0] = rng.integers(0, T, B)
    new = rng.random((B, T)) < 1.0 / block
    starts = rng.integers(0, T, (B, T))
    for t in range(1, T):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % T)
    counts = np.zeros((B, T))
    np.add.at(counts, (np.repeat(np.arange(B), T), idx.ravel()), 1.0)
    return counts


def mcs(L: np.ndarray, names=None, alpha: float = MCS_ALPHA, B: int = MCS_BOOT, seed: int = MCS_SEED,
        block: float | None = None) -> dict:
    """Model Confidence Set, T_max statistic, stationary bootstrap. L: T x m losses. Returns MCS p-values per model
    (running max of the elimination-step p-values), the elimination order and the set at level alpha."""
    L = np.asarray(L, float)
    T, m = L.shape
    names = list(names) if names is not None else [str(i) for i in range(m)]
    block = block or max(1.0, round(T ** (1 / 3)))
    Lbar = L.mean(axis=0)
    Lb = stationary_bootstrap_counts(T, B, block, seed) @ L / T      # B x m bootstrap mean losses
    alive = list(range(m))
    pvals, order, running = {}, [], 0.0
    while len(alive) > 1:
        lb, lbb = Lbar[alive], Lb[:, alive]
        d = lb - lb.mean()
        db = lbb - lbb.mean(axis=1, keepdims=True)
        var = ((db - d) ** 2).mean(axis=0)
        var = np.where(var > 0, var, np.finfo(float).tiny)
        t = d / np.sqrt(var)
        tstar = ((db - d) / np.sqrt(var)).max(axis=1)
        p = float((tstar >= t.max()).mean())
        running = max(running, p)
        worst = alive[int(np.argmax(t))]
        pvals[names[worst]] = running
        order.append(names[worst])
        alive.remove(worst)
    pvals[names[alive[0]]] = 1.0
    order.append(names[alive[0]])
    return {"pvalues": pvals, "elimination_order": order, "alpha": alpha,
            "included": [n for n in names if pvals[n] >= alpha], "statistic": "T_max",
            "bootstrap": f"stationary, mean block {block:g}, {B} draws, seed {seed}"}


def choose_best(scores: dict) -> dict:
    """Applies BEST_RULE to a score dict (see score())."""
    S = scores["mcs"]["included"]
    c = scores["candidates"]
    q0 = c["H0"]["qlike"]
    W = [n for n in S if n != "H0" and c[n]["qlike"] < q0 and c[n]["dm_qlike"]["p"] < DM_ALPHA]
    if W:
        name = min(W, key=lambda n: c[n]["qlike"])
        return {"name": name, "upgrade_established": True, "rule": BEST_RULE,
                "why": f"{name} is in the MCS and beats H0 on QLIKE by DM p = {c[name]['dm_qlike']['p']:.4f}"}
    name = next(n for n in SIMPLICITY if n in S)
    return {"name": name, "upgrade_established": False, "rule": BEST_RULE,
            "why": "no candidate in the MCS beats H0 by a DM test at 5%: the upgrade is not established; "
                   f"returning the simplest model in the set ({name})"}


def score_table(fc: pd.DataFrame) -> dict:
    """All scores on the common window of a forecasts frame (pure)."""
    ok = fc["actual"].gt(0) & fc[NAMES].gt(0).all(axis=1) & fc[NAMES].notna().all(axis=1)
    f = fc[ok]
    if len(f) < 30:
        raise ValueError("common evaluation window too short")
    a = f["actual"].to_numpy(float)
    Ls = {n: losses(a, f[n].to_numpy(float)) for n in NAMES}
    out = {"window": {"start": str(f.index[0].date()), "end": str(f.index[-1].date()), "days": int(len(f))},
           "qlike_scale": QLIKE_SCALE, "dm_lag_rule": "floor(4 * (T/100) ** (2/9)), Bartlett kernel", "candidates": {}}
    base = Ls["H0"]
    for n in NAMES:
        L = Ls[n]
        row = {"label": CANDIDATES[n]["label"], "qlike": float(L["qlike"].mean()), "qlike_vol": float(L["qlike_vol"].mean()),
               "mse_log": float(L["mse_log"].mean())}
        row["pct_vs_H0_qlike"] = 100 * (1 - row["qlike"] / base["qlike"].mean())
        row["pct_vs_H0_mse_log"] = 100 * (1 - row["mse_log"] / base["mse_log"].mean())
        if n != "H0":
            row["dm_qlike"] = dm_test(L["qlike"], base["qlike"])
            row["dm_mse_log"] = dm_test(L["mse_log"], base["mse_log"])
        else:
            row["dm_qlike"] = row["dm_mse_log"] = {"stat": 0.0, "p": 1.0}
        out["candidates"][n] = row
    M = mcs(np.column_stack([Ls[n]["qlike"] for n in NAMES]), NAMES)
    out["mcs"] = M
    for n in NAMES:
        out["candidates"][n]["mcs_p"] = M["pvalues"][n]
        out["candidates"][n]["in_mcs"] = n in M["included"]
    yrs = f.index.year
    out["per_year_qlike"] = {str(y): {n: float(Ls[n]["qlike"][yrs == y].mean()) for n in NAMES} | {"days": int((yrs == y).sum())}
                             for y in sorted(set(yrs))}
    out["best"] = choose_best(out)
    return out


# ---------------------------------------------------------------- data (I/O)


def _bars(end=None) -> pd.DataFrame:
    from fnolab.data import minute
    b = minute.spot_frame(ml.UNDERLYING).reset_index()[["ts", "o", "h", "l", "c"]]
    if end is not None:
        b = b[b["ts"] < pd.Timestamp(end).normalize() + pd.Timedelta(days=1)]
    return b.reset_index(drop=True)


def load_panel(end=ml.DEV_END) -> pd.DataFrame:
    """Panel on the sessions of pipeline.realised_series() up to `end` (None = everything measured)."""
    from fnolab.analysis import prices
    from fnolab.ml import pipeline
    rv = pipeline.realised_series()
    if end is not None:
        rv = rv[rv.index <= pd.Timestamp(end)]
    cal = pd.to_datetime(prices.index_history("Nifty 50")["d"])
    if end is not None:
        cal = cal[cal <= pd.Timestamp(end)]
    meas = session_measures(_bars(end), cal)
    vix = features.table().set_index("d")["f_vix"]
    return make_panel(meas, rv, vix)


def forecasts(end=ml.DEV_END, refresh: bool = False) -> pd.DataFrame:
    """Index session, one column per candidate plus `actual`, every forecast strictly out of sample. Cached."""
    end = pd.Timestamp(end).normalize()
    registry.check_slice(ml.DEV_START, end.date(), "score volatility forecasts")
    key = {"end": str(end.date()), "spec_hash": spec_hash()}
    p = forecasts_path()
    if p.exists() and not refresh:
        fc = pd.read_parquet(p)
        if {k: fc.attrs.get(k) for k in key} == key:
            return fc
    panel = load_panel(end)
    fc = candidate_forecasts(panel)
    fc.index.name = "d"
    fc.attrs = {**key, "last_session": str(fc.index[-1].date()),
                "rv_check_max_abs_diff": _f((panel["rv_check"] - panel["rv"]).abs().max()),
                "on_floor_binds": int((panel["on_vol_raw"] < ON_FLOOR_VOL).sum()),
                "semi_floor_binds": int(((panel["rs_pos_vol"] <= SEMI_FLOOR_VOL) |
                                         (panel["rs_neg_vol"] <= SEMI_FLOOR_VOL)).sum()),
                "missing": {n: int(fc[n].isna().sum()) for n in NAMES}}
    ml.ML_DIR.mkdir(parents=True, exist_ok=True)
    fc.to_parquet(p)
    return fc


def _append_log(scores: dict) -> int:
    """One JSON line per candidate, skipped when (name, spec hash, window) is already logged. Returns lines added."""
    p = log_path()
    seen = set()
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                seen.add((r["name"], r["spec_hash"], json.dumps(r["window"], sort_keys=True)))
    new = []
    for n in NAMES:
        h = registry.spec_hash({"name": n, "spec": CANDIDATES[n], "all": spec_hash()})
        k = (n, h, json.dumps(scores["window"], sort_keys=True))
        if k in seen:
            continue
        c = scores["candidates"][n]
        new.append({"name": n, "spec": CANDIDATES[n], "spec_hash": h, "window": scores["window"],
                    "scores": {"qlike": c["qlike"], "qlike_vol": c["qlike_vol"], "mse_log": c["mse_log"],
                               "pct_vs_H0_qlike": c["pct_vs_H0_qlike"], "dm_qlike_p": c["dm_qlike"]["p"],
                               "dm_mse_log_p": c["dm_mse_log"]["p"], "mcs_p": c["mcs_p"], "in_mcs": c["in_mcs"]},
                    "timestamp": datetime.now().isoformat(timespec="seconds")})
    if new:
        ml.ML_DIR.mkdir(parents=True, exist_ok=True)
        with p.open("a") as fh:
            for r in new:
                fh.write(json.dumps(r, default=str) + "\n")
    return len(new)


def score(refresh: bool = False) -> dict:
    """Score every candidate on the common development window; writes data/ml/volfc_scores.json and the log."""
    t0 = time.time()
    fc = forecasts(refresh=refresh)
    t1 = time.time()
    out = score_table(fc)
    h0 = models.forecast_scores(fc["actual"].dropna(), fc["H0"])
    out["h0_reproduction"] = {"days": h0["days"], "qlike_vol": h0["qlike"], "mse_log": h0["mse_log"],
                              "r2_log_vs_random_walk": h0["r2_log_vs_random_walk"],
                              "r2_log_vs_mean_22d": h0["r2_log_vs_mean_22d"]}
    out["spec_hash"] = spec_hash()
    out["diagnostics"] = dict(fc.attrs)
    out["runtime_s"] = {"forecasts": round(t1 - t0, 1), "scoring": round(time.time() - t1, 1)}
    out["scored_at"] = datetime.now().isoformat(timespec="seconds")
    out["note"] = "forecast accuracy only; no P&L; not logged to the trial registry"
    out["log_lines_added"] = _append_log(out)
    ml.ML_DIR.mkdir(parents=True, exist_ok=True)
    scores_path().write_text(json.dumps(out, indent=1, default=str))
    return out


def best() -> str:
    """The candidate chosen by BEST_RULE on the stored scores (scored first if needed)."""
    p = scores_path()
    s = json.loads(p.read_text()) if p.exists() else None
    if not s or s.get("spec_hash") != spec_hash():
        s = score()
    return s["best"]["name"]


def next_forecast(name: str) -> dict:
    """Forecast for the session after the last one measured, same shape as pipeline.volatility_forecast()["next"].
    Fitted on development targets only (H0: all of them, as the pipeline does; rolling candidates: the last
    ROLL_WINDOW development sessions); regressors come from the latest measured session."""
    if name not in CANDIDATES:
        raise KeyError(name)
    full = load_panel(None)
    last = full.index[-1]
    nxt = pd.Timestamp(np.busday_offset(last.date(), 1, roll="forward"))
    ext = pd.concat([full, pd.DataFrame(index=pd.DatetimeIndex([nxt]), columns=full.columns, dtype=float)])
    ext.loc[nxt, "vix"] = float(features.feature_row(nxt)["f_vix"])
    n_dev = int((ext.index <= pd.Timestamp(ml.DEV_END)).sum())

    def one(n):
        X, y = design(ext, n)
        y = y.to_numpy(float).copy()
        y[n_dev:] = np.nan                                   # never fit on a target after the development slice
        spec = CANDIDATES[n]
        lo = 0 if spec["scheme"] == "expanding" else n_dev - ROLL_WINDOW
        mr = 0 if spec["scheme"] == "expanding" else ROLL_MIN_ROWS
        i = len(ext) - 1
        return float(ols_forecasts(X.to_numpy(float), y, [i], [lo], [n_dev], mr, clip=n == "H5")[0])

    f = math.exp(np.mean([math.log(one(m)) for m in COMBO])) if name == "C1" else one(name)
    return {"forecast": f, "after_session": str(last.date()), "last_realised": float(full["rv"].iloc[-1]),
            "unit": "annualised volatility, %"}
