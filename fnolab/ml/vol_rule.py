"""A fixed rule (no fitted take/skip model): sell the strangle only when forecast volatility is low relative to
what options are pricing.

Written down on 24 Dec 2026 BEFORE the rule was joined to any P&L, and not to be adjusted afterwards (a changed
window, implied measure or template is a new trial and must be logged as one):

    template      short_strangle only
    forecast      Log-HAR one-session-ahead forecast of realised volatility (models.walk_forward_forecast on
                  pipeline.realised_series, expanding window): for session d it uses sessions up to d-1
    implied       India VIX at the previous close (features f_vix)
    ratio         forecast / implied
    rule          take session d when its ratio is BELOW the median ratio of the previous 252 sessions (d excluded;
                  all 252 required)
    scored on     the same expanding walk-forward folds as the fitted filters, so the same out-of-sample days

Why a trailing median and not "forecast below implied": the forecast measures volatility inside trading hours only,
while VIX prices 30 days including overnight moves, so the raw comparison is true on 99% of days (checked on the
inputs alone, before any P&L) and would select nothing.

The ratio is a persistent series, the kind of input that passes the significance test by luck more often than the
nominal 5% (measured in tests/test_ml_models.py at roughly 9%). Read a borderline pass accordingly.

SECOND RULE, the mirror image (written down on 24 Dec 2026 before it was scored, AFTER the first rule's result was
seen, so it is a hindsight idea and is labelled as one everywhere it is shown):

    rule          take session d when its ratio is ABOVE the same trailing median; everything else identical
    bar           the same verdict rules and the same deflated-Sharpe threshold (suggest.DSR_BAR) as every other
                  entry, counting every trial logged. If it passes, the next step is a paper forward test, not
                  the locked 2026 check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fnolab import ml
from fnolab.ml import features, models

TEMPLATE = "short_strangle"
WINDOW = 252
KEY = "short_strangle__vol_rule"
KEY_HIGH = "short_strangle__vol_rule_high"
_BASE = {"template": TEMPLATE, "forecast": "LogHAR walk-forward", "implied": "f_vix", "window": WINDOW, "min_train": 500,
         "refit_every": 22, "folds": "walk_forward"}
SPEC = {"rule": "vol_forecast_ratio_below_trailing_median", **_BASE}
RULES = {
    KEY: {"side": "below", "spec": SPEC, "label": "Short strangle, low forecast volatility only", "hindsight": False,
          "describe": "The short strangle, taken only on sessions where forecast volatility is low against India VIX, "
                      "compared with the past year."},
    KEY_HIGH: {"side": "above", "spec": {"rule": "vol_forecast_ratio_above_trailing_median", **_BASE, "hindsight": True},
               "label": "Short strangle, high forecast volatility only", "hindsight": True,
               "describe": "The short strangle, taken only on sessions where forecast volatility is high against India VIX, "
                           "compared with the past year. Chosen after the opposite rule failed, so it is a hindsight idea."},
}
LABEL, DESCRIBE = RULES[KEY]["label"], RULES[KEY]["describe"]


def decisions(rv: pd.Series, vix_prev_close: pd.Series, side: str = "below") -> pd.DataFrame:
    """Per session: forecast, implied, ratio, the trailing median it is compared with, and take (NaN where unknown).

    rv is indexed by the session it was measured on; vix_prev_close by the session it is known BEFORE (the feature
    table's own convention). Row d uses rv up to d-1 only."""
    fc = models.walk_forward_forecast(rv, min_train=SPEC["min_train"], refit_every=SPEC["refit_every"])
    out = pd.DataFrame({"forecast": fc, "implied": vix_prev_close.reindex(fc.index)})
    out["ratio"] = out["forecast"] / out["implied"].where(out["implied"] > 0)
    out["median"] = out["ratio"].shift(1).rolling(WINDOW, min_periods=WINDOW).median()
    out["take"] = np.where(out["ratio"].notna() & out["median"].notna(), ((out["ratio"] < out["median"]) if side == "below" else (out["ratio"] > out["median"])).astype(float), np.nan)
    return out


class FixedRule:
    """Adapter so models.evaluate_filter scores a pre-computed decision exactly as it scores a fitted model: the
    score is 1 for take and 0 for skip, which sits on either side of any training base rate strictly between."""

    def fit(self, X, y, sample_weight=None):
        return self

    def predict(self, X):
        return X["take"].to_numpy(float)

    spec = SPEC

    def describe(self):
        return {"model": "fixed_rule", **self.spec}


def evaluate(dec: pd.DataFrame, pnl: pd.Series, key: str = KEY) -> dict:
    """pnl: the template's net P&L on the model slice (the same rows the fitted filter was scored on). Days where
    the rule has no reading yet count as skipped; in the scored folds there are none."""
    X = pd.DataFrame({"take": dec["take"].reindex(pnl.index).fillna(0.0)})
    ev = models.evaluate_filter(X, pnl, type("Rule", (FixedRule,), {"spec": RULES[key]["spec"]}), target="positive", folds="walk_forward")
    for k in ("brier", "brier_base", "brier_skill", "calibration", "auc"):
        ev.pop(k, None)
    ev["auc"] = None
    ev["unknown_days_in_scored_folds"] = int(dec["take"].reindex(pd.to_datetime([p["date"] for p in ev["predictions"]])).isna().sum())
    return ev


def next_reading(rv: pd.Series, key: str = KEY) -> dict:
    """The rule's reading for the session after the last one measured."""
    f = features.table().sort_values("d")
    last = pd.Timestamp(rv.index[-1])
    nxt = pd.Timestamp(np.busday_offset(last.date(), 1, roll="forward"))
    vix = f.set_index("d")["f_vix"].copy()
    vix.loc[nxt] = float(features.feature_row(nxt)["f_vix"])
    rv2 = pd.concat([rv, pd.Series([np.nan], index=[nxt])])           # a placeholder row: its forecast uses rv to `last`
    dev = rv[rv.index <= pd.Timestamp(ml.DEV_END)]
    fit = models.LogHAR().fit(dev)                                     # coefficients from the development slice only
    fc_next = float(fit.predict_next(rv))
    hist = decisions(rv, vix)["ratio"].dropna()
    ratio = fc_next / float(vix.loc[nxt]) if vix.loc[nxt] > 0 else np.nan
    med = float(hist.iloc[-WINDOW:].median()) if len(hist) >= WINDOW else np.nan
    ok = np.isfinite(ratio) and np.isfinite(med)
    return {"for_session": str(nxt.date()), "forecast": fc_next, "implied": float(vix.loc[nxt]), "ratio": float(ratio) if ok else None,
            "median": med if ok else None, "side": RULES[key]["side"],
            "reading": ("take" if (ratio < med) == (RULES[key]["side"] == "below") and ratio != med else "skip") if ok else "none"}
