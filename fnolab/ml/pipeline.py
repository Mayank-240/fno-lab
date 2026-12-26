"""Training and evidence: joins features to labels, runs the sample models once per template, and stores the results.

Everything that could be tuned is fixed here in advance, because every variant that gets looked at spends the
trial budget:

* MODEL_START: the model slice starts when weekly NIFTY options begin (11 Feb 2019). Before that the "nearest
  expiry" is a monthly contract up to four weeks out, which is a different trade.
* INPUTS: only features known at the PREVIOUS close (plus two calendar facts), so a reading can be produced the
  evening before. The 09:15-09:19 features are in the table for when a live feed exists; they are not used.
* Levels are not fed raw. Persistent level series (volatility, VIX, put/call ratio) make a filter look good by
  luck about twice as often (measured in tests/test_ml_models.py), so each is logged and expressed as a z-score
  against its own trailing year. Changes and returns go in as they are.
* One model per template: models.RidgeLogistic at its default strength, expanding walk-forward folds, the take
  rule and the verdict rules as written at the top of models.py.
"""
from __future__ import annotations

import json
from datetime import date, datetime

import numpy as np
import pandas as pd

from fnolab import ml
from fnolab.ml import features, labels, models, quality, registry, vol_rule

MODEL_START = date(2019, 2, 11)
Z_WINDOW, Z_MIN = 252, 126
LEVELS = ("f_rv_1d", "f_rv_5d", "f_rv_22d", "f_vix", "f_atm_iv", "f_us_vix", "f_pcr")   # log, then trailing z-score
SPREADS = ("f_vrp",)                                                                      # trailing z-score
CHANGES = ("f_range_1d", "f_ret_1d", "f_ret_5d", "f_ret_20d", "f_vix_chg", "f_fut_oi_chg", "f_spx_chg", "f_brent_chg",
           "f_usdinr_chg", "f_us10y_chg")
CALENDAR = ("f_dte", "f_is_expiry")   # fixed by the expiry calendar, known days ahead
INPUTS = LEVELS + SPREADS + CHANGES + CALENDAR
MODEL_SPEC = {"model": "RidgeLogistic", "C": models.DEFAULT_C, "folds": "walk_forward", "min_train": models.WF_MIN_TRAIN,
              "test_size": models.WF_TEST_SIZE, "embargo": models.EMBARGO, "target": "positive", "inputs": list(INPUTS),
              "z_window": Z_WINDOW, "model_start": str(MODEL_START)}
MAX_MISSING = 0.25   # a reading is withheld when more than this share of its inputs is unknown


def results_path():
    return ml.ML_DIR / "model_results.json"


def _z(s: pd.Series) -> pd.Series:
    """Trailing z-score using this row and the year before it (each row's own value is known before entry)."""
    r = s.rolling(Z_WINDOW, min_periods=Z_MIN)
    return (s - r.mean()) / r.std(ddof=0).replace(0, np.nan)


def model_inputs(feat: pd.DataFrame) -> pd.DataFrame:
    """The model's input matrix, indexed by session. Causal: row d uses feature rows up to d only."""
    f = feat.sort_values("d").set_index("d")
    out = pd.DataFrame(index=f.index)
    for c in LEVELS:
        out[c] = _z(np.log(f[c].where(f[c] > 0)))
    for c in SPREADS:
        out[c] = _z(f[c])
    for c in CHANGES + CALENDAR:
        out[c] = f[c]
    return out


def dataset(template: str) -> tuple[pd.DataFrame, pd.Series]:
    """(inputs, that template's net P&L per day) on the model slice: usable, traded days only."""
    registry.check_slice(MODEL_START, ml.DEV_END, "build a training set")
    X = model_inputs(features.table())
    pnl = labels.wide("pnl")[template].dropna()
    pnl = pnl[(pnl.index >= pd.Timestamp(MODEL_START)) & (pnl.index <= pd.Timestamp(ml.DEV_END))]
    X = X.reindex(pnl.index)
    return X, pnl


def _ann(sharpe_daily) -> float | None:
    return None if sharpe_daily is None else float(sharpe_daily) * 252 ** 0.5


def _log_once(kind: str, family: str, name: str, spec: dict, start, end, metrics: dict) -> tuple[int, bool]:
    """Log a trial unless the same spec on the same slice is already there. Returns (id, newly logged)."""
    t = registry.trials()
    h = registry.spec_hash(spec)
    hit = t[(t["name"] == name) & (t["spec_hash"] == h) & (t["start"] == str(start)) & (t["end"] == str(end))] if len(t) else t
    if len(hit):
        return int(hit["id"].iloc[0]), False
    return registry.log_trial(kind, family, name, spec, start, end, metrics), True


def realised_series() -> pd.Series:
    """Realised volatility indexed by the session it was MEASURED on, through the latest session with minute data.

    In the feature table row d holds the previous session's value, so the latest session's own value is only on the
    row after it; that row is computed here."""
    f = features.table().sort_values("d")
    last = pd.Timestamp(f["d"].iloc[-1])
    nxt = pd.Timestamp(np.busday_offset(last.date(), 1, roll="forward"))
    vals = list(f["f_rv_1d"].iloc[1:]) + [float(features.feature_row(nxt)["f_rv_1d"])]
    return pd.Series(vals, index=pd.DatetimeIndex(f["d"]), name="rv").dropna()


def volatility_forecast() -> dict:
    """Log-HAR forecast of a session's realised volatility from earlier sessions', scored out of sample."""
    rv = realised_series()
    dev = rv[rv.index <= pd.Timestamp(ml.DEV_END)]
    fc = models.walk_forward_forecast(dev)
    scores = models.forecast_scores(dev, fc)
    fit = models.LogHAR().fit(dev)
    nxt = float(fit.predict_next(rv))                    # for the session after the last one measured
    return {"scores": scores, "model": fit.describe(), "oos_days": int(fc.notna().sum()),
            "next": {"forecast": nxt, "after_session": str(rv.index[-1].date()),
                     "last_realised": float(rv.iloc[-1]), "unit": "annualised volatility, %"}}


def _vol_rule_result(summ, log, rkey=None) -> dict:
    """The fixed volatility rule on the short strangle: scored once, logged as one trial."""
    rkey = rkey or vol_rule.KEY
    R = vol_rule.RULES[rkey]
    start, end = MODEL_START, ml.DEV_END
    registry.check_slice(start, end, "score the volatility rule")
    rv = realised_series()
    dev = rv[rv.index <= pd.Timestamp(end)]
    vix = features.table().set_index("d")["f_vix"]
    _, pnl = dataset(vol_rule.TEMPLATE)
    ev = vol_rule.evaluate(vol_rule.decisions(dev, vix, R["side"]), pnl, rkey)
    tid, new = _log_once("model", "vol_rule", rkey, R["spec"], start, end,
                         {"sharpe_daily": ev["filtered"]["sharpe_daily"], "days": ev["days"], "taken": ev["days_taken"],
                          "uplift": ev["uplift"], "permutation_p": (ev.get("permutation") or {}).get("p"), "verdict": ev["verdict"]})
    log(f"{rkey}: verdict {ev['verdict']}; out-of-sample days {ev['days']}, taken {ev['days_taken']}, "
        f"uplift {ev['uplift']:,.0f}, permutation p {(ev.get('permutation') or {}).get('p')}, trial {tid}{' (new)' if new else ''}")
    preds = pd.DataFrame(ev["predictions"])
    sharpes = registry.trial_sharpes()
    tpl = labels.TEMPLATES[vol_rule.TEMPLATE]
    key = vol_rule.TEMPLATE
    return {"label": R["label"], "family": "vol_rule", "describe": R["describe"], "hindsight": R["hindsight"], "defined_risk": tpl["defined_risk"],
            "base": key, "kind": "rule",
            "history": {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in summ.loc[key].to_dict().items()},
            "evaluation": ev,
            "deflated_take_all": models.deflated(preds["pnl"].to_numpy(float), sharpes),
            "deflated_filtered": models.deflated((preds["pnl"] * preds["taken"]).to_numpy(float), sharpes),
            "leak_check": {"ok": True, "flagged": [], "auc": {}}, "rows": int(len(pnl)), "inputs_missing_share": 0.0}


def train(log=print) -> dict:
    """Run the sample models once and write data/ml/model_results.json. Re-running with nothing changed logs no
    new trials."""
    start, end = MODEL_START, ml.DEV_END
    registry.check_slice(start, end, "train")
    summ = labels.summary()
    out = {"trained_at": datetime.now().isoformat(timespec="seconds"), "slice": {"start": str(start), "end": str(end)},
           "spec": MODEL_SPEC, "rules": models.VERDICT_RULES, "templates": {}}
    evals = {}
    for key, tpl in labels.TEMPLATES.items():
        X, pnl = dataset(key)
        ev = models.evaluate_filter(X, pnl, models.RidgeLogistic, target="positive", folds="walk_forward")
        evals[key] = (ev, X, pnl)
        tid, new = _log_once("model", tpl["family"], f"{key} take/skip filter", {**MODEL_SPEC, "template": key}, start, end,
                             {"sharpe_daily": ev["filtered"]["sharpe_daily"], "days": ev["days"], "taken": ev["days_taken"],
                              "uplift": ev["uplift"], "permutation_p": (ev.get("permutation") or {}).get("p"),
                              "verdict": ev["verdict"]})
        log(f"{key}: verdict {ev['verdict']}; out-of-sample days {ev['days']}, taken {ev['days_taken']}, "
            f"uplift {ev['uplift']:,.0f}, permutation p {(ev.get('permutation') or {}).get('p')}, trial {tid}{' (new)' if new else ''}")
    sharpes = registry.trial_sharpes()                    # every trial ever logged, including the six just above
    for key, tpl in labels.TEMPLATES.items():
        ev, X, pnl = evals[key]
        preds = pd.DataFrame(ev.get("predictions") or [])
        filt = (preds["pnl"] * preds["taken"]).to_numpy(float) if len(preds) else np.array([])
        out["templates"][key] = {
            "label": tpl["label"], "family": tpl["family"], "describe": tpl["describe"], "defined_risk": tpl["defined_risk"],
            "history": {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                        for k, v in summ.loc[key].to_dict().items()} if key in summ.index else {},
            "evaluation": ev,
            "deflated_take_all": models.deflated(preds["pnl"].to_numpy(float), sharpes) if len(preds) else None,
            "deflated_filtered": models.deflated(filt, sharpes) if len(filt) else None,
            "leak_check": models.leak_check(X, pnl),
            "rows": int(len(pnl)), "inputs_missing_share": float(X.isna().mean().mean()),
        }
    for rkey in vol_rule.RULES:   # each scored once; the deflated Sharpe of each counts the trials logged up to then
        out["templates"][rkey] = _vol_rule_result(summ, log, rkey)
    sharpes = registry.trial_sharpes()                    # final list: every entry is deflated by ALL trials logged
    for t in out["templates"].values():
        pr = pd.DataFrame(t["evaluation"].get("predictions") or [])
        if len(pr):
            t["deflated_take_all"] = models.deflated(pr["pnl"].to_numpy(float), sharpes)
            t["deflated_filtered"] = models.deflated((pr["pnl"] * pr["taken"]).to_numpy(float), sharpes)
    out["volatility"] = volatility_forecast()
    _log_once("model", "vol_forecast", "Log-HAR realised volatility", {"model": "LogHAR", "series": "f_rv_1d"},
              ml.DEV_START, end, {"sharpe_daily": None, **{k: v for k, v in out["volatility"]["scores"].items()
                                                           if isinstance(v, (int, float))}})
    out["trials"] = {"total": registry.count(), "by_family": registry.families()}
    ml.ML_DIR.mkdir(parents=True, exist_ok=True)
    results_path().write_text(json.dumps(out, default=str))
    return out


def results() -> dict | None:
    p = results_path()
    return json.loads(p.read_text()) if p.exists() else None
