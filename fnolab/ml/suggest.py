"""The list shown to the user: each template, the model's reading for the next session, and the evidence behind it.

A reading is not advice. It is what a fitted filter says about the next session, next to how that filter has done
out of sample. The status rules are fixed here in advance:

    candidate       the filter's verdict is "supported", the filtered strategy made money out of sample after costs,
                    and its deflated Sharpe ratio (which allows for every trial in the registry) is at least 0.95
    loses_less      the filter's verdict is "supported" or "weak", but the filtered strategy still lost money:
                    skipping days cut the loss, which is not an edge
    no_evidence     everything else

Only a "candidate" is ever worth forward-testing, and even that is one history's backtest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fnolab import ml
from fnolab.ml import features, labels, models, pipeline, quality, registry, vol_rule

DSR_BAR = 0.95
ORDER = {"candidate": 0, "loses_less": 1, "no_evidence": 2}
STATUS_TEXT = {
    "candidate": "Passed every check in the backtest. Worth a forward test on paper; not proof of an edge.",
    "loses_less": "The filter skips some bad days, but the strategy still loses money after costs.",
    "no_evidence": "The filter did not pass the checks: its result is within what luck would produce.",
}


def status_of(t: dict) -> str:
    ev = t["evaluation"]
    dsr = (t.get("deflated_filtered") or {}).get("dsr")
    if ev["verdict"] == "supported" and ev["filtered"]["total"] > 0 and dsr is not None and dsr >= DSR_BAR:
        return "candidate"
    if ev["verdict"] in ("supported", "weak"):
        return "loses_less" if ev["filtered"]["total"] <= 0 else "no_evidence"
    return "no_evidence"


def next_row() -> tuple[pd.Timestamp, pd.Series, pd.Timestamp]:
    """(the session the reading is for, its model inputs, the last session with data).

    The reading is for the first weekday after the latest session in the feature table: its inputs are all known
    at that latest session's close."""
    feat = features.table().sort_values("d")
    last = pd.Timestamp(feat["d"].iloc[-1])
    target = pd.Timestamp(np.busday_offset(last.date(), 1, roll="forward"))
    row = features.feature_row(target)
    extra = pd.DataFrame([{**row.to_dict(), "d": target}])
    X = pipeline.model_inputs(pd.concat([feat, extra], ignore_index=True))
    return target, X.loc[target], last


_CACHE: dict = {}


def suggestions() -> dict:
    """Cached until the trained results or the feature table change on disk."""
    paths = (pipeline.results_path(), ml.ML_DIR / "features_NIFTY.parquet", ml.ML_DIR / "labels_NIFTY.parquet")
    stamp = tuple((str(p), p.stat().st_mtime_ns if p.exists() else 0) for p in paths)
    if _CACHE.get("stamp") != stamp:
        _CACHE.update(stamp=stamp, value=_suggestions())
    return _CACHE["value"]


def _suggestions() -> dict:
    res = pipeline.results()
    if res is None:
        return {"ready": False, "why": "The models have not been trained yet. Run: uv run fnolab ml train"}
    target, x, last = next_row()
    missing = [c for c in pipeline.INPUTS if not np.isfinite(x.get(c, np.nan))]
    readable = len(missing) / len(pipeline.INPUTS) <= pipeline.MAX_MISSING
    items = []
    for key, t in res["templates"].items():
        ev = t["evaluation"]
        st = status_of(t)
        reading, prob, threshold, rule = "none", None, None, None
        if t.get("kind") == "rule":
            rule = vol_rule.next_reading(pipeline.realised_series(), key)
            reading = rule["reading"]
        elif readable:
            X, pnl = pipeline.dataset(key)
            m = models.RidgeLogistic().fit(X, (pnl > 0).astype(float))
            prob = float(m.predict_proba(pd.DataFrame([x[list(pipeline.INPUTS)]]))[0])
            threshold = float((pnl > 0).mean())
            reading = "take" if prob > threshold else "skip"
        coef = (ev.get("model") or {}).get("coef_per_sd") or {}
        drivers = sorted(coef.items(), key=lambda kv: -abs(kv[1]))[:4]
        items.append({
            "key": key, "label": t["label"], "describe": t["describe"], "family": t["family"], "defined_risk": t["defined_risk"],
            "status": st, "status_text": STATUS_TEXT[st], "verdict": ev["verdict"], "verdict_reasons": ev["verdict_reasons"],
            "reading": reading, "prob": prob, "threshold": threshold, "kind": t.get("kind", "model"), "hindsight": bool(t.get("hindsight")), "rule_reading": rule,
            "oos": {"days": ev["days"], "taken": ev["days_taken"], "take_all_total": ev["take_all"]["total"],
                    "filtered_total": ev["filtered"]["total"], "uplift": ev["uplift"], "uplift_ci90": ev["uplift_ci90"],
                    "permutation_p": (ev.get("permutation") or {}).get("p"), "auc": ev["auc"],
                    "folds_positive": ev["folds_positive_uplift"], "folds": len(ev["folds"]),
                    "take_all_sharpe_annual": pipeline._ann(ev["take_all"]["sharpe_daily"]),
                    "filtered_sharpe_annual": pipeline._ann(ev["filtered"]["sharpe_daily"]),
                    "deflated_sharpe": (t.get("deflated_filtered") or {}).get("dsr")},
            "history": {k: t["history"].get(k) for k in ("days", "net_pnl", "net_pnl_today_costs", "sharpe_annual", "hit_rate",
                                                         "worst_day", "max_drawdown", "costs", "gross")},
            "drivers": [{"key": k, "coef": float(v)} for k, v in drivers],
        })
    items.sort(key=lambda i: (ORDER[i["status"]], -(i["oos"]["filtered_sharpe_annual"] or -9)))
    n_cand = sum(i["status"] == "candidate" for i in items)
    labels_meta = {f["key"]: f["label"] for f in features.FEATURES}
    q = quality.table()
    behind = int((q["d"] > last).sum())
    return {
        "ready": True, "for_session": str(target.date()), "data_through": str(last.date()),
        "for_session_note": "The first weekday after the latest session held. If that day is a market holiday, the reading "
                            "applies to the next session instead.",
        "headline": (f"{n_cand} template(s) passed every check." if n_cand else
                     "No template passed every check. None of these filters has shown a profitable edge after costs."),
        "readable": readable, "missing_inputs": [labels_meta.get(c, c) for c in missing],
        "items": items, "volatility": {**res["volatility"], "next": pipeline.volatility_forecast()["next"]}, "trials": {"total": registry.count(), "by_family": registry.families()},
        "trained_at": res["trained_at"], "slice": res["slice"], "holdout_from": str(ml.HOLDOUT_START),
        "feature_labels": labels_meta, "sessions_newer_than_features": behind,
        "caveats": CAVEATS,
    }


CAVEATS = [
    "These are backtest results on one history, not advice. A reading says what a fitted filter thinks of the next session; "
    "it does not say the trade will pay.",
    "Fills are modelled at the next minute's open with 0.5% slippage. There is no bid/ask data, and short-option results "
    "are the most sensitive to that assumption.",
    "Every template and every model counts as a trial. The deflated Sharpe ratio asks whether a result beats the best that "
    "luck alone would produce across that many trials.",
    f"Dates from {ml.HOLDOUT_START:%-d %B %Y} are locked away for one final check of one finalist. Backtests run by hand in "
    "this app have already looked at 2026, so that check is only clean for candidates this page produces.",
    "The model uses only what was known at the previous close, so a reading can be made the evening before. It does not see "
    "the opening gap or the first minutes of trading.",
    "Rupee results before 2026 used the lot sizes and charges of their day; one lot is not the same size across years.",
    "The low-volatility rule was written down before it was scored and failed. Its mirror image was tested only after "
    "that result was seen, so it is a hindsight idea; it did not clear the bar either.",
    "NIFTY only, entries at 09:20, exits at 15:15 the same day. Models use February 2019 to 2025; the days they are "
    "scored on start in February 2021, after the first 500 training days.",
    "The reading comes from a model refitted on all of those days; the scored results came from models fitted period by period.",
]
