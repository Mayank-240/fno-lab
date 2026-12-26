"""The training pipeline, the suggestion list and the API on top of them."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fnolab import config, ml
from fnolab.ml import pipeline, suggest

needs_ml = pytest.mark.skipif(not (Path(config.DATA_DIR) / "ml" / "model_results.json").exists(),
                              reason="strategy model not built (fnolab ml build && fnolab ml train)")


def _feat(n=400, seed=3):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2019-01-01", periods=n)
    f = pd.DataFrame({"d": d})
    for c in pipeline.LEVELS:
        f[c] = np.exp(rng.normal(2.5, 0.3, n))
    for c in pipeline.SPREADS + pipeline.CHANGES + pipeline.CALENDAR:
        f[c] = rng.normal(0, 1, n)
    return f


def test_model_inputs_are_causal_and_not_raw_levels():
    f = _feat()
    X = pipeline.model_inputs(f)
    assert list(X.columns) == list(pipeline.INPUTS) and len(X) == len(f)
    g = f.copy()
    g.loc[300:, list(pipeline.LEVELS + pipeline.SPREADS + pipeline.CHANGES)] *= 7.0     # change the future only
    pd.testing.assert_frame_equal(X.iloc[:300], pipeline.model_inputs(g).iloc[:300])
    z = X[list(pipeline.LEVELS)].iloc[pipeline.Z_WINDOW:]
    assert (z.abs().mean() < 2).all() and (z.mean().abs() < 0.5).all()                  # z-scores, not levels
    assert X[list(pipeline.LEVELS)].iloc[:pipeline.Z_MIN - 1].isna().all().all()        # no z-score without history
    pd.testing.assert_series_equal(X["f_ret_1d"], f.set_index("d")["f_ret_1d"])


def _t(verdict, filtered_total, dsr):
    return {"evaluation": {"verdict": verdict, "filtered": {"total": filtered_total}}, "deflated_filtered": {"dsr": dsr}}


def test_status_rules():
    assert suggest.status_of(_t("supported", 50_000, 0.97)) == "candidate"
    assert suggest.status_of(_t("supported", 50_000, 0.60)) == "no_evidence"     # does not survive the trial count
    assert suggest.status_of(_t("supported", -80_000, 0.0)) == "loses_less"      # skipping bad days of a losing trade
    assert suggest.status_of(_t("weak", -10_000, 0.0)) == "loses_less"
    assert suggest.status_of(_t("weak", 10_000, 0.99)) == "no_evidence"
    assert suggest.status_of(_t("no evidence", 90_000, 0.99)) == "no_evidence"
    assert suggest.status_of({"evaluation": {"verdict": "supported", "filtered": {"total": 1.0}}, "deflated_filtered": None}) == "no_evidence"


def test_training_slice_cannot_reach_the_holdout():
    assert pipeline.MODEL_START >= ml.DEV_START and ml.DEV_END < ml.HOLDOUT_START
    assert not any(k["key"] in pipeline.INPUTS and k["known"] == "entry" and k["key"] not in pipeline.CALENDAR
                   for k in __import__("fnolab.ml.features", fromlist=["FEATURES"]).FEATURES)


@needs_ml
def test_real_results_are_consistent():
    res = pipeline.results()
    from fnolab.ml import vol_rule

    assert set(res["templates"]) == set(__import__("fnolab.ml.labels", fromlist=["TEMPLATES"]).TEMPLATES) | set(vol_rule.RULES)
    for key, t in res["templates"].items():
        ev = t["evaluation"]
        p = pd.DataFrame(ev["predictions"])
        assert p["date"].min() > str(pipeline.MODEL_START) and p["date"].max() <= str(ml.DEV_END)
        assert p["pnl"].sum() == pytest.approx(ev["take_all"]["total"]) and (p["pnl"] * p["taken"]).sum() == pytest.approx(ev["filtered"]["total"])
        assert ev["uplift"] == pytest.approx(ev["filtered"]["total"] - ev["take_all"]["total"])
        assert t["leak_check"]["ok"], key
    rule, base = res["templates"][vol_rule.KEY]["evaluation"], res["templates"]["short_strangle"]["evaluation"]
    assert [p["date"] for p in rule["predictions"]] == [p["date"] for p in base["predictions"]]      # scored on the same days
    assert rule["take_all"]["total"] == pytest.approx(base["take_all"]["total"])
    X, pnl = pipeline.dataset("short_straddle")
    assert X.index.equals(pnl.index) and X.index.max() <= pd.Timestamp(ml.DEV_END) and pnl.notna().all()


@needs_ml
def test_suggestions_and_api():
    from fastapi.testclient import TestClient

    from fnolab.api.app import app

    client = TestClient(app)
    s = suggest.suggestions()
    json.dumps(s, allow_nan=False)
    assert s["ready"] and len(s["items"]) == 8 and s["for_session"] > s["data_through"]
    order = [suggest.ORDER[i["status"]] for i in s["items"]]
    assert order == sorted(order)
    for i in s["items"]:
        assert i["reading"] in ("take", "skip", "none") and (i["prob"] is None or 0 <= i["prob"] <= 1)
        assert i["status"] != "candidate" or (i["oos"]["filtered_total"] > 0 and i["oos"]["deflated_sharpe"] >= suggest.DSR_BAR)
    r = client.get("/api/ml/suggestions")
    assert r.status_code == 200 and [i["key"] for i in r.json()["items"]] == [i["key"] for i in s["items"]]
    o = client.get("/api/ml/overview").json()
    assert o["trials"]["total"] >= 12 and o["slices"]["holdout_from"] == "2026-01-01" and o["quality"]["usable"] <= o["quality"]["sessions"]
    assert {f["key"] for f in o["features"] if f["used"]} == set(pipeline.INPUTS)
    t = client.get("/api/ml/template/iron_condor").json()
    assert t["status"] in suggest.ORDER and len(t["evaluation"]["folds"]) >= 3 and t["spec"]["underlying"] == "NIFTY"
    rr = client.get("/api/ml/template/short_strangle__vol_rule").json()
    assert rr["kind"] == "rule" and rr["spec"]["underlying"] == "NIFTY" and rr["evaluation"]["model"]["implied"] == "f_vix"
    assert client.get("/api/ml/template/nope").status_code == 404
    assert not [r_ for r_ in client.app.routes if getattr(r_, "path", "").startswith("/api/ml") and r_.methods - {"GET", "HEAD"}]


@needs_ml
def test_volatility_forecast_is_for_the_session_after_the_last_one_measured():
    from fnolab.ml import features

    rv = pipeline.realised_series()
    f = features.table().sort_values("d")
    last = pd.Timestamp(f["d"].iloc[-1])
    assert rv.index[-1] == last                                           # the latest session's own value is included
    assert rv.loc[f["d"].iloc[-2]] == pytest.approx(f["f_rv_1d"].iloc[-1])  # row d of the table holds d-1's value
    v = pipeline.volatility_forecast()["next"]
    assert v["after_session"] == str(last.date()) and v["last_realised"] == pytest.approx(rv.iloc[-1])
    assert 0 < v["forecast"] < 200
