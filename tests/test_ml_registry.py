"""Trial registry, holdout lock and the day-quality mask."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

import fnolab.ml as ml
from fnolab import config
from fnolab.ml import quality, registry


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(ml, "ML_DIR", tmp_path / "ml")
    return tmp_path


def test_holdout_is_locked(store):
    registry.check_slice("2018-01-01", "2025-12-31")
    for start, end in (("2025-06-01", "2026-01-01"), ("2026-02-01", "2026-03-01"), (date(2018, 1, 1), date(2030, 1, 1))):
        with pytest.raises(registry.HoldoutLocked):
            registry.check_slice(start, end)
    with pytest.raises(ValueError):
        registry.check_slice("2025-01-01", "2024-01-01")
    with pytest.raises(registry.HoldoutLocked):   # a trial on the holdout cannot even be logged
        registry.log_trial("template", "x", "x", {}, "2025-01-01", "2026-06-30", {"sharpe_daily": 0.1})
    assert registry.count() == 0


def test_trials_are_counted_and_feed_the_sharpe_list(store):
    a = registry.log_trial("template", "short premium", "straddle", {"legs": 2}, "2018-01-01", "2025-12-31",
                           {"sharpe_daily": 0.05, "days": 1900})
    b = registry.log_trial("model", "short premium", "straddle filter", {"model": "logit"}, "2018-01-01", "2025-12-31",
                           {"sharpe_daily": float("nan"), "days": 1900})
    c = registry.log_trial("baseline", "long premium", "long straddle", {"legs": 2, "side": "BUY"}, "2018-01-01", "2025-12-31",
                           {"sharpe_daily": -0.02})
    assert (a, b, c) == (1, 2, 3) and registry.count() == 3 and registry.count("short premium") == 2
    assert registry.families() == {"long premium": 1, "short premium": 2}
    assert list(registry.trial_sharpes()) == [0.05, -0.02]          # the NaN one is stored but not counted as a Sharpe
    t = registry.trials("model")
    assert len(t) == 1 and t["metrics"].iloc[0]["sharpe_daily"] is None and t["cost_version"].iloc[0] == registry.cost_version()
    assert registry.spec_hash({"a": 1, "b": 2}) == registry.spec_hash({"b": 2, "a": 1}) != registry.spec_hash({"a": 1, "b": 3})
    with pytest.raises(ValueError):
        registry.log_trial("guess", "x", "x", {}, "2018-01-01", "2018-12-31", {})


def test_quality_mask_flags_missing_expiries_and_thin_coverage(store, monkeypatch):
    monkeypatch.setattr(config, "EOD_DIR", store / "eod")
    monkeypatch.setattr(config, "MINUTE_DIR", store / "minute")
    (store / "eod" / "fo").mkdir(parents=True)
    days = pd.to_datetime(["2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06"])
    near, far = pd.Timestamp("2025-03-06"), pd.Timestamp("2025-03-13")
    eod = [{"d": d, "kind": "IDO", "symbol": "NIFTY", "expiry": e, "strike": float(k), "cp": cp, "volume": v}
           for d in days for e in (near, far) for k, v in ((22000, 900), (22100, 100)) for cp in ("CE", "PE")]
    pd.DataFrame(eod).to_parquet(store / "eod" / "fo" / "2025.parquet")
    def minute(d, rows):
        p = store / "minute" / "NIFTY_OPTION" / f"d={d.date()}"
        p.mkdir(parents=True)
        pd.DataFrame([{"ts": d + pd.Timedelta(hours=9, minutes=15), "expiry": e.date(), "strike": k, "cp": cp, "c": 1.0}
                      for e, k in rows for cp in ("CE", "PE")]).to_parquet(p / "data_0.parquet")
    minute(days[0], [(near, 22000), (near, 22100), (far, 22000)])   # complete
    minute(days[1], [(far, 22000), (far, 22100)])                    # nearest expiry lost
    minute(days[2], [(near, 22100), (far, 22000)])                   # nearest expiry present but only 10% of its volume
    q = quality.build(log=lambda m: None).set_index("d")             # days[3] has no minute data at all
    assert list(q["ok"]) == [True, False, False, False]
    assert "nearest expiry missing" in q.loc[days[1], "reason"] and "traded contracts missing" in q.loc[days[2], "reason"]
    assert q.loc[days[3], "reason"] == "no minute option data" and q.loc[days[2], "coverage"] == pytest.approx(0.1)
    assert quality.good_days(date(2025, 3, 1), date(2025, 3, 31)) == {date(2025, 3, 3)}
