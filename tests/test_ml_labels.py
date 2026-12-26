"""Labels: fixed templates, holdout lock, idempotent trial logging, and agreement with run_spec on real data."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from fnolab import config, ml
from fnolab.ml import labels, quality, registry

needs_data = pytest.mark.skipif(not (config.MINUTE_DIR / "NIFTY_SPOT.parquet").exists(), reason="minute cache not built")


@pytest.fixture
def tmp_ml(tmp_path, monkeypatch):
    monkeypatch.setattr(ml, "ML_DIR", tmp_path / "ml")
    monkeypatch.setattr(labels, "WORKERS", 1)
    monkeypatch.setattr(labels, "COSTS_ASOF", date(2026, 12, 1))
    return tmp_path / "ml"


def test_templates_shape_and_validate():
    from fnolab.api.app import _validate_spec
    from fnolab.backtest.runner import build_strategy

    assert list(labels.TEMPLATES) == ["short_straddle", "short_strangle", "iron_fly", "iron_condor", "long_straddle",
                                      "bull_put_spread"]
    for key, t in labels.TEMPLATES.items():
        assert set(t) >= {"label", "family", "describe", "defined_risk", "spec"}
        spec = t["spec"]
        assert "start" not in spec and "end" not in spec
        assert spec["underlying"] == "NIFTY" and spec["capital"] == 250000 and spec["slippage_pct"] == 0.5
        assert spec["costs"] is True and spec["entry"]["time"] == "09:20" and spec["exit"]["time"] == "15:15"
        assert spec["exit"]["hold"] == "intraday"
        assert all(leg["lots"] == 1 and leg["expiry"] == "weekly" for leg in spec["legs"])
        full = {**spec, "start": "2025-01-01", "end": "2025-01-31"}
        _validate_spec(full)          # raises HTTPException on a bad spec
        build_strategy(full)
    by = {k: [(leg["side"], leg["type"], leg["strike"]["by"], leg["strike"]["value"], leg["sl_pct"])
              for leg in t["spec"]["legs"]] for k, t in labels.TEMPLATES.items()}
    assert by["short_straddle"] == [("SELL", "CE", "atm", 0, 25), ("SELL", "PE", "atm", 0, 25)]
    assert by["long_straddle"] == [("BUY", "CE", "atm", 0, None), ("BUY", "PE", "atm", 0, None)]
    assert len(by["iron_condor"]) == 4 and len(by["bull_put_spread"]) == 2


def test_build_refuses_holdout(tmp_ml):
    with pytest.raises(registry.HoldoutLocked):
        labels.build(keys=["short_straddle"], start=date(2025, 12, 1), end=date(2026, 1, 31), log=lambda m: None)
    assert not (tmp_ml / "labels_parts").exists()


def _fake_run(calls):
    from fnolab.backtest.runner import Result

    def run(spec):
        calls.append((spec["start"], spec["end"]))
        days = pd.bdate_range(spec["start"], spec["end"])
        d0 = days[0]
        trades = pd.DataFrame([{
            "id": 1, "group": 1, "tag": "leg1", "side": "SELL", "type": "CE", "expiry": d0, "strike": 20000, "lots": 1,
            "lot_size": 75, "qty": 75, "entry_time": d0 + pd.Timedelta("09:20:00"), "entry_price": 100.0,
            "exit_time": d0 + pd.Timedelta("15:15:00"), "exit_price": 90.0, "exit_reason": "time exit", "points": 10.0,
            "gross_pnl": 750.0, "costs": 50.0, "net_pnl": 700.0, "spot_at_entry": 20000.0, "stale_fills": 0,
            "lot_source": "fallback"}])
        pnl = np.where(days == d0, 700.0, 0.0)
        daily = pd.DataFrame({"date": days, "pnl": pnl, "equity": pnl.cumsum(), "open_positions": 0,
                              "margin": 0.0})
        return Result(spec, trades, daily, {}, {"special session skipped (did not open at 09:15)": 1})
    return run


def test_rebuild_is_idempotent(tmp_ml, monkeypatch):
    calls = []
    monkeypatch.setattr(labels, "run_spec", _fake_run(calls))
    monkeypatch.setattr(quality, "table", lambda name=ml.UNDERLYING: pd.DataFrame(
        {"d": pd.bdate_range("2023-01-01", "2024-12-31"), "ok": True}))
    out = labels.build(keys=["short_straddle"], start=date(2023, 6, 1), end=date(2024, 2, 29), log=lambda m: None)
    assert len(calls) == 2                       # one chunk per calendar year
    assert sorted({c for c in calls}) == [("2023-06-01", "2023-12-31"), ("2024-01-01", "2024-02-29")]
    assert list(out.columns) == labels.COLUMNS and out["traded"].sum() == 2
    t = registry.trials(kind="template")
    assert len(t) == 1 and t["name"].iloc[0] == "short_straddle" and t["start"].iloc[0] == "2023-06-01"
    assert {"sharpe_daily", "days", "net_pnl", "max_drawdown", "trades"} <= set(t["metrics"].iloc[0])

    labels.build(keys=["short_straddle"], start=date(2023, 6, 1), end=date(2024, 2, 29), log=lambda m: None)
    assert len(calls) == 2                       # read from checkpoints, nothing re-run
    labels.build(keys=["short_straddle"], start=date(2023, 6, 1), end=date(2024, 2, 29), log=lambda m: None, force=True)
    assert len(calls) == 4
    assert len(registry.trials(kind="template")) == 1   # same spec, same slice: still one trial

    # a different slice is a different trial; a checkpoint for a part-year is not reused for the whole year
    labels.build(keys=["short_straddle"], start=date(2024, 1, 1), end=date(2024, 12, 31), log=lambda m: None)
    assert calls[-1] == ("2024-01-01", "2024-12-31")
    assert len(registry.trials(kind="template")) == 2
    w = labels.wide()
    assert list(w.columns) == ["short_straddle"] and w["short_straddle"].notna().sum() == 1


@needs_data
def test_short_real_build_matches_run_spec(tmp_ml, monkeypatch):
    from fnolab.backtest.runner import run_spec

    real_q = pd.read_parquet(config.DATA_DIR / "ml" / "day_quality_NIFTY.parquet")
    monkeypatch.setattr(quality, "table", lambda name=ml.UNDERLYING: real_q)
    key, a, b = "iron_condor", date(2025, 1, 1), date(2025, 2, 28)
    out = labels.build(keys=[key], start=a, end=b, log=lambda m: None)
    ref = run_spec({**labels.TEMPLATES[key]["spec"], "start": str(a), "end": str(b)})
    got = out.set_index("d")["pnl"]
    want = ref.daily.set_index("date")["pnl"]
    assert len(got) == len(want) > 30
    assert np.allclose(got.values, want.values, atol=1e-6)
    traded_days = ref.trades["entry_time"].dt.normalize().nunique()
    assert int(out["traded"].sum()) == traded_days
    assert out["costs"].sum() == pytest.approx(ref.trades["costs"].sum())
    assert labels.recost(ref.trades).values == pytest.approx(ref.trades["costs"].values)
    # STT on sold options rose on 2026-04-01, so re-costing 2025 fills at Dec-2026 charges can only cost more
    assert (out["pnl_today_costs"] <= out["pnl"] + 1e-6).all()
    s = labels.summary()
    assert s.loc[key, "traded_days"] == traded_days
    from fnolab.reference import rules

    for r in ref.trades.itertuples():   # Jan 2025: contracts listed before 2024-11-20 keep the old lot of 25
        assert (r.lot_size, r.lot_source) == rules.lot_size("NIFTY", r.expiry.date(), r.entry_time.date())
    assert set(ref.trades["lot_size"]) <= {25, 75}
