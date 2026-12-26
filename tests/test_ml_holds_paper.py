"""Multi-day trades and the paper forward test."""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fnolab import config, ml
from fnolab.ml import holds, paper, registry

needs = pytest.mark.skipif(not (Path(config.DATA_DIR) / "ml" / "holds_results.json").exists(), reason="multi-day trades not built")


def test_specs_are_fixed_and_inside_the_development_slice():
    assert set(holds.SPECS) == {"condor_hold", "put_spread_hold", "overnight_strangle"}
    assert holds.START >= ml.DEV_START and holds.END == ml.DEV_END < ml.HOLDOUT_START
    for s in holds.SPECS.values():
        assert all(leg["strike"]["by"] == "delta" and leg["sl_pct"] is None for leg in s["spec"]["legs"])
    with pytest.raises(registry.HoldoutLocked):
        holds.run_one("condor_hold", date(2025, 12, 1), date(2026, 1, 15))


def test_doubling_costs_charges_slippage_only_on_traded_sides():
    t = pd.DataFrame({"exit_time": pd.to_datetime(["2022-01-05 15:30", "2022-01-06 09:20", "2020-01-01 10:00"]),
                      "exit_reason": ["expiry settlement", "time exit", "time exit"], "entry_price": [100.0, 50.0, 10.0],
                      "exit_price": [0.0, 40.0, 5.0], "qty": [50, 50, 50], "costs": [30.0, 40.0, 99.0]})
    extra = holds._extra_cost(t, date(2021, 1, 1), date(2022, 12, 31))
    assert extra == pytest.approx(70.0 + 0.005 * (100 * 50) + 0.005 * (50 + 40) * 50)


def test_envelope_and_guard():
    rng = np.random.default_rng(0)
    h = rng.normal(100, 1000, 1200)
    e = paper.envelope(h, 250)
    assert e["p5"] < e["p50"] < e["p95"] and abs(e["p50"] - 250 * h.mean()) < 4000
    assert paper.envelope(h, 0)["p5"] is None
    with pytest.raises(ValueError):
        paper._run({}, date(2026, 6, 1), date(2026, 6, 30))          # the locked part of 2026 is never read
    assert paper.PAPER_START > date(2026, 12, 24)


@needs
def test_stored_results_are_consistent():
    r = holds.results()
    t = registry.trials()
    for k, e in r["entries"].items():
        assert len(t[(t["name"] == k) & (t["spec_hash"] == e["spec_hash"])]) == 1          # one trial each
        assert sum(x["pnl"] for x in e["equity"] if x["date"] >= str(holds.HEADLINE_START)) == pytest.approx(e["headline"]["net"])
        assert max(x["date"] for x in e["equity"]) <= str(ml.DEV_END)
        assert e["candidate"] == (e["headline"]["net"] > 0 and e["net_at_double_costs"] > 0 and e["deflated"]["dsr"] >= holds.DSR_BAR)
    n = registry.count()
    holds.build(log=lambda m: None)
    assert registry.count() == n                                                            # re-running logs nothing


def test_paper_leaves_out_sessions_the_quality_mask_rejects(tmp_path, monkeypatch):
    from fnolab.data import minute
    from fnolab.ml import quality

    monkeypatch.setattr(ml, "ML_DIR", tmp_path)
    days = [date(2026, 12, 28), date(2026, 12, 29), date(2026, 12, 30)]
    monkeypatch.setattr(minute, "trading_days", lambda name: [date(2026, 12, 24)] + days)
    monkeypatch.setattr(quality, "table", lambda: pd.DataFrame({"d": pd.to_datetime(days), "ok": [True, False, True]}))
    daily = pd.DataFrame({"date": pd.to_datetime(days), "pnl": [100.0, -5000.0, 300.0]})
    seen = []
    monkeypatch.setattr(paper, "_run", lambda spec, start, end: (seen.append(start) or daily, pd.DataFrame()))
    monkeypatch.setattr(paper, "_history", lambda k: np.random.default_rng(1).normal(50, 500, 600))
    monkeypatch.setattr(paper.pipeline, "realised_series", lambda: pd.Series(dtype=float))
    monkeypatch.setattr(paper.vol_rule, "decisions", lambda rv, vix, side: pd.DataFrame({"take": pd.Series([1.0, 1.0, 0.0], index=pd.to_datetime(days))}))
    from fnolab.ml import features

    monkeypatch.setattr(features, "table", lambda: pd.DataFrame({"d": pd.to_datetime(days), "f_vix": 12.0}))
    r = paper.update(log=lambda m: None)
    assert all(s == paper.PAPER_START for s in seen)
    e = r["entries"]
    assert e["short_strangle"]["sessions"] == 2 and e["short_strangle"]["net"] == 400.0 and e["short_strangle"]["unusable_sessions"] == 1
    assert e["short_strangle_high_vol"]["net"] == 100.0 and e["put_spread_hold"]["sessions"] == 3
    assert paper.PAPER_START > ml.HOLDOUT_END >= ml.HOLDOUT_START
    assert len(paper.ledger_path().read_text().splitlines()) == 3 and paper.update(log=lambda m: None) and len(paper.ledger_path().read_text().splitlines()) == 3
