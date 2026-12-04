"""End-of-day book Greeks: recorded by the engine, combined across runs, checked against limits."""
import numpy as np
import pandas as pd
import pytest
import yaml

from fnolab import config
from fnolab.backtest import research
from fnolab.backtest.runner import run_spec

needs_data = pytest.mark.skipif(not (config.MINUTE_DIR / "NIFTY_SPOT.parquet").exists(), reason="minute cache not built")


def _straddle(start, end, **kw):
    spec = yaml.safe_load((config.STRATEGY_DIR / "short_straddle_0920.yaml").read_text())
    spec.update(start=start, end=end, **kw)
    return spec


@needs_data
def test_intraday_book_is_flat_at_every_close():
    d = run_spec(_straddle("2026-09-01", "2026-09-15")).daily
    assert {"net_delta", "net_vega"} <= set(d.columns)
    assert (d["net_delta"] == 0).all() and (d["net_vega"] == 0).all()


@needs_data
def test_overnight_short_straddle_has_short_vega_and_small_delta():
    spec = _straddle("2026-09-01", "2026-09-30")
    spec["exit"] = {"hold": "roll", "time": "15:00", "dte": 0}
    for leg in spec["legs"]:
        leg["sl_pct"] = None
    r = run_spec(spec)
    d = r.daily[r.daily["open_positions"] > 0]
    lot = int(r.trades["lot_size"].iloc[0])
    assert len(d) > 10
    assert (d["net_vega"] < 0).all()                         # short options: short vega every night
    assert (d["net_delta"].abs() <= 2 * lot).all()           # two legs of one lot can never exceed 2 lots of delta
    assert d["net_delta"].abs().median() < 0.8 * lot         # and a straddle is usually far from that


@needs_data
def test_long_future_delta_is_the_lot():
    spec = _straddle("2026-09-01", "2026-09-10")
    spec["legs"] = [{"side": "BUY", "type": "FUT", "expiry": "monthly", "strike": {"by": "atm", "value": 0}, "lots": 1, "sl_pct": None}]
    spec["exit"] = {"hold": "expiry", "time": "15:15", "dte": 0}
    r = run_spec(spec)
    d = r.daily[r.daily["open_positions"] > 0]
    assert len(d) and (d["net_delta"] == r.trades["qty"].iloc[0]).all() and (d["net_vega"] == 0).all()


def _run(name, delta, vega):
    dates = pd.date_range("2026-01-01", periods=len(delta), freq="B")
    return {"name": name, "daily": pd.DataFrame({"date": dates, "pnl": 0.0, "net_delta": delta, "net_vega": vega})}


def test_book_sums_runs_and_counts_breaches():
    a, b = _run("A", [10, -40, 0, 30], [-100, -200, 0, -50]), _run("B", [5, -30, 0, -60], [-50, -400, 0, 20])
    g = research.book_greeks([a, b], max_abs_delta=50, max_abs_vega=500)
    assert list(g["series"]["net_delta"]) == [15, -70, 0, -30] and list(g["series"]["net_vega"]) == [-150, -600, 0, -30]
    assert g["peak_abs_delta"] == 70 and g["delta_breach_days"] == 1 and g["vega_breach_days"] == 1
    assert g["delta_worst_breach"]["value"] == -70 and g["days_with_overnight_risk"] == 3
    assert any(f["level"] in ("watch", "risk") for f in g["findings"])
    ok = research.book_greeks([a, b], max_abs_delta=100)
    assert ok["delta_breach_days"] == 0 and "vega_breach_days" not in ok and ok["findings"][0]["level"] == "good"


def test_old_runs_without_greeks_still_combine():
    old = {"name": "Old", "daily": pd.DataFrame({"date": pd.date_range("2026-01-01", periods=4, freq="B"), "pnl": [1.0, -2, 3, 1], "margin": 0.0})}
    g = research.book_greeks([old])
    assert g["available"] is False and "before this feature" in g["findings"][0]["headline"]
    mixed = research.book_greeks([old, _run("New", [1, 2, 3, 4], [0, 0, 0, 0])])
    assert mixed["available"] and mixed["missing"] == ["Old"]
    c = research.combine([old, {**_run("New", [1, 2, 3, 4], [0, 0, 0, 0]), "daily": _run("New", [1, 2, 3, 4], [0, 0, 0, 0])["daily"].assign(pnl=[1.0, 1, -1, 2])}])
    assert c["greeks"]["missing"] == ["Old"] and c["net_pnl"] == pytest.approx(6.0)


@needs_data
def test_greeks_and_cpcv_endpoints(tmp_path, monkeypatch):
    import time

    from fastapi.testclient import TestClient

    from fnolab.api import jobs
    from fnolab.api.app import app

    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path / "jobs")
    c = TestClient(app)

    def wait(job):
        for _ in range(600):
            j = c.get(f"/api/jobs/{job}").json()
            if j["status"] != "running":
                return j
            time.sleep(0.5)
        raise AssertionError("timeout")

    spec = _straddle("2026-09-01", "2026-09-30")
    spec["exit"] = {"hold": "roll", "time": "15:00", "dte": 0}
    job = c.post("/api/backtests", json={"spec": spec}).json()["job_id"]
    assert wait(job)["status"] == "done"
    run_id = c.post(f"/api/results/{job}/save").json()["run_id"]
    g = c.get(f"/api/runs/greeks?ids={run_id}&max_delta=1&max_vega=1").json()
    assert g["available"] and len(g["series"]) > 10 and g["vega_breach_days"] > 0 and g["findings"]
    assert c.get(f"/api/runs/greeks?ids={run_id}&max_delta=-1").status_code == 422
    sweep = c.post("/api/sweeps", json={"spec": _straddle("2025-11-03", "2026-10-21"), "grid": {"legs.*.sl_pct": [20, 30, 40]}}).json()["job_id"]
    assert wait(sweep)["status"] == "done"
    cv = c.get(f"/api/sweeps/{sweep}/cpcv?groups=8").json()
    assert cv["result"]["splits"] == 28 and len(cv["settings"]) == 3 and "legs.*.sl_pct=20" in cv["settings"][0] and cv["findings"]
    assert c.get(f"/api/sweeps/{sweep}/cpcv?groups=99").status_code == 422 and c.get("/api/sweeps/nope/cpcv").status_code == 404
