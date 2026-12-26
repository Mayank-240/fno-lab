"""API contract tests against the real data on disk."""
import json
import time
from datetime import date

import pytest
from fastapi.testclient import TestClient

from fnolab import config
from fnolab.api.app import app
from fnolab.data import minute



@pytest.fixture(autouse=True)
def _isolated_jobs(tmp_path_factory, monkeypatch):
    """Never write test jobs into the real data/jobs: pruning there could evict the user's results."""
    from fnolab.api import jobs

    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path_factory.mktemp("jobs"))


pytestmark = pytest.mark.skipif(not (config.MINUTE_DIR / "NIFTY_SPOT.parquet").exists(), reason="minute cache not built")
c = TestClient(app)


def _spec(**kw):
    spec = c.get("/api/meta").json()["default_spec"]
    spec.update(start="2026-09-01", end="2026-10-21", **kw)
    return spec


def _wait(job_id, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/api/jobs/{job_id}").json()
        if j["status"] != "running":
            return j
        time.sleep(0.5)
    raise AssertionError("job timed out")


def _strict(resp):
    """The body must be strict JSON: no NaN or Infinity tokens."""
    assert resp.status_code == 200, resp.text
    return json.loads(resp.text, parse_constant=lambda t: (_ for _ in ()).throw(AssertionError(f"non-JSON token {t}")))


def test_status_meta_reference():
    s = _strict(c.get("/api/status"))
    assert s["minute"] and s["eod"] and "archive_lag_sessions" in s
    m = _strict(c.get("/api/meta"))
    assert "NIFTY" in m["underlyings"] and m["underlyings"]["NIFTY"]["first"] == "2018-01-01"
    assert any(x["kind"] == "python" for x in m["strategies"])
    r = _strict(c.get("/api/reference"))
    assert r["charges"]["rows"] and "NIFTY" in r["gaps"]


def test_backtest_job_result_csv_save_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    job = c.post("/api/backtests", json={"spec": _spec()}).json()["job_id"]
    assert _wait(job)["status"] == "done"
    r = _strict(c.get(f"/api/results/{job}"))
    assert r["summary"]["trades"] > 20 and len(r["trades"]) == r["summary"]["legs_traded"]
    assert r["daily"][0]["date"] == "2026-09-01" and "T" in r["trades"][0]["entry_time"]
    assert r["trades"][0]["entry_time"].endswith("09:20:00")  # naive IST, not shifted
    assert {x["level"] for x in r["checks"]} <= {"risk", "watch", "good", "info"}
    assert r["breakdowns"]["Weekday"][0]["key"] in ("Monday", "Tuesday")
    assert c.get(f"/api/results/{job}/trades.csv").text.startswith("id,group,tag")
    run_id = c.post(f"/api/results/{job}/save").json()["run_id"]
    runs = _strict(c.get("/api/runs"))
    assert [x["id"] for x in runs] == [run_id]
    assert _strict(c.get(f"/api/results/{run_id}"))["saved"] is True
    cmp = _strict(c.get(f"/api/runs/compare?ids={run_id}"))
    assert cmp[0]["daily"]
    assert c.delete(f"/api/runs/{run_id}").status_code == 200 and c.get("/api/runs").json() == []


def test_python_strategy_and_error_reporting():
    st = _strict(c.get("/api/strategies/level_flip_intraday_100.yaml"))
    assert "Level-flip" in st["doc"]
    spec = {**st["spec"], "start": "2026-10-01", "end": "2026-10-21"}
    job = c.post("/api/backtests", json={"spec": spec}).json()["job_id"]
    assert _wait(job)["status"] == "done"
    bad = {**spec, "params": {"step": "not a number"}}
    j = _wait(c.post("/api/backtests", json={"spec": bad}).json()["job_id"])
    assert j["status"] == "error" and j["error"]


def test_validation_and_path_confinement():
    assert c.post("/api/backtests", json={"spec": _spec(python="../../etc/passwd")}).status_code == 422
    assert c.post("/api/backtests", json={"spec": _spec(python="fnolab/cli.py")}).status_code == 422
    assert c.post("/api/backtests", json={"spec": _spec(legs=[])}).status_code == 422
    assert c.post("/api/backtests", json={"spec": _spec(underlying="NOSUCHINDEX")}).status_code == 422
    assert c.get("/api/strategies/..%2F..%2Fpyproject.toml").status_code == 404
    assert c.get("/api/results/..%2F..").status_code == 404
    assert c.get("/api/jobs/nope").status_code == 404


def test_sweep_job_under_api():
    body = {"spec": _spec(), "grid": {"legs.*.sl_pct": [20, 40], "entry.time": ["09:20", "10:00"]}}
    job = c.post("/api/sweeps", json=body).json()["job_id"]
    assert _wait(job)["status"] == "done"
    s = _strict(c.get(f"/api/sweeps/{job}?metric=net_pnl"))
    assert len(s["rows"]) == 4 and s["keys"] == ["legs.*.sl_pct", "entry.time"]
    assert {r["entry.time"] for r in s["rows"]} == {"09:20", "10:00"}
    assert s["findings"]


def test_stock_endpoints():
    lst = _strict(c.get("/api/stocks"))
    assert any(x["symbol"] == "RELIANCE" and x["fo"] for x in lst)
    s = _strict(c.get("/api/stocks/reliance"))
    assert s["series"][-1]["close"] and s["observations"] and any(a["date"] == "2024-10-28" for a in s["actions"])   # the 1:1 bonus
    assert s["series"][0]["dma200"] is None  # NaN became null
    f = _strict(c.get("/api/stocks/RELIANCE/fo"))
    assert f["summary"]["lot"] == 500 and f["chain"] and f["history"]
    assert c.get("/api/stocks/NOSUCHCO").status_code == 404


def test_portfolio_parse_and_analyse():
    csv = (config.ROOT / "tests" / "sample_portfolio.csv").read_bytes()
    p = _strict(c.post("/api/portfolio/parse", files={"file": ("h.csv", csv, "text/csv")}))
    assert p["mapping"] == {"symbol": "Instrument", "qty": "Qty.", "avg_price": "Avg. cost"}
    holdings = [{"symbol": r["Instrument"], "qty": float(r["Qty."]), "avg_price": float(r["Avg. cost"])} for r in p["rows"]]
    f = _strict(c.get("/api/stocks/RELIANCE/fo"))
    k = f["chain"][len(f["chain"]) // 2]["strike"]
    pos = [{"symbol": "reliance", "expiry": f["chain_info"]["expiry"], "strike": k, "type": "CE", "qty": -500, "avg_price": 20},
           {"symbol": "RELIANCE", "expiry": "2026-12-29", "strike": 1, "type": "PE", "qty": 1, "avg_price": 1}]
    a = _strict(c.post("/api/portfolio/analyse", json={"holdings": holdings, "positions": pos}))
    assert a["equity"]["unmatched"] == ["NOSUCHCO"] and len(a["equity"]["table"]) == 10
    assert len(a["equity"]["corr"]["matrix"]) == len(a["equity"]["corr"]["symbols"])
    assert a["fo"]["payoffs"][0]["shares"] == 120 and len(a["fo"]["missing"]) == 1
    assert c.post("/api/portfolio/parse", files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 422


def test_excel_holdings_with_title_rows(tmp_path):
    import pandas as pd

    rows = [["Equity Holdings Statement", None, None, None], [None] * 4, ["Client ID", "AB1234", None, None], [None] * 4,
            ["Symbol", "ISIN", "Quantity Available", "Average Price"],
            ["RELIANCE", "INE002A01018", 10, 1250.5], ["INFY", "INE009A01021", 5, 1500]]
    f = tmp_path / "holdings.xlsx"
    pd.DataFrame(rows).to_excel(f, header=False, index=False)
    mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    p = _strict(c.post("/api/portfolio/parse", files={"file": (f.name, f.read_bytes(), mime)}))
    assert p["mapping"] == {"symbol": "Symbol", "qty": "Quantity Available", "avg_price": "Average Price"}
    assert [r["Symbol"] for r in p["rows"]] == ["RELIANCE", "INFY"] and p["rows"][0]["Quantity Available"] == "10"


def test_save_strategy_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STRATEGY_DIR", tmp_path)
    spec = _spec(name="My Iron Fly / v2")
    file = c.post("/api/strategies", json={"spec": spec}).json()["file"]
    assert file == "my_iron_fly_v2.yaml" and (tmp_path / file).exists()
    assert any(s["file"] == file for s in c.get("/api/meta").json()["strategies"])
    assert c.get(f"/api/strategies/{file}").json()["spec"]["legs"] == spec["legs"]


def test_result_carries_python_doc():
    st = c.get("/api/strategies/level_flip_intraday_100.yaml").json()
    job = c.post("/api/backtests", json={"spec": {**st["spec"], "start": "2026-10-12", "end": "2026-10-21"}}).json()["job_id"]
    assert _wait(job)["status"] == "done"
    assert "Level-flip" in c.get(f"/api/results/{job}").json()["doc"]


def test_drilldown_notes_portfolio_forward(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "FORWARD_DIR", tmp_path / "forward")
    ids = []
    for sl in (20, 40):
        spec = _spec(name=f"SL {sl}")
        for leg in spec["legs"]:
            leg["sl_pct"] = sl
        job = c.post("/api/backtests", json={"spec": spec}).json()["job_id"]
        assert _wait(job)["status"] == "done"
        ids.append(c.post(f"/api/results/{job}/save").json()["run_id"])
    r = c.get(f"/api/results/{ids[0]}").json()
    assert r["summary"]["peak_margin_estimate"] > 0
    g = r["trades"][0]["group"]
    ch = _strict(c.get(f"/api/results/{ids[0]}/trades/{g}/chart"))
    assert len(ch["legs"]) == 2 and len(ch["series"]) > 300 and len(ch["marks"]) == 4
    assert all(m["t"] in {row["t"] for row in ch["series"]} for m in ch["marks"])  # markers land on plotted bars
    assert c.put(f"/api/runs/{ids[0]}/notes", json={"notes": "tight stop variant\nsecond line"}).status_code == 200
    assert c.get(f"/api/results/{ids[0]}").json()["notes"].startswith("tight stop")
    assert next(x for x in c.get("/api/runs").json() if x["id"] == ids[0])["note"] == "tight stop variant"
    p = _strict(c.get(f"/api/runs/portfolio?ids={','.join(ids)}"))
    assert p["net_pnl"] == pytest.approx(sum(x["net_pnl"] for x in p["parts"])) and p["max_drawdown"] >= p["sum_of_solo_drawdowns"]
    assert len(p["corr"]["matrix"]) == 2 and p["findings"]
    fid = c.post("/api/forward", json={"result_id": ids[0], "started": "2026-10-01"}).json()["id"]
    f = _strict(c.get(f"/api/forward/{fid}"))
    assert f["baseline"]["sessions"] + f["forward"]["sessions"] == r["summary"]["days_in_test"] and f["forward"]["sessions"] > 5
    # "behind" means the archive has sessions after the run's last day (the run ends 2026-10-21)
    archive_ahead = minute.trading_days(_spec()["underlying"])[-1] > date(2026, 10, 21)
    assert f["behind"] is archive_ahead and f["equity"] and f["findings"]
    assert _wait(c.post(f"/api/forward/{fid}/update").json()["job_id"])["status"] == "done"
    assert [x["id"] for x in c.get("/api/forward").json()] == [fid]
    assert c.delete(f"/api/forward/{fid}").status_code == 200


def test_walkforward_and_kept_sweep():
    spec = {**_spec(), "start": "2025-11-03", "end": "2026-10-21"}
    job = c.post("/api/sweeps", json={"spec": spec, "grid": {"legs.*.sl_pct": [20, 40]}}).json()["job_id"]
    assert _wait(job)["status"] == "done"
    w = _strict(c.get(f"/api/sweeps/{job}/walkforward?train=6&test=2"))
    assert len(w["windows"]) >= 2 and w["oos_days"] > 30 and w["findings"]
    first = w["windows"][0]
    assert first["train_to"] < first["test_from"] and first["chosen"]["legs.*.sl_pct"] in (20, 40)
    assert w["equity"][-1]["equity"] == pytest.approx(w["oos_net_pnl"])
    assert c.post(f"/api/sweeps/{job}/keep").status_code == 200
    assert [x["id"] for x in c.get("/api/sweeps").json()] == [job] and c.get(f"/api/sweeps/{job}").json()["kept"] is True
    assert c.get(f"/api/sweeps/{job}/walkforward?train=99").status_code == 422


def test_journal_matches_fills_to_minute_data():
    # Synthetic tradebook built from real bars: sell at the 09:20 open, buy back at the 09:30 open on 2 Jan 2026.
    rows = [{"symbol": "NIFTY2610626200CE", "time": "2026-01-02 09:20:13", "side": "sell", "qty": 65, "price": 72.15},
            {"symbol": "NIFTY2610626200CE", "time": "2026-01-02 09:30:02", "side": "buy", "qty": 65, "price": 90.75},
            {"symbol": "NIFTY26JANFUT", "time": "2026-01-02 10:00:00", "side": "BUY", "qty": 65, "price": 1.0},
            {"symbol": "NOSUCHCO26JAN1400CE", "time": "2026-01-02 10:00:00", "side": "BUY", "qty": 500, "price": 10}]
    j = _strict(c.post("/api/journal/analyse", json={"rows": rows}))
    s = j["summary"]
    assert s["fills"] == 4 and s["recognised"] == 3 and s["unknown_symbols"] == ["NOSUCHCO26JAN1400CE"]
    assert s["matched"] == 2 and s["outside_range"] == 1 and s["round_trips"] == 1
    assert s["gross_pnl"] == pytest.approx((72.15 - 90.75) * 65) and s["costs"] > 40
    f0 = j["fills"][0]
    assert f0["expiry"] == "2026-01-06" and f0["bar_low"] == 72.15 and f0["bar_high"] == 75.55
    assert f0["adverse"] == pytest.approx((72.15 + 75.55) / 2 - 72.15)  # sold below the middle of the bar
    csv = "Trade Report\n\nsymbol,trade_type,quantity,price,order_execution_time\nNIFTY2610626200CE,sell,65,72.15,2026-01-02T09:20:13\n"
    p = _strict(c.post("/api/journal/parse", files={"file": ("tb.csv", csv.encode(), "text/csv")}))
    assert p["mapping"] == {"symbol": "symbol", "time": "order_execution_time", "side": "trade_type", "qty": "quantity", "price": "price"}


def test_forward_test_for_a_daily_bar_strategy(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FORWARD_DIR", tmp_path / "forward")
    spec = {"name": "RELIANCE strangle", "data": "eod", "underlying": "RELIANCE", "start": "2026-03-01", "end": "2026-12-04",
            "capital": 500000, "slippage_pct": 0.5, "costs": True, "entry": {"dte": [15]}, "exit": {"hold": "expiry", "dte": 0},
            "legs": [{"side": "SELL", "type": t, "expiry": "monthly", "strike": {"by": "pct_otm", "value": 5}, "lots": 1, "sl_pct": 100} for t in ("CE", "PE")]}
    job = c.post("/api/eod-backtests", json={"spec": spec}).json()["job_id"]
    assert _wait(job)["status"] == "done"
    fid = c.post("/api/forward", json={"result_id": job, "started": "2026-09-01"}).json()["id"]
    f = _strict(c.get(f"/api/forward/{fid}"))
    assert f["forward"]["sessions"] > 20
    assert _wait(c.post(f"/api/forward/{fid}/update").json()["job_id"])["status"] == "done"
    assert _strict(c.get(f"/api/forward/{fid}"))["behind"] is False   # caught up, whatever date the daily files reach
    assert len(_strict(c.get("/api/forward"))) == 1
