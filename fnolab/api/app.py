"""HTTP API over the fnolab package, plus the built web app. Local use only."""
from __future__ import annotations

import io
import json
import re
import shutil
from datetime import date
from pathlib import Path

import pandas as pd
import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from fnolab import config
from fnolab.analysis import prices, stock
from fnolab.api import auth, jobs
from fnolab.api.serial import clean, findings, records
from fnolab import journal
from fnolab.backtest import checks, metrics, research, robust, runner
from fnolab.backtest.declarative import DEFAULT_SPEC, INDICATORS, WEEKDAYS
from fnolab.data import minute, status
from fnolab.portfolio import review
from fnolab.reference import rules

app = FastAPI(title="FnO Lab", docs_url="/api/docs", openapi_url="/api/openapi.json")
app.middleware("http")(auth.middleware)


@app.get("/api/session")
def session():
    return {"login_required": auth.enabled()}
WEB_DIST = config.ROOT / "web" / "dist"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\- .]{0,80}\.yaml$")


def _404(what: str):
    raise HTTPException(404, f"{what} not found")


# ---------------------------------------------------------------- overview


@app.get("/api/status")
def get_status():
    last, lag = status.archive_lag_sessions()
    return clean({
        "minute": status.minute_coverage(), "eod": status.eod_coverage(),
        "archive_last_day": last, "archive_lag_sessions": lag,
        "archive_dir": str(config.ARCHIVE_DIR), "data_dir": str(config.DATA_DIR),
        "have_eod": prices.have_eod(), "have_fo": stock.have_fo(),
        "saved_runs": len(runner.list_runs()),
    })


@app.get("/api/meta")
def get_meta():
    under = {}
    for name, info in config.UNDERLYINGS.items():
        try:
            days = minute.trading_days(name)
        except Exception:
            days = []
        if days:
            under[name] = {**info, "first": days[0], "last": days[-1], "sessions": len(days)}
    return clean({"underlyings": under, "default_spec": DEFAULT_SPEC, "weekdays": WEEKDAYS[:5], "indicators": INDICATORS,
                  "strategies": _strategy_list()})


@app.get("/api/reference")
def get_reference():
    return clean({
        "charges": rules.charges_table(),
        "lots_yaml": (config.REFERENCE_DIR / "lots.yaml").read_text(),
        "gaps": {name: status.minute_gaps(name) for name in config.UNDERLYINGS},
    })


# ---------------------------------------------------------------- strategies


def _strategy_list() -> list[dict]:
    out = []
    for p in sorted(config.STRATEGY_DIR.glob("*.yaml")):
        try:
            spec = yaml.safe_load(p.read_text()) or {}
        except yaml.YAMLError:
            continue
        out.append({"file": p.name, "name": spec.get("name", p.stem), "underlying": spec.get("underlying"),
                    "kind": "python" if spec.get("python") else "builder"})
    return out


def _python_doc(spec: dict) -> str | None:
    if not spec.get("python"):
        return None
    p = (config.ROOT / spec["python"]).resolve()
    if config.STRATEGY_DIR.resolve() not in p.parents or not p.exists():
        return None
    parts = p.read_text().split('"""')
    return parts[1].strip() if len(parts) > 2 else None


@app.get("/api/strategies/{file}")
def get_strategy(file: str):
    if not NAME_RE.match(file) or not (config.STRATEGY_DIR / file).exists():
        _404("strategy")
    spec = yaml.safe_load((config.STRATEGY_DIR / file).read_text())
    return clean({"file": file, "spec": spec, "doc": _python_doc(spec)})


class SpecBody(BaseModel):
    spec: dict


@app.post("/api/strategies")
def save_strategy(body: SpecBody):
    name = str(body.spec.get("name") or "strategy")
    file = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60] + ".yaml"
    (config.STRATEGY_DIR / file).write_text(yaml.safe_dump(body.spec, sort_keys=False))
    return {"file": file}


# ---------------------------------------------------------------- backtests and results


def _validate_spec(spec: dict) -> None:
    if spec.get("data") == "eod":  # daily-bar engine: any NSE symbol with futures and options
        from fnolab.backtest import eod_engine

        if str(spec.get("underlying", "")).upper() not in {u["symbol"] for u in eod_engine.underlyings()}:
            raise HTTPException(422, "No NSE F&O data for that symbol.")
        if not spec.get("legs"):
            raise HTTPException(422, "Add at least one leg.")
        return
    if spec.get("underlying") not in config.UNDERLYINGS:
        raise HTTPException(422, "Unknown underlying.")
    try:
        a, b = date.fromisoformat(str(spec["start"])), date.fromisoformat(str(spec["end"]))
    except (KeyError, ValueError):
        raise HTTPException(422, "Start and end must be dates.")
    if a > b:
        raise HTTPException(422, "Start date is after end date.")
    if spec.get("python"):
        p = (config.ROOT / str(spec["python"])).resolve()
        if config.STRATEGY_DIR.resolve() not in p.parents or p.suffix != ".py" or not p.exists():
            raise HTTPException(422, "The Python strategy must be a .py file inside the strategies folder.")
    elif not spec.get("legs"):
        raise HTTPException(422, "Add at least one leg.")


@app.post("/api/backtests")
def start_backtest(body: SpecBody):
    _validate_spec(body.spec)
    return {"job_id": jobs.start("backtest", {"spec": body.spec})}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return jobs.status(job_id) or _404("job")


def _result_dir(result_id: str) -> tuple[Path, bool]:
    """A result id is either a finished job or a saved run. Returns (dir, is_saved)."""
    if not jobs.ID_RE.match(result_id):
        _404("result")
    saved = config.RUNS_DIR / result_id
    if (saved / "summary.json").exists():
        return saved, True
    d = jobs.job_path(result_id)
    if d is None or not (d / "summary.json").exists():
        _404("result")
    return d, False


def result_payload(res: runner.Result, result_id: str, saved: bool, notes: str = "") -> dict:
    d, t = res.daily, res.trades
    keep = ["date", "pnl", "equity", "drawdown"] + [c for c in ("margin", "net_delta", "net_vega") if c in d.columns]
    daily = d.assign(drawdown=metrics.drawdown(d["equity"]))[keep] if len(d) else d
    monthly = (d.set_index("date")["pnl"].resample("MS").sum().rename("pnl").reset_index()
               .assign(month=lambda x: x["date"].dt.strftime("%Y-%m"))[["month", "pnl"]]) if len(d) else pd.DataFrame()
    bd = {k: v.reset_index().rename(columns={v.index.name or "index": "key"}) for k, v in metrics.breakdowns(t).items()}
    sd = checks.split_date(d)
    rob, rob_findings = robust.result_findings(d, float(res.spec.get("capital") or 0))
    return clean({
        "id": result_id, "saved": saved, "spec": res.spec, "doc": _python_doc(res.spec), "notes": notes, "summary": res.summary, "warnings": res.warnings,
        "checks": sorted(checks.trust_checks(res.summary, t, d, res.warnings) + rob_findings, key=lambda x: checks.ORDER[x["level"]]),
        "robust": rob, "split_date": sd,
        "daily": daily, "monthly": monthly, "breakdowns": bd,
        "trades": t.drop(columns=["id"], errors="ignore"),
    })


@app.get("/api/results/{result_id}")
def get_result(result_id: str):
    d, saved = _result_dir(result_id)
    notes = (d / "notes.txt").read_text() if (d / "notes.txt").exists() else ""
    return result_payload(runner.read_result(d, result_id), result_id, saved, notes)


@app.get("/api/results/{result_id}/trades/{group}/chart")
def get_trade_chart(result_id: str, group: int):
    d, _ = _result_dir(result_id)
    spec = yaml.safe_load((d / "spec.yaml").read_text())
    out = research.trade_chart(spec["underlying"], pd.read_parquet(d / "trades.parquet"), group)
    return clean(out) if out else _404("trade")


class NotesBody(BaseModel):
    notes: str


@app.put("/api/runs/{run_id}/notes")
def put_notes(run_id: str, body: NotesBody):
    if not jobs.ID_RE.match(run_id) or not (config.RUNS_DIR / run_id / "summary.json").exists():
        _404("run")
    (config.RUNS_DIR / run_id / "notes.txt").write_text(body.notes[:20000])
    return {"saved": True}


@app.get("/api/results/{result_id}/trades.csv")
def get_trades_csv(result_id: str):
    d, _ = _result_dir(result_id)
    csv = pd.read_parquet(d / "trades.parquet").to_csv(index=False)
    return PlainTextResponse(csv, media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="trades-{result_id}.csv"'})


@app.post("/api/results/{result_id}/save")
def save_run(result_id: str):
    d, saved = _result_dir(result_id)
    if saved:
        return {"run_id": result_id}
    run_id = runner.save_result(runner.read_result(d))
    return {"run_id": run_id}


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: str):
    if not jobs.ID_RE.match(run_id) or not (config.RUNS_DIR / run_id / "summary.json").exists():
        _404("run")
    shutil.rmtree(config.RUNS_DIR / run_id)
    return {"deleted": run_id}


@app.get("/api/runs")
def get_runs():
    out = []
    for run_id in runner.list_runs():
        d = config.RUNS_DIR / run_id
        try:
            spec = yaml.safe_load((d / "spec.yaml").read_text())
            s = json.loads((d / "summary.json").read_text())["summary"]
        except Exception:
            continue
        note = (d / "notes.txt").read_text().strip().splitlines()[0][:120] if (d / "notes.txt").exists() and (d / "notes.txt").read_text().strip() else ""
        out.append({"id": run_id, "name": spec.get("name"), "underlying": spec.get("underlying"), "start": spec.get("start"), "note": note,
                    "end": spec.get("end"), "slippage_pct": spec.get("slippage_pct"),
                    **{k: s.get(k) for k in ("net_pnl", "max_drawdown", "trades", "win_rate_pct", "profit_factor",
                                             "annual_return_pct_of_capital", "sharpe_daily")}})
    return clean(out)


@app.get("/api/runs/compare")
def compare_runs(ids: str):
    out = []
    for run_id in ids.split(",")[:4]:
        d, _ = _result_dir(run_id)
        daily = pd.read_parquet(d / "daily.parquet")
        spec = yaml.safe_load((d / "spec.yaml").read_text())
        out.append({"id": run_id, "name": spec.get("name"), "daily": daily[["date", "equity"]]})
    return clean(out)


@app.get("/api/runs/portfolio")
def runs_portfolio(ids: str):
    runs = []
    for run_id in ids.split(",")[:6]:
        d, _ = _result_dir(run_id)
        spec = yaml.safe_load((d / "spec.yaml").read_text())
        name = spec.get("name") or run_id
        if any(r["name"] == name for r in runs):
            name = f"{name} ({run_id[-6:]})"
        runs.append({"name": name, "daily": pd.read_parquet(d / "daily.parquet")})
    if len(runs) < 2:
        raise HTTPException(422, "Pick at least two runs.")
    return clean(research.combine(runs))


# ---------------------------------------------------------------- forward tests


class ForwardBody(BaseModel):
    result_id: str
    started: str | None = None


def _forward_dir(fid: str) -> Path:
    if not jobs.ID_RE.match(fid) or not (config.FORWARD_DIR / fid / "forward.json").exists():
        _404("forward test")
    return config.FORWARD_DIR / fid


def _latest_day(spec: dict) -> date:
    """Last session with data for this strategy: the minute archive, or the daily F&O file for daily-bar specs."""
    if spec.get("data") == "eod":
        from fnolab.backtest import eod_engine

        hit = next((u for u in eod_engine.underlyings() if u["symbol"] == str(spec.get("underlying", "")).upper()), None)
        if hit is None:
            raise HTTPException(409, "No daily F&O data for that symbol.")
        return hit["last"]
    return minute.trading_days(spec["underlying"])[-1]


def _forward_payload(fid: str, full: bool = False) -> dict:
    d = config.FORWARD_DIR / fid
    meta = json.loads((d / "forward.json").read_text())
    res = runner.read_result(d)
    split = research.forward_split(res.daily, res.trades, date.fromisoformat(meta["started"]))
    last = res.daily["date"].iloc[-1] if len(res.daily) else None
    latest = _latest_day(res.spec)
    out = {"id": fid, "name": res.spec.get("name"), "underlying": res.spec.get("underlying"), "started": meta["started"],
           "data_through": last, "behind": bool(last is not None and last.date() < latest), "job_id": meta.get("job_id"),
           "baseline": split["baseline"], "forward": split["forward"], "findings": split["findings"]}
    if full:
        out.update(equity=split["equity"], spec=res.spec)
    return out


@app.post("/api/forward")
def create_forward(body: ForwardBody):
    src, _ = _result_dir(body.result_id)
    res = runner.read_result(src)
    started = body.started or str((res.daily["date"].iloc[-1] + pd.Timedelta(days=1)).date())
    try:
        date.fromisoformat(started)
    except ValueError:
        raise HTTPException(422, "Start date must be YYYY-MM-DD.")
    fid = f"{pd.Timestamp.now():%Y%m%d-%H%M%S}-{re.sub(r'[^a-z0-9]+', '-', str(res.spec.get('name', 'fwd')).lower()).strip('-')[:40]}"
    d = config.FORWARD_DIR / fid
    runner.write_result(res, d)
    (d / "forward.json").write_text(json.dumps({"started": started, "source": body.result_id}))
    return {"id": fid}


@app.get("/api/forward")
def list_forward():
    if not config.FORWARD_DIR.exists():
        return []
    ids = sorted((p.name for p in config.FORWARD_DIR.iterdir() if (p / "forward.json").exists()), reverse=True)
    return clean([_forward_payload(i) for i in ids])


@app.get("/api/forward/{fid}")
def get_forward(fid: str):
    _forward_dir(fid)
    return clean(_forward_payload(fid, full=True))


@app.post("/api/forward/{fid}/update")
def update_forward(fid: str):
    """Re-run the strategy through the latest session in the archive."""
    d = _forward_dir(fid)
    spec = yaml.safe_load((d / "spec.yaml").read_text())
    spec["end"] = str(_latest_day(spec))
    job_id = jobs.start("backtest", {"spec": spec, "out_dir": str(d)})
    meta = json.loads((d / "forward.json").read_text())
    (d / "forward.json").write_text(json.dumps({**meta, "job_id": job_id}))
    return {"job_id": job_id}


@app.delete("/api/forward/{fid}")
def delete_forward(fid: str):
    shutil.rmtree(_forward_dir(fid))
    return {"deleted": fid}


# ---------------------------------------------------------------- trade journal


@app.post("/api/journal/parse")
async def parse_tradebook(file: UploadFile = File(...)):
    name = file.filename or "tradebook.csv"
    if not name.lower().endswith((".csv", ".xlsx")):
        raise HTTPException(422, "Upload a .csv or .xlsx file.")
    data = await file.read()
    if len(data) > 20_000_000:
        raise HTTPException(422, "That file is larger than 20 MB.")
    try:
        raw = review.read_holdings_file(io.BytesIO(data), name)
    except Exception as e:
        raise HTTPException(422, f"Could not read that file: {e}")
    return clean({"columns": list(raw.columns), "mapping": journal.guess_columns(raw), "rows": raw.head(20000)})


class JournalBody(BaseModel):
    rows: list[dict]
    slippage_pct: float = 0.5


@app.post("/api/journal/analyse")
def analyse_journal(body: JournalBody):
    df = pd.DataFrame(body.rows)
    if not {"symbol", "time", "side", "qty", "price"} <= set(df.columns):
        raise HTTPException(422, "Rows need symbol, time, side, qty and price.")
    return clean(journal.analyse(df, body.slippage_pct))


# ---------------------------------------------------------------- sweeps

SWEEP_METRICS = {"net_pnl": "Net P&L (₹)", "return_over_max_drawdown": "Yearly P&L / max drawdown",
                 "max_drawdown": "Max drawdown (₹)", "win_rate_pct": "Win rate %", "profit_factor": "Profit factor",
                 "sharpe_daily": "Sharpe (daily)"}


class SweepBody(BaseModel):
    spec: dict
    grid: dict[str, list]


@app.post("/api/sweeps")
def start_sweep(body: SweepBody):
    _validate_spec(body.spec)
    if not 1 <= len(body.grid) <= 2 or any(not v for v in body.grid.values()):
        raise HTTPException(422, "Give one or two parameters, each with at least one value.")
    n = 1
    for v in body.grid.values():
        n *= len(v)
    if n > 400:
        raise HTTPException(422, f"{n} combinations is too many; keep it to 400 or fewer.")
    return {"job_id": jobs.start("sweep", {"spec": body.spec, "grid": body.grid})}


@app.get("/api/sweeps")
def list_kept_sweeps():
    out = []
    if jobs.jobs_dir().exists():
        for d in sorted(jobs.jobs_dir().iterdir(), reverse=True):
            if (d / "keep").exists() and (d / "sweep.json").exists():
                job = json.loads((d / "job.json").read_text())
                out.append({"id": d.name, "name": job["spec"].get("name"), "underlying": job["spec"].get("underlying"),
                            "start": job["spec"].get("start"), "end": job["spec"].get("end"), "grid": job["grid"]})
    return clean(out)


@app.post("/api/sweeps/{job_id}/keep")
def keep_sweep(job_id: str, keep: bool = True):
    d = jobs.job_path(job_id)
    if d is None or not (d / "sweep.json").exists():
        _404("sweep")
    (d / "keep").touch() if keep else (d / "keep").unlink(missing_ok=True)
    return {"kept": keep}


@app.get("/api/sweeps/{job_id}/walkforward")
def get_walkforward(job_id: str, train: int = 12, test: int = 3, metric: str = "net_pnl"):
    d = jobs.job_path(job_id)
    if d is None or not (d / "sweep_daily.parquet").exists():
        _404("sweep")
    if not (1 <= train <= 60 and 1 <= test <= 24) or metric not in ("net_pnl", "pnl_over_drawdown", "sharpe"):
        raise HTTPException(422, "Training 1-60 months, test 1-24 months, and a known measure.")
    job = json.loads((d / "job.json").read_text())
    rows = json.loads((d / "sweep.json").read_text())
    keys = list(job["grid"])
    daily = pd.read_parquet(d / "sweep_daily.parquet").set_index("date")
    combos = {str(i): {k: r[k] for k in keys} for i, r in enumerate(rows)}
    return clean({"keys": keys, "train": train, "test": test, "metric": metric, **research.walk_forward(daily, combos, train, test, metric)})


@app.get("/api/sweeps/{job_id}")
def get_sweep(job_id: str, metric: str = "net_pnl"):
    d = jobs.job_path(job_id)
    if d is None or not (d / "sweep.json").exists():
        _404("sweep")
    if metric not in SWEEP_METRICS:
        raise HTTPException(422, "Unknown measure.")
    job = json.loads((d / "job.json").read_text())
    df = pd.DataFrame(json.loads((d / "sweep.json").read_text()))
    keys = list(job["grid"])
    return clean({"id": job_id, "spec": job["spec"], "grid": job["grid"], "keys": keys, "metric": metric, "kept": (d / "keep").exists(),
                  "metrics": SWEEP_METRICS, "rows": df, "findings": checks.sweep_findings(df, keys, metric) + _sweep_robust(d, df)})


def _sweep_robust(d: Path, df: pd.DataFrame) -> list[dict]:
    if not (d / "sweep_daily.parquet").exists() or "sharpe_daily" not in df.columns:
        return []
    daily = pd.read_parquet(d / "sweep_daily.parquet").set_index("date")
    best = str(int(df["sharpe_daily"].fillna(-1e9).to_numpy().argmax()))
    return robust.sweep_robustness(daily, best) if best in daily.columns else []


# ---------------------------------------------------------------- stocks


def _need_eod():
    if not prices.have_eod():
        raise HTTPException(409, "No NSE daily data yet. Run `uv run fnolab eod` in the project folder.")


@app.get("/api/stocks")
def list_stocks():
    _need_eod()
    sec = prices.sectors().set_index("symbol")
    fo = stock.fo_symbols()
    return [{"symbol": s, "company": sec["company"].get(s), "sector": sec["sector"].get(s), "fo": s in fo}
            for s in prices.symbols()]


@app.get("/api/stocks/{symbol}")
def get_stock(symbol: str):
    _need_eod()
    symbol = symbol.upper()
    s = stock.snapshot(symbol)
    if not s:
        _404("stock")
    h = prices.history(symbol)
    bench = prices.index_history("Nifty 50").set_index("d")["c"]
    series = pd.DataFrame({
        "d": h["d"], "close": h["adj_c"], "dma50": h["adj_c"].rolling(50).mean(), "dma200": h["adj_c"].rolling(200).mean(),
        "bench": h["d"].map(bench), "volume": h["volume"],
    })
    acts = h.loc[h["action_factor"] != 1, ["d", "action_factor", "action_source", "action_note"]].rename(
        columns={"d": "date", "action_factor": "factor", "action_source": "source", "action_note": "note"})
    divs = h.loc[h["dividend"] > 0, ["d", "dividend"]].rename(columns={"d": "date"})
    tr = h.set_index("d")["adj_tr"]
    s = {**s, "observations": findings(s["observations"]), "has_fo": symbol in stock.fo_symbols(),
         "actions": acts, "dividends": divs.iloc[-12:], "total_returns": stock.trailing_returns(tr),
         "actions_coverage": prices.actions_coverage(),
         "suspicious": s["suspicious"].rename(columns={"d": "date"}), "series": series}
    return clean(s)


@app.get("/api/stocks/{symbol}/fo")
def get_stock_fo(symbol: str):
    symbol = symbol.upper()
    if not stock.have_fo() or symbol not in stock.fo_symbols():
        _404("F&O data for this stock")
    f = stock.fo_history(symbol)
    chain, info = stock.option_chain(symbol)
    near = chain[(chain["Strike"] > info["spot"] * 0.85) & (chain["Strike"] < info["spot"] * 1.15)]
    near = near.rename(columns={"Call OI": "call_oi", "Call volume": "call_volume", "Call IV %": "call_iv",
                                "Call price": "call_price", "Strike": "strike", "Put price": "put_price",
                                "Put IV %": "put_iv", "Put volume": "put_volume", "Put OI": "put_oi"})
    return clean({"summary": stock.fo_summary(f), "history": f[["d", "atm_iv", "fut_oi", "fut_px", "pcr"]].iloc[-252:],
                  "chain": near, "chain_info": info})


# ---------------------------------------------------------------- portfolio


@app.post("/api/portfolio/parse")
async def parse_holdings(file: UploadFile = File(...)):
    name = file.filename or "holdings.csv"
    if not name.lower().endswith((".csv", ".xlsx")):
        raise HTTPException(422, "Upload a .csv or .xlsx file.")
    data = await file.read()
    if len(data) > 5_000_000:
        raise HTTPException(422, "That file is larger than 5 MB.")
    try:
        raw = review.read_holdings_file(io.BytesIO(data), name)
    except Exception as e:
        raise HTTPException(422, f"Could not read that file: {e}")
    return clean({"columns": list(raw.columns), "mapping": review.guess_columns(raw), "rows": raw.head(500)})


class Holding(BaseModel):
    symbol: str
    qty: float
    avg_price: float | None = None


class Position(BaseModel):
    symbol: str
    expiry: str
    strike: float = 0
    type: str
    qty: float
    avg_price: float = 0


class PortfolioBody(BaseModel):
    holdings: list[Holding] = []
    positions: list[Position] = []


def _exchange_margin(t: pd.DataFrame) -> dict | None:
    """Exchange SPAN for the entered positions from the latest NSE Clearing file, plus exposure margin."""
    from fnolab.data import span
    from fnolab.reference import margin as margin_model

    if t.empty:
        return None
    legs = [{"symbol": r.symbol, "expiry": r.expiry, "strike": r.strike, "cp": r.type, "qty": r.qty} for r in t.itertuples()]
    ex = span.exchange_span(legs)
    if ex is None:
        return None
    idx = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}
    p = margin_model.params()
    exposure = sum(abs(r.qty) * r.spot * p["index" if r.symbol in idx else "stock"]["exposure_pct"] / 100
                   for r in t.itertuples() if r.qty < 0 or r.type == "FUT")
    return {**ex, "exposure": float(exposure), "total": ex["span"] + float(exposure), "own_funds_total": ex["own_funds"] + float(exposure)}


@app.post("/api/portfolio/analyse")
def analyse_portfolio(body: PortfolioBody):
    _need_eod()
    out: dict = {"rules": review.RULES}
    shares = {}
    if body.holdings:
        raw = pd.DataFrame([h.model_dump() for h in body.holdings])
        hold = review.normalise(raw, {"symbol": "symbol", "qty": "qty", "avg_price": "avg_price"})
        shares = dict(zip(hold["symbol"], hold["qty"]))
        r = review.analyse(hold)
        t = r["table"]
        out["equity"] = {"findings": findings(r["findings"]), "unmatched": r["unmatched"], "table": t} if t.empty else {
            **{k: r[k] for k in ("unmatched", "total_value", "total_cost", "beta", "vol_1y", "bench_vol_1y", "ret_1y",
                                 "bench_ret_1y", "max_drawdown", "bench_max_drawdown", "effective_n", "as_of")},
            "findings": findings(r["findings"]), "table": t,
            "sectors": [{"sector": k, "weight": v} for k, v in r["sector"].items()],
            "curve": (r["curve"] * 100).reset_index().set_axis(["d", "portfolio", "bench"], axis=1),
            "corr": {"symbols": list(r["corr"].columns), "matrix": r["corr"].values},
        }
    if body.positions:
        if not stock.have_fo():
            raise HTTPException(409, "Daily F&O data is not downloaded.")
        pos = pd.DataFrame([p.model_dump() for p in body.positions])
        pos["symbol"] = pos["symbol"].str.upper().str.strip()
        pos["type"] = pos["type"].str.upper()
        try:
            pos["expiry"] = pd.to_datetime(pos["expiry"])
        except Exception:
            raise HTTPException(422, "Expiry must be a date (YYYY-MM-DD).")
        fo = review.fo_positions(pos, shares)
        t = fo["table"]
        out["fo"] = {
            "as_of": fo["as_of"], "missing": fo["missing"], "table": t, "margin": _exchange_margin(t),
            "totals": {k: float(t[k].sum()) for k in ("pnl", "theta", "vega")} if len(t) else None,
            "payoffs": [{"symbol": sym, "delta": float(t[t["symbol"] == sym]["delta"].sum()), "spot": p["spot"],
                         "shares": p["shares"], "mixed_expiries": p["mixed_expiries"],
                         "points": [{"x": x, "fo": a, "all": b} for x, a, b in zip(p["x"], p["fo"], p["with_shares"])]}
                        for sym, p in fo["payoffs"].items()],
        }
    return clean(out)


# ---------------------------------------------------------------- feature routers
# Each module exposes `router` (an APIRouter with full /api/... paths). Missing modules are skipped.
for _name in ("routes_data", "routes_research", "routes_portfolio", "routes_stats", "routes_market", "routes_signals", "routes_sparks", "routes_tiles", "routes_ml"):
    try:
        _mod = __import__(f"fnolab.api.{_name}", fromlist=["router"])
    except ModuleNotFoundError as _e:
        if _e.name != f"fnolab.api.{_name}":
            raise
        continue
    app.include_router(_mod.router)

# ---------------------------------------------------------------- web app

if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            _404("endpoint")
        f = (WEB_DIST / path).resolve()
        if path and WEB_DIST.resolve() in f.parents and f.is_file():
            return FileResponse(f)
        return FileResponse(WEB_DIST / "index.html")
