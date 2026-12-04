"""Run specs, persist results, load them back, and sweep parameters."""
from __future__ import annotations

import copy
import importlib.util
import json
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime
from itertools import product
from pathlib import Path

import pandas as pd
import yaml

from fnolab import config
from fnolab.backtest import engine, metrics
from fnolab.backtest.declarative import DEFAULT_SPEC, Declarative


@dataclass
class Result:
    spec: dict
    trades: pd.DataFrame
    daily: pd.DataFrame
    summary: dict
    warnings: dict
    run_id: str | None = None

    def summary_text(self) -> str:
        lines = [f"{self.spec.get('name')}  [{self.spec['underlying']} {self.spec['start']} -> {self.spec['end']}]"]
        for k, v in self.summary.items():
            lines.append(f"  {k:32s} {v:,.2f}" if isinstance(v, float) else f"  {k:32s} {v}")
        for k, v in self.warnings.items():
            lines.append(f"  WARNING {k}: {v}")
        return "\n".join(lines)


def _as_date(x) -> date:
    return x if isinstance(x, date) else date.fromisoformat(str(x))


def build_strategy(spec: dict) -> engine.Strategy:
    if spec.get("python"):
        path = Path(spec["python"])
        path = (path if path.is_absolute() else config.ROOT / path).resolve()
        if config.STRATEGY_DIR.resolve() not in path.parents or path.suffix != ".py":
            raise ValueError("a Python strategy must be a .py file inside the strategies folder")
        mod_spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        return mod.build(spec.get("params") or {})
    return Declarative(spec)


def run_spec(spec: dict, progress=None, save: bool = False) -> Result:
    spec = {**{k: v for k, v in DEFAULT_SPEC.items() if k in ("capital", "slippage_pct", "costs")}, **spec}
    if spec.get("data") == "eod":  # stock F&O: daily bars from the NSE bhavcopy, positional only
        from fnolab.backtest import eod_engine

        out = eod_engine.run(spec, progress=progress)
        res = Result(spec, out["trades"], out["daily"],
                     metrics.summary(out["trades"], out["daily"], float(spec["capital"])), out["warnings"])
        if save:
            save_result(res)
        return res
    out = engine.run(build_strategy(spec), spec["underlying"], _as_date(spec["start"]), _as_date(spec["end"]),
                     slippage_pct=float(spec["slippage_pct"]), costs=bool(spec["costs"]), progress=progress,
                     fill=spec.get("fill"), track_margin=True, capital=float(spec["capital"]))
    res = Result(spec, out["trades"], out["daily"],
                 metrics.summary(out["trades"], out["daily"], float(spec["capital"])), out["warnings"])
    if save:
        save_result(res)
    return res


def run_file(path: str, save: bool = True) -> Result:
    return run_spec(yaml.safe_load(Path(path).read_text()), save=save)


def write_result(res: Result, d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "spec.yaml").write_text(yaml.safe_dump(res.spec, sort_keys=False))
    (d / "summary.json").write_text(json.dumps({"summary": res.summary, "warnings": res.warnings}, indent=1))
    res.trades.to_parquet(d / "trades.parquet", index=False)
    res.daily.to_parquet(d / "daily.parquet", index=False)


def read_result(d: Path, run_id: str | None = None) -> Result:
    meta = json.loads((d / "summary.json").read_text())
    return Result(yaml.safe_load((d / "spec.yaml").read_text()), pd.read_parquet(d / "trades.parquet"),
                  pd.read_parquet(d / "daily.parquet"), meta["summary"], meta["warnings"], run_id)


def save_result(res: Result) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(res.spec.get("name", "run")).lower()).strip("-")[:40]
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{slug}"
    d = config.RUNS_DIR / run_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "spec.yaml").write_text(yaml.safe_dump(res.spec, sort_keys=False))
    (d / "summary.json").write_text(json.dumps({"summary": res.summary, "warnings": res.warnings}, indent=1))
    res.trades.to_parquet(d / "trades.parquet", index=False)
    res.daily.to_parquet(d / "daily.parquet", index=False)
    res.run_id = run_id
    return run_id


def list_runs() -> list[str]:
    if not config.RUNS_DIR.exists():
        return []
    return sorted((p.name for p in config.RUNS_DIR.iterdir() if (p / "summary.json").exists()), reverse=True)


def load_result(run_id: str) -> Result:
    d = config.RUNS_DIR / run_id
    meta = json.loads((d / "summary.json").read_text())
    return Result(yaml.safe_load((d / "spec.yaml").read_text()), pd.read_parquet(d / "trades.parquet"),
                  pd.read_parquet(d / "daily.parquet"), meta["summary"], meta["warnings"], run_id)


# ---------------------------------------------------------------- sweeps


def set_path(spec: dict, path: str, value) -> None:
    """set_path(spec, 'legs.0.sl_pct', 30); a '*' segment applies to every list item."""
    keys = path.split(".")

    def rec(node, ks):
        k = ks[0]
        if k == "*":
            for item in node:
                rec(item, ks[1:])
            return
        k = int(k) if isinstance(node, list) else k
        if len(ks) == 1:
            node[k] = value
        else:
            rec(node[k], ks[1:])

    rec(spec, keys)


def _sweep_one(args):
    spec, combo = args
    res = run_spec(spec)
    daily = res.daily.set_index("date")["pnl"] if len(res.daily) else pd.Series(dtype=float)
    return {**combo, **res.summary}, daily


def _jobs(spec: dict, grid: dict[str, list]) -> list:
    jobs = []
    for values in product(*grid.values()):
        s = copy.deepcopy(spec)
        combo = dict(zip(grid.keys(), values))
        for p, v in combo.items():
            set_path(s, p, v)
        jobs.append((s, combo))
    return jobs


def sweep_in_process(spec: dict, grid: dict[str, list], workers: int = 8, progress=None, with_daily: bool = False):
    """Returns the summary table; with_daily=True also returns daily P&L, one column per combination."""
    jobs = _jobs(spec, grid)
    rows, dailies = [None] * len(jobs), [None] * len(jobs)
    with ProcessPoolExecutor(workers) as ex:
        futures = {ex.submit(_sweep_one, j): k for k, j in enumerate(jobs)}
        for done, fut in enumerate(as_completed(futures), 1):
            k = futures[fut]
            rows[k], dailies[k] = fut.result()
            if progress:
                progress(done / len(jobs))
    df = pd.DataFrame(rows)
    if not with_daily:
        return df
    daily = pd.DataFrame({str(k): d for k, d in enumerate(dailies)}).sort_index().fillna(0.0)
    return df, daily


def sweep(spec: dict, grid: dict[str, list], workers: int = 8) -> pd.DataFrame:
    """Run every combination in grid ({'legs.*.sl_pct': [20, 30], ...}).

    The pool lives in a separate Python process: a process pool started from inside
    Streamlit's script runner dies, because workers re-import the page as __main__.
    """
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        job, out = Path(tmp) / "job.json", Path(tmp) / "out.json"
        job.write_text(json.dumps({"spec": spec, "grid": grid, "workers": workers}, default=str))
        proc = subprocess.run([sys.executable, "-m", "fnolab.backtest.runner", str(job), str(out)],
                              capture_output=True, text=True, cwd=config.ROOT)
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(f"sweep failed:\n{proc.stderr[-2000:]}")
        return pd.read_json(out, orient="records")


if __name__ == "__main__":
    import sys

    _job = json.loads(Path(sys.argv[1]).read_text())
    sweep_in_process(_job["spec"], _job["grid"], _job["workers"]).to_json(sys.argv[2], orient="records")
