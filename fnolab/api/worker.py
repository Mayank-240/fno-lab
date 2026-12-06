"""Runs one backtest or sweep in its own process: python -m fnolab.api.worker <job_dir>.

A separate process keeps the API responsive during a 30-60 s run and gives the
sweep's process pool a clean __main__ to re-import.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path


def _write(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def main(job_dir: str) -> None:
    d = Path(job_dir)
    job = json.loads((d / "job.json").read_text())
    last = [-1.0]

    def progress(f: float) -> None:
        if f - last[0] >= 0.01:
            last[0] = f
            _write(d / "progress.json", {"progress": round(min(f, 1.0), 3)})

    try:
        from fnolab.backtest import runner

        if job["kind"] == "backtest":
            res = runner.run_spec(job["spec"], progress=progress)
            runner.write_result(res, Path(job["out_dir"]) if job.get("out_dir") else d)
        elif job["kind"] == "sweep":
            df, daily = runner.sweep_in_process(job["spec"], job["grid"], workers=min(8, os.cpu_count() or 4),
                                                progress=progress, with_daily=True)
            df.to_json(d / "sweep.json", orient="records")
            daily.reset_index(names="date").to_parquet(d / "sweep_daily.parquet", index=False)
        elif job["kind"] == "refresh":
            from fnolab.data import refresh

            refresh.run(lambda msg: (d / "log.txt").open("a").write(msg + "\n"), progress)
        elif job["kind"] == "signal_pooled":
            from fnolab.analysis import signal_test
            from fnolab.api import routes_signals
            from fnolab.api.serial import clean

            out = signal_test.pooled(routes_signals.universe(job["universe"]), job["signal"], job["params"], progress=progress)
            out["universe"] = {"key": job["universe"], "label": routes_signals.UNIVERSES[job["universe"]]}
            _write(d / "pooled.json", clean(out))
        else:
            raise ValueError(f"unknown job kind {job['kind']!r}")
        _write(d / "status.json", {"status": "done"})
    except Exception as e:
        _write(d / "status.json", {"status": "error", "error": f"{type(e).__name__}: {e}",
                                   "trace": traceback.format_exc()[-3000:]})


if __name__ == "__main__":
    main(sys.argv[1])
