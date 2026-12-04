from __future__ import annotations

import argparse
import sys


def main() -> None:
    p = argparse.ArgumentParser(prog="fnolab")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache", help="build/refresh the per-day minute cache from the archive")
    c.add_argument("--force", action="store_true")
    c.add_argument("names", nargs="*")
    e = sub.add_parser("eod", help="download NSE end-of-day files (stocks, indices, stock F&O)")
    e.add_argument("--since", default=None)
    e.add_argument("--fo-since", default=None)
    r = sub.add_parser("run", help="run a strategy file and save the result")
    r.add_argument("strategy")
    sub.add_parser("status", help="show data coverage")
    sub.add_parser("refresh", help="rebuild the minute cache, then download new NSE daily files")
    cs = sub.add_parser("check-stale", help="report how far behind the minute archive is (exit 1 if more than one session)")
    cs.add_argument("--notify", action="store_true", help="also raise a macOS notification when it is behind")
    sub.add_parser("alert-schedule", help="print a launchd schedule for check-stale (installs nothing)")
    sr = sub.add_parser("schedule-refresh", help="install, remove or inspect the daily 06:30 data refresh (launchd)")
    sr.add_argument("action", choices=["install", "uninstall", "status"])
    w = sub.add_parser("app", help="start the web app on http://127.0.0.1:8610")
    w.add_argument("--port", type=int, default=8610)
    w.add_argument("--rebuild", action="store_true", help="rebuild the front end first")
    a = p.parse_args()
    if a.cmd == "cache":
        from fnolab.data.minute import build_cache

        build_cache(a.names or None, force=a.force)
    elif a.cmd == "eod":
        from fnolab.data.eod import ingest

        ingest(since=a.since, fo_since=a.fo_since)
    elif a.cmd == "run":
        from fnolab.backtest.runner import run_file

        res = run_file(a.strategy)
        print(res.summary_text())
    elif a.cmd == "check-stale":
        from fnolab import stale

        code, msg = stale.check()
        print(msg)
        if code and a.notify:
            stale.notify(msg)
        sys.exit(code)
    elif a.cmd == "alert-schedule":
        import shutil

        from fnolab import config, stale

        print(stale.schedule_text(str(config.ROOT), shutil.which("uv") or "uv"))
    elif a.cmd == "refresh":
        from fnolab.data import refresh

        try:
            refresh.run()
        except refresh.Busy as e:
            sys.exit(str(e))
    elif a.cmd == "schedule-refresh":
        from fnolab import schedule

        try:
            print({"install": schedule.install, "uninstall": schedule.uninstall, "status": schedule.status}[a.action]())
        except RuntimeError as e:
            sys.exit(str(e))
    elif a.cmd == "status":
        from fnolab.data.status import status_text

        print(status_text())
    elif a.cmd == "app":
        import shutil
        import subprocess

        import uvicorn

        from fnolab import config

        web = config.ROOT / "web"
        if a.rebuild or not (web / "dist" / "index.html").exists():
            npm = shutil.which("npm")
            if not npm:
                sys.exit("The front end is not built and npm was not found. Install Node.js, then run this again.")
            if not (web / "node_modules").exists():
                subprocess.check_call([npm, "install", "--no-audit", "--no-fund"], cwd=web)
            subprocess.check_call([npm, "run", "build"], cwd=web)
        print(f"FnO Lab: http://127.0.0.1:{a.port}")
        # loopback only: this server can run strategy code and read your holdings
        uvicorn.run("fnolab.api.app:app", host="127.0.0.1", port=a.port, log_level="warning")
