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
    m = sub.add_parser("ml", help="strategy model: build its data, train the sample models, print the suggestions")
    m.add_argument("action", choices=["build", "train", "suggest", "status"])
    sub.add_parser("set-password", help="set (or change) the password the web app asks for; needed before sharing")
    sub.add_parser("remove-password", help="remove the web app password (local use only afterwards)")
    sh = sub.add_parser("share", help="open a public https link to the running app through a Cloudflare tunnel")
    sh.add_argument("--port", type=int, default=8610)
    q = sub.add_parser("quotes", help="record live NIFTY option bid/ask (read-only), show coverage and spreads, print a schedule")
    q.add_argument("action", choices=["record", "status", "schedule"])
    a = p.parse_args()
    if a.cmd == "quotes":
        from fnolab import config
        from fnolab.data import quotes

        if a.action == "record":
            sys.exit(quotes.cli_record())
        print(quotes.status_text() if a.action == "status" else quotes.schedule_text(str(config.ROOT)))
    elif a.cmd == "cache":
        from fnolab.data.minute import build_cache

        build_cache(a.names or None, force=a.force)
    elif a.cmd == "ml":
        from fnolab.ml import cli as ml_cli

        ml_cli.main(a.action)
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
    elif a.cmd == "set-password":
        import getpass

        from fnolab.api import auth

        if not sys.stdin.isatty():
            sys.exit("Run this in a Terminal window so the password can be typed without being shown.")
        first = getpass.getpass(f"New password (at least {auth.MIN_LENGTH} characters): ")
        if first != getpass.getpass("Type it again: "):
            sys.exit("The two entries did not match. Nothing was changed.")
        try:
            auth.set_password(first)
        except ValueError as e:
            sys.exit(str(e))
        print("Password set. Every browser must now sign in, including on this Mac.")
    elif a.cmd == "remove-password":
        from fnolab.api import auth

        auth.remove_password()
        print("Password removed. If a share is running, stop it now (Ctrl+C in its window); it no longer serves anything.")
    elif a.cmd == "share":
        import os
        import shutil
        import socket

        from fnolab.api import auth

        if not auth.enabled():
            sys.exit("No password is set, so the app will not be shared. Run: uv run fnolab set-password")
        exe = shutil.which("cloudflared")
        if not exe:
            sys.exit("cloudflared is not installed. Install it with: brew install cloudflared")
        with socket.socket() as s:
            s.settimeout(1)
            if s.connect_ex(("127.0.0.1", a.port)) != 0:
                sys.exit(f"The app is not running on port {a.port}. Start it first: uv run fnolab app")
        print("Opening a public link. Look for the https://....trycloudflare.com address below.")
        print("The link works until you press Ctrl+C here, and changes each time you run this.")
        os.execv(exe, [exe, "tunnel", "--url", f"http://127.0.0.1:{a.port}"])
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
