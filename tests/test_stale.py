"""check-stale: counts NSE sessions the minute archive is behind."""
from datetime import date

from fnolab import stale
from fnolab.data import status

SESSIONS = [date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3), date(2026, 12, 4)]


def _patch(monkeypatch, last, lag, sessions=SESSIONS):
    monkeypatch.setattr(status, "nse_sessions", lambda: sessions)
    monkeypatch.setattr(status, "archive_lag_sessions", lambda name="NIFTY": (last, lag))


def test_current_and_one_behind_are_fine(monkeypatch):
    _patch(monkeypatch, date(2026, 12, 4), 0)
    assert stale.check(date(2026, 12, 4))[0] == 0
    _patch(monkeypatch, date(2026, 12, 3), 1)  # last night's run has not happened yet
    code, msg = stale.check(date(2026, 12, 4))
    assert code == 0 and "03 Dec 2026" in msg


def test_behind_by_more_than_one_session(monkeypatch):
    _patch(monkeypatch, date(2026, 10, 21), 31)
    code, msg = stale.check(date(2026, 12, 4))
    assert code == 1 and "31 NSE sessions behind" in msg and "./md login" in msg


def test_old_daily_data_is_reported_instead_of_a_wrong_count(monkeypatch):
    _patch(monkeypatch, date(2026, 10, 21), 2, sessions=[date(2026, 10, 22), date(2026, 10, 23)])
    code, msg = stale.check(date(2026, 12, 4))
    assert code == 1 and "fnolab eod" in msg and "sessions behind" not in msg


def test_empty_cache(monkeypatch):
    _patch(monkeypatch, None, 0)
    assert stale.check(date(2026, 12, 4)) == (1, "The minute cache is empty. Run `uv run fnolab cache`.")


def test_notification_text_cannot_break_out_of_the_script(monkeypatch):
    seen = []
    monkeypatch.setattr(stale.subprocess, "run", lambda args, check=False: seen.append(args))
    stale.notify('behind "quoted" \\ text')
    assert seen[0][0] == "osascript" and seen[0][2].count('"') == 4 and "\\" not in seen[0][2]


def test_schedule_is_printed_not_installed(tmp_path):
    text = stale.schedule_text("/proj", "/opt/homebrew/bin/uv")
    assert "com.fnolab.stalecheck" in text and "check-stale" in text and "Nothing has been installed" in text
    assert "marketdata" in text.split("</plist>")[1] and "com.marketdata" not in text
