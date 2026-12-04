"""How far behind the minute archive is, for `fnolab check-stale`."""
from __future__ import annotations

import subprocess
from datetime import date

from fnolab.data import status


def check(today: date | None = None) -> tuple[int, str]:
    """(exit code, message). 0 = current or one session behind, 1 = needs attention."""
    today = today or date.today()
    sessions = status.nse_sessions()
    last, lag = status.archive_lag_sessions()
    if last is None:
        return 1, "The minute cache is empty. Run `uv run fnolab cache`."
    if not sessions or (today - sessions[-1]).days > 4:
        newest = f"ends {sessions[-1]:%d %b %Y}" if sessions else "is missing"
        return 1, (f"Cannot tell how stale the minute archive is: the NSE daily data {newest}. "
                   f"Run `uv run fnolab eod` first. The minute archive ends {last:%d %b %Y}.")
    if lag > 1:
        return 1, (f"Minute archive is {lag} NSE sessions behind (ends {last:%d %b %Y}). Options that expire while it is "
                   "behind cannot be fetched later: run `./md login` and `./md update` in ~/Desktop/marketdata_service, "
                   "then `uv run fnolab cache`.")
    return 0, f"Minute archive is current (ends {last:%d %b %Y}, {lag} session(s) behind)."


def notify(message: str) -> None:
    """macOS notification. Quotes are stripped so the text cannot break out of the script."""
    safe = message.replace("\\", " ").replace('"', "'")
    subprocess.run(["osascript", "-e", f'display notification "{safe}" with title "FnO Lab: market data is behind"'], check=False)


def schedule_text(project_root: str, uv_path: str) -> str:
    plist = "~/Library/LaunchAgents/com.fnolab.stalecheck.plist"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.fnolab.stalecheck</string>
  <key>ProgramArguments</key>
  <array>
    <string>{uv_path}</string><string>run</string><string>--project</string><string>{project_root}</string>
    <string>fnolab</string><string>check-stale</string><string>--notify</string>
  </array>
  <key>WorkingDirectory</key><string>{project_root}</string>
  <key>StartCalendarInterval</key>
  <dict><key>Hour</key><integer>9</integer><key>Minute</key><integer>40</integer></dict>
  <key>StandardOutPath</key><string>/tmp/fnolab-stalecheck.log</string>
  <key>StandardErrorPath</key><string>/tmp/fnolab-stalecheck.log</string>
</dict>
</plist>

# Nothing has been installed. To schedule this check for 09:40 every day:
#   1. save the XML above as {plist}
#        uv run fnolab alert-schedule | sed -n '1,/<\\/plist>/p' > {plist}
#   2. launchctl load {plist}
# To remove it:  launchctl unload {plist} && rm {plist}
# It needs fresh NSE daily data to count sessions, so run `uv run fnolab eod` regularly.
# marketdata_service has its own 09:30 check; this one is separate and does not change it."""
