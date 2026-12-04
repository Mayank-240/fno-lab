"""A launchd user agent that runs the data refresh every morning.

It runs `fnolab refresh` (the same job as the Overview screen's button) and nothing
else. It never touches marketdata_service; 06:30 is chosen because that service's
nightly updater stops by 05:30.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

from fnolab import config

LABEL = "com.fnolab.refresh"
HOUR, MINUTE = 6, 30


def plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def log_path() -> Path:
    return config.DATA_DIR / "refresh-schedule.log"


def command() -> list[str]:
    """Absolute path to this project's own interpreter, then the CLI module."""
    return [str(config.ROOT / ".venv" / "bin" / "python"), "-m", "fnolab", "refresh"]


def plist_text() -> str:
    args = "\n".join(f"        <string>{escape(a)}</string>" for a in command())
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>{LABEL}</string>
    <key>ProgramArguments</key>
    <array>
{args}
    </array>
    <key>WorkingDirectory</key><string>{escape(str(config.ROOT))}</string>
    <key>StartCalendarInterval</key>
    <dict><key>Hour</key><integer>{HOUR}</integer><key>Minute</key><integer>{MINUTE}</integer></dict>
    <key>StandardOutPath</key><string>{escape(str(log_path()))}</string>
    <key>StandardErrorPath</key><string>{escape(str(log_path()))}</string>
    <key>EnvironmentVariables</key><dict><key>PYTHONUNBUFFERED</key><string>1</string></dict>
    <key>RunAtLoad</key><false/>
    <key>ProcessType</key><string>Background</string>
</dict>
</plist>
"""


def _domain() -> str:
    return f"gui/{os.getuid()}"


def install() -> str:
    p = plist_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    log_path().parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["launchctl", "bootout", f"{_domain()}/{LABEL}"], capture_output=True)  # replace an older copy
    p.write_text(plist_text())
    r = subprocess.run(["launchctl", "bootstrap", _domain(), str(p)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"launchctl could not load the job: {r.stderr.strip() or r.stdout.strip()}")
    return (f"Installed {p}\nRuns `fnolab refresh` daily at {HOUR:02d}:{MINUTE:02d}; log: {log_path()}\n"
            f"Test it now:  launchctl kickstart -k {_domain()}/{LABEL}\n"
            f"Remove it:    uv run fnolab schedule-refresh uninstall")


def uninstall() -> str:
    subprocess.run(["launchctl", "bootout", f"{_domain()}/{LABEL}"], capture_output=True)
    existed = plist_path().exists()
    plist_path().unlink(missing_ok=True)
    return "Removed the daily refresh schedule." if existed else "No refresh schedule was installed."


def status() -> str:
    if not plist_path().exists():
        return "Not installed. Install with: uv run fnolab schedule-refresh install"
    r = subprocess.run(["launchctl", "print", f"{_domain()}/{LABEL}"], capture_output=True, text=True)
    loaded = r.returncode == 0
    last = next((ln.strip() for ln in r.stdout.splitlines() if "last exit code" in ln), "")
    tail = ""
    if log_path().exists():
        tail = "\nLast log lines:\n" + "\n".join("  " + ln for ln in log_path().read_text(errors="replace").splitlines()[-6:])
    return (f"Installed at {plist_path()} ({'loaded' if loaded else 'NOT loaded'}), daily at {HOUR:02d}:{MINUTE:02d}."
            + (f" {last}." if last else "") + tail)
