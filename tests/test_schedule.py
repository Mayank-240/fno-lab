"""The schedule test only inspects generated text; it never installs or loads anything."""
import plistlib
from pathlib import Path

from fnolab import config, schedule


def test_plist_is_valid_and_uses_absolute_paths():
    d = plistlib.loads(schedule.plist_text().encode())
    assert d["Label"] == "com.fnolab.refresh"
    args = d["ProgramArguments"]
    assert args[1:] == ["-m", "fnolab", "refresh"]
    assert Path(args[0]).is_absolute() and args[0].startswith(str(config.ROOT)) and args[0].endswith(".venv/bin/python")
    assert Path(d["WorkingDirectory"]) == config.ROOT
    assert d["StartCalendarInterval"] == {"Hour": 6, "Minute": 30} and d["RunAtLoad"] is False
    assert Path(d["StandardOutPath"]).is_absolute() and d["StandardOutPath"].endswith("refresh-schedule.log")


def test_job_runs_only_the_refresh_and_never_the_market_data_service():
    text = schedule.plist_text() + " ".join(schedule.command())
    assert "marketdata_service" not in text and "md update" not in text and "login" not in text
    assert schedule.plist_path().parent == Path.home() / "Library" / "LaunchAgents"


def test_module_entry_point_exists():
    assert (config.ROOT / "fnolab" / "__main__.py").exists()
