"""Background jobs, one directory each under data/jobs. State lives on disk, so a
result survives a server restart and a page refresh."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

from fnolab import config

ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,80}$")
KEEP = 60
JOBS_DIR: Path | None = None  # tests point this at a temp folder
_procs: dict[str, tuple[subprocess.Popen, object]] = {}


def jobs_dir() -> Path:
    return JOBS_DIR or config.DATA_DIR / "jobs"


def _reap(job_id: str) -> None:
    """Collect a finished worker so it does not linger as a zombie with an open log file."""
    entry = _procs.get(job_id)
    if entry and entry[0].poll() is not None:
        entry[1].close()
        del _procs[job_id]


def job_path(job_id: str) -> Path | None:
    if not ID_RE.match(job_id):
        return None
    p = jobs_dir() / job_id
    return p if (p / "job.json").exists() else None


def start(kind: str, payload: dict) -> str:
    job_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    d = jobs_dir() / job_id
    d.mkdir(parents=True)
    (d / "job.json").write_text(json.dumps({"kind": kind, **payload}, default=str))
    log = open(d / "worker.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "fnolab.api.worker", str(d)],
                            cwd=config.ROOT, stdout=log, stderr=subprocess.STDOUT)
    _procs[job_id] = (proc, log)
    _prune()
    return job_id


def status(job_id: str) -> dict | None:
    d = job_path(job_id)
    if d is None:
        return None
    kind = json.loads((d / "job.json").read_text())["kind"]
    if (d / "status.json").exists():
        entry = _procs.get(job_id)
        if entry:
            try:
                entry[0].wait(timeout=5)  # status is written last; the process exits right after
            except subprocess.TimeoutExpired:
                pass
            _reap(job_id)
        return {"id": job_id, "kind": kind, "progress": 1.0, **json.loads((d / "status.json").read_text())}
    entry = _procs.get(job_id)
    if entry is None or entry[0].poll() is not None:
        _reap(job_id)
        # the worker is gone without leaving a status: it crashed or the server restarted mid-run
        tail = (d / "worker.log").read_text()[-1500:] if (d / "worker.log").exists() else ""
        return {"id": job_id, "kind": kind, "status": "error", "progress": 0,
                "error": "The run stopped before finishing." + (f" {tail.strip().splitlines()[-1]}" if tail.strip() else "")}
    prog = 0.0
    if (d / "progress.json").exists():
        try:
            prog = json.loads((d / "progress.json").read_text())["progress"]
        except (json.JSONDecodeError, KeyError):
            pass
    return {"id": job_id, "kind": kind, "status": "running", "progress": prog}


def _prune() -> None:
    dirs = sorted((p for p in jobs_dir().iterdir() if p.is_dir()), key=lambda p: p.name)
    for p in dirs[:-KEEP]:
        _reap(p.name)
        if p.name not in _procs and not (p / "keep").exists():
            shutil.rmtree(p, ignore_errors=True)
