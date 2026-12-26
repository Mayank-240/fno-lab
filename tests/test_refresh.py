"""One-click refresh: only the two allowed steps, one at a time, with nothing downloaded in tests."""
import inspect
import os

import pytest
from fastapi.testclient import TestClient

from fnolab import config
from fnolab.data import eod, minute, refresh


@pytest.fixture
def fake_steps(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(minute, "build_cache", lambda log=print, **kw: (calls.append("cache"), log("cache ok"))[0])
    monkeypatch.setattr(eod, "ingest", lambda log=print, **kw: (calls.append("eod"), log("eod ok"))[0])
    return calls


def test_runs_cache_then_eod_and_releases_the_lock(fake_steps):
    lines, marks = [], []
    out = refresh.run(lines.append, marks.append)
    assert fake_steps == ["cache", "eod"]
    assert marks[0] < marks[-1] == 1.0 and lines[-1] == "Done" and "cache ok" in lines and "eod ok" in lines
    assert "archive_lag_sessions" in out and not refresh.lock_path().exists()


def test_second_run_is_refused_while_one_holds_the_lock(fake_steps):
    refresh.lock_path().write_text(str(os.getpid()))  # a live process holds it
    with pytest.raises(refresh.Busy):
        refresh.run(lambda m: None)
    assert fake_steps == [] and refresh.lock_path().exists()


def test_stale_lock_from_a_dead_run_is_cleared(fake_steps):
    refresh.lock_path().write_text("999999999")
    refresh.run(lambda m: None)
    assert fake_steps == ["cache", "eod"]


def test_lock_is_released_when_a_step_fails(fake_steps, monkeypatch):
    def boom(**kw):
        raise RuntimeError("network down")

    monkeypatch.setattr(eod, "ingest", boom)
    with pytest.raises(RuntimeError):
        refresh.run(lambda m: None)
    assert not refresh.lock_path().exists()


def test_never_shells_out_or_touches_marketdata_service():
    import ast

    tree = ast.parse(inspect.getsource(refresh))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
        {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "subprocess" not in imported and imported <= {"__future__", "os", "pathlib", "fnolab", "fnolab.data", "fnolab.analysis", "fnolab.ml"}
    calls = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert not {"os.system", "os.popen", "os.execv", "os.spawnv"} & calls
    # the service is named only in the docstring and in a log message, never as a path that is opened or run
    strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert not any("/marketdata_service" in s or "./md" in s for s in strings)


def test_api_starts_one_job_and_refuses_a_second(tmp_path, monkeypatch):
    from fnolab.api import jobs, routes_data
    from fnolab.api.app import app

    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    started, cleared = [], []

    def fake_start(kind, payload):  # never launch the real worker: it would download from NSE
        started.append(kind)
        d = tmp_path / "job1"
        d.mkdir(exist_ok=True)
        (d / "job.json").write_text('{"kind": "refresh"}')
        (d / "log.txt").write_text("\n".join(f"line {i}" for i in range(60)))
        return "job1"

    state = {"status": "running"}
    monkeypatch.setattr(jobs, "start", fake_start)
    monkeypatch.setattr(jobs, "status", lambda j: {"id": j, "kind": "refresh", "progress": 0.4, **state} if j == "job1" else None)
    monkeypatch.setattr(routes_data, "clear_data_caches", lambda: cleared.append(1))
    c = TestClient(app)
    assert c.get("/api/refresh").json()["job"] is None
    assert c.post("/api/refresh").json() == {"job_id": "job1"} and started == ["refresh"]
    assert c.post("/api/refresh").status_code == 409 and started == ["refresh"]
    r = c.get("/api/refresh").json()
    assert r["job"]["status"] == "running" and r["log"].splitlines()[-1] == "line 59" and len(r["log"].splitlines()) == 40
    assert cleared == []
    state["status"] = "done"
    assert c.get("/api/refresh").json()["job"]["status"] == "done" and cleared == [1]
    c.get("/api/refresh")
    assert cleared == [1]  # cached data is dropped once per finished refresh
    assert c.post("/api/refresh").status_code == 200  # a finished job no longer blocks


def test_cache_clear_names_exist():
    from fnolab.api import routes_data

    routes_data.clear_data_caches()  # must not raise against the real modules
