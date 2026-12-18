"""Web-interface review, item 1: a web or scheduled run starts the real
``teane`` command, with arguments its parser accepts."""

from __future__ import annotations

import os
import sys
import time

import pytest

from harness.dashboard_runlike import (
    DEFAULT_BINARY, resolve_binary, spawn_harness_subcommand,
)
from harness.schedule import (
    Job, ScheduleConfig, build_run_command,
    parse_schedule, start_background_scheduler,
)
from harness.web_forms import RUN_SUBCOMMANDS
from harness.web_state import (
    add_oneshot_job, is_valid_session_id, list_all_oneshot_jobs,
    list_pending_oneshot_jobs, open_web_db,
)


class _Cfg:
    def __init__(self, tmp_path):
        self.log_dir = str(tmp_path / "logs")
        self.web_db_path = str(tmp_path / "web.db")
        self.host = "127.0.0.1"
        self.port = 9999
        self.hitl_webhook_secret = ""
        self.hitl_webhook_timeout_seconds = 600.0


# --- the binary ------------------------------------------------------------

def test_default_binary_is_the_installed_console_script():
    assert DEFAULT_BINARY == "teane"


def test_resolve_binary_keeps_an_absolute_path():
    assert resolve_binary("/opt/x/teane") == "/opt/x/teane"


def test_resolve_binary_finds_teane_beside_the_interpreter(tmp_path, monkeypatch):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    exe = fake_bin / "teane"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(fake_bin / "python"))
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    assert resolve_binary("teane") == str(exe)


def test_resolve_binary_says_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "executable", str(tmp_path / "bin" / "python"))
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    with pytest.raises(FileNotFoundError, match="teane"):
        resolve_binary("teane")


def test_failed_spawn_leaves_no_empty_session(tmp_path, monkeypatch):
    """A binary that cannot start must not leave a ``web-<id>.jsonl``
    behind: the sessions list would show a session that never ran."""
    cfg = _Cfg(tmp_path)
    with pytest.raises(FileNotFoundError):
        spawn_harness_subcommand(
            cfg, subcommand="build", workspace=str(tmp_path), prompt="x",
            harness_binary="definitely-not-installed-teane",
        )
    logs = os.listdir(cfg.log_dir) if os.path.isdir(cfg.log_dir) else []
    assert logs == []


def test_popen_failure_removes_the_files_it_made(tmp_path):
    """The binary resolves but cannot be executed."""
    cfg = _Cfg(tmp_path)
    not_exec = tmp_path / "teane"
    not_exec.write_text("")
    not_exec.chmod(0o644)
    with pytest.raises(OSError):
        spawn_harness_subcommand(
            cfg, subcommand="build", workspace=str(tmp_path), prompt="x",
            harness_binary=str(not_exec),
        )
    assert os.listdir(cfg.log_dir) == []


def _capture_argv(monkeypatch):
    import subprocess
    seen: dict = {}

    class _Stub:
        pid = -1

        def __init__(self, argv, **kw):
            seen["argv"] = argv
            seen["kw"] = kw

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", _Stub)
    return seen


def test_audit_run_gets_only_the_workspace(tmp_path, monkeypatch):
    """The audit parser accepts ``--workspace`` and nothing else; a
    ``--session-id`` made every web audit fail at argument parsing."""
    seen = _capture_argv(monkeypatch)
    spawn_harness_subcommand(
        _Cfg(tmp_path), subcommand="audit", workspace=str(tmp_path),
        harness_binary=sys.executable,
    )
    assert seen["argv"][1:] == ["audit", "-w", str(tmp_path)]


def test_build_run_has_a_session_id_and_no_stdin(tmp_path, monkeypatch):
    import subprocess
    seen = _capture_argv(monkeypatch)
    spawn_harness_subcommand(
        _Cfg(tmp_path), subcommand="build", workspace=str(tmp_path), prompt="p",
        harness_binary=sys.executable,
    )
    assert "--session-id" in seen["argv"]
    assert seen["kw"]["stdin"] == subprocess.DEVNULL


def test_a_tilde_workspace_is_expanded_for_the_child(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    seen = _capture_argv(monkeypatch)
    spawn_harness_subcommand(
        _Cfg(tmp_path), subcommand="test", workspace="~/ws",
        harness_binary=sys.executable,
    )
    assert str(tmp_path / "ws") in seen["argv"]
    assert "~/ws" not in seen["argv"]


def test_every_web_subcommand_is_a_real_cli_command():
    """The names the web and the scheduler may start exist in the CLI."""
    from harness.cli import build_parser
    parser = build_parser()
    for sub in RUN_SUBCOMMANDS:
        parser.parse_args([sub, "-w", "/tmp/x"] + (["-p", "x"] if sub in ("build", "patch", "deploy") else []))


# --- session ids -----------------------------------------------------------

@pytest.mark.parametrize("bad", [
    "", "../x", "a/b", "-rf", ".hidden", "a\r\nSet-Cookie: x=1", "a b", "x" * 65,
    "a\x00b", None, 5,
])
def test_session_id_refuses_what_could_escape(bad):
    assert not is_valid_session_id(bad)


@pytest.mark.parametrize("good", ["web-abc123def456", "01a27566-c26f-723b-89f8-6f965c9a8f28", "s1.v2"])
def test_session_id_accepts_real_ids(good):
    assert is_valid_session_id(good)


# --- scheduler -------------------------------------------------------------

def _job(**kw):
    return Job(name="j", schedule=parse_schedule("daily 02:00"),
               workspace="/tmp/ws", prompt="do it", **kw)


def test_scheduler_never_builds_a_run_command():
    argv = build_run_command(ScheduleConfig(), _job())
    assert "run" not in argv
    assert argv[:4] == ["teane", "build", "-w", "/tmp/ws"]


@pytest.mark.parametrize("sub,has_prompt", [
    ("build", True), ("patch", True), ("deploy", True), ("test", False), ("audit", False),
])
def test_job_subcommand_decides_the_command(sub, has_prompt):
    argv = build_run_command(ScheduleConfig(), _job(subcommand=sub))
    assert argv[1] == sub
    assert ("-p" in argv) is has_prompt


def test_config_job_with_unknown_subcommand_is_dropped():
    cfg = ScheduleConfig.from_config({"schedule": {"jobs": [
        {"name": "a", "schedule": "daily 02:00", "workspace": "/w", "subcommand": "run"},
        {"name": "b", "schedule": "daily 02:00", "workspace": "/w", "subcommand": "test"},
    ]}})
    assert [j.name for j in cfg.jobs] == ["b"]
    assert cfg.jobs[0].subcommand == "test"


def test_oneshot_keeps_its_subcommand_and_utc_time(tmp_path):
    from datetime import datetime, timedelta, timezone
    db = str(tmp_path / "web.db")
    ist = timezone(timedelta(hours=5, minutes=30))
    when = datetime(2026, 12, 20, 3, 0, tzinfo=ist)
    row = add_oneshot_job(db_path=db, name="n", fire_at_utc=when, workspace="/w",
                          subcommand="patch")
    rows = list_all_oneshot_jobs(db_path=db)
    assert rows[0]["id"] == row and rows[0]["subcommand"] == "patch"
    # stored as UTC text, so the daemon's text comparison is right
    assert rows[0]["fire_at_utc"] == "2026-12-19T21:30:00+00:00"
    with pytest.raises(ValueError):
        add_oneshot_job(db_path=db, name="n", fire_at_utc=when, workspace="/w",
                        subcommand="run")


def test_old_web_db_gets_the_subcommand_column(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE web_oneshot_jobs (id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " name TEXT NOT NULL, fire_at_utc TEXT NOT NULL, workspace TEXT NOT NULL,"
        " prompt TEXT, harness_args TEXT, created_at TEXT NOT NULL, consumed_at TEXT);"
        "INSERT INTO web_oneshot_jobs (name, fire_at_utc, workspace, created_at)"
        " VALUES ('old','2020-01-01T00:00:00+00:00','/w','2020-01-01');"
    )
    conn.commit()
    conn.close()
    rows = list_pending_oneshot_jobs(db_path=str(path))
    assert rows[0]["subcommand"] == "build"
    open_web_db(str(path)).close()  # second open: no second ALTER


def test_hosted_scheduler_fires_a_queued_oneshot_with_its_command(tmp_path):
    """End to end: the row the page queues is the command the child runs."""
    from datetime import datetime, timedelta, timezone
    fake = tmp_path / "bin" / "teane"
    fake.parent.mkdir()
    out = tmp_path / "argv.txt"
    fake.write_text(f"#!/bin/sh\necho \"$@\" > {out}\n")
    fake.chmod(0o755)
    db = str(tmp_path / "web.db")
    add_oneshot_job(
        db_path=db, name="n",
        fire_at_utc=datetime.now(timezone.utc) - timedelta(seconds=5),
        workspace=str(tmp_path), subcommand="audit",
    )
    sched = start_background_scheduler(
        {"schedule": {"harness_binary": str(fake), "tick_seconds": 1,
                      "history_db": str(tmp_path / "s.db"),
                      "log_dir": str(tmp_path / "slogs")}},
        web_db_path=db,
    )
    try:
        deadline = time.time() + 10
        while time.time() < deadline and not out.exists():
            time.sleep(0.1)
        assert out.read_text().split() == ["audit", "-w", str(tmp_path)]
    finally:
        sched.stop()


def test_hosted_scheduler_waits_while_the_workspace_is_busy(tmp_path):
    from datetime import datetime, timedelta, timezone
    db = str(tmp_path / "web.db")
    add_oneshot_job(
        db_path=db, name="n",
        fire_at_utc=datetime.now(timezone.utc) - timedelta(seconds=5),
        workspace=str(tmp_path),
    )
    cfg = ScheduleConfig(web_db_path=db, history_db=str(tmp_path / "s.db"),
                         log_dir=str(tmp_path / "l"))
    from harness.schedule import ScheduleDaemon
    busy = ScheduleDaemon(cfg, workspace_busy=lambda ws: True)
    free = ScheduleDaemon(cfg, workspace_busy=lambda ws: False)
    assert busy._due_oneshots() == []
    assert len(free._due_oneshots()) == 1


def test_config_jobs_are_off_unless_schedule_is_enabled(tmp_path):
    cfg_dict = {"schedule": {"enabled": False, "jobs": [
        {"name": "a", "schedule": "every 1m", "workspace": "/w"}]}}
    s = start_background_scheduler(cfg_dict, web_db_path=str(tmp_path / "w.db"))
    try:
        assert s.daemon.cfg.jobs == []
        assert s.daemon.cfg.web_db_path == str(tmp_path / "w.db")
    finally:
        s.stop()
